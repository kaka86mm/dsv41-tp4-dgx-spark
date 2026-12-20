// GLP spec v3 hc_fold_pre_engram kernels and model state (model/glp.h).
#include "model/glp.h"

#include <memory>
#include <mutex>
#include <unordered_map>

#include "common/check.h"
#include "model/ops.h"

namespace model {

namespace {
struct GlpOwner {
  GlpState gs;
  bool on = false;
};
std::mutex g_mutex;
std::unordered_map<const void*, std::unique_ptr<GlpOwner>> g_owners;

__device__ __forceinline__ bool glp_row_on(const ops::StepIn* in_d, int r) {
  if (in_d == nullptr) return true;
  if (!(r < in_d->rows)) return false;
  int s = in_d->sess[r];
  s = s < 0 ? 0 : (s >= ops::kMaxSess ? ops::kMaxSess - 1 : s);
  return (in_d->samp[s].top_k & ops::kSampGlp) != 0;
}
}  // namespace

namespace {
const void* g_last_owner = nullptr;
GlpOwner* g_last = nullptr;
GlpOwner& owner_of(const void* owner) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (owner == g_last_owner && g_last) return *g_last;
  auto& p = g_owners[owner];
  if (!p) p = std::make_unique<GlpOwner>();
  g_last_owner = owner;
  g_last = p.get();
  return *g_last;
}
}  // namespace

GlpState& glp_of(const void* owner) { return owner_of(owner).gs; }
bool& glp_on_of(const void* owner) { return owner_of(owner).on; }
void glp_release(const void* owner) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (owner == g_last_owner) g_last_owner = nullptr, g_last = nullptr;
  g_owners.erase(owner);
}

void GlpState::clear() {
  if (d_dirs) {
    cudaFree(d_dirs);
    d_dirs = nullptr;
  }
  loaded = false;
  n_armed = 0;
  alpha = 1.f;
  dim_ = 0;
  fingerprint = 0;
  for (int L = 0; L < kLayers; ++L) has[L] = false;
}
GlpState::~GlpState() {
  if (d_dirs) cudaFree(d_dirs);
  d_dirs = nullptr;
}

bool GlpState::load(const std::string& path, int hidden_dim, int n_layers, float alpha_override, std::string* err) {
  clear();
  GlpHostData hd;
  std::string e;
  if (!glp_parse_gguf(path, hidden_dim, n_layers, alpha_override, &hd, &e)) {
    if (err) *err = e;
    else std::fprintf(stderr, "%s\n", e.c_str());
    return false;
  }
  const size_t count = (size_t)kLayers * (size_t)hidden_dim;
  float* d = nullptr;
  if (cudaMalloc(reinterpret_cast<void**>(&d), count * sizeof(float)) != cudaSuccess) {
    if (err) *err = "glp: cudaMalloc failed";
    return false;
  }
  if (cudaMemset(d, 0, count * sizeof(float)) != cudaSuccess) {
    cudaFree(d);
    if (err) *err = "glp: cudaMemset failed";
    return false;
  }
  for (size_t i = 0; i < hd.layers.size(); ++i) {
    const int L = hd.layers[i];
    if (cudaMemcpy(d + (size_t)L * hidden_dim, hd.dirs[i].data(), (size_t)hidden_dim * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      cudaFree(d);
      if (err) *err = "glp: cudaMemcpy failed";
      return false;
    }
  }
  d_dirs = d;
  dim_ = hidden_dim;
  alpha = hd.alpha;
  n_armed = hd.n_armed;
  for (int L = 0; L < kLayers; ++L) has[L] = false;
  for (int L : hd.layers) has[L] = true;
  // Deterministic fingerprint of everything the loaded projection depends on: alpha, n_armed, layer ids
  // and every loaded direction value. All ranks compare it after loading (main.cpp).
  uint64_t fp = 1469598103934665603ull;
  auto mix = [&](const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) fp = (fp ^ b[i]) * 1099511628211ull;
  };
  mix(&hd.alpha, sizeof hd.alpha);
  mix(&hd.n_armed, sizeof hd.n_armed);
  mix(&hd.hidden_dim, sizeof hd.hidden_dim);
  mix(&hd.n_layers, sizeof hd.n_layers);
  for (size_t i = 0; i < hd.layers.size(); ++i) {
    mix(&hd.layers[i], sizeof hd.layers[i]);
    mix(hd.dirs[i].data(), hd.dirs[i].size() * sizeof(float));
  }
  fingerprint = fp;
  loaded = true;
  return true;
}

// One copy (the paired attention writer or the tile wrapper): sub [R][5120], dir [5120].
// Row r is inactive (returns before any load/store -> 0-ULP bit-exact) unless in_d is null or its
// session's StepSamp::top_k carries ops::kSampGlp.
__device__ __forceinline__ void glp_pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ void glp_pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void glp_unpack8(const uint4 v, float* o) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    o[2 * i] = __uint_as_float(w[i] << 16);
    o[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
  }
}
__device__ __forceinline__ uint4 glp_pack8(const float* x) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&b);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
constexpr int kGlpThreads = kDim / 8;  // 640 threads: 8 columns per thread, one single-pass load

__global__ void __launch_bounds__(kGlpThreads) k_glp_project_1copy(ops::bf16* __restrict__ sub, int R,
                                                                    const float* __restrict__ dir, float alpha,
                                                                    const ops::StepIn* __restrict__ in_d) {
  __shared__ int s_on;
  __shared__ float s_red[kGlpThreads / 32];
  __shared__ float s_scale;
  const int r = blockIdx.x;
  // PDL ordering invariant: launch_dependents merely lets the next kernel start its prologue; this kernel
  // must still wait for the predecessor (wo_b) before exiting, so the next kernel's own wait (which waits
  // for this kernel's completion) transitively orders it after wo_b's writes to sub even on inactive rows.
  if (r >= R) {
    glp_pdl_launch();
    glp_pdl_wait();
    return;
  }
  if (threadIdx.x == 0) s_on = glp_row_on(in_d, r) ? 1 : 0;
  __syncthreads();
  if (!s_on) {
    glp_pdl_launch();
    glp_pdl_wait();
    return;
  }
  glp_pdl_wait();
  const int tid = threadIdx.x;
  const int d0 = tid * 8;
  ops::bf16* row = sub + (size_t)r * kDim;
  const uint4 raw = *reinterpret_cast<const uint4*>(row + d0);
  float xv[8];
  glp_unpack8(raw, xv);
  const float4 dv0 = __ldg(reinterpret_cast<const float4*>(dir + d0));
  const float4 dv1 = __ldg(reinterpret_cast<const float4*>(dir + d0 + 4));
  const float dv[8] = {dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) acc = __fadd_rn(acc, __fmul_rn(xv[i], dv[i]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
  if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kGlpThreads / 32; ++w) tot = __fadd_rn(tot, s_red[w]);
    s_scale = __fmul_rn(alpha, tot);
  }
  __syncthreads();
  const float scale = s_scale;
  float yv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) yv[i] = __fsub_rn(xv[i], __fmul_rn(scale, dv[i]));
  *reinterpret_cast<uint4*>(row + d0) = glp_pack8(yv);
  glp_pdl_launch();
}

// Four copies: x [R][4][5120]; the projection is on the mean of the copies, subtracted from every copy;
// when yraw and pre are given, yraw [R][5120] = bf16(hc_pre(x_new, pre)) with attn::hc_pre's arithmetic.
__global__ void __launch_bounds__(kGlpThreads) k_glp_project_4copy(ops::bf16* __restrict__ x, ops::bf16* __restrict__ yraw,
                                                                    const float* __restrict__ pre, int R,
                                                                    const float* __restrict__ dir, float alpha,
                                                                    const ops::StepIn* __restrict__ in_d) {
  __shared__ int s_on;
  __shared__ float s_red[kGlpThreads / 32];
  __shared__ float s_scale;
  const int r = blockIdx.x;
  // PDL ordering invariant: launch_dependents merely lets the next kernel start its prologue; this kernel
  // must still wait for the predecessor before exiting, so the next kernel's own wait (which waits for
  // this kernel's completion) transitively orders it after the predecessor's writes even on inactive rows.
  if (r >= R) {
    glp_pdl_launch();
    glp_pdl_wait();
    return;
  }
  if (threadIdx.x == 0) s_on = glp_row_on(in_d, r) ? 1 : 0;
  __syncthreads();
  if (!s_on) {
    glp_pdl_launch();
    glp_pdl_wait();
    return;
  }
  glp_pdl_wait();
  const int tid = threadIdx.x;
  const int d0 = tid * 8;
  ops::bf16* row = x + (size_t)r * kHcDim;
  float xv[4][8];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    glp_unpack8(*reinterpret_cast<const uint4*>(row + (size_t)c * kDim + d0), xv[c]);
  const float4 dv0 = __ldg(reinterpret_cast<const float4*>(dir + d0));
  const float4 dv1 = __ldg(reinterpret_cast<const float4*>(dir + d0 + 4));
  const float dv[8] = {dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float h = __fmul_rn(0.25f, __fadd_rn(__fadd_rn(__fadd_rn(xv[0][i], xv[1][i]), xv[2][i]), xv[3][i]));
    acc = __fadd_rn(acc, __fmul_rn(h, dv[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
  if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kGlpThreads / 32; ++w) tot = __fadd_rn(tot, s_red[w]);
    s_scale = __fmul_rn(alpha, tot);
  }
  __syncthreads();
  const float scale = s_scale;
  const bool do_y = (yraw != nullptr && pre != nullptr);
  const float p0 = do_y ? pre[r * 4 + 0] : 0.f;
  const float p1 = do_y ? pre[r * 4 + 1] : 0.f;
  const float p2 = do_y ? pre[r * 4 + 2] : 0.f;
  const float p3 = do_y ? pre[r * 4 + 3] : 0.f;
  float yv[8];
  float nv[4][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float del = __fmul_rn(scale, dv[i]);
#pragma unroll
    for (int c = 0; c < 4; ++c) nv[c][i] = __fsub_rn(xv[c][i], del);
    if (do_y) {
      float a = __fadd_rn(__fmul_rn(p0, __bfloat162float(__float2bfloat16_rn(nv[0][i]))),
                          __fmul_rn(p1, __bfloat162float(__float2bfloat16_rn(nv[1][i]))));
      a = __fadd_rn(a, __fmul_rn(p2, __bfloat162float(__float2bfloat16_rn(nv[2][i]))));
      a = __fadd_rn(a, __fmul_rn(p3, __bfloat162float(__float2bfloat16_rn(nv[3][i]))));
      yv[i] = a;
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c)
    *reinterpret_cast<uint4*>(row + (size_t)c * kDim + d0) = glp_pack8(nv[c]);
  if (do_y) *reinterpret_cast<uint4*>(yraw + (size_t)r * kDim + d0) = glp_pack8(yv);
  glp_pdl_launch();
}

// Piped attention all-reduce correction: the strip all-reduce already wrote mid = hc_post(sub) (4 copies) and
// yraw = hc_pre(mid) for every row, with sub written only on GLP-active rows (glp_in_d). This single-pass
// 640-thread kernel projects sub on the GLP-active rows and folds the projection into mid and yraw:
//   s = alpha * (sub . dir); mid_c -= a_post_c * s * dir; yraw = sum_c a_pre_c * bf16(mid_c).
// Inactive rows return before any load/store (0-ULP bit-identical).
__global__ void __launch_bounds__(kGlpThreads) k_glp_correct_mid_after_pipe(ops::bf16* __restrict__ mid,
                                                                             ops::bf16* __restrict__ yraw,
                                                                             const ops::bf16* __restrict__ sub,
                                                                             const float* __restrict__ a_post,
                                                                             const float* __restrict__ a_pre, int R,
                                                                             const float* __restrict__ dir, float alpha,
                                                                             const ops::StepIn* __restrict__ in_d) {
  __shared__ int s_on;
  __shared__ float s_red[kGlpThreads / 32];
  __shared__ float s_scale;
  const int r = blockIdx.x;
  // PDL ordering invariant: launch_dependents merely lets the next kernel start its prologue; this kernel
  // must still wait for the predecessor before exiting, so the next kernel's own wait (which waits for
  // this kernel's completion) transitively orders it after the predecessor's writes even on inactive rows.
  if (r >= R) {
    glp_pdl_launch();
    glp_pdl_wait();
    return;
  }
  if (threadIdx.x == 0) s_on = glp_row_on(in_d, r) ? 1 : 0;
  __syncthreads();
  if (!s_on) {
    glp_pdl_launch();
    glp_pdl_wait();
    return;
  }
  glp_pdl_wait();
  const int tid = threadIdx.x;
  const int d0 = tid * 8;
  const uint4 sraw = *reinterpret_cast<const uint4*>(sub + (size_t)r * kDim + d0);
  float sv[8];
  glp_unpack8(sraw, sv);
  const float4 dv0 = __ldg(reinterpret_cast<const float4*>(dir + d0));
  const float4 dv1 = __ldg(reinterpret_cast<const float4*>(dir + d0 + 4));
  const float dv[8] = {dv0.x, dv0.y, dv0.z, dv0.w, dv1.x, dv1.y, dv1.z, dv1.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) acc = __fadd_rn(acc, __fmul_rn(sv[i], dv[i]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
  if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kGlpThreads / 32; ++w) tot = __fadd_rn(tot, s_red[w]);
    s_scale = __fmul_rn(alpha, tot);
  }
  __syncthreads();
  const float scale = s_scale;
  const bool do_y = (yraw != nullptr && a_pre != nullptr);
  const float p0 = do_y ? a_pre[r * 4 + 0] : 0.f;
  const float p1 = do_y ? a_pre[r * 4 + 1] : 0.f;
  const float p2 = do_y ? a_pre[r * 4 + 2] : 0.f;
  const float p3 = do_y ? a_pre[r * 4 + 3] : 0.f;
  float q[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) q[c] = a_post ? a_post[r * 4 + c] : 0.f;
  ops::bf16* row = mid + (size_t)r * kHcDim;
  float mv[4][8];
#pragma unroll
  for (int c = 0; c < 4; ++c)
    glp_unpack8(*reinterpret_cast<const uint4*>(row + (size_t)c * kDim + d0), mv[c]);
  float yv[8];
  float nvr[4][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float del = __fmul_rn(scale, dv[i]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float v = __fsub_rn(mv[c][i], __fmul_rn(q[c], del));
      nvr[c][i] = __bfloat162float(__float2bfloat16_rn(v));
    }
    if (do_y) {
      float a = __fadd_rn(__fmul_rn(p0, nvr[0][i]), __fmul_rn(p1, nvr[1][i]));
      a = __fadd_rn(a, __fmul_rn(p2, nvr[2][i]));
      a = __fadd_rn(a, __fmul_rn(p3, nvr[3][i]));
      yv[i] = a;
    }
  }
#pragma unroll
  for (int c = 0; c < 4; ++c)
    *reinterpret_cast<uint4*>(row + (size_t)c * kDim + d0) = glp_pack8(nvr[c]);
  if (do_y) *reinterpret_cast<uint4*>(yraw + (size_t)r * kDim + d0) = glp_pack8(yv);
  glp_pdl_launch();
}

void glp_project_1copy(ops::bf16* sub, int R, const float* dir, float alpha, const ops::StepIn* in_d,
                       cudaStream_t st) {
  if (R <= 0 || dir == nullptr) return;
  if (st == nullptr) {
    k_glp_project_1copy<<<dim3((unsigned)R), dim3(kGlpThreads), 0, st>>>(sub, R, dir, alpha, in_d);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)R);
  cfg.blockDim = dim3(kGlpThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  void (*kf)(ops::bf16*, int, const float*, float, const ops::StepIn*) = k_glp_project_1copy;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kf, sub, R, dir, alpha, in_d));
}

void glp_project_4copy(ops::bf16* x, ops::bf16* yraw, const float* pre, int R, const float* dir, float alpha,
                       const ops::StepIn* in_d, cudaStream_t st) {
  if (R <= 0 || dir == nullptr) return;
  if (st == nullptr) {
    k_glp_project_4copy<<<dim3((unsigned)R), dim3(kGlpThreads), 0, st>>>(x, yraw, pre, R, dir, alpha, in_d);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)R);
  cfg.blockDim = dim3(kGlpThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  void (*kf)(ops::bf16*, ops::bf16*, const float*, int, const float*, float, const ops::StepIn*) = k_glp_project_4copy;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kf, x, yraw, pre, R, dir, alpha, in_d));
}

void glp_correct_mid_after_pipe(ops::bf16* mid, ops::bf16* yraw, const ops::bf16* sub, const float* a_post,
                                const float* a_pre, int R, const float* dir, float alpha,
                                const ops::StepIn* in_d, cudaStream_t st) {
  if (R <= 0 || dir == nullptr || sub == nullptr) return;
  if (st == nullptr) {
    k_glp_correct_mid_after_pipe<<<dim3((unsigned)R), dim3(kGlpThreads), 0, st>>>(mid, yraw, sub, a_post, a_pre, R, dir,
                                                                                 alpha, in_d);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3((unsigned)R);
  cfg.blockDim = dim3(kGlpThreads);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  void (*kf)(ops::bf16*, ops::bf16*, const ops::bf16*, const float*, const float*, int, const float*, float,
             const ops::StepIn*) = k_glp_correct_mid_after_pipe;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, kf, mid, yraw, sub, a_post, a_pre, R, dir, alpha, in_d));
}

}  // namespace model
