// GLP spec v3 hc_fold_pre_engram kernels and model state (model/glp.h).
#include "model/glp.h"

#include <memory>
#include <unordered_map>

#include "common/check.h"
#include "model/ops.h"

namespace model {

namespace {
struct GlpOwner {
  GlpState gs;
  bool on = false;
};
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
__global__ void __launch_bounds__(256) k_glp_project_1copy(ops::bf16* __restrict__ sub, int R,
                                                            const float* __restrict__ dir, float alpha,
                                                            const ops::StepIn* __restrict__ in_d) {
  __shared__ int s_on;
  __shared__ float s_red[8];
  __shared__ float s_scale;
  const int r = blockIdx.x;
  if (r >= R) return;
  if (threadIdx.x == 0) s_on = glp_row_on(in_d, r) ? 1 : 0;
  __syncthreads();
  if (!s_on) return;
  const int tid = threadIdx.x;
  ops::bf16* row = sub + (size_t)r * kDim;
  float acc = 0.f;
  for (int d = tid; d < kDim; d += 256) {
    const float v = __bfloat162float(row[d]);
    acc = __fadd_rn(acc, __fmul_rn(v, __ldg(dir + d)));
  }
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
  if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w]);
    s_scale = __fmul_rn(alpha, tot);
  }
  __syncthreads();
  const float scale = s_scale;
  for (int d = tid; d < kDim; d += 256) {
    const float v = __bfloat162float(row[d]);
    row[d] = __float2bfloat16_rn(__fsub_rn(v, __fmul_rn(scale, __ldg(dir + d))));
  }
}

// Four copies: x [R][4][5120]; the projection is on the mean of the copies, subtracted from every copy;
// when yraw and pre are given, yraw [R][5120] = bf16(hc_pre(x_new, pre)) with attn::hc_pre's arithmetic.
__global__ void __launch_bounds__(256) k_glp_project_4copy(ops::bf16* __restrict__ x, ops::bf16* __restrict__ yraw,
                                                            const float* __restrict__ pre, int R,
                                                            const float* __restrict__ dir, float alpha,
                                                            const ops::StepIn* __restrict__ in_d) {
  __shared__ int s_on;
  __shared__ float s_red[8];
  __shared__ float s_scale;
  const int r = blockIdx.x;
  if (r >= R) return;
  if (threadIdx.x == 0) s_on = glp_row_on(in_d, r) ? 1 : 0;
  __syncthreads();
  if (!s_on) return;
  const int tid = threadIdx.x;
  ops::bf16* row = x + (size_t)r * kHcDim;
  float acc = 0.f;
  for (int d = tid; d < kDim; d += 256) {
    const float x0 = __bfloat162float(row[d]);
    const float x1 = __bfloat162float(row[kDim + d]);
    const float x2 = __bfloat162float(row[2 * kDim + d]);
    const float x3 = __bfloat162float(row[3 * kDim + d]);
    const float h = __fmul_rn(0.25f, __fadd_rn(__fadd_rn(__fadd_rn(x0, x1), x2), x3));
    acc = __fadd_rn(acc, __fmul_rn(h, __ldg(dir + d)));
  }
  for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, o));
  if ((tid & 31) == 0) s_red[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.f;
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, s_red[w]);
    s_scale = __fmul_rn(alpha, tot);
  }
  __syncthreads();
  const float scale = s_scale;
  const bool do_y = (yraw != nullptr && pre != nullptr);
  const float p0 = do_y ? pre[r * 4 + 0] : 0.f;
  const float p1 = do_y ? pre[r * 4 + 1] : 0.f;
  const float p2 = do_y ? pre[r * 4 + 2] : 0.f;
  const float p3 = do_y ? pre[r * 4 + 3] : 0.f;
  ops::bf16* yrow = do_y ? yraw + (size_t)r * kDim : nullptr;
  for (int d = tid; d < kDim; d += 256) {
    const float dval = __ldg(dir + d);
    const float del = __fmul_rn(scale, dval);
    const ops::bf16 n0 = __float2bfloat16_rn(__fsub_rn(__bfloat162float(row[d]), del));
    const ops::bf16 n1 = __float2bfloat16_rn(__fsub_rn(__bfloat162float(row[kDim + d]), del));
    const ops::bf16 n2 = __float2bfloat16_rn(__fsub_rn(__bfloat162float(row[2 * kDim + d]), del));
    const ops::bf16 n3 = __float2bfloat16_rn(__fsub_rn(__bfloat162float(row[3 * kDim + d]), del));
    row[d] = n0;
    row[kDim + d] = n1;
    row[2 * kDim + d] = n2;
    row[3 * kDim + d] = n3;
    if (do_y) {
      float a = __fadd_rn(__fmul_rn(p0, __bfloat162float(n0)), __fmul_rn(p1, __bfloat162float(n1)));
      a = __fadd_rn(a, __fmul_rn(p2, __bfloat162float(n2)));
      a = __fadd_rn(a, __fmul_rn(p3, __bfloat162float(n3)));
      yrow[d] = __float2bfloat16_rn(a);
    }
  }
}

void glp_project_1copy(ops::bf16* sub, int R, const float* dir, float alpha, const ops::StepIn* in_d,
                       cudaStream_t st) {
  if (R <= 0 || dir == nullptr) return;
  k_glp_project_1copy<<<dim3((unsigned)R), dim3(256), 0, st>>>(sub, R, dir, alpha, in_d);
  CUDA_CHECK(cudaGetLastError());
}

void glp_project_4copy(ops::bf16* x, ops::bf16* yraw, const float* pre, int R, const float* dir, float alpha,
                       const ops::StepIn* in_d, cudaStream_t st) {
  if (R <= 0 || dir == nullptr) return;
  k_glp_project_4copy<<<dim3((unsigned)R), dim3(256), 0, st>>>(x, yraw, pre, R, dir, alpha, in_d);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model
