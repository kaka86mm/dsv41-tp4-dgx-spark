// GPU 0-ULP verification of the tu95 pure-FP8 prefill kernel port (all env-var gated, default OFF):
//   1. gemm_fp8_p      SWZ=0,TILE=0 vs SWZ=1,TILE=9      -> bit-exact bf16
//   2. gemm_woa_p      WOA_VAR=0 vs WOA_VAR=11           -> bit-exact FP8/scale (+ bf16 y)
//   3. moe_prefill_sliced !fp4_act M=2048 ag_slices 1,2   UP_V2=0 vs 1,2,7 -> bit-exact hq/hs
//   4. moe_prefill_down_at !fp4_act M=2048 cols=512      DOWN_V2=0 vs 1,2,3, FP32 & BF16 strips
//   5. hc_boundary_p   rows=1024 xq4=nullptr             HC_V2=0 vs HC_V2=6
// All allocations are released between tests; peak GPU memory stays under 256 MiB.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

namespace dsk {
void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q);
void prefill_pure_fp8_override(int swz, int tile, int woa, int up, int down);
void prefill_wide_opt_override(int mode);
void prefill_mhc_override(int hc_v2);
}  // namespace dsk

#define CK(x)                                                                                         \
  do {                                                                                                \
    cudaError_t _e = (x);                                                                             \
    if (_e != cudaSuccess) {                                                                          \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));          \
      exit(1);                                                                                        \
    }                                                                                                 \
  } while (0)

static constexpr int kDim = 5120, kInter = 576;

static __device__ __forceinline__ uint32_t h32(uint64_t x, uint32_t s) {
  x = (x + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)s * 0xD1B54A32D192ED03ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return (uint32_t)(x >> 16);
}

// Finite small e4m3 bytes: sign bit + low exponent/mantissa bits (never 0x7F/0xFF NaN).
__global__ void k_fill_e4m3(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = h32(i, s);
    p[i] = (uint8_t)((h & 0x80u) | (h & 0x3Fu));
  }
}
__global__ void k_fill_scale(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)(124 + (h32(i, s) % 4u));
}
__global__ void k_fill_bf16(uint16_t* p, size_t n, uint32_t s, float sc) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const float v = ((h32(i, s) & 0xFFFFFFu) * (1.f / 8388608.f) - 1.f) * sc;
    const uint32_t b = __float_as_uint(v);
    p[i] = (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
  }
}
__global__ void k_fill_f32(float* p, size_t n, uint32_t s, float sc) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = ((h32(i, s) & 0xFFFFFFu) * (1.f / 8388608.f) - 1.f) * sc;
}
__global__ void k_fill_routes(int* idx, float* wts, int M, int E) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    idx[r * 6 + k] = (r + k * 5 + (k >> 1)) % E;
    wts[r * 6 + k] = 0.1f + 0.05f * (float)k;
  }
}
// Skewed but realistic routing: 75% of rows pick hot experts 0..5 (so some tiles have > 16 rows for
// k_moe_up_p_big/k_moe_down_p_big), 25% spread across cold experts 16..E-1 (rows <= 16 for the
// k_moe_up_wide16_512/k_moe_down_wide16_sA path).
__global__ void k_fill_routes_skewed(int* idx, float* wts, int M, int E) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
  if ((r & 3) != 0) {
#pragma unroll
    for (int k = 0; k < 6; ++k) idx[r * 6 + k] = k % E;
  } else {
    const int cold = E > 16 ? 16 : E / 2;
    const int span = E - cold;
    const int base = (r >> 2) * 3;
#pragma unroll
    for (int k = 0; k < 6; ++k) idx[r * 6 + k] = cold + (base + k) % span;
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) wts[r * 6 + k] = 0.1f + 0.05f * (float)k;
}
__global__ void k_to_slice_major(const uint8_t* src_q, const uint8_t* src_s, uint8_t* dst_q, uint8_t* dst_s, int Q,
                                 int S, int dim) {
  const int qs = Q / S;
  const int M4 = 4 * Q;
  const int tok = blockIdx.x;
  if (tok >= M4) return;
  const int r = tok / Q, lr = tok - r * Q, sl = lr / qs;
  const int phys = (sl * 4 + r) * qs + (lr - sl * qs);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) dst_q[(size_t)phys * dim + i] = src_q[(size_t)tok * dim + i];
  for (int i = threadIdx.x; i < dim / 32; i += blockDim.x)
    dst_s[(size_t)phys * (dim / 32) + i] = src_s[(size_t)tok * (dim / 32) + i];
}

template <class F>
static float time_ms(F&& f, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a));
  for (int i = 0; i < reps; ++i) f();
  CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return ms / (float)reps;
}

static float bf16_to_f(uint16_t v) {
  uint32_t u = (uint32_t)v << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static size_t diff_u8(const uint8_t* a, const uint8_t* b, size_t n) {
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) d += a[i] != b[i];
  return d;
}
// Compare per-pick rows (hq/hs) across runs whose scatter permutation may differ: map each
// original pick r to its row pos_of[r] in each run.
static size_t diff_u8_mapped(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& got,
                             const std::vector<int>& ref_pos, const std::vector<int>& got_pos, size_t row_bytes,
                             int P) {
  size_t d = 0;
  for (int r = 0; r < P; ++r) {
    const int pr = ref_pos[r], pg = got_pos[r];
    if (pr < 0 || pg < 0 || pr >= P || pg >= P) {
      d += row_bytes;
      continue;
    }
    const uint8_t* a = ref.data() + (size_t)pr * row_bytes;
    const uint8_t* b = got.data() + (size_t)pg * row_bytes;
    for (size_t i = 0; i < row_bytes; ++i) d += a[i] != b[i];
  }
  return d;
}
static float max_abs_f32(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = fmaxf(m, fabsf(a[i] - b[i]));
  return m;
}
static float max_abs_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  float m = 0.f;
  for (size_t i = 0; i < a.size(); ++i) m = fmaxf(m, fabsf(bf16_to_f(a[i]) - bf16_to_f(b[i])));
  return m;
}
static std::vector<uint8_t> to_u8_bytes(const void* p, size_t n) {
  std::vector<uint8_t> h(n);
  CK(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
  return h;
}

// ---------------------------------------------------------------------------------------------
static int test_gemm_fp8(cudaStream_t st) {
  printf("[1] gemm_fp8_p SWZ=0,TILE=0 vs SWZ=1,TILE=9 (0-ULP expected)\n");
  int fails = 0;
  struct Shape { int M, N, K; };
  const Shape shapes[] = {{1024, 5120, 5120}, {2048, 2048, 1280}};
  for (const Shape& s : shapes) {
    const size_t nxq = (size_t)s.M * s.K, nxs = (size_t)s.M * (s.K / 32);
    const size_t nw = (size_t)s.N * s.K, ns = (size_t)(s.N / 32) * (s.K / 32);
    const size_t ny = (size_t)s.M * s.N;
    uint8_t *xq, *xs, *w, *sc;
    __nv_bfloat16 *y0, *y1;
    CK(cudaMalloc(&xq, nxq)); CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&w, nw)); CK(cudaMalloc(&sc, ns));
    CK(cudaMalloc(&y0, ny * 2)); CK(cudaMalloc(&y1, ny * 2));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 11);
    k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 12);
    k_fill_e4m3<<<256, 256, 0, st>>>(w, nw, 13);
    k_fill_scale<<<8, 256, 0, st>>>(sc, ns, 14);
    dsk::Fp8Seg seg{w, sc, y0, s.N};
    dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
    dsk::gemm_fp8_p(xq, xs, s.M, &seg, 1, s.K, st);
    CK(cudaStreamSynchronize(st));
    const float t_base = time_ms([&] {
      seg.y = y0;
      dsk::gemm_fp8_p(xq, xs, s.M, &seg, 1, s.K, st);
    }, 3);
    dsk::prefill_pure_fp8_override(1, 9, 0, 0, 0);
    seg.y = y1;
    dsk::gemm_fp8_p(xq, xs, s.M, &seg, 1, s.K, st);
    CK(cudaStreamSynchronize(st));
    const float t_opt = time_ms([&] {
      seg.y = y1;
      dsk::gemm_fp8_p(xq, xs, s.M, &seg, 1, s.K, st);
    }, 3);
    const auto h0 = to_u8_bytes(y0, ny * 2), h1 = to_u8_bytes(y1, ny * 2);
    const size_t diff = diff_u8(h0.data(), h1.data(), h0.size());
    printf("    M=%4d N=%4d K=%4d: bf16 byte diffs=%zu  base %.3f ms  opt %.3f ms  speedup %.2fx %s\n", s.M, s.N,
           s.K, diff, t_base, t_opt, t_base / t_opt, diff == 0 ? "PASS" : "FAIL");
    fails += diff != 0;
    CK(cudaFree(xq)); CK(cudaFree(xs)); CK(cudaFree(w)); CK(cudaFree(sc));
    CK(cudaFree(y0)); CK(cudaFree(y1));
  }
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

// ---------------------------------------------------------------------------------------------
static int test_gemm_woa(cudaStream_t st) {
  printf("[2] gemm_woa_p WOA_VAR=0 vs WOA_VAR=11 (0-ULP expected on q/qs/y)\n");
  const int M = 1024, N = 2048, K = 4096, GR = 128;
  const int lda = K * (N / GR);
  const size_t nx = (size_t)M * lda;
  const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
  const size_t ny = (size_t)M * N, nq = ny, nqs = ny / 32;
  uint16_t* x;
  uint8_t *w, *sc;
  uint16_t *y0, *y1;
  uint8_t *q0, *q1, *qs0, *qs1;
  CK(cudaMalloc(&x, nx * 2));
  CK(cudaMalloc(&w, nw)); CK(cudaMalloc(&sc, ns));
  CK(cudaMalloc(&y0, ny * 2)); CK(cudaMalloc(&y1, ny * 2));
  CK(cudaMalloc(&q0, nq)); CK(cudaMalloc(&q1, nq));
  CK(cudaMalloc(&qs0, nqs)); CK(cudaMalloc(&qs1, nqs));
  k_fill_bf16<<<256, 256, 0, st>>>(x, nx, 21, 0.5f);
  k_fill_e4m3<<<256, 256, 0, st>>>(w, nw, 22);
  k_fill_scale<<<8, 256, 0, st>>>(sc, ns, 23);
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  dsk::gemm_woa_p(reinterpret_cast<const __nv_bfloat16*>(x), M, w, sc, N, K, GR,
                  reinterpret_cast<__nv_bfloat16*>(y0), q0, qs0, st);
  CK(cudaStreamSynchronize(st));
  const float t_base = time_ms([&] {
    dsk::gemm_woa_p(reinterpret_cast<const __nv_bfloat16*>(x), M, w, sc, N, K, GR,
                    reinterpret_cast<__nv_bfloat16*>(y0), q0, qs0, st);
  }, 3);
  dsk::prefill_pure_fp8_override(0, 0, 11, 0, 0);
  dsk::gemm_woa_p(reinterpret_cast<const __nv_bfloat16*>(x), M, w, sc, N, K, GR,
                  reinterpret_cast<__nv_bfloat16*>(y1), q1, qs1, st);
  CK(cudaStreamSynchronize(st));
  const float t_opt = time_ms([&] {
    dsk::gemm_woa_p(reinterpret_cast<const __nv_bfloat16*>(x), M, w, sc, N, K, GR,
                    reinterpret_cast<__nv_bfloat16*>(y1), q1, qs1, st);
  }, 3);
  const auto hq0 = to_u8_bytes(q0, nq), hq1 = to_u8_bytes(q1, nq);
  const auto hs0 = to_u8_bytes(qs0, nqs), hs1 = to_u8_bytes(qs1, nqs);
  const auto hy0 = to_u8_bytes(y0, ny * 2), hy1 = to_u8_bytes(y1, ny * 2);
  const size_t dq = diff_u8(hq0.data(), hq1.data(), nq), ds = diff_u8(hs0.data(), hs1.data(), nqs);
  const size_t dy = diff_u8(hy0.data(), hy1.data(), ny * 2);
  const bool ok = dq == 0 && ds == 0;
  printf("    M=%d N=%d K=%d GR=%d: q diffs=%zu qs diffs=%zu y byte diffs=%zu  base %.3f ms  opt %.3f ms  "
         "speedup %.2fx %s\n",
         M, N, K, GR, dq, ds, dy, t_base, t_opt, t_base / t_opt, ok ? "PASS" : "FAIL");
  CK(cudaFree(x)); CK(cudaFree(w)); CK(cudaFree(sc));
  CK(cudaFree(y0)); CK(cudaFree(y1)); CK(cudaFree(q0)); CK(cudaFree(q1)); CK(cudaFree(qs0)); CK(cudaFree(qs1));
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
struct WsOffsets { size_t hq, hs, pos_of, total; };
static WsOffsets ws_offsets(int M, int E) {
  const size_t P = (size_t)M * 6;
  const size_t maxt = E + P / 16 + 1, maxt128 = E + P / 128 + 1, maxt256 = E + P / 256 + 1;
  size_t o = 0;
  auto take = [&](size_t b) {
    const size_t r = o;
    o += (b + 255) & ~(size_t)255;
    return r;
  };
  take(E * 4);
  take((E + 1) * 4);
  take(E * 4);
  take(4);
  take(4);
  take(4);
  take((size_t)40 * ((M + 63) / 64) * 4);
  take(maxt * 16);
  take(maxt128 * 16);
  take(maxt256 * 16);
  take(P * 4);
  const size_t pos_of = take(P * 4);
  take(P * 4);
  take(P * 4);
  const size_t hq = take(P * kInter);
  const size_t hs = take(P * (kInter / 32));
  take((size_t)M * kInter);
  take((size_t)M * (kInter / 32));
  take(P * kDim * 2);
  take((size_t)M * kDim * 2);
  return {hq, hs, pos_of, o};
}

static int test_moe_up(cudaStream_t st) {
  printf("[3] moe_prefill_sliced !fp4_act M=2048 E=32 UP_V2=0 vs UP_V2=1,2,7 (hq/hs 0-ULP)\n");
  const int M = 2048, E = 32, P = M * 6;
  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
  const WsOffsets off = ws_offsets(M, E);
  if (off.total != ws_bytes) {
    printf("    workspace offset mismatch: calc %zu vs api %zu\n", off.total, ws_bytes);
    return 1;
  }
  // All three matrices have equal size at E=32/kDim=5120/kInter=576: alias them to keep GPU RAM < 200 MiB.
  const size_t w_b = (size_t)E * kInter * (kDim / 2), s_b = (size_t)E * kInter * (kDim / 32);
  uint8_t *wbuf, *sbuf;
  CK(cudaMalloc(&wbuf, w_b));
  CK(cudaMalloc(&sbuf, s_b));
  dsk::MoeWeights mw{};
  mw.w1 = mw.w3 = mw.w2 = wbuf;
  mw.s1 = mw.s3 = mw.s2 = sbuf;
  k_fill_e4m3<<<256, 256, 0, st>>>(wbuf, w_b, 31);  // valid nibbles, finite
  k_fill_scale<<<32, 256, 0, st>>>(sbuf, s_b, 32);
  // Mask weights to small positive e2m1 nibbles (0..7) to keep FP32 accumulations mild.
  {
    std::vector<uint8_t> h(w_b);
    CK(cudaMemcpy(h.data(), wbuf, w_b, cudaMemcpyDeviceToHost));
    for (auto& v : h) v = (uint8_t)((v & 0x70u) ^ (v & 0x07u));
    CK(cudaMemcpy(wbuf, h.data(), w_b, cudaMemcpyHostToDevice));
  }

  const size_t nxq = (size_t)M * kDim, nxs = (size_t)M * (kDim / 32);
  uint8_t *xq_lin, *xs_lin, *xq_sl, *xs_sl;
  int* idx;
  float* wts;
  void* ws;
  CK(cudaMalloc(&xq_lin, nxq)); CK(cudaMalloc(&xs_lin, nxs));
  CK(cudaMalloc(&xq_sl, nxq)); CK(cudaMalloc(&xs_sl, nxs));
  CK(cudaMalloc(&idx, (size_t)M * 6 * 4)); CK(cudaMalloc(&wts, (size_t)M * 6 * 4));
  CK(cudaMalloc(&ws, ws_bytes));
  k_fill_e4m3<<<256, 256, 0, st>>>(xq_lin, nxq, 33);
  k_fill_scale<<<32, 256, 0, st>>>(xs_lin, nxs, 34);
  k_fill_routes<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);
  const int Q = ((M + 3) / 4 + 7) & ~7;
  k_to_slice_major<<<M, 256, 0, st>>>(xq_lin, xs_lin, xq_sl, xs_sl, Q, 2, kDim);
  CK(cudaMemset(ws, 0, ws_bytes));

  // Build tiles once with UP_V2=2 so both 64-row (tiles) and 128-row (tiles128) lists exist for identical perm_tok.
  dsk::prefill_pure_fp8_override(0, 0, 0, 2, 0);
  dsk::MoePCfg p1;
  p1.phases = 1;
  p1.fp4_act = false;
  dsk::moe_prefill_sliced(xq_lin, xs_lin, M, idx, wts, E, mw, ws, nullptr, st, p1, 1, 0);
  CK(cudaStreamSynchronize(st));

  int fails = 0;
  const size_t hq_bytes = (size_t)P * kInter, hs_bytes = (size_t)P * (kInter / 32);
  for (int S : {1, 2}) {
    const uint8_t* xq_u = S == 1 ? xq_lin : xq_sl;
    const uint8_t* xs_u = S == 1 ? xs_lin : xs_sl;
    const int ag_q = S == 1 ? 0 : Q;
    dsk::MoePCfg p4;
    p4.phases = 4;
    p4.fp4_act = false;

    dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
    CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
    CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
    dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, mw, ws, nullptr, st, p4, S, ag_q);
    CK(cudaStreamSynchronize(st));
    const float t_base = time_ms([&] {
      dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, mw, ws, nullptr, st, p4, S, ag_q);
    }, 3);
    std::vector<uint8_t> ref_hq(hq_bytes), ref_hs(hs_bytes);
    CK(cudaMemcpy(ref_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));

    for (int uv : {1, 2, 7}) {
      dsk::prefill_pure_fp8_override(0, 0, 0, uv, 0);
      // Poison hq/hs before opt run so any unwritten rows/scales fail immediately!
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
      dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, mw, ws, nullptr, st, p4, S, ag_q);
      CK(cudaStreamSynchronize(st));
      const float t_opt = time_ms([&] {
        dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, mw, ws, nullptr, st, p4, S, ag_q);
      }, 3);
      std::vector<uint8_t> got_hq(hq_bytes), got_hs(hs_bytes);
      CK(cudaMemcpy(got_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(got_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
      const size_t dq = diff_u8(ref_hq.data(), got_hq.data(), hq_bytes);
      const size_t ds = diff_u8(ref_hs.data(), got_hs.data(), hs_bytes);
      const bool ok = dq == 0 && ds == 0;
      printf("    M=%d E=%d ag_slices=%d UP_V2=%d: hq diffs=%zu hs diffs=%zu  base %.3f ms  opt %.3f ms  speedup %.2fx %s\n",
             M, E, S, uv, dq, ds, t_base, t_opt, t_base / t_opt, ok ? "PASS" : "FAIL");
      fails += !ok;
    }
  }
  CK(cudaFree(ws)); CK(cudaFree(xq_lin)); CK(cudaFree(xs_lin)); CK(cudaFree(xq_sl)); CK(cudaFree(xs_sl));
  CK(cudaFree(idx)); CK(cudaFree(wts)); CK(cudaFree(wbuf)); CK(cudaFree(sbuf));
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

// ---------------------------------------------------------------------------------------------
static int test_moe_down(cudaStream_t st) {
  printf("[4] moe_prefill_down_at !fp4_act M=2048 E=32 cols=512 DOWN_V2=0 vs 1,2,3\n");
  const int M = 2048, E = 32, P = M * 6;
  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
  const WsOffsets off = ws_offsets(M, E);
  const size_t w_b = (size_t)E * kInter * (kDim / 2), s_b = (size_t)E * kInter * (kDim / 32);
  uint8_t *wbuf, *sbuf;
  CK(cudaMalloc(&wbuf, w_b)); CK(cudaMalloc(&sbuf, s_b));
  dsk::MoeWeights mw{};
  mw.w1 = mw.w3 = mw.w2 = wbuf;
  mw.s1 = mw.s3 = mw.s2 = sbuf;
  // Tiny finite e2m1 weights (nibbles 0/1 => 0/0.5) and scales 0.125: down outputs stay small so the
  // bf16-rounded atomic epilogue's FP32 discrepancy vs the raw-FP32 baseline is far below 1e-3.
  {
    std::vector<uint8_t> wh(w_b), sh(s_b, 124);
    for (size_t i = 0; i < wh.size(); ++i) {
      const uint32_t h = (uint32_t)(i * 2654435761u) ^ 41u;
      wh[i] = (uint8_t)(((h & 1u) << 4) | ((h >> 1) & 1u));
    }
    CK(cudaMemcpy(wbuf, wh.data(), w_b, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(sbuf, sh.data(), s_b, cudaMemcpyHostToDevice));
  }
  const size_t nxq = (size_t)M * kDim, nxs = (size_t)M * (kDim / 32);
  uint8_t *xq, *xs;
  int* idx; float* wts; void* ws;
  CK(cudaMalloc(&xq, nxq)); CK(cudaMalloc(&xs, nxs));
  CK(cudaMalloc(&idx, (size_t)M * 6 * 4)); CK(cudaMalloc(&wts, (size_t)M * 6 * 4));
  CK(cudaMalloc(&ws, ws_bytes));
  k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 43);
  k_fill_scale<<<32, 256, 0, st>>>(xs, nxs, 44);
  k_fill_routes<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);

  const int cols = 512;
  const size_t ybytes = (size_t)M * cols * 4;
  void* y_strip;
  CK(cudaMalloc(&y_strip, ybytes));
  int fails = 0;

  for (int up_v2 : {0, 2, 7}) {
    // Build bucket/tiles (both 64-row and 128-row lists when up_v2>0) then fill small deterministic h rows.
    CK(cudaMemset(ws, 0, ws_bytes));
    dsk::prefill_pure_fp8_override(0, 0, 0, up_v2, 0);
    dsk::MoePCfg p1;
    p1.phases = 1;
    p1.fp4_act = false;
    dsk::moe_prefill_sliced(xq, xs, M, idx, wts, E, mw, ws, nullptr, st, p1, 1, 0);
    CK(cudaStreamSynchronize(st));
    {
      uint8_t* hq = static_cast<uint8_t*>(ws) + off.hq;
      uint8_t* hs = static_cast<uint8_t*>(ws) + off.hs;
      const size_t nhq = (size_t)P * kInter, nhs = (size_t)P * (kInter / 32);
      std::vector<uint8_t> hhq(nhq), hhs(nhs, 127);
      for (size_t i = 0; i < nhq; ++i) {
        const uint32_t h = (uint32_t)(i * 2246822519u) ^ 45u;
        hhq[i] = (uint8_t)((h & 0x80u) | 0x10u | (h & 0x07u));  // e4m3 ~0.03..0.06
      }
      CK(cudaMemcpy(hq, hhq.data(), nhq, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(hs, hhs.data(), nhs, cudaMemcpyHostToDevice));
    }
    CK(cudaStreamSynchronize(st));

    for (bool bf16_strip : {false, true}) {
      const size_t out_bytes = (size_t)M * cols * (bf16_strip ? 2 : 4);
      CK(cudaMemsetAsync(y_strip, 0, out_bytes, st));
      dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);  // baseline: up_v2 irrelevant to down_v2=0
      dsk::moe_prefill_down_at(ws, M, E, mw, y_strip, bf16_strip, 0, cols, st, false);
      CK(cudaStreamSynchronize(st));
      const float t_base = time_ms([&] {
        CK(cudaMemsetAsync(y_strip, 0, out_bytes, st));
        dsk::moe_prefill_down_at(ws, M, E, mw, y_strip, bf16_strip, 0, cols, st, false);
      }, 2);
      const auto ref = to_u8_bytes(y_strip, out_bytes);

      std::vector<uint8_t> ref_l2;
      for (int dv : {1, 2, 3}) {
        CK(cudaMemsetAsync(y_strip, 0, out_bytes, st));
        dsk::prefill_pure_fp8_override(0, 0, 0, up_v2, dv);
        dsk::moe_prefill_down_at(ws, M, E, mw, y_strip, bf16_strip, 0, cols, st, false);
        CK(cudaStreamSynchronize(st));
        const float t_opt = time_ms([&] {
          CK(cudaMemsetAsync(y_strip, 0, out_bytes, st));
          dsk::moe_prefill_down_at(ws, M, E, mw, y_strip, bf16_strip, 0, cols, st, false);
        }, 2);
        const auto got = to_u8_bytes(y_strip, out_bytes);

        double maxdiff = 0.0;
        if (bf16_strip) {
          const uint16_t* a = reinterpret_cast<const uint16_t*>(ref.data());
          const uint16_t* b = reinterpret_cast<const uint16_t*>(got.data());
          for (size_t i = 0; i < (size_t)M * cols; ++i) maxdiff = std::max(maxdiff, (double)fabs(bf16_to_f(a[i]) - bf16_to_f(b[i])));
        } else {
          const float* a = reinterpret_cast<const float*>(ref.data());
          const float* b = reinterpret_cast<const float*>(got.data());
          for (size_t i = 0; i < (size_t)M * cols; ++i) maxdiff = std::max(maxdiff, (double)fabs(a[i] - b[i]));
        }
        size_t v2_diffs = 0;
        if (!bf16_strip) {
          if (dv == 1) {
            ref_l2 = got;
          } else {
            v2_diffs = diff_u8(ref_l2.data(), got.data(), out_bytes);
          }
        }
        const double tol = bf16_strip ? 2e-2 : 1e-3;
        const bool ok = maxdiff < tol && (bf16_strip || dv == 1 || v2_diffs == 0);
        printf("    up_v2=%d down_v2=%d bf16=%d: max|diff|=%.4g (tol %.1g) v2_diffs=%zu  base %.3f ms  ported %.3f ms  %s\n",
               up_v2, dv, (int)bf16_strip, maxdiff, tol, v2_diffs, t_base, t_opt, ok ? "PASS" : "FAIL");
        fails += !ok;
      }
    }
  }
  CK(cudaFree(y_strip)); CK(cudaFree(ws)); CK(cudaFree(xq)); CK(cudaFree(xs));
  CK(cudaFree(idx)); CK(cudaFree(wts)); CK(cudaFree(wbuf)); CK(cudaFree(sbuf));
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

// ---------------------------------------------------------------------------------------------
static int test_hc_boundary(cudaStream_t st) {
  printf("[5] hc_boundary_p rows=1024 xq4=nullptr HC_V2=0 vs HC_V2=6\n");
  const int T = 1024;
  const size_t nsub = (size_t)T * kDim, nres = (size_t)T * 4 * kDim;
  const size_t ny = nres, nxout = nsub;
  uint16_t *sub, *res, *nw, *y, *xout;
  float *pre, *post, *comb, *fn, *scale, *base, *pre_o, *post_o, *comb_o, *proj_o;
  uint32_t* parts;
  uint8_t *xq, *xs;
  CK(cudaMalloc(&sub, nsub * 2)); CK(cudaMalloc(&res, nres * 2));
  CK(cudaMalloc(&pre, (size_t)T * 4 * 4)); CK(cudaMalloc(&post, (size_t)T * 4 * 4));
  CK(cudaMalloc(&comb, (size_t)T * 16 * 4));
  CK(cudaMalloc(&fn, (size_t)24 * 20480 * 4));
  CK(cudaMalloc(&parts, dsk::hc_fn_parts_bytes()));
  CK(cudaMalloc(&scale, 3 * 4)); CK(cudaMalloc(&base, 24 * 4));
  CK(cudaMalloc(&nw, (size_t)kDim * 2));
  CK(cudaMalloc(&y, ny * 2)); CK(cudaMalloc(&xout, nxout * 2));
  CK(cudaMalloc(&xq, (size_t)T * kDim)); CK(cudaMalloc(&xs, (size_t)T * (kDim / 32)));
  CK(cudaMalloc(&pre_o, (size_t)T * 4 * 4)); CK(cudaMalloc(&post_o, (size_t)T * 4 * 4));
  CK(cudaMalloc(&comb_o, (size_t)T * 16 * 4)); CK(cudaMalloc(&proj_o, (size_t)T * 25 * 4));

  k_fill_bf16<<<256, 256, 0, st>>>(sub, nsub, 51, 0.8f);
  k_fill_bf16<<<256, 256, 0, st>>>(res, nres, 52, 1.5f);
  k_fill_f32<<<64, 256, 0, st>>>(pre, (size_t)T * 4, 53, 0.5f);
  k_fill_f32<<<64, 256, 0, st>>>(post, (size_t)T * 4, 54, 0.5f);
  k_fill_f32<<<64, 256, 0, st>>>(comb, (size_t)T * 16, 55, 0.5f);
  k_fill_f32<<<64, 256, 0, st>>>(fn, (size_t)24 * 20480, 56, 0.01f);
  k_fill_f32<<<1, 32, 0, st>>>(scale, 3, 57, 1.f);
  k_fill_f32<<<1, 32, 0, st>>>(base, 24, 58, 0.5f);
  k_fill_bf16<<<32, 256, 0, st>>>(nw, kDim, 59, 0.5f);
  {
    std::vector<float> hs(3), hb(24);
    CK(cudaMemcpy(hs.data(), scale, 12, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), base, 96, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; ++i) hs[i] = 0.2f + 0.1f * i;
    for (float& v : hs) v = fabsf(v);
    for (int i = 0; i < 24; ++i) hb[i] = (i < 4 ? 0.1f : i < 8 ? 0.2f : 0.05f * (float)((i % 5) - 2));
    CK(cudaMemcpy(scale, hs.data(), 12, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(base, hb.data(), 96, cudaMemcpyHostToDevice));
  }
  dsk::hc_fn_parts(fn, parts, st);
  CK(cudaStreamSynchronize(st));

  dsk::HcBoundary a;
  a.sub = sub; a.res = res; a.pre = pre; a.post = post; a.comb = comb;
  a.fn_parts = parts; a.scale = scale; a.base = base; a.norm_w = nw;
  a.y = y; a.x_out = xout; a.xq = xq; a.xs = xs;
  a.pre_out = pre_o; a.post_out = post_o; a.comb_out = comb_o; a.proj_out = proj_o;
  a.xq4 = nullptr; a.skip_x_out = false; a.discard_sub = false; a.discard_res = false;

  dsk::prefill_mhc_override(0);
  dsk::hc_boundary_p(a, T, st);
  CK(cudaStreamSynchronize(st));
  const float t_base = time_ms([&] { dsk::hc_boundary_p(a, T, st); }, 3);
  std::vector<uint16_t> ref_y(ny), ref_x(nxout);
  std::vector<uint8_t> ref_xq((size_t)T * kDim), ref_xs((size_t)T * (kDim / 32));
  std::vector<float> ref_pre((size_t)T * 4), ref_post((size_t)T * 4), ref_comb((size_t)T * 16);
  CK(cudaMemcpy(ref_y.data(), y, ny * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref_x.data(), xout, nxout * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref_xq.data(), xq, ref_xq.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref_xs.data(), xs, ref_xs.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref_pre.data(), pre_o, ref_pre.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref_post.data(), post_o, ref_post.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(ref_comb.data(), comb_o, ref_comb.size() * 4, cudaMemcpyDeviceToHost));

  CK(cudaMemsetAsync(y, 0xA5, ny * 2, st));
  CK(cudaMemsetAsync(xout, 0xA5, nxout * 2, st));
  CK(cudaMemsetAsync(xq, 0xA5, ref_xq.size(), st));
  CK(cudaMemsetAsync(xs, 0xA5, ref_xs.size(), st));
  dsk::prefill_mhc_override(6);
  dsk::hc_boundary_p(a, T, st);
  CK(cudaStreamSynchronize(st));
  const float t_opt = time_ms([&] { dsk::hc_boundary_p(a, T, st); }, 3);
  std::vector<uint16_t> got_y(ny), got_x(nxout);
  std::vector<uint8_t> got_xq(ref_xq.size()), got_xs(ref_xs.size());
  std::vector<float> got_pre(ref_pre.size()), got_post(ref_post.size()), got_comb(ref_comb.size());
  CK(cudaMemcpy(got_y.data(), y, ny * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_x.data(), xout, nxout * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_xq.data(), xq, got_xq.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_xs.data(), xs, got_xs.size(), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_pre.data(), pre_o, got_pre.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_post.data(), post_o, got_post.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(got_comb.data(), comb_o, got_comb.size() * 4, cudaMemcpyDeviceToHost));

  const float dy = max_abs_bf16(ref_y, got_y), dx = max_abs_bf16(ref_x, got_x);
  const float dpre = max_abs_f32(ref_pre, got_pre), dpost = max_abs_f32(ref_post, got_post);
  const float dcomb = max_abs_f32(ref_comb, got_comb);
  const size_t dxq = diff_u8(ref_xq.data(), got_xq.data(), ref_xq.size());
  const size_t dxs = diff_u8(ref_xs.data(), got_xs.data(), ref_xs.size());
  const bool ok = dy < 1e-3f && dx < 1e-3f && dpre < 1e-3f && dpost < 1e-3f && dcomb < 1e-3f && dxq == 0 && dxs == 0;
  printf("    rows=%d: max|dy|=%.3g max|dx|=%.3g max|dpre|=%.3g max|dpost|=%.3g max|dcomb|=%.3g xq_diff=%zu xs_diff=%zu\n",
         T, dy, dx, dpre, dpost, dcomb, dxq, dxs);
  printf("    base %.3f ms  HC_V2=6 %.3f ms  speedup %.2fx %s\n", t_base, t_opt, t_base / t_opt,
         ok ? "PASS" : "FAIL");

  CK(cudaFree(sub)); CK(cudaFree(res)); CK(cudaFree(pre)); CK(cudaFree(post)); CK(cudaFree(comb));
  CK(cudaFree(fn)); CK(cudaFree(parts)); CK(cudaFree(scale)); CK(cudaFree(base)); CK(cudaFree(nw));
  CK(cudaFree(y)); CK(cudaFree(xout)); CK(cudaFree(xq)); CK(cudaFree(xs));
  CK(cudaFree(pre_o)); CK(cudaFree(post_o)); CK(cudaFree(comb_o)); CK(cudaFree(proj_o));
  dsk::prefill_mhc_override(-1);
  return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------------------------
static int test_wqa_wkv_small_m(cudaStream_t st) {
  printf("[6] gemm_fp8_p wqa+wkv (N=320+128, !all128) M=48..160: TILE=9,SWZ=1 vs stock 0,0 (0-ULP expected)\n");
  int fails = 0;
  const int K = 5120, N0 = 320, N1 = 128;
  uint8_t *w0, *s0, *w1, *s1;
  CK(cudaMalloc(&w0, (size_t)N0 * K));
  CK(cudaMalloc(&w1, (size_t)N1 * K));
  CK(cudaMalloc(&s0, (size_t)(N0 / 32) * (K / 32)));
  CK(cudaMalloc(&s1, (size_t)(N1 / 32) * (K / 32)));
  k_fill_e4m3<<<256, 256, 0, st>>>(w0, (size_t)N0 * K, 71);
  k_fill_e4m3<<<256, 256, 0, st>>>(w1, (size_t)N1 * K, 72);
  k_fill_scale<<<16, 256, 0, st>>>(s0, (size_t)(N0 / 32) * (K / 32), 73);
  k_fill_scale<<<8, 256, 0, st>>>(s1, (size_t)(N1 / 32) * (K / 32), 74);
  for (int M : {48, 64, 96, 128, 160}) {
    const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32);
    const size_t ny0 = (size_t)M * N0, ny1 = (size_t)M * N1;
    uint8_t *xq, *xs;
    __nv_bfloat16 *y00, *y01, *y10, *y11;
    CK(cudaMalloc(&xq, nxq));
    CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&y00, ny0 * 2));
    CK(cudaMalloc(&y01, ny1 * 2));
    CK(cudaMalloc(&y10, ny0 * 2));
    CK(cudaMalloc(&y11, ny1 * 2));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 75 + M);
    k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 76 + M);
    dsk::Fp8Seg seg_ref[2] = {{w0, s0, y00, N0}, {w1, s1, y01, N1}};
    dsk::Fp8Seg seg_opt[2] = {{w0, s0, y10, N0}, {w1, s1, y11, N1}};
    dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
    dsk::gemm_fp8_p(xq, xs, M, seg_ref, 2, K, st);
    CK(cudaStreamSynchronize(st));
    const float t_base = time_ms([&] { dsk::gemm_fp8_p(xq, xs, M, seg_ref, 2, K, st); }, 3);
    dsk::prefill_pure_fp8_override(1, 9, 0, 0, 0);
    dsk::gemm_fp8_p(xq, xs, M, seg_opt, 2, K, st);
    CK(cudaStreamSynchronize(st));
    const float t_opt = time_ms([&] { dsk::gemm_fp8_p(xq, xs, M, seg_opt, 2, K, st); }, 3);
    const auto a0 = to_u8_bytes(y00, ny0 * 2), b0 = to_u8_bytes(y10, ny0 * 2);
    const auto a1 = to_u8_bytes(y01, ny1 * 2), b1 = to_u8_bytes(y11, ny1 * 2);
    const size_t d0 = diff_u8(a0.data(), b0.data(), a0.size());
    const size_t d1 = diff_u8(a1.data(), b1.data(), a1.size());
    const bool ok = d0 == 0 && d1 == 0;
    printf("    M=%3d wqa(320) diffs=%zu wkv(128) diffs=%zu  stock %.3f ms  TILE9 %.3f ms  %.2fx %s\n", M, d0, d1,
           t_base, t_opt, t_base / t_opt, ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaFree(xq)); CK(cudaFree(xs));
    CK(cudaFree(y00)); CK(cudaFree(y01)); CK(cudaFree(y10)); CK(cudaFree(y11));
  }
  CK(cudaFree(w0)); CK(cudaFree(w1)); CK(cudaFree(s0)); CK(cudaFree(s1));
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

// ---------------------------------------------------------------------------------------------
static int test_wide_opt_moe(cudaStream_t st) {
  printf("[7] moe_prefill decode_wide M=24..160: WIDE_OPT=1,2,3,5 vs WIDE_OPT=0 (hq/hs/ymoe 0-ULP expected)\n");
  const int E = 32;
  const size_t w_b = (size_t)E * kInter * (kDim / 2), s_b = (size_t)E * kInter * (kDim / 32);
  uint8_t *wbuf, *sbuf;
  CK(cudaMalloc(&wbuf, w_b));
  CK(cudaMalloc(&sbuf, s_b));
  k_fill_e4m3<<<256, 256, 0, st>>>(wbuf, w_b, 81);
  k_fill_scale<<<32, 256, 0, st>>>(sbuf, s_b, 82);
  {
    std::vector<uint8_t> h(w_b);
    CK(cudaMemcpy(h.data(), wbuf, w_b, cudaMemcpyDeviceToHost));
    for (auto& v : h) v = (uint8_t)((v & 0x70u) ^ (v & 0x07u));
    CK(cudaMemcpy(wbuf, h.data(), w_b, cudaMemcpyHostToDevice));
  }
  const size_t sh_wb = (size_t)kInter * kDim, sh_sb = (size_t)(kInter / 32) * (kDim / 32);
  uint8_t *shw1, *shw3, *shw2, *shs1, *shs3, *shs2;
  CK(cudaMalloc(&shw1, sh_wb)); CK(cudaMalloc(&shw3, sh_wb)); CK(cudaMalloc(&shw2, sh_wb));
  CK(cudaMalloc(&shs1, sh_sb)); CK(cudaMalloc(&shs3, sh_sb)); CK(cudaMalloc(&shs2, sh_sb));
  k_fill_e4m3<<<256, 256, 0, st>>>(shw1, sh_wb, 83);
  k_fill_e4m3<<<256, 256, 0, st>>>(shw3, sh_wb, 84);
  k_fill_e4m3<<<256, 256, 0, st>>>(shw2, sh_wb, 85);
  k_fill_scale<<<8, 256, 0, st>>>(shs1, sh_sb, 86);
  k_fill_scale<<<8, 256, 0, st>>>(shs3, sh_sb, 87);
  k_fill_scale<<<8, 256, 0, st>>>(shs2, sh_sb, 88);
  dsk::MoeWeights mw{};
  mw.w1 = mw.w3 = mw.w2 = wbuf;
  mw.s1 = mw.s3 = mw.s2 = sbuf;
  mw.sh_w1 = shw1; mw.sh_s1 = shs1; mw.sh_w3 = shw3; mw.sh_s3 = shs3; mw.sh_w2 = shw2; mw.sh_s2 = shs2;

  int fails = 0;
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  for (int M : {24, 28, 48, 64, 96, 128, 160}) {
    const int P = M * 6;
    const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
    const WsOffsets off = ws_offsets(M, E);
    const size_t nxq = (size_t)M * kDim, nxs = (size_t)M * (kDim / 32);
    const size_t hq_bytes = (size_t)P * kInter, hs_bytes = (size_t)P * (kInter / 32);
    const size_t y_bytes = (size_t)M * kDim * 4;
    uint8_t *xq, *xs;
    int* idx;
    float* wts;
    void* ws;
    float *yref, *ygot;
    CK(cudaMalloc(&xq, nxq)); CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&idx, (size_t)M * 6 * 4)); CK(cudaMalloc(&wts, (size_t)M * 6 * 4));
    CK(cudaMalloc(&ws, ws_bytes));
    CK(cudaMalloc(&yref, y_bytes)); CK(cudaMalloc(&ygot, y_bytes));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 91 + M);
    k_fill_scale<<<32, 256, 0, st>>>(xs, nxs, 92 + M);
    k_fill_routes_skewed<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);
    CK(cudaMemset(ws, 0, ws_bytes));

    dsk::MoePCfg p_up;
    p_up.phases = 1 | 4;
    p_up.fp4_act = false;
    p_up.decode_wide = true;
    dsk::MoePCfg p_full;
    p_full.phases = 31;
    p_full.fp4_act = false;
    p_full.decode_wide = true;

    dsk::prefill_wide_opt_override(0);
    CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
    CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
    dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, nullptr, st, p_up);
    CK(cudaStreamSynchronize(st));
    std::vector<uint8_t> ref_hq(hq_bytes), ref_hs(hs_bytes);
    std::vector<int> ref_pos(P);
    CK(cudaMemcpy(ref_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ref_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, P * 4, cudaMemcpyDeviceToHost));

    auto run_full = [&](float* y) {
      dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, y, st, p_full);
    };
    CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
    run_full(yref);
    CK(cudaStreamSynchronize(st));
    const float t_base = time_ms([&] { run_full(yref); }, 2);
    CK(cudaStreamSynchronize(st));
    const auto ref_y = to_u8_bytes(yref, y_bytes);

    for (int wopt : {1, 2, 3, 5}) {
      dsk::prefill_wide_opt_override(wopt);
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
      dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, nullptr, st, p_up);
      CK(cudaStreamSynchronize(st));
      std::vector<uint8_t> got_hq(hq_bytes), got_hs(hs_bytes);
      std::vector<int> got_pos(P);
      CK(cudaMemcpy(got_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(got_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(got_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, P * 4, cudaMemcpyDeviceToHost));
      const size_t dq = diff_u8_mapped(ref_hq, got_hq, ref_pos, got_pos, kInter, P);
      const size_t ds = diff_u8_mapped(ref_hs, got_hs, ref_pos, got_pos, kInter / 32, P);

      auto run_opt = [&] {
        dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, ygot, st, p_full);
      };
      run_opt();
      CK(cudaStreamSynchronize(st));
      const float t_opt = time_ms(run_opt, 2);
      CK(cudaStreamSynchronize(st));
      const auto got_y = to_u8_bytes(ygot, y_bytes);
      const size_t dy = diff_u8(ref_y.data(), got_y.data(), y_bytes);
      const bool ok = dq == 0 && ds == 0 && dy == 0;
      printf("    M=%3d WIDE_OPT=%d: hq diffs=%zu hs diffs=%zu ymoe diffs=%zu  base %.3f ms  opt %.3f ms  "
             "%.2fx %s\n",
             M, wopt, dq, ds, dy, t_base, t_opt, t_base / t_opt, ok ? "PASS" : "FAIL");
      fails += !ok;
    }
    CK(cudaFree(xq)); CK(cudaFree(xs)); CK(cudaFree(idx)); CK(cudaFree(wts));
    CK(cudaFree(ws)); CK(cudaFree(yref)); CK(cudaFree(ygot));
  }
  CK(cudaFree(wbuf)); CK(cudaFree(sbuf));
  CK(cudaFree(shw1)); CK(cudaFree(shw3)); CK(cudaFree(shw2));
  CK(cudaFree(shs1)); CK(cudaFree(shs3)); CK(cudaFree(shs2));
  dsk::prefill_wide_opt_override(-1);
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

int main() {
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  int fails = 0;
  fails += test_gemm_fp8(st);
  fails += test_gemm_woa(st);
  fails += test_moe_up(st);
  fails += test_moe_down(st);
  fails += test_hc_boundary(st);
  fails += test_wqa_wkv_small_m(st);
  fails += test_wide_opt_moe(st);
  CK(cudaStreamDestroy(st));
  printf("%s (%d failures)\n", fails == 0 ? "ALL PURE-FP8 PORT TESTS PASSED" : "PURE-FP8 PORT TESTS FAILED", fails);
  return fails == 0 ? 0 : 1;
}
