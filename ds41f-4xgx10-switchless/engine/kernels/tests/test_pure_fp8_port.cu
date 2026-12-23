// GPU 0-ULP verification of the tu95 pure-FP8 prefill kernel port (all env-var gated, default OFF):
//   1. gemm_fp8_p      SWZ=0,TILE=0 vs SWZ=1,TILE=9      -> bit-exact bf16
//   2. gemm_woa_p      WOA_VAR=0 vs WOA_VAR=11           -> bit-exact FP8/scale (+ bf16 y)
//   3. moe_prefill_sliced !fp4_act M=2048 ag_slices 1,2   UP_V2=0 vs 1,2,7 -> bit-exact hq/hs
//   4. moe_prefill_down_at !fp4_act M=2048 cols=512      DOWN_V2=0 vs 1,2,3, FP32 & BF16 strips
//   5. hc_boundary_p   rows=1024 xq4=nullptr             HC_V2=0 vs HC_V2=6
// Tests 1-8 release all allocations between cases (peak < 256 MiB); test 10 (rows=4096 mHC parity) peaks ~0.7 GiB.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/dsk.h"
#include "kernels/cublaslt_fp8.h"
#include "kernels/prefill_attn.h"
#include "comm/ring.h"

namespace dsk {
void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q);
void prefill_pure_fp8_override(int swz, int tile, int woa, int up, int down);
void prefill_wide_opt_override(int mode);
void prefill_mhc_override(int hc_v2);
void prefill_up_pipe_min_m_override(int min_m);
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
// Wave 3A routing: a few hot experts get hundreds of picks (> 256) while many cold experts get ~40
// picks each (10..80), so the P43A work queue interleaves hot multi-tile and cold single-tile experts.
__global__ void k_fill_routes_wave3a(int* idx, float* wts, int M, int E) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
  const int hot = E >= 8 ? 4 : (E >= 2 ? E / 2 : 1);
  const int cold = E - hot;
  const long long total = (long long)M * 6;
  long long cold_total = cold > 0 ? (long long)cold * 40 : 0;
  if (cold_total > total / 2) cold_total = total / 2;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const long long i = (long long)r * 6 + k;
    const long long c0 = (i * cold_total) / total;
    const long long c1 = ((i + 1) * cold_total) / total;
    const bool is_cold = cold > 0 && c1 != c0;
    const int e = is_cold ? hot + (int)(c0 % cold) : (int)((i - c0) % hot);
    idx[r * 6 + k] = e;
    wts[r * 6 + k] = 0.1f + 0.05f * (float)k;
  }
}
// Realistic 1-bit ScaleCode weight scales: ~99% in {124, 125} + ~1% outlier 127 so both code & raw paths run.
__global__ void k_fill_scale_cs_realistic(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = h32(i, s);
    p[i] = ((h & 0xFFFu) == 0u) ? (uint8_t)127 : (uint8_t)(124 + (h & 1u));
  }
}
// Small finite signed e2m1 nibbles (0..7 and 8..15) for wave 3A MoE up weight tests.
__global__ void k_fill_e2m1_small(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = h32(i, s);
    p[i] = (uint8_t)((h & 0x77u) | ((h >> 8) & 0x88u));
  }
}
// Realistic 1-bit ScaleCode scales with a chosen base: ~99% in {base, base + 1}, ~0.02% outlier
// base + 3 (forces a raw fallback group). Distinct bases give distinct scale-code tables.
__global__ void k_fill_scale_cs_pair(uint8_t* p, size_t n, uint32_t s, uint32_t base) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = h32(i, s);
    p[i] = ((h & 0xFFFu) == 0u) ? (uint8_t)(base + 3u) : (uint8_t)(base + (h & 1u));
  }
}

// Edge-case routing for Wave 5B: mode 0 gives expert 0 exactly 96 picks and expert 1 exactly 97
// picks (the hot/cold c > 96 boundary), all other experts empty and the rest -1; mode 1 routes
// every pick to -1 (up_nwork == 0).
__global__ void k_fill_routes_edge(int* idx, float* wts, int M, int E, int mode) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    const long long i = (long long)r * 6 + k;
    int e = -1;
    if (mode == 0) {
      if (i < 96)
        e = 0;
      else if (i < 96 + 97)
        e = 1;
    }
    idx[i] = e;
    wts[i] = e >= 0 ? 0.1f + 0.05f * (float)k : 0.f;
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
// DSpark-like skewed top-3 routing (E=128): picks 0..2 are distinct experts in [0, E) with positive weights.
// skip=0: picks 3..5 duplicate picks 0..2 with w=0 (legacy zdup=1).
// skip=1: picks 3..5 are idx=-1, w=0 (new zdup=2, skipped by moe_prefill).
__global__ void k_fill_routes_dspark(int* idx, float* wts, int M, int E, int skip) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
  int e0, e1, e2;
  if ((r & 3) != 0) {
    e0 = r % 4;
    e1 = (r * 3 + 1) % 16;
    e2 = (r * 5 + 7) % 16;
  } else {
    const int base = (r >> 2) * 3;
    e0 = 16 + base % (E - 16);
    e1 = 16 + (base + 1) % (E - 16);
    e2 = 16 + (base + 2) % (E - 16);
  }
  if (e1 == e0) e1 = (e1 + 1) % E;
  if (e2 == e0 || e2 == e1) e2 = (e2 + 2) % E;
  if (e2 == e0 || e2 == e1) e2 = (e2 + 1) % E;
  const int e[3] = {e0, e1, e2};
  const float w[3] = {0.5f + 0.01f * (float)(r % 7), 0.3f + 0.01f * (float)((r * 3) % 5),
                      0.2f + 0.01f * (float)((r * 7) % 3)};
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    idx[r * 6 + k] = e[k];
    wts[r * 6 + k] = w[k];
  }
#pragma unroll
  for (int k = 3; k < 6; ++k) {
    idx[r * 6 + k] = skip ? -1 : e[k - 3];
    wts[r * 6 + k] = 0.f;
  }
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
    if (pr < 0 && pg < 0) continue;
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

template <class F>
static float time_ms_cold(F&& f, uint8_t* flush, size_t flush_bytes, cudaStream_t st, int reps) {
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  float total = 0.f;
  for (int i = 0; i < reps; ++i) {
    CK(cudaMemsetAsync(flush, 0x5A, flush_bytes, st));
    CK(cudaEventRecord(a, st));
    f();
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, a, b));
    total += ms;
  }
  CK(cudaEventDestroy(a));
  CK(cudaEventDestroy(b));
  return total / (float)reps;
}

static int bf16_ulp_diff(uint16_t a, uint16_t b) {
  const int ia = (a & 0x8000u) ? -(int)(a & 0x7fffu) : (int)(a & 0x7fffu);
  const int ib = (b & 0x8000u) ? -(int)(b & 0x7fffu) : (int)(b & 0x7fffu);
  const int d = ia - ib;
  return d < 0 ? -d : d;
}

static uint16_t f32_to_bf16_rn_host(float f) {
  uint32_t b;
  memcpy(&b, &f, sizeof(b));
  const uint32_t lsb = (b >> 16) & 1u;
  b += 0x7fffu + lsb;
  return (uint16_t)(b >> 16);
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
static int test_gemm_fp8_m192(cudaStream_t st) {
  printf("[1b] gemm_fp8_p M=192 N=5120 K=2048 TILE=9 (M-padding fix) vs TILE=0 (0-ULP expected)\n");
  const int M = 192, N = 5120, K = 2048;
  const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32);
  const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
  const size_t ny = (size_t)M * N;
  uint8_t *xq, *xs, *w, *sc;
  __nv_bfloat16 *y0, *y1;
  CK(cudaMalloc(&xq, nxq)); CK(cudaMalloc(&xs, nxs));
  CK(cudaMalloc(&w, nw)); CK(cudaMalloc(&sc, ns));
  CK(cudaMalloc(&y0, ny * 2)); CK(cudaMalloc(&y1, ny * 2));
  k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 15);
  k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 16);
  k_fill_e4m3<<<256, 256, 0, st>>>(w, nw, 17);
  k_fill_scale<<<8, 256, 0, st>>>(sc, ns, 18);
  dsk::Fp8Seg seg{w, sc, y0, N};
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  dsk::gemm_fp8_p(xq, xs, M, &seg, 1, K, st);
  CK(cudaStreamSynchronize(st));
  dsk::prefill_pure_fp8_override(0, 9, 0, 0, 0);
  seg.y = y1;
  dsk::gemm_fp8_p(xq, xs, M, &seg, 1, K, st);
  CK(cudaStreamSynchronize(st));
  const auto h0 = to_u8_bytes(y0, ny * 2), h1 = to_u8_bytes(y1, ny * 2);
  const size_t diff = diff_u8(h0.data(), h1.data(), h0.size());
  printf("    M=%d N=%d K=%d TILE=9 vs TILE=0: bf16 byte diffs=%zu %s\n", M, N, K, diff,
         diff == 0 ? "PASS" : "FAIL");
  CK(cudaFree(xq)); CK(cudaFree(xs)); CK(cudaFree(w)); CK(cudaFree(sc));
  CK(cudaFree(y0)); CK(cudaFree(y1));
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return diff == 0 ? 0 : 1;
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
  const size_t max_upw = 3u * ((size_t)E + P / 96u + 1u);
  take(4);
  take(4);
  take(max_upw * 16);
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
  // ScaleCode (CS=true) copy of the routed weights for coverage of the 1-bit scale path.
  const size_t nc13 = dsk::scale_code_words(E, kInter, kDim / 32), nc2 = dsk::scale_code_words(E, kDim, kInter / 32);
  uint32_t* code;
  CK(cudaMalloc(&code, (2 * nc13 + nc2) * sizeof(uint32_t)));
  int cbase1 = 0, cbase3 = 0, cbase2 = 0;
  dsk::scale_code(sbuf, E, kInter, kDim / 32, code, &cbase1, st);
  dsk::scale_code(sbuf, E, kInter, kDim / 32, code + nc13, &cbase3, st);
  dsk::scale_code(sbuf, E, kDim, kInter / 32, code + 2 * nc13, &cbase2, st);
  dsk::MoeWeights mw_cs = mw;
  mw_cs.c1 = {code, (uint32_t)cbase1 * 0x01010101u};
  mw_cs.c3 = {code + nc13, (uint32_t)cbase3 * 0x01010101u};
  mw_cs.c2 = {code + 2 * nc13, (uint32_t)cbase2 * 0x01010101u};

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
  // WIDE_OPT=13 (bits 0|2|3) with tile_rows=16: wide16 up with TR=16 (zero overflow tiles, no up_p_big)
  // + down_p16 (4 CTAs/SM) across R=17..384, vs WIDE_OPT=0 tile_rows=64 baseline (0-ULP expected).
  printf("    WIDE_OPT=13 tile_rows=16 M=24..384 vs WIDE_OPT=0 tile_rows=64 (hq/hs/ymoe 0-ULP expected)\n");
  for (int M : {24, 96, 192, 384}) {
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
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 191 + M);
    k_fill_scale<<<32, 256, 0, st>>>(xs, nxs, 192 + M);
    k_fill_routes_skewed<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);
    CK(cudaMemset(ws, 0, ws_bytes));

    dsk::MoePCfg p_up;
    p_up.phases = 1 | 4;
    p_up.fp4_act = false;
    p_up.decode_wide = true;
    p_up.tile_rows = 64;
    dsk::MoePCfg p_full;
    p_full.phases = 31;
    p_full.fp4_act = false;
    p_full.decode_wide = true;
    p_full.tile_rows = 64;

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

    auto run_base_full = [&] {
      dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, yref, st, p_full);
    };
    CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
    run_base_full();
    CK(cudaStreamSynchronize(st));
    const float t_base = time_ms(run_base_full, 2);
    CK(cudaStreamSynchronize(st));
    const auto ref_y = to_u8_bytes(yref, y_bytes);

    dsk::prefill_wide_opt_override(13);
    p_up.tile_rows = 16;
    p_full.tile_rows = 16;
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

    auto run_opt_full = [&] {
      dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, ygot, st, p_full);
    };
    run_opt_full();
    CK(cudaStreamSynchronize(st));
    const float t_opt = time_ms(run_opt_full, 2);
    CK(cudaStreamSynchronize(st));
    const auto got_y = to_u8_bytes(ygot, y_bytes);
    const size_t dy = diff_u8(ref_y.data(), got_y.data(), y_bytes);
    const bool ok = dq == 0 && ds == 0 && dy == 0;
    printf("    M=%3d WIDE_OPT=13 tile_rows=16: hq diffs=%zu hs diffs=%zu ymoe diffs=%zu  base %.3f ms  opt %.3f ms  "
           "%.2fx %s\n",
           M, dq, ds, dy, t_base, t_opt, t_base / t_opt, ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaFree(xq)); CK(cudaFree(xs)); CK(cudaFree(idx)); CK(cudaFree(wts));
    CK(cudaFree(ws)); CK(cudaFree(yref)); CK(cudaFree(ygot));
  }
  // WIDE_OPT=29 (down_p16_v2) and 61 (up_wide16_256 + down_p16_v2), M=24..384, tile_rows=16,
  // both 1-strip (ncb=40) and 4-strip (4 x 10 cb), raw scales and ScaleCode (CS=true), 0-ULP vs
  // WIDE_OPT=0 tile_rows=64 baseline.
  printf("    WIDE_OPT=29,61 tile_rows=16 M=24..384 (1-strip & 4-strip, raw & ScaleCode) vs WIDE_OPT=0 tile_rows=64\n");
  for (int M : {24, 96, 192, 384}) {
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
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 193 + M);
    k_fill_scale<<<32, 256, 0, st>>>(xs, nxs, 194 + M);
    k_fill_routes_skewed<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);

    for (bool use_cs : {false, true}) {
      const dsk::MoeWeights& wcur = use_cs ? mw_cs : mw;
      dsk::MoePCfg p_up_base;
      p_up_base.phases = 1 | 4;
      p_up_base.fp4_act = false;
      p_up_base.decode_wide = true;
      p_up_base.tile_rows = 64;
      dsk::MoePCfg p_full_base = p_up_base;
      p_full_base.phases = 31;
      CK(cudaMemset(ws, 0, ws_bytes));
      dsk::prefill_wide_opt_override(0);
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
      dsk::moe_prefill(xq, xs, M, idx, wts, E, wcur, ws, nullptr, st, p_up_base);
      CK(cudaStreamSynchronize(st));
      std::vector<uint8_t> ref_hq(hq_bytes), ref_hs(hs_bytes);
      std::vector<int> ref_pos(P);
      CK(cudaMemcpy(ref_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ref_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ref_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, P * 4, cudaMemcpyDeviceToHost));
      CK(cudaMemset(ws, 0, ws_bytes));
      dsk::moe_prefill(xq, xs, M, idx, wts, E, wcur, ws, yref, st, p_full_base);
      CK(cudaStreamSynchronize(st));
      const auto ref_y = to_u8_bytes(yref, y_bytes);

      for (int wopt : {29, 61}) {
        dsk::MoePCfg p_up = p_up_base;
        p_up.tile_rows = 16;
        dsk::MoePCfg p_full = p_full_base;
        p_full.tile_rows = 16;
        dsk::prefill_wide_opt_override(wopt);
        CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
        CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
        dsk::moe_prefill(xq, xs, M, idx, wts, E, wcur, ws, nullptr, st, p_up);
        CK(cudaStreamSynchronize(st));
        std::vector<uint8_t> got_hq(hq_bytes), got_hs(hs_bytes);
        std::vector<int> got_pos(P);
        CK(cudaMemcpy(got_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(got_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, P * 4, cudaMemcpyDeviceToHost));
        const size_t dq = diff_u8_mapped(ref_hq, got_hq, ref_pos, got_pos, kInter, P);
        const size_t ds = diff_u8_mapped(ref_hs, got_hs, ref_pos, got_pos, kInter / 32, P);

        for (int strips : {1, 4}) {
          CK(cudaMemset(ws, 0, ws_bytes));
          if (strips == 1) {
            dsk::MoePCfg p = p_full;
            p.col0 = 0;
            p.cols = 0;
            dsk::moe_prefill(xq, xs, M, idx, wts, E, wcur, ws, ygot, st, p);
          } else {
            // Match production do_pipe: bucket/shared/up once (1|2|4), then down+combine per strip (8|16)
            // without re-running k_moe_bucket, so cross-strip done counters are actually exercised.
            const int scols = kDim / 4;
            dsk::MoePCfg p_pre = p_full;
            p_pre.phases = 1 | 2 | 4;
            p_pre.col0 = 0;
            p_pre.cols = 0;
            dsk::moe_prefill(xq, xs, M, idx, wts, E, wcur, ws, ygot, st, p_pre);
            dsk::MoePCfg p_dn = p_full;
            p_dn.phases = 8 | 16;
            for (int c = 0; c < 4; ++c) {
              p_dn.col0 = c * scols;
              p_dn.cols = scols;
              dsk::moe_prefill(xq, xs, M, idx, wts, E, wcur, ws, ygot, st, p_dn);
            }
          }
          CK(cudaStreamSynchronize(st));
          const auto got_y = to_u8_bytes(ygot, y_bytes);
          const size_t dy = diff_u8(ref_y.data(), got_y.data(), y_bytes);
          const bool ok = dq == 0 && ds == 0 && dy == 0;
          printf("    M=%3d WIDE_OPT=%2d cs=%d strips=%d tile_rows=16: hq=%zu hs=%zu ymoe=%zu %s\n", M, wopt,
                 (int)use_cs, strips, dq, ds, dy, ok ? "PASS" : "FAIL");
          fails += !ok;
        }
      }
    }
    CK(cudaFree(xq)); CK(cudaFree(xs)); CK(cudaFree(idx)); CK(cudaFree(wts));
    CK(cudaFree(ws)); CK(cudaFree(yref)); CK(cudaFree(ygot));
  }
  CK(cudaFree(wbuf)); CK(cudaFree(sbuf)); CK(cudaFree(code));
  CK(cudaFree(shw1)); CK(cudaFree(shw3)); CK(cudaFree(shw2));
  CK(cudaFree(shs1)); CK(cudaFree(shs3)); CK(cudaFree(shs2));
  dsk::prefill_wide_opt_override(-1);
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

// ---------------------------------------------------------------------------------------------
// DSpark wide-pass duplicate-pick elimination: idx=-1 (zdup=2, DSGB10_DRAFT_SKIP_DUP=1) vs legacy duplicated
// zero-weight picks (zdup=1). E=128, top-3 per row, M=64/160/224/320, tile_rows=16 (WIDE_OPT=13) and
// tile_rows=32 (WIDE_OPT=0): output y must be 0-ULP bit-for-bit identical.
static int test_dspark_skip_dup_moe(cudaStream_t st) {
  printf("[8] DSpark skip-dup moe_prefill E=128 M=64..320: idx=-1 vs duplicated w=0 (0-ULP expected)\n");
  const int E = 128;
  const size_t w_b = (size_t)E * kInter * (kDim / 2), s_b = (size_t)E * kInter * (kDim / 32);
  uint8_t *wbuf, *sbuf;
  CK(cudaMalloc(&wbuf, w_b));
  CK(cudaMalloc(&sbuf, s_b));
  k_fill_e4m3<<<256, 256, 0, st>>>(wbuf, w_b, 181);
  k_fill_scale<<<32, 256, 0, st>>>(sbuf, s_b, 182);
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
  k_fill_e4m3<<<256, 256, 0, st>>>(shw1, sh_wb, 183);
  k_fill_e4m3<<<256, 256, 0, st>>>(shw3, sh_wb, 184);
  k_fill_e4m3<<<256, 256, 0, st>>>(shw2, sh_wb, 185);
  k_fill_scale<<<8, 256, 0, st>>>(shs1, sh_sb, 186);
  k_fill_scale<<<8, 256, 0, st>>>(shs3, sh_sb, 187);
  k_fill_scale<<<8, 256, 0, st>>>(shs2, sh_sb, 188);
  dsk::MoeWeights mw{};
  mw.w1 = mw.w3 = mw.w2 = wbuf;
  mw.s1 = mw.s3 = mw.s2 = sbuf;
  mw.sh_w1 = shw1; mw.sh_s1 = shs1; mw.sh_w3 = shw3; mw.sh_s3 = shs3; mw.sh_w2 = shw2; mw.sh_s2 = shs2;

  int fails = 0;
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  const struct { int tile_rows, wopt; } cfgs[3] = {{16, 13}, {16, 29}, {32, 0}};
  for (const auto& cfg : cfgs) {
    for (int M : {64, 160, 224, 320}) {
      const int P = M * 6;
      const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
      const size_t nxq = (size_t)M * kDim, nxs = (size_t)M * (kDim / 32);
      const size_t y_bytes = (size_t)M * kDim * 4;
      uint8_t *xq, *xs;
      int* idx;
      float* wts;
      void* ws;
      float *ydup, *yskip;
      CK(cudaMalloc(&xq, nxq)); CK(cudaMalloc(&xs, nxs));
      CK(cudaMalloc(&idx, (size_t)P * 4)); CK(cudaMalloc(&wts, (size_t)P * 4));
      CK(cudaMalloc(&ws, ws_bytes));
      CK(cudaMalloc(&ydup, y_bytes)); CK(cudaMalloc(&yskip, y_bytes));
      k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 291 + M);
      k_fill_scale<<<32, 256, 0, st>>>(xs, nxs, 292 + M);

      dsk::MoePCfg p_full;
      p_full.phases = 31;
      p_full.fp4_act = false;
      p_full.decode_wide = true;
      p_full.tile_rows = cfg.tile_rows;
      dsk::prefill_wide_opt_override(cfg.wopt);

      // Run A (legacy zdup=1): picks 3..5 duplicate picks 0..2 with weight 0.
      k_fill_routes_dspark<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E, 0);
      CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
      auto run_dup = [&] { dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, ydup, st, p_full); };
      run_dup();
      CK(cudaStreamSynchronize(st));
      const float t_dup = time_ms(run_dup, 3);
      CK(cudaStreamSynchronize(st));
      const auto dup_y = to_u8_bytes(ydup, y_bytes);

      // Run B (new zdup=2): picks 3..5 are idx=-1, wts=0 (skipped).
      k_fill_routes_dspark<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E, 1);
      CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
      auto run_skip = [&] { dsk::moe_prefill(xq, xs, M, idx, wts, E, mw, ws, yskip, st, p_full); };
      run_skip();
      CK(cudaStreamSynchronize(st));
      const float t_skip = time_ms(run_skip, 3);
      CK(cudaStreamSynchronize(st));
      const auto skip_y = to_u8_bytes(yskip, y_bytes);
      const size_t dy = diff_u8(dup_y.data(), skip_y.data(), y_bytes);
      const bool ok = dy == 0;
      printf("    M=%3d tile_rows=%2d WIDE_OPT=%2d: y diffs=%zu (fp32 bytes %zu)  dup %.3f ms  skip %.3f ms  "
             "%.2fx %s\n",
             M, cfg.tile_rows, cfg.wopt, dy, y_bytes, t_dup, t_skip, t_dup / t_skip, ok ? "PASS" : "FAIL");
      fails += !ok;
      CK(cudaFree(xq)); CK(cudaFree(xs)); CK(cudaFree(idx)); CK(cudaFree(wts));
      CK(cudaFree(ws)); CK(cudaFree(ydup)); CK(cudaFree(yskip));
    }
  }
  CK(cudaFree(wbuf)); CK(cudaFree(sbuf));
  CK(cudaFree(shw1)); CK(cudaFree(shw3)); CK(cudaFree(shw2));
  CK(cudaFree(shs1)); CK(cudaFree(shs3)); CK(cudaFree(shs2));
  dsk::prefill_wide_opt_override(-1);
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

// ---------------------------------------------------------------------------------------------
// Phase-1 Track 1: dynamic cuBLASLt VEC32_UE8M0 MXFP8 GEMM parity + untile round-trip
static int test_cublaslt_mxfp8_parity(cudaStream_t st) {
  setenv("DSGB10_PF_CUBLASLT", "1", 1);
  printf("[9] cublaslt mxfp8 parity + untile round-trip (libcublasLt %zu, available=%d)\n",
         dsk::cublaslt_fp8_version(), (int)dsk::cublaslt_fp8_available());
  int fails = 0;
  // untile_fp8_l1_to_rm is the exact byte inverse of tile_fp8.
  {
    const int N = 1280, K = 5120;
    const size_t nw = (size_t)N * K;
    uint8_t *src, *tiled, *back;
    CK(cudaMalloc(&src, nw));
    CK(cudaMalloc(&tiled, nw));
    CK(cudaMalloc(&back, nw));
    k_fill_e4m3<<<256, 256, 0, st>>>(src, nw, 901);
    dsk::tile_fp8(src, tiled, N, K, st);
    dsk::untile_fp8_l1_to_rm(tiled, back, N, K, st);
    CK(cudaStreamSynchronize(st));
    auto h0 = to_u8_bytes(src, nw), h1 = to_u8_bytes(back, nw);
    const size_t d = diff_u8(h0.data(), h1.data(), nw);
    const bool ok = d == 0;
    printf("    untile_fp8_l1_to_rm round-trip N=%d K=%d: byte diffs=%zu %s\n", N, K, d, ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaFree(src));
    CK(cudaFree(tiled));
    CK(cudaFree(back));
  }

  // Prewarm (workspace 16 MiB + activation staging + heuristic cache/autotune); safe at startup.
  dsk::cublaslt_fp8_prewarm(4096, 8192, st);
  CK(cudaStreamSynchronize(st));

  uint8_t* flush = nullptr;
  const size_t flush_bytes = 64u << 20;
  CK(cudaMalloc(&flush, flush_bytes));

  struct Shape {
    int N, K;
  };
  const Shape shapes[5] = {{1280, 5120}, {512, 5120}, {5120, 8192}, {5120, 2304}, {6400, 6144}};
  const int ms_small[] = {1, 7, 16, 17, 127, 128, 256};
  const int ms_big_wqa[] = {1024, 2048, 2049, 2050, 2063, 3791, 4096};
  const int ms_big[] = {1024, 2048, 4096};
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);

  for (int si = 0; si < 5; ++si) {
    const int N = shapes[si].N, K = shapes[si].K;
    const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
    uint8_t *w_tiled, *w_rm, *s_blk, *s_swz;
    CK(cudaMalloc(&w_tiled, nw));
    CK(cudaMalloc(&w_rm, nw));
    CK(cudaMalloc(&s_blk, ns));
    CK(cudaMalloc(&s_swz, dsk::cublaslt_scale_swz_bytes(N, K)));
    k_fill_e4m3<<<256, 256, 0, st>>>(w_tiled, nw, 910 + si);
    k_fill_scale<<<8, 256, 0, st>>>(s_blk, ns, 920 + si);
    dsk::untile_fp8_l1_to_rm(w_tiled, w_rm, N, K, st);
    dsk::cublaslt_swizzle_sfb_blk32(s_blk, s_swz, N, K, st);
    CK(cudaStreamSynchronize(st));

    std::vector<int> mlist(ms_small, ms_small + 7);
    if (si <= 1) mlist.insert(mlist.end(), ms_big_wqa, ms_big_wqa + 4);
    else mlist.insert(mlist.end(), ms_big, ms_big + 2);

    for (int M : mlist) {
      const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32), ny = (size_t)M * N;
      uint8_t *xq, *xs;
      __nv_bfloat16 *y_ref, *y_got;
      CK(cudaMalloc(&xq, nxq));
      CK(cudaMalloc(&xs, nxs));
      CK(cudaMalloc(&y_ref, ny * 2));
      CK(cudaMalloc(&y_got, ny * 2));
      k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 930 + si * 16 + (M & 15));
      k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 940 + si * 16 + (M & 15));
      dsk::Fp8Seg seg{w_tiled, s_blk, y_ref, N};
      dsk::gemm_fp8_p(xq, xs, M, &seg, 1, K, st);
      CK(cudaStreamSynchronize(st));
      dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_got, st);
      CK(cudaStreamSynchronize(st));
      std::vector<uint16_t> href(ny), hgot(ny);
      CK(cudaMemcpy(href.data(), y_ref, ny * 2, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(hgot.data(), y_got, ny * 2, cudaMemcpyDeviceToHost));
      size_t exact = 0, bad = 0;
      int max_ulp = 0;
      float max_abs = 0.f;
      for (size_t i = 0; i < ny; ++i) {
        if (href[i] == hgot[i]) ++exact;
        const float ad = fabsf(bf16_to_f(href[i]) - bf16_to_f(hgot[i]));
        if (ad > max_abs) max_abs = ad;
        const int ulp = bf16_ulp_diff(href[i], hgot[i]);
        if (ulp > max_ulp) max_ulp = ulp;
        if (ulp > 1 && ad > 1e-2f) ++bad;
      }
      const double rate = (double)exact / (double)ny;
      const bool ok = rate > 0.99 && bad == 0;
      printf("    N=%4d K=%4d M=%4d: exact=%.3f%% max_ulp=%d max_abs=%.3g bad=%zu %s\n", N, K, M,
             100.0 * rate, max_ulp, max_abs, bad, ok ? "PASS" : "FAIL");
      fails += !ok;
      if (M == 1024 || M == 4096) {
        auto run_p = [&] {
          dsk::Fp8Seg s2{w_tiled, s_blk, y_ref, N};
          dsk::gemm_fp8_p(xq, xs, M, &s2, 1, K, st);
        };
        auto run_c = [&] { dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_got, st); };
        const float tp = time_ms_cold(run_p, flush, flush_bytes, st, 3);
        const float tc = time_ms_cold(run_c, flush, flush_bytes, st, 3);
        printf("      cold-L2 M=%4d N=%4d K=%4d: gemm_fp8_p %.3f ms  cublaslt %.3f ms  %.2fx\n", M, N, K, tp,
               tc, tp / (tc > 0.f ? tc : 1e-9f));
      }
      CK(cudaFree(xq));
      CK(cudaFree(xs));
      CK(cudaFree(y_ref));
      CK(cudaFree(y_got));
    }
    CK(cudaFree(w_tiled));
    CK(cudaFree(w_rm));
    CK(cudaFree(s_blk));
    CK(cudaFree(s_swz));
  }

  // Strict 0-ULP determinism between ROWSPLIT=2048 and 4096 at M=4096.
  {
    const int M = 4096, N = 1280, K = 5120;
    const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32), ny = (size_t)M * N;
    const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
    uint8_t *xq, *xs, *w_tiled, *w_rm, *s_blk, *s_swz;
    __nv_bfloat16 *y0, *y1;
    CK(cudaMalloc(&xq, nxq));
    CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&w_tiled, nw));
    CK(cudaMalloc(&w_rm, nw));
    CK(cudaMalloc(&s_blk, ns));
    CK(cudaMalloc(&s_swz, dsk::cublaslt_scale_swz_bytes(N, K)));
    CK(cudaMalloc(&y0, ny * 2));
    CK(cudaMalloc(&y1, ny * 2));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 951);
    k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 952);
    k_fill_e4m3<<<256, 256, 0, st>>>(w_tiled, nw, 953);
    k_fill_scale<<<8, 256, 0, st>>>(s_blk, ns, 954);
    dsk::untile_fp8_l1_to_rm(w_tiled, w_rm, N, K, st);
    dsk::cublaslt_swizzle_sfb_blk32(s_blk, s_swz, N, K, st);
    CK(cudaStreamSynchronize(st));
    const char* old = std::getenv("DSGB10_PF_CUBLASLT_ROWSPLIT");
    const bool had = old != nullptr;
    std::string oldv = had ? old : "";
    setenv("DSGB10_PF_CUBLASLT_ROWSPLIT", "2048", 1);
    dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y0, st);
    CK(cudaStreamSynchronize(st));
    setenv("DSGB10_PF_CUBLASLT_ROWSPLIT", "4096", 1);
    dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y1, st);
    CK(cudaStreamSynchronize(st));
    if (had) setenv("DSGB10_PF_CUBLASLT_ROWSPLIT", oldv.c_str(), 1);
    else unsetenv("DSGB10_PF_CUBLASLT_ROWSPLIT");
    auto h0 = to_u8_bytes(y0, ny * 2), h1 = to_u8_bytes(y1, ny * 2);
    const size_t d = diff_u8(h0.data(), h1.data(), ny * 2);
    const bool ok = d == 0;
    printf("    ROWSPLIT=2048 vs 4096 M=%d N=%d K=%d: byte diffs=%zu %s\n", M, N, K, d, ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaFree(xq));
    CK(cudaFree(xs));
    CK(cudaFree(w_tiled));
    CK(cudaFree(w_rm));
    CK(cudaFree(s_blk));
    CK(cudaFree(s_swz));
    CK(cudaFree(y0));
    CK(cudaFree(y1));
  }
  // Non-128-aligned N = 64 (fallback path): exact block-32 UE8M0 reduction vs gemm_fp8_p.
  {
    const int M = 32, N = 64, K = 5120;
    const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
    const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32), ny = (size_t)M * N;
    uint8_t *w_tiled, *w_rm, *s_blk, *s_swz, *xq, *xs;
    __nv_bfloat16 *y_ref, *y_got;
    CK(cudaMalloc(&w_tiled, nw));
    CK(cudaMalloc(&w_rm, nw));
    CK(cudaMalloc(&s_blk, ns));
    CK(cudaMalloc(&s_swz, dsk::cublaslt_scale_swz_bytes(N, K)));
    CK(cudaMalloc(&xq, nxq));
    CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&y_ref, ny * 2));
    CK(cudaMalloc(&y_got, ny * 2));
    k_fill_e4m3<<<256, 256, 0, st>>>(w_tiled, nw, 960);
    k_fill_scale<<<8, 256, 0, st>>>(s_blk, ns, 961);
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 962);
    k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 963);
    dsk::untile_fp8_l1_to_rm(w_tiled, w_rm, N, K, st);
    dsk::cublaslt_swizzle_sfb_blk32(s_blk, s_swz, N, K, st);
    CK(cudaStreamSynchronize(st));
    dsk::Fp8Seg seg{w_tiled, s_blk, y_ref, N};
    dsk::gemm_fp8_p(xq, xs, M, &seg, 1, K, st);
    CK(cudaStreamSynchronize(st));
    dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_got, st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> href(ny), hgot(ny);
    CK(cudaMemcpy(href.data(), y_ref, ny * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hgot.data(), y_got, ny * 2, cudaMemcpyDeviceToHost));
    int max_ulp = 0;
    for (size_t i = 0; i < ny; ++i) max_ulp = std::max(max_ulp, bf16_ulp_diff(href[i], hgot[i]));
    const bool ok = max_ulp <= 1;
    printf("    fallback N=%d K=%d M=%d: max_ulp=%d %s\n", N, K, M, max_ulp, ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaFree(w_tiled));
    CK(cudaFree(w_rm));
    CK(cudaFree(s_blk));
    CK(cudaFree(s_swz));
    CK(cudaFree(xq));
    CK(cudaFree(xs));
    CK(cudaFree(y_ref));
    CK(cudaFree(y_got));
  }

  // Truly unaligned N = 130 (scalar fallback): host block-32 UE8M0 reference, 1-ULP gate.
  {
    const int M = 5, N = 130, K = 128;
    const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32), ny = (size_t)M * N;
    const size_t nw = (size_t)N * K, ns = (size_t)((N + 31) / 32) * (K / 32);
    uint8_t *w_rm, *s_blk, *xq, *xs;
    __nv_bfloat16* y_got;
    CK(cudaMalloc(&w_rm, nw));
    CK(cudaMalloc(&s_blk, ns));
    CK(cudaMalloc(&xq, nxq));
    CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&y_got, ny * 2));
    k_fill_e4m3<<<256, 256, 0, st>>>(w_rm, nw, 965);
    k_fill_scale<<<8, 256, 0, st>>>(s_blk, ns, 966);
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 967);
    k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 968);
    CK(cudaStreamSynchronize(st));
    dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, nullptr, s_blk, N, K, y_got, st);
    CK(cudaStreamSynchronize(st));
    std::vector<uint8_t> hxq(nxq), hxs(nxs), hw(nw), hs(ns);
    std::vector<uint16_t> hgot(ny);
    CK(cudaMemcpy(hxq.data(), xq, nxq, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hxs.data(), xs, nxs, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hw.data(), w_rm, nw, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hs.data(), s_blk, ns, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hgot.data(), y_got, ny * 2, cudaMemcpyDeviceToHost));
    auto e4m3_to_f = [](uint8_t b) -> float {
      const int s = (b >> 7) & 1, e = (b >> 3) & 0xF, man = b & 0x7;
      float v;
      if (e == 0) v = ldexpf((float)man, -9);
      else if (e == 15 && man == 7) v = NAN;
      else v = ldexpf(1.0f + (float)man * 0.125f, e - 7);
      return s ? -v : v;
    };
    int max_ulp = 0;
    size_t bad = 0;
    const int kb_n = K / 32;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        float acc = 0.f;
        for (int kb = 0; kb < kb_n; ++kb) {
          float prod = 0.f;
          for (int j = 0; j < 32; ++j) {
            const int idx = kb * 32 + j;
            prod += e4m3_to_f(hxq[(size_t)m * K + idx]) * e4m3_to_f(hw[(size_t)n * K + idx]);
          }
          const uint8_t xsb = hxs[(size_t)m * kb_n + kb], wsb = hs[(size_t)(n >> 5) * kb_n + kb];
          const float sc = ldexpf(1.0f, (int)xsb + (int)wsb - 254);
          acc += prod * sc;
        }
        const uint16_t ref = f32_to_bf16_rn_host(acc);
        const uint16_t got = hgot[(size_t)m * N + n];
        const int ulp = bf16_ulp_diff(ref, got);
        if (ulp > max_ulp) max_ulp = ulp;
        const float ad = fabsf(bf16_to_f(ref) - bf16_to_f(got));
        if (ulp > 1 && ad > 1e-2f) ++bad;
      }
    }
    const bool ok = bad == 0;
    printf("    unaligned fallback N=%d K=%d M=%d: max_ulp=%d bad=%zu %s\n", N, K, M, max_ulp, bad,
           ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaFree(w_rm));
    CK(cudaFree(s_blk));
    CK(cudaFree(xq));
    CK(cudaFree(xs));
    CK(cudaFree(y_got));
  }

  // Small-M parity + timing: M < 16 takes the fast row-major fallback (k_gemm_fp8_rm_smallm),
  // M = 16/17 exercises the cuBLASLt boundary; both compare against gemm_fp8_p within 1 ULP.
  {
    struct SmallShape {
      int N, K;
      int ms[6];
      int n_ms;
    };
    const SmallShape sshape[2] = {
        {1280, 5120, {1, 4, 7, 15, 16, 17}, 6},
        {32768, 1280, {1, 7, 15}, 3},
    };
    for (int si = 0; si < 2; ++si) {
      const int N = sshape[si].N, K = sshape[si].K;
      const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
      uint8_t *w_tiled, *w_rm, *s_blk, *s_swz;
      CK(cudaMalloc(&w_tiled, nw));
      CK(cudaMalloc(&w_rm, nw));
      CK(cudaMalloc(&s_blk, ns));
      CK(cudaMalloc(&s_swz, dsk::cublaslt_scale_swz_bytes(N, K)));
      k_fill_e4m3<<<256, 256, 0, st>>>(w_tiled, nw, 980 + si);
      k_fill_scale<<<8, 256, 0, st>>>(s_blk, ns, 990 + si);
      dsk::untile_fp8_l1_to_rm(w_tiled, w_rm, N, K, st);
      dsk::cublaslt_swizzle_sfb_blk32(s_blk, s_swz, N, K, st);
      CK(cudaStreamSynchronize(st));
      for (int mi = 0; mi < sshape[si].n_ms; ++mi) {
        const int M = sshape[si].ms[mi];
        const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32), ny = (size_t)M * N;
        uint8_t *xq, *xs;
        __nv_bfloat16 *y_ref, *y_got;
        CK(cudaMalloc(&xq, nxq));
        CK(cudaMalloc(&xs, nxs));
        CK(cudaMalloc(&y_ref, ny * 2));
        CK(cudaMalloc(&y_got, ny * 2));
        k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 1000 + si * 16 + M);
        k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 1010 + si * 16 + M);
        dsk::Fp8Seg seg{w_tiled, s_blk, y_ref, N};
        dsk::gemm_fp8_p(xq, xs, M, &seg, 1, K, st);
        CK(cudaStreamSynchronize(st));
        dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_got, st);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> href(ny), hgot(ny);
        CK(cudaMemcpy(href.data(), y_ref, ny * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hgot.data(), y_got, ny * 2, cudaMemcpyDeviceToHost));
        int max_ulp = 0;
        size_t exact = 0;
        for (size_t i = 0; i < ny; ++i) {
          if (href[i] == hgot[i]) ++exact;
          max_ulp = std::max(max_ulp, bf16_ulp_diff(href[i], hgot[i]));
        }
        const bool ok = max_ulp <= 1;
        auto run_got = [&] { dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_got, st); };
        const float tms = time_ms_cold(run_got, flush, flush_bytes, st, 5);
        printf("    small-M N=%5d K=%4d M=%2d: exact=%.3f%% max_ulp=%d %.3f ms %s\n", N, K, M,
               100.0 * (double)exact / (double)ny, max_ulp, tms, ok ? "PASS" : "FAIL");
        fails += !ok;
        CK(cudaFree(xq));
        CK(cudaFree(xs));
        CK(cudaFree(y_ref));
        CK(cudaFree(y_got));
      }
      CK(cudaFree(w_tiled));
      CK(cudaFree(w_rm));
      CK(cudaFree(s_blk));
      CK(cudaFree(s_swz));
    }
  }

  // CUDA graph capture: must take the fallback path (no cudaFree(nullptr)/cublasLtCreate during capture).
  {
    const int M = 512, N = 1280, K = 5120;
    const size_t nw = (size_t)N * K, ns = (size_t)(N / 32) * (K / 32);
    const size_t nxq = (size_t)M * K, nxs = (size_t)M * (K / 32), ny = (size_t)M * N;
    uint8_t *w_tiled, *w_rm, *s_blk, *s_swz, *xq, *xs;
    __nv_bfloat16 *y_eager, *y_graph;
    CK(cudaMalloc(&w_tiled, nw));
    CK(cudaMalloc(&w_rm, nw));
    CK(cudaMalloc(&s_blk, ns));
    CK(cudaMalloc(&s_swz, dsk::cublaslt_scale_swz_bytes(N, K)));
    CK(cudaMalloc(&xq, nxq));
    CK(cudaMalloc(&xs, nxs));
    CK(cudaMalloc(&y_eager, ny * 2));
    CK(cudaMalloc(&y_graph, ny * 2));
    k_fill_e4m3<<<256, 256, 0, st>>>(w_tiled, nw, 970);
    k_fill_scale<<<8, 256, 0, st>>>(s_blk, ns, 971);
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 972);
    k_fill_scale<<<16, 256, 0, st>>>(xs, nxs, 973);
    dsk::untile_fp8_l1_to_rm(w_tiled, w_rm, N, K, st);
    dsk::cublaslt_swizzle_sfb_blk32(s_blk, s_swz, N, K, st);
    CK(cudaStreamSynchronize(st));
    dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_eager, st);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemsetAsync(y_graph, 0xA5, ny * 2, st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    dsk::gemm_fp8_rm_cublaslt(xq, xs, M, w_rm, s_swz, s_blk, N, K, y_graph, st);
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&exec, graph, 0));
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    std::vector<uint16_t> heager(ny), hgraph(ny);
    CK(cudaMemcpy(heager.data(), y_eager, ny * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hgraph.data(), y_graph, ny * 2, cudaMemcpyDeviceToHost));
    size_t exact = 0, bad = 0;
    int max_ulp = 0;
    for (size_t i = 0; i < ny; ++i) {
      if (heager[i] == hgraph[i]) ++exact;
      const float ad = fabsf(bf16_to_f(heager[i]) - bf16_to_f(hgraph[i]));
      const int ulp = bf16_ulp_diff(heager[i], hgraph[i]);
      if (ulp > max_ulp) max_ulp = ulp;
      if (ulp > 1 && ad > 1e-2f) ++bad;
    }
    const double rate = (double)exact / (double)ny;
    const bool ok = rate > 0.99 && bad == 0;
    printf("    CUDA graph capture M=%d N=%d K=%d: exact=%.3f%% max_ulp=%d bad=%zu %s\n", M, N, K, 100.0 * rate,
           max_ulp, bad, ok ? "PASS" : "FAIL");
    fails += !ok;
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaFree(w_tiled));
    CK(cudaFree(w_rm));
    CK(cudaFree(s_blk));
    CK(cudaFree(s_swz));
    CK(cudaFree(xq));
    CK(cudaFree(xs));
    CK(cudaFree(y_eager));
    CK(cudaFree(y_graph));
  }
  CK(cudaFree(flush));
  return fails;
}

// ---------------------------------------------------------------------------------------------
// Phase-1 Track 1: mHC skip_h4b (recompute previous hc_post in registers) 0-ULP parity
static int test_mhc_skip_h4b_parity(cudaStream_t st) {
  printf("[10] mhc skip_h4b parity rows=1..4096 HC_V2=0,6 + bsplit + skip_x_out (in-place y==res, post/comb aliases)\n");
  int fails = 0;
  const int row_list[] = {1, 17, 50, 128, 344, 345, 512, 1024, 4096};
  const size_t nfn = (size_t)24 * 20480;
  float *fn, *scale, *base;
  uint32_t* parts;
  uint16_t* nw;
  CK(cudaMalloc(&fn, nfn * 4));
  CK(cudaMalloc(&parts, dsk::hc_fn_parts_bytes()));
  CK(cudaMalloc(&scale, 12));
  CK(cudaMalloc(&base, 96));
  CK(cudaMalloc(&nw, (size_t)kDim * 2));
  k_fill_f32<<<64, 256, 0, st>>>(fn, nfn, 801, 0.01f);
  k_fill_f32<<<1, 32, 0, st>>>(scale, 3, 802, 1.f);
  k_fill_f32<<<1, 32, 0, st>>>(base, 24, 803, 0.5f);
  k_fill_bf16<<<32, 256, 0, st>>>(nw, kDim, 804, 0.5f);
  {
    std::vector<float> hs(3), hb(24);
    CK(cudaMemcpy(hs.data(), scale, 12, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), base, 96, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; ++i) hs[i] = 0.2f + 0.1f * (float)i;
    for (int i = 0; i < 24; ++i) hb[i] = (i < 4 ? 0.1f : i < 8 ? 0.2f : 0.05f * (float)((i % 5) - 2));
    CK(cudaMemcpy(scale, hs.data(), 12, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(base, hb.data(), 96, cudaMemcpyHostToDevice));
  }
  dsk::hc_fn_parts(fn, parts, st);
  CK(cudaStreamSynchronize(st));

  for (int rows : row_list) {
    const size_t nsub = (size_t)rows * kDim;
    const size_t nres = (size_t)rows * 4 * kDim;
    const size_t ny = nres, nx = nsub;
    const size_t nxq = (size_t)rows * kDim, nxs = (size_t)rows * (kDim / 32);
    uint16_t *sub_a, *sub_b, *res, *mid, *y_ref, *x_ref, *x_cand, *x_a;
    uint8_t *xq_ref, *xs_ref, *xq_cand, *xs_cand, *xq_a, *xs_a;
    float *pre, *post_a, *comb_a, *post_b, *comb_b;
    float *pre_ref, *post_ref, *comb_ref, *proj_ref;
    float *pre_cand, *proj_cand;
    float *pre_a, *post_a_out, *comb_a_out, *proj_a;
    CK(cudaMalloc(&sub_a, nsub * 2));
    CK(cudaMalloc(&sub_b, nsub * 2));
    CK(cudaMalloc(&res, nres * 2));
    CK(cudaMalloc(&mid, nres * 2));
    CK(cudaMalloc(&y_ref, ny * 2));
    CK(cudaMalloc(&x_ref, nx * 2));
    CK(cudaMalloc(&x_cand, nx * 2));
    CK(cudaMalloc(&x_a, nx * 2));
    CK(cudaMalloc(&xq_ref, nxq));
    CK(cudaMalloc(&xs_ref, nxs));
    CK(cudaMalloc(&xq_cand, nxq));
    CK(cudaMalloc(&xs_cand, nxs));
    CK(cudaMalloc(&xq_a, nxq));
    CK(cudaMalloc(&xs_a, nxs));
    CK(cudaMalloc(&pre, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&post_a, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&comb_a, (size_t)rows * 16 * 4));
    CK(cudaMalloc(&post_b, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&comb_b, (size_t)rows * 16 * 4));
    CK(cudaMalloc(&pre_ref, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&post_ref, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&comb_ref, (size_t)rows * 16 * 4));
    CK(cudaMalloc(&proj_ref, (size_t)rows * 25 * 4));
    CK(cudaMalloc(&pre_cand, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&proj_cand, (size_t)rows * 25 * 4));
    CK(cudaMalloc(&pre_a, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&post_a_out, (size_t)rows * 4 * 4));
    CK(cudaMalloc(&comb_a_out, (size_t)rows * 16 * 4));
    CK(cudaMalloc(&proj_a, (size_t)rows * 25 * 4));

    struct Cfg {
      int mode;
      bool split;
    };
    std::vector<Cfg> cfgs = {{0, false}, {6, false}};
    if (rows == 1 || rows == 17 || rows == 50 || rows == 128 || rows == 344 || rows == 512)
      cfgs.push_back({0, true});

    for (const Cfg& cfg : cfgs) {
      const int mode = cfg.mode;
      if (cfg.split) dsk::hc_boundary_split(512, 0);
      else dsk::hc_boundary_split(0);

      k_fill_bf16<<<256, 256, 0, st>>>(sub_a, nsub, 811 + mode, 0.7f);
      k_fill_bf16<<<256, 256, 0, st>>>(sub_b, nsub, 812 + mode, 0.6f);
      k_fill_bf16<<<256, 256, 0, st>>>(res, nres, 813 + mode, 1.1f);
      k_fill_f32<<<64, 256, 0, st>>>(pre, (size_t)rows * 4, 814 + mode, 0.4f);
      k_fill_f32<<<64, 256, 0, st>>>(post_a, (size_t)rows * 4, 815 + mode, 0.5f);
      k_fill_f32<<<64, 256, 0, st>>>(comb_a, (size_t)rows * 16, 816 + mode, 0.5f);
      k_fill_f32<<<64, 256, 0, st>>>(post_b, (size_t)rows * 4, 817 + mode, 0.5f);
      k_fill_f32<<<64, 256, 0, st>>>(comb_b, (size_t)rows * 16, 818 + mode, 0.5f);
      CK(cudaStreamSynchronize(st));
      dsk::prefill_mhc_override(mode);

      // Reference: bndA writes mid = hc_post(sub_a, res, post_a, comb_a) plus production outputs;
      // bndF(mid) writes all its outputs.
      dsk::HcBoundary bndA;
      bndA.sub = sub_a;
      bndA.res = res;
      bndA.pre = pre;
      bndA.post = post_a;
      bndA.comb = comb_a;
      bndA.fn_parts = parts;
      bndA.scale = scale;
      bndA.base = base;
      bndA.norm_w = nw;
      bndA.y = mid;
      bndA.x_out = x_a;
      bndA.xq = xq_a;
      bndA.xs = xs_a;
      bndA.pre_out = pre_a;
      bndA.post_out = post_a_out;
      bndA.comb_out = comb_a_out;
      bndA.proj_out = proj_a;
      dsk::hc_boundary_p(bndA, rows, st);
      dsk::HcBoundary bndF;
      bndF.sub = sub_b;
      bndF.res = mid;
      bndF.pre = pre;
      bndF.post = post_b;
      bndF.comb = comb_b;
      bndF.fn_parts = parts;
      bndF.scale = scale;
      bndF.base = base;
      bndF.norm_w = nw;
      bndF.y = y_ref;
      bndF.x_out = x_ref;
      bndF.xq = xq_ref;
      bndF.xs = xs_ref;
      bndF.pre_out = pre_ref;
      bndF.post_out = post_ref;
      bndF.comb_out = comb_ref;
      bndF.proj_out = proj_ref;
      dsk::hc_boundary_p(bndF, rows, st);
      CK(cudaStreamSynchronize(st));
      auto href_y = to_u8_bytes(y_ref, ny * 2);
      auto href_x = to_u8_bytes(x_ref, nx * 2);
      auto href_xq = to_u8_bytes(xq_ref, nxq);
      auto href_xs = to_u8_bytes(xs_ref, nxs);
      auto href_pre = to_u8_bytes(pre_ref, (size_t)rows * 4 * 4);
      auto href_post = to_u8_bytes(post_ref, (size_t)rows * 4 * 4);
      auto href_comb = to_u8_bytes(comb_ref, (size_t)rows * 16 * 4);
      auto href_proj = to_u8_bytes(proj_ref, (size_t)rows * 25 * 4);
      auto hrefA_x = to_u8_bytes(x_a, nx * 2);
      auto hrefA_xq = to_u8_bytes(xq_a, nxq);
      auto hrefA_xs = to_u8_bytes(xs_a, nxs);
      auto hrefA_pre = to_u8_bytes(pre_a, (size_t)rows * 4 * 4);
      auto hrefA_post = to_u8_bytes(post_a_out, (size_t)rows * 4 * 4);
      auto hrefA_comb = to_u8_bytes(comb_a_out, (size_t)rows * 16 * 4);
      auto hrefA_proj = to_u8_bytes(proj_a, (size_t)rows * 25 * 4);

      // Candidate A: production y=nullptr path must match reference A's outputs with 0-byte diffs.
      dsk::HcBoundary cndA;
      cndA.sub = sub_a;
      cndA.res = res;
      cndA.pre = pre;
      cndA.post = post_a;
      cndA.comb = comb_a;
      cndA.fn_parts = parts;
      cndA.scale = scale;
      cndA.base = base;
      cndA.norm_w = nw;
      cndA.y = nullptr;
      cndA.x_out = x_a;
      cndA.xq = xq_a;
      cndA.xs = xs_a;
      cndA.pre_out = pre_a;
      cndA.post_out = post_a_out;
      cndA.comb_out = comb_a_out;
      cndA.proj_out = proj_a;
      dsk::hc_boundary_p(cndA, rows, st);
      CK(cudaStreamSynchronize(st));
      auto hcndA_x = to_u8_bytes(x_a, nx * 2);
      auto hcndA_xq = to_u8_bytes(xq_a, nxq);
      auto hcndA_xs = to_u8_bytes(xs_a, nxs);
      auto hcndA_pre = to_u8_bytes(pre_a, (size_t)rows * 4 * 4);
      auto hcndA_post = to_u8_bytes(post_a_out, (size_t)rows * 4 * 4);
      auto hcndA_comb = to_u8_bytes(comb_a_out, (size_t)rows * 16 * 4);
      auto hcndA_proj = to_u8_bytes(proj_a, (size_t)rows * 25 * 4);
      const size_t dAx = diff_u8(hrefA_x.data(), hcndA_x.data(), nx * 2);
      const size_t dAxq = diff_u8(hrefA_xq.data(), hcndA_xq.data(), nxq);
      const size_t dAxs = diff_u8(hrefA_xs.data(), hcndA_xs.data(), nxs);
      const size_t dApre = diff_u8(hrefA_pre.data(), hcndA_pre.data(), hrefA_pre.size());
      const size_t dApost = diff_u8(hrefA_post.data(), hcndA_post.data(), hrefA_post.size());
      const size_t dAcomb = diff_u8(hrefA_comb.data(), hcndA_comb.data(), hrefA_comb.size());
      const size_t dAproj = diff_u8(hrefA_proj.data(), hcndA_proj.data(), hrefA_proj.size());
      const bool okA = dAx == 0 && dAxq == 0 && dAxs == 0 && dApre == 0 && dApost == 0 && dAcomb == 0 && dAproj == 0;

      // Candidate F: in place with y==res, post_out==post_prev, comb_out==comb_prev.
      dsk::HcBoundary cndF;
      cndF.sub = sub_b;
      cndF.res = res;
      cndF.pre = pre;
      cndF.post = post_b;
      cndF.comb = comb_b;
      cndF.fn_parts = parts;
      cndF.scale = scale;
      cndF.base = base;
      cndF.norm_w = nw;
      cndF.y = res;
      cndF.x_out = x_cand;
      cndF.xq = xq_cand;
      cndF.xs = xs_cand;
      cndF.pre_out = pre_cand;
      cndF.post_out = post_a;
      cndF.comb_out = comb_a;
      cndF.proj_out = proj_cand;
      cndF.sub_prev = sub_a;
      cndF.post_prev = post_a;
      cndF.comb_prev = comb_a;
      cndF.discard_sub = true;
      cndF.discard_res = true;
      cndF.discard_sub_prev = true;
      dsk::hc_boundary_p(cndF, rows, st);
      CK(cudaStreamSynchronize(st));
      auto hcnd_y = to_u8_bytes(res, ny * 2);
      auto hcnd_x = to_u8_bytes(x_cand, nx * 2);
      auto hcnd_xq = to_u8_bytes(xq_cand, nxq);
      auto hcnd_xs = to_u8_bytes(xs_cand, nxs);
      auto hcnd_pre = to_u8_bytes(pre_cand, (size_t)rows * 4 * 4);
      auto hcnd_post = to_u8_bytes(post_a, (size_t)rows * 4 * 4);
      auto hcnd_comb = to_u8_bytes(comb_a, (size_t)rows * 16 * 4);
      auto hcnd_proj = to_u8_bytes(proj_cand, (size_t)rows * 25 * 4);
      const size_t dy = diff_u8(href_y.data(), hcnd_y.data(), ny * 2);
      const size_t dx = diff_u8(href_x.data(), hcnd_x.data(), nx * 2);
      const size_t dxq = diff_u8(href_xq.data(), hcnd_xq.data(), nxq);
      const size_t dxs = diff_u8(href_xs.data(), hcnd_xs.data(), nxs);
      const size_t dpre = diff_u8(href_pre.data(), hcnd_pre.data(), href_pre.size());
      const size_t dpost = diff_u8(href_post.data(), hcnd_post.data(), href_post.size());
      const size_t dcomb = diff_u8(href_comb.data(), hcnd_comb.data(), href_comb.size());
      const size_t dproj = diff_u8(href_proj.data(), hcnd_proj.data(), href_proj.size());
      const bool okF =
          dy == 0 && dx == 0 && dxq == 0 && dxs == 0 && dpre == 0 && dpost == 0 && dcomb == 0 && dproj == 0;
      printf("    rows=%4d HC_V2=%d split=%d: A x=%zu xq=%zu xs=%zu pre=%zu post=%zu comb=%zu proj=%zu | "
             "F y=%zu x=%zu xq=%zu xs=%zu pre=%zu post=%zu comb=%zu proj=%zu %s\n",
             rows, mode, (int)cfg.split, dAx, dAxq, dAxs, dApre, dApost, dAcomb, dAproj, dy, dx, dxq, dxs, dpre,
             dpost, dcomb, dproj, (okA && okF) ? "PASS" : "FAIL");
      fails += !(okA && okF);

      // skip_x_out on rows=512 for HC_V2=0 (r4_smem) and HC_V2=6 (v5).
      if (rows == 512 && !cfg.split) {
        k_fill_bf16<<<256, 256, 0, st>>>(res, nres, 813 + mode, 1.1f);
        k_fill_f32<<<64, 256, 0, st>>>(post_a, (size_t)rows * 4, 815 + mode, 0.5f);
        k_fill_f32<<<64, 256, 0, st>>>(comb_a, (size_t)rows * 16, 816 + mode, 0.5f);
        CK(cudaMemsetAsync(xq_cand, 0xA5, nxq, st));
        CK(cudaMemsetAsync(xs_cand, 0xA5, nxs, st));
        CK(cudaStreamSynchronize(st));
        dsk::HcBoundary cndS;
        cndS.sub = sub_b;
        cndS.res = res;
        cndS.pre = pre;
        cndS.post = post_b;
        cndS.comb = comb_b;
        cndS.fn_parts = parts;
        cndS.scale = scale;
        cndS.base = base;
        cndS.norm_w = nw;
        cndS.y = res;
        cndS.x_out = x_cand;
        cndS.xq = xq_cand;
        cndS.xs = xs_cand;
        cndS.pre_out = pre_cand;
        cndS.post_out = post_a;
        cndS.comb_out = comb_a;
        cndS.proj_out = proj_cand;
        cndS.sub_prev = sub_a;
        cndS.post_prev = post_a;
        cndS.comb_prev = comb_a;
        cndS.discard_sub = true;
        cndS.discard_res = true;
        cndS.discard_sub_prev = true;
        cndS.skip_x_out = true;
        dsk::hc_boundary_p(cndS, rows, st);
        CK(cudaStreamSynchronize(st));
        auto hS_y = to_u8_bytes(res, ny * 2);
        auto hS_xq = to_u8_bytes(xq_cand, nxq);
        auto hS_xs = to_u8_bytes(xs_cand, nxs);
        auto hS_pre = to_u8_bytes(pre_cand, (size_t)rows * 4 * 4);
        auto hS_post = to_u8_bytes(post_a, (size_t)rows * 4 * 4);
        auto hS_comb = to_u8_bytes(comb_a, (size_t)rows * 16 * 4);
        const size_t dSy = diff_u8(href_y.data(), hS_y.data(), ny * 2);
        const size_t dSxq = diff_u8(href_xq.data(), hS_xq.data(), nxq);
        const size_t dSxs = diff_u8(href_xs.data(), hS_xs.data(), nxs);
        const size_t dSpre = diff_u8(href_pre.data(), hS_pre.data(), href_pre.size());
        const size_t dSpost = diff_u8(href_post.data(), hS_post.data(), href_post.size());
        const size_t dScomb = diff_u8(href_comb.data(), hS_comb.data(), href_comb.size());
        const bool okS = dSy == 0 && dSxq == 0 && dSxs == 0 && dSpre == 0 && dSpost == 0 && dScomb == 0;
        printf("    rows=%4d HC_V2=%d skip_x_out=1: y=%zu xq=%zu xs=%zu pre=%zu post=%zu comb=%zu %s\n", rows, mode,
               dSy, dSxq, dSxs, dSpre, dSpost, dScomb, okS ? "PASS" : "FAIL");
        fails += !okS;
      }
    }
    if (rows <= 512) dsk::hc_boundary_split(0);
    CK(cudaFree(sub_a));
    CK(cudaFree(sub_b));
    CK(cudaFree(res));
    CK(cudaFree(mid));
    CK(cudaFree(y_ref));
    CK(cudaFree(x_ref));
    CK(cudaFree(x_cand));
    CK(cudaFree(x_a));
    CK(cudaFree(xq_ref));
    CK(cudaFree(xs_ref));
    CK(cudaFree(xq_cand));
    CK(cudaFree(xs_cand));
    CK(cudaFree(xq_a));
    CK(cudaFree(xs_a));
    CK(cudaFree(pre));
    CK(cudaFree(post_a));
    CK(cudaFree(comb_a));
    CK(cudaFree(post_b));
    CK(cudaFree(comb_b));
    CK(cudaFree(pre_ref));
    CK(cudaFree(post_ref));
    CK(cudaFree(comb_ref));
    CK(cudaFree(proj_ref));
    CK(cudaFree(pre_cand));
    CK(cudaFree(proj_cand));
    CK(cudaFree(pre_a));
    CK(cudaFree(post_a_out));
    CK(cudaFree(comb_a_out));
    CK(cudaFree(proj_a));
  }
  dsk::hc_boundary_split(0);
  dsk::prefill_mhc_override(-1);
  CK(cudaFree(fn));
  CK(cudaFree(parts));
  CK(cudaFree(scale));
  CK(cudaFree(base));
  CK(cudaFree(nw));
  return fails;
}

// ---------------------------------------------------------------------------------------------
// Wave 2 (#1): MoE dnRS overhaul tests
//   [11a] k_moe_down_l2_v5 AT=10 (cols=512, nb2=2), HQ_EF=0/1 vs two cols=256 strips (AT=20, nb2=1),
//         raw FP4 and ScaleCode CS=1, bf16 and fp32 strips -> 0 byte diffs.
//   [11b] decoupled moe_strip_copy_post + moe_strip_rs_reduce loopback, 0 byte diffs vs exact host
//         FP32-accumulated bf16 reference (+ sh_sub), seq advance semantics.
// ---------------------------------------------------------------------------------------------
static uint16_t det_bf16_w2(int rank, int r, int col) {
  uint32_t h = (uint32_t)r * 73856093u ^ (uint32_t)col * 19349663u ^ (uint32_t)rank * 83492791u ^ 0x9e3779b9u;
  h ^= h >> 15;
  h *= 0x2c1b3c6du;
  h ^= h >> 12;
  const uint32_t sign = (h & 0x8000u);
  const uint32_t exp = 112u + ((h >> 16) & 3u);
  const uint32_t mant = h & 0x7Fu;
  return (uint16_t)(sign | (exp << 7) | mant);
}

static int test_moe_down_v5_at10(cudaStream_t st) {
  printf("[11a] k_moe_down_l2_v5 AT=10 cols=512 HQ_EF=0/1 vs two cols=256 strips (raw + ScaleCode)\n");
  const int M = 2048, E = 32, P = M * 6;
  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
  const WsOffsets off = ws_offsets(M, E);
  const size_t w_b = (size_t)E * kInter * (kDim / 2), s_b = (size_t)E * kInter * (kDim / 32);
  uint8_t *wbuf, *sbuf;
  CK(cudaMalloc(&wbuf, w_b));
  CK(cudaMalloc(&sbuf, s_b));
  dsk::MoeWeights mw{};
  mw.w1 = mw.w3 = mw.w2 = wbuf;
  mw.s1 = mw.s3 = mw.s2 = sbuf;
  {
    std::vector<uint8_t> wh(w_b);
    for (size_t i = 0; i < wh.size(); ++i) {
      const uint32_t h = (uint32_t)(i * 2654435761u) ^ 41u;
      auto nib = [](uint32_t x) { return ((x >> 1) & 1u) | ((x & 1u) << 3); };
      wh[i] = (uint8_t)(nib(h) | (nib(h >> 8) << 4));  // small signed e2m1 nibbles: 0/1/8/9
    }
    CK(cudaMemcpy(wbuf, wh.data(), w_b, cudaMemcpyHostToDevice));
    k_fill_scale_cs_pair<<<32, 256, 0, st>>>(sbuf, s_b, 44, 124);
  }
  const size_t nc2 = dsk::scale_code_words(E, kDim, kInter / 32);
  uint32_t* code;
  CK(cudaMalloc(&code, nc2 * 4));
  int cbase = 0;
  dsk::scale_code(sbuf, E, kDim, kInter / 32, code, &cbase, st);
  {
    const size_t kP2 = (size_t)kInter / 64;
    uint32_t f0 = 0;
    CK(cudaMemcpy(&f0, code + kP2, 4, cudaMemcpyDeviceToHost));
    f0 |= 3u;  // force raw-scale fallback for expert 0, n16=0, steps 0 and 1
    CK(cudaMemcpy(code + kP2, &f0, 4, cudaMemcpyHostToDevice));
  }
  CK(cudaStreamSynchronize(st));
  dsk::MoeWeights mw_cs = mw;
  mw_cs.c2.code = code;
  mw_cs.c2.base4 = (uint32_t)cbase * 0x01010101u;

  const size_t nxq = (size_t)M * kDim, nxs = (size_t)M * (kDim / 32);
  uint8_t *xq, *xs;
  int* idx;
  float* wts;
  void* ws;
  CK(cudaMalloc(&xq, nxq));
  CK(cudaMalloc(&xs, nxs));
  CK(cudaMalloc(&idx, (size_t)M * 6 * 4));
  CK(cudaMalloc(&wts, (size_t)M * 6 * 4));
  CK(cudaMalloc(&ws, ws_bytes));
  k_fill_e4m3<<<256, 256, 0, st>>>(xq, nxq, 43);
  k_fill_scale<<<32, 256, 0, st>>>(xs, nxs, 44);
  k_fill_routes<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);
  CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
  dsk::prefill_pure_fp8_override(0, 0, 0, 2, 0);  // build both 64-row and 128-row tile lists
  {
    dsk::MoePCfg p1;
    p1.phases = 1;
    p1.fp4_act = false;
    dsk::moe_prefill_sliced(xq, xs, M, idx, wts, E, mw, ws, nullptr, st, p1, 1, 0);
  }
  CK(cudaStreamSynchronize(st));
  {
    uint8_t* hq = static_cast<uint8_t*>(ws) + off.hq;
    uint8_t* hs = static_cast<uint8_t*>(ws) + off.hs;
    const size_t nhq = (size_t)P * kInter, nhs = (size_t)P * (kInter / 32);
    std::vector<uint8_t> hhq(nhq), hhs(nhs, 127);
    for (size_t i = 0; i < nhq; ++i) {
      const uint32_t h = (uint32_t)(i * 2246822519u) ^ 45u;
      hhq[i] = (uint8_t)((h & 0x80u) | 0x10u | (h & 0x07u));
    }
    CK(cudaMemcpy(hq, hhq.data(), nhq, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(hs, hhs.data(), nhs, cudaMemcpyHostToDevice));
  }
  CK(cudaStreamSynchronize(st));

  void *y0, *y1, *y512;
  CK(cudaMalloc(&y0, (size_t)M * 256 * 4));
  CK(cudaMalloc(&y1, (size_t)M * 256 * 4));
  CK(cudaMalloc(&y512, (size_t)M * 512 * 4));
  int fails = 0;
  dsk::prefill_down_hq_ef_override(0);
  for (bool cs : {false, true}) {
    const dsk::MoeWeights& wcur = cs ? mw_cs : mw;
    for (bool bf16 : {false, true}) {
      const size_t eb = bf16 ? 2 : 4;
      const size_t sbytes = (size_t)M * 256 * eb;
      dsk::prefill_down_hq_ef_override(0);
      dsk::prefill_pure_fp8_override(0, 0, 0, 0, 3);
      CK(cudaMemsetAsync(y0, 0, sbytes, st));
      dsk::moe_prefill_down_at(ws, M, E, wcur, y0, bf16, 0, 256, st, false);
      CK(cudaMemsetAsync(y1, 0, sbytes, st));
      dsk::moe_prefill_down_at(ws, M, E, wcur, y1, bf16, 256, 256, st, false);
      CK(cudaStreamSynchronize(st));
      std::vector<uint8_t> h0(sbytes), h1(sbytes);
      CK(cudaMemcpy(h0.data(), y0, sbytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(h1.data(), y1, sbytes, cudaMemcpyDeviceToHost));
      for (int hq_ef : {0, 1}) {
        dsk::prefill_down_hq_ef_override(hq_ef);
        CK(cudaMemsetAsync(y512, 0, (size_t)M * 512 * eb, st));
        dsk::moe_prefill_down_at(ws, M, E, wcur, y512, bf16, 0, 512, st, false);
        CK(cudaStreamSynchronize(st));
        std::vector<uint8_t> h512((size_t)M * 512 * eb);
        CK(cudaMemcpy(h512.data(), y512, h512.size(), cudaMemcpyDeviceToHost));
        size_t diffs = 0;
        double maxdiff = 0.0;
        if (bf16) {
          // BF16 atomicAdd across 6 concurrent experts is non-associative across CTA layouts (cols=256 vs 512):
          // check tight BF16 rounding tolerance (FP32 bf16=0 above/below verifies 0-ULP bit-exactness).
          const uint16_t* a = reinterpret_cast<const uint16_t*>(h0.data());
          const uint16_t* b2 = reinterpret_cast<const uint16_t*>(h1.data());
          const uint16_t* b = reinterpret_cast<const uint16_t*>(h512.data());
          for (int m = 0; m < M; ++m) {
            for (int c = 0; c < 512; ++c) {
              const uint16_t got = b[(size_t)m * 512 + c];
              const uint16_t ref = c < 256 ? a[(size_t)m * 256 + c] : b2[(size_t)m * 256 + (c - 256)];
              if (got != ref) ++diffs;
              maxdiff = std::max(maxdiff, (double)fabs(bf16_to_f(ref) - bf16_to_f(got)));
            }
          }
          const bool ok = maxdiff <= 0.02;
          printf("    cs=%d bf16=%d hq_ef=%d: diffs=%zu max|diff|=%.6g (tol 0.02)  %s\n", (int)cs, (int)bf16, hq_ef,
                 diffs, maxdiff, ok ? "PASS" : "FAIL");
          fails += !ok;
        } else {
          for (int m = 0; m < M; ++m) {
            for (int c = 0; c < 512; ++c) {
              const uint8_t* got = h512.data() + ((size_t)m * 512 + c) * eb;
              const uint8_t* ref =
                  c < 256 ? h0.data() + ((size_t)m * 256 + c) * eb : h1.data() + ((size_t)m * 256 + (c - 256)) * eb;
              for (size_t b = 0; b < eb; ++b) diffs += got[b] != ref[b];
            }
          }
          const bool ok = diffs == 0;
          printf("    cs=%d bf16=%d hq_ef=%d: diffs=%zu  %s\n", (int)cs, (int)bf16, hq_ef, diffs,
                 ok ? "PASS" : "FAIL");
          fails += !ok;
        }
      }
      {
        // Production UP_V2=8 + DOWN_V2=3 path: 128-row tiles, sub_tiles = 2.
        dsk::prefill_down_hq_ef_override(0);
        dsk::prefill_pure_fp8_override(0, 0, 0, 8, 3);
        CK(cudaMemsetAsync(y512, 0, (size_t)M * 512 * eb, st));
        dsk::moe_prefill_down_at(ws, M, E, wcur, y512, bf16, 0, 512, st, false);
        CK(cudaStreamSynchronize(st));
        std::vector<uint8_t> h512((size_t)M * 512 * eb);
        CK(cudaMemcpy(h512.data(), y512, h512.size(), cudaMemcpyDeviceToHost));
        double maxdiff = 0.0;
        if (bf16) {
          const uint16_t* a = reinterpret_cast<const uint16_t*>(h0.data());
          const uint16_t* b2 = reinterpret_cast<const uint16_t*>(h1.data());
          const uint16_t* b = reinterpret_cast<const uint16_t*>(h512.data());
          for (int m = 0; m < M; ++m) {
            for (int c = 0; c < 512; ++c) {
              const uint16_t got = b[(size_t)m * 512 + c];
              const double h = c < 256 ? bf16_to_f(a[(size_t)m * 256 + c])
                                       : bf16_to_f(b2[(size_t)m * 256 + (c - 256)]);
              maxdiff = std::max(maxdiff, (double)fabs(h - bf16_to_f(got)));
            }
          }
        } else {
          const float* a = reinterpret_cast<const float*>(h0.data());
          const float* b2 = reinterpret_cast<const float*>(h1.data());
          const float* b = reinterpret_cast<const float*>(h512.data());
          for (int m = 0; m < M; ++m) {
            for (int c = 0; c < 512; ++c) {
              const float got = b[(size_t)m * 512 + c];
              const double h = c < 256 ? (double)a[(size_t)m * 256 + c]
                                       : (double)b2[(size_t)m * 256 + (c - 256)];
              maxdiff = std::max(maxdiff, fabs(h - (double)got));
            }
          }
        }
        const double tol = bf16 ? 2e-2 : 1e-3;
        const bool ok = maxdiff < tol;
        printf("    cs=%d bf16=%d t128=1 up_v2=8 down_v2=3: max|diff|=%.4g (tol %.1g)  %s\n", (int)cs,
               (int)bf16, maxdiff, tol, ok ? "PASS" : "FAIL");
        fails += !ok;
      }
    }
  }
  dsk::prefill_down_hq_ef_override(-1);
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  CK(cudaFree(y0));
  CK(cudaFree(y1));
  CK(cudaFree(y512));
  CK(cudaFree(ws));
  CK(cudaFree(xq));
  CK(cudaFree(xs));
  CK(cudaFree(idx));
  CK(cudaFree(wts));
  CK(cudaFree(code));
  CK(cudaFree(wbuf));
  CK(cudaFree(sbuf));
  return fails;
}

static int test_moe_strip_decoupled(cudaStream_t st) {
  printf("[11b] moe_strip_copy_post + moe_strip_rs_reduce loopback\n");
  struct Cfg {
    int M, rq, cols;
    bool use_sh;
    int rank;
  };
  const Cfg cfgs[] = {{16384, 4096, 512, true, 0},
                      {11534, 2884, 512, true, 0},
                      {11534, 2884, 512, true, 3},
                      {4096, 1024, 512, true, 0},
                      {4096, 1024, 384, false, 0}};
  const int ld_out = kDim;
  const uint32_t cap = 8u << 20;
  const uint32_t piece = (cap / 4) & ~127u;
  comm::DevChannel ch{};
  ch.rank = 0;
  ch.cap = cap;
  const size_t flag_count = (size_t)comm::kSlots * (comm::kNumWait + 1);
  comm::Flag* flags_h = nullptr;
  comm::Flag* flags_d = nullptr;
  CK(cudaHostAlloc(&flags_h, flag_count * sizeof(comm::Flag), cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer((void**)&flags_d, flags_h, 0));
  std::memset(flags_h, 0, flag_count * sizeof(comm::Flag));
  for (int p = 0; p < comm::kSlots; ++p) {
    for (int r = 0; r < comm::kRanks; ++r) {
      CK(cudaMalloc(&ch.src[p][r], cap));
      CK(cudaMemset(ch.src[p][r], 0, cap));
    }
    for (int w = 0; w < comm::kNumWait; ++w) ch.wait[p][w] = flags_d + p * (comm::kNumWait + 1) + w;
    ch.post[p] = flags_d + p * (comm::kNumWait + 1) + comm::kNumWait;
  }
  unsigned long long* d_seq;
  unsigned int* d_counters;
  CK(cudaMalloc(&d_seq, 2 * sizeof(unsigned long long)));
  CK(cudaMalloc(&d_counters, 2 * sizeof(unsigned int)));
  ch.seq = d_seq;
  ch.ready = d_seq + 1;
  ch.arrive = d_counters;
  ch.depart = d_counters + 1;
  uint64_t* s_base_dev;
  CK(cudaMalloc(&s_base_dev, sizeof(uint64_t)));
  CK(cudaMemset(d_seq, 0, 2 * sizeof(unsigned long long)));
  CK(cudaMemset(d_counters, 0, 2 * sizeof(unsigned int)));
  CK(cudaMemset(s_base_dev, 0, sizeof(uint64_t)));

  void* y_strip;
  CK(cudaMalloc(&y_strip, (size_t)16384 * 512 * 2));
  __nv_bfloat16* sh_sub;
  __nv_bfloat16* out;
  const size_t max_out = (size_t)4096 * ld_out;
  CK(cudaMalloc(&sh_sub, max_out * 2));
  CK(cudaMalloc(&out, max_out * 2));
  int fails = 0;
  for (const Cfg& cfg : cfgs) {
    const int M = cfg.M, rq = cfg.rq, cols = cfg.cols;
    const int col0 = (M == 11534) ? 512 : 0;
    ch.rank = cfg.rank;
    const size_t qbytes = (size_t)rq * cols * 2;
    const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;
    // Reset the fake channel to seq=10.
    CK(cudaStreamSynchronize(st));
    std::memset(flags_h, 0, flag_count * sizeof(comm::Flag));
    CK(cudaMemset(d_seq, 0, 2 * sizeof(uint64_t)));
    uint64_t seq0 = 10;
    CK(cudaMemcpy(ch.seq, &seq0, sizeof(uint64_t), cudaMemcpyHostToDevice));
    CK(cudaMemset(ch.ready, 0, sizeof(uint64_t)));
    CK(cudaMemset(ch.arrive, 0, sizeof(unsigned int)));
    CK(cudaMemset(ch.depart, 0, sizeof(unsigned int)));
    CK(cudaMemset(s_base_dev, 0, sizeof(uint64_t)));
    CK(cudaStreamSynchronize(st));

    // Host inputs: this rank's strip data and each rank's deterministic contributions.
    std::vector<uint16_t> y_host((size_t)M * cols);
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < cols; ++c) y_host[(size_t)r * cols + c] = det_bf16_w2(cfg.rank, r, c);
    std::vector<uint16_t> sh_host((size_t)rq * ld_out, 0);
    if (cfg.use_sh) {
      for (int r = 0; r < rq; ++r)
        for (int c = 0; c < cols; ++c)
          sh_host[(size_t)r * ld_out + col0 + c] = det_bf16_w2(7, r, c);
      CK(cudaMemcpy(sh_sub, sh_host.data(), sh_host.size() * 2, cudaMemcpyHostToDevice));
    }
    // Reference bf16 output for this channel rank's quarter (rank order 0,1,2,3 then sh_sub).
    std::vector<uint16_t> ref((size_t)rq * cols);
    for (int r = 0; r < rq; ++r) {
      const int gr = cfg.rank * rq + r;
      for (int c = 0; c < cols; ++c) {
        float f = 0.f;
        if (gr < M) {
          f += bf16_to_f(det_bf16_w2(0, gr, c));
          f += bf16_to_f(det_bf16_w2(1, gr, c));
          f += bf16_to_f(det_bf16_w2(2, gr, c));
          f += bf16_to_f(det_bf16_w2(3, gr, c));
        }
        if (cfg.use_sh) f += bf16_to_f(sh_host[(size_t)r * ld_out + col0 + c]);
        ref[(size_t)r * cols + c] = f32_to_bf16_rn_host(f);
      }
    }

    for (int strip_idx = 0; strip_idx < 2; ++strip_idx) {
      const bool discard = strip_idx == 1;
      const bool is_last = strip_idx == 1;
      // Restore y_strip (strip 0 with discard=false zeroes it on consume).
      CK(cudaMemcpyAsync(y_strip, y_host.data(), y_host.size() * 2, cudaMemcpyHostToDevice, st));
      dsk::moe_strip_copy_post(ch, y_strip, M, rq, cols, strip_idx, s_base_dev, discard, st, 48);
      CK(cudaStreamSynchronize(st));
      const uint64_t s_base = 11;
      const uint64_t s0 = s_base + (uint64_t)strip_idx * npieces;
      for (uint32_t i = 0; i < npieces; ++i) {
        const uint32_t len_i =
            (uint32_t)(qbytes - (size_t)i * piece < piece ? qbytes - (size_t)i * piece : piece);
        const int sl = (int)((s0 + i) % comm::kSlots);
        const comm::Flag* f = flags_h + sl * (comm::kNumWait + 1) + comm::kNumWait;
        const uint32_t nb = __atomic_load_n(&f->nbytes, __ATOMIC_ACQUIRE);
        const uint32_t op = __atomic_load_n(&f->op, __ATOMIC_ACQUIRE);
        const uint64_t fs = __atomic_load_n(&f->seq, __ATOMIC_ACQUIRE);
        const bool ok = nb == 4u * len_i && op == (uint32_t)comm::kOpReduceScatter && fs == s0 + i;
        if (!ok) printf("    M=%d strip=%d piece=%u post flag mismatch: nb=%u op=%u seq=%llu\n", M,
                        strip_idx, i, nb, op, (unsigned long long)fs);
        fails += !ok;
      }
      if (!discard) {
        std::vector<uint16_t> y_chk(y_host.size());
        CK(cudaMemcpy(y_chk.data(), y_strip, y_chk.size() * 2, cudaMemcpyDeviceToHost));
        size_t nz = 0;
        for (uint16_t v : y_chk) nz += v != 0;
        if (nz) printf("    M=%d strip=%d y_strip not zeroed: %zu\n", M, strip_idx, nz);
        fails += nz != 0;
      }
      if (M < 4 * rq) {
        // Verify copy_post zero padding for rows >= M in the last quarter's tail (last piece),
        // including DISCARD=true (the send buffer must stay zero padded).
        const uint32_t i_last = npieces - 1;
        const uint32_t len_last =
            (uint32_t)(qbytes - (size_t)i_last * piece < piece ? qbytes - (size_t)i_last * piece : piece);
        const uint32_t pl_last = len_last / 16;
        const int sl = (int)((s0 + i_last) % comm::kSlots);
        std::vector<uint16_t> tail((size_t)(4 * rq - M) * cols);
        const size_t off = (size_t)3 * pl_last * 16 + len_last - tail.size() * 2;
        CK(cudaMemcpy(tail.data(), ch.src[sl][cfg.rank] + off, tail.size() * 2, cudaMemcpyDeviceToHost));
        size_t nz = 0;
        for (uint16_t v : tail) nz += v != 0;
        if (nz) printf("    M=%d cols=%d rank=%d strip=%d padding not zero: %zu\n", M, cols, cfg.rank,
                        strip_idx, nz);
        fails += nz != 0;
      }
      // Simulate the other ranks' arrivals for each piece of this strip.
      for (uint32_t i = 0; i < npieces; ++i) {
        const uint32_t len_i =
            (uint32_t)(qbytes - (size_t)i * piece < piece ? qbytes - (size_t)i * piece : piece);
        const int sl = (int)((s0 + i) % comm::kSlots);
        for (int rk = 0; rk < comm::kRanks; ++rk) {
          if (rk == cfg.rank) continue;
          std::vector<uint16_t> buf((size_t)2 * len_i, 0);
          const size_t qelems = len_i / 2;  // bf16 elements in one quarter's piece
          size_t qe = (size_t)i * (piece / 2);
          int rr = (int)(qe / (size_t)cols);
          int cc = (int)(qe - (size_t)rr * cols);
          for (size_t e = 0; e < qelems; ++e) {
            for (int q = 0; q < 4; ++q) {
              const int gr = q * rq + rr;
              buf[(size_t)q * qelems + e] = gr < M ? det_bf16_w2(rk, gr, cc) : 0;
            }
            if (++cc == cols) {
              cc = 0;
              ++rr;
            }
          }
          CK(cudaMemcpy(ch.src[sl][rk], buf.data(), buf.size() * 2, cudaMemcpyHostToDevice));
        }
        const uint64_t s = s0 + i;
        for (int w = 0; w < comm::kNumWait; ++w)
          __atomic_store_n(&flags_h[sl * (comm::kNumWait + 1) + w].seq, s, __ATOMIC_RELEASE);
      }
      __sync_synchronize();
      CK(cudaMemsetAsync(out, 0, (size_t)rq * ld_out * 2, st));
      dsk::moe_strip_rs_reduce(ch, cfg.use_sh ? sh_sub : nullptr, M, rq, col0, cols, out, ld_out, strip_idx,
                               s_base_dev, is_last, st, 8);
      CK(cudaStreamSynchronize(st));
      uint64_t seq_now = 0;
      CK(cudaMemcpy(&seq_now, ch.seq, sizeof(uint64_t), cudaMemcpyDeviceToHost));
      const uint64_t seq_exp = is_last ? (s0 + npieces - 1) : seq0;
      if (seq_now != seq_exp) printf("    M=%d strip=%d seq=%llu expected %llu\n", M, strip_idx,
                                      (unsigned long long)seq_now, (unsigned long long)seq_exp);
      fails += seq_now != seq_exp;
      std::vector<uint16_t> out_host((size_t)rq * ld_out);
      CK(cudaMemcpy(out_host.data(), out, out_host.size() * 2, cudaMemcpyDeviceToHost));
      size_t diffs = 0;
      for (int r = 0; r < rq; ++r) {
        const uint16_t* g = out_host.data() + (size_t)r * ld_out + col0;
        const uint16_t* e = ref.data() + (size_t)r * cols;
        for (int c = 0; c < cols; ++c) diffs += g[c] != e[c];
      }
      const bool ok = diffs == 0;
      printf("    M=%d rq=%d cols=%d rank=%d sh=%d npieces=%u strip=%d discard=%d is_last=%d: diffs=%zu seq=%llu  %s\n",
             M, rq, cols, cfg.rank, (int)cfg.use_sh, npieces, strip_idx, (int)discard, (int)is_last, diffs,
             (unsigned long long)seq_now, ok ? "PASS" : "FAIL");
      fails += !ok;
    }
  }
  CK(cudaFree(out));
  CK(cudaFree(sh_sub));
  CK(cudaFree(y_strip));
  CK(cudaFree(s_base_dev));
  CK(cudaFree(d_seq));
  CK(cudaFree(d_counters));
  for (int p = 0; p < comm::kSlots; ++p)
    for (int r = 0; r < comm::kRanks; ++r) CK(cudaFree(ch.src[p][r]));
  CK(cudaFreeHost(flags_h));
  return fails;
}

// Wave 3A: persistent warp-specialized MoE up k_moe_up_v8_pipe (96x192x64) + P43A queue + tiles128 order.
static int test_wave3a_moe_up_v8_pipe(cudaStream_t st) {
  printf("[12] moe_prefill_sliced !fp4_act UP_V2=2 vs UP_V2=8 (96x192x64 P43A, CS, ag_slices) cold-L2 64 MiB\n");
  dsk::prefill_up_pipe_min_m_override(1024);
  int fails = 0;
  uint8_t* flush = nullptr;
  const size_t flush_bytes = (size_t)64u << 20;
  CK(cudaMalloc(&flush, flush_bytes));
  const int Ms[4] = {1024, 4096, 11534, 16384};
  for (int ci = 0; ci < 4; ++ci) {
    const int M = Ms[ci];
    const int E = (M == 16384) ? 384 : 64;
    const int P = M * 6;
    const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(M, E);
    const WsOffsets off = ws_offsets(M, E);
    if (off.total != ws_bytes) {
      printf("    workspace offset mismatch M=%d E=%d: calc %zu vs api %zu\n", M, E, off.total, ws_bytes);
      fails++;
      continue;
    }
    const size_t w_b = (size_t)E * kInter * (kDim / 2);
    const size_t s_b = (size_t)E * kInter * (kDim / 32);
    // Distinct w1/w3, s1/s3 and c1/c3 on M=1024 and M=4096 so any matrix mix-up cannot hide.
    const bool split_w = (M == 1024 || M == 4096);
    uint8_t *wbuf = nullptr, *sbuf = nullptr, *w3buf = nullptr, *sbuf3 = nullptr;
    CK(cudaMalloc(&wbuf, w_b));
    CK(cudaMalloc(&sbuf, s_b));
    k_fill_e2m1_small<<<256, 256, 0, st>>>(wbuf, w_b, 71u + (uint32_t)M);
    k_fill_scale_cs_pair<<<32, 256, 0, st>>>(sbuf, s_b, 72u + (uint32_t)M, 124u);
    if (split_w) {
      CK(cudaMalloc(&w3buf, w_b));
      CK(cudaMalloc(&sbuf3, s_b));
      k_fill_e2m1_small<<<256, 256, 0, st>>>(w3buf, w_b, 171u + (uint32_t)M);
      k_fill_scale_cs_pair<<<32, 256, 0, st>>>(sbuf3, s_b, 172u + (uint32_t)M, 123u);
    } else {
      w3buf = wbuf;
      sbuf3 = sbuf;
    }
    dsk::MoeWeights mw{};
    mw.w1 = mw.w2 = wbuf;
    mw.w3 = w3buf;
    mw.s1 = mw.s2 = sbuf;
    mw.s3 = sbuf3;
    // ScaleCode (CS=true) with forced raw-override flags: both the 1-bit code path and the raw
    // fallback path execute; split_w uses distinct tables/bases and distinct raw bit patterns.
    const size_t nc13 = dsk::scale_code_words(E, kInter, kDim / 32);
    uint32_t* code = nullptr;
    uint32_t* code3 = nullptr;
    CK(cudaMalloc(&code, nc13 * sizeof(uint32_t)));
    int cbase = 0;
    dsk::scale_code(sbuf, E, kInter, kDim / 32, code, &cbase, st);
    const size_t kP1 = (size_t)kDim / 64;
    dsk::MoeWeights mw_cs = mw;
    if (split_w) {
      CK(cudaMalloc(&code3, nc13 * sizeof(uint32_t)));
      int cbase3 = 0;
      dsk::scale_code(sbuf3, E, kInter, kDim / 32, code3, &cbase3, st);
      const size_t kB1 = (size_t)dsk::code_block_words(kDim / 64);
      uint32_t fw1 = 0, fw3 = 0;
      CK(cudaMemcpy(&fw1, code + kP1, 4, cudaMemcpyDeviceToHost));
      fw1 |= 3u;  // expert 0, nq16 = 0: raw steps 0 and 1
      CK(cudaMemcpy(code + kP1, &fw1, 4, cudaMemcpyHostToDevice));
      const size_t fl3 = kB1 + kP1;  // expert 0, nq16 = 1
      CK(cudaMemcpy(&fw3, code3 + fl3, 4, cudaMemcpyDeviceToHost));
      fw3 |= 5u;  // raw steps 0 and 2
      CK(cudaMemcpy(code3 + fl3, &fw3, 4, cudaMemcpyHostToDevice));
      mw_cs.c1 = {code, (uint32_t)cbase * 0x01010101u};
      mw_cs.c3 = {code3, (uint32_t)cbase3 * 0x01010101u};
    } else {
      code3 = code;
      uint32_t fw = 0;
      CK(cudaMemcpy(&fw, code + kP1, 4, cudaMemcpyDeviceToHost));
      fw |= 3u;
      CK(cudaMemcpy(code + kP1, &fw, 4, cudaMemcpyHostToDevice));
      mw_cs.c1 = {code, (uint32_t)cbase * 0x01010101u};
      mw_cs.c3 = {code, (uint32_t)cbase * 0x01010101u};
    }

    const size_t nxq = (size_t)M * kDim, nxs = (size_t)M * (kDim / 32);
    uint8_t *xq_lin = nullptr, *xs_lin = nullptr, *xq_sl = nullptr, *xs_sl = nullptr;
    int* idx = nullptr;
    float* wts = nullptr;
    void* ws = nullptr;
    CK(cudaMalloc(&xq_lin, nxq));
    CK(cudaMalloc(&xs_lin, nxs));
    CK(cudaMalloc(&idx, (size_t)P * 4));
    CK(cudaMalloc(&wts, (size_t)P * 4));
    CK(cudaMalloc(&ws, ws_bytes));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq_lin, nxq, 73u + (uint32_t)M);
    k_fill_scale<<<32, 256, 0, st>>>(xs_lin, nxs, 74u + (uint32_t)M);
    k_fill_routes_wave3a<<<(M + 255) / 256, 256, 0, st>>>(idx, wts, M, E);
    const int Q = ((M + 3) / 4 + 7) & ~7;
    if (M == 4096) {
      CK(cudaMalloc(&xq_sl, nxq));
      CK(cudaMalloc(&xs_sl, nxs));
      k_to_slice_major<<<M, 256, 0, st>>>(xq_lin, xs_lin, xq_sl, xs_sl, Q, 2, kDim);
    }
    const size_t hq_bytes = (size_t)P * kInter, hs_bytes = (size_t)P * (kInter / 32);
    dsk::MoePCfg p1;
    p1.phases = 1;
    p1.fp4_act = false;
    dsk::MoePCfg p4;
    p4.phases = 4;
    p4.fp4_act = false;

    for (int S : {1, 2}) {
      if (S == 2 && M != 4096) continue;
      const uint8_t* xq_u = S == 1 ? xq_lin : xq_sl;
      const uint8_t* xs_u = S == 1 ? xs_lin : xs_sl;
      const int ag_q = S == 1 ? 0 : Q;
      dsk::prefill_pure_fp8_override(0, 0, 0, 2, 0);
      dsk::prefill_up_p43a_override(1, 0);
      CK(cudaMemset(ws, 0, ws_bytes));
      dsk::moe_prefill_sliced(xq_lin, xs_lin, M, idx, wts, E, mw, ws, nullptr, st, p1, 1, 0);
      CK(cudaStreamSynchronize(st));
      std::vector<int> ref_pos(P);
      CK(cudaMemcpy(ref_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, (size_t)P * 4,
                    cudaMemcpyDeviceToHost));
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
      CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
      dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, mw, ws, nullptr, st, p4, S, ag_q);
      CK(cudaStreamSynchronize(st));
      std::vector<uint8_t> ref_hq(hq_bytes), ref_hs(hs_bytes);
      CK(cudaMemcpy(ref_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ref_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
      const int reps = M >= 11534 ? 1 : 2;
      float t_v2 = 0.f;
      if (S == 1) {
        dsk::prefill_pure_fp8_override(0, 0, 0, 2, 0);
        dsk::prefill_up_p43a_override(1, 0);
        t_v2 = time_ms_cold(
            [&] {
              dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, mw, ws, nullptr, st, p4, S, ag_q);
            },
            flush, flush_bytes, st, reps);
      }
      struct UpCase {
        int p43a, ord;
      };
      std::vector<UpCase> ucases = {{1, 0}, {0, 0}};
      if (M == 1024) ucases.push_back({1, 1});  // t128_ord = 1 check
      for (int cs = 0; cs < 2; ++cs) {
        const dsk::MoeWeights& wuse = cs ? mw_cs : mw;
        for (const UpCase& uc : ucases) {
          const int p43a = uc.p43a, ord128 = uc.ord;
          dsk::prefill_pure_fp8_override(0, 0, 0, 8, 0);
          dsk::prefill_up_p43a_override(p43a, ord128);
          // Rebuild buckets/scatter with UP_V2=8 so up_work reflects p43a (perm may differ -> mapped diff).
          dsk::moe_prefill_sliced(xq_lin, xs_lin, M, idx, wts, E, wuse, ws, nullptr, st, p1, 1, 0);
          CK(cudaStreamSynchronize(st));
          CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
          CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
          dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, wuse, ws, nullptr, st, p4, S, ag_q);
          CK(cudaStreamSynchronize(st));
          std::vector<uint8_t> got_hq(hq_bytes), got_hs(hs_bytes);
          std::vector<int> got_pos(P);
          CK(cudaMemcpy(got_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, (size_t)P * 4,
                        cudaMemcpyDeviceToHost));
          const size_t dq = diff_u8_mapped(ref_hq, got_hq, ref_pos, got_pos, kInter, P);
          const size_t ds = diff_u8_mapped(ref_hs, got_hs, ref_pos, got_pos, kInter / 32, P);
          const bool ok = dq == 0 && ds == 0;
          float t_v8 = 0.f;
          if (S == 1) {
            dsk::prefill_pure_fp8_override(0, 0, 0, 8, 0);
            dsk::prefill_up_p43a_override(p43a, ord128);
            t_v8 = time_ms_cold(
                [&] {
                  dsk::moe_prefill_sliced(xq_u, xs_u, M, idx, wts, E, wuse, ws, nullptr, st, p4, S, ag_q);
                },
                flush, flush_bytes, st, reps);
          }
          printf("    M=%5d E=%3d ag_slices=%d CS=%d p43a=%d ord=%d: hq diffs=%zu hs diffs=%zu  v2_cold %.3f ms  "
                 "v8_cold %.3f ms  speedup %.2fx %s\n",
                 M, E, S, cs, p43a, ord128, dq, ds, t_v2, t_v8, t_v8 > 0.f ? t_v2 / t_v8 : 0.f,
                 ok ? "PASS" : "FAIL");
          fails += !ok;
        }
      }
    }
    if (M == 1024) {
      // Edge-case routing: c == 0 empty experts, exact c == 96 / c == 97 hot/cold boundary
      // (up_nwork = 9 < 48) and an all--1 route (up_nwork == 0).
      int* eidx = nullptr;
      float* ewts = nullptr;
      CK(cudaMalloc(&eidx, (size_t)P * 4));
      CK(cudaMalloc(&ewts, (size_t)P * 4));
      for (int emode = 0; emode < 2; ++emode) {
        k_fill_routes_edge<<<(M + 255) / 256, 256, 0, st>>>(eidx, ewts, M, E, emode);
        for (int cs = 0; cs < 2; ++cs) {
          const dsk::MoeWeights& wuse = cs ? mw_cs : mw;
          dsk::prefill_pure_fp8_override(0, 0, 0, 2, 0);
          dsk::prefill_up_p43a_override(1, 0);
          CK(cudaMemset(ws, 0, ws_bytes));
          dsk::moe_prefill_sliced(xq_lin, xs_lin, M, eidx, ewts, E, wuse, ws, nullptr, st, p1, 1, 0);
          CK(cudaStreamSynchronize(st));
          std::vector<int> ref_pos(P);
          CK(cudaMemcpy(ref_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, (size_t)P * 4,
                        cudaMemcpyDeviceToHost));
          CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
          CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
          dsk::moe_prefill_sliced(xq_lin, xs_lin, M, eidx, ewts, E, wuse, ws, nullptr, st, p4, 1, 0);
          CK(cudaStreamSynchronize(st));
          std::vector<uint8_t> ref_hq(hq_bytes), ref_hs(hs_bytes);
          CK(cudaMemcpy(ref_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(ref_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
          dsk::prefill_pure_fp8_override(0, 0, 0, 8, 0);
          dsk::prefill_up_p43a_override(1, 0);
          CK(cudaMemset(ws, 0, ws_bytes));
          dsk::moe_prefill_sliced(xq_lin, xs_lin, M, eidx, ewts, E, wuse, ws, nullptr, st, p1, 1, 0);
          CK(cudaStreamSynchronize(st));
          std::vector<int> got_pos(P);
          CK(cudaMemcpy(got_pos.data(), static_cast<uint8_t*>(ws) + off.pos_of, (size_t)P * 4,
                        cudaMemcpyDeviceToHost));
          CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hq, 0xA5, hq_bytes, st));
          CK(cudaMemsetAsync(static_cast<uint8_t*>(ws) + off.hs, 0x5A, hs_bytes, st));
          dsk::moe_prefill_sliced(xq_lin, xs_lin, M, eidx, ewts, E, wuse, ws, nullptr, st, p4, 1, 0);
          CK(cudaStreamSynchronize(st));
          std::vector<uint8_t> got_hq(hq_bytes), got_hs(hs_bytes);
          CK(cudaMemcpy(got_hq.data(), static_cast<uint8_t*>(ws) + off.hq, hq_bytes, cudaMemcpyDeviceToHost));
          CK(cudaMemcpy(got_hs.data(), static_cast<uint8_t*>(ws) + off.hs, hs_bytes, cudaMemcpyDeviceToHost));
          const size_t dq = diff_u8_mapped(ref_hq, got_hq, ref_pos, got_pos, kInter, P);
          const size_t ds = diff_u8_mapped(ref_hs, got_hs, ref_pos, got_pos, kInter / 32, P);
          const bool ok = dq == 0 && ds == 0;
          printf("    M=%5d E=%3d edge_mode=%d CS=%d: hq diffs=%zu hs diffs=%zu  %s\n", M, E, emode, cs, dq,
                 ds, ok ? "PASS" : "FAIL");
          fails += !ok;
        }
      }
      CK(cudaFree(eidx));
      CK(cudaFree(ewts));
    }
    CK(cudaFree(ws));
    CK(cudaFree(xq_lin));
    CK(cudaFree(xs_lin));
    if (xq_sl) CK(cudaFree(xq_sl));
    if (xs_sl) CK(cudaFree(xs_sl));
    CK(cudaFree(idx));
    CK(cudaFree(wts));
    if (split_w) {
      CK(cudaFree(w3buf));
      CK(cudaFree(sbuf3));
      CK(cudaFree(code3));
    }
    CK(cudaFree(wbuf));
    CK(cudaFree(sbuf));
    CK(cudaFree(code));
  }
  CK(cudaFree(flush));
  dsk::prefill_up_pipe_min_m_override(-1);
  dsk::prefill_up_p43a_override(-1, -1);
  dsk::prefill_pure_fp8_override(0, 0, 0, 0, 0);
  return fails;
}

static int test_wave2_moe_dnrs(cudaStream_t st) {
  int fails = 0;
  fails += test_moe_down_v5_at10(st);
  fails += test_moe_strip_decoupled(st);
  return fails;
}

int main() {
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  int fails = 0;
  fails += test_gemm_fp8(st);
  fails += test_gemm_fp8_m192(st);
  fails += test_gemm_woa(st);
  fails += test_moe_up(st);
  fails += test_moe_down(st);
  fails += test_hc_boundary(st);
  fails += test_wqa_wkv_small_m(st);
  fails += test_wide_opt_moe(st);
  fails += test_dspark_skip_dup_moe(st);
  fails += test_cublaslt_mxfp8_parity(st);
  fails += test_mhc_skip_h4b_parity(st);
  fails += test_wave2_moe_dnrs(st);
  fails += test_wave3a_moe_up_v8_pipe(st);
  CK(cudaStreamDestroy(st));
  printf("%s (%d failures)\n", fails == 0 ? "ALL PURE-FP8 PORT TESTS PASSED" : "PURE-FP8 PORT TESTS FAILED", fails);
  return fails == 0 ? 0 : 1;
}
