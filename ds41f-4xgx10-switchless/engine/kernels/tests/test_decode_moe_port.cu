// GPU 0-ULP verification of the tu95 decode MoE port into pico-w4 (all env-gated / default OFF):
//   - M = 1..8: baseline (up_opt=0, up16_opt=0, dn_opt=0) vs (1, 1, 1, fused=0)
//   - M = 1..8: fused r8 vs baseline, and side-by-side timing up_v2+down_v2_54 vs fused_r8
//   - M = 9, 12, 16: baseline vs unfused optimized (1, 1, 1, 0) and fused (1, 1, 1, 9)
//   - both moe() (pre-routed idx/wts) and moe_routed() (logits/bias router)
//   - both raw scales (cs = false: no ScaleCode pointers) and coded scales (cs = true: dsk::scale_code)
// Exact FP32 match is required (0-ULP, memcmp-style bit equality).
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

namespace dsk {
void gemv_fp8_p2_override(int mode);
}

#define CK(x)                                                                                         \
  do {                                                                                                \
    cudaError_t _e = (x);                                                                             \
    if (_e != cudaSuccess) {                                                                          \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));          \
      exit(1);                                                                                        \
    }                                                                                                 \
  } while (0)

static constexpr int kDim = 5120;
static constexpr int kInter = 576;
static constexpr int kE = 16;
static constexpr int kTopK = 6;
static constexpr int kMmax = 16;

static __device__ __forceinline__ uint32_t h32(uint64_t x, uint32_t s) {
  x = (x + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)s * 0xD1B54A32D192ED03ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return (uint32_t)(x >> 16);
}

// Finite small e4m3 bytes (sign + exponent <= 7, never NaN).
__global__ void k_fill_e4m3(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = h32(i, s);
    p[i] = (uint8_t)((h & 0x80u) | (h & 0x3Fu));
  }
}

// Finite positive e2m1 nibbles 0..3 (0, 0.5, 1, 1.5), low nibble first.
__global__ void k_fill_e2m1(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    p[i] = (uint8_t)(h32(i, s) & 0x33u);
  }
}

// Plain ue8m0 scales in {124, 125, 126, 127}.
__global__ void k_fill_scale(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)(124 + (h32(i, s) % 4u));
}

// Mostly {126, 127} (the coded pair) with occasional {124, 125} outliers to exercise the raw-scale
// fallback path of the ScaleCode kernels.
__global__ void k_fill_scale_coded(uint8_t* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t r = h32(i, s) % 16u;
    p[i] = (uint8_t)(r < 7 ? 126 : r < 14 ? 127 : r == 14 ? 124 : 125);
  }
}

static float frnd(uint32_t& r) {
  r = r * 1664525u + 1013904223u;
  return (float)(r >> 8) / (float)(1u << 24);
}

__global__ void k_fill_bf16(__nv_bfloat16* p, size_t n, uint32_t s) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t h = h32(i, s);
    const float v = (float)(h & 0xFFFFu) / 32768.0f - 1.0f;
    p[i] = __float2bfloat16_rn(v);
  }
}

// Target 2-A: persistent cross-tile FP8 GEMV (k_gemv_fp8_norm_p<RB, NORM>) 0-ULP check and timing
// on all 3 C1 solo decode shapes, M = 1, 2, 4, 6, 8: baseline mode=0 vs new kernel mode=3.
static int test_gemv_fp8_p2() {
  int fails = 0;
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  constexpr int Mmax = 16;
  const size_t flush_bytes = 64ull << 20;
  uint8_t* flush;
  CK(cudaMalloc(&flush, flush_bytes));

  auto cmp_buf = [&](int M, const char* label, size_t bytes, const void* a, const void* b) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CK(cudaMemcpy(ha.data(), a, bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), b, bytes, cudaMemcpyDeviceToHost));
    size_t diff = 0;
    for (size_t i = 0; i < bytes; ++i)
      if (ha[i] != hb[i]) ++diff;
    const bool ok = diff == 0;
    fails += !ok;
    printf("    M=%2d %-20s bytes=%6zu diff=%zu %s\n", M, label, bytes, diff, ok ? "PASS" : "FAIL");
  };

  auto bench = [&](int mode, auto&& call) -> float {
    dsk::gemv_fp8_p2_override(mode);
    std::vector<float> ts;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (int i = 0; i < 10; ++i) {
      CK(cudaMemsetAsync(flush, 0x5A, flush_bytes, st));
      CK(cudaEventRecord(e0, st));
      call();
      CK(cudaEventRecord(e1, st));
      CK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      ts.push_back(ms);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::sort(ts.begin(), ts.end());
    return 0.5f * (ts[4] + ts[5]);
  };

  auto alloc_tiled = [&](int N, int K, uint32_t seed, uint8_t*& W, uint8_t*& S) {
    uint8_t* src;
    CK(cudaMalloc(&src, (size_t)N * K));
    CK(cudaMalloc(&W, (size_t)N * K));
    CK(cudaMalloc(&S, (size_t)(N / 32) * (K / 32)));
    k_fill_e4m3<<<256, 256, 0, st>>>(src, (size_t)N * K, seed);
    dsk::tile_fp8(src, W, N, K, st);
    k_fill_scale<<<64, 256, 0, st>>>(S, (size_t)(N / 32) * (K / 32), seed + 7);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(st));
    CK(cudaFree(src));
  };

  printf("[P2] Target 2-A persistent cross-tile FP8 GEMV: mode 0 vs mode 3, M=1,2,4,6,8\n");
  // ---- wo_b: !NORM, 1 segment, N=5120 K=2048 wk=16 ----
  {
    const int N = 5120, K = 2048, WK = 16;
    uint8_t *W, *S, *xq, *xs;
    __nv_bfloat16 *y0, *y3;
    alloc_tiled(N, K, 1001, W, S);
    CK(cudaMalloc(&xq, (size_t)Mmax * K));
    CK(cudaMalloc(&xs, (size_t)Mmax * (K / 32)));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, (size_t)Mmax * K, 1011);
    k_fill_scale<<<16, 256, 0, st>>>(xs, (size_t)Mmax * (K / 32), 1012);
    CK(cudaMalloc(&y0, (size_t)Mmax * N * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&y3, (size_t)Mmax * N * sizeof(__nv_bfloat16)));
    dsk::GemvCfg cfg{1, 1, WK};
    cfg.tiled = true;
    printf("  wo_b (!NORM, 1 seg: N=%d K=%d wk=%d)\n", N, K, WK);
    for (int M : {1, 2, 4, 6, 8}) {
      dsk::gemv_fp8_p2_override(0);
      CK(cudaMemsetAsync(y0, 0xCC, (size_t)M * N * 2, st));
      dsk::gemv_fp8(xq, xs, M, W, S, N, K, y0, cfg, st);
      dsk::gemv_fp8_p2_override(3);
      CK(cudaMemsetAsync(y3, 0xCC, (size_t)M * N * 2, st));
      dsk::gemv_fp8(xq, xs, M, W, S, N, K, y3, cfg, st);
      CK(cudaStreamSynchronize(st));
      cmp_buf(M, "wo_b !NORM", (size_t)M * N * 2, y0, y3);
    }
    const double bytes = (double)N * K;
    const float t0 = bench(0, [&]() { dsk::gemv_fp8(xq, xs, 1, W, S, N, K, y3, cfg, st); });
    const float t3 = bench(3, [&]() { dsk::gemv_fp8(xq, xs, 1, W, S, N, K, y3, cfg, st); });
    printf("    timing wo_b M=1: mode0=%.4f ms (%.1f GB/s)  mode3=%.4f ms (%.1f GB/s)\n", t0,
           bytes / (t0 * 1e6), t3, bytes / (t3 * 1e6));
    CK(cudaFree(W)); CK(cudaFree(S)); CK(cudaFree(xq)); CK(cudaFree(xs));
    CK(cudaFree(y0)); CK(cudaFree(y3));
  }

  // ---- L = p1 - p0 == 1 (K=1024) and == 4 (K=4096), !NORM, N=5120, wk=16: single-step + wr_nxt2 and
  //      even nch=2 (nxt_in_bb == false) paths, M=1,8 ----
  for (int K : {1024, 4096}) {
    const int N = 5120, WK = 16;
    uint8_t *W, *S, *xq, *xs;
    __nv_bfloat16 *y0, *y3;
    alloc_tiled(N, K, 1100 + K, W, S);
    CK(cudaMalloc(&xq, (size_t)Mmax * K));
    CK(cudaMalloc(&xs, (size_t)Mmax * (K / 32)));
    k_fill_e4m3<<<256, 256, 0, st>>>(xq, (size_t)Mmax * K, 1111 + K);
    k_fill_scale<<<64, 256, 0, st>>>(xs, (size_t)Mmax * (K / 32), 1112 + K);
    CK(cudaMalloc(&y0, (size_t)Mmax * N * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&y3, (size_t)Mmax * N * sizeof(__nv_bfloat16)));
    dsk::GemvCfg cfg{1, 1, WK};
    cfg.tiled = true;
    printf("  wo_b (!NORM, 1 seg, L=%d: N=%d K=%d wk=%d)\n", K / 1024, N, K, WK);
    for (int M : {1, 8}) {
      dsk::gemv_fp8_p2_override(0);
      CK(cudaMemsetAsync(y0, 0xCC, (size_t)M * N * 2, st));
      dsk::gemv_fp8(xq, xs, M, W, S, N, K, y0, cfg, st);
      dsk::gemv_fp8_p2_override(3);
      CK(cudaMemsetAsync(y3, 0xCC, (size_t)M * N * 2, st));
      dsk::gemv_fp8(xq, xs, M, W, S, N, K, y3, cfg, st);
      CK(cudaStreamSynchronize(st));
      cmp_buf(M, "wo_b L", (size_t)M * N * 2, y0, y3);
    }
    CK(cudaFree(W)); CK(cudaFree(S)); CK(cudaFree(xq)); CK(cudaFree(xs));
    CK(cudaFree(y0)); CK(cudaFree(y3));
  }

  // ---- wq_b + ix_wqb and wqa + wkv: NORM, 2 segments ----
  struct NormShape { int N0, N1, K, wk; const char* name; };
  const NormShape nshapes[2] = {{4096, 128, 1280, 8, "wq_b+ix_wqb"}, {320, 128, 5120, 16, "wqa+wkv"}};
  for (const NormShape& sh : nshapes) {
    const int N0 = sh.N0, N1 = sh.N1, K = sh.K;
    uint8_t *W0, *S0, *W1, *S1;
    alloc_tiled(N0, K, 2000 + (uint32_t)N0, W0, S0);
    alloc_tiled(N1, K, 3000 + (uint32_t)N1, W1, S1);
    __nv_bfloat16 *x, *nw, *y0a, *y0b, *y3a, *y3b, *yo0, *yo3;
    uint8_t *q0, *q3, *qs0, *qs3;
    CK(cudaMalloc(&x, (size_t)Mmax * K * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&nw, (size_t)K * sizeof(__nv_bfloat16)));
    k_fill_bf16<<<64, 256, 0, st>>>(x, (size_t)Mmax * K, 4001);
    k_fill_bf16<<<8, 256, 0, st>>>(nw, (size_t)K, 4002);
    CK(cudaMalloc(&y0a, (size_t)Mmax * N0 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&y0b, (size_t)Mmax * N1 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&y3a, (size_t)Mmax * N0 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&y3b, (size_t)Mmax * N1 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&yo0, (size_t)Mmax * K * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&yo3, (size_t)Mmax * K * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&q0, (size_t)Mmax * K));
    CK(cudaMalloc(&q3, (size_t)Mmax * K));
    CK(cudaMalloc(&qs0, (size_t)Mmax * (K / 32)));
    CK(cudaMalloc(&qs3, (size_t)Mmax * (K / 32)));
    dsk::GemvCfg cfg{1, 1, sh.wk};
    cfg.tiled = true;
    printf("  %s (NORM, 2 segs: N0=%d N1=%d K=%d wk=%d)\n", sh.name, N0, N1, K, sh.wk);
    for (int M : {1, 2, 4, 6, 8, 9, 16}) {
      dsk::Fp8Seg sg0[2] = {{W0, S0, y0a, N0}, {W1, S1, y0b, N1}};
      dsk::Fp8Seg sg3[2] = {{W0, S0, y3a, N0}, {W1, S1, y3b, N1}};
      dsk::gemv_fp8_p2_override(0);
      CK(cudaMemsetAsync(y0a, 0xCC, (size_t)M * N0 * 2, st));
      CK(cudaMemsetAsync(y0b, 0xCC, (size_t)M * N1 * 2, st));
      CK(cudaMemsetAsync(yo0, 0xCC, (size_t)M * K * 2, st));
      CK(cudaMemsetAsync(q0, 0xCC, (size_t)M * K, st));
      CK(cudaMemsetAsync(qs0, 0xCC, (size_t)M * (K / 32), st));
      dsk::gemv_fp8_norm(x, nw, 1e-6f, M, sg0, 2, K, cfg, st, yo0, q0, qs0);
      dsk::gemv_fp8_p2_override(3);
      CK(cudaMemsetAsync(y3a, 0xCC, (size_t)M * N0 * 2, st));
      CK(cudaMemsetAsync(y3b, 0xCC, (size_t)M * N1 * 2, st));
      CK(cudaMemsetAsync(yo3, 0xCC, (size_t)M * K * 2, st));
      CK(cudaMemsetAsync(q3, 0xCC, (size_t)M * K, st));
      CK(cudaMemsetAsync(qs3, 0xCC, (size_t)M * (K / 32), st));
      dsk::gemv_fp8_norm(x, nw, 1e-6f, M, sg3, 2, K, cfg, st, yo3, q3, qs3);
      CK(cudaStreamSynchronize(st));
      cmp_buf(M, "seg0 out bf16", (size_t)M * N0 * 2, y0a, y3a);
      cmp_buf(M, "seg1 out bf16", (size_t)M * N1 * 2, y0b, y3b);
      cmp_buf(M, "y_out normed bf16", (size_t)M * K * 2, yo0, yo3);
      cmp_buf(M, "q_out fp8", (size_t)M * K, q0, q3);
      cmp_buf(M, "qs_out scales", (size_t)M * (K / 32), qs0, qs3);
    }
    dsk::Fp8Seg sgt[2] = {{W0, S0, y3a, N0}, {W1, S1, y3b, N1}};
    const double bytes = (double)(N0 + N1) * K;
    const float t0 = bench(0, [&]() {
      dsk::gemv_fp8_norm(x, nw, 1e-6f, 1, sgt, 2, K, cfg, st, yo3, q3, qs3);
    });
    const float t3 = bench(3, [&]() {
      dsk::gemv_fp8_norm(x, nw, 1e-6f, 1, sgt, 2, K, cfg, st, yo3, q3, qs3);
    });
    printf("    timing %s M=1: mode0=%.4f ms (%.1f GB/s)  mode3=%.4f ms (%.1f GB/s)\n", sh.name, t0,
           bytes / (t0 * 1e6), t3, bytes / (t3 * 1e6));
    CK(cudaFree(W0)); CK(cudaFree(S0)); CK(cudaFree(W1)); CK(cudaFree(S1));
    CK(cudaFree(x)); CK(cudaFree(nw));
    CK(cudaFree(y0a)); CK(cudaFree(y0b)); CK(cudaFree(y3a)); CK(cudaFree(y3b));
    CK(cudaFree(yo0)); CK(cudaFree(yo3)); CK(cudaFree(q0)); CK(cudaFree(q3));
    CK(cudaFree(qs0)); CK(cudaFree(qs3));
  }
  dsk::gemv_fp8_p2_override(-1);
  CK(cudaFree(flush));
  CK(cudaStreamDestroy(st));
  return fails;
}

int main() {
  cudaStream_t st;
  CK(cudaStreamCreate(&st));
  const int p2_fails = test_gemv_fp8_p2();
  setenv("DSGB10_MOE_DN_M", "8", 1);  // exercise k_moe_down_v2_54 on M = 5..8
  unsetenv("DSGB10_FUSED_MOE_R8");

  const size_t w_bytes = (size_t)kE * kInter * kDim / 2;   // w1/w3/w2 per-matrix bytes (all equal)
  const size_t s_bytes = (size_t)kE * kInter * (kDim / 32);  // per-matrix tiled scale bytes (all equal)
  const size_t sh_bytes = (size_t)kInter * kDim;

  // ---- routed FP4 experts: raw source -> tile_fp4 -> tiled weights/scales ----
  uint8_t *src_w, *src_s;
  CK(cudaMalloc(&src_w, std::max(w_bytes, sh_bytes)));
  CK(cudaMalloc(&src_s, s_bytes));
  uint8_t *w1, *s1, *w3, *s3, *w2, *s2;
  CK(cudaMalloc(&w1, w_bytes)); CK(cudaMalloc(&s1, s_bytes));
  CK(cudaMalloc(&w3, w_bytes)); CK(cudaMalloc(&s3, s_bytes));
  CK(cudaMalloc(&w2, w_bytes)); CK(cudaMalloc(&s2, s_bytes));

  auto make_fp4 = [&](uint8_t* wt, uint8_t* tds, int N, int K, uint32_t seed) {
    k_fill_e2m1<<<256, 256, 0, st>>>(src_w, w_bytes, seed);
    k_fill_scale_coded<<<64, 256, 0, st>>>(src_s, s_bytes, seed + 1);
    dsk::tile_fp4(src_w, src_s, wt, tds, N, K, st);
    CK(cudaGetLastError());
  };
  make_fp4(w1, s1, kE * kInter, kDim, 101);
  make_fp4(w3, s3, kE * kInter, kDim, 201);
  make_fp4(w2, s2, kE * kDim, kInter, 301);

  // ---- shared expert: FP8 tiled weights + [N/32][K/32] scales ----
  uint8_t *shw1, *shs1, *shw3, *shs3, *shw2, *shs2;
  CK(cudaMalloc(&shw1, sh_bytes)); CK(cudaMalloc(&shs1, (size_t)(kInter / 32) * (kDim / 32)));
  CK(cudaMalloc(&shw3, sh_bytes)); CK(cudaMalloc(&shs3, (size_t)(kInter / 32) * (kDim / 32)));
  CK(cudaMalloc(&shw2, sh_bytes)); CK(cudaMalloc(&shs2, (size_t)(kDim / 32) * (kInter / 32)));
  {
    k_fill_e4m3<<<256, 256, 0, st>>>(src_w, sh_bytes, 401);
    dsk::tile_fp8(src_w, shw1, kInter, kDim, st);
    k_fill_e4m3<<<256, 256, 0, st>>>(src_w, sh_bytes, 402);
    dsk::tile_fp8(src_w, shw3, kInter, kDim, st);
    k_fill_e4m3<<<256, 256, 0, st>>>(src_w, sh_bytes, 403);
    dsk::tile_fp8(src_w, shw2, kDim, kInter, st);
    k_fill_scale<<<8, 256, 0, st>>>(shs1, (size_t)(kInter / 32) * (kDim / 32), 411);
    k_fill_scale<<<8, 256, 0, st>>>(shs3, (size_t)(kInter / 32) * (kDim / 32), 412);
    k_fill_scale<<<8, 256, 0, st>>>(shs2, (size_t)(kDim / 32) * (kInter / 32), 413);
    CK(cudaGetLastError());
  }
  CK(cudaStreamSynchronize(st));
  CK(cudaFree(src_w));
  CK(cudaFree(src_s));

  // ---- synthetic MXFP4 copies of the shared expert (tiled FP4 weights + ue8m0 scales) ----
  const size_t sh4_w_bytes = sh_bytes / 2;
  const size_t sh4_s_bytes = sh_bytes / 32;
  uint8_t *sh4w1, *sh4s1, *sh4w3, *sh4s3, *sh4w2, *sh4s2;
  CK(cudaMalloc(&sh4w1, sh4_w_bytes)); CK(cudaMalloc(&sh4s1, sh4_s_bytes));
  CK(cudaMalloc(&sh4w3, sh4_w_bytes)); CK(cudaMalloc(&sh4s3, sh4_s_bytes));
  CK(cudaMalloc(&sh4w2, sh4_w_bytes)); CK(cudaMalloc(&sh4s2, sh4_s_bytes));
  {
    k_fill_e2m1<<<256, 256, 0, st>>>(sh4w1, sh4_w_bytes, 601);
    k_fill_e2m1<<<256, 256, 0, st>>>(sh4w3, sh4_w_bytes, 602);
    k_fill_e2m1<<<256, 256, 0, st>>>(sh4w2, sh4_w_bytes, 603);
    k_fill_scale_coded<<<64, 256, 0, st>>>(sh4s1, sh4_s_bytes, 611);
    k_fill_scale_coded<<<64, 256, 0, st>>>(sh4s3, sh4_s_bytes, 612);
    k_fill_scale_coded<<<64, 256, 0, st>>>(sh4s2, sh4_s_bytes, 613);
    CK(cudaGetLastError());
  }
  CK(cudaStreamSynchronize(st));

  dsk::MoeWeights mw_raw{};
  mw_raw.w1 = w1; mw_raw.s1 = s1;
  mw_raw.w3 = w3; mw_raw.s3 = s3;
  mw_raw.w2 = w2; mw_raw.s2 = s2;
  mw_raw.sh_w1 = shw1; mw_raw.sh_s1 = shs1;
  mw_raw.sh_w3 = shw3; mw_raw.sh_s3 = shs3;
  mw_raw.sh_w2 = shw2; mw_raw.sh_s2 = shs2;

  // ---- coded scales via dsk::scale_code on the tiled scale tensors ----
  const size_t n13 = dsk::scale_code_words(kE, kInter, kDim / 32);
  const size_t n2 = dsk::scale_code_words(kE, kDim, kInter / 32);
  uint32_t* code;
  CK(cudaMalloc(&code, (2 * n13 + n2) * sizeof(uint32_t)));
  int b1 = 0, b3 = 0, b2 = 0;
  const double sh1 = dsk::scale_code(s1, kE, kInter, kDim / 32, code, &b1, st);
  const double sh3 = dsk::scale_code(s3, kE, kInter, kDim / 32, code + n13, &b3, st);
  const double sh2 = dsk::scale_code(s2, kE, kDim, kInter / 32, code + 2 * n13, &b2, st);
  printf("decode MoE port test: E=%d coded shares w1=%.3f w3=%.3f w2=%.3f bases=%d/%d/%d\n", kE, sh1, sh3, sh2, b1,
         b3, b2);
  dsk::MoeWeights mw_coded = mw_raw;
  mw_coded.c1 = {code, (uint32_t)b1 * 0x01010101u};
  mw_coded.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
  mw_coded.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};

  dsk::MoeWeights mw4_raw = mw_raw;
  mw4_raw.sh_w1_4 = sh4w1; mw4_raw.sh_s1_4 = sh4s1;
  mw4_raw.sh_w3_4 = sh4w3; mw4_raw.sh_s3_4 = sh4s3;
  mw4_raw.sh_w2_4 = sh4w2; mw4_raw.sh_s2_4 = sh4s2;
  const size_t sn13 = dsk::scale_code_words(1, kInter, kDim / 32);
  const size_t sn2 = dsk::scale_code_words(1, kDim, kInter / 32);
  uint32_t* shcode;
  CK(cudaMalloc(&shcode, (2 * sn13 + sn2) * sizeof(uint32_t)));
  int sb1 = 0, sb3 = 0, sb2 = 0;
  dsk::scale_code(sh4s1, 1, kInter, kDim / 32, shcode, &sb1, st);
  dsk::scale_code(sh4s3, 1, kInter, kDim / 32, shcode + sn13, &sb3, st);
  dsk::scale_code(sh4s2, 1, kDim, kInter / 32, shcode + 2 * sn13, &sb2, st);
  dsk::MoeWeights mw4_coded = mw4_raw;
  mw4_coded.c1 = mw_coded.c1; mw4_coded.c3 = mw_coded.c3; mw4_coded.c2 = mw_coded.c2;
  mw4_coded.sh_c1 = {shcode, (uint32_t)sb1 * 0x01010101u};
  mw4_coded.sh_c3 = {shcode + sn13, (uint32_t)sb3 * 0x01010101u};
  mw4_coded.sh_c2 = {shcode + 2 * sn13, (uint32_t)sb2 * 0x01010101u};
  printf("decode MoE port test: MXFP4 shared scales coded sbases=%d/%d/%d\n", sb1, sb3, sb2);

  // ---- activations ----
  uint8_t *xq, *xs;
  CK(cudaMalloc(&xq, (size_t)kMmax * kDim));
  CK(cudaMalloc(&xs, (size_t)kMmax * (kDim / 32)));
  k_fill_e4m3<<<256, 256, 0, st>>>(xq, (size_t)kMmax * kDim, 501);
  k_fill_scale<<<8, 256, 0, st>>>(xs, (size_t)kMmax * (kDim / 32), 502);
  CK(cudaGetLastError());

  // ---- pre-routed idx / wts (moe) and logits / bias (moe_routed) ----
  std::vector<int> hidx((size_t)kMmax * kTopK);
  std::vector<float> hwts((size_t)kMmax * kTopK);
  for (int r = 0; r < kMmax; ++r)
    for (int k = 0; k < kTopK; ++k) {
      hidx[r * kTopK + k] = (r * 5 + k * 3) % kE;
      hwts[r * kTopK + k] = 0.12f + 0.07f * (float)k + 0.01f * (float)(r % 3);
    }
  std::vector<float> hlog((size_t)kMmax * kE), hbias(kE);
  uint32_t rng = 0x12345678u;
  for (auto& v : hlog) v = 6.f * frnd(rng) - 3.f;
  for (auto& v : hbias) v = 0.8f * frnd(rng) - 0.4f;
  int* didx; float *dwts, *dlog, *dbias;
  CK(cudaMalloc(&didx, hidx.size() * sizeof(int)));
  CK(cudaMalloc(&dwts, hwts.size() * sizeof(float)));
  CK(cudaMalloc(&dlog, hlog.size() * sizeof(float)));
  CK(cudaMalloc(&dbias, hbias.size() * sizeof(float)));
  CK(cudaMemcpy(didx, hidx.data(), hidx.size() * sizeof(int), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dwts, hwts.data(), hwts.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dlog, hlog.data(), hlog.size() * sizeof(float), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dbias, hbias.data(), hbias.size() * sizeof(float), cudaMemcpyHostToDevice));

  // ---- workspace and outputs ----
  const size_t ws_bytes = dsk::moe_workspace_bytes();
  void* ws;
  float *dy_ref, *dy_got;
  CK(cudaMalloc(&ws, ws_bytes));
  CK(cudaMalloc(&dy_ref, (size_t)kMmax * kDim * sizeof(float)));
  CK(cudaMalloc(&dy_got, (size_t)kMmax * kDim * sizeof(float)));

  auto run_once = [&](int M, bool coded, bool routed, int up_opt, int up16_opt, int dn_opt, int fused_min,
                      float* out, int r8_min = 0, bool use_sh4 = false) {
    if (r8_min > 0) {
      char buf[16];
      snprintf(buf, sizeof(buf), "%d", r8_min);
      setenv("DSGB10_FUSED_MOE_R8", buf, 1);
    } else {
      unsetenv("DSGB10_FUSED_MOE_R8");
    }
    dsk::moe_decode_port_override(up_opt, up16_opt, dn_opt, fused_min);
    CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
    CK(cudaMemsetAsync(out, 0xFF, (size_t)M * kDim * sizeof(float), st));
    dsk::MoeCfg cfg{};
    const dsk::MoeWeights& mw = use_sh4 ? (coded ? mw4_coded : mw4_raw) : (coded ? mw_coded : mw_raw);
    if (routed)
      dsk::moe_routed(xq, xs, M, dlog, dbias, kE, 1.5f, mw, ws, out, cfg, st, nullptr, nullptr);
    else
      dsk::moe(xq, xs, M, didx, dwts, mw, ws, out, cfg, st);
    CK(cudaStreamSynchronize(st));
  };

  auto compare = [&](int M, bool coded, bool routed, const char* label, int up_opt, int up16_opt, int dn_opt,
                     int fused_min, int& fails, int r8_min = 0, bool use_sh4 = false) {
    run_once(M, coded, routed, 0, 0, 0, 0, dy_ref, 0, use_sh4);
    run_once(M, coded, routed, up_opt, up16_opt, dn_opt, fused_min, dy_got, r8_min, use_sh4);
    std::vector<float> ref((size_t)M * kDim), got((size_t)M * kDim);
    CK(cudaMemcpy(ref.data(), dy_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), dy_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t diff = 0;
    float maxabs = 0.f;
    for (size_t i = 0; i < ref.size(); ++i) {
      uint32_t a, b;
      memcpy(&a, &ref[i], 4);
      memcpy(&b, &got[i], 4);
      if (a != b) {
        ++diff;
        const float d = fabsf(ref[i] - got[i]);
        if (d > maxabs) maxabs = d;
      }
    }
    const bool ok = diff == 0;
    fails += !ok;
    printf("    M=%2d %-6s cs=%d %-9s: mismatches=%zu max|diff|=%.6g %s\n", M, routed ? "routed" : "idx/wts",
           (int)coded, label, diff, maxabs, ok ? "PASS" : "FAIL");
  };

  int fails = p2_fails;
  printf("[1] M=1..8: baseline (0,0,0,0) vs optimized (1,1,1,0) [unfused k_moe_up_v2 + down v2]\n");
  for (int M = 1; M <= 8; ++M)
    for (int routed = 0; routed < 2; ++routed)
      for (int coded = 0; coded < 2; ++coded)
        compare(M, coded != 0, routed != 0, "up+dn opt", 1, 1, 1, 0, fails);

  printf("[2b] M=1..8: fused r8 (DSGB10_FUSED_MOE_R8=1) vs baseline\n");
  for (int M = 1; M <= 8; ++M)
    for (int routed = 0; routed < 2; ++routed)
      for (int coded = 0; coded < 2; ++coded)
        compare(M, coded != 0, routed != 0, "fused r8", 1, 1, 1, 0, fails, 1);

  printf("[2c] MXFP4 shared expert (sh_w1_4/sh_w3_4/sh_w2_4): up_v2+down_v2_54 and fused r8 (M=1..8),\n");
  printf("     up16+down16 and fused r16 (M=9,16) vs baseline\n");
  for (int M = 1; M <= 8; ++M)
    for (int routed = 0; routed < 2; ++routed)
      for (int coded = 0; coded < 2; ++coded) {
        compare(M, coded != 0, routed != 0, "up+dn54 sh4", 1, 1, 1, 0, fails, 0, true);
        compare(M, coded != 0, routed != 0, "fused r8 sh4", 1, 1, 1, 0, fails, 1, true);
      }
  for (int M : {9, 16})
    for (int routed = 0; routed < 2; ++routed)
      for (int coded = 0; coded < 2; ++coded) {
        compare(M, coded != 0, routed != 0, "up16+dn sh4", 1, 1, 1, 0, fails, 0, true);
        compare(M, coded != 0, routed != 0, "fused r16 sh4", 1, 1, 1, 9, fails, 0, true);
      }

  printf("[2] M=9,12,16: baseline vs unfused optimized (1,1,1,0) and fused (1,1,1,9)\n");
  for (int M : {9, 12, 16})
    for (int routed = 0; routed < 2; ++routed)
      for (int coded = 0; coded < 2; ++coded) {
        compare(M, coded != 0, routed != 0, "up16+dn opt", 1, 1, 1, 0, fails);
        compare(M, coded != 0, routed != 0, "fused r16", 1, 1, 1, 9, fails);
      }

  auto time_mode = [&](int M, bool coded, bool routed, bool use_sh4, int r8_min, int iters) -> float {
    if (r8_min > 0) {
      char buf[16];
      snprintf(buf, sizeof(buf), "%d", r8_min);
      setenv("DSGB10_FUSED_MOE_R8", buf, 1);
    } else {
      unsetenv("DSGB10_FUSED_MOE_R8");
    }
    dsk::moe_decode_port_override(1, 1, 1, 0);
    CK(cudaMemsetAsync(ws, 0, ws_bytes, st));
    dsk::MoeCfg cfg{};
    const dsk::MoeWeights& mw = use_sh4 ? (coded ? mw4_coded : mw4_raw) : (coded ? mw_coded : mw_raw);
    auto call = [&]() {
      if (routed)
        dsk::moe_routed(xq, xs, M, dlog, dbias, kE, 1.5f, mw, ws, dy_got, cfg, st, nullptr, nullptr);
      else
        dsk::moe(xq, xs, M, didx, dwts, mw, ws, dy_got, cfg, st);
    };
    for (int i = 0; i < 5; ++i) call();
    CK(cudaStreamSynchronize(st));
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    CK(cudaEventRecord(ev0, st));
    for (int i = 0; i < iters; ++i) call();
    CK(cudaEventRecord(ev1, st));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    return ms * 1000.f / (float)iters;
  };

  printf("[3] timing M=1..8 (coded=true, routed=true, us/iter): up_v2+down_v2_54 vs fused_r8\n");
  for (int sh4 = 0; sh4 < 2; ++sh4) {
    printf("    shared=%s\n", sh4 ? "MXFP4" : "FP8");
    for (int M = 1; M <= 8; ++M) {
      const float t_un = time_mode(M, true, true, sh4 != 0, 0, 100);
      const float t_fu = time_mode(M, true, true, sh4 != 0, 1, 100);
      printf("    M=%2d  up+dn54=%8.2f us  fused_r8=%8.2f us  speedup=%.3f\n", M, t_un, t_fu,
             t_un / t_fu);
    }
  }

  dsk::moe_decode_port_override(-1, -1, -1, -1);
  CK(cudaFree(ws));
  CK(cudaFree(dy_ref));
  CK(cudaFree(dy_got));
  CK(cudaFree(didx));
  CK(cudaFree(dwts));
  CK(cudaFree(dlog));
  CK(cudaFree(dbias));
  CK(cudaFree(xq));
  CK(cudaFree(xs));
  CK(cudaFree(code));
  CK(cudaFree(w1)); CK(cudaFree(s1));
  CK(cudaFree(w3)); CK(cudaFree(s3));
  CK(cudaFree(w2)); CK(cudaFree(s2));
  CK(cudaFree(shw1)); CK(cudaFree(shs1));
  CK(cudaFree(shw3)); CK(cudaFree(shs3));
  CK(cudaFree(shw2)); CK(cudaFree(shs2));
  CK(cudaFree(sh4w1)); CK(cudaFree(sh4s1));
  CK(cudaFree(sh4w3)); CK(cudaFree(sh4s3));
  CK(cudaFree(sh4w2)); CK(cudaFree(sh4s2));
  CK(cudaFree(shcode));
  unsetenv("DSGB10_FUSED_MOE_R8");
  CK(cudaStreamDestroy(st));
  printf("%s (%d failures)\n", fails == 0 ? "ALL DECODE MOE PORT TESTS PASSED" : "DECODE MOE PORT TESTS FAILED",
         fails);
  return fails == 0 ? 0 : 1;
}
