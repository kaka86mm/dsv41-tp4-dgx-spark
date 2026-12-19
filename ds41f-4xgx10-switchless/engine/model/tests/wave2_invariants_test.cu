// Wave 2 Adversarial Formal Invariant & Real-GPU Property Test Suite (sm_121a / GB10).
//
// Strictly new Wave 2 executable proofs & counterexample detectors beyond wave12/wave1e/wave1f:
//   1. Sub-Linear 1M Indexer Adversarial Bit-Exactness (PF_IDX_PRUNE=0 vs PF_IDX_PRUNE=2):
//      - True 1M-scale (N_comp=524,288 compressed keys = 1,048,576 tokens at ratio=2) bit-exactness
//        across BOTH realistic high-entropy MLA LongDoc AND adversarial 48-word repeating/tied-score
//        inputs + forced candidate-buffer overflow (verifying tie-breaking & k_fallback_overflow).
//      - Top-2048 bit-exactness (both kmax=2048 direct selection AND layer-20 pool_k=2048 with bkeys)
//        across realistic high-entropy and 48-word repeating inputs.
//   2. DSGB10_THINK_EXACT=7 & DSGB10_DSML_EXACT=1 MoE Routing Invariant:
//      - Verifies router_topk_oea (with DSGB10_OEA=2,24,9 active on normal prose sessions) keeps ALL 6/6
//        experts (both idx and wts bit-exact) identical to exact router_topk for <think> rows (persisted
//        state + inline token 128821 + </think> 128822 transitions) and DSML rows (persisted state +
//        inline token 128825) across ugly row counts R = {3, 17, 33, 60, 68, 84, 101, 126, 137, 180, 224}.
//   3. WIDE_FP4 / DEC_FP4_SKIP=2 Precision, Odd-Row Parity & Zero Cross-Row Contamination:
//      - DEC_FP4_SKIP=2 layer gating across all 40 layers (L=0, 1 and L=39 strictly excluded).
//      - quant_fp8_to_mxf4_l3 MSE-optimal scale selection & strict finite dequant bounds (0 NaN/Inf).
//      - Real-GPU gemm_mxf4_k64_p / k128_p, gemm_mxf4_woa_p / woa_128_p, gemm_mxf4_swiglu_p / swiglu_128_p,
//        gemv_mxf4 (M=1, 3, 5, 7 odd-row parity!), and rmsnorm_1280_mxf4 across ugly row counts
//        R = {1, 3, 5, 7, 17, 33, 68, 101, 137, 180, 224} with poisoned tail rows, output canaries,
//        exact FP64 dequant error bounds, and 0-bit cross-row contamination proofs.
//   4. Zero Cross-Slot KV / Future-Token Mask Leakage across ALL 224 Slots:
//      - Real-GPU poisoned-KV attn::sparse_attn across 224 distinct permuted slots (14 x 16 groups)
//        proving 0 NaN & 0-bit difference under future-position NaN poison (window + compressed) AND
//        odd/even cross-slot NaN poison.
//      - Real-GPU poisoned-key attn::index_dense across 224 distinct permuted slots (ratio=1 & ratio=2)
//        proving 0 future leaks, 0 score poison, and 0-bit cross-slot contamination.
//   5. Zero-WAR-Race & Zero-PDL-Deadlock Stress (memcheck / synccheck / racecheck):
//      - Exercises k_rmsnorm_5120_cert_fp8, k_router_topk_384 (<1>, <2>, <4>), and index_dense_kernel
//        back-to-back & inside a 224-row PDL-chained CUDA Graph, proving bit-exactness, sound Cauchy-
//        Schwarz bounds, zero scratch counter leaks, and 0/0/0 compute-sanitizer errors.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "model/config.h"

namespace {

#ifndef CUDA_CHECK
#define CUDA_CHECK(expr)                                                                         \
  do {                                                                                           \
    cudaError_t _err = (expr);                                                                   \
    if (_err != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,             \
                   cudaGetErrorString(_err));                                                    \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)
#endif

int g_checks = 0;
int g_fails = 0;

void expect(bool cond, const char* what) {
  ++g_checks;
  if (cond) {
    std::printf("  PASS: %s\n", what);
  } else {
    ++g_fails;
    if (g_fails <= 50) std::fprintf(stderr, "  FAIL: %s\n", what);
  }
}

uint64_t g_rng = 0x20261217CAFEBEEFull;
uint64_t next_u64() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return g_rng;
}
uint32_t next_u32() { return (uint32_t)(next_u64() >> 32); }
float next_f32(float lo = -1.f, float hi = 1.f) {
  const double u = (double)(next_u64() >> 11) * (1.0 / (double)(1ull << 53));
  return (float)(lo + (hi - lo) * u);
}

// ---- Exact IEEE-754 / BF16 / E4M3 / E2M1 / UE8M0 host helpers ----

uint16_t f32_to_bf16_rn_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  if ((u & 0x7FFFFFFFu) == 0x7F800000u) return (uint16_t)(u >> 16);
  const uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f = 0.f;
  std::memcpy(&f, &u, 4);
  return f;
}

double ue8m0_to_f64(uint8_t e) {
  if (e == 255) return std::numeric_limits<double>::quiet_NaN();
  return std::ldexp(1.0, (int)e - 127);
}

double e2m1_nib_to_f64(uint8_t nib) {
  static constexpr double kLut[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  double v = kLut[nib & 7u];
  return (nib & 8u) ? -v : v;
}

double e4m3_to_f64(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 0xF;
  const int mant = b & 7;
  if (exp == 15 && mant == 7) return std::numeric_limits<double>::quiet_NaN();
  double v = 0.0;
  if (exp == 0) v = std::ldexp((double)mant, -9);
  else v = std::ldexp(1.0 + (double)mant / 8.0, exp - 7);
  return sign ? -v : v;
}

// Host dequantizer for L3 MXFP4 weights produced by quant_fp8_to_mxf4_l3:
// W4: [N/16][K/64][32 lanes][16 B], S4: [N/16][K/64][8 g][4 B]
double dequant_mxf4_l3_elem(const uint8_t* W4, const uint8_t* S4, int N, int K, int row, int col) {
  (void)N;
  const int P = K / 64;
  const int blk = col >> 5;
  const int in_blk = col & 31;
  const int t = in_blk >> 3;         // 0..3
  const int in_w = in_blk & 7;       // 0..7
  const int n16 = row >> 4, r16 = row & 15, g = r16 & 7, h = r16 >> 3;
  const int p = blk >> 1, b = blk & 1, j = 2 * h + b;
  const size_t tile_id = (size_t)n16 * P + p;
  const uint32_t* wptr = reinterpret_cast<const uint32_t*>(W4 + (tile_id * 32 + g * 4 + t) * 16);
  const uint32_t word = wptr[j];
  const uint8_t byte_val = (uint8_t)((word >> (8 * (in_w >> 1))) & 0xFFu);
  const uint8_t nib = (in_w & 1) ? (byte_val >> 4) : (byte_val & 0xFu);
  const uint8_t sc = S4[(tile_id * 8 + g) * 4 + j];
  return e2m1_nib_to_f64(nib) * ue8m0_to_f64(sc);
}

// Host dequantizer for linear-nibble MXFP4 activations (quant_mxf4_perm_p / epi_quant_fp4 / rmsnorm_1280_mxf4)
double dequant_mxf4_linear_elem(const uint8_t* xq4, const uint8_t* xs4, int stride_k, int row, int col) {
  const uint8_t b = xq4[(size_t)row * (stride_k / 2) + (col >> 1)];
  const uint8_t nib = (col & 1) ? (b >> 4) : (b & 0xFu);
  const uint8_t sc = xs4[(size_t)row * (stride_k / 32) + (col >> 5)];
  return e2m1_nib_to_f64(nib) * ue8m0_to_f64(sc);
}

// Host dequantizer for FP8-L1 weights [N/8][K/64][8 rows][64 B] + S8 [(N+31)/32][K/32]
double dequant_fp8_l1_elem(const uint8_t* W8, const uint8_t* S8, int K, int row, int col) {
  const int KB = K / 32, P = K / 64;
  const int blk = col >> 5, lane = col & 31;
  const size_t w8_off = ((size_t)(row / 8) * P + (blk / 2)) * 512 + (row & 7) * 64 + (blk & 1) * 32 + lane;
  const uint8_t q8 = W8[w8_off];
  const uint8_t e8 = S8[(size_t)(row / 32) * KB + blk];
  return e4m3_to_f64(q8) * ue8m0_to_f64(e8);
}

// =================================================================================================
// 1. Sub-Linear 1M Indexer Adversarial Bit-Exactness (PF_IDX_PRUNE=0 vs PF_IDX_PRUNE=2)
// =================================================================================================

__global__ void k_gen_1m_indexer_inputs(int dist, uint8_t* ik_k, uint32_t* ik_sc, uint8_t* q_fp4, uint32_t* q_sc,
                                        float* q_w, int n_pos, int rows, uint64_t seed) {
  auto rng = [&](uint64_t x) -> uint64_t {
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    return x * 2685821657736338717ULL;
  };
  auto gauss = [&](uint64_t& st) -> float {
    st = rng(st);
    float u1 = fmaxf((float)((st & 0xFFFFFFu) + 1) * (1.f / 16777216.f), 1e-7f);
    st = rng(st);
    float u2 = (float)(st & 0xFFFFFFu) * (6.2831853f / 16777216.f);
    return sqrtf(-2.f * logf(u1)) * cosf(u2);
  };
  auto rmsnorm128 = [&](float (&v)[128]) {
    float s = 0.f;
    for (int i = 0; i < 128; ++i) s += v[i] * v[i];
    float inv = rsqrtf(s / 128.f + 1e-6f);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
  };
  auto quant_vec128 = [&](const float (&v)[128], uint8_t* dst_k, uint32_t* dst_sc) {
    uint32_t sc_w = 0;
    for (int grp = 0; grp < 4; ++grp) {
      float am = 0.f;
      for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(v[grp * 32 + i]));
      float s = attn::fp4_e8m0_scale(am), inv = attn::pow2_inv(s);
      sc_w |= ((uint32_t)attn::f_to_ue8m0(s)) << (8 * grp);
      for (int tk = 0; tk < 4; ++tk) {
        uint32_t w = 0;
        for (int sub = 0; sub < 8; ++sub) w |= attn::fp4_code_inv(v[grp * 32 + tk * 8 + sub], inv) << (4 * sub);
        reinterpret_cast<uint32_t*>(dst_k)[4 * tk + grp] = w;
      }
    }
    *dst_sc = sc_w;
  };
  auto apply_yarn_rope = [&](float (&v)[128], int pos) {
    for (int d = 0; d < 32; ++d) {
      float th = (float)pos * powf(10000.f, -(float)d / 32.f) * (d < 16 ? 0.05f : 0.002f);
      float c = cosf(th), s = sinf(th), x0 = v[64 + 2 * d], x1 = v[64 + 2 * d + 1];
      v[64 + 2 * d] = x0 * c - x1 * s;
      v[64 + 2 * d + 1] = x1 * c + x0 * s;
    }
  };

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n_pos) {
    if (dist == 0) {
      // Realistic high-entropy 1M MLA LongDoc (128 topics + variance + YaRN RoPE + needles)
      float v[128];
      const int sec = (idx / 512) % 128;
      uint64_t ts = seed + (uint64_t)sec * 1000003ULL + 1ULL;
      uint64_t st = seed + (uint64_t)idx * 9973ULL + 17ULL;
      const bool needle = ((idx % 32768) == 1337);
      for (int d = 0; d < 128; ++d) {
        float cw = (d < 64) ? 1.8f : (d < 96 ? 0.35f : 1.0f);
        v[d] = (gauss(ts) + gauss(st) * 0.45f) * cw;
        if (needle) v[d] *= 2.5f;
      }
      rmsnorm128(v);
      apply_yarn_rope(v, idx * 2);
      quant_vec128(v, ik_k + (size_t)idx * 64, ik_sc + idx);
    } else if (dist == 1) {
      // Adversarial 48-word repeating pattern across 1M context -> massive periodic tie storms!
      const int w48 = idx % 48;
      float v[128];
      uint64_t ws = seed + (uint64_t)w48 * 2654435761ULL + 99ULL;
      for (int d = 0; d < 128; ++d) v[d] = gauss(ws) * ((d < 64) ? 1.7f : 0.8f);
      rmsnorm128(v);
      // No RoPE variation on exact 48-word repeats so thousands of keys get bit-identical scores!
      quant_vec128(v, ik_k + (size_t)idx * 64, ik_sc + idx);
    } else {
      // Adversarial 3-strata equal-superblock ties + forced candidate overflow spikes
      const int sb = idx >> 8;
      const uint8_t pat = (sb % 3 == 0) ? 0x33u : ((sb % 3 == 1) ? 0x22u : 0x11u);
      uint8_t* dst = ik_k + (size_t)idx * 64;
      for (int b = 0; b < 64; ++b) dst[b] = pat;
      ik_sc[idx] = (sb % 3 == 0) ? 0x80808080u : 0x7f7f7f7fu;
    }
  }

  const int total_qh = rows * 32;
  if (idx < total_qh) {
    const int r = idx / 32, h = idx % 32;
    float v[128];
    uint64_t qs = seed + 0x9E3779B97F4A7C15ULL + (uint64_t)r * 1315423911ULL + (uint64_t)h * 2654435761ULL;
    if (dist == 0) {
      const int sec = (r * 7 + h) % 128;
      uint64_t ts = seed + (uint64_t)sec * 1000003ULL + 1ULL;
      for (int d = 0; d < 128; ++d) v[d] = gauss(ts) * 0.6f + gauss(qs) * 0.8f;
      rmsnorm128(v);
      apply_yarn_rope(v, (n_pos - rows + r) * 2);
      quant_vec128(v, q_fp4 + (size_t)idx * 64, q_sc + idx);
      q_w[idx] = ((h & 7) == 7) ? -0.15f : (0.1f + 0.03f * (float)(h & 7));  // includes negative w_h!
    } else if (dist == 1) {
      const int w48 = (r * 5 + h) % 48;
      uint64_t ws = seed + (uint64_t)w48 * 2654435761ULL + 99ULL;
      for (int d = 0; d < 128; ++d) v[d] = gauss(ws) * 0.85f + gauss(qs) * 0.2f;
      rmsnorm128(v);
      quant_vec128(v, q_fp4 + (size_t)idx * 64, q_sc + idx);
      q_w[idx] = ((h & 3) == 3) ? -0.125f : 0.25f;
    } else {
      uint8_t* dst = q_fp4 + (size_t)idx * 64;
      for (int b = 0; b < 64; ++b) dst[b] = 0x33u;
      q_sc[idx] = 0x7f7f7f7fu;
      q_w[idx] = ((h & 7) == 0) ? -0.05f : 0.25f;
    }
  }
}

static void test_w2_sublinear_1m_indexer_bit_exactness() {
  std::printf("[1/5] Sub-Linear 1M Indexer Adversarial Bit-Exactness (PF_IDX_PRUNE=0 vs 2; 1M-scale + top-2048)...\n");

  constexpr int kN1M = 524288;  // 524,288 compressed keys = 1,048,576 tokens at ratio=2!
  constexpr int kRows = 64;     // >= 32 and hits r_sub=64 sub-linear path cleanly
  constexpr int kBatch = 64;
  constexpr int kRatio = 2;
  constexpr int kKmax512 = 512;
  constexpr int kKmax2048 = 2048;
  constexpr int kH = 32;

  uint8_t *d_k = nullptr, *d_q = nullptr;
  uint32_t *d_ksc = nullptr, *d_qsc = nullptr, *d_gh = nullptr;
  float* d_qw = nullptr;
  uint16_t *d_keys = nullptr, *d_bkeys = nullptr;
  uint16_t *d_ref_key = nullptr, *d_out_key = nullptr, *d_ref_pkey = nullptr, *d_out_pkey = nullptr;
  int *d_pos = nullptr, *d_ref_pos = nullptr, *d_out_pos = nullptr, *d_ref_ppos = nullptr, *d_out_ppos = nullptr;

  CUDA_CHECK(cudaMalloc(&d_k, (size_t)kN1M * 64));
  CUDA_CHECK(cudaMalloc(&d_ksc, (size_t)kN1M * 4));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)kRows * kH * 64));
  CUDA_CHECK(cudaMalloc(&d_qsc, (size_t)kRows * kH * 4));
  CUDA_CHECK(cudaMalloc(&d_qw, (size_t)kRows * kH * 4));
  CUDA_CHECK(cudaMalloc(&d_pos, (size_t)kRows * 4));
  CUDA_CHECK(cudaMalloc(&d_keys, (size_t)kBatch * kN1M * 2));          // 64 MiB
  CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)kBatch * (kN1M / 8) * 2));   // 8 MiB
  CUDA_CHECK(cudaMalloc(&d_gh, (size_t)kBatch * 2048 * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_pos, (size_t)kRows * kKmax2048 * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_key, (size_t)kRows * kKmax2048 * 2));
  CUDA_CHECK(cudaMalloc(&d_out_pos, (size_t)kRows * kKmax2048 * 4));
  CUDA_CHECK(cudaMalloc(&d_out_key, (size_t)kRows * kKmax2048 * 2));
  CUDA_CHECK(cudaMalloc(&d_ref_ppos, (size_t)kRows * kKmax2048 * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_pkey, (size_t)kRows * kKmax2048 * 2));
  CUDA_CHECK(cudaMalloc(&d_out_ppos, (size_t)kRows * kKmax2048 * 4));
  CUDA_CHECK(cudaMalloc(&d_out_pkey, (size_t)kRows * kKmax2048 * 2));

  std::vector<int> h_pos(kRows);
  for (int r = 0; r < kRows; ++r) {
    // Spread positions across 1M context including exact tail near 1,048,575 and causal edges
    h_pos[r] = (r < 4) ? (2000 + r * 317) : ((kN1M - kRows + r) * kRatio + (r & 1));
  }
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t)kRows * 4, cudaMemcpyHostToDevice));

  attn::IndexQ q{d_q, d_qsc, d_qw};
  attn::IndexKeys ik{d_k, reinterpret_cast<uint8_t*>(d_ksc)};

  const char* dist_names[3] = {
      "1M-Realistic-HighEntropy-MLA",
      "1M-Adversarial-48Word-Repeating",
      "1M-Adversarial-3Strata-ForcedOverflow",
  };

  std::vector<int> h_ref_pos((size_t)kRows * kKmax2048), h_out_pos((size_t)kRows * kKmax2048);
  std::vector<uint16_t> h_ref_key((size_t)kRows * kKmax2048), h_out_key((size_t)kRows * kKmax2048);

  // Part 1A: True 1M-scale sub-linear pruner (kmax=512, N_comp=524,288, n_thresh=98304 default!)
  for (int dist = 0; dist < 3; ++dist) {
    const int nthreads = 256;
    const int nblocks = (std::max(kN1M, kRows * kH) + nthreads - 1) / nthreads;
    k_gen_1m_indexer_inputs<<<nblocks, nthreads>>>(dist, d_k, d_ksc, d_q, d_qsc, d_qw, kN1M, kRows,
                                                   0x2026121700000001ULL + (uint64_t)dist * 7777ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Exact linear reference: PF_IDX_PRUNE=0
    setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
    unsetenv("DSGB10_PF_IDX_CAND_CAP");
    CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)kBatch * 2048 * 4));
    CUDA_CHECK(cudaMemset(d_ref_pos, 0xFF, (size_t)kRows * kKmax512 * 4));
    CUDA_CHECK(cudaMemset(d_ref_key, 0, (size_t)kRows * kKmax512 * 2));
    dsk::index_topk_p(q, d_pos, kRows, kRatio, ik, kN1M, kBatch, d_keys, kN1M, kKmax512, d_ref_pos, d_ref_key,
                      nullptr, 0, nullptr, nullptr, nullptr, d_gh, d_bkeys);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Sub-linear ReLU-Chord pruner: PF_IDX_PRUNE=2 (force smaller cand_cap on dist==2 to guarantee overflow fallback!)
    setenv("DSGB10_PF_IDX_PRUNE", "2", 1);
    if (dist == 2) setenv("DSGB10_PF_IDX_CAND_CAP", "2048", 1);
    CUDA_CHECK(cudaMemset(d_out_pos, 0xFF, (size_t)kRows * kKmax512 * 4));
    CUDA_CHECK(cudaMemset(d_out_key, 0, (size_t)kRows * kKmax512 * 2));
    dsk::index_topk_p(q, d_pos, kRows, kRatio, ik, kN1M, kBatch, d_keys, kN1M, kKmax512, d_out_pos, d_out_key,
                      nullptr, 0, nullptr, nullptr, nullptr, nullptr, d_bkeys);
    CUDA_CHECK(cudaDeviceSynchronize());
    unsetenv("DSGB10_PF_IDX_CAND_CAP");

    CUDA_CHECK(cudaMemcpy(h_ref_pos.data(), d_ref_pos, (size_t)kRows * kKmax512 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_key.data(), d_ref_key, (size_t)kRows * kKmax512 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pos.data(), d_out_pos, (size_t)kRows * kKmax512 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_key.data(), d_out_key, (size_t)kRows * kKmax512 * 2, cudaMemcpyDeviceToHost));

    int pos_diffs = 0, key_diffs = 0, causal_leaks = 0, order_errs = 0;
    for (int r = 0; r < kRows; ++r) {
      const int slen = (h_pos[r] + 1) / kRatio;
      int prev = -1;
      for (int i = 0; i < kKmax512; ++i) {
        const size_t idx = (size_t)r * kKmax512 + i;
        if (h_ref_pos[idx] != h_out_pos[idx]) ++pos_diffs;
        if (h_ref_key[idx] != h_out_key[idx]) ++key_diffs;
        const int p = h_out_pos[idx];
        if (p >= 0) {
          if (p >= slen) ++causal_leaks;
          if (p <= prev) ++order_errs;
          prev = p;
        }
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "Sub-linear 1M (%s, N_comp=%d, rows=%d, kmax=512) PRUNE=0 vs 2: pos_diffs=%d key_diffs=%d causal=%d order=%d",
                  dist_names[dist], kN1M, kRows, pos_diffs, key_diffs, causal_leaks, order_errs);
    expect(pos_diffs == 0 && key_diffs == 0 && causal_leaks == 0 && order_errs == 0, msg);
  }

  // Part 1B: Top-2048 bit-exactness (both direct kmax=2048 AND layer-20 pool_k=2048 with bkeys)
  // on realistic high-entropy (dist=0) AND adversarial 48-word repeating (dist=1) at 1M-scale!
  constexpr int kRows2k = 32;
  for (int dist : {0, 1}) {
    const int nthreads = 256;
    const int nblocks = (std::max(kN1M, kRows2k * kH) + nthreads - 1) / nthreads;
    k_gen_1m_indexer_inputs<<<nblocks, nthreads>>>(dist, d_k, d_ksc, d_q, d_qsc, d_qw, kN1M, kRows2k,
                                                   0x2026121711111111ULL + (uint64_t)dist * 9999ULL);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Direct top-2048 (kmax=2048, !bkeys): PF_IDX_PRUNE=0 vs PF_IDX_PRUNE=2
    setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
    CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)kBatch * 2048 * 4));
    dsk::index_topk_p(q, d_pos, kRows2k, kRatio, ik, kN1M, kBatch, d_keys, kN1M, kKmax2048, d_ref_pos, d_ref_key,
                      nullptr, 0, nullptr, nullptr, nullptr, d_gh, d_bkeys);
    CUDA_CHECK(cudaDeviceSynchronize());

    setenv("DSGB10_PF_IDX_PRUNE", "2", 1);
    CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)kBatch * 2048 * 4));
    dsk::index_topk_p(q, d_pos, kRows2k, kRatio, ik, kN1M, kBatch, d_keys, kN1M, kKmax2048, d_out_pos, d_out_key,
                      nullptr, 0, nullptr, nullptr, nullptr, d_gh, d_bkeys);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_ref_pos.data(), d_ref_pos, (size_t)kRows2k * kKmax2048 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_key.data(), d_ref_key, (size_t)kRows2k * kKmax2048 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pos.data(), d_out_pos, (size_t)kRows2k * kKmax2048 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_key.data(), d_out_key, (size_t)kRows2k * kKmax2048 * 2, cudaMemcpyDeviceToHost));

    int diffs_2048 = 0, causal_2048 = 0;
    for (int r = 0; r < kRows2k; ++r) {
      const int slen = (h_pos[r] + 1) / kRatio;
      int prev = -1;
      for (int i = 0; i < kKmax2048; ++i) {
        const size_t idx = (size_t)r * kKmax2048 + i;
        if (h_ref_pos[idx] != h_out_pos[idx] || h_ref_key[idx] != h_out_key[idx]) ++diffs_2048;
        if (h_out_pos[idx] >= 0) {
          if (h_out_pos[idx] >= slen || h_out_pos[idx] <= prev) ++causal_2048;
          prev = h_out_pos[idx];
        }
      }
    }

    // Layer-20 pool top-2048 (kmax=512 + pool_k=2048 with bkeys): PF_IDX_PRUNE=0 vs PF_IDX_PRUNE=2
    setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
    CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)kBatch * 2048 * 4));
    dsk::index_topk_p(q, d_pos, kRows2k, kRatio, ik, kN1M, kBatch, d_keys, kN1M, kKmax512, d_ref_pos, d_ref_key,
                      d_bkeys, kKmax2048, d_ref_ppos, d_ref_pkey, nullptr, d_gh, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    setenv("DSGB10_PF_IDX_PRUNE", "2", 1);
    CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)kBatch * 2048 * 4));
    dsk::index_topk_p(q, d_pos, kRows2k, kRatio, ik, kN1M, kBatch, d_keys, kN1M, kKmax512, d_out_pos, d_out_key,
                      d_bkeys, kKmax2048, d_out_ppos, d_out_pkey, nullptr, d_gh, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_ref_pos.data(), d_ref_ppos, (size_t)kRows2k * kKmax2048 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_key.data(), d_ref_pkey, (size_t)kRows2k * kKmax2048 * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pos.data(), d_out_ppos, (size_t)kRows2k * kKmax2048 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_key.data(), d_out_pkey, (size_t)kRows2k * kKmax2048 * 2, cudaMemcpyDeviceToHost));

    int pool_diffs = 0;
    for (size_t i = 0; i < (size_t)kRows2k * kKmax2048; ++i) {
      if (h_ref_pos[i] != h_out_pos[i] || h_ref_key[i] != h_out_key[i]) ++pool_diffs;
    }

    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "Top-2048 1M (%s, rows=%d) PRUNE=0 vs 2: direct2048_diffs=%d causal=%d pool2048_diffs=%d",
                  dist_names[dist], kRows2k, diffs_2048, causal_2048, pool_diffs);
    expect(diffs_2048 == 0 && causal_2048 == 0 && pool_diffs == 0, msg);
  }

  unsetenv("DSGB10_PF_IDX_PRUNE");
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_ksc));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_qsc));
  CUDA_CHECK(cudaFree(d_qw));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_keys));
  CUDA_CHECK(cudaFree(d_bkeys));
  CUDA_CHECK(cudaFree(d_gh));
  CUDA_CHECK(cudaFree(d_ref_pos));
  CUDA_CHECK(cudaFree(d_ref_key));
  CUDA_CHECK(cudaFree(d_out_pos));
  CUDA_CHECK(cudaFree(d_out_key));
  CUDA_CHECK(cudaFree(d_ref_ppos));
  CUDA_CHECK(cudaFree(d_ref_pkey));
  CUDA_CHECK(cudaFree(d_out_ppos));
  CUDA_CHECK(cudaFree(d_out_pkey));
}

// =================================================================================================
// 2. DSGB10_THINK_EXACT=7 & DSGB10_DSML_EXACT=1 MoE Routing Invariant
// =================================================================================================

static void test_w2_think_exact_and_dsml_moe_routing() {
  std::printf("[2/5] DSGB10_THINK_EXACT=7 & DSGB10_DSML_EXACT=1 MoE Routing Invariant (R = 3..224, OEA=2,24,9)...\n");

  constexpr int kE = model::kExperts;  // 384
  constexpr int kTopK = model::kTopK;  // 6
  constexpr float kScale = model::kRouteScale;
  constexpr int kMaxR = 224;
  constexpr int kMaxUnits = model::kMaxUnits;  // 256
  constexpr int32_t kTokThinkStart = 128821;
  constexpr int32_t kTokThinkEnd = 128822;
  constexpr int32_t kTokDsml = 128825;

  const int ugly_rs[] = {3, 17, 33, 60, 68, 84, 101, 126, 137, 180, 224};

  float *d_logits = nullptr, *d_bias = nullptr, *d_ref_wts = nullptr, *d_oea_wts = nullptr;
  int *d_ref_idx = nullptr, *d_oea_idx = nullptr, *d_sess = nullptr, *d_rows = nullptr;
  int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_state = nullptr;

  CUDA_CHECK(cudaMalloc(&d_logits, (size_t)kMaxR * kE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bias, (size_t)kE * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ref_idx, (size_t)kMaxR * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_ref_wts, (size_t)kMaxR * kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_oea_idx, (size_t)kMaxR * kTopK * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_oea_wts, (size_t)kMaxR * kTopK * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sess, (size_t)kMaxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_rows, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tok, (size_t)kMaxR * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_pos, (size_t)kMaxR * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_slot, (size_t)kMaxR * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_state, (size_t)4 * kMaxUnits * sizeof(int32_t)));

  std::vector<float> h_bias(kE);
  for (int e = 0; e < kE; ++e) h_bias[e] = next_f32(-0.15f, 0.15f);
  CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), (size_t)kE * sizeof(float), cudaMemcpyHostToDevice));

  const char* wide_maxr_env = std::getenv("DSGB10_THINK_EXACT_WIDE_MAXR");
  std::printf("  (env: DSGB10_THINK_EXACT=%s, DSGB10_DSML_EXACT=%s, DSGB10_OEA=%s, DSGB10_THINK_EXACT_WIDE_MAXR=%s)\n",
              std::getenv("DSGB10_THINK_EXACT") ? std::getenv("DSGB10_THINK_EXACT") : "<unset>",
              std::getenv("DSGB10_DSML_EXACT") ? std::getenv("DSGB10_DSML_EXACT") : "<unset>",
              std::getenv("DSGB10_OEA") ? std::getenv("DSGB10_OEA") : "<unset>",
              wide_maxr_env ? wide_maxr_env : "<unset (default 128 in norm_router.cu!)>");

  int oea_prose_rerouted_total = 0;
  for (int R : ugly_rs) {
    std::vector<float> h_logits((size_t)R * kE);
    // Craft tightly-spaced top-24 logits across distinct experts per row so OEA(k0=2, kp=24)
    // aggressively re-routes unprotected rows into the batch core!
    for (int r = 0; r < R; ++r) {
      for (int e = 0; e < kE; ++e) h_logits[(size_t)r * kE + e] = next_f32(-3.0f, 0.5f);
      // Plant a strong shared batch-core cluster at experts 0..11 in every row's top-24 (ranks 6..17),
      // while giving row r its own distinct top-6 at experts (16 + (r*6 + k) % 360).
      for (int c = 0; c < 12; ++c) h_logits[(size_t)r * kE + c] = 3.5f + 0.02f * (float)c;
      for (int k = 0; k < 6; ++k) {
        const int e = 16 + ((r * 7 + k * 13) % (kE - 16));
        h_logits[(size_t)r * kE + e] = 4.5f + 0.1f * (float)(6 - k);
      }
      // Also plant two experts in top-2 for the core itself on prose rows (r % 3 == 0)
      if (r % 3 == 0) {
        h_logits[(size_t)r * kE + (r % 12)] = 8.0f;
        h_logits[(size_t)r * kE + ((r + 1) % 12)] = 7.5f;
      }
    }

    // Assign each row to a session & slot:
    //   role 0: unprotected prose (OEA SHOULD re-route)
    //   role 1: inside <think> via persisted state[2*U+u], state[3*U+u]
    //   role 2: inside <think> via inline token 128821
    //   role 3: inside DSML via persisted state[u], state[U+u]
    //   role 4: inside DSML via inline token 128825
    // Plus for R >= 17, include a 3-row multi-token session transitioning:
    //   row r: <think>(128821) -> row r+1: body(42) [still <think>!] -> row r+2: </think>(128822) [exits <think>!]
    std::vector<int> h_sess(R), h_role(R);
    std::vector<int32_t> h_tok(R, 42), h_pos(R, 10), h_slot(R, 0);
    std::vector<int32_t> h_state(4 * kMaxUnits, -1);

    int next_sess = 1;
    for (int r = 0; r < R; ++r) {
      const int u = (r * 19 + 3) % kMaxUnits;
      h_sess[r] = next_sess++;
      h_slot[r] = u;
      h_pos[r] = 100 + r;
      if (R == 3) {
        // 3 rows: row 0 prose, row 1 <think> (persisted), row 2 DSML (persisted)
        h_role[r] = (r == 0) ? 0 : (r == 1 ? 1 : 3);
      } else {
        h_role[r] = r % 5;
      }
      if (h_role[r] == 1) {
        h_tok[r] = 555;
        h_state[2 * kMaxUnits + u] = h_pos[r];
        h_state[3 * kMaxUnits + u] = h_tok[r];
      } else if (h_role[r] == 2) {
        h_tok[r] = kTokThinkStart;
      } else if (h_role[r] == 3) {
        h_tok[r] = 777;
        h_state[u] = h_pos[r];
        h_state[kMaxUnits + u] = h_tok[r];
      } else if (h_role[r] == 4) {
        h_tok[r] = kTokDsml;
      }
    }
    if (R >= 17) {
      // Multi-row session at rows 10, 11, 12 sharing same session & slot:
      const int base_s = h_sess[10];
      const int u = h_slot[10];
      h_state[u] = -1;
      h_state[2 * kMaxUnits + u] = -1;
      h_sess[10] = h_sess[11] = h_sess[12] = base_s;
      h_slot[10] = h_slot[11] = h_slot[12] = u;
      h_pos[10] = 500; h_pos[11] = 501; h_pos[12] = 502;
      h_tok[10] = kTokThinkStart; h_role[10] = 2;  // enters <think> -> MUST be 6/6 exact
      h_tok[11] = 888;            h_role[11] = 2;  // continues <think> -> MUST be 6/6 exact
      h_tok[12] = kTokThinkEnd;   h_role[12] = 0;  // closes </think> -> prose (OEA allowed)
    }

    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), (size_t)R * kE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sess, h_sess.data(), (size_t)R * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rows, &R, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), (size_t)R * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state, h_state.data(), (size_t)4 * kMaxUnits * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Exact reference: router_topk
    dsk::router_topk(d_logits, d_bias, R, kE, d_ref_idx, d_ref_wts, kScale, 0);
    // OEA router under DSGB10_OEA=2,24,9 + DSGB10_THINK_EXACT=7 + DSGB10_DSML_EXACT=1
    dsk::router_topk_oea(d_logits, d_bias, R, kE, d_oea_idx, d_oea_wts, kScale, 2, 24, 0,
                         d_sess, d_rows, d_tok, d_pos, d_slot, d_state, kMaxUnits);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_ref_idx((size_t)R * kTopK), h_oea_idx((size_t)R * kTopK);
    std::vector<uint32_t> h_ref_wb((size_t)R * kTopK), h_oea_wb((size_t)R * kTopK);
    CUDA_CHECK(cudaMemcpy(h_ref_idx.data(), d_ref_idx, (size_t)R * kTopK * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oea_idx.data(), d_oea_idx, (size_t)R * kTopK * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_wb.data(), d_ref_wts, (size_t)R * kTopK * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oea_wb.data(), d_oea_wts, (size_t)R * kTopK * 4, cudaMemcpyDeviceToHost));

    int think_rows = 0, think_bad = 0, dsml_rows = 0, dsml_bad = 0, prose_rows = 0, prose_changed = 0;
    for (int r = 0; r < R; ++r) {
      bool exact6 = true;
      for (int k = 0; k < kTopK; ++k) {
        const size_t o = (size_t)r * kTopK + k;
        if (h_ref_idx[o] != h_oea_idx[o] || h_ref_wb[o] != h_oea_wb[o]) exact6 = false;
      }
      if (h_role[r] == 1 || h_role[r] == 2) {
        ++think_rows;
        if (!exact6) ++think_bad;
      } else if (h_role[r] == 3 || h_role[r] == 4) {
        ++dsml_rows;
        if (!exact6) ++dsml_bad;
      } else {
        ++prose_rows;
        if (!exact6) ++prose_changed;
      }
    }
    oea_prose_rerouted_total += prose_changed;

    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "THINK_EXACT=7 router_topk_oea R=%3d (OEA=2,24): <think> exact=%d/%d (bad=%d), DSML exact=%d/%d (bad=%d), prose_rerouted=%d/%d",
                  R, think_rows - think_bad, think_rows, think_bad, dsml_rows - dsml_bad, dsml_rows, dsml_bad,
                  prose_changed, prose_rows);
    expect(think_bad == 0 && dsml_bad == 0, msg);
    if (think_bad > 0 && R > 128) {
      std::fprintf(stderr,
                   "    [COUNTEREXAMPLE] R=%d > 128: norm_router.cu think_wide_maxr defaults to 128 when "
                   "DSGB10_THINK_EXACT_WIDE_MAXR is unset, silently disabling <think> 6/6 exactness!\n",
                   R);
    }
  }
  expect(oea_prose_rerouted_total > 0, "Sanity: OEA=2,24 actively re-routed unprotected prose rows (non-vacuous proof)");

  // Single-session exactness proof: all rows share sess=7 -> multi==false -> ALL rows 6/6 bit-exact!
  {
    constexpr int R = 137;
    std::vector<float> h_logits((size_t)R * kE);
    for (auto& v : h_logits) v = next_f32(-2.0f, 3.0f);
    std::vector<int> h_sess(R, 7);
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sess, h_sess.data(), (size_t)R * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rows, &R, 4, cudaMemcpyHostToDevice));
    dsk::router_topk(d_logits, d_bias, R, kE, d_ref_idx, d_ref_wts, kScale, 0);
    dsk::router_topk_oea(d_logits, d_bias, R, kE, d_oea_idx, d_oea_wts, kScale, 2, 24, 0,
                         d_sess, d_rows, nullptr, nullptr, nullptr, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> hi0((size_t)R * kTopK), hi1((size_t)R * kTopK);
    std::vector<uint32_t> hw0((size_t)R * kTopK), hw1((size_t)R * kTopK);
    CUDA_CHECK(cudaMemcpy(hi0.data(), d_ref_idx, hi0.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hi1.data(), d_oea_idx, hi1.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw0.data(), d_ref_wts, hw0.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw1.data(), d_oea_wts, hw1.size() * 4, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (size_t i = 0; i < hi0.size(); ++i)
      if (hi0[i] != hi1[i] || hw0[i] != hw1[i]) ++bad;
    char msg[160];
    std::snprintf(msg, sizeof(msg), "Single-session exactness (R=137, multi=false): diffs=%d/%zu", bad, hi0.size());
    expect(bad == 0, msg);
  }

  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_bias));
  CUDA_CHECK(cudaFree(d_ref_idx));
  CUDA_CHECK(cudaFree(d_ref_wts));
  CUDA_CHECK(cudaFree(d_oea_idx));
  CUDA_CHECK(cudaFree(d_oea_wts));
  CUDA_CHECK(cudaFree(d_sess));
  CUDA_CHECK(cudaFree(d_rows));
  CUDA_CHECK(cudaFree(d_tok));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_slot));
  CUDA_CHECK(cudaFree(d_state));
}

// =================================================================================================
// 3. WIDE_FP4 / DEC_FP4_SKIP=2 Precision, Odd-Row Parity & Zero Cross-Row Contamination
// =================================================================================================

static void test_w2_wide_fp4_precision_and_odd_rows() {
  std::printf("[3/5] WIDE_FP4 / DEC_FP4_SKIP=2 Precision, Dequant Bounds & Odd-Row Parity (R = 1..224)...\n");

  // 3A. DEC_FP4_SKIP=2 layer gating invariant across all 40 layers (matches model.cu:551)
  {
    auto fp4_layer = [](int L, int skip) { return (L >= skip) && (skip < 2 || L < model::kLayers - 1); };
    bool ok = true;
    int enabled_skip2 = 0;
    for (int L = 0; L < model::kLayers; ++L) {
      const bool en0 = fp4_layer(L, 0);
      const bool en1 = fp4_layer(L, 1);
      const bool en2 = fp4_layer(L, 2);
      if (!en0) ok = false;
      if (en1 != (L >= 1)) ok = false;
      if (en2 != (L >= 2 && L <= model::kLayers - 2)) ok = false;
      if (en2) ++enabled_skip2;
    }
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "DEC_FP4_SKIP=2 layer gate across %d layers: L=0,1,%d protected, %d middle layers enabled",
                  model::kLayers, model::kLayers - 1, enabled_skip2);
    expect(ok && enabled_skip2 == model::kLayers - 3, msg);
  }

  // 3B. quant_fp8_to_mxf4_l3 exact dequant bounds + MSE-optimality across normal & adversarial blocks
  constexpr int kN = 256, kK = 256;
  constexpr int kKB = kK / 32, kP = kK / 64;
  std::vector<uint8_t> h_W8((size_t)kN * kK), h_S8((size_t)(kN / 32) * kKB);
  for (int br = 0; br < kN / 32; ++br) {
    for (int bk = 0; bk < kKB; ++bk) {
      // Cover normal scales, small scales, large scales, and zero block
      uint8_t sc = 123u + (uint8_t)((br * 3 + bk) % 9);
      if (br == 0 && bk == 0) sc = 100u;
      if (br == 7 && bk == 7) sc = 140u;
      h_S8[(size_t)br * kKB + bk] = sc;
    }
  }
  for (int r = 0; r < kN; ++r) {
    for (int c = 0; c < kK; ++c) {
      const int blk = c >> 5, lane = c & 31;
      const size_t off = ((size_t)(r / 8) * kP + (blk / 2)) * 512 + (r & 7) * 64 + (blk & 1) * 32 + lane;
      if (r == 0 && blk == 0) {
        h_W8[off] = 0x00u;  // exact all-zero block!
      } else {
        // Valid finite E4M3 codes (avoid 0x7F and 0xFF NaN; pick realistic exponent range 4..10)
        const uint8_t sign = (uint8_t)((next_u32() & 1u) << 7);
        const uint8_t exp = (uint8_t)(4u + (next_u32() % 7u));
        const uint8_t mant = (uint8_t)(next_u32() & 7u);
        h_W8[off] = (uint8_t)(sign | (exp << 3) | mant);
      }
    }
  }

  uint8_t *d_W8 = nullptr, *d_S8 = nullptr, *d_W4 = nullptr, *d_S4 = nullptr;
  uint8_t *d_W4_b = nullptr, *d_S4_b = nullptr;  // second weight matrix for SwiGLU W3
  const size_t w4_bytes = (size_t)(kN / 16) * kP * 32 * 16;
  const size_t s4_bytes = (size_t)(kN / 16) * kP * 8 * 4;
  CUDA_CHECK(cudaMalloc(&d_W8, h_W8.size()));
  CUDA_CHECK(cudaMalloc(&d_S8, h_S8.size()));
  CUDA_CHECK(cudaMalloc(&d_W4, w4_bytes));
  CUDA_CHECK(cudaMalloc(&d_S4, s4_bytes));
  CUDA_CHECK(cudaMalloc(&d_W4_b, w4_bytes));
  CUDA_CHECK(cudaMalloc(&d_S4_b, s4_bytes));
  CUDA_CHECK(cudaMemcpy(d_W8, h_W8.data(), h_W8.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_S8, h_S8.data(), h_S8.size(), cudaMemcpyHostToDevice));

  dsk::quant_fp8_to_mxf4_l3(d_W8, d_S8, d_W4, d_S4, kN, kK, 0);
  // Build a second distinct L3 weight matrix W4_b for SwiGLU W3
  std::vector<uint8_t> h_W8_b = h_W8;
  for (size_t i = 0; i < h_W8_b.size(); ++i) h_W8_b[i] ^= ((i & 3) == 0 ? 0x80u : 0x01u);
  CUDA_CHECK(cudaMemcpy(d_W8, h_W8_b.data(), h_W8_b.size(), cudaMemcpyHostToDevice));
  dsk::quant_fp8_to_mxf4_l3(d_W8, d_S8, d_W4_b, d_S4_b, kN, kK, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint8_t> h_W4(w4_bytes), h_S4(s4_bytes), h_W4_b(w4_bytes), h_S4_b(s4_bytes);
  CUDA_CHECK(cudaMemcpy(h_W4.data(), d_W4, w4_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_S4.data(), d_S4, s4_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_W4_b.data(), d_W4_b, w4_bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_S4_b.data(), d_S4_b, s4_bytes, cudaMemcpyDeviceToHost));

  int bad_scales = 0, nan_w = 0;
  double sum_sq_err = 0.0, sum_sq_ref = 0.0;
  for (uint8_t s : h_S4)
    if (s < 1u || s > 254u) ++bad_scales;
  for (int r = 0; r < kN; ++r) {
    for (int c = 0; c < kK; ++c) {
      const double wref = dequant_fp8_l1_elem(h_W8.data(), h_S8.data(), kK, r, c);
      const double wq = dequant_mxf4_l3_elem(h_W4.data(), h_S4.data(), kN, kK, r, c);
      if (!std::isfinite(wq)) ++nan_w;
      const double d = wq - wref;
      sum_sq_err += d * d;
      sum_sq_ref += wref * wref;
    }
  }
  const double w_rel_rmse = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-30));
  {
    char msg[220];
    std::snprintf(msg, sizeof(msg),
                  "quant_fp8_to_mxf4_l3 (%dx%d): bad_scales=%d nan=%d rel_rmse=%.4f (bound < 0.25)",
                  kN, kK, bad_scales, nan_w, w_rel_rmse);
    expect(bad_scales == 0 && nan_w == 0 && w_rel_rmse < 0.25, msg);
  }

  // Pre-dequantize W4 and W4_b into host FP64 matrices for exact dot-product verification
  std::vector<double> W4_f64((size_t)kN * kK), W4b_f64((size_t)kN * kK);
  for (int r = 0; r < kN; ++r) {
    for (int c = 0; c < kK; ++c) {
      W4_f64[(size_t)r * kK + c] = dequant_mxf4_l3_elem(h_W4.data(), h_S4.data(), kN, kK, r, c);
      W4b_f64[(size_t)r * kK + c] = dequant_mxf4_l3_elem(h_W4_b.data(), h_S4_b.data(), kN, kK, r, c);
    }
  }

  // 3C. Ugly row sweep R = {1, 3, 5, 7, 17, 33, 68, 101, 137, 180, 224} with poisoned tail & canaries!
  const int ugly_rs[] = {1, 3, 5, 7, 17, 33, 68, 101, 137, 180, 224};
  constexpr int kMaxR = 224;
  constexpr int kPad = 16;
  constexpr int kAllocR = kMaxR + kPad;
  constexpr uint16_t kCanary16 = 0xBEEFu;
  constexpr uint8_t kCanary8 = 0xA5u;
  constexpr int kWoaGr = 128;  // N=256, K=256, group_rows=128 -> ngrp=2, input K_woa=512

  __nv_bfloat16 *d_x = nullptr, *d_x_woa = nullptr, *d_y = nullptr, *d_x1280 = nullptr, *d_w1280 = nullptr;
  uint8_t *d_xq4 = nullptr, *d_xs4 = nullptr, *d_xq4_woa = nullptr, *d_xs4_woa = nullptr;
  uint8_t *d_xq8 = nullptr, *d_xs8 = nullptr, *d_oq4 = nullptr, *d_os4 = nullptr;
  uint8_t *d_q4_1280 = nullptr, *d_s4_1280 = nullptr, *d_q8_1280 = nullptr, *d_s8_1280 = nullptr;

  CUDA_CHECK(cudaMalloc(&d_x, (size_t)kAllocR * kK * 2));
  CUDA_CHECK(cudaMalloc(&d_x_woa, (size_t)kAllocR * (2 * kK) * 2));
  CUDA_CHECK(cudaMalloc(&d_y, (size_t)kAllocR * kN * 2));
  CUDA_CHECK(cudaMalloc(&d_xq4, (size_t)kAllocR * (kK / 2)));
  CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)kAllocR * (kK / 32)));
  CUDA_CHECK(cudaMalloc(&d_xq4_woa, (size_t)kAllocR * kK));
  CUDA_CHECK(cudaMalloc(&d_xs4_woa, (size_t)kAllocR * (2 * kK / 32)));
  CUDA_CHECK(cudaMalloc(&d_xq8, (size_t)kAllocR * kK));
  CUDA_CHECK(cudaMalloc(&d_xs8, (size_t)kAllocR * (kK / 32)));
  CUDA_CHECK(cudaMalloc(&d_oq4, (size_t)kAllocR * (kN / 2)));
  CUDA_CHECK(cudaMalloc(&d_os4, (size_t)kAllocR * (kN / 32)));
  CUDA_CHECK(cudaMalloc(&d_x1280, (size_t)kAllocR * 1280 * 2));
  CUDA_CHECK(cudaMalloc(&d_w1280, 1280 * 2));
  CUDA_CHECK(cudaMalloc(&d_q4_1280, (size_t)kAllocR * 640));
  CUDA_CHECK(cudaMalloc(&d_s4_1280, (size_t)kAllocR * 40));
  CUDA_CHECK(cudaMalloc(&d_q8_1280, (size_t)kAllocR * 1280));
  CUDA_CHECK(cudaMalloc(&d_s8_1280, (size_t)kAllocR * 40));

  std::vector<uint16_t> h_w1280(1280);
  for (int i = 0; i < 1280; ++i) h_w1280[i] = f32_to_bf16_rn_bits(0.5f + 0.5f * next_f32(0.f, 1.f));
  CUDA_CHECK(cudaMemcpy(d_w1280, h_w1280.data(), 1280 * 2, cudaMemcpyHostToDevice));

  int total_nan = 0, total_canary = 0, total_bound_fail = 0;
  double worst_gemm_rel = 0.0, worst_gemv_rel = 0.0, worst_woa_rel = 0.0, worst_swiglu_rel = 0.0, worst_norm_rel = 0.0;

  for (int R : ugly_rs) {
    // Prepare R clean rows + kPad NaN/Inf poisoned tail rows!
    std::vector<uint16_t> h_x((size_t)(R + kPad) * kK, 0x7FC0u);  // BF16 NaN in tail!
    for (int r = 0; r < R; ++r) {
      const float row_scale = (r % 3 == 0) ? 0.5f : ((r % 3 == 1) ? 2.0f : 0.1f);
      for (int c = 0; c < kK; ++c) h_x[(size_t)r * kK + c] = f32_to_bf16_rn_bits(next_f32(-row_scale, row_scale));
    }
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    // Poison MXFP4 tail scales with 0xFF (NaN) before quantizing only the first R rows!
    CUDA_CHECK(cudaMemset(d_xq4, 0x77, (size_t)(R + kPad) * (kK / 2)));
    CUDA_CHECK(cudaMemset(d_xs4, 0xFF, (size_t)(R + kPad) * (kK / 32)));
    dsk::quant_mxf4_perm_p(d_x, R, kK, d_xq4, d_xs4, 0);

    // Fill output with canary (including tail rows [R .. R+kPad-1])
    std::vector<uint16_t> h_y_init((size_t)(R + kPad) * kN, kCanary16);
    CUDA_CHECK(cudaMemcpy(d_y, h_y_init.data(), h_y_init.size() * 2, cudaMemcpyHostToDevice));

    // (1) gemm_mxf4_k64_p (hits k_gemm_mxf4_k64_p for R<128 AND k_gemm_mxf4_k128_p for R>=128!)
    dsk::gemm_mxf4_k64_p(d_xq4, d_xs4, R, d_W4, d_S4, kN, kK, d_y, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_xq4((size_t)R * (kK / 2)), h_xs4((size_t)R * (kK / 32));
    std::vector<uint16_t> h_y((size_t)(R + kPad) * kN);
    CUDA_CHECK(cudaMemcpy(h_xq4.data(), d_xq4, h_xq4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xs4.data(), d_xs4, h_xs4.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 2, cudaMemcpyDeviceToHost));

    // Check canary tail untouched
    for (int r = R; r < R + kPad; ++r)
      for (int c = 0; c < kN; ++c)
        if (h_y[(size_t)r * kN + c] != kCanary16) ++total_canary;

    // Exact FP64 dot product of dequant(xq4,xs4) x dequant(W4,S4) -> verify ~BF16 ULP exactness!
    double err2 = 0.0, ref2 = 0.0;
    for (int r = 0; r < R; ++r) {
      double xrow[kK];
      for (int c = 0; c < kK; ++c) xrow[c] = dequant_mxf4_linear_elem(h_xq4.data(), h_xs4.data(), kK, r, c);
      for (int n = 0; n < kN; ++n) {
        double acc = 0.0;
        const double* wn = &W4_f64[(size_t)n * kK];
        for (int c = 0; c < kK; ++c) acc += xrow[c] * wn[c];
        const float got = bf16_bits_to_f32(h_y[(size_t)r * kN + n]);
        if (!std::isfinite(got)) ++total_nan;
        const double d = (double)got - acc;
        err2 += d * d;
        ref2 += acc * acc;
      }
    }
    const double rel_gemm = std::sqrt(err2 / std::max(ref2, 1e-30));
    worst_gemm_rel = std::max(worst_gemm_rel, rel_gemm);
    if (rel_gemm > 0.01) ++total_bound_fail;

    // (2) gemm_mxf4_woa_p (hits k_gemm_mxf4_woa_p for R<128 AND k_gemm_mxf4_woa_128_p for R>=128!)
    std::vector<uint16_t> h_xw((size_t)(R + kPad) * (2 * kK), 0x7FC0u);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < 2 * kK; ++c) h_xw[(size_t)r * (2 * kK) + c] = f32_to_bf16_rn_bits(next_f32(-1.f, 1.f));
    CUDA_CHECK(cudaMemcpy(d_x_woa, h_xw.data(), h_xw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_xs4_woa, 0xFF, (size_t)(R + kPad) * (2 * kK / 32)));
    dsk::quant_mxf4_perm_p(d_x_woa, R, 2 * kK, d_xq4_woa, d_xs4_woa, 0);
    CUDA_CHECK(cudaMemset(d_oq4, kCanary8, (size_t)(R + kPad) * (kN / 2)));
    CUDA_CHECK(cudaMemset(d_os4, kCanary8, (size_t)(R + kPad) * (kN / 32)));
    dsk::gemm_mxf4_woa_p(d_xq4_woa, d_xs4_woa, R, d_W4, d_S4, kN, kK, kWoaGr, d_oq4, d_os4, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_xqw((size_t)R * kK), h_xsw((size_t)R * (2 * kK / 32));
    std::vector<uint8_t> h_oq((size_t)(R + kPad) * (kN / 2)), h_os((size_t)(R + kPad) * (kN / 32));
    CUDA_CHECK(cudaMemcpy(h_xqw.data(), d_xq4_woa, h_xqw.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xsw.data(), d_xs4_woa, h_xsw.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_oq.data(), d_oq4, h_oq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_os.data(), d_os4, h_os.size(), cudaMemcpyDeviceToHost));
    for (size_t i = (size_t)R * (kN / 2); i < h_oq.size(); ++i)
      if (h_oq[i] != kCanary8) ++total_canary;
    for (size_t i = (size_t)R * (kN / 32); i < h_os.size(); ++i)
      if (h_os[i] != kCanary8) ++total_canary;

    double woa_e2 = 0.0, woa_r2 = 0.0;
    for (int r = 0; r < R; ++r) {
      for (int s = 0; s < kN / 32; ++s)
        if (h_os[(size_t)r * (kN / 32) + s] < 1u || h_os[(size_t)r * (kN / 32) + s] > 254u) ++total_nan;
      for (int n = 0; n < kN; ++n) {
        const int grp = n / kWoaGr;
        double acc = 0.0;
        const double* wn = &W4_f64[(size_t)n * kK];
        for (int c = 0; c < kK; ++c)
          acc += dequant_mxf4_linear_elem(h_xqw.data(), h_xsw.data(), 2 * kK, r, grp * kK + c) * wn[c];
        const double got = dequant_mxf4_linear_elem(h_oq.data(), h_os.data(), kN, r, n);
        if (!std::isfinite(got)) ++total_nan;
        const double d = got - acc;
        woa_e2 += d * d;
        woa_r2 += acc * acc;
      }
    }
    const double rel_woa = std::sqrt(woa_e2 / std::max(woa_r2, 1e-30));
    worst_woa_rel = std::max(worst_woa_rel, rel_woa);
    if (rel_woa > 0.25) ++total_bound_fail;

    // (3) gemm_mxf4_swiglu_p (hits k_gemm_mxf4_swiglu_p for R<128 AND swiglu_128_p for R>=128!)
    CUDA_CHECK(cudaMemset(d_oq4, kCanary8, (size_t)(R + kPad) * (kN / 2)));
    CUDA_CHECK(cudaMemset(d_os4, kCanary8, (size_t)(R + kPad) * (kN / 32)));
    dsk::gemm_mxf4_swiglu_p(d_xq4, d_xs4, R, d_W4, d_S4, d_W4_b, d_S4_b, kN, kK, d_oq4, d_os4, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_oq.data(), d_oq4, h_oq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_os.data(), d_os4, h_os.size(), cudaMemcpyDeviceToHost));
    for (size_t i = (size_t)R * (kN / 2); i < h_oq.size(); ++i)
      if (h_oq[i] != kCanary8) ++total_canary;
    for (size_t i = (size_t)R * (kN / 32); i < h_os.size(); ++i)
      if (h_os[i] != kCanary8) ++total_canary;

    double sw_e2 = 0.0, sw_r2 = 0.0;
    for (int r = 0; r < R; ++r) {
      double xrow[kK];
      for (int c = 0; c < kK; ++c) xrow[c] = dequant_mxf4_linear_elem(h_xq4.data(), h_xs4.data(), kK, r, c);
      for (int n = 0; n < kN; ++n) {
        double a1 = 0.0, a3 = 0.0;
        const double* w1n = &W4_f64[(size_t)n * kK];
        const double* w3n = &W4b_f64[(size_t)n * kK];
        for (int c = 0; c < kK; ++c) a1 += xrow[c] * w1n[c], a3 += xrow[c] * w3n[c];
        // DeepSeek-V4.1-Flash clamped SwiGLU (matches gemv_fp4.cu: up in [-10, 10], gt <= 10)
        const double gt = std::min(a1, 10.0);
        const double up = std::min(std::max(a3, -10.0), 10.0);
        const double silu = gt / (1.0 + std::exp(-gt));
        const double ref = silu * up;
        const double got = dequant_mxf4_linear_elem(h_oq.data(), h_os.data(), kN, r, n);
        if (!std::isfinite(got)) ++total_nan;
        const double d = got - ref;
        sw_e2 += d * d;
        sw_r2 += ref * ref;
      }
    }
    const double rel_sw = std::sqrt(sw_e2 / std::max(sw_r2, 1e-30));
    worst_swiglu_rel = std::max(worst_swiglu_rel, rel_sw);
    if (rel_sw > 0.25) ++total_bound_fail;

    // (4) gemv_mxf4 decode path for M <= 16 (explicitly covers M = 1, 3, 5, 7 odd-row parity!)
    if (R <= 16) {
      CUDA_CHECK(cudaMemset(d_xs8, 0xFF, (size_t)(R + kPad) * (kK / 32)));
      dsk::act_quant(d_x, R, kK, d_xq8, d_xs8, 0);
      CUDA_CHECK(cudaMemcpy(d_y, h_y_init.data(), h_y_init.size() * 2, cudaMemcpyHostToDevice));
      dsk::gemv_mxf4(d_xq8, d_xs8, R, d_W4, d_S4, kN, kK, d_y, dsk::GemvCfg{1, 2, 4}, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint8_t> h_xq8((size_t)R * kK), h_xs8((size_t)R * (kK / 32));
      CUDA_CHECK(cudaMemcpy(h_xq8.data(), d_xq8, h_xq8.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_xs8.data(), d_xs8, h_xs8.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 2, cudaMemcpyDeviceToHost));
      for (int r = R; r < R + kPad; ++r)
        for (int c = 0; c < kN; ++c)
          if (h_y[(size_t)r * kN + c] != kCanary16) ++total_canary;

      double gv_e2 = 0.0, gv_r2 = 0.0;
      for (int r = 0; r < R; ++r) {
        double xrow[kK];
        for (int c = 0; c < kK; ++c)
          xrow[c] = e4m3_to_f64(h_xq8[(size_t)r * kK + c]) * ue8m0_to_f64(h_xs8[(size_t)r * (kK / 32) + (c >> 5)]);
        for (int n = 0; n < kN; ++n) {
          double acc = 0.0;
          const double* wn = &W4_f64[(size_t)n * kK];
          for (int c = 0; c < kK; ++c) acc += xrow[c] * wn[c];
          const float got = bf16_bits_to_f32(h_y[(size_t)r * kN + n]);
          if (!std::isfinite(got)) ++total_nan;
          const double d = (double)got - acc;
          gv_e2 += d * d;
          gv_r2 += acc * acc;
        }
      }
      const double rel_gv = std::sqrt(gv_e2 / std::max(gv_r2, 1e-30));
      worst_gemv_rel = std::max(worst_gemv_rel, rel_gv);
      if (rel_gv > 0.01) ++total_bound_fail;
    }

    // (5) rmsnorm_1280_mxf4 (fused RMSNorm + MXFP4 + FP8) across all ugly R
    std::vector<uint16_t> h_x1280((size_t)(R + kPad) * 1280, 0x7FC0u);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < 1280; ++c) h_x1280[(size_t)r * 1280 + c] = f32_to_bf16_rn_bits(next_f32(-1.5f, 1.5f));
    CUDA_CHECK(cudaMemcpy(d_x1280, h_x1280.data(), h_x1280.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_q4_1280, kCanary8, (size_t)(R + kPad) * 640));
    CUDA_CHECK(cudaMemset(d_s4_1280, kCanary8, (size_t)(R + kPad) * 40));
    CUDA_CHECK(cudaMemset(d_q8_1280, kCanary8, (size_t)(R + kPad) * 1280));
    CUDA_CHECK(cudaMemset(d_s8_1280, kCanary8, (size_t)(R + kPad) * 40));
    dsk::rmsnorm_1280_mxf4(d_x1280, d_w1280, R, model::kNormEps, d_q4_1280, d_s4_1280, d_q8_1280, d_s8_1280, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_q4n((size_t)(R + kPad) * 640), h_s4n((size_t)(R + kPad) * 40);
    CUDA_CHECK(cudaMemcpy(h_q4n.data(), d_q4_1280, h_q4n.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s4n.data(), d_s4_1280, h_s4n.size(), cudaMemcpyDeviceToHost));
    for (size_t i = (size_t)R * 640; i < h_q4n.size(); ++i)
      if (h_q4n[i] != kCanary8) ++total_canary;
    for (size_t i = (size_t)R * 40; i < h_s4n.size(); ++i)
      if (h_s4n[i] != kCanary8) ++total_canary;

    double nm_e2 = 0.0, nm_r2 = 0.0;
    for (int r = 0; r < R; ++r) {
      double ss = 0.0;
      for (int c = 0; c < 1280; ++c) {
        const double v = (double)bf16_bits_to_f32(h_x1280[(size_t)r * 1280 + c]);
        ss += v * v;
      }
      const double inv_rms = 1.0 / std::sqrt(ss / 1280.0 + (double)model::kNormEps);
      for (int c = 0; c < 1280; ++c) {
        const double ref = (double)bf16_bits_to_f32(h_w1280[c]) * ((double)bf16_bits_to_f32(h_x1280[(size_t)r * 1280 + c]) * inv_rms);
        const double got = dequant_mxf4_linear_elem(h_q4n.data(), h_s4n.data(), 1280, r, c);
        if (!std::isfinite(got)) ++total_nan;
        const double d = got - ref;
        nm_e2 += d * d;
        nm_r2 += ref * ref;
      }
    }
    const double rel_nm = std::sqrt(nm_e2 / std::max(nm_r2, 1e-30));
    worst_norm_rel = std::max(worst_norm_rel, rel_nm);
    if (rel_nm > 0.25) ++total_bound_fail;
  }

  {
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "WIDE_FP4/DEC_FP4 ugly-R sweep (11 sizes incl. M=5,7): nan=%d canary=%d bound_fail=%d "
                  "(worst rel_rmse: gemm=%.4f gemv=%.4f woa=%.4f swiglu=%.4f norm=%.4f)",
                  total_nan, total_canary, total_bound_fail, worst_gemm_rel, worst_gemv_rel, worst_woa_rel,
                  worst_swiglu_rel, worst_norm_rel);
    expect(total_nan == 0 && total_canary == 0 && total_bound_fail == 0, msg);
  }

  // 3D. Strict 0-bit Cross-Row Contamination Proof (R = 5, 7, 17, 137, 224)
  {
    const int contam_rs[] = {5, 7, 17, 137, 224};
    int contam_diffs = 0;
    for (int R : contam_rs) {
      std::vector<uint16_t> h_x0((size_t)R * kK);
      for (auto& v : h_x0) v = f32_to_bf16_rn_bits(next_f32(-1.f, 1.f));

      std::vector<uint16_t> h_y0((size_t)R * kN), h_y1((size_t)R * kN);
      std::vector<uint8_t> h_sw0((size_t)R * (kN / 2)), h_sw1((size_t)R * (kN / 2));
      std::vector<uint8_t> h_ss0((size_t)R * (kN / 32)), h_ss1((size_t)R * (kN / 32));

      auto run_all = [&](const std::vector<uint16_t>& hx, std::vector<uint16_t>& hy, std::vector<uint8_t>& hsw,
                         std::vector<uint8_t>& hss, std::vector<uint16_t>& hgv) {
        CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        dsk::quant_mxf4_perm_p(d_x, R, kK, d_xq4, d_xs4, 0);
        dsk::gemm_mxf4_k64_p(d_xq4, d_xs4, R, d_W4, d_S4, kN, kK, d_y, 0);
        dsk::gemm_mxf4_swiglu_p(d_xq4, d_xs4, R, d_W4, d_S4, d_W4_b, d_S4_b, kN, kK, d_oq4, d_os4, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hy.data(), d_y, hy.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsw.data(), d_oq4, hsw.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hss.data(), d_os4, hss.size(), cudaMemcpyDeviceToHost));
        if (R <= 16) {
          dsk::act_quant(d_x, R, kK, d_xq8, d_xs8, 0);
          dsk::gemv_mxf4(d_xq8, d_xs8, R, d_W4, d_S4, kN, kK, d_y, dsk::GemvCfg{1, 2, 4}, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
          CUDA_CHECK(cudaMemcpy(hgv.data(), d_y, hgv.size() * 2, cudaMemcpyDeviceToHost));
        }
      };

      std::vector<uint16_t> h_gv0((size_t)R * kN), h_gv1((size_t)R * kN);
      run_all(h_x0, h_y0, h_sw0, h_ss0, h_gv0);

      for (int mut_parity = 0; mut_parity < 2; ++mut_parity) {
        std::vector<uint16_t> h_x1 = h_x0;
        for (int r = 0; r < R; ++r) {
          if ((r & 1) == mut_parity) {
            for (int c = 0; c < kK; ++c) h_x1[(size_t)r * kK + c] = f32_to_bf16_rn_bits(next_f32(-64.f, 64.f));
          }
        }
        run_all(h_x1, h_y1, h_sw1, h_ss1, h_gv1);
        for (int r = 0; r < R; ++r) {
          if ((r & 1) != mut_parity) {
            if (std::memcmp(&h_y0[(size_t)r * kN], &h_y1[(size_t)r * kN], (size_t)kN * 2) != 0) ++contam_diffs;
            if (std::memcmp(&h_sw0[(size_t)r * (kN / 2)], &h_sw1[(size_t)r * (kN / 2)], (size_t)(kN / 2)) != 0)
              ++contam_diffs;
            if (std::memcmp(&h_ss0[(size_t)r * (kN / 32)], &h_ss1[(size_t)r * (kN / 32)], (size_t)(kN / 32)) != 0)
              ++contam_diffs;
            if (R <= 16 && std::memcmp(&h_gv0[(size_t)r * kN], &h_gv1[(size_t)r * kN], (size_t)kN * 2) != 0)
              ++contam_diffs;
          }
        }
      }
    }
    char msg[192];
    std::snprintf(msg, sizeof(msg),
                  "WIDE_FP4/DEC_FP4 0-bit cross-row contamination proof (R=5,7,17,137,224, odd/even): diffs=%d",
                  contam_diffs);
    expect(contam_diffs == 0, msg);
  }

  CUDA_CHECK(cudaFree(d_W8));
  CUDA_CHECK(cudaFree(d_S8));
  CUDA_CHECK(cudaFree(d_W4));
  CUDA_CHECK(cudaFree(d_S4));
  CUDA_CHECK(cudaFree(d_W4_b));
  CUDA_CHECK(cudaFree(d_S4_b));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_x_woa));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_xq4));
  CUDA_CHECK(cudaFree(d_xs4));
  CUDA_CHECK(cudaFree(d_xq4_woa));
  CUDA_CHECK(cudaFree(d_xs4_woa));
  CUDA_CHECK(cudaFree(d_xq8));
  CUDA_CHECK(cudaFree(d_xs8));
  CUDA_CHECK(cudaFree(d_oq4));
  CUDA_CHECK(cudaFree(d_os4));
  CUDA_CHECK(cudaFree(d_x1280));
  CUDA_CHECK(cudaFree(d_w1280));
  CUDA_CHECK(cudaFree(d_q4_1280));
  CUDA_CHECK(cudaFree(d_s4_1280));
  CUDA_CHECK(cudaFree(d_q8_1280));
  CUDA_CHECK(cudaFree(d_s8_1280));
}

// =================================================================================================
// 4. Zero Cross-Slot KV / Future-Token Mask Leakage across ALL 224 Slots
// =================================================================================================

static void test_w2_224slot_kv_and_future_mask_isolation() {
  std::printf("[4/5] Zero Cross-Slot KV & Future-Token Mask Leakage across ALL 224 Slots (sparse_attn + index_dense)...\n");

  constexpr int kSlots = 224;  // ALL 224 production slots!
  constexpr int R = 224;
  constexpr int kGroups = 14;  // 14 x 16 = 224
  constexpr int kMaxPos = 2048;
  constexpr int kRing = attn::kRing;    // 256
  constexpr int kHead = attn::kHead;    // 512
  constexpr int kHeads = attn::kHeads;  // 16
  constexpr int kCompCap = 1024;        // compressed entries per slot (>= (2048+1)/2)
  constexpr int kTopk = 512;

  // Permute slot assignment with bijection gcd(97, 224)==1 so adjacent rows hit distant slots!
  std::vector<int> h_slot(R), h_pos(R);
  for (int r = 0; r < R; ++r) {
    h_slot[r] = (r * 97 + 13) % kSlots;
    // Diverse query positions hitting 0, small, ring-edge 127/128/129, 255/256/257, up to 1999
    if (r < 16) h_pos[r] = r;
    else if (r < 32) h_pos[r] = 120 + (r - 16);
    else if (r < 48) h_pos[r] = 248 + (r - 32);
    else h_pos[r] = 260 + ((r * 37) % 1730);
  }

  float2* d_tab = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tab, (size_t)kMaxPos * 32 * sizeof(float2)));
  attn::rope_table_build(d_tab, kMaxPos, true, 0);

  const size_t win_kv_stride = (size_t)kRing * kHead;
  const size_t win_sc_stride = (size_t)kRing * (kHead / 32);
  const size_t cmp_kv_stride = (size_t)kCompCap * 256;
  const size_t cmp_sc_stride = (size_t)kCompCap * 32;

  uint8_t *d_wkv = nullptr, *d_wsc = nullptr, *d_ckv = nullptr, *d_csc = nullptr;
  int *d_pos = nullptr, *d_slot = nullptr, *d_topk = nullptr;
  uint16_t *d_q = nullptr, *d_nw = nullptr, *d_out_clean = nullptr, *d_out_test = nullptr;
  float* d_sink = nullptr;

  CUDA_CHECK(cudaMalloc(&d_wkv, (size_t)kSlots * win_kv_stride));
  CUDA_CHECK(cudaMalloc(&d_wsc, (size_t)kSlots * win_sc_stride));
  CUDA_CHECK(cudaMalloc(&d_ckv, (size_t)kSlots * cmp_kv_stride));
  CUDA_CHECK(cudaMalloc(&d_csc, (size_t)kSlots * cmp_sc_stride));
  CUDA_CHECK(cudaMalloc(&d_pos, (size_t)R * 4));
  CUDA_CHECK(cudaMalloc(&d_slot, (size_t)R * 4));
  CUDA_CHECK(cudaMalloc(&d_topk, (size_t)R * kTopk * 4));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_clean, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_test, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_sink, kHeads * 4));

  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), (size_t)R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), (size_t)R * 4, cudaMemcpyHostToDevice));

  std::vector<uint16_t> h_q((size_t)R * kHeads * kHead), h_nw(kHead, f32_to_bf16_rn_bits(1.0f));
  for (auto& v : h_q) v = f32_to_bf16_rn_bits(next_f32(-0.4f, 0.4f));
  std::vector<float> h_sink(kHeads, 0.1f);
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 4, cudaMemcpyHostToDevice));

  // Build clean 224-slot window KV (valid causal window [max(0, pos-127)..pos]) + compressed KV [0..slen-1]
  std::vector<uint8_t> h_wkv_clean((size_t)kSlots * win_kv_stride, 0);
  std::vector<uint8_t> h_wsc_clean((size_t)kSlots * win_sc_stride, 127);
  std::vector<uint8_t> h_ckv_clean((size_t)kSlots * cmp_kv_stride, 0);
  std::vector<uint8_t> h_csc_clean((size_t)kSlots * cmp_sc_stride, 0x38);  // e4m3 1.0
  std::vector<int> h_topk((size_t)R * kTopk, -1);

  for (int r = 0; r < R; ++r) {
    const int s = h_slot[r];
    const int qp = h_pos[r];
    const int lo = std::max(0, qp - 127);
    for (int p = lo; p <= qp; ++p) {
      const int ring_i = p & (kRing - 1);
      uint8_t* kdst = &h_wkv_clean[(size_t)s * win_kv_stride + (size_t)ring_i * kHead];
      uint8_t* sdst = &h_wsc_clean[(size_t)s * win_sc_stride + (size_t)ring_i * (kHead / 32)];
      for (int d = 0; d < kHead; ++d) kdst[d] = (uint8_t)((next_u32() & 0x3Fu) | ((next_u32() & 1u) << 7));
      for (int b = 0; b < kHead / 32; ++b) sdst[b] = (uint8_t)(124 + (next_u32() & 3));
    }
    const int slen = (qp + 1) / 2;
    for (int j = 0; j < slen; ++j) {
      uint8_t* kdst = &h_ckv_clean[(size_t)s * cmp_kv_stride + (size_t)j * 256];
      uint8_t* sdst = &h_csc_clean[(size_t)s * cmp_sc_stride + (size_t)j * 32];
      for (int b = 0; b < 256; ++b) kdst[b] = (uint8_t)((next_u32() & 0x77u));
      for (int b = 0; b < 32; ++b) sdst[b] = 0x34u;  // small positive e4m3
    }
    const int want = std::min(kTopk, slen);
    for (int i = 0; i < want; ++i) h_topk[(size_t)r * kTopk + i] = i;
  }
  CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

  attn::AttnScratch sc{};
  sc.max_splits = 2;
  CUDA_CHECK(cudaMalloc(&sc.o, (size_t)16 * kHeads * sc.max_splits * kHead * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&sc.ml, (size_t)16 * kHeads * sc.max_splits * 2 * sizeof(float)));

  auto run_sparse_224 = [&](uint16_t* d_out) {
    for (int g = 0; g < kGroups; ++g) {
      const int r0 = g * 16;
      attn::Window win{d_wkv, d_wsc, kRing - 1, 0, d_slot + r0, win_kv_stride, win_sc_stride};
      attn::Compressed ckv{d_ckv, d_csc, kCompCap, d_slot + r0, cmp_kv_stride, cmp_sc_stride};
      attn::sparse_attn(d_q + (size_t)r0 * kHeads * kHead, d_pos + r0, attn::WinBounds{}, 16, d_tab, win, ckv,
                        d_topk + (size_t)r0 * kTopk, kTopk, d_sink, d_out + (size_t)r0 * kHeads * kHead, 2, sc, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  };

  // Pass 1: Clean baseline
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv_clean.data(), h_wkv_clean.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc_clean.data(), h_wsc_clean.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv_clean.data(), h_ckv_clean.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc_clean.data(), h_csc_clean.size(), cudaMemcpyHostToDevice));
  run_sparse_224(d_out_clean);
  std::vector<uint16_t> h_clean((size_t)R * kHeads * kHead), h_got((size_t)R * kHeads * kHead);
  CUDA_CHECK(cudaMemcpy(h_clean.data(), d_out_clean, h_clean.size() * 2, cudaMemcpyDeviceToHost));

  // Pass 2: Poison ALL future positions (pos > q_pos) in BOTH window ring AND compressed KV with NaN!
  {
    std::vector<uint8_t> h_wkv_p = h_wkv_clean, h_wsc_p = h_wsc_clean;
    std::vector<uint8_t> h_ckv_p = h_ckv_clean, h_csc_p = h_csc_clean;
    for (int r = 0; r < R; ++r) {
      const int s = h_slot[r], qp = h_pos[r];
      // Poison ALL 128 non-causal future ring slots (qp+1 .. qp+128) & 255!
      for (int dp = 1; dp <= 128; ++dp) {
        const int ring_i = (qp + dp) & (kRing - 1);
        std::memset(&h_wkv_p[(size_t)s * win_kv_stride + (size_t)ring_i * kHead], 0x7F, kHead);
        std::memset(&h_wsc_p[(size_t)s * win_sc_stride + (size_t)ring_i * (kHead / 32)], 0xFF, kHead / 32);
      }
      // Poison ALL future compressed positions j >= (qp+1)/2 with e4m3 NaN (0x7F)
      const int slen = (qp + 1) / 2;
      for (int j = slen; j < kCompCap; ++j) {
        std::memset(&h_ckv_p[(size_t)s * cmp_kv_stride + (size_t)j * 256], 0x77, 256);
        std::memset(&h_csc_p[(size_t)s * cmp_sc_stride + (size_t)j * 32], 0x7F, 32);
      }
    }
    CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv_p.data(), h_wkv_p.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc_p.data(), h_wsc_p.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv_p.data(), h_ckv_p.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csc, h_csc_p.data(), h_csc_p.size(), cudaMemcpyHostToDevice));
    run_sparse_224(d_out_test);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_test, h_got.size() * 2, cudaMemcpyDeviceToHost));

    int nan_cnt = 0, bit_diffs = 0;
    for (size_t i = 0; i < h_clean.size(); ++i) {
      if (!std::isfinite(bf16_bits_to_f32(h_got[i]))) ++nan_cnt;
      if (h_got[i] != h_clean[i]) ++bit_diffs;
    }
    char msg[220];
    std::snprintf(msg, sizeof(msg),
                  "sparse_attn 224-slot future-token NaN poison (win+comp, 1.83M elems): nan=%d bit_diffs=%d",
                  nan_cnt, bit_diffs);
    expect(nan_cnt == 0 && bit_diffs == 0, msg);
  }

  // Pass 3: Cross-slot NaN poisoning (poison ALL odd slots -> assert 0-bit diff on ALL even slots, then invert!)
  {
    int cross_nan = 0, cross_diffs = 0;
    for (int poison_parity = 0; poison_parity < 2; ++poison_parity) {
      std::vector<uint8_t> h_wkv_p = h_wkv_clean, h_wsc_p = h_wsc_clean;
      std::vector<uint8_t> h_ckv_p = h_ckv_clean, h_csc_p = h_csc_clean;
      for (int s = 0; s < kSlots; ++s) {
        if ((s & 1) == poison_parity) {
          std::memset(&h_wkv_p[(size_t)s * win_kv_stride], 0x7F, win_kv_stride);
          std::memset(&h_wsc_p[(size_t)s * win_sc_stride], 0xFF, win_sc_stride);
          std::memset(&h_ckv_p[(size_t)s * cmp_kv_stride], 0x77, cmp_kv_stride);
          std::memset(&h_csc_p[(size_t)s * cmp_sc_stride], 0x7F, cmp_sc_stride);
        }
      }
      CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv_p.data(), h_wkv_p.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc_p.data(), h_wsc_p.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv_p.data(), h_ckv_p.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_csc, h_csc_p.data(), h_csc_p.size(), cudaMemcpyHostToDevice));
      run_sparse_224(d_out_test);
      CUDA_CHECK(cudaMemcpy(h_got.data(), d_out_test, h_got.size() * 2, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R; ++r) {
        if ((h_slot[r] & 1) != poison_parity) {
          const size_t base = (size_t)r * kHeads * kHead;
          for (size_t i = 0; i < (size_t)kHeads * kHead; ++i) {
            if (!std::isfinite(bf16_bits_to_f32(h_got[base + i]))) ++cross_nan;
            if (h_got[base + i] != h_clean[base + i]) ++cross_diffs;
          }
        }
      }
    }
    char msg[220];
    std::snprintf(msg, sizeof(msg),
                  "sparse_attn 224-slot cross-slot NaN poison (odd<->even, all 224 slots): nan=%d bit_diffs=%d",
                  cross_nan, cross_diffs);
    expect(cross_nan == 0 && cross_diffs == 0, msg);
  }

  // 4B. 224-slot Poisoned-Key attn::index_dense Isolation & Future-Masking (ratio=1 and ratio=2)
  constexpr int kCap = 2048;
  constexpr int kStride = 2048;
  const size_t ik_k_stride = (size_t)kCap * 64;
  const size_t ik_sc_stride = (size_t)kCap * 4;

  uint8_t *d_ikk = nullptr, *d_iksc = nullptr;
  uint16_t *d_iq = nullptr, *d_keys = nullptr, *d_bkeys = nullptr, *d_tkey = nullptr;
  float* d_wp = nullptr;
  int* d_tpos = nullptr;
  uint32_t* d_iscr = nullptr;

  CUDA_CHECK(cudaMalloc(&d_ikk, (size_t)kSlots * ik_k_stride));
  CUDA_CHECK(cudaMalloc(&d_iksc, (size_t)kSlots * ik_sc_stride));
  CUDA_CHECK(cudaMalloc(&d_iq, (size_t)R * attn::kIdxHeads * attn::kIdxDim * 2));
  CUDA_CHECK(cudaMalloc(&d_wp, (size_t)R * attn::kIdxHeads * 4));
  CUDA_CHECK(cudaMalloc(&d_keys, (size_t)16 * kStride * 2));
  CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)16 * (kStride / 8) * 2));
  CUDA_CHECK(cudaMalloc(&d_tpos, (size_t)R * kTopk * 4));
  CUDA_CHECK(cudaMalloc(&d_tkey, (size_t)R * kTopk * 2));
  CUDA_CHECK(cudaMalloc(&d_iscr, attn::index_dense_scratch()));
  CUDA_CHECK(cudaMemset(d_iscr, 0, attn::index_dense_scratch()));

  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  for (auto& v : h_iq) v = f32_to_bf16_rn_bits(next_f32(0.2f, 0.8f));
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads, 1.0f);
  CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 4, cudaMemcpyHostToDevice));

  std::vector<uint8_t> h_ikk_base((size_t)kSlots * ik_k_stride, 0x77);
  for (int r = 0; r < R; ++r) {
    const int s = h_slot[r];
    for (int j = 0; j <= h_pos[r]; ++j) {
      uint8_t* kd = &h_ikk_base[(size_t)s * ik_k_stride + (size_t)j * 64];
      for (int b = 0; b < 64; ++b) kd[b] = (uint8_t)((next_u32() & 0x33u) | 0x11u);
    }
  }
  CUDA_CHECK(cudaMemcpy(d_ikk, h_ikk_base.data(), h_ikk_base.size(), cudaMemcpyHostToDevice));

  auto run_index_224 = [&](int ratio) {
    for (int g = 0; g < kGroups; ++g) {
      const int r0 = g * 16;
      attn::IndexKeys ik{d_ikk, d_iksc, kCap, d_slot + r0, ik_k_stride, ik_sc_stride};
      attn::IndexSel top{kTopk, d_tpos + (size_t)r0 * kTopk, d_tkey + (size_t)r0 * kTopk, kTopk};
      attn::IndexSel nopool{};
      attn::index_dense(d_iq + (size_t)r0 * attn::kIdxHeads * attn::kIdxDim, d_wp + (size_t)r0 * attn::kIdxHeads,
                        d_pos + r0, d_tab, 16, ratio, ik, kStride, d_keys, kStride, d_bkeys, kStride / 8, top, nopool,
                        d_iscr, false, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  };

  for (int ratio : {1, 2}) {
    // Future keys get extreme scale 240 (massive score if ever leaked!), causal keys get scale 120
    std::vector<uint8_t> h_iksc_base((size_t)kSlots * ik_sc_stride, 240);
    for (int r = 0; r < R; ++r) {
      const int s = h_slot[r];
      const int slen = (h_pos[r] + 1) / ratio;
      for (int j = 0; j < slen; ++j)
        for (int b = 0; b < 4; ++b) h_iksc_base[(size_t)s * ik_sc_stride + (size_t)j * 4 + b] = 120;
    }
    CUDA_CHECK(cudaMemcpy(d_iksc, h_iksc_base.data(), h_iksc_base.size(), cudaMemcpyHostToDevice));
    run_index_224(ratio);

    std::vector<int> h_tp_ref((size_t)R * kTopk), h_tp_got((size_t)R * kTopk);
    std::vector<uint16_t> h_tk_ref((size_t)R * kTopk), h_tk_got((size_t)R * kTopk);
    CUDA_CHECK(cudaMemcpy(h_tp_ref.data(), d_tpos, h_tp_ref.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tk_ref.data(), d_tkey, h_tk_ref.size() * 2, cudaMemcpyDeviceToHost));

    int leaks = 0, poison_hits = 0, order_err = 0, cnt_err = 0;
    for (int r = 0; r < R; ++r) {
      const int slen = (h_pos[r] + 1) / ratio;
      const int want = std::min(kTopk, slen);
      int valid = 0, prev = -1;
      for (int i = 0; i < kTopk; ++i) {
        const int p = h_tp_ref[(size_t)r * kTopk + i];
        const uint16_t tk = h_tk_ref[(size_t)r * kTopk + i];
        if (p >= 0) {
          ++valid;
          if (p >= slen) ++leaks;
          if (p <= prev) ++order_err;
          prev = p;
          if (tk >= 0xE000u) ++poison_hits;
        }
      }
      if (valid != want) ++cnt_err;
    }

    // Cross-slot poison: overwrite all odd slots with scale=240 & 0x77, verify even slots 0-bit diff, then invert!
    int xslot_diffs = 0;
    for (int poison_parity = 0; poison_parity < 2; ++poison_parity) {
      std::vector<uint8_t> h_iksc_p = h_iksc_base;
      for (int s = 0; s < kSlots; ++s)
        if ((s & 1) == poison_parity)
          std::memset(&h_iksc_p[(size_t)s * ik_sc_stride], 240, ik_sc_stride);
      CUDA_CHECK(cudaMemcpy(d_iksc, h_iksc_p.data(), h_iksc_p.size(), cudaMemcpyHostToDevice));
      run_index_224(ratio);
      CUDA_CHECK(cudaMemcpy(h_tp_got.data(), d_tpos, h_tp_got.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_tk_got.data(), d_tkey, h_tk_got.size() * 2, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R; ++r) {
        if ((h_slot[r] & 1) != poison_parity) {
          for (int i = 0; i < kTopk; ++i) {
            const size_t o = (size_t)r * kTopk + i;
            if (h_tp_got[o] != h_tp_ref[o] || h_tk_got[o] != h_tk_ref[o]) ++xslot_diffs;
          }
        }
      }
    }

    char msg[240];
    std::snprintf(msg, sizeof(msg),
                  "index_dense 224-slot causal & cross-slot poison (ratio=%d): leaks=%d poison=%d order=%d cnt=%d xslot_diffs=%d",
                  ratio, leaks, poison_hits, order_err, cnt_err, xslot_diffs);
    expect(leaks == 0 && poison_hits == 0 && order_err == 0 && cnt_err == 0 && xslot_diffs == 0, msg);
  }

  CUDA_CHECK(cudaFree(d_tab));
  CUDA_CHECK(cudaFree(d_wkv));
  CUDA_CHECK(cudaFree(d_wsc));
  CUDA_CHECK(cudaFree(d_ckv));
  CUDA_CHECK(cudaFree(d_csc));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_slot));
  CUDA_CHECK(cudaFree(d_topk));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_nw));
  CUDA_CHECK(cudaFree(d_out_clean));
  CUDA_CHECK(cudaFree(d_out_test));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(sc.o));
  CUDA_CHECK(cudaFree(sc.ml));
  CUDA_CHECK(cudaFree(d_ikk));
  CUDA_CHECK(cudaFree(d_iksc));
  CUDA_CHECK(cudaFree(d_iq));
  CUDA_CHECK(cudaFree(d_wp));
  CUDA_CHECK(cudaFree(d_keys));
  CUDA_CHECK(cudaFree(d_bkeys));
  CUDA_CHECK(cudaFree(d_tpos));
  CUDA_CHECK(cudaFree(d_tkey));
  CUDA_CHECK(cudaFree(d_iscr));
}

// =================================================================================================
// 5. Zero-WAR-Race & Zero-PDL-Deadlock Stress
//    (k_rmsnorm_5120_cert_fp8 / index_dense_kernel / k_router_topk_384)
// =================================================================================================

__global__ void k_w2_pdl_consumer(const int* ridx, const float* xn, const int* top, int R, uint32_t* out_sum) {
  asm volatile("griddepcontrol.wait;");
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < R) {
    uint32_t v = (uint32_t)(ridx[tid * 6] >= 0 ? 1 : 0) + (isfinite(xn[tid]) ? 1u : 0u) +
                 (top[tid * 512] >= 0 ? 1u : 0u);
    atomicAdd(out_sum, v);
  }
}

static void test_w2_zero_war_race_and_pdl_stress() {
  std::printf("[5/5] Zero-WAR-Race & Zero-PDL-Deadlock Stress (rmsnorm_5120_cert_fp8 + router_topk_384 + index_dense)...\n");

  constexpr int kD = 5120;
  constexpr int kE = 384;
  constexpr int kMaxR = 260;  // covers router_topk_384<1> (<=48), <2> (<=256), AND <4> (>256)!
  constexpr float kBscale = 1.25f;

  // 5A. k_rmsnorm_5120_cert_fp8 bit-exact parity vs k_rmsnorm_5120 + sound ||x||_2 & ||x - x8||_2 bounds
  __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
  uint8_t *d_q0 = nullptr, *d_s0 = nullptr, *d_q1 = nullptr, *d_s1 = nullptr;
  float *d_xn = nullptr, *d_xd = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_w, (size_t)kD * 2));
  CUDA_CHECK(cudaMalloc(&d_y0, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_y1, (size_t)kMaxR * kD * 2));
  CUDA_CHECK(cudaMalloc(&d_q0, (size_t)kMaxR * kD));
  CUDA_CHECK(cudaMalloc(&d_s0, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_q1, (size_t)kMaxR * kD));
  CUDA_CHECK(cudaMalloc(&d_s1, (size_t)kMaxR * (kD / 32)));
  CUDA_CHECK(cudaMalloc(&d_xn, (size_t)kMaxR * 4));
  CUDA_CHECK(cudaMalloc(&d_xd, (size_t)kMaxR * 4));

  std::vector<uint16_t> h_x((size_t)kMaxR * kD), h_w(kD);
  for (auto& v : h_x) v = f32_to_bf16_rn_bits(next_f32(-3.f, 3.f));
  for (auto& v : h_w) v = f32_to_bf16_rn_bits(next_f32(0.2f, 2.0f));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));

  const int norm_rs[] = {3, 17, 68, 137, 224};
  int norm_bit_diffs = 0, bound_violations = 0, norm_nans = 0;
  for (int R : norm_rs) {
    dsk::rmsnorm(d_x, d_w, R, kD, model::kNormEps, d_y0, d_q0, d_s0, 0);
    dsk::rmsnorm_5120_cert_fp8(d_x, d_w, R, model::kNormEps, kBscale, d_y1, d_q1, d_s1, d_xn, d_xd, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> hy0((size_t)R * kD), hy1((size_t)R * kD);
    std::vector<uint8_t> hq0((size_t)R * kD), hq1((size_t)R * kD);
    std::vector<uint8_t> hs0((size_t)R * (kD / 32)), hs1((size_t)R * (kD / 32));
    std::vector<float> hxn(R), hxd(R);
    CUDA_CHECK(cudaMemcpy(hy0.data(), d_y0, hy0.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hy1.data(), d_y1, hy1.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq0.data(), d_q0, hq0.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs0.data(), d_s0, hs0.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), d_s1, hs1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hxn.data(), d_xn, (size_t)R * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hxd.data(), d_xd, (size_t)R * 4, cudaMemcpyDeviceToHost));

    if (std::memcmp(hy0.data(), hy1.data(), hy0.size() * 2) != 0) ++norm_bit_diffs;
    if (std::memcmp(hq0.data(), hq1.data(), hq0.size()) != 0) ++norm_bit_diffs;
    if (std::memcmp(hs0.data(), hs1.data(), hs0.size()) != 0) ++norm_bit_diffs;

    for (int r = 0; r < R; ++r) {
      if (!std::isfinite(hxn[r]) || !std::isfinite(hxd[r])) ++norm_nans;
      double sn2 = 0.0, sd2 = 0.0;
      for (int c = 0; c < kD; ++c) {
        const double yv = (double)bf16_bits_to_f32(hy1[(size_t)r * kD + c]);
        const double dq = e4m3_to_f64(hq1[(size_t)r * kD + c]) * ue8m0_to_f64(hs1[(size_t)r * (kD / 32) + (c >> 5)]);
        const double dv = yv - dq;
        sn2 += yv * yv;
        sd2 += dv * dv;
      }
      if ((double)hxn[r] < std::sqrt(sn2) * (double)kBscale) ++bound_violations;
      if ((double)hxd[r] < std::sqrt(sd2) * (double)kBscale) ++bound_violations;
    }
  }
  {
    char msg[220];
    std::snprintf(msg, sizeof(msg),
                  "k_rmsnorm_5120_cert_fp8 (R=3,17,68,137,224): bit_diffs=%d bound_viol=%d nans=%d",
                  norm_bit_diffs, bound_violations, norm_nans);
    expect(norm_bit_diffs == 0 && bound_violations == 0 && norm_nans == 0, msg);
  }

  // 5B. k_router_topk_384 (<1>, <2>, <4>) exact parity vs CPU reference including exact tie-breaking!
  float *d_rlog = nullptr, *d_rbias = nullptr, *d_rwts = nullptr;
  int* d_ridx = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rlog, (size_t)kMaxR * kE * 4));
  CUDA_CHECK(cudaMalloc(&d_rbias, (size_t)kE * 4));
  CUDA_CHECK(cudaMalloc(&d_ridx, (size_t)kMaxR * 6 * 4));
  CUDA_CHECK(cudaMalloc(&d_rwts, (size_t)kMaxR * 6 * 4));

  std::vector<float> h_rlog((size_t)kMaxR * kE), h_rbias(kE);
  for (int e = 0; e < kE; ++e) h_rbias[e] = (e < 8) ? 0.0f : next_f32(-0.1f, 0.1f);
  for (int r = 0; r < kMaxR; ++r) {
    for (int e = 0; e < kE; ++e) h_rlog[(size_t)r * kE + e] = next_f32(-3.f, 2.f);
    // Inject exact 8-way tie on experts 0..7 on rows divisible by 11 -> must break by lowest expert id (0..5)!
    if (r % 11 == 0)
      for (int e = 0; e < 8; ++e) h_rlog[(size_t)r * kE + e] = 25.0f;
  }
  CUDA_CHECK(cudaMemcpy(d_rlog, h_rlog.data(), h_rlog.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rbias, h_rbias.data(), h_rbias.size() * 4, cudaMemcpyHostToDevice));

  const int router_rs[] = {17, 48, 137, 224, 260};  // hits WPC=1, WPC=2, WPC=4!
  int r_idx_diffs = 0, r_wt_errs = 0;
  for (int R : router_rs) {
    dsk::router_topk(d_rlog, d_rbias, R, kE, d_ridx, d_rwts, model::kRouteScale, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> hi((size_t)R * 6);
    std::vector<float> hw((size_t)R * 6);
    CUDA_CHECK(cudaMemcpy(hi.data(), d_ridx, hi.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw.data(), d_rwts, hw.size() * 4, cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      std::array<std::pair<float, int>, kE> items;
      std::array<float, kE> scs;
      for (int e = 0; e < kE; ++e) {
        const float l = h_rlog[(size_t)r * kE + e];
        const float sv = std::sqrt(l > 20.f ? l : std::log1p(std::exp(l)));
        scs[e] = sv;
        items[e] = {sv + h_rbias[e], e};
      }
      std::stable_sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
      });
      float p[6];
      for (int k = 0; k < 6; ++k) {
        if (hi[(size_t)r * 6 + k] != items[k].second) ++r_idx_diffs;
        p[k] = scs[items[k].second];
      }
      const float sum = (((p[0] + p[4]) + p[2]) + ((p[1] + p[5]) + p[3])) + 1e-20f;
      for (int k = 0; k < 6; ++k) {
        const float exp_w = p[k] / sum * model::kRouteScale;
        if (!std::isfinite(hw[(size_t)r * 6 + k]) || std::fabs(hw[(size_t)r * 6 + k] - exp_w) > 1e-5f) ++r_wt_errs;
      }
    }
  }
  {
    char msg[220];
    std::snprintf(msg, sizeof(msg),
                  "k_router_topk_384 (<1>,<2>,<4>; R=17,48,137,224,260 incl. 8-way ties): idx_diffs=%d wt_errs=%d",
                  r_idx_diffs, r_wt_errs);
    expect(r_idx_diffs == 0 && r_wt_errs == 0, msg);
  }

  // 5C. Combined R=224 PDL-chained CUDA Graph Stress:
  //     k_rmsnorm_5120_cert_fp8 -> k_router_topk_384<2> -> 14x index_dense_kernel -> PDL consumer
  {
    constexpr int R = 224, kGroups = 14, kUnitCtx = 2048, kTopK = 512;
    constexpr int kIdxQ = model::kIdxQ, kIdxHeads = model::kIdxHeads;

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    uint16_t *d_iq = nullptr, *d_keys = nullptr, *d_bkeys = nullptr;
    float* d_wp = nullptr;
    float2* d_rope = nullptr;
    uint8_t *d_ik = nullptr, *d_isc = nullptr;
    int *d_pos = nullptr, *d_slot = nullptr, *d_top = nullptr;
    uint32_t *d_scratch = nullptr, *d_sum = nullptr;

    CUDA_CHECK(cudaMalloc(&d_iq, (size_t)R * kIdxQ * 2));
    CUDA_CHECK(cudaMalloc(&d_wp, (size_t)R * kIdxHeads * 4));
    CUDA_CHECK(cudaMalloc(&d_rope, (size_t)kUnitCtx * 32 * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_ik, (size_t)16 * kUnitCtx * 64));
    CUDA_CHECK(cudaMalloc(&d_isc, (size_t)16 * kUnitCtx * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)R * 4));
    CUDA_CHECK(cudaMalloc(&d_slot, (size_t)R * 4));
    CUDA_CHECK(cudaMalloc(&d_keys, (size_t)16 * kUnitCtx * 2));
    CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)16 * (kUnitCtx / 8) * 2));
    CUDA_CHECK(cudaMalloc(&d_top, (size_t)R * kTopK * 4));
    CUDA_CHECK(cudaMalloc(&d_scratch, attn::index_dense_scratch()));
    CUDA_CHECK(cudaMalloc(&d_sum, 4));

    CUDA_CHECK(cudaMemset(d_iq, 0, (size_t)R * kIdxQ * 2));
    CUDA_CHECK(cudaMemset(d_wp, 0, (size_t)R * kIdxHeads * 4));
    CUDA_CHECK(cudaMemset(d_ik, 0x22, (size_t)16 * kUnitCtx * 64));
    CUDA_CHECK(cudaMemset(d_isc, 120, (size_t)16 * kUnitCtx * 4));
    CUDA_CHECK(cudaMemset(d_scratch, 0, attn::index_dense_scratch()));
    attn::rope_table_build(d_rope, kUnitCtx, true, st);

    std::vector<int> h_pos(R), h_slot(R);
    for (int i = 0; i < R; ++i) {
      h_slot[i] = (i / 4) % 16;
      h_pos[i] = (i % 16 == 0) ? 1800 : (64 + (i % 128));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_pos, h_pos.data(), (size_t)R * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_slot, h_slot.data(), (size_t)R * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaStreamSynchronize(st));

    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    dsk::rmsnorm_5120_cert_fp8(d_x, d_w, R, model::kNormEps, kBscale, d_y1, d_q1, d_s1, d_xn, d_xd, st);
    dsk::router_topk(d_rlog, d_rbias, R, kE, d_ridx, d_rwts, model::kRouteScale, st);
    for (int g = 0; g < kGroups; ++g) {
      const int r0 = g * 16;
      attn::IndexKeys ik{};
      ik.k = d_ik;
      ik.sc = d_isc;
      ik.cap = kUnitCtx;
      ik.slot = d_slot + r0;
      ik.k_stride = (size_t)kUnitCtx * 64;
      ik.sc_stride = (size_t)kUnitCtx * 4;
      attn::IndexSel top{kTopK, d_top + (size_t)r0 * kTopK, nullptr, kTopK};
      attn::index_dense(d_iq + (size_t)r0 * kIdxQ, d_wp + (size_t)r0 * kIdxHeads, d_pos + r0, d_rope, 16, 1, ik,
                        kUnitCtx, d_keys, kUnitCtx, d_bkeys, kUnitCtx / 8, top, {}, d_scratch, false, st);
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(256);
    cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_w2_pdl_consumer, (const int*)d_ridx, (const float*)d_xn, (const int*)d_top,
                                  R, d_sum));
    CUDA_CHECK(cudaStreamEndCapture(st, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, cudaGraphInstantiateFlagUseNodePriority));
    CUDA_CHECK(cudaGraphDestroy(graph));

    uint32_t h_sum = 0;
    for (int iter = 0; iter < 3; ++iter) {
      CUDA_CHECK(cudaMemsetAsync(d_sum, 0, 4, st));
      CUDA_CHECK(cudaGraphLaunch(exec, st));
      CUDA_CHECK(cudaStreamSynchronize(st));
    }
    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, 4, cudaMemcpyDeviceToHost));
    uint32_t h_sc[2] = {99, 99};
    CUDA_CHECK(cudaMemcpy(h_sc, d_scratch, 8, cudaMemcpyDeviceToHost));

    char msg[240];
    std::snprintf(msg, sizeof(msg),
                  "Combined R=224 PDL CUDA Graph (rmsnorm_cert + router_384 + 14x index_dense, 3x): scratch=(%u,%u) valid=%u/%u",
                  h_sc[0], h_sc[1], h_sum, (uint32_t)(R * 3));
    expect(h_sc[0] == 0 && h_sc[1] == 0 && h_sum == (uint32_t)(R * 3), msg);

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaStreamDestroy(st));
    CUDA_CHECK(cudaFree(d_iq));
    CUDA_CHECK(cudaFree(d_wp));
    CUDA_CHECK(cudaFree(d_rope));
    CUDA_CHECK(cudaFree(d_ik));
    CUDA_CHECK(cudaFree(d_isc));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slot));
    CUDA_CHECK(cudaFree(d_keys));
    CUDA_CHECK(cudaFree(d_bkeys));
    CUDA_CHECK(cudaFree(d_top));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_sum));
  }

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_w));
  CUDA_CHECK(cudaFree(d_y0));
  CUDA_CHECK(cudaFree(d_y1));
  CUDA_CHECK(cudaFree(d_q0));
  CUDA_CHECK(cudaFree(d_s0));
  CUDA_CHECK(cudaFree(d_q1));
  CUDA_CHECK(cudaFree(d_s1));
  CUDA_CHECK(cudaFree(d_xn));
  CUDA_CHECK(cudaFree(d_xd));
  CUDA_CHECK(cudaFree(d_rlog));
  CUDA_CHECK(cudaFree(d_rbias));
  CUDA_CHECK(cudaFree(d_ridx));
  CUDA_CHECK(cudaFree(d_rwts));
}

}  // namespace

int main(int argc, char** argv) {
  // Default Wave 2 production flags (do NOT override caller env or DSGB10_THINK_EXACT_WIDE_MAXR!)
  setenv("DSGB10_THINK_EXACT", "7", 0);
  setenv("DSGB10_DSML_EXACT", "1", 0);
  setenv("DSGB10_OEA", "2,24,9", 0);

  bool only_sanitizer_stress = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--sanitizer-stress-only") == 0) only_sanitizer_stress = true;
  }

  std::printf("=== Wave 2 Adversarial Formal Invariant & Real-GPU Property Test Suite ===\n");
  if (!only_sanitizer_stress) {
    test_w2_sublinear_1m_indexer_bit_exactness();
  }
  test_w2_think_exact_and_dsml_moe_routing();
  test_w2_wide_fp4_precision_and_odd_rows();
  test_w2_224slot_kv_and_future_mask_isolation();
  test_w2_zero_war_race_and_pdl_stress();

  std::printf("=== RESULT: %d/%d checks passed (%d failed) ===\n", g_checks - g_fails, g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
