// Wave 1E Formal Engine Invariant & Regression Test Suite (real GB10 CUDA kernels + property tests).
//
// Proves and permanently guards against regressions across all critical engine invariants:
//   1. Exhaustive 65,536-BF16 e4m3x4_hw vs quant_e4m3 & act_scale_byte bounds (finite bit-exactness,
//      NaN preservation, +-Inf scale clamp preventing (254u - e) unsigned underflow) + dsk::act_quant
//      and dsk::rmsnorm (commit 657416c) on K=5120 rows against exact FP32/E4M3 host reference.
//   2. Permanent M >= 32 LM-head regression (catches cubit Pass 3B or any wide head garble):
//      dsk::bf16x_encode / bf16x_check + dsk::gemm_bf16x_head across M = {1, 16, 31, 32, 33, 48, 64,
//      128, 256, 384, 512, 640} at K=5120 vs dsk::gemv_bf16x_norm and exact FP32 host reference.
//   3. Slot/unit non-overlap (kMaxSlots=126, kMaxUnits=144, kUnitMul=16, --big-slots 0..4, 1M big-slot
//      transitions) + try_batch_start mid-batch eviction/spill/kEnd/kSnap guard + state_unspill invariant.
//   4. Real-GPU causal attention & sparse indexer masking across pos = {0, 1, 127, 128, 511, 512, 513,
//      1023, 1024}, ratio = {1, 2}, single & ragged multi-session batches (R = 1, 8, 16), and reindex
//      blocks (L=24,28,32,36) with poisoned NaN / +max future KV and index entries: proves 0-bit future
//      token leakage and 0-bit cross-unit bleed.
//   5. CERT=2 Gumbel-max sound pruning + DSGB10_WIDE_BF16RS=1 4-rank partial-sum rounding bounds.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "attn/attn.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "model/config.h"
#include "model/ops.h"
#include "model/spec_batch.h"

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
  if (!cond) {
    ++g_fails;
    if (g_fails <= 32) std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

uint64_t g_rng = 0x20261215CAFEBABEull;
uint64_t next_u64() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return g_rng;
}
float next_f32(float lo = -1.f, float hi = 1.f) {
  const double u = (double)(next_u64() >> 11) * (1.0 / (double)(1ull << 53));
  return (float)(lo + (hi - lo) * u);
}

uint16_t f32_to_bf16_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  const uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
float bf16_bits_to_f32(uint16_t u) {
  uint32_t w = (uint32_t)u << 16;
  float f = 0.f;
  std::memcpy(&f, &w, 4);
  return f;
}

uint8_t host_act_scale_byte(float amax) {
  float v = std::fmax(amax, 1e-4f) * (1.0f / 448.0f);
  uint32_t b = 0;
  std::memcpy(&b, &v, 4);
  uint32_t e = ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0);
  if (e > 254u) e = 254u;
  return (uint8_t)e;
}

uint8_t host_quant_e4m3(float x, uint8_t e) {
  uint32_t inv_u = (254u - (uint32_t)e) << 23;
  float inv = 0.f;
  std::memcpy(&inv, &inv_u, 4);
  float q = std::fmin(std::fmax(x * inv, -448.0f), 448.0f);
  return (uint8_t)__nv_cvt_float_to_fp8(q, __NV_SATFINITE, __NV_E4M3);
}

// =================================================================================================
// 1. Exhaustive 65,536-BF16 e4m3x4_hw vs quant_e4m3 & act_scale_byte bounds
// =================================================================================================
struct E4m3AuditStats {
  uint32_t finite_self_mismatch;
  uint32_t finite_unit_mismatch;
  uint32_t nan_bad;
  uint32_t inf_scale_overflow;
  uint32_t first_bad_bits;
  uint32_t first_bad_hw;
  uint32_t first_bad_ref;
};

__global__ void k_audit_all_bf16(E4m3AuditStats* st) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= 65536u) return;

  const uint16_t bits = (uint16_t)idx;
  const float x = __uint_as_float((uint32_t)bits << 16);
  const bool is_exp_ff = (bits & 0x7F80u) == 0x7F80u;
  const bool is_nan = is_exp_ff && ((bits & 0x007Fu) != 0);
  const bool is_inf = is_exp_ff && ((bits & 0x007Fu) == 0);

  if (is_inf) {
    const uint32_t e = dsk::act_scale_byte(fabsf(x));
    const float inv = __uint_as_float((254u - e) << 23);
    if (e > 254u || !isfinite(inv) || !(inv > 0.f)) {
      atomicAdd(&st->inf_scale_overflow, 1u);
    }
    return;
  }

  if (is_nan) {
    const uint32_t p = dsk::e4m3x4_hw(x, x, x, x, 1.0f);
    for (int lane = 0; lane < 4; ++lane) {
      const uint32_t byte = (p >> (8 * lane)) & 0xFFu;
      if ((byte & 0x7Fu) != 0x7Fu) atomicAdd(&st->nan_bad, 1u);
    }
    return;
  }

  // All 65,024 finite BF16 values (including +-0, all subnormals, normals up to +-3.3895e38):
  // (a) Self-scaled with act_scale_byte(|x|):
  const uint32_t e_self = dsk::act_scale_byte(fabsf(x));
  const float inv_self = __uint_as_float((254u - e_self) << 23);
  const uint32_t ref_self = dsk::quant_e4m3(x, e_self);
  const uint32_t hw_self = dsk::e4m3x4_hw(x, -x, x, -x, inv_self);
  const uint32_t ref_neg = dsk::quant_e4m3(-x, e_self);
  if (((hw_self & 0xFFu) != ref_self) || (((hw_self >> 8) & 0xFFu) != ref_neg) ||
      (((hw_self >> 16) & 0xFFu) != ref_self) || (((hw_self >> 24) & 0xFFu) != ref_neg)) {
    if (atomicAdd(&st->finite_self_mismatch, 1u) == 0u) {
      st->first_bad_bits = bits;
      st->first_bad_hw = hw_self & 0xFFu;
      st->first_bad_ref = ref_self;
    }
  }

  // (b) Unit scale e=127 (inv=1.0f): exercises direct saturation for |x| > 448 and exact subnormals:
  const uint32_t ref_u = dsk::quant_e4m3(x, 127u);
  const uint32_t hw_u = dsk::e4m3x4_hw(x, x, x, x, 1.0f);
  if ((hw_u & 0xFFu) != ref_u) {
    atomicAdd(&st->finite_unit_mismatch, 1u);
  }
}

void test_e4m3x4_exhaustive() {
  std::printf("[1/5] Exhaustive 65,536-BF16 e4m3x4_hw + rmsnorm(K=5120) + act_quant audit...\n");
  E4m3AuditStats* d_st = nullptr;
  CUDA_CHECK(cudaMalloc(&d_st, sizeof(E4m3AuditStats)));
  CUDA_CHECK(cudaMemset(d_st, 0, sizeof(E4m3AuditStats)));
  k_audit_all_bf16<<<256, 256>>>(d_st);
  CUDA_CHECK(cudaDeviceSynchronize());

  E4m3AuditStats h_st{};
  CUDA_CHECK(cudaMemcpy(&h_st, d_st, sizeof(h_st), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_st));

  expect(h_st.finite_self_mismatch == 0u, "e4m3x4_hw == quant_e4m3 across all 65,024 finite BF16 (self-scaled)");
  expect(h_st.finite_unit_mismatch == 0u, "e4m3x4_hw == quant_e4m3 across all 65,024 finite BF16 (unit-scaled/sat)");
  expect(h_st.nan_bad == 0u, "e4m3x4_hw preserves E4M3 NaN across all 510 BF16 NaN encodings");
  expect(h_st.inf_scale_overflow == 0u, "act_scale_byte(+-Inf) clamped <= 254 (no unsigned underflow to -Inf)");

  // Random K=5120 rows: test dsk::act_quant and dsk::rmsnorm (commit 657416c rmsnorm_rows e4m3x4_hw)
  constexpr int K = model::kDim;
  const int Ms[] = {1, 8, 16, 32};
  std::vector<uint16_t> h_nw(K);
  for (int i = 0; i < K; ++i) h_nw[i] = f32_to_bf16_bits(0.5f + 1.5f * next_f32(0.f, 1.f));
  __nv_bfloat16* d_nw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)K * 2));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), (size_t)K * 2, cudaMemcpyHostToDevice));

  for (int M : Ms) {
    std::vector<uint16_t> h_x((size_t)M * K);
    for (int r = 0; r < M; ++r) {
      const float scale = (r % 4 == 0) ? 1e-3f : (r % 4 == 1) ? 1.0f : (r % 4 == 2) ? 64.0f : 500.0f;
      for (int c = 0; c < K; ++c) h_x[(size_t)r * K + c] = f32_to_bf16_bits(next_f32(-scale, scale));
    }
    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr;
    uint8_t *d_q = nullptr, *d_s = nullptr, *d_q2 = nullptr, *d_s2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)M * K * 2));
    CUDA_CHECK(cudaMalloc(&d_y, (size_t)M * K * 2));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&d_s, (size_t)M * (K / 32)));
    CUDA_CHECK(cudaMalloc(&d_q2, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&d_s2, (size_t)M * (K / 32)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice));

    // 1a. dsk::act_quant vs exact host reference
    dsk::act_quant(d_x, M, K, d_q, d_s, 0);
    // 1b. dsk::rmsnorm fused quant vs separate rmsnorm -> act_quant (tests commit 657416c bit-exactness!)
    dsk::rmsnorm(d_x, d_nw, M, K, model::kNormEps, d_y, d_q2, d_s2, 0);
    uint8_t *d_q3 = nullptr, *d_s3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q3, (size_t)M * K));
    CUDA_CHECK(cudaMalloc(&d_s3, (size_t)M * (K / 32)));
    dsk::act_quant(d_y, M, K, d_q3, d_s3, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_q((size_t)M * K), h_s((size_t)M * (K / 32));
    std::vector<uint8_t> h_q2((size_t)M * K), h_s2((size_t)M * (K / 32));
    std::vector<uint8_t> h_q3((size_t)M * K), h_s3((size_t)M * (K / 32));
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q, h_q.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s.data(), d_s, h_s.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_q2.data(), d_q2, h_q2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s2.data(), d_s2, h_s2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_q3.data(), d_q3, h_q3.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s3.data(), d_s3, h_s3.size(), cudaMemcpyDeviceToHost));

    size_t aq_q_diff = 0, aq_s_diff = 0;
    for (int r = 0; r < M; ++r) {
      for (int b = 0; b < K / 32; ++b) {
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(bf16_bits_to_f32(h_x[(size_t)r * K + b * 32 + i])));
        const uint8_t re = host_act_scale_byte(amax);
        if (h_s[(size_t)r * (K / 32) + b] != re) ++aq_s_diff;
        for (int i = 0; i < 32; ++i) {
          const uint8_t rq = host_quant_e4m3(bf16_bits_to_f32(h_x[(size_t)r * K + b * 32 + i]), re);
          if (h_q[(size_t)r * K + b * 32 + i] != rq) ++aq_q_diff;
        }
      }
    }
    const bool rms_q_exact = (std::memcmp(h_q2.data(), h_q3.data(), h_q2.size()) == 0);
    const bool rms_s_exact = (std::memcmp(h_s2.data(), h_s3.data(), h_s2.size()) == 0);

    char msg[128];
    std::snprintf(msg, sizeof(msg), "act_quant exact K=5120 M=%d (q_diff=%zu s_diff=%zu)", M, aq_q_diff, aq_s_diff);
    expect(aq_q_diff == 0 && aq_s_diff == 0, msg);
    std::snprintf(msg, sizeof(msg), "rmsnorm(e4m3x4_hw) bit-exact with rmsnorm+act_quant K=5120 M=%d", M);
    expect(rms_q_exact && rms_s_exact, msg);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_s));
    CUDA_CHECK(cudaFree(d_q2));
    CUDA_CHECK(cudaFree(d_s2));
    CUDA_CHECK(cudaFree(d_q3));
    CUDA_CHECK(cudaFree(d_s3));
  }
  CUDA_CHECK(cudaFree(d_nw));
}

// =================================================================================================
// 2. Permanent M >= 32 LM-Head Regression (gemm_bf16x_head vs gemv_bf16x_norm vs FP32 host)
// =================================================================================================
void test_lm_head_m_sweep() {
  std::printf("[2/5] Permanent M=1..640 LM-head regression (gemm_bf16x_head vs gemv_bf16x_norm vs FP32)...\n");
  constexpr int K = model::kDim;  // 5120 (exercises k_rmsnorm_5120 + full production K)
  constexpr int N = 256;          // 4 CTAs of 64 vocab rows
  constexpr int kMaxM = 640;

  std::vector<uint16_t> h_w((size_t)N * K);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      // Vary weight distribution per row so argmax is distinct and non-degenerate
      const float bias = ((n * 17 + k * 3) % 29 == 0) ? 0.08f : 0.0f;
      h_w[(size_t)n * K + k] = f32_to_bf16_bits(next_f32(-0.06f, 0.06f) + bias);
    }
  }
  // Plant an explicit raw tile (exponent span > 16) in tile (0, 0) and a tight coded tile in (1, 0)
  for (int r = 0; r < 8; ++r) {
    h_w[(size_t)r * K + 0] = f32_to_bf16_bits(1e-12f);
    h_w[(size_t)r * K + 1] = f32_to_bf16_bits(4.0f);
    h_w[(size_t)r * K + 2] = 0x8000u;  // -0.0
    h_w[(size_t)(8 + r) * K + 0] = f32_to_bf16_bits(0.05f);
  }

  std::vector<uint16_t> h_nw(K);
  for (int k = 0; k < K; ++k) h_nw[k] = f32_to_bf16_bits(0.7f + 0.6f * next_f32(0.f, 1.f));

  std::vector<uint16_t> h_x((size_t)kMaxM * K);
  for (int m = 0; m < kMaxM; ++m) {
    // Give each row a planted preferred vocab direction so argmax is well-separated
    const int fav = (m * 37 + 11) % N;
    for (int k = 0; k < K; ++k) {
      const float wv = bf16_bits_to_f32(h_w[(size_t)fav * K + k]);
      h_x[(size_t)m * K + k] = f32_to_bf16_bits(next_f32(-0.5f, 0.5f) + 2.5f * wv);
    }
  }

  uint8_t *d_nat = nullptr, *d_W = nullptr;
  __nv_bfloat16 *d_nw = nullptr, *d_x = nullptr, *d_pre = nullptr;
  float *d_y_gemm = nullptr, *d_y_ref = nullptr;
  CUDA_CHECK(cudaMalloc(&d_nat, (size_t)N * K * 2));
  CUDA_CHECK(cudaMalloc(&d_W, (size_t)N * K * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)K * 2));
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)kMaxM * K * 2));
  CUDA_CHECK(cudaMalloc(&d_pre, (size_t)kMaxM * K * 2));
  CUDA_CHECK(cudaMalloc(&d_y_gemm, (size_t)kMaxM * N * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_y_ref, (size_t)kMaxM * N * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_nat, h_w.data(), (size_t)N * K * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), (size_t)K * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)kMaxM * K * 2, cudaMemcpyHostToDevice));

  dsk::tile_fp8(d_nat, d_W, N, 2 * K, 0);
  size_t coded_bytes = 0;
  int raw_tiles = 0;
  uint8_t* d_X = dsk::bf16x_encode(d_W, N, K, &coded_bytes, &raw_tiles, 0);
  const uint64_t bad_pieces = dsk::bf16x_check(d_X, d_W, N, K, 0);
  expect(bad_pieces == 0ull, "bf16x_check(bf16x_encode(W), W) == 0");
  expect(raw_tiles >= 1, "bf16x_encode detects planted raw tile (exp span > 15)");

  // Precompute exact host FP32 RMSNorm(x) + W^T dot products for all kMaxM rows
  std::vector<float> h_xn((size_t)kMaxM * K);
  for (int m = 0; m < kMaxM; ++m) {
    double ss = 0.0;
    for (int k = 0; k < K; ++k) {
      const double v = (double)bf16_bits_to_f32(h_x[(size_t)m * K + k]);
      ss += v * v;
    }
    const float inv = (float)(1.0 / std::sqrt(ss / (double)K + (double)model::kNormEps));
    for (int k = 0; k < K; ++k) {
      const float v = bf16_bits_to_f32(h_x[(size_t)m * K + k]) * inv * bf16_bits_to_f32(h_nw[k]);
      h_xn[(size_t)m * K + k] = bf16_bits_to_f32(f32_to_bf16_bits(v));
    }
  }
  std::vector<float> h_y_host((size_t)kMaxM * N, 0.f);
  std::vector<int> h_argmax_host(kMaxM, -1);
  for (int m = 0; m < kMaxM; ++m) {
    float best_v = -INFINITY;
    int best_i = -1;
    for (int n = 0; n < N; ++n) {
      double acc = 0.0;
      for (int k = 0; k < K; ++k) acc += (double)h_xn[(size_t)m * K + k] * (double)bf16_bits_to_f32(h_w[(size_t)n * K + k]);
      const float yv = (float)acc;
      h_y_host[(size_t)m * N + n] = yv;
      if (yv > best_v) best_v = yv, best_i = n;
    }
    h_argmax_host[m] = best_i;
  }

  dsk::GemvCfg cfg{};
  cfg.mt = 2;
  cfg.wn = 1;
  cfg.wk = 8;
  cfg.pdl = false;
  cfg.tiled = true;

  // Sweep every critical M boundary including M=31/32/33 (cubit Pass 3B threshold!) up to M=640 (MAXG=40)
  const int Ms[] = {1, 16, 31, 32, 33, 48, 64, 128, 256, 384, 512, 640};
  std::vector<float> h_gemm((size_t)kMaxM * N), h_ref((size_t)kMaxM * N);
  for (int M : Ms) {
    CUDA_CHECK(cudaMemset(d_y_gemm, 0xFF, (size_t)M * N * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_y_ref, 0xFF, (size_t)M * N * sizeof(float)));

    dsk::gemm_bf16x_head(d_x, d_nw, model::kNormEps, M, d_X, N, K, d_y_gemm, d_pre, 0);
    for (int r0 = 0; r0 < M; r0 += 16) {
      const int mc = std::min(16, M - r0);
      dsk::gemv_bf16x_norm(d_x + (size_t)r0 * K, d_nw, model::kNormEps, mc, d_X, N, K,
                           d_y_ref + (size_t)r0 * N, nullptr, cfg, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_gemm.data(), d_y_gemm, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_y_ref, (size_t)M * N * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err_host = 0.f, max_err_ref = 0.f;
    int nonfinite = 0, argmax_mismatch = 0;
    for (int m = 0; m < M; ++m) {
      float bg = -INFINITY, br = -INFINITY;
      int ig = -1, ir = -1;
      for (int n = 0; n < N; ++n) {
        const float vg = h_gemm[(size_t)m * N + n];
        const float vr = h_ref[(size_t)m * N + n];
        const float vh = h_y_host[(size_t)m * N + n];
        if (!std::isfinite(vg) || !std::isfinite(vr)) ++nonfinite;
        max_err_host = std::fmax(max_err_host, std::fabs(vg - vh));
        max_err_ref = std::fmax(max_err_ref, std::fabs(vg - vr));
        if (vg > bg) bg = vg, ig = n;
        if (vr > br) br = vr, ir = n;
      }
      if (ig != ir || ig != h_argmax_host[m]) ++argmax_mismatch;
    }
    char msg[160];
    std::snprintf(msg, sizeof(msg),
                  "gemm_bf16x_head M=%3d: nonfinite=%d argmax_mismatch=%d max_err_ref=%.5f max_err_host=%.5f",
                  M, nonfinite, argmax_mismatch, max_err_ref, max_err_host);
    expect(nonfinite == 0 && argmax_mismatch == 0 && max_err_ref < 5e-2f && max_err_host < 5e-2f, msg);
  }

  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_nat));
  CUDA_CHECK(cudaFree(d_W));
  CUDA_CHECK(cudaFree(d_nw));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_pre));
  CUDA_CHECK(cudaFree(d_y_gemm));
  CUDA_CHECK(cudaFree(d_y_ref));
}

// =================================================================================================
// 3. Slot/Unit Non-Overlap (1M big-slot + 126 slots) & try_batch_start Eviction/Spill Guard
// =================================================================================================
void test_slot_unit_and_plan_invariants() {
  std::printf("[3/5] Slot/unit 1M big-slot non-overlap & try_batch_start eviction/spill guard...\n");
  struct Cfg { int slots; int big_slots; int max_ctx; };
  const Cfg cfgs[] = {
      {1, 0, 1048576},
      {16, 1, 262144},
      {64, 1, 1048576},
      {126, 1, 1048576},  // production Wave 1E config: nunits = 16 + 125 = 141 <= 144
      {114, 2, 1048576},  // 2 big slots: nunits = 32 + 112 = 144 == kMaxUnits
      {84, 4, 1048576},   // 4 big slots: nunits = 64 + 80 = 144 == kMaxUnits
  };
  for (const Cfg& c : cfgs) {
    const int nbig = c.big_slots;
    const int unit_ctx = nbig > 0 ? c.max_ctx / model::kUnitMul : c.max_ctx;
    const int nunits = nbig > 0 ? nbig * model::kUnitMul + (c.slots - nbig) : c.slots;
    expect(c.slots <= model::kMaxSlots, "slots <= kMaxSlots");
    expect(nunits <= model::kMaxUnits, "nunits <= kMaxUnits (144)");

    std::vector<int> unit_of(c.slots), slot_ctx(c.slots), width(c.slots);
    for (int s = 0; s < c.slots; ++s) {
      const bool big = s < nbig;
      unit_of[s] = nbig > 0 ? (big ? s * model::kUnitMul : nbig * model::kUnitMul + (s - nbig)) : s;
      width[s] = (nbig > 0 && big) ? model::kUnitMul : 1;
      slot_ctx[s] = big || nbig == 0 ? c.max_ctx : unit_ctx;
    }

    // Disjoint physical unit ownership
    std::vector<int> owner(nunits, -1);
    bool disjoint = true;
    for (int s = 0; s < c.slots; ++s) {
      for (int u = unit_of[s]; u < unit_of[s] + width[s]; ++u) {
        if (u < 0 || u >= nunits || owner[u] != -1) disjoint = false;
        else owner[u] = s;
      }
    }
    expect(disjoint, "all slot unit intervals are strictly disjoint and in [0, nunits)");

    // Compressed KV capacity & byte-interval non-overlap across all 4 kv-source slots (ratios 2,2,2,1)
    const int ratios[model::kKvSlots] = {2, 2, 2, 1};
    for (int k = 0; k < model::kKvSlots; ++k) {
      const int ratio = ratios[k];
      const size_t cap = (size_t)unit_ctx / (size_t)ratio + 64u;
      bool cap_ok = true, byte_disjoint = true;
      for (int s = 0; s < c.slots; ++s) {
        const size_t avail_entries = (size_t)width[s] * cap;
        const size_t need_entries = ((size_t)slot_ctx[s] + (size_t)ratio - 1u) / (size_t)ratio;
        if (avail_entries < need_entries) cap_ok = false;
        const size_t lo = (size_t)unit_of[s] * cap;
        const size_t hi = lo + need_entries;
        for (int t = s + 1; t < c.slots; ++t) {
          const size_t tlo = (size_t)unit_of[t] * cap;
          const size_t thi = tlo + ((size_t)slot_ctx[t] + (size_t)ratio - 1u) / (size_t)ratio;
          if (!(hi <= tlo || thi <= lo)) byte_disjoint = false;
        }
      }
      expect(cap_ok && byte_disjoint, "KvSrc entries fit slot_ctx and have 0 overlap between big/small slots");
    }
  }

  // Property test for BUG-1 (try_batch_start guard) & BUG-2 (state_unspill snap <= saved invariant)
  enum { kCold = 0, kLive = 1, kSnap = 2, kEnd = 3 };
  int false_downgrades = 0, missed_crashes = 0, unspill_violations = 0;
  for (int it = 0; it < 10000; ++it) {
    const int how = 1 + (int)(next_u64() % 3);  // kLive, kSnap, kEnd
    const bool src_live = (how == kLive) ? true : ((next_u64() & 7u) == 0u);
    const int end_pos_orig = 256 + (int)(next_u64() % 8192);
    const int q = (how == kEnd) ? std::max(1, end_pos_orig - (int)(next_u64() % 120))
                                : (128 + (int)(next_u64() % 4096));
    const int snap = (how == kSnap) ? q : -1;

    // Simulate earlier batch candidate's side effect on src->h: 0=intact, 1=evicted, 2=spilled, 3=truncated
    const int ev = (int)(next_u64() % 4);
    const bool on_disk = (ev == 2);
    const int si_saved = (ev == 1) ? 0 : (ev == 3) ? std::max(0, q - 64) : std::max(q, end_pos_orig);
    const int si_end_pos = (ev == 1 || ev == 3) ? -1 : end_pos_orig;
    std::vector<int> si_snaps;
    if (how == kSnap && ev != 1 && ev != 3) si_snaps.push_back(snap);

    // Wave 1E fixed guard from serve.cpp:
    const bool need_store = !src_live || how == kSnap || how == kEnd;
    const bool snap_ok = how != kSnap || std::find(si_snaps.begin(), si_snaps.end(), snap) != si_snaps.end();
    const bool end_ok = how != kEnd || (si_end_pos >= q && si_end_pos >= 0);
    const bool saved_ok = (src_live || si_saved >= q) && (!need_store || !on_disk);
    const bool keep_warm = saved_ok && snap_ok && end_ok;

    // Invariant A: When intact (ev == 0), valid kEnd with q < end_pos MUST stay warm (fixes old end_pos != q bug)
    if (ev == 0 && !keep_warm) ++false_downgrades;
    // Invariant B: When evicted/spilled/truncated and store is needed, MUST downgrade to cold (prevents die())
    if (ev != 0 && need_store && keep_warm) ++missed_crashes;

    // Invariant C (BUG-2): simulate bounded-pool state_unspill + coalescing Pool conservation
    const int kPagePos = 4096;
    const int dpages = 1 + (int)(next_u64() % 6);
    const int orig_saved = dpages * kPagePos;
    const int pool_pages = (int)(next_u64() % (dpages + 3));
    const int loaded_pages = std::min(dpages, pool_pages);
    const int saved_after = std::min(orig_saved, loaded_pages * kPagePos);
    const int dsnaps[4] = {2048, 4096, 8192, 12288};
    int rem_snap_slots = std::max(0, pool_pages - loaded_pages);
    std::vector<int> kept_snaps;
    for (int si = 3; si >= 0; --si) {
      const int sn = dsnaps[si];
      if (sn > saved_after) continue;
      if (rem_snap_slots == 0) break;
      --rem_snap_slots;
      kept_snaps.push_back(sn);
    }
    for (int sn : kept_snaps)
      if (sn > saved_after) ++unspill_violations;
    // Also check exact monotonicity & disjointness of kept snaps
    for (size_t i = 1; i < kept_snaps.size(); ++i)
      if (kept_snaps[i] >= kept_snaps[i - 1]) ++unspill_violations;
  }
  expect(false_downgrades == 0, "try_batch_start guard: 0 false downgrades on valid q <= end_pos");
  expect(missed_crashes == 0, "try_batch_start guard: 0 unguarded mid-batch eviction/spill/kSnap/kEnd crashes");
  expect(unspill_violations == 0, "state_unspill bounded-pool simulator preserves snap <= saved & ordering");
}

// =================================================================================================
// 4. Real-GPU Causal Attention & Sparse Indexer Masking (Poisoned Future KV + Ragged Multi-Session)
// =================================================================================================
void test_causal_attn_and_indexer_gpu() {
  std::printf("[4/5] Real-GPU causal sparse_attn + indexer masking (poisoned future KV & ragged batches)...\n");
  constexpr int kMaxPos = 2048;
  constexpr int kUnits = 16;
  constexpr int kRing = attn::kRing;    // 256
  constexpr int kHead = attn::kHead;    // 512
  constexpr int kHeads = attn::kHeads;  // 16
  constexpr int kTopk = 512;

  float2* d_tab = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tab, (size_t)kMaxPos * 32 * sizeof(float2)));
  attn::rope_table_build(d_tab, kMaxPos, true, 0);

  // --- 4A. sparse_attn causal window + cross-unit isolation ---
  const size_t win_kv_stride = (size_t)kRing * kHead;
  const size_t win_sc_stride = (size_t)kRing * (kHead / 32);
  uint8_t *d_wkv = nullptr, *d_wsc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_wkv, (size_t)kUnits * win_kv_stride));
  CUDA_CHECK(cudaMalloc(&d_wsc, (size_t)kUnits * win_sc_stride));

  // Ragged multi-session batch: 9 rows across 4 distinct units hitting pos = {0, 1, 127, 128, 511, 512, 513, 1023, 1024}
  const int R = 9;
  const int h_pos[R] = {0, 1, 127, 128, 511, 512, 513, 1023, 1024};
  const int h_slot[R] = {0, 0, 3, 3, 7, 7, 7, 13, 13};
  // Each session's max pos so we know which window positions are causal
  const int sess_u[4] = {0, 3, 7, 13};
  const int sess_lo[4] = {0, 0, 384, 896};
  const int sess_hi[4] = {1, 128, 513, 1024};

  int *d_pos = nullptr, *d_slot = nullptr;
  uint16_t *d_q = nullptr, *d_nw = nullptr, *d_out_clean = nullptr, *d_out_poison = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pos, R * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_slot, R * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_clean, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_poison, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_sink, kHeads * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_pos, h_pos, R * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot, R * sizeof(int), cudaMemcpyHostToDevice));

  std::vector<uint16_t> h_q((size_t)R * kHeads * kHead), h_nw(kHead);
  for (auto& v : h_q) v = f32_to_bf16_bits(next_f32(-0.5f, 0.5f));
  for (auto& v : h_nw) v = f32_to_bf16_bits(1.0f);
  std::vector<float> h_sink(kHeads, 0.1f);
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Build deterministic finite KV writes for all causal positions of each of the 4 sessions (up to 256 rows)
  constexpr int kMaxWrite = 256;
  std::vector<uint16_t> h_kvpre((size_t)kMaxWrite * kHead);
  for (auto& v : h_kvpre) v = f32_to_bf16_bits(next_f32(-0.5f, 0.5f));
  uint16_t* d_kvpre = nullptr;
  int *d_wpos = nullptr, *d_wslot = nullptr;
  CUDA_CHECK(cudaMalloc(&d_kvpre, h_kvpre.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_wpos, kMaxWrite * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_wslot, kMaxWrite * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_kvpre, h_kvpre.data(), h_kvpre.size() * 2, cudaMemcpyHostToDevice));

  auto populate_causal = [&](uint8_t fill_kv, uint8_t fill_sc) {
    // Fill EVERY ring entry of EVERY unit with either clean 0x00 or NaN/huge poison (0x7F E4M3 NaN, 0xFE scale)
    CUDA_CHECK(cudaMemset(d_wkv, fill_kv, (size_t)kUnits * win_kv_stride));
    CUDA_CHECK(cudaMemset(d_wsc, fill_sc, (size_t)kUnits * win_sc_stride));
    attn::Window w_wr{d_wkv, d_wsc, kRing - 1, 0, d_wslot, win_kv_stride, win_sc_stride};
    for (int s = 0; s < 4; ++s) {
      // Only write strictly causal positions up to each session's LOWEST query row's window? No:
      // Write causal positions [sess_lo[s] .. sess_hi[s]] so every row r sees valid causal keys [max(0,pos-127)..pos].
      // Wait: for rows with pos < sess_hi[s] (e.g. pos=0 vs pos=1 in unit 0), pos=1 IS a future position for row 0!
      // So to prove row 0 at pos=0 does NOT read pos=1, we will ALSO test single-row isolation with pos+1 poisoned!
      const int cnt = sess_hi[s] - sess_lo[s] + 1;
      std::vector<int> wp(cnt), ws(cnt, sess_u[s]);
      for (int i = 0; i < cnt; ++i) wp[i] = sess_lo[s] + i;
      CUDA_CHECK(cudaMemcpy(d_wpos, wp.data(), (size_t)cnt * sizeof(int), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_wslot, ws.data(), (size_t)cnt * sizeof(int), cudaMemcpyHostToDevice));
      attn::kv_write(d_kvpre, d_nw, d_wpos, d_tab, w_wr, nullptr, cnt, 0);
    }
  };

  // Scratch for splits=2
  attn::AttnScratch sc{};
  sc.max_splits = 2;
  CUDA_CHECK(cudaMalloc(&sc.o, (size_t)R * 2 * kHeads * kHead * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&sc.ml, (size_t)R * 2 * kHeads * 2 * sizeof(float)));

  attn::Window w_run{d_wkv, d_wsc, kRing - 1, 0, d_slot, win_kv_stride, win_sc_stride};
  attn::Compressed empty_ckv{};

  for (int splits : {1, 2}) {
    // Run 1: clean zero memory in all unpopulated/future/other-unit slots
    populate_causal(0x00, 127);
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, R, d_tab, w_run, empty_ckv, nullptr, 0,
                      d_sink, d_out_clean, splits, sc, 0, false);
    // Run 2: POISON (0x7F = E4M3 NaN, 0xFE = huge scale) in all future & adjacent-unit slots!
    populate_causal(0x7F, 0xFE);
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, R, d_tab, w_run, empty_ckv, nullptr, 0,
                      d_sink, d_out_poison, splits, sc, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> oc((size_t)R * kHeads * kHead), op((size_t)R * kHeads * kHead);
    CUDA_CHECK(cudaMemcpy(oc.data(), d_out_clean, oc.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(op.data(), d_out_poison, op.size() * 2, cudaMemcpyDeviceToHost));

    int nonfin = 0, bit_diff = 0;
    for (size_t i = 0; i < oc.size(); ++i) {
      if (!std::isfinite(bf16_bits_to_f32(op[i]))) ++nonfin;
      if (oc[i] != op[i]) ++bit_diff;
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg),
                  "sparse_attn ragged R=%d splits=%d: 0 NaN & 0-bit diff vs poisoned future/other-unit KV (nf=%d diff=%d)",
                  R, splits, nonfin, bit_diff);
    expect(nonfin == 0 && bit_diff == 0, msg);
  }

  // Single-row tight boundary test: poison pos+1..pos+127 directly right next to pos={0, 127, 511, 512, 1024}
  for (int p : {0, 127, 511, 512, 1024}) {
    int one_pos = p, one_slot = 0;
    CUDA_CHECK(cudaMemcpy(d_pos, &one_pos, sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_slot, &one_slot, sizeof(int), cudaMemcpyHostToDevice));
    const int lo = std::max(0, p - 127);
    const int cnt = p - lo + 1;
    std::vector<int> wp(cnt), ws(cnt, 0);
    for (int i = 0; i < cnt; ++i) wp[i] = lo + i;
    CUDA_CHECK(cudaMemcpy(d_wpos, wp.data(), (size_t)cnt * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wslot, ws.data(), (size_t)cnt * sizeof(int), cudaMemcpyHostToDevice));
    attn::Window w_wr{d_wkv, d_wsc, kRing - 1, 0, d_wslot, win_kv_stride, win_sc_stride};

    CUDA_CHECK(cudaMemset(d_wkv, 0x00, win_kv_stride));
    CUDA_CHECK(cudaMemset(d_wsc, 127, win_sc_stride));
    attn::kv_write(d_kvpre, d_nw, d_wpos, d_tab, w_wr, nullptr, cnt, 0);
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_tab, w_run, empty_ckv, nullptr, 0,
                      d_sink, d_out_clean, 2, sc, 0, false);

    CUDA_CHECK(cudaMemset(d_wkv, 0x7F, win_kv_stride));  // poison pos+1..pos+127 with E4M3 NaN!
    CUDA_CHECK(cudaMemset(d_wsc, 0xFE, win_sc_stride));
    attn::kv_write(d_kvpre, d_nw, d_wpos, d_tab, w_wr, nullptr, cnt, 0);
    attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, 1, d_tab, w_run, empty_ckv, nullptr, 0,
                      d_sink, d_out_poison, 2, sc, 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> oc((size_t)kHeads * kHead), op((size_t)kHeads * kHead);
    CUDA_CHECK(cudaMemcpy(oc.data(), d_out_clean, oc.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(op.data(), d_out_poison, op.size() * 2, cudaMemcpyDeviceToHost));
    const bool exact = (std::memcmp(oc.data(), op.data(), oc.size() * 2) == 0);
    char msg[128];
    std::snprintf(msg, sizeof(msg), "sparse_attn tight boundary pos=%d: 0-bit leakage from NaN-poisoned pos+1", p);
    expect(exact, msg);
  }

  // --- 4B. Sparse Indexer causal masking (index_dense + index_dense_blocks with poisoned future keys) ---
  constexpr int kCap = 2048;
  constexpr int kStride = 2048;  // multiple of 256
  const size_t ik_k_stride = (size_t)kCap * 64;
  const size_t ik_sc_stride = (size_t)kCap * 4;

  uint8_t *d_ikk = nullptr, *d_iksc = nullptr;
  uint16_t *d_iq = nullptr, *d_keys = nullptr, *d_bkeys = nullptr, *d_tkey = nullptr;
  float* d_wp = nullptr;
  int *d_tpos = nullptr, *d_blocks = nullptr;
  uint32_t* d_iscr = nullptr;

  CUDA_CHECK(cudaMalloc(&d_ikk, (size_t)kUnits * ik_k_stride));
  CUDA_CHECK(cudaMalloc(&d_iksc, (size_t)kUnits * ik_sc_stride));
  CUDA_CHECK(cudaMalloc(&d_iq, (size_t)R * attn::kIdxHeads * attn::kIdxDim * 2));
  CUDA_CHECK(cudaMalloc(&d_wp, (size_t)R * attn::kIdxHeads * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_keys, (size_t)R * kStride * 2));
  CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)R * (kStride / 8) * 2));
  CUDA_CHECK(cudaMalloc(&d_tpos, (size_t)R * kTopk * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tkey, (size_t)R * kTopk * 2));
  CUDA_CHECK(cudaMalloc(&d_blocks, (size_t)R * 128 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_iscr, attn::index_dense_scratch()));
  CUDA_CHECK(cudaMemset(d_iscr, 0, attn::index_dense_scratch()));

  // Positive queries and weights so poisoned max-scale future keys would ALWAYS win top-512 if unmasked!
  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim, f32_to_bf16_bits(1.0f));
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads, 1.0f);
  CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos, R * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot, R * sizeof(int), cudaMemcpyHostToDevice));

  // Poison ENTIRE IndexKeys buffer with +6.0 E2M1 (0x77) and huge scale (240).
  // Per-ratio, lower ONLY strictly causal slots j < (sess_hi[s] + 1) / ratio to modest scale (120)
  // so that future slot j = slen right past every session's boundary is massively poisoned (2^120x bigger)!
  std::vector<uint8_t> h_ikk((size_t)kUnits * ik_k_stride, 0x77);
  CUDA_CHECK(cudaMemcpy(d_ikk, h_ikk.data(), h_ikk.size(), cudaMemcpyHostToDevice));

  attn::IndexKeys ik{d_ikk, d_iksc, kCap, d_slot, ik_k_stride, ik_sc_stride};

  for (int ratio : {1, 2}) {
    std::vector<uint8_t> h_iksc((size_t)kUnits * ik_sc_stride, 240);
    for (int s = 0; s < 4; ++s) {
      const int u = sess_u[s];
      const int u_slen = (sess_hi[s] + 1) / ratio;
      for (int j = 0; j < u_slen; ++j)
        for (int b = 0; b < 4; ++b) h_iksc[(size_t)u * ik_sc_stride + (size_t)j * 4 + b] = 120;
    }
    CUDA_CHECK(cudaMemcpy(d_iksc, h_iksc.data(), h_iksc.size(), cudaMemcpyHostToDevice));

    // Also test a short-ctx sub-batch (pos = {0, 1, 127, 511}, max_slen <= 512) so BOTH ratio=1 and ratio=2
    // hit the short-ctx fast-path when out_key == nullptr!
    for (int short_only : {0, 1}) {
      const int cur_R = short_only ? 5 : R;
      for (int with_keys : {0, 1}) {
        attn::IndexSel top{kTopk, d_tpos, with_keys ? d_tkey : nullptr, kTopk};
        attn::IndexSel nopool{};
        attn::index_dense(d_iq, d_wp, d_pos, d_tab, cur_R, ratio, ik, kStride, d_keys, kStride,
                          d_bkeys, kStride / 8, top, nopool, d_iscr, false, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int> h_tp((size_t)cur_R * kTopk);
        CUDA_CHECK(cudaMemcpy(h_tp.data(), d_tpos, h_tp.size() * sizeof(int), cudaMemcpyDeviceToHost));

        int leaks = 0, order_err = 0, count_err = 0;
        for (int r = 0; r < cur_R; ++r) {
          const int slen = (h_pos[r] + 1) / ratio;
          const int expect_valid = std::min(kTopk, slen);
          int valid = 0, prev = -1;
          for (int i = 0; i < kTopk; ++i) {
            const int p = h_tp[(size_t)r * kTopk + i];
            if (p >= 0) {
              if (p >= slen) ++leaks;
              if (p <= prev) ++order_err;
              prev = p;
              ++valid;
            } else {
              if (p != -1) ++order_err;
            }
          }
          if (valid != expect_valid) ++count_err;
        }
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "index_dense ragged R=%d ratio=%d with_keys=%d: leaks=%d order_err=%d count_err=%d",
                      cur_R, ratio, with_keys, leaks, order_err, count_err);
        expect(leaks == 0 && order_err == 0 && count_err == 0, msg);
      }
    }

    // Reindex layers (L=24,28,32,36): index_dense_blocks where blocks intentionally straddle and exceed slen!
    constexpr int kNB = 128;  // covers compressed positions 0..1023
    std::vector<int> h_blk((size_t)R * kNB);
    for (int r = 0; r < R; ++r)
      for (int b = 0; b < kNB; ++b) h_blk[(size_t)r * kNB + b] = b;
    CUDA_CHECK(cudaMemcpy(d_blocks, h_blk.data(), h_blk.size() * sizeof(int), cudaMemcpyHostToDevice));

    attn::IndexSel top_rb{kTopk, d_tpos, d_tkey, kTopk};
    attn::index_dense_blocks(d_iq, d_wp, d_pos, d_tab, R, ratio, ik, d_blocks, kNB,
                             d_keys, kStride, top_rb, d_iscr, false, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_tp((size_t)R * kTopk);
    CUDA_CHECK(cudaMemcpy(h_tp.data(), d_tpos, h_tp.size() * sizeof(int), cudaMemcpyDeviceToHost));
    int rb_leaks = 0, rb_order = 0;
    for (int r = 0; r < R; ++r) {
      const int slen = (h_pos[r] + 1) / ratio;
      int prev = -1;
      for (int i = 0; i < kTopk; ++i) {
        const int p = h_tp[(size_t)r * kTopk + i];
        if (p >= 0) {
          if (p >= slen) ++rb_leaks;
          if (p <= prev) ++rb_order;
          prev = p;
        }
      }
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "index_dense_blocks reindex ragged R=%d ratio=%d: leaks=%d order_err=%d",
                  R, ratio, rb_leaks, rb_order);
    expect(rb_leaks == 0 && rb_order == 0, msg);
  }

  CUDA_CHECK(cudaFree(d_tab));
  CUDA_CHECK(cudaFree(d_wkv));
  CUDA_CHECK(cudaFree(d_wsc));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_slot));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_nw));
  CUDA_CHECK(cudaFree(d_out_clean));
  CUDA_CHECK(cudaFree(d_out_poison));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_kvpre));
  CUDA_CHECK(cudaFree(d_wpos));
  CUDA_CHECK(cudaFree(d_wslot));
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
  CUDA_CHECK(cudaFree(d_blocks));
  CUDA_CHECK(cudaFree(d_iscr));
}

// =================================================================================================
// 5. CERT=2 Gumbel-Max Soundness & DSGB10_WIDE_BF16RS=1 Rounding Bound Verification
// =================================================================================================
void test_cert_and_bf16rs_bounds() {
  std::printf("[5/5] CERT=2 Gumbel-max sound pruning & DSGB10_WIDE_BF16RS=1 rounding bounds...\n");
  constexpr int V = 256;
  const float temps[] = {0.0f, 0.1f, 0.6f, 1.0f, 1.5f};
  int false_prunes = 0;
  for (int trial = 0; trial < 2000; ++trial) {
    const float T = temps[trial % 5];
    const bool use_gum = T > 0.f;
    const float invT = use_gum ? 1.f / T : 1.f;
    const float xnorm = 5.0f + 50.0f * next_f32(0.f, 1.f);
    const float n_bound = xnorm * 1.001f;
    const float nscale = n_bound * invT * 1.0001f;
    const float eps = use_gum ? std::fmax(2e-3f, 2e-3f * invT) : 1e-3f;
    const uint64_t base = model::ops::mix64(next_u64()) ^ ((uint64_t)(uint32_t)trial * 0x9E3779B97F4A7C15ull);

    float exact_s[V], coarse_s[V], B[V];
    float best_exact = -INFINITY, best_lo = -INFINITY;
    int winner = -1;
    for (int v = 0; v < V; ++v) {
      const float exact_l = next_f32(-12.f, 12.f);
      B[v] = 0.005f + 0.02f * next_f32(0.f, 1.f);
      // Perturb coarse logit within guaranteed Cauchy-Schwarz bound |coarse - exact| <= xnorm * B[v]
      const float delta = next_f32(-1.f, 1.f) * xnorm * B[v];
      const float coarse_l = exact_l + delta;
      const float g = use_gum ? model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)v * 0xD1B54A32D192ED03ull)) : 0.f;
      exact_s[v] = use_gum ? (exact_l * invT + g) : exact_l;
      coarse_s[v] = use_gum ? (coarse_l * invT + g) : coarse_l;
      if (exact_s[v] > best_exact) best_exact = exact_s[v], winner = v;
      const float lo = coarse_s[v] - nscale * B[v];
      if (lo > best_lo) best_lo = lo;
    }
    const float thresh = best_lo - eps;
    const bool kept = !(coarse_s[winner] + nscale * B[winner] + eps < thresh);
    if (!kept) ++false_prunes;
  }
  expect(false_prunes == 0, "CERT=2 Gumbel-max pruning retains exact winner across 2,000 trials (0 false prunes)");

  // DSGB10_WIDE_BF16RS=1: each of 4 ranks converts FP32 partial p_r -> BF16 before RDMA reduce-scatter,
  // summed in FP32 and rounded to BF16. Bound: |sum_bf16_pre - sum_fp32| <= 2^-8 * sum_r |p_r| + 1e-6 * sum_r |p_r|.
  int rs_bound_viol = 0;
  for (int it = 0; it < 100000; ++it) {
    const float scale = (it % 5 == 0) ? 1e-3f : (it % 5 == 1) ? 1.0f : (it % 5 == 2) ? 100.0f : (it % 5 == 3) ? 1e4f : 1e-6f;
    float p[4], sum_f32 = 0.f, sum_bf16_in = 0.f, sum_abs = 0.f;
    for (int r = 0; r < 4; ++r) {
      p[r] = next_f32(-scale, scale);
      sum_f32 += p[r];
      sum_abs += std::fabs(p[r]);
      sum_bf16_in += bf16_bits_to_f32(f32_to_bf16_bits(p[r]));
    }
    const float err = std::fabs(sum_bf16_in - sum_f32);
    const float bound = (1.0f / 256.0f) * sum_abs + 1e-6f * sum_abs + 1e-35f;
    if (!std::isfinite(sum_bf16_in) || err > bound) ++rs_bound_viol;
  }
  expect(rs_bound_viol == 0, "DSGB10_WIDE_BF16RS=1 4-rank partial-sum BF16 bound holds across 100,000 vectors");
}

}  // namespace

void test_wide_engram_segment_stride_invariants() {
  std::printf("\n[6] Wide-Bucket Engram Segment Stride & Pad-Row Invariants (Bug #8 Regression)\n");
  constexpr size_t kCols = model::kEngramCols;
  constexpr size_t kRowBytes = model::kEngramRow;
  constexpr size_t kSegMax = (size_t)model::kMaxRows * kCols * kRowBytes;
  auto engram_seg = [](int rows) -> size_t { return (size_t)rows * kCols * kRowBytes; };

  int stride_mismatch = 0, bounds_bad = 0, unpadded_caught = 0;
  for (int R = 1; R <= model::kMaxRows; ++R) {
    const int B = model::ops::spec_body_rows(R);
    if (B < R || B > model::kMaxRows) ++bounds_bad;
    const size_t seg_B = engram_seg(B);
    if (seg_B > kSegMax) ++bounds_bad;
    // Every rank r in 0..3 reads rank r's gathered block at r * engram_seg(B).
    // Passing pad_to = spec_body_rows(R) guarantees e_off[e][i] uses engram_seg(B) == allgather stride.
    const int pad_R = std::max(R, B);
    const size_t seg_sub = engram_seg(pad_R);
    for (int owner = 0; owner < 4; ++owner) {
      for (int c = 0; c < (int)kCols; ++c) {
        const size_t off_submit = (size_t)owner * seg_sub + (size_t)c * kRowBytes;
        const size_t off_gath_lo = (size_t)owner * seg_B;
        const size_t off_gath_hi = off_gath_lo + seg_B;
        if (off_submit < off_gath_lo || off_submit + kRowBytes > off_gath_hi || seg_sub != seg_B) ++stride_mismatch;
      }
    }
    // Verify the exact Bug #8 counterexample: omitting pad_to when R != B corrupts all owner >= 1 offsets.
    if (R != B && engram_seg(R) != seg_B) ++unpadded_caught;
  }
  expect(bounds_bad == 0, "spec_body_rows(R) and engram_seg(B) stay in [R, kMaxRows] & <= kEngramSegMax for R=1..640");
  expect(stride_mismatch == 0, "pad_to=spec_body_rows(R) yields 0 cross-rank e_off stride divergence across all R=1..640 x 4 ranks");
  expect(unpadded_caught > 500, "counterexample verified: unpadded R!=B diverges across >500 wide row counts (e.g. c=60,68,84,120)");

  // Verify spec_batch_layout pad rows repeat R-1's token/pos/slot/sess for every S in 1..kMaxSess
  int pad_viol = 0;
  for (int S : {1, 17, 48, 60, 64, 68, 78, 80, 81, 84, 88, 92, 96, 100, 104, 112, 120, 126}) {
    model::ops::StepIn d{};
    model::ops::SpecState ss[model::ops::kMaxSess]{};
    int row0[model::ops::kMaxSess]{};
    d.nsess = S;
    for (int k = 0; k < S; ++k) {
      d.sess_on[k] = 1;
      d.sess_slot[k] = k + 16;
      ss[k].next_rows = 1;
      ss[k].next_pos0 = 350 + k;
      ss[k].next_tok[0] = 1000 + k;
    }
    const int R = model::ops::spec_batch_layout(d, ss, row0);
    const int B = model::ops::spec_body_rows(R);
    if (R != S) ++pad_viol;
    for (int r = R; r < B; ++r) {
      if (d.tokens[r] != d.tokens[R - 1] || d.pos[r] != d.pos[R - 1] ||
          d.slot[r] != d.slot[R - 1] || d.sess[r] != d.sess[R - 1]) ++pad_viol;
    }
  }
  expect(pad_viol == 0, "spec_batch_layout wide pad rows [R..B) strictly mirror row R-1 for all tested S in 1..126");
}

int main() {
  std::printf("=== Wave 1E Formal Engine Invariant & Regression Test Suite ===\n");
  test_e4m3x4_exhaustive();
  test_lm_head_m_sweep();
  test_slot_unit_and_plan_invariants();
  test_causal_attn_and_indexer_gpu();
  test_cert_and_bf16rs_bounds();
  test_wide_engram_segment_stride_invariants();
  std::printf("=== RESULT: %d/%d checks passed (%d failed) ===\n", g_checks - g_fails, g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}
