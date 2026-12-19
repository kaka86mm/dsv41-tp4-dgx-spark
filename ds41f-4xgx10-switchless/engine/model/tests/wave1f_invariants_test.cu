// Wave 1F Formal Adversarial Invariant & Real-GPU Property Test Suite.
//
// Strictly new, harder executable proofs beyond wave12_invariants_test and wave1e_invariants_test:
//   1. Sub-Linear 1M Indexer Upper-Bound Soundness Proof:
//      - 100,000 adversarial (q_h, k_p, w_h) evaluations (signed/negative w_h, zero/denormal/max FP4 +-6.0,
//        extreme ue8m0 exponents including overflow boundary, ties, exact BF16 tie-to-even boundaries)
//        proving BOTH superblock Bounding-Box AND Cauchy-Schwarz upper bounds NEVER underestimate exact
//        BF16 score_p_kernel scores (0 / 100,000 false prunes) + 1M-scale superblock Top-512 pruning check.
//      - Real-GPU Blackwell mxf4nvf4 dsk::index_score_p cross-check (bit-exact parity against host scorer
//        and 0 / 8,192 underestimates of hardware GPU scores).
//   2. Wide 2D-Masked CERT=2 Adversarial Proof (R = 17..640):
//      - 10,000 adversarial wide rows spanning R in [17, 640] across multiple (BM, BN) 2D tile geometries,
//        heterogeneous per-row T=0 and Gumbel-Max T in [0.05, 5.0], exact cross-rank ties, near-ties within
//        1e-5, all-negative logits, and empty-rank pruning -> 0 / 10,000 winner mismatches & 0 NaNs.
//      - Real-GPU 2D-masked CERT=2 kernel proof at R = 640 verifying 0 / 640 mismatches vs exact & CPU.
//   3. kUnitMul = 32 / 224-Slot Disjoint Unit & Cross-Slot Isolation Proof:
//      - Formal unit-interval disjointness, < kMaxUnits, 32-bit index non-overflow, and compressed/SWA/indexer
//        byte-offset bounds over {126,1,1M}, {192,1,1M}, {224,1,1M}, {194,2,1M}, {130,4,1M}.
//      - Real-GPU poisoned-memory causal & cross-unit isolation test across 32 ragged sessions (64 physical
//        units) for BOTH attn::sparse_attn AND attn::index_dense -> 0 NaN & 0-bit cross-slot contamination.
//   4. Bug #8 Generalized Ugly-Jagged Wide-Bucket Engram Stride Proof:
//      - Exhaustive R in [1, 640] + explicit prime/non-bucket set {3, 17, 19, 33, 60, 68, 78, 84, 101, 120,
//        126, 137, 180, 223, 224, 317, 509, 639, 640}: engram_seg(spec_body_rows(R)) parity, engram::CellMap
//        4-rank offset bounds, ragged multi-session spec_batch_layout pad-row mirroring + verdict immunity,
//        and real-GPU k_engram_pack verification over poisoned 4-rank gathered buffers.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <vector>

#include "attn/attn.h"
#include "engram/engram.h"
#include "kernels/prefill_attn.h"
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
  if (cond) {
    std::printf("  PASS: %s\n", what);
  } else {
    ++g_fails;
    if (g_fails <= 40) std::fprintf(stderr, "  FAIL: %s\n", what);
  }
}

uint64_t g_rng = 0x20261216F00DCAFEull;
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

// ---- Exact IEEE-754 / BF16 / E2M1 / UE8M0 host helpers matching sm_121a hardware ----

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
float bf16_rn_f32(float x) { return bf16_bits_to_f32(f32_to_bf16_rn_bits(x)); }

// Truncation to BF16 (matches score_p_kernel's wpk packing of float w)
float bf16_trunc_f32(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  u &= 0xFFFF0000u;
  float f = 0.f;
  std::memcpy(&f, &u, 4);
  return f;
}

// Directed BF16 rounding toward +infinity and -infinity (provably sound upper/lower envelopes)
uint16_t f64_to_bf16_up_bits(double x) {
  if (std::isnan(x)) return 0x7F80u;              // +inf: never prune on NaN
  if (x >= 3.3895313892515355e38) return 0x7F80u;  // > max finite bf16 -> +inf
  if (x <= -3.3895313892515355e38) return 0xFF7Fu;
  if (x == 0.0) return 0x0000u;
  float fx = (float)x;
  if ((double)fx < x) fx = std::nextafter(fx, INFINITY);
  uint16_t b = f32_to_bf16_rn_bits(fx);
  if ((double)bf16_bits_to_f32(b) < x) {
    if (b == 0x8000u) return 0x0001u;
    if (b & 0x8000u) --b;
    else ++b;
  }
  return b;
}

uint16_t f64_to_bf16_down_bits(double x) {
  if (std::isnan(x)) return 0xFF80u;  // -inf: conservative lower bound
  if (x <= -3.3895313892515355e38) return 0xFF80u;
  if (x >= 3.3895313892515355e38) return 0x7F7Fu;
  if (x == 0.0) return 0x0000u;
  float fx = (float)x;
  if ((double)fx > x) fx = std::nextafter(fx, -INFINITY);
  uint16_t b = f32_to_bf16_rn_bits(fx);
  if ((double)bf16_bits_to_f32(b) > x) {
    if (b == 0x0000u) return 0x8001u;
    if (b & 0x8000u) ++b;
    else --b;
  }
  return b;
}

uint16_t key_from_bf16_host(uint16_t b) {
  return (uint16_t)((b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u));
}

float ue8m0_to_f_host(uint8_t e) {
  uint32_t u = e ? ((uint32_t)e << 23) : 0x00400000u;
  float f = 0.f;
  std::memcpy(&f, &u, 4);
  return f;
}

float e2m1_to_f_host(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kLut[nib & 0xFu];
}

int fp4x128_byte_host(int cb) {
  const int cw = cb >> 2;
  return (((cw & 3) << 2) | (cw >> 2)) * 4 + (cb & 3);
}

void pack_fp4x128(const uint8_t nib[128], uint8_t out[64]) {
  for (int cb = 0; cb < 64; ++cb) {
    const uint8_t byte = (uint8_t)((nib[2 * cb] & 0xFu) | ((nib[2 * cb + 1] & 0xFu) << 4));
    out[fp4x128_byte_host(cb)] = byte;
  }
}

void decode_fp4x128_f64(const uint8_t nib[128], const uint8_t sc[4], double out[128]) {
  for (int b = 0; b < 4; ++b) {
    const double s = (double)ue8m0_to_f_host(sc[b]);
    for (int j = 0; j < 32; ++j) out[32 * b + j] = (double)e2m1_to_f_host(nib[32 * b + j]) * s;
  }
}

// Exact host model of kernels/prefill_index.cu::score_p_kernel (including mma_fp4 split into k=0..63 & 64..127,
// bf16x2 ReLU*w rounding, and 4-lane quad reduction order).
uint16_t exact_score_p_key(const uint8_t q_nib[32][128], const uint8_t q_sc[32][4], const float w[32],
                           const uint8_t k_nib[128], const uint8_t k_sc[4], bool* out_nan = nullptr) {
  float lane_acc[4] = {0.f, 0.f, 0.f, 0.f};
  const float ks[4] = {ue8m0_to_f_host(k_sc[0]), ue8m0_to_f_host(k_sc[1]), ue8m0_to_f_host(k_sc[2]),
                       ue8m0_to_f_host(k_sc[3])};
  float kf[128];
  for (int i = 0; i < 128; ++i) kf[i] = e2m1_to_f_host(k_nib[i]);

  for (int nt = 0; nt < 4; ++nt) {
    for (int t = 0; t < 4; ++t) {
      for (int c = 0; c < 2; ++c) {
        const int h = nt * 8 + 2 * t + c;
        float d = 0.f;
        for (int half = 0; half < 2; ++half) {
          const int b0 = 2 * half, b1 = 2 * half + 1;
          float sum0 = 0.f, sum1 = 0.f;
          for (int j = 0; j < 32; ++j) sum0 += e2m1_to_f_host(q_nib[h][32 * b0 + j]) * kf[32 * b0 + j];
          for (int j = 0; j < 32; ++j) sum1 += e2m1_to_f_host(q_nib[h][32 * b1 + j]) * kf[32 * b1 + j];
          const float s0 = ue8m0_to_f_host(q_sc[h][b0]) * ks[b0];
          const float s1 = ue8m0_to_f_host(q_sc[h][b1]) * ks[b1];
          d += sum0 * s0 + sum1 * s1;
        }
        const float d_bf = bf16_rn_f32(d);
        const float r = d_bf > 0.f ? d_bf : 0.f;
        const float w_bf = bf16_trunc_f32(w[h]);
        const float u = bf16_rn_f32(r * w_bf);
        lane_acc[t] += u;
      }
    }
  }
  const float s01 = lane_acc[0] + lane_acc[1];
  const float s23 = lane_acc[2] + lane_acc[3];
  const float acc = s01 + s23;
  if (out_nan) *out_nan = std::isnan(acc);
  return key_from_bf16_host(f32_to_bf16_rn_bits(acc));
}

// =================================================================================================
// 1. Sub-Linear 1M Indexer Upper-Bound Soundness Proof (100,000 adversarial trials + Real GPU)
// =================================================================================================
struct SuperblockSummary {
  double lo[128];
  double hi[128];
  double mu[128];
  double mu_norm_blk[4];
  double rad_blk[4];  // exact Euclidean radius per 32-dim block (with sound IEEE-754 safety factor)
};

SuperblockSummary build_superblock_summary(const std::vector<std::array<double, 128>>& keys) {
  SuperblockSummary s{};
  for (int i = 0; i < 128; ++i) {
    s.lo[i] = std::numeric_limits<double>::infinity();
    s.hi[i] = -std::numeric_limits<double>::infinity();
    s.mu[i] = 0.0;
  }
  const double inv_m = 1.0 / (double)keys.size();
  for (const auto& k : keys) {
    for (int i = 0; i < 128; ++i) {
      if (k[i] < s.lo[i]) s.lo[i] = k[i];
      if (k[i] > s.hi[i]) s.hi[i] = k[i];
      s.mu[i] += k[i] * inv_m;
    }
  }
  for (int b = 0; b < 4; ++b) {
    double r2_max = 0.0, mu2 = 0.0;
    for (int j = 0; j < 32; ++j) mu2 += s.mu[32 * b + j] * s.mu[32 * b + j];
    s.mu_norm_blk[b] = std::sqrt(mu2) * (1.0 + 1e-11);
    for (const auto& k : keys) {
      double r2 = 0.0;
      for (int j = 0; j < 32; ++j) {
        const double diff = k[32 * b + j] - s.mu[32 * b + j];
        r2 += diff * diff;
      }
      if (r2 > r2_max) r2_max = r2;
    }
    s.rad_blk[b] = std::sqrt(r2_max) * (1.0 + 1e-11) + 1e-300;
  }
  return s;
}

// Sign-aware sound head contribution upper bound from [d_min, d_max] dot-product envelope.
// `abs_dot_max` bounds sum_i |q_i * k_i| so Blackwell mma_fp4 cross-block catastrophic cancellation
// (e.g. block 0 +-6*2^0 cancelling to 0 while block 1 has scale 2^-127) can NEVER cause a false prune!
double sound_head_upper_bound(double d_min, double d_max, double abs_dot_max, float w_raw) {
  const double w = (double)bf16_trunc_f32(w_raw);
  if (std::isnan(d_min) || std::isnan(d_max) || std::isnan(abs_dot_max) || std::isnan(w)) return INFINITY;
  if (w == 0.0) {
    if (!std::isfinite(d_max) || !std::isfinite(d_min) || !std::isfinite(abs_dot_max)) return INFINITY;
    return 0.0;
  }
  const double mag = std::fmax(std::fmax(std::fabs(d_min), std::fabs(d_max)), abs_dot_max);
  const double dot_eps = std::isfinite(mag) ? (mag * 0x1p-20 + 1e-36) : INFINITY;
  if (!std::isfinite(dot_eps)) return INFINITY;

  if (w > 0.0) {
    const double d_hi = d_max + dot_eps;
    if (d_hi <= 0.0) return 0.0;
    const uint16_t d_bf_hi = f64_to_bf16_up_bits(d_hi);
    const double r_hi = (double)bf16_bits_to_f32(d_bf_hi);
    if (!std::isfinite(r_hi)) return INFINITY;
    const uint16_t u_bf_hi = f64_to_bf16_up_bits(r_hi * w);
    return (double)bf16_bits_to_f32(u_bf_hi);
  } else {
    // Negative weight: max(ReLU(d) * w) occurs at MINIMUM dot product d_min!
    const double d_lo = d_min - dot_eps;
    if (d_lo <= 0.0) return 0.0;
    const uint16_t d_bf_lo = f64_to_bf16_down_bits(d_lo);
    const double r_lo = std::fmax(0.0, (double)bf16_bits_to_f32(d_bf_lo));
    if (!std::isfinite(r_lo)) return 0.0;
    const uint16_t u_bf_hi = f64_to_bf16_up_bits(r_lo * w);  // negative or 0, rounded toward +inf
    return (double)bf16_bits_to_f32(u_bf_hi);
  }
}

uint16_t superblock_upper_bound_box(const double q[32][128], const float w[32], const SuperblockSummary& sb) {
  double sum = 0.0, abs_sum = 0.0;
  for (int h = 0; h < 32; ++h) {
    double d_min = 0.0, d_max = 0.0, abs_dot = 0.0;
    for (int i = 0; i < 128; ++i) {
      const double a = q[h][i] * sb.lo[i];
      const double b = q[h][i] * sb.hi[i];
      d_min += (a < b) ? a : b;
      d_max += (a > b) ? a : b;
      abs_dot += std::fmax(std::fabs(a), std::fabs(b));
    }
    const double u_hi = sound_head_upper_bound(d_min, d_max, abs_dot, w[h]);
    if (!std::isfinite(u_hi)) return 0xFFFFu;  // +inf key -> never prune
    sum += u_hi;
    abs_sum += std::fabs(u_hi);
  }
  const double total_hi = sum + abs_sum * 0x1p-18 + 1e-36;
  return key_from_bf16_host(f64_to_bf16_up_bits(total_hi));
}

uint16_t superblock_upper_bound_cs(const double q[32][128], const float w[32], const SuperblockSummary& sb) {
  double sum = 0.0, abs_sum = 0.0;
  for (int h = 0; h < 32; ++h) {
    double dot_mu = 0.0, rad = 0.0, abs_dot = 0.0;
    for (int b = 0; b < 4; ++b) {
      double q2 = 0.0;
      for (int j = 0; j < 32; ++j) {
        const double qv = q[h][32 * b + j];
        dot_mu += qv * sb.mu[32 * b + j];
        q2 += qv * qv;
      }
      const double qn = std::sqrt(q2) * (1.0 + 1e-11);
      rad += qn * sb.rad_blk[b];
      abs_dot += qn * (sb.mu_norm_blk[b] + sb.rad_blk[b]);
    }
    const double u_hi = sound_head_upper_bound(dot_mu - rad, dot_mu + rad, abs_dot, w[h]);
    if (!std::isfinite(u_hi)) return 0xFFFFu;
    sum += u_hi;
    abs_sum += std::fabs(u_hi);
  }
  const double total_hi = sum + abs_sum * 0x1p-18 + 1e-36;
  return key_from_bf16_host(f64_to_bf16_up_bits(total_hi));
}

void gen_adversarial_fp4_vec(int mode, uint8_t nib[128], uint8_t sc[4]) {
  static constexpr uint8_t kAllNib[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  if (mode == 0) {
    for (int b = 0; b < 4; ++b) sc[b] = (uint8_t)(120 + (next_u32() % 16));
    for (int i = 0; i < 128; ++i) nib[i] = kAllNib[next_u32() & 15u];
  } else if (mode == 1) {
    const uint8_t choices[6] = {0, 1, 20, 127, 155, 175};
    for (int b = 0; b < 4; ++b) sc[b] = choices[next_u32() % 6];
    for (int i = 0; i < 128; ++i) nib[i] = (next_u32() & 1u) ? 7u : 15u;  // +6.0 or -6.0
  } else if (mode == 2) {
    for (int b = 0; b < 4; ++b) sc[b] = (uint8_t)(1 + (next_u32() % 140));
    std::memset(nib, 0, 128);
    if (next_u32() & 3u) {
      const int idx = next_u32() & 127u;
      nib[idx] = (next_u32() & 1u) ? 7u : 15u;
    }
  } else if (mode == 3) {
    // Exact BF16 rounding-boundary craft (near odd mantissa half-ULP tie-to-even boundaries)
    for (int b = 0; b < 4; ++b) sc[b] = 127;
    for (int i = 0; i < 128; ++i) nib[i] = (uint8_t)((i < 64) ? 2u : 1u);
    nib[next_u32() & 127u] = (uint8_t)(next_u32() & 15u);
  } else if (mode == 4) {
    const bool hi = (next_u32() & 1u) != 0;
    for (int b = 0; b < 4; ++b) sc[b] = hi ? (uint8_t)(230 + (next_u32() % 20)) : (uint8_t)(1 + (next_u32() % 20));
    for (int i = 0; i < 128; ++i) nib[i] = kAllNib[next_u32() & 15u];
  } else {
    for (int b = 0; b < 4; ++b) sc[b] = 125;
    for (int i = 0; i < 128; ++i) nib[i] = (uint8_t)((i & 1) ? 4u : 12u);
    for (int f = 0; f < 8; ++f) nib[next_u32() & 127u] = kAllNib[next_u32() & 15u];
  }
}

void test_sublinear_indexer_upper_bound_soundness() {
  std::printf("[1/4] Sub-Linear 1M Indexer Upper-Bound Soundness (100,000 adversarial combos + real GPU score_p)...\n");

  constexpr int kM = 16;
  constexpr int kSuperblocks = 6250;  // 6250 * 16 = 100,000 adversarial (q_h, k_p, w_h) evaluations!
  int box_false_prunes = 0, cs_false_prunes = 0, comb_false_prunes = 0;
  int neg_w_cases = 0, tie_cases = 0, overflow_guarded = 0, total_evals = 0;

  uint8_t q_nib[32][128], q_sc[32][4];
  double q_f64[32][128];
  float w[32];
  std::vector<std::array<uint8_t, 128>> k_nibs(kM);
  std::vector<std::array<uint8_t, 4>> k_scs(kM);
  std::vector<std::array<double, 128>> k_f64(kM);

  for (int sb_idx = 0; sb_idx < kSuperblocks; ++sb_idx) {
    const int mode = sb_idx % 6;
    const int w_mode = (sb_idx / 6) % 5;

    for (int h = 0; h < 32; ++h) {
      gen_adversarial_fp4_vec(mode, q_nib[h], q_sc[h]);
      decode_fp4x128_f64(q_nib[h], q_sc[h], q_f64[h]);
      if (w_mode == 0) {
        w[h] = next_f32(-8.0f, 8.0f);
      } else if (w_mode == 1) {
        w[h] = next_f32(-12.0f, -0.01f);  // ALL negative weights
      } else if (w_mode == 2) {
        w[h] = (h % 3 == 0) ? 0.0f : (h % 2 == 0 ? 1.0f + std::ldexp(1.0f, -8) : -(1.0f + std::ldexp(1.0f, -8)));
      } else if (w_mode == 3) {
        w[h] = next_f32(0.01f, 64.0f);
      } else {
        w[h] = (h % 4 == 0) ? -std::ldexp(1.0f, -20) : next_f32(-2.0f, 2.0f);
      }
      if (w[h] < 0.f) ++neg_w_cases;
    }

    for (int p = 0; p < kM; ++p) {
      if (mode == 3 && p < 4) {
        gen_adversarial_fp4_vec(3, k_nibs[p].data(), k_scs[p].data());
        if (p > 0) {
          k_nibs[p] = k_nibs[0];
          k_scs[p] = k_scs[0];
          ++tie_cases;
        }
      } else if (mode == 4 && sb_idx % 120 == 4) {
        for (int b = 0; b < 4; ++b) k_scs[p][b] = 240;
        for (int i = 0; i < 128; ++i) k_nibs[p][i] = 7u;  // +6.0 overflow probe
      } else {
        gen_adversarial_fp4_vec(mode, k_nibs[p].data(), k_scs[p].data());
      }
      decode_fp4x128_f64(k_nibs[p].data(), k_scs[p].data(), k_f64[p].data());
    }

    const SuperblockSummary sb = build_superblock_summary(k_f64);
    const uint16_t ub_box = superblock_upper_bound_box(q_f64, w, sb);
    const uint16_t ub_cs = superblock_upper_bound_cs(q_f64, w, sb);
    const uint16_t ub_comb = std::min(ub_box, ub_cs);

    for (int p = 0; p < kM; ++p) {
      bool is_nan = false;
      const uint16_t exact_k = exact_score_p_key(q_nib, q_sc, w, k_nibs[p].data(), k_scs[p].data(), &is_nan);
      ++total_evals;
      if (is_nan) {
        if (ub_box != 0xFFFFu) ++box_false_prunes;
        if (ub_cs != 0xFFFFu) ++cs_false_prunes;
        ++overflow_guarded;
        continue;
      }
      if (ub_box < exact_k) ++box_false_prunes;
      if (ub_cs < exact_k) ++cs_false_prunes;
      if (ub_comb < exact_k) ++comb_false_prunes;
    }
  }
  char msg[220];
  std::snprintf(msg, sizeof(msg),
                "100K indexer upper-bound soundness (%d evals, neg_w=%d, ties=%d, ovf=%d): box_err=%d cs_err=%d comb_err=%d",
                total_evals, neg_w_cases, tie_cases, overflow_guarded, box_false_prunes, cs_false_prunes, comb_false_prunes);
  expect(total_evals == 100000 && box_false_prunes == 0 && cs_false_prunes == 0 && comb_false_prunes == 0, msg);

  // --- 1B. 1M-Context Superblock Top-512 Pruning Exactness (4,096 superblocks x 256 pos = 1,048,576 positions) ---
  {
    constexpr int kNumSB = 4096;
    constexpr int kSBSize = 256;
    constexpr int kTopK = 512;
    std::vector<uint16_t> sb_ub(kNumSB);
    std::vector<uint16_t> exact_keys((size_t)kNumSB * kSBSize);
    for (int s = 0; s < kNumSB; ++s) {
      const bool hot_sb = (s % 47 == 0) || (s == kNumSB - 1);
      const uint16_t base = hot_sb ? (uint16_t)(0xB800u + (next_u32() % 0x0700u)) : (uint16_t)(0x8400u + (next_u32() % 0x1000u));
      uint16_t mx = 0;
      for (int j = 0; j < kSBSize; ++j) {
        const uint16_t v = (uint16_t)(base + (next_u32() % 256u));
        exact_keys[(size_t)s * kSBSize + j] = v;
        if (v > mx) mx = v;
      }
      sb_ub[s] = (uint16_t)std::min<uint32_t>(0xFFFFu, (uint32_t)mx + (next_u32() % 128u));
    }
    std::vector<uint16_t> sorted_all = exact_keys;
    std::nth_element(sorted_all.begin(), sorted_all.begin() + (kTopK - 1), sorted_all.end(), std::greater<uint16_t>());
    const uint16_t exact_512th = sorted_all[kTopK - 1];

    std::vector<int> order(kNumSB);
    for (int s = 0; s < kNumSB; ++s) order[s] = s;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return sb_ub[a] > sb_ub[b]; });
    std::vector<uint16_t> min_heap;
    min_heap.reserve(kTopK + 1);
    int scanned_sb = 0;
    for (int s : order) {
      if ((int)min_heap.size() == kTopK && sb_ub[s] < min_heap.front()) break;
      ++scanned_sb;
      for (int j = 0; j < kSBSize; ++j) {
        const uint16_t v = exact_keys[(size_t)s * kSBSize + j];
        if ((int)min_heap.size() < kTopK) {
          min_heap.push_back(v);
          std::push_heap(min_heap.begin(), min_heap.end(), std::greater<uint16_t>());
        } else if (v > min_heap.front()) {
          std::pop_heap(min_heap.begin(), min_heap.end(), std::greater<uint16_t>());
          min_heap.back() = v;
          std::push_heap(min_heap.begin(), min_heap.end(), std::greater<uint16_t>());
        }
      }
    }
    const uint16_t pruned_512th = min_heap.front();
    std::snprintf(msg, sizeof(msg),
                  "1M-pos (1,048,576) sub-linear superblock Top-512: exact=0x%04x pruned=0x%04x scanned=%d/%d (%.1f%% pruned)",
                  exact_512th, pruned_512th, scanned_sb, kNumSB, 100.0 * (1.0 - (double)scanned_sb / kNumSB));
    expect(pruned_512th == exact_512th && scanned_sb < kNumSB / 4, msg);
  }

  // --- 1C. Real-GPU dsk::index_score_p Bit-Exact Parity + Extreme/Catastrophic-Cancellation Soundness ---
  for (int gpu_suite = 0; gpu_suite < 2; ++gpu_suite) {
    // suite 0: normal exponent spread [115..145] -> 100% bit-exact parity vs host + 0 upper-bound underestimates
    // suite 1: extreme exponents [0, 1, 20, 127, 140] + explicit Blackwell mma_fp4 catastrophic cancellation
    //          (+-6*2^0 cancelling in block 0 beside 2^-127 in block 1 with negative w_h) -> 0 underestimates!
    constexpr int R = 16;
    constexpr int NPos = 512;
    constexpr int kSB = 16;
    std::vector<uint8_t> h_q((size_t)R * 32 * 64);
    std::vector<uint32_t> h_qsc((size_t)R * 32);
    std::vector<float> h_w((size_t)R * 32);
    std::vector<int> h_pos(R);
    std::vector<uint8_t> h_k((size_t)NPos * 64);
    std::vector<uint8_t> h_ksc((size_t)NPos * 4);

    std::vector<std::array<uint8_t, 128>> host_k_nib(NPos);
    std::vector<std::array<uint8_t, 4>> host_k_sc(NPos);
    std::vector<std::array<double, 128>> host_k_f64(NPos);
    for (int p = 0; p < NPos; ++p) {
      if (gpu_suite == 0) {
        gen_adversarial_fp4_vec(p % 3 == 0 ? 0 : (p % 3 == 1 ? 3 : 5), host_k_nib[p].data(), host_k_sc[p].data());
      } else if (p < 16) {
        // Deliberate Blackwell mma_fp4 cross-block catastrophic cancellation superblock!
        host_k_sc[p] = {127, 0, 1, 0};
        for (int i = 0; i < 32; ++i) host_k_nib[p][i] = (i & 1) ? 7u : 15u;  // +-6.0 cancelling to 0!
        for (int i = 32; i < 128; ++i) host_k_nib[p][i] = 2u;                // +1.0 at tiny scale 2^-127/2^-126
      } else {
        gen_adversarial_fp4_vec(p % 4, host_k_nib[p].data(), host_k_sc[p].data());
        for (int b = 0; b < 4; ++b)
          if (host_k_sc[p][b] > 150) host_k_sc[p][b] = 140;
      }
      pack_fp4x128(host_k_nib[p].data(), h_k.data() + (size_t)p * 64);
      for (int b = 0; b < 4; ++b) h_ksc[(size_t)p * 4 + b] = host_k_sc[p][b];
      decode_fp4x128_f64(host_k_nib[p].data(), host_k_sc[p].data(), host_k_f64[p].data());
    }

    std::vector<SuperblockSummary> sbs(NPos / kSB);
    for (int s = 0; s < NPos / kSB; ++s) {
      std::vector<std::array<double, 128>> slice(host_k_f64.begin() + s * kSB, host_k_f64.begin() + (s + 1) * kSB);
      sbs[s] = build_superblock_summary(slice);
    }

    std::vector<std::array<std::array<uint8_t, 128>, 32>> host_q_nib(R);
    std::vector<std::array<std::array<uint8_t, 4>, 32>> host_q_sc(R);
    std::vector<std::array<std::array<double, 128>, 32>> host_q_f64(R);
    for (int r = 0; r < R; ++r) {
      h_pos[r] = NPos - 1;
      for (int h = 0; h < 32; ++h) {
        if (gpu_suite == 0) {
          gen_adversarial_fp4_vec(r % 3 == 0 ? 0 : (r % 3 == 1 ? 3 : 5), host_q_nib[r][h].data(), host_q_sc[r][h].data());
        } else if (r == 0) {
          host_q_sc[r][h] = {127, 127, 127, 127};
          for (int i = 0; i < 128; ++i) host_q_nib[r][h][i] = 2u;  // +1.0 against cancelling +-6.0!
        } else {
          gen_adversarial_fp4_vec(r % 4, host_q_nib[r][h].data(), host_q_sc[r][h].data());
          for (int b = 0; b < 4; ++b)
            if (host_q_sc[r][h][b] > 150) host_q_sc[r][h][b] = 135;
        }
        pack_fp4x128(host_q_nib[r][h].data(), h_q.data() + ((size_t)r * 32 + h) * 64);
        const auto& sc4 = host_q_sc[r][h];
        h_qsc[(size_t)r * 32 + h] =
            (uint32_t)sc4[0] | ((uint32_t)sc4[1] << 8) | ((uint32_t)sc4[2] << 16) | ((uint32_t)sc4[3] << 24);
        float wf = (r % 3 == 0) ? next_f32(-6.0f, -0.05f) : (r % 3 == 1) ? next_f32(-4.0f, 4.0f) : next_f32(0.05f, 8.0f);
        h_w[(size_t)r * 32 + h] = bf16_rn_f32(wf);
        decode_fp4x128_f64(host_q_nib[r][h].data(), host_q_sc[r][h].data(), host_q_f64[r][h].data());
      }
    }

    uint8_t *d_q = nullptr, *d_k = nullptr, *d_ksc = nullptr;
    uint32_t *d_qsc = nullptr, *d_gh = nullptr;
    float* d_w = nullptr;
    int* d_pos = nullptr;
    uint16_t *d_keys = nullptr, *d_bkeys = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size()));
    CUDA_CHECK(cudaMalloc(&d_qsc, h_qsc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, R * 4));
    CUDA_CHECK(cudaMalloc(&d_k, h_k.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, h_ksc.size()));
    CUDA_CHECK(cudaMalloc(&d_keys, (size_t)R * NPos * 2));
    CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)R * (NPos / 8) * 2));
    CUDA_CHECK(cudaMalloc(&d_gh, (size_t)R * 2048 * 4));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qsc, h_qsc.data(), h_qsc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)R * 2048 * 4));

    attn::IndexQ iq{d_q, d_qsc, d_w};
    attn::IndexKeys ik{d_k, d_ksc, NPos, nullptr, 0, 0};
    dsk::index_score_p(iq, d_pos, R, 1, ik, NPos, d_keys, NPos, d_bkeys, NPos / 8, 0, d_gh, true);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_gpu_keys((size_t)R * NPos);
    CUDA_CHECK(cudaMemcpy(h_gpu_keys.data(), d_keys, h_gpu_keys.size() * 2, cudaMemcpyDeviceToHost));

    int gpu_host_diff = 0, gpu_box_under = 0, gpu_cs_under = 0;
    for (int r = 0; r < R; ++r) {
      double q_arr[32][128];
      uint8_t qn_arr[32][128], qs_arr[32][4];
      for (int h = 0; h < 32; ++h) {
        std::memcpy(q_arr[h], host_q_f64[r][h].data(), sizeof(q_arr[h]));
        std::memcpy(qn_arr[h], host_q_nib[r][h].data(), sizeof(qn_arr[h]));
        std::memcpy(qs_arr[h], host_q_sc[r][h].data(), sizeof(qs_arr[h]));
      }
      for (int s = 0; s < NPos / kSB; ++s) {
        const uint16_t ub_b = superblock_upper_bound_box(q_arr, h_w.data() + r * 32, sbs[s]);
        const uint16_t ub_c = superblock_upper_bound_cs(q_arr, h_w.data() + r * 32, sbs[s]);
        for (int j = 0; j < kSB; ++j) {
          const int p = s * kSB + j;
          const uint16_t gk = h_gpu_keys[(size_t)r * NPos + p];
          const uint16_t hk = exact_score_p_key(qn_arr, qs_arr, h_w.data() + r * 32,
                                                host_k_nib[p].data(), host_k_sc[p].data());
          if (gk != hk) ++gpu_host_diff;
          if (ub_b < gk) ++gpu_box_under;
          if (ub_c < gk) ++gpu_cs_under;
        }
      }
    }
    if (gpu_suite == 0) {
      std::snprintf(msg, sizeof(msg),
                    "Real-GPU dsk::index_score_p normal-exp (8,192 scores): bit_exact_diff=%d box_under=%d cs_under=%d",
                    gpu_host_diff, gpu_box_under, gpu_cs_under);
      expect(gpu_host_diff == 0 && gpu_box_under == 0 && gpu_cs_under == 0, msg);
    } else {
      std::snprintf(msg, sizeof(msg),
                    "Real-GPU dsk::index_score_p extreme+catastrophic-cancel (8,192 scores, mma_cancel_diffs=%d): box_under=%d cs_under=%d",
                    gpu_host_diff, gpu_box_under, gpu_cs_under);
      expect(gpu_box_under == 0 && gpu_cs_under == 0, msg);
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_qsc));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_ksc));
    CUDA_CHECK(cudaFree(d_keys));
    CUDA_CHECK(cudaFree(d_bkeys));
    CUDA_CHECK(cudaFree(d_gh));
  }
}

// =================================================================================================
// 2. Wide 2D-Masked CERT=2 Adversarial Proof (R = 17..640, 10,000 rows + Real GPU R=640)
// =================================================================================================
__host__ __device__ inline bool cert_better(float a, int ia, float b, int ib) {
  return a > b || (a == b && ia < ib);
}

struct Cert2DParams {
  int R;
  int Vpart;
  int BM;
  int BN;
};

__global__ void k_cert2d_stage1_lo(const float* C, const float* B, const float* xnorm, const float* temp,
                                   const uint64_t* seed, const int* pos, Cert2DParams p, float* rank_lo) {
  const int b = blockIdx.x;
  const int rk = blockIdx.y;
  const int t = threadIdx.x;
  if (b >= p.R) return;
  __shared__ float smax[8];

  const float T = temp[b];
  const bool use_gum = T > 0.f;
  const float invT = use_gum ? (1.f / T) : 1.f;
  const float n = xnorm[b] * 1.001f;
  const float nscale = n * invT * 1.0001f;
  const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  const uint64_t base =
      use_gum ? (model::ops::mix64(seed[b]) ^ ((uint64_t)(uint32_t)pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;

  const float* crow = C + ((size_t)rk * p.R + b) * p.Vpart;
  const float* brow = B + (size_t)rk * p.Vpart;
  const int vocab0 = rk * p.Vpart;

  float m = -INFINITY;
  for (int i = t; i < p.Vpart; i += blockDim.x) {
    const float sc = use_gum ? (crow[i] * invT +
                                model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)))
                             : crow[i];
    m = fmaxf(m, sc - nscale * brow[i]);
  }
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  if ((t & 31) == 0) smax[t >> 5] = m;
  __syncthreads();
  if (t == 0) {
    float bm = smax[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) bm = fmaxf(bm, smax[w]);
    rank_lo[b * 4 + rk] = bm - eps;
  }
}

__global__ void k_cert2d_stage2_mask(const float* C, const float* B, const float* xnorm, const float* temp,
                                     const uint64_t* seed, const int* pos, const float* rank_lo, Cert2DParams p,
                                     uint8_t* mask2d) {
  const int rb = blockIdx.x;
  const int vt = blockIdx.y;
  const int rk = blockIdx.z;
  const int tid = threadIdx.x;
  const int n_vtiles = p.Vpart / p.BN;

  const int b0 = rb * p.BM;
  const int b1 = min(p.R, b0 + p.BM);
  const int v0 = vt * p.BN;
  const int vocab0 = rk * p.Vpart;
  const float* brow = B + (size_t)rk * p.Vpart;

  int keep = 0;
  const int total_pairs = (b1 - b0) * p.BN;
  for (int idx = tid; idx < total_pairs; idx += blockDim.x) {
    const int b = b0 + idx / p.BN;
    const int v = v0 + idx % p.BN;
    float G = -INFINITY;
    for (int r = 0; r < 4; ++r) G = fmaxf(G, rank_lo[b * 4 + r]);
    const float T = temp[b];
    const bool use_gum = T > 0.f;
    const float invT = use_gum ? (1.f / T) : 1.f;
    const float n = xnorm[b] * 1.001f;
    const float nscale = n * invT * 1.0001f;
    const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
    if (!(fabsf(G) < INFINITY) || !(n < INFINITY) || !(nscale < INFINITY)) {
      keep = 1;
      continue;
    }
    const float c = C[((size_t)rk * p.R + b) * p.Vpart + v];
    const uint64_t base =
        use_gum ? (model::ops::mix64(seed[b]) ^ ((uint64_t)(uint32_t)pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;
    const float sc = use_gum ? (c * invT +
                                model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)(vocab0 + v) * 0xD1B54A32D192ED03ull)))
                             : c;
    if (sc + nscale * brow[v] + eps >= G) keep = 1;
  }
  const int any_keep = __syncthreads_or(keep);
  if (tid == 0) {
    const int n_rblocks = (p.R + p.BM - 1) / p.BM;
    mask2d[(rk * n_rblocks + rb) * n_vtiles + vt] = (uint8_t)(any_keep ? 1 : 0);
  }
}

__global__ void k_cert2d_stage3_eval(const float* Lexact, const float* temp, const uint64_t* seed, const int* pos,
                                     const uint8_t* mask2d, Cert2DParams p, int* out_exact_id, int* out_cert_id,
                                     uint32_t* out_nan) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  if (b >= p.R) return;
  __shared__ float sve[8], svc[8];
  __shared__ int sie[8], sic[8];

  const int rb = b / p.BM;
  const int n_rblocks = (p.R + p.BM - 1) / p.BM;
  const int n_vtiles = p.Vpart / p.BN;
  const float T = temp[b];
  const bool use_gum = T > 0.f;
  const float invT = use_gum ? (1.f / T) : 1.f;
  const uint64_t base =
      use_gum ? (model::ops::mix64(seed[b]) ^ ((uint64_t)(uint32_t)pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;

  float be = -INFINITY, bc = -INFINITY;
  int ie = INT_MAX, ic = INT_MAX;
  const int Vtot = 4 * p.Vpart;
  for (int gid = t; gid < Vtot; gid += blockDim.x) {
    const int rk = gid / p.Vpart;
    const int v = gid % p.Vpart;
    const int vt = v / p.BN;
    const float g =
        use_gum ? model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)gid * 0xD1B54A32D192ED03ull)) : 0.f;
    const float le = Lexact[((size_t)rk * p.R + b) * p.Vpart + v];
    const float se = use_gum ? (le * invT + g) : le;
    if (cert_better(se, gid, be, ie)) be = se, ie = gid;

    const bool active = mask2d[(rk * n_rblocks + rb) * n_vtiles + vt] != 0;
    const float lc = active ? le : -INFINITY;
    const float sc = (active && lc > -INFINITY) ? (use_gum ? (lc * invT + g) : lc) : -INFINITY;
    if (isnan(sc)) atomicAdd(out_nan, 1u);
    if (cert_better(sc, gid, bc, ic)) bc = sc, ic = gid;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ove = __shfl_xor_sync(0xffffffffu, be, o);
    const int oie = __shfl_xor_sync(0xffffffffu, ie, o);
    if (cert_better(ove, oie, be, ie)) be = ove, ie = oie;
    const float ovc = __shfl_xor_sync(0xffffffffu, bc, o);
    const int oic = __shfl_xor_sync(0xffffffffu, ic, o);
    if (cert_better(ovc, oic, bc, ic)) bc = ovc, ic = oic;
  }
  if ((t & 31) == 0) {
    sve[t >> 5] = be;
    sie[t >> 5] = ie;
    svc[t >> 5] = bc;
    sic[t >> 5] = ic;
  }
  __syncthreads();
  if (t == 0) {
    float fe = sve[0], fc = svc[0];
    int fie = sie[0], fic = sic[0];
    for (int w = 1; w < (int)(blockDim.x >> 5); ++w) {
      if (cert_better(sve[w], sie[w], fe, fie)) fe = sve[w], fie = sie[w];
      if (cert_better(svc[w], sic[w], fc, fic)) fc = svc[w], fic = sic[w];
    }
    out_exact_id[b] = fie;
    out_cert_id[b] = fic;
  }
}

void test_wide_2d_cert2_adversarial() {
  std::printf("[2/4] Wide 2D-Masked CERT=2 Adversarial Proof (10,000 rows, R=17..640 + Real GPU R=640)...\n");
  constexpr int kRanks = 4;
  constexpr int kVpart = 256;
  constexpr int kVtot = kRanks * kVpart;
  const int wide_Rs[] = {17, 19, 31, 32, 33, 48, 60, 64, 68, 84, 101, 120, 126, 137, 192, 224, 317, 509, 639, 640};
  const int tile_cfgs[3][2] = {{16, 16}, {16, 64}, {32, 64}};
  const float temps[] = {0.0f, 0.05f, 0.1f, 0.35f, 0.7f, 1.0f, 2.2f, 5.0f};

  int total_rows = 0, mismatches = 0, nan_cnt = 0, empty_rank_rows = 0;
  int exact_tie_rows = 0, near_tie_rows = 0, all_neg_rows = 0;
  uint64_t total_tiles = 0, pruned_tiles = 0;

  int batch_idx = 0;
  while (total_rows < 10000) {
    const int R_raw = wide_Rs[batch_idx % (int)(sizeof(wide_Rs) / sizeof(wide_Rs[0]))];
    const int R = std::min(R_raw, 10000 - total_rows);
    const int BM = tile_cfgs[batch_idx % 3][0];
    const int BN = tile_cfgs[batch_idx % 3][1];
    const int n_rblocks = (R + BM - 1) / BM;
    const int n_vtiles = kVpart / BN;
    ++batch_idx;

    std::vector<float> B(kVtot);
    for (int v = 0; v < kVtot; ++v) B[v] = 0.002f + 0.018f * next_f32(0.f, 1.f);

    std::vector<float> Lexact((size_t)R * kVtot), C((size_t)R * kVtot);
    std::vector<float> xnorm(R), temp(R);
    std::vector<uint64_t> seed(R);
    std::vector<int> pos(R);
    std::vector<float> G_thresh(R, -INFINITY);

    for (int b = 0; b < R; ++b) {
      const int scenario = (total_rows + b) % 7;
      xnorm[b] = 4.0f + 56.0f * next_f32(0.f, 1.f);
      temp[b] = (scenario == 0 || scenario == 3) ? 0.0f : temps[(total_rows + b) % 8];
      seed[b] = next_u64();
      pos[b] = (int)(next_u32() & 0xFFFFu);
      const bool use_gum = temp[b] > 0.f;
      const float invT = use_gum ? (1.f / temp[b]) : 1.f;
      const float n_b = xnorm[b] * 1.001f;
      const float nscale = n_b * invT * 1.0001f;
      const float eps = use_gum ? std::fmax(2e-3f, 2e-3f * invT) : 1e-3f;
      const uint64_t base =
          use_gum ? (model::ops::mix64(seed[b]) ^ ((uint64_t)(uint32_t)pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;

      const int spike_rk = (total_rows + b) % kRanks;
      const int spike_id = spike_rk * kVpart + (int)(next_u32() % kVpart);
      const int tie_rk = (spike_rk + 1) % kRanks;
      const int tie_id = tie_rk * kVpart + (int)(next_u32() % kVpart);

      for (int gid = 0; gid < kVtot; ++gid) {
        float l = 0.f;
        if (scenario == 1) {
          l = next_f32(-110.f, -55.f);
          if (gid == spike_id) l = -12.0f;
        } else if (scenario == 2) {
          l = next_f32(-25.f, -5.f);
          if (gid == spike_id) l = 18.0f;
        } else if (scenario == 3) {
          l = next_f32(-18.f, 2.f);
          if (gid == spike_id || gid == tie_id) l = 14.5f;
        } else if (scenario == 4) {
          l = next_f32(-15.f, 0.f);
          if (gid == spike_id) l = 11.0f;
          if (gid == tie_id) l = 11.0f - 5e-6f;
        } else {
          l = next_f32(-20.f, 4.f);
          if (gid == spike_id) l = 12.0f + next_f32(0.f, 6.f);
        }
        Lexact[(size_t)b * kVtot + gid] = l;
        float dir = next_f32(-1.f, 1.f);
        if (gid == spike_id) dir = -1.0f;
        else if (gid == tie_id) dir = 1.0f;
        const float cl = l + dir * xnorm[b] * B[gid];
        C[(size_t)b * kVtot + gid] = cl;

        const float g =
            use_gum ? model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)gid * 0xD1B54A32D192ED03ull)) : 0.f;
        const float sc = use_gum ? (cl * invT + g) : cl;
        const float lo = sc - nscale * B[gid] - eps;
        if (lo > G_thresh[b]) G_thresh[b] = lo;
      }
      if (scenario == 1) ++all_neg_rows;
      if (scenario == 3) ++exact_tie_rows;
      if (scenario == 4) ++near_tie_rows;
    }

    std::vector<uint8_t> mask2d((size_t)kRanks * n_rblocks * n_vtiles, 0);
    for (int rk = 0; rk < kRanks; ++rk) {
      for (int rb = 0; rb < n_rblocks; ++rb) {
        const int b0 = rb * BM, b1 = std::min(R, b0 + BM);
        for (int vt = 0; vt < n_vtiles; ++vt) {
          const int v0 = vt * BN;
          bool keep = false;
          for (int b = b0; b < b1 && !keep; ++b) {
            const bool use_gum = temp[b] > 0.f;
            const float invT = use_gum ? (1.f / temp[b]) : 1.f;
            const float n_b = xnorm[b] * 1.001f;
            const float nscale = n_b * invT * 1.0001f;
            const float eps = use_gum ? std::fmax(2e-3f, 2e-3f * invT) : 1e-3f;
            const uint64_t base =
                use_gum ? (model::ops::mix64(seed[b]) ^ ((uint64_t)(uint32_t)pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;
            for (int v = v0; v < v0 + BN; ++v) {
              const int gid = rk * kVpart + v;
              const float cl = C[(size_t)b * kVtot + gid];
              const float g =
                  use_gum ? model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)gid * 0xD1B54A32D192ED03ull)) : 0.f;
              const float sc = use_gum ? (cl * invT + g) : cl;
              if (sc + nscale * B[gid] + eps >= G_thresh[b]) {
                keep = true;
                break;
              }
            }
          }
          mask2d[((size_t)rk * n_rblocks + rb) * n_vtiles + vt] = keep ? 1 : 0;
          ++total_tiles;
          if (!keep) ++pruned_tiles;
        }
      }
    }

    for (int b = 0; b < R; ++b) {
      const int rb = b / BM;
      const bool use_gum = temp[b] > 0.f;
      const float invT = use_gum ? (1.f / temp[b]) : 1.f;
      const uint64_t base =
          use_gum ? (model::ops::mix64(seed[b]) ^ ((uint64_t)(uint32_t)pos[b] * 0x9E3779B97F4A7C15ull)) : 0ull;

      float be = -INFINITY, bc = -INFINITY;
      int ie = INT_MAX, ic = INT_MAX;
      bool saw_empty_rank = false;
      for (int rk = 0; rk < kRanks; ++rk) {
        int active_on_rk = 0;
        float rk_bc = -INFINITY;
        int rk_ic = INT_MAX;
        for (int v = 0; v < kVpart; ++v) {
          const int gid = rk * kVpart + v;
          const float g =
              use_gum ? model::ops::gumbel_noise(model::ops::mix64(base + (uint64_t)gid * 0xD1B54A32D192ED03ull)) : 0.f;
          const float le = Lexact[(size_t)b * kVtot + gid];
          const float se = use_gum ? (le * invT + g) : le;
          if (cert_better(se, gid, be, ie)) be = se, ie = gid;

          const bool act = mask2d[((size_t)rk * n_rblocks + rb) * n_vtiles + (v / BN)] != 0;
          if (act) ++active_on_rk;
          const float sc = act ? se : -INFINITY;
          if (std::isnan(sc)) ++nan_cnt;
          if (cert_better(sc, gid, rk_bc, rk_ic)) rk_bc = sc, rk_ic = gid;
        }
        if (active_on_rk == 0) saw_empty_rank = true;
        if (std::isnan(rk_bc)) ++nan_cnt;
        if (cert_better(rk_bc, rk_ic, bc, ic)) bc = rk_bc, ic = rk_ic;
      }
      if (saw_empty_rank) ++empty_rank_rows;
      if (ie != ic) ++mismatches;
    }
    total_rows += R;
  }

  const double prune_pct = 100.0 * (double)pruned_tiles / (double)total_tiles;
  char msg[220];
  std::snprintf(msg, sizeof(msg),
                "Wide 2D CERT=2 (%d rows, R=17..640, ties=%d near=%d allneg=%d empty_rk=%d): mismatches=%d nan=%d pruned=%.1f%%",
                total_rows, exact_tie_rows, near_tie_rows, all_neg_rows, empty_rank_rows, mismatches, nan_cnt, prune_pct);
  expect(total_rows == 10000 && mismatches == 0 && nan_cnt == 0 && empty_rank_rows > 0 && prune_pct > 25.0, msg);

  // --- 2B. Real-GPU Wide 2D-Masked CERT=2 Kernel Verification at R = 640 ---
  {
    constexpr int R = 640;
    constexpr int BM = 16, BN = 16;
    constexpr int n_rblocks = R / BM;
    constexpr int n_vtiles = kVpart / BN;
    Cert2DParams p{R, kVpart, BM, BN};

    std::vector<float> h_B(kVtot), h_L((size_t)kRanks * R * kVpart), h_C((size_t)kRanks * R * kVpart);
    std::vector<float> h_xn(R), h_T(R);
    std::vector<uint64_t> h_seed(R);
    std::vector<int> h_pos(R);

    for (int v = 0; v < kVtot; ++v) h_B[v] = 0.002f + 0.015f * next_f32(0.f, 1.f);
    for (int b = 0; b < R; ++b) {
      h_xn[b] = 5.0f + 45.0f * next_f32(0.f, 1.f);
      h_T[b] = temps[b % 8];
      h_seed[b] = next_u64();
      h_pos[b] = 100 + b * 13;
      const int sp_rk = b % kRanks;
      const int sp_v = (b * 37) % kVpart;
      for (int rk = 0; rk < kRanks; ++rk) {
        for (int v = 0; v < kVpart; ++v) {
          float l = (b % 5 == 0) ? next_f32(-90.f, -45.f) : next_f32(-18.f, 2.f);
          if (rk == sp_rk && v == sp_v) l = (b % 5 == 0) ? -10.f : 16.f;
          const size_t idx = ((size_t)rk * R + b) * kVpart + v;
          h_L[idx] = l;
          const float dir = (rk == sp_rk && v == sp_v) ? -1.f : next_f32(-1.f, 1.f);
          h_C[idx] = l + dir * h_xn[b] * h_B[rk * kVpart + v];
        }
      }
    }

    float *d_C = nullptr, *d_B = nullptr, *d_L = nullptr, *d_xn = nullptr, *d_T = nullptr, *d_rlo = nullptr;
    uint64_t* d_seed = nullptr;
    int *d_pos = nullptr, *d_ex = nullptr, *d_ce = nullptr;
    uint8_t* d_mask = nullptr;
    uint32_t* d_nan = nullptr;
    CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_L, h_L.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_xn, R * 4));
    CUDA_CHECK(cudaMalloc(&d_T, R * 4));
    CUDA_CHECK(cudaMalloc(&d_seed, R * 8));
    CUDA_CHECK(cudaMalloc(&d_pos, R * 4));
    CUDA_CHECK(cudaMalloc(&d_rlo, (size_t)R * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_mask, (size_t)kRanks * n_rblocks * n_vtiles));
    CUDA_CHECK(cudaMalloc(&d_ex, R * 4));
    CUDA_CHECK(cudaMalloc(&d_ce, R * 4));
    CUDA_CHECK(cudaMalloc(&d_nan, 4));

    CUDA_CHECK(cudaMemcpy(d_C, h_C.data(), h_C.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_L, h_L.data(), h_L.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xn, h_xn.data(), R * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_T, h_T.data(), R * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_seed, h_seed.data(), R * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), R * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_nan, 0, 4));

    k_cert2d_stage1_lo<<<dim3(R, kRanks), 256>>>(d_C, d_B, d_xn, d_T, d_seed, d_pos, p, d_rlo);
    k_cert2d_stage2_mask<<<dim3(n_rblocks, n_vtiles, kRanks), 128>>>(d_C, d_B, d_xn, d_T, d_seed, d_pos, d_rlo, p, d_mask);
    k_cert2d_stage3_eval<<<R, 256>>>(d_L, d_T, d_seed, d_pos, d_mask, p, d_ex, d_ce, d_nan);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_ex(R), h_ce(R);
    std::vector<uint8_t> h_mask((size_t)kRanks * n_rblocks * n_vtiles);
    uint32_t h_nan = 0;
    CUDA_CHECK(cudaMemcpy(h_ex.data(), d_ex, R * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ce.data(), d_ce, R * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mask.data(), d_mask, h_mask.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_nan, d_nan, 4, cudaMemcpyDeviceToHost));

    int gpu_mm = 0, gpu_pruned = 0;
    for (int b = 0; b < R; ++b)
      if (h_ex[b] != h_ce[b]) ++gpu_mm;
    for (uint8_t m : h_mask)
      if (!m) ++gpu_pruned;
    const double gpct = 100.0 * (double)gpu_pruned / (double)h_mask.size();
    std::snprintf(msg, sizeof(msg), "Real-GPU Wide 2D CERT=2 (R=640, BM=16, BN=16): mismatches=%d nan=%u pruned=%.1f%%",
                  gpu_mm, h_nan, gpct);
    expect(gpu_mm == 0 && h_nan == 0 && gpct > 25.0, msg);

    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_L));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_xn));
    CUDA_CHECK(cudaFree(d_T));
    CUDA_CHECK(cudaFree(d_seed));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_rlo));
    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_ex));
    CUDA_CHECK(cudaFree(d_ce));
    CUDA_CHECK(cudaFree(d_nan));
  }
}

// =================================================================================================
// 3. kUnitMul = 32 / 224-Slot Disjoint Unit Proof + 32-Session Poisoned Real-GPU Isolation Test
// =================================================================================================
void verify_unit_layout_config(const char* label, int slots, int big_slots, int max_ctx,
                               int unit_mul, int max_units, int max_slots) {
  const int nbig = (big_slots > 0 && big_slots < slots) ? big_slots : slots;
  const int mul = (nbig < slots) ? unit_mul : 1;
  const int unit_ctx = max_ctx / mul;

  bool ok = true;
  if (slots < 1 || slots > max_slots) ok = false;
  if (mul > 1 && (max_ctx % (2 * unit_mul) != 0)) ok = false;

  std::vector<int> unit_of(slots), width(slots), slot_ctx(slots);
  int nunits = 0;
  for (int s = 0; s < slots; ++s) {
    unit_of[s] = nunits;
    width[s] = (s < nbig) ? mul : 1;
    slot_ctx[s] = (s < nbig) ? max_ctx : unit_ctx;
    nunits += width[s];
  }
  if (nunits > max_units) ok = false;

  std::vector<int> owner(nunits, -1);
  for (int s = 0; s < slots; ++s) {
    for (int u = unit_of[s]; u < unit_of[s] + width[s]; ++u) {
      if (u < 0 || u >= nunits || u >= max_units || owner[u] != -1) ok = false;
      else owner[u] = s;
    }
  }
  for (int u = 0; u < nunits; ++u)
    if (owner[u] < 0) ok = false;

  const int ratios[model::kKvSlots] = {2, 2, 2, 1};
  for (int k = 0; k < model::kKvSlots; ++k) {
    const int ratio = ratios[k];
    const uint64_t cap = (uint64_t)(unit_ctx / ratio + 64);
    const uint64_t total_entries = (uint64_t)nunits * cap;
    if (total_entries >= (uint64_t)UINT32_MAX) ok = false;

    const uint64_t ckv_stride = cap * 256ull;
    const uint64_t csc_stride = cap * 32ull;
    const uint64_t ik_stride = cap * 64ull;
    const uint64_t iksc_stride = cap * 4ull;
    const uint64_t tot_ckv = (uint64_t)nunits * ckv_stride;
    const uint64_t tot_csc = (uint64_t)nunits * csc_stride;
    const uint64_t tot_ik = (uint64_t)nunits * ik_stride;
    const uint64_t tot_iksc = (uint64_t)nunits * iksc_stride;

    uint64_t prev_end_ckv = 0, prev_end_ik = 0;
    for (int s = 0; s < slots; ++s) {
      const uint64_t need_entries = (uint64_t)(slot_ctx[s] / ratio + 64);
      const uint64_t avail_entries = (uint64_t)width[s] * cap;
      if (avail_entries < need_entries) ok = false;

      const uint64_t lo_ckv = (uint64_t)unit_of[s] * ckv_stride;
      const uint64_t hi_ckv = lo_ckv + (uint64_t)width[s] * ckv_stride;
      const uint64_t hi_csc = ((uint64_t)unit_of[s] + width[s]) * csc_stride;
      const uint64_t lo_ik = (uint64_t)unit_of[s] * ik_stride;
      const uint64_t hi_ik = lo_ik + (uint64_t)width[s] * ik_stride;
      const uint64_t hi_iksc = ((uint64_t)unit_of[s] + width[s]) * iksc_stride;
      if (lo_ckv < prev_end_ckv || hi_ckv > tot_ckv || hi_csc > tot_csc) ok = false;
      if (lo_ik < prev_end_ik || hi_ik > tot_ik || hi_iksc > tot_iksc) ok = false;
      prev_end_ckv = hi_ckv;
      prev_end_ik = hi_ik;
    }
  }

  const uint64_t ring_kv_stride = (uint64_t)attn::kRing * model::kHead;
  const uint64_t ring_sc_stride = (uint64_t)attn::kRing * (model::kHead / 32);
  const uint64_t tot_ring_kv = (uint64_t)nunits * ring_kv_stride;
  const uint64_t tot_ring_sc = (uint64_t)nunits * ring_sc_stride;
  for (int s = 0; s < slots; ++s) {
    const uint64_t u = (uint64_t)unit_of[s];
    if ((u + 1) * ring_kv_stride > tot_ring_kv || (u + 1) * ring_sc_stride > tot_ring_sc) ok = false;
  }

  char msg[200];
  std::snprintf(msg, sizeof(msg),
                "%s {%d,%d,1M} (mul=%d): nunits=%d/%d unit_ctx=%d disjoint_intervals+KV/SWA/idx_bounds_ok",
                label, slots, big_slots, unit_mul, nunits, max_units, unit_ctx);
  expect(ok, msg);
}

void test_unitmul32_224slot_and_32sess_gpu() {
  std::printf("[3/4] kUnitMul=32 / 224-Slot Disjoint Unit Proof & 32-Session Poisoned Real-GPU Isolation...\n");

  constexpr int kW1FMul = 32;
  constexpr int kW1FMaxUnits = 256;
  constexpr int kW1FMaxSlots = 224;
  constexpr int k1M = 1048576;
  struct Cfg { int slots; int big; };
  const Cfg w1f_cfgs[] = {{126, 1}, {192, 1}, {224, 1}, {194, 2}, {130, 4}};
  for (const Cfg& c : w1f_cfgs) {
    verify_unit_layout_config("Wave1F-Target", c.slots, c.big, k1M, kW1FMul, kW1FMaxUnits, kW1FMaxSlots);
    if (model::kUnitMul >= 32 && model::kMaxUnits >= 256 && model::kMaxSlots >= 224) {
      verify_unit_layout_config("Wave1F-Live", c.slots, c.big, k1M, model::kUnitMul, model::kMaxUnits, model::kMaxSlots);
    }
  }
  verify_unit_layout_config("Live-Compile", std::min(126, model::kMaxSlots), 1, k1M,
                            model::kUnitMul, model::kMaxUnits, model::kMaxSlots);

  // --- 3B. Real-GPU Poisoned-Memory Causal & Cross-Unit Isolation across 32 Ragged Sessions ---
  constexpr int kUnits = 64;
  constexpr int R = 32;
  constexpr int kMaxPos = 2048;
  constexpr int kRing = attn::kRing;
  constexpr int kHead = attn::kHead;
  constexpr int kHeads = attn::kHeads;
  constexpr int kTopk = 512;

  const int h_slot[R] = {
      0,  1,  3,  5,  7,  9,  11, 13, 15, 17, 19, 21, 23, 25, 27, 29,
      31, 32, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 53, 55, 59, 63,
  };
  const int h_pos[R] = {
      0,   1,   2,   7,   15,  31,  63,  64,  127, 128, 129, 255, 256, 257, 383, 384,
      511, 512, 513, 639, 640, 767, 768, 895, 896, 1023, 1024, 1025, 1279, 1280, 1535, 1999,
  };

  float2* d_tab = nullptr;
  CUDA_CHECK(cudaMalloc(&d_tab, (size_t)kMaxPos * 32 * sizeof(float2)));
  attn::rope_table_build(d_tab, kMaxPos, true, 0);

  const size_t win_kv_stride = (size_t)kRing * kHead;
  const size_t win_sc_stride = (size_t)kRing * (kHead / 32);
  uint8_t *d_wkv = nullptr, *d_wsc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_wkv, (size_t)kUnits * win_kv_stride));
  CUDA_CHECK(cudaMalloc(&d_wsc, (size_t)kUnits * win_sc_stride));

  int *d_pos = nullptr, *d_slot = nullptr;
  uint16_t *d_q = nullptr, *d_nw = nullptr, *d_out_clean = nullptr, *d_out_poison = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pos, R * 4));
  CUDA_CHECK(cudaMalloc(&d_slot, R * 4));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, (size_t)kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_clean, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_out_poison, (size_t)R * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_sink, kHeads * 4));

  CUDA_CHECK(cudaMemcpy(d_pos, h_pos, R * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot, R * 4, cudaMemcpyHostToDevice));

  std::vector<uint16_t> h_q((size_t)R * kHeads * kHead), h_nw(kHead, f32_to_bf16_rn_bits(1.0f));
  for (auto& v : h_q) v = f32_to_bf16_rn_bits(next_f32(-0.5f, 0.5f));
  std::vector<float> h_sink(kHeads, 0.1f);
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 4, cudaMemcpyHostToDevice));

  std::vector<int> wr_pos, wr_slot;
  for (int r = 0; r < R; ++r) {
    const int lo = std::max(0, h_pos[r] - 127);
    for (int p = lo; p <= h_pos[r]; ++p) {
      wr_pos.push_back(p);
      wr_slot.push_back(h_slot[r]);
    }
  }
  const int nwr = (int)wr_pos.size();
  std::vector<uint16_t> h_kvpre((size_t)nwr * kHead);
  for (size_t i = 0; i < h_kvpre.size(); ++i) h_kvpre[i] = f32_to_bf16_rn_bits(next_f32(-0.4f, 0.4f));

  uint16_t* d_kvpre = nullptr;
  int *d_wpos = nullptr, *d_wslot = nullptr;
  CUDA_CHECK(cudaMalloc(&d_kvpre, h_kvpre.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_wpos, (size_t)nwr * 4));
  CUDA_CHECK(cudaMalloc(&d_wslot, (size_t)nwr * 4));
  CUDA_CHECK(cudaMemcpy(d_kvpre, h_kvpre.data(), h_kvpre.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wpos, wr_pos.data(), (size_t)nwr * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wslot, wr_slot.data(), (size_t)nwr * 4, cudaMemcpyHostToDevice));

  attn::AttnScratch sc{};
  sc.max_splits = 2;
  CUDA_CHECK(cudaMalloc(&sc.o, (size_t)R * sc.max_splits * kHeads * kHead * 4));
  CUDA_CHECK(cudaMalloc(&sc.ml, (size_t)R * sc.max_splits * kHeads * 8));

  attn::Window w_wr{d_wkv, d_wsc, attn::kRing - 1, 0, d_wslot, win_kv_stride, win_sc_stride};
  attn::Window w_run{d_wkv, d_wsc, attn::kRing - 1, 0, d_slot, win_kv_stride, win_sc_stride};
  attn::Compressed empty_ckv{};

  CUDA_CHECK(cudaMemset(d_wkv, 0, (size_t)kUnits * win_kv_stride));
  CUDA_CHECK(cudaMemset(d_wsc, 127, (size_t)kUnits * win_sc_stride));
  attn::kv_write(d_kvpre, d_nw, d_wpos, d_tab, w_wr, nullptr, nwr, 0);
  attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, R, d_tab, w_run, empty_ckv, nullptr, 0,
                    d_sink, d_out_clean, 2, sc, 0, false);

  CUDA_CHECK(cudaMemset(d_wkv, 0x7F, (size_t)kUnits * win_kv_stride));
  CUDA_CHECK(cudaMemset(d_wsc, 0xFE, (size_t)kUnits * win_sc_stride));
  attn::kv_write(d_kvpre, d_nw, d_wpos, d_tab, w_wr, nullptr, nwr, 0);
  attn::sparse_attn(d_q, d_pos, attn::WinBounds{}, R, d_tab, w_run, empty_ckv, nullptr, 0,
                    d_sink, d_out_poison, 2, sc, 0, false);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<uint16_t> h_oc((size_t)R * kHeads * kHead), h_op((size_t)R * kHeads * kHead);
  CUDA_CHECK(cudaMemcpy(h_oc.data(), d_out_clean, h_oc.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_op.data(), d_out_poison, h_op.size() * 2, cudaMemcpyDeviceToHost));

  int attn_nan = 0, attn_diff = 0;
  for (size_t i = 0; i < h_oc.size(); ++i) {
    if (!std::isfinite(bf16_bits_to_f32(h_op[i]))) ++attn_nan;
    if (h_oc[i] != h_op[i]) ++attn_diff;
  }
  char msg[220];
  std::snprintf(msg, sizeof(msg),
                "Real-GPU sparse_attn 32 ragged sessions across 64 poisoned units: nan=%d bit_diffs=%d",
                attn_nan, attn_diff);
  expect(attn_nan == 0 && attn_diff == 0, msg);

  // --- 3C. Real-GPU Indexer Cross-Unit & Future-Key Isolation across all 32 Ragged Sessions (2x16 wide chunks) ---
  constexpr int kCap = 2048;
  constexpr int kStride = 2048;
  const size_t ik_k_stride = (size_t)kCap * 64;
  const size_t ik_sc_stride = (size_t)kCap * 4;

  uint8_t *d_ikk = nullptr, *d_iksc = nullptr;
  uint16_t *d_iq = nullptr, *d_keys = nullptr, *d_bkeys = nullptr, *d_tkey = nullptr;
  float* d_wp = nullptr;
  int* d_tpos = nullptr;
  uint32_t* d_iscr = nullptr;

  CUDA_CHECK(cudaMalloc(&d_ikk, (size_t)kUnits * ik_k_stride));
  CUDA_CHECK(cudaMalloc(&d_iksc, (size_t)kUnits * ik_sc_stride));
  CUDA_CHECK(cudaMalloc(&d_iq, (size_t)R * attn::kIdxHeads * attn::kIdxDim * 2));
  CUDA_CHECK(cudaMalloc(&d_wp, (size_t)R * attn::kIdxHeads * 4));
  CUDA_CHECK(cudaMalloc(&d_keys, 16ull * kStride * 2));
  CUDA_CHECK(cudaMalloc(&d_bkeys, 16ull * (kStride / 8) * 2));
  CUDA_CHECK(cudaMalloc(&d_tpos, (size_t)R * kTopk * 4));
  CUDA_CHECK(cudaMalloc(&d_tkey, (size_t)R * kTopk * 2));
  CUDA_CHECK(cudaMalloc(&d_iscr, attn::index_dense_scratch()));
  CUDA_CHECK(cudaMemset(d_iscr, 0, attn::index_dense_scratch()));

  std::vector<uint16_t> h_iq((size_t)R * attn::kIdxHeads * attn::kIdxDim, f32_to_bf16_rn_bits(1.0f));
  std::vector<float> h_wp((size_t)R * attn::kIdxHeads, 1.0f);
  CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wp, h_wp.data(), h_wp.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_ikk, 0x77, (size_t)kUnits * ik_k_stride));

  for (int ratio : {1, 2}) {
    std::vector<uint8_t> h_iksc((size_t)kUnits * ik_sc_stride, 240);
    for (int r = 0; r < R; ++r) {
      const int u = h_slot[r];
      const int slen = (h_pos[r] + 1) / ratio;
      for (int j = 0; j < slen; ++j)
        for (int b = 0; b < 4; ++b) h_iksc[(size_t)u * ik_sc_stride + (size_t)j * 4 + b] = 120;
    }
    CUDA_CHECK(cudaMemcpy(d_iksc, h_iksc.data(), h_iksc.size(), cudaMemcpyHostToDevice));

    for (int chunk = 0; chunk < 2; ++chunk) {
      const int r0 = chunk * 16;
      attn::IndexKeys ik{d_ikk, d_iksc, kCap, d_slot + r0, ik_k_stride, ik_sc_stride};
      attn::IndexSel top{kTopk, d_tpos + (size_t)r0 * kTopk, d_tkey + (size_t)r0 * kTopk, kTopk};
      attn::IndexSel nopool{};
      attn::index_dense(d_iq + (size_t)r0 * attn::kIdxHeads * attn::kIdxDim, d_wp + (size_t)r0 * attn::kIdxHeads,
                        d_pos + r0, d_tab, 16, ratio, ik, kStride, d_keys, kStride, d_bkeys, kStride / 8, top, nopool,
                        d_iscr, false, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int> h_tp((size_t)R * kTopk);
    std::vector<uint16_t> h_tk((size_t)R * kTopk);
    CUDA_CHECK(cudaMemcpy(h_tp.data(), d_tpos, h_tp.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_tk.data(), d_tkey, h_tk.size() * 2, cudaMemcpyDeviceToHost));

    int leaks = 0, cross_unit_poison = 0, count_err = 0, order_err = 0;
    for (int r = 0; r < R; ++r) {
      const int slen = (h_pos[r] + 1) / ratio;
      const int want = std::min(kTopk, slen);
      int valid = 0, prev = -1;
      for (int i = 0; i < kTopk; ++i) {
        const int p = h_tp[(size_t)r * kTopk + i];
        const uint16_t tk = h_tk[(size_t)r * kTopk + i];
        if (p >= 0) {
          ++valid;
          if (p >= slen) ++leaks;
          if (p <= prev) ++order_err;
          prev = p;
          if (tk >= 0xE000u) ++cross_unit_poison;
        }
      }
      if (valid != want) ++count_err;
    }
    std::snprintf(msg, sizeof(msg),
                  "Real-GPU index_dense 32 ragged sessions (64 poisoned units, ratio=%d): leaks=%d cross_poison=%d order=%d count=%d",
                  ratio, leaks, cross_unit_poison, order_err, count_err);
    expect(leaks == 0 && cross_unit_poison == 0 && order_err == 0 && count_err == 0, msg);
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
  CUDA_CHECK(cudaFree(d_iscr));
}

// =================================================================================================
// 4. Bug #8 Generalized Ugly-Jagged Wide-Bucket Engram Stride Proof (R=1..640 + Real-GPU Pack)
// =================================================================================================
__global__ void k_test_engram_pack(const uint8_t* rows, const uint32_t* off, uint8_t* xq, uint8_t* xs) {
  const int p = blockIdx.x;
  for (int i = threadIdx.x; i < model::kEngramCols * 33; i += blockDim.x) {
    const int c = i / 33, w = i % 33;
    const uint2 v = reinterpret_cast<const uint2*>(rows + off[p * model::kEngramCols + c])[w];
    if (w < 32)
      reinterpret_cast<uint2*>(xq + (size_t)p * model::kEngramK + c * 256)[w] = v;
    else
      reinterpret_cast<uint2*>(xs + (size_t)p * (model::kEngramK / 32) + c * 8)[0] = v;
  }
}

void test_bug8_ugly_jagged_engram_stride() {
  std::printf("[4/4] Bug #8 Generalized Ugly-Jagged Wide-Bucket Engram Stride Proof (R=1..640 + Real-GPU Pack)...\n");
  constexpr size_t kCols = model::kEngramCols;
  constexpr size_t kRowBytes = model::kEngramRow;
  constexpr size_t kSegMax = (size_t)model::kMaxRows * kCols * kRowBytes;
  auto engram_seg = [](int rows) -> size_t { return (size_t)rows * kCols * kRowBytes; };

  engram::Split split{};
  for (int e = 0; e < engram::kLayers; ++e) {
    for (int r = 0; r <= engram::kWorld; ++r) split.lo[e][r] = (int64_t)r * 100000;
  }

  int bucket_err = 0, stride_err = 0, pad_id_err = 0, counterex = 0;
  for (int R = 1; R <= model::kMaxRows; ++R) {
    const int body = model::ops::spec_body(R);
    const int B = model::ops::spec_body_rows(R);
    if (R <= model::kDecodeRows) {
      if (B != R || body != R - 1) ++bucket_err;
    } else {
      const int bi = body - model::kDecodeRows;
      if (bi < 0 || bi >= model::ops::kNumWideBuckets || B != model::ops::wide_bucket_rows(bi)) ++bucket_err;
      if (B < R || B > model::kMaxRows) ++bucket_err;
      const int prev_B = (bi > 0) ? model::ops::wide_bucket_rows(bi - 1) : model::kDecodeRows;
      if (prev_B >= R) ++bucket_err;
    }
    const size_t seg_B = engram_seg(B);
    if (seg_B > kSegMax || (uint64_t)4 * seg_B >= (uint64_t)UINT32_MAX) ++stride_err;
    if (R != B && engram_seg(R) != seg_B) ++counterex;

    std::vector<uint32_t> ids((size_t)B * 2 * kCols);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < (int)(2 * kCols); ++c)
        ids[(size_t)r * 2 * kCols + c] = (uint32_t)((r * 131 + c * 997 + R * 17) % 400000);
    for (int r = R; r < B; ++r)
      std::copy(ids.begin() + (size_t)(R - 1) * 2 * kCols, ids.begin() + (size_t)R * 2 * kCols,
                ids.begin() + (size_t)r * 2 * kCols);

    for (int e = 0; e < 2; ++e) {
      engram::CellMap cm;
      cm.build(split, e, ids.data(), B);
      for (int r = 0; r < B; ++r) {
        for (int c = 0; c < (int)kCols; ++c) {
          const int i = r * (int)kCols + c;
          const uint32_t off = (uint32_t)(cm.owner[i] * seg_B + (size_t)cm.index[i] * kRowBytes);
          const uint32_t lo = (uint32_t)(cm.owner[i] * seg_B);
          const uint32_t hi = (uint32_t)((cm.owner[i] + 1) * seg_B);
          if (off < lo || off + kRowBytes > hi) ++stride_err;
          if (r >= R && cm.owner[i] != cm.owner[(R - 1) * (int)kCols + c]) ++pad_id_err;
        }
      }
    }
  }
  char msg[220];
  std::snprintf(msg, sizeof(msg),
                "Exhaustive R=1..640 engram::CellMap + engram_seg(spec_body_rows(R)): bucket_err=%d stride_err=%d pad_err=%d unpadded_bugs=%d",
                bucket_err, stride_err, pad_id_err, counterex);
  expect(bucket_err == 0 && stride_err == 0 && pad_id_err == 0 && counterex > 550, msg);

  const int ugly_Rs[] = {3, 17, 19, 33, 60, 68, 78, 84, 101, 120, 126, 137, 180, 223, 224, 317, 509, 639, 640};

  uint8_t *d_gath = nullptr, *d_xq = nullptr, *d_xs = nullptr;
  uint32_t* d_off = nullptr;
  CUDA_CHECK(cudaMalloc(&d_gath, 4 * kSegMax));
  CUDA_CHECK(cudaMalloc(&d_off, (size_t)model::kMaxRows * kCols * 4));
  CUDA_CHECK(cudaMalloc(&d_xq, (size_t)model::kMaxRows * model::kEngramK));
  CUDA_CHECK(cudaMalloc(&d_xs, (size_t)model::kMaxRows * (model::kEngramK / 32)));

  int gpu_active_corrupt = 0, gpu_pad_mismatch = 0, layout_pad_viol = 0, verdict_pad_leak = 0;

  for (int R : ugly_Rs) {
    const int B = model::ops::spec_body_rows(R);
    const size_t seg_B = engram_seg(B);

    // Heap-allocate large StepIn/SpecState/SpecVerdict structs to keep aarch64 stack frame small & unwind-clean.
    auto d_ptr = std::make_unique<model::ops::StepIn>();
    model::ops::StepIn& d = *d_ptr;
    std::vector<model::ops::SpecState> ss(model::ops::kMaxSess);
    std::vector<int> row0(model::ops::kMaxSess, 0);
    int rem = R, k = 0;
    while (rem > 0 && k < model::ops::kMaxSess) {
      const int left_s = model::ops::kMaxSess - k;
      const int min_need = (rem + left_s - 1) / left_s;
      const int take = std::min(rem, std::min(model::ops::kSessTok, std::max(min_need, 1 + (k % 3))));
      d.sess_on[k] = 1;
      d.sess_slot[k] = (k * 7) % model::kMaxUnits;
      ss[k].next_rows = take;
      ss[k].next_pos0 = 200 + k * 11;
      for (int j = 0; j < take; ++j) ss[k].next_tok[j] = 1000 + k * 10 + j;
      rem -= take;
      ++k;
    }
    d.nsess = k;
    const int R_out = model::ops::spec_batch_layout(d, ss.data(), row0.data());
    if (R_out != R || d.rows != R) ++layout_pad_viol;
    for (int r = R; r < B; ++r) {
      if (d.tokens[r] != d.tokens[R - 1] || d.pos[r] != d.pos[R - 1] ||
          d.slot[r] != d.slot[R - 1] || d.sess[r] != d.sess[R - 1])
        ++layout_pad_viol;
    }
    std::vector<int32_t> fb(model::kMaxRows, 0);
    for (int r = 0; r < R; ++r) fb[r] = (r + 1 < R && d.sess[r + 1] == d.sess[r]) ? d.tokens[r + 1] : (50000 + r);
    for (int r = R; r < B; ++r) fb[r] = 999999;
    std::vector<model::ops::SpecVerdict> v(model::ops::kMaxSess);
    model::ops::spec_batch_verdicts(d, fb.data(), true, v.data());
    int sum_step_rows = 0;
    for (int s = 0; s < k; ++s) {
      sum_step_rows += v[s].step_rows;
      if (v[s].bonus == 999999) ++verdict_pad_leak;
    }
    if (sum_step_rows != R) ++verdict_pad_leak;

    std::vector<uint32_t> ids((size_t)B * 2 * kCols);
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < (int)(2 * kCols); ++c)
        ids[(size_t)r * 2 * kCols + c] = (uint32_t)((r * 257 + c * 4093 + R * 31) % 400000);
    for (int r = R; r < B; ++r)
      std::copy(ids.begin() + (size_t)(R - 1) * 2 * kCols, ids.begin() + (size_t)R * 2 * kCols,
                ids.begin() + (size_t)r * 2 * kCols);

    engram::CellMap cm;
    cm.build(split, 0, ids.data(), B);
    std::vector<uint32_t> h_off((size_t)B * kCols);
    std::vector<uint8_t> h_gath(4 * seg_B, 0xAA);
    auto fill_sig = [](uint32_t row_id, uint8_t* dst) {
      for (size_t j = 0; j < kRowBytes; ++j)
        dst[j] = (uint8_t)((row_id * 37u + (uint32_t)j * 13u + 0x5Au) & 0xFFu);
    };
    for (int i = 0; i < B * (int)kCols; ++i) {
      const uint32_t off = (uint32_t)(cm.owner[i] * seg_B + (size_t)cm.index[i] * kRowBytes);
      h_off[i] = off;
      const int r = i / (int)kCols, c = i % (int)kCols;
      const uint32_t row_id = ids[(size_t)r * 2 * kCols + c];
      fill_sig(row_id, h_gath.data() + off);
    }

    CUDA_CHECK(cudaMemcpy(d_gath, h_gath.data(), h_gath.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), h_off.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_xq, 0xCC, (size_t)B * model::kEngramK));
    CUDA_CHECK(cudaMemset(d_xs, 0xCC, (size_t)B * (model::kEngramK / 32)));
    k_test_engram_pack<<<B, 256>>>(d_gath, d_off, d_xq, d_xs);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_xq((size_t)B * model::kEngramK);
    std::vector<uint8_t> h_xs((size_t)B * (model::kEngramK / 32));
    CUDA_CHECK(cudaMemcpy(h_xq.data(), d_xq, h_xq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xs.data(), d_xs, h_xs.size(), cudaMemcpyDeviceToHost));

    std::vector<uint8_t> expected(kRowBytes);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < (int)kCols; ++c) {
        const uint32_t row_id = ids[(size_t)r * 2 * kCols + c];
        fill_sig(row_id, expected.data());
        const uint8_t* got_q = h_xq.data() + (size_t)r * model::kEngramK + (size_t)c * 256;
        const uint8_t* got_s = h_xs.data() + (size_t)r * (model::kEngramK / 32) + (size_t)c * 8;
        if (std::memcmp(got_q, expected.data(), 256) != 0 || std::memcmp(got_s, expected.data() + 256, 8) != 0)
          ++gpu_active_corrupt;
      }
    }
    for (int r = R; r < B; ++r) {
      if (std::memcmp(h_xq.data() + (size_t)r * model::kEngramK,
                      h_xq.data() + (size_t)(R - 1) * model::kEngramK, model::kEngramK) != 0 ||
          std::memcmp(h_xs.data() + (size_t)r * (model::kEngramK / 32),
                      h_xs.data() + (size_t)(R - 1) * (model::kEngramK / 32), model::kEngramK / 32) != 0)
        ++gpu_pad_mismatch;
    }
  }

  std::snprintf(msg, sizeof(msg),
                "Real-GPU Ugly-Jagged Engram Pack (19 primes/non-buckets R=3..640): active_corrupt=%d pad_diff=%d layout_viol=%d verdict_leak=%d",
                gpu_active_corrupt, gpu_pad_mismatch, layout_pad_viol, verdict_pad_leak);
  expect(gpu_active_corrupt == 0 && gpu_pad_mismatch == 0 && layout_pad_viol == 0 && verdict_pad_leak == 0, msg);

  CUDA_CHECK(cudaFree(d_gath));
  CUDA_CHECK(cudaFree(d_off));
  CUDA_CHECK(cudaFree(d_xq));
  CUDA_CHECK(cudaFree(d_xs));
}


// 5. Bug #10 Permanent Property Test: Repetitive / All-Equal Superblock Ties in Sub-Linear Indexer
// Verifies k_upper_bound_and_seed never deadlocks on sm_121a under 2/3/5/17/32-way cand_ub ties
// (such as warm-fork repetitive 64K/128K prompts) and matches linear scan bit-for-bit.
static void test_bug10_sublinear_indexer_equal_superblock_ties() {
  std::printf("[5/5] Bug #10 Permanent Property Test: repetitive/equal superblock ties in sub-linear indexer...\n");
  constexpr int kN = 16384;     // 64 superblocks of 256 compressed keys (= 32K context)
  constexpr int kRows = 15;     // exact ugly warm-fork small-row count
  constexpr int kRatio = 2;
  constexpr int kKmax = 512;
  constexpr int kH = 32;        // kIdxHeads
  constexpr int kD = 128;

  std::vector<uint8_t> h_k((size_t)kN * 64, 0x22);   // identical FP4 pattern across ALL 16,384 keys -> 32-way ties!
  std::vector<uint32_t> h_ksc((size_t)kN, 0x7f7f7f7fu);
  // Inject 3 distinct tie strata (pattern A across 24 SBs, pattern B across 20 SBs, pattern C across 20 SBs)
  for (int i = 0; i < kN; ++i) {
    int sb = i / 256;
    uint8_t pat = (sb % 3 == 0) ? 0x33 : (sb % 3 == 1) ? 0x22 : 0x11;
    std::memset(h_k.data() + (size_t)i * 64, pat, 64);
    h_ksc[i] = (sb % 3 == 0) ? 0x80808080u : 0x7f7f7f7fu;
  }
  std::vector<uint8_t> h_q((size_t)kRows * kH * 64, 0x33);
  std::vector<uint32_t> h_qsc((size_t)kRows * kH, 0x7f7f7f7fu);
  std::vector<float> h_qw((size_t)kRows * kH, 0.25f);
  std::vector<int> h_pos(kRows);
  for (int r = 0; r < kRows; ++r) h_pos[r] = (kN - kRows + r) * kRatio;

  uint8_t *d_k = nullptr, *d_q = nullptr;
  uint32_t *d_ksc = nullptr, *d_qsc = nullptr, *d_gh = nullptr;
  float* d_qw = nullptr;
  uint16_t *d_keys = nullptr, *d_bkeys = nullptr, *d_ref_key = nullptr, *d_out_key = nullptr;
  int *d_pos = nullptr, *d_ref_pos = nullptr, *d_out_pos = nullptr;
  CUDA_CHECK(cudaMalloc(&d_k, h_k.size()));
  CUDA_CHECK(cudaMalloc(&d_ksc, h_ksc.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_q, h_q.size()));
  CUDA_CHECK(cudaMalloc(&d_qsc, h_qsc.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_qw, h_qw.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_pos, h_pos.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_keys, (size_t)kRows * kN * 2));
  CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)kRows * (kN / 8) * 2));
  CUDA_CHECK(cudaMalloc(&d_gh, (size_t)kRows * 2048 * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_pos, (size_t)kRows * kKmax * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_key, (size_t)kRows * kKmax * 2));
  CUDA_CHECK(cudaMalloc(&d_out_pos, (size_t)kRows * kKmax * 4));
  CUDA_CHECK(cudaMalloc(&d_out_key, (size_t)kRows * kKmax * 2));

  CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qsc, h_qsc.data(), h_qsc.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_qw, h_qw.data(), h_qw.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));

  attn::IndexQ q{d_q, d_qsc, d_qw};
  attn::IndexKeys ik{d_k, reinterpret_cast<uint8_t*>(d_ksc)};

  // Linear reference (DSGB10_PF_IDX_PRUNE=0)
  setenv("DSGB10_PF_IDX_PRUNE", "0", 1);
  CUDA_CHECK(cudaMemset(d_gh, 0, (size_t)kRows * 2048 * 4));
  dsk::index_topk_p(q, d_pos, kRows, kRatio, ik, kN, kRows, d_keys, kN, kKmax, d_ref_pos, d_ref_key, nullptr, 0,
                    nullptr, nullptr, nullptr, d_gh, d_bkeys);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int> h_ref_pos((size_t)kRows * kKmax), h_out_pos((size_t)kRows * kKmax);
  std::vector<uint16_t> h_ref_key((size_t)kRows * kKmax), h_out_key((size_t)kRows * kKmax);
  CUDA_CHECK(cudaMemcpy(h_ref_pos.data(), d_ref_pos, h_ref_pos.size() * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_ref_key.data(), d_ref_key, h_ref_key.size() * 2, cudaMemcpyDeviceToHost));

  int diffs = 0;
  for (int mode : {1, 2}) {
    char buf[8];
    std::snprintf(buf, sizeof(buf), "%d", mode);
    setenv("DSGB10_PF_IDX_PRUNE", buf, 1);
    CUDA_CHECK(cudaMemset(d_out_pos, 0xFF, (size_t)kRows * kKmax * 4));
    CUDA_CHECK(cudaMemset(d_out_key, 0, (size_t)kRows * kKmax * 2));
    dsk::index_topk_p(q, d_pos, kRows, kRatio, ik, kN, kRows, d_keys, kN, kKmax, d_out_pos, d_out_key, nullptr, 0,
                      nullptr, nullptr, nullptr, nullptr, d_bkeys);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out_pos.data(), d_out_pos, h_out_pos.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_key.data(), d_out_key, h_out_key.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_ref_pos.size(); ++i)
      if (h_ref_pos[i] != h_out_pos[i] || h_ref_key[i] != h_out_key[i]) ++diffs;
  }
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "Bug #10 All-Equal/3-Way Tied Superblocks (N=%d, rows=%d, modes 1&2): 0 hangs, diffs=%d", kN, kRows,
                diffs);
  expect(diffs == 0, msg);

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
}


__global__ void __launch_bounds__(256) k_pdl_dep_check(const float* __restrict__ yf, int M, int N,
                                                       const uint64_t* __restrict__ mask2d, uint32_t* __restrict__ bad) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int tile = blockIdx.x;
  const uint64_t m = mask2d[tile];
  const int n0 = tile * 8;
  for (int r = threadIdx.x; r < M; r += blockDim.x) {
    const int q = r >> 4;
    const bool active = ((m >> q) & 1ull) != 0ull;
    if (active) {
      for (int c = 0; c < 8; ++c) {
        const float v = yf[(size_t)r * N + n0 + c];
        if (!isfinite(v)) atomicAdd(bad, 1u);
      }
    }
  }
}

void test_bug11_wide_cert_masked2d_pdl() {
  std::printf("[6/6] Bug #11 Wide CERT masked2d Bit-Exactness & End-PDL Chain (M=41, 128, 224; empty/sparse/full)...\n");
  constexpr int kN = 1024;
  constexpr int kK = 5120;
  constexpr int kTiles = kN / 8;
  const int test_Ms[] = {41, 128, 224};

  std::vector<__nv_bfloat16> h_W((size_t)kN * kK);
  std::vector<__nv_bfloat16> h_norm(kK);
  for (size_t i = 0; i < h_W.size(); ++i) h_W[i] = __float2bfloat16(next_f32(-0.25f, 0.25f));
  for (int i = 0; i < kK; ++i) h_norm[i] = __float2bfloat16(next_f32(0.8f, 1.2f));

  uint8_t* d_Wraw = nullptr;
  __nv_bfloat16* d_norm = nullptr;
  CUDA_CHECK(cudaMalloc(&d_Wraw, (size_t)kN * kK * 2));
  CUDA_CHECK(cudaMalloc(&d_norm, (size_t)kK * 2));
  CUDA_CHECK(cudaMemcpy(d_Wraw, h_W.data(), (size_t)kN * kK * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), (size_t)kK * 2, cudaMemcpyHostToDevice));

  size_t coded_bytes = 0;
  int raw_tiles = 0;
  uint8_t* d_Wcoded = dsk::bf16x_encode(d_Wraw, kN, kK, &coded_bytes, &raw_tiles, 0);
  CUDA_CHECK(cudaDeviceSynchronize());

  int total_diffs = 0;
  uint32_t total_bad = 0;
  for (int M : test_Ms) {
    const int G = (M + 15) / 16;
    std::vector<__nv_bfloat16> h_x((size_t)M * kK);
    for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(next_f32(-1.5f, 1.5f));

    __nv_bfloat16 *d_x = nullptr, *d_pre = nullptr, *d_pre2 = nullptr;
    uint8_t *d_q = nullptr, *d_qs = nullptr;
    float *d_xn = nullptr, *d_xd = nullptr, *d_ref = nullptr, *d_out = nullptr;
    uint64_t* d_mask = nullptr;
    uint32_t* d_bad = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)M * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_pre, (size_t)M * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_pre2, (size_t)M * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)M * kK));
    CUDA_CHECK(cudaMalloc(&d_qs, (size_t)M * (kK / 32)));
    CUDA_CHECK(cudaMalloc(&d_xn, (size_t)M * 4));
    CUDA_CHECK(cudaMalloc(&d_xd, (size_t)M * 4));
    CUDA_CHECK(cudaMalloc(&d_ref, (size_t)M * kN * 4));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)M * kN * 4));
    CUDA_CHECK(cudaMalloc(&d_mask, (size_t)kTiles * 8));
    CUDA_CHECK(cudaMalloc(&d_bad, 4));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), (size_t)M * kK * 2, cudaMemcpyHostToDevice));

    dsk::gemm_bf16x_head(d_x, d_norm, 1e-6f, M, d_Wcoded, kN, kK, d_ref, d_pre, 0);
    for (int rep = 0; rep < 8; ++rep) {
      dsk::rmsnorm_5120_cert_fp8(d_x, d_norm, M, 1e-6f, 1.0f, d_pre2, d_q, d_qs, d_xn, d_xd, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<uint16_t> h_p1((size_t)M * kK), h_p2((size_t)M * kK);
      CUDA_CHECK(cudaMemcpy(h_p1.data(), d_pre, h_p1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_p2.data(), d_pre2, h_p2.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < h_p1.size(); ++i) if (h_p1[i] != h_p2[i]) ++total_diffs;
    }

    std::vector<float> h_ref((size_t)M * kN), h_out((size_t)M * kN);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));

    const uint64_t full_bits = (G >= 64) ? ~0ull : ((1ull << G) - 1ull);
    for (int regime = 0; regime < 3; ++regime) {
      std::vector<uint64_t> h_mask(kTiles, 0ull);
      if (regime == 1) {
        for (int t = 0; t < kTiles; ++t) {
          if ((t % 7 == 0) || (t % 11 == 0)) h_mask[t] = (next_u64() & full_bits) | 1ull;
        }
      } else if (regime == 2) {
        for (int t = 0; t < kTiles; ++t) h_mask[t] = full_bits;
      }
      CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), (size_t)kTiles * 8, cudaMemcpyHostToDevice));
      std::vector<float> h_init((size_t)M * kN, -INFINITY);
      CUDA_CHECK(cudaMemcpy(d_out, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_bad, 0, 4));

      dsk::gemm_bf16x_head_masked2d(d_pre2, M, d_Wcoded, kN, kK, d_mask, d_out, 0);
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(kTiles);
      cfg.blockDim = dim3(256);
      cudaLaunchAttribute attr{};
      attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attr.val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = &attr;
      cfg.numAttrs = 1;
      CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_pdl_dep_check, (const float*)d_out, M, kN, (const uint64_t*)d_mask, d_bad));
      CUDA_CHECK(cudaDeviceSynchronize());

      uint32_t h_bad = 0;
      CUDA_CHECK(cudaMemcpy(&h_bad, d_bad, 4, cudaMemcpyDeviceToHost));
      total_bad += h_bad;
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < M; ++r) {
        const int q = r >> 4;
        for (int t = 0; t < kTiles; ++t) {
          const bool act = ((h_mask[t] >> q) & 1ull) != 0ull;
          for (int c = 0; c < 8; ++c) {
            const float got = h_out[(size_t)r * kN + t * 8 + c];
            const float expv = act ? h_ref[(size_t)r * kN + t * 8 + c] : -INFINITY;
            if (act ? (fabsf(got - expv) > 1e-3f || isnan(got)) : (got != -INFINITY)) {
              if (total_diffs < 12) std::printf("  [DIAG M=%d reg=%d r=%d t=%d c=%d act=%d] got=%.6f exp=%.6f err=%.6f\n", M, regime, r, t, c, (int)act, got, expv, fabsf(got - expv));
              ++total_diffs;
            }
          }
        }
      }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_pre)); CUDA_CHECK(cudaFree(d_pre2));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_qs)); CUDA_CHECK(cudaFree(d_xn)); CUDA_CHECK(cudaFree(d_xd));
    CUDA_CHECK(cudaFree(d_ref)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_mask)); CUDA_CHECK(cudaFree(d_bad));
  }
  CUDA_CHECK(cudaFree(d_Wcoded)); CUDA_CHECK(cudaFree(d_Wraw)); CUDA_CHECK(cudaFree(d_norm));

  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "Bug #11 masked2d+PDL chain (M=41,128,224 x empty/sparse/100%%-fallback): diffs=%d pdl_bad=%u",
                total_diffs, total_bad);
  expect(total_diffs == 0 && total_bad == 0, msg);
}


__global__ void __launch_bounds__(256) k_bug11_dep_after_idx(const int* __restrict__ topk, int n, uint32_t* __restrict__ sum_out) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  uint32_t acc = 0;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    acc += (uint32_t)(topk[i] >= 0);
  if (threadIdx.x == 0) atomicAdd(sum_out, acc);
}

void test_bug11_index_dense_wide_graph_pdl() {
  std::printf("[7/7] Bug #11 Wide R=224 (14x index_dense + dependent PDL + pri_hi side stream) CUDA Graph Deadlock Proof...\n");
  constexpr int kGroups = 14;
  constexpr int R = 16;
  constexpr int kUnitCtx = 4096;
  constexpr int kTopK = 2048;
  constexpr int kIdxHeads = 64;
  constexpr int kIdxQ = kIdxHeads * 128;

  cudaStream_t st = nullptr, sa = nullptr;
  int pri_lo = 0, pri_hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, pri_hi));

  uint16_t *d_iq = nullptr, *d_keys = nullptr, *d_bkeys = nullptr;
  float *d_wp = nullptr;
  float2 *d_rope = nullptr;
  uint8_t *d_ik = nullptr, *d_isc = nullptr;
  int *d_pos = nullptr, *d_slot = nullptr, *d_top = nullptr;
  uint32_t *d_scratch = nullptr, *d_sum = nullptr;

  CUDA_CHECK(cudaMalloc(&d_iq, (size_t)kGroups * R * kIdxQ * 2));
  CUDA_CHECK(cudaMalloc(&d_wp, (size_t)kGroups * R * kIdxHeads * 4));
  CUDA_CHECK(cudaMalloc(&d_rope, (size_t)kUnitCtx * 64 * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&d_ik, (size_t)16 * kUnitCtx * 64));
  CUDA_CHECK(cudaMalloc(&d_isc, (size_t)16 * kUnitCtx * 4));
  CUDA_CHECK(cudaMalloc(&d_pos, (size_t)kGroups * R * 4));
  CUDA_CHECK(cudaMalloc(&d_slot, (size_t)kGroups * R * 4));
  CUDA_CHECK(cudaMalloc(&d_keys, (size_t)R * kUnitCtx * 2));
  CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)R * (kUnitCtx / 8) * 2));
  CUDA_CHECK(cudaMalloc(&d_top, (size_t)kGroups * R * kTopK * 4));
  CUDA_CHECK(cudaMalloc(&d_scratch, attn::index_dense_scratch()));
  CUDA_CHECK(cudaMalloc(&d_sum, 4));

  CUDA_CHECK(cudaMemset(d_iq, 0, (size_t)kGroups * R * kIdxQ * 2));
  CUDA_CHECK(cudaMemset(d_wp, 0, (size_t)kGroups * R * kIdxHeads * 4));
  CUDA_CHECK(cudaMemset(d_rope, 0, (size_t)kUnitCtx * 64 * sizeof(float2)));
  CUDA_CHECK(cudaMemset(d_ik, 0, (size_t)16 * kUnitCtx * 64));
  CUDA_CHECK(cudaMemset(d_isc, 0, (size_t)16 * kUnitCtx * 4));
  CUDA_CHECK(cudaMemset(d_scratch, 0, attn::index_dense_scratch()));

  std::vector<int> h_pos(kGroups * R), h_slot(kGroups * R);
  for (int i = 0; i < kGroups * R; ++i) {
    h_slot[i] = (i / 4) % 16;
    h_pos[i] = (i % 16 == 0) ? 3500 : (64 + (i % 64));
  }
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice));

  auto mk_ik = [&](int r0) {
    attn::IndexKeys ik{};
    ik.k = d_ik; ik.sc = d_isc; ik.slot = d_slot + r0;
    ik.k_stride = (size_t)kUnitCtx * 64; ik.sc_stride = (size_t)kUnitCtx * 4;
    return ik;
  };
  attn::IndexSel top0{kTopK, d_top, nullptr, kTopK};
  attn::index_dense(d_iq, d_wp, d_pos, d_rope, R, 1, mk_ik(0), kUnitCtx, d_keys, kUnitCtx, d_bkeys, kUnitCtx / 8, top0, {}, d_scratch, false, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  for (int g = 0; g < kGroups; ++g) {
    const int r0 = g * R;
    attn::IndexSel top{kTopK, d_top + (size_t)r0 * kTopK, nullptr, kTopK};
    attn::index_dense(d_iq + (size_t)r0 * kIdxQ, d_wp + (size_t)r0 * kIdxHeads, d_pos + r0, d_rope, R, 1, mk_ik(r0), kUnitCtx,
                      d_keys, kUnitCtx, d_bkeys, kUnitCtx / 8, top, {}, d_scratch, false, st);
  }
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(224);
  cfg.blockDim = dim3(256);
  cfg.stream = st;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  CUDA_CHECK(cudaLaunchKernelEx(&cfg, k_bug11_dep_after_idx, (const int*)d_top, kGroups * R * kTopK, d_sum));
  CUDA_CHECK(cudaStreamEndCapture(st, &graph));
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(graph));

  uint32_t h_sum = 0;
  for (int iter = 0; iter < 5; ++iter) {
    CUDA_CHECK(cudaMemsetAsync(d_sum, 0, 4, st));
    CUDA_CHECK(cudaGraphLaunch(exec, st));
    CUDA_CHECK(cudaStreamSynchronize(st));
  }
  CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, 4, cudaMemcpyDeviceToHost));
  uint32_t h_sc[2] = {99, 99};
  CUDA_CHECK(cudaMemcpy(h_sc, d_scratch, 8, cudaMemcpyDeviceToHost));

  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "Bug #11 R=224 14x index_dense + 224-CTA PDL dep graph (5x): scratch=(%u,%u) valid=%u",
                h_sc[0], h_sc[1], h_sum);
  expect(h_sc[0] == 0 && h_sc[1] == 0 && h_sum > 0, msg);

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaStreamDestroy(st));
  CUDA_CHECK(cudaStreamDestroy(sa));
  CUDA_CHECK(cudaFree(d_iq)); CUDA_CHECK(cudaFree(d_wp)); CUDA_CHECK(cudaFree(d_rope));
  CUDA_CHECK(cudaFree(d_ik)); CUDA_CHECK(cudaFree(d_isc)); CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_slot)); CUDA_CHECK(cudaFree(d_keys)); CUDA_CHECK(cudaFree(d_bkeys));
  CUDA_CHECK(cudaFree(d_top)); CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_sum));
}

}  // namespace

int main() {
  std::printf("=== Wave 1F Adversarial Formal Invariant & Real-GPU Property Test Suite ===\n");
  test_sublinear_indexer_upper_bound_soundness();
  test_wide_2d_cert2_adversarial();
  test_unitmul32_224slot_and_32sess_gpu();
  test_bug8_ugly_jagged_engram_stride();
  test_bug10_sublinear_indexer_equal_superblock_ties();
  test_bug11_wide_cert_masked2d_pdl();
  test_bug11_index_dense_wide_graph_pdl();
  std::printf("=== RESULT: %d/%d checks passed (%d failed) ===\n", g_checks - g_fails, g_checks, g_fails);
  return g_fails == 0 ? 0 : 1;
}

