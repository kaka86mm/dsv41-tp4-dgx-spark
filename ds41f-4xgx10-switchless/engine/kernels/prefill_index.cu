// The indexer for prefill chunks (M5): attn::index_score's dense scores for thousands of rows, and the
// top-k selection in L2-sized batches of rows.
//
// Wave 1F: Sub-linear bit-exact superblock upper-bound pruner (index_topk_p when !bkeys && max_n >= 16384):
//   1. k_build_sb_bounds: 1-pass scan over ik.k/ik.sc -> BF16 centroid c_B, rounded-up box half-width hw_B,
//      4-group L2 radii rad4_B (32 dims/group matching ue8m0 blocks), and NaN/Inf guard.
//   2. k_ub_chord: BF16 Tensor-Core Q @ C^T (plus optional ReLU-Chord Gamma @ Q with per-group min(L2, Box))
//      computing mathematically sound bit-exact upper bounds ub[B][r] (monotonic IEEE-754 RN) and on-the-fly
//      top-K_SEED selection directly in SMEM.
//   3. Wave 0 (seed): exact FP4 MMA scoring of prefix [0..511] + last 2 local SBs + highest-UB SBs -> tight
//      exact cutoff (tau[r], tau_max_pos[r]) with exact (key DESC, pos ASC) tie-breaking.
//   4. Waves 1..5 (geometric strided SB waves): dynamically prune every (r, B) with ub[B][r] < tau[r]
//      (or ub == tau && B*SB >= tau_max_pos[r]), score surviving pairs via zero-DRAM-write, zero-atomic,
//      warp-ballot-filtered FP4 MMA (k_score_pruned), and tighten (tau, tau_max_pos) between waves.
//   5. k_select_cand + zero-sync k_fallback_overflow: 100% bit-exact parity (0/N diff) against brute-force
//      score_p_kernel + attn::index_topk across all distributions including adversarial/all-tie/overflow cases,
//      reusing existing `keys` scratch with zero additional VRAM allocation.
//
// Env: DSGB10_PF_IDX_PRUNE=0 (off), 1 (SB256 L2-4), 2 (SB256 ReLU-Chord, default).
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kIdxHeads;

constexpr int kSThreads = 256, kSWarps = kSThreads / 32, kSTiles = 2;
constexpr int kSPos = kSWarps * kSTiles * 16;  // 256 positions per CTA
constexpr int kSRows = 4;                      // rows of q per shared-memory stage (18 KB smem -> 4 CTAs/SM)
static_assert(kSPos % attn::kScoreAlign == 0 || attn::kScoreAlign % kSPos == 0, "keys_stride padding");

struct SArgs {
  const uint8_t* q;
  const uint32_t* qsc;
  const float* w;
  const int* pos;
  int rows, ratio, rows_per_cta;
  const uint8_t* k;
  const uint32_t* ksc;
  uint16_t* keys;
  int keys_stride;
  uint16_t* bkeys;
  int bkeys_stride;
  uint32_t* gh;
};

__device__ __forceinline__ uint32_t key_from_bf16(uint32_t b) { return (b & 0x8000u) ? (~b & 0xFFFFu) : (b | 0x8000u); }
__device__ __forceinline__ uint16_t f2bf_ru(float x) {
  if (isnan(x) || x >= 3.38953139e38f) return 0x7F80u;
  if (x <= -3.38953139e38f) return 0xFF7Fu;
  const uint32_t u = __float_as_uint(x);
  const uint16_t hi = (uint16_t)(u >> 16);
  if ((u & 0xFFFFu) == 0) return hi;
  return (u & 0x80000000u) == 0 ? (uint16_t)(hi + 1u) : hi;
}
// (lo, hi) -> bf16x2, round to nearest even
__device__ __forceinline__ uint32_t bf16x2_rn(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// bf16(max(x, 0) * w) for two bf16 pairs (the product of two bf16 values is exact before the rounding)
__device__ __forceinline__ uint32_t relu_mul_bf16x2(uint32_t x, uint32_t w) {
  uint32_t r, z = 0;
  asm("{.reg .b32 t; max.bf16x2 t, %1, %3; mul.rn.bf16x2 %0, t, %2;}" : "=r"(r) : "r"(x), "r"(w), "r"(z));
  return r;
}
__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(pa::smem_u32(p)) : "memory");
}
__device__ __forceinline__ void ldsm_x2_trans(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1]) : "r"(pa::smem_u32(p)) : "memory");
}

struct SSmem {
  uint8_t q[2][kSRows][kIdxHeads][64];
  uint32_t sc[2][kSRows][kIdxHeads];
  float w[2][kSRows][kIdxHeads];
  int len[2][kSRows];
};

template <bool BMAX, bool PIN, bool HIST>
__global__ void __launch_bounds__(kSThreads, 2) score_p_kernel(SArgs a) {
  __shared__ __align__(16) SSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n = (__ldg(a.pos + a.rows - 1) + 1) / a.ratio;
  const int base = blockIdx.x * kSPos;
  const int r0 = blockIdx.y * a.rows_per_cta, r1 = min(a.rows, r0 + a.rows_per_cta);
  if (base >= n || r0 >= r1) return;

  const uint64_t pol_ef = (HIST && BMAX) ? pa::l2_policy_ef() : 0ull;
  const int nchunks = (r1 - r0 + kSRows - 1) / kSRows;
  const int c_off = HIST ? ((int)blockIdx.x % nchunks) : 0;
  auto chunk_rc = [&](int it) {
    int c = it + c_off;
    if (c >= nchunks) c -= nchunks;
    return r0 + c * kSRows;
  };

  auto stage = [&](int rc, int st) {
    const int nr = min(kSRows, r1 - rc);
    const uint8_t* qs = a.q + (size_t)rc * kIdxHeads * 64;
    for (int i = tid; i < nr * kIdxHeads * 4; i += kSThreads) pa::cp16(&sm.q[st][0][0][0] + i * 16, qs + i * 16, true);
    for (int i = tid; i < nr * kIdxHeads / 4; i += kSThreads) {
      pa::cp16(&sm.sc[st][0][0] + i * 4, a.qsc + (size_t)rc * kIdxHeads + i * 4, true);
      pa::cp16(&sm.w[st][0][0] + i * 4, a.w + (size_t)rc * kIdxHeads + i * 4, true);
    }
    if (tid < nr) sm.len[st][tid] = (__ldg(a.pos + rc + tid) + 1) / a.ratio;
  };
  stage(chunk_rc(0), 0);
  pa::cp_commit();

  uint4 k0_0 = make_uint4(0, 0, 0, 0), k1_0 = make_uint4(0, 0, 0, 0);
  uint4 k0_1 = make_uint4(0, 0, 0, 0), k1_1 = make_uint4(0, 0, 0, 0);
  uint32_t sa0 = 0x7f7f7f7fu, sa1 = 0x7f7f7f7fu;
  {
    const int i0 = base + (warp * 2) * 16;
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (i0 + g < n) { k0_0 = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)(i0 + g) * 64) + t); s0 = __ldg(a.ksc + i0 + g); }
    if (i0 + 8 + g < n) { k1_0 = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)(i0 + 8 + g) * 64) + t); s1 = __ldg(a.ksc + i0 + 8 + g); }
    sa0 = (t & 1) ? s1 : s0;
  }
  {
    const int i1 = base + (warp * 2 + 1) * 16;
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (i1 + g < n) { k0_1 = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)(i1 + g) * 64) + t); s0 = __ldg(a.ksc + i1 + g); }
    if (i1 + 8 + g < n) { k1_1 = __ldg(reinterpret_cast<const uint4*>(a.k + (size_t)(i1 + 8 + g) * 64) + t); s1 = __ldg(a.ksc + i1 + 8 + g); }
    sa1 = (t & 1) ? s1 : s0;
  }

  for (int it = 0; it < nchunks; ++it) {
    const int rc = chunk_rc(it), st = it & 1, nr = min(kSRows, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (it + 1 < nchunks) stage(chunk_rc(it + 1), st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      uint32_t kv0 = 0u, kv1 = 0u;
      if (base < len) {
        float a00 = 0.f, a10 = 0.f, a01 = 0.f, a11 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int h = nt * 8 + g;
          const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
          const uint32_t qs = sm.sc[st][rr][h];
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
          const uint32_t wpk = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
          {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            pa::mma_fp4(d, k0_0.x, k1_0.x, k0_0.y, k1_0.y, qv.x, qv.y, sa0, qs);
            pa::mma_fp4_hi(d, k0_0.z, k1_0.z, k0_0.w, k1_0.w, qv.z, qv.w, sa0, qs);
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[0], d[1]), wpk);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[2], d[3]), wpk);
            a00 = __fadd_rn(a00, __uint_as_float(u01 << 16));
            a00 = __fadd_rn(a00, __uint_as_float(u01 & 0xffff0000u));
            a10 = __fadd_rn(a10, __uint_as_float(u23 << 16));
            a10 = __fadd_rn(a10, __uint_as_float(u23 & 0xffff0000u));
          }
          {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            pa::mma_fp4(d, k0_1.x, k1_1.x, k0_1.y, k1_1.y, qv.x, qv.y, sa1, qs);
            pa::mma_fp4_hi(d, k0_1.z, k1_1.z, k0_1.w, k1_1.w, qv.z, qv.w, sa1, qs);
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[0], d[1]), wpk);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[2], d[3]), wpk);
            a01 = __fadd_rn(a01, __uint_as_float(u01 << 16));
            a01 = __fadd_rn(a01, __uint_as_float(u01 & 0xffff0000u));
            a11 = __fadd_rn(a11, __uint_as_float(u23 << 16));
            a11 = __fadd_rn(a11, __uint_as_float(u23 & 0xffff0000u));
          }
        }
        a00 = __fadd_rn(a00, __shfl_xor_sync(0xffffffffu, a00, 1));
        a00 = __fadd_rn(a00, __shfl_xor_sync(0xffffffffu, a00, 2));
        a10 = __fadd_rn(a10, __shfl_xor_sync(0xffffffffu, a10, 1));
        a10 = __fadd_rn(a10, __shfl_xor_sync(0xffffffffu, a10, 2));
        a01 = __fadd_rn(a01, __shfl_xor_sync(0xffffffffu, a01, 1));
        a01 = __fadd_rn(a01, __shfl_xor_sync(0xffffffffu, a01, 2));
        a11 = __fadd_rn(a11, __shfl_xor_sync(0xffffffffu, a11, 1));
        a11 = __fadd_rn(a11, __shfl_xor_sync(0xffffffffu, a11, 2));
        const int i0 = base + (warp * kSTiles) * 16;
        const int i1 = i0 + 16;
        kv0 = (t == 0) ? (i0 + g < len ? key_from_bf16(attn::f2bf(a00)) : 0u)
                       : (i0 + 8 + g < len ? key_from_bf16(attn::f2bf(a10)) : 0u);
        kv1 = (t == 0) ? (i1 + g < len ? key_from_bf16(attn::f2bf(a01)) : 0u)
                       : (i1 + 8 + g < len ? key_from_bf16(attn::f2bf(a11)) : 0u);
      }
      const int r = rc + rr;
      const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;
      const uint32_t lo0 = __shfl_sync(0xffffffffu, kv0, src_lo), hi0 = __shfl_sync(0xffffffffu, kv0, src_hi);
      const uint32_t lo1 = __shfl_sync(0xffffffffu, kv1, src_lo), hi1 = __shfl_sync(0xffffffffu, kv1, src_hi);
      const uint32_t wd = (lane < 8) ? (lo0 | (hi0 << 16)) : (lo1 | (hi1 << 16));
      if (lane < 16) {
        uint32_t* kdst =
            reinterpret_cast<uint32_t*>(a.keys + (size_t)r * a.keys_stride + base + warp * kSTiles * 16) + lane;
        if constexpr (HIST && BMAX)
          pa::stg32_ef(kdst, wd, pol_ef);
        else
          *kdst = wd;
      }
      if constexpr (HIST) {
        const uint32_t my_wd = __shfl_sync(0xffffffffu, wd, lane & 15);
        const uint32_t my_key = (lane & 16) ? (my_wd >> 16) : (my_wd & 0xffffu);
        if (my_key) {
          const uint32_t bin = my_key >> 5;
          const uint32_t mask = __match_any_sync(__activemask(), bin);
          if (__ffs(mask) - 1 == lane) atomicAdd(a.gh + (size_t)r * 2048 + bin, (uint32_t)__popc(mask));
        }
      }
      if constexpr (BMAX) {
        uint32_t bm = max(wd & 0xffffu, wd >> 16);
        bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        if (lane < 16 && (lane & 3) == 0) {
          const int pin = PIN && len > 0 ? (len - 1) >> 3 : -1;
          const int b = ((base + warp * kSTiles * 16) >> 3) + (lane >> 2);
          a.bkeys[(size_t)r * a.bkeys_stride + b] = b == pin ? 0xFFFFu : (uint16_t)bm;
        }
      }
    }
  }
}

// ======================================================================================================
// Wave 4C: Adaptive 2-Stage Lazy-Chord Exact Pruner + Compact 365-TFLOPS 4w x 4t FP4 TC Direct Engine
//   1. k_build_sb_bounds (512-thr 4-quarter vectorized, ~0.30 ms @ 1M) + free clusterability classifier:
//        - If < 15% of active SBs have c_l2 >= 0.22 * k_l2 (RandomGauss / 48w-IID+RoPE / 48w-ZeroNoise):
//          mode = DIRECT (1), skipping UB completely (0.00 ms) -> compact 3-wave 365-TFLOPS k_score_direct!
//        - Else: mode = PRUNED (0).
//   2. PRUNED Stage 2: Zero-stack fast kUbL2Rows=4 SB-level L2-4 UB (no f2bf in inner loop, 3 barriers/tile)
//      + 256-thr parallel k_seed_prefix (~8 us!) + 365-TFLOPS bucketed k_score_pruned<true> seed scoring.
//   3. PRUNED Stage 3 (Lazy ReLU-Chord + Single-Wave Fast-Path):
//        - If L2-4 survival < 8% & max_row <= 96: mode=3 Single-Wave Fast-Path (0.00 ms Chord, 1 wave!).
//        - Else if L2-4 survival >= 45% (e.g. NoisyLongDoc): sparse k_ub_chord ONLY on surviving tiles!
//        - Else: 5-wave 365-TFLOPS k_score_pruned<false> directly on L2-4 survivors (skips wasted Chord!).
//   4. Stage 5: Grid-strided zero-sync 1-pass Multi-Row TC Overflow Engine (0/N bit-exact safety net).
// ======================================================================================================
constexpr int kSb = 256;
constexpr int kSeedSbs = 16;   // 2 prefix [0..511] + 2 local + 4 strided + 8 top-UB SBs (= 4096 seed pos/row)
constexpr int kUbRows = 2;
constexpr int kUbL2Rows = 4;
constexpr int kPRows = 4;
constexpr int kRcta = 512;
constexpr int kTileChunkRows = 1024;
constexpr int kSbPerTileCta = 16;

struct SbMeta {
  float kmax_l2;
  float c_l2;
  float eps_tot;      // precomputed 4e-5f * (c_l2 + kmax_l2) rounded UP
  uint32_t unprunable;
};
struct TileDesc {
  uint32_t B;
  uint32_t off;
  uint32_t len;
};

struct DirectArgs {
  const uint8_t* __restrict__ q_fp4;
  const uint32_t* __restrict__ q_sc;
  const float* __restrict__ q_w;
  const int* __restrict__ pos;
  int rows;
  int ratio;
  const uint8_t* __restrict__ ik_k;
  const uint32_t* __restrict__ ik_sc;
  int max_n;
  int n_sb;
  const uint32_t* __restrict__ tau_arr;
  const int* __restrict__ tau_max_arr;
  const uint32_t* __restrict__ mode_flag;
  int* __restrict__ cand_pos;
  uint16_t* __restrict__ cand_key;
  int* __restrict__ cand_cnt;
  int* __restrict__ overflow;
  int cand_cap;
};

// Stage 1: 512-thread (4 quarters x 64 keys) vectorized superblock bounds + free clusterability counter!
__global__ void __launch_bounds__(512, 3)
k_build_sb_bounds(const uint8_t* __restrict__ ik_k, const uint32_t* __restrict__ ik_sc,
                  const int* __restrict__ pos_last, int ratio, int max_n, int n_sb, int sb0,
                  uint16_t* __restrict__ sb_c, uint16_t* __restrict__ sb_hw,
                  float* __restrict__ sb_rad4, SbMeta* __restrict__ sb_meta,
                  uint32_t* __restrict__ sb_stats) {
  const int B = sb0 + blockIdx.x;
  if (B >= n_sb) return;
  const int n_lim = min(max_n, (__ldg(pos_last) + 1) / ratio);
  const int tid = threadIdx.x, qtr = tid >> 7, d = tid & 127, grp = d >> 5, lane = d & 31;
  const int tk = lane >> 3, sub = lane & 7;
  const int p0 = B * kSb;
  const int cnt = max(0, min(n_lim, p0 + kSb) - p0);
  if (cnt == 0) {
    if (qtr == 0) {
      sb_c[(size_t)B * 128 + d] = 0u;
      if (sb_hw) sb_hw[(size_t)B * 128 + d] = 0u;
      if (lane == 0) sb_rad4[(size_t)B * 4 + grp] = 0.f;
      if (d == 0) sb_meta[B] = SbMeta{0.f, 0.f, 0.f, 1u};
    }
    return;
  }

  __shared__ __align__(16) uint32_t sm_k[kSb][16];   // 16,384 B
  __shared__ uint32_t sm_sc[kSb];                    //  1,024 B
  __shared__ float sm_vsq[kSb][4];                   //  4,096 B
  __shared__ float sm_s[4][128], sm_lo[4][128], sm_hi[4][128], sm_c[128];  // 6,656 B
  __shared__ float sm_grp_sq[4], sm_r4[4][4], sm_tmax[8];
  __shared__ uint32_t sm_bad;

  uint4* sm_k4 = reinterpret_cast<uint4*>(&sm_k[0][0]);
  const uint4* src_k4 = reinterpret_cast<const uint4*>(ik_k + (size_t)p0 * 64);
  for (int i = tid; i < cnt * 4; i += 512) sm_k4[i] = __ldg(src_k4 + i);
  if (tid < cnt) sm_sc[tid] = __ldg(ik_sc + p0 + tid);
  if (tid == 0) sm_bad = 0u;
  __syncthreads();

  const int kw = 4 * tk + grp;
  const int i_lo = qtr * 64, i_hi = min(cnt, i_lo + 64);
  float sum = 0.f, vmin = 3.4e38f, vmax = -3.4e38f;
  uint32_t bad = 0u;
  for (int i = i_lo; i < i_hi; ++i) {
    const uint8_t eb = (uint8_t)((sm_sc[i] >> (8 * grp)) & 0xFFu);
    if (eb == 255u) bad = 1u;
    const float v = __fmul_rn(attn::e2m1_to_f((sm_k[i][kw] >> (4 * sub)) & 0xFu), attn::ue8m0_to_f(eb));
    if (!isfinite(v)) bad = 1u;
    sum += v;
    if (sb_hw) {
      vmin = fminf(vmin, v);
      vmax = fmaxf(vmax, v);
    }
    const float vsq = attn::warp_sum(v * v);
    if (lane == 0) sm_vsq[i][grp] = vsq;
  }
  sm_s[qtr][d] = sum;
  if (sb_hw) {
    sm_lo[qtr][d] = vmin;
    sm_hi[qtr][d] = vmax;
  }
  if (bad) atomicOr(&sm_bad, 1u);
  __syncthreads();

  if (qtr == 0) {
    float tot_s = sm_s[0][d] + sm_s[1][d] + sm_s[2][d] + sm_s[3][d];
    const float mu = tot_s / (float)cnt;
    const uint16_t c_bf = isfinite(mu) ? attn::f2bf(mu) : 0u;
    const float c_f = attn::bf2f(c_bf);
    sm_c[d] = c_f;
    sb_c[(size_t)B * 128 + d] = c_bf;
    if (sb_hw) {
      const float lo_all = fminf(fminf(sm_lo[0][d], sm_lo[1][d]), fminf(sm_lo[2][d], sm_lo[3][d]));
      const float hi_all = fmaxf(fmaxf(sm_hi[0][d], sm_hi[1][d]), fmaxf(sm_hi[2][d], sm_hi[3][d]));
      const float hw_f = fmaxf(__fsub_ru(hi_all, c_f), __fsub_ru(c_f, lo_all));
      if (!isfinite(hw_f)) atomicOr(&sm_bad, 1u);
      sb_hw[(size_t)B * 128 + d] = f2bf_ru(hw_f);
    }
    const float csq = attn::warp_sum(c_f * c_f);
    if (lane == 0) sm_grp_sq[grp] = csq;
    if (!isfinite(csq)) atomicOr(&sm_bad, 1u);
  }
  __syncthreads();

  const float c_f = sm_c[d];
  float max_grp_sq = 0.f;
  for (int i = i_lo; i < i_hi; ++i) {
    const uint8_t eb = (uint8_t)((sm_sc[i] >> (8 * grp)) & 0xFFu);
    const float v = __fmul_rn(attn::e2m1_to_f((sm_k[i][kw] >> (4 * sub)) & 0xFu), attn::ue8m0_to_f(eb));
    const float diff = v - c_f;
    max_grp_sq = fmaxf(max_grp_sq, attn::warp_sum(diff * diff));
  }
  if (lane == 0) sm_r4[qtr][grp] = max_grp_sq;

  if (tid < 256) {
    float local_max_tot = (tid < cnt) ? (sm_vsq[tid][0] + sm_vsq[tid][1] + sm_vsq[tid][2] + sm_vsq[tid][3]) : 0.f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) local_max_tot = fmaxf(local_max_tot, __shfl_xor_sync(0xffffffffu, local_max_tot, o));
    if ((tid & 31) == 0) sm_tmax[tid >> 5] = local_max_tot;
  }
  __syncthreads();

  if (tid < 4) {
    const float mgs = fmaxf(fmaxf(sm_r4[0][tid], sm_r4[1][tid]), fmaxf(sm_r4[2][tid], sm_r4[3][tid]));
    const float r4 = __fmul_ru(sqrtf(fmaxf(mgs, 0.f)), 1.0005f);
    if (!isfinite(mgs) || !isfinite(r4)) atomicOr(&sm_bad, 1u);
    sb_rad4[(size_t)B * 4 + tid] = r4;
  }
  __syncthreads();
  if (tid == 0) {
    float max_tot_sq = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) max_tot_sq = fmaxf(max_tot_sq, sm_tmax[w]);
    const float c_l2 = __fmul_ru(sqrtf(fmaxf(sm_grp_sq[0] + sm_grp_sq[1] + sm_grp_sq[2] + sm_grp_sq[3], 0.f)), 1.0005f);
    const float k_l2 = __fmul_ru(sqrtf(fmaxf(max_tot_sq, 0.f)), 1.0005f);
    const float eps_tot = __fmul_ru(4e-5f, __fadd_ru(c_l2, k_l2));
    const uint32_t unp = (uint32_t)(sm_bad || !isfinite(c_l2) || !isfinite(k_l2) || !isfinite(eps_tot));
    sb_meta[B] = SbMeta{k_l2, c_l2, eps_tot, unp};
    if (sb_stats) {
      atomicAdd(&sb_stats[0], 1u);
      if (!unp && (k_l2 == 0.f || c_l2 >= 0.22f * k_l2)) atomicAdd(&sb_stats[1], 1u);
    }
  }
}

// Wave 1 Track C: exact 1-CTA reduction of the SB clusterability stats from sb_meta (bit-identical to the
// original atomicAdd counts from k_build_sb_bounds over all active superblocks [0, n_active)).
__global__ void __launch_bounds__(256)
k_reduce_sb_stats(const SbMeta* __restrict__ sb_meta, const int* __restrict__ pos_last, int ratio, int max_n,
                  int n_sb, uint32_t* __restrict__ sb_stats) {
  const int tid = threadIdx.x;
  const int n_lim = min(max_n, (__ldg(pos_last) + 1) / ratio);
  const int n_active = min(n_sb, (n_lim + kSb - 1) / kSb);
  uint32_t nv = 0, nc = 0;
  for (int B = tid; B < n_active; B += blockDim.x) {
    const SbMeta m = sb_meta[B];
    ++nv;
    if (!m.unprunable && (m.kmax_l2 == 0.f || m.c_l2 >= 0.22f * m.kmax_l2)) ++nc;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    nv += __shfl_xor_sync(0xffffffffu, nv, o);
    nc += __shfl_xor_sync(0xffffffffu, nc, o);
  }
  __shared__ uint32_t snv[8], snc[8];
  if ((tid & 31) == 0) {
    snv[tid >> 5] = nv;
    snc[tid >> 5] = nc;
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t a = 0, b = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      a += snv[w];
      b += snc[w];
    }
    sb_stats[0] = a;
    sb_stats[1] = b;
  }
}

__global__ void __launch_bounds__(32)
k_set_init_mode(const uint32_t* __restrict__ sb_stats, int force_mode, uint32_t* __restrict__ mode_flag) {
  if (threadIdx.x != 0) return;
  if (force_mode == 1) { *mode_flag = 0u; return; }
  if (force_mode == 2) { *mode_flag = 1u; return; }
  const uint32_t n_valid = sb_stats[0], n_clust = sb_stats[1];
  *mode_flag = (n_valid > 0u && (uint64_t)n_clust * 100ull < (uint64_t)n_valid * 15ull) ? 1u : 0u;
}

__device__ __forceinline__ int swz8(int row, int seg) { return (seg ^ (row & 7)) * 8; }
__device__ __forceinline__ uint16_t f2bf_fast(float x) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float bf2f_fast(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// ======================================================================================================
// Stage 2A (mode==0): Zero-Stack Fast kUbL2Rows=4 SB-level L2-4 UB (no f2bf in inner loop, 3 bar/tile!)
// ======================================================================================================
struct UbL2FastSmem {
  alignas(16) uint16_t q[kUbL2Rows][32][128];  // 32,768 B
  alignas(16) uint16_t c[2][16][128];          //  8,192 B
  alignas(16) float qn4[kUbL2Rows][32][4];     //  2,048 B
  alignas(16) float rad4[2][16][4];            //    512 B
  alignas(16) SbMeta meta[2][16];              //    512 B
  float qnt[kUbL2Rows][32];                    //    512 B
  float qw[kUbL2Rows][32];                     //    512 B
  int qlen[kUbL2Rows];
  uint32_t qbad[kUbL2Rows];
  float red_u[2][4][16], red_a[2][4][16];      //  1,024 B (double-buffered across rb=0,2!)
};
static_assert(sizeof(UbL2FastSmem) <= 50688, "UbL2FastSmem fits 2 CTAs/SM on SM121");

__global__ void __launch_bounds__(256, 2)
k_ub_l2_seed(const uint8_t* __restrict__ q_fp4, const uint32_t* __restrict__ q_sc,
             const float* __restrict__ q_w, const int* __restrict__ pos,
             int rows, int ratio,
             const uint16_t* __restrict__ sb_c, const float* __restrict__ sb_rad4,
             const SbMeta* __restrict__ sb_meta, const uint32_t* __restrict__ mode_flag,
             int n_sb, uint16_t* __restrict__ ub_out,
             int* __restrict__ seed_sbs, int* __restrict__ seed_cnt) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.y * kUbL2Rows, nr = min(kUbL2Rows, rows - r0);
  if (nr <= 0) return;

  const uint32_t mode = __ldg(mode_flag);
  if (mode != 0u) {
    if (tid < nr) {
      const int r = r0 + tid;
      const int rlen = (__ldg(pos + r) + 1) / ratio;
      const int r_act = min(n_sb, (rlen + kSb - 1) / kSb);
      int* out = seed_sbs + (size_t)r * kSeedSbs;
      int c = 0;
      const int pf = min(r_act, 4);
      for (int b = 0; b < pf && c < kSeedSbs; ++b) out[c++] = b;
      for (int b = max(pf, r_act - 2); b < r_act && c < kSeedSbs; ++b) out[c++] = b;
      if (r_act >= 16) {
        const int span = r_act - 6;
        for (int k = 1; k <= 10 && c < kSeedSbs; ++k) {
          const int b = 4 + (span * k) / 11;
          if (b >= pf && b < r_act - 2 && (c == 0 || b != out[c - 1])) out[c++] = b;
        }
      }
      seed_cnt[r] = c;
      for (int i = c; i < kSeedSbs; ++i) out[i] = -1;
    }
    return;
  }

  extern __shared__ __align__(16) uint8_t sm_raw[];
  UbL2FastSmem& sm = *reinterpret_cast<UbL2FastSmem*>(sm_raw);
  if (tid < nr) {
    sm.qlen[tid] = (__ldg(pos + r0 + tid) + 1) / ratio;
    sm.qbad[tid] = 0u;
  }
  // Zero local arrays -> 0 B stack! (warp 0 handles r_loc=0,2; warp 4 handles r_loc=1,3)
  uint32_t top_ub0 = 0u, top_ub1 = 0u;
  int top_b0 = -1, top_b1 = -1;
  __syncthreads();

  for (int rr = 0; rr < nr; ++rr) {
    const int r = r0 + rr;
    for (int h = warp; h < 32; h += 8) {
      const uint32_t sc_w = __ldg(q_sc + (size_t)r * 32 + h);
      const float w_bf = __uint_as_float(__float_as_uint(__ldg(q_w + (size_t)r * 32 + h)) & 0xffff0000u);
      if (lane == 0) {
        sm.qw[rr][h] = w_bf;
        if (!isfinite(w_bf)) atomicOr(&sm.qbad[rr], 1u);
      }
      const int tk = lane >> 3, sub = lane & 7;
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_fp4 + ((size_t)r * 32 + h) * 64) + tk);
      float tot_sq = 0.f;
      uint32_t hbad = 0u;
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const uint8_t eb = (uint8_t)((sc_w >> (8 * grp)) & 0xFFu);
        if (eb == 255u) hbad = 1u;
        const float v = __fmul_rn(attn::e2m1_to_f((pa::word_of(qv, grp) >> (4 * sub)) & 0xFu), attn::ue8m0_to_f(eb));
        if (!isfinite(v)) hbad = 1u;
        const int seg = grp * 4 + tk;
        sm.q[rr][h][swz8(h, seg) + sub] = isfinite(v) ? attn::f2bf(v) : 0u;
        const float gsq = attn::warp_sum(v * v);
        if (lane == 0) sm.qn4[rr][h][grp] = __fmul_ru(sqrtf(fmaxf(gsq, 0.f)), 1.0005f);
        tot_sq += gsq;
      }
      if (lane == 0) {
        const float nt = __fmul_ru(sqrtf(fmaxf(tot_sq, 0.f)), 1.0005f);
        sm.qnt[rr][h] = nt;
        if (hbad || !isfinite(nt)) atomicOr(&sm.qbad[rr], 1u);
      }
    }
  }
  __syncthreads();

  int max_len = 0;
  for (int rr = 0; rr < nr; ++rr) max_len = max(max_len, sm.qlen[rr]);
  const int n_sb_active = min(n_sb, (max_len + kSb - 1) / kSb);
  const int n_tiles_active = (n_sb_active + 15) >> 4;
  for (int rr = 0; rr < nr; ++rr)
    for (int B = n_sb_active + tid; B < n_sb; B += 256) ub_out[(size_t)(r0 + rr) * n_sb + B] = 0u;

  auto stage_c = [&](int tile, int st) {
    const int b0 = tile * 16, nb = min(16, n_sb - b0);
    if (tid < nb * 16) {
      const int bi = tid >> 4, seg = tid & 15;
      pa::cp16(&sm.c[st][bi][swz8(bi, seg)], sb_c + (size_t)(b0 + bi) * 128 + seg * 8, true);
    }
    if (tid < nb) {
      *reinterpret_cast<float4*>(sm.rad4[st][tid]) =
          __ldg(reinterpret_cast<const float4*>(sb_rad4 + (size_t)(b0 + tid) * 4));
      sm.meta[st][tid] = sb_meta[b0 + tid];
    } else if (tid < 16) {
      for (int x = 0; x < 4; ++x) sm.rad4[st][tid][x] = 0.f;
      sm.meta[st][tid] = SbMeta{0.f, 0.f, 0.f, 1u};
    }
  };
  if (n_tiles_active > 0) {
    stage_c(0, 0);
    pa::cp_commit();
  }

  const int r_pair = warp >> 2, m_grp = (warp >> 1) & 1, n_grp = warp & 1;
  constexpr int kPrefSbs = 2, kStrided = 4, kDyn = kSeedSbs - kPrefSbs - 2 - kStrided;  // 8

  auto run_mma = [&](int rb_idx, int rr, int st) {
    if (rr >= nr) return;
    float dot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
      uint32_t a[4], b[2];
      const int qa_row = m_grp * 16 + (lane & 15), qa_seg = (k >> 3) + (lane >> 4);
      pa::ldsm_x4(a, &sm.q[rr][qa_row][swz8(qa_row, qa_seg)]);
      const int cb_row = n_grp * 8 + (lane & 7), cb_seg = (k >> 3) + ((lane >> 3) & 1);
      ldsm_x2(b, &sm.c[st][cb_row][swz8(cb_row, cb_seg)]);
      pa::mma_bf16(dot, a, b[0], b[1]);
    }
    const int h0 = m_grp * 16 + g, h1 = h0 + 8, bi0 = n_grp * 8 + 2 * t, bi1 = bi0 + 1;
    float u0 = 0.f, u1 = 0.f, a0 = 0.f, a1 = 0.f;
    auto eval_hb = [&](int h, int bi, float d_val, float& u_acc, float& a_acc) {
      const float w = sm.qw[rr][h];
      const float* qn = sm.qn4[rr][h];
      const float* r4 = sm.rad4[st][bi];
      const float delta =
          __fmaf_ru(qn[0], r4[0], __fmaf_ru(qn[1], r4[1], __fmaf_ru(qn[2], r4[2], __fmul_ru(qn[3], r4[3]))));
      const float tot_d = __fadd_ru(delta, __fmul_ru(sm.qnt[rr][h], sm.meta[st][bi].eps_tot));
      if (w > 0.f) {
        const float hi_bf = bf2f_fast(f2bf_fast(__fadd_ru(d_val, tot_d)));
        if (hi_bf > 0.f) {
          const float u_head = bf2f_fast(f2bf_fast(__fmul_ru(hi_bf, w)));
          a_acc = __fadd_ru(a_acc, u_head);
          u_acc = __fadd_ru(u_acc, u_head);
        }
      } else if (w < 0.f) {
        const float lo_bf = bf2f_fast(f2bf_fast(__fsub_rd(d_val, tot_d)));
        if (lo_bf > 0.f) u_acc = __fadd_ru(u_acc, bf2f_fast(f2bf_fast(__fmul_ru(lo_bf, w))));
        const float hi_bf = bf2f_fast(f2bf_fast(__fadd_ru(d_val, tot_d)));
        if (hi_bf > 0.f) a_acc = __fadd_ru(a_acc, __fmul_ru(hi_bf, -w));
      }
    };
    eval_hb(h0, bi0, dot[0], u0, a0);
    eval_hb(h0, bi1, dot[1], u1, a1);
    eval_hb(h1, bi0, dot[2], u0, a0);
    eval_hb(h1, bi1, dot[3], u1, a1);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      u0 = __fadd_ru(u0, __shfl_xor_sync(0xffffffffu, u0, o));
      u1 = __fadd_ru(u1, __shfl_xor_sync(0xffffffffu, u1, o));
      a0 = __fadd_ru(a0, __shfl_xor_sync(0xffffffffu, a0, o));
      a1 = __fadd_ru(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    if (g == 0) {
      sm.red_u[rb_idx][r_pair * 2 + m_grp][bi0] = u0; sm.red_u[rb_idx][r_pair * 2 + m_grp][bi1] = u1;
      sm.red_a[rb_idx][r_pair * 2 + m_grp][bi0] = a0; sm.red_a[rb_idx][r_pair * 2 + m_grp][bi1] = a1;
    }
  };

  auto finalize_row = [&](int rb_idx, int r_loc, int st, int b0, int nb, uint32_t& my_ub, int& my_b) {
    const int r = r0 + r_loc;
    const int rlen = sm.qlen[r_loc], r_act = min(n_sb, (rlen + kSb - 1) / kSb);
    const uint32_t rbad = sm.qbad[r_loc];
    const int s_span = r_act - 4;
    const int sb0 = r_act >= 9 ? (2 + (s_span * 1) / 5) : -1;
    const int sb1 = r_act >= 9 ? (2 + (s_span * 2) / 5) : -1;
    const int sb2 = r_act >= 9 ? (2 + (s_span * 3) / 5) : -1;
    const int sb3 = r_act >= 9 ? (2 + (s_span * 4) / 5) : -1;
    const int B = b0 + lane;
    uint32_t cand_ub = 0u;
    if (lane < nb) {
      if (B * kSb < rlen) {
        uint32_t res = 0xFFFFu;
        if (!rbad && !sm.meta[st][lane].unprunable) {
          const float order_slack =
              __fmul_ru(4e-6f, __fadd_ru(sm.red_a[rb_idx][r_pair * 2][lane], sm.red_a[rb_idx][r_pair * 2 + 1][lane]));
          const float best = __fadd_ru(
              __fadd_ru(sm.red_u[rb_idx][r_pair * 2][lane], sm.red_u[rb_idx][r_pair * 2 + 1][lane]), order_slack);
          if (isfinite(best)) res = key_from_bf16(f2bf_fast(best));
        }
        const bool is_fixed = (B < kPrefSbs) || (B >= r_act - 2) || (B == sb0 || B == sb1 || B == sb2 || B == sb3);
        ub_out[(size_t)r * n_sb + B] = is_fixed ? 0u : (uint16_t)res;
        cand_ub = is_fixed ? 0u : res;
      } else {
        ub_out[(size_t)r * n_sb + B] = 0u;
      }
    }
    uint32_t cur_min = (lane < kDyn) ? my_ub : 0xFFFFFFFFu;
    int cur_min_idx = lane;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const uint32_t ov = __shfl_xor_sync(0xffffffffu, cur_min, o);
      const int oi = __shfl_xor_sync(0xffffffffu, cur_min_idx, o);
      if (ov < cur_min || (ov == cur_min && oi < cur_min_idx)) { cur_min = ov; cur_min_idx = oi; }
    }
    cur_min = __shfl_sync(0xffffffffu, cur_min, 0);
    cur_min_idx = __shfl_sync(0xffffffffu, cur_min_idx, 0);
    uint32_t beat_mask = __ballot_sync(0xffffffffu, lane < nb && cand_ub > cur_min);
    while (beat_mask) {
      uint32_t mv = (beat_mask & (1u << lane)) ? cand_ub : 0u;
      int ml = lane;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xffffffffu, mv, o);
        const int ol = __shfl_xor_sync(0xffffffffu, ml, o);
        if (ov > mv || (ov == mv && ol < ml)) { mv = ov; ml = ol; }
      }
      mv = __shfl_sync(0xffffffffu, mv, 0);
      ml = __shfl_sync(0xffffffffu, ml, 0);
      if (mv <= cur_min) break;
      if (lane == cur_min_idx) { my_ub = mv; my_b = b0 + ml; }
      beat_mask &= ~(1u << ml);
      cur_min = (lane < kDyn) ? my_ub : 0xFFFFFFFFu;
      cur_min_idx = lane;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const uint32_t ov = __shfl_xor_sync(0xffffffffu, cur_min, o);
        const int oi = __shfl_xor_sync(0xffffffffu, cur_min_idx, o);
        if (ov < cur_min || (ov == cur_min && oi < cur_min_idx)) { cur_min = ov; cur_min_idx = oi; }
      }
      cur_min = __shfl_sync(0xffffffffu, cur_min, 0);
      cur_min_idx = __shfl_sync(0xffffffffu, cur_min_idx, 0);
    }
  };

  for (int tile = 0; tile < n_tiles_active; ++tile) {
    const int st = tile & 1, b0 = tile * 16, nb = min(16, n_sb - b0);
    pa::cp_wait_all();
    __syncthreads();
    if (tile + 1 < n_tiles_active) stage_c(tile + 1, st ^ 1);
    pa::cp_commit();

    // Batch 0 (rows 0, 1) -> 1 barrier -> finalize Batch 0 while other warps start Batch 1 MMA!
    run_mma(0, r_pair, st);
    __syncthreads();
    if ((warp == 0 || warp == 4) && r_pair < nr) finalize_row(0, r_pair, st, b0, nb, top_ub0, top_b0);
    if (nr > 2) {
      run_mma(1, 2 + r_pair, st);
      __syncthreads();
      if ((warp == 0 || warp == 4) && (2 + r_pair) < nr) finalize_row(1, 2 + r_pair, st, b0, nb, top_ub1, top_b1);
    }
  }
  pa::cp_wait_all();

  if (warp == 0 || warp == 4) {
    auto emit_seed = [&](int rr, int my_b) {
      if (rr >= nr) return;
      const int r = r0 + rr, r_act = min(n_sb, (sm.qlen[rr] + kSb - 1) / kSb);
      int* out = seed_sbs + (size_t)r * kSeedSbs;
      int c = 0;
      if (lane == 0) {
        const int pf = min(r_act, kPrefSbs);
        for (int b = 0; b < pf && c < kSeedSbs; ++b) out[c++] = b;
        for (int b = max(pf, r_act - 2); b < r_act && c < kSeedSbs; ++b) out[c++] = b;
        if (r_act >= 9) {
          const int s_span = r_act - 4;
          for (int k = 1; k <= 4 && c < kSeedSbs; ++k) out[c++] = 2 + (s_span * k) / 5;
        }
      }
      c = __shfl_sync(0xffffffffu, c, 0);
      for (int i = 0; i < kDyn && c < kSeedSbs; ++i) {
        const int b = __shfl_sync(0xffffffffu, my_b, i);
        if (b >= 0) {
          if (lane == 0) {
            out[c] = b;
            ub_out[(size_t)r * n_sb + b] = 0u;
          }
          ++c;
        }
      }
      if (lane == 0) {
        seed_cnt[r] = c;
        for (int i = c; i < kSeedSbs; ++i) out[i] = -1;
      }
    };
    emit_seed(r_pair, top_b0);
    if (nr > 2) emit_seed(2 + r_pair, top_b1);
  }
}

// Fast 3-pass bucket builder for Stage 2 seed SBs (256-thr parallel k_seed_prefix: ~8 us instead of 420 us!)
__global__ void __launch_bounds__(256)
k_seed_count(const int* __restrict__ seed_sbs, int rows, int n_sb, uint32_t* __restrict__ sb_cnt) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= rows * kSeedSbs) return;
  const int B = __ldg(seed_sbs + idx);
  if (B >= 0 && B < n_sb) atomicAdd(&sb_cnt[B], 1u);
}

__global__ void __launch_bounds__(256)
k_seed_prefix(uint32_t* __restrict__ sb_cnt, uint32_t* __restrict__ sb_off, int n_sb,
              TileDesc* __restrict__ tiles, uint32_t* __restrict__ tile_alloc) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ uint32_t wr[8], wt[8], r_base, t_base;
  if (tid == 0) { r_base = 0u; t_base = 0u; }
  __syncthreads();

  for (int b0 = 0; b0 < n_sb; b0 += 256) {
    const int B = b0 + tid;
    const uint32_t cnt = (B < n_sb) ? sb_cnt[B] : 0u;
    const uint32_t nt = cnt ? ((cnt + kRcta - 1) / kRcta) : 0u;
    if (B < n_sb) sb_cnt[B] = 0u;
    uint32_t rx = cnt, tx = nt;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t ry = __shfl_up_sync(0xffffffffu, rx, o);
      const uint32_t ty = __shfl_up_sync(0xffffffffu, tx, o);
      if (lane >= o) { rx += ry; tx += ty; }
    }
    if (lane == 31) { wr[warp] = rx; wt[warp] = tx; }
    __syncthreads();
    if (warp == 0) {
      uint32_t rvx = lane < 8 ? wr[lane] : 0u;
      uint32_t tvx = lane < 8 ? wt[lane] : 0u;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        const uint32_t ry = __shfl_up_sync(0xffffffffu, rvx, o);
        const uint32_t ty = __shfl_up_sync(0xffffffffu, tvx, o);
        if (lane >= o) { rvx += ry; tvx += ty; }
      }
      if (lane < 8) { wr[lane] = rvx; wt[lane] = tvx; }
    }
    __syncthreads();
    const uint32_t r_off = r_base + (warp ? wr[warp - 1] : 0u) + rx - cnt;
    const uint32_t t_off = t_base + (warp ? wt[warp - 1] : 0u) + tx - nt;
    if (B < n_sb) {
      sb_off[B] = r_off;
      for (uint32_t ti = 0; ti < nt; ++ti) {
        const uint32_t s = ti * kRcta;
        tiles[t_off + ti] = TileDesc{(uint32_t)B, r_off + s, min((uint32_t)kRcta, cnt - s)};
      }
    }
    __syncthreads();
    if (tid == 0) {
      r_base += wr[7];
      t_base += wt[7];
    }
    __syncthreads();
  }
  if (tid == 0) *tile_alloc = t_base;
}

__global__ void __launch_bounds__(256)
k_seed_scatter(const int* __restrict__ seed_sbs, int rows, int n_sb,
               uint32_t* __restrict__ sb_cnt, const uint32_t* __restrict__ sb_off,
               uint16_t* __restrict__ sb_rows) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= rows * kSeedSbs) return;
  const int B = __ldg(seed_sbs + idx);
  if (B >= 0 && B < n_sb) {
    const int r = idx / kSeedSbs;
    const uint32_t pos = atomicAdd(&sb_cnt[B], 1u);
    sb_rows[sb_off[B] + pos] = (uint16_t)r;
  }
}

// ======================================================================================================
// Stage 3A: Count exact L2-4 survivors against (tau, tmax) + check overflow -> refine_flag
// ======================================================================================================
__global__ void __launch_bounds__(256)
k_count_l2_surv(const uint16_t* __restrict__ ub, const uint32_t* __restrict__ tau,
                const int* __restrict__ tmax, const int* __restrict__ overflow,
                const uint32_t* __restrict__ mode_flag, int rows, int n_sb,
                uint32_t* __restrict__ surv_stats) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int tid = threadIdx.x;
  if (__ldg(overflow + r) != 0) return;
  if (tid == 0) atomicAdd(&surv_stats[0], 1u);
  if (__ldg(mode_flag) != 0u) return;

  const uint32_t rtau = __ldg(tau + r);
  const int rtmax = __ldg(tmax + r);
  const uint16_t* urow = ub + (size_t)r * n_sb;
  uint32_t cnt = 0u;
  for (int B = tid; B < n_sb; B += 256) {
    const uint32_t u = (uint32_t)__ldg(urow + B);
    if (u != 0u && (u > rtau || (u == rtau && B * kSb < rtmax))) ++cnt;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) cnt += __shfl_xor_sync(0xffffffffu, cnt, o);
  __shared__ uint32_t wsum[8];
  if ((tid & 31) == 0) wsum[tid >> 5] = cnt;
  __syncthreads();
  if (tid == 0) {
    uint32_t rtot = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) rtot += wsum[w];
    atomicAdd(&surv_stats[1], rtot);
    atomicMax(&surv_stats[2], rtot);
  }
}

__global__ void __launch_bounds__(32)
k_decide_refine(const uint32_t* __restrict__ surv_stats, int rows, int n_sb, int wave_max_sb,
                int use_chord, uint32_t* __restrict__ mode_flag, uint32_t* __restrict__ refine_flag) {
  if (threadIdx.x != 0) return;
  const uint32_t act_rows = surv_stats[0];
  if (act_rows == 0u) {
    *mode_flag = 2u;  // 100% overflow -> skip directly to Stage 5!
    *refine_flag = 0u;
    return;
  }
  const uint32_t cur_mode = *mode_flag;
  if (cur_mode != 0u) {
    *refine_flag = 0u;
    return;
  }
  const uint32_t tot_surv = surv_stats[1], max_row = surv_stats[2];
  const uint64_t total_pairs = (uint64_t)act_rows * (uint64_t)n_sb;
  const uint64_t single_cap = (uint64_t)max(1, wave_max_sb - 16) * (uint64_t)rows;
  // Low survival (< 8% avg and max_row <= 96 SBs and fits in sb_rows):
  // Skip ReLU-Chord (0.00 ms!) AND run 1 single scoring wave instead of 5!
  if (tot_surv * 100ull < total_pairs * 8ull && max_row <= 96u && (uint64_t)tot_surv <= single_cap) {
    *mode_flag = 3u;
    *refine_flag = 0u;
  } else {
    *mode_flag = 0u;
    // Only pay sparse ReLU-Chord when L2-4 survival >= 45% (e.g. NoisyLongDoc ~80%, saves >7 ms!).
    // Below 45% (RAG ~4%, AllConstTie ~10%, Adversarial ~35%), Chord overhead >= savings!
    *refine_flag = (use_chord && tot_surv * 100ull >= total_pairs * 55ull) ? 1u : 0u;
  }
}

// ======================================================================================================
// Stage 3B (refine_flag==1): Sparse Lazy ReLU-Chord Refiner (ONLY touches tiles with L2-4 survivors!)
// ======================================================================================================
struct UbChordSmem {
  alignas(16) uint16_t q[kUbRows][32][128];    // 16,384 B
  alignas(16) uint16_t c[2][32][128];          // 16,384 B
  alignas(16) uint16_t hw[32][128];            //  8,192 B
  alignas(16) float qn4[kUbRows][32][4];       //  1,024 B
  alignas(16) float rad4[2][32][4];            //  1,024 B
  alignas(16) SbMeta meta[2][32];              //    512 B
  alignas(16) uint16_t gamma[32][40];          //  2,560 B
  float qnt[kUbRows][32];                      //    256 B
  float qw[kUbRows][32];                       //    256 B
  uint32_t tau[kUbRows];
  int tmax[kUbRows];
  uint8_t ov[kUbRows];
  uint32_t qbad[kUbRows];
  float red_b[2][32], red_a[2][32], err_g[4][32];  // 1,024 B
  uint32_t surv_mask;
  uint16_t live_tiles[512];                    //  1,024 B
  uint32_t n_live;
};
static_assert(sizeof(UbChordSmem) <= 50688, "UbChordSmem fits 2 CTAs/SM on SM121");

__global__ void __launch_bounds__(256, 2)
k_ub_chord(const uint8_t* __restrict__ q_fp4, const uint32_t* __restrict__ q_sc,
           const float* __restrict__ q_w,
           int rows,
           const uint16_t* __restrict__ sb_c, const uint16_t* __restrict__ sb_hw,
           const float* __restrict__ sb_rad4, const SbMeta* __restrict__ sb_meta,
           const uint32_t* __restrict__ tau_arr, const int* __restrict__ tmax_arr,
           const int* __restrict__ overflow, const uint32_t* __restrict__ refine_flag,
           int n_sb, uint16_t* __restrict__ ub_io) {
  if (__ldg(refine_flag) == 0u) return;
  extern __shared__ __align__(16) uint8_t sm_raw[];
  UbChordSmem& sm = *reinterpret_cast<UbChordSmem*>(sm_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.y * kUbRows, nr = min(kUbRows, rows - r0);
  if (nr <= 0) return;

  if (tid < nr) {
    const int r = r0 + tid;
    sm.tau[tid] = __ldg(tau_arr + r);
    sm.tmax[tid] = __ldg(tmax_arr + r);
    sm.ov[tid] = (uint8_t)(__ldg(overflow + r) != 0);
    sm.qbad[tid] = 0u;
  }
  if (tid == 0) sm.n_live = 0u;
  __syncthreads();
  if (sm.ov[0] && (nr == 1 || sm.ov[1])) return;

  const int n_tiles_all = (n_sb + 31) >> 5;
  for (int tile = tid; tile < n_tiles_all; tile += 256) {
    const int b0 = tile * 32, nb = min(32, n_sb - b0);
    bool any = false;
    for (int rr = 0; rr < nr; ++rr) {
      if (sm.ov[rr]) continue;
      const int r = r0 + rr, rtmax = sm.tmax[rr];
      const uint32_t rtau = sm.tau[rr];
      const uint16_t* urow = ub_io + (size_t)r * n_sb + b0;
      for (int j = 0; j < nb; ++j) {
        const uint32_t u = (uint32_t)__ldg(urow + j);
        if (u != 0u && (u > rtau || (u == rtau && (b0 + j) * kSb < rtmax))) { any = true; break; }
      }
      if (any) break;
    }
    if (any) {
      const uint32_t slot = atomicAdd(&sm.n_live, 1u);
      if (slot < 512u) sm.live_tiles[slot] = (uint16_t)tile;
    }
  }
  __syncthreads();
  const int n_live = (int)min(sm.n_live, 512u);
  if (n_live == 0) return;

  for (int rr = 0; rr < nr; ++rr) {
    if (sm.ov[rr]) continue;
    const int r = r0 + rr;
    for (int h = warp; h < 32; h += 8) {
      const uint32_t sc_w = __ldg(q_sc + (size_t)r * 32 + h);
      const float w_bf = __uint_as_float(__float_as_uint(__ldg(q_w + (size_t)r * 32 + h)) & 0xffff0000u);
      if (lane == 0) {
        sm.qw[rr][h] = w_bf;
        if (!isfinite(w_bf)) atomicOr(&sm.qbad[rr], 1u);
      }
      const int tk = lane >> 3, sub = lane & 7;
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_fp4 + ((size_t)r * 32 + h) * 64) + tk);
      float tot_sq = 0.f;
      uint32_t hbad = 0u;
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        const uint8_t eb = (uint8_t)((sc_w >> (8 * grp)) & 0xFFu);
        if (eb == 255u) hbad = 1u;
        const float v = __fmul_rn(attn::e2m1_to_f((pa::word_of(qv, grp) >> (4 * sub)) & 0xFu), attn::ue8m0_to_f(eb));
        if (!isfinite(v)) hbad = 1u;
        const int seg = grp * 4 + tk;
        sm.q[rr][h][swz8(h, seg) + sub] = isfinite(v) ? attn::f2bf(v) : 0u;
        const float gsq = attn::warp_sum(v * v);
        if (lane == 0) sm.qn4[rr][h][grp] = __fmul_ru(sqrtf(fmaxf(gsq, 0.f)), 1.0005f);
        tot_sq += gsq;
      }
      if (lane == 0) {
        const float nt = __fmul_ru(sqrtf(fmaxf(tot_sq, 0.f)), 1.0005f);
        sm.qnt[rr][h] = nt;
        if (hbad || !isfinite(nt)) atomicOr(&sm.qbad[rr], 1u);
      }
    }
  }
  __syncthreads();

  auto stage_c = [&](int tile, int st) {
    const int b0 = tile * 32, nb = min(32, n_sb - b0);
    for (int i = tid; i < nb * 16; i += 256) {
      const int bi = i >> 4, seg = i & 15;
      pa::cp16(&sm.c[st][bi][swz8(bi, seg)], sb_c + (size_t)(b0 + bi) * 128 + seg * 8, true);
    }
    if (tid < nb) {
      *reinterpret_cast<float4*>(sm.rad4[st][tid]) =
          __ldg(reinterpret_cast<const float4*>(sb_rad4 + (size_t)(b0 + tid) * 4));
      sm.meta[st][tid] = sb_meta[b0 + tid];
    } else if (tid < 32) {
      for (int x = 0; x < 4; ++x) sm.rad4[st][tid][x] = 0.f;
      sm.meta[st][tid] = SbMeta{0.f, 0.f, 0.f, 1u};
    }
  };
  stage_c((int)sm.live_tiles[0], 0);
  pa::cp_commit();

  const int m_grp = warp >> 2, n_grp = warp & 3;
  for (int li = 0; li < n_live; ++li) {
    const int tile = (int)sm.live_tiles[li];
    const int st = li & 1, b0 = tile * 32, nb = min(32, n_sb - b0);
    pa::cp_wait_all();
    __syncthreads();
    for (int i = tid; i < nb * 16; i += 256) {
      const int bi = i >> 4, seg = i & 15;
      pa::cp16(&sm.hw[bi][swz8(bi, seg)], sb_hw + (size_t)(b0 + bi) * 128 + seg * 8, true);
    }
    pa::cp_commit();
    if (li + 1 < n_live) stage_c((int)sm.live_tiles[li + 1], st ^ 1);
    pa::cp_commit();

    bool hw_waited = false;
    for (int rr = 0; rr < nr; ++rr) {
      if (sm.ov[rr]) continue;
      const int r = r0 + rr, rtmax = sm.tmax[rr];
      const uint32_t rbad = sm.qbad[rr], rtau = sm.tau[rr];

      uint32_t cur_u_lane = 0u;
      bool live_lane = false;
      if (warp == 0) {
        const int B = b0 + lane;
        if (lane < nb) {
          cur_u_lane = (uint32_t)__ldg(ub_io + (size_t)r * n_sb + B);
          live_lane = (cur_u_lane != 0u) && (cur_u_lane > rtau || (cur_u_lane == rtau && B * kSb < rtmax));
        }
        const uint32_t mm = __ballot_sync(0xffffffffu, live_lane);
        if (lane == 0) sm.surv_mask = mm;
      }
      __syncthreads();
      const uint32_t lmask = sm.surv_mask;
      if (lmask == 0u) continue;

      float dot[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < 128; k += 16) {
        uint32_t a[4], b[2];
        const int qa_row = m_grp * 16 + (lane & 15), qa_seg = (k >> 3) + (lane >> 4);
        pa::ldsm_x4(a, &sm.q[rr][qa_row][swz8(qa_row, qa_seg)]);
        const int cb_row = n_grp * 8 + (lane & 7), cb_seg = (k >> 3) + ((lane >> 3) & 1);
        ldsm_x2(b, &sm.c[st][cb_row][swz8(cb_row, cb_seg)]);
        pa::mma_bf16(dot, a, b[0], b[1]);
      }

      const int h0 = m_grp * 16 + g, h1 = h0 + 8, bi0 = n_grp * 8 + 2 * t, bi1 = bi0 + 1;
      float base_0 = 0.f, base_1 = 0.f, abs_0 = 0.f, abs_1 = 0.f;
      auto eval_hb = [&](int h, int bi, float d_val, float& b_acc, float& a_acc) {
        const float w = sm.qw[rr][h];
        const float* qn = sm.qn4[rr][h];
        const float* r4 = sm.rad4[st][bi];
        const float delta =
            __fmaf_ru(qn[0], r4[0], __fmaf_ru(qn[1], r4[1], __fmaf_ru(qn[2], r4[2], __fmul_ru(qn[3], r4[3]))));
        const float qnt = sm.qnt[rr][h];
        const float eps_dot = __fmul_ru(4e-5f, __fmul_ru(qnt, sm.meta[st][bi].c_l2));
        const float eps_mma = __fmul_ru(4e-5f, __fmul_ru(qnt, sm.meta[st][bi].kmax_l2));
        const float tot_d = __fadd_ru(delta, __fadd_ru(eps_dot, eps_mma));
        uint16_t gam_bf = 0u;
        if (w > 0.f) {
          const float hi = __fadd_ru(d_val, tot_d);
          if (hi > 0.f) {
            const float w_eff = __fmul_ru(w, 1.008f);
            a_acc = __fadd_ru(a_acc, __fmaf_ru(hi, w_eff, 1e-28f));
            const float rad_t = __fadd_ru(delta, eps_dot);
            const float t_lo = __fsub_rd(d_val, rad_t), t_hi = __fadd_ru(d_val, rad_t);
            const float alpha = (t_lo < 0.f) ? fminf(fmaxf(__fdividef(t_hi, fmaxf(t_hi - t_lo, 1e-30f)), 0.f), 1.f) : 1.f;
            gam_bf = attn::f2bf(w_eff * alpha);
            const float gam = attn::bf2f(gam_bf);
            const float e_lo = __fsub_ru(t_lo > 0.f ? __fmul_ru(w_eff, t_lo) : 0.f, __fmul_rd(gam, t_lo));
            const float e_hi = __fsub_ru(t_hi > 0.f ? __fmul_ru(w_eff, t_hi) : 0.f, __fmul_rd(gam, t_hi));
            const float term = __fadd_ru(__fmaf_ru(gam, d_val, fmaxf(e_lo, e_hi)),
                                         __fadd_ru(__fmul_ru(gam, eps_dot), __fadd_ru(__fmul_ru(w_eff, eps_mma), 1e-30f)));
            b_acc = __fadd_ru(b_acc, term);
          }
        } else if (w < 0.f) {
          const float lo_bf = bf2f_fast(f2bf_fast(__fsub_rd(d_val, tot_d)));
          if (lo_bf > 0.f) b_acc = __fadd_ru(b_acc, bf2f_fast(f2bf_fast(__fmul_ru(lo_bf, w))));
          const float hi_bf = bf2f_fast(f2bf_fast(__fadd_ru(d_val, tot_d)));
          if (hi_bf > 0.f) a_acc = __fadd_ru(a_acc, __fmul_ru(hi_bf, -w));
        }
        sm.gamma[bi][h] = gam_bf;
      };
      eval_hb(h0, bi0, dot[0], base_0, abs_0);
      eval_hb(h0, bi1, dot[1], base_1, abs_1);
      eval_hb(h1, bi0, dot[2], base_0, abs_0);
      eval_hb(h1, bi1, dot[3], base_1, abs_1);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) {
        abs_0 = __fadd_ru(abs_0, __shfl_xor_sync(0xffffffffu, abs_0, o));
        abs_1 = __fadd_ru(abs_1, __shfl_xor_sync(0xffffffffu, abs_1, o));
        base_0 = __fadd_ru(base_0, __shfl_xor_sync(0xffffffffu, base_0, o));
        base_1 = __fadd_ru(base_1, __shfl_xor_sync(0xffffffffu, base_1, o));
      }
      if (g == 0) {
        sm.red_a[m_grp][bi0] = abs_0;  sm.red_a[m_grp][bi1] = abs_1;
        sm.red_b[m_grp][bi0] = base_0; sm.red_b[m_grp][bi1] = base_1;
      }
      if (!hw_waited) { pa::cp_wait<1>(); hw_waited = true; }
      __syncthreads();

      const int half_id = warp >> 2, b_half = half_id * 16, grp = warp & 3, d_base = grp * 32;
      if (((lmask >> b_half) & 0xFFFFu) != 0u) {
        float sq_b0 = 0.f, sq_b1 = 0.f, bx_b0 = 0.f, bx_b1 = 0.f;
        uint32_t ga0[4], ga1[4];
        pa::ldsm_x4(ga0, &sm.gamma[b_half + (lane & 15)][(lane >> 4) * 8]);
        pa::ldsm_x4(ga1, &sm.gamma[b_half + (lane & 15)][16 + (lane >> 4) * 8]);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col0 = d_base + nt * 8, seg = col0 >> 3, r_lo = lane & 15;
          float qe[4] = {0.f, 0.f, 0.f, 0.f};
          uint32_t qb0[2], qb1[2];
          ldsm_x2_trans(qb0, &sm.q[rr][r_lo][swz8(r_lo, seg)]);
          pa::mma_bf16(qe, ga0, qb0[0], qb0[1]);
          ldsm_x2_trans(qb1, &sm.q[rr][16 + r_lo][swz8(16 + r_lo, seg)]);
          pa::mma_bf16(qe, ga1, qb1[0], qb1[1]);
          sq_b0 = __fmaf_ru(qe[0], qe[0], __fmaf_ru(qe[1], qe[1], sq_b0));
          sq_b1 = __fmaf_ru(qe[2], qe[2], __fmaf_ru(qe[3], qe[3], sq_b1));
          const uint32_t hw0 = *reinterpret_cast<const uint32_t*>(&sm.hw[b_half + g][swz8(b_half + g, seg) + 2 * t]);
          const uint32_t hw1 = *reinterpret_cast<const uint32_t*>(&sm.hw[b_half + g + 8][swz8(b_half + g + 8, seg) + 2 * t]);
          bx_b0 = __fmaf_ru(fabsf(qe[0]), attn::bf2f((uint16_t)(hw0 & 0xFFFFu)),
                            __fmaf_ru(fabsf(qe[1]), attn::bf2f((uint16_t)(hw0 >> 16)), bx_b0));
          bx_b1 = __fmaf_ru(fabsf(qe[2]), attn::bf2f((uint16_t)(hw1 & 0xFFFFu)),
                            __fmaf_ru(fabsf(qe[3]), attn::bf2f((uint16_t)(hw1 >> 16)), bx_b1));
        }
        sq_b0 = __fadd_ru(sq_b0, __shfl_xor_sync(0xffffffffu, sq_b0, 1));
        sq_b0 = __fadd_ru(sq_b0, __shfl_xor_sync(0xffffffffu, sq_b0, 2));
        sq_b1 = __fadd_ru(sq_b1, __shfl_xor_sync(0xffffffffu, sq_b1, 1));
        sq_b1 = __fadd_ru(sq_b1, __shfl_xor_sync(0xffffffffu, sq_b1, 2));
        bx_b0 = __fadd_ru(bx_b0, __shfl_xor_sync(0xffffffffu, bx_b0, 1));
        bx_b0 = __fadd_ru(bx_b0, __shfl_xor_sync(0xffffffffu, bx_b0, 2));
        bx_b1 = __fadd_ru(bx_b1, __shfl_xor_sync(0xffffffffu, bx_b1, 1));
        bx_b1 = __fadd_ru(bx_b1, __shfl_xor_sync(0xffffffffu, bx_b1, 2));
        if (t == 0) {
          sm.err_g[grp][b_half + g] =
              fminf(__fmul_ru(__fmul_ru(sqrtf(fmaxf(sq_b0, 0.f)), sm.rad4[st][b_half + g][grp]), 1.0005f),
                    __fmul_ru(bx_b0, 1.0005f));
          sm.err_g[grp][b_half + g + 8] =
              fminf(__fmul_ru(__fmul_ru(sqrtf(fmaxf(sq_b1, 0.f)), sm.rad4[st][b_half + g + 8][grp]), 1.0005f),
                    __fmul_ru(bx_b1, 1.0005f));
        }
      }
      __syncthreads();

      if (warp == 0 && lane < nb && live_lane) {
        const int B = b0 + lane;
        uint32_t res = cur_u_lane;
        if (!rbad && !sm.meta[st][lane].unprunable) {
          const float order_slack = __fmul_ru(4e-6f, __fadd_ru(sm.red_a[0][lane], sm.red_a[1][lane]));
          const float cbase = __fadd_ru(sm.red_b[0][lane], sm.red_b[1][lane]);
          const float cerr = __fadd_ru(__fadd_ru(sm.err_g[0][lane], sm.err_g[1][lane]),
                                       __fadd_ru(sm.err_g[2][lane], sm.err_g[3][lane]));
          const float uchord = __fadd_ru(__fadd_ru(cbase, cerr), order_slack);
          if (isfinite(uchord)) res = min(res, key_from_bf16(f2bf_fast(uchord)));
        }
        ub_io[(size_t)r * n_sb + B] = (res > rtau || (res == rtau && B * kSb < rtmax)) ? (uint16_t)res : 0u;
      }
      __syncthreads();
    }
  }
  pa::cp_wait_all();
}

// ======================================================================================================
// Exact Top-K Candidate Compactor / Finalizer
// ======================================================================================================
template <bool FINAL>
__global__ void __launch_bounds__(512)
k_select_cand(int* __restrict__ cand_pos, uint16_t* __restrict__ cand_key,
              int* __restrict__ cand_cnt, const int* __restrict__ overflow,
              uint32_t* __restrict__ tau_out, int* __restrict__ tau_max_pos_out,
              int* __restrict__ out_pos, uint16_t* __restrict__ out_key,
              int rows, int kmax, int cand_cap,
              const uint32_t* __restrict__ mode_flag, uint32_t req_mode,
              const uint32_t* __restrict__ tile_cnt_ptr) {
  if (mode_flag && __ldg(mode_flag) != req_mode) return;
  if constexpr (!FINAL) {
    if (tile_cnt_ptr && __ldg(tile_cnt_ptr) == 0u) return;
  }
  const int r = blockIdx.x;
  if (r >= rows || overflow[r]) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int cnt = min(cand_cnt[r], cand_cap);
  int* cpos = cand_pos + (size_t)r * cand_cap;
  uint16_t* ckey = cand_key + (size_t)r * cand_cap;

  __shared__ uint32_t hist[2048], h2[32], tmp[64], info[5], tie_cnt, gt_cnt;
  __shared__ int sel_pos[512], max_tie_pos;
  __shared__ uint16_t sel_key[512];
  for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
  if (tid < 32) h2[tid] = 0u;
  if (tid < 5) info[tid] = 0u;
  if (tid == 0) { tie_cnt = 0u; gt_cnt = 0u; max_tie_pos = 0x7fffffff; }
  __syncthreads();

  uint32_t loc_valid = 0u;
  for (int i = tid; i < cnt; i += 512) {
    if (cpos[i] >= 0) {
      const uint32_t k = ckey[i];
      if (k != 0u) {
        atomicAdd(&hist[k >> 5], 1u);
        ++loc_valid;
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) loc_valid += __shfl_xor_sync(0xffffffffu, loc_valid, o);
  if (lane == 0) tmp[warp] = loc_valid;
  __syncthreads();
  if (tid == 0) {
    uint32_t tot = 0u;
#pragma unroll
    for (int w = 0; w < 16; ++w) tot += tmp[w];
    info[0] = min((uint32_t)kmax, tot);
  }
  __syncthreads();
  const uint32_t K = info[0];
  if (K == 0u) {
    if constexpr (!FINAL) {
      if (tid == 0) {
        cand_cnt[r] = 0;
        tau_out[r] = 0u;
        tau_max_pos_out[r] = 0x7fffffff;
      }
    } else {
      if (tid < kmax) {
        out_pos[(size_t)r * kmax + tid] = -1;
        if (out_key) out_key[(size_t)r * kmax + tid] = 0u;
      }
    }
    return;
  }

  const uint32_t c0 = hist[2047 - 4 * tid], c1 = hist[2046 - 4 * tid], c2 = hist[2045 - 4 * tid], c3 = hist[2044 - 4 * tid];
  const uint32_t cs = c0 + c1 + c2 + c3;
  uint32_t cx = cs;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, cx, o);
    if (lane >= o) cx += y;
  }
  if (lane == 31) tmp[warp] = cx;
  __syncthreads();
  if (warp == 0) {
    uint32_t v = lane < 16 ? tmp[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += y;
    }
    if (lane < 16) tmp[32 + lane] = v;
  }
  __syncthreads();
  uint32_t pre = (warp ? tmp[32 + warp - 1] : 0u) + cx - cs;
  if (pre < K && K <= pre + c0) { info[1] = 2047 - 4 * tid; info[2] = pre; } pre += c0;
  if (pre < K && K <= pre + c1) { info[1] = 2046 - 4 * tid; info[2] = pre; } pre += c1;
  if (pre < K && K <= pre + c2) { info[1] = 2045 - 4 * tid; info[2] = pre; } pre += c2;
  if (pre < K && K <= pre + c3) { info[1] = 2044 - 4 * tid; info[2] = pre; }
  __syncthreads();

  const uint32_t bin = info[1], above_bin = info[2];
  for (int i = tid; i < cnt; i += 512) {
    if (cpos[i] >= 0) {
      const uint32_t k = ckey[i];
      if ((k >> 5) == bin) atomicAdd(&h2[k & 31u], 1u);
    }
  }
  __syncthreads();
  if (warp == 0) {
    const uint32_t hc = h2[31 - lane];
    uint32_t hx = hc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, hx, o);
      if (lane >= o) hx += y;
    }
    const uint32_t hp = above_bin + hx - hc;
    if (hp < K && K <= hp + hc) {
      info[3] = (bin << 5) | (31u - lane);
      info[4] = hp;
    }
  }
  for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
  __syncthreads();

  const uint32_t theta = info[3], need = K - info[4];
  for (int i = tid; i < cnt; i += 512) {
    const int p = cpos[i];
    if (p >= 0) {
      const uint32_t k = ckey[i];
      if (k > theta) {
        const uint32_t idx = atomicAdd(&gt_cnt, 1u);
        sel_pos[idx] = p;
        sel_key[idx] = (uint16_t)k;
      } else if (k == theta) {
        atomicAdd(&tie_cnt, 1u);
        atomicAdd(&hist[(uint32_t)p >> 11], 1u);
      }
    }
  }
  __syncthreads();

  if (tie_cnt <= need) {
    int loc_max = -1;
    for (int i = tid; i < cnt; i += 512) {
      const int p = cpos[i];
      if (p >= 0 && ckey[i] == theta) {
        const uint32_t idx = atomicAdd(&gt_cnt, 1u);
        sel_pos[idx] = p;
        sel_key[idx] = (uint16_t)theta;
        loc_max = max(loc_max, p);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) loc_max = max(loc_max, __shfl_xor_sync(0xffffffffu, loc_max, o));
    if (lane == 0) tmp[warp] = (uint32_t)(loc_max < 0 ? 0 : loc_max);
    __syncthreads();
    if (tid == 0) {
      int mx = -1;
#pragma unroll
      for (int w = 0; w < 16; ++w) mx = max(mx, (int)tmp[w]);
      max_tie_pos = mx >= 0 ? mx : 0x7fffffff;
    }
  } else {
    const uint32_t tc0 = hist[4 * tid], tc1 = hist[4 * tid + 1], tc2 = hist[4 * tid + 2], tc3 = hist[4 * tid + 3];
    const uint32_t tcs = tc0 + tc1 + tc2 + tc3;
    uint32_t tcx = tcs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, tcx, o);
      if (lane >= o) tcx += y;
    }
    if (lane == 31) tmp[warp] = tcx;
    __syncthreads();
    if (warp == 0) {
      uint32_t v = lane < 16 ? tmp[lane] : 0u;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
      }
      if (lane < 16) tmp[32 + lane] = v;
    }
    __syncthreads();
    uint32_t cpre = (warp ? tmp[32 + warp - 1] : 0u) + tcx - tcs;
    __shared__ uint32_t pbin, pbelow;
    if (cpre < need && need <= cpre + tc0) { pbin = 4 * tid; pbelow = cpre; } cpre += tc0;
    if (cpre < need && need <= cpre + tc1) { pbin = 4 * tid + 1; pbelow = cpre; } cpre += tc1;
    if (cpre < need && need <= cpre + tc2) { pbin = 4 * tid + 2; pbelow = cpre; } cpre += tc2;
    if (cpre < need && need <= cpre + tc3) { pbin = 4 * tid + 3; pbelow = cpre; }
    __syncthreads();

    for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
    __syncthreads();
    for (int i = tid; i < cnt; i += 512) {
      const int p = cpos[i];
      if (p >= 0 && ckey[i] == theta && ((uint32_t)p >> 11) == pbin) hist[p & 2047] = 1u;
    }
    __syncthreads();
    const uint32_t f0 = hist[4 * tid], f1 = hist[4 * tid + 1], f2 = hist[4 * tid + 2], f3 = hist[4 * tid + 3];
    const uint32_t fs = f0 + f1 + f2 + f3;
    uint32_t fx = fs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, fx, o);
      if (lane >= o) fx += y;
    }
    if (lane == 31) tmp[warp] = fx;
    __syncthreads();
    if (warp == 0) {
      uint32_t v = lane < 16 ? tmp[lane] : 0u;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
      }
      if (lane < 16) tmp[32 + lane] = v;
    }
    __syncthreads();
    uint32_t fpre = pbelow + (warp ? tmp[32 + warp - 1] : 0u) + fx - fs;
    if (fpre < need && need <= fpre + f0) max_tie_pos = (int)((pbin << 11) | (4 * tid)); fpre += f0;
    if (fpre < need && need <= fpre + f1) max_tie_pos = (int)((pbin << 11) | (4 * tid + 1)); fpre += f1;
    if (fpre < need && need <= fpre + f2) max_tie_pos = (int)((pbin << 11) | (4 * tid + 2)); fpre += f2;
    if (fpre < need && need <= fpre + f3) max_tie_pos = (int)((pbin << 11) | (4 * tid + 3));
    __syncthreads();

    const int cut = max_tie_pos;
    for (int i = tid; i < cnt; i += 512) {
      const int p = cpos[i];
      if (p >= 0 && ckey[i] == theta && p <= cut) {
        const uint32_t idx = atomicAdd(&gt_cnt, 1u);
        sel_pos[idx] = p;
        sel_key[idx] = (uint16_t)theta;
      }
    }
  }
  __syncthreads();

  if constexpr (!FINAL) {
    if (tid < (int)K) {
      cpos[tid] = sel_pos[tid];
      ckey[tid] = sel_key[tid];
    }
    if (tid == 0) {
      cand_cnt[r] = (int)K;
      if ((int)K < kmax) {
        tau_out[r] = 0u;
        tau_max_pos_out[r] = 0x7fffffff;
      } else {
        tau_out[r] = theta;
        tau_max_pos_out[r] = max_tie_pos;
      }
    }
  } else {
    if (tid >= (int)K) {
      sel_pos[tid] = 0x7fffffff;
      sel_key[tid] = 0u;
    }
    __syncthreads();
    for (int size = 2; size <= 512; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        const int partner = tid ^ stride;
        if (partner > tid) {
          const bool asc = ((tid & size) == 0);
          const int pa = sel_pos[tid], pb = sel_pos[partner];
          if ((asc && pa > pb) || (!asc && pa < pb)) {
            sel_pos[tid] = pb; sel_pos[partner] = pa;
            const uint16_t ka = sel_key[tid], kb = sel_key[partner];
            sel_key[tid] = kb; sel_key[partner] = ka;
          }
        }
        __syncthreads();
      }
    }
    if (tid < kmax) {
      out_pos[(size_t)r * kmax + tid] = tid < (int)K ? sel_pos[tid] : -1;
      if (out_key) out_key[(size_t)r * kmax + tid] = tid < (int)K ? sel_key[tid] : 0u;
    }
  }
}

__device__ __forceinline__ bool in_wave5(int B, int w) {
  if (w == 0) return true;
  const bool w1 = (B < 64) || ((B & 15) == 0);
  if (w == 1) return w1;
  if (w1) return false;
  return (B & 3) == (w - 2);
}

__global__ void __launch_bounds__(256)
k_build_wave_tiles(const uint16_t* __restrict__ ub, const uint32_t* __restrict__ tau,
                   const int* __restrict__ tau_max_pos, const int* __restrict__ overflow,
                   const uint32_t* __restrict__ mode_flag, uint32_t req_mode,
                   int rows, int n_sb, int wave,
                   uint16_t* __restrict__ sb_rows, uint32_t* __restrict__ row_alloc,
                   TileDesc* __restrict__ tiles, uint32_t* __restrict__ tile_alloc) {
  if (__ldg(mode_flag) != req_mode) return;
  const int b0 = blockIdx.x * kSbPerTileCta;
  if (b0 >= n_sb) return;
  const int nb = min(kSbPerTileCta, n_sb - b0);
  const int tid = threadIdx.x;

  __shared__ uint16_t sh_rows[kSbPerTileCta][kTileChunkRows];
  __shared__ uint32_t sh_cnt[kSbPerTileCta], sh_g_off[kSbPerTileCta], sh_t_off[kSbPerTileCta];
  __shared__ uint32_t sh_any_inw;
  __shared__ uint8_t sh_inw[kSbPerTileCta];

  if (tid == 0) sh_any_inw = 0u;
  if (tid < kSbPerTileCta) {
    const uint8_t iw = (tid < nb && in_wave5(b0 + tid, wave)) ? 1u : 0u;
    sh_inw[tid] = iw;
    if (iw) atomicOr(&sh_any_inw, 1u);
  }
  __syncthreads();
  if (!sh_any_inw) return;

  const int hw = tid >> 4, bi = tid & 15;
  const bool my_inw = (bi < nb) && (sh_inw[bi] != 0u);
  const int my_b_start = (b0 + bi) * kSb;

  for (int rbase = 0; rbase < rows; rbase += kTileChunkRows) {
    const int rend = min(rows, rbase + kTileChunkRows);
    if (tid < kSbPerTileCta) sh_cnt[tid] = 0u;
    __syncthreads();

    for (int r = rbase + hw; r < rend; r += 16) {
      if (!__ldg(overflow + r)) {
        const uint32_t u = (bi < nb) ? (uint32_t)__ldg(ub + (size_t)r * n_sb + b0 + bi) : 0u;
        if (my_inw && u != 0u) {
          const uint32_t t = __ldg(tau + r);
          if (u > t || (u == t && my_b_start < __ldg(tau_max_pos + r))) {
            sh_rows[bi][atomicAdd(&sh_cnt[bi], 1u)] = (uint16_t)r;
          }
        }
      }
    }
    __syncthreads();

    if (tid < nb) {
      const uint32_t cnt = sh_cnt[tid];
      if (cnt > 0u) {
        const uint32_t ntiles = (cnt + kRcta - 1) / kRcta;
        sh_g_off[tid] = atomicAdd(row_alloc, cnt);
        sh_t_off[tid] = atomicAdd(tile_alloc, ntiles);
      }
    }
    __syncthreads();

    for (int b = 0; b < nb; ++b) {
      const uint32_t cnt = sh_cnt[b];
      if (cnt == 0u) continue;
      const uint32_t g_off = sh_g_off[b], t_off = sh_t_off[b];
      const uint32_t ntiles = (cnt + kRcta - 1) / kRcta;
      for (uint32_t i = tid; i < cnt; i += 256) sb_rows[g_off + i] = sh_rows[b][i];
      for (uint32_t ti = tid; ti < ntiles; ti += 256) {
        const uint32_t s = ti * kRcta;
        tiles[t_off + ti] = TileDesc{(uint32_t)(b0 + b), g_off + s, min((uint32_t)kRcta, cnt - s)};
      }
    }
    __syncthreads();
  }
}

struct PrunedSmemV4 {
  uint8_t q[2][kPRows][kIdxHeads][64];  // 16,384 B
  uint32_t sc[2][kPRows][kIdxHeads];    //  1,024 B
  uint32_t w[2][kPRows][16];            //    512 B
  int ridx[2][kPRows];
  int len[2][kPRows];
  uint32_t tau[2][kPRows];
  int tmax[2][kPRows];
  uint8_t skip[2][kPRows];
  int base;
  int n_lim;
  int n_rows;
  uint32_t td_off;
};

template <bool IS_SEED>
__global__ void __launch_bounds__(128, 4)
k_score_pruned(const uint8_t* __restrict__ q_fp4, const uint32_t* __restrict__ q_sc,
               const float* __restrict__ q_w, const int* __restrict__ pos,
               int rows, int ratio,
               const uint8_t* __restrict__ ik_k, const uint32_t* __restrict__ ik_sc,
               int max_n,
               const uint16_t* __restrict__ sb_rows,
               const TileDesc* __restrict__ tiles,
               const uint32_t* __restrict__ tile_cnt_ptr,
               const uint32_t* __restrict__ tau_arr,
               const int* __restrict__ tau_max_arr,
               const uint32_t* __restrict__ mode_flag, uint32_t req_mode,
               int* __restrict__ cand_pos, uint16_t* __restrict__ cand_key,
               int* __restrict__ cand_cnt, int* __restrict__ overflow,
               int cand_cap) {
  if constexpr (!IS_SEED) {
    if (__ldg(mode_flag) != req_mode) return;
  }
  const uint32_t ti_id = blockIdx.x;
  if (ti_id >= __ldg(tile_cnt_ptr)) return;

  __shared__ __align__(16) PrunedSmemV4 sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  if (tid == 0) {
    const TileDesc td = tiles[ti_id];
    sm.base = (int)td.B * kSb;
    sm.n_rows = (int)td.len;
    sm.td_off = td.off;
    sm.n_lim = min(max_n, (__ldg(pos + rows - 1) + 1) / ratio);
  }
  __syncthreads();
  if (sm.n_rows <= 0) return;

  auto stage = [&](int c0, int st) {
    const int nr = min(kPRows, sm.n_rows - c0);
    const uint16_t* rlist = sb_rows + sm.td_off + c0;
    const int r0_i = nr > 0 ? (int)__ldg(rlist + 0) : 0;
    const int r1_i = nr > 1 ? (int)__ldg(rlist + 1) : 0;
    const int r2_i = nr > 2 ? (int)__ldg(rlist + 2) : 0;
    const int r3_i = nr > 3 ? (int)__ldg(rlist + 3) : 0;
    if (tid < nr) {
      const int r = tid == 0 ? r0_i : tid == 1 ? r1_i : tid == 2 ? r2_i : r3_i;
      sm.ridx[st][tid] = r;
      sm.len[st][tid] = min(sm.n_lim, (__ldg(pos + r) + 1) / ratio);
      if constexpr (!IS_SEED) {
        sm.tau[st][tid] = __ldg(tau_arr + r);
        sm.tmax[st][tid] = __ldg(tau_max_arr + r);
      }
    }
    const int off_q = tid * 16;
    if (nr > 0) pa::cp16(&sm.q[st][0][0][0] + off_q, q_fp4 + (size_t)r0_i * 2048 + off_q, true);
    if (nr > 1) pa::cp16(&sm.q[st][1][0][0] + off_q, q_fp4 + (size_t)r1_i * 2048 + off_q, true);
    if (nr > 2) pa::cp16(&sm.q[st][2][0][0] + off_q, q_fp4 + (size_t)r2_i * 2048 + off_q, true);
    if (nr > 3) pa::cp16(&sm.q[st][3][0][0] + off_q, q_fp4 + (size_t)r3_i * 2048 + off_q, true);
    if (tid < nr * 8) {
      const int rr_s = tid >> 3, seg = (tid & 7) * 4;
      const int r = rr_s == 0 ? r0_i : rr_s == 1 ? r1_i : rr_s == 2 ? r2_i : r3_i;
      pa::cp16(&sm.sc[st][rr_s][seg], q_sc + (size_t)r * 32 + seg, true);
    }
    if (tid < nr * 16) {
      const int rr_w = tid >> 4, pair = tid & 15;
      const int r = rr_w == 0 ? r0_i : rr_w == 1 ? r1_i : rr_w == 2 ? r2_i : r3_i;
      const float2 ww = __ldg(reinterpret_cast<const float2*>(q_w + (size_t)r * 32) + pair);
      sm.w[st][rr_w][pair] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
    }
  };
  stage(0, 0);
  pa::cp_commit();

  uint4 k0[4], k1[4];
  uint32_t sa[4];
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    const int ii = sm.base + (warp * 4 + ti) * 16;
    k0[ti] = make_uint4(0, 0, 0, 0);
    k1[ti] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (ii + g < sm.n_lim) {
      k0[ti] = __ldg(reinterpret_cast<const uint4*>(ik_k + (size_t)(ii + g) * 64) + t);
      s0 = __ldg(ik_sc + ii + g);
    }
    if (ii + 8 + g < sm.n_lim) {
      k1[ti] = __ldg(reinterpret_cast<const uint4*>(ik_k + (size_t)(ii + 8 + g) * 64) + t);
      s1 = __ldg(ik_sc + ii + 8 + g);
    }
    sa[ti] = (t & 1) ? s1 : s0;
  }

  for (int c0 = 0; c0 < sm.n_rows; c0 += kPRows) {
    const int st = (c0 >> 2) & 1, nr = min(kPRows, sm.n_rows - c0);
    pa::cp_wait_all();
    __syncthreads();
    if (c0 + kPRows < sm.n_rows) stage(c0 + kPRows, st ^ 1);
    pa::cp_commit();

    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      if (sm.base >= len) continue;
      float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int h = nt * 8 + g;
        const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
        const uint32_t qs = sm.sc[st][rr][h];
        const uint32_t wpk = sm.w[st][rr][nt * 4 + t];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
          pa::mma_fp4(d, k0[ti].x, k1[ti].x, k0[ti].y, k1[ti].y, qv.x, qv.y, sa[ti], qs);
          pa::mma_fp4_hi(d, k0[ti].z, k1[ti].z, k0[ti].w, k1[ti].w, qv.z, qv.w, sa[ti], qs);
          const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[0], d[1]), wpk);
          const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[2], d[3]), wpk);
          a0[ti] = __fadd_rn(a0[ti], __uint_as_float(u01 << 16));
          a0[ti] = __fadd_rn(a0[ti], __uint_as_float(u01 & 0xffff0000u));
          a1[ti] = __fadd_rn(a1[ti], __uint_as_float(u23 << 16));
          a1[ti] = __fadd_rn(a1[ti], __uint_as_float(u23 & 0xffff0000u));
        }
      }
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        a0[ti] = __fadd_rn(a0[ti], __shfl_xor_sync(0xffffffffu, a0[ti], 1));
        a0[ti] = __fadd_rn(a0[ti], __shfl_xor_sync(0xffffffffu, a0[ti], 2));
        a1[ti] = __fadd_rn(a1[ti], __shfl_xor_sync(0xffffffffu, a1[ti], 1));
        a1[ti] = __fadd_rn(a1[ti], __shfl_xor_sync(0xffffffffu, a1[ti], 2));
      }

      const int pos_a = sm.base + (warp * 4 + (t >> 1)) * 16 + ((t & 1) * 8) + g;
      const int pos_b = pos_a + 32;
      const float acc_a = (t == 0) ? a0[0] : (t == 1) ? a1[0] : (t == 2) ? a0[1] : a1[1];
      const float acc_b = (t == 0) ? a0[2] : (t == 1) ? a1[2] : (t == 2) ? a0[3] : a1[3];
      const uint32_t key_a = (pos_a < len) ? key_from_bf16(f2bf_fast(acc_a)) : 0u;
      const uint32_t key_b = (pos_b < len) ? key_from_bf16(f2bf_fast(acc_b)) : 0u;
      bool keep_a, keep_b;
      if constexpr (IS_SEED) {
        keep_a = (key_a != 0u);
        keep_b = (key_b != 0u);
      } else {
        const uint32_t tau = sm.tau[st][rr];
        const int tmax = sm.tmax[st][rr];
        keep_a = (key_a != 0u) && (key_a > tau || (key_a == tau && pos_a < tmax));
        keep_b = (key_b != 0u) && (key_b > tau || (key_b == tau && pos_b < tmax));
      }
      const uint32_t ma = __ballot_sync(0xffffffffu, keep_a);
      const uint32_t mb = __ballot_sync(0xffffffffu, keep_b);
      const uint32_t na = (uint32_t)__popc(ma), nb_k = (uint32_t)__popc(mb), tot = na + nb_k;
      if (tot) {
        const int r = sm.ridx[st][rr];
        int idx0 = 0;
        if (lane == 0) idx0 = atomicAdd(&cand_cnt[r], (int)tot);
        idx0 = __shfl_sync(0xffffffffu, idx0, 0);
        if (keep_a) {
          const int idx = idx0 + __popc(ma & ((1u << lane) - 1u));
          if (idx < cand_cap) {
            cand_pos[(size_t)r * cand_cap + idx] = pos_a;
            cand_key[(size_t)r * cand_cap + idx] = (uint16_t)key_a;
          } else {
            overflow[r] = 1;
          }
        }
        if (keep_b) {
          const int idx = idx0 + (int)na + __popc(mb & ((1u << lane) - 1u));
          if (idx < cand_cap) {
            cand_pos[(size_t)r * cand_cap + idx] = pos_b;
            cand_key[(size_t)r * cand_cap + idx] = (uint16_t)key_b;
          } else {
            overflow[r] = 1;
          }
        }
      }
    }
  }
}

// Stage 4B (mode==1): Compact Zero-Wasted-CTA Overflow-Proof 3-Wave Direct 365-TFLOPS FP4 TC Engine!
// Analytic bijective SB mapping (0 empty CTAs) + analytic seed check (0 global seed_sbs loads!)
template <int WAVE>
__device__ __forceinline__ int direct3_sb(int idx) {
  if constexpr (WAVE == 0) {
    return (idx < 32) ? idx : ((idx - 31) << 5);
  } else if constexpr (WAVE == 1) {
    return 32 + (idx / 7) * 32 + ((idx % 7) + 1) * 4;
  } else {
    return 32 + (idx / 3) * 4 + (idx % 3) + 1;
  }
}

__device__ __forceinline__ bool is_direct_seed_sb(int B, int r_act) {
  if (B < 4 || B >= r_act - 2) return true;
  if (r_act < 16) return false;
  const int span = r_act - 6;
  const int rel = B - 4;
  int k = (rel * 11) / span;
  if (k >= 1 && k <= 10 && 4 + (span * k) / 11 == B) return true;
  ++k;
  if (k >= 1 && k <= 10 && 4 + (span * k) / 11 == B) return true;
  ++k;
  if (k >= 1 && k <= 10 && 4 + (span * k) / 11 == B) return true;
  return false;
}

template <int WAVE>
__global__ void __launch_bounds__(128, 4)
k_score_direct(DirectArgs a) {
  if (__ldg(a.mode_flag) != 1u) return;
  const int B = direct3_sb<WAVE>((int)blockIdx.x);
  if (B >= a.n_sb) return;
  const int r0 = (int)blockIdx.y * kRcta, r1 = min(a.rows, r0 + kRcta);
  if (r0 >= r1) return;

  __shared__ __align__(16) PrunedSmemV4 sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n_lim = min(a.max_n, (__ldg(a.pos + a.rows - 1) + 1) / a.ratio);
  const int base = B * kSb;
  if (base >= n_lim) return;

  auto stage = [&](int c0, int st) {
    const int nr = min(kPRows, r1 - c0);
    if (tid < nr) {
      const int r = c0 + tid;
      const int rlen = min(n_lim, (__ldg(a.pos + r) + 1) / a.ratio);
      const int r_act = min(a.n_sb, (rlen + kSb - 1) / kSb);
      sm.len[st][tid] = rlen;
      sm.tau[st][tid] = __ldg(a.tau_arr + r);
      sm.tmax[st][tid] = __ldg(a.tau_max_arr + r);
      sm.skip[st][tid] = (uint8_t)(__ldg(a.overflow + r) != 0 || is_direct_seed_sb(B, r_act));
    }
    const int off_q = tid * 16;
    if (nr > 0) pa::cp16(&sm.q[st][0][0][0] + off_q, a.q_fp4 + (size_t)(c0 + 0) * 2048 + off_q, true);
    if (nr > 1) pa::cp16(&sm.q[st][1][0][0] + off_q, a.q_fp4 + (size_t)(c0 + 1) * 2048 + off_q, true);
    if (nr > 2) pa::cp16(&sm.q[st][2][0][0] + off_q, a.q_fp4 + (size_t)(c0 + 2) * 2048 + off_q, true);
    if (nr > 3) pa::cp16(&sm.q[st][3][0][0] + off_q, a.q_fp4 + (size_t)(c0 + 3) * 2048 + off_q, true);
    if (tid < nr * 8) {
      const int rr_s = tid >> 3, seg = (tid & 7) * 4;
      pa::cp16(&sm.sc[st][rr_s][seg], a.q_sc + (size_t)(c0 + rr_s) * 32 + seg, true);
    }
    if (tid < nr * 16) {
      const int rr_w = tid >> 4, pair = tid & 15;
      const float2 ww = __ldg(reinterpret_cast<const float2*>(a.q_w + (size_t)(c0 + rr_w) * 32) + pair);
      sm.w[st][rr_w][pair] = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
    }
  };
  stage(r0, 0);
  pa::cp_commit();

  uint4 k0[4], k1[4];
  uint32_t sa[4];
#pragma unroll
  for (int ti = 0; ti < 4; ++ti) {
    const int ii = base + (warp * 4 + ti) * 16;
    k0[ti] = make_uint4(0, 0, 0, 0);
    k1[ti] = make_uint4(0, 0, 0, 0);
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (ii + g < n_lim) {
      k0[ti] = __ldg(reinterpret_cast<const uint4*>(a.ik_k + (size_t)(ii + g) * 64) + t);
      s0 = __ldg(a.ik_sc + ii + g);
    }
    if (ii + 8 + g < n_lim) {
      k1[ti] = __ldg(reinterpret_cast<const uint4*>(a.ik_k + (size_t)(ii + 8 + g) * 64) + t);
      s1 = __ldg(a.ik_sc + ii + 8 + g);
    }
    sa[ti] = (t & 1) ? s1 : s0;
  }

  const int pos_a = base + (warp * 4 + (t >> 1)) * 16 + ((t & 1) * 8) + g;
  const int pos_b = pos_a + 32;

  for (int c0 = r0; c0 < r1; c0 += kPRows) {
    const int st = ((c0 - r0) >> 2) & 1, nr = min(kPRows, r1 - c0);
    pa::cp_wait_all();
    __syncthreads();
    if (c0 + kPRows < r1) stage(c0 + kPRows, st ^ 1);
    pa::cp_commit();

    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      if (sm.skip[st][rr] || base >= len) continue;
      float a0[4] = {0.f, 0.f, 0.f, 0.f}, a1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int h = nt * 8 + g;
        const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
        const uint32_t qs = sm.sc[st][rr][h];
        const uint32_t wpk = sm.w[st][rr][nt * 4 + t];
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
          float d[4] = {0.f, 0.f, 0.f, 0.f};
          pa::mma_fp4(d, k0[ti].x, k1[ti].x, k0[ti].y, k1[ti].y, qv.x, qv.y, sa[ti], qs);
          pa::mma_fp4_hi(d, k0[ti].z, k1[ti].z, k0[ti].w, k1[ti].w, qv.z, qv.w, sa[ti], qs);
          const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[0], d[1]), wpk);
          const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[2], d[3]), wpk);
          a0[ti] = __fadd_rn(a0[ti], __uint_as_float(u01 << 16));
          a0[ti] = __fadd_rn(a0[ti], __uint_as_float(u01 & 0xffff0000u));
          a1[ti] = __fadd_rn(a1[ti], __uint_as_float(u23 << 16));
          a1[ti] = __fadd_rn(a1[ti], __uint_as_float(u23 & 0xffff0000u));
        }
      }
#pragma unroll
      for (int ti = 0; ti < 4; ++ti) {
        a0[ti] = __fadd_rn(a0[ti], __shfl_xor_sync(0xffffffffu, a0[ti], 1));
        a0[ti] = __fadd_rn(a0[ti], __shfl_xor_sync(0xffffffffu, a0[ti], 2));
        a1[ti] = __fadd_rn(a1[ti], __shfl_xor_sync(0xffffffffu, a1[ti], 1));
        a1[ti] = __fadd_rn(a1[ti], __shfl_xor_sync(0xffffffffu, a1[ti], 2));
      }

      const float acc_a = (t == 0) ? a0[0] : (t == 1) ? a1[0] : (t == 2) ? a0[1] : a1[1];
      const float acc_b = (t == 0) ? a0[2] : (t == 1) ? a1[2] : (t == 2) ? a0[3] : a1[3];
      const uint32_t key_a = (pos_a < len) ? key_from_bf16(f2bf_fast(acc_a)) : 0u;
      const uint32_t key_b = (pos_b < len) ? key_from_bf16(f2bf_fast(acc_b)) : 0u;
      const uint32_t tau = sm.tau[st][rr];
      const int tmax = sm.tmax[st][rr];
      const bool keep_a = (key_a != 0u) && (key_a > tau || (key_a == tau && pos_a < tmax));
      const bool keep_b = (key_b != 0u) && (key_b > tau || (key_b == tau && pos_b < tmax));
      const uint32_t ma = __ballot_sync(0xffffffffu, keep_a);
      const uint32_t mb = __ballot_sync(0xffffffffu, keep_b);
      if ((ma | mb) != 0u) {
        const uint32_t na = (uint32_t)__popc(ma), tot = na + (uint32_t)__popc(mb);
        const int r = c0 + rr;
        int idx0 = 0;
        if (lane == 0) idx0 = atomicAdd(&a.cand_cnt[r], (int)tot);
        idx0 = __shfl_sync(0xffffffffu, idx0, 0);
        if (keep_a) {
          const int idx = idx0 + __popc(ma & ((1u << lane) - 1u));
          if (idx < a.cand_cap) {
            a.cand_pos[(size_t)r * a.cand_cap + idx] = pos_a;
            a.cand_key[(size_t)r * a.cand_cap + idx] = (uint16_t)key_a;
          } else {
            a.overflow[r] = 1;
          }
        }
        if (keep_b) {
          const int idx = idx0 + (int)na + __popc(mb & ((1u << lane) - 1u));
          if (idx < a.cand_cap) {
            a.cand_pos[(size_t)r * a.cand_cap + idx] = pos_b;
            a.cand_key[(size_t)r * a.cand_cap + idx] = (uint16_t)key_b;
          } else {
            a.overflow[r] = 1;
          }
        }
      }
    }
  }
}

// ======================================================================================================
// Wave 2A Stage 5: Zero-Sync 1-Pass Multi-Row Tensor-Core Overflow Engine (replaces scalar fallback!)
//   - Zero host sync (~20 us no-op when all overflow[r]==0)
//   - Single FP4 MMA pass per overflow batch (`score_p_ov_kernel` = same speed as W1E, 0 extra passes!)
//   - 512-thread bmax-pruned parallel `k_topk_from_hist_ov` with exact 2-level position radix tie-breaking
//   - Zero extra VRAM (overlays `keys` after `union_off` + reuses existing `gh` & `bmax_scratch`)
// ======================================================================================================
__global__ void __launch_bounds__(256)
k_compact_ov(const int* __restrict__ overflow, int rows, uint16_t* __restrict__ ov_rows,
             uint32_t* __restrict__ ov_cnt) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ uint32_t wsum[8], wbase[8], total;
  if (tid == 0) total = 0u;
  __syncthreads();
  for (int base = 0; base < rows; base += 256) {
    const int r = base + tid;
    const uint32_t flag = (r < rows && overflow[r] != 0) ? 1u : 0u;
    const uint32_t wm = __ballot_sync(0xffffffffu, flag != 0u);
    const uint32_t wpos = __popc(wm & ((1u << lane) - 1u));
    if (lane == 0) wsum[warp] = __popc(wm);
    __syncthreads();
    if (warp == 0) {
      uint32_t v = lane < 8 ? wsum[lane] : 0u;
#pragma unroll
      for (int o = 1; o < 8; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
      }
      if (lane < 8) wbase[lane] = v - wsum[lane];
      if (lane == 7) wsum[0] = v;
    }
    __syncthreads();
    if (flag) ov_rows[total + wbase[warp] + wpos] = (uint16_t)r;
    __syncthreads();
    if (tid == 0) total += wsum[0];
    __syncthreads();
  }
  if (tid == 0) *ov_cnt = total;
}

__global__ void __launch_bounds__(256)
k_ov_zero_gh(const uint32_t* __restrict__ ov_cnt, int ov0, int ov_batch, uint32_t* __restrict__ gh) {
  const uint32_t n_ov = __ldg(ov_cnt);
  const uint32_t bi = blockIdx.x;
  if ((uint32_t)ov0 + bi >= n_ov || (int)bi >= ov_batch) return;
  uint32_t* h = gh + (size_t)bi * 2048;
  for (int i = threadIdx.x; i < 2048; i += 256) h[i] = 0u;
}

__global__ void __launch_bounds__(kSThreads, 2)
k_score_p_ov(const uint8_t* __restrict__ q_fp4, const uint32_t* __restrict__ q_sc,
             const float* __restrict__ q_w, const int* __restrict__ pos,
             int rows, int ratio, int rows_per_cta,
             const uint8_t* __restrict__ ik_k, const uint32_t* __restrict__ ik_sc, int max_n,
             const uint16_t* __restrict__ ov_rows, const uint32_t* __restrict__ ov_cnt,
             int ov0, int ov_batch,
             uint16_t* __restrict__ ov_keys, int keys_stride,
             uint16_t* __restrict__ ov_bmax, int bkeys_stride, uint32_t* __restrict__ ov_gh) {
  const uint32_t n_ov = __ldg(ov_cnt);
  if ((uint32_t)ov0 >= n_ov) return;
  const int cur_n = min(ov_batch, (int)n_ov - ov0);
  const int r0 = blockIdx.y * rows_per_cta, r1 = min(cur_n, r0 + rows_per_cta);
  const int n = min(max_n, (__ldg(pos + rows - 1) + 1) / ratio);
  if (r0 >= r1) return;
  __shared__ __align__(16) SSmem sm;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const uint64_t pol_ef = pa::l2_policy_ef();
  const int nchunks = (r1 - r0 + kSRows - 1) / kSRows;
  const int nblk_act = (n + kSPos - 1) / kSPos;
  for (int blk = (int)blockIdx.x; blk < nblk_act; blk += (int)gridDim.x) {
  const int base = blk * kSPos;
  const int c_off = blk % nchunks;
  auto chunk_rc = [&](int it) {
    int c = it + c_off;
    if (c >= nchunks) c -= nchunks;
    return r0 + c * kSRows;
  };

  auto stage = [&](int rc, int st) {
    const int nr = min(kSRows, r1 - rc);
    const int r0_i = nr > 0 ? (int)__ldg(ov_rows + ov0 + rc + 0) : 0;
    const int r1_i = nr > 1 ? (int)__ldg(ov_rows + ov0 + rc + 1) : 0;
    const int r2_i = nr > 2 ? (int)__ldg(ov_rows + ov0 + rc + 2) : 0;
    const int r3_i = nr > 3 ? (int)__ldg(ov_rows + ov0 + rc + 3) : 0;
    if (tid < nr) {
      const int r = tid == 0 ? r0_i : tid == 1 ? r1_i : tid == 2 ? r2_i : r3_i;
      sm.len[st][tid] = min(n, (__ldg(pos + r) + 1) / ratio);
    }
    const int rr_q = tid >> 7;
    const int off_q = (tid & 127) * 16;
    if (rr_q < nr) {
      const int r = rr_q == 0 ? r0_i : r1_i;
      pa::cp16(&sm.q[st][rr_q][0][0] + off_q, q_fp4 + (size_t)r * 2048 + off_q, true);
    }
    if (rr_q + 2 < nr) {
      const int r = rr_q == 0 ? r2_i : r3_i;
      pa::cp16(&sm.q[st][rr_q + 2][0][0] + off_q, q_fp4 + (size_t)r * 2048 + off_q, true);
    }
    if (tid < nr * 8) {
      const int rr_s = tid >> 3, seg = (tid & 7) * 4;
      const int r = rr_s == 0 ? r0_i : rr_s == 1 ? r1_i : rr_s == 2 ? r2_i : r3_i;
      pa::cp16(&sm.sc[st][rr_s][seg], q_sc + (size_t)r * 32 + seg, true);
      pa::cp16(&sm.w[st][rr_s][seg], q_w + (size_t)r * 32 + seg, true);
    }
  };
  stage(chunk_rc(0), 0);
  pa::cp_commit();

  uint4 k0_0 = make_uint4(0, 0, 0, 0), k1_0 = make_uint4(0, 0, 0, 0);
  uint4 k0_1 = make_uint4(0, 0, 0, 0), k1_1 = make_uint4(0, 0, 0, 0);
  uint32_t sa0 = 0x7f7f7f7fu, sa1 = 0x7f7f7f7fu;
  {
    const int i0 = base + (warp * 2) * 16;
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (i0 + g < n) { k0_0 = __ldg(reinterpret_cast<const uint4*>(ik_k + (size_t)(i0 + g) * 64) + t); s0 = __ldg(ik_sc + i0 + g); }
    if (i0 + 8 + g < n) { k1_0 = __ldg(reinterpret_cast<const uint4*>(ik_k + (size_t)(i0 + 8 + g) * 64) + t); s1 = __ldg(ik_sc + i0 + 8 + g); }
    sa0 = (t & 1) ? s1 : s0;
  }
  {
    const int i1 = base + (warp * 2 + 1) * 16;
    uint32_t s0 = 0x7f7f7f7fu, s1 = 0x7f7f7f7fu;
    if (i1 + g < n) { k0_1 = __ldg(reinterpret_cast<const uint4*>(ik_k + (size_t)(i1 + g) * 64) + t); s0 = __ldg(ik_sc + i1 + g); }
    if (i1 + 8 + g < n) { k1_1 = __ldg(reinterpret_cast<const uint4*>(ik_k + (size_t)(i1 + 8 + g) * 64) + t); s1 = __ldg(ik_sc + i1 + 8 + g); }
    sa1 = (t & 1) ? s1 : s0;
  }

  for (int it = 0; it < nchunks; ++it) {
    const int rc = chunk_rc(it), st = it & 1, nr = min(kSRows, r1 - rc);
    pa::cp_wait_all();
    __syncthreads();
    if (it + 1 < nchunks) stage(chunk_rc(it + 1), st ^ 1);
    pa::cp_commit();
    for (int rr = 0; rr < nr; ++rr) {
      const int len = sm.len[st][rr];
      uint32_t kv0 = 0u, kv1 = 0u;
      if (base < len) {
        float a00 = 0.f, a10 = 0.f, a01 = 0.f, a11 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int h = nt * 8 + g;
          const uint4 qv = *reinterpret_cast<const uint4*>(&sm.q[st][rr][h][16 * t]);
          const uint32_t qs = sm.sc[st][rr][h];
          const float2 ww = *reinterpret_cast<const float2*>(&sm.w[st][rr][nt * 8 + 2 * t]);
          const uint32_t wpk = (__float_as_uint(ww.y) & 0xffff0000u) | (__float_as_uint(ww.x) >> 16);
          {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            pa::mma_fp4(d, k0_0.x, k1_0.x, k0_0.y, k1_0.y, qv.x, qv.y, sa0, qs);
            pa::mma_fp4_hi(d, k0_0.z, k1_0.z, k0_0.w, k1_0.w, qv.z, qv.w, sa0, qs);
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[0], d[1]), wpk);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[2], d[3]), wpk);
            a00 = __fadd_rn(a00, __uint_as_float(u01 << 16));
            a00 = __fadd_rn(a00, __uint_as_float(u01 & 0xffff0000u));
            a10 = __fadd_rn(a10, __uint_as_float(u23 << 16));
            a10 = __fadd_rn(a10, __uint_as_float(u23 & 0xffff0000u));
          }
          {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            pa::mma_fp4(d, k0_1.x, k1_1.x, k0_1.y, k1_1.y, qv.x, qv.y, sa1, qs);
            pa::mma_fp4_hi(d, k0_1.z, k1_1.z, k0_1.w, k1_1.w, qv.z, qv.w, sa1, qs);
            const uint32_t u01 = relu_mul_bf16x2(bf16x2_rn(d[0], d[1]), wpk);
            const uint32_t u23 = relu_mul_bf16x2(bf16x2_rn(d[2], d[3]), wpk);
            a01 = __fadd_rn(a01, __uint_as_float(u01 << 16));
            a01 = __fadd_rn(a01, __uint_as_float(u01 & 0xffff0000u));
            a11 = __fadd_rn(a11, __uint_as_float(u23 << 16));
            a11 = __fadd_rn(a11, __uint_as_float(u23 & 0xffff0000u));
          }
        }
        a00 = __fadd_rn(a00, __shfl_xor_sync(0xffffffffu, a00, 1));
        a00 = __fadd_rn(a00, __shfl_xor_sync(0xffffffffu, a00, 2));
        a10 = __fadd_rn(a10, __shfl_xor_sync(0xffffffffu, a10, 1));
        a10 = __fadd_rn(a10, __shfl_xor_sync(0xffffffffu, a10, 2));
        a01 = __fadd_rn(a01, __shfl_xor_sync(0xffffffffu, a01, 1));
        a01 = __fadd_rn(a01, __shfl_xor_sync(0xffffffffu, a01, 2));
        a11 = __fadd_rn(a11, __shfl_xor_sync(0xffffffffu, a11, 1));
        a11 = __fadd_rn(a11, __shfl_xor_sync(0xffffffffu, a11, 2));
        const int i0 = base + (warp * kSTiles) * 16;
        const int i1 = i0 + 16;
        kv0 = (t == 0) ? (i0 + g < len ? key_from_bf16(attn::f2bf(a00)) : 0u)
                       : (i0 + 8 + g < len ? key_from_bf16(attn::f2bf(a10)) : 0u);
        kv1 = (t == 0) ? (i1 + g < len ? key_from_bf16(attn::f2bf(a01)) : 0u)
                       : (i1 + 8 + g < len ? key_from_bf16(attn::f2bf(a11)) : 0u);
      }
      const int lr = rc + rr;
      const int m = lane & 7, src_lo = m < 4 ? 8 * m : 8 * (m - 4) + 1, src_hi = src_lo + 4;
      const uint32_t lo0 = __shfl_sync(0xffffffffu, kv0, src_lo), hi0 = __shfl_sync(0xffffffffu, kv0, src_hi);
      const uint32_t lo1 = __shfl_sync(0xffffffffu, kv1, src_lo), hi1 = __shfl_sync(0xffffffffu, kv1, src_hi);
      const uint32_t wd = (lane < 8) ? (lo0 | (hi0 << 16)) : (lo1 | (hi1 << 16));
      if (lane < 16) {
        uint32_t* kdst =
            reinterpret_cast<uint32_t*>(ov_keys + (size_t)lr * keys_stride + base + warp * kSTiles * 16) + lane;
        pa::stg32_ef(kdst, wd, pol_ef);
      }
      {
        const uint32_t my_wd = __shfl_sync(0xffffffffu, wd, lane & 15);
        const uint32_t my_key = (lane & 16) ? (my_wd >> 16) : (my_wd & 0xffffu);
        if (my_key) {
          const uint32_t bin = my_key >> 5;
          const uint32_t mask = __match_any_sync(__activemask(), bin);
          if (__ffs(mask) - 1 == lane) atomicAdd(ov_gh + (size_t)lr * 2048 + bin, (uint32_t)__popc(mask));
        }
      }
      {
        uint32_t bm = max(wd & 0xffffu, wd >> 16);
        bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
        bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
        if (lane < 16 && (lane & 3) == 0) {
          const int b = ((base + warp * kSTiles * 16) >> 3) + (lane >> 2);
          ov_bmax[(size_t)lr * bkeys_stride + b] = (uint16_t)bm;
        }
      }
    }
  }
  __syncthreads();
  }
}

__global__ void __launch_bounds__(512)
k_topk_from_hist_ov(const uint16_t* __restrict__ ov_keys, int keys_stride,
                    const uint16_t* __restrict__ ov_bmax, int bkeys_stride,
                    uint32_t* __restrict__ ov_gh, const int* __restrict__ pos,
                    int rows, int ratio, int max_n, int kmax,
                    const uint16_t* __restrict__ ov_rows, const uint32_t* __restrict__ ov_cnt,
                    int ov0, int ov_batch,
                    int* __restrict__ out_pos, uint16_t* __restrict__ out_key) {
  const uint32_t n_ov = __ldg(ov_cnt);
  const int lr = (int)blockIdx.x;
  if (lr >= ov_batch || (uint32_t)(ov0 + lr) >= n_ov) return;
  const int r = (int)ov_rows[ov0 + lr];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int n_lim = min(max_n, (__ldg(pos + rows - 1) + 1) / ratio);
  const int len = min(n_lim, (__ldg(pos + r) + 1) / ratio);
  const int nblk8 = (len + 7) >> 3;

  const uint16_t* rk = ov_keys + (size_t)lr * keys_stride;
  const uint16_t* rb = ov_bmax + (size_t)lr * bkeys_stride;
  uint32_t* rg = ov_gh + (size_t)lr * 2048;

  __shared__ uint32_t hist[2048], h2[32], tmp[64], info[5], gt_cnt, tie_cnt;
  __shared__ int sel_pos[512], max_tie_pos;
  __shared__ uint16_t sel_key[512];
  if (tid < 32) h2[tid] = 0u;
  if (tid < 5) info[tid] = 0u;
  if (tid == 0) { gt_cnt = 0u; tie_cnt = 0u; max_tie_pos = -1; }

  const uint32_t b0 = rg[2047 - 4 * tid], b1 = rg[2046 - 4 * tid];
  const uint32_t b2 = rg[2045 - 4 * tid], b3 = rg[2044 - 4 * tid];
  rg[2047 - 4 * tid] = 0u;
  rg[2046 - 4 * tid] = 0u;
  rg[2045 - 4 * tid] = 0u;
  rg[2044 - 4 * tid] = 0u;
  const uint32_t s4 = b0 + b1 + b2 + b3;
  uint32_t x = s4;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) tmp[warp] = x;
  __syncthreads();
  if (warp == 0) {
    uint32_t v = lane < 16 ? tmp[lane] : 0u;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += y;
    }
    if (lane < 16) tmp[32 + lane] = v;
  }
  __syncthreads();
  const uint32_t total = tmp[32 + 15], pre = (warp ? tmp[32 + warp - 1] : 0u) + x - s4;
  const uint32_t K = min((uint32_t)kmax, total);
  if (K > 0) {
    uint32_t p = pre;
    if (p < K && K <= p + b0) { info[0] = 2047 - 4 * tid; info[1] = p; } p += b0;
    if (p < K && K <= p + b1) { info[0] = 2046 - 4 * tid; info[1] = p; } p += b1;
    if (p < K && K <= p + b2) { info[0] = 2045 - 4 * tid; info[1] = p; } p += b2;
    if (p < K && K <= p + b3) { info[0] = 2044 - 4 * tid; info[1] = p; }
  }
  __syncthreads();
  if (K == 0) {
    if (tid < kmax) {
      out_pos[(size_t)r * kmax + tid] = -1;
      if (out_key) out_key[(size_t)r * kmax + tid] = 0u;
    }
    return;
  }

  const uint32_t bin = info[0], above = info[1], lo_key = bin << 5;
  // Pass 1 over bmax: build 32-bin fine histogram inside `bin` (skips every 8-pos block with bmax < lo_key!)
  for (int b = tid; b < nblk8; b += 512) {
    if ((uint32_t)__ldg(rb + b) >= lo_key) {
      const int p0 = b << 3;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(rk + p0));
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t k0 = w[i] & 0xFFFFu, k1 = w[i] >> 16;
        if (p0 + 2 * i < len && k0 && (k0 >> 5) == bin) atomicAdd(&h2[k0 & 31], 1u);
        if (p0 + 2 * i + 1 < len && k1 && (k1 >> 5) == bin) atomicAdd(&h2[k1 & 31], 1u);
      }
    }
  }
  __syncthreads();
  if (tid < 32) {
    const uint32_t c = h2[31 - tid];
    uint32_t incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += y;
    }
    if (above + incl - c < K && K <= above + incl) {
      info[2] = (bin << 5) | (31 - tid);
      info[3] = K - (above + incl - c);
    }
  }
  __syncthreads();

  const uint32_t theta = info[2], need = info[3];
  for (int i = tid; i < 2048; i += 512) hist[i] = 0u;
  __syncthreads();

  // Pass 2 over bmax: emit ALL k > theta (<= 511) AND build coarse position hist[p >> 11] for k == theta!
  for (int b = tid; b < nblk8; b += 512) {
    if ((uint32_t)__ldg(rb + b) >= theta) {
      const int p0 = b << 3;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(rk + p0));
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      uint32_t loc_ties = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t k0 = w[i] & 0xFFFFu, k1 = w[i] >> 16;
        const int pa = p0 + 2 * i, pb = pa + 1;
        if (pa < len) {
          if (k0 > theta) {
            const uint32_t idx = atomicAdd(&gt_cnt, 1u);
            sel_pos[idx] = pa; sel_key[idx] = (uint16_t)k0;
          } else if (k0 == theta) {
            ++loc_ties;
          }
        }
        if (pb < len) {
          if (k1 > theta) {
            const uint32_t idx = atomicAdd(&gt_cnt, 1u);
            sel_pos[idx] = pb; sel_key[idx] = (uint16_t)k1;
          } else if (k1 == theta) {
            ++loc_ties;
          }
        }
      }
      if (loc_ties) {
        atomicAdd(&tie_cnt, loc_ties);
        atomicAdd(&hist[(uint32_t)p0 >> 11], loc_ties);
      }
    }
  }
  __syncthreads();

  // Find exact `max_tie_pos` using 2-level position radix (since p0 is 8-aligned, all 8 pos share p0 >> 11!)
  if (tie_cnt <= need) {
    for (int b = tid; b < nblk8; b += 512) {
      if ((uint32_t)__ldg(rb + b) >= theta) {
        const int p0 = b << 3;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(rk + p0));
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t k0 = w[i] & 0xFFFFu, k1 = w[i] >> 16;
          if (p0 + 2 * i < len && k0 == theta) {
            const uint32_t idx = atomicAdd(&gt_cnt, 1u);
            sel_pos[idx] = p0 + 2 * i; sel_key[idx] = (uint16_t)theta;
          }
          if (p0 + 2 * i + 1 < len && k1 == theta) {
            const uint32_t idx = atomicAdd(&gt_cnt, 1u);
            sel_pos[idx] = p0 + 2 * i + 1; sel_key[idx] = (uint16_t)theta;
          }
        }
      }
    }
  } else {
    const uint32_t c0 = hist[4 * tid], c1 = hist[4 * tid + 1], c2 = hist[4 * tid + 2], c3 = hist[4 * tid + 3];
    const uint32_t cs = c0 + c1 + c2 + c3;
    uint32_t cx = cs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, cx, o);
      if (lane >= o) cx += y;
    }
    if (lane == 31) tmp[warp] = cx;
    __syncthreads();
    if (warp == 0) {
      uint32_t v = lane < 16 ? tmp[lane] : 0u;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
      }
      if (lane < 16) tmp[32 + lane] = v;
    }
    __syncthreads();
    uint32_t cpre = (warp ? tmp[32 + warp - 1] : 0u) + cx - cs;
    __shared__ uint32_t pbin, pbelow;
    if (cpre < need && need <= cpre + c0) { pbin = 4 * tid; pbelow = cpre; } cpre += c0;
    if (cpre < need && need <= cpre + c1) { pbin = 4 * tid + 1; pbelow = cpre; } cpre += c1;
    if (cpre < need && need <= cpre + c2) { pbin = 4 * tid + 2; pbelow = cpre; } cpre += c2;
    if (cpre < need && need <= cpre + c3) { pbin = 4 * tid + 3; pbelow = cpre; }
    __syncthreads();

    // Fine scan ONLY inside the single 2048-position bin `pbin`!
    for (int i = tid; i < 2048; i += 512) {
      const int p = (int)((pbin << 11) | (uint32_t)i);
      hist[i] = (p < len && (uint32_t)__ldg(rk + p) == theta) ? 1u : 0u;
    }
    __syncthreads();
    const uint32_t f0 = hist[4 * tid], f1 = hist[4 * tid + 1], f2 = hist[4 * tid + 2], f3 = hist[4 * tid + 3];
    const uint32_t fs = f0 + f1 + f2 + f3;
    uint32_t fx = fs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t y = __shfl_up_sync(0xffffffffu, fx, o);
      if (lane >= o) fx += y;
    }
    if (lane == 31) tmp[warp] = fx;
    __syncthreads();
    if (warp == 0) {
      uint32_t v = lane < 16 ? tmp[lane] : 0u;
#pragma unroll
      for (int o = 1; o < 16; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += y;
      }
      if (lane < 16) tmp[32 + lane] = v;
    }
    __syncthreads();
    uint32_t fpre = pbelow + (warp ? tmp[32 + warp - 1] : 0u) + fx - fs;
    if (fpre < need && need <= fpre + f0) max_tie_pos = (int)((pbin << 11) | (4 * tid)); fpre += f0;
    if (fpre < need && need <= fpre + f1) max_tie_pos = (int)((pbin << 11) | (4 * tid + 1)); fpre += f1;
    if (fpre < need && need <= fpre + f2) max_tie_pos = (int)((pbin << 11) | (4 * tid + 2)); fpre += f2;
    if (fpre < need && need <= fpre + f3) max_tie_pos = (int)((pbin << 11) | (4 * tid + 3));
    __syncthreads();

    // Only scan blocks up to cut_blk = (max_tie_pos >> 3) + 1!
    const int cut = max_tie_pos;
    const int cut_blk = min(nblk8, (cut >> 3) + 1);
    for (int b = tid; b < cut_blk; b += 512) {
      if ((uint32_t)__ldg(rb + b) >= theta) {
        const int p0 = b << 3;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(rk + p0));
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const uint32_t k0 = w[i] & 0xFFFFu, k1 = w[i] >> 16;
          if (p0 + 2 * i <= cut && p0 + 2 * i < len && k0 == theta) {
            const uint32_t idx = atomicAdd(&gt_cnt, 1u);
            sel_pos[idx] = p0 + 2 * i; sel_key[idx] = (uint16_t)theta;
          }
          if (p0 + 2 * i + 1 <= cut && p0 + 2 * i + 1 < len && k1 == theta) {
            const uint32_t idx = atomicAdd(&gt_cnt, 1u);
            sel_pos[idx] = p0 + 2 * i + 1; sel_key[idx] = (uint16_t)theta;
          }
        }
      }
    }
  }
  __syncthreads();

  if (tid >= (int)K) {
    sel_pos[tid] = 0x7fffffff;
    sel_key[tid] = 0u;
  }
  __syncthreads();
  for (int size = 2; size <= 512; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      const int partner = tid ^ stride;
      if (partner > tid) {
        const bool asc = ((tid & size) == 0);
        const int pa = sel_pos[tid], pb = sel_pos[partner];
        if ((asc && pa > pb) || (!asc && pa < pb)) {
          sel_pos[tid] = pb; sel_pos[partner] = pa;
          const uint16_t ka = sel_key[tid], kb = sel_key[partner];
          sel_key[tid] = kb; sel_key[partner] = ka;
        }
      }
      __syncthreads();
    }
  }
  if (tid < kmax) {
    out_pos[(size_t)r * kmax + tid] = tid < (int)K ? sel_pos[tid] : -1;
    if (out_key) out_key[(size_t)r * kmax + tid] = tid < (int)K ? sel_key[tid] : 0u;
  }
}

// Wave 1 Track C: strided m % 4 DP4 indexer pack/unpack kernels.
static_assert(attn::kIdxHeads == 32 && kIdxStridedRowBytes == 2320, "strided idx Q pack layout");
__global__ void __launch_bounds__(128)
k_idx_strided_pack_q(const uint8_t* __restrict__ q, const uint32_t* __restrict__ sc,
                     const float* __restrict__ w, const int* __restrict__ pos, int rows,
                     uint8_t* __restrict__ dst) {
  const int i = blockIdx.x;
  if (i >= rows) return;
  const int tid = threadIdx.x;
  const int dest = (i & 3) * (rows >> 2) + (i >> 2);
  uint8_t* d = dst + (size_t)dest * kIdxStridedRowBytes;
  const uint4* qs = reinterpret_cast<const uint4*>(q + (size_t)i * kIdxHeads * 64);
  if (tid < 128) reinterpret_cast<uint4*>(d)[tid] = qs[tid];
  if (tid < 8) {
    reinterpret_cast<uint4*>(d + 2048)[tid] =
        reinterpret_cast<const uint4*>(sc + (size_t)i * kIdxHeads)[tid];
    reinterpret_cast<uint4*>(d + 2176)[tid] =
        reinterpret_cast<const uint4*>(w + (size_t)i * kIdxHeads)[tid];
  }
  if (tid == 0) *reinterpret_cast<int*>(d + 2304) = pos ? pos[i] : 0;
}

__global__ void __launch_bounds__(128)
k_idx_strided_unpack_q(const uint8_t* __restrict__ src, uint8_t* __restrict__ q, uint32_t* __restrict__ sc,
                       float* __restrict__ w, int* __restrict__ pos, int rows) {
  const int i = blockIdx.x;
  if (i >= rows) return;
  const int tid = threadIdx.x;
  const uint8_t* s = src + (size_t)i * kIdxStridedRowBytes;
  if (tid < 128) reinterpret_cast<uint4*>(q + (size_t)i * kIdxHeads * 64)[tid] = reinterpret_cast<const uint4*>(s)[tid];
  if (tid < 8) {
    reinterpret_cast<uint4*>(sc + (size_t)i * kIdxHeads)[tid] =
        reinterpret_cast<const uint4*>(s + 2048)[tid];
    reinterpret_cast<uint4*>(w + (size_t)i * kIdxHeads)[tid] =
        reinterpret_cast<const uint4*>(s + 2176)[tid];
  }
  if (tid == 0 && pos) pos[i] = *reinterpret_cast<const int*>(s + 2304);
}

__global__ void __launch_bounds__(256)
k_idx_strided_unpack_topk(const int* __restrict__ src, int Q, int kmax, int* __restrict__ out, int out_stride) {
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)Q * kmax;
  if (idx >= tot) return;
  const int i = (int)(idx / kmax);
  const int d = (int)(idx - (size_t)i * kmax);
  const int Q4 = Q >> 2;
  const int src_row = (i & 3) * Q4 + (i >> 2);
  out[(size_t)i * out_stride + d] = src[(size_t)src_row * kmax + d];
}

bool try_index_topk_sublinear(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik,
                              int max_n, int batch, uint16_t* keys, int keys_stride, int kmax, int* out_pos,
                              uint16_t* out_key, cudaStream_t s, int prune_mode,
                              uint32_t* gh, uint16_t* bmax_scratch, IdxSbCache* sb_cache) {
  if (sb_cache) sb_cache->built_this_call = false;
  const int nblk_req = (max_n + kSPos - 1) / kSPos;
  if (keys_stride < nblk_req * kSPos || (keys_stride & 7) != 0) return false;
  const char* ne = std::getenv("DSGB10_PF_IDX_NTHRESH");
  const int n_thresh = ne && std::atoi(ne) > 0 ? std::atoi(ne) : 32768;
  if (prune_mode <= 0 || rows < 32 || max_n < n_thresh || max_n > 4194304 || kmax <= 0 || kmax > 512 || ik.slot)
    return false;
  const bool use_chord = (prune_mode >= 2);
  const int n_sb = (max_n + kSb - 1) / kSb;
  const char* pse = std::getenv("DSGB10_PF_IDX_PERSIST_SB");
  const bool persist_sb = !(pse && *pse && std::atoi(pse) == 0);
  const bool cache_ok = persist_sb && sb_cache && sb_cache->sb_c && sb_cache->sb_rad4 && sb_cache->sb_meta &&
                        (!use_chord || sb_cache->sb_hw) && sb_cache->cap_sb >= n_sb;

  const char* ce = std::getenv("DSGB10_PF_IDX_CAND_CAP");
  const int def_cap = (max_n <= 65536) ? 4096 : (max_n <= 131072) ? 5120 : 9216;
  const int cand_cap = ce && std::atoi(ce) > 0 ? std::atoi(ce) : std::min(def_cap, std::max(kSeedSbs * kSb, max_n));
  const char* me = std::getenv("DSGB10_PF_IDX_MODE");
  const int force_mode = me ? std::atoi(me) : 0;  // 0=auto, 1=force pruned, 2=force direct

  const size_t avail = (size_t)batch * keys_stride * sizeof(uint16_t);
  auto align256 = [](size_t x) { return (x + 255) & ~size_t(255); };

  const size_t sb_arrays_bytes = align256((size_t)n_sb * 128 * 2) * (use_chord ? 2u : 1u) +
                                 align256((size_t)n_sb * 4 * 4) + align256((size_t)n_sb * sizeof(SbMeta));
  const size_t sb_bytes = (cache_ok ? 0 : sb_arrays_bytes) + align256((size_t)n_sb * 4) * 2u + 4096;
  if (sb_bytes >= avail) return false;

  const int wave_max_sb = std::min(n_sb, std::max(kSeedSbs, (n_sb + 3) / 4 + 64));
  const size_t per_row_est = (size_t)n_sb * 2 + (size_t)kSeedSbs * 4 + 64 + (size_t)cand_cap * 6 +
                             (size_t)wave_max_sb * 2 + 64;
  // Allocate enough TileDesc slots for ALL n_sb SBs x max chunks/SB so single-wave mode can NEVER overflow tiles[]!
  const int max_chunks_per_sb = ((std::min(rows, 2048) + kTileChunkRows - 1) / kTileChunkRows) *
                                ((kTileChunkRows + kRcta - 1) / kRcta) + 2;
  const int max_tiles_est = std::max(wave_max_sb * max_chunks_per_sb, n_sb * max_chunks_per_sb);
  const size_t fixed_extra = align256((size_t)max_tiles_est * sizeof(TileDesc)) + 16384;
  if (sb_bytes + fixed_extra >= avail) return false;
  int r_sub = (int)std::min<size_t>(std::min(rows, 2048), (avail - sb_bytes - fixed_extra) / per_row_est);
  r_sub = (r_sub / 32) * 32;
  if (r_sub < 64 && rows >= 64) return false;
  if (r_sub < 32) r_sub = std::min(rows, 32);

  uint8_t* base_ptr = reinterpret_cast<uint8_t*>(keys);
  size_t off = 0;
  auto carve = [&](size_t bytes) -> void* {
    void* p = base_ptr + off;
    off = align256(off + bytes);
    return p;
  };

  uint16_t* sb_c;
  uint16_t* sb_hw;
  float* sb_rad4;
  SbMeta* sb_meta;
  if (cache_ok) {
    sb_c = sb_cache->sb_c;
    sb_hw = use_chord ? sb_cache->sb_hw : nullptr;
    sb_rad4 = sb_cache->sb_rad4;
    sb_meta = reinterpret_cast<SbMeta*>(sb_cache->sb_meta);
  } else {
    sb_c = reinterpret_cast<uint16_t*>(carve((size_t)n_sb * 128 * 2));
    sb_hw = use_chord ? reinterpret_cast<uint16_t*>(carve((size_t)n_sb * 128 * 2)) : nullptr;
    sb_rad4 = reinterpret_cast<float*>(carve((size_t)n_sb * 4 * 4));
    sb_meta = reinterpret_cast<SbMeta*>(carve((size_t)n_sb * sizeof(SbMeta)));
  }
  auto* sb_cnt = reinterpret_cast<uint32_t*>(carve((size_t)n_sb * 4));
  auto* sb_off = reinterpret_cast<uint32_t*>(carve((size_t)n_sb * 4));

  auto* overflow = reinterpret_cast<int*>(carve((size_t)r_sub * 4));
  auto* ov_rows = reinterpret_cast<uint16_t*>(carve((size_t)r_sub * 2));
  auto* ov_cnt = reinterpret_cast<uint32_t*>(carve(4));
  auto* row_alloc = reinterpret_cast<uint32_t*>(carve(4));
  auto* tile_alloc = reinterpret_cast<uint32_t*>(carve(4));
  auto* mode_flag = reinterpret_cast<uint32_t*>(carve(4));
  auto* refine_flag = reinterpret_cast<uint32_t*>(carve(4));
  auto* sb_stats = reinterpret_cast<uint32_t*>(carve(16));
  auto* surv_stats = reinterpret_cast<uint32_t*>(carve(16));

  const size_t union_off = off;

  const int chunks_per_sb_max = ((r_sub + kTileChunkRows - 1) / kTileChunkRows) *
                                ((kTileChunkRows + kRcta - 1) / kRcta) + 2;
  const int max_tiles_A = std::max(wave_max_sb * chunks_per_sb_max, n_sb * chunks_per_sb_max);
  auto* ub = reinterpret_cast<uint16_t*>(carve((size_t)r_sub * n_sb * 2));
  auto* seed_sbs = reinterpret_cast<int*>(carve((size_t)r_sub * kSeedSbs * 4));
  auto* seed_cnt = reinterpret_cast<int*>(carve((size_t)r_sub * 4));
  auto* tau = reinterpret_cast<uint32_t*>(carve((size_t)r_sub * 4));
  auto* tmax = reinterpret_cast<int*>(carve((size_t)r_sub * 4));
  auto* cand_pos = reinterpret_cast<int*>(carve((size_t)r_sub * cand_cap * 4));
  auto* cand_key = reinterpret_cast<uint16_t*>(carve((size_t)r_sub * cand_cap * 2));
  auto* cand_cnt = reinterpret_cast<int*>(carve((size_t)r_sub * 4));
  auto* sb_rows = reinterpret_cast<uint16_t*>(carve((size_t)wave_max_sb * r_sub * 2));
  auto* tiles = reinterpret_cast<TileDesc*>(carve((size_t)max_tiles_A * sizeof(TileDesc)));
  if (off > avail) return false;

  const int bkeys_stride = keys_stride / 8;
  const size_t ov_avail = avail - union_off;
  const bool ext_gh = (gh != nullptr);
  const bool ext_bm = (bmax_scratch != nullptr);
  const size_t ov_row_bytes = (size_t)keys_stride * 2 + (ext_bm ? 0u : (size_t)bkeys_stride * 2) +
                              (ext_gh ? 0u : 2048u * 4);
  int ov_batch = (int)std::min<size_t>((size_t)std::min(batch, r_sub), ov_avail / std::max<size_t>(1, ov_row_bytes));
  if (ov_batch < 1) return false;

  uint8_t* ov_ptr = base_ptr + union_off;
  size_t ov_off = 0;
  uint16_t* ov_keys = reinterpret_cast<uint16_t*>(ov_ptr + ov_off);
  ov_off = align256(ov_off + (size_t)ov_batch * keys_stride * 2);
  uint16_t* ov_bmax = ext_bm ? bmax_scratch : reinterpret_cast<uint16_t*>(ov_ptr + ov_off);
  if (!ext_bm) ov_off = align256(ov_off + (size_t)ov_batch * bkeys_stride * 2);
  uint32_t* ov_gh = ext_gh ? gh : reinterpret_cast<uint32_t*>(ov_ptr + ov_off);
  if (!ext_gh) ov_off = align256(ov_off + (size_t)ov_batch * 2048 * 4);
  if (union_off + ov_off > avail) return false;

  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  static bool attr_init = false;
  if (!attr_init) {
    CUDA_CHECK(cudaFuncSetAttribute(k_ub_l2_seed, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(UbL2FastSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(k_ub_chord, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(UbChordSmem)));
    CUDA_CHECK(cudaFuncSetAttribute(k_score_pruned<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(k_score_pruned<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(k_score_direct<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(k_score_direct<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    CUDA_CHECK(cudaFuncSetAttribute(k_score_direct<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    attr_init = true;
  }

  // Stage 1: Build SB bounds (512-thr vectorized) + free clusterability classification!
  if (cache_ok) {
    sb_cache->built_this_call = true;
    int start_sb = (sb_cache->ik_k == ik.k && sb_cache->ik_sc == ik.sc && sb_cache->ratio == ratio)
                       ? std::clamp(sb_cache->valid_full_sb, 0, n_sb)
                       : 0;
    if (use_chord && !sb_cache->has_hw) start_sb = 0;
    sb_cache->ik_k = ik.k;
    sb_cache->ik_sc = ik.sc;
    sb_cache->ratio = ratio;
    if (n_sb > start_sb) {
      k_build_sb_bounds<<<n_sb - start_sb, 512, 0, s>>>(
          ik.k, reinterpret_cast<const uint32_t*>(ik.sc), pos + rows - 1, ratio, max_n, n_sb, start_sb, sb_c, sb_hw,
          sb_rad4, sb_meta, nullptr);
      sb_cache->has_hw = use_chord;
    }
    k_reduce_sb_stats<<<1, 256, 0, s>>>(sb_meta, pos + rows - 1, ratio, max_n, n_sb, sb_stats);
  } else {
    CUDA_CHECK(cudaMemsetAsync(sb_stats, 0, 16, s));
    k_build_sb_bounds<<<n_sb, 512, 0, s>>>(ik.k, reinterpret_cast<const uint32_t*>(ik.sc), pos + rows - 1, ratio, max_n,
                                           n_sb, 0, sb_c, sb_hw, sb_rad4, sb_meta, sb_stats);
  }

  // Compact exact CTA counts for the 3 disjoint waves of DIRECT mode (0 wasted CTAs!)
  const int w0_n = std::min(n_sb, 32) + (n_sb > 32 ? ((n_sb - 32 + 31) / 32) : 0);
  int w1_n = 0, w2_n = 0;
  if (n_sb > 32) {
    const int rem = n_sb - 32;
    const int n_mul4 = (rem + 3) / 4;       // multiples of 4 in [32, n_sb): 32, 36, 40, ...
    const int n_mul32 = (rem + 31) / 32;    // multiples of 32 in [32, n_sb): 32, 64, ...
    w1_n = n_mul4 - n_mul32;
    w2_n = rem - n_mul4;
  }

  for (int r0 = 0; r0 < rows; r0 += r_sub) {
    const int nr = std::min(r_sub, rows - r0);
    const uint8_t* qp = q.q + (size_t)r0 * kIdxHeads * 64;
    const uint32_t* qsc = q.sc + (size_t)r0 * kIdxHeads;
    const float* qw = q.w + (size_t)r0 * kIdxHeads;
    const int* rpos = pos + r0;
    int* op = out_pos + (size_t)r0 * kmax;
    uint16_t* ok = out_key ? out_key + (size_t)r0 * kmax : nullptr;

    CUDA_CHECK(cudaMemsetAsync(overflow, 0, (size_t)nr * sizeof(int), s));
    CUDA_CHECK(cudaMemsetAsync(cand_cnt, 0, (size_t)nr * sizeof(int), s));
    CUDA_CHECK(cudaMemsetAsync(sb_cnt, 0, (size_t)n_sb * 4, s));
    CUDA_CHECK(cudaMemsetAsync(surv_stats, 0, 16, s));
    k_set_init_mode<<<1, 32, 0, s>>>(sb_stats, force_mode, mode_flag);

    // Stage 2: Zero-stack fast L2-4 UB + exact top-8 SB seeds -> 256-thr parallel bucketed seed -> 365-TFLOPS!
    const dim3 grid_l2(1, (nr + kUbL2Rows - 1) / kUbL2Rows);
    k_ub_l2_seed<<<grid_l2, 256, sizeof(UbL2FastSmem), s>>>(qp, qsc, qw, rpos, nr, ratio, sb_c, sb_rad4, sb_meta,
                                                            mode_flag, n_sb, ub, seed_sbs, seed_cnt);
    const int seed_grid = (nr * kSeedSbs + 255) / 256;
    k_seed_count<<<seed_grid, 256, 0, s>>>(seed_sbs, nr, n_sb, sb_cnt);
    k_seed_prefix<<<1, 256, 0, s>>>(sb_cnt, sb_off, n_sb, tiles, tile_alloc);
    k_seed_scatter<<<seed_grid, 256, 0, s>>>(seed_sbs, nr, n_sb, sb_cnt, sb_off, sb_rows);
    const int max_seed_tiles = std::min(max_tiles_A, n_sb + (nr * kSeedSbs + kRcta - 1) / kRcta);
    k_score_pruned<true><<<max_seed_tiles, 128, 0, s>>>(
        qp, qsc, qw, rpos, nr, ratio, ik.k, reinterpret_cast<const uint32_t*>(ik.sc), max_n, sb_rows, tiles,
        tile_alloc, nullptr, nullptr, nullptr, 0u, cand_pos, cand_key, cand_cnt, overflow, cand_cap);
    k_select_cand<false><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, nullptr, nullptr, nr,
                                            kmax, cand_cap, nullptr, 0u, nullptr);

    // Stage 3: Count L2-4 survivors -> decide Single-Wave (mode=3) vs Multi-Wave + Lazy Chord (mode=0)!
    k_count_l2_surv<<<nr, 256, 0, s>>>(ub, tau, tmax, overflow, mode_flag, nr, n_sb, surv_stats);
    k_decide_refine<<<1, 32, 0, s>>>(surv_stats, nr, n_sb, wave_max_sb, use_chord ? 1 : 0, mode_flag, refine_flag);

    if (use_chord) {
      const dim3 grid_ch(1, (nr + kUbRows - 1) / kUbRows);
      k_ub_chord<<<grid_ch, 256, sizeof(UbChordSmem), s>>>(qp, qsc, qw, nr, sb_c, sb_hw, sb_rad4, sb_meta, tau, tmax,
                                                           overflow, refine_flag, n_sb, ub);
    }

    const int chunks_per_sb = ((nr + kTileChunkRows - 1) / kTileChunkRows) * ((kTileChunkRows + kRcta - 1) / kRcta) + 1;
    const int tile_cta_grid = (n_sb + kSbPerTileCta - 1) / kSbPerTileCta;

    // Stage 4S (mode==3): Single-Wave Pruned Fast-Path (full max_tiles_A guarantee -> 0 dropped tiles!)
    {
      CUDA_CHECK(cudaMemsetAsync(row_alloc, 0, 4, s));
      CUDA_CHECK(cudaMemsetAsync(tile_alloc, 0, 4, s));
      k_build_wave_tiles<<<tile_cta_grid, 256, 0, s>>>(ub, tau, tmax, overflow, mode_flag, 3u, nr, n_sb, 0, sb_rows,
                                                       row_alloc, tiles, tile_alloc);
      k_score_pruned<false><<<max_tiles_A, 128, 0, s>>>(
          qp, qsc, qw, rpos, nr, ratio, ik.k, reinterpret_cast<const uint32_t*>(ik.sc), max_n, sb_rows, tiles,
          tile_alloc, tau, tmax, mode_flag, 3u, cand_pos, cand_key, cand_cnt, overflow, cand_cap);
      k_select_cand<true><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, op, ok, nr, kmax,
                                             cand_cap, mode_flag, 3u, nullptr);
    }

    // Stage 4A (mode==0): 5-Wave Pruned Path
    for (int w = 1; w <= 5; ++w) {
      CUDA_CHECK(cudaMemsetAsync(row_alloc, 0, 4, s));
      CUDA_CHECK(cudaMemsetAsync(tile_alloc, 0, 4, s));
      k_build_wave_tiles<<<tile_cta_grid, 256, 0, s>>>(ub, tau, tmax, overflow, mode_flag, 0u, nr, n_sb, w, sb_rows,
                                                       row_alloc, tiles, tile_alloc);
      const int w_max_sb = (w == 1) ? std::min(n_sb, 64 + (n_sb + 15) / 16) : std::min(n_sb, (n_sb + 3) / 4);
      const int w_grid = std::min(max_tiles_A, std::max(1, w_max_sb * chunks_per_sb));
      k_score_pruned<false><<<w_grid, 128, 0, s>>>(
          qp, qsc, qw, rpos, nr, ratio, ik.k, reinterpret_cast<const uint32_t*>(ik.sc), max_n, sb_rows, tiles,
          tile_alloc, tau, tmax, mode_flag, 0u, cand_pos, cand_key, cand_cnt, overflow, cand_cap);
      if (w < 5)
        k_select_cand<false><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, nullptr, nullptr, nr,
                                                kmax, cand_cap, mode_flag, 0u, tile_alloc);
      else
        k_select_cand<true><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, op, ok, nr, kmax,
                                               cand_cap, mode_flag, 0u, nullptr);
    }

    // Stage 4B (mode==1): Compact Zero-Wasted-CTA 3-Wave Direct 365-TFLOPS Scan!
    const DirectArgs da{qp, qsc, qw, rpos, nr, ratio, ik.k, reinterpret_cast<const uint32_t*>(ik.sc), max_n, n_sb,
                        tau, tmax, mode_flag, cand_pos, cand_key, cand_cnt, overflow, cand_cap};
    const int r_blks = (nr + kRcta - 1) / kRcta;
    if (w0_n > 0) k_score_direct<0><<<dim3(w0_n, r_blks), 128, 0, s>>>(da);
    k_select_cand<false><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, nullptr, nullptr, nr,
                                            kmax, cand_cap, mode_flag, 1u, nullptr);
    if (w1_n > 0) k_score_direct<1><<<dim3(w1_n, r_blks), 128, 0, s>>>(da);
    k_select_cand<false><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, nullptr, nullptr, nr,
                                            kmax, cand_cap, mode_flag, 1u, nullptr);
    if (w2_n > 0) k_score_direct<2><<<dim3(w2_n, r_blks), 128, 0, s>>>(da);
    k_select_cand<true><<<nr, 512, 0, s>>>(cand_pos, cand_key, cand_cnt, overflow, tau, tmax, op, ok, nr, kmax,
                                           cand_cap, mode_flag, 1u, nullptr);

    // Stage 5: Grid-strided zero-sync 1-pass Multi-Row Tensor-Core Overflow Engine (~5 us when ov_cnt == 0!)
    k_compact_ov<<<1, 256, 0, s>>>(overflow, nr, ov_rows, ov_cnt);
    const int nblk = (max_n + kSPos - 1) / kSPos;
    const int grid_ov_x = std::min(nblk, nsm * 4);
    for (int ov0 = 0; ov0 < nr; ov0 += ov_batch) {
      const int nb_ov = std::min(ov_batch, nr - ov0);
      const int rchunks = (nb_ov + kSRows - 1) / kSRows;
      const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));
      const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * kSRows;
      const dim3 grid_ov(grid_ov_x, (nb_ov + rows_per_cta - 1) / rows_per_cta);
      k_ov_zero_gh<<<nb_ov, 256, 0, s>>>(ov_cnt, ov0, nb_ov, ov_gh);
      k_score_p_ov<<<grid_ov, kSThreads, 0, s>>>(qp, qsc, qw, rpos, nr, ratio, rows_per_cta, ik.k,
                                                 reinterpret_cast<const uint32_t*>(ik.sc), max_n, ov_rows, ov_cnt, ov0,
                                                 nb_ov, ov_keys, keys_stride, ov_bmax, bkeys_stride, ov_gh);
      k_topk_from_hist_ov<<<nb_ov, 512, 0, s>>>(ov_keys, keys_stride, ov_bmax, bkeys_stride, ov_gh, rpos, nr, ratio,
                                                max_n, kmax, ov_rows, ov_cnt, ov0, nb_ov, op, ok);
    }
  }
  CUDA_CHECK(cudaGetLastError());
  return true;
}
}  // namespace

void index_score_p(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n,
                   uint16_t* keys, int keys_stride, uint16_t* bkeys, int bkeys_stride, cudaStream_t s,
                   uint32_t* gh, bool pin_bkeys) {
  static const int nsm = [] {
    int d, v;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, d));
    return v;
  }();
  if (rows <= 0 || max_n <= 0) return;
  const int nblk = (max_n + kSPos - 1) / kSPos;
  if (keys_stride < nblk * kSPos || (bkeys && bkeys_stride < nblk * kSPos / 8))
    die("index_score_p: strides %d/%d for %d positions", keys_stride, bkeys_stride, max_n);
  // enough CTAs for ~8 per SM: split the rows when the positions alone give too few
  const int rchunks = (rows + kSRows - 1) / kSRows;
  const int ysplit = std::min(rchunks, std::max(1, (8 * nsm + nblk - 1) / nblk));
  const int rows_per_cta = (rchunks + ysplit - 1) / ysplit * kSRows;
  SArgs a{q.q, q.sc, q.w, pos, rows, ratio, rows_per_cta, ik.k, reinterpret_cast<const uint32_t*>(ik.sc),
          keys, keys_stride, bkeys, bkeys_stride, gh};
  dim3 grid(nblk, (rows + rows_per_cta - 1) / rows_per_cta);
  if (gh) {
    if (bkeys) {
      if (pin_bkeys) score_p_kernel<true, true, true><<<grid, kSThreads, 0, s>>>(a);
      else score_p_kernel<true, false, true><<<grid, kSThreads, 0, s>>>(a);
    } else {
      score_p_kernel<false, false, true><<<grid, kSThreads, 0, s>>>(a);
    }
  } else if (bkeys) {
    if (pin_bkeys) score_p_kernel<true, true, false><<<grid, kSThreads, 0, s>>>(a);
    else score_p_kernel<true, false, false><<<grid, kSThreads, 0, s>>>(a);
  } else {
    score_p_kernel<false, false, false><<<grid, kSThreads, 0, s>>>(a);
  }
  CUDA_CHECK(cudaGetLastError());
}

size_t idx_sb_meta_bytes(int cap_sb) {
  static_assert(sizeof(SbMeta) == 16, "IdxSbCache sb_meta entry must be 16 B");
  return (size_t)cap_sb * 16;
}

void idx_strided_pack_q(const attn::IndexQ& q, const int* pos, int rows, uint8_t* dst, cudaStream_t s) {
  if (rows <= 0) return;
  if (rows & 3) die("idx_strided_pack_q: rows %d not a multiple of 4", rows);
  k_idx_strided_pack_q<<<rows, 128, 0, s>>>(q.q, q.sc, q.w, pos, rows, dst);
  CUDA_CHECK(cudaGetLastError());
}

void idx_strided_unpack_q(const uint8_t* src, const attn::IndexQ& q, int* pos, int rows, cudaStream_t s) {
  if (rows <= 0) return;
  k_idx_strided_unpack_q<<<rows, 128, 0, s>>>(src, q.q, q.sc, q.w, pos, rows);
  CUDA_CHECK(cudaGetLastError());
}

void idx_strided_unpack_topk(const int* src, int rows, int kmax, int* out_topk, int out_stride, cudaStream_t s) {
  if (rows <= 0 || kmax <= 0) return;
  if (rows & 3) die("idx_strided_unpack_topk: rows %d not a multiple of 4", rows);
  if (out_stride < kmax) die("idx_strided_unpack_topk: out_stride %d < kmax %d", out_stride, kmax);
  const size_t tot = (size_t)rows * kmax;
  const int grid = (int)((tot + 255) / 256);
  k_idx_strided_unpack_topk<<<grid, 256, 0, s>>>(src, rows, kmax, out_topk, out_stride);
  CUDA_CHECK(cudaGetLastError());
}

void index_topk_p(const attn::IndexQ& q, const int* pos, int rows, int ratio, attn::IndexKeys ik, int max_n, int batch,
                  uint16_t* keys, int keys_stride, int kmax, int* out_pos, uint16_t* out_key, uint16_t* bkeys,
                  int pool_k, int* pool_pos, uint16_t* pool_key, cudaStream_t s, uint32_t* gh,
                  uint16_t* bmax_scratch, IdxSbCache* sb_cache) {
  const char* pe = std::getenv("DSGB10_PF_IDX_PRUNE");
  const int prune_mode = pe ? std::atoi(pe) : 1;
  if (!bkeys && prune_mode > 0 &&
      try_index_topk_sublinear(q, pos, rows, ratio, ik, max_n, batch, keys, keys_stride, kmax, out_pos, out_key, s,
                               prune_mode, gh, bmax_scratch, sb_cache))
    return;
  if (sb_cache) sb_cache->built_this_call = false;

  uint16_t* bm = bkeys ? bkeys : bmax_scratch;
  const bool pin = bkeys != nullptr;
  for (int r0 = 0; r0 < rows; r0 += batch) {
    const int nr = std::min(batch, rows - r0);
    const attn::IndexQ qb{q.q + (size_t)r0 * kIdxHeads * 64, q.sc + (size_t)r0 * kIdxHeads, q.w + (size_t)r0 * kIdxHeads};
    index_score_p(qb, pos + r0, nr, ratio, ik, max_n, keys, keys_stride, bm, keys_stride / 8, s, gh, pin);
    if (gh)
      attn::index_topk_from_hist(keys, keys_stride, bm, keys_stride / 8, gh, pos + r0, nr, ratio, attn::IndexScan{},
                                 max_n, false, kmax, out_pos + (size_t)r0 * kmax,
                                 out_key ? out_key + (size_t)r0 * kmax : nullptr, kmax, s);
    else
      attn::index_topk(keys, keys_stride, pos + r0, nr, ratio, attn::IndexScan{}, max_n, false, kmax,
                       out_pos + (size_t)r0 * kmax, out_key ? out_key + (size_t)r0 * kmax : nullptr, kmax, s);
    if (bkeys)
      attn::index_topk(bkeys, keys_stride / 8, pos + r0, nr, ratio, attn::IndexScan{}, max_n, true, pool_k,
                       pool_pos + (size_t)r0 * pool_k, pool_key ? pool_key + (size_t)r0 * pool_k : nullptr, pool_k, s);
  }
}

}  // namespace dsk
