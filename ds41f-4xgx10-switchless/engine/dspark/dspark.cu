// DSpark draft module: kernels and host side (dspark.h, README.md).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "dspark/dspark.h"

#include <string>
#include <type_traits>
#include <vector>

#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"
#include "weights/loader.h"

namespace dspark {
namespace {

using attn::bf2f;
using attn::f2bf;
using attn::launch;
using attn::pdl_trigger;
using attn::pdl_wait;

constexpr float kEps = 1e-20f;       // rms_norm_eps
constexpr float kRouteScale = 1.5f;  // route_scale
constexpr int kHcChunks = 40;        // hc_chunks(0, 20480): each rank's 10, gathered in rank order
constexpr int kChunkBytes = 10 * kDraft * 25 * 4;
constexpr int kSplits = 3;           // sparse_attn CTAs per row: the window's 3 blocks of 64 keys
constexpr int kMarkovCtas = kVocabRank / 64;  // 505 CTAs x 8 warps x 8 rows
constexpr int kStreamBytes = kDraft * kHc * kDim * 2;
constexpr int kTopKPad = dsk::kTopK;  // dsk::moe's picks per row

// blk7: the block rows of draft() (g_nd1) and of the batch passes (g_ndb) in device memory, set once by the
// first Draft (nd_init) and read by the kernels below
__device__ int g_nd1 = kDraftModel, g_ndb = kDraftModel;
__global__ void nd_set_kernel(int a, int b) { g_nd1 = a, g_ndb = b; }
__global__ void nd_get_kernel(int* o) { o[0] = g_nd1, o[1] = g_ndb; }
__global__ void nd_set1_kernel(int a) { g_nd1 = a; }  // DSGB10_DRAFT_DYN: first in each body of the step's draft switch
__global__ void nd_setb_kernel(int b) { g_ndb = b; }  // Wave 12 DSGB10_DRAFT_WIDE_ND: per-S batch draft rows
int nd_env(const char* name, int lo = kDraftModel) {
  const char* e = getenv(name);
  if (!e || !*e) return kDraftModel;
  const int v = atoi(e);
  if (v < lo || v > kDraft) die("%s=%s: %d..%d", name, e, lo, kDraft);
  return v;
}

__nv_bfloat16* bf(uint16_t* p) { return reinterpret_cast<__nv_bfloat16*>(p); }
const __nv_bfloat16* bf(const uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); }

__device__ __forceinline__ bool better(float v, int id, float bv, int bid) { return v > bv || (v == bv && id < bid); }

// couple: the sampler's noise (model/sample.cu: mix64, unit and the two constants must stay the same there and here)
__device__ __forceinline__ uint64_t nz_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float nz_gumbel(uint64_t seed, int pos, int id) {
  const uint64_t base = nz_mix64(seed) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull);
  const uint64_t h = nz_mix64(base + (uint64_t)id * 0xD1B54A32D192ED03ull);
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}

// ---- kernels ------------------------------------------------------------------------------------------------

// torch's bf16 mean over the 4 copies: an fp32 sum in copy order, times 1/4, rounded. Block (c, r): 256 columns.
__global__ void __launch_bounds__(256) main_hidden_kernel(const uint16_t* x, int slot, uint16_t* mh) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, k = blockIdx.x * 256 + threadIdx.x;
  const uint16_t* p = x + (size_t)r * kHc * kDim + k;
  const float s = __fadd_rn(__fadd_rn(__fadd_rn(bf2f(p[0]), bf2f(p[kDim])), bf2f(p[2 * kDim])), bf2f(p[3 * kDim]));
  mh[(size_t)r * kMainK + slot * kDim + k] = f2bf(__fmul_rn(s, 0.25f));
}

// accept, kernel 1: act_quant of main_hidden's rows [0, count) for main_proj (later rows: zeros), and the anchor
// start = pos0 + count - 1. Block (c, r): 256 columns of row r; a warp is one scale block of 32.
// row0 (device, may be null): the rows start at main_hidden's row *row0 (a batch step's entry; docs/batching.md B3).
__global__ void __launch_bounds__(256) accept_prep_kernel(const uint16_t* mh, const int* count, const int* pos0,
                                                          const int* row0, uint8_t* hq, uint8_t* hs, int* start) {
  pdl_trigger();
  pdl_wait();
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const int n = *count, off = row0 ? *row0 : 0;
  if (r == 0 && c == 0) *start = *pos0 + n - 1;
  const float v = r < n ? bf2f(mh[(size_t)(r + off) * kMainK + c]) : 0.f;
  const float sc = attn::fp8_block_scale(attn::warp_max(fabsf(v)));
  hq[(size_t)r * kMainK + c] = attn::fp8_code(v, sc);
  if ((threadIdx.x & 31) == 0) hs[(size_t)r * (kMainK / 32) + c / 32] = attn::f_to_ue8m0(sc);
}

// draft, kernel 1: the block's input stream (row 0 the token at start + 1, rows 1-4 the noise token; each embedded
// and copied 4 times), the rows' positions start + 1 .. start + 5 and window bounds, the identity pre-mix, ids[0].
// Block j: row j.
__global__ void __launch_bounds__(kDim / 8) draft_prep_kernel(const int* token, const int* start,
                                                              const uint16_t* embed, uint16_t* x, int* pos, int* lo,
                                                              int* hi, float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, t = threadIdx.x;
  const int id = j == 0 ? *token : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)j * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[j * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = *start;
    pos[j] = p + 1 + j;
    lo[j] = max(0, p - (attn::kWindow - 1));
    hi[j] = p + g_nd1;
    if (j == 0) ids[0] = id;
  }
}

// draft_batch, kernel 1 (B3 phase 2a): draft_prep_kernel over a pass's rows. Block (j, q) is row kDraft q + j,
// entry ent[q]'s: its token (j = 0, tok[ent * tok_stride]) or the noise token, embedded and copied 4 times; its
// positions and window bounds from its own anchor start[ent]; the identity pre-mix; ids[8 ent] its token.
__global__ void __launch_bounds__(kDim / 8) draft_prep_batch_kernel(const int* ent, const int* tok, int tok_stride,
                                                                    const int* start, const uint16_t* embed,
                                                                    uint16_t* x, int* pos, int* lo, int* hi,
                                                                    float* pre, int* ids) {
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x, q = blockIdx.y, r = q * g_ndb + j, t = threadIdx.x;
  const int e = ent[q];
  const int id = j == 0 ? tok[e * tok_stride] : kNoiseToken;
  const uint4 v = reinterpret_cast<const uint4*>(embed + (size_t)id * kDim)[t];
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHc * kDim);
#pragma unroll
  for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + t] = v;
  if (t < kHc) pre[r * kHc + t] = t == 0 ? 1.f : 0.f;
  if (t == 0) {
    const int p = start[e];
    pos[r] = p + 1 + j;
    lo[r] = max(0, p - (attn::kWindow - 1));
    hi[r] = p + g_ndb;
    if (j == 0) ids[8 * e] = id;
  }
}

// The DSpark router (model.py Gate with 128 experts, top-3): scores sqrt(softplus(l)), top-3 of scores + bias in
// descending order (ties: the lower id), weights = score / (sum + 1e-20) * 1.5 with torch's order for a sum of
// three, (p0 + p2) + p1. dsk::moe takes 6 picks per row: picks 4-6 repeat 1-3 with the same weights (moe() builds
// each row's set of experts, so a repeat changes nothing). A warp per row. BATCH (draft_batch): a block per
// entry, block q's warps rows kDraft q .., the same arithmetic per row.
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) router3_kernel(const float* logits, const float* bias, int* idx,
                                                              float* wts, int zdup) {
  pdl_trigger();
  const int r = (BATCH ? blockIdx.x * g_ndb : 0) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  pdl_wait();
  float sc[4], key[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float l = logits[r * kExperts + lane + 32 * j];
    sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
    key[j] = sc[j] + b[j];
  }
  float picked[kTopK];
  int ids[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    float bv = -INFINITY;
    int bj = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (key[j] > bv) bv = key[j], bj = j;
    int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (better(ov, oe, bv, be)) bv = ov, be = oe;
    }
    if (be < 0 || be >= kExperts) be = k;
    ids[k] = be;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
    picked[k] = __shfl_sync(0xffffffffu, s, be & 31);
  }
  const float sum = __fadd_rn(__fadd_rn(__fadd_rn(picked[0], picked[2]), picked[1]), 1e-20f);
  if (lane < kTopKPad) {
    const int k = lane % kTopK;
    // zdup: 0 = duplicate the picks with the same weight (dsk::moe, which dedups per row);
    // 1 = duplicate with weight 0 (legacy wide moe_prefill); 2 = idx = -1, wts = 0 (wide moe_prefill skips it).
    if (zdup >= 2 && lane >= kTopK) {
      idx[r * kTopKPad + lane] = -1;
      wts[r * kTopKPad + lane] = 0.f;
    } else {
      idx[r * kTopKPad + lane] = ids[k];
      // zdup (the wide pass's moe_prefill counts every pick): the repeats weigh 0, adding +0 to each row's sum
      wts[r * kTopKPad + lane] =
          zdup == 1 && lane >= kTopK ? 0.f : __fmul_rn(__fdiv_rn(picked[k], sum), kRouteScale);
    }
  }
}

// Drafter-only OEA router (DSGB10_DRAFT_OEA=K0,KP[,MINR], e.g. 2,8 or 2,8,20; MIT-adapted from Thor TP4
// router3_wide_oea_kernel): keeps each draft row's top k0 experts exact and prefers the pass's shared core
// experts among top kp for the remaining kTopK - k0 picks. 100% lossless on the target model (drafter proposals
// only). MINR (default 3): only runs OEA for passes of at least MINR rows, so solo passes (R=5..7) can stay exact.
__global__ void __launch_bounds__(512) router3_oea_kernel(int R, int oea_k0, int oea_kp, int oea_minr,
                                                          const float* logits, const float* bias, int* idx,
                                                          float* wts, int zdup) {
  __shared__ uint32_t cmask[4];
  __shared__ int s_cand_id[16][12];
  __shared__ float s_cand_sc[16][12];
  __shared__ int s_ids[16][kTopK];
  __shared__ float s_picked[16][kTopK];
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < 4) cmask[threadIdx.x] = 0u;
  __syncthreads();  // cmask zeroed before any warp's first-loop atomicOr
  float b[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) b[j] = bias[lane + 32 * j];
  pdl_wait();
  const bool use_oea = oea_k0 > 0 && oea_k0 < kTopK && oea_kp >= kTopK && R >= oea_minr;
  if (use_oea) {
    for (int r = warp; r < R; r += 16) {
      float sc[4], key[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float l = logits[(size_t)r * kExperts + lane + 32 * j];
        sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
        key[j] = sc[j] + b[j];
      }
      for (int k = 0; k < oea_k0; ++k) {
        float bv = -INFINITY;
        int bj = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (key[j] > bv) bv = key[j], bj = j;
        int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (better(ov, oe, bv, be)) bv = ov, be = oe;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (lane + 32 * j == be) key[j] = -INFINITY;
        if (be < 0 || be >= kExperts) be = k;
        if (lane == 0 && be < kExperts) atomicOr(&cmask[be >> 5], 1u << (be & 31));
      }
    }
    __syncthreads();
  }
  for (int r = warp; r < R; r += 16) {
    float sc[4], key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float l = logits[(size_t)r * kExperts + lane + 32 * j];
      sc[j] = sqrtf(l > 20.f ? l : log1pf(expf(l)));
      key[j] = sc[j] + b[j];
    }
    const int k_exact = use_oea ? oea_k0 : kTopK;
    for (int k = 0; k < k_exact; ++k) {
      float bv = -INFINITY;
      int bj = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (key[j] > bv) bv = key[j], bj = j;
      int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (better(ov, oe, bv, be)) bv = ov, be = oe;
      }
      float s = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
      const float ps = __shfl_sync(0xffffffffu, s, be & 31);
      if (be < 0 || be >= kExperts) be = k;
      if (lane == 0) {
        s_ids[warp][k] = be;
        s_picked[warp][k] = ps;
      }
    }
    if (use_oea) {
      const int extra = min(oea_kp - oea_k0, 12);
      for (int p = 0; p < extra; ++p) {
        float bv = -INFINITY;
        int bj = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (key[j] > bv) bv = key[j], bj = j;
        int be = bv == -INFINITY ? 1 << 30 : lane + 32 * bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (better(ov, oe, bv, be)) bv = ov, be = oe;
        }
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          if (lane + 32 * j == be) s = sc[j], key[j] = -INFINITY;
        const float ps = __shfl_sync(0xffffffffu, s, be & 31);
        if (be < 0 || be >= kExperts) be = p;
        if (lane == 0) {
          s_cand_id[warp][p] = be;
          s_cand_sc[warp][p] = ps;
        }
      }
      if (lane == 0) {
        uint32_t used = 0u;
        for (int k = oea_k0; k < kTopK; ++k) {
          int chosen = -1;
          for (int p = 0; p < extra; ++p) {
            const int cid = s_cand_id[warp][p];
            if ((used & (1u << p)) == 0u && cid < kExperts && ((cmask[cid >> 5] >> (cid & 31)) & 1u)) {
              chosen = p;
              break;
            }
          }
          if (chosen < 0) {
            for (int p = 0; p < extra; ++p) {
              if ((used & (1u << p)) == 0u) {
                chosen = p;
                break;
              }
            }
          }
          used |= (1u << chosen);
          s_ids[warp][k] = s_cand_id[warp][chosen];
          s_picked[warp][k] = s_cand_sc[warp][chosen];
        }
      }
    }
    __syncwarp();
    const float sum = __fadd_rn(__fadd_rn(__fadd_rn(s_picked[warp][0], s_picked[warp][2]), s_picked[warp][1]), 1e-20f);
    if (lane < kTopKPad) {
      const int k = lane % kTopK;
      if (zdup >= 2 && lane >= kTopK) {
        idx[(size_t)r * kTopKPad + lane] = -1;
        wts[(size_t)r * kTopKPad + lane] = 0.f;
      } else {
        idx[(size_t)r * kTopKPad + lane] = s_ids[warp][k];
        wts[(size_t)r * kTopKPad + lane] =
            zdup == 1 && lane >= kTopK ? 0.f : __fmul_rn(__fdiv_rn(s_picked[warp][k], sum), kRouteScale);
      }
    }
  }
}

struct DraftOea {
  int k0 = 0, kp = 0, min_rows = 3;
};
DraftOea draft_oea_cfg() {
  static const DraftOea cfg = [] {
    DraftOea c{};
    if (const char* e = getenv("DSGB10_DRAFT_OEA"); e && *e) {
      int k0 = 0, kp = 0, minr = 3;
      const int n = std::sscanf(e, "%d,%d,%d", &k0, &kp, &minr);
      if ((n == 2 || n == 3) && k0 > 0 && k0 < kTopK && kp >= kTopK && minr >= 1)
        c.k0 = k0, c.kp = kp, c.min_rows = minr;
    }
    return c;
  }();
  return cfg;
}

// Wide-pass duplicate-pick handling: DSGB10_DRAFT_SKIP_DUP=0 reverts to the legacy zero-weight duplicate picks
// (zdup = 1) for A/B; default ON writes idx = -1, wts = 0 for picks 3..5 (zdup = 2) so moe_prefill skips them.
int draft_skip_dup_cfg() {
  static const int cfg = [] {
    const char* e = getenv("DSGB10_DRAFT_SKIP_DUP");
    return (!e || !*e || std::atoi(e) != 0) ? 2 : 1;
  }();
  return cfg;
}

// Step j of the Markov chain on this rank's vocab slice: the Markov embedding e of the step's token (ids[0] for
// j = 0, else the gathered argmax of step j - 1; forced[j] when given), bias = head slice . e (fp32), dl[j] =
// logits[j] + bias, and dl[j]'s argmax (ties: the lowest id). A warp per L2 row group of 8 rows: lane l holds 8
// values of row l/4 per 512-byte chunk; the last CTA to finish reduces the CTAs' candidates into cand[j].
// F8: the Markov head as markov_fp8() lays it out (mhead e4m3, mscale its 32x32 blocks' ue8m0), the same values
// per lane: each decoded to fp32 times its block's scale (exact) and multiplied in the same order, so the bias
// is sim_fp8_l2's bit for bit.
// BATCH (draft_batch): grid (CTAs, entries); entry q = blockIdx.y works on its own row kDraft q + j of logits, dl
// and emb, its ids (ids + 8 ent[q]), column q of the pass's candidates [j][4] (gcand, cand), its own CTA
// candidates and counter: the chain of each entry as alone, in the same order. Without BATCH every offset is
// zero and the kernel is the one-session one.
struct CfStat {
  float m1, m2, sum;
  int id1;
};

__device__ __forceinline__ CfStat cf_merge(CfStat a, CfStat b) {
  if (b.m1 == -INFINITY) return a;
  if (a.m1 == -INFINITY) return b;
  const float M = fmaxf(a.m1, b.m1);
  float S2 = -INFINITY;
  int id1 = a.id1;
  if (better(b.m1, b.id1, a.m1, a.id1)) {
    id1 = b.id1;
    S2 = fmaxf(a.m1, b.m2);
  } else {
    S2 = fmaxf(b.m1, a.m2);
  }
  const float sum = __fmaf_rn(a.sum, expf(a.m1 - M), b.sum * expf(b.m1 - M));
  return CfStat{M, S2, sum, id1};
}

__device__ __forceinline__ float2 e4m3x2_to_f2(uint16_t u16) {
  const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)u16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

__device__ __forceinline__ uint64_t mk_l2_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint64_t mk_l2_first() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint4 mk_ldg_u4(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ float mk_ldg_f32_ef(const void* p, uint64_t pol) {
  float r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(r) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ float2 mk_ldg_f32x2_ef(const void* p, uint64_t pol) {
  float2 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;"
               : "=f"(r.x), "=f"(r.y)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ void mk_st_cs_f32(float* p, float v) {
  asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory");
}

template <bool F8, bool BATCH>
__global__ void __launch_bounds__(256, 3) markov_kernel(int j, const int* ids, const Cand* gcand, const int* forced,
                                                     const uint16_t* membed, const uint8_t* mhead,
                                                     const uint8_t* mscale, const float* logits, float* dl,
                                                     float* bias_out, uint16_t* emb, Cand* cta, Cand* cand,
                                                     unsigned* counter, int vbase, const int* ent,
                                                     const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                     CfStat* cf_cta, float* cf_rec) {
  __shared__ float e[kMarkov];
  __shared__ Cand red[8];
  __shared__ CfStat s_cf[8];
  __shared__ bool last;
  const bool do_cf = !BATCH && cf_cta != nullptr && cf_rec != nullptr && j < kCfD;
  pdl_trigger();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = blockIdx.x * 8 + warp;
  const int q = BATCH ? blockIdx.y : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int en = BATCH ? ent[q] : 0;  // couple: the entry (its sampling, its anchor)
  if constexpr (BATCH) {
    ids += 8 * ent[q];
    cta += q * kMarkovCtas;
    counter += q;
  }
  const uint64_t pol_last = mk_l2_last(), pol_first = mk_l2_first();
  uint4 w[F8 ? 4 : 8];
  uint2 ws = make_uint2(0, 0);
  if constexpr (F8) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      w[p] = mk_ldg_u4(mhead + (size_t)g * 2048 + p * 512 + lane * 16, pol_last);
    ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc)
      w[kc] = mk_ldg_u4(mhead + (size_t)g * 4096 + kc * 512 + lane * 16, pol_last);
  }
  pdl_wait();
  int tok = forced ? forced[j] : j == 0 ? ids[0] : gcand[(j - 1) * cs + q].id;
  if (tok < 0 || tok >= kVocab) tok = 0;
  if (threadIdx.x < kMarkov / 2) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov)[threadIdx.x];
    e[2 * threadIdx.x] = bf2f(v & 0xFFFF);
    e[2 * threadIdx.x + 1] = bf2f(v >> 16);
    if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + jr * kMarkov)[threadIdx.x] = v;
  }
  __syncthreads();
  float acc = 0.f;
  const int e0 = (lane & 3) * 8;
  if constexpr (F8) {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
      const uint32_t u0 = kc & 1 ? w[kc / 2].z : w[kc / 2].x;
      const uint32_t u1 = kc & 1 ? w[kc / 2].w : w[kc / 2].y;
      const int ek = kc * 32 + e0;
      const float2 f0 = e4m3x2_to_f2((uint16_t)(u0 & 0xffffu));
      const float2 f1 = e4m3x2_to_f2((uint16_t)(u0 >> 16));
      const float2 f2 = e4m3x2_to_f2((uint16_t)(u1 & 0xffffu));
      const float2 f3 = e4m3x2_to_f2((uint16_t)(u1 >> 16));
      acc = fmaf(__fmul_rn(f0.x, sc), e[ek + 0], acc);
      acc = fmaf(__fmul_rn(f0.y, sc), e[ek + 1], acc);
      acc = fmaf(__fmul_rn(f1.x, sc), e[ek + 2], acc);
      acc = fmaf(__fmul_rn(f1.y, sc), e[ek + 3], acc);
      acc = fmaf(__fmul_rn(f2.x, sc), e[ek + 4], acc);
      acc = fmaf(__fmul_rn(f2.y, sc), e[ek + 5], acc);
      acc = fmaf(__fmul_rn(f3.x, sc), e[ek + 6], acc);
      acc = fmaf(__fmul_rn(f3.y, sc), e[ek + 7], acc);
    }
  } else {
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
      const uint32_t u[4] = {w[kc].x, w[kc].y, w[kc].z, w[kc].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(bf2f(u[i] & 0xFFFF), e[kc * 32 + e0 + 2 * i], acc);
        acc = fmaf(bf2f(u[i] >> 16), e[kc * 32 + e0 + 2 * i + 1], acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  const int row = g * 8 + (lane >> 2);
  float v = __fadd_rn(mk_ldg_f32_ef(logits + (size_t)jr * kVocabRank + row, pol_first), acc);
  if ((lane & 3) == 0) {
    if (dl) mk_st_cs_f32(dl + (size_t)jr * kVocabRank + row, v);
    if (bias_out) bias_out[(size_t)jr * kVocabRank + row] = acc;
  }
  const float vr = v;
  int id = vbase + row;
  bool got_argmax = false;
  if (do_cf) {
    float cm1 = vr;
    int cid1 = id;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, cm1, o);
      const int oid = __shfl_xor_sync(0xffffffffu, cid1, o);
      if (better(ov, oid, cm1, cid1)) cm1 = ov, cid1 = oid;
    }
    float cm2 = (id == cid1) ? -INFINITY : vr;
    float csum = ((lane & 3) == 0) ? expf(vr - cm1) : 0.f;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      cm2 = fmaxf(cm2, __shfl_xor_sync(0xffffffffu, cm2, o));
      csum += __shfl_xor_sync(0xffffffffu, csum, o);
    }
    if (lane == 0) s_cf[warp] = CfStat{cm1, cm2, csum, cid1};
    if (!nz) {
      v = cm1;
      id = cid1;
      got_argmax = true;
    }
  }
  if (!got_argmax) {
    if (nz) {  // couple: a sampled entry on the Gumbel path picks by its own noise (the lanes that reach the reduction)
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel) && (lane & 3) == 0)
        v = v * (ctd.inv[j] / sp.temperature) + nz_gumbel(sp.seed, start[en] + 1 + j, id);
    }
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
  }
  if (lane == 0) red[warp] = {v, id};
  __syncthreads();
  if (threadIdx.x == 0) {
    Cand b = red[0];
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    cta[blockIdx.x] = b;
    if (do_cf) {
      CfStat cs_b = s_cf[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) cs_b = cf_merge(cs_b, s_cf[i]);
      cf_cta[blockIdx.x] = cs_b;
    }
    __threadfence();
    last = atomicAdd(counter, 1u) == gridDim.x - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  Cand b{-INFINITY, 1 << 30};
  CfStat cs_t{-INFINITY, -INFINITY, 0.f, 1 << 30};
  for (int i = threadIdx.x; i < (int)gridDim.x; i += blockDim.x) {
    const float cv = __ldcg(&cta[i].v);
    const int ci = __ldcg(&cta[i].id);
    if (better(cv, ci, b.v, b.id)) b = {cv, ci};
    if (do_cf) {
      CfStat t;
      t.m1 = __ldcg(&cf_cta[i].m1);
      t.m2 = __ldcg(&cf_cta[i].m2);
      t.sum = __ldcg(&cf_cta[i].sum);
      t.id1 = __ldcg(&cf_cta[i].id1);
      cs_t = cf_merge(cs_t, t);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
    if (better(ov, oid, b.v, b.id)) b = {ov, oid};
    if (do_cf) {
      CfStat ocs;
      ocs.m1 = __shfl_xor_sync(0xffffffffu, cs_t.m1, o);
      ocs.m2 = __shfl_xor_sync(0xffffffffu, cs_t.m2, o);
      ocs.sum = __shfl_xor_sync(0xffffffffu, cs_t.sum, o);
      ocs.id1 = __shfl_xor_sync(0xffffffffu, cs_t.id1, o);
      cs_t = cf_merge(cs_t, ocs);
    }
  }
  if (lane == 0) {
    red[warp] = b;
    if (do_cf) s_cf[warp] = cs_t;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 8; ++i)
      if (better(red[i].v, red[i].id, b.v, b.id)) b = red[i];
    if (b.id < 0 || b.id >= kVocab) b.id = 0;
    cand[j * cs + q] = b;
    if (do_cf) {
      CfStat cs_f = s_cf[0];
#pragma unroll
      for (int i = 1; i < 8; ++i) cs_f = cf_merge(cs_f, s_cf[i]);
      cf_rec[4 * j] = cs_f.m1;
      cf_rec[4 * j + 1] = cs_f.m2;
      cf_rec[4 * j + 2] = cs_f.sum;
      cf_rec[4 * j + 3] = 0.f;
    }
    *counter = 0;
  }
}

// Wide single-read FP8 Markov kernel (Wave 1E Branch B):
// 1. Dynamic shared memory supports kMarkovChunk = 126 (72.6 KB <= 99 KB on GB10) so S <= 126 runs in ONE single launch.
// 2. Hoists FP8->BF16 weight dequant (e4m3 * ue8m0 is 100% bit-exact in BF16!) OUT of the m-entry loop: eliminates 63x-125x
//    redundant software FP8 bit-decodes while producing bit-identical FP32 accumulators (0.0000 KL delta).
// Wave 1F: Tensor Core mma.sync.m16n8k16 BF16 wide Markov kernel (V2: 4.19x-4.59x faster than scalar bf2f!).
// 32-entry static smem waves (22.5 KiB total -> 3 CTAs/SM = 3x occupancy!), 1 single launch for ALL m<=kWideEnts (224),
// overlapped __ldg(logits) before 16 HMMAs, 0-way bank-conflict padded s_emb (stride 264 bf16), and 2-expf quad CfStat.
constexpr int kMarkovWave = 32;                // 32 entries per smem wave (22.5 KiB static smem -> 3 CTAs/SM on GB10)
constexpr int kMarkovEmbStride = kMarkov + 8;  // 264 uint16_t = 528 B (16B aligned, 0-way bank conflict)
__global__ void __launch_bounds__(256, 3) markov_wide_kernel(int j, int q0, int m, const int* ids, const Cand* gcand,
                                                             const uint16_t* membed, const uint8_t* mhead,
                                                             const uint8_t* mscale, const float* logits,
                                                             uint16_t* emb, Cand* cta, Cand* cand,
                                                             unsigned* counter, int vbase, const int* ent,
                                                             const NoiseSamp* nz, const int* start, CoupleTd ctd,
                                                             CfStat* cf_cta, float* cf_rec, int cf_nd) {
  __shared__ __align__(16) uint16_t s_emb[kMarkovWave][kMarkovEmbStride];  // 16,896 B
  __shared__ __align__(16) Cand s_red[kMarkovWave][8];                     //  2,048 B
  __shared__ __align__(16) CfStat s_cf[kMarkovWave][8];                    //  4,096 B
  __shared__ float s_nz_scale[kMarkovWave];                                //    128 B (wave-hoisted Gumbel scale; <=0 off)
  __shared__ uint64_t s_nz_seed[kMarkovWave];                              //    256 B
  __shared__ int s_nz_pos[kMarkovWave];                                    //    128 B (Total 23.0 KiB -> 3 CTAs/SM!)
  __shared__ bool last;
  const bool do_cf = cf_rec != nullptr && j < kCfD;
  pdl_trigger();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = blockIdx.x * 8 + warp;
  const int groupID = lane >> 2, t = lane & 3;
  const uint64_t pol_last = mk_l2_last(), pol_first = mk_l2_first();
  uint4 w[4];
#pragma unroll
  for (int p = 0; p < 4; ++p)
    w[p] = mk_ldg_u4(mhead + (size_t)g * 2048 + p * 512 + lane * 16, pol_last);
  const uint2 ws = __ldg(reinterpret_cast<const uint2*>(mscale + (size_t)(g / 4) * 8));
  // Hoist bit-exact FP8*ue8m0 -> packed bf16x2 AND transpose across each 4-lane quad directly into
  // mma.sync.m16n8k16 B-fragment register layout (32 regs/thread, 24 shuffles total, runs under PDL wait).
  uint32_t wf2[32];
  const int base_lane = lane & ~3;
#pragma unroll
  for (int kc = 0; kc < 8; ++kc) {
    const float sc = attn::ue8m0_to_f((uint8_t)((kc < 4 ? ws.x : ws.y) >> (8 * (kc & 3))));
    const uint32_t u[2] = {kc & 1 ? w[kc / 2].z : w[kc / 2].x, kc & 1 ? w[kc / 2].w : w[kc / 2].y};
    uint32_t r[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const uint32_t uw = u[p >> 1];
      const float2 fp = e4m3x2_to_f2((uint16_t)((uw >> ((p & 1) * 16)) & 0xffffu));
      const uint16_t b0 = f2bf(__fmul_rn(fp.x, sc));
      const uint16_t b1 = f2bf(__fmul_rn(fp.y, sc));
      r[p] = (uint32_t)b0 | ((uint32_t)b1 << 16);
    }
    // 3-shuffle quad rotation: thread t receives s's r[t] for s = 0..3 -> {ks0.b0, ks0.b1, ks1.b0, ks1.b1}.
    const uint32_t p0 = (t == 0) ? r[0] : (t == 1) ? r[1] : (t == 2) ? r[2] : r[3];
    const uint32_t p1 = (t == 0) ? r[1] : (t == 1) ? r[2] : (t == 2) ? r[3] : r[0];
    const uint32_t p2 = (t == 0) ? r[2] : (t == 1) ? r[3] : (t == 2) ? r[0] : r[1];
    const uint32_t p3 = (t == 0) ? r[3] : (t == 1) ? r[0] : (t == 2) ? r[1] : r[2];
    const uint32_t q_0 = p0;
    const uint32_t q_1 = __shfl_sync(0xffffffffu, p1, base_lane | ((t - 1) & 3));
    const uint32_t q_2 = __shfl_sync(0xffffffffu, p2, base_lane | ((t - 2) & 3));
    const uint32_t q_3 = __shfl_sync(0xffffffffu, p3, base_lane | ((t - 3) & 3));
    wf2[kc * 4 + 0] = (t == 0) ? q_0 : (t == 1) ? q_1 : (t == 2) ? q_2 : q_3;
    wf2[kc * 4 + 1] = (t == 0) ? q_3 : (t == 1) ? q_0 : (t == 2) ? q_1 : q_2;
    wf2[kc * 4 + 2] = (t == 0) ? q_2 : (t == 1) ? q_3 : (t == 2) ? q_0 : q_1;
    wf2[kc * 4 + 3] = (t == 0) ? q_1 : (t == 1) ? q_2 : (t == 2) ? q_3 : q_0;
  }
  pdl_wait();
  const int col0 = g * 8 + 2 * t;
  const int id0 = vbase + col0, id1 = id0 + 1;
  const unsigned qmask = 0xfu << (groupID * 4);
  auto finish_entry = [&](int lq, int q, float2 lg, float acc0, float acc1) {
    const float vr0 = __fadd_rn(lg.x, acc0);
    const float vr1 = __fadd_rn(lg.y, acc1);
    if (do_cf) {
      // 2-expf quad CfStat (3x fewer expf than cf_merge inside quad): find max cm1 first, then cm2 + sum_exp.
      float cm1 = vr0;
      int cid1 = id0;
      if (better(vr1, id1, vr0, id0)) cm1 = vr1, cid1 = id1;
#pragma unroll
      for (int o = 2; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(qmask, cm1, o);
        const int oid = __shfl_xor_sync(qmask, cid1, o);
        if (better(ov, oid, cm1, cid1)) cm1 = ov, cid1 = oid;
      }
      float cm2 = fmaxf(id0 == cid1 ? -INFINITY : vr0, id1 == cid1 ? -INFINITY : vr1);
      float csum = __fadd_rn(expf(vr0 - cm1), expf(vr1 - cm1));
#pragma unroll
      for (int o = 2; o >= 1; o >>= 1) {
        cm2 = fmaxf(cm2, __shfl_xor_sync(qmask, cm2, o));
        csum += __shfl_xor_sync(qmask, csum, o);
      }
      if (t == 0) s_cf[lq][warp] = CfStat{cm1, cm2, csum, cid1};
    }
    float v0 = vr0, v1 = vr1;
    if (nz) {
      const float scale = s_nz_scale[lq];
      if (scale > 0.f) {
        const uint64_t seed = s_nz_seed[lq];
        const int pos = s_nz_pos[lq];
        v0 = v0 * scale + nz_gumbel(seed, pos, id0);
        v1 = v1 * scale + nz_gumbel(seed, pos, id1);
      }
    }
    float v = v0;
    int id = id0;
    if (better(v1, id1, v0, id0)) v = v1, id = id1;
#pragma unroll
    for (int o = 2; o >= 1; o >>= 1) {
      const float ov = __shfl_xor_sync(qmask, v, o);
      const int oid = __shfl_xor_sync(qmask, id, o);
      if (better(ov, oid, v, id)) v = ov, id = oid;
    }
    if (t == 0) s_red[lq][warp] = {v, id};
  };

  for (int w0 = 0; w0 < m; w0 += kMarkovWave) {
    const int wm = min(kMarkovWave, m - w0);
    const int wpad = (wm + 15) & ~15;
    const int total_u32 = wpad * (kMarkov / 2);
    for (int idx = tid; idx < total_u32; idx += 256) {
      const int lq = idx / (kMarkov / 2);
      const int k2 = idx % (kMarkov / 2);
      if (lq < wm) {
        const int q = q0 + w0 + lq;
        const int en = ent[q];
        int tok = j == 0 ? ids[8 * en] : gcand[(j - 1) * kCandStride + q].id;
        if (tok < 0 || tok >= kVocab) tok = 0;
        const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(membed + (size_t)tok * kMarkov) + k2);
        reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = v;
        if (blockIdx.x == 0) reinterpret_cast<uint32_t*>(emb + (size_t)(q * g_ndb + j) * kMarkov)[k2] = v;
      } else {
        reinterpret_cast<uint32_t*>(s_emb[lq])[k2] = 0u;
      }
    }
    if (nz && tid < wm) {
      const int en = ent[q0 + w0 + tid];
      const NoiseSamp sp = nz[en];
      if (sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel)) {
        s_nz_scale[tid] = ctd.inv[j] / sp.temperature;
        s_nz_seed[tid] = sp.seed;
        s_nz_pos[tid] = start[en] + 1 + j;
      } else {
        s_nz_scale[tid] = 0.f;
      }
    }
    __syncthreads();
    for (int lq0 = 0; lq0 < wm; lq0 += 16) {
      const int lqA = lq0 + groupID, lqB = lqA + 8;
      const int qA = q0 + w0 + lqA, qB = q0 + w0 + lqB;
      // Issue evict_first logits loads BEFORE the 16 HMMA instructions (hides latency AND keeps 8.27MB mhead in L2!)
      const float2 lgA = (lqA < wm) ? mk_ldg_f32x2_ef(logits + (size_t)(qA * g_ndb + j) * kVocabRank + col0, pol_first)
                                    : make_float2(0.f, 0.f);
      const float2 lgB = (lqB < wm) ? mk_ldg_f32x2_ef(logits + (size_t)(qB * g_ndb + j) * kVocabRank + col0, pol_first)
                                    : make_float2(0.f, 0.f);
      const uint32_t* eA = reinterpret_cast<const uint32_t*>(s_emb[lqA]);
      const uint32_t* eB = reinterpret_cast<const uint32_t*>(s_emb[lqB]);
      float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
      for (int ks = 0; ks < 16; ++ks) {
        const int k2 = ks * 8 + t;
        const uint32_t a0 = eA[k2];
        const uint32_t a1 = eB[k2];
        const uint32_t a2 = eA[k2 + 4];
        const uint32_t a3 = eB[k2 + 4];
        const uint32_t b0 = wf2[2 * ks];
        const uint32_t b1 = wf2[2 * ks + 1];
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      if (lqA < wm) finish_entry(lqA, qA, lgA, d0, d1);
      if (lqB < wm) finish_entry(lqB, qB, lgB, d2, d3);
    }
    __syncthreads();
    if (tid < wm) {
      Cand b = s_red[tid][0];
#pragma unroll
      for (int i = 1; i < 8; ++i)
        if (better(s_red[tid][i].v, s_red[tid][i].id, b.v, b.id)) b = s_red[tid][i];
      cta[(q0 + w0 + tid) * kMarkovCtas + blockIdx.x] = b;
      if (do_cf) {
        CfStat cs = s_cf[tid][0];
#pragma unroll
        for (int i = 1; i < 8; ++i) cs = cf_merge(cs, s_cf[tid][i]);
        cf_cta[(q0 + w0 + tid) * kMarkovCtas + blockIdx.x] = cs;
      }
    }
    __syncthreads();
  }
  __threadfence();
  if (tid == 0) last = atomicAdd(counter, 1u) == gridDim.x - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  for (int lq = warp; lq < m; lq += 8) {
    const int q = q0 + lq;
    Cand b{-INFINITY, 1 << 30};
    CfStat cs{-INFINITY, -INFINITY, 0.f, 1 << 30};
    const Cand* cq = cta + q * kMarkovCtas;
    const CfStat* cfq = do_cf ? cf_cta + q * kMarkovCtas : nullptr;
    for (int i = lane; i < (int)gridDim.x; i += 32) {
      const float cv = __ldcg(&cq[i].v);
      const int ci = __ldcg(&cq[i].id);
      if (better(cv, ci, b.v, b.id)) b = {cv, ci};
      if (do_cf) {
        CfStat t;
        t.m1 = __ldcg(&cfq[i].m1);
        t.m2 = __ldcg(&cfq[i].m2);
        t.sum = __ldcg(&cfq[i].sum);
        t.id1 = __ldcg(&cfq[i].id1);
        cs = cf_merge(cs, t);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, b.v, o);
      const int oid = __shfl_xor_sync(0xffffffffu, b.id, o);
      if (better(ov, oid, b.v, b.id)) b = {ov, oid};
      if (do_cf) {
        CfStat ocs;
        ocs.m1 = __shfl_xor_sync(0xffffffffu, cs.m1, o);
        ocs.m2 = __shfl_xor_sync(0xffffffffu, cs.m2, o);
        ocs.sum = __shfl_xor_sync(0xffffffffu, cs.sum, o);
        ocs.id1 = __shfl_xor_sync(0xffffffffu, cs.id1, o);
        cs = cf_merge(cs, ocs);
      }
    }
    if (lane == 0) {
      if (b.id < 0 || b.id >= kVocab) b.id = 0;
      cand[j * kCandStride + q] = b;
      if (do_cf) {
        float* dst = cf_rec + (q * cf_nd + j) * 4;
        dst[0] = cs.m1, dst[1] = cs.m2, dst[2] = cs.sum, dst[3] = 0.f;
      }
    }
  }
  __syncthreads();
  if (tid == 0) *counter = 0;
}

// The confidence head: conf[j] = [x_j, e_j] . w in fp32 (x_j the head's input before its norm, e_j the Markov
// embedding of ids[j]); survival[j] = prod_{k <= j} sigmoid(conf[k]) at conf + 8; ids[1..5] = the drafts. A warp
// per row. BATCH (draft_batch): a block per entry, block q over rows kDraft q .. of hx and emb, column q of the
// candidates [j][4], into entry ent[q]'s ids (ids + 8 ent[q]) and conf (conf + 16 ent[q]).
template <bool BATCH>
__global__ void __launch_bounds__(32 * kDraft) conf_kernel(const uint16_t* hx, const uint16_t* emb,
                                                           const uint16_t* w, const Cand* gcand, int* ids,
                                                           float* conf, const int* ent, const NoiseSamp* nz, float ca,
                                                           float cb) {
  __shared__ float c[kDraft];
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q = BATCH ? blockIdx.x : 0, jr = BATCH ? q * g_ndb + j : j, cs = BATCH ? kCandStride : 1;
  const int nd = BATCH ? g_ndb : g_nd1;
  const int en = BATCH ? ent[q] : 0;
  if constexpr (BATCH) {
    const int e = ent[q];
    ids += 8 * e;
    conf += 16 * e;
  }
  float acc = 0.f;
  auto dot8 = [&](const uint16_t* a, const uint16_t* b) {
    const uint4 x = *reinterpret_cast<const uint4*>(a), y = *reinterpret_cast<const uint4*>(b);
    const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, ys[4] = {y.x, y.y, y.z, y.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      acc = fmaf(bf2f(xs[i] & 0xFFFF), bf2f(ys[i] & 0xFFFF), acc);
      acc = fmaf(bf2f(xs[i] >> 16), bf2f(ys[i] >> 16), acc);
    }
  };
  for (int k = lane * 8; k < kDim; k += 256) dot8(hx + (size_t)jr * kDim + k, w + k);
  dot8(emb + jr * kMarkov + lane * 8, w + kDim + lane * 8);
  acc = attn::warp_sum(acc);
  if (lane == 0) {
    c[j] = acc;
    conf[j] = acc;
    ids[1 + j] = gcand[j * cs + q].id;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float p = 1.f;
    // couple (DSGB10_GCOUPLE_CFB): a coupled entry's survival from A c + B (conf[] keeps the head's logit)
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[en];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    for (int i = 0; i < nd; ++i) {
      p *= 1.f / (1.f + expf(-(cpl ? __fmaf_rn(ca, c[i], cb) : c[i])));
      conf[8 + i] = p;
    }
    for (int i = nd; i < kDraft; ++i) conf[8 + i] = 0.f;
  }
}

// ---- EXPERIMENT, bench only: the probe (Draft::probe; docs/engine.md, "Draft trees") ------------------------

// a rank's record per depth, in words: its top kProbeK (value, id), its max and sum of exp(v - max), path[j]'s
// logit and whether the rank's slice holds path[j]
constexpr int kProbeRec = 2 * kProbeK + 4;
constexpr int kProbeBytes = kDraft * kProbeRec * 4;

__device__ __forceinline__ void warp_best(float& v, int& id) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, v, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    if (better(ov, oid, v, id)) v = ov, id = oid;
  }
}
// the block's best (value, id) by better(), in every thread; sv, si: 32 entries of shared memory
__device__ void block_best(float& v, int& id, float* sv, int* si) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  warp_best(v, id);
  __syncthreads();
  if (lane == 0) sv[warp] = v, si[warp] = id;
  __syncthreads();
  v = lane < nw ? sv[lane] : -INFINITY;
  id = lane < nw ? si[lane] : (1 << 30);
  warp_best(v, id);
}
// the block's sum, in every thread
__device__ float block_sum(float v, float* sv) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
  v = attn::warp_sum(v);
  __syncthreads();
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  return attn::warp_sum(lane < nw ? sv[lane] : 0.f);
}

// The Markov chain's tokens along the path: the anchor's token, then path[0 .. 3] (a missing one: any id; the
// depths after it have no path token).
__global__ void probe_prep_kernel(const int* ids, const int* path, int* forced) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j < kDraft) forced[j] = j == 0 ? ids[0] : max(path[j - 1], 0);
}

// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: the top kProbeK in kProbeK passes,
// each taking the best below the one before (better() is a strict order).
__global__ void __launch_bounds__(1024) probe_topk_kernel(const float* dl, const int* path, int vbase, float* rec) {
  __shared__ float sv[32];
  __shared__ int si[32];
  pdl_trigger();
  pdl_wait();
  const int j = blockIdx.x;
  const float* x = dl + (size_t)j * kVocabRank;
  float* out = rec + j * kProbeRec;
  float m = -INFINITY;
  int unused = 0;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) m = fmaxf(m, x[i]);
  block_best(m, unused, sv, si);
  float s = 0.f;
  for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) s += expf(x[i] - m);
  s = block_sum(s, sv);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int i = threadIdx.x; i < kVocabRank; i += blockDim.x) {
      const float v = x[i];
      const int id = vbase + i;
      if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
    }
    block_best(bv, bi, sv, si);
    if (threadIdx.x == 0) out[2 * k] = bv, out[2 * k + 1] = __int_as_float(bi);
    pv = bv, pi = bi;
  }
  if (threadIdx.x == 0) {
    const int t = path[j];
    const bool mine = t >= vbase && t < vbase + kVocabRank;
    out[2 * kProbeK] = m;
    out[2 * kProbeK + 1] = s;
    out[2 * kProbeK + 2] = mine ? x[t - vbase] : -INFINITY;
    out[2 * kProbeK + 3] = __int_as_float(mine ? 1 : 0);
  }
}

// Every rank's records (gathered in rank order) -> ProbeOut, a thread per depth: the top kProbeK of the ranks'
// candidates, the log-sum-exp over the ranks in rank order, path[j]'s probability and rank.
__global__ void probe_merge_kernel(const float* grec, const int* path, const float* conf, ProbeOut* out) {
  pdl_trigger();
  pdl_wait();
  const int j = threadIdx.x;
  if (j >= g_nd1) return;
  auto rec = [&](int r) { return grec + (r * kDraft + j) * kProbeRec; };
  float m = -INFINITY;
  for (int r = 0; r < kRanks; ++r) m = fmaxf(m, rec(r)[2 * kProbeK]);
  float s = 0.f;
  for (int r = 0; r < kRanks; ++r) s += rec(r)[2 * kProbeK + 1] * expf(rec(r)[2 * kProbeK] - m);
  const float lse = m + logf(s);
  float pv = INFINITY;
  int pi = -1;
  for (int k = 0; k < kProbeK; ++k) {
    float bv = -INFINITY;
    int bi = (1 << 30);
    for (int r = 0; r < kRanks; ++r)
      for (int c = 0; c < kProbeK; ++c) {
        const float v = rec(r)[2 * c];
        const int id = __float_as_int(rec(r)[2 * c + 1]);
        if (better(pv, pi, v, id) && better(v, id, bv, bi)) bv = v, bi = id;
      }
    out->id[j][k] = bi, out->p[j][k] = expf(bv - lse);
    pv = bv, pi = bi;
  }
  const int t = path[j];
  int rank = -1;
  float pp = 0.f;
  if (t >= 0) {
    rank = kProbeK;
    for (int k = kProbeK - 1; k >= 0; --k)
      if (out->id[j][k] == t) rank = k;
    for (int r = 0; r < kRanks; ++r)
      if (__float_as_int(rec(r)[2 * kProbeK + 3])) pp = expf(rec(r)[2 * kProbeK + 2] - lse);
  }
  out->rank[j] = rank, out->p_path[j] = pp, out->conf[j] = conf[j], out->lse[j] = lse;
}

// ---- stack4: the confidence MLP (Draft::enable_cf) -----------------------------------------------------------
// This rank's record of depth j = blockIdx.x from its biased logits dl[j]: the max, the second (the best below it in
// better()'s order), and the sum of exp(v - max) in the block's fixed order.
// Warp-parallel, STACK:0 confidence MLP (15 -> 64 -> 5) in fixed deterministic fp32 FMA order: identical bits on every rank.
__global__ void __launch_bounds__(32) cf_mlp_kernel(const float* grec, const float* w, float* conf, int dbg,
                                                    float* rawout, float tail_a, float tail_b, const NoiseSamp* nz,
                                                    float ca, float cb) {
  __shared__ float s_raw[kCfIn], s_x[kCfIn], s_c[kDraft], s_h[kCfHid], s_out[kCfD];
  pdl_trigger();
  pdl_wait();
  const int lane = threadIdx.x;
  const int nd = g_nd1;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  if (lane < nd) s_c[lane] = conf[lane];
  if (lane < kCfD) {
    const int j = lane;
    auto rec = [&](int r) { return grec + (r * nd + j) * 4; };
    float M = -INFINITY;
    for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
    float S2 = -INFINITY, s = 0.f;
    bool skipped = false;
    for (int r = 0; r < kRanks; ++r) {
      const float av = rec(r)[0];
      if (av == M && !skipped) skipped = true;
      else S2 = fmaxf(S2, av);
      S2 = fmaxf(S2, rec(r)[1]);
      const float e = (isfinite(M) && av > -INFINITY) ? expf(av - M) : 0.f;
      s = __fmaf_rn(rec(r)[2], e, s);
    }
    s_raw[j] = s_c[j];
    const float gap = (isfinite(M) && isfinite(S2)) ? (M - S2) : 0.f;
    s_raw[kCfD + j] = gap;
    s_raw[2 * kCfD + j] = -logf(fmaxf(s, 1.f));
  }
  __syncwarp();
  if (lane < kCfIn) {
    const float rv = s_raw[lane];
    rawout[lane] = rv;
    s_x[lane] = __fdiv_rn(__fsub_rn(rv, mu[lane]), sd[lane]);
  }
  __syncwarp();
  for (int k = lane; k < kCfHid; k += 32) {
    float h = b1[k];
    const float* wk = w1 + k * kCfIn;
#pragma unroll
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(wk[i], s_x[i], h);
    s_h[k] = fmaxf(h, 0.f);
  }
  __syncwarp();
  if (lane < kCfD) {
    const int j = lane;
    float o = b2[j];
    const float* wj = w2 + j * kCfHid;
    for (int k = 0; k < kCfHid; ++k) o = __fmaf_rn(wj[k], s_h[k], o);
    s_out[j] = o;
  }
  __syncwarp();
  if (lane == 0) {
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[0];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    float p = 1.f;
    for (int j = 0; j < kCfD; ++j) {
      float lg = __fmaf_rn(a[j], s_c[j], s_out[j]);
      if (cpl) lg = __fmaf_rn(ca, lg, cb);
      p *= 1.f / (1.f + expf(-lg));
      if (dbg == 0) conf[j] = lg, conf[8 + j] = p;
      else conf[8 + j] = s_raw[dbg * kCfD + j];
    }
    for (int j = kCfD; j < nd; ++j) {
      float lg = __fmaf_rn(tail_a, s_c[j], tail_b);
      if (cpl) lg = __fmaf_rn(ca, lg, cb);
      p *= 1.f / (1.f + expf(-lg));
      if (dbg == 0) conf[j] = lg, conf[8 + j] = p;
      else conf[8 + j] = 0.f;
    }
    for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
  }
}

// Warp-parallel, STACK:0 batch confidence MLP (1 CTA per entry q in [0, p.n)).
__global__ void __launch_bounds__(32) cf_mlp_batch_kernel(const float* grec, int n_ent, int cf_nd, const float* w,
                                                          float* bconf, const int* ent, float tail_a, float tail_b,
                                                          const NoiseSamp* nz, float ca, float cb) {
  __shared__ float s_raw[kCfIn], s_x[kCfIn], s_c[kDraft], s_h[kCfHid], s_out[kCfD];
  pdl_trigger();
  pdl_wait();
  const int q = blockIdx.x;
  if (q >= n_ent) return;
  const int lane = threadIdx.x;
  const int e = ent[q];
  float* conf = bconf + 16 * e;
  const int nd = g_ndb;
  const int n_mlp = nd < kCfD ? nd : kCfD;
  const float *mu = w, *sd = mu + kCfIn, *w1 = sd + kCfIn, *b1 = w1 + kCfHid * kCfIn, *w2 = b1 + kCfHid,
              *b2 = w2 + kCfD * kCfHid, *a = b2 + kCfD;
  if (lane < nd) s_c[lane] = conf[lane];
  if (lane < kCfD) {
    const int j = lane;
    if (j < n_mlp) {
      auto rec = [&](int r) { return grec + ((r * n_ent + q) * cf_nd + j) * 4; };
      float M = -INFINITY;
      for (int r = 0; r < kRanks; ++r) M = fmaxf(M, rec(r)[0]);
      float S2 = -INFINITY, s = 0.f;
      bool skipped = false;
      for (int r = 0; r < kRanks; ++r) {
        const float a_r = rec(r)[0];
        if (a_r == M && !skipped) skipped = true;
        else S2 = fmaxf(S2, a_r);
        S2 = fmaxf(S2, rec(r)[1]);
        const float e = (isfinite(M) && a_r > -INFINITY) ? expf(a_r - M) : 0.f;
        s = __fmaf_rn(rec(r)[2], e, s);
      }
      s_raw[j] = s_c[j];
      const float gap = (isfinite(M) && isfinite(S2)) ? (M - S2) : 0.f;
      s_raw[kCfD + j] = gap;
      s_raw[2 * kCfD + j] = -logf(fmaxf(s, 1.f));
    } else {
      s_raw[j] = mu[j];
      s_raw[kCfD + j] = mu[kCfD + j];
      s_raw[2 * kCfD + j] = mu[2 * kCfD + j];
    }
  }
  __syncwarp();
  if (lane < kCfIn) s_x[lane] = __fdiv_rn(__fsub_rn(s_raw[lane], mu[lane]), sd[lane]);
  __syncwarp();
  for (int k = lane; k < kCfHid; k += 32) {
    float h = b1[k];
    const float* wk = w1 + k * kCfIn;
#pragma unroll
    for (int i = 0; i < kCfIn; ++i) h = __fmaf_rn(wk[i], s_x[i], h);
    s_h[k] = fmaxf(h, 0.f);
  }
  __syncwarp();
  if (lane < kCfD) {
    const int j = lane;
    float o = b2[j];
    const float* wj = w2 + j * kCfHid;
    for (int k = 0; k < kCfHid; ++k) o = __fmaf_rn(wj[k], s_h[k], o);
    s_out[j] = o;
  }
  __syncwarp();
  if (lane == 0) {
    bool cpl = false;
    if (nz) {
      const NoiseSamp sp = nz[e];
      cpl = sp.temperature > 0.f && sp.top_k > 0 && (sp.top_k & kNoiseGumbel);
    }
    float p = 1.f;
    for (int j = 0; j < n_mlp; ++j) {
      float lg = __fmaf_rn(a[j], s_c[j], s_out[j]);
      if (cpl) lg = __fmaf_rn(ca, lg, cb);
      conf[j] = lg;
      p *= 1.f / (1.f + expf(-lg));
      conf[8 + j] = p;
    }
    for (int j = n_mlp; j < nd; ++j) {
      float lg = __fmaf_rn(tail_a, s_c[j], tail_b);
      if (cpl) lg = __fmaf_rn(ca, lg, cb);
      conf[j] = lg;
      p *= 1.f / (1.f + expf(-lg));
      conf[8 + j] = p;
    }
    for (int j = nd; j < kDraft; ++j) conf[8 + j] = 0.f;
  }
}

// ---- STAND-IN collectives -----------------------------------------------------------------------------------

struct GatherArgs {
  GatherSeg s[kMaxGatherSegs];
  int n;
};
// all-gather: this rank's rows into every rank's slot (4-byte words)
__global__ void standin_gather_kernel(GatherArgs a) {
  pdl_trigger();
  pdl_wait();
  for (int i = 0; i < a.n; ++i) {
    const GatherSeg& g = a.s[i];
    const int words = (int)(g.width / 4), per_row = words * kRanks;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < g.rows * per_row; t += gridDim.x * blockDim.x) {
      const int r = t / per_row, q = t % per_row / words, k = t % words;
      reinterpret_cast<uint32_t*>(static_cast<char*>(g.dst) + r * g.dst_ld + q * g.width)[k] =
          reinterpret_cast<const uint32_t*>(static_cast<const char*>(g.src) + r * g.src_ld)[k];
    }
  }
}
// all-reduce: this rank's partial as the sum
__global__ void standin_reduce_kernel(const void* src, bool f32, uint16_t* dst, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    dst[i] = f32 ? f2bf(static_cast<const float*>(src)[i]) : static_cast<const uint16_t*>(src)[i];
}
// argmax: this rank's candidate as the winner
__global__ void standin_argmax_kernel(const Cand* src, Cand* dst) {
  pdl_trigger();
  pdl_wait();
  if (threadIdx.x == 0) *dst = *src;
}
__global__ void standin_argmax_rows_kernel(const Cand* src, Cand* dst, int n) {
  pdl_trigger();
  pdl_wait();
  for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

class StandinComm final : public Comm {
 public:
  void all_gather(const GatherSeg* segs, int n, cudaStream_t s) override {
    if (n < 1 || n > kMaxGatherSegs) die("standin all_gather: %d segments", n);
    GatherArgs a{};
    for (int i = 0; i < n; ++i) {
      a.s[i] = segs[i];
      if (segs[i].width % 4) die("standin all_gather: width %zu", segs[i].width);
    }
    a.n = n;
    launch(standin_gather_kernel, dim3(8), dim3(256), 0, s, true, a);
  }
  void all_reduce(const void* src, bool f32, uint16_t* dst, size_t n, cudaStream_t s) override {
    launch(standin_reduce_kernel, dim3(20), dim3(256), 0, s, true, src, f32, dst, (int)n);
  }
  void argmax(const Cand* src, Cand* dst, cudaStream_t s) override {
    launch(standin_argmax_kernel, dim3(1), dim3(32), 0, s, true, src, dst);
  }
  void argmax_rows(const Cand* src, Cand* dst, int n, cudaStream_t s) override {
    launch(standin_argmax_rows_kernel, dim3(1), dim3(256), 0, s, true, src, dst, n);
  }
};

// ---- weights --------------------------------------------------------------------------------------------------

struct Finder {
  std::initializer_list<const dsw::WeightFile*> files;
  const void* get(const std::string& name, uint64_t bytes) const {
    for (const dsw::WeightFile* f : files) {
      const dsw::DeviceTensor* t = f->find(name);
      if (!t || !t->data) continue;
      if (t->bytes != bytes) die("dspark: %s has %llu bytes, expected %llu", name.c_str(), (unsigned long long)t->bytes,
                                 (unsigned long long)bytes);
      return t->data;
    }
    die("dspark: no loaded tensor %s", name.c_str());
  }
  const uint8_t* u8(const std::string& n, uint64_t b) const { return static_cast<const uint8_t*>(get(n, b)); }
  const uint16_t* u16(const std::string& n, uint64_t elems) const {
    return static_cast<const uint16_t*>(get(n, elems * 2));
  }
  const float* f32(const std::string& n, uint64_t elems) const { return static_cast<const float*>(get(n, elems * 4)); }
};

}  // namespace

Weights weights_from(std::initializer_list<const dsw::WeightFile*> files) {
  const Finder f{files};
  Weights w{};
  for (int i = 0; i < kBlocks; ++i) {
    const std::string p = "mtp." + std::to_string(i) + ".";
    const std::string a = p + "attn.", e = p + "ffn.experts.", sh = p + "ffn.shared_experts.";
    BlockW& b = w.b[i];
    b.wq_a = f.u8(a + "wq_a.weight", 320ull * kDim), b.wq_a_s = f.u8(a + "wq_a.scale", 10 * 160);
    b.wkv = f.u8(a + "wkv.weight", 128ull * kDim), b.wkv_s = f.u8(a + "wkv.scale", 4 * 160);
    b.wq_b = f.u8(a + "wq_b.weight", 8192ull * kQLora), b.wq_b_s = f.u8(a + "wq_b.scale", 256 * 40);
    b.wo_a = f.u8(a + "wo_a.weight", 2048ull * 4096), b.wo_a_s = f.u8(a + "wo_a.scale", 64 * 128);
    b.wo_b = f.u8(a + "wo_b.weight", 5120ull * 2048), b.wo_b_s = f.u8(a + "wo_b.scale", 160 * 64);
    b.q_norm = f.u16(a + "q_norm.weight", kQLora), b.kv_norm = f.u16(a + "kv_norm.weight", 512);
    b.attn_norm = f.u16(p + "attn_norm.weight", kDim), b.ffn_norm = f.u16(p + "ffn_norm.weight", kDim);
    b.sink = f.f32(a + "attn_sink", 16);
    b.attn_fn = f.f32(p + "hc_attn_fn", 24 * kDim), b.attn_base = f.f32(p + "hc_attn_base", 24);
    b.attn_scale = f.f32(p + "hc_attn_scale", 3);
    b.ffn_fn = f.f32(p + "hc_ffn_fn", 24 * kDim), b.ffn_base = f.f32(p + "hc_ffn_base", 24);
    b.ffn_scale = f.f32(p + "hc_ffn_scale", 3);
    b.gate = f.u8(p + "ffn.gate.weight", 32ull * kDim * 2), b.gate_bias = f.f32(p + "ffn.gate.bias", kExperts);
    const uint64_t up = 128ull * 576 * 2560, up_s = 128ull * 576 * 160, dn = 128ull * 5120 * 288,
                   dn_s = 128ull * 5120 * 18;
    b.moe = {f.u8(e + "w1.weight", up),           f.u8(e + "w1.scale", up_s),         f.u8(e + "w3.weight", up),
             f.u8(e + "w3.scale", up_s),          f.u8(e + "w2.weight", dn),          f.u8(e + "w2.scale", dn_s),
             f.u8(sh + "w1.weight", 576ull * kDim), f.u8(sh + "w1.scale", 18 * 160), f.u8(sh + "w3.weight", 576ull * kDim),
             f.u8(sh + "w3.scale", 18 * 160),     f.u8(sh + "w2.weight", 576ull * kDim), f.u8(sh + "w2.scale", 160 * 18)};
  }
  w.main_proj = f.u8("mtp.0.main_proj.weight", 1280ull * kMainK);
  w.main_proj_s = f.u8("mtp.0.main_proj.scale", 40 * 480);
  w.main_norm = f.u16("mtp.0.main_norm.weight", kDim);
  w.norm = f.u16("mtp.2.norm.weight", kDim);
  w.embed = f.u16("embed.weight", (uint64_t)kVocab * kDim);
  w.head = f.u8("head.weight", (uint64_t)kVocabRank * kDim * 2);
  w.markov_embed = f.u16("mtp.2.markov_head.embed.weight", (uint64_t)kVocab * kMarkov);
  w.markov_head = f.u8("mtp.2.markov_head.head.weight", (uint64_t)kVocabRank * kMarkov * 2);
  w.conf = f.u16("mtp.2.confidence_head.proj.weight", kDim + kMarkov);
  return w;
}

int draft_rows() {
  static const int v = nd_env("DSGB10_DRAFT_MAX");
  return v;
}
int draft_rows_batch() {
  static const int v = nd_env("DSGB10_DRAFT_MAXB", 1);
  return v;
}

void main_hidden(const uint16_t* x, int rows, int slot, uint16_t* mh, bool pdl, cudaStream_t s) {
  if (rows < 1 || rows > kMaxHidden || slot < 0 || slot > 2) die("dspark::main_hidden: rows %d slot %d", rows, slot);
  launch(main_hidden_kernel, dim3(kDim / 256, rows), dim3(256), 0, s, pdl, x, slot, mh);
}

namespace {
// head_fp8: a warp per 32x32 block, lane = column; bf16 L2 tiles [N/8][2K/64][8][64 B] in, e4m3 L1 tiles
// [N/8][K/64][8][64 B] and ue8m0 [N/32][K/32] out
__global__ void __launch_bounds__(256) head_fp8_kernel(const uint8_t* head, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64] = attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

void head_fp8(const uint8_t* head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(head_fp8_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s);
}

namespace {
// head_fp8_kernel's walk (a warp per 32x32 block, lane = column) over the head and its finished FP8 copy
__global__ void __launch_bounds__(256) head_fp8_bound_kernel(const uint8_t* head, const uint8_t* q, const uint8_t* s,
                                                             double* acc) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  const float sc = attn::ue8m0_to_f(s[blk]);
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2;
    const float v = bf2f(*reinterpret_cast<const uint16_t*>(head + off));
    const float w8 = __fmul_rn(attn::e4m3_to_f(q[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]), sc);
    const float d = __fsub_rn(v, w8);
    const float d2 = attn::warp_sum(__fmul_rn(d, d)), v2 = attn::warp_sum(__fmul_rn(v, v)), q2 = attn::warp_sum(__fmul_rn(w8, w8));
    if (lane == 0) {
      atomicAdd(acc + 3 * (size_t)n, (double)d2);
      atomicAdd(acc + 3 * (size_t)n + 1, (double)v2);
      atomicAdd(acc + 3 * (size_t)n + 2, (double)q2);
    }
  }
}
}  // namespace

void head_fp8_bound(const uint8_t* head, const uint8_t* q, const uint8_t* s, double* acc, cudaStream_t st) {
  launch(head_fp8_bound_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head, q, s, acc);
}

namespace {
// head_fp4: a warp per 32x32 block of the FP8 copy, lane = column, row i's 32 values one group (sim_fp4's
// walk): each value's simulated r (e2m1 under the group's g, halved into e4m3 under the block's scale doubled,
// read back), then the least power-of-two scale from g up (at most 8g) under which every r of the group is an
// e2m1 value; the codes and scales in dsk::gemv_fp4w_f32's layouts. cnt[0]: groups without one; cnt[1]: groups
// whose scale moved up from g; cnt[2]: groups whose scale is above 2 (gemv_fp4w_f32 takes ue8m0 bytes up to 128).
__global__ void __launch_bounds__(256) head_fp4_kernel(const uint8_t* q8, const uint8_t* s8, uint8_t* q4, uint8_t* s4,
                                                       unsigned* cnt) {
  constexpr int N = kVocabRank, K = kDim;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane, kk = k % 128;
  const int e8 = s8[blk];
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float v = attn::e4m3_to_f(q8[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64]);
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    const float r = __fmul_rn(attn::e4m3_to_f(attn::f_to_e4m3(__fmul_rn(q, 0.5f))), 2.0f);
    float gs = g;
    uint32_t c = attn::fp4_code(r, gs);
    int up = 0;
    while (!__all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r) && up < 3)
      gs = __fmul_rn(gs, 2.0f), c = attn::fp4_code(r, gs), ++up;
    const bool ok = __all_sync(0xffffffffu, __fmul_rn(attn::e2m1_to_f(c), gs) == r);
    const bool zero = __all_sync(0xffffffffu, r == 0.0f);  // any scale holds them: the block's own
    const int e4 = zero ? e8 : e8 + (int)(__float_as_uint(gs) >> 23) - 127;
    const uint32_t c1 = __shfl_down_sync(0xffffffffu, c, 1);
    const size_t tile = (size_t)(n / 8) * (K / 128) + k / 128;
    if (!(lane & 1)) q4[tile * 512 + (n % 8) * 64 + (kk % 64) / 16 * 16 + kk / 64 * 8 + (kk % 16) / 2] = (uint8_t)(c | c1 << 4);
    if (lane == 0) {
      s4[tile * 32 + (n % 8) * 4 + kk / 32] = (uint8_t)e4;
      if (!(ok || zero)) atomicAdd(cnt, 1u);
      else if (e4 < 0 || e4 > 128) atomicAdd(cnt + 2, 1u);
      if (up && !zero) atomicAdd(cnt + 1, 1u);
    }
  }
}

// markov_fp8: a warp per 32x32 block, lane = column, sim_fp8_l2's values, into markov_kernel<true>'s order
__global__ void __launch_bounds__(256) markov_fp8_kernel(const uint8_t* mh, uint8_t* q, uint8_t* s) {
  constexpr int N = kVocabRank, K = kMarkov;
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, kc = blk % (K / 32), k = kc * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(mh + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    q[(size_t)(n / 8) * 2048 + (kc / 2) * 512 + ((n % 8) * 4 + lane / 8) * 16 + (kc % 2) * 8 + lane % 8] =
        attn::fp8_code(v[i], sc);
  }
  if (lane == 0) s[blk] = attn::f_to_ue8m0(sc);
}
}  // namespace

long head_fp4(const uint8_t* head8, const uint8_t* head8_s, uint8_t* q, uint8_t* s, cudaStream_t st) {
  unsigned* cnt;
  CUDA_CHECK(cudaMalloc(&cnt, 12));
  CUDA_CHECK(cudaMemsetAsync(cnt, 0, 12, st));
  launch(head_fp4_kernel, dim3(kVocabRank / 32 * (kDim / 32) / 8), dim3(256), 0, st, false, head8, head8_s, q, s, cnt);
  unsigned h[3];
  CUDA_CHECK(cudaMemcpyAsync(h, cnt, 12, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(cnt));
  if (h[0] || h[2])
    die("dspark::head_fp4: %u groups without an MXFP4 scale for their simulated values, %u under a scale above 2",
        h[0], h[2]);
  return h[1];
}

void markov_fp8(const uint8_t* markov_head, uint8_t* q, uint8_t* s, cudaStream_t st) {
  launch(markov_fp8_kernel, dim3(kVocabRank / 32 * (kMarkov / 32) / 8), dim3(256), 0, st, false, markov_head, q, s);
}

// ---- EXPERIMENT, measurement only: the draft pass study's rounded weights ---------------------------------------

namespace {
// a warp per 32x32 block, lane = column; row i's 32 values are one group
__global__ void __launch_bounds__(256) sim_fp4_kernel(uint8_t* w, uint8_t* s, int N, int K, bool l1) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
#pragma unroll 4
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = l1 ? ((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n % 8) * 64 + k % 64 : (size_t)n * K + k;
    const float v = attn::e4m3_to_f(w[off]);  // in units of the block's scale
    const float g = attn::fp4_e8m0_scale(attn::warp_max(fabsf(v)));
    const float q = __fmul_rn(attn::e2m1_to_f(attn::fp4_code(v, g)), g);
    w[off] = attn::f_to_e4m3(__fmul_rn(q, 0.5f));
  }
  if (lane == 0) s[blk] = (uint8_t)(s[blk] + 1);
}

__global__ void __launch_bounds__(256) sim_fp8_l2_kernel(uint8_t* w, int N, int K) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (blk >= N / 32 * (K / 32)) return;
  const int n0 = blk / (K / 32) * 32, k = blk % (K / 32) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    v[i] = bf2f(*reinterpret_cast<const uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 +
                                                   (k % 32) * 2));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const float sc = attn::fp8_block_scale(attn::warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const float r = __fmul_rn(attn::e4m3_to_f(attn::fp8_code(v[i], sc)), sc);  // exact in bf16
    *reinterpret_cast<uint16_t*>(w + ((size_t)(n / 8) * (2 * K / 64) + k / 32) * 512 + (n % 8) * 64 + (k % 32) * 2) =
        attn::f2bf(r);
  }
}
}  // namespace

void sim_fp4(uint8_t* w, uint8_t* s, int N, int K, bool l1, cudaStream_t st) {
  if (N % 32 || K % (l1 ? 64 : 32)) die("dspark::sim_fp4: %d x %d", N, K);
  launch(sim_fp4_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, s, N, K, l1);
}

void sim_fp8_l2(uint8_t* w, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 32) die("dspark::sim_fp8_l2: %d x %d", N, K);
  launch(sim_fp8_l2_kernel, dim3((N / 32 * (K / 32) + 7) / 8), dim3(256), 0, st, false, w, N, K);
}

Comm* standin_comm() {
  static StandinComm c;
  return &c;
}

// ---- Draft -----------------------------------------------------------------------------------------------------

struct Draft::Buf {
  void* arena = nullptr;
  // accept
  uint8_t *hq, *hs;
  int* start;
  uint16_t *mp_r, *mp, *main_x, *mkv_r, *mkv;
  attn::Window ring[kBlocks];
  // draft
  int *pos, *lo, *hi;
  uint16_t *xa, *xb;
  float *chunks_r, *chunks, *pre, *post, *comb;
  uint16_t *y, *qa_r, *kvp_r, *qa, *kvp, *qb, *o, *part, *sub, *hx, *hxn, *emb;
  uint8_t *xq, *xs, *qq, *qs, *oq, *os;
  float *so, *sml, *lg_r, *lg, *wts, *ymoe, *logits, *dl;
  int* idx;
  void* moe_ws;
  Cand *cta, *cand, *gcand;
  unsigned* counter;
  CfStat* cf_cta;
  int* ids;
  float* conf;
  // EXPERIMENT: the probe's, in their own arena (enable_probe)
  void* probe_arena = nullptr;
  int *pr_forced, *pr_ids;
  float *pr_dl, *pr_conf, *pr_rec, *pr_grec;
  uint16_t* pr_emb;
  Cand* pr_cand;
  ProbeOut* pr_out;
  // B3 phase 2a: a batch pass's buffers (enable_batch), draft()'s at kBatchRows rows, in their own arena; per
  // entry its anchor and results (bstart, bids [8], bconf [16]); the Markov chain's candidates [kDraft][4]
  void* batch_arena = nullptr;
  int *bstart, *bids;
  float* bconf;
  int *bpos, *blo, *bhi;
  uint16_t *bxa, *bxb;
  float *bchunks_r, *bchunks, *bpre, *bpost, *bcomb;
  uint16_t *by, *bqa_r, *bkvp_r, *bqa, *bkvp, *bqb, *bo, *bpart, *bsub, *bhx, *bhxn, *bemb;
  uint8_t *bxq, *bxs, *bqq, *bqs, *boq, *bos;
  float *bso, *bsml, *blg_r, *blg, *bwts, *bymoe, *blogits, *bdl;
  int* bidx;
  void* bmoe_ws;
  void* bpws;  // wide64: moe_prefill's workspace (the wide pass)
  cudaStream_t sh_side = nullptr;  // DSGB10_DRAFT_WIDE_SH_SIDE: side stream for the shared expert (created before capture)
  Cand *bcta, *bcand, *bgcand;
  unsigned* bcounter;
  CfStat* bcf_cta;
  float *bcf_rec, *bcf_grec;
  // Owned FP4 weight allocations (mk4), freed by ~Draft.
  std::vector<void*> fp4_allocs;
  // Host-side shadows of the device block-row globals g_nd1/g_ndb (-1: unknown/invalidated after capture).
  int cur_nd1 = -1, cur_ndb = -1;
  bool in_capture(cudaStream_t s) const {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t ce = cudaStreamIsCapturing(s, &cap);
    if (ce != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    return cap == cudaStreamCaptureStatusActive;
  }
  void set_nd1(int nd, cudaStream_t s) {
    const bool cap = in_capture(s);
    if (cap || nd != cur_nd1) nd_set1_kernel<<<1, 1, 0, s>>>(nd);
    cur_nd1 = cap ? -1 : nd;
  }
  void set_ndb(int ndb, cudaStream_t s) {
    const bool cap = in_capture(s);
    if (cap || ndb != cur_ndb) nd_setb_kernel<<<1, 1, 0, s>>>(ndb);
    cur_ndb = cap ? -1 : ndb;
  }
};

Draft::Draft(const Weights& w, int rank, Comm* comm, const float2* table, int slots)
    : w_(w), rank_(rank), comm_(comm), table_(table), slots_(slots), b_(new Buf) {
  if (rank < 0 || rank >= kRanks || !comm || !table || slots < 1) die("dspark::Draft: rank %d, %d slots", rank, slots);
  Buf& b = *b_;
  // one arena, carved in two passes: sizes, then pointers
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  constexpr size_t R = kDraft, A = kMaxAcc;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.hq, A * kMainK), take(b.hs, A * kMainK / 32), take(b.start, 4);
    take(b.mp_r, A * 1280 * 2), take(b.mp, A * kDim * 2), take(b.main_x, A * kDim * 2);
    take(b.mkv_r, kBlocks * A * 128 * 2), take(b.mkv, kBlocks * A * 512 * 2);
    for (attn::Window& r : b.ring) take(r.kv, slots_ * attn::kRing * 512), take(r.sc, slots_ * attn::kRing * 16);
    take(b.pos, R * 4), take(b.lo, R * 4), take(b.hi, R * 4);
    take(b.xa, kStreamBytes), take(b.xb, kStreamBytes);
    take(b.chunks_r, kChunkBytes), take(b.chunks, kChunkBytes * kRanks);
    take(b.pre, R * 4 * 4), take(b.post, R * 4 * 4), take(b.comb, R * 16 * 4);
    take(b.y, R * kDim * 2), take(b.xq, R * kDim), take(b.xs, R * kDim / 32);
    take(b.qa_r, R * 320 * 2), take(b.kvp_r, R * 128 * 2), take(b.qa, R * kQLora * 2), take(b.kvp, R * 512 * 2);
    take(b.qq, R * kQLora), take(b.qs, R * kQLora / 32), take(b.qb, R * 8192 * 2);
    take(b.so, R * kSplits * 16 * 512 * 4), take(b.sml, R * kSplits * 16 * 2 * 4), take(b.o, R * 8192 * 2);
    take(b.oq, R * 2048), take(b.os, R * 2048 / 32), take(b.part, R * kDim * 2), take(b.sub, R * kDim * 2);
    take(b.lg_r, R * 32 * 4), take(b.lg, R * kExperts * 4), take(b.idx, R * kTopKPad * 4), take(b.wts, R * kTopKPad * 4);
    take(b.ymoe, R * kDim * 4), take(b.moe_ws, dsk::moe_workspace_bytes());
    take(b.hx, R * kDim * 2), take(b.hxn, R * kDim * 2), take(b.logits, R * kVocabRank * 4), take(b.dl, R * kVocabRank * 4);
    take(b.emb, R * kMarkov * 2), take(b.cta, kMarkovCtas * sizeof(Cand)), take(b.cand, 8 * sizeof(Cand));
    take(b.gcand, 8 * sizeof(Cand)), take(b.counter, 4), take(b.cf_cta, kMarkovCtas * sizeof(CfStat)), take(b.ids, 8 * 4), take(b.conf, 16 * 4);
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.arena, off));
      CUDA_CHECK(cudaMemset(b.arena, 0, off));
      base = static_cast<char*>(b.arena);
    }
  }
  ids_ = b.ids;
  conf_ = b.conf;
  if (const char* e = getenv("DSGB10_DRAFT_FP4"); e && atoi(e) > 0) {
    const int dfp4 = atoi(e);
    solo_fp8_dense_ = (dfp4 & 32) != 0;
    auto mk4 = [&](const uint8_t* W8, const uint8_t* S8, int N, int K, const uint8_t*& W4, const uint8_t*& S4) {
      uint8_t *w4 = nullptr, *s4 = nullptr;
      CUDA_CHECK(cudaMalloc(&w4, (size_t)N * K / 2));
      CUDA_CHECK(cudaMalloc(&s4, (size_t)N * K / 32));
      b.fp4_allocs.push_back(w4);
      b.fp4_allocs.push_back(s4);
      dsk::quant_fp8_to_mxf4_l3(W8, S8, w4, s4, N, K, nullptr);
      W4 = w4;
      S4 = s4;
    };
    if (dfp4 & 16) mk4(w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, w_.main_proj_4, w_.main_proj_4s);
    if ((dfp4 & 64) && w_.head8) mk4(w_.head8, w_.head8_s, kVocabRank, kDim, w_.head4_l3, w_.head4_l3s);
    for (int i = 0; i < kBlocks; ++i) {
      BlockW& bw = w_.b[i];
      if (dfp4 & 1) {
        mk4(bw.moe.sh_w1, bw.moe.sh_s1, 576, kDim, bw.moe.sh_w1_4, bw.moe.sh_s1_4);
        mk4(bw.moe.sh_w3, bw.moe.sh_s3, 576, kDim, bw.moe.sh_w3_4, bw.moe.sh_s3_4);
        mk4(bw.moe.sh_w2, bw.moe.sh_s2, kDim, 576, bw.moe.sh_w2_4, bw.moe.sh_s2_4);
        const size_t sn13 = dsk::scale_code_words(1, 576, kDim / 32);
        const size_t sn2 = dsk::scale_code_words(1, kDim, 576 / 32);
        uint32_t* scode = nullptr;
        CUDA_CHECK(cudaMalloc(&scode, (2 * sn13 + sn2) * sizeof(uint32_t)));
        b.fp4_allocs.push_back(scode);
        int sb1 = 0, sb3 = 0, sb2 = 0;
        dsk::scale_code(bw.moe.sh_s1_4, 1, 576, kDim / 32, scode, &sb1, nullptr);
        dsk::scale_code(bw.moe.sh_s3_4, 1, 576, kDim / 32, scode + sn13, &sb3, nullptr);
        dsk::scale_code(bw.moe.sh_s2_4, 1, kDim, 576 / 32, scode + 2 * sn13, &sb2, nullptr);
        bw.moe.sh_c1 = {scode, (uint32_t)sb1 * 0x01010101u};
        bw.moe.sh_c3 = {scode + sn13, (uint32_t)sb3 * 0x01010101u};
        bw.moe.sh_c2 = {scode + 2 * sn13, (uint32_t)sb2 * 0x01010101u};
      }
      if (dfp4 & 2) mk4(bw.wo_b, bw.wo_b_s, kDim, 2048, bw.wo_b_4, bw.wo_b_4s);
      if (dfp4 & 4) mk4(bw.wo_a, bw.wo_a_s, 2048, 4096, bw.wo_a_4, bw.wo_a_4s);
      if (dfp4 & 8) mk4(bw.wq_b, bw.wq_b_s, 8192, kQLora, bw.wq_b_4, bw.wq_b_4s);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank_ == 0) std::printf("dspark: rank 0: DSGB10_DRAFT_FP4=%d (100%% output-lossless)\n", dfp4);
  }
  if (const char* e = getenv("DSGB10_DRAFT_GATE_FP8"); e && *e && atoi(e) != 0) {
    // Drafter-only FP8 router gates (DSGB10_DRAFT_GATE_FP8=1): quantize each block's router rows once BF16 L2 ->
    // e4m3 L1 + ue8m0 scales (~2 MB total); the target model's weights stay untouched.
    for (int i = 0; i < kBlocks; ++i) {
      BlockW& bw = w_.b[i];
      const uint8_t* src = bw.gate_all ? bw.gate_all : bw.gate;
      if (!src) continue;
      const int N = bw.gate_all ? kExperts : 32;
      uint8_t *gq = nullptr, *gs = nullptr;
      CUDA_CHECK(cudaMalloc(&gq, (size_t)N * kDim));
      CUDA_CHECK(cudaMalloc(&gs, (size_t)(N / 32) * (kDim / 32)));
      b.fp4_allocs.push_back(gq);
      b.fp4_allocs.push_back(gs);
      dsk::quant_bf16_l2_to_fp8_l1(src, gq, gs, N, kDim, nullptr);
      bw.gate_fp8 = gq, bw.gate_fp8_s = gs;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    if (rank_ == 0) std::printf("dspark: rank 0: DSGB10_DRAFT_GATE_FP8=1 (100%% output-lossless)\n");
  }
  if (rank_ == 0) {
    const DraftOea doea = draft_oea_cfg();
    if (doea.k0 > 0)
      std::fprintf(stderr, "dspark: DSGB10_DRAFT_OEA=%d,%d,%d (router3_oea_kernel active for R>=%d, 100%% target-lossless)\n",
                   doea.k0, doea.kp, doea.min_rows, doea.min_rows);
  }
  {  // blk7: the block rows into device memory, read back (every rank the same environment)
    int* o;
    int got[2] = {-1, -1};
    CUDA_CHECK(cudaMalloc(&o, 8));
    nd_set_kernel<<<1, 1>>>(draft_rows(), draft_rows_batch());
    nd_get_kernel<<<1, 1>>>(o);
    CUDA_CHECK(cudaMemcpy(got, o, 8, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(o));
    if (got[0] != draft_rows() || got[1] != draft_rows_batch()) die("dspark::Draft: block rows %d %d on the device", got[0], got[1]);
    if (rank == 0)
      std::fprintf(stderr, "dspark: block rows %d (one session, DSGB10_DRAFT_MAX), %d (batch passes, DSGB10_DRAFT_MAXB; %d entries a narrow pass)\n",
                   got[0], got[1], batch_ents());
  }
  if (rank == 0) {
    const int skip_dup = draft_skip_dup_cfg();
    std::fprintf(stderr, "dspark: rank 0: DSGB10_DRAFT_SKIP_DUP=%d (%s)\n", skip_dup >= 2 ? 1 : 0,
                 skip_dup >= 2 ? "wide pass picks 3..5: idx=-1, wts=0" : "wide pass picks 3..5: legacy zero-weight duplicates");
  }
  if (const char* e = getenv("DSGB10_DRAFT_WIDE_SH_SIDE"); e && *e && atoi(e) != 0) {
    // Created here, never lazily in draft_batch_wide: the stream must exist before any CUDA graph capture of the pass.
    CUDA_CHECK(cudaStreamCreateWithFlags(&b.sh_side, cudaStreamNonBlocking));
    if (rank_ == 0) std::fprintf(stderr, "dspark: rank 0: DSGB10_DRAFT_WIDE_SH_SIDE=1 (shared expert on a side stream)\n");
  }
  b.cur_nd1 = draft_rows();
  b.cur_ndb = draft_rows_batch();
  if (const char* v = getenv("DSPARK_VROWS")) {  // EXPERIMENT, bench only
    vrows_ = atoi(v);
    if (vrows_ < 64 || vrows_ > kVocabRank || vrows_ % 64) die("DSPARK_VROWS=%s", v);
  }
}

Draft::~Draft() {
  for (void* p : b_->fp4_allocs) cudaFree(p);
  cudaFree(b_->arena);
  cudaFree(b_->probe_arena);
  cudaFree(b_->batch_arena);
  if (b_->sh_side) cudaStreamDestroy(b_->sh_side);
  delete b_;
}

const float* Draft::logits() const { return b_->dl; }
attn::Window Draft::window(int b) const { return win(b, nullptr); }

void Draft::use_slot(int s) {
  if (s < 0 || s >= slots_) die("dspark::Draft: slot %d of %d", s, slots_);
  cur_ = s;
}

attn::Window Draft::win(int b, const int* slot) const {
  constexpr size_t kv = attn::kRing * 512, sc = attn::kRing * 16;
  attn::Window w = b_->ring[b];  // slot 0's
  if (slot && slots_ > 1) {
    w.slot = slot, w.kv_stride = kv, w.sc_stride = sc;
  } else {
    w.kv += cur_ * kv, w.sc += cur_ * sc;
  }
  return w;
}

namespace {
// tests: a Taps pointer gets a copy out, an Inject pointer is copied in (null: nothing, so no graph node)
void tap(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (dst) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void copy_in(void* dst, const void* src, size_t bytes, cudaStream_t s) {
  if (src) CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
}
void tap_mix(float* dst, const float* pre, const float* post, const float* comb, cudaStream_t s) {
  if (!dst) return;
  CUDA_CHECK(cudaMemcpy2DAsync(dst, 24 * 4, pre, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 4, 24 * 4, post, 16, 16, kDraft, cudaMemcpyDeviceToDevice, s));
  CUDA_CHECK(cudaMemcpy2DAsync(dst + 8, 24 * 4, comb, 64, 64, kDraft, cudaMemcpyDeviceToDevice, s));
}
}  // namespace

void Draft::accept(const uint16_t* mh, const int* count, const int* pos0, cudaStream_t s, const int* slot,
                   const int* row0, int* start_out) {
  Buf& b = *b_;
  dsk::GemvCfg c8{1, 1, 16}, c8k{1, 1, 8};
  c8.tiled = c8k.tiled = true;
  tap(taps.main_hidden, mh, (size_t)kMaxAcc * kMainK * 2, s);
  launch(accept_prep_kernel, dim3(kMainK / 256, kMaxAcc), dim3(256), 0, s, true, mh, count, pos0, row0, b.hq, b.hs,
         start_out ? start_out : b.start);
  if (!solo_fp8_dense_ && w_.main_proj_4)  // bit 32 (solo_fp8_dense_) keeps solo accept() FP8 while accept_wide() uses MXFP4
    dsk::gemv_mxf4(b.hq, b.hs, kMaxAcc, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(b.mp_r),
                   dsk::GemvCfg{1, 1, 8}, s);
  else
    dsk::gemv_fp8(b.hq, b.hs, kMaxAcc, w_.main_proj, w_.main_proj_s, kDim / kRanks, kMainK, bf(b.mp_r), c8, s);
  const GatherSeg g{b.mp_r, 1280 * 2, b.mp, kDim * 2, 1280 * 2, kMaxAcc};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of main_proj's outputs
  dsk::Fp8Seg seg[kBlocks];
  GatherSeg gk[kBlocks];
  attn::KvSets sets;
  sets.n = kBlocks;
  for (int i = 0; i < kBlocks; ++i) {
    uint16_t *part = b.mkv_r + (size_t)i * kMaxAcc * 128, *full = b.mkv + (size_t)i * kMaxAcc * 512;
    seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
    gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, kMaxAcc};
    sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot)};
  }
  dsk::gemv_fp8_norm(bf(b.mp), bf(w_.main_norm), kEps, kMaxAcc, seg, kBlocks, kDim, c8k, s, bf(b.main_x));
  tap(taps.main_x, b.main_x, (size_t)kMaxAcc * kDim * 2, s);
  comm_->all_gather(gk, kBlocks, s);  // COLLECTIVE: all-gather of the 3 blocks' wkv(main_x)
  attn::kv_write_sets(sets, kMaxAcc, count, pos0, table_, true, s);
}

// Wave 7A-4: wide batched accept for all rows of a wide batch verify step or batch_prefill step.
// Reads main_proj and wkv[0..2] ONCE per chunk of <= 256 rows (2 all_gathers vs 2*S), reusing batch_arena scratch.
void Draft::accept_wide(const uint16_t* mh, int rows, const int* pos, const int* slot, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: accept_wide() before enable_batch()");
  if (rows < 1 || rows > kMaxHidden) die("dspark::Draft: accept_wide(%d)", rows);
  constexpr int kChunk = 256;  // 256 * 1280 * 2 = 655,360 B <= RingComm::kBlock (1 MiB)
  // Scratch carved out of b.bxa (17.2 MB) and b.bxb (17.2 MB) which are free before draft_batch_wide runs:
  uint8_t* hq = reinterpret_cast<uint8_t*>(b.bxa);
  uint8_t* hs = hq + (size_t)kChunk * kMainK;
  uint16_t* mp_r = b.bxb;
  uint16_t* mp = mp_r + (size_t)kChunk * (kDim / kRanks);
  uint16_t* mx = mp + (size_t)kChunk * kDim;
  uint8_t* xq = reinterpret_cast<uint8_t*>(mx + (size_t)kChunk * kDim);
  uint8_t* xs = xq + (size_t)kChunk * kDim;
  uint16_t* mkv_r = reinterpret_cast<uint16_t*>(xs + ((size_t)kChunk * (kDim / 32) + 255) / 256 * 256);
  uint16_t* mkv = mkv_r + (size_t)kBlocks * kChunk * 128;
  for (int r0 = 0; r0 < rows; r0 += kChunk) {
    const int m = std::min(kChunk, rows - r0);
    const uint16_t* mhp = mh + (size_t)r0 * kMainK;
    if (w_.main_proj_4) {
      dsk::quant_mxf4_perm_p(bf(mhp), m, kMainK, hq, hs, s);
      dsk::gemm_mxf4_k64_p(hq, hs, m, w_.main_proj_4, w_.main_proj_4s, kDim / kRanks, kMainK, bf(mp_r), s);
    } else {
      dsk::act_quant(bf(mhp), m, kMainK, hq, hs, s);
      const dsk::Fp8Seg mseg{w_.main_proj, w_.main_proj_s, bf(mp_r), kDim / kRanks};
      dsk::gemm_fp8_p(hq, hs, m, &mseg, 1, kMainK, s);
    }
    const GatherSeg g{mp_r, (kDim / kRanks) * 2, mp, kDim * 2, (kDim / kRanks) * 2, m};
    comm_->all_gather(&g, 1, s);
    dsk::rmsnorm(bf(mp), bf(w_.main_norm), m, kDim, kEps, bf(mx), xq, xs, s);
    dsk::Fp8Seg seg[kBlocks];
    GatherSeg gk[kBlocks];
    attn::KvSets sets;
    sets.n = kBlocks;
    for (int i = 0; i < kBlocks; ++i) {
      uint16_t* part = mkv_r + (size_t)i * m * 128;
      uint16_t* full = mkv + (size_t)i * m * 512;
      seg[i] = {w_.b[i].wkv, w_.b[i].wkv_s, bf(part), 128};
      gk[i] = {part, 128 * 2, full, 512 * 2, 128 * 2, m};
      sets.s[i] = {full, w_.b[i].kv_norm, win(i, slot + r0)};
    }
    dsk::gemm_fp8_p(xq, xs, m, seg, kBlocks, kDim, s);
    comm_->all_gather(gk, kBlocks, s);
    attn::kv_write_sets_n(sets, m, pos + r0, table_, true, s);
  }
}

// mHC before a sublayer: this rank's projection chunks, gathered (or, with the whole projection, all 40 here),
// then the mixes, the pre-mix with the previous sublayer's pre (pre_in = pre: read, then overwritten with this
// sublayer's), the norm and act_quant -> y, xq, xs
void Draft::mix(const uint16_t* x, const float* fn, const float* fn_all, const float* scale, const float* base,
                const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  const int nd = nd_cur_ ? nd_cur_ : draft_rows();
  const size_t chunk_bytes = (size_t)10 * nd * 25 * 4;  // this rank's 10 chunks of the rows
  if (fn_all) {
    attn::hc_project(x, nd, fn_all, 0, kHc * kDim, b.chunks, true, s, 0);
  } else {
    attn::hc_project(x, nd, fn, kDim * rank_, kDim * (rank_ + 1), b.chunks_r, true, s, kDim);
    const GatherSeg g{b.chunks_r, chunk_bytes, b.chunks, chunk_bytes, chunk_bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.chunks, kHcChunks, nd, scale, base, norm, b.pre, b.post, b.comb, b.y, b.xq, b.xs, true, s,
               b.pre);
}

void Draft::draft(const int* token, cudaStream_t s, const int* slot, int rows) {
  Buf& b = *b_;
  if (rows && (rows < kDraftModel || rows > draft_rows())) die("dspark::Draft: draft() of %d rows", rows);
  const int nd = rows ? rows : draft_rows();
  nd_cur_ = nd;
  b.set_nd1(nd, s);  // this body's rows, before its kernels read them
  const size_t stream_bytes = (size_t)nd * kHc * kDim * 2;
  // wq_b and wo_b with two MMA tiles per warp: half the CTAs, each row's sums as with one (~10 us less per block)
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8}, ch{2, 1, 16}, ch8{2, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  dsk::MoeCfg mc{};
  mc.down = 4;
  const size_t rows_bytes = (size_t)nd * kDim * 2;
  // the pass's prefetch sites (Comm::prefetch; nothing unless DSGB10_L2PF names "d:" budgets)
  auto pf_attn = [&](int site, const BlockW& w) {  // a block's attention weights, in the order it reads them
    const bool pf4 = !solo_fp8_dense_;
    const void* const p[4] = {w.wq_a, w.wkv, (pf4 && w.wq_b_4) ? w.wq_b_4 : w.wq_b, (pf4 && w.wo_a_4) ? w.wo_a_4 : w.wo_a};
    const size_t n[4] = {(size_t)320 * kDim, (size_t)128 * kDim,
                         (pf4 && w.wq_b_4) ? (size_t)8192 * kQLora / 2 : (size_t)8192 * kQLora,
                         (pf4 && w.wo_a_4) ? (size_t)2048 * 4096 / 2 : (size_t)2048 * 4096};
    comm_->prefetch(site, p, n, 4, s);
  };
  pf_attn(0, w_.b[0]);
  launch(draft_prep_kernel, dim3(nd), dim3(kDim / 8), 0, s, true, token, (const int*)b.start, w_.embed, b.xa,
         b.pos, b.lo, b.hi, b.pre, ids_);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: SWA over the window's last 128 main positions and the block itself
    copy_in(b.xa, inject.stream[i], stream_bytes, s);
    copy_in(b.pre, inject.pre[i], nd * 16, s);
    mix(b.xa, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    tap_mix(taps.mix[i][0], b.pre, b.post, b.comb, s);
    tap(taps.attn_in[i], b.y, rows_bytes, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.qa_r), 320}, {w.wkv, w.wkv_s, bf(b.kvp_r), 128}};
    dsk::gemv_fp8_multi(b.xq, b.xs, nd, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.qa_r, 320 * 2, b.qa, kQLora * 2, 320 * 2, nd},
                            {b.kvp_r, 128 * 2, b.kvp, 512 * 2, 128 * 2, nd}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    tap(taps.qa[i], b.qa, (size_t)nd * kQLora * 2, s);
    attn::DecodePrep a;
    a.pos = b.pos, a.table = table_, a.qa = b.qa, a.q_norm = w.q_norm, a.qq = b.qq, a.qs = b.qs;
    a.kv_pre = b.kvp, a.kv_norm = w.kv_norm, a.win = win(i, slot);
    attn::decode_prep(a, nd, true, s);
    const bool use4 = !solo_fp8_dense_;
    if (use4 && w.wq_b_4)
      dsk::gemv_mxf4(b.qq, b.qs, nd, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.qb), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.qq, b.qs, nd, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.qb), cqb, s);
    tap(taps.q_pre[i], b.qb, (size_t)nd * 8192 * 2, s);
    const bool fuse_o8 = use4 && w.wo_a_4 && !taps.attn_o[i];
    uint8_t* o8q = reinterpret_cast<uint8_t*>(fuse_o8 ? b.o : b.qb);
    uint8_t* o8s = o8q + (size_t)nd * 8192;
    attn::sparse_attn(b.qb, b.pos, {b.lo, b.hi}, nd, table_, win(i, slot), attn::Compressed{}, nullptr, 0, w.sink,
                      fuse_o8 ? nullptr : b.o, kSplits, {b.so, b.sml, kSplits}, s, true,
                      fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr);
    tap(taps.attn_o[i], b.o, (size_t)nd * 8192 * 2, s);
    if (use4 && w.wo_a_4) {
      if (!fuse_o8) dsk::act_quant(bf(b.o), nd, 8192, o8q, o8s, s);
      dsk::gemv_mxf4_woa(o8q, o8s, nd, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.oq, b.os, dsk::GemvCfg{1, 2, 8}, s);
    } else {
      dsk::gemv_woa(bf(b.o), nd, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.oq, b.os);
    }
    if (use4 && w.wo_b_4)
      dsk::gemv_mxf4(b.oq, b.os, nd, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.part), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.oq, b.os, nd, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.part), cob, s);
    {  // draft-pass prefetch site 1: the router rows and the shared expert, under the all-reduce and the FFN's mHC front
      const bool sh4 = w.moe.sh_w1_4 != nullptr;
      const void* const gsrc = w.gate_fp8 ? w.gate_fp8 : w.gate_all;
      const void* const p[4] = {gsrc, sh4 ? w.moe.sh_w1_4 : w.moe.sh_w1, sh4 ? w.moe.sh_w3_4 : w.moe.sh_w3,
                                sh4 ? w.moe.sh_w2_4 : w.moe.sh_w2};
      const size_t shn = sh4 ? (size_t)576 * kDim / 2 : (size_t)576 * kDim;
      const size_t gn = w.gate_fp8 ? (size_t)(w.gate_all ? kExperts : 32) * kDim
                                  : (w.gate_all ? (size_t)kExperts * kDim * 2 : 0);
      const size_t n[4] = {gn, shn, shn, shn};
      comm_->prefetch(1, p, n, 4, s);
    }
    if (!taps.attn_out[i] && comm_->all_reduce_hc(b.part, false, nd, b.xa, b.post, b.comb, b.xb, s)) {
      // fused all_reduce + hc_post
    } else {
      comm_->all_reduce(b.part, false, b.sub, (size_t)nd * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      tap(taps.attn_out[i], b.sub, rows_bytes, s);
      attn::hc_post(b.sub, b.xa, b.post, b.comb, nd, b.xb, s, true);
    }
    tap(taps.mid[i], b.xb, stream_bytes, s);
    // ---- FFN sublayer: 128 experts, top-3, and the shared expert
    copy_in(b.xb, inject.mid[i], stream_bytes, s);
    copy_in(b.pre, inject.attn_pre[i], nd * 16, s);
    mix(b.xb, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    tap_mix(taps.mix[i][1], b.pre, b.post, b.comb, s);
    tap(taps.ffn_in[i], b.y, rows_bytes, s);
    if (w.gate_fp8) {
      if (w.gate_all) {
        dsk::gemv_fp8w_f32(bf(b.y), nd, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.lg, cg, s);
      } else {
        dsk::gemv_fp8w_f32(bf(b.y), nd, w.gate_fp8, w.gate_fp8_s, 32, kDim, b.lg_r, cg, s);
        const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, nd};
        comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
      }
    } else if (w.gate_all) {
      dsk::gemv_bf16(bf(b.y), nd, w.gate_all, kExperts, kDim, b.lg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.y), nd, w.gate, 32, kDim, b.lg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.lg_r, 32 * 4, b.lg, kExperts * 4, 32 * 4, nd};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    const DraftOea doea = draft_oea_cfg();
    if (doea.k0 > 0 && nd >= doea.min_rows)
      launch(router3_oea_kernel, dim3(1), dim3(512), 0, s, true, nd, doea.k0, doea.kp, doea.min_rows,
             (const float*)b.lg, w.gate_bias, b.idx, b.wts, 0);
    else
      launch(router3_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const float*)b.lg, w.gate_bias, b.idx,
             b.wts, 0);
    tap(taps.route_idx[i], b.idx, nd * kTopKPad * 4, s);
    tap(taps.route_w[i], b.wts, nd * kTopKPad * 4, s);
    dsk::moe(b.xq, b.xs, nd, b.idx, b.wts, w.moe, b.moe_ws, b.ymoe, mc, s);
    if (i + 1 < kBlocks) {  // draft-pass prefetch site 2: the next block's attention weights, under the all-reduce and its mHC front
      pf_attn(2, w_.b[i + 1]);
    } else {  // draft-pass prefetch site 3: the head the pass reads (the same choice as below)
      const void* const p[1] = {w_.head4 ? w_.head4 : w_.head8 ? w_.head8 : w_.head_coded ? w_.head_coded : w_.head};
      const size_t n[1] = {w_.head4 ? (size_t)vrows_ * kDim / 2 : w_.head8 ? (size_t)vrows_ * kDim : (size_t)8 << 20};
      comm_->prefetch(3, p, n, 1, s);
    }
    if (!taps.ffn_out[i] && comm_->all_reduce_hc(b.ymoe, true, nd, b.xb, b.post, b.comb, b.xa, s)) {
      // fused all_reduce + hc_post
    } else {
      comm_->all_reduce(b.ymoe, true, b.sub, (size_t)nd * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      tap(taps.ffn_out[i], b.sub, rows_bytes, s);
      attn::hc_post(b.sub, b.xb, b.post, b.comb, nd, b.xa, s, true);
    }
    tap(taps.out[i], b.xa, stream_bytes, s);
  }
  // ---- head: hc_pre with the last pre-mix, norm, the vocab slice; the Markov chain; the confidence head
  copy_in(b.xa, inject.head_stream, stream_bytes, s);
  copy_in(b.pre, inject.head_pre, nd * 16, s);
  attn::hc_pre(b.xa, b.pre, nd, w_.norm, b.hxn, b.hx, s, true);
  tap(taps.head_x, b.hx, rows_bytes, s);
  tap(taps.head_xn, b.hxn, rows_bytes, s);
  if (w_.head4)  // ch8's wk: the FP8 kernel's sums, on the MXFP4 values
    dsk::gemv_fp4w_f32(bf(b.hxn), nd, w_.head4, w_.head4_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head8)
    dsk::gemv_fp8w_f32(bf(b.hxn), nd, w_.head8, w_.head8_s, vrows_, kDim, b.logits, ch8, s);
  else if (w_.head_coded)
    dsk::gemv_bf16x(bf(b.hxn), nd, w_.head_coded, kVocabRank, kDim, b.logits, nullptr, ch, s);
  else
    dsk::gemv_bf16(bf(b.hxn), nd, w_.head, kVocabRank, kDim, b.logits, nullptr, ch, false, s);
  tap(taps.logits, b.logits, (size_t)nd * kVocabRank * 4, s);
  for (int j = 0; j < nd; ++j) {
    launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(vrows_ / 64), dim3(256), 0, s,
           true, j, (const int*)ids_, (const Cand*)b.gcand, inject.ids, w_.markov_embed,
           w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, b.dl, taps.bias, b.emb,
           b.cta, b.cand, b.counter, kVocabRank * rank_, (const int*)nullptr, cpl_, (const int*)b.start, cpl_td_,
           (cf_w_ && j < kCfD) ? b.cf_cta : (CfStat*)nullptr, (cf_w_ && j < kCfD) ? cf_rec_ : (float*)nullptr);
    comm_->argmax(b.cand + j, b.gcand + j, s);  // COLLECTIVE: argmax over the ranks' candidates
  }
  tap(taps.markov_embed, b.emb, nd * kMarkov * 2, s);
  launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.emb,
         w_.conf, (const Cand*)b.gcand, ids_, conf_, (const int*)nullptr, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0],
         cpl_cfb_[1]);
  if (cf_w_) {  // stack4: the confidence MLP over the chain's scalars (fused into markov_kernel; no cf_scan_kernel)
    const GatherSeg g{cf_rec_, (size_t)nd * 16, cf_grec_, (size_t)nd * 16, (size_t)nd * 16, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' (max, second, sum exp) per depth
    launch(cf_mlp_kernel, dim3(1), dim3(32), 0, s, true, (const float*)cf_grec_, (const float*)cf_w_, conf_, cf_dbg_, cf_raw_,
           cf_tail_[0], cf_tail_[1], cpl_cf_on_ ? cpl_ : nullptr, cpl_cf_[0], cpl_cf_[1]);
  }
  comm_->prefetch_join(s);
}

void Draft::set_couple(const NoiseSamp* samp, const float* td) {
  if (!samp) die("dspark::Draft: set_couple without the sessions' sampling");
  for (int j = 0; j < kDraft; ++j) {
    if (!(td[j] > 0.f)) die("dspark::Draft: set_couple: Td[%d] = %g", j, td[j]);
    cpl_td_.inv[j] = 1.f / td[j];
  }
  cpl_ = samp;
  auto ab = [](const char* name, float* v) {
    const char* e = getenv(name);
    if (!e || !*e) return false;
    if (std::sscanf(e, "%f,%f", &v[0], &v[1]) != 2) die("%s=%s: A,B", name, e);
    return !(v[0] == 1.f && v[1] == 0.f);
  };
  cpl_cf_on_ = ab("DSGB10_GCOUPLE_CF", cpl_cf_);
  cpl_cfb_on_ = ab("DSGB10_GCOUPLE_CFB", cpl_cfb_);
  if (rank_ == 0 && (cpl_cf_on_ || cpl_cfb_on_))
    std::fprintf(stderr, "dspark: coupled drafts' gate logit A lg + B: one-session MLP %g, %g (DSGB10_GCOUPLE_CF); shipped head %g, %g (DSGB10_GCOUPLE_CFB)\n",
                 cpl_cf_[0], cpl_cf_[1], cpl_cfb_[0], cpl_cfb_[1]);
}

void Draft::enable_cf(const float* w, int dbg) {
  if (cf_w_) return;
  CUDA_CHECK(cudaMalloc(&cf_w_, kCfWords * 4));
  CUDA_CHECK(cudaMemcpy(cf_w_, w, kCfWords * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&cf_rec_, kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_grec_, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_rec_, 0, kDraft * 16));
  CUDA_CHECK(cudaMemset(cf_grec_, 0, kRanks * kDraft * 16));
  CUDA_CHECK(cudaMalloc(&cf_raw_, 16 * 4));
  CUDA_CHECK(cudaMemset(cf_raw_, 0, 16 * 4));
  cf_dbg_ = dbg;
  if (const char* e = getenv("DSGB10_CF_TAIL"))
    if (std::sscanf(e, "%f,%f", &cf_tail_[0], &cf_tail_[1]) != 2) die("DSGB10_CF_TAIL=%s: A,B", e);
  const char* eb = getenv("DSGB10_CF_MLP_BATCH");
  cf_batch_on_ = eb && atoi(eb) != 0;  // opt-in only (Arm 2D proved default-on hurt wide c=96..126)
  if (rank_ == 0 && cf_batch_on_)
    std::fprintf(stderr, "dspark: DSGB10_CF_MLP_BATCH=1 (fused batch confidence MLP in markov_wide_kernel)\n");
}

// ---- B3 phase 2a: one pass over several entries (docs/batching.md) ------------------------------------------------
// draft() over a pass's rows, side by side, in the batch buffers: the same launches with rows = kDraft n and the
// kernels' row dimension (an activation row per MMA lane group; hc_mix, decode_prep and the attention a CTA per
// row; the MoE's union of the rows' experts with each row's own sum), so each row's arithmetic is draft()'s for it
// alone (dspark.h). No taps or injects here (the tests take draft()).

void Draft::enable_batch() {
  Buf& b = *b_;
  if (b.batch_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  // wide64: sized for the one-pass drafter's kWideRows rows of kWideEnts entries; C: a pass's candidates [kDraft][16]
  constexpr size_t R = kWideRows, E = kWideEnts, C = kDraft * kCandStride;
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.bstart, kMaxEnts * 4), take(b.bids, kMaxEnts * 8 * 4), take(b.bconf, kMaxEnts * 16 * 4);
    take(b.bpos, R * 4), take(b.blo, R * 4), take(b.bhi, R * 4);
    take(b.bxa, R * kHc * kDim * 2), take(b.bxb, R * kHc * kDim * 2);
    take(b.bchunks_r, 10 * R * 25 * 4), take(b.bchunks, kHcChunks * R * 25 * 4);
    take(b.bpre, R * 4 * 4), take(b.bpost, R * 4 * 4), take(b.bcomb, R * 16 * 4);
    take(b.by, R * kDim * 2), take(b.bxq, R * kDim), take(b.bxs, R * kDim / 32);
    take(b.bqa_r, R * 320 * 2), take(b.bkvp_r, R * 128 * 2), take(b.bqa, R * kQLora * 2), take(b.bkvp, R * 512 * 2);
    take(b.bqq, R * kQLora), take(b.bqs, R * kQLora / 32), take(b.bqb, R * 8192 * 2);
    // dsp_sp == 1 for all R >= 48 (sparse_attn never touches bso/bsml when splits==1); size for 48 rows (-142 MiB VRAM)
    take(b.bso, (size_t)48 * kSplits * 16 * 512 * 4), take(b.bsml, (size_t)48 * kSplits * 16 * 2 * 4), take(b.bo, R * 8192 * 2);
    take(b.boq, R * 2048), take(b.bos, R * 2048 / 32), take(b.bpart, R * kDim * 2), take(b.bsub, R * kDim * 2);
    take(b.blg_r, R * 32 * 4), take(b.blg, R * kExperts * 4), take(b.bidx, R * kTopKPad * 4), take(b.bwts, R * kTopKPad * 4);
    take(b.bymoe, R * kDim * 4), take(b.bmoe_ws, dsk::moe_workspace_bytes());
    // b.bdl is never read in batch mode (only solo draft() probe/cf_scan read b.dl); saves 202.7 MiB VRAM
    take(b.bhx, R * kDim * 2), take(b.bhxn, R * kDim * 2), take(b.blogits, R * kVocabRank * 4); b.bdl = nullptr;
    take(b.bemb, R * kMarkov * 2), take(b.bcta, E * kMarkovCtas * sizeof(Cand)), take(b.bcand, C * sizeof(Cand));
    take(b.bgcand, C * sizeof(Cand)), take(b.bcounter, E * 4);
    take(b.bcf_cta, E * kMarkovCtas * sizeof(CfStat));
    take(b.bcf_rec, E * kCfD * 4 * sizeof(float));
    take(b.bcf_grec, kRanks * E * kCfD * 4 * sizeof(float));
    take(b.bpws, dsk::moe_prefill_workspace_bytes(kWideRows, kExperts));
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.batch_arena, off));
      CUDA_CHECK(cudaMemset(b.batch_arena, 0, off));
      base = static_cast<char*>(b.batch_arena);
    }
  }
  // markov_wide_kernel uses 22.5 KiB static smem (3 CTAs/SM on GB10); no dynamic smem attribute needed
}

int* Draft::batch_start() const {
  if (!b_->batch_arena) die("dspark::Draft: batch_start() before enable_batch()");
  return b_->bstart;
}
const int* Draft::batch_ids(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_ids(%d)", k);
  return b_->bids + 8 * k;
}
const float* Draft::batch_confidence(int k) const {
  if (!b_->batch_arena || k < 0 || k >= kMaxEnts) die("dspark::Draft: batch_confidence(%d)", k);
  return b_->bconf + 16 * k;
}

void Draft::bmix(const uint16_t* x, int rows, const float* fn, const float* fn_all, const float* scale,
                 const float* base, const uint16_t* norm, cudaStream_t s) {
  Buf& b = *b_;
  if (fn_all) {
    attn::hc_project(x, rows, fn_all, 0, kHc * kDim, b.bchunks, true, s, 0);
  } else {
    attn::hc_project(x, rows, fn, kDim * rank_, kDim * (rank_ + 1), b.bchunks_r, true, s, kDim);
    const size_t bytes = (size_t)10 * rows * 25 * 4;  // this rank's 10 chunks of the rows
    const GatherSeg g{b.bchunks_r, bytes, b.bchunks, bytes, bytes, 1};
    comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the hc projection chunks (40 in rank order)
  }
  attn::hc_mix(x, b.bchunks, kHcChunks, rows, scale, base, norm, b.bpre, b.bpost, b.bcomb, b.by, b.bxq, b.bxs, true,
               s, b.bpre);
}

void Draft::draft_batch(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.batch_arena) die("dspark::Draft: draft_batch() before enable_batch()");
  if (p.n < 1 || p.n > kWideEnts || !p.ent || !p.tok || p.tok_stride < 1 || !p.slot)
    die("dspark::Draft: draft_batch of %d entries (1..%d, with tokens and a slot table)", p.n, kWideEnts);
  if (p.n > batch_ents()) return draft_batch_wide(p, s);
  const int ndb = (p.nd > 0 && p.nd <= draft_rows_batch()) ? p.nd : draft_rows_batch();
  b.set_ndb(ndb, s);
  const int R = ndb * p.n;
  // draft()'s configs: the same k order, split-K slices and folds per output
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  dsk::MoeCfg mc{};
  mc.down = 4;
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    // ---- attention sublayer: each row's SWA over its own window's last 128 main positions and its block
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
    dsk::gemv_fp8_multi(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    attn::DecodePrep a;
    a.pos = b.bpos, a.table = table_, a.qa = b.bqa, a.q_norm = w.q_norm, a.qq = b.bqq, a.qs = b.bqs;
    a.kv_pre = b.bkvp, a.kv_norm = w.kv_norm, a.win = win(i, p.slot);
    attn::decode_prep(a, R, true, s);
    if (w.wq_b_4)
      dsk::gemv_mxf4(b.bqq, b.bqs, R, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.bqb), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.bqq, b.bqs, R, w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb), cqb, s);
    const int dsp_sp = R >= 48 ? 1 : std::max(1, std::min(kSplits, (96 + R - 1) / R));
    if (w.wo_a_4) {
      uint8_t* o8q = reinterpret_cast<uint8_t*>(b.bo);
      uint8_t* o8s = o8q + (size_t)R * 8192;
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                        nullptr, dsp_sp, {b.bso, b.bsml, kSplits}, s, true, o8q, o8s);
      dsk::gemv_mxf4_woa(o8q, o8s, R, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.boq, b.bos, dsk::GemvCfg{1, 2, 8}, s);
    } else {
      attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                        b.bo, dsp_sp, {b.bso, b.bsml, kSplits}, s, true);
      dsk::gemv_woa(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s, b.boq, b.bos);
    }
    if (w.wo_b_4)
      dsk::gemv_mxf4(b.boq, b.bos, R, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.bpart), dsk::GemvCfg{1, 1, 8}, s);
    else
      dsk::gemv_fp8(b.boq, b.bos, R, w.wo_b, w.wo_b_s, kDim, 2048, bf(b.bpart), cob, s);
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    // ---- FFN sublayer: 128 experts, top-3 per row, and the shared expert
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (w.gate_fp8) {
      if (w.gate_all) {
        dsk::gemv_fp8w_f32(bf(b.by), R, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.blg, cg, s);
      } else {
        dsk::gemv_fp8w_f32(bf(b.by), R, w.gate_fp8, w.gate_fp8_s, 32, kDim, b.blg_r, cg, s);
        const GatherSeg gl{b.blg_r, 32 * 4, b.blg, kExperts * 4, 32 * 4, R};
        comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
      }
    } else if (w.gate_all) {
      dsk::gemv_bf16(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, nullptr, cg, false, s);
    } else {
      dsk::gemv_bf16(bf(b.by), R, w.gate, 32, kDim, b.blg_r, nullptr, cg, false, s);
      const GatherSeg gl{b.blg_r, 32 * 4, b.blg, kExperts * 4, 32 * 4, R};
      comm_->all_gather(&gl, 1, s);  // COLLECTIVE: all-gather of the router logits
    }
    const DraftOea doea = draft_oea_cfg();
    if (doea.k0 > 0 && R >= doea.min_rows)
      launch(router3_oea_kernel, dim3(1), dim3(512), 0, s, true, R, doea.k0, doea.kp, doea.min_rows,
             (const float*)b.blg, w.gate_bias, b.bidx, b.bwts, 0);
    else
      launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
             b.bwts, 0);
    dsk::moe(b.bxq, b.bxs, R, b.bidx, b.bwts, w.moe, b.bmoe_ws, b.bymoe, mc, s);
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, ndb, s);
}

// The head of a pass (either kind): hc_pre with the last pre-mix, norm, the vocab slice; each entry's Markov chain;
// the confidence head.
void Draft::draft_batch_head(const BatchPass& p, int R, int ndb, cudaStream_t s) {
  Buf& b = *b_;
  const int brows = batch_rows();
  dsk::GemvCfg ch{2, 1, 16}, ch8{2, 1, 8};
  attn::hc_pre(b.bxa, b.bpre, R, w_.norm, b.bhxn, b.bhx, s, true);
  // Wave 10A: use 88 MB MXFP4 w_.head4 via gemv_fp4w_f32 for R<=16 (c=1..3, single-call +17% at c=2) or
  // gemm_fp4w_f32_p whenever w_.head8 is absent; above R=16, use the 3-stage cp.async gemm_fp8w_f32_p on w_.head8
  // (already resident for DSGB10_CERT=1; beats scalar widen+MMA at R>16 on GB10).
  static const int head4_maxr = getenv("DSGB10_DRAFT_HEAD4_BATCH") ? atoi(getenv("DSGB10_DRAFT_HEAD4_BATCH")) : 16;
  if (w_.head4 && (R <= dsk::kMaxRows) && (R <= head4_maxr || !w_.head8)) {
    dsk::gemv_fp4w_f32(bf(b.bhxn), R, w_.head4, w_.head4_s, vrows_, kDim, b.blogits, ch8, s);
  } else if (w_.head4 && vrows_ == kVocabRank && (R <= head4_maxr || !w_.head8)) {
    dsk::gemm_fp4w_f32_p(bf(b.bhxn), R, w_.head4, w_.head4_s, kVocabRank, kDim, b.blogits, s);
  } else if (w_.head4 && (p.n == 1 || !w_.head8)) {
    for (int q = 0; q < p.n; ++q)
      dsk::gemv_fp4w_f32(bf(b.bhxn) + (size_t)q * ndb * kDim, ndb, w_.head4, w_.head4_s, vrows_, kDim,
                         b.blogits + (size_t)q * ndb * kVocabRank, ch8, s);
  } else if (w_.head4_l3 && R > head4_maxr && vrows_ == kVocabRank) {
    // Wave 11C: 488-TFLOPS MXFP4 x MXFP4 drafter batch head (82.7 MB vs 165.4 MB FP8, 100% output-lossless)
    uint8_t* hq4 = reinterpret_cast<uint8_t*>(b.bqb);  // free here: [kWideRows][8192] bf16 >= R * 2720 B
    uint8_t* hs4 = hq4 + (((size_t)R * (kDim / 2) + 255) & ~(size_t)255);
    dsk::quant_mxf4_perm_p(bf(b.bhxn), R, kDim, hq4, hs4, s);
    dsk::gemm_mxf4_k64_f32_p(hq4, hs4, R, w_.head4_l3, w_.head4_l3s, kVocabRank, kDim, b.blogits, s);
  } else if (w_.head8 && R > brows && vrows_ == kVocabRank) {
    // wide64: the FP8 head as one GEMM over every entry's rows (the head read once, not once per 3 entries)
    dsk::gemm_fp8w_f32_p(bf(b.bhxn), R, w_.head8, w_.head8_s, kVocabRank, kDim, b.blogits, s);
  } else {
    for (int r0 = 0; r0 < R; r0 += brows) {  // calls of at most 3 entries (the GEMVs' 16 rows)
      const int m = std::min(brows, R - r0);
      const __nv_bfloat16* hx = bf(b.bhxn) + (size_t)r0 * kDim;
      float* lo = b.blogits + (size_t)r0 * kVocabRank;
      if (w_.head8) dsk::gemv_fp8w_f32(hx, m, w_.head8, w_.head8_s, vrows_, kDim, lo, ch8, s);
      else if (w_.head_coded) dsk::gemv_bf16x(hx, m, w_.head_coded, kVocabRank, kDim, lo, nullptr, ch, s);
      else dsk::gemv_bf16(hx, m, w_.head, kVocabRank, kDim, lo, nullptr, ch, false, s);
    }
  }
  const int ncand = (p.n + 1) & ~1;  // the pass's candidates per step, an even count (argmax_rows's 16 bytes)
  const bool run_cf_batch = cf_w_ != nullptr && cf_batch_on_ && w_.markov8 && p.n >= 4 && p.n <= kWideEnts;
  const int cf_nd = ndb < kCfD ? ndb : kCfD;
  for (int j = 0; j < ndb; ++j) {
    if (w_.markov8 && p.n >= 4 && p.n <= kWideEnts) {
      // Single launch for all p.n <= kWideEnts (224): reads mhead once, 32-entry waves at 3 CTAs/SM
      launch(markov_wide_kernel, dim3(vrows_ / 64), dim3(256), 0, s, true, j, 0, p.n, (const int*)b.bids,
             (const Cand*)b.bgcand, w_.markov_embed, w_.markov8, w_.markov8_s, (const float*)b.blogits,
             b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_,
             run_cf_batch ? b.bcf_cta : (CfStat*)nullptr, run_cf_batch ? b.bcf_rec : (float*)nullptr, cf_nd);
    } else {
      launch(w_.markov8 ? markov_kernel<true, true> : markov_kernel<false, true>, dim3(vrows_ / 64, p.n), dim3(256), 0,
             s, true, j, (const int*)b.bids, (const Cand*)b.bgcand, (const int*)nullptr, w_.markov_embed,
             w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.blogits, (float*)nullptr, (float*)nullptr,
             b.bemb, b.bcta, b.bcand, b.bcounter, kVocabRank * rank_, p.ent, cpl_, (const int*)b.bstart, cpl_td_, (CfStat*)nullptr, (float*)nullptr);
    }
    comm_->argmax_rows(b.bcand + j * kCandStride, b.bgcand + j * kCandStride, ncand, s);  // COLLECTIVE
  }
  launch(conf_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const uint16_t*)b.bhx, (const uint16_t*)b.bemb,
         w_.conf, (const Cand*)b.bgcand, b.bids, b.bconf, p.ent, cpl_cfb_on_ ? cpl_ : nullptr, cpl_cfb_[0], cpl_cfb_[1]);
  if (run_cf_batch) {
    const size_t bytes = (size_t)p.n * cf_nd * 16;
    const GatherSeg g{b.bcf_rec, bytes, b.bcf_grec, bytes, bytes, 1};
    comm_->all_gather(&g, 1, s);  // <= 10 KB across 4 ranks (~5 us)
    launch(cf_mlp_batch_kernel, dim3(p.n), dim3(32), 0, s, true, (const float*)b.bcf_grec, p.n, cf_nd,
           (const float*)cf_w_, b.bconf, p.ent, cf_tail_[0], cf_tail_[1], cpl_cf_on_ ? cpl_ : nullptr,
           cpl_cf_[0], cpl_cf_[1]);
  }
}

// wide64, the one-pass drafter: every entry's rows in one pass (up to kWideEnts entries, kWideRows rows), the dense
// projections as prefill GEMMs and the MoE as moe_prefill, so each weight is read once for all the entries instead of
// once per 3. decode_prep runs in calls of 3 entries (its 16 rows); everything else takes the pass's rows at once.
// Each row is still its own (no cross-row sums), within ~1 ulp of the 15-row pass: the drafts may differ, the
// tokens of a spec decode cannot (the target verifies every one).
void Draft::draft_batch_wide(const BatchPass& p, cudaStream_t s) {
  Buf& b = *b_;
  const int ndb = (p.nd > 0 && p.nd <= draft_rows_batch()) ? p.nd : draft_rows_batch();
  const int brows = batch_rows();
  b.set_ndb(ndb, s);
  const int R = ndb * p.n;
  dsk::GemvCfg c8k{1, 1, 8}, cqb{2, 1, 8}, cob{2, 1, 16}, cw{1, 4, 4}, cg{1, 1, 8};
  c8k.tiled = cqb.tiled = cob.tiled = true;
  // DSGB10_DRAFT1_GEMM=0: wq_b, wo_a and wo_b as the narrow pass's GEMV calls too (only the MoE and head wide)
  static const bool gemm = !getenv("DSGB10_DRAFT1_GEMM") || atoi(getenv("DSGB10_DRAFT1_GEMM")) != 0;
  // DSGB10_DRAFT1_RG=1: row-group FP8 fast path for wide passes of 17..64 rows (default off)
  static const bool use_rg = [] {
    const char* e = getenv("DSGB10_DRAFT1_RG");
    return e && atoi(e) != 0;
  }();
  const bool rg_on = use_rg && R > dsk::kMaxRows && R <= 64;
  launch(draft_prep_batch_kernel, dim3(ndb, p.n), dim3(kDim / 8), 0, s, true, p.ent, p.tok, p.tok_stride,
         (const int*)b.bstart, w_.embed, b.bxa, b.bpos, b.blo, b.bhi, b.bpre, b.bids);
  for (int i = 0; i < kBlocks; ++i) {
    const BlockW& w = w_.b[i];
    bmix(b.bxa, R, w.attn_fn, w.attn_fn_all, w.attn_scale, w.attn_base, w.attn_norm, s);
    if (rg_on) {
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
      dsk::gemv_fp8_rows(b.bxq, b.bxs, R, seg, 2, kDim, c8k, s);
    } else if (gemm) {
      const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r), 320}, {w.wkv, w.wkv_s, bf(b.bkvp_r), 128}};
      dsk::gemm_fp8_p(b.bxq, b.bxs, R, seg, 2, kDim, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows) {  // small matrices: the narrow pass's GEMV calls (its bits)
        const int m = std::min(brows, R - r0);
        const dsk::Fp8Seg seg[2] = {{w.wq_a, w.wq_a_s, bf(b.bqa_r) + (size_t)r0 * 320, 320},
                                    {w.wkv, w.wkv_s, bf(b.bkvp_r) + (size_t)r0 * 128, 128}};
        dsk::gemv_fp8_multi(b.bxq + (size_t)r0 * kDim, b.bxs + (size_t)r0 * (kDim / 32), m, seg, 2, kDim, c8k, s);
      }
    }
    const GatherSeg g[2] = {{b.bqa_r, 320 * 2, b.bqa, kQLora * 2, 320 * 2, R},
                            {b.bkvp_r, 128 * 2, b.bkvp, 512 * 2, 128 * 2, R}};
    comm_->all_gather(g, 2, s);  // COLLECTIVE: all-gather of wq_a's and wkv's outputs
    if (gemm && w.wq_b_4) {
      // Single-launch KV write for all R rows + fused 1-read RMSNorm(1280)->MXFP4 (eliminates ceil(R/brows) decode_prep launches + dead FP8 q_norm).
      attn::KvSets sets;
      sets.n = 1;
      sets.s[0] = {b.bkvp, w.kv_norm, win(i, p.slot)};
      attn::kv_write_sets_n(sets, R, b.bpos, table_, true, s);
      dsk::rmsnorm_1280_mxf4(bf(b.bqa), bf(w.q_norm), R, kEps, b.bqq, b.bqs, nullptr, nullptr, s);
      dsk::gemm_mxf4_k64_p(b.bqq, b.bqs, R, w.wq_b_4, w.wq_b_4s, 8192, kQLora, bf(b.bqb), s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows) {
        const int m = std::min(brows, R - r0);
        attn::DecodePrep a;
        a.pos = b.bpos + r0, a.table = table_, a.qa = b.bqa + (size_t)r0 * kQLora, a.q_norm = w.q_norm;
        a.qq = b.bqq + (size_t)r0 * kQLora, a.qs = b.bqs + (size_t)r0 * (kQLora / 32);
        a.kv_pre = b.bkvp + (size_t)r0 * 512, a.kv_norm = w.kv_norm, a.win = win(i, p.slot + r0);
        attn::decode_prep(a, m, true, s);
      }
      if (rg_on) {
        const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
        dsk::gemv_fp8_rows(b.bqq, b.bqs, R, &qb, 1, kQLora, cqb, s);
      } else if (gemm) {
        const dsk::Fp8Seg qb{w.wq_b, w.wq_b_s, bf(b.bqb), 8192};
        dsk::gemm_fp8_p(b.bqq, b.bqs, R, &qb, 1, kQLora, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += brows)
          dsk::gemv_fp8(b.bqq + (size_t)r0 * kQLora, b.bqs + (size_t)r0 * (kQLora / 32), std::min(brows, R - r0),
                        w.wq_b, w.wq_b_s, 8192, kQLora, bf(b.bqb) + (size_t)r0 * 8192, cqb, s);
      }
    }
    const int dsp_sp = R >= 48 ? 1 : std::max(1, std::min(kSplits, (96 + R - 1) / R));
    attn::sparse_attn(b.bqb, b.bpos, {b.blo, b.bhi}, R, table_, win(i, p.slot), attn::Compressed{}, nullptr, 0, w.sink,
                      b.bo, dsp_sp, {b.bso, b.bsml, kSplits}, s, true);
    if (rg_on && !(w.wo_a_4 && w.wo_b_4)) {
      dsk::gemv_woa_rows(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, s, b.boq, b.bos);
      const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
      dsk::gemv_fp8_rows(b.boq, b.bos, R, &ob, 1, 2048, cob, s);
    } else if (gemm) {
      if (w.wo_a_4 && w.wo_b_4) {
        uint8_t* o4q = reinterpret_cast<uint8_t*>(b.bqb);  // free after sparse_attn: [R][8192] bf16 >= R*4352 B
        uint8_t* o4s = o4q + (((size_t)R * 4096 + 255) & ~(size_t)255);
        dsk::quant_mxf4_perm_p(bf(b.bo), R, 8192, o4q, o4s, s);
        dsk::gemm_mxf4_woa_p(o4q, o4s, R, w.wo_a_4, w.wo_a_4s, 2048, 4096, 1024, b.boq, b.bos, s);
        dsk::gemm_mxf4_k64_p(b.boq, b.bos, R, w.wo_b_4, w.wo_b_4s, kDim, 2048, bf(b.bpart), s);
      } else {
        dsk::gemm_woa_p(bf(b.bo), R, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, b.boq, b.bos, s);
        const dsk::Fp8Seg ob{w.wo_b, w.wo_b_s, bf(b.bpart), kDim};
        dsk::gemm_fp8_p(b.boq, b.bos, R, &ob, 1, 2048, s);
      }
    } else {
      for (int r0 = 0; r0 < R; r0 += brows) {
        const int m = std::min(brows, R - r0);
        dsk::gemv_woa(bf(b.bo) + (size_t)r0 * 8192, m, w.wo_a, w.wo_a_s, 2048, 4096, 1024, nullptr, cw, false, s,
                      b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32));
        dsk::gemv_fp8(b.boq + (size_t)r0 * 2048, b.bos + (size_t)r0 * (2048 / 32), m, w.wo_b, w.wo_b_s, kDim, 2048,
                      bf(b.bpart) + (size_t)r0 * kDim, cob, s);
      }
    }
    if (!comm_->all_reduce_hc(b.bpart, false, R, b.bxa, b.bpost, b.bcomb, b.bxb, s)) {
      comm_->all_reduce(b.bpart, false, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of wo_b's partial
      attn::hc_post(b.bsub, b.bxa, b.bpost, b.bcomb, R, b.bxb, s, true);
    }
    bmix(b.bxb, R, w.ffn_fn, w.ffn_fn_all, w.ffn_scale, w.ffn_base, w.ffn_norm, s);
    if (!w.gate_all) die("dspark::Draft: the wide pass needs the whole router (gate_all)");
    if (w.gate_fp8) {
      if (gemm) {
        dsk::gemm_fp8w_f32_p(bf(b.by), R, w.gate_fp8, w.gate_fp8_s, kExperts, kDim, b.blg, s);
      } else {
        for (int r0 = 0; r0 < R; r0 += brows) {  // chunks of the narrow pass's FP8 GEMV (at most 16 rows)
          const int m = std::min(brows, R - r0);
          dsk::gemv_fp8w_f32(bf(b.by) + (size_t)r0 * kDim, m, w.gate_fp8, w.gate_fp8_s, kExperts, kDim,
                             b.blg + (size_t)r0 * kExperts, cg, s);
        }
      }
    } else if (rg_on) {
      dsk::gemv_bf16_rows(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, cg, s);
    } else if (gemm) {
      dsk::gemm_bf16_p(bf(b.by), R, w.gate_all, kExperts, kDim, b.blg, s);
    } else {
      for (int r0 = 0; r0 < R; r0 += brows)  // 1.3 MB: the narrow pass's GEMV calls
        dsk::gemv_bf16(bf(b.by) + (size_t)r0 * kDim, std::min(brows, R - r0), w.gate_all, kExperts, kDim,
                       b.blg + (size_t)r0 * kExperts, nullptr, cg, false, s);
    }
    const DraftOea doea = draft_oea_cfg();
    const int wide_zdup = draft_skip_dup_cfg();
    if (doea.k0 > 0 && R >= doea.min_rows)
      launch(router3_oea_kernel, dim3(1), dim3(512), 0, s, true, R, doea.k0, doea.kp, doea.min_rows,
             (const float*)b.blg, w.gate_bias, b.bidx, b.bwts, wide_zdup);
    else
      launch(router3_kernel<true>, dim3(p.n), dim3(32 * ndb), 0, s, true, (const float*)b.blg, w.gate_bias, b.bidx,
             b.bwts, wide_zdup);
    static const int wide_moe_bm_cfg = [] {
      const char* e = std::getenv("DSGB10_WIDE_MOE_BM");
      if (!e || !*e) return 64;
      if (std::strcmp(e, "auto") == 0 || std::strcmp(e, "auto32") == 0) return -1;
      if (std::strcmp(e, "auto16") == 0) return -3;  // <=384 16 (pairs with DRAFT_WIDE_OPT=1 + WIDE_OPT=13 wide16 up)
      if (std::strcmp(e, "auto32w") == 0) return -1;  // legacy alias of auto (identical schedule)
      int v = std::atoi(e);
      return (v == 16 || v == 32 || v == 64 || v == -1) ? v : 64;
    }();
    dsk::MoePCfg dsh;
    // DSpark has E=128, topK=3: at R=480 avg rows/expert = 11.25 (99.99% <= 32), so tile_rows=32 up to R<=640 avoids 2x wasted MMA padding.
    // auto16 keeps R<=384 on 16-row tiles so WIDE_OPT=13's k_moe_up_wide16_512<H,CS,16> covers every tile (and down_p16).
    dsh.tile_rows = wide_moe_bm_cfg == -1   ? (R <= 160 ? 16 : R <= 640 ? 32 : 64)
                    : wide_moe_bm_cfg == -3 ? (R <= 384 ? 16 : R <= 640 ? 32 : 64)
                                            : wide_moe_bm_cfg;
    // DSGB10_DRAFT_WIDE_SH_SIDE=1: the shared expert runs on its own stream beside the routed experts (fork-join
    // events inside moe_prefill, legal in graph capture because sh_side was created in the constructor).
    if (b.sh_side) dsh.side = b.sh_side;
    // DSGB10_DRAFT_WIDE_OPT=1: let DSGB10_WIDE_OPT's wide decode MoE kernels accelerate this pass too.
    static const bool draft_wide_opt = [] {
      const char* e = std::getenv("DSGB10_DRAFT_WIDE_OPT");
      return e && atoi(e) != 0;
    }();
    if (draft_wide_opt) dsh.decode_wide = true;
    if (w.moe.sh_w1_4 && w.moe.sh_w3_4 && w.moe.sh_w2_4) {
      uint8_t* s4q = reinterpret_cast<uint8_t*>(b.bqb);  // free during FFN: [kWideRows][8192] bf16 >= R * 2720 B
      uint8_t* s4s = s4q + (((size_t)R * (kDim / 2) + 255) & ~(size_t)255);
      dsk::quant_mxf4_perm_p(bf(b.by), R, kDim, s4q, s4s, s);
      dsh.sh_xq4 = s4q;
      dsh.sh_xs4 = s4s;
    }
    dsk::moe_prefill(b.bxq, b.bxs, R, b.bidx, b.bwts, kExperts, w.moe, b.bpws, b.bymoe, s, dsh);
    if (!comm_->all_reduce_hc(b.bymoe, true, R, b.bxb, b.bpost, b.bcomb, b.bxa, s)) {
      comm_->all_reduce(b.bymoe, true, b.bsub, (size_t)R * kDim, s);  // COLLECTIVE: all-reduce of the MoE's partial
      attn::hc_post(b.bsub, b.bxb, b.bpost, b.bcomb, R, b.bxa, s, true);
    }
  }
  draft_batch_head(p, R, ndb, s);
}

// ---- EXPERIMENT, bench only: the probe --------------------------------------------------------------------------

void Draft::enable_probe() {
  Buf& b = *b_;
  if (b.probe_arena) return;
  size_t off = 0;
  char* base = nullptr;
  auto take = [&](auto*& p, size_t bytes) {
    off = (off + 255) / 256 * 256;
    p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(base ? base + off : nullptr);
    off += bytes;
  };
  for (int pass = 0; pass < 2; ++pass) {
    off = 0;
    take(b.pr_forced, 8 * 4), take(b.pr_ids, 8 * 4), take(b.pr_dl, (size_t)kDraft * kVocabRank * 4);
    take(b.pr_conf, 16 * 4), take(b.pr_rec, kProbeBytes), take(b.pr_grec, kRanks * kProbeBytes);
    take(b.pr_emb, kDraft * kMarkov * 2), take(b.pr_cand, 8 * sizeof(Cand)), take(b.pr_out, sizeof(ProbeOut));
    if (pass == 0) {
      CUDA_CHECK(cudaMalloc(&b.probe_arena, off));
      CUDA_CHECK(cudaMemset(b.probe_arena, 0, off));
      base = static_cast<char*>(b.probe_arena);
    }
  }
}

const ProbeOut* Draft::probe_out() const { return b_->pr_out; }

// The Markov chain along the path into the probe's own buffers (the CTA candidates and the counter are
// draft()'s scratch, free again once its chain is done), then each rank's record, gathered, merged.
void Draft::probe(const int* path, cudaStream_t s) {
  Buf& b = *b_;
  if (!b.probe_arena) die("dspark::Draft: probe() before enable_probe()");
  const int vbase = kVocabRank * rank_;
  launch(probe_prep_kernel, dim3(1), dim3(32), 0, s, true, (const int*)ids_, path, b.pr_forced);
  const int nd = draft_rows();
  for (int j = 0; j < nd; ++j)
    launch(w_.markov8 ? markov_kernel<true, false> : markov_kernel<false, false>, dim3(kMarkovCtas), dim3(256), 0, s,
           true, j, (const int*)ids_, (const Cand*)b.gcand, (const int*)b.pr_forced, w_.markov_embed,
           w_.markov8 ? w_.markov8 : w_.markov_head, w_.markov8_s, (const float*)b.logits, b.pr_dl, nullptr,
           b.pr_emb, b.cta, b.pr_cand, b.counter, vbase, (const int*)nullptr, (const NoiseSamp*)nullptr,
           (const int*)nullptr, CoupleTd{}, (CfStat*)nullptr, (float*)nullptr);
  launch(probe_topk_kernel, dim3(nd), dim3(1024), 0, s, true, (const float*)b.pr_dl, path, vbase, b.pr_rec);
  launch(conf_kernel<false>, dim3(1), dim3(32 * nd), 0, s, true, (const uint16_t*)b.hx, (const uint16_t*)b.pr_emb,
         w_.conf, (const Cand*)b.pr_cand, b.pr_ids, b.pr_conf, (const int*)nullptr, (const NoiseSamp*)nullptr, 1.f, 0.f);
  const GatherSeg g{b.pr_rec, kProbeBytes, b.pr_grec, kProbeBytes, kProbeBytes, 1};
  comm_->all_gather(&g, 1, s);  // COLLECTIVE: all-gather of the ranks' probe records
  launch(probe_merge_kernel, dim3(1), dim3(32), 0, s, true, (const float*)b.pr_grec, path, (const float*)b.pr_conf,
         b.pr_out);
}

}  // namespace dspark
