// MoE of one decode / verify step, per rank at TP=4: the routed MXFP4 experts (576-row slices of
// w1/w3, 576-column slices of w2) and the FP8 shared expert, for M <= 16 rows (from 9 rows the _r16
// kernels: the MMAs' upper half carries rows 8..15, the union holds up to 96 experts).
//
// Two kernels. moe_up: for every expert in the union of the rows' picks (each read once), w1 and w3
// in one task per 32 intermediate rows, then SwiGLU (up clamped to +-10, gate to <= 10), the routing
// weight, bf16, and the per-32 activation quantisation w2's Linear would do. moe_down: per 16 output
// rows, w2 of every expert in the union, each output rounded to bf16, summed in fp32 in expert-id
// order for the rows that picked it, then the shared expert's output added: the reference's order.
//
// Both compute the union themselves from the router's output, so moe_down can stream its weights
// while moe_up finishes (PDL), and moe_up's shared-expert tasks start before the router is done.
// moe_routed: both also run the router's selection themselves, from the gate's logits.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

#include <algorithm>

namespace dsk {

namespace {

constexpr int kDim = 5120, kInter = 576;  // per rank
constexpr int kJB = kInter / 32;          // 18 blocks of 32 intermediate rows
constexpr int kKB1 = kDim / 32, kKB2 = kInter / 32;
constexpr int kP1 = kDim / 64, kP2 = kInter / 64;  // steps of two k-blocks: 80 (w1/w3), 9 (w2)
constexpr size_t kW13 = (size_t)kInter * kDim / 2, kS13 = (size_t)kInter * kKB1;  // bytes per expert
constexpr size_t kW2 = (size_t)kDim * kInter / 2, kS2 = (size_t)kDim * kKB2;
constexpr int kT13 = kInter / 16, kT2 = kDim / 16;  // 16-row tiles a matrix: 36 (w1/w3), 320 (w2)
constexpr int kB13 = code_block_words(kP1), kB2 = code_block_words(kP2);  // scale_code's words a tile: 84, 12
constexpr int kMaskWords = 16;      // expert-id bitmap: up to 512 experts

// tu95 decode MoE port (env-gated, defaults OFF); tests can override through moe_decode_port_override().
int g_test_moe_up_opt = -1;
int g_test_moe_up16_opt = -1;
int g_test_moe_dn_opt = -1;
int g_test_moe_fused_min = -1;
int moe_up_opt() {
  if (g_test_moe_up_opt >= 0) return g_test_moe_up_opt;
  const char* e = std::getenv("DSGB10_MOE_UP_OPT");
  return e ? std::atoi(e) : 0;
}
int moe_up16_opt() {
  if (g_test_moe_up16_opt >= 0) return g_test_moe_up16_opt;
  const char* e = std::getenv("DSGB10_MOE_UP16_OPT");
  return e ? std::atoi(e) : 0;
}
int moe_dn_opt() {
  if (g_test_moe_dn_opt >= 0) return g_test_moe_dn_opt;
  const char* e = std::getenv("DSGB10_MOE_DN_OPT");
  return e ? std::atoi(e) : 0;
}
int moe_dn_max_m() {
  const char* e = std::getenv("DSGB10_MOE_DN_M");
  return (e && *e) ? std::atoi(e) : 4;
}
int moe_fused_opt() {
  const char* e = std::getenv("DSGB10_FUSED_MOE_OPT");
  return e ? std::atoi(e) : 1;
}
// workspace of a call with row budget RB (8 up to 8 rows, 16 above): hq [RB * kTopK + 1][RB][kInter] (the
// union's slots, then the shared expert's), hs [..][..][kJB]; moe_up's task counters after the larger one
constexpr size_t kCtrOff = (size_t)(kMaxUnion + 1) * kMaxRows * (kInter + kJB);
// Task-queue counters ([0] claimed, [1] CTAs done) live in the last two ints of the 104-int tail, so the
// pre-existing workspace layout (hq/hs + tail) keeps its tail counters at the same offset for old tests.
constexpr size_t kQueueOff = kCtrOff + 102 * sizeof(int);

struct Params {
  const uint8_t *xq, *xs;
  const int* idx;
  const float* wts;
  int M;
  MoeWeights w;
  uint8_t *hq, *hs;  // [RB * kTopK + 1][RB][kInter], [..][..][kJB]
  float* y;
  // moe_routed: select from logits [M][E] (fp32) + bias instead of reading idx/wts; moe_up's CTA 0
  // writes the selection to idx_out/wts_out when given
  const float *logits, *bias;
  int E;
  float route_scale;
  int* idx_out;
  float* wts_out;
  // moe_up's task queue in the workspace: [0] tasks claimed past the first wave, [1] CTAs done; both
  // zero between launches (the last CTA out resets them). Null: CTA b takes tasks b, b + grid, ...
  int* ctr;
  // night T3 (EXPERIMENT): batch-aware re-routing (common.cuh router_row_oea) for calls of at least oea_min rows
  int oea_k0 = 0, oea_kp = 0, oea_min = 1 << 30;
  // exact: the step's row -> session table and row count (device memory, read when the kernel runs); given, the
  // re-routing applies only to a call whose rows are of two or more sessions (rows [oea_row0, ..) of the step)
  const int* oea_sess = nullptr;
  const int* oea_rows = nullptr;
  int oea_row0 = 0;
  float prune_tau = 0.f;
  int prune_mink = kTopK;
  float sing_tau = 0.f;
  int sing_mink = kTopK;
  int sing_row0 = 0;
  // DSML tool-call exact MoE guard: bypasses solo MoE pruning once token 128825 (｜DSML｜) enters a session's turn
  const int32_t* dsml_tokens = nullptr;
  const int32_t* dsml_pos_in = nullptr;
  const int32_t* dsml_slot_in = nullptr;
  const int32_t* dsml_sess_in = nullptr;
  const int32_t* dsml_state = nullptr;
  int dsml_max_units = 0;
  int dsml_mink = kTopK;
  int think_mink = kTopK;
  bool dsml_guard = false;
  bool think_guard = false;
};

// The sorted union of the experts picked by M <= RB rows, with each row's routing weight.
template <int RB>
struct Union {
  int n;
  int id[RB * kTopK];
  uint32_t rows[RB * kTopK];  // bit m: row m picked it
  float rw[RB * kTopK][RB];
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  int sel_id[RB * kTopK];  // moe_routed: the rows' picks
  float sel_w[RB * kTopK];
  uint32_t cmask[kMaskWords];  // night T3: the batch's core experts (every row's top oea_k0)
};

// All threads of the CTA (>= 64, >= RB * kTopK). Reads idx/wts (or the logits) through L2: they come
// from an earlier kernel.
template <int RB, int NW = 0>
__device__ void build_union(Union<RB>& U, const Params& a, int M) {
  const int tid = threadIdx.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  if (tid < RB * kTopK) U.rows[tid] = 0;
  bool oea = a.logits && a.oea_k0 > 0 && M >= a.oea_min;  // uniform over the CTA
  if (oea && a.oea_sess) {  // exact: one session's rows are never re-routed (its text must not depend on its step's width)
    const int live_end = a.oea_rows ? *a.oea_rows : (a.oea_row0 + M);
    const int n = min(max(live_end - a.oea_row0, 1), M);
    oea = a.oea_sess[a.oea_row0 + n - 1] != a.oea_sess[a.oea_row0];
  }
  if (oea) {
    if (tid < kMaskWords) U.cmask[tid] = 0;
    __syncthreads();
    const int step_w = (NW >= RB) ? RB : (int)(blockDim.x >> 5);
    for (int r = tid >> 5; r < M; r += step_w) {
      int id;
      float w;
      router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      if ((tid & 31) < a.oea_k0) atomicOr(&U.cmask[id >> 5], 1u << (id & 31));
      if constexpr (NW >= RB) break;
    }
    __syncthreads();
  }
  if (a.logits) {
    const int step_w = (NW >= RB) ? RB : (int)(blockDim.x >> 5);
    for (int r = tid >> 5; r < M; r += step_w) {
      bool row_exact_route = false;
      if (oea && (a.dsml_guard || a.think_guard) && a.dsml_tokens && a.dsml_pos_in && a.dsml_slot_in && a.dsml_state && a.dsml_max_units > 0) {
        const int live_end = a.oea_rows ? *a.oea_rows : (a.oea_row0 + M);
        const int gr = a.oea_row0 + r;
        if (gr < live_end) {
          const int my_sess = a.dsml_sess_in ? a.dsml_sess_in[gr] : 0;
          int r0 = gr;
          if (a.dsml_sess_in) {
            while (r0 > 0 && a.dsml_sess_in[r0 - 1] == my_sess) --r0;
          } else {
            r0 = 0;
          }
          const int u = min(max(a.dsml_slot_in[r0], 0), a.dsml_max_units - 1);
          if (a.dsml_guard) {
            const int dp = a.dsml_state[u];
            if (dp >= 0 && dp == a.dsml_pos_in[r0] && a.dsml_state[a.dsml_max_units + u] == a.dsml_tokens[r0]) {
              row_exact_route = true;
            } else {
              for (int j = r0; j <= gr; ++j) {
                if (a.dsml_tokens[j] == 128825) { row_exact_route = true; break; }
              }
            }
          }
          if (!row_exact_route && a.think_guard) {
            const int tp = a.dsml_state[2 * a.dsml_max_units + u];
            bool th = (tp >= 0 && tp == a.dsml_pos_in[r0] && a.dsml_state[3 * a.dsml_max_units + u] == a.dsml_tokens[r0]);
            for (int j = r0; j <= gr; ++j) {
              const int tj = a.dsml_tokens[j];
              if (tj == 128821) th = true;
              else if (tj == 128822 || tj == 1) th = false;
            }
            if (th) row_exact_route = true;
          }
        }
      }
      int id;
      float w;
      if (oea && !row_exact_route) router_row_oea(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, U.cmask, a.oea_k0, a.oea_kp, id, w);
      else router_row(a.logits + (size_t)r * a.E, a.bias, a.E, a.route_scale, id, w);
      if ((tid & 31) < kTopK) U.sel_id[r * kTopK + (tid & 31)] = id, U.sel_w[r * kTopK + (tid & 31)] = w;
      if constexpr (NW >= RB) break;
    }
  }
  __syncthreads();
  if (a.logits && ((a.prune_tau > 0.f && a.prune_mink < kTopK) || (a.sing_tau > 0.f && a.sing_mink < kTopK))) {
    __shared__ uint32_t seen_m[kMaskWords], shared_m[kMaskWords];
    const bool use_sing = (M >= 2) && (a.sing_tau > 0.f) && (a.sing_mink < kTopK);
    if (use_sing) {
      if (tid < kMaskWords) seen_m[tid] = 0, shared_m[tid] = 0;
      __syncthreads();
      if (tid < ne) {
        const int eid = U.sel_id[tid];
        const uint32_t bit = 1u << (eid & 31);
        if (atomicOr(&seen_m[eid >> 5], bit) & bit) atomicOr(&shared_m[eid >> 5], bit);
      }
      __syncthreads();
    }
    for (int r = tid; r < M; r += blockDim.x) {
      bool row_dsml = false;
      bool row_think = false;
      if ((a.dsml_guard || a.think_guard) && a.dsml_tokens && a.dsml_pos_in && a.dsml_slot_in && a.dsml_state && a.dsml_max_units > 0) {
        const int live_end = a.oea_rows ? *a.oea_rows : (a.oea_row0 + M);
        const int gr = a.oea_row0 + r;
        if (gr < live_end) {
          const int my_sess = a.dsml_sess_in ? a.dsml_sess_in[gr] : 0;
          int r0 = gr;
          if (a.dsml_sess_in) {
            while (r0 > 0 && a.dsml_sess_in[r0 - 1] == my_sess) --r0;
          } else {
            r0 = 0;
          }
          const int u = min(max(a.dsml_slot_in[r0], 0), a.dsml_max_units - 1);
          if (a.dsml_guard) {
            const int dp = a.dsml_state[u];
            if (dp >= 0 && dp == a.dsml_pos_in[r0] && a.dsml_state[a.dsml_max_units + u] == a.dsml_tokens[r0]) {
              row_dsml = true;
            } else {
              for (int j = r0; j < live_end; ++j) {
                if (a.dsml_sess_in && a.dsml_sess_in[j] != my_sess) break;
                if (a.dsml_tokens[j] == 128825) { row_dsml = true; break; }
              }
            }
          }
          if (a.think_guard) {
            const int tp = a.dsml_state[2 * a.dsml_max_units + u];
            bool th = (tp >= 0 && tp == a.dsml_pos_in[r0] && a.dsml_state[3 * a.dsml_max_units + u] == a.dsml_tokens[r0]);
            for (int j = r0; j <= gr; ++j) {
              const int tj = a.dsml_tokens[j];
              if (tj == 128821) th = true;
              else if (tj == 128822 || tj == 1) th = false;
            }
            if (th) row_think = true;
          }
        }
      }
      if ((row_think && a.think_mink >= kTopK) || (row_dsml && a.dsml_mink >= kTopK)) continue;
      float ws[kTopK];
      float sum_all = 0.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        ws[k] = U.sel_w[r * kTopK + k];
        sum_all += ws[k];
      }
      uint32_t rk_pack = 0u;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        uint32_t rki = 0u;
#pragma unroll
        for (int j = 0; j < kTopK; ++j)
          if (ws[j] > ws[k] || (ws[j] == ws[k] && j < k)) ++rki;
        rk_pack |= rki << (4 * k);
      }
      const float thr = a.prune_tau * sum_all;
      const float sthr = a.sing_tau * sum_all;
      const bool row_sing = !row_dsml && use_sing && (r >= 1 || a.sing_row0 != 0);
      const int eff_mink = row_dsml ? a.dsml_mink : (row_think ? max(a.prune_mink, a.think_mink) : a.prune_mink);
      const int eff_smink = row_think ? max(a.sing_mink, a.think_mink) : a.sing_mink;
      float sum_kept = 0.f;
#pragma unroll
      for (int i = 0; i < kTopK; ++i) {
        float wi = 0.f;
        bool kept = false;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
          if ((int)((rk_pack >> (4 * k)) & 0xFu) == i) {
            const int eid = U.sel_id[r * kTopK + k];
            const bool is_shared = use_sing && ((shared_m[eid >> 5] >> (eid & 31)) & 1u);
            bool drop = false;
            if (row_sing) {
              if (is_shared) drop = false;  // FREE: already loaded from DRAM by another row in this step
              else drop = (i >= eff_smink && ws[k] < sthr) || (a.prune_tau > 0.f && i >= eff_mink && ws[k] < thr);
            } else {
              drop = (a.prune_tau > 0.f) && (i >= eff_mink) && (ws[k] < thr);
            }
            if (drop) ws[k] = 0.f;
            else wi = ws[k], kept = true;
          }
        }
        if (kept) sum_kept += wi;
      }
      const float renorm = sum_kept > 0.f ? (sum_all / sum_kept) : 1.f;
#pragma unroll
      for (int k = 0; k < kTopK; ++k) U.sel_w[r * kTopK + k] = ws[k] * renorm;
    }
    __syncthreads();
  }
  int id = 0;
  float w = 0.f;
  bool keep = false;
  if (tid < ne) {
    if (a.logits) {
      id = U.sel_id[tid], w = U.sel_w[tid];
    } else {
      id = __ldcg(a.idx + tid);
      w = __ldcg(a.wts + tid);
    }
    keep = ((!(a.prune_tau > 0.f) && !(a.sing_tau > 0.f)) || (w > 0.f)) &&
           (unsigned)id < (unsigned)(32 * kMaskWords);
    if (keep) atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  if (tid < ne && keep) {
    int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    int m = tid / kTopK;
    U.id[r] = id;
    U.rw[r][m] = w;
    atomicOr(&U.rows[r], 1u << m);
  }
  __syncthreads();
}

// One m16n8k32 step on a packed e2m1 word of a tiled FP4 row: word = 8 values (k = 8t..8t+7 of a
// block), A = the matching 8 activation bytes. The k order inside the block is permuted the same
// way for A and B, which the per-block scales make invisible.
// L2::evict_first streaming loads for decode MoE weights (prevents cold routed experts from evicting
// L2-prefetched dense weights, KV cache, and activations in GB10's 24 MB L2).
__device__ __forceinline__ uint64_t moe_pol_ef() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 moe_ldg128_ef(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ uint32_t moe_ldg32_ef(const void* p, uint64_t pol) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
__device__ __forceinline__ uint32_t moe_ldg32_sel_ef(uint32_t flags, uint32_t mask, const void* a, const void* b,
                                                     uint64_t pol) {
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}

template <int BID>
__device__ __forceinline__ void mma4_b(float c[4], uint2 a, uint32_t word, uint32_t sfa, uint32_t sfb) {
  const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
  if constexpr (BID == 0) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(0u), "r"(a.y), "r"(0u), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  } else if constexpr (BID == 1) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{1,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(0u), "r"(a.y), "r"(0u), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  } else if constexpr (BID == 2) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{2,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(0u), "r"(a.y), "r"(0u), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  } else {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{3,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(0u), "r"(a.y), "r"(0u), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  }
}

// tile_fp8 layout (8-row tiles, 64-byte steps): trade halves with lane t^2, two MMAs (blocks 2p, 2p+1).
__device__ __forceinline__ void mma8(float c[4], const uint2 (&a)[2], const uint32_t (&sfa)[2], uint4 w, uint32_t sc,
                                     bool lo) {
  uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0].x), "r"(0u), "r"(a[0].y), "r"(0u), "r"(lo ? w.x : r0), "r"(lo ? w.y : r1), "r"(sfa[0]), "r"(sc));
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{1,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[1].x), "r"(0u), "r"(a[1].y), "r"(0u), "r"(lo ? r0 : w.z), "r"(lo ? r1 : w.w), "r"(sfa[1]), "r"(sc));
}

// Two e2m1 values (one byte, low nibble first) -> fp32.
__device__ __forceinline__ float2 e2m1x2_to_f2(uint32_t byte) {
  uint32_t h2;
  asm("{ .reg .b8 b, z;\n mov.b16 {b, z}, %1;\n cvt.rn.f16x2.e2m1x2 %0, b;\n}" : "=r"(h2) : "h"((uint16_t)byte));
  return __half22float2(*reinterpret_cast<__half2*>(&h2));
}
__device__ __forceinline__ float2 e4m3x2_to_f2(uint32_t v16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)v16, __NV_E4M3);
  return __half22float2(*reinterpret_cast<__half2*>(&h));
}

// Activation fragments of step p (blocks 2p, 2p+1) for this lane's row; zero rows past M.
__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : __ldg(srow + 2 * p + h);
  }
}
__device__ __forceinline__ void act_frag_16(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                            int p, bool live, bool odd) {
  a[0] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p) * 32)) : make_uint2(0, 0);
  a[1] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + 1) * 32)) : make_uint2(0, 0);
  const uint32_t s16 = (odd || !live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + 2 * p));
  sfa[0] = s16 & 0xFFu;
  sfa[1] = s16 >> 8;
}

// 9..16 rows: rows g (a, the MMA's lower half) and g + 8 (a2, its upper half); the scale row srowm is the
// one this lane gives the MMA (row g + 8's for odd lanes), slive whether that row is live.
__device__ __forceinline__ void act_frag2(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2], const uint8_t* arow,
                                          const uint8_t* arow2, const uint8_t* srowm, int p, bool live, bool live2,
                                          bool slive) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    a2[h] = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = slive ? __ldg(srowm + 2 * p + h) : 127u;
  }
}
template <int BID>
__device__ __forceinline__ void mma4h_b(float c[4], uint2 a, uint2 a2, uint32_t word, uint32_t sfa, uint32_t sfb) {
  const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
  if constexpr (BID == 0) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a2.x), "r"(a.y), "r"(a2.y), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  } else if constexpr (BID == 1) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{1,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a2.x), "r"(a.y), "r"(a2.y), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  } else if constexpr (BID == 2) {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{2,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a2.x), "r"(a.y), "r"(a2.y), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  } else {
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{3,0};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a2.x), "r"(a.y), "r"(a2.y), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  }
}
__device__ __forceinline__ void mma8h(float c[4], const uint2 (&a)[2], const uint2 (&a2)[2], const uint32_t (&sfa)[2],
                                      uint4 w, uint32_t sc, bool lo) {
  uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0].x), "r"(a2[0].x), "r"(a[0].y), "r"(a2[0].y), "r"(lo ? w.x : r0), "r"(lo ? w.y : r1), "r"(sfa[0]), "r"(sc));
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{1,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[1].x), "r"(a2[1].x), "r"(a[1].y), "r"(a2[1].y), "r"(lo ? r0 : w.z), "r"(lo ? r1 : w.w), "r"(sfa[1]), "r"(sc));
}

// The 1-bit scale code (dsk.h, ScaleCode; made by scale_code below), read by the decode kernels' CS builds.
// moe_up: a warp's raw flags of steps p0 .. p0 + 31 (bit 0: step p0) from its tile's code block blk.
__device__ __forceinline__ uint32_t code_flags_up(const uint32_t* blk, int p0) {
  const uint4 f = __ldg(reinterpret_cast<const uint4*>(blk + kP1));
  const int f0 = p0 >> 5;
  return __funnelshift_r(f0 == 0 ? f.x : f0 == 1 ? f.y : f.z, f0 == 0 ? f.y : f0 == 1 ? f.z : f.w, p0 & 31);
}
// moe_down, a routed unit's scale loads beside its weights: x its code words (lane p: step p's; lanes past
// 8: step 8's), and with raw flags f, y: raw group lane / 8 of the unit's (its lowest flags dropped), word
// lane % 8, from sr, the tile's raw scales.
__device__ __forceinline__ void code_load_down(const uint32_t* blk, const uint8_t* sr, uint32_t f, int lane,
                                               uint32_t& x, uint32_t& y, uint64_t pol_ef) {
  x = moe_ldg32_ef(blk + min(lane, kP2 - 1), pol_ef);
  if (f) {
    const int r = lane >> 3;
    if (r > 0) f &= f - 1;
    if (r > 1) f &= f - 1;
    if (r > 2) f &= f - 1;
    if (f) y = moe_ldg32_ef(sr + (__ffs(f) - 1) * 32 + (lane & 7) * 4, pol_ef);
  }
}
// moe_down: step(p, scale word) over a routed unit's 9 steps, each word rebuilt from its code word or,
// flagged in fi, its raw group: from y (the unit's first four) or loaded from sr (beyond). fi is
// warp-uniform: most units take the first branch.
template <class F>
__device__ __forceinline__ void code_steps_down(uint32_t fi, uint32_t x, uint32_t y, int g, uint32_t base4,
                                                const uint8_t* sr, F&& step) {
  if (fi == 0) {
#pragma unroll
    for (int p = 0; p < kP2; ++p) step(p, ((__shfl_sync(~0u, x, p) >> g) & 0x01010101u) + base4);
  } else {
#pragma unroll
    for (int p = 0; p < kP2; ++p) {
      const int r = __popc(fi & ((1u << p) - 1u));  // the unit's raw group r, if flagged
      const uint32_t cx = __shfl_sync(~0u, x, p), cy = __shfl_sync(~0u, y, (r & 3) * 8 + g);
      uint32_t sc = ((cx >> g) & 0x01010101u) + base4;
      if (fi >> p & 1u) sc = r < 4 ? cy : __ldg(reinterpret_cast<const uint32_t*>(sr + p * 32 + g * 4));
      step(p, sc);
    }
  }
}
// moe_down: one step p of code_steps_down, for kernels that split the 9 steps into 5 + 4 pipelined
// halves (same arithmetic, warp-uniform fi).
__device__ __forceinline__ uint32_t code_scale_down_step(uint32_t fi, uint32_t x, uint32_t y, int g, int p,
                                                        uint32_t base4, const uint8_t* sr) {
  if (fi == 0) return ((__shfl_sync(~0u, x, p) >> g) & 0x01010101u) + base4;
  const int r = __popc(fi & ((1u << p) - 1u));
  const uint32_t cx = __shfl_sync(~0u, x, p), cy = __shfl_sync(~0u, y, (r & 3) * 8 + g);
  uint32_t sc = ((cx >> g) & 0x01010101u) + base4;
  if (fi >> p & 1u) sc = r < 4 ? cy : __ldg(reinterpret_cast<const uint32_t*>(sr + p * 32 + g * 4));
  return sc;
}

// ---------------------------------------------------------------------------------------------
// moe_up. Task = (expert, 32 intermediate rows): 4 tiles of 16 rows (w1 2jb, 2jb+1, w3 2jb, 2jb+1),
// all of K. Warps: WN = 4/NT along the tiles, WK along K; the partials meet in shared memory.
// Tasks 0..17 are the shared expert's (FP8, tile_fp8 layout), then 18 per routed expert. A
// persistent grid walks the tasks in a fixed order. CC: the routed experts' dot products on CUDA
// cores (fp32 FMAs) instead of tensor cores, for comparison. CS: the routed scales from their 1-bit
// code (a.w.c1, c3). Up to 8 rows.
template <int NT, int WK, int KU, bool CC, bool CS = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK, 1) k_moe_up(Params a) {
  static_assert(!CS || (!CC && kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;  // up to 8 rows (k_moe_up_r16 below)
  constexpr int WN = 4 / NT;
  constexpr bool kTight = (WN * WK >= 32);  // 1024-thread CTA: 64 regs/thread ceiling on sm_121a
  constexpr int KUE = (!CS && (kTight || (WK >= 8 && KU > 1) || (KU * NT > 4))) ? (kTight || WK >= 8 ? 1 : 4 / NT) : KU;
  constexpr int KH = (KUE / 2 > 0 && KUE / 2 <= 2) ? KUE / 2 : (KUE / 2 > 2 ? 2 : 1);
  __shared__ Union<kLowRows> U;
  __shared__ float red[WK][kMaxRows][64];
  const int M = a.M;

  // shared expert (FP8): keep only the PDL-preloaded c8a/s8a across pdl_wait when not register-tight;
  // for 1024-thread CTAs (kTight), run pdl_wait + build_union first with zero live GPRs across it for STACK:0.
  uint4 c8a_pre[kTight ? 1 : KH][kTight ? 1 : NT][kTight ? 1 : 2];
  uint32_t s8a_pre[kTight ? 1 : KH][kTight ? 1 : NT];
  bool pre = false;
  if constexpr (!kTight) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wi_n = warp % WN, wi_k = warp / WN;
    const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
    pre = (int)blockIdx.x < kJB && a.w.sh_w1_4 == nullptr;
    if (pre) {
      const uint64_t pol_ef = moe_pol_ef();
      const uint8_t* w8p[NT][2];
      const uint8_t* sr8p[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * (int)blockIdx.x + (ti & 1);
        const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
        w8p[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
        w8p[i][1] = w8p[i][0] + 8 * kDim;
        sr8p[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)blockIdx.x * kKB1;
      }
#pragma unroll
      for (int u = 0; u < KH; ++u)
        if (p0 + u < p1)
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            c8a_pre[u][i][0] = moe_ldg128_ef(w8p[i][0] + (p0 + u) * 512, pol_ef);
            c8a_pre[u][i][1] = moe_ldg128_ef(w8p[i][1] + (p0 + u) * 512, pol_ef);
            s8a_pre[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8p[i] + 2 * (p0 + u)));
          }
    }
  }
  pdl_wait();
  build_union<kLowRows, WN * WK>(U, a, M);
  if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  pdl_launch_dependents();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const uint8_t* arow4 = kTight ? nullptr : (a.xq + (size_t)(live ? g : 0) * kDim + 8 * t);
  const uint8_t* arow8 = kTight ? nullptr : (a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1));
  const uint8_t* srowa = kTight ? nullptr : (a.xs + (size_t)(live ? g : 0) * kKB1);
  const uint64_t pol_ef_outer = kTight ? 0ull : moe_pol_ef();

  auto setup8_into = [&](int jb, const uint8_t* (&w8)[NT][2], const uint8_t* (&sr8)[NT]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
      const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
      w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
      w8[i][1] = w8[i][0] + 8 * kDim;
      sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
    }
  };
  auto load8_from = [&](const uint8_t* const (&w8)[NT][2], const uint8_t* const (&sr8)[NT], uint4 (&b)[KH][NT][2],
                        uint32_t (&s)[KH][NT], int p, uint64_t pol) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          b[u][i][0] = moe_ldg128_ef(w8[i][0] + (p + u) * 512, pol);
          b[u][i][1] = moe_ldg128_ef(w8[i][1] + (p + u) * 512, pol);
          s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
        }
  };
  float c[NT][2][4];
  auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p,
                   const uint8_t* a8p, const uint8_t* s8p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, a8p, s8p, p + u, live, odd);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          mma8(c[i][0], av, sfa, b[u][i][0], s[u][i], lo);
          mma8(c[i][1], av, sfa, b[u][i][1], s[u][i], lo);
        }
      }
  };

  int task = blockIdx.x;
  const bool sh4 = a.w.sh_w1_4 != nullptr;

  // The first wave is static (CTA b: task b, so the shared expert's tasks can load before the wait);
  // then each CTA claims the next task in order when it starts one, so a CTA that starts late (its SM
  // held by another kernel) takes fewer.
  __shared__ int s_next[2];
#pragma unroll 1
  for (int it = 0; task < kJB * (1 + U.n); ++it) {
    if (a.ctr && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    if constexpr (!CC) {
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
    } else {
      if (sh) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      } else if (t == 0) {
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int m = 0; m < kMaxRows; ++m) red[wi_k][m][16 * (wi_n * NT + i) + 8 * r + g] = 0.f;
      }
    }
    if (sh && !sh4) {
      const uint8_t* a8p = kTight ? (a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1)) : arow8;
      const uint8_t* s8p = kTight ? (a.xs + (size_t)(live ? g : 0) * kKB1) : srowa;
      const uint64_t pol = kTight ? moe_pol_ef() : pol_ef_outer;
      const uint8_t* w8[NT][2];
      const uint8_t* sr8[NT];
      setup8_into(jb, w8, sr8);
      if constexpr (kTight) {
        for (int p = p0; p < p1; ++p) {
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, a8p, s8p, p, live, odd);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint32_t sc = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * p));
            const uint4 b0 = moe_ldg128_ef(w8[i][0] + p * 512, pol);
            mma8(c[i][0], av, sfa, b0, sc, lo);
            const uint4 b1 = moe_ldg128_ef(w8[i][1] + p * 512, pol);
            mma8(c[i][1], av, sfa, b1, sc, lo);
          }
        }
      } else {
        uint4 c8b[KH][NT][2];
        uint32_t s8b[KH][NT];
        if (!pre) load8_from(w8, sr8, c8a_pre, s8a_pre, p0, pol);
        for (int p = p0; p < p1; p += 2 * KH) {
          if (p + KH < p1) load8_from(w8, sr8, c8b, s8b, p + KH, pol);
          comp8(c8a_pre, s8a_pre, p, a8p, s8p);
          if (p + KH >= p1) break;
          if (p + 2 * KH < p1) load8_from(w8, sr8, c8a_pre, s8a_pre, p + 2 * KH, pol);
          comp8(c8b, s8b, p + KH, a8p, s8p);
        }
      }
    } else {
      const uint8_t* a4p = kTight ? (a.xq + (size_t)(live ? g : 0) * kDim + 8 * t) : arow4;
      const uint8_t* s4p = kTight ? (a.xs + (size_t)(live ? g : 0) * kKB1) : srowa;
      const uint64_t pol_ef = kTight ? moe_pol_ef() : pol_ef_outer;
      const int e = sh ? 0 : U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        if (sh) {
          w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
        } else {
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
        }
      }
      auto load4 = [&](uint4 (&b)[KUE][NT], uint32_t (&s)[KUE][NT], int p) {
#pragma unroll
        for (int q = 0; q < KUE; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
              s[q][i] = moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
            }
      };
      auto comp4 = [&](const uint4 (&b)[KUE][NT], const uint32_t (&s)[KUE][NT], int p) {
#pragma unroll
        for (int q = 0; q < KUE; ++q)
          if (p + q < p1) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag(av, sfa, a4p, s4p, p + q, live, odd);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[q][i];
              const uint32_t sc = s[q][i];
              mma4_b<0>(c[i][0], av[0], w.x, sfa[0], sc);
              mma4_b<1>(c[i][0], av[1], w.y, sfa[1], sc);
              mma4_b<2>(c[i][1], av[0], w.z, sfa[0], sc);
              mma4_b<3>(c[i][1], av[1], w.w, sfa[1], sc);
            }
          }
      };
      // CUDA cores: on-the-fly e2m1x2 decode + direct SMEM red accumulation (zero stack spill!).
      auto comp4cc = [&](const uint4 (&b)[KUE][NT], const uint32_t (&s)[KUE][NT], int p) {
#pragma unroll
        for (int q = 0; q < KUE; ++q)
          if (p + q < p1) {
            const int pp = p + q;
#pragma unroll 1
            for (int m = 0; m < M; ++m) {
#pragma unroll
              for (int h = 0; h < 2; ++h) {
                const uint2 xa = __ldg(reinterpret_cast<const uint2*>(a.xq + (size_t)m * kDim + 32 * (2 * pp + h) + 8 * t));
                const float sx = ue8m0_to_f32(__ldg(a.xs + (size_t)m * kKB1 + 2 * pp + h));
                float xf[8];
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                  float2 f = e4m3x2_to_f2((v < 2 ? xa.x : xa.y) >> (16 * (v & 1)));
                  xf[2 * v] = f.x, xf[2 * v + 1] = f.y;
                }
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint32_t* wv = &b[q][i].x;
#pragma unroll
                  for (int r = 0; r < 2; ++r) {
                    const uint32_t wword = wv[2 * r + h];
                    const float sw_rh = ue8m0_to_f32((s[q][i] >> (8 * (2 * r + h))) & 0xFFu);
                    float d = 0.f;
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                      const float2 wf = e2m1x2_to_f2(wword >> (8 * v));
                      d = fmaf(xf[2 * v], wf.x, d);
                      d = fmaf(xf[2 * v + 1], wf.y, d);
                    }
                    float pr = d * (sx * sw_rh);
                    pr += __shfl_xor_sync(0xffffffffu, pr, 1);
                    pr += __shfl_xor_sync(0xffffffffu, pr, 2);
                    if (t == 0) red[wi_k][m][16 * (wi_n * NT + i) + 8 * r + g] += pr;
                  }
                }
              }
            }
          }
      };
      if constexpr (CS) {
        // Streaming KU-step register ring (halves weight/scale regs vs ba[KU]+bb[KU]: STACK:0 with continuous
        // KU-deep weight+scale prefetch overlapping every MMA step, bit-exact step order p0..p1-1).
        const uint32_t* cw[NT];
        uint32_t fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
          cw[i] = k.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
          b4[i] = k.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
        // Promoted from Tier-6 GB10 evolution (G11): 2-step streaming ring + act_frag_16
        // (REG: 128->113, STACK: 0, 270.3 GB/s at M=8 on sm_121a).
        constexpr int KR = (KU > 2 ? 2 : KU);
        uint4 ring_w[KR][NT];
        uint32_t ring_s[KR][NT];
#pragma unroll
        for (int q = 0; q < KR; ++q)
          if (p0 + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              ring_w[q][i] = moe_ldg128_ef(w4[i] + (p0 + q) * 512, pol_ef);
              ring_s[q][i] = moe_ldg32_ef(cw[i] + p0 + q, pol_ef);
            }
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << KR) - 1u))
#pragma unroll
            for (int q = 0; q < KR; ++q)
              if (p0 + q < p1 && (fl[i] >> q & 1u)) ring_s[q][i] = moe_ldg32_ef(sr4[i] + (p0 + q) * 32, pol_ef);
        for (int p = p0; p < p1; p += KR) {
#pragma unroll
          for (int q = 0; q < KR; ++q) {
            const int pc = p + q;
            if (pc >= p1) break;
            uint4 wcur[NT];
            uint32_t scur[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) wcur[i] = ring_w[q][i], scur[i] = ring_s[q][i];
            if (pc + KR < p1) {
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                ring_w[q][i] = moe_ldg128_ef(w4[i] + (pc + KR) * 512, pol_ef);
                ring_s[q][i] = moe_ldg32_sel_ef(fl[i] >> (pc + KR - p0), 1u, sr4[i] + (pc + KR) * 32,
                                                cw[i] + pc + KR, pol_ef);
              }
            }
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_16(av, sfa, a4p, s4p, pc, live, odd);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = wcur[i];
              const uint32_t sc = (fl[i] >> (pc - p0) & 1u) ? scur[i] : ((scur[i] >> g) & 0x01010101u) + b4[i];
              mma4_b<0>(c[i][0], av[0], w.x, sfa[0], sc);
              mma4_b<1>(c[i][0], av[1], w.y, sfa[1], sc);
              mma4_b<2>(c[i][1], av[0], w.z, sfa[0], sc);
              mma4_b<3>(c[i][1], av[1], w.w, sfa[1], sc);
            }
          }
        }
      } else if constexpr (kTight) {
        uint4 ba[KUE][NT];
        uint32_t sa[KUE][NT];
        for (int p = p0; p < p1; p += KUE) {
          load4(ba, sa, p);
          if constexpr (CC) comp4cc(ba, sa, p); else comp4(ba, sa, p);
        }
      } else {
        uint4 ba[KUE][NT], bb[KUE][NT];
        uint32_t sa[KUE][NT], sb[KUE][NT];
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KUE) {
          if (p + KUE < p1) load4(bb, sb, p + KUE);
          if constexpr (CC) comp4cc(ba, sa, p); else comp4(ba, sa, p);
          if (p + KUE >= p1) break;
          if (p + 2 * KUE < p1) load4(ba, sa, p + 2 * KUE);
          if constexpr (CC) comp4cc(bb, sb, p + KUE); else comp4(bb, sb, p + KUE);
        }
      }
    }
    pre = false;

    // partials -> smem; rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
    if ((!CC || sh) && live) {
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
          red[wi_k][g][r] = c[i][h][0];
          red[wi_k][g][r + 1] = c[i][h][1];
        }
    }
    __syncthreads();
    if (warp < M && (sh || (U.rows[u] >> warp & 1))) {
      const int m = warp;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? kSlotSh : u;
      a.hq[((size_t)slot * kMaxRows + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * kMaxRows + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;  // s_next[it & 1] is rewritten two tasks on
  }
  if (a.ctr && threadIdx.x == 0) {
    __threadfence();  // this CTA's claims before its exit count
    if (atomicAdd(a.ctr + 1, 1) == (int)gridDim.x - 1) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// Production moe_up v2 (CS=true, CC=false, M<=8): warp-coalesced my_cw + 1-reg my_raw preload,
// single compact loop, REG:128 STACK:176 (0 extra hot-loop spills), 100% bitwise exact.
template <int NT, int WK, int KU, bool SH_FP4 = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK) k_moe_up_v2(Params a) {
  static_assert(kP1 % WK == 0 && kP1 / WK <= 28, "k_moe_up_v2 expects kSteps <= 28");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;
  // Shared-FP8 prefetch depth 1: same 0-ULP arithmetic (KH only unrolls prefetch, never MMA order),
  // 18 fewer live registers -> STACK:0 on <1,4,4,false>.
  constexpr int WN = 4 / NT, KH = 1;
  constexpr int kSteps = kP1 / WK;
  __shared__ Union<kLowRows> U;
  __shared__ float red[WK][kMaxRows][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kSteps * wi_k, p1 = p0 + kSteps;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
  const uint8_t* arow8 = a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* srowa = a.xs + (size_t)(live ? g : 0) * kKB1;
  const uint64_t pol_ef = moe_pol_ef();

  uint4 c8a[KH][NT][2];
  uint32_t s8a[KH][NT];
  const uint8_t* w8[NT][2];
  const uint8_t* sr8[NT];
  auto setup8 = [&](int jb) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
      const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
      w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
      w8[i][1] = w8[i][0] + 8 * kDim;
      sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
    }
  };
  auto load8 = [&](uint4 (&b)[KH][NT][2], uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          b[u][i][0] = moe_ldg128_ef(w8[i][0] + (p + u) * 512, pol_ef);
          b[u][i][1] = moe_ldg128_ef(w8[i][1] + (p + u) * 512, pol_ef);
          s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
        }
  };
  float c[NT][2][4];
  auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1) {
        uint2 av[2];
        uint32_t sfa[2];
        act_frag(av, sfa, arow8, srowa, p + u, live, odd);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          mma8(c[i][0], av, sfa, b[u][i][0], s[u][i], lo);
          mma8(c[i][1], av, sfa, b[u][i][1], s[u][i], lo);
        }
      }
  };

  int task = blockIdx.x;
  bool pre = !SH_FP4 && task < kJB;
  if (pre) {
    setup8(task);
    load8(c8a, s8a, p0);
  }
  pdl_wait();
  build_union(U, a, M);
  if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  pdl_launch_dependents();
  const int ntask = kJB * (1 + U.n);

  __shared__ int s_next[2];
#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;

    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    if (sh && !SH_FP4) {
      uint4 c8b[KH][NT][2];
      uint32_t s8b[KH][NT];
      if (!pre) {
        setup8(jb);
        load8(c8a, s8a, p0);
      }
      for (int p = p0; p < p1; p += 2 * KH) {
        if (p + KH < p1) load8(c8b, s8b, p + KH);
        comp8(c8a, s8a, p);
        if (p + KH >= p1) break;
        if (p + 2 * KH < p1) load8(c8a, s8a, p + 2 * KH);
        comp8(c8b, s8b, p + KH);
      }
    } else {
      const bool sh4 = SH_FP4 && sh;
      const int e = sh ? 0 : U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
      uint32_t my_cw[NT], my_raw[NT], fl[NT], b4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        if (sh4) {
          w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
        } else {
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
        }
        const ScaleCode& k = sh4 ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
        const uint32_t* cwp = k.code + (((sh4 ? 0 : (size_t)e * kT13)) + tile) * kB13;
        b4[i] = k.base4;
        uint32_t rv = 0u;
        if (lane < kSteps) rv = __ldg(cwp + p0 + lane);
        else if (lane < kSteps + 4) rv = __ldg(cwp + kP1 + (lane - kSteps));
        my_cw[i] = rv;
        my_raw[i] = 0u;
      }
      uint4 ba[KU][NT], bb[KU][NT];
      auto load_w = [&](uint4 (&b)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
      };
      load_w(ba, p0);
      if (p0 + KU < p1) load_w(bb, p0 + KU);

      const int f0 = p0 >> 5;
      uint32_t any_fl = 0u;
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const uint32_t fw0 = __shfl_sync(~0u, my_cw[i], kSteps + f0);
        const uint32_t fw1 = __shfl_sync(~0u, my_cw[i], kSteps + f0 + 1);
        fl[i] = __funnelshift_r(fw0, fw1, p0 & 31) & ((1u << kSteps) - 1u);
        any_fl |= fl[i];
      }
      if (__builtin_expect(any_fl != 0u, 0)) {
        const int rgrp = lane >> 3, rword = lane & 7;
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          uint32_t fm = fl[i];
          if (fm) {
            if (rgrp > 0) fm &= fm - 1u;
            if (rgrp > 1) fm &= fm - 1u;
            if (rgrp > 2) fm &= fm - 1u;
            if (fm) {
              const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
              const uint8_t* sr_base =
                  sh4 ? (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4)
                      : (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13;
              sr_base += (size_t)tile * (kP1 * 32);
              my_raw[i] = moe_ldg32_ef(sr_base + (size_t)(p0 + __ffs(fm) - 1) * 32 + rword * 4, pol_ef);
            }
          }
        }
      }

      auto comp_w = [&](const uint4 (&b)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_16(av, sfa, arow4, srowa, p + q, live, odd);
            const int sidx = p + q - p0;
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[q][i];
              uint32_t sc;
              if (__builtin_expect((fl[i] >> sidx) & 1u, 0)) {
                const int r = __popc(fl[i] & ((1u << sidx) - 1u));
                sc = r < 4 ? __shfl_sync(~0u, my_raw[i], r * 8 + g) : moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
              } else {
                const uint32_t cw_word = __shfl_sync(~0u, my_cw[i], sidx);
                sc = ((cw_word >> g) & 0x01010101u) + b4[i];
              }
              mma4_b<0>(c[i][0], av[0], w.x, sfa[0], sc);
              mma4_b<1>(c[i][0], av[1], w.y, sfa[1], sc);
              mma4_b<2>(c[i][1], av[0], w.z, sfa[0], sc);
              mma4_b<3>(c[i][1], av[1], w.w, sfa[1], sc);
            }
          }
      };

      for (int p = p0; p < p1; p += 2 * KU) {
        comp_w(ba, p);
        if (p + KU >= p1) break;
        if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
        comp_w(bb, p + KU);
        if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
      }
    }
    pre = false;

    if (live) {
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
          red[wi_k][g][r] = c[i][h][0];
          red[wi_k][g][r + 1] = c[i][h][1];
        }
    }
    __syncthreads();
    if (warp < M && (sh || (U.rows[u] >> warp & 1))) {
      const int m = warp;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? kSlotSh : u;
      a.hq[((size_t)slot * kMaxRows + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * kMaxRows + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if (a.ctr && threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(a.ctr + 1, 1) == (int)gridDim.x - 1) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// moe_up for 9..16 rows: k_moe_up's tasks and weight loads, rows g and g + 8 in the MMAs' two halves; in
// the epilogue one warp per row, or two rows per warp when there are fewer warps. Tensor cores only.
// srowm: the scale row this lane gives the MMAs (row g + 8's for odd lanes), slive whether it is live.
// CS: the routed scales from their 1-bit code, as in k_moe_up.
template <int NT, int WK, int KU, bool CS = false, bool OPT = false>
__global__ void __launch_bounds__(32 * (4 / NT) * WK, 1) k_moe_up_r16(Params a) {
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  constexpr int RB = kMaxRows, WN = 4 / NT, KH = KU / 2 > 0 ? KU / 2 : 1;
  __shared__ Union<RB> U;
  __shared__ float red[WK][RB][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  const size_t r1 = live ? g : 0, r2 = live2 ? g + 8 : 0;
  const uint8_t* arow4 = a.xq + r1 * kDim + 8 * t;
  const uint8_t* arow4_2 = a.xq + r2 * kDim + 8 * t;
  const uint8_t* arow8 = a.xq + r1 * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* arow8_2 = a.xq + r2 * kDim + 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* srowm = a.xs + (odd ? r2 : r1) * kKB1;

  // shared expert (FP8): keep only PDL-preloaded c8a/s8a across pdl_wait; w8/sr8/c8b/s8b live inside the sh branch.
  uint4 c8a[KH][NT][2];
  uint32_t s8a[KH][NT];
  auto setup8_into = [&](int jb, const uint8_t* (&w8)[NT][2], const uint8_t* (&sr8)[NT]) {
#pragma unroll
    for (int i = 0; i < NT; ++i) {
      const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
      const uint8_t* W = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
      w8[i][0] = W + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
      w8[i][1] = w8[i][0] + 8 * kDim;
      sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
    }
  };
  const uint64_t pol_ef = moe_pol_ef();
  auto load8_from = [&](const uint8_t* const (&w8)[NT][2], const uint8_t* const (&sr8)[NT], uint4 (&b)[KH][NT][2],
                        uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          b[u][i][0] = moe_ldg128_ef(w8[i][0] + (p + u) * 512, pol_ef);
          b[u][i][1] = moe_ldg128_ef(w8[i][1] + (p + u) * 512, pol_ef);
          s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
        }
  };
  float c[NT][2][4];
  auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
    for (int u = 0; u < KH; ++u)
      if (p + u < p1) {
        uint2 av[2], av2[2];
        uint32_t sfa[2];
        act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p + u, live, live2, slive);
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          mma8h(c[i][0], av, av2, sfa, b[u][i][0], s[u][i], lo);
          mma8h(c[i][1], av, av2, sfa, b[u][i][1], s[u][i], lo);
        }
      }
  };

  int task = blockIdx.x;
  const bool sh4 = a.w.sh_w1_4 != nullptr;
  bool pre = task < kJB && !sh4;  // the first task is the shared expert's: its weights need nothing upstream
  if (pre) {
    const uint8_t* w8p[NT][2];
    const uint8_t* sr8p[NT];
    setup8_into(task, w8p, sr8p);
    load8_from(w8p, sr8p, c8a, s8a, p0);
  }
  pdl_wait();
  build_union(U, a, M);
  if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
    a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
  pdl_launch_dependents();
  const int ntask = kJB * (1 + U.n);

  __shared__ int s_next[2];  // k_moe_up's schedule
#pragma unroll 1
  for (int it = 0; task < ntask; ++it) {
    if (a.ctr && threadIdx.x == 0) s_next[it & 1] = (int)gridDim.x + atomicAdd(a.ctr, 1);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    if (sh && !sh4) {
      const uint8_t* w8[NT][2];
      const uint8_t* sr8[NT];
      uint4 c8b[KH][NT][2];
      uint32_t s8b[KH][NT];
      setup8_into(jb, w8, sr8);
      if (!pre) load8_from(w8, sr8, c8a, s8a, p0);
      for (int p = p0; p < p1; p += 2 * KH) {
        if (p + KH < p1) load8_from(w8, sr8, c8b, s8b, p + KH);
        comp8(c8a, s8a, p);
        if (p + KH >= p1) break;
        if (p + 2 * KH < p1) load8_from(w8, sr8, c8a, s8a, p + 2 * KH);
        comp8(c8b, s8b, p + KH);
      }
    } else {
      const int e = sh ? 0 : U.id[u];
      const uint8_t* w4[NT];
      const uint8_t* sr4[NT];
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        if (sh) {
          w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
        } else {
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
        }
      }
      uint4 ba[KU][NT], bb[KU][NT];
      uint32_t sa[KU][NT], sb[KU][NT];
      auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1)
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
              s[q][i] = moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
            }
      };
      auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q)
          if (p + q < p1) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              const uint4 w = b[q][i];
              const uint32_t sc = s[q][i];
              mma4h_b<0>(c[i][0], av[0], av2[0], w.x, sfa[0], sc);
              mma4h_b<1>(c[i][0], av[1], av2[1], w.y, sfa[1], sc);
              mma4h_b<2>(c[i][1], av[0], av2[0], w.z, sfa[0], sc);
              mma4h_b<3>(c[i][1], av[1], av2[1], w.w, sfa[1], sc);
            }
          }
      };
      if constexpr (CS && OPT) {
        constexpr int kSteps = kP1 / WK;
        uint32_t my_cw[NT], my_raw[NT], fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
          const uint32_t* cwp = k.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
          b4[i] = k.base4;
          uint32_t rv = 0u;
          if (lane < kSteps) rv = __ldg(cwp + p0 + lane);
          else if (lane < kSteps + 4) rv = __ldg(cwp + kP1 + (lane - kSteps));
          my_cw[i] = rv;
          my_raw[i] = 0u;
        }
        auto load_w = [&](uint4 (&b)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
        };
        load_w(ba, p0);
        if (p0 + KU < p1) load_w(bb, p0 + KU);
        const int f0 = p0 >> 5;
        uint32_t any_fl = 0u;
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const uint32_t fw0 = __shfl_sync(~0u, my_cw[i], kSteps + f0);
          const uint32_t fw1 = __shfl_sync(~0u, my_cw[i], kSteps + f0 + 1);
          fl[i] = __funnelshift_r(fw0, fw1, p0 & 31) & ((1u << kSteps) - 1u);
          any_fl |= fl[i];
        }
        if (__builtin_expect(any_fl != 0u, 0)) {
          const int rgrp = lane >> 3, rword = lane & 7;
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            uint32_t fm = fl[i];
            if (fm) {
              if (rgrp > 0) fm &= fm - 1u;
              if (rgrp > 1) fm &= fm - 1u;
              if (rgrp > 2) fm &= fm - 1u;
              if (fm) {
                const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
                const uint8_t* sr_base =
                    sh ? (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4)
                       : (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13;
                sr_base += (size_t)tile * (kP1 * 32);
                my_raw[i] = moe_ldg32_ef(sr_base + (size_t)(p0 + __ffs(fm) - 1) * 32 + rword * 4, pol_ef);
              }
            }
          }
        }
        auto comp_w = [&](const uint4 (&b)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
              const int sidx = p + q - p0;
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint4 w = b[q][i];
                uint32_t sc;
                if (__builtin_expect((fl[i] >> sidx) & 1u, 0)) {
                  const int r = __popc(fl[i] & ((1u << sidx) - 1u));
                  sc = r < 4 ? __shfl_sync(~0u, my_raw[i], r * 8 + g)
                             : moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
                } else {
                  const uint32_t cw_word = __shfl_sync(~0u, my_cw[i], sidx);
                  sc = ((cw_word >> g) & 0x01010101u) + b4[i];
                }
                mma4h_b<0>(c[i][0], av[0], av2[0], w.x, sfa[0], sc);
                mma4h_b<1>(c[i][0], av[1], av2[1], w.y, sfa[1], sc);
                mma4h_b<2>(c[i][1], av[0], av2[0], w.z, sfa[0], sc);
                mma4h_b<3>(c[i][1], av[1], av2[1], w.w, sfa[1], sc);
              }
            }
        };
        for (int p = p0; p < p1; p += 2 * KU) {
          comp_w(ba, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
          comp_w(bb, p + KU);
          if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
        }
      } else if constexpr (CS) {  // k_moe_up's
        const uint32_t* cw[NT];
        uint32_t fl[NT], b4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const ScaleCode& k = sh ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
          cw[i] = k.code + ((sh ? 0 : (size_t)e * kT13) + tile) * kB13;
          b4[i] = k.base4;
          fl[i] = code_flags_up(cw[i], p0);
        }
        auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i)
                s[q][i] = moe_ldg32_sel_ef(f[i] >> (p - p0), 1u << q, sr4[i] + (p + q) * 32, cw[i] + p + q, pol_ef);
        };
        auto comp4c = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int q = 0; q < KU; ++q)
            if (p + q < p1) {
              uint2 av[2], av2[2];
              uint32_t sfa[2];
              act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                const uint4 w = b[q][i];
                const uint32_t sc = fl[i] >> (p + q - p0) & 1u ? s[q][i] : ((s[q][i] >> g) & 0x01010101u) + b4[i];
                mma4h_b<0>(c[i][0], av[0], av2[0], w.x, sfa[0], sc);
                mma4h_b<1>(c[i][0], av[1], av2[1], w.y, sfa[1], sc);
                mma4h_b<2>(c[i][1], av[0], av2[0], w.z, sfa[0], sc);
                mma4h_b<3>(c[i][1], av[1], av2[1], w.w, sfa[1], sc);
              }
            }
        };
        const uint32_t none[NT] = {};
        load4c(ba, sa, p0, none);
        if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
        for (int i = 0; i < NT; ++i)
          if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
            for (int q = 0; q < 2 * KU; ++q)
              if (p0 + q < p1 && (fl[i] >> q & 1u)) {
                const uint32_t v = moe_ldg32_ef(sr4[i] + (p0 + q) * 32, pol_ef);
                if (q < KU) sa[q][i] = v;
                else sb[q - KU][i] = v;
              }
        for (int p = p0; p < p1; p += 2 * KU) {
          comp4c(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
          comp4c(bb, sb, p + KU);
          if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
        }
      } else {
        load4(ba, sa, p0);
        for (int p = p0; p < p1; p += 2 * KU) {
          if (p + KU < p1) load4(bb, sb, p + KU);
          comp4(ba, sa, p);
          if (p + KU >= p1) break;
          if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
          comp4(bb, sb, p + KU);
        }
      }
    }
    pre = false;

    // partials -> smem (rows g and g + 8); rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
        if (live) red[wi_k][g][r] = c[i][h][0], red[wi_k][g][r + 1] = c[i][h][1];
        if (live2) red[wi_k][g + 8][r] = c[i][h][2], red[wi_k][g + 8][r + 1] = c[i][h][3];
      }
    __syncthreads();
    for (int m = warp; m < M; m += WN * WK) {
      if (!sh && !(U.rows[u] >> m & 1)) continue;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
      float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
      up = fminf(fmaxf(up, -10.f), 10.f);
      gt = fminf(gt, 10.f);
      float h = gt / (1.0f + expf(-gt)) * up;
      if (!sh) h = U.rw[u][m] * h;
      h = __bfloat162float(__float2bfloat16_rn(h));
      const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
      const int slot = sh ? RB * kTopK : u;
      a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
      if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
    }
    __syncthreads();
    task = a.ctr ? s_next[it & 1] : task + (int)gridDim.x;
  }
  if (a.ctr && threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(a.ctr + 1, 1) == (int)gridDim.x - 1) atomicExch(a.ctr, 0), atomicExch(a.ctr + 1, 0);
  }
}

// ---------------------------------------------------------------------------------------------
// moe_down. CTA = R tiles of 16 output rows. Units: (routed expert, tile) with w2 FP4-tiled (one
// uint4 per step), then the shared expert as (tile, 8-row half) units in the tile_fp8 layout; each
// unit is 9 steps. Units go round-robin to the W warps, outputs (bf16-rounded) to shared memory,
// then one fixed-order fold per output. CS: w2's scales from their 1-bit code (a.w.c2).
template <int W, int R, bool CS = false>
__global__ void __launch_bounds__(32 * W, W <= 4 ? 4 : 1) k_moe_down(Params a) {
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;  // up to 8 rows (k_moe_down_r16 above)
  extern __shared__ __nv_bfloat16 outs[];  // [U.n + 1][M][16R]
  __shared__ Union<kLowRows> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R);

  __shared__ uint32_t sfl[CS ? (kLowRows * kTopK + 1) * R : 1];
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
      else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }
  const uint64_t pol_ef = moe_pol_ef();
  // Streaming 3-step register ring (12 regs instead of ba[9]+bb[9]=72 regs): eliminates all 43 hot-loop
  // STL/LDL local-memory spills in k_moe_down<16,4,true> while keeping continuous 3-step cross-unit prefetch.
  auto unit_wptr = [&](int qq) -> const uint8_t* {
    if (qq < nr) {
      const int u = qq / R, tile = tile0 + qq % R;
      return a.w.w2 + (size_t)U.id[u] * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
    } else if (sh4) {
      const int tile = tile0 + (qq - nr);
      return a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
    } else {
      const int s = qq - nr, tile = tile0 + s / 2, nt = 2 * tile + (s & 1);
      return a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
    }
  };
  auto load_scale_cs = [&](int qq, uint32_t& x, uint32_t& y) {
    if (qq < nr) {
      const int u = qq / R, tile = tile0 + qq % R;
      const size_t e = U.id[u];
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[qq], lane,
                     x, y, pol_ef);
    } else if (sh4) {
      const int tile = tile0 + (qq - nr);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[qq], lane, x, y,
                     pol_ef);
    } else {
      const int s = qq - nr, tile = tile0 + s / 2;
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  auto load_scale_raw = [&](int qq, uint32_t (&s)[kP2]) {
    if (qq < nr) {
      const int u = qq / R, tile = tile0 + qq % R;
      const size_t e = U.id[u];
      const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
    } else if (sh4) {
      const int tile = tile0 + (qq - nr);
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
    } else {
      const int s0 = qq - nr, tile = tile0 + s0 / 2;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };

  constexpr int kPipe = 3;
  static_assert(kP2 % kPipe == 0, "kP2 divisible by kPipe");
  uint4 wb[kPipe];
  int q = warp;
  const uint8_t* wp = q < nunits ? unit_wptr(q) : nullptr;
  if constexpr (CS) {
    uint32_t xc = 0, yc = 0;
    if (q < nunits) {
#pragma unroll
      for (int p = 0; p < kPipe; ++p) wb[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
      load_scale_cs(q, xc, yc);
    }
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += W) {
      const int qn = q + W;
      const uint8_t* wp_nxt = qn < nunits ? unit_wptr(qn) : nullptr;
      uint32_t xn = 0, yn = 0;
      float c[2][4] = {};
      int slot, col;
      if (q < nr || sh4) {
        const bool is_sh = q >= nr;
        const int u = is_sh ? 0 : q / R;
        slot = is_sh ? U.n : u;
        col = 16 * (is_sh ? (q - nr) : (q % R));
        const uint8_t* arow = a.hq + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kJB;
        const uint32_t base4 = is_sh ? a.w.sh_c2.base4 : a.w.c2.base4;
        const uint8_t* sr = is_sh ? (a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32))
                                  : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32));
        code_steps_down(sfl[q], xc, yc, g, base4, sr, [&](int p, uint32_t sc) {
          const uint4 wv = wb[p % kPipe];
          if (p + kPipe < kP2) {
            wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
          }
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma4_b<0>(c[0], av[0], wv.x, sfa[0], sc);
          mma4_b<1>(c[0], av[1], wv.y, sfa[1], sc);
          mma4_b<2>(c[1], av[0], wv.z, sfa[0], sc);
          mma4_b<3>(c[1], av[1], wv.w, sfa[1], sc);
        });
      } else {
        const int qq = q - nr;
        slot = U.n;
        col = 16 * (qq / 2) + 8 * (qq & 1);
        const uint8_t* arow =
            a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          const uint4 wv = wb[p % kPipe];
          if (p + kPipe < kP2) {
            wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
          }
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma8(c[0], av, sfa, wv, __shfl_sync(~0u, xc, p), lo);
        }
      }
      if (live) {
        __nv_bfloat16* o = outs + ((size_t)slot * M + g) * (16 * R) + col + 2 * t;
        o[0] = __float2bfloat16_rn(c[0][0]);
        o[1] = __float2bfloat16_rn(c[0][1]);
        if (q < nr || sh4) {
          o[8] = __float2bfloat16_rn(c[1][0]);
          o[9] = __float2bfloat16_rn(c[1][1]);
        }
      }
      wp = wp_nxt;
      xc = xn;
      yc = yn;
    }
  } else {
    uint32_t sc_cur[kP2];
    if (q < nunits) {
#pragma unroll
      for (int p = 0; p < kPipe; ++p) wb[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
      load_scale_raw(q, sc_cur);
    }
    pdl_wait();
    pdl_launch_dependents();
    for (; q < nunits; q += W) {
      const int qn = q + W;
      const uint8_t* wp_nxt = qn < nunits ? unit_wptr(qn) : nullptr;
      uint32_t sc_nxt[kP2];
      float c[2][4] = {};
      int slot, col;
      if (q < nr || sh4) {
        const bool is_sh = q >= nr;
        const int u = is_sh ? 0 : q / R;
        slot = is_sh ? U.n : u;
        col = 16 * (is_sh ? (q - nr) : (q % R));
        const uint8_t* arow = a.hq + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)(is_sh ? kSlotSh : u) * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          const uint4 wv = wb[p % kPipe];
          if (p + kPipe < kP2) {
            wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_raw(qn, sc_nxt);
          }
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma4_b<0>(c[0], av[0], wv.x, sfa[0], sc_cur[p]);
          mma4_b<1>(c[0], av[1], wv.y, sfa[1], sc_cur[p]);
          mma4_b<2>(c[1], av[0], wv.z, sfa[0], sc_cur[p]);
          mma4_b<3>(c[1], av[1], wv.w, sfa[1], sc_cur[p]);
        }
      } else {
        const int qq = q - nr;
        slot = U.n;
        col = 16 * (qq / 2) + 8 * (qq & 1);
        const uint8_t* arow =
            a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          const uint4 wv = wb[p % kPipe];
          if (p + kPipe < kP2) {
            wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_raw(qn, sc_nxt);
          }
          uint2 av[2];
          uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma8(c[0], av, sfa, wv, sc_cur[p], lo);
        }
      }
      if (live) {
        __nv_bfloat16* o = outs + ((size_t)slot * M + g) * (16 * R) + col + 2 * t;
        o[0] = __float2bfloat16_rn(c[0][0]);
        o[1] = __float2bfloat16_rn(c[0][1]);
        if (q < nr || sh4) {
          o[8] = __float2bfloat16_rn(c[1][0]);
          o[9] = __float2bfloat16_rn(c[1][1]);
        }
      }
      wp = wp_nxt;
#pragma unroll
      for (int p = 0; p < kP2; ++p) sc_cur[p] = sc_nxt[p];
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * 16 * R; i += blockDim.x) {
    const int m = i / (16 * R), r = i % (16 * R);
    float v = 0.f;
    for (int u = 0; u < U.n; ++u)
      if (U.rows[u] >> m & 1) v += __bfloat162float(outs[((size_t)u * M + m) * (16 * R) + r]);
    v += __bfloat162float(outs[((size_t)U.n * M + m) * (16 * R) + r]);
    a.y[(size_t)m * kDim + 16 * tile0 + r] = v;
  }
}

// Production moe_down v2 (M=1, CS=true): KU=3 chunked double-buffer -> REG:123 (4 CTAs/SM vs 3), 0-bit exact.
template <int W, int R, bool SH_FP4 = false>
__global__ void __launch_bounds__(32 * W) k_moe_down_v2(Params a) {
  static_assert(kP2 == 9, "k_moe_down_v2 assumes kP2 == 9 (3 x 3)");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;
  extern __shared__ __nv_bfloat16 outs[];
  __shared__ Union<kLowRows> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union(U, a, M);
  const int nr = U.n * R, nunits = nr + (SH_FP4 ? R : 2 * R);

  __shared__ uint32_t sfl[(kLowRows * kTopK + 1) * R];
  const int nfl = nr + (SH_FP4 ? R : 0);
#pragma unroll 1
  for (int q = warp + W * lane; q < nfl; q += 32 * W) {
    if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
    else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
  }
  __syncwarp();

  auto unit_ptrs = [&](int q, const uint8_t*& wptr, const uint8_t*& srptr, uint32_t& fl) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      wptr = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      srptr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32);
      fl = sfl[q];
    } else if constexpr (SH_FP4) {
      const int tile = tile0 + (q - nr);
      wptr = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
      srptr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32);
      fl = sfl[q];
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      wptr = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      srptr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
      fl = 0u;
    }
  };
  const uint64_t pol_ef = moe_pol_ef();
  auto load3 = [&](uint4 (&b)[3], const uint8_t* wptr, int p0) {
    b[0] = moe_ldg128_ef(wptr + (p0 + 0) * 512, pol_ef);
    b[1] = moe_ldg128_ef(wptr + (p0 + 1) * 512, pol_ef);
    b[2] = moe_ldg128_ef(wptr + (p0 + 2) * 512, pol_ef);
  };
  auto load_sc = [&](int q, const uint8_t* srptr, uint32_t fl, uint32_t& x, uint32_t& y) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, srptr, fl, lane, x, y, pol_ef);
    } else if constexpr (SH_FP4) {
      const int tile = tile0 + (q - nr);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, srptr, fl, lane, x, y, pol_ef);
    } else {
      x = __ldg(reinterpret_cast<const uint16_t*>(srptr) + min(lane, kP2 - 1));
      y = 0u;
    }
  };

  uint4 b0[3], b1[3];
  uint32_t x_cur = 0u, y_cur = 0u, x_nxt = 0u, y_nxt = 0u;
  const uint8_t *w_cur = nullptr, *sr_cur = nullptr;
  uint32_t fl_cur = 0u;

  int q = warp;
  if (q < nunits) {
    unit_ptrs(q, w_cur, sr_cur, fl_cur);
    load3(b0, w_cur, 0);
    load_sc(q, sr_cur, fl_cur, x_cur, y_cur);
  }
  pdl_wait();
  pdl_launch_dependents();

  const uint32_t base4 = a.w.c2.base4;
  constexpr int kOut = (kLowRows * 16 * R + 32 * W - 1) / (32 * W);
  const int nouts = M * 16 * R;
  const int nround = (nunits + W - 1) / W;
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
#pragma unroll 1
  for (int r = 0; r < nround; ++r) {
    const int qw = r * W + warp;
    if (qw < nunits) {
      const uint8_t *w_nxt = nullptr, *sr_nxt = nullptr;
      uint32_t fl_nxt = 0u;
      const bool has_nxt = (qw + W) < nunits;
      float c[2][4] = {};
      if (qw < nr || SH_FP4) {
        const bool is_sh = qw >= nr;
        const int u = is_sh ? 0 : qw / R;
        const int slot_rb = is_sh ? kSlotSh : u;
        const uint8_t* arow = a.hq + ((size_t)slot_rb * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)slot_rb * kMaxRows + (live ? g : 0)) * kJB;
        const uint32_t base4_r = is_sh ? a.w.sh_c2.base4 : base4;
        auto comp3_r = [&](const uint4 (&b)[3], int p0) {
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int p = p0 + k;
            uint32_t sc;
            if (__builtin_expect((fl_cur >> p) & 1u, 0)) {
              const int rr = __popc(fl_cur & ((1u << p) - 1u));
              sc = rr < 4 ? __shfl_sync(~0u, y_cur, rr * 8 + g)
                          : __ldg(reinterpret_cast<const uint32_t*>(sr_cur + p * 32 + g * 4));
            } else {
              sc = ((__shfl_sync(~0u, x_cur, p) >> g) & 0x01010101u) + base4_r;
            }
            uint2 av[2]; uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma4_b<0>(c[0], av[0], b[k].x, sfa[0], sc);
            mma4_b<1>(c[0], av[1], b[k].y, sfa[1], sc);
            mma4_b<2>(c[1], av[0], b[k].z, sfa[0], sc);
            mma4_b<3>(c[1], av[1], b[k].w, sfa[1], sc);
          }
        };
        load3(b1, w_cur, 3); comp3_r(b0, 0);
        load3(b0, w_cur, 6); comp3_r(b1, 3);
        if (has_nxt) { unit_ptrs(qw + W, w_nxt, sr_nxt, fl_nxt); load3(b1, w_nxt, 0); load_sc(qw + W, sr_nxt, fl_nxt, x_nxt, y_nxt); }
        comp3_r(b0, 6);
        if (live) {
          __nv_bfloat16* o = outs + ((size_t)(r & 1) * W + warp) * M * 16 + (size_t)g * 16;
          o[2 * t] = __float2bfloat16_rn(c[0][0]); o[2 * t + 1] = __float2bfloat16_rn(c[0][1]);
          o[8 + 2 * t] = __float2bfloat16_rn(c[1][0]); o[9 + 2 * t] = __float2bfloat16_rn(c[1][1]);
        }
      } else {
        const int qq = qw - nr;
        const int sh_half = qq & 1;
        const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
        auto comp3_s = [&](const uint4 (&b)[3], int p0) {
#pragma unroll
          for (int k = 0; k < 3; ++k) {
            const int p = p0 + k;
            uint2 av[2]; uint32_t sfa[2];
            act_frag(av, sfa, arow, srow, p, live, odd);
            mma8(c[0], av, sfa, b[k], __shfl_sync(~0u, x_cur, p), lo);
          }
        };
        load3(b1, w_cur, 3); comp3_s(b0, 0);
        load3(b0, w_cur, 6); comp3_s(b1, 3);
        if (has_nxt) { unit_ptrs(qw + W, w_nxt, sr_nxt, fl_nxt); load3(b1, w_nxt, 0); load_sc(qw + W, sr_nxt, fl_nxt, x_nxt, y_nxt); }
        comp3_s(b0, 6);
        if (live) {
          __nv_bfloat16* o = outs + ((size_t)(r & 1) * W + warp) * M * 16 + (size_t)g * 16;
          const int c0 = 8 * sh_half + 2 * t;
          o[c0] = __float2bfloat16_rn(c[0][0]); o[c0 + 1] = __float2bfloat16_rn(c[0][1]);
        }
      }
      if (has_nxt) {
        b0[0] = b1[0]; b0[1] = b1[1]; b0[2] = b1[2];
        x_cur = x_nxt; y_cur = y_nxt; w_cur = w_nxt; sr_cur = sr_nxt; fl_cur = fl_nxt;
      }
    }
    __syncthreads();
    const int buf = r & 1;
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= nouts) break;
      const int m = o / (16 * R), rcol = o % (16 * R);
      const int tile = rcol / 16, c16 = rcol & 15;
      float x = v[j];
#pragma unroll
      for (int jj = 0; jj < W; ++jj) {
        const int qo = r * W + jj;
        bool take = false;
        if (qo < nunits) {
          if (qo < nr) {
            take = ((qo % R) == tile) && ((U.rows[qo / R] >> m) & 1);
          } else if constexpr (SH_FP4) {
            take = (qo == nr + tile);
          } else {
            take = (qo == nr + 2 * tile + (c16 >> 3));
          }
        }
        if (take) x += __bfloat162float(outs[((size_t)buf * W + jj) * M * 16 + (size_t)m * 16 + c16]);
      }
      v[j] = x;
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= nouts) break;
    const int m = o / (16 * R), rcol = o % (16 * R);
    a.y[(size_t)m * kDim + 16 * tile0 + rcol] = v[j];
  }
}

// Production moe_down v2_54 (M=2..4, CS=true): 5+4 zero-copy double-buffer -> REG:94, 2 CTA/SM (all 80 CTAs in Wave 1), 0-bit exact.
template <int W, int R, bool SH_FP4 = false>
__global__ void __launch_bounds__(32 * W) k_moe_down_v2_54(Params a) {
  static_assert(kP2 == 9, "k_moe_down_v2_54 assumes kP2 == 9 (5 + 4)");
  constexpr int kMaxRows = kLowRows, kSlotSh = kLowRows * kTopK;
  extern __shared__ __nv_bfloat16 outs[];
  __shared__ Union<kLowRows> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union(U, a, M);
  const int nr = U.n * R, nunits = nr + (SH_FP4 ? R : 2 * R);

  __shared__ uint32_t sfl[(kLowRows * kTopK + 1) * R];
  const int nfl = nr + (SH_FP4 ? R : 0);
#pragma unroll 1
  for (int q = warp + W * lane; q < nfl; q += 32 * W) {
    if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
    else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
  }
  __syncwarp();

  auto unit_ptrs = [&](int q, const uint8_t*& wptr, const uint8_t*& srptr, uint32_t& fl) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      wptr = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
      srptr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32);
      fl = sfl[q];
    } else if constexpr (SH_FP4) {
      const int tile = tile0 + (q - nr);
      wptr = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
      srptr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32);
      fl = sfl[q];
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      wptr = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
      srptr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
      fl = 0u;
    }
  };
  const uint64_t pol_ef = moe_pol_ef();
  auto load5 = [&](uint4 (&b)[5], const uint8_t* wptr) {
#pragma unroll
    for (int k = 0; k < 5; ++k) b[k] = moe_ldg128_ef(wptr + k * 512, pol_ef);
  };
  auto load4 = [&](uint4 (&b)[4], const uint8_t* wptr) {
#pragma unroll
    for (int k = 0; k < 4; ++k) b[k] = moe_ldg128_ef(wptr + (5 + k) * 512, pol_ef);
  };
  auto load_sc = [&](int q, const uint8_t* srptr, uint32_t fl, uint32_t& x, uint32_t& y) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, srptr, fl, lane, x, y, pol_ef);
    } else if constexpr (SH_FP4) {
      const int tile = tile0 + (q - nr);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, srptr, fl, lane, x, y, pol_ef);
    } else {
      x = __ldg(reinterpret_cast<const uint16_t*>(srptr) + min(lane, kP2 - 1));
      y = 0u;
    }
  };

  uint4 b0[5], b1[4];
  uint32_t x_cur = 0u, y_cur = 0u, x_nxt = 0u, y_nxt = 0u;
  const uint8_t *w_cur = nullptr, *sr_cur = nullptr;
  uint32_t fl_cur = 0u;

  int q = warp;
  if (q < nunits) {
    unit_ptrs(q, w_cur, sr_cur, fl_cur);
    load5(b0, w_cur);
    load_sc(q, sr_cur, fl_cur, x_cur, y_cur);
  }
  pdl_wait();
  pdl_launch_dependents();

  const uint32_t base4 = a.w.c2.base4;
  constexpr int kOut = (kLowRows * 16 * R + 32 * W - 1) / (32 * W);
  const int nouts = M * 16 * R;
  const int nround = (nunits + W - 1) / W;
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
#pragma unroll 1
  for (int r = 0; r < nround; ++r) {
    const int qw = r * W + warp;
    if (qw < nunits) {
      const uint8_t *w_nxt = nullptr, *sr_nxt = nullptr;
      uint32_t fl_nxt = 0u;
      const bool has_nxt = (qw + W) < nunits;
      float c[2][4] = {};
      if (qw < nr || SH_FP4) {
        const bool is_sh = qw >= nr;
        const int u = is_sh ? 0 : qw / R;
        const int slot_rb = is_sh ? kSlotSh : u;
        const uint8_t* arow = a.hq + ((size_t)slot_rb * kMaxRows + (live ? g : 0)) * kInter + 8 * t;
        const uint8_t* srow = a.hs + ((size_t)slot_rb * kMaxRows + (live ? g : 0)) * kJB;
        const uint32_t base4_r = is_sh ? a.w.sh_c2.base4 : base4;
        auto step_r = [&](const uint4& w, int p) {
          uint32_t sc;
          if (__builtin_expect((fl_cur >> p) & 1u, 0)) {
            const int rr = __popc(fl_cur & ((1u << p) - 1u));
            sc = rr < 4 ? __shfl_sync(~0u, y_cur, rr * 8 + g)
                        : __ldg(reinterpret_cast<const uint32_t*>(sr_cur + p * 32 + g * 4));
          } else {
            sc = ((__shfl_sync(~0u, x_cur, p) >> g) & 0x01010101u) + base4_r;
          }
          uint2 av[2]; uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma4_b<0>(c[0], av[0], w.x, sfa[0], sc);
          mma4_b<1>(c[0], av[1], w.y, sfa[1], sc);
          mma4_b<2>(c[1], av[0], w.z, sfa[0], sc);
          mma4_b<3>(c[1], av[1], w.w, sfa[1], sc);
        };
        load4(b1, w_cur);
#pragma unroll
        for (int k = 0; k < 5; ++k) step_r(b0[k], k);
        if (has_nxt) { unit_ptrs(qw + W, w_nxt, sr_nxt, fl_nxt); load5(b0, w_nxt); load_sc(qw + W, sr_nxt, fl_nxt, x_nxt, y_nxt); }
#pragma unroll
        for (int k = 0; k < 4; ++k) step_r(b1[k], 5 + k);
        if (live) {
          __nv_bfloat16* o = outs + ((size_t)(r & 1) * W + warp) * M * 16 + (size_t)g * 16;
          o[2 * t] = __float2bfloat16_rn(c[0][0]); o[2 * t + 1] = __float2bfloat16_rn(c[0][1]);
          o[8 + 2 * t] = __float2bfloat16_rn(c[1][0]); o[9 + 2 * t] = __float2bfloat16_rn(c[1][1]);
        }
      } else {
        const int qq = qw - nr;
        const int sh_half = qq & 1;
        const uint8_t* arow = a.hq + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
        const uint8_t* srow = a.hs + ((size_t)kSlotSh * kMaxRows + (live ? g : 0)) * kJB;
        auto step_s = [&](const uint4& w, int p) {
          uint2 av[2]; uint32_t sfa[2];
          act_frag(av, sfa, arow, srow, p, live, odd);
          mma8(c[0], av, sfa, w, __shfl_sync(~0u, x_cur, p), lo);
        };
        load4(b1, w_cur);
#pragma unroll
        for (int k = 0; k < 5; ++k) step_s(b0[k], k);
        if (has_nxt) { unit_ptrs(qw + W, w_nxt, sr_nxt, fl_nxt); load5(b0, w_nxt); load_sc(qw + W, sr_nxt, fl_nxt, x_nxt, y_nxt); }
#pragma unroll
        for (int k = 0; k < 4; ++k) step_s(b1[k], 5 + k);
        if (live) {
          __nv_bfloat16* o = outs + ((size_t)(r & 1) * W + warp) * M * 16 + (size_t)g * 16;
          const int c0 = 8 * sh_half + 2 * t;
          o[c0] = __float2bfloat16_rn(c[0][0]); o[c0 + 1] = __float2bfloat16_rn(c[0][1]);
        }
      }
      if (has_nxt) { x_cur = x_nxt; y_cur = y_nxt; w_cur = w_nxt; sr_cur = sr_nxt; fl_cur = fl_nxt; }
    }
    __syncthreads();
    const int buf = r & 1;
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= nouts) break;
      const int m = o / (16 * R), rcol = o % (16 * R);
      const int tile = rcol / 16, c16 = rcol & 15;
      float x = v[j];
#pragma unroll
      for (int jj = 0; jj < W; ++jj) {
        const int qo = r * W + jj;
        bool take = false;
        if (qo < nunits) {
          if (qo < nr) {
            take = ((qo % R) == tile) && ((U.rows[qo / R] >> m) & 1);
          } else if constexpr (SH_FP4) {
            take = (qo == nr + tile);
          } else {
            take = (qo == nr + 2 * tile + (c16 >> 3));
          }
        }
        if (take) x += __bfloat162float(outs[((size_t)buf * W + jj) * M * 16 + (size_t)m * 16 + c16]);
      }
      v[j] = x;
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= nouts) break;
    const int m = o / (16 * R), rcol = o % (16 * R);
    a.y[(size_t)m * kDim + 16 * tile0 + rcol] = v[j];
  }
}

// moe_down for 9..16 rows: k_moe_down's units (the MMAs' upper half carrying rows 8..15) in rounds of W,
// one per warp, whose outputs (bf16) meet in shared memory and are folded into fp32 sums (one or two
// per thread) in unit order, i.e. in expert-id order with the shared expert last: k_moe_down's fold,
// so the same bits, without keeping every unit's outputs (97 experts x 16 rows would not fit). CS: w2's
// scales from their 1-bit code, as in k_moe_down.
template <int W, int R, bool CS = false>
__global__ void __launch_bounds__(32 * W, 1) k_moe_down_r16(Params a) {
  constexpr int RB = kMaxRows, kOut = (RB * 16 * R + 32 * W - 1) / (32 * W);  // outputs per thread
  static_assert(W % R == 0, "a round holds whole experts");
  __shared__ __nv_bfloat16 outs[2][W][RB][16];  // a round's outputs: [its units][row][the unit's tile's columns]
  __shared__ Union<RB> U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;
  const int tile0 = blockIdx.x * R;
  build_union(U, a, M);  // the router (gate) finished before moe_up let this grid start
  const bool sh4 = a.w.sh_w2_4 != nullptr;
  const int nr = U.n * R, nunits = nr + (sh4 ? R : 2 * R), nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? (RB * kTopK + 1) * R : 1];  // CS: k_moe_down's flags
  if constexpr (CS) {
    const int nfl = nr + (sh4 ? R : 0);
#pragma unroll 1
    for (int q = warp + W * lane; q < nfl; q += 32 * W) {
      if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
      else sfl[q] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
    }
    __syncwarp();
  }

  const uint64_t pol_ef = moe_pol_ef();
  // Streaming 3-step register ring (12 regs instead of ba[9]+bb[9]=72 regs): zero register spills across all W/R.
  constexpr int kPipe = 3;
  static_assert(kP2 % kPipe == 0, "kP2 divisible by kPipe");
  auto unit_wptr = [&](int qq) -> const uint8_t* {
    if (qq < nr) {
      const int u = qq / R, tile = tile0 + qq % R;
      return a.w.w2 + (size_t)U.id[u] * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
    } else if (sh4) {
      const int tile = tile0 + (qq - nr);
      return a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
    } else {
      const int qq2 = qq - nr, tile = tile0 + qq2 / 2, nt = 2 * tile + (qq2 & 1);
      return a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
    }
  };
  auto load_scale_raw = [&](int qq, uint32_t (&s)[kP2]) {
    if (qq < nr) {
      const int u = qq / R, tile = tile0 + qq % R;
      const uint8_t* sr = a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
    } else if (sh4) {
      const int tile = tile0 + (qq - nr);
      const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
    } else {
      const int qq2 = qq - nr, tile = tile0 + qq2 / 2;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto load_scale_cs = [&](int qq, uint32_t& x, uint32_t& y) {
    if (qq < nr) {
      const int u = qq / R, tile = tile0 + qq % R;
      const size_t e = U.id[u];
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[qq], lane,
                     x, y, pol_ef);
    } else if (sh4) {
      const int tile = tile0 + (qq - nr);
      code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32), sfl[qq], lane, x, y,
                     pol_ef);
    } else {
      const int qq2 = qq - nr, tile = tile0 + qq2 / 2;
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  // round k's units folded into this thread's sums: per output, its tile's routed units of the round in
  // order (rows that picked the expert), then the shared expert's unit if it is in the round
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
  auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][RB][16]) {
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int q = k * W + jj;
        if (q >= nr) break;
        if (U.rows[q / R] >> m & 1) x += __bfloat162float(ob[jj][m][c16]);
      }
      const int js = nr + (sh4 ? tile : (2 * tile + (c16 >> 3))) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(ob[js][m][c16]);
      v[j] = x;
    }
  };

  uint4 wb[kPipe];
  int q = warp;
  const uint8_t* wp = q < nunits ? unit_wptr(q) : nullptr;
  if constexpr (CS) {
    uint32_t xc = 0, yc = 0;
    if (q < nunits) {
#pragma unroll
      for (int p = 0; p < kPipe; ++p) wb[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
      load_scale_cs(q, xc, yc);
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; ++k, q += W) {
      const int qn = q + W;
      const uint8_t* wp_nxt = qn < nunits ? unit_wptr(qn) : nullptr;
      uint32_t xn = 0, yn = 0;
      if (q < nunits) {
        __nv_bfloat16 (&o)[RB][16] = outs[k & 1][warp];
        float c[2][4] = {};
        const bool sh = q >= nr, sh_fp8 = sh && !sh4;
        const int slot = sh ? RB * kTopK : q / R;
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
        if (!sh_fp8) {
          const uint32_t base4 = sh ? a.w.sh_c2.base4 : a.w.c2.base4;
          const uint8_t* sr = sh ? (a.w.sh_s2_4 + (size_t)(tile0 + (q - nr)) * (kP2 * 32))
                                 : (a.w.s2 + (size_t)U.id[q / R] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32));
          code_steps_down(sfl[q], xc, yc, g, base4, sr, [&](int p, uint32_t sc) {
            const uint4 wv = wb[p % kPipe];
            if (p + kPipe < kP2) {
              wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
            } else if (wp_nxt) {
              wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
              if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
            }
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma4h_b<0>(c[0], av[0], av2[0], wv.x, sfa[0], sc);
            mma4h_b<1>(c[0], av[1], av2[1], wv.y, sfa[1], sc);
            mma4h_b<2>(c[1], av[0], av2[0], wv.z, sfa[0], sc);
            mma4h_b<3>(c[1], av[1], av2[1], wv.w, sfa[1], sc);
          });
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = wb[p % kPipe];
            if (p + kPipe < kP2) {
              wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
            } else if (wp_nxt) {
              wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
              if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
            }
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(c[0], av, av2, sfa, wv, __shfl_sync(~0u, xc, p), lo);
          }
        }
        const int col = sh_fp8 ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
        if (live) {
          o[g][col] = __float2bfloat16_rn(c[0][0]), o[g][col + 1] = __float2bfloat16_rn(c[0][1]);
          if (!sh_fp8) o[g][col + 8] = __float2bfloat16_rn(c[1][0]), o[g][col + 9] = __float2bfloat16_rn(c[1][1]);
        }
        if (live2) {
          o[g + 8][col] = __float2bfloat16_rn(c[0][2]), o[g + 8][col + 1] = __float2bfloat16_rn(c[0][3]);
          if (!sh_fp8) o[g + 8][col + 8] = __float2bfloat16_rn(c[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(c[1][3]);
        }
      }
      __syncthreads();
      fold(k, outs[k & 1]);
      wp = wp_nxt;
      xc = xn;
      yc = yn;
    }
  } else {
    uint32_t sc_cur[kP2];
    if (q < nunits) {
#pragma unroll
      for (int p = 0; p < kPipe; ++p) wb[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
      load_scale_raw(q, sc_cur);
    }
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; ++k, q += W) {
      const int qn = q + W;
      const uint8_t* wp_nxt = qn < nunits ? unit_wptr(qn) : nullptr;
      uint32_t sc_nxt[kP2];
      if (q < nunits) {
        __nv_bfloat16 (&o)[RB][16] = outs[k & 1][warp];
        float c[2][4] = {};
        const bool sh = q >= nr, sh_fp8 = sh && !sh4;
        const int slot = sh ? RB * kTopK : q / R;
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
        if (!sh_fp8) {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = wb[p % kPipe];
            if (p + kPipe < kP2) {
              wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
            } else if (wp_nxt) {
              wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
              if (p == kP2 - kPipe) load_scale_raw(qn, sc_nxt);
            }
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma4h_b<0>(c[0], av[0], av2[0], wv.x, sfa[0], sc_cur[p]);
            mma4h_b<1>(c[0], av[1], av2[1], wv.y, sfa[1], sc_cur[p]);
            mma4h_b<2>(c[1], av[0], av2[0], wv.z, sfa[0], sc_cur[p]);
            mma4h_b<3>(c[1], av[1], av2[1], wv.w, sfa[1], sc_cur[p]);
          }
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            const uint4 wv = wb[p % kPipe];
            if (p + kPipe < kP2) {
              wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
            } else if (wp_nxt) {
              wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
              if (p == kP2 - kPipe) load_scale_raw(qn, sc_nxt);
            }
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(c[0], av, av2, sfa, wv, sc_cur[p], lo);
          }
        }
        const int col = sh_fp8 ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;
        if (live) {
          o[g][col] = __float2bfloat16_rn(c[0][0]), o[g][col + 1] = __float2bfloat16_rn(c[0][1]);
          if (!sh_fp8) o[g][col + 8] = __float2bfloat16_rn(c[1][0]), o[g][col + 9] = __float2bfloat16_rn(c[1][1]);
        }
        if (live2) {
          o[g + 8][col] = __float2bfloat16_rn(c[0][2]), o[g + 8][col + 1] = __float2bfloat16_rn(c[0][3]);
          if (!sh_fp8) o[g + 8][col + 8] = __float2bfloat16_rn(c[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(c[1][3]);
        }
      }
      __syncthreads();
      fold(k, outs[k & 1]);
      wp = wp_nxt;
#pragma unroll
      for (int p = 0; p < kP2; ++p) sc_cur[p] = sc_nxt[p];
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// ---------------------------------------------------------------------------------------------
// exact wide: the MoE of a wide step (17..64 rows) with the decode kernels' arithmetic and one read of every expert.
// The union is taken over all the step's rows; an expert's rows (those that picked it) are packed into the MMAs' 16
// row slots, in groups of 16 when more than 16 rows picked it, each group's MMAs on the weights already in registers.
// Per (row, expert) the sums are k_moe_up_r16's (WK = 4 slices of w1 / w3 in step order, the fixed-order sum, bf16,
// SwiGLU, the routing weight, bf16, act_quant per 32) and k_moe_down_r16's (one chain of 9 steps, bf16; per row the
// experts folded in fp32 in expert-id order, the shared expert last): the bits of moe() on any 1..16 of the rows.
// The router's picks come in idx / wts (router_topk). Workspace: hq [kWPicks + kWRows][576] (slot = the pick's index
// row * 6 + k; the shared expert's row m at kWPicks + m), then hs [..][18].
constexpr int kWRows = 64, kWPicks = kWRows * kTopK;

struct UnionW {
  int n;                                 // experts in the union
  int id[kWPicks];                       // sorted
  int off[kWPicks + 1];                  // expert r's picks: pk[off[r] .. off[r + 1])
  uint16_t pk[kWPicks];                  // pick indices (row * 6 + k) by expert, rows ascending
  uint32_t rlo[kWPicks], rhi[kWPicks];   // bit m: row m picked the expert
  uint32_t mask[kMaskWords];
  int pre[kMaskWords];
  float w[kWPicks];                      // routing weights by pick index
};

// All threads of the CTA (a multiple of 32). idx / wts through L2 (an earlier kernel wrote them).
__device__ void build_union_w(UnionW& U, const Params& a, int M) {
  const int tid = threadIdx.x, nt = blockDim.x, ne = M * kTopK;
  if (tid < kMaskWords) U.mask[tid] = 0;
  for (int i = tid; i < kWPicks; i += nt) U.rlo[i] = 0, U.rhi[i] = 0, U.off[i + 1] = 0;
  if (tid == 0) U.off[0] = 0;
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    const int id = __ldcg(a.idx + i);
    U.w[i] = __ldcg(a.wts + i);
    if ((unsigned)id >= (unsigned)(32 * kMaskWords)) continue;
    atomicOr(&U.mask[id >> 5], 1u << (id & 31));
  }
  __syncthreads();
  if (tid < 32) {
    int c = tid < kMaskWords ? __popc(U.mask[tid]) : 0, incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (tid >= o) incl += v;
    }
    if (tid < kMaskWords) U.pre[tid] = incl - c;
    if (tid == 31) U.n = incl;
  }
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    const int id = __ldcg(a.idx + i);
    if ((unsigned)id >= (unsigned)(32 * kMaskWords)) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    U.id[r] = id;
    atomicAdd(&U.off[r + 1], 1);
    if (m < 32) atomicOr(&U.rlo[r], 1u << m);
    else atomicOr(&U.rhi[r], 1u << (m - 32));
  }
  __syncthreads();
  if (tid == 0)
    for (int r = 0; r < U.n; ++r) U.off[r + 1] += U.off[r];
  __syncthreads();
  for (int i = tid; i < ne; i += nt) {
    const int id = __ldcg(a.idx + i);
    if ((unsigned)id >= (unsigned)(32 * kMaskWords)) continue;
    const int r = U.pre[id >> 5] + __popc(U.mask[id >> 5] & ((1u << (id & 31)) - 1));
    const int m = i / kTopK;
    const int below = m < 32 ? __popc(U.rlo[r] & ((1u << m) - 1)) : __popc(U.rlo[r]) + __popc(U.rhi[r] & ((1u << (m - 32)) - 1));
    U.pk[U.off[r] + below] = (uint16_t)i;
  }
  __syncthreads();
}

// moe_up: k_moe_up_r16<2, 4, 2>'s tasks (expert, 32 intermediate rows), weight loads and MMAs. GQ: the groups of 16
// row slots whose sums a pass over the task's weights keeps in registers (an expert picked by more rows takes another
// pass over its weights, from L2).
template <int GQ, bool CS>
__global__ void __launch_bounds__(256, 1) k_moe_up_rg(Params a) {
  constexpr int NT = 2, WN = 2, WK = 4, KU = 2, RB = kMaxRows;
  static_assert(!CS || (kP1 % WK == 0 && kP1 / WK <= 32 && 2 * KU < 32), "no scale-code build");
  __shared__ UnionW U;
  __shared__ float red[WK][RB][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  pdl_wait();
  build_union_w(U, a, M);
  pdl_launch_dependents();
  const int ntask = kJB * (1 + U.n);
#pragma unroll 1
  for (int task = blockIdx.x; task < ntask; task += (int)gridDim.x) {
    const bool sh = task < kJB;
    const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += GQ * RB) {
      int ra[GQ], rb[GQ];  // this lane's rows of each group (slots s0 + 16 q + g and + 8), -1: none
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        const int sa = s0 + RB * q + g, sb = sa + 8;
        ra[q] = sa < cnt ? (sh ? sa : U.pk[o0 + sa] / kTopK) : -1;
        rb[q] = sb < cnt ? (sh ? sb : U.pk[o0 + sb] / kTopK) : -1;
      }
      const int ng = min(GQ, (cnt - s0 + RB - 1) / RB);  // groups of this pass
      float c[GQ][NT][2][4];
#pragma unroll
      for (int q = 0; q < GQ; ++q)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) c[q][i][h][0] = c[q][i][h][1] = c[q][i][h][2] = c[q][i][h][3] = 0.f;
      // activation fragments of step p for group q: rows ra (the MMA's lower half) and rb (upper); o8: FP8 k order
      auto frag = [&](uint2 (&av)[2], uint2 (&av2)[2], uint32_t (&sfa)[2], int q, int p, bool o8) {
        const int ko = o8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
        const bool live = ra[q] >= 0, live2 = rb[q] >= 0, slive = odd ? live2 : live;
        const uint8_t* arow = a.xq + (size_t)(live ? ra[q] : 0) * kDim + ko;
        const uint8_t* arow2 = a.xq + (size_t)(live2 ? rb[q] : 0) * kDim + ko;
        const uint8_t* srowm = a.xs + (size_t)(odd ? (live2 ? rb[q] : 0) : (live ? ra[q] : 0)) * kKB1;
        act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
      };
      const uint64_t pol_ef = moe_pol_ef();
      if (sh) {
        const uint8_t* w8[NT][2];
        const uint8_t* sr8[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          const uint8_t* Wm = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
          w8[i][0] = Wm + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
          w8[i][1] = w8[i][0] + 8 * kDim;
          sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
        }
        uint4 c8a[NT][2], c8b[NT][2];
        uint32_t s8a[NT], s8b[NT];
        auto load8 = [&](uint4 (&b)[NT][2], uint32_t (&s)[NT], int p) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            b[i][0] = moe_ldg128_ef(w8[i][0] + p * 512, pol_ef);
            b[i][1] = moe_ldg128_ef(w8[i][1] + p * 512, pol_ef);
            s[i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * p));
          }
        };
        auto comp8 = [&](const uint4 (&b)[NT][2], const uint32_t (&s)[NT], int p) {
#pragma unroll
          for (int q = 0; q < GQ; ++q) {
            if (q >= ng) break;
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            frag(av, av2, sfa, q, p, true);
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              mma8h(c[q][i][0], av, av2, sfa, b[i][0], s[i], lo);
              mma8h(c[q][i][1], av, av2, sfa, b[i][1], s[i], lo);
            }
          }
        };
        load8(c8a, s8a, p0);
        for (int p = p0; p < p1; p += 2) {
          if (p + 1 < p1) load8(c8b, s8b, p + 1);
          comp8(c8a, s8a, p);
          if (p + 1 >= p1) break;
          if (p + 2 < p1) load8(c8a, s8a, p + 2);
          comp8(c8b, s8b, p + 1);
        }
      } else {
        const int e = U.id[u];
        const uint8_t* w4[NT];
        const uint8_t* sr4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
          sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
        }
        uint4 ba[KU][NT], bb[KU][NT];
        uint32_t sa[KU][NT], sb[KU][NT];
        const uint32_t* cw[NT];  // CS: the tiles' code blocks, raw flags of steps p0.., the pair's base
        uint32_t fl[NT], b4[NT];
        if constexpr (CS) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
            const ScaleCode& kc = ti < 2 ? a.w.c1 : a.w.c3;
            cw[i] = kc.code + ((size_t)e * kT13 + tile) * kB13;
            b4[i] = kc.base4;
            fl[i] = code_flags_up(cw[i], p0);
          }
        }
        auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
          for (int x = 0; x < KU; ++x)
            if (p + x < p1) {
#pragma unroll
              for (int q = 0; q < GQ; ++q) {
                if (q >= ng) break;
                uint2 av[2], av2[2];
                uint32_t sfa[2];
                frag(av, av2, sfa, q, p + x, false);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[x][i];
                  uint32_t sc = s[x][i];
                  if constexpr (CS) sc = fl[i] >> (p + x - p0) & 1u ? sc : ((sc >> g) & 0x01010101u) + b4[i];
                  mma4h_b<0>(c[q][i][0], av[0], av2[0], w.x, sfa[0], sc);
                  mma4h_b<1>(c[q][i][0], av[1], av2[1], w.y, sfa[1], sc);
                  mma4h_b<2>(c[q][i][1], av[0], av2[0], w.z, sfa[0], sc);
                  mma4h_b<3>(c[q][i][1], av[1], av2[1], w.w, sfa[1], sc);
                }
              }
            }
        };
        if constexpr (CS) {  // k_moe_up_r16's schedule: a step's word is its code word or, flagged, the raw one
          auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) b[x][i] = moe_ldg128_ef(w4[i] + (p + x) * 512, pol_ef);
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i)
                  s[x][i] = moe_ldg32_sel_ef(f[i] >> (p - p0), 1u << x, sr4[i] + (p + x) * 32, cw[i] + p + x, pol_ef);
          };
          const uint32_t none[NT] = {};
          load4c(ba, sa, p0, none);
          if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
          for (int i = 0; i < NT; ++i)
            if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
              for (int x = 0; x < 2 * KU; ++x)
                if (p0 + x < p1 && (fl[i] >> x & 1u)) {
                  const uint32_t v = moe_ldg32_ef(sr4[i] + (p0 + x) * 32, pol_ef);
                  if (x < KU) sa[x][i] = v;
                  else sb[x - KU][i] = v;
                }
          for (int p = p0; p < p1; p += 2 * KU) {
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
            comp4(bb, sb, p + KU);
            if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
          }
        } else {
          auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int x = 0; x < KU; ++x)
              if (p + x < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  b[x][i] = moe_ldg128_ef(w4[i] + (p + x) * 512, pol_ef);
                  s[x][i] = moe_ldg32_ef(sr4[i] + (p + x) * 32, pol_ef);
                }
          };
          load4(ba, sa, p0);
          for (int p = p0; p < p1; p += 2 * KU) {
            if (p + KU < p1) load4(bb, sb, p + KU);
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
            comp4(bb, sb, p + KU);
          }
        }
      }
      // each group through k_moe_up_r16's reduction and epilogue; rows 0..31 of the task are w1 (gate), 32..63 w3 (up)
#pragma unroll
      for (int q = 0; q < GQ; ++q) {
        if (q >= ng) break;
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
            if (ra[q] >= 0) red[wi_k][g][r] = c[q][i][h][0], red[wi_k][g][r + 1] = c[q][i][h][1];
            if (rb[q] >= 0) red[wi_k][g + 8][r] = c[q][i][h][2], red[wi_k][g + 8][r + 1] = c[q][i][h][3];
          }
        __syncthreads();
        for (int m = warp; m < RB; m += WN * WK) {
          const int sl = s0 + RB * q + m;
          if (sl >= cnt) continue;
          float gs = 0.f, us = 0.f;
#pragma unroll
          for (int k = 0; k < WK; ++k) gs += red[k][m][lane], us += red[k][m][32 + lane];
          float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
          up = fminf(fmaxf(up, -10.f), 10.f);
          gt = fminf(gt, 10.f);
          float h = gt / (1.0f + expf(-gt)) * up;
          int slot = kWPicks + sl;
          if (!sh) {
            slot = U.pk[o0 + sl];
            h = U.w[slot] * h;
          }
          h = __bfloat162float(__float2bfloat16_rn(h));
          const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
          a.hq[(size_t)slot * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
          if (lane == 0) a.hs[(size_t)slot * kJB + jb] = (uint8_t)e;
        }
        __syncthreads();
      }
    }
  }
}

// moe_down: k_moe_down_r16<8, 4>'s units, rounds and fold; a unit's rows in groups of 16 slots on the weights in its
// warp's registers, its outputs (bf16) by row. CS: w2's scales from their 1-bit code, as k_moe_down_r16.
template <bool CS>
__global__ void __launch_bounds__(256, 1) k_moe_down_rg(Params a) {
  constexpr int W = 8, R = 4, RB = kMaxRows, kOut = (kWRows * 16 * R + 32 * W - 1) / (32 * W);  // outputs per thread
  __shared__ __nv_bfloat16 outs[2][W][kWRows][16];  // a round's outputs: [its units][row][the unit's tile's columns]
  __shared__ UnionW U;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool odd = lane & 1, lo = t < 2;
  const int tile0 = blockIdx.x * R;
  build_union_w(U, a, M);  // the router finished before moe_up let this grid start
  const int nr = U.n * R, nunits = nr + 2 * R, nround = (nunits + W - 1) / W;
  __shared__ uint32_t sfl[CS ? kWPicks * R : 1];  // CS: the routed units' raw flags
  if constexpr (CS) {
#pragma unroll 1
    for (int q = warp + W * lane; q < nr; q += 32 * W)
      sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
    __syncwarp();
  }

  const uint64_t pol_ef = moe_pol_ef();
  auto loadw = [&](uint4 (&b)[kP2], int q) {
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      const uint8_t* w = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = moe_ldg128_ef(w + p * 512, pol_ef);
    } else {
      const int qq = q - nr, tile = tile0 + qq / 2, nt = 2 * tile + (qq & 1);
      const uint8_t* w = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
      for (int p = 0; p < kP2; ++p) b[p] = moe_ldg128_ef(w + p * 512, pol_ef);
    }
  };
  auto load = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const uint8_t* sr = a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
    } else {
      const int tile = tile0 + (q - nr) / 2;
      const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
      for (int p = 0; p < kP2; ++p) s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
    }
  };
  auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int q) {
    loadw(b, q);
    if (q < nr) {
      const int u = q / R, tile = tile0 + q % R;
      const size_t e = U.id[u];
      code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[CS ? q : 0], lane, x, y, pol_ef);
    } else {
      const int tile = tile0 + (q - nr) / 2;
      x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
    }
  };
  // unit q's outputs (bf16) into o [row][column of its tile]. routed(step): calls step(p, scale word) for its 9 steps
  // in order; shared(p): the shared expert's scale word of step p.
  auto comp = [&](const uint4 (&b)[kP2], int q, __nv_bfloat16 (&o)[kWRows][16], auto&& routed, auto&& shared) {
    const bool sh = q >= nr;
    const int u = sh ? 0 : q / R;
    const int o0 = sh ? 0 : U.off[u], cnt = sh ? M : U.off[u + 1] - o0;
    const int col = sh ? 8 * ((q - nr) & 1) + 2 * t : 2 * t;  // the shared expert: one 8-row half per unit
#pragma unroll 1
    for (int s0 = 0; s0 < cnt; s0 += RB) {
      float c[2][4] = {};
      const int sa = s0 + g, sb = sa + 8;
      const bool live = sa < cnt, live2 = sb < cnt, slive = odd ? live2 : live;
      const int pa = live ? (sh ? kWPicks + sa : U.pk[o0 + sa]) : 0, pb = live2 ? (sh ? kWPicks + sb : U.pk[o0 + sb]) : 0;
      const int ko = sh ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t;
      const uint8_t* arow = a.hq + (size_t)pa * kInter + ko;
      const uint8_t* arow2 = a.hq + (size_t)pb * kInter + ko;
      const uint8_t* srowm = a.hs + (size_t)(odd ? pb : pa) * kJB;
      if (!sh) {
        routed([&](int p, uint32_t sc) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma4h_b<0>(c[0], av[0], av2[0], b[p].x, sfa[0], sc);
          mma4h_b<1>(c[0], av[1], av2[1], b[p].y, sfa[1], sc);
          mma4h_b<2>(c[1], av[0], av2[0], b[p].z, sfa[0], sc);
          mma4h_b<3>(c[1], av[1], av2[1], b[p].w, sfa[1], sc);
        });
      } else {
#pragma unroll
        for (int p = 0; p < kP2; ++p) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
          mma8h(c[0], av, av2, sfa, b[p], shared(p), lo);
        }
      }
      const int ma = sh ? sa : pa / kTopK, mb = sh ? sb : pb / kTopK;  // the slots' rows
      if (live) {
        o[ma][col] = __float2bfloat16_rn(c[0][0]), o[ma][col + 1] = __float2bfloat16_rn(c[0][1]);
        if (!sh) o[ma][col + 8] = __float2bfloat16_rn(c[1][0]), o[ma][col + 9] = __float2bfloat16_rn(c[1][1]);
      }
      if (live2) {
        o[mb][col] = __float2bfloat16_rn(c[0][2]), o[mb][col + 1] = __float2bfloat16_rn(c[0][3]);
        if (!sh) o[mb][col + 8] = __float2bfloat16_rn(c[1][2]), o[mb][col + 9] = __float2bfloat16_rn(c[1][3]);
      }
    }
  };
  auto comp_raw = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int q, __nv_bfloat16 (&o)[kWRows][16]) {
    comp(b, q, o,
         [&](auto&& step) {
#pragma unroll
           for (int p = 0; p < kP2; ++p) step(p, s[p]);
         },
         [&](int p) { return s[p]; });
  };
  auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int q, __nv_bfloat16 (&o)[kWRows][16]) {
    comp(b, q, o,
         [&](auto&& step) {
           code_steps_down(sfl[CS ? q : 0], x, y, g, a.w.c2.base4,
                           a.w.s2 + (size_t)U.id[q / R] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32), step);
         },
         [&](int p) { return __shfl_sync(~0u, x, p); });
  };
  // round k's units folded into this thread's sums: per output, its tile's routed units of the round in order (rows
  // that picked the expert), then the shared expert's unit if it is in the round (k_moe_down_r16's fold)
  float v[kOut];
#pragma unroll
  for (int j = 0; j < kOut; ++j) v[j] = 0.f;
  auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][kWRows][16]) {
#pragma unroll
    for (int j = 0; j < kOut; ++j) {
      const int o = threadIdx.x + 32 * W * j;
      if (o >= M * 16 * R) break;
      const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
      float x = v[j];
      for (int jj = tile; jj < W; jj += R) {
        const int q = k * W + jj;
        if (q >= nr) break;
        const int uu = q / R;
        if (m < 32 ? (U.rlo[uu] >> m & 1u) : (U.rhi[uu] >> (m - 32) & 1u)) x += __bfloat162float(ob[jj][m][c16]);
      }
      const int js = nr + 2 * tile + (c16 >> 3) - k * W;
      if (js >= 0 && js < W) x += __bfloat162float(ob[js][m][c16]);
      v[j] = x;
    }
  };

  uint4 ba[kP2], bb[kP2];
  int q = warp;
  if constexpr (CS) {
    uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
    if (q < nunits) load_cs(ba, xa, ya, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load_cs(bb, xb, yb, q + W);
      if (q < nunits) comp_cs(ba, xa, ya, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load_cs(ba, xa, ya, q + 2 * W);
      if (q + W < nunits) comp_cs(bb, xb, yb, q + W, outs[1][warp]);
      __syncthreads();
      fold(k + 1, outs[1]);
    }
  } else {
    uint32_t sa[kP2], sb[kP2];
    if (q < nunits) load(ba, sa, q);
    pdl_wait();
    pdl_launch_dependents();
    for (int k = 0; k < nround; k += 2, q += 2 * W) {
      if (q + W < nunits) load(bb, sb, q + W);
      if (q < nunits) comp_raw(ba, sa, q, outs[0][warp]);
      __syncthreads();
      fold(k, outs[0]);
      if (k + 1 >= nround) break;
      if (q + 2 * W < nunits) load(ba, sa, q + 2 * W);
      if (q + W < nunits) comp_raw(bb, sb, q + W, outs[1][warp]);
      __syncthreads();  // also: every thread's fold of round k is done before round k + 2 rewrites outs[0]
      fold(k + 1, outs[1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kOut; ++j) {
    const int o = threadIdx.x + 32 * W * j;
    if (o >= M * 16 * R) break;
    a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j];
  }
}

// natural [N][K/2] packed e2m1 + [N][K/32] scales -> [N/16][K/64][32 lanes][16 B] + [N/16][K/64][8][4 B]
__global__ void k_tile_fp4(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, uint8_t* __restrict__ wt,
                           uint8_t* __restrict__ st, int N, int K) {
  const int KB = K / 32, P = K / 64;
  const size_t n = (size_t)N / 16 * P * 32;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const int lane = i % 32, g = lane / 4, t = lane % 4;
    const size_t p = i / 32 % P, n16 = i / 32 / P;
    uint32_t v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const size_t row = n16 * 16 + g + 8 * (j >> 1), blk = 2 * p + (j & 1);
      v[j] = *reinterpret_cast<const uint32_t*>(w + row * (K / 2) + blk * 16 + 4 * t);
    }
    reinterpret_cast<uint4*>(wt)[i] = make_uint4(v[0], v[1], v[2], v[3]);
    if (t == 0) {
      uint32_t sv = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const size_t row = n16 * 16 + g + 8 * (j >> 1), blk = 2 * p + (j & 1);
        sv |= (uint32_t)s[row * KB + blk] << (8 * j);
      }
      reinterpret_cast<uint32_t*>(st)[(n16 * P + p) * 8 + g] = sv;
    }
  }
}

// scale_code: the values' histogram (n % 4 == 0)
__global__ void k_scale_hist(const uint8_t* __restrict__ s, size_t n, unsigned long long* __restrict__ hist) {
  __shared__ unsigned int h[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) h[i] = 0;
  __syncthreads();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n / 4; i += (size_t)gridDim.x * blockDim.x) {
    const uint32_t v = reinterpret_cast<const uint32_t*>(s)[i];
#pragma unroll
    for (int j = 0; j < 4; ++j) atomicAdd(&h[v >> 8 * j & 0xFFu], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 256; i += blockDim.x)
    if (h[i]) atomicAdd(&hist[i], (unsigned long long)h[i]);
}

// scale_code: thread = (tile, flag word f): the code words of steps 32f .. 32f + 31 of an L3 tile [P][8 g][4 j]
// and their flags; code zeroed before. coded: the groups in {base, base + 1}.
__global__ void k_scale_code(const uint8_t* __restrict__ s, size_t tiles, int P, uint32_t base, uint32_t* __restrict__ code,
                             unsigned long long* __restrict__ coded) {
  const int FW = (P + 31) / 32;
  const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  unsigned n = 0;
  if (i < tiles * FW) {
    const size_t t = i / FW;
    const int f = (int)(i % FW);
    uint32_t* blk = code + t * code_block_words(P);
    uint32_t fl = 0;
    for (int p = 32 * f; p < P && p < 32 * f + 32; ++p) {
      const uint4* gp = reinterpret_cast<const uint4*>(s + (t * P + p) * 32);
      const uint4 x = gp[0], y = gp[1];
      const uint32_t wv[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
      uint32_t cw = 0;
      bool in = true;
#pragma unroll
      for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t v = wv[g] >> 8 * j & 0xFFu;
          in = in && (v == base || v == base + 1);
          cw |= (v - base & 1u) << (8 * j + g);
        }
      if (in) blk[p] = cw, ++n;
      else fl |= 1u << (p - 32 * f);
    }
    blk[P + f] = fl;
  }
  n += __shfl_xor_sync(0xffffffffu, n, 16);
  n += __shfl_xor_sync(0xffffffffu, n, 8);
  n += __shfl_xor_sync(0xffffffffu, n, 4);
  n += __shfl_xor_sync(0xffffffffu, n, 2);
  n += __shfl_xor_sync(0xffffffffu, n, 1);
  if ((threadIdx.x & 31) == 0 && n) atomicAdd(coded, (unsigned long long)n);
}

template <class F>
int resident_ctas(F kernel, int threads, size_t smem) {
  int n = 0, sms = 0, dev = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel, threads, smem));
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  return n * sms;
}

static int moe_rsv_sm() {
  const char* e = std::getenv("DSGB10_MOE_RSV_SM");
  return e ? std::atoi(e) : 0;
}
static int moe_sm_count() {
  static const int n = [] {
    int dev = 0, cnt = 48;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, dev);
    return cnt;
  }();
  return n;
}

template <typename KFn>
void launch_up_custom(KFn kfn, int th, const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  static const int res2 = resident_ctas(kfn, th, 0);
  const int sms = moe_sm_count(), rsv = moe_rsv_sm();
  int eff = res2;
  if (rsv > 0 && eff >= sms && sms > rsv) {
    const int per_sm = std::max(1, eff / sms);
    eff = std::max(1, eff - rsv * per_sm);
  }
  const int max_tasks = kJB * (1 + kTopK * p.M);
  int g = cfg.up_grid > 0 ? cfg.up_grid : eff;
  g = g < max_tasks ? g : max_tasks;
  launch_pdl(kfn, dim3(g), dim3(th), 0, st, cfg.pdl, p);
}
template <int W, int R, bool USE_54, bool SH_FP4 = false>
void launch_down_custom(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  // Double-buffered round outputs ob[2][W][M][16] bf16: <= 4 KB at M=8 (W=8), no dynamic-SMEM attribute
  // needed, unlocking 2-3 CTAs/SM.
  const size_t smem = (size_t)2 * W * p.M * 16 * sizeof(__nv_bfloat16);
  if constexpr (USE_54) launch_pdl(k_moe_down_v2_54<W, R, SH_FP4>, dim3(kDim / 16 / R), dim3(32 * W), smem, st, cfg.pdl, p);
  else launch_pdl(k_moe_down_v2<W, R, SH_FP4>, dim3(kDim / 16 / R), dim3(32 * W), smem, st, cfg.pdl, p);
}

template <int NT, int WK, int KU, bool CC = false, int RB = kLowRows>
void launch_up(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  constexpr int threads = 32 * (4 / NT) * WK;
  // the builds that read the scale code (when the weights carry it): the engine's, variant 0 up to 8 rows
  // and 4 above (up16)
  constexpr bool kCs = !CC && (RB == kLowRows ? NT == 1 && WK == 4 && KU == 4 : NT == 2 && WK == 4 && KU == 2);
  constexpr auto kernel = [] {
    if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC>;
    else return k_moe_up_r16<NT, WK, KU>;
  }();
  constexpr auto kernel_cs = [] {
    if constexpr (!kCs) return kernel;
    else if constexpr (RB == kLowRows) return k_moe_up<NT, WK, KU, CC, true>;
    else return k_moe_up_r16<NT, WK, KU, true>;
  }();
  const bool sh4_up = p.w.sh_w1_4 != nullptr;
  const bool cs = kCs && p.w.c1.code && p.w.c3.code && (!sh4_up || (p.w.sh_c1.code && p.w.sh_c3.code));
  static const int resident = resident_ctas(kernel, threads, 0);
  static const int resident_cs = resident_ctas(kernel_cs, threads, 0);
  const int sms = moe_sm_count();
  int res_eff = cs ? resident_cs : resident;
  const int rsv = moe_rsv_sm();
  if (rsv > 0 && res_eff >= sms && sms > rsv) {
    const int per_sm = std::max(1, res_eff / sms);
    res_eff = std::max(1, res_eff - rsv * per_sm);
  }
  const int max_tasks = kJB * (1 + kTopK * p.M);
  if constexpr (RB == kLowRows && !CC && NT == 1 && WK == 4 && KU == 4) {
    if (cs && moe_up_opt() > 0) {
      const bool sh4 = p.w.sh_w1_4 != nullptr;
      if (!sh4 || (p.w.sh_w3_4 && p.w.sh_s1_4 && p.w.sh_s3_4 && p.w.sh_c1.code && p.w.sh_c3.code)) {
        Params p2 = p;
        if (p.M >= 2 && !p2.ctr) p2.ctr = reinterpret_cast<int*>(p2.hq + kQueueOff);
        if (sh4) launch_up_custom(k_moe_up_v2<1, 4, 4, true>, 512, p2, cfg, st);
        else launch_up_custom(k_moe_up_v2<1, 4, 4, false>, 512, p2, cfg, st);
        return;
      }
    }
  } else if constexpr (RB == kMaxRows && !CC && NT == 2 && WK == 4 && KU == 2) {
    if (cs && moe_up16_opt() > 0) {
      Params p2 = p;
      if (!p2.ctr) p2.ctr = reinterpret_cast<int*>(p2.hq + kQueueOff);
      launch_up_custom(k_moe_up_r16<2, 4, 2, true, true>, 256, p2, cfg, st);
      return;
    }
  }
  int grid = cfg.up_grid > 0 ? cfg.up_grid : res_eff;
  grid = grid < max_tasks ? grid : max_tasks;
  launch_pdl(cs ? kernel_cs : kernel, dim3(grid), dim3(threads), 0, st, cfg.pdl, p);
}

template <int W, int R, int RB = kLowRows>
void launch_down(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  if constexpr (RB == kLowRows) {
    // the builds that read the scale code: the engine's (variant 2 at one row, 4 above)
    constexpr bool kCs = (W == 4 && R == 1) || (W == 16 && R == 4);
    constexpr auto kernel_cs = [] {
      if constexpr (kCs) return k_moe_down<W, R, true>;
      else return k_moe_down<W, R>;
    }();
    const size_t smem = (size_t)(kTopK * p.M + 1) * p.M * 16 * R * sizeof(__nv_bfloat16);
    static bool attr = false;
    if (!attr) {
      const int most = (kLowRows * kTopK + 1) * kLowRows * 16 * R * sizeof(__nv_bfloat16);
      CUDA_CHECK(cudaFuncSetAttribute(k_moe_down<W, R>, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      CUDA_CHECK(cudaFuncSetAttribute(kernel_cs, cudaFuncAttributeMaxDynamicSharedMemorySize, most));
      attr = true;
    }
    const bool sh4_dn = p.w.sh_w2_4 != nullptr;
    const bool cs_dn = kCs && p.w.c2.code && (!sh4_dn || (p.w.sh_s2_4 && p.w.sh_c2.code));
    if constexpr (kCs) {
      if (cs_dn && moe_dn_opt() > 0) {
        if constexpr (W == 4 && R == 1) {
          if (sh4_dn) launch_down_custom<4, 1, false, true>(p, cfg, st);
          else launch_down_custom<4, 1, false, false>(p, cfg, st);
          return;
        } else if constexpr (W == 16 && R == 4) {
          if (p.M <= moe_dn_max_m()) {
            if (sh4_dn) launch_down_custom<8, 4, true, true>(p, cfg, st);
            else launch_down_custom<8, 4, true, false>(p, cfg, st);
            return;
          }
        }
      }
    }
    launch_pdl(cs_dn ? kernel_cs : k_moe_down<W, R>, dim3(kDim / 16 / R), dim3(32 * W), smem, st, cfg.pdl,
               p);
  } else {
    constexpr bool kCs = W == 8 && R == 4;  // the engine's (down16 2)
    constexpr auto kernel_cs = [] {
      if constexpr (kCs) return k_moe_down_r16<W, R, true>;
      else return k_moe_down_r16<W, R>;
    }();
    const bool cs_dn16 = kCs && p.w.c2.code && (!p.w.sh_w2_4 || (p.w.sh_s2_4 && p.w.sh_c2.code));
    launch_pdl(cs_dn16 ? kernel_cs : k_moe_down_r16<W, R>, dim3(kDim / 16 / R), dim3(32 * W), 0, st, cfg.pdl,
               p);
  }
}

}  // namespace

void moe_decode_port_override(int up_opt, int up16_opt, int dn_opt, int fused_min) {
  g_test_moe_up_opt = up_opt;
  g_test_moe_up16_opt = up16_opt;
  g_test_moe_dn_opt = dn_opt;
  g_test_moe_fused_min = fused_min;
}

void tile_fp4(const uint8_t* w, const uint8_t* s, uint8_t* wt, uint8_t* st_, int N, int K, cudaStream_t st) {
  if (N % 16 || K % 64) die("tile_fp4: N=%d K=%d", N, K);
  k_tile_fp4<<<1024, 256, 0, st>>>(w, s, wt, st_, N, K);
  CUDA_CHECK(cudaGetLastError());
}

size_t scale_code_words(int E, int N, int KB) { return (size_t)E * (N / 16) * code_block_words(KB / 2); }

double scale_code(const uint8_t* s, int E, int N, int KB, uint32_t* code, int* base, cudaStream_t st) {
  if (E < 1 || N % 16 || KB % 2) die("scale_code: E=%d N=%d KB=%d", E, N, KB);
  const size_t n = (size_t)E * N * KB, tiles = (size_t)E * (N / 16);
  const int P = KB / 2;
  unsigned long long* d;  // [256] the histogram, [256] the groups coded
  CUDA_CHECK(cudaMalloc(&d, 257 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(d, 0, 257 * sizeof(unsigned long long), st));
  k_scale_hist<<<256, 256, 0, st>>>(s, n, d);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long h[257];
  CUDA_CHECK(cudaMemcpyAsync(h, d, 256 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  int b0 = 0;
  for (int v = 1; v < 256; ++v)
    if (h[v] > h[b0]) b0 = v;
  const int b = b0 > 0 && h[b0 - 1] > (b0 < 255 ? h[b0 + 1] : 0ull) ? b0 - 1 : b0;  // {b, b + 1}: wfix's pair
  CUDA_CHECK(cudaMemsetAsync(code, 0, scale_code_words(E, N, KB) * 4, st));
  const size_t threads = tiles * ((P + 31) / 32);
  k_scale_code<<<(unsigned)((threads + 255) / 256), 256, 0, st>>>(s, tiles, P, (uint32_t)b, code, d + 256);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h + 256, d + 256, sizeof(unsigned long long), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d));
  *base = b;
  return (double)h[256] / (double)(tiles * P);
}

// ---- Fused 1-launch persistent moe_up + moe_down for M = 12..16 (r16) ---------------------------
// Same 256-thread / 1 CTA/SM geometry as k_moe_up_r16<2,4,2> + k_moe_down_r16<8,2>, eliminating
// the duplicate 16-row build_union (router + OEA + 96-expert union) and the up->down wave-tail gap.
// Lock-free per-expert release/acquire sync with coherent Phase-2 hq/hs reads; 100% bitwise exact
// expert-id addition order (u = 0..U.n-1, shared added last). Toggle via DSGB10_FUSED_MOE (default OFF;
// v > 0 enables fusion for M >= (v == 1 ? 12 : v)).
__device__ __forceinline__ int fused_atom_rel_add(int* p, int v) {
  int r;
  asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
__device__ __forceinline__ int fused_ld_acq_s32(const int* p) {
  int r;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ int fused_atom_acq_rel_add(int* p, int v) {
  int r;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
  return r;
}
// Single-row coherent variant (same loads as act_frag2_coh with live2 = false, slive = !odd && live).
__device__ __forceinline__ void act_frag_coh(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                             int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? *reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : srow[2 * p + h];
  }
}
__device__ __forceinline__ void act_frag2_coh(uint2 (&a)[2], uint2 (&a2)[2], uint32_t (&sfa)[2], const uint8_t* arow,
                                              const uint8_t* arow2, const uint8_t* srowm, int p, bool live, bool live2,
                                              bool slive) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? *reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32) : make_uint2(0, 0);
    a2[h] = live2 ? *reinterpret_cast<const uint2*>(arow2 + (2 * p + h) * 32) : make_uint2(0, 0);
    sfa[h] = slive ? srowm[2 * p + h] : 127u;
  }
}

template <bool CS, bool OPT_UP = false, bool DYN_UP = false, bool SH_FP4 = false>
__global__ void __launch_bounds__(256, 1) k_moe_fused_r16(Params a) {
  constexpr int RB = kMaxRows, NT = 2, WK = 4, KU = 2, R = 2;
  constexpr int WN = 4 / NT, W = WN * WK, KH = KU / 2;
  constexpr int kSlotSh = RB * kTopK;
  constexpr int kOut = (RB * 16 * R + 32 * W - 1) / (32 * W);  // 2

  __shared__ union {
    float red[WK][RB][64];
    __nv_bfloat16 outs[2][W][RB][16];
  } sm;
  __shared__ Union<RB> U;
  __shared__ uint32_t sfl[CS ? (RB * kTopK + 1) * R : 1];
  __shared__ int s_dt;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, live2 = g + 8 < M, odd = lane & 1, lo = t < 2, slive = odd ? live2 : live;

  int* const sync = reinterpret_cast<int*>(a.hq + kCtrOff);
  int* const up_done = sync;
  int* const dn_done = sync + 97;
  int* const dn_next = sync + 98;
  int* const up_next = sync + 99;
  const uint64_t pol_ef = moe_pol_ef();

  // Phase 1: moe_up_r16 (shared expert first, then routed u = 0..U.n-1)
  {
    const int wi_n = warp % WN, wi_k = warp / WN;
    const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
    const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
    const uint8_t* arow8 = a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
    const uint8_t* arow4_2 = a.xq + (size_t)(live2 ? g + 8 : 0) * kDim + 8 * t;
    const uint8_t* arow8_2 = a.xq + (size_t)(live2 ? g + 8 : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
    const uint8_t* srowm = a.xs + (size_t)(odd ? (live2 ? g + 8 : 0) : (live ? g : 0)) * kKB1;

    uint4 c8a[KH][NT][2], c8b[KH][NT][2];
    uint32_t s8a[KH][NT], s8b[KH][NT];
    const uint8_t* w8[NT][2];
    const uint8_t* sr8[NT];
    auto setup8 = [&](int jb) {
#pragma unroll
      for (int i = 0; i < NT; ++i) {
        const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
        const uint8_t* Wp = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
        w8[i][0] = Wp + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
        w8[i][1] = w8[i][0] + 8 * kDim;
        sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb * kKB1;
      }
    };
    auto load8 = [&](uint4 (&b)[KH][NT][2], uint32_t (&s)[KH][NT], int p) {
#pragma unroll
      for (int u = 0; u < KH; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            b[u][i][0] = moe_ldg128_ef(w8[i][0] + (p + u) * 512, pol_ef);
            b[u][i][1] = moe_ldg128_ef(w8[i][1] + (p + u) * 512, pol_ef);
            s[u][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + u)));
          }
    };
    float c[NT][2][4];
    auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
      for (int u = 0; u < KH; ++u)
        if (p + u < p1) {
          uint2 av[2], av2[2];
          uint32_t sfa[2];
          act_frag2(av, av2, sfa, arow8, arow8_2, srowm, p + u, live, live2, slive);
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            mma8h(c[i][0], av, av2, sfa, b[u][i][0], s[u][i], lo);
            mma8h(c[i][1], av, av2, sfa, b[u][i][1], s[u][i], lo);
          }
        }
    };

    int task = blockIdx.x;
    bool pre = false;
    if constexpr (!DYN_UP && !SH_FP4) {
      pre = task < kJB;
      if (pre) {
        setup8(task);
        load8(c8a, s8a, p0);
      }
    }
    pdl_wait();
    build_union(U, a, M);
    if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
      a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
    pdl_launch_dependents();

    const int ntask = kJB * (1 + U.n);
    __shared__ int s_up_next[2];
    if constexpr (DYN_UP) {
      if (threadIdx.x == 0) s_up_next[1] = (int)atomicAdd(up_next, 1);
      __syncthreads();
      task = s_up_next[1];
    }
#pragma unroll 1
    for (int it = 0; task < ntask; ++it) {
      if constexpr (DYN_UP) if (threadIdx.x == 0) s_up_next[it & 1] = (int)atomicAdd(up_next, 1);
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      const bool sh = task < kJB;
      const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
      if (sh && !SH_FP4) {
        if (!pre) {
          setup8(jb);
          load8(c8a, s8a, p0);
        }
        for (int p = p0; p < p1; p += 2 * KH) {
          if (p + KH < p1) load8(c8b, s8b, p + KH);
          comp8(c8a, s8a, p);
          if (p + KH >= p1) break;
          if (p + 2 * KH < p1) load8(c8a, s8a, p + 2 * KH);
          comp8(c8b, s8b, p + KH);
        }
      } else {
        const bool sh4 = SH_FP4 && sh;
        const int e = sh ? 0 : U.id[u];
        const uint8_t* w4[NT];
        const uint8_t* sr4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          if (sh4) {
            w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
            sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
          } else {
            w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
            sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
          }
        }
        uint4 ba[KU][NT], bb[KU][NT];
        uint32_t sa[KU][NT], sb[KU][NT];
        if constexpr (CS && OPT_UP) {
          constexpr int kSteps = kP1 / WK;
          uint32_t my_cw[NT], my_raw[NT], fl[NT], b4[NT];
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
            const ScaleCode& k = sh4 ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
            const uint32_t* cwp = k.code + (((sh4 ? 0 : (size_t)e * kT13)) + tile) * kB13;
            b4[i] = k.base4;
            uint32_t rv = 0u;
            if (lane < kSteps) rv = __ldg(cwp + p0 + lane);
            else if (lane < kSteps + 4) rv = __ldg(cwp + kP1 + (lane - kSteps));
            my_cw[i] = rv;
            my_raw[i] = 0u;
          }
          auto load_w = [&](uint4 (&b)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
          };
          load_w(ba, p0);
          if (p0 + KU < p1) load_w(bb, p0 + KU);
          const int f0 = p0 >> 5;
          uint32_t any_fl = 0u;
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint32_t fw0 = __shfl_sync(~0u, my_cw[i], kSteps + f0);
            const uint32_t fw1 = __shfl_sync(~0u, my_cw[i], kSteps + f0 + 1);
            fl[i] = __funnelshift_r(fw0, fw1, p0 & 31) & ((1u << kSteps) - 1u);
            any_fl |= fl[i];
          }
          if (__builtin_expect(any_fl != 0u, 0)) {
            const int rgrp = lane >> 3, rword = lane & 7;
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              uint32_t fm = fl[i];
              if (fm) {
                if (rgrp > 0) fm &= fm - 1u;
                if (rgrp > 1) fm &= fm - 1u;
                if (rgrp > 2) fm &= fm - 1u;
                if (fm) {
                  const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
                  const uint8_t* sr_base =
                      sh4 ? (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4)
                          : (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13;
                  sr_base += (size_t)tile * (kP1 * 32);
                  my_raw[i] = moe_ldg32_ef(sr_base + (size_t)(p0 + __ffs(fm) - 1) * 32 + rword * 4, pol_ef);
                }
              }
            }
          }
          auto comp_w = [&](const uint4 (&b)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1) {
                uint2 av[2], av2[2]; uint32_t sfa[2];
                act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
                const int sidx = p + q - p0;
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[q][i];
                  uint32_t sc;
                  if (__builtin_expect((fl[i] >> sidx) & 1u, 0)) {
                    const int r = __popc(fl[i] & ((1u << sidx) - 1u));
                    sc = r < 4 ? __shfl_sync(~0u, my_raw[i], r * 8 + g) : moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
                  } else {
                    const uint32_t cw_word = __shfl_sync(~0u, my_cw[i], sidx);
                    sc = ((cw_word >> g) & 0x01010101u) + b4[i];
                  }
                  mma4h_b<0>(c[i][0], av[0], av2[0], w.x, sfa[0], sc);
                  mma4h_b<1>(c[i][0], av[1], av2[1], w.y, sfa[1], sc);
                  mma4h_b<2>(c[i][1], av[0], av2[0], w.z, sfa[0], sc);
                  mma4h_b<3>(c[i][1], av[1], av2[1], w.w, sfa[1], sc);
                }
              }
          };
          for (int p = p0; p < p1; p += 2 * KU) {
            comp_w(ba, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
            comp_w(bb, p + KU);
            if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
          }
        } else if constexpr (CS) {
          const uint32_t* cw[NT];
          uint32_t fl[NT], b4[NT];
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
            const ScaleCode& k = sh4 ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
            cw[i] = k.code + (((sh4 ? 0 : (size_t)e * kT13)) + tile) * kB13;
            b4[i] = k.base4;
            fl[i] = code_flags_up(cw[i], p0);
          }
          auto load4c = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p, const uint32_t (&f)[NT]) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i)
                  s[q][i] = moe_ldg32_sel_ef(f[i] >> (p - p0), 1u << q, sr4[i] + (p + q) * 32, cw[i] + p + q, pol_ef);
          };
          auto comp4c = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1) {
                uint2 av[2], av2[2];
                uint32_t sfa[2];
                act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[q][i];
                  const uint32_t sc = fl[i] >> (p + q - p0) & 1u ? s[q][i] : ((s[q][i] >> g) & 0x01010101u) + b4[i];
                  mma4h_b<0>(c[i][0], av[0], av2[0], w.x, sfa[0], sc);
                  mma4h_b<1>(c[i][0], av[1], av2[1], w.y, sfa[1], sc);
                  mma4h_b<2>(c[i][1], av[0], av2[0], w.z, sfa[0], sc);
                  mma4h_b<3>(c[i][1], av[1], av2[1], w.w, sfa[1], sc);
                }
              }
          };
          const uint32_t none[NT] = {};
          load4c(ba, sa, p0, none);
          if (p0 + KU < p1) load4c(bb, sb, p0 + KU, none);
#pragma unroll
          for (int i = 0; i < NT; ++i)
            if (fl[i] & ((1u << 2 * KU) - 1u))
#pragma unroll
              for (int q = 0; q < 2 * KU; ++q)
                if (p0 + q < p1 && (fl[i] >> q & 1u)) {
                  const uint32_t v = moe_ldg32_ef(sr4[i] + (p0 + q) * 32, pol_ef);
                  if (q < KU) sa[q][i] = v;
                  else sb[q - KU][i] = v;
                }
          for (int p = p0; p < p1; p += 2 * KU) {
            comp4c(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4c(ba, sa, p + 2 * KU, fl);
            comp4c(bb, sb, p + KU);
            if (p + 3 * KU < p1) load4c(bb, sb, p + 3 * KU, fl);
          }
        } else {
          auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
                  s[q][i] = moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
                }
          };
          auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1) {
                uint2 av[2], av2[2];
                uint32_t sfa[2];
                act_frag2(av, av2, sfa, arow4, arow4_2, srowm, p + q, live, live2, slive);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[q][i];
                  const uint32_t sc = s[q][i];
                  mma4h_b<0>(c[i][0], av[0], av2[0], w.x, sfa[0], sc);
                  mma4h_b<1>(c[i][0], av[1], av2[1], w.y, sfa[1], sc);
                  mma4h_b<2>(c[i][1], av[0], av2[0], w.z, sfa[0], sc);
                  mma4h_b<3>(c[i][1], av[1], av2[1], w.w, sfa[1], sc);
                }
              }
          };
          load4(ba, sa, p0);
          for (int p = p0; p < p1; p += 2 * KU) {
            if (p + KU < p1) load4(bb, sb, p + KU);
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
            comp4(bb, sb, p + KU);
          }
        }
      }
      pre = false;
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
          if (live) sm.red[wi_k][g][r] = c[i][h][0], sm.red[wi_k][g][r + 1] = c[i][h][1];
          if (live2) sm.red[wi_k][g + 8][r] = c[i][h][2], sm.red[wi_k][g + 8][r + 1] = c[i][h][3];
        }
      __syncthreads();
      for (int m = warp; m < M; m += W) {
        if (!sh && !(U.rows[u] >> m & 1)) continue;
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += sm.red[k][m][lane], us += sm.red[k][m][32 + lane];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        if (!sh) h = U.rw[u][m] * h;
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        const int slot = sh ? kSlotSh : u;
        a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
      }
      __syncthreads();
      if (threadIdx.x == 0) fused_atom_rel_add(&up_done[sh ? U.n : u], 1);
      if constexpr (DYN_UP) task = s_up_next[it & 1];
      else task += (int)gridDim.x;
    }
  }

  // Phase 2: dynamic work-stealing moe_down_r16
  {
    constexpr int kDnTiles = kT2 / R;
    const int nr = U.n * R, nsh = SH_FP4 ? R : 2 * R, nunits = nr + nsh, nround = (nunits + W - 1) / W;
    if (threadIdx.x == 0) s_dt = atomicAdd(dn_next, 1);
    __syncthreads();
    int dt = s_dt;
#pragma unroll 1
    while (dt < kDnTiles) {
      const int tile0 = dt * R;
      if constexpr (CS) {
        const int nfl = nr + (SH_FP4 ? R : 0);
        for (int q = threadIdx.x; q < nfl; q += 32 * W) {
          if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
          else sfl[nr + (q - nr)] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
        }
        __syncthreads();
      }
      auto load_raw = [&](uint4 (&b)[kP2], uint32_t (&s)[kP2], int qo) {
        if (qo < nsh) {
          if (SH_FP4) {
            const int tile = tile0 + qo;
            const uint8_t* wp = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
            const uint8_t* sr = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
            for (int p = 0; p < kP2; ++p)
              b[p] = moe_ldg128_ef(wp + p * 512, pol_ef), s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
          } else {
            const int tile = tile0 + qo / 2, nt = 2 * tile + (qo & 1);
            const uint8_t* wp = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
            const uint8_t* sr = a.w.sh_s2 + (size_t)(tile / 2) * kKB2;
#pragma unroll
            for (int p = 0; p < kP2; ++p)
              b[p] = moe_ldg128_ef(wp + p * 512, pol_ef), s[p] = __ldg(reinterpret_cast<const uint16_t*>(sr + 2 * p));
          }
        } else {
          const int q = qo - nsh, u = q / R, tile = tile0 + q % R;
          const size_t e = U.id[u];
          const uint8_t* wp = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
          const uint8_t* sr = a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32) + g * 4;
#pragma unroll
          for (int p = 0; p < kP2; ++p) b[p] = moe_ldg128_ef(wp + p * 512, pol_ef), s[p] = moe_ldg32_ef(sr + p * 32, pol_ef);
        }
      };
      auto comp_raw = [&](const uint4 (&b)[kP2], const uint32_t (&s)[kP2], int qo, __nv_bfloat16 (&o)[RB][16]) {
        const bool sh = qo < nsh, sh_fp8 = sh && !SH_FP4;
        const int sync_slot = sh ? U.n : ((qo - nsh) / R);
        if (lane == 0) {
          while (fused_ld_acq_s32(&up_done[sync_slot]) < kJB) {}
        }
        __syncwarp();
        float cc[2][4] = {};
        const int slot = sh ? kSlotSh : ((qo - nsh) / R);
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
        if (!sh_fp8) {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2_coh(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma4h_b<0>(cc[0], av[0], av2[0], b[p].x, sfa[0], s[p]);
            mma4h_b<1>(cc[0], av[1], av2[1], b[p].y, sfa[1], s[p]);
            mma4h_b<2>(cc[1], av[0], av2[0], b[p].z, sfa[0], s[p]);
            mma4h_b<3>(cc[1], av[1], av2[1], b[p].w, sfa[1], s[p]);
          }
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2_coh(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(cc[0], av, av2, sfa, b[p], s[p], lo);
          }
        }
        const int col = sh_fp8 ? 8 * (qo & 1) + 2 * t : 2 * t;
        if (live) {
          o[g][col] = __float2bfloat16_rn(cc[0][0]);
          o[g][col + 1] = __float2bfloat16_rn(cc[0][1]);
          if (!sh_fp8) o[g][col + 8] = __float2bfloat16_rn(cc[1][0]), o[g][col + 9] = __float2bfloat16_rn(cc[1][1]);
        }
        if (live2) {
          o[g + 8][col] = __float2bfloat16_rn(cc[0][2]);
          o[g + 8][col + 1] = __float2bfloat16_rn(cc[0][3]);
          if (!sh_fp8)
            o[g + 8][col + 8] = __float2bfloat16_rn(cc[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(cc[1][3]);
        }
      };
      auto load_cs = [&](uint4 (&b)[kP2], uint32_t& x, uint32_t& y, int qo) {
        if (qo < nsh) {
          if (SH_FP4) {
            const int tile = tile0 + qo;
            const uint8_t* wp = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
            for (int p = 0; p < kP2; ++p) b[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
            code_load_down(a.w.sh_c2.code + (size_t)tile * kB2, a.w.sh_s2_4 + (size_t)tile * (kP2 * 32),
                           sfl[nr + qo], lane, x, y, pol_ef);
          } else {
            const int tile = tile0 + qo / 2, nt = 2 * tile + (qo & 1);
            const uint8_t* wp = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
#pragma unroll
            for (int p = 0; p < kP2; ++p) b[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
            x = __ldg(reinterpret_cast<const uint16_t*>(a.w.sh_s2 + (size_t)(tile / 2) * kKB2) + min(lane, kP2 - 1));
          }
        } else {
          const int q = qo - nsh, u = q / R, tile = tile0 + q % R;
          const size_t e = U.id[u];
          const uint8_t* wp = a.w.w2 + e * kW2 + (size_t)tile * (kP2 * 512) + lane * 16;
#pragma unroll
          for (int p = 0; p < kP2; ++p) b[p] = moe_ldg128_ef(wp + p * 512, pol_ef);
          code_load_down(a.w.c2.code + (e * kT2 + tile) * kB2, a.w.s2 + e * kS2 + (size_t)tile * (kP2 * 32), sfl[q],
                         lane, x, y, pol_ef);
        }
      };
      auto comp_cs = [&](const uint4 (&b)[kP2], uint32_t x, uint32_t y, int qo, __nv_bfloat16 (&o)[RB][16]) {
        const bool sh = qo < nsh, sh_fp8 = sh && !SH_FP4;
        const int sync_slot = sh ? U.n : ((qo - nsh) / R);
        if (lane == 0) {
          while (fused_ld_acq_s32(&up_done[sync_slot]) < kJB) {}
        }
        __syncwarp();
        float cc[2][4] = {};
        const int slot = sh ? kSlotSh : ((qo - nsh) / R);
        const uint8_t* base = a.hq + (size_t)slot * RB * kInter + (sh_fp8 ? 16 * (t & 1) + 8 * (t >> 1) : 8 * t);
        const uint8_t* arow = base + (size_t)(live ? g : 0) * kInter;
        const uint8_t* arow2 = base + (size_t)(live2 ? g + 8 : 0) * kInter;
        const uint8_t* srowm = a.hs + ((size_t)slot * RB + (odd ? (live2 ? g + 8 : 0) : (live ? g : 0))) * kJB;
        if (!sh_fp8) {
          if (SH_FP4) {
            const int u = sh ? 0 : (qo - nsh) / R;
            const int tile = sh ? (tile0 + qo) : (tile0 + (qo - nsh) % R);
            const uint32_t fl = sh ? sfl[nr + qo] : sfl[qo - nsh];
            code_steps_down(fl, x, y, g, sh ? a.w.sh_c2.base4 : a.w.c2.base4,
                            sh ? (a.w.sh_s2_4 + (size_t)tile * (kP2 * 32))
                               : (a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)tile * (kP2 * 32)),
                            [&](int p, uint32_t sc) {
                              uint2 av[2], av2[2];
                              uint32_t sfa[2];
                              act_frag2_coh(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
                              mma4h_b<0>(cc[0], av[0], av2[0], b[p].x, sfa[0], sc);
                              mma4h_b<1>(cc[0], av[1], av2[1], b[p].y, sfa[1], sc);
                              mma4h_b<2>(cc[1], av[0], av2[0], b[p].z, sfa[0], sc);
                              mma4h_b<3>(cc[1], av[1], av2[1], b[p].w, sfa[1], sc);
                            });
          } else {
          const int q = qo - nsh, u = q / R;
          code_steps_down(sfl[q], x, y, g, a.w.c2.base4,
                          a.w.s2 + (size_t)U.id[u] * kS2 + (size_t)(tile0 + q % R) * (kP2 * 32),
                          [&](int p, uint32_t sc) {
                            uint2 av[2], av2[2];
                            uint32_t sfa[2];
                            act_frag2_coh(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
                            mma4h_b<0>(cc[0], av[0], av2[0], b[p].x, sfa[0], sc);
                            mma4h_b<1>(cc[0], av[1], av2[1], b[p].y, sfa[1], sc);
                            mma4h_b<2>(cc[1], av[0], av2[0], b[p].z, sfa[0], sc);
                            mma4h_b<3>(cc[1], av[1], av2[1], b[p].w, sfa[1], sc);
                          });
          }
        } else {
#pragma unroll
          for (int p = 0; p < kP2; ++p) {
            uint2 av[2], av2[2];
            uint32_t sfa[2];
            act_frag2_coh(av, av2, sfa, arow, arow2, srowm, p, live, live2, slive);
            mma8h(cc[0], av, av2, sfa, b[p], __shfl_sync(~0u, x, p), lo);
          }
        }
        const int col = sh_fp8 ? 8 * (qo & 1) + 2 * t : 2 * t;
        if (live) {
          o[g][col] = __float2bfloat16_rn(cc[0][0]);
          o[g][col + 1] = __float2bfloat16_rn(cc[0][1]);
          if (!sh_fp8) o[g][col + 8] = __float2bfloat16_rn(cc[1][0]), o[g][col + 9] = __float2bfloat16_rn(cc[1][1]);
        }
        if (live2) {
          o[g + 8][col] = __float2bfloat16_rn(cc[0][2]);
          o[g + 8][col + 1] = __float2bfloat16_rn(cc[0][3]);
          if (!sh_fp8)
            o[g + 8][col + 8] = __float2bfloat16_rn(cc[1][2]), o[g + 8][col + 9] = __float2bfloat16_rn(cc[1][3]);
        }
      };

      float v[kOut], v_sh[kOut];
#pragma unroll
      for (int j = 0; j < kOut; ++j) v[j] = 0.f, v_sh[j] = 0.f;
      auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][RB][16]) {
#pragma unroll
        for (int j = 0; j < kOut; ++j) {
          const int o = threadIdx.x + 32 * W * j;
          if (o >= M * 16 * R) break;
          const int m = o / (16 * R), col = o % (16 * R), tile = col / 16, c16 = col % 16;
          const int sh_idx = SH_FP4 ? tile : (2 * tile + (c16 >> 3));
          if (k == 0) v_sh[j] = __bfloat162float(ob[sh_idx][m][c16]);
          float x = v[j];
          for (int jj = (k == 0 ? nsh : 0) + tile; jj < W; jj += R) {
            const int qo = k * W + jj;
            if (qo >= nunits) break;
            const int u = (qo - nsh) / R;
            if (U.rows[u] >> m & 1) x += __bfloat162float(ob[jj][m][c16]);
          }
          v[j] = x;
        }
      };

      uint4 ba[kP2], bb[kP2];
      int qo = warp;
      if constexpr (CS) {
        uint32_t xa = 0, ya = 0, xb = 0, yb = 0;
        if (qo < nunits) load_cs(ba, xa, ya, qo);
        for (int k = 0; k < nround; k += 2, qo += 2 * W) {
          if (qo + W < nunits) load_cs(bb, xb, yb, qo + W);
          if (qo < nunits) comp_cs(ba, xa, ya, qo, sm.outs[0][warp]);
          __syncthreads();
          fold(k, sm.outs[0]);
          if (k + 1 >= nround) break;
          if (qo + 2 * W < nunits) load_cs(ba, xa, ya, qo + 2 * W);
          if (qo + W < nunits) comp_cs(bb, xb, yb, qo + W, sm.outs[1][warp]);
          __syncthreads();
          fold(k + 1, sm.outs[1]);
        }
      } else {
        uint32_t sa[kP2], sb[kP2];
        if (qo < nunits) load_raw(ba, sa, qo);
        for (int k = 0; k < nround; k += 2, qo += 2 * W) {
          if (qo + W < nunits) load_raw(bb, sb, qo + W);
          if (qo < nunits) comp_raw(ba, sa, qo, sm.outs[0][warp]);
          __syncthreads();
          fold(k, sm.outs[0]);
          if (k + 1 >= nround) break;
          if (qo + 2 * W < nunits) load_raw(ba, sa, qo + 2 * W);
          if (qo + W < nunits) comp_raw(bb, sb, qo + W, sm.outs[1][warp]);
          __syncthreads();
          fold(k + 1, sm.outs[1]);
        }
      }
#pragma unroll
      for (int j = 0; j < kOut; ++j) {
        const int o = threadIdx.x + 32 * W * j;
        if (o >= M * 16 * R) break;
        a.y[(size_t)(o / (16 * R)) * kDim + 16 * tile0 + o % (16 * R)] = v[j] + v_sh[j];
      }
      if (threadIdx.x == 0) s_dt = atomicAdd(dn_next, 1);
      __syncthreads();
      dt = s_dt;
    }
    if (threadIdx.x == 0) {
      if (fused_atom_acq_rel_add(dn_done, 1) == (int)gridDim.x - 1) {
        for (int u = 0; u <= U.n; ++u) up_done[u] = 0;
        *dn_next = 0;
        *dn_done = 0;
        if constexpr (DYN_UP) *up_next = 0;
      }
    }
  }
}

// Fused persistent moe_up + moe_down for M = 1..8 (R = 4 tiles of 16 cols per CTA, 256 threads / 2 CTAs per SM).
// One build_union() in shared memory; Phase 1 claims up tasks dynamically, Phase 2 walks the 80 output tiles
// statically. Exact same arithmetic as k_moe_up_v2 + k_moe_down_v2_54 (routed experts in ascending id order, the
// shared expert last), supporting FP8 and MXFP4 shared experts and raw / coded routed scales.
template <bool CS, bool SH_FP4 = false>
__global__ void __launch_bounds__(256, 2) k_moe_fused_r8(Params a) {
  constexpr int RB = kLowRows, NT = 2, WK = 4, KU = 2, R = 4;
  constexpr int WN = 4 / NT, W = WN * WK, KH = KU / 2 > 0 ? KU / 2 : 1;
  constexpr int kSlotSh = RB * kTopK;
  constexpr int kOut = (RB * 16 * R + 32 * W - 1) / (32 * W);  // 2

  __shared__ union {
    float red[WK][RB][64];
    __nv_bfloat16 outs[2][W][RB][16];
  } sm;
  __shared__ Union<RB> U;
  __shared__ uint32_t sfl[CS ? (RB * kTopK + 1) * R : 1];

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int M = a.M;
  const bool live = g < M, odd = lane & 1, lo = t < 2;

  int* const sync = reinterpret_cast<int*>(a.hq + kCtrOff);
  int* const up_done = sync;
  int* const dn_done = sync + 97;
  int* const up_next = sync + 99;
  const uint64_t pol_ef = moe_pol_ef();

  // Phase 1: moe_up (shared expert first, then routed u = 0..U.n-1), dynamic task claiming
  {
    const int wi_n = warp % WN, wi_k = warp / WN;
    const int p0 = kP1 * wi_k / WK, p1 = kP1 * (wi_k + 1) / WK;
    const uint8_t* arow4 = a.xq + (size_t)(live ? g : 0) * kDim + 8 * t;
    const uint8_t* arow8 = a.xq + (size_t)(live ? g : 0) * kDim + 16 * (t & 1) + 8 * (t >> 1);
    const uint8_t* srowa = a.xs + (size_t)(live ? g : 0) * kKB1;

    pdl_wait();
    build_union(U, a, M);
    if (a.logits && a.idx_out && blockIdx.x == 0 && threadIdx.x < M * kTopK)
      a.idx_out[threadIdx.x] = U.sel_id[threadIdx.x], a.wts_out[threadIdx.x] = U.sel_w[threadIdx.x];
    pdl_launch_dependents();

    const int ntask = kJB * (1 + U.n);
    __shared__ int s_up_next[2];
    if (threadIdx.x == 0) s_up_next[1] = (int)atomicAdd(up_next, 1);
    __syncthreads();
    int task = s_up_next[1];
#pragma unroll 1
    for (int it = 0; task < ntask; ++it) {
      if (threadIdx.x == 0) s_up_next[it & 1] = (int)atomicAdd(up_next, 1);
      float c[NT][2][4];
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;
      const bool sh = task < kJB;
      const int u = sh ? 0 : task / kJB - 1, jb = task % kJB;
      if (sh && !SH_FP4) {
        // Shared-FP8 scratch stays strictly in this branch: its ~36 registers are free for the
        // routed FP4 branch (KU=2 double-buffer) -> 0 spill.
        uint4 c8a[KH][NT][2], c8b[KH][NT][2];
        uint32_t s8a[KH][NT], s8b[KH][NT];
        const uint8_t* w8[NT][2];
        const uint8_t* sr8[NT];
        auto setup8 = [&](int jb8) {
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb8 + (ti & 1);
            const uint8_t* Wp = ti < 2 ? a.w.sh_w1 : a.w.sh_w3;
            w8[i][0] = Wp + (size_t)(2 * tile) * 8 * kDim + g * 64 + 16 * t;
            w8[i][1] = w8[i][0] + 8 * kDim;
            sr8[i] = (ti < 2 ? a.w.sh_s1 : a.w.sh_s3) + (size_t)jb8 * kKB1;
          }
        };
        auto load8 = [&](uint4 (&b)[KH][NT][2], uint32_t (&s)[KH][NT], int p) {
#pragma unroll
          for (int uu = 0; uu < KH; ++uu)
            if (p + uu < p1)
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                b[uu][i][0] = moe_ldg128_ef(w8[i][0] + (p + uu) * 512, pol_ef);
                b[uu][i][1] = moe_ldg128_ef(w8[i][1] + (p + uu) * 512, pol_ef);
                s[uu][i] = __ldg(reinterpret_cast<const uint16_t*>(sr8[i] + 2 * (p + uu)));
              }
        };
        auto comp8 = [&](const uint4 (&b)[KH][NT][2], const uint32_t (&s)[KH][NT], int p) {
#pragma unroll
          for (int uu = 0; uu < KH; ++uu)
            if (p + uu < p1) {
              uint2 av[2];
              uint32_t sfa[2];
              act_frag(av, sfa, arow8, srowa, p + uu, live, odd);
#pragma unroll
              for (int i = 0; i < NT; ++i) {
                mma8(c[i][0], av, sfa, b[uu][i][0], s[uu][i], lo);
                mma8(c[i][1], av, sfa, b[uu][i][1], s[uu][i], lo);
              }
            }
        };
        setup8(jb);
        load8(c8a, s8a, p0);
        for (int p = p0; p < p1; p += 2 * KH) {
          if (p + KH < p1) load8(c8b, s8b, p + KH);
          comp8(c8a, s8a, p);
          if (p + KH >= p1) break;
          if (p + 2 * KH < p1) load8(c8a, s8a, p + 2 * KH);
          comp8(c8b, s8b, p + KH);
        }
      } else {
        const bool sh4 = SH_FP4 && sh;
        const int e = sh ? 0 : U.id[u];
        const uint8_t* w4[NT];
        const uint8_t* sr4[NT];
#pragma unroll
        for (int i = 0; i < NT; ++i) {
          const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
          if (sh4) {
            w4[i] = (ti < 2 ? a.w.sh_w1_4 : a.w.sh_w3_4) + (size_t)tile * (kP1 * 512) + lane * 16;
            sr4[i] = (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4) + (size_t)tile * (kP1 * 32) + g * 4;
          } else {
            w4[i] = (ti < 2 ? a.w.w1 : a.w.w3) + (size_t)e * kW13 + (size_t)tile * (kP1 * 512) + lane * 16;
            sr4[i] = (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13 + (size_t)tile * (kP1 * 32) + g * 4;
          }
        }
        uint4 ba[KU][NT], bb[KU][NT];
        if constexpr (CS) {
          constexpr int kSteps = kP1 / WK;
          uint32_t my_cw[NT], my_raw[NT], fl[NT], b4[NT];
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
            const ScaleCode& k = sh4 ? (ti < 2 ? a.w.sh_c1 : a.w.sh_c3) : (ti < 2 ? a.w.c1 : a.w.c3);
            const uint32_t* cwp = k.code + (((sh4 ? 0 : (size_t)e * kT13)) + tile) * kB13;
            b4[i] = k.base4;
            uint32_t rv = 0u;
            if (lane < kSteps) rv = __ldg(cwp + p0 + lane);
            else if (lane < kSteps + 4) rv = __ldg(cwp + kP1 + (lane - kSteps));
            my_cw[i] = rv;
            my_raw[i] = 0u;
          }
          auto load_w = [&](uint4 (&b)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
          };
          load_w(ba, p0);
          if (p0 + KU < p1) load_w(bb, p0 + KU);
          const int f0 = p0 >> 5;
          uint32_t any_fl = 0u;
#pragma unroll
          for (int i = 0; i < NT; ++i) {
            const uint32_t fw0 = __shfl_sync(~0u, my_cw[i], kSteps + f0);
            const uint32_t fw1 = __shfl_sync(~0u, my_cw[i], kSteps + f0 + 1);
            fl[i] = __funnelshift_r(fw0, fw1, p0 & 31) & ((1u << kSteps) - 1u);
            any_fl |= fl[i];
          }
          if (__builtin_expect(any_fl != 0u, 0)) {
            const int rgrp = lane >> 3, rword = lane & 7;
#pragma unroll
            for (int i = 0; i < NT; ++i) {
              uint32_t fm = fl[i];
              if (fm) {
                if (rgrp > 0) fm &= fm - 1u;
                if (rgrp > 1) fm &= fm - 1u;
                if (rgrp > 2) fm &= fm - 1u;
                if (fm) {
                  const int ti = wi_n * NT + i, tile = 2 * jb + (ti & 1);
                  const uint8_t* sr_base =
                      sh4 ? (ti < 2 ? a.w.sh_s1_4 : a.w.sh_s3_4)
                          : (ti < 2 ? a.w.s1 : a.w.s3) + (size_t)e * kS13;
                  sr_base += (size_t)tile * (kP1 * 32);
                  my_raw[i] = moe_ldg32_ef(sr_base + (size_t)(p0 + __ffs(fm) - 1) * 32 + rword * 4, pol_ef);
                }
              }
            }
          }
          auto comp_w = [&](const uint4 (&b)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1) {
                uint2 av[2];
                uint32_t sfa[2];
                act_frag(av, sfa, arow4, srowa, p + q, live, odd);
                const int sidx = p + q - p0;
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[q][i];
                  uint32_t sc;
                  if (__builtin_expect((fl[i] >> sidx) & 1u, 0)) {
                    const int r = __popc(fl[i] & ((1u << sidx) - 1u));
                    sc = r < 4 ? __shfl_sync(~0u, my_raw[i], r * 8 + g)
                               : moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
                  } else {
                    const uint32_t cw_word = __shfl_sync(~0u, my_cw[i], sidx);
                    sc = ((cw_word >> g) & 0x01010101u) + b4[i];
                  }
                  mma4_b<0>(c[i][0], av[0], w.x, sfa[0], sc);
                  mma4_b<1>(c[i][0], av[1], w.y, sfa[1], sc);
                  mma4_b<2>(c[i][1], av[0], w.z, sfa[0], sc);
                  mma4_b<3>(c[i][1], av[1], w.w, sfa[1], sc);
                }
              }
          };
          for (int p = p0; p < p1; p += 2 * KU) {
            comp_w(ba, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
            comp_w(bb, p + KU);
            if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
          }
        } else {
          uint32_t sa[KU][NT], sb[KU][NT];
          auto load4 = [&](uint4 (&b)[KU][NT], uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1)
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  b[q][i] = moe_ldg128_ef(w4[i] + (p + q) * 512, pol_ef);
                  s[q][i] = moe_ldg32_ef(sr4[i] + (p + q) * 32, pol_ef);
                }
          };
          auto comp4 = [&](const uint4 (&b)[KU][NT], const uint32_t (&s)[KU][NT], int p) {
#pragma unroll
            for (int q = 0; q < KU; ++q)
              if (p + q < p1) {
                uint2 av[2];
                uint32_t sfa[2];
                act_frag(av, sfa, arow4, srowa, p + q, live, odd);
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                  const uint4 w = b[q][i];
                  const uint32_t sc = s[q][i];
                  mma4_b<0>(c[i][0], av[0], w.x, sfa[0], sc);
                  mma4_b<1>(c[i][0], av[1], w.y, sfa[1], sc);
                  mma4_b<2>(c[i][1], av[0], w.z, sfa[0], sc);
                  mma4_b<3>(c[i][1], av[1], w.w, sfa[1], sc);
                }
              }
          };
          load4(ba, sa, p0);
          for (int p = p0; p < p1; p += 2 * KU) {
            if (p + KU < p1) load4(bb, sb, p + KU);
            comp4(ba, sa, p);
            if (p + KU >= p1) break;
            if (p + 2 * KU < p1) load4(ba, sa, p + 2 * KU);
            comp4(bb, sb, p + KU);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = 16 * (wi_n * NT + i) + 8 * h + 2 * t;
          if (live) sm.red[wi_k][g][r] = c[i][h][0], sm.red[wi_k][g][r + 1] = c[i][h][1];
        }
      __syncthreads();
      for (int m = warp; m < M; m += W) {
        if (!sh && !(U.rows[u] >> m & 1)) continue;
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int k = 0; k < WK; ++k) gs += sm.red[k][m][lane], us += sm.red[k][m][32 + lane];
        float gt = __bfloat162float(__float2bfloat16_rn(gs)), up = __bfloat162float(__float2bfloat16_rn(us));
        up = fminf(fmaxf(up, -10.f), 10.f);
        gt = fminf(gt, 10.f);
        float h = gt / (1.0f + expf(-gt)) * up;
        if (!sh) h = U.rw[u][m] * h;
        h = __bfloat162float(__float2bfloat16_rn(h));
        const uint32_t e = act_scale_byte(warp_max(fabsf(h)));
        const int slot = sh ? kSlotSh : u;
        a.hq[((size_t)slot * RB + m) * kInter + 32 * jb + lane] = (uint8_t)quant_e4m3(h, e);
        if (lane == 0) a.hs[((size_t)slot * RB + m) * kJB + jb] = (uint8_t)e;
      }
      __syncthreads();
      if (threadIdx.x == 0) fused_atom_rel_add(&up_done[sh ? U.n : u], 1);
      task = s_up_next[it & 1];
    }
  }

  // Phase 2: static output-tile loop (kT2 / R = 80 tiles of 64 columns), expert-id order, shared last
  {
    constexpr int kDnTiles = kT2 / R;
    const int nr = U.n * R, nsh = SH_FP4 ? R : 2 * R, nunits = nr + nsh, nround = (nunits + W - 1) / W;
#pragma unroll 1
    for (int dt = blockIdx.x; dt < kDnTiles; dt += (int)gridDim.x) {
      const int tile0 = dt * R;
      if constexpr (CS) {
        const int nfl = nr + (SH_FP4 ? R : 0);
        for (int q = threadIdx.x; q < nfl; q += 32 * W) {
          if (q < nr) sfl[q] = __ldg(a.w.c2.code + ((size_t)U.id[q / R] * kT2 + tile0 + q % R) * kB2 + kP2);
          else sfl[nr + (q - nr)] = __ldg(a.w.sh_c2.code + (size_t)(tile0 + (q - nr)) * kB2 + kP2);
        }
        __syncthreads();
      }
      float v[kOut], v_sh[kOut];
#pragma unroll
      for (int j = 0; j < kOut; ++j) v[j] = 0.f, v_sh[j] = 0.f;
      if constexpr (!SH_FP4) {
        // SH_FP4 == false: nsh == 2 * R == 8 == W, so round k = 0 is 100% shared FP8 and rounds k >= 1 are
        // 100% routed 4-bit. Separating them eliminates mixed-precision register pressure (REG<=128, STACK:0).
        uint4 b0[5];
        uint32_t sc0[CS ? 1 : 5] = {};
        uint32_t x_cur = 0u, y_cur = 0u, x_nxt = 0u, y_nxt = 0u;
        auto load_routed_prefix = [&](int qr, uint32_t& xc, uint32_t& yc) {
          const int u_r = qr / R, tile_u = tile0 + qr % R;
          const size_t e = U.id[u_r];
          const uint8_t* wp_n = a.w.w2 + e * kW2 + (size_t)tile_u * (kP2 * 512) + lane * 16;
          const uint8_t* srp_n = a.w.s2 + e * kS2 + (size_t)tile_u * (kP2 * 32);
#pragma unroll
          for (int p = 0; p < 5; ++p) b0[p] = moe_ldg128_ef(wp_n + p * 512, pol_ef);
          if constexpr (CS) {
            code_load_down(a.w.c2.code + (size_t)(e * kT2 + tile_u) * kB2, srp_n, sfl[qr], lane, xc, yc, pol_ef);
          } else {
            const uint8_t* srg = srp_n + g * 4;
#pragma unroll
            for (int p = 0; p < 5; ++p) sc0[p] = moe_ldg32_ef(srg + p * 32, pol_ef);
          }
        };
        // Round k = 0: pure shared FP8 (8 warps = 8 half-tiles = 64 output cols), prefetch round k = 1 routed
        {
          const int tile = tile0 + (warp >> 1), nt = 2 * tile + (warp & 1);
          const uint8_t* wp0 = a.w.sh_w2 + (size_t)nt * 8 * kInter + g * 64 + 16 * t;
          const uint8_t* srp0 = a.w.sh_s2 + (size_t)(tile >> 1) * kKB2;
#pragma unroll
          for (int p = 0; p < 5; ++p) b0[p] = moe_ldg128_ef(wp0 + p * 512, pol_ef);
          const uint32_t x_sh = __ldg(reinterpret_cast<const uint16_t*>(srp0) + min(lane, kP2 - 1));
          if (lane == 0) {
            while (fused_ld_acq_s32(&up_done[U.n]) < kJB) {}
          }
          __syncwarp();
          uint4 b1[4];
#pragma unroll
          for (int p = 0; p < 4; ++p) b1[p] = moe_ldg128_ef(wp0 + (5 + p) * 512, pol_ef);
          float cc_sh[4] = {};
          const uint8_t* arow_sh = a.hq + ((size_t)kSlotSh * RB + (live ? g : 0)) * kInter + 16 * (t & 1) + 8 * (t >> 1);
          const uint8_t* srow_sh = a.hs + ((size_t)kSlotSh * RB + (live ? g : 0)) * kJB;
#pragma unroll
          for (int p = 0; p < 5; ++p) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_coh(av, sfa, arow_sh, srow_sh, p, live, odd);
            mma8(cc_sh, av, sfa, b0[p], __shfl_sync(~0u, x_sh, p), lo);
          }
          if (warp < nr) load_routed_prefix(warp, x_cur, y_cur);
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            uint2 av[2];
            uint32_t sfa[2];
            act_frag_coh(av, sfa, arow_sh, srow_sh, 5 + p, live, odd);
            mma8(cc_sh, av, sfa, b1[p], __shfl_sync(~0u, x_sh, 5 + p), lo);
          }
          if (warp < nr) {
            if (lane == 0) {
              while (fused_ld_acq_s32(&up_done[warp / R]) < kJB) {}
            }
            __syncwarp();
          }
          __nv_bfloat16 (&o)[RB][16] = sm.outs[0][warp];
          const int col = 8 * (warp & 1) + 2 * t;
          if (live) o[g][col] = __float2bfloat16_rn(cc_sh[0]), o[g][col + 1] = __float2bfloat16_rn(cc_sh[1]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kOut; ++j) {
          const int o = threadIdx.x + 32 * W * j;
          if (o >= M * 64) break;
          const int m = o / 64, col = o % 64, tile = col / 16, c16 = col % 16;
          v_sh[j] = __bfloat162float(sm.outs[0][2 * tile + (c16 >> 3)][m][c16]);
        }
        // Rounds k = 1..nround-1: 100% pure routed 4-bit
#pragma unroll 1
        for (int k = 1; k < nround; ++k) {
          const int qr = (k - 1) * W + warp;
          const int buf = k & 1;
          if (qr < nr) {
            const int u_r = qr / R, tile_u = tile0 + qr % R;
            const size_t e = U.id[u_r];
            const uint8_t* wp = a.w.w2 + e * kW2 + (size_t)tile_u * (kP2 * 512) + lane * 16;
            const uint8_t* srp = a.w.s2 + e * kS2 + (size_t)tile_u * (kP2 * 32);
            uint4 b1[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) b1[p] = moe_ldg128_ef(wp + (5 + p) * 512, pol_ef);
            uint32_t sc1[CS ? 1 : 4] = {};
            if constexpr (!CS) {
              const uint8_t* srg = srp + g * 4;
#pragma unroll
              for (int p = 0; p < 4; ++p) sc1[p] = moe_ldg32_ef(srg + (5 + p) * 32, pol_ef);
            }
            const uint32_t fl_cur = CS ? sfl[qr] : 0u;
            const uint32_t base4_r = CS ? a.w.c2.base4 : 0u;
            float cc[2][4] = {};
            const uint8_t* arow = a.hq + ((size_t)u_r * RB + (live ? g : 0)) * kInter + 8 * t;
            const uint8_t* srowa = a.hs + ((size_t)u_r * RB + (live ? g : 0)) * kJB;
            auto step_r = [&](int p, const uint4& w) {
              const uint32_t scc =
                  CS ? code_scale_down_step(fl_cur, x_cur, y_cur, g, p, base4_r, srp) : ((p < 5) ? sc0[p] : sc1[p - 5]);
              uint2 av[2];
              uint32_t sfa[2];
              act_frag_coh(av, sfa, arow, srowa, p, live, odd);
              mma4_b<0>(cc[0], av[0], w.x, sfa[0], scc);
              mma4_b<1>(cc[0], av[1], w.y, sfa[1], scc);
              mma4_b<2>(cc[1], av[0], w.z, sfa[0], scc);
              mma4_b<3>(cc[1], av[1], w.w, sfa[1], scc);
            };
#pragma unroll
            for (int p = 0; p < 5; ++p) step_r(p, b0[p]);
            const int qr_nxt = qr + W;
            const bool has_nxt = qr_nxt < nr;
            if (has_nxt) load_routed_prefix(qr_nxt, x_nxt, y_nxt);
#pragma unroll
            for (int p = 0; p < 4; ++p) step_r(5 + p, b1[p]);
            if (has_nxt) {
              if (lane == 0) {
                while (fused_ld_acq_s32(&up_done[qr_nxt / R]) < kJB) {}
              }
              __syncwarp();
              if constexpr (CS) { x_cur = x_nxt; y_cur = y_nxt; }
            }
            __nv_bfloat16 (&o)[RB][16] = sm.outs[buf][warp];
            if (live) {
              o[g][2 * t] = __float2bfloat16_rn(cc[0][0]), o[g][2 * t + 1] = __float2bfloat16_rn(cc[0][1]);
              o[g][2 * t + 8] = __float2bfloat16_rn(cc[1][0]), o[g][2 * t + 9] = __float2bfloat16_rn(cc[1][1]);
            }
          }
          __syncthreads();
#pragma unroll
          for (int j = 0; j < kOut; ++j) {
            const int o = threadIdx.x + 32 * W * j;
            if (o >= M * 64) break;
            const int m = o / 64, col = o % 64, tile = col / 16, c16 = col % 16;
            float x = v[j];
            for (int jj = tile; jj < W; jj += R) {
              const int qr2 = (k - 1) * W + jj;
              if (qr2 >= nr) break;
              const int u = qr2 / R;
              if (U.rows[u] >> m & 1) x += __bfloat162float(sm.outs[buf][jj][m][c16]);
            }
            v[j] = x;
          }
        }
      } else {
        auto fold = [&](int k, const __nv_bfloat16 (&ob)[W][RB][16]) {
#pragma unroll
          for (int j = 0; j < kOut; ++j) {
            const int o = threadIdx.x + 32 * W * j;
            if (o >= M * 64) break;
            const int m = o / 64, col = o % 64, tile = col / 16, c16 = col % 16;
            if (k == 0) v_sh[j] = __bfloat162float(ob[tile][m][c16]);
            float x = v[j];
            for (int jj = (k == 0 ? nsh : 0) + tile; jj < W; jj += R) {
              const int qo = k * W + jj;
              if (qo >= nunits) break;
              const int u = (qo - nsh) / R;
              if (U.rows[u] >> m & 1) x += __bfloat162float(ob[jj][m][c16]);
            }
            v[j] = x;
          }
        };
        auto unit_wp_sr = [&](int qo, const uint8_t*& wp, const uint8_t*& srp, bool& sh) {
          sh = qo < nsh;
          if (sh) {
            const int tile = tile0 + qo;
            wp = a.w.sh_w2_4 + (size_t)tile * (kP2 * 512) + lane * 16;
            srp = a.w.sh_s2_4 + (size_t)tile * (kP2 * 32);
          } else {
            const int q_routed = qo - nsh, u_r = q_routed / R, tile_u = tile0 + q_routed % R;
            const size_t e = U.id[u_r];
            wp = a.w.w2 + e * kW2 + (size_t)tile_u * (kP2 * 512) + lane * 16;
            srp = a.w.s2 + e * kS2 + (size_t)tile_u * (kP2 * 32);
          }
        };
        auto load_sc_prefix = [&](const uint8_t* srp, uint32_t* sc) {
          if constexpr (!CS) {
            const uint8_t* srg = srp + g * 4;
#pragma unroll
            for (int p = 0; p < 5; ++p) sc[p] = moe_ldg32_ef(srg + p * 32, pol_ef);
          }
        };
        auto load_sc_suffix = [&](const uint8_t* srp, uint32_t* sc) {
          if constexpr (!CS) {
            const uint8_t* srg = srp + g * 4;
#pragma unroll
            for (int p = 0; p < 4; ++p) sc[p] = moe_ldg32_ef(srg + (5 + p) * 32, pol_ef);
          }
        };
        auto load_sc_code = [&](int qo, const uint8_t* srp, bool sh, uint32_t& x, uint32_t& y) {
          if constexpr (CS) {
            if (sh) {
              code_load_down(a.w.sh_c2.code + (size_t)(tile0 + qo) * kB2, srp, sfl[nr + qo], lane, x, y, pol_ef);
            } else {
              const int q_routed = qo - nsh, u_r = q_routed / R, tile_u = tile0 + q_routed % R;
              code_load_down(a.w.c2.code + (size_t)(U.id[u_r] * kT2 + tile_u) * kB2, srp, sfl[q_routed], lane, x, y,
                             pol_ef);
            }
          }
        };

        uint4 b0[5];
        uint32_t sc0[CS ? 1 : 5] = {};
        uint32_t x_cur = 0u, y_cur = 0u, x_nxt = 0u, y_nxt = 0u;
        if (warp < nunits) {
          const int qo0 = warp;
          const uint8_t *wp0, *srp0;
          bool sh0;
          unit_wp_sr(qo0, wp0, srp0, sh0);
#pragma unroll
          for (int p = 0; p < 5; ++p) b0[p] = moe_ldg128_ef(wp0 + p * 512, pol_ef);
          if constexpr (CS) load_sc_code(qo0, srp0, sh0, x_cur, y_cur);
          else load_sc_prefix(srp0, sc0);
          const int sync0 = sh0 ? U.n : (qo0 - nsh) / R;
          if (lane == 0) {
            while (fused_ld_acq_s32(&up_done[sync0]) < kJB) {}
          }
          __syncwarp();
        }
#pragma unroll 1
        for (int k = 0; k < nround; ++k) {
          const int qo = k * W + warp;
          const int buf = k & 1;
          if (qo < nunits) {
            const uint8_t *wp, *srp;
            bool sh;
            unit_wp_sr(qo, wp, srp, sh);
            const int slot = sh ? kSlotSh : (qo - nsh) / R;
            const int q_routed = qo - nsh;
            uint4 b1[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) b1[p] = moe_ldg128_ef(wp + (5 + p) * 512, pol_ef);
            uint32_t sc1[CS ? 1 : 4] = {};
            load_sc_suffix(srp, sc1);
            const uint32_t fl_cur = CS ? (sh ? sfl[nr + qo] : sfl[q_routed]) : 0u;
            const uint32_t base4_r = CS ? (sh ? a.w.sh_c2.base4 : a.w.c2.base4) : 0u;
            float cc[2][4] = {};
            const uint8_t* arow = a.hq + ((size_t)slot * RB + (live ? g : 0)) * kInter + 8 * t;
            const uint8_t* srowa = a.hs + ((size_t)slot * RB + (live ? g : 0)) * kJB;
            auto step = [&](int p, const uint4& w) {
              const uint32_t scc =
                  CS ? code_scale_down_step(fl_cur, x_cur, y_cur, g, p, base4_r, srp) : ((p < 5) ? sc0[p] : sc1[p - 5]);
              uint2 av[2];
              uint32_t sfa[2];
              act_frag_coh(av, sfa, arow, srowa, p, live, odd);
              mma4_b<0>(cc[0], av[0], w.x, sfa[0], scc);
              mma4_b<1>(cc[0], av[1], w.y, sfa[1], scc);
              mma4_b<2>(cc[1], av[0], w.z, sfa[0], scc);
              mma4_b<3>(cc[1], av[1], w.w, sfa[1], scc);
            };
#pragma unroll
            for (int p = 0; p < 5; ++p) step(p, b0[p]);
            const int qo_nxt = qo + W;
            const bool has_nxt = qo_nxt < nunits;
            if (has_nxt) {
              const uint8_t *wp_n, *srp_n;
              bool sh_n;
              unit_wp_sr(qo_nxt, wp_n, srp_n, sh_n);
#pragma unroll
              for (int p = 0; p < 5; ++p) b0[p] = moe_ldg128_ef(wp_n + p * 512, pol_ef);
              if constexpr (CS) load_sc_code(qo_nxt, srp_n, sh_n, x_nxt, y_nxt);
              else load_sc_prefix(srp_n, sc0);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) step(5 + p, b1[p]);
            if (has_nxt) {
              const int sync_nxt = (qo_nxt < nsh) ? U.n : (qo_nxt - nsh) / R;
              if (lane == 0) {
                while (fused_ld_acq_s32(&up_done[sync_nxt]) < kJB) {}
              }
              __syncwarp();
              if constexpr (CS) { x_cur = x_nxt; y_cur = y_nxt; }
            }
            __nv_bfloat16 (&o)[RB][16] = sm.outs[buf][warp];
            if (live) {
              o[g][2 * t] = __float2bfloat16_rn(cc[0][0]), o[g][2 * t + 1] = __float2bfloat16_rn(cc[0][1]);
              o[g][2 * t + 8] = __float2bfloat16_rn(cc[1][0]), o[g][2 * t + 9] = __float2bfloat16_rn(cc[1][1]);
            }
          }
          __syncthreads();
          fold(k, sm.outs[buf]);
        }
      }
#pragma unroll
      for (int j = 0; j < kOut; ++j) {
        const int o = threadIdx.x + 32 * W * j;
        if (o >= M * 64) break;
        a.y[(size_t)(o / 64) * kDim + 16 * tile0 + o % 64] = v[j] + v_sh[j];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      if (fused_atom_acq_rel_add(dn_done, 1) == (int)gridDim.x - 1) {
        for (int u = 0; u <= U.n; ++u) up_done[u] = 0;
        *up_next = 0;
        *dn_done = 0;
      }
    }
  }
}

void launch_fused_r8(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  static const int sms = [] {
    int dev = 0, n = 48;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    return n;
  }();
  const bool cs = p.w.c1.code && p.w.c3.code && p.w.c2.code;
  const bool sh4 = p.w.sh_w1_4 != nullptr;
  const int rsv = moe_rsv_sm();
  const int grid = std::min(std::max(1, 2 * (sms - rsv)), kT2 / 4);
  if (cs) {
    if (sh4) launch_pdl(k_moe_fused_r8<true, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
    else launch_pdl(k_moe_fused_r8<true, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
  } else {
    if (sh4) launch_pdl(k_moe_fused_r8<false, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
    else launch_pdl(k_moe_fused_r8<false, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
  }
}

int g_test_moe_fused_r8_min = -1;  // optional test hook (0 disables)
int fused_r8_min_rows() {
  if (g_test_moe_fused_r8_min >= 0)
    return g_test_moe_fused_r8_min == 0 ? (1 << 30) : g_test_moe_fused_r8_min;
  const char* e = std::getenv("DSGB10_FUSED_MOE_R8");
  if (!e) return 1 << 30;
  const int v = std::atoi(e);
  if (v <= 0) return 1 << 30;
  return v > kLowRows ? kLowRows + 1 : v;
}

void launch_fused_r16(const Params& p, const MoeCfg& cfg, cudaStream_t st) {
  static const int sms = [] {
    int dev = 0, n = 48;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
    return n;
  }();
  const bool cs = p.w.c1.code && p.w.c3.code && p.w.c2.code;
  const bool sh4 = p.w.sh_w1_4 != nullptr;
  const int rsv = moe_rsv_sm();
  const int grid = std::min(std::max(1, sms - rsv), kT2 / 2);
  if (cs) {
    const int fopt = moe_fused_opt();
    if (fopt > 0) {
      if (sh4) launch_pdl(k_moe_fused_r16<true, true, true, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
      else launch_pdl(k_moe_fused_r16<true, true, true, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
    } else {
      if (sh4) launch_pdl(k_moe_fused_r16<true, false, true, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
      else launch_pdl(k_moe_fused_r16<true, false, true, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
    }
  } else {
    if (sh4) launch_pdl(k_moe_fused_r16<false, false, true, true>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
    else launch_pdl(k_moe_fused_r16<false, false, true, false>, dim3(grid), dim3(256), 0, st, cfg.pdl, p);
  }
}

int fused_r16_min_rows() {
  if (g_test_moe_fused_min >= 0) {
    if (g_test_moe_fused_min == 0) return 1 << 30;  // disabled
    return g_test_moe_fused_min;                    // > 0: min rows for fusion
  }
  const char* e = std::getenv("DSGB10_FUSED_MOE");
  if (!e) return 1 << 30;          // default OFF
  const int v = std::atoi(e);
  if (v <= 0) return 1 << 30;      // kill-switch
  return v == 1 ? 12 : v;
}

size_t moe_workspace_bytes() { return kCtrOff + 104 * sizeof(int); }

namespace {

// 9..16 rows: MoeCfg::up16/down16 pick from these (tensor cores; the builds that keep to their registers)
void run_moe16(const Params& p, MoeCfg cfg, cudaStream_t st) {
  const bool sh1 = p.w.sh_w1_4 != nullptr, sh2 = p.w.sh_w2_4 != nullptr;
  const bool cs = p.w.c1.code && p.w.c3.code && p.w.c2.code;
  const bool sh_ok = sh1 == sh2 &&
      (!sh1 || (p.w.sh_w3_4 && p.w.sh_s1_4 && p.w.sh_s3_4 && p.w.sh_s2_4 &&
                (!cs || (p.w.sh_c1.code && p.w.sh_c3.code && p.w.sh_c2.code))));
  if (cfg.phases == 3 && p.M >= fused_r16_min_rows() && sh_ok) {
    launch_fused_r16(p, cfg, st);
    return;
  }
  if (cfg.phases & 1) switch (cfg.up16) {
    case 0: launch_up<1, 4, 2, false, kMaxRows>(p, cfg, st); break;
    case 1: launch_up<2, 4, 4, false, kMaxRows>(p, cfg, st); break;
    case 2: launch_up<4, 8, 2, false, kMaxRows>(p, cfg, st); break;
    case 3: launch_up<2, 8, 1, false, kMaxRows>(p, cfg, st); break;
    case 4: launch_up<2, 4, 2, false, kMaxRows>(p, cfg, st); break;
    default: die("moe: up16 variant %d", cfg.up16);
  }
  if (cfg.phases & 2) switch (cfg.down16) {
    case 0: launch_down<16, 2, kMaxRows>(p, cfg, st); break;
    case 1: launch_down<8, 2, kMaxRows>(p, cfg, st); break;
    case 2: launch_down<8, 4, kMaxRows>(p, cfg, st); break;
    case 3: launch_down<8, 1, kMaxRows>(p, cfg, st); break;
    case 4: launch_down<4, 1, kMaxRows>(p, cfg, st); break;
    default: die("moe: down16 variant %d", cfg.down16);
  }
}

void run_moe(const Params& p, MoeCfg cfg, cudaStream_t st) {
  if (p.M > kLowRows) return run_moe16(p, cfg, st);
  if (cfg.phases == 3 && p.M >= fused_r8_min_rows()) {
    const bool sh1 = p.w.sh_w1_4 != nullptr, sh2 = p.w.sh_w2_4 != nullptr;
    const bool cc = p.w.c1.code && p.w.c3.code, csd = p.w.c2.code;
    const bool sh_ok = sh1 == sh2 &&
        (!sh1 || (p.w.sh_w3_4 && p.w.sh_s1_4 && p.w.sh_s3_4 && p.w.sh_s2_4 &&
                  ((!cc && !csd) || (p.w.sh_c1.code && p.w.sh_c3.code && p.w.sh_c2.code))));
    if (cc == csd && sh_ok) {
      launch_fused_r8(p, cfg, st);
      return;
    }
  }
  if (cfg.phases & 1) switch (cfg.up) {
    case 0: launch_up<1, 4, 4>(p, cfg, st); break;
    case 1: launch_up<2, 4, 4>(p, cfg, st); break;
    case 2: launch_up<1, 8, 4>(p, cfg, st); break;
    case 3: launch_up<2, 8, 2>(p, cfg, st); break;
    case 4: launch_up<4, 8, 2>(p, cfg, st); break;
    case 5: launch_up<1, 4, 8>(p, cfg, st); break;
    case 6: launch_up<1, 4, 2, true>(p, cfg, st); break;  // CUDA cores
    case 7: launch_up<2, 8, 1, true>(p, cfg, st); break;
    case 8: launch_up<4, 8, 1, true>(p, cfg, st); break;
    case 9: launch_up<1, 8, 2, true>(p, cfg, st); break;
    default: die("moe: up variant %d", cfg.up);
  }
  if (cfg.phases & 2) switch (cfg.down) {
    case 0: launch_down<8, 1>(p, cfg, st); break;
    case 1: launch_down<8, 2>(p, cfg, st); break;
    case 2: launch_down<4, 1>(p, cfg, st); break;
    case 3: launch_down<16, 2>(p, cfg, st); break;
    case 4: launch_down<16, 4>(p, cfg, st); break;
    default: die("moe: down variant %d", cfg.down);
  }
}

}  // namespace

void moe(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
         float* y, MoeCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows) die("moe: M=%d", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + moe_hs_offset(M), y};
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kQueueOff) : nullptr;
  run_moe(p, cfg, st);
}

size_t moe_rows_workspace_bytes() { return (size_t)(kWPicks + kWRows) * (kInter + kJB); }

void moe_rows(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, const MoeWeights& w, void* ws,
              float* y, cudaStream_t st, int gq) {
  if (M < 1 || M > kWRows) die("moe_rows: M=%d", M);
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, idx, wts, M, w, hq, hq + (size_t)(kWPicks + kWRows) * kInter, y};
  const bool raw = gq & 16;  // bit 16: the raw scales even when the weights carry their code
  gq &= 15;
  if (gq != 2 && gq != 4) gq = M <= 2 * kMaxRows ? 2 : 4;
  const bool csu = !raw && w.c1.code && w.c3.code, csd = !raw && w.c2.code;
  static const int res[4] = {resident_ctas(k_moe_up_rg<2, false>, 256, 0), resident_ctas(k_moe_up_rg<4, false>, 256, 0),
                             resident_ctas(k_moe_up_rg<2, true>, 256, 0), resident_ctas(k_moe_up_rg<4, true>, 256, 0)};
  const int max_tasks = kJB * (1 + kTopK * M);
  const int grid = std::min(res[(gq == 4) + 2 * csu], max_tasks);
  switch ((gq == 4) + 2 * csu) {
    case 0: launch_pdl(k_moe_up_rg<2, false>, dim3(grid), dim3(256), 0, st, true, p); break;
    case 1: launch_pdl(k_moe_up_rg<4, false>, dim3(grid), dim3(256), 0, st, true, p); break;
    case 2: launch_pdl(k_moe_up_rg<2, true>, dim3(grid), dim3(256), 0, st, true, p); break;
    default: launch_pdl(k_moe_up_rg<4, true>, dim3(grid), dim3(256), 0, st, true, p); break;
  }
  if (csd) launch_pdl(k_moe_down_rg<true>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
  else launch_pdl(k_moe_down_rg<false>, dim3(kDim / 16 / 4), dim3(256), 0, st, true, p);
}

void moe_routed(const uint8_t* xq, const uint8_t* xs, int M, const float* logits, const float* bias, int E,
                float route_scale, const MoeWeights& w, void* ws, float* y, MoeCfg cfg, cudaStream_t st, int* idx_out,
                float* wts_out, const int* oea_sess, const int* oea_rows, int oea_row0, const int32_t* dsml_tokens,
                const int32_t* dsml_pos_in, const int32_t* dsml_slot_in, const int32_t* dsml_sess_in,
                const int32_t* dsml_state, int dsml_max_units) {
  if (M < 1 || M > kMaxRows || E < kTopK || E > 32 * kMaskWords) die("moe_routed: M=%d E=%d", M, E);
  if (!idx_out != !wts_out) die("moe_routed: idx_out and wts_out go together");
  uint8_t* hq = static_cast<uint8_t*>(ws);
  Params p{xq, xs, nullptr, nullptr, M, w, hq, hq + moe_hs_offset(M), y,
           logits, bias, E, route_scale, idx_out, wts_out};
  p.ctr = cfg.dyn ? reinterpret_cast<int*>(hq + kQueueOff) : nullptr;
  // night T3: DSGB10_OEA=K0,KP,MINROWS (e.g. 4,12,9) turns batch-aware re-routing on (lossy; off by default)
  static const int* oea = [] {
    static int v[3] = {0, 0, 1 << 30};
    if (const char* e = getenv("DSGB10_OEA")) {
      int k0 = 0, kp = 0, mr = 0;
      if (sscanf(e, "%d,%d,%d", &k0, &kp, &mr) == 3 && k0 >= 1 && k0 < kTopK && kp >= kTopK && kp <= 24 && mr >= 2) {
        v[0] = k0, v[1] = kp, v[2] = mr;
        fprintf(stderr, "moe: DSGB10_OEA re-routing on: keep top %d, prefer the batch's core among top %d, from %d rows\n", k0, kp, mr);
      } else {
        die("DSGB10_OEA=%s: K0,KP,MINROWS with 1 <= K0 < 6, 6 <= KP <= 16, MINROWS >= 2", e);
      }
    }
    return v;
  }();
  p.oea_k0 = oea[0], p.oea_kp = oea[1], p.oea_min = oea[2];
  p.oea_sess = oea_sess, p.oea_rows = oea_rows, p.oea_row0 = oea_row0;
  struct PruneCfg {
    float tau;
    int mink;
    float sing_tau;
    int sing_mink;
    int sing_row0;
  };
  static const PruneCfg prune = [] {
    PruneCfg r{0.f, kTopK, 0.f, kTopK, 0};
    if (const char* e = getenv("DSGB10_MOE_PRUNE")) {
      const int n = sscanf(e, "%f,%d,%f,%d,%d", &r.tau, &r.mink, &r.sing_tau, &r.sing_mink, &r.sing_row0);
      if (n >= 2 && r.tau >= 0.f && r.tau <= 1.f && r.mink >= 1 && r.mink <= kTopK) {
        if (r.sing_mink < 1) r.sing_mink = 1;
        if (r.sing_mink > kTopK) r.sing_mink = kTopK;
        fprintf(stderr, "moe: DSGB10_MOE_PRUNE on: tau=%.3f mink=%d sing_tau=%.3f sing_mink=%d sing_row0=%d\n",
                r.tau, r.mink, r.sing_tau, r.sing_mink, r.sing_row0);
      } else {
        die("DSGB10_MOE_PRUNE=%s: expected TAU,MINK[,SING_TAU,SING_MINK[,SING_ROW0]]", e);
      }
    }
    return r;
  }();
  static const bool dsml_exact = [] {
    const char* e = getenv("DSGB10_DSML_EXACT");
    return !e || atoi(e) != 0;
  }();
  static const bool think_exact = [] {
    const char* e = getenv("DSGB10_THINK_EXACT");
    int v = e ? atoi(e) : 1;
    return (v & 2) != 0;
  }();
  p.prune_tau = prune.tau, p.prune_mink = prune.mink;
  p.sing_tau = prune.sing_tau, p.sing_mink = prune.sing_mink, p.sing_row0 = prune.sing_row0;
  if ((dsml_exact || think_exact) && dsml_tokens && dsml_state) {
    p.dsml_tokens = dsml_tokens;
    p.dsml_pos_in = dsml_pos_in;
    p.dsml_slot_in = dsml_slot_in;
    p.dsml_sess_in = dsml_sess_in;
    p.dsml_state = dsml_state;
    p.dsml_max_units = dsml_max_units;
    p.dsml_guard = dsml_exact;
    p.think_guard = think_exact;
    static const int dmk = [] {
      const char* e = getenv("DSGB10_DSML_PRUNE_MINK");
      int v = e ? atoi(e) : kTopK;
      return v < 1 ? 1 : v > kTopK ? kTopK : v;
    }();
    static const int tmk = [] {
      const char* e = getenv("DSGB10_THINK_MINK");
      int v = e ? atoi(e) : 3;
      return v < 1 ? 1 : v > kTopK ? kTopK : v;
    }();
    p.dsml_mink = dmk;
    p.think_mink = tmk;
  }
  run_moe(p, cfg, st);
}

}  // namespace dsk
