// The TP=4 forward (model.h). Layer structure follows ref/inference/model.py (Block.forward with the
// single-pass mHC, Attention, Indexer, Compressor, MoE, Engram, ParallelHead); docs/engine.md has the
// per-step sequence and where each collective sits.
#include "model/model.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "attn/launch.h"
#include "kernels/common.cuh"
#include "model/glp.h"
#include "model/impl.h"
#include "model/prefill.h"
#include "model/spec.h"
#include "model/state.h"
#include "model/spec_batch.h"

namespace model {

using namespace detail;

namespace {

// Bench only (Model::set_route_shift): row blockIdx.x's router logits [kExperts] rotated by
// shift * (row / group).
// DIAGNOSTICS (DSGB10_ROUTE_DUMP=FILE, rank 0): layer L's routed experts of every row into a ring by step,
// with the step's rows, slots and positions; the host appends each finished step to FILE (wait()).
__global__ void k_route_copy(const int* ridx, const ops::StepIn* in, int L, RouteRec* ring) {
  RouteRec& rr = ring[in->step % kRouteRing];
  const int R = in->rows < kMaxRows ? in->rows : kMaxRows;
  for (int i = threadIdx.x; i < R * kTopK; i += blockDim.x) rr.e[L][i / kTopK][i % kTopK] = (int16_t)ridx[i];
  if (L == 0) {
    for (int i = threadIdx.x; i < kMaxRows; i += blockDim.x)
      rr.slot[i] = in->slot[i], rr.pos[i] = in->pos[i];
    if (threadIdx.x == 0) rr.R = R, rr.step = in->step;
  }
}

// DSGB10_GATE_SEP=1: a kernel that does nothing, launched without PDL between the router gate's GEMV and
// the MoE (model.cu ffn). At 2-4 rows the gate's 48 CTAs and moe_up's grid otherwise share the SMs while the gate
// streams its rows; with the gate ended first a tool step is 0.28 / 0.62 / 0.78 ms shorter at 2 / 3 / 4 rows.
__global__ void k_gate_sep(const float* gl, int* sink) {
  if (sink && gl[blockIdx.x * kExperts + threadIdx.x] > 3.0e38f) *sink = 1;
}

__global__ void route_rotate(float* gl, int shift, int group) {
  __shared__ float s[kExperts];
  float* g = gl + (size_t)blockIdx.x * kExperts;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) s[i] = g[i];
  __syncthreads();
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) g[(i + shift * (blockIdx.x / group)) % kExperts] = s[i];
}

}  // namespace
// copy drafts (docs/copy.md): DSGB10_EXACT_SOLO=mask (bit i: the wide bucket ops::wide_bucket_rows(i)): the batch step graph
// gets a second body for each of those buckets, captured with DSGB10_NORM_EXACT / DSGB10_WIDE_EXACT in force
// (g_xbody), and a step takes it when all its rows are ONE entry's and it is wide (17+ rows): a copy step of a request
// that decodes alone (without copy drafts one entry never has more than kSessTok rows). Every other step (1..16
// rows, or two or more entries) runs the bodies and kernels of before, bit for bit; DSGB10_NORM_EXACT and
// DSGB10_WIDE_EXACT then act in the solo bodies only. 0 / unset: no extra body, the two variables act as before.
namespace detail {
bool g_xbody = false;
bool g_ctail = false;
int exact_solo() {
  static const int v = [] {
    const char* e = getenv("DSGB10_EXACT_SOLO");
    const int m = e && *e ? atoi(e) & ((1 << std::min(ops::kNumWideBuckets, 24)) - 1) : 0;
    return m;
  }();
  return v;
}
}  // namespace detail
int gsample_mode() {
  static const int v = [] {
    const char* e = getenv("DSGB10_GSAMPLE");
    const int m = e && *e ? atoi(e) : 0;
    if (m < 0 || m > 2) die("DSGB10_GSAMPLE=%s: 0, 1 or 2", e);
    if (m) std::fprintf(stderr, "sample: DSGB10_GSAMPLE=%d: %s on the Gumbel path (top-p / top-k rows: Gumbel-max among the kept tokens)\n", m,
                        m == 1 ? "sampled requests without a client seed" : "every sampled request");
    return m;
  }();
  return v;
}
namespace {
ops::StepSamp samp_of(const Sampling& s) { return ops::StepSamp{s.seed, s.temperature, s.top_p, s.top_k, s.n_top}; }

// night (technique 5): at 9..16 rows the normed GEMVs' prologue (every CTA normalising all rows) made wq_b,
// wq_a+wkv and the gate run at 50-150 GB/s; one rmsnorm launch, then the plain r16 GEMVs, gives the same bits
// (test_kernels rows16 checks fused == unfused). DSGB10_FUSED16=1 restores the fused prologues.
// DSGB10_WIDE_SH=1: the wide step's shared expert (moe_prefill phase 2: its w1 + w3 SwiGLU GEMM and its
// w2 GEMM, 8.9 MB a layer) on the side stream sb from ffn_norm on, beside the gate GEMM (3 CTAs), router_topk (1 CTA) and
// the bucketing, which today run one after another with the shared expert (9 CTAs) between the router and the routed
// experts: ~225 us a layer before the routed experts start, with most SMs idle. It needs only the normed, quantised
// input, not the routes. The same kernels on the same inputs, so every output has the same bits.
bool wide_sh() {
  static const bool u = getenv("DSGB10_WIDE_SH") && atoi(getenv("DSGB10_WIDE_SH"));
  return u;
}

// DSGB10_WIDE_AR=1: a wide step's all-reduces move 1.31 MB (FFN, fp32) and 0.66 MB (attention, bf16) a
// rank; k_allreduce_hc_wide has every rank receive the other three's partials whole (3x the payload through its one
// 200G port: 250 and 150 us a call, 14 % of a 64-row step). comm::allreduce_bulk_* reduces each quarter on one rank and
// all-gathers the sums (1.5x the payload), then the separate kernels finish: the same sums in the same order and the
// same hc_post / hc_pre arithmetic (ops.h: allreduce_hc is bit-identical to this chain).
bool wide_ar() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR"));
  return u;
}

// DSGB10_WIDE_AR=2: as 1, and the FFN's bulk all-reduce rounds each reduced quarter to bf16 on the rank
// that sums it, before the all-gather (comm::allreduce_bulk_f32_bf16): the all-gather carries half the bytes and the
// separate f32_to_bf16 kernel goes. The fp32 sums and the one rounding (__float2bfloat16_rn) are the same.
bool wide_ar2() {
  static const bool u = getenv("DSGB10_WIDE_AR") && atoi(getenv("DSGB10_WIDE_AR")) >= 2;
  return u;
}

// DSGB10_L2PF_WIDE=1: allow the decode step's paced L2 prefetch windows on wide steps too (default off:
// the stock wide path launches no l2pf work). forward_rows joins sc before the head when this is on.
bool l2pf_wide_on() {
  static const bool u = getenv("DSGB10_L2PF_WIDE") && atoi(getenv("DSGB10_L2PF_WIDE")) != 0;
  return u;
}

// Number of collective arrivals a bulk all-reduce of nbytes (wire bytes; f32: 4-byte elements, else 2-byte)
// performs on the ring: each chunk posts a reduce-scatter and an all-gather (2 arrivals). Matches the chunk
// selection of comm/collectives.cu and fused.cu's allreduce_bulk_hc.
int bulk_n_colls(uint32_t cap, size_t nbytes, bool f32) {
  static const uint32_t env_c = [] {
    const char* e = std::getenv("DSGB10_BULK_CHUNK");
    return e ? (uint32_t)std::strtoul(e, nullptr, 0) : 0u;
  }();
  const uint32_t mask = f32 ? 127u : 63u;
  uint32_t chunk = (env_c && env_c < cap) ? env_c : cap;
  chunk &= ~mask;
  if (chunk < 128u) chunk = cap & ~mask;
  return (int)(2 * ((nbytes + chunk - 1) / chunk));
}

// exact wide row-group kernels (dsk::gemv_fp8_rows / gemv_bf16_rows / gemv_woa_rows / moe_rows) handle at
// most 64 rows per call (kMaxRows * 4 groups, or moe_rows' kWRows = 64); rows past 64 run in chunks of 64.
constexpr int kWideRgChunk = 64;

// DSGB10_AR_BULK=F[,A] (needs DSGB10_WIDE_AR): rows from which the FFN (F) and the attention (A)
// all-reduce run as the bulk chain; unset: kDecodeRows + 1 for both (wide steps only, as before).
int ar_bulk_min(int attn) {
  static int m[3] = {0, kDecodeRows + 1, kDecodeRows + 1};
  if (!m[0]) {
    if (const char* e = getenv("DSGB10_AR_BULK")) {
      sscanf(e, "%d,%d", &m[1], &m[2]);
      for (int i = 1; i < 3; ++i) m[i] = m[i] < 2 ? 2 : m[i];
      fprintf(stderr, "wide_ar: bulk all-reduce chain from %d rows (FFN), %d rows (attention)\n", m[1], m[2]);
    }
    m[0] = 1;
  }
  return m[1 + attn];
}
// exact: DSGB10_WIDE_EXACT=bits runs parts of a wide step's body (17..64 rows) through the decode kernels in groups of
// kDecodeRows rows, each row computing what it computes in a 16-row step (the weights are read once per group):
// 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE, 16 the Engram's GEMV. 0 (default): the wide body.
// exact wide steps (docs/copy.md): bit 64 runs the families selected by bits 1..16 through the row-group kernels instead
// (dsk::gemv_fp8_rows, gemv_woa_rows, gemv_bf16_rows, moe_rows): the same bits, the weights read once for all the rows.
// 95 = the whole exact wide body, fast. DSGB10_WIDE_EXACT_GQ (0, 2, 4): moe_rows' groups a pass.
// copy drafts: with DSGB10_EXACT_SOLO (exact_solo(), below) only inside the solo bodies (g_xbody): every other step keeps
// the kernels of before.
int wide_exact(int R = 0) {
  static const int v = getenv("DSGB10_WIDE_EXACT") ? atoi(getenv("DSGB10_WIDE_EXACT")) : 0;
  // DSGB10_WIDE_DENSE_RG / _HI (tu95): on wide steps (17..64 rows, non-xbody), run the row-group
  // dense GEMV families for R <= 32 / 33..64 (bit 32 skips wq_b where prefill TC GEMM wins). Unset/0: stock pico.
  static const int wd_lo = getenv("DSGB10_WIDE_DENSE_RG") ? atoi(getenv("DSGB10_WIDE_DENSE_RG")) : 0;
  static const int wd_hi = getenv("DSGB10_WIDE_DENSE_RG_HI") ? atoi(getenv("DSGB10_WIDE_DENSE_RG_HI")) : 0;
  static const int wf4 = getenv("DSGB10_WIDE_FP4") ? atoi(getenv("DSGB10_WIDE_FP4")) : 0;
  // DSGB10_WIDE_DENSE_RG_MAXR: extend the upper bound (default 64, clamped to [64, 128]); the row-group
  // consumers in this file chunk rows at kWideRgChunk (=64).
  static const int wd_maxr = [] {
    const char* e = getenv("DSGB10_WIDE_DENSE_RG_MAXR");
    int m = e && *e ? atoi(e) : 64;
    if (m < 64) m = 64;
    if (m > 128) m = 128;
    return m;
  }();
  if (!g_xbody && wf4 == 0 && (exact_solo() || v == 0) && R > kDecodeRows && R <= wd_maxr) {
    if (R <= 32 && wd_lo > 0) return wd_lo;
    if (R > 32 && wd_hi > 0) return wd_hi;
  }
  return exact_solo() && !g_xbody ? 0 : v;
}
int wide_gq() {
  static const int v = getenv("DSGB10_WIDE_EXACT_GQ") ? atoi(getenv("DSGB10_WIDE_EXACT_GQ")) : 0;
  return v;
}
// exact wide: DSGB10_WIDE_EXACT_MT (1, 2): wo_b's row-group kernel's tiles of 8 weight rows per warp (the same bits; 2
// halves the activation reads per output: 64 rows of wo_b's input no longer fit L1)
int wide_mt() {
  static const int v = getenv("DSGB10_WIDE_EXACT_MT") ? atoi(getenv("DSGB10_WIDE_EXACT_MT")) : 1;
  return v == 2 ? 2 : 1;
}
// exact: DSGB10_NORM_EXACT=1: the separate RMSNorm launches of a 9..64-row step (attn_norm, q_norm, ffn_norm) add each
// row's squares in the order of the fused kernels a step of at most 8 rows runs (their thread count), so a row's normed
// input has the same bits in a step of any size. 0 / unset: D / 8 threads, as before (the 1/rms may differ in its last
// bit, which flips a bf16 rounding now and then: rows of a 9..16-row step are then not those of a 1..8-row step).
// Steps of 9..16 rows only, and wide steps when DSGB10_WIDE_EXACT is set: a plain wide step is not bit-equal whatever
// its norm, and the fused order costs it about 2 % (64 CTAs of 256 threads instead of 640).
int norm_nt(const dsk::GemvCfg& c, int R) {
  static const bool on = getenv("DSGB10_NORM_EXACT") && atoi(getenv("DSGB10_NORM_EXACT"));
  static const int wex = getenv("DSGB10_WIDE_EXACT") ? atoi(getenv("DSGB10_WIDE_EXACT")) : 0;
  if (exact_solo() && !g_xbody) return 0;  // copy drafts: the solo bodies only
  return on && (R <= kDecodeRows || wex != 0) ? 32 * c.wn * c.wk : 0;
}
// exact: DSGB10_R16_EXACT=bits runs parts of a 9..16-row step through the kernels of a step of at most 8 rows, in two
// groups (the weights are read once per group): 1 wq_a + wkv and wq_b, 2 wo_a + wo_b, 4 the router gate, 8 the MoE,
// 16 the Engram's GEMV, 32 the head. 0 (default): the 16-row kernels.
int r16_exact() {
  static const int v = getenv("DSGB10_R16_EXACT") ? atoi(getenv("DSGB10_R16_EXACT")) : 0;
  return v;
}
// exact: DSGB10_OEA's re-routing never touches a step of one session's rows (copy steps); DSGB10_OEA_SOLO=1: it does,
// as before (any step of MINROWS rows).
bool oea_solo() {
  static const bool v = getenv("DSGB10_OEA_SOLO") && atoi(getenv("DSGB10_OEA_SOLO"));
  return v;
}

bool unfused16() {
  static const bool u = !(getenv("DSGB10_FUSED16") && atoi(getenv("DSGB10_FUSED16")));
  return u;
}

// DSGB10_WIDE_FP4 layer guard: honors DSGB10_DEC_FP4_SKIP when set, and defaults to skip=2
// (keeping L0, L1, L39 pure FP8/BF16) even if DSGB10_DEC_FP4_SKIP is unset.
int wide_fp4_skip() {
  static const int s = getenv("DSGB10_DEC_FP4_SKIP") ? atoi(getenv("DSGB10_DEC_FP4_SKIP")) : 2;
  return s;
}
bool wide_fp4_layer(int L) {
  const int s = wide_fp4_skip();
  return (L >= s) && (s < 2 || L < kLayers - 1);
}

}  // namespace

void Model::Impl::tag_gpu(cudaStream_t s, int idx, uint32_t val) {
  if (!hang_tag_on || !hang_tag_d) return;
  uint8_t* p = reinterpret_cast<uint8_t*>(hang_tag_d) + idx;
  CUDA_CHECK(cudaMemsetAsync(p, (int)(val & 0xFFu), 1, s));
}

Model::Impl::Impl(int r, const Options& op) : rank(r), opt(op) {
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // the side streams' few small kernels go ahead of the main stream's queued GEMV CTAs, or they wait
  // for whole GEMVs to drain (and their results, e.g. the mixes, end up on the critical path)
  int pri_lo = 0, pri_hi = 0;
  CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sa, cudaStreamNonBlocking, pri_hi));
  CUDA_CHECK(cudaStreamCreateWithPriority(&sb, cudaStreamNonBlocking, pri_hi));
  if (opt.l2pf) {
    CUDA_CHECK(cudaStreamCreateWithPriority(&sc, cudaStreamNonBlocking, pri_hi));
    l2s = dalloc<dsk::L2pfState>(1);
    dsk::l2pf_tune_env(rank);  // DSGB10_L2PF
  }
  CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
  for (auto& e : ev_join) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  for (auto& e : ev_pipe) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  c8k.tiled = c8.tiled = true;
  hang_tag_on = getenv("DSGB10_HANG_TAG") && atoi(getenv("DSGB10_HANG_TAG")) != 0;
  if (hang_tag_on) {
    CUDA_CHECK(cudaHostAlloc(&hang_tag_h, 4 * sizeof(uint32_t), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&hang_tag_d, hang_tag_h, 0));
    for (int i = 0; i < 4; ++i) hang_tag_h[i] = 0;
  }
  const int R = kMaxRows;
  if (opt.slots < 1 || opt.slots > kMaxSlots) die("model: %d session slots (1..%d)", opt.slots, kMaxSlots);
  nslots = opt.slots;
  // big slots (Options::big_slots): kUnitMul units each, the small ones one unit of max_ctx / kUnitMul
  const int nbig = opt.big_slots > 0 && opt.big_slots < nslots ? opt.big_slots : nslots;
  const int mul = nbig < nslots ? kUnitMul : 1;
  if (mul > 1 && opt.max_ctx % (2 * kUnitMul)) die("model: --max-ctx %d with big slots: a multiple of %d", opt.max_ctx, 2 * kUnitMul);
  const int unit_ctx = opt.max_ctx / mul;
  nunits = 0;
  for (int s = 0; s < nslots; ++s) {
    unit_of[s] = nunits;
    slot_ctx_[s] = s < nbig ? opt.max_ctx : unit_ctx;
    nunits += s < nbig ? mul : 1;
  }
  if (nunits > kMaxUnits) die("model: %d session units (at most %d)", nunits, kMaxUnits);
  // per-layer window rings, and the kv sources' caches, keys and carries: one of each per unit
  for (int L = 0; L < kLayers; ++L) {
    ring_kv0[L] = dalloc<uint8_t>(nunits * kRingKvBytes);
    ring_sc0[L] = dalloc<uint8_t>(nunits * kRingScBytes);
  }
  for (int L : {2, 8, 14, 20}) {
    KvSrc& k = kvs0[kv_slot(L)];
    k.cap = unit_ctx / ratio_of(L) + 64;  // a big slot: kUnitMul of these end to end (>= max_ctx / ratio + 64)
    k.ckv = dalloc<uint8_t>(nunits * k.ckv_stride());
    k.csc = dalloc<uint8_t>(nunits * k.csc_stride());
    k.ik = dalloc<uint8_t>(nunits * k.ik_stride());
    k.iksc = dalloc<uint8_t>(nunits * k.iksc_stride());
    k.carry_kv = dalloc<float>(nunits * KvSrc::kCarryStride);
    k.carry_sc = dalloc<float>(nunits * KvSrc::kCarryStride);
  }
  if (rank == 0 && nunits != nslots)
    std::printf("model: %d session slots, %d of %d positions and %d of %d (%d units)\n", nslots, nbig, opt.max_ctx,
                nslots - nbig, unit_ctx, nunits);
  use_slot(0);
  if (const char* e = getenv("DSGB10_GATE_SEP")) {
    if (std::sscanf(e, "%d,%d,%d", &gate_sep, &gate_sep_lo, &gate_sep_hi) < 1 || gate_sep < 0 || gate_sep > 1)
      die("model: DSGB10_GATE_SEP=%s (MODE[,LO,HI], MODE 0 or 1)", e);
    if (rank == 0 && gate_sep) std::printf("model: DSGB10_GATE_SEP=%d in steps of %d..%d rows\n", gate_sep, gate_sep_lo, gate_sep_hi);
  }
  if (const char* rd = getenv("DSGB10_ROUTE_DUMP"); rd && rank == 0) {
    route_ring = dalloc<RouteRec>(kRouteRing);
    route_f = fopen(rd, "wb");
    if (!route_f) die("model: DSGB10_ROUTE_DUMP %s", rd);
  }
  rope_plain = dalloc<float2>((size_t)opt.max_ctx * 32);
  rope_yarn = dalloc<float2>((size_t)opt.max_ctx * 32);
  attn::rope_table_build(rope_plain, opt.max_ctx, false, st);
  attn::rope_table_build(rope_yarn, opt.max_ctx, true, st);
  kstride = std::max(opt.max_ctx, kPoolBlocks * 8);
  kstride = (kstride + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;

  x = dalloc<bf16>((size_t)R * kHcDim);
  mid = dalloc<bf16>((size_t)R * kHcDim);
  y = dalloc<bf16>((size_t)R * kDim);
  yraw = dalloc<bf16>((size_t)R * kDim);
  sub = dalloc<bf16>((size_t)R * kDim);
  part = dalloc<bf16>((size_t)R * kDim);
  qa = dalloc<bf16>((size_t)R * kQLora);
  kvx = dalloc<bf16>((size_t)R * kHead);
  q = dalloc<bf16>((size_t)R * kQ);
  iqpre = dalloc<bf16>((size_t)R * kIdxQ);
  o = dalloc<bf16>((size_t)R * kQ);
  hfin = dalloc<bf16>((size_t)R * kDim);
  for (auto& p : pm) p = dalloc<float>((size_t)R * kHc);
  a_pre = dalloc<float>((size_t)R * kHc);
  a_post = dalloc<float>((size_t)R * kHc);
  a_comb = dalloc<float>((size_t)R * kHc * kHc);
  f_post = dalloc<float>((size_t)R * kHc);
  f_comb = dalloc<float>((size_t)R * kHc * kHc);
  hc_chunks = dalloc<float>((size_t)attn::hc_chunks(0, kDim) * R * 25);
  amix = dalloc<float>((size_t)kRanks * R * ops::kMixStride);
  ckvf = dalloc<float>((size_t)R * kHead);
  cscf = dalloc<float>((size_t)R * kHead);
  wproj = dalloc<float>((size_t)R * kIdxHeads);
  dense_scratch = dalloc<uint32_t>(attn::index_dense_scratch() / sizeof(uint32_t));
  gl = dalloc<float>((size_t)R * kExperts);
  ridx = dalloc<int>((size_t)R * kTopK);
  rwts = dalloc<float>((size_t)R * kTopK);
  ymoe = dalloc<float>((size_t)R * kDim);
  logits = dalloc<float>((size_t)R * kVocabPart);
  lgath = dalloc<float>((size_t)kRanks * R * kVocabPart);
  po = dalloc<float>((size_t)R * kMaxSplits * kHeads * kHead);
  pml = dalloc<float>((size_t)R * kMaxSplits * kHeads * 2);
  yq = dalloc<uint8_t>((size_t)R * kDim);
  ys = dalloc<uint8_t>((size_t)R * kDim / 32);
  oq = dalloc<uint8_t>((size_t)R * kOPart);
  os = dalloc<uint8_t>((size_t)R * kOPart / 32);
  if (const char* e = getenv("DSGB10_DEC_FP4")) dec_fp4 = atoi(e);
  if (const char* e = getenv("DSGB10_DEC_GATE")) dec_gate = atoi(e);
  if (const char* e = getenv("DSGB10_WIDE_FP4")) wide_fp4 = atoi(e);
  if (const char* e = getenv("DSGB10_FP8X")) fp8x_on = atoi(e) != 0;
  if (const char* e = getenv("DSGB10_GATE_BF16X")) gate_bf16x_on = atoi(e) != 0;
  if (const char* e = getenv("DSGB10_FP8X_MAX_MIB")) {
    const long long mb = std::atoll(e);
    fp8x_max_bytes = mb > 0 ? ((size_t)mb << 20) : 0;
  }
  if (rank == 0 && dec_gate) std::printf("model: rank 0: DSGB10_DEC_GATE=%d (L2..L%d)\n", dec_gate, kLayers - 2);
  if (rank == 0 && dec_fp4)
    std::printf("model: rank 0: DSGB10_DEC_FP4=%d (sh=%d wob=%d woa=%d wqb=%d)\n", dec_fp4, (dec_fp4 & 1) != 0,
                (dec_fp4 & 2) != 0, (dec_fp4 & 4) != 0, (dec_fp4 & 8) != 0);
  if (rank == 0 && wide_fp4)
    std::printf("model: rank 0: DSGB10_WIDE_FP4=%d (wqb=%d wob=%d gate=%d sh=%d woa4=%d, skip=%d)\n", wide_fp4,
                (wide_fp4 & 1) != 0, (wide_fp4 & 2) != 0, (wide_fp4 & 4) != 0, (wide_fp4 & 8) != 0,
                (wide_fp4 & 16) != 0, wide_fp4_skip());
  const bool wide_woa_fp8_init = getenv("DSGB10_WIDE_WOA_FP8") && atoi(getenv("DSGB10_WIDE_WOA_FP8")) != 0;
  if ((dec_fp4 & 4) || (wide_fp4 & (2 | 16)) || wide_woa_fp8_init) {
    const size_t o8r = ((wide_fp4 & (2 | 16)) || wide_woa_fp8_init) ? (size_t)R : (size_t)kDecodeRows;
    o8q = dalloc<uint8_t>(o8r * kQ);
    o8s = dalloc<uint8_t>(o8r * (kQ / 32));
  }
  if (wide_fp4 & 8) {
    y4q = dalloc<uint8_t>((size_t)R * (kDim / 2));
    y4s = dalloc<uint8_t>((size_t)R * (kDim / 32));
  }
  pack = dalloc<uint8_t>(ops::attn_pack_bytes(R, 2));
  // the index scans' key buffers: one group of kDecodeRows rows (wide64 steps run the indexer in groups)
  keys = dalloc<uint16_t>((size_t)kDecodeRows * kstride);
  bkeys = dalloc<uint16_t>((size_t)kDecodeRows * kstride / 8);
  for (int i = 0; i < kIdxSlots; ++i) {
    topk[i] = dalloc<int>((size_t)R * kIdxTopk);
    topkey[i] = dalloc<uint16_t>((size_t)R * kIdxTopk);
  }
  pool = dalloc<int>((size_t)R * kPoolBlocks);
  poolkey = dalloc<uint16_t>((size_t)R * kPoolBlocks);
  moe_ws = dalloc<uint8_t>(dsk::moe_workspace_bytes());
  moe_pws = dalloc<uint8_t>(std::max(dsk::moe_prefill_workspace_bytes(kMaxRows, kExperts), dsk::moe_rows_workspace_bytes()));  // wide64: moe_prefill's (exact wide: moe_rows')
  in_h = halloc<ops::StepIn>(ops::kInSlots);
  in_d = dalloc<ops::StepIn>(1);
  tok_d = in_d->tokens;
  pos_d = in_d->pos;
  in_ctr = dalloc<uint32_t>(1);
  fb = dalloc<int32_t>(kMaxRows);
  out_h = halloc<ops::SampleOut>(ops::kOutSlots);
  ctl_h = halloc<uint64_t>(4);
  ctl_h[0] = ctl_h[1] = ctl_h[2] = ctl_h[3] = 0;
  samp_ctr = dalloc<uint32_t>(1);
  dsml_state = dalloc<int32_t>(4 * kMaxUnits);
  CUDA_CHECK(cudaMemset(dsml_state, 0xff, (size_t)4 * kMaxUnits * sizeof(int32_t)));
  for (auto& e : ev_beg) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_end) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_pf) CUDA_CHECK(cudaEventCreate(&e));
  for (auto& e : ev_mark) CUDA_CHECK(cudaEventCreate(&e));

  for (int e = 0; e < 2; ++e) {
    e_send[e] = halloc<uint8_t>(kEngramSegMax);
    e_off[e] = halloc<uint32_t>((size_t)R * kEngramCols);
  }
  e_done = halloc<uint64_t>(2);
  e_gath = dalloc<uint8_t>(kRanks * kEngramSegMax);
  e_xq = dalloc<uint8_t>((size_t)R * kEngramK);
  e_xs = dalloc<uint8_t>((size_t)R * kEngramK / 32);
  e_kv = dalloc<bf16>((size_t)R * kEngramN);
  e_part = dalloc<uint8_t>((size_t)R * kEngramPartBytes);
  e_pgath = dalloc<uint8_t>((size_t)kRanks * R * kEngramPartBytes);
  ids.resize((size_t)R * 2 * kEngramCols);

  inj_h = halloc<uint8_t>((size_t)R * (kHcDim * 2 + kHc * 4));
  inj_g = dalloc<uint8_t>((size_t)kRanks * R * (kHcDim * 2 + kHc * 4));
  CUDA_CHECK(cudaStreamSynchronize(st));
}

Model::Impl::~Impl() {
  for (uint8_t* p : fp8x_allocs)
    if (p) cudaFree(p);
  fp8x_allocs.clear();
  glp_release(this);
  loop::free_state(loop_st);
  for (int i = 0; i < loop::kCoreLayers; ++i) {
    if (loop_ring_kv0[i]) cudaFree(loop_ring_kv0[i]);
    if (loop_ring_sc0[i]) cudaFree(loop_ring_sc0[i]);
  }
  for (auto& g : graphs) cudaGraphExecDestroy(g.second);
  for (auto& e : ev_pipe) if (e) cudaEventDestroy(e);
  cudaStreamDestroy(sa);
  cudaStreamDestroy(sb);
  if (hang_tag_h) cudaFreeHost(hang_tag_h);
}

void Model::Impl::dump(Sink* sink, int L, const char* name, int pos0, int R, const void* dev, size_t row_bytes) {
  sync();
  dump_buf.resize(R * row_bytes);
  CUDA_CHECK(cudaMemcpy(dump_buf.data(), dev, R * row_bytes, cudaMemcpyDeviceToHost));
  sink->tensor(L, name, pos0, R, dump_buf.data(), row_bytes);
}

// golden injection: rank 0's Sink::fill, all-gathered so every rank takes the same rows
void Model::Impl::inject(Sink* sink, int L, const char* name, int pos0, int R, void* dev, size_t row_bytes) {
  sync();
  if (rank == 0) sink->fill(L, name, pos0, R, inj_h, row_bytes);
  comm::allgather(ch, inj_h, inj_g, (size_t)R * row_bytes, st);
  CUDA_CHECK(cudaMemcpyAsync(dev, inj_g, (size_t)R * row_bytes, cudaMemcpyDeviceToDevice, st));
}

// ---- weights ----------------------------------------------------------------------------------

bool Model::Impl::try_fp8x_encode(const uint8_t* W8, int N, int K, const uint8_t** X_out, size_t* bytes_out) {
  if (!fp8x_on || !W8 || !X_out || *X_out) return false;
  if (N <= 0 || K <= 0 || (N & 7) || (K & 63)) return false;
  if (fp8x_used_bytes >= fp8x_max_bytes) return false;
  const size_t raw_bytes = (size_t)N * (size_t)K;
  size_t coded_bytes = 0;
  int raw_tiles = 0;
  uint8_t* X = dsk::fp8x_encode(W8, N, K, &coded_bytes, &raw_tiles, st);
  const uint64_t bad = dsk::fp8x_check(X, W8, N, K, st);
  if (bad != 0)
    die("model: DSGB10_FP8X fp8x_check failed (%llu bad 16B segments on %dx%d)", (unsigned long long)bad, N, K);
  if (coded_bytes >= raw_bytes || fp8x_used_bytes + coded_bytes > fp8x_max_bytes) {
    CUDA_CHECK(cudaFree(X));
    return false;
  }
  *X_out = X;
  if (bytes_out) *bytes_out = coded_bytes;
  fp8x_allocs.push_back(X);
  ++fp8x_coded_cnt;
  fp8x_raw_total += raw_bytes;
  fp8x_coded_total += coded_bytes;
  fp8x_used_bytes += coded_bytes;
  return true;
}

void Model::Impl::bind(dsw::WeightFile& wf, comm::Ring& ring) {
  this->ring = &ring;
  ch = ring.dev();
  auto need = [&](const std::string& n, dsw::DType t, std::initializer_list<int64_t> shape) -> uint8_t* {
    const dsw::DeviceTensor& d = wf[n];
    if (d.dtype != t || d.ndim != (int)shape.size())
      die("weights: %s has dtype %s ndim %d", n.c_str(), dsw::dtype_name(d.dtype), d.ndim);
    int i = 0;
    for (int64_t s : shape) {
      if (s >= 0 && d.shape[i] != s)
        die("weights: %s dim %d is %lld, expected %lld", n.c_str(), i, (long long)d.shape[i], (long long)s);
      ++i;
    }
    return static_cast<uint8_t*>(d.data);
  };
  using dsw::DType;
  using dsw::Layout;
  // The kernels read tiled layouts (engine/kernels/README.md); a file from before version 2 (or a tensor
  // the converter leaves natural, e.g. Engram's wkv) is re-laid here.
  auto grow = [&](size_t bytes) {
    if (bytes <= scratch_bytes) return;
    sync();
    if (scratch) CUDA_CHECK(cudaFree(scratch));
    scratch = dalloc<uint8_t>(bytes);
    scratch_bytes = bytes;
  };
  auto layout = [&](const std::string& n) { return wf[n].layout; };
  auto tile8 = [&](const std::string& n, uint8_t* p, int N, int Kb, Layout want) {
    const Layout l = layout(n);
    if (l == want) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected %s", n.c_str(), dsw::layout_name(l), dsw::layout_name(want));
    grow((size_t)N * Kb);
    dsk::tile_fp8(p, scratch, N, Kb, st);
    CUDA_CHECK(cudaMemcpyAsync(p, scratch, (size_t)N * Kb, cudaMemcpyDeviceToDevice, st));
  };
  auto tile4 = [&](const std::string& n, uint8_t* w, uint8_t* s, int N, int K) {
    const Layout l = layout(n + ".weight");
    if (l != layout(n + ".scale")) die("weights: %s values and scales differ in layout", n.c_str());
    if (l == Layout::L3) return;
    if (l != Layout::Natural) die("weights: %s is %s, expected L3", n.c_str(), dsw::layout_name(l));
    const size_t wb = (size_t)N * K / 2, sb = (size_t)N * K / 32;
    grow(wb + sb);
    dsk::tile_fp4(w, s, scratch, scratch + wb, N, K, st);
    CUDA_CHECK(cudaMemcpyAsync(w, scratch, wb, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(s, scratch + wb, sb, cudaMemcpyDeviceToDevice, st));
  };

  embed = reinterpret_cast<const bf16*>(need("embed.weight", DType::BF16, {kVocab, kDim}));
  norm_w = reinterpret_cast<const bf16*>(need("norm.weight", DType::BF16, {kDim}));
  {
    uint8_t* h = need("head.weight", DType::BF16, {kVocabPart, kDim});
    tile8("head.weight", h, kVocabPart, kDim * 2, Layout::L2);
    head = h;
  }
  float* hc_local = nullptr;
  double code_share = 0;  // the experts' scale codes: the share of 32-scale groups coded, summed over layers
  size_t code_bytes = 0;
  for (int L = opt.first_layer; L < opt.n_layers; ++L) {
    LayerW& w = lw[L];
    const std::string p = "layers." + std::to_string(L) + ".";
    auto f8 = [&](const std::string& n, int N, int K, const uint8_t** W, const uint8_t** S) {
      uint8_t* wp = need(p + n + ".weight", DType::F8_E4M3, {N, K});
      *S = need(p + n + ".scale", DType::F8_E8M0, {(N + 31) / 32, K / 32});
      tile8(p + n + ".weight", wp, N, K, Layout::L1);
      *W = wp;
    };
    f8("attn.wq_a", kQaPart, kDim, &w.wqa, &w.sqa);
    f8("attn.wkv", kKvPart, kDim, &w.wkv, &w.skv);
    f8("attn.wq_b", kQ, kQLora, &w.wqb, &w.sqb);
    f8("attn.wo_a", kOPart, kWoaK, &w.woa, &w.soa);
    f8("attn.wo_b", kDim, kOPart, &w.wob, &w.sob);
    w.q_norm = reinterpret_cast<const bf16*>(need(p + "attn.q_norm.weight", DType::BF16, {kQLora}));
    w.kv_norm = reinterpret_cast<const bf16*>(need(p + "attn.kv_norm.weight", DType::BF16, {kHead}));
    w.attn_norm = reinterpret_cast<const bf16*>(need(p + "attn_norm.weight", DType::BF16, {kDim}));
    w.ffn_norm = reinterpret_cast<const bf16*>(need(p + "ffn_norm.weight", DType::BF16, {kDim}));
    w.sink = reinterpret_cast<const float*>(need(p + "attn.attn_sink", DType::F32, {kHeads}));
    if (kv_src(L)) {
      // version 1 holds the whole compressor on every rank; this rank projects rows [128r, +128)
      const std::string c = p + "attn.compressor.";
      const dsw::DeviceTensor& t = wf[c + "wkv.weight"];
      const int64_t rows = t.shape[0];
      if (rows != kHead && rows != kCompPart) die("weights: %swkv.weight has %lld rows", c.c_str(), (long long)rows);
      const size_t off = rows == kHead ? (size_t)kCompPart * rank * kDim : 0;
      w.c_wkv = reinterpret_cast<const bf16*>(need(c + "wkv.weight", DType::BF16, {rows, kDim})) + off;
      if (ratio_of(L) > 1)
        w.c_wgate = reinterpret_cast<const bf16*>(need(c + "wgate.weight", DType::BF16, {rows, kDim})) + off;
      w.c_norm = reinterpret_cast<const bf16*>(need(c + "norm.weight", DType::BF16, {kHead}));
      w.c_wk = reinterpret_cast<const bf16*>(need(p + "attn.indexer.wk.weight", DType::BF16, {kIdxDim, kHead}));
      w.c_knorm = reinterpret_cast<const bf16*>(need(p + "attn.indexer.k_norm.weight", DType::BF16, {kIdxDim}));
    }
    if (idx_src(L)) {
      f8("attn.indexer.wq_b", kIdxQ, kQLora, &w.ix_wqb, &w.ix_sqb);
      w.ix_wproj = reinterpret_cast<const bf16*>(need(p + "attn.indexer.weights_proj.weight", DType::BF16, {kIdxHeads, kDim}));
    }
    const int fp4_skip = getenv("DSGB10_DEC_FP4_SKIP") ? atoi(getenv("DSGB10_DEC_FP4_SKIP")) : 0;
    const bool fp4_layer = (L >= fp4_skip) && (fp4_skip < 2 || L < kLayers - 1);
    const bool wfp4_layer = wide_fp4_layer(L);
    {
      // replicated: all 384 router logits on every rank cost 2.9 MB more reads per layer than this
      // rank's 96 rows, less than their all-gather on the critical path (the tiles of 8 rows concatenate)
      uint8_t* g = need(p + "ffn.gate.weight", DType::BF16, {kGatePart, kDim});
      tile8(p + "ffn.gate.weight", g, kGatePart, kDim * 2, Layout::L2);
      w.gate = dalloc<uint8_t>((size_t)kExperts * kDim * 2);
      comm::allgather(ch, g, w.gate, (size_t)kGatePart * kDim * 2, st);
      if ((dec_gate == 1 && L >= 2 && L < kLayers - 1) || ((wide_fp4 & 4) && wfp4_layer)) {
        w.gate_8 = dalloc<uint8_t>((size_t)kExperts * kDim);
        w.gate_8s = dalloc<uint8_t>((size_t)(kExperts / 32) * (kDim / 32));
        dsk::quant_bf16_l2_to_fp8_l1(w.gate, w.gate_8, w.gate_8s, kExperts, kDim, st);
      }
      w.gate_bias = reinterpret_cast<const float*>(need(p + "ffn.gate.bias", DType::F32, {kExperts}));
      if (const dsw::DeviceTensor* vl = wf.find(p + "ffn.gate.bias_vl"))  // vision (prefill of image spans only)
        if (vl->dtype == DType::F32 && vl->ndim == 1 && vl->shape[0] == kExperts)
          w.gate_bias_vl = reinterpret_cast<const float*>(vl->data);
    }
    {
      dsk::MoeWeights& m = w.moe;
      const std::string e = p + "ffn.experts.";
      uint8_t* w1 = need(e + "w1.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* s1 = need(e + "w1.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w3 = need(e + "w3.weight", DType::E2M1X2, {kExperts, kInterPart, kDim / 2});
      uint8_t* s3 = need(e + "w3.scale", DType::F8_E8M0, {kExperts, kInterPart, kDim / 32});
      uint8_t* w2 = need(e + "w2.weight", DType::E2M1X2, {kExperts, kDim, kInterPart / 2});
      uint8_t* s2 = need(e + "w2.scale", DType::F8_E8M0, {kExperts, kDim, kInterPart / 32});
      tile4(e + "w1", w1, s1, kExperts * kInterPart, kDim);
      tile4(e + "w3", w3, s3, kExperts * kInterPart, kDim);
      tile4(e + "w2", w2, s2, kExperts * kDim, kInterPart);
      m.w1 = w1, m.s1 = s1, m.w3 = w3, m.s3 = s3, m.w2 = w2, m.s2 = s2;
      // the scales' 1-bit codes (dsk::scale_code), which the decode and prefill MoE kernels read; the codes'
      // raw groups read the scales themselves, which stay
      const size_t n13 = dsk::scale_code_words(kExperts, kInterPart, kDim / 32);
      const size_t n2 = dsk::scale_code_words(kExperts, kDim, kInterPart / 32);
      uint32_t* code = dalloc<uint32_t>(2 * n13 + n2);
      int b1, b3, b2;
      code_share += dsk::scale_code(s1, kExperts, kInterPart, kDim / 32, code, &b1, st) / 3;  // as many groups each
      code_share += dsk::scale_code(s3, kExperts, kInterPart, kDim / 32, code + n13, &b3, st) / 3;
      code_share += dsk::scale_code(s2, kExperts, kDim, kInterPart / 32, code + 2 * n13, &b2, st) / 3;
      m.c1 = {code, (uint32_t)b1 * 0x01010101u};
      m.c3 = {code + n13, (uint32_t)b3 * 0x01010101u};
      m.c2 = {code + 2 * n13, (uint32_t)b2 * 0x01010101u};
      code_bytes += (2 * n13 + n2) * 4;
      f8("ffn.shared_experts.w1", kInterPart, kDim, &m.sh_w1, &m.sh_s1);
      f8("ffn.shared_experts.w3", kInterPart, kDim, &m.sh_w3, &m.sh_s3);
      f8("ffn.shared_experts.w2", kDim, kInterPart, &m.sh_w2, &m.sh_s2);
      auto mk_fp4 = [&](const uint8_t* W8, const uint8_t* S8, int N, int K, const uint8_t** W4, const uint8_t** S4) {
        uint8_t* qw = dalloc<uint8_t>((size_t)N * K / 2);
        uint8_t* qs = dalloc<uint8_t>((size_t)N * K / 32);
        dsk::quant_fp8_to_mxf4_l3(W8, S8, qw, qs, N, K, st);
        *W4 = qw;
        *S4 = qs;
      };
      if ((fp4_layer && (dec_fp4 & 1)) || (wfp4_layer && (wide_fp4 & 8))) {
        mk_fp4(m.sh_w1, m.sh_s1, kInterPart, kDim, &m.sh_w1_4, &m.sh_s1_4);
        mk_fp4(m.sh_w3, m.sh_s3, kInterPart, kDim, &m.sh_w3_4, &m.sh_s3_4);
        mk_fp4(m.sh_w2, m.sh_s2, kDim, kInterPart, &m.sh_w2_4, &m.sh_s2_4);
        const size_t sn13 = dsk::scale_code_words(1, kInterPart, kDim / 32);
        const size_t sn2 = dsk::scale_code_words(1, kDim, kInterPart / 32);
        uint32_t* scode = dalloc<uint32_t>(2 * sn13 + sn2);
        int sb1, sb3, sb2;
        dsk::scale_code(m.sh_s1_4, 1, kInterPart, kDim / 32, scode, &sb1, st);
        dsk::scale_code(m.sh_s3_4, 1, kInterPart, kDim / 32, scode + sn13, &sb3, st);
        dsk::scale_code(m.sh_s2_4, 1, kDim, kInterPart / 32, scode + 2 * sn13, &sb2, st);
        m.sh_c1 = {scode, (uint32_t)sb1 * 0x01010101u};
        m.sh_c3 = {scode + sn13, (uint32_t)sb3 * 0x01010101u};
        m.sh_c2 = {scode + 2 * sn13, (uint32_t)sb2 * 0x01010101u};
      }
      if ((fp4_layer && (dec_fp4 & 2)) || (wfp4_layer && (wide_fp4 & (2 | 16))))
        mk_fp4(w.wob, w.sob, kDim, kOPart, &w.wob_4, &w.sob_4);
      if ((fp4_layer && (dec_fp4 & 4)) || (wfp4_layer && (wide_fp4 & 16)))
        mk_fp4(w.woa, w.soa, kOPart, kWoaK, &w.woa_4, &w.soa_4);
      if ((fp4_layer && (dec_fp4 & 8)) || (wfp4_layer && (wide_fp4 & 1)))
        mk_fp4(w.wqb, w.sqb, kQ, kQLora, &w.wqb_4, &w.sqb_4);
    }
    // mHC: version 1 splits hc_fn by rows (6 of 24), version 2 by columns (rank r: [5120r, +5120));
    // either way every rank gets the whole projection.
    for (int h = 0; h < 2; ++h) {
      const std::string n = p + (h ? "hc_ffn_" : "hc_attn_");
      const dsw::DeviceTensor& t = wf[n + "fn"];
      const bool by_rows = t.shape[0] == kMix / kRanks;
      const float* local = reinterpret_cast<const float*>(
          need(n + "fn", DType::F32, {by_rows ? kMix / kRanks : kMix, by_rows ? kHcDim : kDim}));
      w.hc_fn[h] = dalloc<float>((size_t)kMix * kHcDim);
      const size_t bytes = (size_t)kMix * kHcDim * 4 / kRanks;
      if (by_rows) {
        comm::allgather(ch, local, w.hc_fn[h], bytes, st);
      } else {
        if (!hc_local) hc_local = dalloc<float>((size_t)kMix * kHcDim);
        comm::allgather(ch, local, hc_local, bytes, st);
        for (int r = 0; r < kRanks; ++r)
          CUDA_CHECK(cudaMemcpy2DAsync(w.hc_fn[h] + (size_t)kDim * r, (size_t)kHcDim * 4, hc_local + (size_t)kMix * kDim * r,
                                       (size_t)kDim * 4, (size_t)kDim * 4, kMix, cudaMemcpyDeviceToDevice, st));
      }
      w.hc_base[h] = reinterpret_cast<const float*>(need(n + "base", DType::F32, {kMix}));
      w.hc_scale[h] = reinterpret_cast<const float*>(need(n + "scale", DType::F32, {3}));
    }
    if (engram_layer(L)) {
      uint8_t* ew = need(p + "engram.wkv.weight", DType::F8_E4M3, {kEngramN, kEngramK});
      w.e_skv = need(p + "engram.wkv.scale", DType::F8_E8M0, {kEngramN / 32, kEngramK / 32});
      tile8(p + "engram.wkv.weight", ew, kEngramN, kEngramK, Layout::L1);
      w.e_wkv = ew;
      const bf16* qw = reinterpret_cast<const bf16*>(need(p + "engram.q_weight", DType::BF16, {kHc, kDim}));
      const bf16* kw = reinterpret_cast<const bf16*>(need(p + "engram.k_weight", DType::BF16, {kHc, kDim}));
      w.e_w = dalloc<float>((size_t)kHc * kDim);
      ops::mul_bf16(qw, kw, w.e_w, kHc * kDim, st);
    }
  }
  sync();
  if (scratch) CUDA_CHECK(cudaFree(scratch));
  scratch = nullptr;
  scratch_bytes = 0;
  if (hc_local) CUDA_CHECK(cudaFree(hc_local));
  if (opt.n_layers > opt.first_layer)
    std::printf("moe: the experts' scale codes, %.1f MiB: %.2f %% of their 32-scale groups coded\n", code_bytes / 1048576.0,
                100 * code_share / (opt.n_layers - opt.first_layer));
  if (const char* ld = getenv("DSGB10_LOOP_ADAPTER")) {
    if (*ld && loop::load(loop_st, ld, rank, kRanks)) {
      loop::ensure_scratch(loop_st, std::max(std::max(opt.prefill_rows, 8192) + 16, kMaxRows));
      for (int i = 0; i < loop::kCoreLayers; ++i) {
        loop_ring_kv0[i] = dalloc<uint8_t>(nunits * kRingKvBytes);
        loop_ring_sc0[i] = dalloc<uint8_t>(nunits * kRingScBytes);
        CUDA_CHECK(cudaMemset(loop_ring_kv0[i], 0, nunits * kRingKvBytes));
        CUDA_CHECK(cudaMemset(loop_ring_sc0[i], 0, nunits * kRingScBytes));
        loop_ring_kv[i] = loop_ring_kv0[i] + cur_unit * kRingKvBytes;
        loop_ring_sc[i] = loop_ring_sc0[i] + cur_unit * kRingScBytes;
      }
    }
  }
  // DSGB10_FP8X=1: bit-exact lossless FP8X compression for eligible still-FP8 decode dense weights.
  // Priority pass 1: L=0, 1, 39 dense layers; pass 2: remaining still-FP8 layers (e.g. Pure-FP8 DEC_FP4=0
  // mode, gate_8, ix_wqb, wqa/wkv, and loop shared expert), strictly capped by DSGB10_FP8X_MAX_MIB.
  if (fp8x_on) {
    size_t fv = 0, tv = 0;
    size_t safe_local = fp8x_max_bytes;
    if (cudaMemGetInfo(&fv, &tv) == cudaSuccess) {
      safe_local = fv > (1024ull << 20) ? (fv - (1024ull << 20)) : 0;
    } else {
      cudaGetLastError();
    }
    uint64_t mine_fp8x = safe_local, all_fp8x[kRanks];
    ring.allgather_host(&mine_fp8x, all_fp8x, sizeof(mine_fp8x));
    size_t safe_fp8x = (size_t)all_fp8x[0];
    for (int r = 1; r < kRanks; ++r) safe_fp8x = std::min(safe_fp8x, (size_t)all_fp8x[r]);
    if (fp8x_max_bytes > safe_fp8x) {
      if (rank == 0)
        std::printf("model: rank 0: DSGB10_FP8X_MAX_MIB clamped %.1f -> %.1f MiB (min safe VRAM across ranks, less 1 GiB)\n",
                    fp8x_max_bytes / 1048576.0, safe_fp8x / 1048576.0);
      fp8x_max_bytes = safe_fp8x;
    }
    const int fp4_skip = getenv("DSGB10_DEC_FP4_SKIP") ? atoi(getenv("DSGB10_DEC_FP4_SKIP")) : 0;
    auto fp4_layer_at = [&](int L) { return (L >= fp4_skip) && (fp4_skip < 2 || L < kLayers - 1); };
    auto code_layer_core = [&](int L) {
      LayerW& w = lw[L];
      const bool fp4_layer = fp4_layer_at(L);
      if (!(fp4_layer && (dec_fp4 & 8)) || !w.wqb_4) try_fp8x_encode(w.wqb, kQ, kQLora, &w.wqb_x, &w.wqb_x_bytes);
      if (!(fp4_layer && (dec_fp4 & 2)) || !w.wob_4) try_fp8x_encode(w.wob, kDim, kOPart, &w.wob_x, &w.wob_x_bytes);
      if (idx_src(L)) try_fp8x_encode(w.ix_wqb, kIdxQ, kQLora, &w.ix_wqb_x, &w.ix_wqb_x_bytes);
    };
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      if (L == 0 || L == 1 || L == kLayers - 1) code_layer_core(L);
    }
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      code_layer_core(L);
      LayerW& w = lw[L];
      if (dec_gate == 1 && w.gate_8) try_fp8x_encode(w.gate_8, kExperts, kDim, &w.gate_8x, &w.gate_8x_bytes);
      if (engram_layer(L) && w.e_wkv) try_fp8x_encode(w.e_wkv, kEngramN, kEngramK, &w.e_wkv_x, &w.e_wkv_x_bytes);
    }
    const bool skip_qa = !(getenv("DSGB10_FP8X_SKIP_QA") && atoi(getenv("DSGB10_FP8X_SKIP_QA")) == 0);
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      LayerW& w = lw[L];
      if (!skip_qa) {
        try_fp8x_encode(w.wqa, kQaPart, kDim, &w.wqa_x, &w.wqa_x_bytes);
        try_fp8x_encode(w.wkv, kKvPart, kDim, &w.wkv_x, &w.wkv_x_bytes);
      }
      if (loop_st.loaded) {
        try_fp8x_encode(w.moe.sh_w1, kInterPart, kDim, &w.sh_w1x, &w.sh_w1x_bytes);
        try_fp8x_encode(w.moe.sh_w3, kInterPart, kDim, &w.sh_w3x, &w.sh_w3x_bytes);
        try_fp8x_encode(w.moe.sh_w2, kDim, kInterPart, &w.sh_w2x, &w.sh_w2x_bytes);
      }
    }
    if (rank == 0) {
      const double raw_mib = fp8x_raw_total / 1048576.0;
      const double coded_mib = fp8x_coded_total / 1048576.0;
      const double pct =
          fp8x_raw_total > 0 ? 100.0 * (double)(fp8x_raw_total - fp8x_coded_total) / (double)fp8x_raw_total : 0.0;
      std::printf("model: rank 0: DSGB10_FP8X=1: coded %d matrices (%.1f -> %.1f MiB, %.1f%% saved, 0 bit errors)\n",
                  fp8x_coded_cnt, raw_mib, coded_mib, pct);
    }
  }
  if (gate_bf16x_on && dec_gate == 0) {
    size_t g_raw = 0, g_coded = 0;
    int g_cnt = 0;
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      LayerW& w = lw[L];
      if (!w.gate) continue;
      size_t cb = 0;
      int raw_t = 0;
      uint8_t* gx = dsk::bf16x_encode(w.gate, kExperts, kDim, &cb, &raw_t, st);
      const uint64_t bad = dsk::bf16x_check(gx, w.gate, kExperts, kDim, st);
      if (bad != 0) die("model: DSGB10_GATE_BF16X check failed on L=%d (%llu bad)", L, (unsigned long long)bad);
      const size_t rb = (size_t)kExperts * kDim * 2;
      if (cb < rb) {
        w.gate_bf16x = gx;
        w.gate_bf16x_bytes = cb;
        fp8x_allocs.push_back(gx);
        g_raw += rb;
        g_coded += cb;
        ++g_cnt;
      } else {
        CUDA_CHECK(cudaFree(gx));
      }
    }
    if (rank == 0 && g_cnt > 0) {
      std::printf("model: rank 0: DSGB10_GATE_BF16X=1: coded %d gate matrices (%.1f -> %.1f MiB, %.1f%% saved, 0 bit errors)\n",
                  g_cnt, g_raw / 1048576.0, g_coded / 1048576.0, 100.0 * (double)(g_raw - g_coded) / (double)g_raw);
    }
  }
  bound = true;
}

// The head's coding: made beside the head, decoded and compared with it in full, then copied over it (the
// weight file's arena cannot give back the rest of the slot). Every reader moves at once: the head GEMVs
// here and in prefill.cu by head_coded, DSpark's bf16 head by spec_head_coded (its FP8 copy, made in bind_spec, is
// not touched). No step graph may hold the raw head's GEMV yet.
size_t Model::Impl::code_head(int* raw_tiles) {
  if (!bound || head_coded) die("model: code_head before bind, or twice");
  if (!graphs.empty()) die("model: code_head after a step was captured");
  sync();
  size_t bytes = 0;
  int raw = 0;
  uint8_t* x = dsk::bf16x_encode(head, kVocabPart, kDim, &bytes, &raw, st);
  if (const uint64_t bad = dsk::bf16x_check(x, head, kVocabPart, kDim, st))
    die("model: the coded head decodes wrong in %llu places", (unsigned long long)bad);
  if (raw_tiles) *raw_tiles = raw;
  if (bytes < (size_t)kVocabPart * kDim * 2) {
    CUDA_CHECK(cudaMemcpyAsync(const_cast<uint8_t*>(head), x, bytes, cudaMemcpyDeviceToDevice, st));
    head_coded = true;
  }
  sync();
  CUDA_CHECK(cudaFree(x));
  if (head_coded && spec) spec_head_coded();
  return head_coded ? bytes : 0;
}

// ---- session slots ----------------------------------------------------------------------------

void Model::Impl::use_slot(int s) {
  if (s < 0 || s >= nslots) die("model: slot %d of %d", s, nslots);
  const int u = unit_of[s];
  if (u != cur_unit) hist.swap(hists[cur_unit]), hist.swap(hists[u]);  // Engram's history: slot s's
  cur_slot = s, cur_unit = u;
  ++hist_gen;
  if (pf) pf->e_pos0[0] = pf->e_pos0[1] = -1;
  for (int L = 0; L < kLayers; ++L) ring_kv[L] = ring_kv0[L] + u * kRingKvBytes, ring_sc[L] = ring_sc0[L] + u * kRingScBytes;
  if (loop_st.loaded)
    for (int i = 0; i < loop::kCoreLayers; ++i)
      loop_ring_kv[i] = loop_ring_kv0[i] + u * kRingKvBytes, loop_ring_sc[i] = loop_ring_sc0[i] + u * kRingScBytes;
  for (int k = 0; k < kKvSlots; ++k) kvs[k] = kvs0[k].at(u);
  spec_use_slot(u);  // the draft module's windows, once bound
}

attn::Window Model::Impl::step_win(int L) const {
  const bool lp1 = loop_pass >= 1 && L >= loop::kCoreStart && L < loop::kCoreEnd && loop_ring_kv0[L - loop::kCoreStart];
  attn::Window w{lp1 ? loop_ring_kv0[L - loop::kCoreStart] : ring_kv0[L],
                 lp1 ? loop_ring_sc0[L - loop::kCoreStart] : ring_sc0[L]};
  if (nunits > 1) w.slot = in_d->slot, w.kv_stride = kRingKvBytes, w.sc_stride = kRingScBytes;
  return w;
}

attn::Compressed Model::Impl::step_ckv(int k) const {
  attn::Compressed c = kvs0[k].compressed();
  if (nunits > 1) c.slot = in_d->slot, c.kv_stride = kvs0[k].ckv_stride(), c.sc_stride = kvs0[k].csc_stride();
  return c;
}

attn::IndexKeys Model::Impl::step_keys(int k) const {
  attn::IndexKeys ik = kvs0[k].keys();
  if (nunits > 1) ik.slot = in_d->slot, ik.k_stride = kvs0[k].ik_stride(), ik.sc_stride = kvs0[k].iksc_stride();
  return ik;
}

attn::CompressorCarry Model::Impl::step_carry(int k) const {
  attn::CompressorCarry c{kvs0[k].carry_kv, kvs0[k].carry_sc};
  if (nunits > 1) c.slot = in_d->slot, c.stride = KvSrc::kCarryStride;
  return c;
}

// ---- Engram -----------------------------------------------------------------------------------

// Host side, once a step's tokens are known: hash the rows' n-grams and ask the store for this rank's
// records of both Engram layers (completion seqs seq[0], seq[1]); the GPU waits for them only when it
// reaches layer 1 / 14.
void Model::Impl::engram_prepare(int pos0, int R, const uint64_t seq[2]) {
  engram::hash_positions(*emap, hist.data(), nullptr, pos0, R, ids.data());
  engram_submit(R, seq);
}

void Model::Impl::engram_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot, const uint64_t seq[2],
                              int pad_to) {
  for (int r = 0; r < R; ++r) {
    std::vector<int32_t>& h = hist_of(slot[r]);
    if ((int)h.size() < pos[r]) die("model: slot %d's history ends at %zu, a row at %d", slot[r], h.size(), pos[r]);
    h.resize(pos[r]);
    h.push_back(tok[r]);
  }
  ++hist_gen;
  for (int r0 = 0, r1; r0 < R; r0 = r1) {  // a session's rows: consecutive positions of one slot
    for (r1 = r0 + 1; r1 < R && slot[r1] == slot[r0] && pos[r1] == pos[r1 - 1] + 1;) ++r1;
    engram::hash_positions(*emap, hist_of(slot[r0]).data(), nullptr, pos[r0], r1 - r0,
                           ids.data() + (size_t)r0 * 2 * kEngramCols);
  }
  // wide64: a wide bucket's pad rows look up row R - 1's n-grams again, so that the gathered segments and offsets
  // are the bucket's (the captured body's engram_seg) and the pad rows compute row R - 1's values
  for (int r = R; r < pad_to; ++r)
    std::copy(ids.begin() + (size_t)(R - 1) * 2 * kEngramCols, ids.begin() + (size_t)R * 2 * kEngramCols,
              ids.begin() + (size_t)r * 2 * kEngramCols);
  engram_submit(std::max(R, pad_to), seq);
}

void Model::Impl::engram_submit(int R, const uint64_t seq[2]) {
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, ids.data(), R);
    for (int i = 0; i < R * kEngramCols; ++i)
      e_off[e][i] = (uint32_t)(cm.owner[i] * engram_seg(R) + (size_t)cm.index[i] * kEngramRow);
    engram::Request rq;
    rq.layer = e;
    rq.ids = ids.data();
    rq.n_pos = R;
    rq.out = e_send[e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&e_done[e]);
    rq.seq = seq[e];
    store->submit(rq);
  }
}

void Model::Impl::engram_apply(int L, int R) {
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  ops::wait_seq(&e_done[e], &in_d->e_wait[e], st);
  comm::allgather(ch, e_send[e], e_gath, engram_seg(R), st);
  ops::engram_pack(e_gath, e_off[e], R, e_xq, e_xs, st);
  const int eg = R > kDecodeRows ? ((wide_exact(R) & 16) ? kDecodeRows : 0) : R > dsk::kLowRows && (r16_exact() & 16) ? dsk::kLowRows : 0;
  if (eg && R > kDecodeRows && (wide_exact(R) & 64)) {  // exact wide: the decode GEMV's sums, one read of the weights
    for (int r0 = 0; r0 < R; r0 += kWideRgChunk) {
      const int m = std::min(kWideRgChunk, R - r0);
      const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv + (size_t)r0 * kEngramN, kEngramN};
      dsk::gemv_fp8_rows(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), m, &es, 1, kEngramK, c8k,
                         st);
    }
  } else if (eg) {  // exact: the decode GEMV in groups
    for (int r0 = 0; r0 < R; r0 += eg) {
      const int mr = std::min(eg, R - r0);
      if (w.e_wkv_x)
        dsk::gemv_fp8x_bf16(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), mr,
                            w.e_wkv_x, w.e_skv, kEngramN, kEngramK, e_kv + (size_t)r0 * kEngramN, c8k, st);
      else
        dsk::gemv_fp8(e_xq + (size_t)r0 * kEngramK, e_xs + (size_t)r0 * (kEngramK / 32), mr,
                      w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv + (size_t)r0 * kEngramN, c8k, st);
    }
  } else if (R > kDecodeRows) {  // wide64
    const dsk::Fp8Seg es{w.e_wkv, w.e_skv, e_kv, kEngramN};
    dsk::gemm_fp8_p(e_xq, e_xs, R, &es, 1, kEngramK, st);
  } else if (w.e_wkv_x) {
    dsk::gemv_fp8x_bf16(e_xq, e_xs, R, w.e_wkv_x, w.e_skv, kEngramN, kEngramK, e_kv, c8k, st);
  } else {
    dsk::gemv_fp8(e_xq, e_xs, R, w.e_wkv, w.e_skv, kEngramN, kEngramK, e_kv, c8k, st);
  }
  ops::engram_partial(x, e_kv, w.e_w, rank, R, e_part, st);
  comm::allgather(ch, e_part, e_pgath, (size_t)R * kEngramPartBytes, st);
  ops::engram_combine(x, e_pgath, R, x, st);
}

// ---- attention --------------------------------------------------------------------------------

// The index scores and top-k (layer 20: also the candidate pool) in one launch, from the indexer's
// wq_b output iqpre and head weights wproj (both made by attention()). Every rank scans everything: the
// dense scans with index_dense, the Reindex layers' (layer 20's pool) with index_dense_blocks.
// Wide steps (R > kDecodeRows) use the bit-exact single-launch SMEM wide kernels in indexer.cu
// (with Bug #11 guard: idx_pdl = (R <= kDecodeRows)).
void Model::Impl::indexer(int L, int R, int ctx) {
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const attn::IndexKeys ik = step_keys(kv_slot(kv_source(L)));
  const attn::IndexSel top{kIdxTopk, topk[slot], nullptr, kIdxTopk};
  const bool idx_pdl = (R <= kDecodeRows);
  if (reindex(L)) {
    attn::index_dense_blocks(U(iqpre), wproj, pos_d, rope_yarn, R, ratio, ik, pool, kPoolBlocks,
                             keys, kstride, top, dense_scratch, idx_pdl, st);
    return;
  }
  const attn::IndexSel ps = L == 20 ? attn::IndexSel{kPoolBlocks, pool, nullptr, kPoolBlocks}
                                    : attn::IndexSel{};
  attn::index_dense(U(iqpre), wproj, pos_d, rope_yarn, R, ratio, ik, ctx / ratio, keys, kstride, bkeys, kstride / 8, top, ps,
                    dense_scratch, idx_pdl, st);
}

// A sublayer's mixes, sinkhorn(hc_fn . stream), are needed only by its own hc_post (post, comb) and
// the next sublayer's collapse (pre), both in the all-reduce ending it: each rank projects its copy of
// the stream (columns [5120 rank, +5120)) on the side stream, and the partial sums are summed across
// the ranks there too, off the critical path: riding the attention's all-gather (ops::mix_ranks then
// makes the mixes), or by a small collective of their own during the FFN (ops::mix_allreduce: the FFN
// has no collective before its all-reduce).
void Model::Impl::project(const bf16* stream, int L, int h, int R) {
  fork(sa);
  attn::hc_project(U(stream), R, lw[L].hc_fn[h], kDim * rank, kDim * (rank + 1), hc_chunks, false, sa);
}

// On entry yraw holds hc_pre(x, pre_mix) before attn_norm (the previous FFN's allreduce_hc made it).
// The attention's mix partials ride its all-gather instead (allgather_attn_mix), which comes early enough
// for the mixes to be worked out on the side stream (ops::mix_ranks) before its all-reduce needs them.
void Model::Impl::attention(int L, int R, int ctx, bool dumps, bool sub_in, Sink* sink, int pos0) {
  const LayerW& w = lw[L];
  GlpState& gs = glp_of(this);
  project(x, L, 0, R);
  // attn_norm + wq_a + wkv of this rank in one launch (CTA 0 also writes the normed input y);
  // the compressor's slice, then all into the full rows by one fused all-gather
  const int ncomp = kv_src(L) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  bf16* pqa = reinterpret_cast<bf16*>(pack);
  bf16* pkv = pqa + (size_t)R * kQaPart;
  float* pck = reinterpret_cast<float*>(pkv + (size_t)R * kKvPart);
  float* pcs = pck + (size_t)R * kCompPart;
  const dsk::Fp8Seg seg[2] = {{w.wqa, w.sqa, pqa, kQaPart}, {w.wkv, w.skv, pkv, kKvPart}};
  const bool wide = R > kDecodeRows;  // wide64 (docs/wide64.md): the prefill GEMMs
  const int wx = wide ? wide_exact(R) : 0;
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  const loop::LayerLoRA* ll = active_loop_lora(L);
  // Wave 4B: y (BF16 normed attention input) is only read by dumps, compressor (ncomp), indexer (idx_src), or LoRA.
  // Skipping the dead BF16 store on the other 32/40 layers keeps yraw+yq inside 24 MB L2 (-1.69 ms/step at R=896, 0-bit diff).
  bf16* const ay = (dumps || ncomp || idx_src(L) || ll) ? y : nullptr;
  if (lx & 1) {  // exact: the fused kernels of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_norm(yraw + (size_t)r0 * kDim, w.attn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, 2, kDim, c8k, st,
                         y + (size_t)r0 * kDim);
    }
  } else if ((wx & 65) == 65) {  // exact wide: the 16-row GEMV's sums, one read of the weights
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kWideRgChunk) {
      const int m = std::min(kWideRgChunk, R - r0);
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart},
                                {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_rows(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, g, 2, kDim, c8k, st);
    }
  } else if (wx & 1) {  // exact: the 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqa, w.sqa, pqa + (size_t)r0 * kQaPart, kQaPart}, {w.wkv, w.skv, pkv + (size_t)r0 * kKvPart, kKvPart}};
      dsk::gemv_fp8_multi(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), std::min(kDecodeRows, R - r0), g, 2, kDim, c8k, st);
    }
  } else if (wide) {
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(yq, ys, R, seg, 2, kDim, st);
  } else if (w.wqa_x && w.wkv_x) {
    const dsk::Fp8xSeg xseg[2] = {{w.wqa_x, w.sqa, pqa, kQaPart}, {w.wkv_x, w.skv, pkv, kKvPart}};
    if (R > dsk::kLowRows && unfused16()) {
      dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
      dsk::gemv_fp8x_multi_bf16(yq, ys, R, xseg, 2, kDim, c8k, st);
    } else {
      dsk::gemv_fp8x_norm_bf16(yraw, w.attn_norm, kNormEps, R, xseg, 2, kDim, c8k, st, y);
    }
  } else if (R > dsk::kLowRows && unfused16()) {  // night: 9..16 rows: norm once, then the plain r16 GEMV (same bits)
    dsk::rmsnorm(yraw, w.attn_norm, R, kDim, kNormEps, ay, yq, ys, st, norm_nt(c8k, R));
    dsk::gemv_fp8_multi(yq, ys, R, seg, 2, kDim, c8k, st);  // c8k: the fused call's split-K, same bits
  } else {
    dsk::gemv_fp8_norm(yraw, w.attn_norm, kNormEps, R, seg, 2, kDim, c8k, st, y);
  }
  if (dumps) dump(sink, L, "attn_in", pos0, R, y, kDim * 2);
  if (ncomp) {  // this rank's 128 rows of the compressor's wkv (and wgate)
    if (wide && (!g_xbody || !(wx & 16))) {
      // Wave 10B: single-read BF16 GEMM over all R rows instead of 24x 16-row GEMV re-reads (100% lossless)
      dsk::gemm_bf16_rows_p(y, R, kDim, U(w.c_wkv), ncomp == 2 ? U(w.c_wgate) : nullptr, kCompPart,
                            ncomp * kCompPart, pck, ncomp == 2 ? pcs : nullptr, ratio_of(L) == 1, st);
    } else {
      const attn::CompressorWeights cw{ratio_of(L), U(w.c_wkv), U(w.c_wgate), nullptr, nullptr, nullptr};
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)  // attn's rows per call (wide64: groups)
        attn::compressor_project_rows(U(y) + (size_t)r0 * kDim, cw, 0, kCompPart, pck + (size_t)r0 * kCompPart,
                                      pcs + (size_t)r0 * kCompPart, std::min(kDecodeRows, R - r0), true, st);
    }
  }
  if (idx_src(L)) {  // the indexer's head weights need only y
    fork(sb);
    attn::gemv_bf16(U(y), R, kDim, U(w.ix_wproj), nullptr, kIdxHeads, kIdxHeads, wproj, nullptr, true, sb);
  }
  l2pf(2, L, R);
  join(sa);  // the mix partials
  tag_gpu(st, 1, 2);
  ops::allgather_attn_mix(ch, pack, R, ncomp, hc_chunks, attn::hc_chunks(0, kDim), qa, kvx, ckvf, cscf, amix, st);
  tag_gpu(st, 1, 3);
  fork(sa);
  tag_gpu(sa, 2, (uint32_t)L); tag_gpu(sa, 3, 1);
  ops::mix_ranks(amix, R, w.hc_scale[0], w.hc_base[0], a_pre, a_post, a_comb, sa);
  tag_gpu(sa, 3, 2);
  if (ll) {
    loop::lora_add_bf16(qa, y, ll->wq_a, loop_st.lora_mid, R, st);
    loop::lora_add_bf16(kvx, y, ll->wkv, loop_st.lora_mid, R, st);
  }
  // window KV and compressed KV on the side; q_norm + wq_b (+ the indexer's wq_b) in one launch
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win = step_win(L);
  fork(sb);
  attn::kv_write(U(kvx), U(w.kv_norm), pos_d, tab, win, nullptr, R, sb, R > kDecodeRows ? &in_d->rows : nullptr);
  if (ncomp) {
    const int k = kv_slot(L);
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    // the carry keeps a call's last 16 rows: wide64 steps emit in groups of kDecodeRows rows, in row order (a
    // session split between two groups is two calls, as two steps)
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      attn::CompressorCarry ca = step_carry(k);
      attn::Compressed cc = step_ckv(k);
      attn::IndexKeys ck = step_keys(k);
      if (ca.slot) ca.slot += r0;
      if (cc.slot) cc.slot += r0;
      if (ck.slot) ck.slot += r0;
      attn::compressor_emit(ckvf + (size_t)r0 * kHead, cscf + (size_t)r0 * kHead, pos_d + r0, std::min(kDecodeRows, R - r0),
                            cw, ca, rope_yarn, cc, ck, nullptr, 0, sb, R > kDecodeRows ? &in_d->rows : nullptr, r0);
    }
    if (mh_on && ncomp == 2 && R > kDecodeRows) spec_copy_save(k, R, sb);  // copy drafts (spec.h): for the carries
  }
  const dsk::Fp8Seg qseg[2] = {{w.wqb, w.sqb, q, kQ}, {w.ix_wqb, w.ix_sqb, iqpre, kIdxQ}};
  if (ll) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, o, oq, os, st, norm_nt(c8k, R));
    if (wide) {
      dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
    } else {
      if (w.wqb_x) dsk::gemv_fp8x_bf16(oq, os, R, w.wqb_x, w.sqb, kQ, kQLora, q, c8k, st);
      else dsk::gemv_fp8(oq, os, R, w.wqb, w.sqb, kQ, kQLora, q, c8k, st);
      if (idx_src(L)) {
        if (w.ix_wqb_x) dsk::gemv_fp8x_bf16(oq, os, R, w.ix_wqb_x, w.ix_sqb, kIdxQ, kQLora, iqpre, c8k, st);
        else dsk::gemv_fp8(oq, os, R, w.ix_wqb, w.ix_sqb, kIdxQ, kQLora, iqpre, c8k, st);
      }
    }
    loop::lora_add_bf16(q, o, ll->wq_b, loop_st.lora_mid, R, st);
  } else if (lx & 1) {
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_norm(qa + (size_t)r0 * kQLora, w.q_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), g, idx_src(L) ? 2 : 1,
                         kQLora, c8k, st);
    }
  } else if ((wx & 97) == 65) {  // exact wide (bit 32 = skip wq_b on R > 32 where prefill TC GEMM wins)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kWideRgChunk) {
      const int m = std::min(kWideRgChunk, R - r0);
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ},
                                {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_rows(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32), m, g, idx_src(L) ? 2 : 1, kQLora, c8k,
                         st);
    }
  } else if ((wx & 33) == 1) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const dsk::Fp8Seg g[2] = {{w.wqb, w.sqb, q + (size_t)r0 * kQ, kQ}, {w.ix_wqb, w.ix_sqb, iqpre + (size_t)r0 * kIdxQ, kIdxQ}};
      dsk::gemv_fp8_multi(oq + (size_t)r0 * kQLora, os + (size_t)r0 * (kQLora / 32), std::min(kDecodeRows, R - r0), g,
                          idx_src(L) ? 2 : 1, kQLora, c8k, st);
    }
  } else if (wide && (wide_fp4 & 1) && wide_fp4_layer(L) && w.wqb_4) {
    // Wave 10B: 1-read 160-thread RMSNorm(1280) fused directly with MXFP4-perm (and simultaneous FP8 on indexer layers)
    if (idx_src(L)) {
      uint8_t* q4 = reinterpret_cast<uint8_t*>(o);  // o [R][8192] bf16 is scratch before sparse_attn
      uint8_t* s4 = q4 + (((size_t)R * (kQLora / 2) + 255) & ~(size_t)255);
      dsk::rmsnorm_1280_mxf4(qa, w.q_norm, R, kNormEps, q4, s4, oq, os, st);
      const dsk::Fp8Seg iseg{w.ix_wqb, w.ix_sqb, iqpre, kIdxQ};
      dsk::gemm_fp8_p(oq, os, R, &iseg, 1, kQLora, st);
      dsk::gemm_mxf4_k64_p(q4, s4, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, st);
    } else {
      dsk::rmsnorm_1280_mxf4(qa, w.q_norm, R, kNormEps, oq, os, nullptr, nullptr, st);
      dsk::gemm_mxf4_k64_p(oq, os, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, st);
    }
  } else if (wide) {
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    dsk::gemm_fp8_p(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, st);
  } else if (R <= kDecodeRows && (dec_fp4 & 8) && w.wqb_4) {
    if (R <= dsk::kLowRows) {
      dsk::gemv_mxf4_norm(qa, w.q_norm, kNormEps, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, dsk::GemvCfg{1, 2, 5}, st,
                          idx_src(L) ? oq : nullptr, idx_src(L) ? os : nullptr);
    } else {
      dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
      dsk::gemv_mxf4(oq, os, R, w.wqb_4, w.sqb_4, kQ, kQLora, q, dsk::GemvCfg{1, 2, 5}, st);
    }
    if (idx_src(L)) {
      if (w.ix_wqb_x) dsk::gemv_fp8x_bf16(oq, os, R, w.ix_wqb_x, w.ix_sqb, kIdxQ, kQLora, iqpre, c8k, st);
      else dsk::gemv_fp8(oq, os, R, w.ix_wqb, w.ix_sqb, kIdxQ, kQLora, iqpre, c8k, st);
    }
  } else if (w.wqb_x && (!idx_src(L) || w.ix_wqb_x)) {
    const dsk::Fp8xSeg qxseg[2] = {{w.wqb_x, w.sqb, q, kQ}, {w.ix_wqb_x, w.ix_sqb, iqpre, kIdxQ}};
    static const bool wqb_unfused = [] {
      const char* e = getenv("DSGB10_FP8X_FAST_WK");
      if (e && e[0]) return !(e[0] == '0' && !e[1]);
      const char* ne = getenv("DSGB10_NORM_EXACT");
      return !(ne && atoi(ne) != 0);
    }();
    if (wqb_unfused || (R > dsk::kLowRows && unfused16())) {
      const int nnt = (R <= dsk::kLowRows) ? (32 * c8k.wn * c8k.wk) : norm_nt(c8k, R);
      dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, nnt);
      dsk::gemv_fp8x_multi_bf16(oq, os, R, qxseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
    } else {
      dsk::gemv_fp8x_norm_bf16(qa, w.q_norm, kNormEps, R, qxseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
    }
  } else if (R > dsk::kLowRows && unfused16()) {  // night: wq_b's input normed once (oq/os are free until wo_a)
    dsk::rmsnorm(qa, w.q_norm, R, kQLora, kNormEps, nullptr, oq, os, st, norm_nt(c8k, R));
    dsk::gemv_fp8_multi(oq, os, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
  } else {
    dsk::gemv_fp8_norm(qa, w.q_norm, kNormEps, R, qseg, idx_src(L) ? 2 : 1, kQLora, c8k, st);
  }
  l2pf(3, L, R);
  join(sb);
  if (idx_src(L)) {
    tag_gpu(st, 1, 4);
    indexer(L, R, ctx);
    tag_gpu(st, 1, 5);
    if (dumps) dump(sink, L, "index_topk", pos0, R, topk[idx_slot(L)], kIdxTopk * 4);
    if (dumps && L == 20) dump(sink, L, "pool", pos0, R, pool, kPoolBlocks * 4);
  }
  // sparse attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : step_ckv(kv_slot(kv_source(L)));
  int sp_max = 2 + kmax / 64;
  static const int attn_splits_auto = getenv("DSGB10_ATTN_SPLITS_AUTO") ? atoi(getenv("DSGB10_ATTN_SPLITS_AUTO")) : 0;
  // DSGB10_ATTN_SPLITS_AUTO (default off): =1 conservative split schedule (R<=2: 10, R<=4: 5,
  // R<=8: 3, R<=16: 2), fewer split-K partitions where attn_combine outweighs the split (tu95);
  // =2 high-SM deep-context schedule (R<=4: 10, R<=8: 6, R<=16: 3) keeping GB10's 48 SMs busy
  // across all 38 sparse layers (ctx is scan_ctx() == kstride >= 16384 in every step).
  if (attn_splits_auto > 0 && kmax > 0 && R <= kDecodeRows) {
    if (attn_splits_auto >= 2)
      sp_max = R <= 4 ? sp_max : (R <= 8 ? std::min(sp_max, 6) : std::min(sp_max, 3));
    else
      sp_max = R <= 2 ? sp_max : (R <= 4 ? std::min(sp_max, 5) : (R <= 8 ? std::min(sp_max, 3) : std::min(sp_max, 2)));
  }
  static const int wide_sp = getenv("DSGB10_WIDE_ATTN_SPLITS") ? atoi(getenv("DSGB10_WIDE_ATTN_SPLITS")) : 1;
  // 8-warp attn_wide_kernel (splits=1) saturates all 48 SMs from R=17 (272+ CTAs) and eliminates attn_combine
  const int attn_sp = (R > kDecodeRows && wide_sp > 0) ? 1 : sp_max;
  static const bool wide_woa_fp8 = getenv("DSGB10_WIDE_WOA_FP8") && atoi(getenv("DSGB10_WIDE_WOA_FP8")) != 0;
  const bool wfp4_ok = wide_fp4_layer(L);
  const bool use_wide_woa4 = wide && (wide_fp4 & 16) && wfp4_ok && w.woa_4 && w.wob_4;
  const bool use_wide_wob4 = wide && (wide_fp4 & 2) && wfp4_ok && w.wob_4;
  const bool fuse_o8 = !ll && ((wide && !(wx & 2) && !use_wide_woa4 && (use_wide_wob4 || wide_woa_fp8)) ||
                       (!wide && !(lx & 2) && R <= kDecodeRows && (dec_fp4 & 4) && w.woa_4));
  attn::sparse_attn(U(q), pos_d, attn::WinBounds{}, R, tab, win, ckv, tk, kmax, w.sink,
                    fuse_o8 ? nullptr : U(o), attn_sp, attn::AttnScratch{po, pml, kMaxSplits}, st, true,
                    fuse_o8 ? o8q : nullptr, fuse_o8 ? o8s : nullptr);
  // output projections; wo_b is row-parallel: partial sums, all-reduced in fp32 in rank order, then
  // hc_post into mid and the FFN's collapse (by attn_pre) in the same kernel
  const bool attn_bulk = (wide_ar() && R >= ar_bulk_min(1)) || ((size_t)R * kDim * 2 + (size_t)R * ops::kMixStride * 4 > ch.cap);
  static const int attn_pipe = [] {
    const char* e = getenv("DSGB10_WIDE_ATTN_PIPE");
    int v = e ? atoi(e) : 0;
    return (v == 2 || v == 4) ? v : 0;
  }();
  static const int attn_pipe_min = getenv("DSGB10_WIDE_ATTN_PIPE_MIN") ? atoi(getenv("DSGB10_WIDE_ATTN_PIPE_MIN")) : 64;
  static const int pipe_blocks = [] {
    const char* e = getenv("DSGB10_WIDE_PIPE_BLOCKS");
    int b = e ? atoi(e) : 12;
    return b < 1 ? 1 : b > 48 ? 48 : b;
  }();
  bool attn_ar_done = false;
  if (ll) {
    if (wide) dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, loop_st.z_woa, nullptr, nullptr, st);
    else dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, loop_st.z_woa, cwoa, false, st, nullptr, nullptr);
    loop::grouped_woa_lora_add(loop_st.z_woa, o, ll->wo_a, loop_st.lora_mid, R, st);
    dsk::act_quant(loop_st.z_woa, R, kOPart, oq, os, st);
    if (wide) {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
    } else if (w.wob_x) {
      dsk::gemv_fp8x_bf16(oq, os, R, w.wob_x, w.sob, kDim, kOPart, part, c8, st);
    } else {
      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, c8, st);
    }
    loop::lora_add_bf16(part, loop_st.z_woa, ll->wo_b, loop_st.lora_mid, R, st);
  } else if ((wx & 66) == 66) {  // exact wide: wo_a and wo_b with the 16-row kernels' sums, one read of the weights
    const size_t ostride = (size_t)(kOPart / kOGroupRows) * kWoaK;
    for (int r0 = 0; r0 < R; r0 += kWideRgChunk) {
      const int m = std::min(kWideRgChunk, R - r0);
      dsk::gemv_woa_rows(o + (size_t)r0 * ostride, m, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, st,
                         oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32));
      const dsk::Fp8Seg bseg{w.wob, w.sob, part + (size_t)r0 * kDim, kDim};
      dsk::GemvCfg cb = c8;
      cb.mt = wide_mt();
      dsk::gemv_fp8_rows(oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32), m, &bseg, 1, kOPart, cb, st);
    }
  } else if ((wx | lx) & 2) {  // exact: wo_a and wo_b as the 16-row (wide) or 8-row (9..16 rows) step runs them, in groups
    const size_t ostride = (size_t)(kOPart / kOGroupRows) * kWoaK;
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::gemv_woa(o + r0 * ostride, m, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st,
                    oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32));
    }
    for (int r0 = 0; r0 < R; r0 += kDecodeRows)
      dsk::gemv_fp8(oq + (size_t)r0 * kOPart, os + (size_t)r0 * (kOPart / 32), std::min(kDecodeRows, R - r0), w.wob, w.sob,
                    kDim, kOPart, part + (size_t)r0 * kDim, c8, st);
  } else if (use_wide_woa4) {
    dsk::quant_mxf4_perm_p(o, R, kQ, o8q, o8s, st);
    dsk::gemm_mxf4_woa_p(o8q, o8s, R, w.woa_4, w.soa_4, kOPart, kWoaK, kOGroupRows, oq, os, st);
    if (attn_pipe >= 2 && attn_bulk && R >= attn_pipe_min) {
      const int scols = kDim / attn_pipe;
      for (int c = 0; c < attn_pipe; ++c) {
        const int col0 = c * scols;
        bf16* pbuf = part + (size_t)c * R * scols;
        dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4 + (size_t)col0 * (kOPart / 2),
                             w.sob_4 + (size_t)col0 * (kOPart / 32), scols, kOPart, pbuf, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        tag_gpu(sa, 2, (uint32_t)L); tag_gpu(sa, 3, 10u + (uint32_t)c);
        ops::allreduce_bulk_hc_strip(ch, pbuf, false, true, R, col0, scols, scols, x, a_post, a_comb, a_pre, mid, yraw,
                                     (dumps || gs.has_layer(L)) ? sub : nullptr, pipe_blocks, sa,
                                     (!dumps && gs.has_layer(L)) ? in_d : nullptr);
        tag_gpu(sa, 3, 15u + (uint32_t)c);
      }
      attn_ar_done = true;
    } else {
      dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, st);
    }
  } else if (use_wide_wob4) {
    if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
    dsk::gemm_woa_fp8_p(o8q, o8s, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, oq, os, st, true);
    if (attn_pipe >= 2 && attn_bulk && R >= attn_pipe_min) {
      const int scols = kDim / attn_pipe;
      for (int c = 0; c < attn_pipe; ++c) {
        const int col0 = c * scols;
        bf16* pbuf = part + (size_t)c * R * scols;
        dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4 + (size_t)col0 * (kOPart / 2),
                             w.sob_4 + (size_t)col0 * (kOPart / 32), scols, kOPart, pbuf, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        tag_gpu(sa, 2, (uint32_t)L); tag_gpu(sa, 3, 10u + (uint32_t)c);
        ops::allreduce_bulk_hc_strip(ch, pbuf, false, true, R, col0, scols, scols, x, a_post, a_comb, a_pre, mid, yraw,
                                     (dumps || gs.has_layer(L)) ? sub : nullptr, pipe_blocks, sa,
                                     (!dumps && gs.has_layer(L)) ? in_d : nullptr);
        tag_gpu(sa, 3, 15u + (uint32_t)c);
      }
      attn_ar_done = true;
    } else {
      dsk::gemm_mxf4_k64_p(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, st);
    }
  } else if (wide) {
    if (wide_woa_fp8) {
      if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
      dsk::gemm_woa_fp8_p(o8q, o8s, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, oq, os, st, false);
    } else {
      dsk::gemm_woa_p(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, oq, os, st);
    }
    if (attn_pipe >= 2 && attn_bulk && R >= attn_pipe_min) {
      const int scols = kDim / attn_pipe;
      for (int c = 0; c < attn_pipe; ++c) {
        const int col0 = c * scols;
        bf16* pbuf = part + (size_t)c * R * scols;
        const dsk::Fp8Seg bseg{w.wob + (size_t)col0 * kOPart,
                               w.sob + (size_t)(col0 / 32) * (kOPart / 32), pbuf, scols};
        dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        tag_gpu(sa, 2, (uint32_t)L); tag_gpu(sa, 3, 10u + (uint32_t)c);
        ops::allreduce_bulk_hc_strip(ch, pbuf, false, true, R, col0, scols, scols, x, a_post, a_comb, a_pre, mid, yraw,
                                     (dumps || gs.has_layer(L)) ? sub : nullptr, pipe_blocks, sa,
                                     (!dumps && gs.has_layer(L)) ? in_d : nullptr);
        tag_gpu(sa, 3, 15u + (uint32_t)c);
      }
      attn_ar_done = true;
    } else {
      const dsk::Fp8Seg bseg{w.wob, w.sob, part, kDim};
      dsk::gemm_fp8_p(oq, os, R, &bseg, 1, kOPart, st);
    }
  } else {
    if (R <= kDecodeRows && (dec_fp4 & 4) && w.woa_4) {
      if (!fuse_o8) dsk::act_quant(o, R, kQ, o8q, o8s, st);
      dsk::gemv_mxf4_woa(o8q, o8s, R, w.woa_4, w.soa_4, kOPart, kWoaK, kOGroupRows, oq, os, dsk::GemvCfg{1, 2, 8}, st);
    } else {
      dsk::gemv_woa(o, R, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, cwoa, false, st, oq, os);
    }
    if (R <= kDecodeRows && (dec_fp4 & 2) && w.wob_4)
      dsk::gemv_mxf4(oq, os, R, w.wob_4, w.sob_4, kDim, kOPart, part, dsk::GemvCfg{1, 1, 8}, st);
    else if (w.wob_x)
      dsk::gemv_fp8x_bf16(oq, os, R, w.wob_x, w.sob, kDim, kOPart, part, c8, st);
    else
      dsk::gemv_fp8(oq, os, R, w.wob, w.sob, kDim, kOPart, part, c8, st);
  }
  int attn_pf_nc = 1;
  if (attn_ar_done) {
    const int scols = attn_pipe > 0 ? kDim / attn_pipe : kDim;
    attn_pf_nc = attn_pipe > 0 ? bulk_n_colls(ch.cap, (size_t)R * scols * 2, false) : 1;
  } else if (attn_bulk) {
    attn_pf_nc = bulk_n_colls(ch.cap, (size_t)R * kDim * 2, false);
  }
  l2pf(4, L, R, attn_pf_nc);
  join(sa);
  // GLP spec v3 Site A (paired attention writer): project this rank's wo_b partial before its all-reduce;
  // the projection is linear, so the summed stream is the projection of the summed writer. Inactive rows
  // (StepIn::samp[..].top_k without ops::kSampGlp) are untouched. With the piped strip all-reduce the
  // correction folds into mid/yraw after the pipe joins (glp_correct_mid_after_pipe).
  if (attn_ar_done && gs.has_layer(L))
    glp_correct_mid_after_pipe(mid, yraw, sub, a_post, a_pre, R, gs.dir(L), gs.alpha, in_d, st);
  if (!attn_ar_done && gs.has_layer(L)) glp_project_1copy(part, R, gs.dir(L), gs.alpha, in_d, st);
  if (!attn_ar_done) {
    if (attn_bulk) {  // fused bulk all-reduce + hc_post_pre (same bits, zero sub round-trip)
      ops::allreduce_bulk_hc(ch, part, false, true, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
    } else {
      ops::allreduce_hc(ch, part, false, R, x, a_post, a_comb, a_pre, mid, yraw, dumps ? sub : nullptr, st);
    }
  }
  if (dumps) {
    dump(sink, L, "attn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    dump(sink, L, "hc_attn_pre", pos0, R, a_pre, kHc * 4);
    dump(sink, L, "hc_attn_post", pos0, R, a_post, kHc * 4);
    dump(sink, L, "hc_attn_comb", pos0, R, a_comb, kHc * kHc * 4);
  }
  if (sub_in) {  // the golden FFN input stream, collapsed again
    inject(sink, L, "mid", pos0, R, mid, kHcDim * 2);
    attn::hc_pre(U(mid), a_pre, R, nullptr, U(yraw), nullptr, st);
  }
}

// Options::l2pf (kernels/l2pf.cu): while the window's collective (1, 2, 4) or the attention (3) leaves DRAM idle, a
// paced prefetch into L2 of the weights layer L's step reads next, on sc. It writes nothing the model reads.
void Model::Impl::l2pf(int win, int L, int R, int n_colls) {
  if (!sc || L >= opt.n_layers || (R > kDecodeRows && !l2pf_wide_on())) return;
  const LayerW& w = lw[L];
  auto s8 = [](int N, int K) { return (size_t)((N + 31) / 32) * (K / 32); };  // an f8 tensor's scales
  const size_t ix = idx_src(L) ? (size_t)kIdxQ * kQLora : 0;
  const bool fp4_lo = R <= kDecodeRows && dec_fp4 != 0;
  const bool fp4_w = R > kDecodeRows && wide_fp4 != 0 && wide_fp4_layer(L);
  const bool qb4 = ((fp4_lo && (dec_fp4 & 8)) || (fp4_w && (wide_fp4 & 1))) && w.wqb_4;
  const bool oa4 = ((fp4_lo && (dec_fp4 & 4)) || (fp4_w && (wide_fp4 & 16))) && w.woa_4;
  const bool ob4 = ((fp4_lo && (dec_fp4 & 2)) || (fp4_w && (wide_fp4 & (2 | 16)))) && w.wob_4;
  const bool sh4 = ((fp4_lo && (dec_fp4 & 1)) || (fp4_w && (wide_fp4 & 8))) && w.moe.sh_w1_4;
  const bool g8 = (((R <= kDecodeRows) && dec_gate == 1) || (fp4_w && (wide_fp4 & 4))) && w.gate_8;
  const bool solo = R <= kDecodeRows;
  const bool qa_x = solo && w.wqa_x && w.wkv_x;
  const bool qb_x = solo && !qb4 && w.wqb_x && (!idx_src(L) || w.ix_wqb_x);
  const bool ixb_x = solo && idx_src(L) && w.ix_wqb_x && (qb4 || qb_x);
  const bool ob_x = solo && !ob4 && w.wob_x;
  const bool g8_x = solo && g8 && w.gate_8x;
  const bool g16_x = solo && !g8 && (w.gate_bf16x != nullptr);
  const dsk::L2pfTarget t[dsk::kL2pfTargets] = {
      {{qa_x ? w.wqa_x : w.wqa, w.sqa, qa_x ? w.wkv_x : w.wkv, w.skv},
       {qa_x ? w.wqa_x_bytes : (size_t)kQaPart * kDim, s8(kQaPart, kDim),
        qa_x ? w.wkv_x_bytes : (size_t)kKvPart * kDim, s8(kKvPart, kDim)}},
      {{qb4 ? w.wqb_4 : (qb_x ? w.wqb_x : w.wqb), qb4 ? w.sqb_4 : w.sqb, ixb_x ? w.ix_wqb_x : w.ix_wqb, w.ix_sqb},
       {qb4 ? (size_t)kQ * kQLora / 2 : (qb_x ? w.wqb_x_bytes : (size_t)kQ * kQLora),
        qb4 ? (size_t)kQ * kQLora / 32 : s8(kQ, kQLora), ixb_x ? w.ix_wqb_x_bytes : ix,
        ix ? s8(kIdxQ, kQLora) : 0}},
      {{oa4 ? w.woa_4 : w.woa, oa4 ? w.soa_4 : w.soa},
       {oa4 ? (size_t)kOPart * kWoaK / 2 : (size_t)kOPart * kWoaK, oa4 ? (size_t)kOPart * kWoaK / 32 : s8(kOPart, kWoaK)}},
      {{ob4 ? w.wob_4 : (ob_x ? w.wob_x : w.wob), ob4 ? w.sob_4 : w.sob},
       {ob4 ? (size_t)kDim * kOPart / 2 : (ob_x ? w.wob_x_bytes : (size_t)kDim * kOPart),
        ob4 ? (size_t)kDim * kOPart / 32 : s8(kDim, kOPart)}},
      {{g8 ? (g8_x ? w.gate_8x : w.gate_8) : (g16_x ? w.gate_bf16x : w.gate), g8 ? w.gate_8s : nullptr},
       {g8 ? (g8_x ? w.gate_8x_bytes : (size_t)kExperts * kDim)
            : (g16_x ? w.gate_bf16x_bytes : (size_t)kExperts * kDim * 2),
        g8 ? (size_t)(kExperts / 32) * (kDim / 32) : 0}},
      // the shared expert (FP8 or MXFP4 when DSGB10_DEC_FP4 bit 1 is set)
      {{sh4 ? w.moe.sh_w1_4 : w.moe.sh_w1, sh4 ? w.moe.sh_s1_4 : w.moe.sh_s1,
        sh4 ? w.moe.sh_w3_4 : w.moe.sh_w3, sh4 ? w.moe.sh_s3_4 : w.moe.sh_s3},
       {sh4 ? (size_t)kInterPart * kDim / 2 : (size_t)kInterPart * kDim,
        sh4 ? (size_t)kInterPart * kDim / 32 : s8(kInterPart, kDim),
        sh4 ? (size_t)kInterPart * kDim / 2 : (size_t)kInterPart * kDim,
        sh4 ? (size_t)kInterPart * kDim / 32 : s8(kInterPart, kDim)}},
      {{sh4 ? w.moe.sh_w2_4 : w.moe.sh_w2, sh4 ? w.moe.sh_s2_4 : w.moe.sh_s2},
       {sh4 ? (size_t)kDim * kInterPart / 2 : (size_t)kDim * kInterPart,
        sh4 ? (size_t)kDim * kInterPart / 32 : s8(kDim, kInterPart)}}};
  fork(sc);
  const bool coll = win != 3;  // the attention's window has no collective to stop it
  dsk::l2pf_window(t, L, win, R, coll ? ch.ready : nullptr, coll ? ch.seq : nullptr, l2s, sc, n_colls);
}

// ---- FFN ----------------------------------------------------------------------------------------

void Model::Impl::loop_shared_expert(int L, int M, const bf16* y_in, const uint8_t* yq_in, const uint8_t* ys_in,
                                     bf16* shout, const loop::LayerLoRA& ll, bool prefill_sp, int Q, int r0, int n) {
  if (M > loop_st.scratch_cap) loop::ensure_scratch(loop_st, M);
  const LayerW& w = lw[L];
  if (!prefill_sp && M <= kDecodeRows) {
    if (w.sh_w1x) dsk::gemv_fp8x_bf16(yq_in, ys_in, M, w.sh_w1x, w.moe.sh_s1, kInterPart, kDim, loop_st.sh_g1, c8, st);
    else dsk::gemv_fp8(yq_in, ys_in, M, w.moe.sh_w1, w.moe.sh_s1, kInterPart, kDim, loop_st.sh_g1, c8, st);
    if (w.sh_w3x) dsk::gemv_fp8x_bf16(yq_in, ys_in, M, w.sh_w3x, w.moe.sh_s3, kInterPart, kDim, loop_st.sh_g3, c8, st);
    else dsk::gemv_fp8(yq_in, ys_in, M, w.moe.sh_w3, w.moe.sh_s3, kInterPart, kDim, loop_st.sh_g3, c8, st);
  } else {
    const dsk::Fp8Seg sh13[2] = {{w.moe.sh_w1, w.moe.sh_s1, loop_st.sh_g1, kInterPart},
                                 {w.moe.sh_w3, w.moe.sh_s3, loop_st.sh_g3, kInterPart}};
    dsk::gemm_fp8_p(yq_in, ys_in, M, sh13, 2, kDim, st);
  }
  if (!prefill_sp) {
    loop::lora_add_bf16(loop_st.sh_g1, y_in, ll.sh_w1, loop_st.lora_mid, M, st);
    loop::lora_add_bf16(loop_st.sh_g3, y_in, ll.sh_w3, loop_st.lora_mid, M, st);
  } else {
    if (!ll.sh_w1.is_zero) {
      const int rk = ll.sh_w1.rank;
      if (n > 0) loop::lora_proj_a(y_in, ll.sh_w1, loop_st.lora_mid + (size_t)r0 * rk, n, st);
      comm::allgather(ch, loop_st.lora_mid + (size_t)r0 * rk, loop_st.lora_mid_g, (size_t)Q * rk * 4, st);
      loop::lora_add_b_bf16(loop_st.sh_g1, loop_st.lora_mid_g, ll.sh_w1, M, st);
    }
    if (!ll.sh_w3.is_zero) {
      const int rk = ll.sh_w3.rank;
      if (n > 0) loop::lora_proj_a(y_in, ll.sh_w3, loop_st.lora_mid + (size_t)r0 * rk, n, st);
      comm::allgather(ch, loop_st.lora_mid + (size_t)r0 * rk, loop_st.lora_mid_g, (size_t)Q * rk * 4, st);
      loop::lora_add_b_bf16(loop_st.sh_g3, loop_st.lora_mid_g, ll.sh_w3, M, st);
    }
  }
  loop::swiglu_clamp_bf16(loop_st.sh_g1, loop_st.sh_g3, loop_st.sh_act, M * kInterPart, st);
  dsk::act_quant(loop_st.sh_act, M, kInterPart, loop_st.sh_q, loop_st.sh_s, st);
  if (!prefill_sp && M <= kDecodeRows) {
    if (w.sh_w2x) dsk::gemv_fp8x_bf16(loop_st.sh_q, loop_st.sh_s, M, w.sh_w2x, w.moe.sh_s2, kDim, kInterPart, shout, c8, st);
    else dsk::gemv_fp8(loop_st.sh_q, loop_st.sh_s, M, w.moe.sh_w2, w.moe.sh_s2, kDim, kInterPart, shout, c8, st);
  } else {
    const dsk::Fp8Seg sh2{w.moe.sh_w2, w.moe.sh_s2, shout, kDim};
    dsk::gemm_fp8_p(loop_st.sh_q, loop_st.sh_s, M, &sh2, 1, kInterPart, st);
  }
  loop::lora_add_bf16(shout, loop_st.sh_act, ll.sh_w2, loop_st.lora_mid, M, st);
}

// On entry yraw holds hc_pre(mid, attn_pre) before ffn_norm.
void Model::Impl::ffn(int L, int R, bool dumps, Sink* sink, int pos0) {
  const loop::LayerLoRA* ll = active_loop_lora(L);
  const LayerW& w = lw[L];
  GlpState& gs = glp_of(this);
  float* next_pm = pm[(L + 1) & 1];
  // DSGB10_FUSE_MIX_AR (default 0=off): ride the FFN's mixes on its all-reduce (ops::allreduce_hc_mix)
  // instead of a separate collective. =1 enables all layers including GLP Site B: allreduce_hc_mix completes
  // x/yraw/next_pm identically before glp_project_4copy's glp_pdl_wait on the same stream. =2 keeps the legacy
  // non-GLP-only behavior (skip GLP Site B layers) for A/B comparison. Only up to 5 rows.
  static const int fuse_mix_ar = getenv("DSGB10_FUSE_MIX_AR") ? atoi(getenv("DSGB10_FUSE_MIX_AR")) : 0;
  const bool fuse_ar_bulk = wide_ar() && R >= ar_bulk_min(0);
  const bool glp_ok = (fuse_mix_ar == 1) || !gs.has_layer(L);
  const bool use_fuse_mix = (fuse_mix_ar > 0) && R <= 5 && glp_ok && !fuse_ar_bulk &&
                            ((size_t)R * kDim * 4 + (size_t)R * ops::kMixStride * 4 <= ch.cap);
  project(mid, L, 1, R);
  tag_gpu(sa, 2, 100u + (uint32_t)L); tag_gpu(sa, 3, 20);
  if (!use_fuse_mix)
    ops::mix_allreduce(ch, hc_chunks, attn::hc_chunks(0, kDim), R, w.hc_scale[1], w.hc_base[1], next_pm, f_post, f_comb,
                       sa);
  tag_gpu(sa, 3, 21);
  if (dumps) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, nullptr, nullptr, st);
    dump(sink, L, "ffn_in", pos0, R, y, kDim * 2);
  }
  // ffn_norm + the router's 384 logits in one launch (CTA 0 also quantises the normed input for the
  // experts); the MoE runs the top-6 selection itself
  const bool wide = R > kDecodeRows;
  const int wx = wide ? wide_exact(R) : 0;
  const int* osess = oea_solo() ? nullptr : in_d->sess;  // exact: no re-routing of one session's rows
  const int lx = R > dsk::kLowRows && !wide ? r16_exact() : 0;
  // the wide step's shared expert beside the gate and the router (side stream sb), whenever the wide
  // MoE (moe_prefill) runs; not with DSGB10_WIDE_EXACT's decode MoE (bit 8), which computes the shared expert itself
  const bool wsh = wide && !(wx & 8) && wide_sh();
  const bool ffn_bulk = (wide_ar() && R >= ar_bulk_min(0)) || ((size_t)R * kDim * 4 + (size_t)R * ops::kMixStride * 4 > ch.cap);
  auto shared_side = [&] {
    fork(sb);
    dsk::MoePCfg sh;
    sh.phases = 2;
    if ((wide_fp4 & 8) && wide_fp4_layer(L) && w.moe.sh_w1_4 && w.moe.sh_w3_4 && w.moe.sh_w2_4) {
      dsk::quant_mxf4_perm_p(y, R, kDim, y4q, y4s, sb);
      sh.sh_xq4 = y4q;
      sh.sh_xs4 = y4s;
    }
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, sb, sh);
  };
  if (ll) {
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wide) dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
    else if (w.gate_bf16x) dsk::gemv_bf16x(y, R, w.gate_bf16x, kExperts, kDim, gl, nullptr, cgate, st);
    else dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
    dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    bf16* shout = dsk::moe_prefill_shout(moe_pws, R, kExperts);
    loop_shared_expert(L, R, y, yq, ys, shout, *ll, false, 0, 0, R);
    dsk::MoePCfg mc;
    mc.phases = 1 | 4 | 8 | 16;
    dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    goto ffn_after_moe;
  }
  if (lx & 4) {  // exact: the fused gate of a step of at most 8 rows, in two groups
    for (int r0 = 0; r0 < R; r0 += dsk::kLowRows)
      dsk::gemv_bf16_norm(yraw + (size_t)r0 * kDim, w.ffn_norm, kNormEps, std::min<int>(dsk::kLowRows, R - r0), w.gate, kExperts, kDim,
                          gl + (size_t)r0 * kExperts, nullptr, cgate, st, yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32));
  } else if (wx & 4) {  // exact: the gate's 16-row GEMV in groups
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if (wx & 64) {  // exact wide: one read of the gate
      for (int r0 = 0; r0 < R; r0 += kWideRgChunk) {
        const int m = std::min(kWideRgChunk, R - r0);
        dsk::gemv_bf16_rows(y + (size_t)r0 * kDim, m, w.gate, kExperts, kDim, gl + (size_t)r0 * kExperts, cgate, st);
      }
    } else {
      for (int r0 = 0; r0 < R; r0 += kDecodeRows)
        dsk::gemv_bf16(y + (size_t)r0 * kDim, std::min(kDecodeRows, R - r0), w.gate, kExperts, kDim, gl + (size_t)r0 * kExperts,
                       nullptr, cgate, false, st);
    }
  } else if (wide) {  // wide64: the gate as a GEMM, then router_topk and the grouped prefill MoE (one read of the union)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (wsh) shared_side();
    if ((wide_fp4 & 4) && wide_fp4_layer(L) && w.gate_8)
      dsk::gemm_fp8w_f32_p(y, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, st);
    else
      dsk::gemm_bf16_p(y, R, w.gate, kExperts, kDim, gl, st);
  } else if (R <= kDecodeRows && dec_gate == 1 && w.gate_8) {
    if (w.gate_8x && (R <= dsk::kLowRows || unfused16())) {
      const int nnt = (R <= dsk::kLowRows) ? (32 * cgate.wn * cgate.wk) : norm_nt(cgate, R);
      dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, nnt);
      dsk::gemv_fp8x_f32(y, R, w.gate_8x, w.gate_8s, kExperts, kDim, gl, cgate, st);
    } else if (R > dsk::kLowRows && unfused16()) {
      dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
      dsk::gemv_fp8w_f32(y, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, cgate, st);
    } else {
      dsk::gemv_fp8w_f32_norm(yraw, w.ffn_norm, kNormEps, R, w.gate_8, w.gate_8s, kExperts, kDim, gl, cgate, st, yq, ys);
    }
  } else if (R > dsk::kLowRows && unfused16()) {  // night: the gate on the normed rows (y is free after the attention)
    dsk::rmsnorm(yraw, w.ffn_norm, R, kDim, kNormEps, y, yq, ys, st, norm_nt(cgate, R));
    if (w.gate_bf16x) dsk::gemv_bf16x(y, R, w.gate_bf16x, kExperts, kDim, gl, nullptr, cgate, st);
    else dsk::gemv_bf16(y, R, w.gate, kExperts, kDim, gl, nullptr, cgate, false, st);
  } else if (w.gate_bf16x) {
    dsk::gemv_bf16x_norm(yraw, w.ffn_norm, kNormEps, R, w.gate_bf16x, kExperts, kDim, gl, nullptr, cgate, st, yq, ys);
  } else {
    dsk::gemv_bf16_norm(yraw, w.ffn_norm, kNormEps, R, w.gate, kExperts, kDim, gl, nullptr, cgate, st, yq, ys);
  }
  if (!wide && gate_sep == 1 && R >= gate_sep_lo && R <= gate_sep_hi) k_gate_sep<<<R, 128, 0, st>>>(gl, nullptr);  // WOA
  if (route_shift) route_rotate<<<R, 128, 0, st>>>(gl, route_shift, route_group);  // bench only
  if ((wx & 72) == 72) {  // exact wide: the decode MoE's sums over the whole step's union, every expert read once
    static const std::pair<int, int> oea = [] {  // the wide step's re-routing (lossy), as the plain wide body below
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows, in_d->tokens, in_d->pos, in_d->slot, dsml_state, kMaxUnits);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    for (int r0 = 0; r0 < R; r0 += kWideRgChunk) {
      const int m = std::min(kWideRgChunk, R - r0);
      dsk::moe_rows(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, ridx + (size_t)r0 * kTopK,
                    rwts + (size_t)r0 * kTopK, w.moe, moe_pws, ymoe + (size_t)r0 * kDim, st, wide_gq());
    }
  } else if ((wx | lx) & 8) {  // exact: the decode MoE (its own top-6) in groups of 16 (wide) or 8 rows: each group reads its experts
    dsk::MoeWeights mw = w.moe;
    if (!(dec_fp4 & 1) || (wx & 8)) mw.sh_w1_4 = mw.sh_w3_4 = mw.sh_w2_4 = nullptr;
    const int kDecodeRows = wide ? model::kDecodeRows : dsk::kLowRows;  // the group
    for (int r0 = 0; r0 < R; r0 += kDecodeRows) {
      const int m = std::min(kDecodeRows, R - r0);
      dsk::MoeCfg mc{};
      mc.down = m == 1 ? 2 : 4;
      dsk::moe_routed(yq + (size_t)r0 * kDim, ys + (size_t)r0 * (kDim / 32), m, gl + (size_t)r0 * kExperts, w.gate_bias, kExperts,
                      kRouteScale, mw, moe_ws, ymoe + (size_t)r0 * kDim, mc, st, ridx + (size_t)r0 * kTopK,
                      rwts + (size_t)r0 * kTopK, osess, &in_d->rows, r0, in_d->tokens, in_d->pos, in_d->slot,
                      in_d->sess, dsml_state, kMaxUnits);
    }
  } else if (wide) {
    // wide64: DSGB10_WIDE_OEA=K0,KP (default: DSGB10_OEA's K0,KP when that is set) re-routes the wide step's rows
    // toward the batch's core experts (lossy, as DSGB10_OEA in moe_routed)
    static const std::pair<int, int> oea = [] {
      int k0 = 0, kp = 0, mr = 0;
      if (const char* e = getenv("DSGB10_WIDE_OEA")) std::sscanf(e, "%d,%d", &k0, &kp);
      else if (const char* e2 = getenv("DSGB10_OEA")) std::sscanf(e2, "%d,%d,%d", &k0, &kp, &mr);
      return std::make_pair(k0, kp);
    }();
    if (oea.first > 0)
      dsk::router_topk_oea(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, oea.first, oea.second, st, osess,
                           &in_d->rows, in_d->tokens, in_d->pos, in_d->slot, dsml_state, kMaxUnits);
    else
      dsk::router_topk(gl, w.gate_bias, R, kExperts, ridx, rwts, kRouteScale, st);
    static const int wide_pipe = [] {
      const char* e = getenv("DSGB10_WIDE_PIPE");
      int v = e ? atoi(e) : 2;
      return (v == 2 || v == 4 || v == 5) ? v : 0;
    }();
    static const int wide_pipe_min = getenv("DSGB10_WIDE_PIPE_MIN") ? atoi(getenv("DSGB10_WIDE_PIPE_MIN")) : 64;
    static const int pipe_blocks = [] {
      const char* e = getenv("DSGB10_WIDE_PIPE_BLOCKS");
      int b = e ? atoi(e) : 12;
      return b < 1 ? 1 : b > 48 ? 48 : b;
    }();
    static const int pipe_last_blocks = [] {
      const char* e = getenv("DSGB10_WIDE_PIPE_LAST_BLOCKS");
      int b = e ? atoi(e) : 0;
      return b <= 0 ? 0 : (b > 48 ? 48 : b);
    }();
    static const int wide_moe_bm_cfg = [] {
      const char* e = getenv("DSGB10_WIDE_MOE_BM");
      if (!e || !*e) return 64;
      if (std::strcmp(e, "auto") == 0) return -1;    // R <= 96 ? 16 : 64
      if (std::strcmp(e, "auto32") == 0) return -2;  // previous schedule: <=96 16, <=144 32, else 64
      if (std::strcmp(e, "auto16") == 0) return -3;  // <=384 16 (with WIDE_OPT bit 3: wide16 up + down_p16)
      if (std::strcmp(e, "auto32w") == 0) return -4;  // <=96 16, <=384 32
      int v = atoi(e);
      return (v == 16 || v == 32 || v == -1) ? v : 64;
    }();
    const int wide_moe_bm = wide_moe_bm_cfg == -1   ? (R <= 96 ? 16 : 64)
                            : wide_moe_bm_cfg == -2 ? (R <= 96 ? 16 : R <= 144 ? 32 : 64)
                            : wide_moe_bm_cfg == -3 ? (R <= 384 ? 16 : 64)
                            : wide_moe_bm_cfg == -4 ? (R <= 96 ? 16 : R <= 384 ? 32 : 64)
                                                    : wide_moe_bm_cfg;
    const bool do_pipe = wide_sh() && wide_pipe >= 2 && R >= wide_pipe_min && ffn_bulk && wide_ar2() && dsk::moe_prefill_fuses(R);
    if (do_pipe) {
      dsk::MoePCfg mc;
      mc.decode_wide = true;
      mc.phases = 1 | 4;
      mc.tile_rows = wide_moe_bm;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      static const bool bf16rs_env = !getenv("DSGB10_WIDE_BF16RS") || atoi(getenv("DSGB10_WIDE_BF16RS")) != 0;
      const bool bf16rs = bf16rs_env && wide && !(wx & 8) && !g_xbody;
      const int scols = kDim / wide_pipe;
      for (int c = 0; c < wide_pipe; ++c) {
        mc.phases = 8 | 16;
        mc.col0 = c * scols;
        mc.cols = scols;
        dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
        CUDA_CHECK(cudaEventRecord(ev_pipe[c], st));
        CUDA_CHECK(cudaStreamWaitEvent(sa, ev_pipe[c], 0));
        tag_gpu(st, 1, 10u + (uint32_t)c);
        tag_gpu(sa, 2, 100u + (uint32_t)L); tag_gpu(sa, 3, 30u + (uint32_t)c);
        const int strip_blocks = (c == wide_pipe - 1 && pipe_last_blocks > 0) ? pipe_last_blocks : pipe_blocks;
        ops::allreduce_bulk_hc_strip(ch, ymoe, true, bf16rs, R, c * scols, scols, kDim, mid, f_post, f_comb, next_pm,
                                     x, yraw, dumps ? sub : nullptr, strip_blocks, sa);
        tag_gpu(sa, 3, 35u + (uint32_t)c);
      }
      if (route_ring) k_route_copy<<<1, 128, 0, st>>>(ridx, in_d, L, route_ring);
      const int nc_per_strip = bf16rs ? bulk_n_colls(ch.cap, (size_t)R * scols * 2, false)
                                      : bulk_n_colls(ch.cap, (size_t)R * scols * 4, true);
      l2pf(1, L + 1, R, nc_per_strip);
      join(sa);
      goto ffn_after_ar;
    }
    if (wide_sh()) {  // bucketing + routed up, the shared expert's join, then down (+ combine)
      dsk::MoePCfg mc;
      mc.decode_wide = true;
      mc.phases = 1 | 4;
      mc.tile_rows = wide_moe_bm;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
      join(sb);
      mc.phases = 8 | 16;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    } else {
      dsk::MoePCfg mc;
      mc.decode_wide = true;
      mc.tile_rows = wide_moe_bm;
      dsk::moe_prefill(yq, ys, R, ridx, rwts, kExperts, w.moe, moe_pws, ymoe, st, mc);
    }
  } else {
    dsk::MoeWeights mw = w.moe;
    if (!(dec_fp4 & 1)) mw.sh_w1_4 = mw.sh_w3_4 = mw.sh_w2_4 = nullptr;
    dsk::MoeCfg mc{};
    mc.down = R == 1 ? 2 : 4;
    dsk::moe_routed(yq, ys, R, gl, w.gate_bias, kExperts, kRouteScale, mw, moe_ws, ymoe, mc, st, ridx, rwts, osess,
                    &in_d->rows, 0, in_d->tokens, in_d->pos, in_d->slot, in_d->sess, dsml_state, kMaxUnits);
  }
ffn_after_moe:
  if (route_ring) k_route_copy<<<1, 128, 0, st>>>(ridx, in_d, L, route_ring);
  {
    int ffn_pf_nc = 1;
    if (ffn_bulk) {
      if (wide_ar2()) {
        static const bool bf16rs_env = !getenv("DSGB10_WIDE_BF16RS") || atoi(getenv("DSGB10_WIDE_BF16RS")) != 0;
        const bool bf16rs = bf16rs_env && wide && !(wx & 8) && !g_xbody;
        ffn_pf_nc = bf16rs ? bulk_n_colls(ch.cap, (size_t)R * kDim * 2, false)
                           : bulk_n_colls(ch.cap, (size_t)R * kDim * 4, true);
      } else {
        // comm::allreduce_bulk_f32 uses comm's bulk kernel (mask 63, 4-byte elements)
        ffn_pf_nc = bulk_n_colls(ch.cap, (size_t)R * kDim * 4, false);
      }
    }
    l2pf(1, L + 1, R, ffn_pf_nc);
  }
  join(sa);  // the mixes
  // the experts' partial sums all-reduced, hc_post into the next block's input, and its collapse
  if (ffn_bulk) {  // fused bulk all-reduce + hc_post_pre (DSGB10_WIDE_BF16RS=1: bf16-wire RS like prefill)
    if (wide_ar2()) {
      static const bool bf16rs_env = !getenv("DSGB10_WIDE_BF16RS") || atoi(getenv("DSGB10_WIDE_BF16RS")) != 0;
      const bool bf16rs = bf16rs_env && wide && !(wx & 8) && !g_xbody;
      ops::allreduce_bulk_hc(ch, ymoe, true, bf16rs, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
    } else {
      comm::allreduce_bulk_f32(ch, ymoe, ymoe, (size_t)R * kDim, st);
      ops::f32_to_bf16(ymoe, sub, R * kDim, st);
      attn::hc_post_pre(U(sub), U(mid), f_post, f_comb, next_pm, R, U(x), U(yraw), st);
    }
  } else if (use_fuse_mix) {
    ops::allreduce_hc_mix(ch, ymoe, true, R, hc_chunks, attn::hc_chunks(0, kDim), w.hc_scale[1], w.hc_base[1], mid,
                          next_pm, f_post, f_comb, x, yraw, dumps ? sub : nullptr, st);
  } else {
    ops::allreduce_hc(ch, ymoe, true, R, mid, f_post, f_comb, next_pm, x, yraw, dumps ? sub : nullptr, st);
  }
ffn_after_ar:
  // GLP spec v3 Site B (post-FFN fold, pre-Engram / pre-next-layer): project the four copies of x on their
  // mean, and update yraw (the next attention's pre-norm input) for non-Engram next layers. Inactive rows
  // keep allreduce_hc's yraw and x bit for bit.
  if (gs.has_layer(L)) {
    // The next layer is an Engram layer with a store: its fresh hc_pre recomputes yraw after it changes x,
    // so Site B leaves yraw alone. Otherwise yraw (next attention's input or the final head's input) must
    // be recomputed from the projected stream, including at the last layer.
    const bool engran_next = L + 1 < opt.n_layers && engram_layer(L + 1) && store;
    glp_project_4copy(x, engran_next ? nullptr : yraw, engran_next ? nullptr : next_pm, R, gs.dir(L), gs.alpha, in_d, st);
  }
  if (dumps) {
    dump(sink, L, "ffn_out", pos0, R, sub, kDim * 2);
    dump(sink, L, "route_idx", pos0, R, ridx, kTopK * 4);
    dump(sink, L, "route_w", pos0, R, rwts, kTopK * 4);
    dump(sink, L, "hc_ffn_pre", pos0, R, next_pm, kHc * 4);
    dump(sink, L, "hc_ffn_post", pos0, R, f_post, kHc * 4);
    dump(sink, L, "hc_ffn_comb", pos0, R, f_comb, kHc * kHc * 4);
    dump(sink, L, "out", pos0, R, x, kHcDim * 2);
    dump(sink, L, "pre_mix", pos0, R, next_pm, kHc * 4);
  }
}

// ---- the step -----------------------------------------------------------------------------------

ops::StepIn& Model::Impl::next_in(uint64_t n, int R, int pos0, const int32_t* tokens, const Sampling& sp) {
  if (R > kMaxSessRows)
    die("model: a step of %d rows of one session (at most %d: config.h kMaxSessRows; more rows need a batch of "
        "several sessions)", R, kMaxSessRows);
  ops::StepIn& in = in_h[n % ops::kInSlots];
  for (int r = 0; r < kDecodeRows; ++r) {
    in.tokens[r] = r < R ? tokens[r] : 0;
    const int d = R - 1 - std::min(r, R - 1);  // rows after this one (bench: set_pos_stride)
    in.pos[r] = pos0 + R - 1 - d / pos_group * pos_stride - d % pos_group;
    in.slot[r] = cur_unit;
    in.sess[r] = 0;
  }
  in.samp[0] = samp_of(sp);
  in.rows = R;
  in.nsess = 1;
  in.step = (uint32_t)n;
  in.spec = ops::kSpecOff;
  in.sbatch = 0;
  return in;
}

uint64_t Model::Impl::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  if (!bound) die("model: step before bind");
  const int pos_last = pos0 + R - 1;
  if (R < 1 || R > kMaxRows || pos0 < 0 || pos_last >= slot_ctx_[cur_slot] ||
      pos_last - (R - 1) / pos_group * pos_stride - (R - 1) % pos_group < 0)
    die("model: bad step R=%d pos0=%d", R, pos0);
  if (opt.first_layer > 0 && !(flags & kFlagInject) && (flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  for (int r = 0; r < R; ++r) device_tokens |= tokens[r] < 0;
  if (device_tokens && (flags & ~kFlagProfile)) die("model: golden checks need the step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = next_in(n, R, pos0, tokens, sp);
  ++hist_gen;
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (device_tokens) {
      if (late.on) die("model: two steps wait for their tokens");
      late.on = true, late.any = false, late.batch = false;
      late.pos0 = pos0, late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
    } else {
      if (late.on) die("model: a step waits for its tokens");
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      hist.resize(pos0);
      for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
      engram_prepare(pos0, R, seq);
    }
  }
  return run_step(n, R, scan_ctx(pos_last), flags, sink, pos0);
}

uint64_t Model::Impl::launch_batch(const Batch& b) {
  if (!bound) die("model: step before bind");
  const int R = b.R;
  if (R < 1 || R > kMaxRows || b.nsess < 1 || b.nsess > ops::kMaxSess || b.sess[0] != 0 || b.sess[R - 1] != b.nsess - 1)
    die("model: a batch step of %d rows, %d sessions", R, b.nsess);
  if (opt.first_layer > 0 && !(b.flags & kFlagInject) && (b.flags & (kFlagDump | kFlagLogits)))
    die("model: starting at layer %d needs golden injection", opt.first_layer);
  bool device_tokens = false;
  int pos_last = 0;
  for (int r = 0; r < R; ++r) {
    const bool same = r > 0 && b.sess[r] == b.sess[r - 1];  // the session of the row before
    bool ok = b.slot[r] >= 0 && b.slot[r] < nslots && b.pos[r] >= 0 && b.pos[r] < slot_ctx_[b.slot[r]];
    if (r > 0 && !same) ok &= b.sess[r] == b.sess[r - 1] + 1;
    if (same) ok &= b.slot[r] == b.slot[r - 1] && b.pos[r] == b.pos[r - 1] + 1;
    int run = 1;  // the session's rows so far: at most kMaxSessRows (config.h: attn's race past it)
    while (run <= r && b.sess[r - run] == b.sess[r]) ++run;
    static const bool tf_sessrows = getenv("DSGB10_TF_SESSROWS") != nullptr;  // exact: batch-tf tests of long runs
    if (run > kMaxSessRows && !tf_sessrows)
      die("model: a batch step with %d rows of one session (at most %d: config.h kMaxSessRows)", run, kMaxSessRows);
    for (int q = 0; q < r; ++q) ok &= b.sess[q] == b.sess[r] || b.slot[q] != b.slot[r];  // a slot each
    if (!ok) die("model: batch row %d: position %d, slot %d, session %d", r, b.pos[r], b.slot[r], b.sess[r]);
    device_tokens |= b.tokens[r] < 0;
    pos_last = std::max(pos_last, b.pos[r]);
  }
  if (device_tokens && (b.flags & ~kFlagProfile)) die("model: golden checks need the batch step's tokens");
  const uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);  // its StepIn slot has been read
  ops::StepIn& in = in_h[n % ops::kInSlots];
  const int B_pad = std::max(kDecodeRows, (R > kDecodeRows ? ops::spec_body_rows(R) : R));
  for (int r = 0; r < B_pad; ++r) {  // pad only to active bucket B (zero kMaxRows tail cost)
    const int q = std::min(r, R - 1);
    in.tokens[r] = r < R ? b.tokens[r] : 0;
    in.pos[r] = b.pos[q], in.slot[r] = unit_of[b.slot[q]], in.sess[r] = b.sess[q];
  }
  for (int k = 0; k < b.nsess; ++k) in.samp[k] = samp_of(b.sp[k]);
  in.rows = R;
  in.nsess = b.nsess;
  in.step = (uint32_t)n;
  in.spec = ops::kSpecOff;
  in.sbatch = 0;
  ++hist_gen;
  if (store) {
    const uint64_t seq[2] = {e_seq + 1, e_seq + 2};
    e_seq += 2;
    in.e_wait[0] = seq[0], in.e_wait[1] = seq[1];
    if (late.on) die("model: a step waits for its tokens");
    if (device_tokens) {
      late.on = true, late.any = false, late.batch = true;
      late.pos0 = b.pos[0], late.R = R, late.seq[0] = seq[0], late.seq[1] = seq[1];
      std::copy(b.pos, b.pos + R, late.pos);
      std::copy(in.slot, in.slot + R, late.slot);  // units
    } else {
      if (n) wait_done(n - 1);  // the previous step has read the Engram buffers
      const int Rg = (R > kDecodeRows && !(b.flags & (kFlagInject | kFlagInjectSub | kFlagLogits | kFlagDump)))
                         ? ops::spec_body_rows(R)
                         : R;
      engram_rows(R, b.tokens, b.pos, in.slot, seq, Rg);
    }
  }
  const int Rg = (R > kDecodeRows && !(b.flags & (kFlagInject | kFlagInjectSub | kFlagLogits | kFlagDump)))
                     ? ops::spec_body_rows(R)
                     : R;
  return run_step(n, Rg, scan_ctx(pos_last), b.flags, b.sink, b.pos[0]);
}

uint64_t Model::Impl::run_step(uint64_t n, int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  // Golden checks run eagerly. Rank 0's dumps add no collectives, so the other ranks may still replay.
  uint32_t eager = flags & (kFlagInject | kFlagInjectSub | kFlagLogits);
  if (rank == 0 && sink) eager |= flags & kFlagDump;
  if (loop_depth > 1 && loop_st.loaded) eager = 1;
  const int slot = (int)(n % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  const bool nh = (flags & kFlagNoHead) != 0;
  const bool sa = (flags & kFlagSpecAccept) != 0;
  const int mode = (nh ? 1 : 0) | (sa ? 2 : 0);
  last_R = R; last_ctx = ctx; last_flags = flags; last_graph = (opt.graphs && !eager && warm[R][mode]) ? 1 : 0;
  if (opt.graphs && !eager && warm[R][mode]) {
    CUDA_CHECK(cudaGraphLaunch(graph(R, ctx, nh, sa), st));
  } else {
    forward(R, ctx, flags, sink, pos0);
    warm[R][mode] = true;  // the kernels' one-time setup (smem attributes) has run outside a capture
  }
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  n_steps = n + 1;
  return n;
}

void Model::Impl::engram_late(int pos0, int R, const int32_t* tokens) {
  if (!store) return;
  if (!late.on || late.batch || (!late.any && (late.pos0 != pos0 || late.R != R)))
    die("model: engram_late(%d, %d) for a step at %d, %d rows", pos0, R, late.on ? late.pos0 : -1, late.R);
  if (R < 1 || R > kMaxRows) die("model: engram_late(%d, %d)", pos0, R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  hist.resize(pos0);
  for (int r = 0; r < R; ++r) hist.push_back(tokens[r]);
  ++hist_gen;
  engram_prepare(pos0, R, late.seq);
  late.on = false;
}

void Model::Impl::engram_late_batch(const int32_t* tokens) {
  if (!store) return;
  if (!late.on || !late.batch || late.any) die("model: engram_late_batch with no batch step waiting for its tokens");
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  engram_rows(late.R, tokens, late.pos, late.slot, late.seq,
              late.R > kDecodeRows ? ops::spec_body_rows(late.R) : late.R);
  late.on = false;
}

// B3: a batch verify step's rows, as the device lays them out (spec.cu k_spec_in_batch), from the host's
// copy of the step before's choices
void Model::Impl::engram_late_rows(int R, const int32_t* tok, const int32_t* pos, const int32_t* slot) {
  if (!store) return;
  if (!late.on || !late.batch || !late.any) die("model: engram_late_rows with no batch verify step waiting for its tokens");
  if (R < 1 || R > kMaxRows) die("model: engram_late_rows(%d)", R);
  if (n_steps >= 2) wait_done(n_steps - 2);  // the step before it has read the Engram buffers
  int32_t u[kMaxRows];  // the server's slots -> units
  for (int r = 0; r < R; ++r) u[r] = unit_of[slot[r]];
  engram_rows(R, tok, pos, u, late.seq, ops::spec_body_rows(R));  // wide64: the bucket's rows
  late.on = false;
}

void Model::Impl::engram_prefetch_tokens(int slot, int pos0, const int32_t* tok, int n) {
  static const bool pf_on = !getenv("DSGB10_ENGRAM_PREFETCH") || atoi(getenv("DSGB10_ENGRAM_PREFETCH")) != 0;
  if (!pf_on || !store || !emap || slot < 0 || slot >= nslots || !tok || n <= 0 || pos0 < 0) return;
  const std::vector<int32_t>& h = hist_of(unit_of[slot]);
  const int n_cap = std::min(n, 4096);
  const int ctx = (pos0 <= (int)h.size()) ? std::min(3, pos0) : 0;
  static thread_local std::vector<int32_t> tmp;
  static thread_local std::vector<uint32_t> pf_ids;
  const int64_t nt_max = emap->n_tokens;
  tmp.resize((size_t)(ctx + n_cap));
  for (int i = 0; i < ctx; ++i) {
    const int32_t v = h[pos0 - ctx + i];
    tmp[i] = (v >= 0 && v < nt_max) ? v : -1;
  }
  for (int i = 0; i < n_cap; ++i) {
    const int32_t v = tok[i];
    if (v < -1 || v >= nt_max) return;  // Bug #15 guard: never index emap->token_map OOB from stale SampleOut; -1 is vision
    tmp[ctx + i] = v;
  }
  pf_ids.resize((size_t)n_cap * 2 * kEngramCols);
  engram::hash_positions(*emap, tmp.data(), nullptr, ctx, n_cap, pf_ids.data());
  store->prefetch(0, pf_ids.data(), n_cap);
  store->prefetch(1, pf_ids.data(), n_cap);
}

const ops::SampleOut& Model::Impl::wait(uint64_t n) {
  if (n >= n_steps) die("model: wait for step %llu, %llu launched", (unsigned long long)n, (unsigned long long)n_steps);
  const ops::SampleOut& o = out_h[n % ops::kOutSlots];
  const uint32_t want = (uint32_t)n + 1;
  for (uint32_t spins = 0;; ++spins) {
    const uint32_t s = __atomic_load_n(&o.seq, __ATOMIC_ACQUIRE);
    if (s == want) break;
    if ((int32_t)(s - want) > 0) die("model: the sample of step %llu was overwritten", (unsigned long long)n);
    if ((spins & 0x3fffffu) == 0x3fffffu) {
      const cudaError_t err = cudaStreamQuery(st);
      if (err != cudaSuccess && err != cudaErrorNotReady)
        die("model: rank=%d CUDA error %d (%s) in wait(step=%llu R=%d ctx=%d fl=0x%x gr=%d)",
            rank, (int)err, cudaGetErrorString(err), (unsigned long long)n, last_R, last_ctx, last_flags, last_graph);
    }
  }
  n_done = std::max(n_done, n + 1);
  last_n = n;
  if (route_f) {
    RouteRec r;
    CUDA_CHECK(cudaMemcpy(&r, route_ring + n % kRouteRing, sizeof r, cudaMemcpyDeviceToHost));
    if (r.step == (uint32_t)n) fwrite(&r, sizeof r, 1, route_f), fflush(route_f);
  }
  return o;
}

cudaGraphExec_t Model::Impl::graph(int R, int ctx, bool nohead, bool spec_acc) {
  const int mode = (nohead ? 1 : 0) | (spec_acc ? 2 : 0);
  const auto key = std::make_pair(mode * (kMaxRows + 1) + R, ctx);
  const auto it = graphs.find(key);
  if (it != graphs.end()) return it->second;
  cudaGraph_t g;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  // copy drafts, test only (DSGB10_TF_SOLO=1 with DSGB10_EXACT_SOLO; the tool's teacher-forced runs of ONE session, --batch-tf with
  // DSGB10_TF_SESSROWS): a wide given step runs what the batch step graph's solo bodies run. Never set in serve.
  static const bool tf_solo = getenv("DSGB10_TF_SOLO") && atoi(getenv("DSGB10_TF_SOLO")) > 0;
  g_xbody = tf_solo && exact_solo() && R > kDecodeRows;
  forward(R, ctx, (nohead ? kFlagNoHead : 0) | (spec_acc ? kFlagSpecAccept : 0), nullptr, 0);
  g_xbody = false;
  CUDA_CHECK(cudaStreamEndCapture(st, &g));
  cudaGraphExec_t e;
  CUDA_CHECK(cudaGraphInstantiate(&e, g, cudaGraphInstantiateFlagUseNodePriority));
  CUDA_CHECK(cudaGraphDestroy(g));
  graphs.emplace(key, e);
  return e;
}

void Model::Impl::forward(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  tag_gpu(st, 0, 240); tag_gpu(st, 1, 0);
  const bool sa = (flags & kFlagSpecAccept) && spec != nullptr;
  if (sa) mh_on = true;
  forward_rows(R, ctx, flags, sink, pos0);
  if (sa) {
    mh_on = false;
    tag_gpu(st, 0, 210); tag_gpu(st, 1, 1);
    spec_batch_accept(R);
    tag_gpu(st, 0, 210); tag_gpu(st, 1, 2);
  }
  if (flags & kFlagNoHead) {
    ops::stamp_nohead(in_d, out_h, st);
  } else {
    // the sampler's grid by the row budget: a step of at most 8 rows launches what it did before B4
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, R > kDecodeRows ? R : ops::row_budget(R), dsml_state);
  }
  tag_gpu(st, 0, 250); tag_gpu(st, 1, 9);
}

// ---- stack4: the certified head ------------------------------------------------------------------------------------
namespace {
constexpr int kCertRowsCta = 16;                       // the head GEMV's output rows per CTA (chead: mt 2, wn 1)
constexpr int kCertCtas = kVocabPart / kCertRowsCta;
constexpr int kCertRows = 12;                           // step rows of a certified body, at most (argmax_rows: an even count)
static_assert(kVocabPart % kCertRowsCta == 0 && kMaxSessRows <= kCertRows, "cert");

// Row b = blockIdx.x: xn[b] = an upper bound of ||x_b||_2 (x the normed final hidden); cand[b] = this rank's largest
// lower bound of a logit, coarse - xn B (B[v]: the row's residual norm plus the rounding slack of both kernels).
// Block 0 clears the CTA mask and counts the step.
__global__ void __launch_bounds__(1024) k_cert_lo(const float* C, const bf16* x, const float* B, int R, int vocab0,
                                                  float* xn, comm::ArgMax* cand, uint8_t* mask, uint32_t* stats,
                                                  float bscale, const ops::StepIn* in_d, bool sampled) {
  __shared__ float sw32[32];
  __shared__ int si32[32];
  __shared__ float s_norm;
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    for (int i = t; i < kCertCtas; i += 1024) mask[i] = 0;
    if (t == 0) stats[0] += 1;
  }
  if (b >= R) {
    if (t == 0) cand[b] = comm::ArgMax{-INFINITY, INT_MAX};
    return;
  }
  const int warp = t >> 5, lane = t & 31;
  float s = 0.f;
  for (int i = t; i < kDim; i += 1024) {
    const float v = __bfloat162float(x[(size_t)b * kDim + i]);
    s = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, o));
  if (lane == 0) sw32[warp] = s;
  __syncthreads();
  if (t == 0) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 32; ++w) a = __fadd_rn(a, sw32[w]);
    const float nv = sqrtf(a) * 1.001f * bscale;
    s_norm = nv;
    xn[b] = nv;
  }
  __syncthreads();
  const float n = s_norm;
  const float* c = C + (size_t)b * kVocabPart;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float nscale = n * invT * 1.0001f;
  const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  float m = -INFINITY;
  int mi = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float score =
        use_gum ? (c[i] * invT + ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)))
                : c[i];
    const float lo = score - nscale * B[i];
    if (lo > m) m = lo, mi = vocab0 + i;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float om = __shfl_down_sync(0xffffffffu, m, o);
    const int omi = __shfl_down_sync(0xffffffffu, mi, o);
    if (om > m || (om == m && omi < mi)) m = om, mi = omi;
  }
  if (lane == 0) sw32[warp] = m, si32[warp] = mi;
  __syncthreads();
  if (t == 0) {
    float vm = sw32[0];
    int vmi = si32[0];
#pragma unroll
    for (int w = 1; w < 32; ++w)
      if (sw32[w] > vm || (sw32[w] == vm && si32[w] < vmi)) vm = sw32[w], vmi = si32[w];
    cand[b] = comm::ArgMax{vm - eps, vmi};
  }
}
// Row b: with g[b].v the largest lower bound over the ranks, a vocabulary row whose upper bound reaches it may hold
// the argmax (or Gumbel-max when DSGB10_CERT=2 and T > 0): its CTA's mask byte is set. Every logit of the row becomes
// -inf; the masked exact GEMV then writes the surviving CTAs' logits. Bit-identical to the full BF16X head.
__global__ void __launch_bounds__(1024) k_cert_mask(const float* C, const float* B, const float* xn,
                                                    const comm::ArgMax* g, int R, float* logits, uint8_t* mask,
                                                    uint32_t* stats, int force, const ops::StepIn* in_d, int vocab0,
                                                    bool relax_ok, bool sampled) {
  const int b = blockIdx.x, t = threadIdx.x;
  if (b >= R) return;
  const float T = g[b].v, n = xn[b];
  const bool forced = force > 0 && stats[0] % (uint32_t)force == 0;
  if (b == 0 && t == 0 && forced) stats[6] += 1;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float nscale = n * invT * 1.0001f;
  const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
  const bool all = forced || !(fabsf(T) < INFINITY) || !(n < INFINITY) || !(nscale < INFINITY);
  const float* c = C + (size_t)b * kVocabPart;
  float* l = logits + (size_t)b * kVocabPart;
  for (int i = t; i < kVocabPart; i += 1024) {
    l[i] = relax_ok ? c[i] : -INFINITY;
    const float score =
        use_gum ? (c[i] * invT + ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)))
                : c[i];
    if (all || !(score + nscale * B[i] + eps < T)) mask[i / kCertRowsCta] = 1;
  }
  if (relax_ok && t == 0 && in_d && in_d->spec == ops::kSpecVerify && !in_d->sbatch && b + 1 < R) {
    const int d = in_d->tokens[b + 1];
    if (d >= vocab0 && d < vocab0 + kVocabPart) mask[(d - vocab0) / kCertRowsCta] = 1;
  }
}
// DSGB10_CERT_CHECK: row b's argmax (or Gumbel-max when sampled) in the certified logits against the full head's (l2).
__global__ void __launch_bounds__(1024) k_cert_check(const float* logits, const float* l2, const float* C, const float* B,
                                                     const float* xn, int R, const uint8_t* mask, uint32_t* stats,
                                                     const comm::ArgMax* g, const ops::StepIn* in_d, int vocab0,
                                                     bool sampled) {
  __shared__ float sv[1024], sw[1024], sr[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < kCertCtas; i += 1024) cnt += mask[i] != 0;
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d) {
    const ops::StepSamp& sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float* a = logits + (size_t)b * kVocabPart;
  const float* e = l2 + (size_t)b * kVocabPart;
  const float* c = C + (size_t)b * kVocabPart;
  const float n = xn[b];
  float m1 = -INFINITY, m2 = -INFINITY, rt = 0.f;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float gn =
        use_gum ? ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)) : 0.f;
    const float v1 = use_gum ? (a[i] > -INFINITY ? a[i] * invT + gn : -INFINITY) : a[i];
    const float v2 = use_gum ? (e[i] * invT + gn) : e[i];
    if (v1 > m1) m1 = v1, i1 = i;
    if (v2 > m2) m2 = v2, i2 = i;
    rt = fmaxf(rt, fabsf(c[i] - e[i]) / (n * B[i]));
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2, sr[t] = rt;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
      rt = fmaxf(rt, sr[i]);
    }
    atomicAdd(stats + 1, 1u);
    const bool same = __float_as_uint(m1) == __float_as_uint(m2) && i1 == i2;
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
    atomicMax(stats + 4, __float_as_uint(rt));
  }
}

constexpr int kCertWideTiles = kVocabPart / 8;  // 4040 tiles of 8 vocab rows
constexpr int kCertWideTiles64 = kCertWideTiles / 8;  // 505 64-vocab super-tiles

// DSGB10_CERT_DENSE_MINR (default 160): rows at which cert_head_wide takes the direct dense BF16X
// GEMM instead of coarse FP8 + 4-rank argmax_rows + mask + compact. 256 restores the legacy threshold.
int cert_dense_minr() {
  static const int v = [] {
    const char* e = getenv("DSGB10_CERT_DENSE_MINR");
    if (!e || !*e) return 160;
    return std::min(std::max(atoi(e), 17), kMaxRows + 1);
  }();
  return v;
}

struct CertWorkMeta {
  uint32_t n_active;
  uint32_t tot_tg;
  uint32_t dense_mode;
  uint32_t skip_coarse;
};

__device__ __forceinline__ uint64_t cert_pack_neg_inf() {
  return ((uint64_t)0x007FFFFFu << 32) | (uint32_t)(~((uint32_t)INT_MAX));
}
__device__ __forceinline__ uint64_t cert_pack_argmax_w(float v, int idx) {
  if (v == 0.f) v = 0.f;
  const uint32_t u = __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((uint64_t)ord << 32) | (uint32_t)(~((uint32_t)idx));
}
__device__ __forceinline__ comm::ArgMax cert_unpack_argmax(uint64_t key) {
  const uint32_t ord = (uint32_t)(key >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return comm::ArgMax{__uint_as_float(u), (int)(~(uint32_t)key)};
}
__device__ __forceinline__ float cert_bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float cert_bf16_hi(uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t cert_pack_bf16x2(float a, float b) {
  const __nv_bfloat162 v = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ uint32_t cert_act_scale_byte(float amax) {
  const float s = fmaxf(amax, 1e-30f) * (1.f / 448.f);
  const uint32_t bits = __float_as_uint(s);
  uint32_t e = (bits >> 23) & 0xFFu;
  if (bits & 0x7FFFFFu) ++e;
  return min(max(e, 1u), 254u);
}
__device__ __forceinline__ uint32_t cert_e4m3x4_hw(float a, float b, float c, float d, float inv) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a * inv), "f"(b * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c * inv), "f"(d * inv));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void cert_cp_async16_pred(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cert_ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__host__ __device__ constexpr size_t cert_bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~(size_t)255; }
template <uint32_t M>
__device__ __forceinline__ uint32_t cert_mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}
__device__ __forceinline__ uint4 cert_bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | cert_mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | cert_mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | cert_mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | cert_mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}
__device__ __forceinline__ uint4 cert_ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e,
                                                uint64_t pol) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%5], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%6], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %2, [%7], %8;\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 cert_ldg_bf16x_norm(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%5];\n\t"
      "@!p ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%6];\n\t"
      "@!p ld.global.nc.L1::no_allocate.u32 %2, [%7];\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e));
  return v;
}

// Wave 4B: Fused 2-term RMSNorm + FP8 x8_0 + residual FP8 x8_1 + exact ||x||_2 and ||x - x8_0 - x8_1||_2.
// Eliminates ~99%+ of activation quantization bound error (e_v: 11.1 -> 6.2 logits; 2*e_v: 22.3 -> 12.4 logits!).
__global__ void __launch_bounds__(320, 4)
    k_rmsnorm_5120_cert_fp8_2t(const bf16* __restrict__ x, const bf16* __restrict__ w, int M, float eps, float bscale,
                               bf16* __restrict__ yb, uint8_t* __restrict__ q0_out, uint8_t* __restrict__ qs0_out,
                               uint8_t* __restrict__ q1_out, uint8_t* __restrict__ qs1_out, float* __restrict__ xn,
                               float* __restrict__ xd2) {
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (row >= M) return;
  __shared__ float ws[10], wn[10], wd[10];
  const uint4 v0 = *reinterpret_cast<const uint4*>(x + (size_t)row * 5120 + 8 * tid);
  const uint4 v1 = *reinterpret_cast<const uint4*>(x + (size_t)row * 5120 + 8 * (tid + 320));
  const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w + 8 * tid));
  const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w + 8 * (tid + 320)));

  auto sq8 = [](const uint4& v) {
    const uint32_t* p = &v.x;
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float a = cert_bf16_lo(p[j]), b = cert_bf16_hi(p[j]);
      s = fmaf(a, a, fmaf(b, b, s));
    }
    return s;
  };
  float s = sq8(v0) + sq8(v1);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  if (lane == 0) ws[warp] = s;
  __syncthreads();
  if (tid == 0) {
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) t += ws[i];
    ws[0] = rsqrtf(t * (1.f / 5120.f) + eps);
  }
  __syncthreads();
  const float r = ws[0];

  float sn2 = 0.f, sd2 = 0.f;
  auto emit_2t = [&](const uint4& v, const uint4& wv, int c) {
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    uint32_t p[4];
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      p[j] = cert_pack_bf16x2(cert_bf16_lo(wp[j]) * (cert_bf16_lo(vv[j]) * r),
                              cert_bf16_hi(wp[j]) * (cert_bf16_hi(vv[j]) * r));
      y[2 * j] = cert_bf16_lo(p[j]);
      y[2 * j + 1] = cert_bf16_hi(p[j]);
    }
    *reinterpret_cast<uint4*>(yb + (size_t)row * 5120 + 8 * c) = make_uint4(p[0], p[1], p[2], p[3]);

    float amax0 = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                        fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
    amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
    const uint32_t e0 = cert_act_scale_byte(amax0);
    const float inv0 = __uint_as_float((254u - e0) << 23);
    const uint32_t q00 = cert_e4m3x4_hw(y[0], y[1], y[2], y[3], inv0);
    const uint32_t q01 = cert_e4m3x4_hw(y[4], y[5], y[6], y[7], inv0);
    *reinterpret_cast<uint2*>(q0_out + (size_t)row * 5120 + 8 * c) = make_uint2(q00, q01);
    if ((tid & 3) == 0) qs0_out[(size_t)row * 160 + (c >> 2)] = (uint8_t)e0;

    const float sc0 = dsk::ue8m0_to_f32(e0);
    const uint32_t qw0[2] = {q00, q01};
    float d[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = (uint16_t)(qw0[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float a = y[2 * j], b = y[2 * j + 1];
      sn2 = fmaf(a, a, fmaf(b, b, sn2));
      d[2 * j] = a - dq.x * sc0;
      d[2 * j + 1] = b - dq.y * sc0;
    }

    float amax1 = fmaxf(fmaxf(fmaxf(fabsf(d[0]), fabsf(d[1])), fmaxf(fabsf(d[2]), fabsf(d[3]))),
                        fmaxf(fmaxf(fabsf(d[4]), fabsf(d[5])), fmaxf(fabsf(d[6]), fabsf(d[7]))));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
    amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
    const uint32_t e1 = cert_act_scale_byte(amax1);
    const float inv1 = __uint_as_float((254u - e1) << 23);
    const uint32_t q10 = cert_e4m3x4_hw(d[0], d[1], d[2], d[3], inv1);
    const uint32_t q11 = cert_e4m3x4_hw(d[4], d[5], d[6], d[7], inv1);
    *reinterpret_cast<uint2*>(q1_out + (size_t)row * 5120 + 8 * c) = make_uint2(q10, q11);
    if ((tid & 3) == 0) qs1_out[(size_t)row * 160 + (c >> 2)] = (uint8_t)e1;

    const float sc1 = dsk::ue8m0_to_f32(e1);
    const uint32_t qw1[2] = {q10, q11};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint16_t pair = (uint16_t)(qw1[j >> 1] >> (16 * (j & 1)));
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
      const float2 dq = __half22float2(*reinterpret_cast<const __half2*>(&h2));
      const float ra = d[2 * j] - dq.x * sc1;
      const float rb = d[2 * j + 1] - dq.y * sc1;
      sd2 = fmaf(ra, ra, fmaf(rb, rb, sd2));
    }
  };
  emit_2t(v0, w0, tid);
  emit_2t(v1, w1, tid + 320);

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sn2 += __shfl_xor_sync(0xffffffffu, sn2, o);
    sd2 += __shfl_xor_sync(0xffffffffu, sd2, o);
  }
  if (lane == 0) wn[warp] = sn2, wd[warp] = sd2;
  __syncthreads();
  if (tid == 0) {
    float tn = 0.f, td = 0.f;
#pragma unroll
    for (int i = 0; i < 10; ++i) tn += wn[i], td += wd[i];
    const float rn = sqrtf(tn) * 1.001f * bscale;
    const float rd = sqrtf(td) * 1.001f * bscale;
    xn[row] = isfinite(rn) ? nextafterf(rn, INFINITY) : INFINITY;
    xd2[row] = isfinite(rd) ? nextafterf(rd, INFINITY) : INFINITY;
  }
}

// 1-CTA setup for Wide CERT=2: fills per-row CertWideRow metadata, clears/initializes mask2d & g64_mask,
// initializes cand64[R_even], and decides device-side skip_coarse (CUDA-graph safe, identical on all 4 ranks).
__global__ void __launch_bounds__(512) k_cert_wide_init(const float* __restrict__ xn, const float* __restrict__ xd,
                                                        int R, int R_even, const ops::StepIn* __restrict__ in_d,
                                                        bool sampled, bool relax_solo, bool relax_batch, int force,
                                                        bool allow_skip, int dense_minr,
                                                        dsk::CertWideRow* __restrict__ wrow,
                                                        uint64_t* __restrict__ cand64,
                                                        uint64_t* __restrict__ mask2d,
                                                        uint64_t* __restrict__ g64_mask,
                                                        CertWorkMeta* __restrict__ meta, uint32_t* __restrict__ stats) {
  const int t = threadIdx.x;
  const bool relax_ok = (in_d && in_d->sbatch) ? relax_batch : relax_solo;
  __shared__ uint32_t s_forced, s_fb_cnt, s_gum_cnt, s_live_cnt;
  if (t == 0) {
    const uint32_t step = stats[0] + 1u;
    stats[0] = step;
    const bool f = (force > 0) && (step % (uint32_t)force == 0u);
    s_forced = f ? 1u : 0u;
    if (f) stats[6] += 1u;
    s_fb_cnt = 0u;
    s_gum_cnt = 0u;
    s_live_cnt = 0u;
  }
  __syncthreads();
  const bool forced = s_forced != 0u;
  const uint64_t neg_inf = cert_pack_neg_inf();
  for (int b = t; b < R_even; b += blockDim.x) cand64[b] = neg_inf;
  uint32_t my_fb = 0u, my_gum = 0u, my_live = 0u;
  for (int b = t; b < R; b += blockDim.x) {
    bool use_gum = false;
    bool fb = forced;
    bool is_live = true;
    bool pad = false;
    float invT = 1.f;
    uint64_t base = 0ull;
    if (in_d) {
      const int live_R = in_d->rows;
      if (b < live_R) {
        const ops::StepSamp sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
        const float T = sp.temperature;
        const bool greedy = !(T > 0.f);
        const int top_k = sp.top_k > 0 ? (sp.top_k & ops::kSampTopKMask) : 0;
        const bool trunc = !greedy && (top_k > 0 || sp.top_p < 1.f);
        const int n_top = min(max(sp.n_top, 0), ops::kTopLogprobs);
        if (trunc || n_top > 0 || (!greedy && !sampled) || (relax_ok && in_d->spec == ops::kSpecVerify)) {
          fb = true;
        } else if (!greedy) {
          use_gum = true;
          invT = 1.f / T;
          base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
        }
      } else {
        is_live = false;
        pad = true;
      }
    }
    const float xn_s = xn[b] * invT * 1.0005f;
    const float xd_s = xd[b] * invT * 1.0005f;
    const float eps = use_gum ? fmaxf(2e-3f, 2e-3f * invT) : 1e-3f;
    if (!(xn_s < INFINITY) || !(xd_s < INFINITY) || !(invT < INFINITY) || !(eps < INFINITY)) fb = true;
    dsk::CertWideRow rm;
    rm.xn = xn_s;
    rm.xd = xd_s;
    rm.invT = invT;
    rm.eps = eps;
    rm.base = base;
    rm.flags = (use_gum ? 1u : 0u) | (fb ? 2u : 0u) | (pad ? 4u : 0u);
    rm.pad = 0u;
    wrow[b] = rm;
    if (is_live) {
      ++my_live;
      if (fb) ++my_fb;
      if (use_gum) ++my_gum;
    }
  }
  if (my_live) atomicAdd(&s_live_cnt, my_live);
  if (my_fb) atomicAdd(&s_fb_cnt, my_fb);
  if (my_gum) atomicAdd(&s_gum_cnt, my_gum);
  __syncthreads();

  // At R > 128 under T=1.0 Gumbel-Max or fallback, direct 4-slot dense64 (2.07..4.54 ms) beats coarse+masked2d
  // across every entropy regime. Also skip coarse at any R when 100% of live rows require fallback (top_p<1/top_k/n_top).
  const bool all_fb = (s_live_cnt > 0u && s_fb_cnt == s_live_cnt) || forced;
  const bool skip_coarse = allow_skip && (all_fb || R >= dense_minr || (R > 64 && s_fb_cnt > 0u) || (R >= 32 && s_gum_cnt >= 12u));
  const uint64_t fill_val = skip_coarse ? ~0ull : 0ull;
  for (int i = t; i < kCertWideTiles; i += blockDim.x) mask2d[i] = fill_val;
  if (skip_coarse) {
    for (int i = t; i < kCertWideTiles64; i += blockDim.x) g64_mask[i] = ~0ull;
  }
  if (t == 0) {
    meta->n_active = skip_coarse ? (uint32_t)kCertWideTiles : 0u;
    meta->tot_tg = 0u;
    meta->dense_mode = skip_coarse ? 1u : 0u;
    meta->skip_coarse = skip_coarse ? 1u : 0u;
  }
}

// Wave 4B: Unified 1-term & 2-term FP8xFP8 coarse LM-head GEMM with instant device-side skip_coarse exit.
template <int BM, int BN, int WM, int WN, int STAGES, bool TWO_TERM>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, 2)
    k_gemm_fp8_cert_coarse_w4b(const uint8_t* __restrict__ xq0, const uint8_t* __restrict__ xs0,
                               const uint8_t* __restrict__ xq1, const uint8_t* __restrict__ xs1, int M,
                               const uint8_t* __restrict__ W8, const uint8_t* __restrict__ S8, int N, int K, int vocab0,
                               const float* __restrict__ Bw, const float* __restrict__ Bw8,
                               const dsk::CertWideRow* __restrict__ row_meta, const CertWorkMeta* __restrict__ meta,
                               uint64_t* __restrict__ cand64, float* __restrict__ htile, float* __restrict__ clog_out) {
  if (meta->skip_coarse != 0u) return;
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = (TWO_TERM ? 2 * SA : SA) + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  extern __shared__ __align__(128) uint8_t smem_c4[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64, KB = K / 32;
  const int m0 = (int)blockIdx.x * BM;
  const int n_base = (int)blockIdx.y * BN;

  const uint8_t *a0src[ACH], *a1src[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    const size_t off = (size_t)(aok[j] ? row : 0) * K + 16 * c;
    a0src[j] = xq0 + off;
    if constexpr (TWO_TERM) a1src[j] = xq1 + off;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n_base + r;
    bsrc[j] = W8 + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = (TWO_TERM ? 2 * SA : SA) + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t *sfa0_p[MI], *sfa1_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa0_p[mi] = reinterpret_cast<const uint16_t*>(xs0 + (size_t)row * KB);
    if constexpr (TWO_TERM) sfa1_p[mi] = reinterpret_cast<const uint16_t*>(xs1 + (size_t)row * KB);
  }
  constexpr int NSFB = (NI + 3) / 4;
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int s = 0; s < NSFB; ++s) {
    const int n = n_base + wn * WN + s * 32;
    sfb_p[s] = reinterpret_cast<const uint16_t*>(S8 + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa0_n[MI], sfa1_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      sfa0_n[mi] = __ldg(sfa0_p[mi] + kt);
      if constexpr (TWO_TERM) sfa1_n[mi] = __ldg(sfa1_p[mi] + kt);
    }
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb_n[s] = __ldg(sfb_p[s] + kt);
  };
  const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(smem_c4);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) {
      cert_cp_async16_pred(s0 + adst[j], a0src[j] + kt * 64, aok[j]);
      if constexpr (TWO_TERM) cert_cp_async16_pred(s0 + SA + adst[j], a1src[j] + kt * 64, aok[j]);
    }
#pragma unroll
    for (int j = 0; j < BCH; ++j) cert_cp_async16_pred(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    dsk::cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa0[MI], sfa1[MI], sfb[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      sfa0[mi] = sfa0_n[mi];
      if constexpr (TWO_TERM) sfa1[mi] = sfa1_n[mi];
    }
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb[s] = sfb_n[s];
    if (kt + 1 < KT) load_sf(kt + 1);
    dsk::cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      dsk::cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG;
    const uint32_t sa1 = sa0 + SA;
    const uint32_t sb0 = TWO_TERM ? (sa1 + SA) : (sa0 + SA);
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t bfr[NI][2];
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        cert_ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
                   bfr[2 * nj + 1][1]);
      }
      uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        cert_ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            dsk::mma_e4m3_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                                    sfa0[mi], sfb[ni >> 2]);
          else
            dsk::mma_e4m3_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                                    sfa0[mi], sfb[ni >> 2]);
        }
      if constexpr (TWO_TERM) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
          cert_ldsm4(sa1 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi)
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if (kb == 0)
              dsk::mma_e4m3_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                                      sfa1[mi], sfb[ni >> 2]);
            else
              dsk::mma_e4m3_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                                      sfa1[mi], sfb[ni >> 2]);
          }
      }
    }
  }
  dsk::cp_async_wait<0>();

  const int n_tiles_tot = N >> 3;
  const int nt_base = (n_base + wn * WN) >> 3;
  const uint32_t qmask = 0xFu << (4 * g);
  float2 bw_v[NI], b8_v[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
    bw_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw + v0));
    b8_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw8 + v0));
  }
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m0 + wm * WM + mi * 16 + g + 8 * h;
      if (r < M) {
        const dsk::CertWideRow rm = row_meta[r];
        if ((rm.flags & 4u) != 0u) continue;
        const bool skip_fb = (rm.flags & 2u) != 0u;
        const bool use_gum = (rm.flags & 1u) != 0u;
        if (clog_out) {
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            *reinterpret_cast<float2*>(clog_out + (size_t)r * N + v0) = make_float2(c0, c1);
          }
        }
        if (!skip_fb) {
          float best_lo = -INFINITY;
          int best_id = 0x7fffffff;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            float s0 = c0, s1 = c1;
            if (use_gum) {
              s0 = c0 * rm.invT + ops::gumbel_noise(ops::mix64(rm.base + (uint64_t)(vocab0 + v0) * 0xD1B54A32D192ED03ull));
              s1 = c1 * rm.invT + ops::gumbel_noise(ops::mix64(rm.base + (uint64_t)(vocab0 + v0 + 1) * 0xD1B54A32D192ED03ull));
            }
            const float e0 = fmaf(rm.xn, bw_v[ni].x, rm.xd * b8_v[ni].x);
            const float e1 = fmaf(rm.xn, bw_v[ni].y, rm.xd * b8_v[ni].y);
            const float lo0 = s0 - e0, lo1 = s1 - e1;
            if (lo0 > best_lo || (lo0 == best_lo && vocab0 + v0 < best_id)) best_lo = lo0, best_id = vocab0 + v0;
            if (lo1 > best_lo || (lo1 == best_lo && vocab0 + v0 + 1 < best_id)) best_lo = lo1, best_id = vocab0 + v0 + 1;
            const float h0 = s0 + e0 + rm.eps, h1 = s1 + e1 + rm.eps;
            float hi_t = (isnan(h0) || isnan(h1)) ? INFINITY : fmaxf(h0, h1);
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 1));
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 2));
            if (t == 0) htile[(size_t)r * n_tiles_tot + nt_base + ni] = hi_t;
          }
#pragma unroll
          for (int o = 1; o <= 2; o <<= 1) {
            const float ov = __shfl_xor_sync(qmask, best_lo, o);
            const int oi = __shfl_xor_sync(qmask, best_id, o);
            if (ov > best_lo || (ov == best_lo && oi < best_id)) best_lo = ov, best_id = oi;
          }
          if (t == 0) {
            const float vc = best_lo - rm.eps;
            if (vc > -INFINITY && !isnan(vc)) {
              const uint64_t key = cert_pack_argmax_w(vc, best_id);
              if (key > *reinterpret_cast<const volatile uint64_t*>(cand64 + r))
                atomicMax(reinterpret_cast<unsigned long long*>(cand64 + r), (unsigned long long)key);
            }
          }
        }
      }
    }
  }
}

__global__ void __launch_bounds__(512) k_cert_wide_unpack(const uint64_t* __restrict__ cand64,
                                                          comm::ArgMax* __restrict__ cand, int R_even) {
  for (int b = threadIdx.x; b < R_even; b += blockDim.x) cand[b] = cert_unpack_argmax(cand64[b]);
}

// 2D-mask + dead-tile -INFINITY writer for Wide CERT=2: G * 4 CTAs (4 sub-blocks per 16-row group).
__global__ void __launch_bounds__(256) k_cert_mask_wide(const float* __restrict__ htile,
                                                        const comm::ArgMax* __restrict__ gcand,
                                                        const dsk::CertWideRow* __restrict__ wrow,
                                                        const CertWorkMeta* __restrict__ meta, int R,
                                                        float* __restrict__ logits, uint64_t* __restrict__ mask2d) {
  if (meta->skip_coarse != 0u) return;
  const int q = blockIdx.x >> 2;
  const int sub = blockIdx.x & 3;
  const int r0 = q * 16;
  if (r0 >= R) return;
  const int nr = min(16, R - r0);
  __shared__ float s_T[16];
  __shared__ uint32_t s_group_fb, s_pad;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) s_group_fb = 0u, s_pad = 0u;
  __syncthreads();
  if (tid < nr) {
    const dsk::CertWideRow wr = wrow[r0 + tid];
    if ((wr.flags & 4u) != 0u) {
      atomicOr(&s_pad, 1u << tid);
    } else {
      const float Tv = gcand[r0 + tid].v;
      s_T[tid] = Tv;
      const bool fb = ((wr.flags & 2u) != 0u) || !(fabsf(Tv) < INFINITY);
      if (fb) atomicOr(&s_group_fb, 1u);
    }
  }
  __syncthreads();

  const bool group_fb = s_group_fb != 0u;
  const uint64_t qbit = 1ull << q;
  const int t_start = (kCertWideTiles * sub) / 4;
  const int t_end = (kCertWideTiles * (sub + 1)) / 4;
  const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);

  for (int tb = t_start + warp * 16; tb < t_end; tb += 8 * 16) {
    const int n_rem = min(16, t_end - tb);
    bool alive = false;
    if (lane < n_rem) {
      const int ti = tb + lane;
      if (group_fb) {
        alive = true;
      } else {
        for (int dr = 0; dr < nr; ++dr) {
          if (((s_pad >> dr) & 1u) != 0u) continue;
          if (!(htile[(size_t)(r0 + dr) * kCertWideTiles + ti] < s_T[dr])) {
            alive = true;
            break;
          }
        }
      }
      if (alive) atomicOr(reinterpret_cast<unsigned long long*>(mask2d + ti), (unsigned long long)qbit);
    }
    const uint32_t amask = __ballot_sync(0xffffffffu, alive);
    if (amask != 0xFFFFu) {
      const int t_off = lane >> 1;
      if (t_off < n_rem && ((amask >> t_off) & 1u) == 0u) {
        const int col = 8 * tb + 4 * lane;
        for (int dr = 0; dr < nr; ++dr) {
          *reinterpret_cast<float4*>(logits + (size_t)(r0 + dr) * kVocabPart + col) = neg_inf4;
        }
      }
    }
  }
}

// 1-CTA compact active-tile list + 64-vocab super-tile mask + adaptive sparse/dense64 selector (~2 us).
__global__ void __launch_bounds__(512) k_cert_compact_wide(const uint64_t* __restrict__ mask2d, int M,
                                                           int* __restrict__ active_tiles,
                                                           uint64_t* __restrict__ g64_mask,
                                                           CertWorkMeta* __restrict__ meta) {
  if (meta->skip_coarse != 0u) return;
  const int tid = threadIdx.x;
  __shared__ uint32_t s_cnt, s_tg;
  if (tid == 0) { s_cnt = 0u; s_tg = 0u; }
  __syncthreads();
  uint32_t my_tg = 0u;
  for (int b = tid; b < kCertWideTiles64; b += 512) {
    uint64_t om = 0ull;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int ti = b * 8 + j;
      const uint64_t m = mask2d[ti];
      if (m != 0ull) {
        om |= m;
        my_tg += (uint32_t)__popcll(m);
        const uint32_t idx = atomicAdd(&s_cnt, 1u);
        active_tiles[idx] = ti;
      }
    }
    g64_mask[b] = om;
  }
  if (my_tg) atomicAdd(&s_tg, my_tg);
  __syncthreads();
  if (tid == 0) {
    meta->n_active = s_cnt;
    meta->tot_tg = s_tg;
    const uint32_t dense_thresh = 5000u + 25u * (uint32_t)M;
    meta->dense_mode = (M >= 64 && s_tg > dense_thresh) ? 1u : 0u;
  }
}

// Wave 4B: Compact active-tile sparse BF16X GEMM (grid=192 strided, zero dead CTAs, zero atomicAdd contention).
__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_sparse(const bf16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                        const uint64_t* __restrict__ mask2d, const int* __restrict__ active_tiles,
                        const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta->dense_mode != 0u) return;
  const uint32_t n_active = meta->n_active;
  if (blockIdx.x >= n_active) return;

  constexpr int BG = 8;
  __shared__ float red[8][4][16][8];
  __shared__ int s_qg[BG];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int P = K / 32;
  const size_t T = (size_t)(N / 8) * P;
  const int p0 = (warp * P) >> 3, p1 = ((warp + 1) * P) >> 3;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + cert_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint64_t pol_ef = dsk::l2_policy_ef();
  uint64_t pol_norm;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));

  for (uint32_t idx = blockIdx.x; idx < n_active; idx += gridDim.x) {
    const int ti = active_tiles[idx];
    uint64_t m = mask2d[ti];
    const int n0 = ti * 8;
    const uint8_t* wrow = W + (size_t)ti * P * 256 + 8 * lane;
    const uint8_t* srow = W + T * 256 + (size_t)ti * P * 128 + 4 * lane;
    const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)ti * P;

    auto load_w = [&](int p, uint32_t& h_out, uint64_t pol) -> uint4 {
      const uint32_t h = __ldg(hrow + p);
      h_out = h;
      return cert_ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                            wrow + (size_t)p * 256, srow + (size_t)p * 128, pol);
    };

    while (m != 0ull) {
      int qg[BG];
      int nb = 0;
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) {
        if (m != 0ull) {
          const int q = __ffsll((long long)m) - 1;
          m &= m - 1ull;
          qg[bi] = q;
          if (tid == 0) s_qg[bi] = q;
          ++nb;
        } else {
          qg[bi] = 0;
        }
      }
      const uint64_t pol = (m == 0ull) ? pol_ef : pol_norm;
      float c[BG][4];
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) c[bi][0] = c[bi][1] = c[bi][2] = c[bi][3] = 0.f;

      uint32_t h_cur = 0;
      uint4 b_cur = load_w(p0, h_cur, pol);
      if (nb == 1) {
        const int gr0 = qg[0] * 16 + g, gr1 = gr0 + 8;
        const bool ok0 = gr0 < M, ok1 = gr1 < M;
        const bf16* x0 = x + (size_t)(ok0 ? gr0 : 0) * K + 8 * t;
        const bf16* x1 = x + (size_t)(ok1 ? gr1 : 0) * K + 8 * t;
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt; h_cur = h_nxt;
          const uint4 a = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + p * 32)) : make_uint4(0, 0, 0, 0);
          const uint4 a2 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + p * 32)) : make_uint4(0, 0, 0, 0);
          dsk::mma_bf16(c[0], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
          dsk::mma_bf16(c[0], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
        }
      } else if (nb <= 4) {
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt; h_cur = h_nxt;
#pragma unroll
          for (int bi = 0; bi < 4; ++bi) {
            if (bi < nb) {
              const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
              const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr0 * K + p * 32 + 8 * t))
                                      : make_uint4(0, 0, 0, 0);
              const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr1 * K + p * 32 + 8 * t))
                                       : make_uint4(0, 0, 0, 0);
              dsk::mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
              dsk::mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
            }
          }
        }
      } else {
        for (int p = p0; p < p1; ++p) {
          uint32_t h_nxt = 0;
          uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
          const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
          b_cur = b_nxt; h_cur = h_nxt;
#pragma unroll
          for (int bi = 0; bi < BG; ++bi) {
            if (bi < nb) {
              const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
              const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr0 * K + p * 32 + 8 * t))
                                      : make_uint4(0, 0, 0, 0);
              const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr1 * K + p * 32 + 8 * t))
                                       : make_uint4(0, 0, 0, 0);
              dsk::mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
              dsk::mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
            }
          }
        }
      }
      for (int base = 0; base < nb; base += 4) {
        const int cnt = (nb - base < 4) ? (nb - base) : 4;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
          const int bi = base + sub;
          if (bi < nb) {
            float c0, c1, c2, c3;
            switch (bi) {
              case 0:  c0 = c[0][0];  c1 = c[0][1];  c2 = c[0][2];  c3 = c[0][3];  break;
              case 1:  c0 = c[1][0];  c1 = c[1][1];  c2 = c[1][2];  c3 = c[1][3];  break;
              case 2:  c0 = c[2][0];  c1 = c[2][1];  c2 = c[2][2];  c3 = c[2][3];  break;
              case 3:  c0 = c[3][0];  c1 = c[3][1];  c2 = c[3][2];  c3 = c[3][3];  break;
              case 4:  c0 = c[4][0];  c1 = c[4][1];  c2 = c[4][2];  c3 = c[4][3];  break;
              case 5:  c0 = c[5][0];  c1 = c[5][1];  c2 = c[5][2];  c3 = c[5][3];  break;
              case 6:  c0 = c[6][0];  c1 = c[6][1];  c2 = c[6][2];  c3 = c[6][3];  break;
              default: c0 = c[7][0];  c1 = c[7][1];  c2 = c[7][2];  c3 = c[7][3];  break;
            }
            red[warp][sub][g][2 * t] = c0;
            red[warp][sub][g][2 * t + 1] = c1;
            red[warp][sub][g + 8][2 * t] = c2;
            red[warp][sub][g + 8][2 * t + 1] = c3;
          }
        }
        __syncthreads();
        for (int j = tid; j < cnt * 128; j += 256) {
          const int sub = j >> 7, r = (j >> 3) & 15, col = j & 7;
          const int gr = s_qg[base + sub] * 16 + r;
          if (gr < M) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sum += red[w][sub][r][col];
            yf[(size_t)gr * N + n0 + col] = sum;
          }
        }
        __syncthreads();
      }
    }
  }
}

// Single-read wide BF16X head for R <= 256 (BM=256, BN=32, 2-slot sA/sB = 36 KiB, 2 CTAs/SM):
// grid=(1, kVocabPart/32) reads every 8-row weight tile exactly once (evict_first), no redundant
// M-tile pass over the 261 MB head and no dead half-tile MMAs. 0-bit diff vs k_cert_bf16x_dense64.
__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_dense32(const bf16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                         const uint64_t* __restrict__ mask2d, const uint64_t* __restrict__ g64_mask,
                         const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta && meta->dense_mode == 0u) return;
  const int nb = (int)blockIdx.y;  // BM=256 covers all rows (R <= 256)
  const int n_base = nb * 32;
  if (g64_mask && g64_mask[nb >> 1] == 0ull) return;
  if (mask2d) {
    // Exact 32-vocab half-super-tile skip: mask2d[ti] is a 64-bit mask of 16-row groups for 8-vocab tile ti.
    // Check all 4 sub-tiles (nb*4..nb*4+3) over every 64-row group (4 mask bits each; R <= 256 -> up to 4).
    const int ng64 = (M + 63) / 64;
    uint64_t om = 0ull;
#pragma unroll
    for (int j = 0; j < 4; ++j) om |= mask2d[nb * 4 + j];
    if (ng64 < 16) om &= (1ull << (4 * ng64)) - 1ull;
    if (om == 0ull) return;
  }

  __shared__ __align__(16) bf16 sA[2][256][32];
  __shared__ __align__(16) uint4 sB[2][32][4];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp & 3, wn = warp >> 2;  // 4x2 warps -> WM=64 (MI=4), WN=16 (NI=2)
  const int P = K / 32;
  const size_t T = (size_t)(N / 8) * P;
  const int ti_load = nb * 4 + (warp & 3);  // only warps 0..3 load (clamped for warps 4..7)
  const uint8_t* wrow = W + (size_t)ti_load * P * 256 + 8 * lane;
  const uint8_t* srow = W + T * 256 + (size_t)ti_load * P * 128 + 4 * lane;
  const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)ti_load * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + cert_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint64_t pol_ef = dsk::l2_policy_ef();

  auto load_w = [&](int p, uint32_t& h_out) -> uint4 {
    const uint32_t h = __ldg(hrow + p);
    h_out = h;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512);
    const uint8_t* sp = wrow + (size_t)p * 256;
    const uint8_t* ep = srow + (size_t)p * 128;
    return cert_ldg_bf16x(h, rp, sp, ep, pol_ef);
  };

  auto stage_a = [&](int sl, int p) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int i = tid + j * 256, sr = i >> 2, sc = (i & 3) * 8;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(&sA[sl][sr][sc]);
      cert_cp_async16_pred(dst, x + (size_t)(sr < M ? sr : 0) * K + p * 32 + sc, sr < M);
    }
    dsk::cp_async_commit();
  };

  float acc[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  stage_a(0, 0);
  if (P > 1) stage_a(1, 1);
  uint32_t h_cur = 0, h_nxt = 0;
  uint4 b_cur = make_uint4(0, 0, 0, 0), b_nxt = make_uint4(0, 0, 0, 0);
  if (warp < 4) {
    b_cur = load_w(0, h_cur);
    if (P > 1) b_nxt = load_w(1, h_nxt);
  }

  for (int p = 0; p < P; ++p) {
    const int aslot = p & 1, bslot = p & 1;
    if (warp < 4) {
      const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
      b_cur = b_nxt;
      h_cur = h_nxt;
      if (p + 2 < P) b_nxt = load_w(p + 2, h_nxt);
      sB[bslot][warp * 8 + g][t] = wv;
    }
    if (p + 1 < P) dsk::cp_async_wait<1>();
    else dsk::cp_async_wait<0>();
    __syncthreads();

    uint4 bv[2];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) bv[ni] = sB[bslot][wn * 16 + ni * 8 + g][t];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (wm * 64 + mi * 16 >= M) break;
      const int gr0 = wm * 64 + mi * 16 + g;
      const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[aslot][gr0][8 * t]);
      const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[aslot][gr0 + 8][8 * t]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        dsk::mma_bf16(acc[mi][ni], a0.x, a1.x, a0.y, a1.y, bv[ni].x, bv[ni].y);
        dsk::mma_bf16(acc[mi][ni], a0.z, a1.z, a0.w, a1.w, bv[ni].z, bv[ni].w);
      }
    }
    if (p + 2 < P) {
      __syncthreads();
      stage_a(aslot, p + 2);
    }
  }

#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int ti = nb * 4 + wn * 2 + ni;
    const uint64_t tm = mask2d ? mask2d[ti] : ~0ull;
    const int col = n_base + wn * 16 + ni * 8 + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int q = wm * 4 + mi;
      if ((tm >> q) & 1ull) {
        const int r0 = wm * 64 + mi * 16 + g;
        if (r0 < M) *reinterpret_cast<float2*>(yf + (size_t)r0 * N + col) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        const int r1 = r0 + 8;
        if (r1 < M) *reinterpret_cast<float2*>(yf + (size_t)r1 * N + col) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

// Wave 4B: 2D-Tiled High-Occupancy (BM=128, BN=64, 4-slot sA + 2-slot sB = 40 KB, REG=112 -> 2 CTAs/SM)
// Masked/Full BF16X Head GEMM: 0-bit diff vs gemm_bf16x_head, 2.3x faster at R=896 (4.54 ms vs 10.40 ms)!
__global__ void __launch_bounds__(256, 2)
    k_cert_bf16x_dense64(const bf16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                         const uint64_t* __restrict__ mask2d, const uint64_t* __restrict__ g64_mask,
                         const CertWorkMeta* __restrict__ meta, float* __restrict__ yf) {
  if (meta && meta->dense_mode == 0u) return;
  const int mb = (int)blockIdx.x, nb = (int)blockIdx.y;  // swap_xy: M-tiles share W in L2!
  const int m0 = mb * 128, n_base = nb * 64;
  if (g64_mask) {
    const uint64_t om = (g64_mask[nb] >> (mb * 8)) & 0xFFull;
    if (om == 0ull) return;
  }

  __shared__ __align__(16) bf16 sA[4][128][32];
  __shared__ __align__(16) uint4 sB[2][64][4];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp & 3, wn = warp >> 2;  // 4x2 warps -> WM=32 (MI=2), WN=32 (NI=4)
  const int P = K / 32;
  const size_t T = (size_t)(N / 8) * P;
  const int ti_load = nb * 8 + warp;
  const uint8_t* wrow = W + (size_t)ti_load * P * 256 + 8 * lane;
  const uint8_t* srow = W + T * 256 + (size_t)ti_load * P * 128 + 4 * lane;
  const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)ti_load * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + cert_bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const bool last_mb = (mb + 1 == (int)gridDim.x);
  const uint64_t pol_ef = dsk::l2_policy_ef();

  auto load_w = [&](int p, uint32_t& h_out) -> uint4 {
    const uint32_t h = __ldg(hrow + p);
    h_out = h;
    const uint8_t* rp = reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512);
    const uint8_t* sp = wrow + (size_t)p * 256;
    const uint8_t* ep = srow + (size_t)p * 128;
    return last_mb ? cert_ldg_bf16x(h, rp, sp, ep, pol_ef) : cert_ldg_bf16x_norm(h, rp, sp, ep);
  };

  auto stage_a = [&](int sl, int p) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + j * 256, sr = i >> 2, sc = (i & 3) * 8, gr = m0 + sr;
      const uint32_t dst = (uint32_t)__cvta_generic_to_shared(&sA[sl][sr][sc]);
      cert_cp_async16_pred(dst, x + (size_t)(gr < M ? gr : 0) * K + p * 32 + sc, gr < M);
    }
    dsk::cp_async_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  stage_a(0, 0);
  if (P > 1) stage_a(1, 1);
  uint32_t h_cur = 0;
  uint4 b_cur = load_w(0, h_cur);

  int aslot = 0, bslot = 0;
  for (int p = 0; p < P; ++p) {
    uint32_t h_nxt = 0;
    uint4 b_nxt = (p + 1 < P) ? load_w(p + 1, h_nxt) : make_uint4(0, 0, 0, 0);
    const uint4 wv = ((int)h_cur >= 0) ? cert_bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
    b_cur = b_nxt; h_cur = h_nxt;
    sB[bslot][warp * 8 + g][t] = wv;

    if (p + 2 < P) {
      stage_a((aslot + 2) & 3, p + 2);
      dsk::cp_async_wait<2>();
    } else if (p + 1 < P) {
      dsk::cp_async_wait<1>();
    } else {
      dsk::cp_async_wait<0>();
    }
    __syncthreads();

    uint4 bv[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) bv[ni] = sB[bslot][wn * 32 + ni * 8 + g][t];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[aslot][wm * 32 + mi * 16 + g][8 * t]);
      const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[aslot][wm * 32 + mi * 16 + g + 8][8 * t]);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        dsk::mma_bf16(acc[mi][ni], a0.x, a1.x, a0.y, a1.y, bv[ni].x, bv[ni].y);
        dsk::mma_bf16(acc[mi][ni], a0.z, a1.z, a0.w, a1.w, bv[ni].z, bv[ni].w);
      }
    }
    aslot = (aslot + 1) & 3;
    bslot ^= 1;
  }

#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int ti = nb * 8 + wn * 4 + ni;
    const uint64_t tm = mask2d ? mask2d[ti] : ~0ull;
    const int col = n_base + wn * 32 + ni * 8 + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int q = mb * 8 + wm * 2 + mi;
      if ((tm >> q) & 1ull) {
        const int r0 = m0 + wm * 32 + mi * 16 + g;
        if (r0 < M) *reinterpret_cast<float2*>(yf + (size_t)r0 * N + col) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
        const int r1 = r0 + 8;
        if (r1 < M) *reinterpret_cast<float2*>(yf + (size_t)r1 * N + col) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
      }
    }
  }
}

__global__ void __launch_bounds__(1024) k_cert_check_wide(const float* logits, const float* l2, int R,
                                                          const uint64_t* mask2d, uint32_t* stats,
                                                          const comm::ArgMax* g, const ops::StepIn* in_d,
                                                          int vocab0, bool sampled) {
  __shared__ float sv[1024], sw[1024];
  __shared__ int si[1024], sj[1024];
  const int b = blockIdx.x, t = threadIdx.x;
  if (b == 0) {
    int cnt = 0;
    for (int i = t; i < kCertWideTiles; i += 1024) cnt += (mask2d[i] != 0ull);
    si[t] = cnt;
    __syncthreads();
    if (t == 0) {
      int tot = 0;
      for (int i = 0; i < 1024; ++i) tot += si[i];
      stats[3] += (uint32_t)tot;
      if ((uint32_t)tot > stats[5]) stats[5] = (uint32_t)tot;
    }
    __syncthreads();
  }
  if (b >= R) return;
  if (in_d && b >= in_d->rows) return;
  bool use_gum = false;
  float invT = 1.f;
  uint64_t base = 0;
  if (sampled && in_d && b < in_d->rows) {
    const ops::StepSamp sp = in_d->samp[min(max(in_d->sess[b], 0), ops::kMaxSess - 1)];
    if (sp.temperature > 0.f) {
      use_gum = true;
      invT = 1.f / sp.temperature;
      base = ops::mix64(sp.seed) ^ ((uint64_t)(uint32_t)in_d->pos[b] * 0x9E3779B97F4A7C15ull);
    }
  }
  const float* a = logits + (size_t)b * kVocabPart;
  const float* e = l2 + (size_t)b * kVocabPart;
  float m1 = -INFINITY, m2 = -INFINITY;
  int i1 = INT_MAX, i2 = INT_MAX;
  for (int i = t; i < kVocabPart; i += 1024) {
    const float gn =
        use_gum ? ops::gumbel_noise(ops::mix64(base + (uint64_t)(vocab0 + i) * 0xD1B54A32D192ED03ull)) : 0.f;
    const float v1 = use_gum ? (a[i] > -INFINITY ? a[i] * invT + gn : -INFINITY) : a[i];
    const float v2 = use_gum ? (e[i] * invT + gn) : e[i];
    if (v1 > m1) m1 = v1, i1 = i;
    if (v2 > m2) m2 = v2, i2 = i;
  }
  sv[t] = m1, si[t] = i1, sw[t] = m2, sj[t] = i2;
  __syncthreads();
  if (t == 0) {
    for (int i = 1; i < 1024; ++i) {
      if (sv[i] > m1 || (sv[i] == m1 && si[i] < i1)) m1 = sv[i], i1 = si[i];
      if (sw[i] > m2 || (sw[i] == m2 && sj[i] < i2)) m2 = sw[i], i2 = sj[i];
    }
    atomicAdd(stats + 1, 1u);
    const bool same = (i1 == i2) && (fabsf(m1 - m2) <= 1e-2f);
    if (same) atomicAdd(stats + 7, 1u);
    else if (!(m2 < g[b].v)) atomicAdd(stats + 2, 1u);
  }
}

}  // namespace

void Model::Impl::cert_head(int R) {
  if (R > kCertRows) die("model: a certified body of %d rows", R);
  const int R_even = (R + 1) & ~1;
  if (R_even < 2 || (R_even & 1) || R_even > kCertRows) die("model: a certified body of %d rows", R);
  dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 32 * chead.wn * chead.wk);
  if (cert.h8x)
    dsk::gemv_fp8x_f32(hfin, R, cert.h8x, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  else
    dsk::gemv_fp8w_f32(hfin, R, cert.h8, cert.h8s, kVocabPart, kDim, cert.clog, dsk::GemvCfg{2, 1, 8}, st);
  attn::launch(k_cert_lo, dim3(R_even), dim3(1024), 0, st, false, (const float*)cert.clog, (const bf16*)hfin,
               (const float*)cert.B, R, kVocabPart * rank, cert.xn, cert.cand, cert.mask, cert.stats, cert.bscale,
               (const ops::StepIn*)in_d, cert.sampled);
  comm::argmax_rows(ch, cert.cand, cert.gcand, R_even, st);  // COLLECTIVE: each row's threshold over the ranks
  attn::launch(k_cert_mask, dim3(R_even), dim3(1024), 0, st, false, (const float*)cert.clog, (const float*)cert.B,
               (const float*)cert.xn, (const comm::ArgMax*)cert.gcand, R, logits, cert.mask, cert.stats, cert.force,
               (const ops::StepIn*)in_d, kVocabPart * rank, cert.relax_solo, cert.sampled);
  dsk::gemv_bf16x_norm_masked(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, chead, cert.mask, st);
  if (cert.check) {
    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, cert.logits2, nullptr, chead, st);
    attn::launch(k_cert_check, dim3(R_even), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 (const float*)cert.clog, (const float*)cert.B, (const float*)cert.xn, R, (const uint8_t*)cert.mask,
                 cert.stats, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d, kVocabPart * rank, cert.sampled);
  }
}

void Model::Impl::cert_head_wide(int R) {
  if (R < 1 || R > kMaxRows) die("model: wide certified head of %d rows", R);
  // Wave 4B: At R >= 256 (95-100% vocab tile union even for T=0.0 confident), 2D-tiled k_cert_bf16x_dense64
  // (2.06 ms at R=256, 3.54 ms at R=640, 4.53 ms at R=896; 0-bit diff vs gemm_bf16x_head) dominates coarse+masked2d
  // on BOTH T=0.0 (-7% to -23%) AND T=1.0 Gumbel-Max (-68% to -81%), while also eliminating rmsnorm_5120_cert_fp8
  // and the 4-rank comm::argmax_rows RoCE collective! When cert.check=1, fall through to verify full pruning.
  static const bool use_dense32 = [] {
    const char* e = getenv("DSGB10_CERT_DENSE32");
    return !e || !*e || atoi(e) != 0;
  }();
  if (R >= cert_dense_minr() && !cert.check) {
    tag_gpu(st, 0, 200); tag_gpu(st, 1, 4);
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 0);
    if (use_dense32 && R <= 256)
      k_cert_bf16x_dense32<<<dim3(1, kVocabPart / 32), 256, 0, st>>>(
          hfin, R, head, kVocabPart, kDim, nullptr, nullptr, nullptr, logits);
    else
      k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kVocabPart / 64), 256, 0, st>>>(
          hfin, R, head, kVocabPart, kDim, nullptr, nullptr, nullptr, logits);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  const int R_even = (R + 1) & ~1;
  const int G = (R + 15) / 16;
  // Reuse dead post-layer-39 scratch buffer q (16384 * R_max bytes >= 278 KB even at R=17):
  // [0..256B): CertWorkMeta, [256B..4352B): g64_mask[505], [4352B..20736B): active_tiles[4040],
  // [20736B..): yq1[R*5120] + ys1[R*160] (used when R <= cert_2t_maxr for 2-term exact FP8 activation).
  uint8_t* sc_base = reinterpret_cast<uint8_t*>(q);
  CertWorkMeta* meta = reinterpret_cast<CertWorkMeta*>(sc_base);
  uint64_t* g64_mask = reinterpret_cast<uint64_t*>(sc_base + 256);
  int* active_tiles = reinterpret_cast<int*>(sc_base + 4352);
  uint8_t* yq1 = sc_base + 20736;
  uint8_t* ys1 = yq1 + (((size_t)R * kDim + 255) & ~(size_t)255);
  const size_t cert_scratch_bytes = 20736 + (((size_t)R * kDim + 255) & ~(size_t)255) + (size_t)R * (kDim / 32);
  if (cert_scratch_bytes > (size_t)kMaxRows * kQ * sizeof(bf16))
    die("model: wide certified head scratch of %zu bytes exceeds q", cert_scratch_bytes);
  // DSGB10_CERT_2T_128 (default 0 -> R<=64): 1 -> R<=128, 2 -> R<=255, or explicit max rows [65..255].
  // q's 14.7 MB scratch holds yq1/ys1 (<= 1.37 MB at R=255); BM=128 BN=64 2-term coarse branch (40 KiB SMEM).
  static const int cert_2t_maxr = [] {
    const char* e = getenv("DSGB10_CERT_2T_128");
    if (!e || !*e) return 64;
    const int v = atoi(e);
    if (v <= 0) return 64;
    if (v == 1) return 128;
    if (v == 2) return 255;
    return std::min(std::max(v, 64), 255);
  }();
  const bool use_2t = (R <= cert_2t_maxr);
  const bool allow_skip = !cert.check;

  tag_gpu(st, 0, 200); tag_gpu(st, 1, 1);
  if (use_2t) {
    k_rmsnorm_5120_cert_fp8_2t<<<R, 320, 0, st>>>(yraw, norm_w, R, kNormEps, cert.bscale, hfin, yq, ys, yq1, ys1,
                                                  cert.xn, cert.xd);
    CUDA_CHECK(cudaGetLastError());
  } else {
    dsk::rmsnorm_5120_cert_fp8(yraw, norm_w, R, kNormEps, cert.bscale, hfin, yq, ys, cert.xn, cert.xd, st);
  }
  attn::launch(k_cert_wide_init, dim3(1), dim3(512), 0, st, false, (const float*)cert.xn, (const float*)cert.xd, R,
               R_even, (const ops::StepIn*)in_d, cert.sampled, cert.relax_solo, cert.relax_batch, cert.force, allow_skip,
               cert_dense_minr(), cert.wrow,
               cert.cand64, cert.mask2d, g64_mask, meta, cert.stats);
  float* clog_p = cert.check ? cert.clog : nullptr;
  if (use_2t) {
    if (R <= 64) {
      constexpr int BM = 64, BN = 64, WM = 32, WN = 32, STG = 3;
      k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, true>
          <<<dim3((R + BM - 1) / BM, kVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (2 * BM + BN) * 64, st>>>(
              yq, ys, yq1, ys1, R, cert.h8, cert.h8s, kVocabPart, kDim, kVocabPart * rank, cert.B, cert.Bw8, cert.wrow,
              meta, cert.cand64, cert.htile, clog_p);
    } else {
      constexpr int BM = 128, BN = 64, WM = 32, WN = 32, STG = 2;
      k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, true>
          <<<dim3((R + BM - 1) / BM, kVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (2 * BM + BN) * 64, st>>>(
              yq, ys, yq1, ys1, R, cert.h8, cert.h8s, kVocabPart, kDim, kVocabPart * rank, cert.B, cert.Bw8, cert.wrow,
              meta, cert.cand64, cert.htile, clog_p);
    }
  } else {
    constexpr int BM = 128, BN = 64, WM = 32, WN = 32, STG = 3;
    k_gemm_fp8_cert_coarse_w4b<BM, BN, WM, WN, STG, false>
        <<<dim3((R + BM - 1) / BM, kVocabPart / BN), (BM / WM) * (BN / WN) * 32, STG * (BM + BN) * 64, st>>>(
            yq, ys, nullptr, nullptr, R, cert.h8, cert.h8s, kVocabPart, kDim, kVocabPart * rank, cert.B, cert.Bw8,
            cert.wrow, meta, cert.cand64, cert.htile, clog_p);
  }
  CUDA_CHECK(cudaGetLastError());
  attn::launch(k_cert_wide_unpack, dim3(1), dim3(512), 0, st, false, (const uint64_t*)cert.cand64, cert.cand, R_even);
  tag_gpu(st, 0, 200); tag_gpu(st, 1, 2);
  comm::argmax_rows(ch, cert.cand, cert.gcand, R_even, st);
  tag_gpu(st, 0, 200); tag_gpu(st, 1, 3);
  attn::launch(k_cert_mask_wide, dim3(G * 4), dim3(256), 0, st, false, (const float*)cert.htile,
               (const comm::ArgMax*)cert.gcand, (const dsk::CertWideRow*)cert.wrow, (const CertWorkMeta*)meta, R,
               logits, cert.mask2d);
  k_cert_compact_wide<<<1, 512, 0, st>>>(cert.mask2d, R, active_tiles, g64_mask, meta);
  tag_gpu(st, 0, 200); tag_gpu(st, 1, 4);
  k_cert_bf16x_sparse<<<192, 256, 0, st>>>(hfin, R, head, kVocabPart, kDim, cert.mask2d, active_tiles, meta, logits);
  if (use_dense32 && R <= 256)
    k_cert_bf16x_dense32<<<dim3(1, kVocabPart / 32), 256, 0, st>>>(
        hfin, R, head, kVocabPart, kDim, cert.mask2d, g64_mask, meta, logits);
  else
    k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kVocabPart / 64), 256, 0, st>>>(
        hfin, R, head, kVocabPart, kDim, cert.mask2d, g64_mask, meta, logits);
  CUDA_CHECK(cudaGetLastError());
  if (cert.check) {
    dsk::gemm_bf16x_head(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, cert.logits2, hfin, st);
    attn::launch(k_cert_check_wide, dim3(R), dim3(1024), 0, st, false, (const float*)logits, (const float*)cert.logits2,
                 R, (const uint64_t*)cert.mask2d, cert.stats, (const comm::ArgMax*)cert.gcand, (const ops::StepIn*)in_d,
                 kVocabPart * rank, cert.sampled);
  }
}

// The bound of every vocabulary row of this rank's slice, from the raw bf16 head and its FP8 copy (bind_spec, before the
// head is coded): B[v] = 1.001 (||w_v - w8_v|| + K 2^-21 (||w_v|| + ||w8_v||)). Then |exact kernel's logit - FP8 kernel's|
// <= ||x|| B[v]: Cauchy-Schwarz on the residual, and each kernel's fp32 sums within K 2^-21 sum |w x| of the true dot.
void Model::Impl::cert_setup(const uint8_t* head_raw, const uint8_t* q, const uint8_t* s) {
  const char* e = getenv("DSGB10_CERT");
  const int cm = e ? atoi(e) : 0;
  if (cm == 0) return;
  const auto env_pos = [](const char* k) {
    const char* v = getenv(k);
    return v && atof(v) > 0.;
  };
  cert.relax_solo = env_pos("DSGB10_RELAX") || env_pos("DSGB10_RELAX_P");
  cert.relax_batch = env_pos("DSGB10_RELAX_BATCH");
  cert.sampled = (cm >= 2) && !cert.relax_batch;
  const char* we = getenv("DSGB10_WIDE_CERT");
  cert.wide = we ? (atoi(we) != 0) : (cm >= 2);
  double* acc = dalloc<double>((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemsetAsync(acc, 0, (size_t)3 * kVocabPart * 8, st));
  dspark::head_fp8_bound(head_raw, q, s, acc, st);
  sync();
  std::vector<double> h((size_t)3 * kVocabPart);
  CUDA_CHECK(cudaMemcpy(h.data(), acc, h.size() * 8, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(acc));
  std::vector<float> B(kVocabPart), Bw8(kVocabPart);
  double sum = 0, mx = 0;
  for (int v = 0; v < kVocabPart; ++v) {
    const double b = 1.001 * (std::sqrt(h[3 * v]) + kDim * 0x1p-21 * (std::sqrt(h[3 * v + 1]) + std::sqrt(h[3 * v + 2])));
    const double b8 = 1.001 * (1.0 + kDim * 0x1p-21) * std::sqrt(h[3 * v + 2]);
    B[v] = std::nextafter((float)b, INFINITY);
    Bw8[v] = std::nextafter((float)b8, INFINITY);
    sum += b, mx = std::max(mx, b);
  }
  cert.B = dalloc<float>(kVocabPart);
  CUDA_CHECK(cudaMemcpy(cert.B, B.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
  cert.h8 = q, cert.h8s = s;
  if (fp8x_on) {
    if (try_fp8x_encode(cert.h8, kVocabPart, kDim, &cert.h8x, &cert.h8x_bytes) && rank == 0) {
      const double raw_mib = ((size_t)kVocabPart * kDim) / 1048576.0;
      const double coded_mib = cert.h8x_bytes / 1048576.0;
      std::printf("model: rank 0: DSGB10_FP8X=1: coded cert.h8 (%.1f -> %.1f MiB, %.1f%% saved, 0 bit errors)\n",
                  raw_mib, coded_mib, 100.0 * (raw_mib - coded_mib) / raw_mib);
    }
  }
  const int cap_rows = cert.wide ? kMaxRows : kCertRows;
  cert.check = getenv("DSGB10_CERT_CHECK") && atoi(getenv("DSGB10_CERT_CHECK")) != 0;
  cert.clog = dalloc<float>((size_t)(cert.wide && cert.check ? kMaxRows : kCertRows) * kVocabPart);
  cert.xn = dalloc<float>(cap_rows);
  cert.cand = dalloc<comm::ArgMax>(cap_rows);
  cert.gcand = dalloc<comm::ArgMax>(cap_rows);
  cert.mask = dalloc<uint8_t>(kCertCtas);
  cert.stats = dalloc<uint32_t>(8);
  CUDA_CHECK(cudaMemset(cert.stats, 0, 32));
  CUDA_CHECK(cudaMemset(cert.mask, 0, kCertCtas));
  if (cert.wide) {
    cert.Bw8 = dalloc<float>(kVocabPart);
    CUDA_CHECK(cudaMemcpy(cert.Bw8, Bw8.data(), (size_t)kVocabPart * 4, cudaMemcpyHostToDevice));
    cert.xd = dalloc<float>(kMaxRows);
    cert.wrow = dalloc<dsk::CertWideRow>(kMaxRows);
    cert.cand64 = dalloc<uint64_t>(kMaxRows);
    cert.htile = dalloc<float>((size_t)kMaxRows * kCertWideTiles);
    cert.mask2d = dalloc<uint64_t>(kCertWideTiles);
  }
  if (cert.check) cert.logits2 = dalloc<float>((size_t)cap_rows * kVocabPart);
  cert.force = getenv("DSGB10_CERT_FORCE") ? atoi(getenv("DSGB10_CERT_FORCE")) : 0;
  cert.bscale = getenv("DSGB10_CERT_BSCALE") ? (float)atof(getenv("DSGB10_CERT_BSCALE")) : 1.f;
  if (!(cert.bscale >= 1.f)) die("model: DSGB10_CERT_BSCALE below 1");
  cert.on = true;
  std::fprintf(stderr, "cert: rank %d: certified head on (FP8 coarse read; sampled %d; wide %d; bound mean %.4f max %.4f; check %d force %d bscale %g relax_solo %d relax_batch %d)\n",
               rank, (int)cert.sampled, (int)cert.wide, sum / kVocabPart, mx, (int)cert.check, cert.force, cert.bscale, (int)cert.relax_solo, (int)cert.relax_batch);
}

void Model::Impl::forward_rows(int R, int ctx, uint32_t flags, Sink* sink, int pos0) {
  const bool lead = rank == 0 && sink;
  const bool inj = flags & kFlagInject, sub_in = flags & kFlagInjectSub, dumps = (flags & kFlagDump) && lead;
  ops::embed(embed, tok_d, R, x, pm[0], st);
  // Each sublayer starts from yraw, its input collapsed by the pre mix but not yet normed: the
  // all-reduce kernel ending the previous sublayer makes it; here only where the stream changed since.
  if (loop_depth >= 2 && loop_st.loaded && opt.first_layer == 0 && opt.n_layers == kLayers) {
    loop_pass = 0;
    for (int L = 0; L < loop_st.core_start; ++L) {
      bool fresh = L == 0;
      if (engram_layer(L) && store) {
        engram_apply(L, R);
        fresh = true;
      }
      if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
      attention(L, R, ctx, dumps, sub_in, sink, pos0);
      ffn(L, R, dumps, sink, pos0);
    }
    CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_x, x, (size_t)R * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_pm, pm[loop_st.core_start & 1], (size_t)R * kHc * 4, cudaMemcpyDeviceToDevice, st));
    for (int p = 0; p < loop_depth; ++p) {
      loop_pass = p;
      if (p > 0) {
        if (p == loop_depth - 1 && loop_st.cd_omega != 0.f)
          CUDA_CHECK(cudaMemcpyAsync(loop_st.s_prev, x, (size_t)R * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
        loop::entry_apply(x, loop_st.anchor_x, x, loop_st.entry_for_pass(p), loop_st, R, st);
        CUDA_CHECK(cudaMemcpyAsync(pm[loop_st.core_start & 1], loop_st.anchor_pm, (size_t)R * kHc * 4, cudaMemcpyDeviceToDevice, st));
        attn::hc_pre(U(x), pm[loop_st.core_start & 1], R, nullptr, U(yraw), nullptr, st);
      }
      for (int L = loop_st.core_start; L < loop_st.core_end; ++L) {
        attention(L, R, ctx, dumps, sub_in, sink, pos0);
        ffn(L, R, dumps, sink, pos0);
      }
    }
    loop_pass = 0;
    if (loop_st.cd_omega != 0.f) {
      loop::loop_cd(x, x, loop_st.s_prev, loop_st.cd_omega, R, st);
      attn::hc_pre(U(x), pm[loop_st.core_end & 1], R, nullptr, U(yraw), nullptr, st);
    }
    for (int L = loop_st.core_end; L < opt.n_layers; ++L) {
      if (mh_on && L >= kSpecLayer0) spec_hidden(L, R);
      attention(L, R, ctx, dumps, sub_in, sink, pos0);
      ffn(L, R, dumps, sink, pos0);
    }
  } else {
    loop_pass = 0;
    for (int L = opt.first_layer; L < opt.n_layers; ++L) {
      bool fresh = L == opt.first_layer;
      if (inj && L > 0) {  // golden block inputs
        inject(sink, L, "x", pos0, R, x, kHcDim * 2);
        inject(sink, L, "pre_mix", pos0, R, pm[L & 1], kHc * 4);
        fresh = true;
      }
      if (engram_layer(L) && store) {
        engram_apply(L, R);
        if (dumps) dump(sink, L, "engram_out", pos0, R, x, kHcDim * 2);
        fresh = true;
      }
      if (mh_on && L >= kSpecLayer0) spec_hidden(L, R);  // DSpark's main_hidden: the layer's input stream
      if (fresh) attn::hc_pre(U(x), pm[L & 1], R, nullptr, U(yraw), nullptr, st);
      tag_gpu(st, 0, (uint32_t)L); tag_gpu(st, 1, 1);
      attention(L, R, ctx, dumps, sub_in, sink, pos0);
      tag_gpu(st, 0, 100u + (uint32_t)L); tag_gpu(st, 1, 1);
      ffn(L, R, dumps, sink, pos0);
    }
  }
  if (sc && (R <= kDecodeRows || l2pf_wide_on())) join(sc);
  // final norm (fused into the vocab-split head; yraw is the final collapse) and the sampling
  if (dumps) {
    dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st);
    dump(sink, -1, "final_pre_norm", pos0, R, yraw, kDim * 2);
    dump(sink, -1, "final_hidden", pos0, R, hfin, kDim * 2);
  }
  if ((flags & kFlagNoHead) && !(flags & kFlagLogits)) return;
  // wide64: DSGB10_HEADG (default on; 0: off) runs a wide step's head in one read of the weights (the coded-head
  // GEMM, dsk::gemv_bf16_norm_rows: the same bits as the 16-row groups below)
  static const bool headg = !getenv("DSGB10_HEADG") || atoi(getenv("DSGB10_HEADG")) != 0;
  // DSGB10_BATCH_CERT=N (default 0: off): run the wide certified head for batch/solo steps of N..16
  // rows too (e.g. 4 covers spec_batch_graph R=4..16 and solo PLD R=9..16; audited for R=4..16).
  static const int batch_cert_min = [] {
    const char* e = getenv("DSGB10_BATCH_CERT");
    const int v = e && *e ? atoi(e) : 0;
    return v > 0 ? v : 0;
  }();
  const bool cert_wide_base =
      R <= kMaxRows && cert.on && cert.wide && head_coded && !dumps && !(flags & kFlagLogits) && !detail::g_xbody;
  const bool cert_wide_row = R > kDecodeRows || (batch_cert_min > 0 && R >= batch_cert_min);
  if (cert_cap) cert_head(R);  // stack4: a certified body of the one-session spec graph
  else if (cert_wide_base && cert_wide_row)
    cert_head_wide(R);  // Wave 1F: Wide CERT=2 exact 2D-masked LM-head pruning (R=17..640; batch cert R=4..16)
  else if (R > kDecodeRows && headg) {
    static const bool head_gemm = !getenv("DSGB10_HEAD_GEMM") || atoi(getenv("DSGB10_HEAD_GEMM")) != 0;
    if (head_gemm && head_coded && !dumps && !detail::g_xbody && R >= 32 && R <= kMaxRows) {
      if (R >= 192) {
        dsk::rmsnorm(yraw, norm_w, R, kDim, kNormEps, hfin, nullptr, nullptr, st, 0);
        k_cert_bf16x_dense64<<<dim3((R + 127) / 128, kVocabPart / 64), 256, 0, st>>>(
            hfin, R, head, kVocabPart, kDim, nullptr, nullptr, nullptr, logits);
        CUDA_CHECK(cudaGetLastError());
      } else {
        dsk::gemm_bf16x_head(yraw, norm_w, kNormEps, R, head, kVocabPart, kDim, logits, hfin, st);
      }
    } else {
      static const bool headpre = getenv("DSGB10_HEADG") && atoi(getenv("DSGB10_HEADG")) >= 2;
      // gemv_bf16_norm_rows supports up to 256 rows per call with prenorm (G=2..16), 64 without
      const int hchunk = (headpre && !dumps) ? 256 : 64;
      for (int r0 = 0; r0 < R; r0 += hchunk) {
        const int m = std::min(hchunk, R - r0);
        const bf16* hin = yraw + (size_t)r0 * kDim;
        float* lo = logits + (size_t)r0 * kVocabPart;
        bf16* hp = headpre && !dumps ? hfin + (size_t)r0 * kDim : nullptr;
        if (m > kDecodeRows)
          dsk::gemv_bf16_norm_rows(hin, norm_w, kNormEps, m, head, head_coded, kVocabPart, kDim, lo, chead, st, hp);
        else if (head_coded)
          dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
        else
          dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
      }
    }
  } else
  for (int r0 = 0, hg = R > dsk::kLowRows && R <= kDecodeRows && (r16_exact() & 32) ? dsk::kLowRows : kDecodeRows; r0 < R; r0 += hg) {  // wide64: the head GEMVs in groups of kDecodeRows rows (exact: of 8)
    const int m = std::min(hg, R - r0);
    const bf16* hin = yraw + (size_t)r0 * kDim;
    float* lo = logits + (size_t)r0 * kVocabPart;
    if (head_coded) dsk::gemv_bf16x_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
    else dsk::gemv_bf16_norm(hin, norm_w, kNormEps, m, head, kVocabPart, kDim, lo, nullptr, chead, st);
  }
  if (flags & kFlagLogits) {
    comm::allgather(ch, logits, lgath, (size_t)R * kVocabPart * 4, st);
    if (lead) {
      sync();
      std::vector<float> g((size_t)kRanks * R * kVocabPart), full((size_t)R * kVocab);
      CUDA_CHECK(cudaMemcpy(g.data(), lgath, g.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < kRanks; ++r)
        for (int p = 0; p < R; ++p)
          std::memcpy(&full[(size_t)p * kVocab + (size_t)r * kVocabPart], &g[((size_t)r * R + p) * kVocabPart],
                      kVocabPart * 4);
      sink->logits(pos0, R, full.data());
    }
  }
}

// ---- Model ----------------------------------------------------------------------------------------

Model::Model(int rank, const Options& opt) : d_(std::make_unique<Impl>(rank, opt)) {
  if (!opt.glp_file.empty()) {
    GlpState& gs = glp_of(d_.get());
    std::string err;
    if (!gs.load(opt.glp_file, kDim, kLayers, opt.glp_alpha, &err))
      die("glp: %s", err.empty() ? "cannot load --glp-file" : err.c_str());
    if (rank == 0)
      std::printf("glp: %s: %d layers armed, alpha %.3f\n", opt.glp_file.c_str(), gs.n_armed, gs.alpha);
  }
}
Model::~Model() = default;
void Model::bind(dsw::WeightFile& wf, comm::Ring& ring) { d_->bind(wf, ring); }
void Model::bind_ring2(comm::Ring& ring) { d_->ch2 = ring.dev(), d_->has_ch2 = true; }
size_t Model::code_head(int* raw_tiles) { return d_->code_head(raw_tiles); }
void Model::use_slot(int s) { d_->use_slot(s); }
int Model::slot() const { return d_->cur_slot; }
int Model::slots() const { return d_->nslots; }
int Model::slot_ctx(int s) const { return d_->slot_ctx_[s]; }
void Model::set_engram(const engram::HashMap* map, engram::Store* store) {
  d_->emap = map;
  d_->store = store;
}
void Model::engram_trim_cache() {
  if (d_->store) d_->store->clear_cache();
}
uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t flags, Sink* sink) {
  return d_->launch(R, pos0, tokens, sp, flags, sink);
}
void Model::engram_late(int pos0, int R, const int32_t* tokens) { d_->engram_late(pos0, R, tokens); }
uint64_t Model::launch_batch(const Batch& b) { return d_->launch_batch(b); }
void Model::engram_late_batch(const int32_t* tokens) { d_->engram_late_batch(tokens); }
void Model::engram_late_rows(int R, const int32_t* tokens, const int32_t* pos, const int32_t* slot) {
  d_->engram_late_rows(R, tokens, pos, slot);
}
void Model::engram_prefetch_tokens(int slot, int pos0, const int32_t* tokens, int n) {
  d_->engram_prefetch_tokens(slot, pos0, tokens, n);
}
std::string Model::hang_diag() const {
  char buf[512];
  const Impl& I = *d_;
  uint64_t pe0 = 0, pw0 = 0, pe1 = 0, pw1 = 0, pe2 = 0, pw2 = 0, pe3 = 0, pw3 = 0;
  int pm = 0, pn = 0, pq = 0;
  if (I.pf) {
    pe0 = __atomic_load_n(&I.pf->e_done[0], __ATOMIC_RELAXED); pw0 = I.pf->e_wait[0];
    pe1 = __atomic_load_n(&I.pf->e_done[1], __ATOMIC_RELAXED); pw1 = I.pf->e_wait[1];
    pe2 = __atomic_load_n(&I.pf->e_done[2], __ATOMIC_RELAXED); pw2 = I.pf->e_wait[2];
    pe3 = __atomic_load_n(&I.pf->e_done[3], __ATOMIC_RELAXED); pw3 = I.pf->e_wait[3];
    pm = I.pf->rq; pn = I.pf->n; pq = I.pf->e_last;
  }
  uint64_t de0 = I.e_done ? __atomic_load_n(&I.e_done[0], __ATOMIC_RELAXED) : 0;
  uint64_t de1 = I.e_done ? __atomic_load_n(&I.e_done[1], __ATOMIC_RELAXED) : 0;
  const uint32_t tw = I.hang_tag_h ? __atomic_load_n(&I.hang_tag_h[0], __ATOMIC_ACQUIRE) : 0u;
  const uint32_t b0 = tw & 0xFFu, b1 = (tw >> 8) & 0xFFu, b2 = (tw >> 16) & 0xFFu, b3 = (tw >> 24) & 0xFFu;
  // No CUDA API calls here: the watchdog thread runs while the step may hold the driver's lock.
  const uint64_t n_steps = __atomic_load_n(&I.n_steps, __ATOMIC_RELAXED);
  const uint64_t n_done = __atomic_load_n(&I.n_done, __ATOMIC_RELAXED);
  const uint64_t e_seq = __atomic_load_n(&I.e_seq, __ATOMIC_RELAXED);
  std::snprintf(buf, sizeof(buf),
                "model: rank=%d n_steps=%llu n_done=%llu step(R=%d ctx=%d fl=0x%x gr=%d tag=%u:%u:%u:%u) pf(rq=%d n=%d el=%d e=%llu/%llu,%llu/%llu,%llu/%llu,%llu/%llu) dec_e=(%llu/%llu,%llu/%llu) | %s",
                I.rank, (unsigned long long)n_steps, (unsigned long long)n_done,
                I.last_R, I.last_ctx, I.last_flags, I.last_graph, b0, b1, b2, b3, pm, pn, pq,
                (unsigned long long)pe0, (unsigned long long)pw0, (unsigned long long)pe1, (unsigned long long)pw1,
                (unsigned long long)pe2, (unsigned long long)pw2, (unsigned long long)pe3, (unsigned long long)pw3,
                (unsigned long long)de0, (unsigned long long)e_seq, (unsigned long long)de1, (unsigned long long)e_seq,
                I.store ? I.store->debug_str().c_str() : "no-store");
  return std::string(buf);
}
const SampleOut& Model::wait(uint64_t n) { return d_->wait(n); }
void Model::set_ctl(uint64_t v, uint64_t hi, uint64_t w2, uint64_t w3) {
  __atomic_store_n(d_->ctl_h + 3, w3, __ATOMIC_RELEASE);
  __atomic_store_n(d_->ctl_h + 2, w2, __ATOMIC_RELEASE);
  __atomic_store_n(d_->ctl_h + 1, hi, __ATOMIC_RELEASE);
  __atomic_store_n(d_->ctl_h, v, __ATOMIC_RELEASE);
}
void Model::step(const Ctl& c, int32_t* sampled, Sink* sink) {
  Sampling sp;
  sp.temperature = c.temperature;
  sp.seed = c.seed;
  const SampleOut& o = d_->wait(d_->launch(c.rows, c.pos0, c.tokens, sp, c.flags, sink));
  for (int r = 0; r < c.rows; ++r) sampled[r] = o.row[r].token;
}
void Model::reset() { d_->hist.clear(); ++d_->hist_gen; }
void Model::set_images(int n, const int32_t* lo, const int32_t* hi, const uint16_t* rows) {
  Impl& I = *d_;
  I.img_span.clear(), I.img_row0.clear();
  size_t total = 0;
  for (int i = 0; i < n; ++i) {
    if (hi[i] <= lo[i] || lo[i] < 0 || (i && lo[i] < hi[i - 1])) die("model: image span %d [%d, %d)", i, lo[i], hi[i]);
    I.img_span.emplace_back(lo[i], hi[i]), I.img_row0.push_back(total), total += hi[i] - lo[i];
  }
  if (!n) return;
  if (total > I.img_cap) {
    I.drain();  // a chunk in flight may still read the old buffer
    if (I.img_rows) CUDA_CHECK(cudaFreeHost(I.img_rows));
    I.img_cap = std::max(total, (size_t)2048);
    I.img_rows = detail::halloc<uint16_t>(I.img_cap * kDim);
  }
  I.drain();
  std::memcpy(I.img_rows, rows, total * kDim * 2);
}
void Model::set_pos_stride(int stride, int group) {
  d_->pos_stride = std::max(1, stride);
  d_->pos_group = std::max(1, group);
}

void Model::set_route_shift(int shift, int group) {
  group = std::max(1, group);
  if (shift == d_->route_shift && group == d_->route_group) return;
  CUDA_CHECK(cudaDeviceSynchronize());
  for (auto& g : d_->graphs) CUDA_CHECK(cudaGraphExecDestroy(g.second));
  d_->graphs.clear();
  d_->route_shift = shift;
  d_->route_group = group;
}
float Model::last_gpu_ms() const {
  const int slot = (int)(d_->last_n % ops::kOutSlots);
  CUDA_CHECK(cudaEventSynchronize(d_->ev_end[slot]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_beg[slot], d_->ev_end[slot]));
  return ms;
}
void Model::prefill_split(float ms[4]) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_pf[4]));
  for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaEventElapsedTime(&ms[i], d_->ev_pf[i], d_->ev_pf[i + 1]));
}
void Model::mark(int i) { CUDA_CHECK(cudaEventRecord(d_->ev_mark[i], d_->st)); }
float Model::mark_ms(int i, int j) const {
  CUDA_CHECK(cudaEventSynchronize(d_->ev_mark[j]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, d_->ev_mark[i], d_->ev_mark[j]));
  return ms;
}
float Model::last_logit(int r) const { return d_->out_h[d_->last_n % ops::kOutSlots].row[r].value; }
int Model::graph_count() const { return (int)d_->graphs.size(); }
bool Model::cert_stats(uint32_t out[8]) const {
  if (!d_->cert.on) return false;
  CUDA_CHECK(cudaMemcpy(out, d_->cert.stats, 32, cudaMemcpyDeviceToHost));
  return true;
}
void Model::set_loop_depth(int d) { d_->loop_depth = (d >= 2 && d_->loop_st.loaded) ? d : 1; d_->loop_pass = 0; }
bool Model::loop_loaded() const { return d_->loop_st.loaded; }
int Model::loop_depth() const { return d_->loop_depth; }
void Model::set_glp(bool on) {
  glp_on_of(d_.get()) = on;
  if (d_->pf) d_->pf->glp_on = on;
}
bool Model::glp_loaded() const { return glp_of(d_.get()).loaded; }
bool Model::glp_on() const { return glp_on_of(d_.get()); }
bool Model::load_glp(const std::string& path, float alpha, std::string* err) {
  GlpState& gs = glp_of(d_.get());
  if (path.empty()) {
    gs.clear();
    return true;
  }
  if (!gs.load(path, kDim, kLayers, alpha, err)) return false;
  if (d_->rank == 0)
    std::printf("glp: %s: %d layers armed, alpha %.3f (fingerprint %016llx)\n", path.c_str(), gs.n_armed, gs.alpha,
                (unsigned long long)gs.fingerprint);
  return true;
}
uint64_t Model::glp_fingerprint() const { return glp_of(d_.get()).fingerprint; }
int Model::rank() const { return d_->rank; }
cudaStream_t Model::stream() const { return d_->st; }

}  // namespace model
