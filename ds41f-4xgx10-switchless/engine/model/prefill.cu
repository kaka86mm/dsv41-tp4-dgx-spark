// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"
#include "model/glp.h"

namespace dsk {
void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q);
}
#include "model/spec_batch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "kernels/cublaslt_fp8.h"
#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/spec.h"
#include "model/state.h"

namespace model {

using namespace detail;

static bool pf_env_flag(const char* name) {
  const char* e = std::getenv(name);
  return e && *e && std::atoi(e) != 0;
}
static bool pf_lean_mem_on() {
  static const bool v = pf_env_flag("DSGB10_PF_LEAN_MEM");
  return v;
}
static bool pf_decoupled_rs_on() {
  static const bool v = pf_env_flag("DSGB10_PF_DECOUPLED_RS");
  return v;
}
static bool pf_qnorm_fuse_on() {
  static const bool v = pf_env_flag("DSGB10_PF_QNORM_FUSE");
  return v;
}
static int pf_ag_comp_mode() {
  static const int v = []() {
    const char* e = std::getenv("DSGB10_PF_AG_COMP");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return v;
}
static bool pf_ag_kvq_on() {
  static const bool v = pf_env_flag("DSGB10_PF_AG_KVQ");
  return v;
}
// DSGB10_PF_DP_MIN_M: small-M gate for the 4x replicated DP attention weights (default 256).
static int pf_dp_min_m() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_DP_MIN_M");
    return e ? std::max(0, std::atoi(e)) : 256;
  }();
  return v;
}
// Single source of truth for the DP=4 encoder attention path (all sites in a chunk must agree).
static bool pf_dp_active(const Prefill& p, int L, int M) {
  return p.dp_attn && L < 20 && M >= pf_dp_min_m();
}
// DSGB10_PF_WOB_RS: small-M local wo_b + BF16 reduce-scatter (default on).
static bool pf_wob_rs_on() {
  static const bool v = !std::getenv("DSGB10_PF_WOB_RS") || std::atoi(std::getenv("DSGB10_PF_WOB_RS")) != 0;
  return v;
}
static bool pf_swa_boundary_ag_on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PF_SWA_BOUNDARY_AG");
    return !e || std::atoi(e) != 0;
  }();
  return v;
}
static bool pf_skip_h4b_on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PF_SKIP_H4B");
    return !e || std::atoi(e) != 0;
  }();
  return v;
}
static bool pf_engram_a2a_on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PF_ENGRAM_A2A");
    return !e || std::atoi(e) != 0;
  }();
  return v;
}
static bool pf_engram_dedup_on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PF_ENGRAM_DEDUP");
    return !e || std::atoi(e) != 0;
  }();
  return v;
}
static bool pf_cublaslt_on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PF_CUBLASLT");
    const bool on = e && *e && std::atoi(e) != 0;
    return on && dsk::cublaslt_fp8_available();
  }();
  return v;
}
static bool pf_idx_strided_on() {
  static const bool v = [] {
    const char* e = std::getenv("DSGB10_PF_IDX_STRIDED");
    return e && *e && std::atoi(e) != 0;
  }();
  return v;
}
static int pf_idx_strided_min() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_IDX_STRIDED_MIN");
    return e && *e ? std::max(0, std::atoi(e)) : 65536;
  }();
  return v;
}

void Model::Impl::prefill_on_drain() {
  if (pf) pf->e_gpu_set = -1;
}

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  p.glp_on = glp_on_of(this);
  const int M = std::max(opt.prefill_rows, kReplay), Q = q_rows(M), M4 = 4 * Q;  // CED replays 128 rows
  p.cap = M, p.Q = Q;
  {
    const char* dp_e = std::getenv("DSGB10_PF_DP");
    p.dp_attn = dp_e && std::atoi(dp_e) != 0;
    const char* a32_e = std::getenv("DSGB10_PF_ATTN32");
    p.dp_attn32 = a32_e && std::atoi(a32_e) != 0;
    const char* wfp8_e = std::getenv("DSGB10_PF_WOA_FP8");
    p.woa_fp8 = p.dp_attn32 && wfp8_e && std::atoi(wfp8_e) != 0;
    const char* sh_e = std::getenv("DSGB10_PF_SH");
    p.dp_sh = sh_e && std::atoi(sh_e) != 0;
    const char* at_e = std::getenv("DSGB10_PF_MOE_AT");
    p.moe_at = at_e ? std::atoi(at_e) : 0;
    if (p.moe_at && p.moe_at != 4 && p.moe_at != 5 && p.moe_at != 8 && p.moe_at != 10 && p.moe_at != 20 &&
        p.moe_at != 40)
      die("DSGB10_PF_MOE_AT=%d: must be 0, 4, 5, 8, 10, 20, or 40", p.moe_at);
    const char* atb_e = std::getenv("DSGB10_PF_MOE_AT_BF16");
    p.moe_at_bf16 = atb_e && std::atoi(atb_e) != 0;
    const char* bf_e = std::getenv("DSGB10_PF_MOE_BF16RS");
    p.moe_bf16rs = bf_e && std::atoi(bf_e) != 0;
    const char* fp4_e = std::getenv("DSGB10_PF_MOE_FP4");
    p.moe_fp4 = fp4_e && std::atoi(fp4_e) != 0;
    const char* dfp4_e = std::getenv("DSGB10_PF_DENSE_FP4");
    p.dense_fp4 = dfp4_e ? std::atoi(dfp4_e) : 0;
    if (rank == 0 && (p.dp_attn || p.dp_sh || p.moe_at || p.moe_bf16rs || p.moe_fp4 || p.dense_fp4))
      std::printf("pf: rank 0: dp_attn=%d dp_sh=%d moe_at=%d at_bf16=%d bf16rs=%d moe_fp4=%d dense_fp4=%d\n",
                  (int)p.dp_attn, (int)p.dp_sh, p.moe_at, (int)p.moe_at_bf16, (int)p.moe_bf16rs, (int)p.moe_fp4,
                  p.dense_fp4);
    const char* pr_e = std::getenv("DSGB10_PF_PROF");
    p.prof_lvl = rank == 0 && pr_e ? std::max(0, std::atoi(pr_e)) : 0;
    if (p.prof_lvl > 0) {
      for (auto& e : p.ev_pr) CUDA_CHECK(cudaEventCreate(&e));
      for (auto& e : p.ev_eng) CUDA_CHECK(cudaEventCreate(&e));
      std::printf("pf: rank 0: DSGB10_PF_PROF=%d enabled\n", p.prof_lvl);
    }
    p.use_cublaslt = pf_cublaslt_on();
  }
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  while (mf > 1 && !dsk::moe_prefill_fuses(mf)) --mf;
  p.x = dalloc<bf16>((size_t)Q * kHcDim);
  p.mid = dalloc<bf16>((size_t)Q * kHcDim);
  p.y = dalloc<bf16>((size_t)Q * kDim);
  p.yraw = dalloc<bf16>((size_t)Q * kDim);
  p.sub = dalloc<bf16>((size_t)Q * kDim);
  p.a_pre = dalloc<float>((size_t)Q * kHc);
  p.a_post = dalloc<float>((size_t)Q * kHc);
  p.a_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.pm = dalloc<float>((size_t)Q * kHc);
  p.f_post = dalloc<float>((size_t)Q * kHc);
  p.f_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.gl = dalloc<float>((size_t)Q * kExperts);
  p.wpf = dalloc<float>((size_t)Q * kIdxHeads);
  p.iq = dalloc<bf16>((size_t)Q * kIdxQ);
  p.part = dalloc<bf16>((size_t)M4 * kDim);
  p.qa = dalloc<bf16>((size_t)M4 * kQLora);
  p.kvx = dalloc<bf16>((size_t)M4 * kHead);
  const bool lean_mem = pf_lean_mem_on();
  const bool qnorm_fuse = pf_qnorm_fuse_on();
  const bool rep_fp4_env =
      std::getenv("DSGB10_PF_REPLAY_FP4") && std::atoi(std::getenv("DSGB10_PF_REPLAY_FP4")) != 0;
  const int wqb_minl_env = std::getenv("DSGB10_PF_WQB_MINL") ? std::atoi(std::getenv("DSGB10_PF_WQB_MINL")) : 2;
  const bool any_wqb_4 = (p.dense_fp4 & 1) && p.dp_attn && wqb_minl_env < 20;
  const bool has_loop = loop_depth >= 2 || loop_st.loaded;
  if (lean_mem && qnorm_fuse && !any_wqb_4 && !has_loop && !rep_fp4_env)
    p.qr = nullptr;
  else if (lean_mem && qnorm_fuse)
    p.qr = dalloc<bf16>((size_t)M * kQLora);  // M rows (general L20..39 path / rep_fp4 / loop LoRA need M)
  else
    p.qr = dalloc<bf16>((size_t)M4 * kQLora);
  p.q = dalloc<bf16>((size_t)M4 * kQ);
  p.o = dalloc<bf16>((size_t)M4 * kQ);
  p.ckvf = dalloc<float>((size_t)M4 * kHead);
  p.cscf = dalloc<float>((size_t)M4 * kHead);
  p.rwts = dalloc<float>((size_t)M4 * kTopK);
  p.ymoe = dalloc<float>((size_t)4 * q_rows(mf) * kDim);
  p.yq = dalloc<uint8_t>((size_t)M4 * kDim);
  p.ys = dalloc<uint8_t>((size_t)M4 * kDim / 32);
  if (p.moe_fp4) {
    p.yq4 = dalloc<uint8_t>((size_t)M4 * (kDim / 2));
    p.ys4 = dalloc<uint8_t>((size_t)M4 * (kDim / 32));
  }
  p.qq = dalloc<uint8_t>((size_t)M4 * kQLora);
  p.qs = dalloc<uint8_t>((size_t)M4 * kQLora / 32);
  p.oq = dalloc<uint8_t>((size_t)M4 * kOPart);
  p.os = dalloc<uint8_t>((size_t)M4 * kOPart / 32);
  p.oqa = dalloc<uint8_t>((size_t)M4 * kOPart);
  p.osa = dalloc<uint8_t>((size_t)M4 * kOPart / 32);
  p.gath = dalloc<uint8_t>((size_t)kRanks * kDim * 2);
  const size_t lin_cap = (size_t)M + (size_t)ops::kMaxSess * (attn::kWindow - 1);
  p.lin_kv = dalloc<uint8_t>(lin_cap * kHead);
  p.lin_sc = dalloc<uint8_t>(lin_cap * kHead / 32);
  p.lin_kv_bnd = dalloc<uint8_t>((size_t)kRanks * attn::kRing * kHead);
  p.lin_sc_bnd = dalloc<uint8_t>((size_t)kRanks * attn::kRing * (kHead / 32));
  p.tok = dalloc<int>(M);
  p.pos = dalloc<int>(M);
  p.seg_base = dalloc<int>(M4);
  p.seg_len = dalloc<int>(M4);
  p.slot_d = dalloc<int>(M4);
  p.acc_pos_d = dalloc<int>(M4);
  p.acc_slot_d = dalloc<int>(M4);
  p.pb_last_d = dalloc<int>(ops::kMaxSess);
  p.pb_owner_d = dalloc<int>(ops::kMaxSess);
  p.pb_pre_d = dalloc<int>(4 * ops::kMaxSess);
  p.pb_win_lo_d = dalloc<int>(M4);
  p.pb_meta_h = halloc<int>(11 * M4 + 6 * ops::kMaxSess);
  p.ridx = dalloc<int>((size_t)M4 * kTopK);
  p.counters = dalloc<int>(Q);
  p.topk_mine = dalloc<int>((size_t)Q * kIdxTopk);
  for (auto& t : p.topk) t = dalloc<int>((size_t)M4 * kIdxTopk);
  p.pool = dalloc<int>((size_t)Q * kPoolBlocks);
  p.keys = dalloc<uint16_t>(std::max({(size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8, (size_t)Q * dspark::kMainK}));
  p.bkeys = dalloc<uint16_t>((size_t)kIdxBatch * kstride / 8);
  p.idx_gh = dalloc<uint32_t>((size_t)kIdxMaxBatch * 2048);
  CUDA_CHECK(cudaMemset(p.idx_gh, 0, (size_t)kIdxMaxBatch * 2048 * sizeof(uint32_t)));
  p.iqf = dalloc<uint8_t>((size_t)Q * kIdxHeads * 64);
  p.iqsc = dalloc<uint32_t>((size_t)Q * kIdxHeads);
  p.iqw = dalloc<float>((size_t)Q * kIdxHeads);
  p.topkey = dalloc<uint16_t>((size_t)Q * kIdxTopk);
  p.poolkey = dalloc<uint16_t>((size_t)Q * kPoolBlocks);
  for (int i = 0; i < 3; ++i) {
    dsk::IdxSbCache& c = p.idx_sb[i];
    c = dsk::IdxSbCache{};
    c.cap_sb = (kstride + 255) / 256;
    c.sb_c = dalloc<uint16_t>((size_t)c.cap_sb * 128);
    c.sb_hw = dalloc<uint16_t>((size_t)c.cap_sb * 128);
    c.sb_rad4 = dalloc<float>((size_t)c.cap_sb * 4);
    c.sb_meta = dalloc<uint8_t>(dsk::idx_sb_meta_bytes(c.cap_sb));
  }
  p.moe_ws = dalloc<uint8_t>(dsk::moe_prefill_workspace_bytes(M, kExperts));
  if (p.moe_at > 0) {
    const int scols = kDim / p.moe_at;
    const size_t elem_b = p.moe_at_bf16 ? 2 : 4;
    const size_t strip_bytes = (size_t)M4 * scols * elem_b;
    // One contiguous ping-pong allocation so a single persisting-L2 window covers both strips.
    uint8_t* raw = dalloc<uint8_t>(2 * strip_bytes);
    CUDA_CHECK(cudaMemset(raw, 0, 2 * strip_bytes));
    p.ymoe_strip[0] = raw;
    p.ymoe_strip[1] = raw + strip_bytes;
    p.ymoe_strip_alloc_bytes = 2 * strip_bytes;
  }
  p.rs_sbase = dalloc<uint64_t>(1);
  if (p.dp_sh) {
    p.shq_dp = dalloc<uint8_t>((size_t)Q * kRanks * kInterPart);
    p.shs_dp = dalloc<uint8_t>((size_t)Q * (kRanks * kInterPart / 32));
    p.sh_sub = dalloc<bf16>((size_t)Q * kDim);
  }
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto& e : p.ev_rs_done) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
  }
  p.tok_h = halloc<int32_t>(M);
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  // worst-case A2A bucket padding: 4 buckets of <= Q*kCols*264 rounded to 16, plus slack
  const size_t seg = (size_t)M4 * kEngramCols * kEngramRow + 64;  // one rank may own every cell
  for (int set = 0; set < 2; ++set)
    for (int e = 0; e < 2; ++e) {
      p.e_send[set][e] = halloc<uint8_t>(seg);
      p.e_off[set][e] = halloc<uint32_t>((size_t)M * kEngramCols);
    }
  p.e_done = halloc<uint64_t>(4);
  p.e_wait = halloc<uint64_t>(4);
  p.e_gath = dalloc<uint8_t>(kRanks * seg);
  p.e_uniq_src_h = halloc<int32_t>(Q);
  p.e_row2uniq_h = halloc<int32_t>(Q);
  p.e_uniq_src_d = dalloc<int32_t>(Q);
  p.e_row2uniq_d = dalloc<int32_t>(Q);
  p.e_xq = dalloc<uint8_t>((size_t)Q * kEngramK);
  p.e_xs = dalloc<uint8_t>((size_t)Q * kEngramK / 32);
  p.e_kv = dalloc<bf16>((size_t)kRanks * Q * kEngramN);
  p.e_part = dalloc<uint8_t>((size_t)kRanks * Q * kEngramPartBytes);
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  uint8_t* tmp_wob = (p.dp_attn || p.dp_sh) ? dalloc<uint8_t>((size_t)kRanks * kDim * kOPart) : nullptr;
  uint8_t* tmp_sob = (p.dp_attn || p.dp_sh) ? dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32)) : nullptr;
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h) {
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
      dsk::hc_fn_parts(w.hc_fn[h], w.p_hcfn[h], st);
    }
    g.wqa = dalloc<uint8_t>((size_t)kQLora * kDim);
    g.sqa = dalloc<uint8_t>((size_t)kQLora / 32 * (kDim / 32));
    g.wkv = dalloc<uint8_t>((size_t)kHead * kDim);
    g.skv = dalloc<uint8_t>((size_t)kHead / 32 * (kDim / 32));
    if (p.dp_attn && L < 20) {
      g.wqb = dalloc<uint8_t>((size_t)kRanks * kQ * kQLora);
      g.sqb = dalloc<uint8_t>((size_t)kRanks * (kQ / 32) * (kQLora / 32));
      g.woa = dalloc<uint8_t>((size_t)kRanks * kOPart * kWoaK);
      g.soa = dalloc<uint8_t>((size_t)kRanks * (kOPart / 32) * (kWoaK / 32));
      g.wob_all = dalloc<uint8_t>((size_t)kDim * kRanks * kOPart);
      g.sob_all = dalloc<uint8_t>((size_t)(kDim / 32) * (kRanks * kOPart / 32));
      g.sink = dalloc<float>((size_t)kRanks * kHeads);
    } else {
      g.wob = dalloc<uint8_t>((size_t)kRanks * kDim * kOPart);
      g.sob = dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32));
    }
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (p.dp_sh && L < 20) {
      const size_t sw13 = (size_t)kRanks * kInterPart * kDim, ss13 = (size_t)(kRanks * kInterPart / 32) * (kDim / 32);
      g.sh_w1 = dalloc<uint8_t>(sw13), g.sh_s1 = dalloc<uint8_t>(ss13);
      g.sh_w3 = dalloc<uint8_t>(sw13), g.sh_s3 = dalloc<uint8_t>(ss13);
      g.sh_w2 = dalloc<uint8_t>(sw13), g.sh_s2 = dalloc<uint8_t>(ss13);
    }
    if (engram_layer(L) && store) g.ewkv = dalloc<uint8_t>(kRanks * ewb), g.eskv = dalloc<uint8_t>(kRanks * esb);
  }
  if (ring) ring->barrier();
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    const bool dp = p.dp_attn && L < 20;
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, dp ? tmp_wob : g.wob, (size_t)kDim * kOPart},
                               {w.sob, dp ? tmp_sob : g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (dp) {
      const comm::AgSeg gd[5] = {{w.wqb, g.wqb, (size_t)kQ * kQLora},
                                 {w.sqb, g.sqb, (size_t)(kQ / 32) * (kQLora / 32)},
                                 {w.woa, g.woa, (size_t)kOPart * kWoaK},
                                 {w.soa, g.soa, (size_t)(kOPart / 32) * (kWoaK / 32)},
                                 {w.sink, g.sink, (size_t)kHeads * sizeof(float)}};
      comm::allgather_multi(ch, gd, 5, st);
      // Interleave 4 ranks' [5120][2048] L1 K-slices into one [5120][8192] L1 matrix wob_all (+ scales)
      const size_t krow_p = (size_t)(kOPart / 64) * 512, krow_f = kRanks * krow_p;
      const size_t wslice = (size_t)(kDim / 8) * krow_p;
      const size_t srow_p = kOPart / 32, srow_f = kRanks * srow_p;
      const size_t sslice = (size_t)(kDim / 32) * srow_p;
      for (int r = 0; r < kRanks; ++r) {
        CUDA_CHECK(cudaMemcpy2DAsync(g.wob_all + r * krow_p, krow_f, tmp_wob + r * wslice, krow_p, krow_p, kDim / 8,
                                     cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpy2DAsync(g.sob_all + r * srow_p, srow_f, tmp_sob + r * sslice, srow_p, srow_p, kDim / 32,
                                     cudaMemcpyDeviceToDevice, st));
      }
      if (p.dense_fp4 && L >= 2) {
        static const int wqb_minl = std::getenv("DSGB10_PF_WQB_MINL") ? std::atoi(std::getenv("DSGB10_PF_WQB_MINL")) : 2;
        auto mk4 = [&](uint8_t*& W8, uint8_t*& S8, int N, int K, uint8_t*& W4, uint8_t*& S4) {
          W4 = dalloc<uint8_t>((size_t)N * K / 2);
          S4 = dalloc<uint8_t>((size_t)N * K / 32);
          dsk::quant_fp8_to_mxf4_l3(W8, S8, W4, S4, N, K, st);
          CUDA_CHECK(cudaStreamSynchronize(st));
          cudaFree(W8); cudaFree(S8);
          W8 = nullptr; S8 = nullptr;
        };
        if ((p.dense_fp4 & 1) && L >= wqb_minl) mk4(g.wqb, g.sqb, kRanks * kQ, kQLora, g.wqb_4, g.sqb_4);
        if ((p.dense_fp4 & 2) && p.woa_fp8 && (p.dense_fp4 & 4))
          mk4(g.woa, g.soa, kRanks * kOPart, kWoaK, g.woa_4, g.soa_4);
        if ((p.dense_fp4 & 4) && p.woa_fp8) mk4(g.wob_all, g.sob_all, kDim, kRanks * kOPart, g.wob_4, g.sob_4);
      }
    }
    if (kv_src(L)) {  // this rank's 128 rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (p.dp_sh && L < 20) {
      const size_t w13p = (size_t)kInterPart * kDim, s13p = (size_t)(kInterPart / 32) * (kDim / 32);
      const comm::AgSeg gs[6] = {{w.moe.sh_w1, g.sh_w1, w13p}, {w.moe.sh_s1, g.sh_s1, s13p},
                                 {w.moe.sh_w3, g.sh_w3, w13p}, {w.moe.sh_s3, g.sh_s3, s13p},
                                 {w.moe.sh_w2, tmp_wob, w13p}, {w.moe.sh_s2, tmp_sob, s13p}};
      comm::allgather_multi(ch, gs, 6, st);
      const size_t krow_p = (size_t)(kInterPart / 64) * 512, krow_f = kRanks * krow_p;
      const size_t wslice = (size_t)(kDim / 8) * krow_p;
      const size_t srow_p = kInterPart / 32, srow_f = kRanks * srow_p;
      const size_t sslice = (size_t)(kDim / 32) * srow_p;
      for (int r = 0; r < kRanks; ++r) {
        CUDA_CHECK(cudaMemcpy2DAsync(g.sh_w2 + r * krow_p, krow_f, tmp_wob + r * wslice, krow_p, krow_p, kDim / 8,
                                     cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpy2DAsync(g.sh_s2 + r * srow_p, srow_f, tmp_sob + r * sslice, srow_p, srow_p, kDim / 32,
                                     cudaMemcpyDeviceToDevice, st));
      }
      if ((p.dense_fp4 & 8) && p.moe_fp4 && L >= 2) {
        auto mk4 = [&](uint8_t*& W8, uint8_t*& S8, int N, int K, uint8_t*& W4, uint8_t*& S4) {
          W4 = dalloc<uint8_t>((size_t)N * K / 2);
          S4 = dalloc<uint8_t>((size_t)N * K / 32);
          dsk::quant_fp8_to_mxf4_l3(W8, S8, W4, S4, N, K, st);
          CUDA_CHECK(cudaStreamSynchronize(st));
          cudaFree(W8); cudaFree(S8);
          W8 = nullptr; S8 = nullptr;
        };
        mk4(g.sh_w1, g.sh_s1, kRanks * kInterPart, kDim, g.sh_w1_4, g.sh_s1_4);
        mk4(g.sh_w3, g.sh_s3, kRanks * kInterPart, kDim, g.sh_w3_4, g.sh_s3_4);
        mk4(g.sh_w2, g.sh_s2, kDim, kRanks * kInterPart, g.sh_w2_4, g.sh_s2_4);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  if (tmp_wob) CUDA_CHECK(cudaFree(tmp_wob));
  if (tmp_sob) CUDA_CHECK(cudaFree(tmp_sob));
  if (p.use_cublaslt) {
    const size_t tmp_rm_b = std::max((size_t)kRanks * kQ * kQLora, (size_t)kDim * kRanks * kOPart);
    uint8_t* tmp_rm = dalloc<uint8_t>(tmp_rm_b);
    auto conv = [&](uint8_t* W_l1, const uint8_t* S_blk32, uint8_t*& S_swz, int N, int K) {
      if (!W_l1 || !S_blk32) return;
      dsk::untile_fp8_l1_to_rm(W_l1, tmp_rm, N, K, st);
      CUDA_CHECK(cudaMemcpyAsync(W_l1, tmp_rm, (size_t)N * K, cudaMemcpyDeviceToDevice, st));
      S_swz = dalloc<uint8_t>(dsk::cublaslt_scale_swz_bytes(N, K));
      dsk::cublaslt_swizzle_sfb_blk32(S_blk32, S_swz, N, K, st);
    };
    for (int L = 0; L < 20; ++L) {
      PLayer& g = p.pl[L];
      conv(g.wqa, g.sqa, g.sqa_swz, kQLora, kDim);
      conv(g.wkv, g.skv, g.skv_swz, kHead, kDim);
      if (p.dp_attn && L < 20) {
        conv(g.wqb, g.sqb, g.sqb_swz, kRanks * kQ, kQLora);
        conv(g.wob_all, g.sob_all, g.sob_all_swz, kDim, kRanks * kOPart);
      }
      if (p.dp_sh && L < 20) conv(g.sh_w2, g.sh_s2, g.sh_s2_swz, kDim, kRanks * kInterPart);
      if (engram_layer(L) && store && g.ewkv && g.eskv) {
        const size_t e_swz_b = dsk::cublaslt_scale_swz_bytes(kEngramN, kEngramK);
        g.eskv_swz = dalloc<uint8_t>(kRanks * e_swz_b);
        for (int r = 0; r < kRanks; ++r) {
          uint8_t* We = g.ewkv + (size_t)r * ewb;
          dsk::untile_fp8_l1_to_rm(We, tmp_rm, kEngramN, kEngramK, st);
          CUDA_CHECK(cudaMemcpyAsync(We, tmp_rm, ewb, cudaMemcpyDeviceToDevice, st));
          dsk::cublaslt_swizzle_sfb_blk32(g.eskv + (size_t)r * esb, g.eskv_swz + (size_t)r * e_swz_b, kEngramN,
                                         kEngramK, st);
        }
      }
    }
    sync();
    CUDA_CHECK(cudaFree(tmp_rm));
    dsk::cublaslt_fp8_prewarm(Q, kRanks * kOPart, st);
    if (rank == 0)
      std::printf("pf: rank 0: cuBLASLt VEC32_UE8M0 enabled (ver=%zu)\n", dsk::cublaslt_fp8_version());
  }
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free)\n", rank,
              M, (double)(free0 - free1) / 1073741824.0, free1 / 1073741824.0);
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : 3;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.Q * kFeatRow);
    g_feat_rows = p.Q;
  }
  for (int r = 0; r < p.n; r += dspark::kMaxHidden) {
    const int m = std::min(dspark::kMaxHidden, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

static void prof_eng_end(Prefill& p, cudaStream_t st) {
  if (p.prof_lvl <= 0) return;
  CUDA_CHECK(cudaEventRecord(p.ev_eng[1], st));
  CUDA_CHECK(cudaEventSynchronize(p.ev_eng[1]));
  float ms = 0.f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, p.ev_eng[0], p.ev_eng[1]));
  p.eng_ms += ms;
  p.eng_layer_ms = ms;
}

void Model::Impl::prefill_engram(int a, int M, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = a, p.e_n[set] = M;
  p.e_unit[set] = cur_unit, p.e_gen[set] = hist_gen;
  p.e_recent = set;
  p.e_a2a[set][0] = p.e_a2a[set][1] = false;
  if (!store) return;
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  if ((int)hist.size() < a + M) die("prefill: Engram lookups for [%d, %d) with %zu tokens", a, a + M, hist.size());
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.ids[set].data());
  const bool use_a2a = pf_engram_a2a_on() && M >= 256;
  const int Q_e = q_rows(M);
  const int r0_e = rank * Q_e;
  const int n_e = std::max(0, std::min(Q_e, M - r0_e));
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    engram::Request rq;
    if (use_a2a) {
      cm.build_a2a(store->split(), e, p.ids[set].data(), M, Q_e);
      if (n_e > 0) cm.offsets_a2a(rank, r0_e, n_e, p.e_off[set][e]);
      p.e_seg[set][e] = cm.a2a_slot_bytes();
      p.e_a2a[set][e] = true;
      rq.bucket_q = Q_e;
      rq.bucket_stride = p.e_seg[set][e];
    } else {
      cm.build(store->split(), e, p.ids[set].data(), M);
      cm.offsets(p.e_off[set][e]);
      p.e_seg[set][e] = cm.seg_bytes();
      p.e_a2a[set][e] = false;
      rq.bucket_q = 0;
      rq.bucket_stride = 0;
    }
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// This rank's rows: the lookups (every rank's cells, all-gathered or sparse all-to-all), then every
// rank's quarter of the keys and the value with every rank's weights (one GEMM of four segments,
// or cuBLASLt on encoder layers), the partial dots in the decode step's per-rank pieces, and the
// combine summing them in rank order.
static const int* pf_rsb();

void Model::Impl::engram_apply_p(int L, int M, int set, bool allow_dedup) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  if (p.prof_lvl > 0) CUDA_CHECK(cudaEventRecord(p.ev_eng[0], st));
  ops::wait_seq(&p.e_done[2 * set + e], &p.e_wait[2 * set + e], st);
  uint32_t* off_ptr = nullptr;
  if (p.e_a2a[set][e]) {
    comm::DevChannel ec = ch;
    if (ec.cap > (2u << 20)) ec.cap = 2u << 20;
    const comm::A2aSeg eseg{p.e_send[set][e], p.e_seg[set][e], p.e_gath, p.e_seg[set][e], p.e_seg[set][e]};
    comm::alltoall_rows(ec, &eseg, 1, 1, st, pf_rsb()[3]);
    off_ptr = p.e_off[set][e];
  } else {
    comm::allgather(ch, p.e_send[set][e], p.e_gath, p.e_seg[set][e], st);
    off_ptr = p.e_off[set][e] + (size_t)p.r0 * kEngramCols;
  }
  const int n = p.n;
  if (n == 0) {
    prof_eng_end(p, st);
    return;
  }
  bool plan_active = false;
  int U = 0;
  if (allow_dedup && pf_engram_dedup_on() && n >= 64) {
    if (!p.e_dedup_valid || p.e_dedup_a != p.a_cur || p.e_dedup_n != n) {
      engram::build_4gram_dedup_plan(hist.data(), (int)hist.size(), p.a_cur, p.r0, n, emap, p.e_dedup_plan);
      if (p.e_dedup_plan.active) {
        const int U_ = p.e_dedup_plan.unique_n;
        for (int i = 0; i < U_; ++i) p.e_uniq_src_h[i] = p.e_dedup_plan.unique_src[(size_t)i];
        for (int i = 0; i < n; ++i) p.e_row2uniq_h[i] = p.e_dedup_plan.row_to_unique[(size_t)i];
        CUDA_CHECK(cudaMemcpyAsync(p.e_uniq_src_d, p.e_uniq_src_h, (size_t)U_ * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(p.e_row2uniq_d, p.e_row2uniq_h, (size_t)n * 4, cudaMemcpyHostToDevice, st));
      }
      p.e_dedup_a = p.a_cur;
      p.e_dedup_n = n;
      p.e_dedup_valid = true;
    }
    plan_active = p.e_dedup_plan.active;
    U = p.e_dedup_plan.unique_n;
  }
  const int gm = plan_active ? U : n;
  if (plan_active)
    ops::engram_pack_dedup(p.e_gath, off_ptr, p.e_uniq_src_d, U, p.e_xq, p.e_xs, st);
  else
    ops::engram_pack(p.e_gath, off_ptr, n, p.e_xq, p.e_xs, st);
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32);
  if (p.use_cublaslt && g.eskv_swz) {
    const size_t e_swz_b = dsk::cublaslt_scale_swz_bytes(kEngramN, kEngramK);
    for (int r = 0; r < kRanks; ++r)
      dsk::gemm_fp8_rm_cublaslt(p.e_xq, p.e_xs, gm, g.ewkv + (size_t)r * wb,
                                g.eskv_swz + (size_t)r * e_swz_b, g.eskv + (size_t)r * sb,
                                kEngramN, kEngramK, p.e_kv + (size_t)r * p.Q * kEngramN, st);
  } else {
    dsk::Fp8Seg seg[kRanks];
    for (int r = 0; r < kRanks; ++r)
      seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.e_kv + (size_t)r * p.Q * kEngramN, kEngramN};
    dsk::gemm_fp8_p(p.e_xq, p.e_xs, gm, seg, kRanks, kEngramK, st);
  }
  for (int r = 0; r < kRanks; ++r)
    ops::engram_partial(p.x, p.e_kv + (size_t)r * p.Q * kEngramN, w.e_w, r, n,
                        p.e_part + (size_t)r * n * kEngramPartBytes, st,
                        plan_active ? p.e_row2uniq_d : nullptr);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) {
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemset2DAsync(p.e_part + ((size_t)r * n + i0) * kEngramPartBytes + 32, kEngramPartBytes, 0,
                                     (size_t)kEngramSeg * 2, i1 - i0, st));
    });
  ops::engram_combine(p.x, p.e_part, n, p.x, st);
  prof_eng_end(p, st);
  (void)M;
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
// Wave 1F: Cap per-chunk allgather payload to <= 1 MiB (<= 512 KiB/domain on to_opp), matching
// dnRS's 0-drop burst envelope on switchless hairpin transit NICs (DSGB10_RING_DIRECT=3).
// Eliminates ConnectX-7 rx_out_of_buffer drops and 67.1 ms roce_adp_retrans_to spikes in agF and q/kv.
// Set DSGB10_PF_AG_CHUNK=0 to use the full channel capacity.
static const int* pf_rsb();
static comm::DevChannel pf_ag_ch(const comm::DevChannel& ch) {
  static const uint32_t lim = [] {
    const char* e = std::getenv("DSGB10_PF_AG_CHUNK");
    if (e) {
      const long v = std::atol(e);
      return v > 0 ? (uint32_t)(v & ~63L) : 0u;
    }
    const char* rd = std::getenv("DSGB10_RING_DIRECT");
    const int direct = rd ? std::atoi(rd) : 0;
    return direct >= 3 ? (uint32_t)(1L << 20) : 0u;
  }();
  comm::DevChannel c = ch;
  if (lim >= 4096 && lim < c.cap) c.cap = lim;
  return c;
}

// AG_COMP carry fix: local compressor_emit on ranks 0..3 leaves each rank's own last 16 rows in its carry;
// all ranks need the chunk's true last 16 rows (rank 3's rows for M = 4Q, Q >= 16). Broadcast rank 3's
// carry_kv + carry_sc (64 KiB/rank) into every rank's carry buffers via p.part scratch (>= 1.25 MiB).
static void pf_broadcast_carry3(const comm::DevChannel& ch, Prefill& p, const KvSrc& k, cudaStream_t st) {
  const size_t bytes = (size_t)16 * kHead * sizeof(float);  // 32 KiB each
  if ((size_t)4 * p.rq * kDim * 2 < 8 * bytes) die("pf_broadcast_carry3: p.part scratch too small");
  uint8_t* buf = reinterpret_cast<uint8_t*>(p.part);
  comm::allgather(pf_ag_ch(ch), k.carry_kv, buf, bytes, st);
  comm::allgather(pf_ag_ch(ch), k.carry_sc, buf + 4 * bytes, bytes, st);
  CUDA_CHECK(cudaMemcpyAsync(k.carry_kv, buf + 3 * bytes, bytes, cudaMemcpyDeviceToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(k.carry_sc, buf + 4 * bytes + 3 * bytes, bytes, cudaMemcpyDeviceToDevice, st));
}

// Wave 4A: Slice-pipelined bndA -> agF(yq4, ys4) overlap (default S=2, tunable via DSGB10_PF_AG_SLICES=1|2|4).
// Splits bndA into S row slices of qs = Q/S rows writing slice-major [s][4][qs] into the same yq4/ys4 buffer,
// launching agF slice s on idle p.cs immediately after bndA slice s completes (hiding agF behind bndA + router + dp_sh).
static int pf_ag_slices(int Q) {
  static const int req = [] {
    const char* e = std::getenv("DSGB10_PF_AG_SLICES");
    int v = e ? std::atoi(e) : 2;
    return (v == 1 || v == 2 || v == 4) ? v : 2;
  }();
  if (req == 4 && Q >= 128 && (Q % 32) == 0) return 4;
  if (req >= 2 && Q >= 64 && (Q % 16) == 0) return 2;
  return 1;
}

void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out, bool fp4_ffn, const bf16* sub_prev, const float* post_prev,
                             const float* comb_prev, bool discard_sub_prev, bool discard_sub, bool discard_res) {
  Prefill& p = *pf;
  dsk::HcBoundary b;
  b.sub = U(sub), b.res = U(res), b.post = post, b.comb = comb, b.pre = pre, b.y = U(out);
  b.sub_prev = U(sub_prev), b.post_prev = post_prev, b.comb_prev = comb_prev;
  b.discard_sub_prev = discard_sub_prev;
  // Only the final layer (nL < 0 && out == nullptr) feeds the LM head via p.yraw; skip dead p.yraw before Engram.
  b.x_out = (out == nullptr) ? U(p.yraw) : nullptr;
  // Discard dead sub and res lines from L2 after reading to eliminate dirty L2 writebacks to LPDDR5X.
  b.discard_sub = discard_sub && (sub != nullptr);
  b.discard_res = discard_res && (sub != nullptr && opt.wave_probe == 0);
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    b.x_out = U(p.y);
    if (fp4_ffn) {
      b.xq4 = p.yq4 + (size_t)p.r0 * (kDim / 2);
      b.xs4 = p.ys4 + (size_t)p.r0 * (kDim / 32);
      // Dual FP8+FP4 quant in one register pass when dp_sh uses FP8 shared expert weights.
      if (nh == 1 && p.dp_sh && p.pl[nL].sh_w1_4 == nullptr) {
        b.xq = p.yq + (size_t)p.r0 * kDim;
        b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
      }
    } else {
      b.xq = p.yq + (size_t)p.r0 * kDim;
      b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
    }
    b.pre_out = pre_out, b.post_out = post_out, b.comb_out = comb_out;
    b.skip_x_out = (nh == 0 && !kv_src(nL) && !idx_src(nL) && !active_loop_lora(nL));
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot. On entry qq/qs hold every row's queries' act_quant and y this rank's normed input.
void Model::Impl::index_p(int L, int a, int M) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ratio = ratio_of(L), slot = idx_slot(L);
  const bool dp = pf_dp_active(p, L, M);
  dsk::IdxSbCache* sbc = (L < 20) ? &p.idx_sb[kv_slot(kv_source(L))] : nullptr;
  if (sbc) {
    const attn::IndexKeys ikc = kvs[kv_slot(kv_source(L))].keys();
    const bool bad = sbc->unit != cur_unit || sbc->gen != hist_gen || sbc->ik_k != ikc.k || sbc->ik_sc != ikc.sc ||
                     sbc->ratio != ratio || sbc->next_a != a || a == 0 || n <= 0;
    if (bad) sbc->valid_full_sb = 0;
    sbc->unit = cur_unit;
    sbc->gen = hist_gen;
    sbc->ik_k = ikc.k;
    sbc->ik_sc = ikc.sc;
    sbc->ratio = ratio;
    sbc->built_this_call = false;
  }
  int sbc_last_pos = -1, sbc_max_n = 0;
  if (n > 0) {
    const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
    const size_t qoff = dp ? 0 : (size_t)r0 * kQLora;
    dsk::gemm_fp8_p(p.qq + qoff, p.qs + qoff / 32, n, &qs, 1, kQLora, st);
    dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
    ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);  // a bf16 F.linear, as the decode step's
    const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
    int* top_dst = dp ? p.topk[slot] : p.topk_mine;
    if (reindex(L)) {  // layer 20's pool: a CTA per (2048 positions, row)
      attn::IndexScan sc;
      sc.blocks = p.pool;
      sc.nblocks = kPoolBlocks;
      const attn::IndexSel top{kIdxTopk, top_dst, p.topkey, kIdxTopk};
      attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, sc, kPoolBlocks * 8, p.keys,
                        kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
    } else {  // every position so far: the prefill scan, a CTA per 256 positions and rows, in batches of rows
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const int ks = std::max(attn::kScoreAlign, max_scan);
      const int batch = std::max(1, std::min({n, kIdxMaxBatch, (int)((size_t)kIdxBatch * kstride / ks)}));
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf, p.pos + r0, rope_yarn, q, nullptr, n, st);
      const int M4 = 4 * Q;
      const size_t part_bytes = (size_t)M4 * kDim * sizeof(bf16);
      const size_t o_bytes = (size_t)M4 * kQ * sizeof(bf16);
      const size_t q_pack_bytes = (size_t)Q * dsk::kIdxStridedRowBytes;
      const size_t topk_bytes = (size_t)Q * kIdxTopk * sizeof(int);
      const size_t pos_bytes = ((size_t)Q * sizeof(int) + 255) & ~size_t(255);
      const bool use_strided = pf_idx_strided_on() && dp && !reindex(L) && n == Q && Q >= 64 && (Q % 4 == 0) &&
                               M == 4 * Q && (a + M) >= pf_idx_strided_min() && p.part && p.o && p.keys &&
                               part_bytes >= q_pack_bytes + 256 &&
                               part_bytes >= pos_bytes + topk_bytes + 256 &&
                               o_bytes >= q_pack_bytes + 256 && o_bytes >= topk_bytes + 256;
      if (use_strided) {
        uint8_t* send_q = reinterpret_cast<uint8_t*>(p.part);
        uint8_t* recv_q = reinterpret_cast<uint8_t*>(p.o);
        dsk::idx_strided_pack_q(q, p.pos + r0, Q, send_q, st);
        const comm::A2aSeg qseg{send_q, dsk::kIdxStridedRowBytes, recv_q, dsk::kIdxStridedRowBytes,
                                dsk::kIdxStridedRowBytes};
        comm::alltoall_rows(pf_ag_ch(ch), &qseg, 1, Q / 4, st, kRsBlocks);
        int* pos_strided = reinterpret_cast<int*>(p.part);
        int* topk_strided = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(p.part) + pos_bytes);
        dsk::idx_strided_unpack_q(recv_q, q, pos_strided, Q, st);
        dsk::index_topk_p(q, pos_strided, Q, ratio, ik, max_scan, batch, p.keys, ks, kIdxTopk, topk_strided,
                          p.topkey, nullptr, kPoolBlocks, p.pool, p.poolkey, st, p.idx_gh, p.bkeys, sbc);
        const size_t topk_row_b = (size_t)kIdxTopk * sizeof(int);
        const comm::A2aSeg tseg{topk_strided, topk_row_b, reinterpret_cast<int*>(p.o), topk_row_b, topk_row_b};
        comm::alltoall_rows(pf_ag_ch(ch), &tseg, 1, Q / 4, st, kRsBlocks);
        dsk::idx_strided_unpack_topk(reinterpret_cast<int*>(p.o), Q, kIdxTopk, top_dst, kIdxTopk, st);
        sbc_last_pos = a + M - 4 + rank;
        sbc_max_n = max_scan;
      } else {
        dsk::index_topk_p(q, p.pos + r0, n, ratio, ik, max_scan, batch, p.keys, ks, kIdxTopk, top_dst,
                          p.topkey, L == 20 ? p.bkeys : nullptr, kPoolBlocks, p.pool, p.poolkey, st, p.idx_gh, p.bkeys,
                          sbc);
        sbc_last_pos = a + r0 + n - 1;
        sbc_max_n = max_scan;
      }
    }
  }
  if (!dp) comm::allgather(pf_ag_ch(ch), p.topk_mine, p.topk[slot], (size_t)Q * kIdxTopk * 4, st);
  if (sbc) {
    if (n > 0 && sbc->built_this_call && sbc_last_pos >= 0) {
      const int n_lim = std::min(sbc_max_n, (sbc_last_pos + 1) / ratio);
      sbc->valid_full_sb = std::max(0, n_lim) / 256;
    } else {
      sbc->valid_full_sb = 0;
    }
    sbc->next_a = a + M;
  }
}

// ---- the window ------------------------------------------------------------------------------------

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin) {
  Prefill& p = *pf;
  constexpr size_t kv = kHead, sc = kHead / 32;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    const bool lp1 = loop_pass >= 1 && L >= loop::kCoreStart && L < loop::kCoreEnd && loop_ring_kv[L - loop::kCoreStart];
    uint8_t* rk = (lp1 ? loop_ring_kv[L - loop::kCoreStart] : ring_kv[L]) + slot * kv;
    uint8_t* rs = (lp1 ? loop_ring_sc[L - loop::kCoreStart] : ring_sc[L]) + slot * sc;
    uint8_t* lk = p.lin_kv + (size_t)(q - base) * kv;
    uint8_t* ls = p.lin_sc + (size_t)(q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, st));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters.
static void rs_join(Prefill& p, cudaStream_t st) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// ---- attention ---------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
static void prof_rec(Prefill& p, int slot, cudaStream_t st) {
  if (p.prof_lvl > 0) CUDA_CHECK(cudaEventRecord(p.ev_pr[slot], st));
}
static void prof_acc(Prefill& p, int from, int to, cudaStream_t st) {
  if (p.prof_lvl <= 0) return;
  CUDA_CHECK(cudaEventSynchronize(p.ev_pr[to]));
  for (int i = from; i < to; ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, p.ev_pr[i], p.ev_pr[i + 1]));
    p.prof_ms[i] += ms;
  }
}
static void prof_layer_print(Prefill& p, int L, int M, cudaStream_t st) {
  if (p.prof_lvl < 2 || M < 1024) return;
  CUDA_CHECK(cudaEventSynchronize(p.ev_pr[Prefill::kPrCount]));
  double t[14];
  for (int i = 0; i < 14; ++i) {
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, p.ev_pr[i], p.ev_pr[i + 1]));
    t[i] = ms;
  }
  std::printf("pf-L%02d M=%d | wqa=%.2f agA=%.2f q/kv=%.2f kv/q=%.2f idx=%.2f attn=%.2f woa=%.2f wob=%.2f bndA=%.2f | "
              "rtr=%.2f agF=%.2f up=%.2f dnRS=%.2f bndF=%.2f eng=%.2f\n",
              L, M, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11], t[12], t[13],
              p.eng_layer_ms);
  std::fflush(stdout);
  p.eng_layer_ms = 0.0;
}

void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  NVTX_RANGE("attn L%02d", L);
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  p.skip_h4b_active = false;
  const bool pr = p.prof_lvl > 0 && win_lo < 0 && L < 20;
  if (pr) prof_rec(p, Prefill::kPrWqa, st);
  // this rank's rows of wq_a, wkv and the compressor (all of each), then every row by one all-gather
  const int ncomp = kv_src(L) && win_lo < 0 ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  const loop::LayerLoRA* ll = active_loop_lora(L);
  const bool use_skip_h4b = pf_skip_h4b_on() && L < 20 && opt.wave_probe == 0 && !ll;
  if (n > 0) {
    if (p.use_cublaslt && g.sqa_swz && g.skv_swz) {
      dsk::gemm_fp8_rm_cublaslt(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.wqa, g.sqa_swz,
                                g.sqa, kQLora, kDim, p.qa + (size_t)r0 * kQLora, st);
      dsk::gemm_fp8_rm_cublaslt(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.wkv, g.skv_swz,
                                g.skv, kHead, kDim, p.kvx + (size_t)r0 * kHead, st);
    } else {
      const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                  {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    }
    if (ll) {
      loop::lora_add_bf16(p.qa + (size_t)r0 * kQLora, p.y, ll->wq_a, loop_st.lora_mid, n, st);
      loop::lora_add_bf16(p.kvx + (size_t)r0 * kHead, p.y, ll->wkv, loop_st.lora_mid, n, st);
    }
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);  // ratio 1: model.py projects in bf16
    }
  }
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  const bool qnorm_fuse = pf_qnorm_fuse_on();
  const bool do_ag_kvq = pf_ag_kvq_on() && win_lo < 0;
  const int comp_ratio = ncomp ? ratio_of(L) : 0;
  const size_t comp_j0 = ncomp ? (size_t)(a / comp_ratio) : 0;
  const size_t comp_qe = ncomp ? (size_t)(Q / comp_ratio) : 0;
  bool do_ag_comp = false;
  if (ncomp && pf_ag_comp_mode() == 1 && M == 4 * Q && (a % (4 * comp_ratio) == 0) && (Q % (4 * comp_ratio) == 0) &&
      (comp_ratio == 1 || Q >= 16)) {
    const KvSrc& k = kvs[kv_slot(L)];
    if ((k.cap % 4 == 0) && (comp_j0 + 4 * comp_qe <= (size_t)k.cap) &&
        ((((uintptr_t)(k.iksc + comp_j0 * 4)) & 15) == 0))
      do_ag_comp = true;
  }
  if (n > 0 && (do_ag_kvq || do_ag_comp)) {
    if (do_ag_kvq)
      attn::kv_write(U(p.kvx + (size_t)r0 * kHead), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);
    if (do_ag_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{comp_ratio, nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf + (size_t)r0 * kHead, ncomp > 1 ? p.cscf + (size_t)r0 * kHead : nullptr,
                            p.pos + r0, n, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                            k.compressed(), k.keys(), nullptr, 0, st);
      if (comp_ratio > 1) pf_broadcast_carry3(ch, p, k, st);
    }
  }
  if (pr) prof_rec(p, Prefill::kPrAgAttn, st);
  if (pf_dp_active(p, L, M)) {
    p.skip_h4b_active = use_skip_h4b;
    cs_after(p, st, 0);
    comm::AgSeg ag[comm::kMaxAgSegs + 2];
    int nag = 0;
    bool bnd_only = false;
    if (do_ag_kvq) {
      uint8_t* lkv0 = p.lin_kv + (size_t)(a - base) * kHead;
      uint8_t* lsc0 = p.lin_sc + (size_t)(a - base) * (kHead / 32);
      if (pf_swa_boundary_ag_on() && M == 4 * Q && Q >= attn::kRing) {
        bool covered = true;
        for (const auto& sn : snaps) {
          bool ok = false;
          for (int r = 0; r < kRanks; ++r) {
            const int hi = a + (r + 1) * Q;
            if (sn.first - kSnapRows >= hi - attn::kRing && sn.first <= hi) {
              ok = true;
              break;
            }
          }
          if (!ok) {
            covered = false;
            break;
          }
        }
        bnd_only = covered;
      }
      if (bnd_only) {
        const size_t tail_off = (size_t)(r0 + Q - attn::kRing);
        ag[nag++] = {lkv0 + tail_off * kHead, p.lin_kv_bnd, (size_t)attn::kRing * kHead};
        ag[nag++] = {lsc0 + tail_off * (kHead / 32), p.lin_sc_bnd, (size_t)attn::kRing * (kHead / 32)};
      } else {
        ag[nag++] = {lkv0 + (size_t)r0 * kHead, lkv0, (size_t)Q * kHead};
        ag[nag++] = {lsc0 + (size_t)r0 * (kHead / 32), lsc0, (size_t)Q * (kHead / 32)};
      }
    } else {
      ag[nag++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
    }
    if (ncomp) {
      if (do_ag_comp) {
        const KvSrc& k = kvs[kv_slot(L)];
        const size_t my_j = comp_j0 + (size_t)rank * comp_qe;
        ag[nag++] = {k.ckv + my_j * 256, k.ckv + comp_j0 * 256, comp_qe * 256};
        ag[nag++] = {k.csc + my_j * 32, k.csc + comp_j0 * 32, comp_qe * 32};
        ag[nag++] = {k.ik + my_j * 64, k.ik + comp_j0 * 64, comp_qe * 64};
        ag[nag++] = {k.iksc + my_j * 4, k.iksc + comp_j0 * 4, comp_qe * 4};
      } else {
        ag[nag++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
        if (ncomp > 1) ag[nag++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
      }
    }
    comm::allgather_multi(pf_ag_ch(ch), ag, nag, p.cs, kRsBlocks);
    if (pr) prof_rec(p, Prefill::kPrQproj, st);
    if (n > 0) {
      if (g.wqb_4) {
        // Wave 11D: fused 1-read RMSNorm(1280) + MXFP4 (in p.qr scratch) + simultaneous FP8 p.qq/p.qs on idx_src layers!
        uint8_t* q4 = reinterpret_cast<uint8_t*>(p.qr);
        uint8_t* s4 = q4 + (((size_t)n * (kQLora / 2) + 255) & ~(size_t)255);
        dsk::rmsnorm_1280_mxf4(p.qa + (size_t)r0 * kQLora, w.q_norm, n, kNormEps, q4, s4,
                               idx_src(L) ? p.qq : nullptr, idx_src(L) ? p.qs : nullptr, st);
        dsk::gemm_mxf4_k64_p(q4, s4, n, g.wqb_4, g.sqb_4, kRanks * kQ, kQLora, p.q, st);
      } else if (qnorm_fuse && !g.wqb_4) {
        attn::q_norm_act_quant(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), p.qq, p.qs, n, st);
        if (p.use_cublaslt && g.sqb_swz) {
          dsk::gemm_fp8_rm_cublaslt(p.qq, p.qs, n, g.wqb, g.sqb_swz, g.sqb, kRanks * kQ, kQLora, p.q, st);
        } else {
          const dsk::Fp8Seg qseg{g.wqb, g.sqb, p.q, kRanks * kQ};
          dsk::gemm_fp8_p(p.qq, p.qs, n, &qseg, 1, kQLora, st);
        }
      } else {
        attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
        dsk::act_quant(p.qr, n, kQLora, p.qq, p.qs, st);
        if (p.use_cublaslt && g.sqb_swz) {
          dsk::gemm_fp8_rm_cublaslt(p.qq, p.qs, n, g.wqb, g.sqb_swz, g.sqb, kRanks * kQ, kQLora, p.q, st);
        } else {
          const dsk::Fp8Seg qseg{g.wqb, g.sqb, p.q, kRanks * kQ};
          dsk::gemm_fp8_p(p.qq, p.qs, n, &qseg, 1, kQLora, st);
        }
      }
    }
    rs_join(p, st);
    if (pr) prof_rec(p, Prefill::kPrKv, st);
    if (bnd_only) {
      uint8_t* lkv0 = p.lin_kv + (size_t)(a - base) * kHead;
      uint8_t* lsc0 = p.lin_sc + (size_t)(a - base) * (kHead / 32);
      for (int r = 0; r < kRanks; ++r) {
        if (r == rank) continue;
        const size_t dst_row = (size_t)((r + 1) * Q - attn::kRing);
        CUDA_CHECK(cudaMemcpyAsync(lkv0 + dst_row * kHead, p.lin_kv_bnd + (size_t)r * attn::kRing * kHead,
                                   (size_t)attn::kRing * kHead, cudaMemcpyDeviceToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(lsc0 + dst_row * (kHead / 32),
                                   p.lin_sc_bnd + (size_t)r * attn::kRing * (kHead / 32),
                                   (size_t)attn::kRing * (kHead / 32), cudaMemcpyDeviceToDevice, st));
      }
    }
    ring_copy(L, base, a, base, true);
    if (!do_ag_kvq) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
    if (ncomp && !do_ag_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                            k.compressed(), k.keys(), nullptr, 0, st);
    }
    if (pr) prof_rec(p, Prefill::kPrIdx, st);
    if (idx_src(L)) index_p(L, a, M);
    if (pr) prof_rec(p, Prefill::kPrAttn, st);
    const int kmax = L < 2 ? 0 : kIdxTopk;
    const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
    const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
    if (n > 0) {
      if (p.dp_attn32) {
        const int out_fmt = g.woa_4 ? 2 : (p.woa_fp8 ? 1 : 0);
        dsk::sparse_attn_dp32_p(U(p.q), p.pos + r0, n, tab, win, ckv, tk, kmax, g.sink, U(p.o), st, std::max(win_lo, 0),
                                out_fmt);
      } else {
        dsk::sparse_attn_dp_p(U(p.q), p.pos + r0, n, tab, win, ckv, tk, kmax, g.sink, U(p.o), st, std::max(win_lo, 0));
      }
    }
    ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
    for (const auto& sn : snaps) {
      const size_t off = (size_t)(sn.first - kSnapRows - base);
      CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
    }
    if (pr) prof_rec(p, Prefill::kPrWoa, st);
    if (n > 0) {
      if (g.woa_4) {
        const uint8_t* oq4 = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os4 = oq4 + (size_t)n * (kRanks * (kQ / 2));
        dsk::gemm_mxf4_woa_p(oq4, os4, n, g.woa_4, g.soa_4, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
      } else if (p.woa_fp8) {
        const uint8_t* oq = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os = oq + (size_t)n * (kRanks * kQ);
        dsk::gemm_woa_fp8_p(oq, os, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st,
                            g.wob_4 != nullptr);
      } else {
        dsk::gemm_woa_p(p.o, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
      }
      if (pr) prof_rec(p, Prefill::kPrWob, st);
      bf16* attn_sub = use_skip_h4b ? p.mid : p.sub;
      if (g.wob_4) {
        dsk::gemm_mxf4_k64_p(p.oq, p.os, n, g.wob_4, g.sob_4, kDim, kRanks * kOPart, attn_sub, st);
      } else if (p.use_cublaslt && g.sob_all_swz) {
        dsk::gemm_fp8_rm_cublaslt(p.oq, p.os, n, g.wob_all, g.sob_all_swz, g.sob_all, kDim, kRanks * kOPart,
                                  attn_sub, st);
      } else {
        const dsk::Fp8Seg wob_seg{g.wob_all, g.sob_all, attn_sub, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, n, &wob_seg, 1, kRanks * kOPart, st);
      }
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(attn_sub, n, gs.dir(L), gs.alpha, nullptr, st);
      if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
      const bool fp4_ffn = p.moe_fp4 && p.moe_at > 0 && !dsk::moe_prefill_fuses(M) && L < 20;
      static const bool ag_split_a = [] {
        const char* e = std::getenv("DSGB10_PF_AG_SPLIT");
        return !e || std::atoi(e) != 0;
      }();
      static const bool fp8_slice_env = [] {
        const char* e = std::getenv("DSGB10_PF_UP_V2");
        return e && std::atoi(e) > 0;
      }();
      const bool fp8_ffn_slice = !fp4_ffn && fp8_slice_env && M >= 1024 && p.moe_at > 0 && !dsk::moe_prefill_fuses(M) &&
                                 L < 20 && p.dp_sh && ag_split_a && !ll && !(opt.wave_probe >> L & 1);
      const bool can_slice = (fp4_ffn && p.dp_sh && ag_split_a && !ll && !(opt.wave_probe >> L & 1) &&
                              g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4) ||
                             fp8_ffn_slice;
      const int ag_s = can_slice ? pf_ag_slices(Q) : 1;
      p.ag_slices = ag_s;
      if (ag_s > 1) {
        const int qs = Q / ag_s;
        for (int s = 0; s < ag_s; ++s) {
          const int off = s * qs;
          const int ns = std::max(0, std::min(qs, n - off));
          const size_t qoff = ((size_t)s * kRanks + rank) * qs;
          if (ns > 0) {
            dsk::HcBoundary b;
            b.sub = U(attn_sub + (size_t)off * kDim);
            b.res = U(p.x + (size_t)off * kHcDim);
            b.post = p.a_post + (size_t)off * kHc;
            b.comb = p.a_comb + (size_t)off * kHc * kHc;
            b.pre = p.a_pre + (size_t)off * kHc;
            if (use_skip_h4b) {
              b.y = nullptr;
              b.discard_sub = false;
              b.discard_res = false;
            } else {
              b.y = U(p.mid + (size_t)off * kHcDim);
              b.discard_sub = true;
              b.discard_res = (opt.wave_probe == 0);
            }
            b.fn_parts = w.p_hcfn[1], b.scale = w.hc_scale[1], b.base = w.hc_base[1];
            b.norm_w = U(w.ffn_norm);
            b.x_out = U(p.y + (size_t)off * kDim);
            if (fp4_ffn) {
              b.xq4 = p.yq4 + qoff * (kDim / 2);
              b.xs4 = p.ys4 + qoff * (kDim / 32);
            } else {
              b.xq = p.yq + qoff * kDim;
              b.xs = p.ys + qoff * (kDim / 32);
            }
            b.pre_out = p.pm + (size_t)off * kHc;
            b.post_out = p.f_post + (size_t)off * kHc;
            b.comb_out = p.f_comb + (size_t)off * kHc * kHc;
            b.skip_x_out = false;
            dsk::hc_boundary_p(b, ns, st);
          }
          cs_after(p, st, s);
          const size_t dst_off = (size_t)s * kRanks * qs;
          const comm::AgSeg ag_sl[2] = {
              fp4_ffn ? comm::AgSeg{p.yq4 + qoff * (kDim / 2), p.yq4 + dst_off * (kDim / 2), (size_t)qs * (kDim / 2)}
                      : comm::AgSeg{p.yq + qoff * kDim, p.yq + dst_off * kDim, (size_t)qs * kDim},
              fp4_ffn ? comm::AgSeg{p.ys4 + qoff * (kDim / 32), p.ys4 + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}
                      : comm::AgSeg{p.ys + qoff * (kDim / 32), p.ys + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}};
          comm::allgather_multi(pf_ag_ch(ch), ag_sl, 2, p.cs, pf_rsb()[3]);
        }
      } else if (use_skip_h4b) {
        boundary_p(n, attn_sub, p.x, p.a_post, p.a_comb, p.a_pre, nullptr, L, 1, p.pm, p.f_post, p.f_comb, fp4_ffn,
                   nullptr, nullptr, nullptr, false, false, false);
      } else {
        boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb, fp4_ffn);
      }
    } else {
      const bool fp4_ffn = p.moe_fp4 && p.moe_at > 0 && !dsk::moe_prefill_fuses(M) && L < 20;
      static const bool ag_split_a = [] {
        const char* e = std::getenv("DSGB10_PF_AG_SPLIT");
        return !e || std::atoi(e) != 0;
      }();
      static const bool fp8_slice_env = [] {
        const char* e = std::getenv("DSGB10_PF_UP_V2");
        return e && std::atoi(e) > 0;
      }();
      const bool fp8_ffn_slice = !fp4_ffn && fp8_slice_env && M >= 1024 && p.moe_at > 0 && !dsk::moe_prefill_fuses(M) &&
                                 L < 20 && p.dp_sh && ag_split_a && !ll && !(opt.wave_probe >> L & 1);
      const bool can_slice = (fp4_ffn && p.dp_sh && ag_split_a && !ll && !(opt.wave_probe >> L & 1) &&
                              g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4) ||
                             fp8_ffn_slice;
      const int ag_s = can_slice ? pf_ag_slices(Q) : 1;
      p.ag_slices = ag_s;
      if (ag_s > 1) {
        const int qs = Q / ag_s;
        for (int s = 0; s < ag_s; ++s) {
          const size_t qoff = ((size_t)s * kRanks + rank) * qs;
          const size_t dst_off = (size_t)s * kRanks * qs;
          cs_after(p, st, s);
          const comm::AgSeg ag_sl[2] = {
              fp4_ffn ? comm::AgSeg{p.yq4 + qoff * (kDim / 2), p.yq4 + dst_off * (kDim / 2), (size_t)qs * (kDim / 2)}
                      : comm::AgSeg{p.yq + qoff * kDim, p.yq + dst_off * kDim, (size_t)qs * kDim},
              fp4_ffn ? comm::AgSeg{p.ys4 + qoff * (kDim / 32), p.ys4 + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}
                      : comm::AgSeg{p.ys + qoff * (kDim / 32), p.ys + dst_off * (kDim / 32), (size_t)qs * (kDim / 32)}};
          comm::allgather_multi(pf_ag_ch(ch), ag_sl, 2, p.cs, pf_rsb()[3]);
        }
      }
      if (pr) {
        prof_rec(p, Prefill::kPrWob, st);
        prof_rec(p, Prefill::kPrAttnBnd, st);
      }
    }
    if (pr) {
      prof_rec(p, Prefill::kPrRouter, st);
      prof_acc(p, Prefill::kPrWqa, Prefill::kPrRouter, st);
    }
    return;
  }
  // TP=4 sequence-parallel fallback: never inherit a stale sliced-FFN ag_slices from an earlier DP chunk.
  p.ag_slices = 1;
  comm::AgSeg ag[comm::kMaxAgSegs + 2];
  int nag = 0;
  ag[nag++] = {p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2};
  if (do_ag_kvq) {
    uint8_t* lkv0 = p.lin_kv + (size_t)(a - base) * kHead;
    uint8_t* lsc0 = p.lin_sc + (size_t)(a - base) * (kHead / 32);
    ag[nag++] = {lkv0 + (size_t)r0 * kHead, lkv0, (size_t)Q * kHead};
    ag[nag++] = {lsc0 + (size_t)r0 * (kHead / 32), lsc0, (size_t)Q * (kHead / 32)};
  } else {
    ag[nag++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
  }
  if (ncomp) {
    if (do_ag_comp) {
      const KvSrc& k = kvs[kv_slot(L)];
      const size_t my_j = comp_j0 + (size_t)rank * comp_qe;
      ag[nag++] = {k.ckv + my_j * 256, k.ckv + comp_j0 * 256, comp_qe * 256};
      ag[nag++] = {k.csc + my_j * 32, k.csc + comp_j0 * 32, comp_qe * 32};
      ag[nag++] = {k.ik + my_j * 64, k.ik + comp_j0 * 64, comp_qe * 64};
      ag[nag++] = {k.iksc + my_j * 4, k.iksc + comp_j0 * 4, comp_qe * 4};
    } else {
      ag[nag++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
      if (ncomp > 1) ag[nag++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
    }
  }
  if (nag <= comm::kMaxAgSegs) {
    comm::allgather_multi(pf_ag_ch(ch), ag, nag, st);
  } else {
    comm::allgather_multi(pf_ag_ch(ch), ag, 3, st);
    comm::allgather_multi(pf_ag_ch(ch), ag + 3, nag - 3, st);
  }
  if (pr) prof_rec(p, Prefill::kPrQproj, st);
  // queries + kv
  ring_copy(L, base, a, base, true);
  if (!do_ag_kvq) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
  if (ncomp && !do_ag_comp) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                          k.compressed(), k.keys(), nullptr, 0, st);
  }
  if (pr) prof_rec(p, Prefill::kPrKv, st);
  // queries: q_norm, act_quant, wq_b; the index layers' top-k
  static const bool rep_fp4 = getenv("DSGB10_PF_REPLAY_FP4") && atoi(getenv("DSGB10_PF_REPLAY_FP4")) != 0;
  const bool use_rep_fp4 = !ll && rep_fp4 && p.dense_fp4 && L >= 20 && L < kLayers - 1 && w.wqb_4 && w.wob_4;
  if (use_rep_fp4) {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    if (idx_src(L)) {
      dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
      if (pr) prof_rec(p, Prefill::kPrIdx, st);
      index_p(L, a, M);
    } else if (pr) {
      prof_rec(p, Prefill::kPrIdx, st);
    }
    dsk::quant_mxf4_perm_p(p.qr, M, kQLora, p.qq, p.qs, st);
    dsk::gemm_mxf4_k64_p(p.qq, p.qs, M, w.wqb_4, w.sqb_4, kQ, kQLora, p.q, st);
  } else if (qnorm_fuse && !ll) {
    attn::q_norm_act_quant(U(p.qa), U(w.q_norm), p.qq, p.qs, M, st);
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    if (pr) prof_rec(p, Prefill::kPrIdx, st);
    if (idx_src(L)) index_p(L, a, M);
  } else {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    if (ll) loop::lora_add_bf16(p.q, p.qr, ll->wq_b, loop_st.lora_mid, M, st);
    if (pr) prof_rec(p, Prefill::kPrIdx, st);
    if (idx_src(L)) index_p(L, a, M);
  }
  if (pr) prof_rec(p, Prefill::kPrAttn, st);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos, M, tab, win, ckv, tk, kmax, w.sink, U(p.o), st, std::max(win_lo, 0));
  // the window's last 256 positions back into the ring; snapshots of it inside the chunk
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
  }
  if (pr) prof_rec(p, Prefill::kPrWoa, st);
  if (ll) {
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, loop_st.z_woa, nullptr, nullptr, st);
    loop::grouped_woa_lora_add(loop_st.z_woa, p.o, ll->wo_a, loop_st.lora_mid, M, st);
    dsk::act_quant(loop_st.z_woa, M, kOPart, p.oq, p.os, st);
    const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &wob_seg, 1, kOPart, st);
    loop::lora_add_bf16(p.part, loop_st.z_woa, ll->wo_b, loop_st.lora_mid, M, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (n > 0) {
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  } else if (use_rep_fp4) {
    // Wave 8B: fused FP8 wo_a (FP4 epilogue) + 1x MXFP4 wo_b (already in VRAM) + BF16 reduce-scatter.
    // Reuses p.part as temporary o8q/o8s scratch (M*8448 <= 4*Q*10240 bytes, 0 extra VRAM).
    uint8_t* o8q = reinterpret_cast<uint8_t*>(p.part);
    uint8_t* o8s = o8q + (size_t)M * kQ;
    dsk::act_quant(p.o, M, kQ, o8q, o8s, st);
    dsk::gemm_woa_fp8_p(o8q, o8s, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st, true);
    if (pr) prof_rec(p, Prefill::kPrWob, st);
    dsk::gemm_mxf4_k64_p(p.oq, p.os, M, w.wob_4, w.sob_4, kDim, kOPart, p.part, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
    if (n > 0) {
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  } else if (!g.wob || (pf_wob_rs_on() && M <= 256)) {
    // Wave 3A: for small M <= 256 (CED replay & short turns), or whenever the DP path did not allocate
    // g.wob (p.dp_attn && L < 20), run 1x local w.wob(M) (10.5 MB) + rank-order BF16 reduce-scatter
    // instead of 4x gathered wo_b(n) (41.9 MB) + sum4_bf16_p. Bit-identical!
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    if (pr) prof_rec(p, Prefill::kPrWob, st);
    const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &wob_seg, 1, kOPart, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
    if (n > 0) {
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  } else {
    // output projections: wo_a on every row (this rank's heads); then wo_b on this rank's rows with every
    // rank's slice of it, whose inputs (every rank's wo_a outputs for these rows) an all-to-all brings on
    // the comm stream while this rank's own slice computes.
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    if (pr) prof_rec(p, Prefill::kPrWob, st);
    cs_after(p, st, 0);
    const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                                {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
    comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
    auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
      const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                            p.part + (size_t)k * Q * kDim, kDim};
      dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
    };
    if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
    rs_join(p, st);
    if (n > 0) {
      for (int k = 0; k < kRanks; ++k)
        if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
      dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      if (pr) prof_rec(p, Prefill::kPrAttnBnd, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    } else if (pr) {
      prof_rec(p, Prefill::kPrAttnBnd, st);
    }
  }
  if (pr) {
    prof_rec(p, Prefill::kPrRouter, st);
    prof_acc(p, Prefill::kPrWqa, Prefill::kPrRouter, st);
  }
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
// DSGB10_PF_RSB=CB[,RB[,AB]] (unset: kCombRsBlocks, kRsBlocks, kRsBlocks)
static const int* pf_rsb() {
  static int b[4] = {0, kCombRsBlocks, kRsBlocks, kRsBlocks};
  if (!b[0]) {
    if (const char* e = std::getenv("DSGB10_PF_RSB")) {
      std::sscanf(e, "%d,%d,%d", &b[1], &b[2], &b[3]);
      for (int i = 1; i < 4; ++i) b[i] = b[i] < 1 ? 1 : b[i] > 48 ? 48 : b[i];
      std::fprintf(stderr, "pf: combine-rs blocks %d, reduce-scatter blocks %d, all-to-all blocks %d\n", b[1], b[2], b[3]);
    }
    b[0] = 1;
  }
  return b;
}

// DSGB10_PF_L2_PIN=1|2|3|5: per-layer scoped persisting-L2 pinning of MoE strip buffers ONLY around
// the FFN down+RS strip loop (resetting cudaLimitPersistingL2CacheSize back to 0 right after rs_join
// so persisting lines never starve attention/boundary/GEMMs on GB10's 24 MiB L2).
// Mode 1: pin ping-pong pair when pair_bytes <= persist_cap (for M > 4096).
// Mode 2: mode 1 + single-strip fallback when only one strip fits.
// Mode 3: force single-strip pinning (smaller L2 footprint for wide strips like AT=10).
// Mode 5: chunk-scoped persisting L2 limit for encoder L0..19 + per-layer async accessPolicyWindow
//         + discard.global.L2 at strip ng - 1, zero cudaStreamSynchronize inside L0..19.
static int pf_l2_pin_mode() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_L2_PIN");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return v;
}
static size_t pf_l2_persist_max() {
  static const size_t v = [] {
    int dev = 0, max_p = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev));
    return max_p > 0 ? (size_t)max_p : 0;
  }();
  return v;
}
static void set_l2_persist_window(cudaStream_t s, void* ptr, size_t bytes) {
  cudaStreamAttrValue attr{};
  if (bytes > 0) {
    attr.accessPolicyWindow.base_ptr = ptr;
    attr.accessPolicyWindow.num_bytes = bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
  }
  CUDA_CHECK(cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr));
}

// Wave 2: chunk-scoped persisting-L2 limit (mode 5) for encoder layers. The constructor sets the
// device limit once per chunk; ffn_p installs/clears per-layer accessPolicyWindow asynchronously
// (no cudaStreamSynchronize inside L0..19). reset() returns the limit to 0 before decoder layers.
struct ScopedChunkL2Pin {
  Prefill& p;
  cudaStream_t st;
  ScopedChunkL2Pin(Prefill& p_, const comm::DevChannel& ch, cudaStream_t st_, int M) : p(p_), st(st_) {
    if (pf_l2_pin_mode() == 5 && M > 4096 && p.moe_at > 0 && !dsk::moe_prefill_fuses(M)) {
      static const bool at_auto =
          !std::getenv("DSGB10_PF_MOE_AT_AUTO") || std::atoi(std::getenv("DSGB10_PF_MOE_AT_AUTO")) != 0;
      const int Q = q_rows(M);
      const uint32_t piece = (ch.cap / 4) & ~127u;
      const int scols_dec = kDim / p.moe_at;
      const size_t qbytes_dec = (size_t)Q * scols_dec * 2;
      const uint32_t npieces_dec = piece > 0 ? (uint32_t)((qbytes_dec + piece - 1) / piece) : 99u;
      const bool dec = pf_decoupled_rs_on() && p.moe_at_bf16 && p.moe_bf16rs && p.dp_sh &&
                       (((uintptr_t)p.ymoe_strip[0]) & 127u) == 0 && (scols_dec % 128 == 0) &&
                       piece > 0 && (qbytes_dec + piece - 1 <= UINT32_MAX) &&
                       npieces_dec >= 1 && npieces_dec <= 2;
      const int ng = dec ? p.moe_at : (at_auto && p.moe_at == 10 && p.moe_at_bf16 && M > 4096) ? 20 : p.moe_at;
      const int scols = kDim / ng;
      const size_t strip_bytes = (size_t)4 * Q * scols * (p.moe_at_bf16 ? 2 : 4);
      const size_t persist_cap = std::min<size_t>(pf_l2_persist_max(), 18u << 20);
      const size_t pair_bytes = (size_t)(p.ymoe_strip[1] - p.ymoe_strip[0]) + strip_bytes;
      const size_t lim = dec ? strip_bytes : (pair_bytes <= persist_cap ? pair_bytes : strip_bytes);
      if (lim >= (4u << 20) && lim <= persist_cap) {
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, lim));
        p.l2_pin_limit_active = lim;
      }
    }
  }
  void reset(bool no_throw = false) noexcept {
    if (p.l2_pin_limit_active > 0) {
      if (no_throw) {
        (void)cudaStreamSynchronize(st);
        cudaStreamAttrValue attr{};
        (void)cudaStreamSetAttribute(st, cudaStreamAttributeAccessPolicyWindow, &attr);
        (void)cudaStreamSetAttribute(p.cs, cudaStreamAttributeAccessPolicyWindow, &attr);
        (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0);
      } else {
        CUDA_CHECK(cudaStreamSynchronize(st));
        set_l2_persist_window(st, nullptr, 0);
        set_l2_persist_window(p.cs, nullptr, 0);
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
      }
      p.l2_pin_limit_active = 0;
    }
  }
  ~ScopedChunkL2Pin() { reset(true); }
};

void Model::Impl::ffn_p(int L, int M) {
  NVTX_RANGE("ffn L%02d", L);
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const bool sh4b = p.skip_h4b_active;
  p.skip_h4b_active = false;
  const bool pr = p.prof_lvl > 0 && L < 20;
  const bool fuses = dsk::moe_prefill_fuses(M);
  const bool dp_sh = p.dp_sh && L < 20 && !fuses;
  const bool moe_fp4 = p.moe_fp4 && L < 20 && !fuses && p.moe_at > 0;
  const PLayer& g = p.pl[L];
  const bool dp_act = pf_dp_active(p, L, M);
  const bool had_fp4 = moe_fp4 && dp_act;
  static const bool ag_split = [] {
    const char* e = std::getenv("DSGB10_PF_AG_SPLIT");
    return !e || std::atoi(e) != 0;
  }();
  // Wave 2A: When had_fp4 && dp_sh, p.yq4 + p.ys4 (97.6% of agF = 5.57 MiB) are ALREADY computed by bndA!
  // Start their all-gather on p.cs immediately BEFORE router GEMM + router_topk so agF overlaps with BOTH
  // router (~0.50 ms) AND dp_sh (~1.10 ms), then append the 96 KiB {ridx, rwts} all-gather after router.
  static const bool rep_moe_env = !std::getenv("DSGB10_PF_REP_MOE_OPT") || std::atoi(std::getenv("DSGB10_PF_REP_MOE_OPT")) != 0;
  const bool rep_moe_opt = rep_moe_env && fuses && !moe_fp4 && M <= 256;
  const int ag_s = p.ag_slices;
  p.ag_slices = 1;
  const bool early_ag = (ag_s == 1) && (((dp_sh && dp_act) || (!dp_sh && rep_moe_opt)) && ag_split);
  const comm::AgSeg ag[4] = {
      moe_fp4 ? comm::AgSeg{p.yq4 + (size_t)r0 * (kDim / 2), p.yq4, (size_t)Q * (kDim / 2)}
              : comm::AgSeg{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
      moe_fp4 ? comm::AgSeg{p.ys4 + (size_t)r0 * (kDim / 32), p.ys4, (size_t)Q * (kDim / 32)}
              : comm::AgSeg{p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)},
      {p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
      {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
  if (pr) prof_rec(p, Prefill::kPrRouter, st);
  if (early_ag) {
    cs_after(p, st, 0);
    comm::allgather_multi(pf_ag_ch(ch), ag, 2, p.cs, pf_rsb()[3]);
  }
  if (n > 0) {
    dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
    dsk::router_topk(p.gl, w.gate_bias, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (!img_span.empty() && w.gate_bias_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.gl + (size_t)i0 * kExperts, w.gate_bias_vl, i1 - i0, kExperts,
                         p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  }
  if (pr) prof_rec(p, Prefill::kPrAgFfn, st);
  if (moe_fp4 && !had_fp4 && n > 0)
    dsk::quant_mxf4_perm_p(p.y, n, kDim, p.yq4 + (size_t)r0 * (kDim / 2), p.ys4 + (size_t)r0 * (kDim / 32), st);
  if (dp_sh) {
    // Overlap replicated shared expert on own n rows with the FFN input all-gather on comm stream
    if (ag_s > 1) {
      cs_after(p, st, ag_s);
      comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
    } else if (early_ag) {
      cs_after(p, st, 1);
      comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
    } else {
      cs_after(p, st, 0);
      comm::allgather_multi(pf_ag_ch(ch), ag, 4, p.cs, pf_rsb()[3]);
    }
    if (n > 0) {
      if (g.sh_w1_4 && g.sh_w3_4 && g.sh_w2_4 && moe_fp4) {
        if (ag_s > 1) {
          const int qs = Q / ag_s;
          for (int s = 0; s < ag_s; ++s) {
            const int off = s * qs;
            const int ns = std::max(0, std::min(qs, n - off));
            if (ns <= 0) continue;
            const size_t qoff = ((size_t)s * kRanks + rank) * qs;
            dsk::gemm_mxf4_swiglu_p(p.yq4 + qoff * (kDim / 2), p.ys4 + qoff * (kDim / 32), ns,
                                    g.sh_w1_4, g.sh_s1_4, g.sh_w3_4, g.sh_s3_4, kRanks * kInterPart, kDim,
                                    p.shq_dp + (size_t)off * (kRanks * kInterPart / 2),
                                    p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), st);
            dsk::gemm_mxf4_k64_p(p.shq_dp + (size_t)off * (kRanks * kInterPart / 2),
                                 p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), ns,
                                 g.sh_w2_4, g.sh_s2_4, kDim, kRanks * kInterPart,
                                 p.sh_sub + (size_t)off * kDim, st);
          }
        } else {
          dsk::gemm_mxf4_swiglu_p(p.yq4 + (size_t)r0 * (kDim / 2), p.ys4 + (size_t)r0 * (kDim / 32), n,
                                  g.sh_w1_4, g.sh_s1_4, g.sh_w3_4, g.sh_s3_4, kRanks * kInterPart, kDim,
                                  p.shq_dp, p.shs_dp, st);
          dsk::gemm_mxf4_k64_p(p.shq_dp, p.shs_dp, n, g.sh_w2_4, g.sh_s2_4, kDim, kRanks * kInterPart, p.sh_sub, st);
        }
      } else if (ag_s > 1) {
        const int qs = Q / ag_s;
        for (int s = 0; s < ag_s; ++s) {
          const int off = s * qs;
          const int ns = std::max(0, std::min(qs, n - off));
          if (ns <= 0) continue;
          const size_t qoff = ((size_t)s * kRanks + rank) * qs;
          dsk::gemm_fp8_swiglu_p(p.yq + qoff * kDim, p.ys + qoff * (kDim / 32), ns, g.sh_w1, g.sh_s1, g.sh_w3, g.sh_s3,
                                 kRanks * kInterPart, kDim, p.shq_dp + (size_t)off * (kRanks * kInterPart),
                                 p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), st);
          if (p.use_cublaslt && g.sh_s2_swz) {
            dsk::gemm_fp8_rm_cublaslt(p.shq_dp + (size_t)off * (kRanks * kInterPart),
                                      p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), ns, g.sh_w2, g.sh_s2_swz,
                                      g.sh_s2, kDim, kRanks * kInterPart, p.sh_sub + (size_t)off * kDim, st);
          } else {
            const dsk::Fp8Seg sh2{g.sh_w2, g.sh_s2, p.sh_sub + (size_t)off * kDim, kDim};
            dsk::gemm_fp8_p(p.shq_dp + (size_t)off * (kRanks * kInterPart),
                            p.shs_dp + (size_t)off * (kRanks * kInterPart / 32), ns, &sh2, 1, kRanks * kInterPart, st);
          }
        }
      } else {
        dsk::gemm_fp8_swiglu_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.sh_w1, g.sh_s1, g.sh_w3,
                               g.sh_s3, kRanks * kInterPart, kDim, p.shq_dp, p.shs_dp, st);
        if (p.use_cublaslt && g.sh_s2_swz) {
          dsk::gemm_fp8_rm_cublaslt(p.shq_dp, p.shs_dp, n, g.sh_w2, g.sh_s2_swz, g.sh_s2, kDim, kRanks * kInterPart,
                                    p.sh_sub, st);
        } else {
          const dsk::Fp8Seg sh2{g.sh_w2, g.sh_s2, p.sh_sub, kDim};
          dsk::gemm_fp8_p(p.shq_dp, p.shs_dp, n, &sh2, 1, kRanks * kInterPart, st);
        }
      }
    }
    rs_join(p, st);
  } else if (early_ag) {
    cs_after(p, st, 1);
    comm::allgather_multi(pf_ag_ch(ch), ag + 2, 2, p.cs, pf_rsb()[3]);
    rs_join(p, st);
  } else {
    comm::allgather_multi(pf_ag_ch(ch), ag, 4, st);
  }
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  if (pr) prof_rec(p, Prefill::kPrMoeUp, st);
  const loop::LayerLoRA* ll = active_loop_lora(L);
  if (ll) {
    bf16* shout = dsk::moe_prefill_shout(p.moe_ws, M, kExperts);
    loop_shared_expert(L, M, p.y, p.yq, p.ys, shout, *ll, true, Q, r0, n);
  }
  dsk::MoePCfg mc;
  mc.phases = (dp_sh || ll) ? (1 | 4) : (1 | 2 | 4);
  mc.fp4_act = moe_fp4;
  if (rep_moe_opt) {
    mc.tile_rows = 32;
    if (!dp_sh && !ll) mc.side = p.cs;  // overlap shared expert with k_moe_bucket + up wave-tail on idle p.cs
  }
  dsk::moe_prefill_sliced(moe_fp4 ? p.yq4 : p.yq, moe_fp4 ? p.ys4 : p.ys, M, p.ridx, p.rwts, kExperts, w.moe,
                          p.moe_ws, p.ymoe, st, mc, ag_s, Q);
  mc.side = nullptr;
  if (pr) prof_rec(p, Prefill::kPrMoeDownRs, st);
  static const int fstrips = [] {
    const char* e = getenv("DSGB10_PF_FUSE_STRIPS");
    int v = e ? atoi(e) : 0;
    return (v == 1 || v == 2 || v == 4) ? v : 0;
  }();
  const bool use_fuse_bf16rs = fuses && p.moe_bf16rs && fstrips > 0;
  bool pin_clear = false;
  bool pin_single = false;
  bool pin_async_clear = false;
  static const bool zero_on_consume = [] {
    const char* e = std::getenv("DSGB10_PF_ZERO_ON_CONSUME");
    return e && std::atoi(e) != 0;
  }();
  if (!fuses && p.moe_at > 0) {
    static const bool at_auto = !std::getenv("DSGB10_PF_MOE_AT_AUTO") || std::atoi(std::getenv("DSGB10_PF_MOE_AT_AUTO")) != 0;
    const uint32_t piece = (ch.cap / 4) & ~127u;
    const int ng_dec = p.moe_at;
    const int scols_dec = kDim / ng_dec;
    const size_t qbytes_dec = (size_t)Q * scols_dec * 2;
    const uint32_t npieces_dec = piece > 0 ? (uint32_t)((qbytes_dec + piece - 1) / piece) : 99u;
    const bool use_decoupled = pf_decoupled_rs_on() && L < 20 && p.moe_at_bf16 && p.moe_bf16rs && dp_sh &&
                               (((uintptr_t)p.ymoe_strip[0]) & 127u) == 0 && (scols_dec % 128 == 0) &&
                               piece > 0 && (qbytes_dec + piece - 1 <= UINT32_MAX) &&
                               npieces_dec >= 1 && npieces_dec <= 2;
    if (use_decoupled) {
      const int ng = ng_dec, scols = scols_dec;
      const size_t strip_bytes = (size_t)4 * Q * scols * 2;
      void* sbuf = p.ymoe_strip[0];
      const size_t persist_cap = std::min<size_t>(pf_l2_persist_max(), 18u << 20);
      const int pin_mode = pf_l2_pin_mode();
      if (pin_mode == 5 && p.l2_pin_limit_active >= strip_bytes) {
        set_l2_persist_window(st, sbuf, strip_bytes);
        pin_async_clear = true;
      } else if (pin_mode >= 1 && pin_mode <= 3 && M > 4096 && strip_bytes <= persist_cap) {
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, strip_bytes));
        set_l2_persist_window(st, sbuf, strip_bytes);
        pin_clear = true;
      }
      const size_t strip_cap = (size_t)(p.ymoe_strip[1] - p.ymoe_strip[0]);
      if (p.ymoe_strip_dirty_bytes > 0) {
        const size_t dirty = std::min(p.ymoe_strip_dirty_bytes, strip_cap);
        CUDA_CHECK(cudaMemsetAsync(sbuf, 0, std::min(strip_cap, std::max(strip_bytes, dirty)), st));
        p.ymoe_strip_dirty_bytes = 0;
      } else if (!zero_on_consume) {
        // Boot zeroes the slabs; a prior non-decoupled layer may have left strip 0 dirty without
        // recording it, so clear once here. k_moe_strip_copy_post<false> zeroes c > 0 by itself.
        CUDA_CHECK(cudaMemsetAsync(sbuf, 0, std::min(strip_cap, strip_bytes), st));
      }
      for (int c = 0; c < ng; ++c) {
        dsk::moe_prefill_down_at(p.moe_ws, M, kExperts, w.moe, sbuf, true, c * scols, scols, st, moe_fp4);
        if (c > 0) CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_rs_done[(c - 1) & 1], 0));
        const bool discard_last = (c == ng - 1) && (pin_async_clear || !zero_on_consume);
        dsk::moe_strip_copy_post(ch, sbuf, M, Q, scols, c, p.rs_sbase, discard_last, st, 48);
        if (discard_last) p.ymoe_strip_dirty_bytes = std::max(p.ymoe_strip_dirty_bytes, strip_bytes);
        cs_after(p, st, c);
        dsk::moe_strip_rs_reduce(ch, p.sh_sub, M, Q, c * scols, scols, p.sub, kDim, c, p.rs_sbase, c == ng - 1,
                                 p.cs, pf_rsb()[1]);
        CUDA_CHECK(cudaEventRecord(p.ev_rs_done[c & 1], p.cs));
      }
      if (pin_async_clear) {
        set_l2_persist_window(st, nullptr, 0);
        pin_async_clear = false;
      }
    } else {
      const int ng = (at_auto && p.moe_at == 10 && p.moe_at_bf16 && M > 4096) ? 20 : p.moe_at;
      const int scols = kDim / ng;
      const size_t strip_bytes = (size_t)4 * Q * scols * (p.moe_at_bf16 ? 2 : 4);
      const size_t persist_cap = std::min<size_t>(pf_l2_persist_max(), 18u << 20);
      const int pin_mode = pf_l2_pin_mode();
      const bool pin_on = pin_mode > 0 && pin_mode <= 3 && M > 4096 && persist_cap >= (4u << 20);
      const size_t pair_bytes = (size_t)(p.ymoe_strip[1] - p.ymoe_strip[0]) + strip_bytes;
      if (p.ymoe_strip_dirty_bytes > 0) {
        if (zero_on_consume) {
          const size_t strip_cap = (size_t)(p.ymoe_strip[1] - p.ymoe_strip[0]);
          const size_t dirty = std::min(p.ymoe_strip_dirty_bytes, strip_cap);
          CUDA_CHECK(cudaMemsetAsync(p.ymoe_strip[0], 0, std::min(strip_cap, std::max(strip_bytes, dirty)), st));
        }
        p.ymoe_strip_dirty_bytes = 0;
      }
      if (pin_mode == 5 && p.l2_pin_limit_active >= pair_bytes) {
        set_l2_persist_window(st, p.ymoe_strip[0], pair_bytes);
        set_l2_persist_window(p.cs, p.ymoe_strip[0], pair_bytes);
        pin_async_clear = true;
      } else if (pin_mode == 5 && p.l2_pin_limit_active >= strip_bytes) {
        pin_single = true;
        pin_async_clear = true;
      } else if (pin_on && pin_mode != 3 && 2 * strip_bytes <= persist_cap && pair_bytes <= persist_cap) {
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pair_bytes));
        set_l2_persist_window(st, p.ymoe_strip[0], pair_bytes);
        set_l2_persist_window(p.cs, p.ymoe_strip[0], pair_bytes);
        pin_clear = true;
      } else if (pin_on && pin_mode >= 2 && strip_bytes <= persist_cap) {
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, strip_bytes));
        pin_single = true;
        pin_clear = true;
      }
      for (int c = 0; c < ng; ++c) {
        if (c >= 2) CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_rs_done[c & 1], 0));
        void* sbuf = p.ymoe_strip[c & 1];
        if (pin_single) {
          set_l2_persist_window(st, sbuf, strip_bytes);
          set_l2_persist_window(p.cs, sbuf, strip_bytes);
        }
        if (!zero_on_consume) CUDA_CHECK(cudaMemsetAsync(sbuf, 0, strip_bytes, st));
        dsk::moe_prefill_down_at(p.moe_ws, M, kExperts, w.moe, sbuf, p.moe_at_bf16, c * scols, scols, st, moe_fp4);
        cs_after(p, st, c);
        dsk::moe_strip_rs(ch, p.moe_ws, sbuf, p.moe_at_bf16, !dp_sh, dp_sh ? p.sh_sub : nullptr, M, kExperts, Q,
                          c * scols, scols, p.sub, kDim, p.moe_bf16rs, p.cs, pf_rsb()[1]);
        CUDA_CHECK(cudaEventRecord(p.ev_rs_done[c & 1], p.cs));
      }
    }
  } else if (use_fuse_bf16rs) {
    // Wave 8B: small-M fused MoE (incremental turns + CED replay) in fstrips + BF16-wire RS straight to p.sub
    const int scols = kDim / fstrips;
    for (int c = 0; c < fstrips; ++c) {
      mc.phases = 8 | 16, mc.col0 = c * scols, mc.cols = scols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
      cs_after(p, st, c);
      comm::reduce_scatter_rows_f32_bf16(ch, p.ymoe + mc.col0, kDim, p.sub + mc.col0, kDim, Q, scols, p.cs, pf_rsb()[2]);
    }
  } else {
    const int ng = (rep_moe_opt && fuses) ? 2 : kColGroups;
    const int scols = kDim / ng;
    for (int c = 0; c < ng; ++c) {
      mc.phases = fuses ? 8 | 16 : 8, mc.col0 = c * scols, mc.cols = scols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
      cs_after(p, st, c);
      if (fuses)
        comm::reduce_scatter_rows_f32(ch, p.ymoe + mc.col0, kDim, p.ysum + mc.col0, kDim, Q, scols, p.cs,
                                      pf_rsb()[2]);
      else
        dsk::moe_combine_rs(ch, p.moe_ws, M, kExperts, Q, mc.col0, scols, p.sub, kDim, p.cs, pf_rsb()[1],
                            dp_sh ? p.sh_sub : nullptr, p.moe_bf16rs);
    }
  }
  rs_join(p, st);
  if (pin_async_clear) {
    set_l2_persist_window(st, nullptr, 0);
    set_l2_persist_window(p.cs, nullptr, 0);
  }
  if (pin_clear) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    set_l2_persist_window(st, nullptr, 0);
    set_l2_persist_window(p.cs, nullptr, 0);
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
  }
  if (pr) prof_rec(p, Prefill::kPrFfnBnd, st);
  if (n > 0) {
    if (fuses && !use_fuse_bf16rs) ops::f32_to_bf16(p.ysum, p.sub, n * kDim, st);
    // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
    // layer only the head's collapse. GLP spec v3 Site B (hc_fold_pre_engram): fold the four copies of x on
    // their mean right after the FFN, before Engram / the next layer's input; the next layer's fresh
    // boundary (prefill loop) norm-collapses the folded x.
    const bool glp_fold = p.glp_on && gs.has_layer(L);
    if (glp_fold && L + 1 >= kLayers) {
      boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, -1, 0, p.a_pre, p.a_post, p.a_comb);
      glp_project_4copy(p.x, p.yraw, p.pm, n, gs.dir(L), gs.alpha, nullptr, st);
    } else {
      const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) && !glp_fold ? L + 1 : -1;
      if (sh4b)
        boundary_p(n, p.sub, p.x, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb, false, p.mid,
                   p.a_post, p.a_comb, true, true, false);
      else
        boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre,
                   p.a_post, p.a_comb);
      if (glp_fold) glp_project_4copy(p.x, nullptr, nullptr, n, gs.dir(L), gs.alpha, nullptr, st);
    }
  }
  if (pr) {
    prof_rec(p, Prefill::kPrCount, st);
    prof_acc(p, Prefill::kPrRouter, Prefill::kPrCount, st);
    prof_layer_print(p, L, M, st);
  }
}

// Wave 3A: Layer 39 (final layer) M=1 last-row fast path (0-bit exact!).
// All M rows update Layer 39 KV ring & snapshots via wkv + kv_write (exact future decode KV state),
// while attention, wo_a/wo_b, bndA, router, MoE (6 experts via dsk::moe instead of 150-330!), and bndF
// execute ONLY on row M - 1, writing the exact final collapsed row into p.yraw[local_i] on owner.
void Model::Impl::last_layer_m1_p(int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  constexpr int L = kLayers - 1;
  static_assert(!kv_src(L) && !idx_src(L), "last layer has no compressor or indexer");
  NVTX_RANGE("last_layer_m1 L%02d", L);
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int last_r = M - 1, owner = last_r / Q, local_i = last_r - owner * Q;

  // 1) All M rows of wkv + 1 row (last_r) of wqa -> 1 fused all-gather
  if (n > 0) {
    const dsk::Fp8Seg kv_seg{g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, &kv_seg, 1, kDim, st);
  }
  if (rank == owner) {
    const dsk::Fp8Seg qa_seg{g.wqa, g.sqa, p.qa + (size_t)rank * kQLora, kQLora};
    dsk::gemm_fp8_p(p.yq + (size_t)last_r * kDim, p.ys + (size_t)last_r * (kDim / 32), 1, &qa_seg, 1, kDim, st);
  }
  const comm::AgSeg ag_kv[2] = {
      {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
      {p.qa + (size_t)rank * kQLora, p.qa, (size_t)kQLora * 2}};
  comm::allgather_multi(pf_ag_ch(ch), ag_kv, 2, st);

  // 2) Full-M Layer 39 KV ring & snapshot update (bit-identical to attention_p)
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  ring_copy(L, base, a, base, true);
  attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, st);
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, st));
  }

  // 3) 1-row attention + wo_a + wo_b (TP=4) + rank-order BF16 all-reduce
  const bf16* qa_last = p.qa + (size_t)owner * kQLora;
  if (pf_qnorm_fuse_on() && !g.wqb_4) {
    attn::q_norm_act_quant(U(qa_last), U(w.q_norm), p.qq, p.qs, 1, st);
  } else {
    attn::q_norm(U(qa_last), U(w.q_norm), U(p.qr), 1, st);
    dsk::act_quant(p.qr, 1, kQLora, p.qq, p.qs, st);
  }
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
  dsk::gemm_fp8_p(p.qq, p.qs, 1, &qseg, 1, kQLora, st);
  const int* tk_last = p.topk[idx_slot(index_source(L))] + (size_t)last_r * kIdxTopk;
  const attn::Compressed ckv = kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos + last_r, 1, tab, win, ckv, tk_last, kIdxTopk, w.sink, U(p.o), st,
                     std::max(win_lo, 0));
  dsk::gemm_woa_p(p.o, 1, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
  const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
  dsk::gemm_fp8_p(p.oq, p.os, 1, &wob_seg, 1, kOPart, st);
  if (p.glp_on && gs.has_layer(L))
    glp_project_1copy(p.part, 1, gs.dir(L), gs.alpha, nullptr, st);
  comm::allreduce_bf16(ch, p.part, p.sub, kDim, st);

  // 4) 1-row bndA + router on owner -> all-gather (5.4 KB) to all 4 ranks
  if (rank == owner) {
    dsk::HcBoundary b;
    b.sub = U(p.sub);
    b.res = U(p.x + (size_t)local_i * kHcDim);
    b.post = p.a_post + (size_t)local_i * kHc;
    b.comb = p.a_comb + (size_t)local_i * kHc * kHc;
    b.pre = p.a_pre + (size_t)local_i * kHc;
    b.y = U(p.mid);
    b.fn_parts = w.p_hcfn[1], b.scale = w.hc_scale[1], b.base = w.hc_base[1];
    b.norm_w = U(w.ffn_norm);
    b.x_out = U(p.y);
    b.xq = p.yq + (size_t)rank * kDim;
    b.xs = p.ys + (size_t)rank * (kDim / 32);
    b.pre_out = p.pm, b.post_out = p.f_post, b.comb_out = p.f_comb;
    dsk::hc_boundary_p(b, 1, st);

    dsk::gemm_bf16_p(p.y, 1, w.gate, kExperts, kDim, p.gl, st);
    const float* gbias = w.gate_bias;
    if (!img_span.empty() && w.gate_bias_vl) {
      const int pos_last = a + last_r;
      for (const auto& spn : img_span)
        if (pos_last >= spn.first && pos_last < spn.second) { gbias = w.gate_bias_vl; break; }
    }
    dsk::router_topk(p.gl, gbias, 1, kExperts, p.ridx + (size_t)rank * (2 * kTopK),
                     p.rwts + (size_t)rank * (2 * kTopK), kRouteScale, st);
  }
  const comm::AgSeg ag_ffn[4] = {
      {p.yq + (size_t)rank * kDim, p.yq, (size_t)kDim},
      {p.ys + (size_t)rank * (kDim / 32), p.ys, (size_t)(kDim / 32)},
      {p.ridx + (size_t)rank * (2 * kTopK), p.ridx, (size_t)(2 * kTopK) * 4},
      {p.rwts + (size_t)rank * (2 * kTopK), p.rwts, (size_t)(2 * kTopK) * 4}};
  comm::allgather_multi(pf_ag_ch(ch), ag_ffn, 4, st);

  // 5) 1-row exact MoE (6 experts + FP8 shared expert via dsk::moe: 0.15 ms, 0-bit diff!) + FP32 all-reduce + final bndF
  dsk::MoeWeights mw = w.moe;
  mw.sh_w1_4 = mw.sh_w3_4 = mw.sh_w2_4 = nullptr;
  dsk::MoeCfg dcfg{};
  dcfg.down = 2;
  dsk::moe(p.yq + (size_t)owner * kDim, p.ys + (size_t)owner * (kDim / 32), 1,
           p.ridx + (size_t)owner * (2 * kTopK), p.rwts + (size_t)owner * (2 * kTopK),
           mw, moe_ws, p.ymoe, dcfg, st);
  comm::allreduce_f32(ch, p.ymoe, p.ysum, kDim, st);
  if (rank == owner) {
    ops::f32_to_bf16(p.ysum, p.sub, kDim, st);
    dsk::HcBoundary bf;
    bf.sub = U(p.sub);
    bf.res = U(p.mid);
    bf.post = p.f_post;
    bf.comb = p.f_comb;
    bf.pre = p.pm;
    const bool glp_fold = p.glp_on && gs.has_layer(L);
    if (glp_fold) {
      bf.y = U(p.x + (size_t)local_i * kHcDim);  // FFN stream: projected before the final fold
      bf.x_out = nullptr;
      dsk::hc_boundary_p(bf, 1, st);
      glp_project_4copy(p.x + (size_t)local_i * kHcDim, p.yraw + (size_t)local_i * kDim, p.pm, 1, gs.dir(L),
                        gs.alpha, nullptr, st);
    } else {
      bf.y = nullptr;
      bf.x_out = U(p.yraw + (size_t)local_i * kDim);
      dsk::hc_boundary_p(bf, 1, st);
    }
  }
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
static void ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  if (p.n > 0) {
    dsk::gemm_bf16_p(p.y, p.n, p.pl[L].ckv, kHead, kDim, p.ckvf + (size_t)p.r0 * kHead, st);
    ops::round_bf16(p.ckvf + (size_t)p.r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
  }
  const KvSrc& k = kvs[kv_slot(L)];
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  const size_t j0 = (size_t)p.a_cur, qe = (size_t)p.rq;
  const bool do_ag_comp = pf_ag_comp_mode() >= 1 && M == 4 * p.rq && (p.a_cur % 4 == 0) && (p.rq % 4 == 0) &&
                          (k.cap % 4 == 0) && (j0 + 4 * qe <= (size_t)k.cap) &&
                          ((((uintptr_t)(k.iksc + j0 * 4)) & 15) == 0);
  if (do_ag_comp) {
    attn::compressor_emit(p.ckvf + (size_t)p.r0 * kHead, nullptr, p.pos + p.r0, p.n, cw,
                          attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(),
                          nullptr, 0, st);
    const size_t my_j = j0 + (size_t)rank * qe;
    const comm::AgSeg ag[4] = {{k.ckv + my_j * 256, k.ckv + j0 * 256, qe * 256},
                               {k.csc + my_j * 32, k.csc + j0 * 32, qe * 32},
                               {k.ik + my_j * 64, k.ik + j0 * 64, qe * 64},
                               {k.iksc + my_j * 4, k.iksc + j0 * 4, qe * 4}};
    comm::allgather_multi(pf_ag_ch(ch), ag, 4, st);
  } else {
    const comm::AgSeg ag{p.ckvf + (size_t)p.r0 * kHead, p.ckvf, (size_t)p.rq * kHead * 4};
    comm::allgather_multi(pf_ag_ch(ch), &ag, 1, st);
    attn::compressor_emit(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                          k.compressed(), k.keys(), nullptr, 0, st);
  }
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  for (int q = lo; q < a + M; ++q) p.ced_pos[q % kReplay] = q, p.ced_src[q % kReplay] = (q - a) / p.rq;
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's 32 from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
void Model::Impl::ced_replay(int P, const std::vector<std::pair<int, uint8_t*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  for (int q = s; q < P; ++q)
    if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  static const bool ced_a2a = !std::getenv("DSGB10_PF_CED_A2A") || std::atoi(std::getenv("DSGB10_PF_CED_A2A")) != 0;
  if (ced_a2a) {
    // Wave 3A: compact 32-row/rank all-to-all (3x less RoCE ring traffic than 128-row all-gather; bit-identical!)
    constexpr int kQRep = kReplay / kRanks;
    uint8_t* send_buf = p.ced_gath;
    uint8_t* recv_buf = p.ced_gath + (size_t)kReplay * kCedRow;
    for (int d = 0; d < kRanks; ++d) {
      for (int j = 0; j < kQRep;) {
        const int slot = (s + d * kQRep + j) % kReplay;
        if (p.ced_src[slot] != rank) { ++j; continue; }
        int cnt = 1;
        while (j + cnt < kQRep && slot + cnt < kReplay && p.ced_src[slot + cnt] == rank) ++cnt;
        CUDA_CHECK(cudaMemcpyAsync(send_buf + ((size_t)d * kQRep + j) * kCedRow,
                                   p.ced_rows + (size_t)slot * kCedRow,
                                   (size_t)cnt * kCedRow, cudaMemcpyDeviceToDevice, st));
        j += cnt;
      }
    }
    const comm::A2aSeg seg{send_buf, kCedRow, recv_buf, kCedRow, kCedRow};
    comm::alltoall_rows(ch, &seg, 1, kQRep, st, kRsBlocks);
    for (int j = 0; j < p.n;) {
      const int slot = (s + p.r0 + j) % kReplay, src = p.ced_src[slot];
      int cnt = 1;
      while (j + cnt < p.n && p.ced_src[(s + p.r0 + j + cnt) % kReplay] == src) ++cnt;
      ced_copy(p, recv_buf + ((size_t)src * kQRep + j) * kCedRow, j, cnt, false, st);
      j += cnt;
    }
  } else {
    comm::allgather(pf_ag_ch(ch), p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
    for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
      const int slot = (s + p.r0 + i) % kReplay, src = p.ced_src[slot];
      int cnt = 1;
      while (i + cnt < p.n && slot + cnt < kReplay && p.ced_src[slot + cnt] == src) ++cnt;
      ced_copy(p, p.ced_gath + ((size_t)src * kReplay + slot) * kCedRow, i, cnt, false, st);
      i += cnt;
    }
  }
  ops::iota(p.pos, s, M, st);
  if (loop_depth >= 2 && loop_st.loaded) {
    const std::vector<std::pair<int, uint8_t*>> no_snaps;
    loop_pass = 0;
    for (int L = 20; L < loop_st.core_start; ++L) {
      if (L > 20 && p.glp_on && gs.has_layer(L - 1) && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      attention_p(L, s, M, snaps, s);
      ffn_p(L, M);
    }
    if (p.n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_x, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_pm, p.pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
    }
    for (int pass = 0; pass < loop_depth; ++pass) {
      loop_pass = pass;
      if (pass > 0 && p.n > 0) {
        if (pass == loop_depth - 1 && loop_st.cd_omega != 0.f)
          CUDA_CHECK(cudaMemcpyAsync(loop_st.s_prev, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
        loop::entry_apply(p.x, loop_st.anchor_x, p.x, loop_st.entry_for_pass(pass), loop_st, p.n, st);
        CUDA_CHECK(cudaMemcpyAsync(p.pm, loop_st.anchor_pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_start, 0, p.a_pre, p.a_post, p.a_comb);
      }
      for (int L = loop_st.core_start; L < loop_st.core_end; ++L) {
        if (!(pass > 0 && L == loop_st.core_start) && L > 20 && p.glp_on && gs.has_layer(L - 1) && p.n > 0)
          boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
        attention_p(L, s, M, pass == 0 ? snaps : no_snaps, s);
        ffn_p(L, M);
      }
    }
    loop_pass = 0;
    if (loop_st.cd_omega != 0.f && p.n > 0) {
      loop::loop_cd(p.x, p.x, loop_st.s_prev, loop_st.cd_omega, p.n, st);
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_end, 0, p.a_pre, p.a_post, p.a_comb);
    }
    for (int L = loop_st.core_end; L < kLayers; ++L) {
      if (!(loop_st.cd_omega != 0.f && L == loop_st.core_end) && L > 20 && p.glp_on && gs.has_layer(L - 1) && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      if (spec) spec_prefill_hidden(L, s, M, {});
      attention_p(L, s, M, snaps, s);
      ffn_p(L, M);
    }
  } else {
    static const bool l39_m1 = !std::getenv("DSGB10_PF_L39_M1") || std::atoi(std::getenv("DSGB10_PF_L39_M1")) != 0;
    loop_pass = 0;
    for (int L = 20; L < kLayers; ++L) {
      NVTX_RANGE("rep L%02d", L);
      // layer 20's input arrives in the CED record; after a GLP fold at L-1, recompute the input from x
      if (L > 20 && p.glp_on && gs.has_layer(L - 1) && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      if (spec) spec_prefill_hidden(L, s, M, {});
      if (l39_m1 && L == kLayers - 1 && !active_loop_lora(L) && !(opt.wave_probe >> L & 1)) {
        last_layer_m1_p(s, M, snaps, s);
      } else {
        attention_p(L, s, M, snaps, s);
        ffn_p(L, M);
      }
    }
  }
}

// ---- a chunk ---------------------------------------------------------------------------------------

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced) {
  NVTX_RANGE("chunk a=%d M=%d%s%s", a, M, ced ? " ced" : "", sp ? " sample" : "");
  if (!bound) die("model: prefill before bind");
  dsk::l2pf_tune_poll();  // DSGB10_L2PF=@FILE
  prefill_alloc();
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  p.e_dedup_valid = false;
  if (M < 1 || M > p.cap || a < 0 || a + M > slot_ctx_[cur_slot]) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE
  // this chunk's Engram lookups, unless prefill_lookup() started them
  int set = -1;
  for (int k = 0; k < 2; ++k)
    if (p.e_pos0[k] == a && p.e_n[k] == M && p.e_unit[k] == cur_unit && p.e_gen[k] == hist_gen) set = k;
  if (set < 0) {  // after the drain either set is free on the device
    set = 1 - p.e_last;
    prefill_engram(a, M, set);
  }
  p.e_last = set;
  p.e_gpu_set = set;
  p.e_recent = set;
  std::vector<std::pair<int, uint8_t*>> snaps;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    if (uint8_t* b = state_snap_buf(handle, s)) snaps.emplace_back(s, b);  // none: the store had no room
  }
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  const int slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  std::memcpy(p.tok_h, hist.data() + a, (size_t)M * 4);
  p.a_cur = a;
  if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
    for (int i = 0; i < M; ++i)
      if (p.tok_h[i] < 0) p.tok_h[i] = 129264;
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  ops::iota(p.pos, a, M, st);
  if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
  if (!img_span.empty() && p.n > 0)
    img_runs(a + p.r0, p.n, [&](size_t k, int i0, int i1) {
      const size_t row = img_row0[k] + (size_t)(a + p.r0 + i0 - img_span[k].first);
      ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
    });
  if (ced && a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);  // a new run of positions
  p.ced_end = ced ? a + M : -1;
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  if (p.prof_lvl > 0) {
    std::fill(p.prof_ms, p.prof_ms + Prefill::kPrCount, 0.0);
    p.eng_ms = 0.0;
    p.eng_layer_ms = 0.0;
  }
  ScopedChunkL2Pin chunk_l2_pin(p, ch, st, M);
  if (!ced && loop_depth >= 2 && loop_st.loaded) {
    const std::vector<std::pair<int, uint8_t*>> no_snaps;
    loop_pass = 0;
    for (int L = 0; L < loop_st.core_start; ++L) {
      if (L == 20) chunk_l2_pin.reset();
      bool fresh = (L == 0) || (p.glp_on && gs.has_layer(L - 1));
      if (engram_layer(L) && store) { engram_apply_p(L, M, set); fresh = true; }
      if (fresh && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      attention_p(L, a, M, snaps);
      ffn_p(L, M);
    }
    chunk_l2_pin.reset();
    if (p.n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_x, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(loop_st.anchor_pm, p.pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
    }
    for (int pass = 0; pass < loop_depth; ++pass) {
      loop_pass = pass;
      if (pass > 0 && p.n > 0) {
        if (pass == loop_depth - 1 && loop_st.cd_omega != 0.f)
          CUDA_CHECK(cudaMemcpyAsync(loop_st.s_prev, p.x, (size_t)p.n * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
        loop::entry_apply(p.x, loop_st.anchor_x, p.x, loop_st.entry_for_pass(pass), loop_st, p.n, st);
        CUDA_CHECK(cudaMemcpyAsync(p.pm, loop_st.anchor_pm, (size_t)p.n * kHc * 4, cudaMemcpyDeviceToDevice, st));
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_start, 0, p.a_pre, p.a_post, p.a_comb);
      }
      for (int L = loop_st.core_start; L < loop_st.core_end; ++L) {
        if (!(pass > 0 && L == loop_st.core_start) && p.glp_on && gs.has_layer(L - 1) && p.n > 0)
          boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
        attention_p(L, a, M, pass == 0 ? snaps : no_snaps);
        ffn_p(L, M);
      }
    }
    loop_pass = 0;
    if (loop_st.cd_omega != 0.f && p.n > 0) {
      loop::loop_cd(p.x, p.x, loop_st.s_prev, loop_st.cd_omega, p.n, st);
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, loop_st.core_end, 0, p.a_pre, p.a_post, p.a_comb);
    }
    for (int L = loop_st.core_end; L < kLayers; ++L) {
      if (!(loop_st.cd_omega != 0.f && L == loop_st.core_end) && p.glp_on && gs.has_layer(L - 1) && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      if (spec) spec_prefill_hidden(L, a, M, snap_pos);
      attention_p(L, a, M, snaps);
      ffn_p(L, M);
    }
  } else {
    loop_pass = 0;
    for (int L = 0; L < (ced ? 20 : kLayers); ++L) {
      if (L == 20) chunk_l2_pin.reset();
      NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
      bool fresh = (L == 0) || (p.glp_on && gs.has_layer(L - 1));
      if (engram_layer(L) && store) {
        engram_apply_p(L, M, set);
        fresh = true;
      }
      if (fresh && p.n > 0)
        boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      if (spec) spec_prefill_hidden(L, a, M, snap_pos);
      if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);
      static const bool l39_m1_pf = !std::getenv("DSGB10_PF_L39_M1") || std::atoi(std::getenv("DSGB10_PF_L39_M1")) != 0;
      if (l39_m1_pf && !ced && L == kLayers - 1 && sp != nullptr && M > 1 && feat_dir().empty() &&
          !active_loop_lora(L) && !(opt.wave_probe >> L & 1)) {
        last_layer_m1_p(a, M, snaps);
      } else {
        attention_p(L, a, M, snaps);
        if ((opt.wave_probe >> L & 1) && a == opt.wave_probe_at) wave_probe(L, a, M);
        ffn_p(L, M);
      }
    }
    chunk_l2_pin.reset();
    // CED: the encoder stopped at layer 19; if its FFN boundary skipped layer 20's input (GLP fold), compute
    // it fresh now for ced_project / ced_keep / the replay's layer-20 input.
    if (ced && p.glp_on && gs.has_layer(19) && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, 20, 0, p.a_pre, p.a_post, p.a_comb);
  }
  p.e_pos0[set] = -1;  // used
  if (p.prof_lvl > 0 && M >= 1024) {
    const double* m = p.prof_ms;
    std::printf("pf-prof M=%d a=%d dp=%d | wqa=%.1f agA=%.1f q/kv=%.1f kv/q=%.1f idx=%.1f attn=%.1f woa=%.1f wob=%.1f bndA=%.1f | rtr=%.1f agF=%.1f up=%.1f dnRS=%.1f bndF=%.1f eng=%.1f\n",
                M, a, (int)p.dp_attn, m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13],
                p.eng_ms);
    std::fflush(stdout);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + a, st);  // drafter2: feature dump
  if (ced) {
    ced_project(M);
    ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, uint8_t*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      ced_replay(a + M, at_end);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  const int Mh = ced ? kReplay : M;  // the rows of the pass the head reads
  uint64_t n = ~0ull;
  if (sp) {  // the last row through the head and the sampling, as a step of one row
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    comm::allgather(ch, p.yraw + (size_t)std::max(p.n - 1, 0) * kDim, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)((Mh - 1) / p.rq) * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];  // vision: -1 marks an image position
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, kDecodeRows, dsml_state);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, ced, sp);  // into the draft module's windows
  CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}


// ---- Wave 7B-1: packed multi-session prefill -------------------------------------------------------
namespace {
__global__ void k_gather_last_rows(const __nv_bfloat16* yraw, int r0, int n, const int* last_row, int N,
                                   __nv_bfloat16* dst) {
  const int k = blockIdx.x;
  if (k >= N) return;
  const int gr = last_row[k];
  if (gr < r0 || gr >= r0 + n) return;
  const uint4* src = reinterpret_cast<const uint4*>(yraw + (size_t)(gr - r0) * kDim);
  uint4* out = reinterpret_cast<uint4*>(dst + (size_t)k * kDim);
  constexpr int n4 = kDim * 2 / 16;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) out[i] = src[i];
}

__global__ void k_pick_owner_rows(const __nv_bfloat16* gath, const int* owner, int N, __nv_bfloat16* dst) {
  const int k = blockIdx.x;
  if (k >= N) return;
  const int own = owner[k];
  const uint4* src = reinterpret_cast<const uint4*>(gath + ((size_t)own * N + k) * kDim);
  uint4* out = reinterpret_cast<uint4*>(dst + (size_t)k * kDim);
  constexpr int n4 = kDim * 2 / 16;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) out[i] = src[i];
}
}  // namespace

void Model::Impl::prefill_engram_batch(int N, const int* slots, const int* off, const int* lens, const int32_t* tokens,
                                       int M, int set, const int* pos0) {
  Prefill& p = *pf;
  p.e_pos0[0] = p.e_pos0[1] = -1;
  p.e_n[set] = 0;
  p.e_a2a[set][0] = p.e_a2a[set][1] = false;
  if (!store) return;
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  for (int k = 0; k < N; ++k) {
    const int p0 = pos0 ? pos0[k] : 0;
    uint32_t* dst = p.ids[set].data() + (size_t)off[k] * 2 * kEngramCols;
    if (p0 > 0) {
      const std::vector<int32_t>& hh = hist_of(unit_of[slots[k]]);
      if ((int)hh.size() < p0 + lens[k])
        die("prefill_engram_batch: slot %d hist %zu < %d", slots[k], hh.size(), p0 + lens[k]);
      engram::hash_positions(*emap, hh.data(), nullptr, p0, lens[k], dst);
    } else {
      engram::hash_positions(*emap, tokens + off[k], nullptr, 0, lens[k], dst);
    }
  }
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// Wave 9B: Fill exact compressed-KV top-k table for packed prompts <= 1024 tokens
// (every entry [0, (pos[r]+1)/ratio) fits in kIdxTopk=512, so no indexer pruning occurs).
static __global__ void k_fill_batch_topk(int* __restrict__ tk, const int* __restrict__ pos, int rows, int ratio,
                                         int kmax) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)rows * kmax;
  if (i >= tot) return;
  const int r = (int)(i / kmax), j = (int)(i - (size_t)r * kmax);
  tk[i] = j < (pos[r] + 1) / ratio ? j : -1;
}

void Model::Impl::attention_p_batch(int L, int M, int N, const int* off, const int* lens, const int* slots,
                                    const int* pos0, bool any_warm, const int* win_lo_d) {
  NVTX_RANGE("attn_pb L%02d", L);
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  p.skip_h4b_active = false;
  const bool ced_rep = (win_lo_d != nullptr);
  const int ncomp = (!ced_rep && kv_src(L)) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  int max_end = 0;
  for (int k = 0; k < N; ++k) max_end = std::max(max_end, (pos0 ? pos0[k] : 0) + lens[k]);
  const int ratio = L >= 2 ? ratio_of(L) : 0;
  const int max_nc = ratio > 0 ? max_end / ratio : 0;
  const int kmax = max_nc > 0 ? std::min(kIdxTopk, (max_nc + 63) & ~63) : 0;
  const bool need_idx = max_nc > kIdxTopk && idx_src(L);
  if (n > 0) {
    if (p.use_cublaslt && g.sqa_swz && g.skv_swz) {
      dsk::gemm_fp8_rm_cublaslt(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.wqa, g.sqa_swz,
                                g.sqa, kQLora, kDim, p.qa + (size_t)r0 * kQLora, st);
      dsk::gemm_fp8_rm_cublaslt(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, g.wkv, g.skv_swz,
                                g.skv, kHead, kDim, p.kvx + (size_t)r0 * kHead, st);
    } else {
      const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                  {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
      dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    }
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
    }
  }
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window lin_win{p.lin_kv, p.lin_sc, -1, 0};
  attn::Window ring_win{ring_kv0[L], ring_sc0[L]};
  if (nunits > 1) ring_win.slot = p.slot_d, ring_win.kv_stride = kRingKvBytes, ring_win.sc_stride = kRingScBytes;
  auto emit_comp = [&] {
    if (!ncomp) return;
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    const int kslot = kv_slot(L);
    for (int k = 0; k < N; ++k) {
      const KvSrc kk = kvs0[kslot].at(unit_of[slots[k]]);
      attn::compressor_emit(p.ckvf + (size_t)off[k] * kHead, p.cscf + (size_t)off[k] * kHead, p.pos + off[k],
                            lens[k], cw, attn::CompressorCarry{kk.carry_kv, kk.carry_sc}, rope_yarn,
                            kk.compressed(), kk.keys(), nullptr, 0, st);
    }
  };
  if (pf_dp_active(p, L, M)) {
    cs_after(p, st, 0);
    const comm::AgSeg ag[3] = {{p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
                               {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4},
                               {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4}};
    comm::allgather_multi(pf_ag_ch(ch), ag, 1 + ncomp, p.cs, kRsBlocks);
    if (n > 0) {
      if (pf_qnorm_fuse_on() && !g.wqb_4) {
        attn::q_norm_act_quant(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), p.qq, p.qs, n, st);
        if (need_idx) {
          const dsk::Fp8Seg iqs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
          dsk::gemm_fp8_p(p.qq, p.qs, n, &iqs, 1, kQLora, st);
          dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
          ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
        }
        if (p.use_cublaslt && g.sqb_swz) {
          dsk::gemm_fp8_rm_cublaslt(p.qq, p.qs, n, g.wqb, g.sqb_swz, g.sqb, kRanks * kQ, kQLora, p.q, st);
        } else {
          const dsk::Fp8Seg qseg{g.wqb, g.sqb, p.q, kRanks * kQ};
          dsk::gemm_fp8_p(p.qq, p.qs, n, &qseg, 1, kQLora, st);
        }
      } else {
        attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
        if (need_idx) {
          dsk::act_quant(p.qr, n, kQLora, p.qq, p.qs, st);
          const dsk::Fp8Seg iqs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
          dsk::gemm_fp8_p(p.qq, p.qs, n, &iqs, 1, kQLora, st);
          dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
          ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
        }
        if (g.wqb_4) {
          dsk::quant_mxf4_perm_p(p.qr, n, kQLora, p.qq, p.qs, st);
          dsk::gemm_mxf4_k64_p(p.qq, p.qs, n, g.wqb_4, g.sqb_4, kRanks * kQ, kQLora, p.q, st);
        } else {
          if (!need_idx) dsk::act_quant(p.qr, n, kQLora, p.qq, p.qs, st);
          if (p.use_cublaslt && g.sqb_swz) {
            dsk::gemm_fp8_rm_cublaslt(p.qq, p.qs, n, g.wqb, g.sqb_swz, g.sqb, kRanks * kQ, kQLora, p.q, st);
          } else {
            const dsk::Fp8Seg qseg{g.wqb, g.sqb, p.q, kRanks * kQ};
            dsk::gemm_fp8_p(p.qq, p.qs, n, &qseg, 1, kQLora, st);
          }
        }
      }
    }
    rs_join(p, st);
    if (any_warm)
      attn::kv_copy_ring_prefix(ring_win, p.pb_pre_d, p.pb_pre_d + N, p.pb_pre_d + 2 * N, p.pb_pre_d + 3 * N, N,
                                p.lin_kv, p.lin_sc, st);
    attn::kv_write_packed(U(p.kvx), U(w.kv_norm), p.pos, tab, p.lin_kv, p.lin_sc, ring_win, M, st, p.seg_len,
                          any_warm ? p.seg_base : nullptr);
    emit_comp();
    if (n > 0) {
      attn::Compressed ckv{};
      const int* tk = nullptr;
      if (kmax > 0) {
        const int kslot = kv_slot(kv_source(L));
        ckv = kvs0[kslot].compressed();
        ckv.slot = p.slot_d + r0;
        ckv.kv_stride = kvs0[kslot].ckv_stride();
        ckv.sc_stride = kvs0[kslot].csc_stride();
        if (need_idx) {
          static_assert(kSpecLayer0 > 36, "p.keys shared between batch indexer (L<=36) and main_hidden (L>=37)");
          attn::IndexKeys ik = kvs0[kslot].keys();
          ik.slot = p.slot_d + r0;
          ik.k_stride = kvs0[kslot].ik_stride();
          ik.sc_stride = kvs0[kslot].iksc_stride();
          const int kstr = (max_nc + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;
          const attn::IndexSel top{kIdxTopk, p.topk[0], nullptr, kIdxTopk};
          attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, attn::IndexScan{}, max_nc,
                            p.keys, kstr, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
        } else if (max_nc <= kIdxTopk && kv_src(L)) {
          const size_t tot = (size_t)n * kmax;
          k_fill_batch_topk<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(p.topk[0], p.pos + r0, n, ratio, kmax);
          CUDA_CHECK(cudaGetLastError());
        }
        tk = p.topk[0];
      }
      if (p.dp_attn32) {
        const int out_fmt = g.woa_4 ? 2 : (p.woa_fp8 ? 1 : 0);
        dsk::sparse_attn_dp32_p(U(p.q), p.pos + r0, n, tab, lin_win, ckv, tk, kmax, g.sink, U(p.o),
                                st, 0, out_fmt, p.seg_base + r0);
      } else {
        dsk::sparse_attn_dp_p(U(p.q), p.pos + r0, n, tab, lin_win, ckv, tk, kmax, g.sink, U(p.o),
                              st, 0, p.seg_base + r0);
      }
    }
    if (n > 0) {
      if (g.woa_4) {
        const uint8_t* oq4 = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os4 = oq4 + (size_t)n * (kRanks * (kQ / 2));
        dsk::gemm_mxf4_woa_p(oq4, os4, n, g.woa_4, g.soa_4, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
      } else if (p.woa_fp8) {
        const uint8_t* oq = reinterpret_cast<const uint8_t*>(p.o);
        const uint8_t* os = oq + (size_t)n * (kRanks * kQ);
        dsk::gemm_woa_fp8_p(oq, os, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, p.oq, p.os, st,
                            g.wob_4 != nullptr);
      } else {
        dsk::gemm_woa_p(p.o, n, g.woa, g.soa, kRanks * kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
      }
      if (g.wob_4) {
        dsk::gemm_mxf4_k64_p(p.oq, p.os, n, g.wob_4, g.sob_4, kDim, kRanks * kOPart, p.sub, st);
      } else if (p.use_cublaslt && g.sob_all_swz) {
        dsk::gemm_fp8_rm_cublaslt(p.oq, p.os, n, g.wob_all, g.sob_all_swz, g.sob_all, kDim, kRanks * kOPart, p.sub, st);
      } else {
        const dsk::Fp8Seg wob_seg{g.wob_all, g.sob_all, p.sub, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, n, &wob_seg, 1, kRanks * kOPart, st);
      }
      const bool fp4_ffn = p.moe_fp4 && p.moe_at > 0 && !dsk::moe_prefill_fuses(M) && L < 20;
      p.ag_slices = 1;
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb, fp4_ffn);
    } else {
      p.ag_slices = 1;
    }
    return;
  }
  // TP=4 sequence-parallel fallback: never inherit a stale sliced-FFN ag_slices from an earlier DP chunk.
  p.ag_slices = 1;
  const comm::AgSeg ag[4] = {{p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2},
                             {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2},
                             {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4},
                             {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4}};
  comm::allgather_multi(pf_ag_ch(ch), ag, 2 + ncomp, st);
  if (any_warm)
    attn::kv_copy_ring_prefix(ring_win, p.pb_pre_d, p.pb_pre_d + N, p.pb_pre_d + 2 * N, p.pb_pre_d + 3 * N, N,
                              p.lin_kv, p.lin_sc, st);
  attn::kv_write_packed(U(p.kvx), U(w.kv_norm), p.pos, tab, p.lin_kv, p.lin_sc, ring_win, M, st, p.seg_len,
                        any_warm ? p.seg_base : nullptr);
  emit_comp();
  static const bool rep_fp4 = getenv("DSGB10_PF_REPLAY_FP4") && atoi(getenv("DSGB10_PF_REPLAY_FP4")) != 0;
  const bool use_rep_fp4 = rep_fp4 && p.dense_fp4 && L >= 20 && L < kLayers - 1 && w.wqb_4 && w.wob_4;
  auto run_batch_idx = [&] {
    if (!need_idx) return;
    if (n > 0) {
      static_assert(kSpecLayer0 > 36, "p.keys shared between batch indexer (L<=36) and main_hidden (L>=37)");
      const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
      const size_t qoff = (size_t)r0 * kQLora;
      dsk::gemm_fp8_p(p.qq + qoff, p.qs + qoff / 32, n, &qs, 1, kQLora, st);
      dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
      ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
      const int kslot = kv_slot(kv_source(L));
      attn::IndexKeys ik = kvs0[kslot].keys();
      ik.slot = p.slot_d + r0;
      ik.k_stride = kvs0[kslot].ik_stride();
      ik.sc_stride = kvs0[kslot].iksc_stride();
      const int kstr = (max_nc + attn::kScoreAlign - 1) / attn::kScoreAlign * attn::kScoreAlign;
      const attn::IndexSel top{kIdxTopk, p.topk_mine, nullptr, kIdxTopk};
      attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, attn::IndexScan{}, max_nc,
                        p.keys, kstr, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
    }
    comm::allgather(ch, p.topk_mine, p.topk[0], (size_t)Q * kIdxTopk * 4, st);
  };
  if (use_rep_fp4) {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    if (need_idx) {
      dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
      run_batch_idx();
    }
    dsk::quant_mxf4_perm_p(p.qr, M, kQLora, p.qq, p.qs, st);
    dsk::gemm_mxf4_k64_p(p.qq, p.qs, M, w.wqb_4, w.sqb_4, kQ, kQLora, p.q, st);
  } else if (pf_qnorm_fuse_on()) {
    attn::q_norm_act_quant(U(p.qa), U(w.q_norm), p.qq, p.qs, M, st);
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    run_batch_idx();
  } else {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    run_batch_idx();
  }
  {
    attn::Compressed ckv{};
    const int* tk = nullptr;
    if (kmax > 0) {
      const int kslot = kv_slot(kv_source(L));
      ckv = kvs0[kslot].compressed();
      ckv.slot = p.slot_d;
      ckv.kv_stride = kvs0[kslot].ckv_stride();
      ckv.sc_stride = kvs0[kslot].csc_stride();
      if (max_nc <= kIdxTopk && kv_src(L)) {
        const size_t tot = (size_t)M * kmax;
        k_fill_batch_topk<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(p.topk[0], p.pos, M, ratio, kmax);
        CUDA_CHECK(cudaGetLastError());
      }
      tk = p.topk[0];
    }
    dsk::sparse_attn_p(U(p.q), p.pos, M, tab, lin_win, ckv, tk, kmax, w.sink, U(p.o), st, 0, p.seg_base, win_lo_d);
  }
  if (use_rep_fp4) {
    uint8_t* o8q = reinterpret_cast<uint8_t*>(p.part);
    uint8_t* o8s = o8q + (size_t)M * kQ;
    dsk::act_quant(p.o, M, kQ, o8q, o8s, st);
    dsk::gemm_woa_fp8_p(o8q, o8s, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st, true);
    dsk::gemm_mxf4_k64_p(p.oq, p.os, M, w.wob_4, w.sob_4, kDim, kOPart, p.part, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, pf_rsb()[2]);
    if (n > 0) {
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  } else if (!g.wob || (pf_wob_rs_on() && M <= 256)) {
    // Same local w.wob(M) + rank-order BF16 reduce-scatter path as attention_p: works when the DP
    // encoder path left g.wob/g.sob null (p.dp_attn && L < 20) and reads wo_b only once per rank.
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    const dsk::Fp8Seg wob_seg{w.wob, w.sob, p.part, kDim};
    dsk::gemm_fp8_p(p.oq, p.os, M, &wob_seg, 1, kOPart, st);
    comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
    if (n > 0) {
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  } else {
    dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    cs_after(p, st, 0);
    const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                                {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
    comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
    auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
      const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                            p.part + (size_t)k * Q * kDim, kDim};
      dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
    };
    if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
    rs_join(p, st);
    if (n > 0) {
      for (int k = 0; k < kRanks; ++k)
        if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
      dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
      if (p.glp_on && gs.has_layer(L))
        glp_project_1copy(p.sub, n, gs.dir(L), gs.alpha, nullptr, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
  }
}

uint64_t Model::Impl::prefill_batch(int N, const int* slots, const int* lens, const int32_t* tokens,
                                    const Sampling* sp, bool spec_accept, const int* pos0, bool ced) {
  NVTX_RANGE("prefill_batch N=%d%s", N, ced ? " ced" : "");
  if (!bound) die("model: prefill_batch before bind");
  dsk::l2pf_tune_poll();
  prefill_alloc();
  Prefill& p = *pf;
  GlpState& gs = glp_of(this);
  if (N < 1 || N > ops::kMaxSess) die("model: prefill_batch N=%d", N);
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill_batch runs the whole model");
  std::vector<int> off(N + 1, 0), lin_off(N + 1, 0), pre(N, 0);
  bool any_warm = false;
  for (int k = 0; k < N; ++k) {
    const int p0 = pos0 ? pos0[k] : 0;
    const int end = p0 + lens[k];
    if (slots[k] < 0 || slots[k] >= nslots || p0 < 0 || lens[k] < (ced ? kReplay : 1) || end > kPoolBlocks * 8 ||
        end >= slot_ctx_[slots[k]])
      die("model: prefill_batch entry %d: slot %d pos0 %d len %d ced %d", k, slots[k], p0, lens[k], (int)ced);
    if (p0 > 0) any_warm = true;
    pre[k] = std::min(p0, attn::kWindow - 1);
    off[k + 1] = off[k] + lens[k];
    lin_off[k + 1] = lin_off[k] + pre[k] + lens[k];
  }
  const int M = off[N];
  const int M_rep = ced ? N * kReplay : M;
  const int lin_cap = p.cap + ops::kMaxSess * (attn::kWindow - 1);
  if (M < 4 || M > p.cap || M_rep > p.cap || N > q_rows(p.cap) || lin_off[N] > lin_cap)
    die("model: prefill_batch M=%d M_rep=%d N=%d lin=%d (cap %d/%d)", M, M_rep, N, lin_off[N], p.cap, lin_cap);
  drain();
  dsk::prefill_tune_poll();
  p.e_dedup_valid = false;
  for (int i = 0; i < 3; ++i) p.idx_sb[i].valid_full_sb = 0;
  const int set = 1 - p.e_last;
  prefill_engram_batch(N, slots, off.data(), lens, tokens, M, set, pos0);
  p.e_last = set;
  p.e_gpu_set = set;
  p.e_recent = set;

  const int Q = q_rows(M), r0 = rank * Q, n = std::max(0, std::min(Q, M - r0));
  const int Q_rep = ced ? q_rows(M_rep) : Q;
  const int r0_rep = rank * Q_rep, n_rep = std::max(0, std::min(Q_rep, M_rep - r0_rep));
  p.rq = Q, p.r0 = r0, p.n = n, p.a_cur = 0, p.ced_end = -1;
  // Pinned metadata layout: pos[M], seg_base[M], seg_len[M], slot[M], acc_pos[4*Q_rep], acc_slot[4*Q_rep],
  // last[N], owner[N], pre[4*N], and (if ced) rep_pos/seg/slen/slot/wlo [M_rep] each.
  int* pos_h = p.pb_meta_h;
  int* seg_h = pos_h + M;
  int* slen_h = seg_h + M;
  int* slot_h = slen_h + M;
  int* acc_pos_h = slot_h + M;
  int* acc_slot_h = acc_pos_h + 4 * Q_rep;
  int* last_h = acc_slot_h + 4 * Q_rep;
  int* owner_h = last_h + N;
  int* pre_h = owner_h + N;
  int* rep_pos_h = pre_h + 4 * N;
  int* rep_seg_h = rep_pos_h + M_rep;
  int* rep_slen_h = rep_seg_h + M_rep;
  int* rep_slot_h = rep_slen_h + M_rep;
  int* rep_wlo_h = rep_slot_h + M_rep;
  std::vector<int> rep_off, rep_lens, rep_pos0;
  if (ced) rep_off.resize(N), rep_lens.resize(N, kReplay), rep_pos0.resize(N);
  for (int k = 0; k < N; ++k) {
    const int u = unit_of[slots[k]];
    const int p0 = pos0 ? pos0[k] : 0;
    const int sbase = lin_off[k] - (p0 - pre[k]);
    const int end = p0 + lens[k];
    for (int j = 0; j < lens[k]; ++j) {
      const int gr = off[k] + j;
      pos_h[gr] = p0 + j;
      seg_h[gr] = sbase;
      slen_h[gr] = end;
      slot_h[gr] = u;
    }
    if (ced) {
      const int wlo = end - kReplay;
      rep_off[k] = k * kReplay;
      rep_pos0[k] = wlo;
      for (int j = 0; j < kReplay; ++j) {
        const int gr = k * kReplay + j;
        rep_pos_h[gr] = wlo + j;
        rep_seg_h[gr] = k * kReplay - wlo;
        rep_slen_h[gr] = end;
        rep_slot_h[gr] = u;
        rep_wlo_h[gr] = wlo;
      }
      last_h[k] = k * kReplay + kReplay - 1;
      owner_h[k] = last_h[k] / Q_rep;
    } else {
      last_h[k] = off[k] + lens[k] - 1;
      owner_h[k] = last_h[k] / Q;
    }
    pre_h[k] = lin_off[k];
    pre_h[N + k] = p0;
    pre_h[2 * N + k] = pre[k];
    pre_h[3 * N + k] = u;
  }
  // Pre-pack accept_wide chunk order: only tail <= kRing positions per session (runs on final pass M_rep / Q_rep)
  const int* f_pos_h = ced ? rep_pos_h : pos_h;
  const int* f_slen_h = ced ? rep_slen_h : slen_h;
  const int* f_slot_h = ced ? rep_slot_h : slot_h;
  int acc_w = 0;
  std::vector<char> acc_chunk_live;
  for (int off_r = 0; off_r < Q_rep; off_r += 64) {
    const int m_r = std::min(64, Q_rep - off_r);
    char live = 0;
    for (int rr = 0; rr < kRanks; ++rr) {
      for (int j = 0; j < m_r; ++j) {
        const int gr = rr * Q_rep + off_r + j;
        if (gr < M_rep && (f_slen_h[gr] - f_pos_h[gr]) <= attn::kRing) {
          acc_pos_h[acc_w] = f_pos_h[gr];
          acc_slot_h[acc_w] = f_slot_h[gr];
          live = 1;
        } else {
          acc_pos_h[acc_w] = -1;
          acc_slot_h[acc_w] = 0;
        }
        ++acc_w;
      }
    }
    acc_chunk_live.push_back(live);
  }
  const int ev_slot = (int)(n_steps % ops::kOutSlots);
  CUDA_CHECK(cudaEventRecord(ev_beg[ev_slot], st));
  std::memcpy(p.tok_h, tokens, (size_t)M * 4);
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.pos, pos_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.seg_base, seg_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.seg_len, slen_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.slot_d, slot_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.pb_last_d, last_h, (size_t)N * 4, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemcpyAsync(p.pb_owner_d, owner_h, (size_t)N * 4, cudaMemcpyHostToDevice, st));
  if (any_warm)
    CUDA_CHECK(cudaMemcpyAsync(p.pb_pre_d, pre_h, (size_t)(4 * N) * 4, cudaMemcpyHostToDevice, st));
  const bool do_spec = spec_accept && spec && spec->draft && spec->acc_pos && spec->bents >= 2;
  if (do_spec) {
    CUDA_CHECK(cudaMemcpyAsync(p.acc_pos_d, acc_pos_h, (size_t)acc_w * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.acc_slot_d, acc_slot_h, (size_t)acc_w * 4, cudaMemcpyHostToDevice, st));
  }
  if (n > 0) ops::embed(embed, p.tok + r0, n, p.x, p.pm, st);
  ScopedChunkL2Pin chunk_l2_pin(p, ch, st, M);
  const int enc_end = ced ? 20 : kLayers;
  for (int L = 0; L < enc_end; ++L) {
    if (L == 20) chunk_l2_pin.reset();
    bool fresh = (L == 0) || (p.glp_on && gs.has_layer(L - 1));
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set, false);
      fresh = true;
    }
    if (fresh && n > 0)
      boundary_p(n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (!ced && do_spec && L >= kSpecLayer0 && n > 0) {
      for (int i = 0; i < n; i += dspark::kMaxHidden) {
        const int m = std::min(dspark::kMaxHidden, n - i);
        dspark::main_hidden(U(p.x) + (size_t)i * kHcDim, m, L - kSpecLayer0,
                            p.keys + (size_t)i * dspark::kMainK, false, st);
      }
    }
    attention_p_batch(L, M, N, off.data(), lens, slots, pos0, any_warm, nullptr);
    ffn_p(L, M);
  }
  chunk_l2_pin.reset();
  p.e_pos0[set] = -1;
  if (ced) {
    // Packed CED: layer 20 compressor over all M rows, repack last kReplay=128 rows/session, replay L=20..39.
    constexpr int L20 = 20;
    const LayerW& w20 = lw[L20];
    if (p.glp_on && gs.has_layer(19) && n > 0)
      boundary_p(n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, 20, 0, p.a_pre, p.a_post, p.a_comb);
    if (n > 0) {
      dsk::gemm_bf16_p(p.y, n, p.pl[L20].ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
    }
    const comm::AgSeg cag{p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
    comm::allgather_multi(pf_ag_ch(ch), &cag, 1, st);
    {
      const attn::CompressorWeights cw{ratio_of(L20), nullptr, nullptr, U(w20.c_norm), U(w20.c_wk), U(w20.c_knorm)};
      const int kslot = kv_slot(L20);
      for (int k = 0; k < N; ++k) {
        const KvSrc kk = kvs0[kslot].at(unit_of[slots[k]]);
        attn::compressor_emit(p.ckvf + (size_t)off[k] * kHead, p.cscf + (size_t)off[k] * kHead, p.pos + off[k],
                              lens[k], cw, attn::CompressorCarry{kk.carry_kv, kk.carry_sc}, rope_yarn,
                              kk.compressed(), kk.keys(), nullptr, 0, st);
      }
    }
    uint8_t* yq_stg = reinterpret_cast<uint8_t*>(p.q);
    uint8_t* ys_stg = yq_stg + (size_t)Q_rep * kDim;
    auto unpack_stg = [&](const uint8_t* rec, int i_dst, int cnt) {
      const struct {
        uint8_t* buf;
        size_t off, row;
      } f[7] = {{reinterpret_cast<uint8_t*>(p.mid + (size_t)i_dst * kHcDim), kCedX, (size_t)kHcDim * 2},
                {reinterpret_cast<uint8_t*>(p.sub + (size_t)i_dst * kDim), kCedY, (size_t)kDim * 2},
                {yq_stg + (size_t)i_dst * kDim, kCedYq, (size_t)kDim},
                {ys_stg + (size_t)i_dst * (kDim / 32), kCedYs, (size_t)kDim / 32},
                {reinterpret_cast<uint8_t*>(p.pm + (size_t)i_dst * kHc), kCedPre, (size_t)kHc * 4},
                {reinterpret_cast<uint8_t*>(p.f_post + (size_t)i_dst * kHc), kCedPost, (size_t)kHc * 4},
                {reinterpret_cast<uint8_t*>(p.f_comb + (size_t)i_dst * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
      for (const auto& e : f)
        CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    };
    static const bool batch_ced_a2a =
        !std::getenv("DSGB10_PF_BATCH_CED_A2A") || std::atoi(std::getenv("DSGB10_PF_BATCH_CED_A2A")) != 0;
    // M_rep = N * kReplay with kReplay = 128 divisible by 4 * 8: Q_rep = N * kReplay / 4 exactly.
    const bool ced_batch_ok = batch_ced_a2a && Q_rep == N * (kReplay / kRanks);
    const size_t per_blk = 2ull * kRanks * kCedRow;
    const size_t o_bytes = (size_t)4 * p.Q * kQ * 2;
    if (ced_batch_ok) {
      // Batched all-to-all: pack each replay row from its encoder owner to its replay destination rank.
      // p.o is dead after the encoder layers (only p.q is reused below as staging) and much larger than
      // the legacy 28.97 MB gather buffer; fall back to p.ced_gath (max_blk = 64) if it is ever smaller.
      uint8_t* buf = nullptr;
      int max_blk = 0;
      if (o_bytes >= 2ull * kRanks * 32 * kCedRow) {
        buf = reinterpret_cast<uint8_t*>(p.o);
        max_blk = (int)(o_bytes / per_blk);
      } else {
        buf = p.ced_gath;
        max_blk = (int)(((size_t)kRanks * kReplay * kCedRow) / per_blk);
      }
      const int blk = std::max(1, std::min(Q_rep, max_blk));
      for (int c0 = 0; c0 < Q_rep; c0 += blk) {
        const int cnt_blk = std::min(blk, Q_rep - c0);
        uint8_t* send_buf = buf;
        uint8_t* recv_buf = buf + (size_t)kRanks * cnt_blk * kCedRow;
        for (int dest = 0; dest < kRanks; ++dest) {
          int idx = 0;
          while (idx < cnt_blk) {
            const int d = dest * Q_rep + c0 + idx;
            if (d >= M_rep) { ++idx; continue; }
            const int k = d / kReplay, j = d - k * kReplay;
            const int g0 = off[k] + lens[k] - kReplay;
            const int enc_row = g0 + j;
            if (enc_row < r0 || enc_row >= r0 + n) { ++idx; continue; }
            int run = 1;
            while (idx + run < cnt_blk) {
              const int d2 = d + run;
              if (d2 >= M_rep) break;
              const int k2 = d2 / kReplay;
              if (k2 != k) break;
              const int enc2 = enc_row + run;
              if (enc2 >= r0 + n) break;
              ++run;
            }
            ced_copy(p, send_buf + ((size_t)dest * cnt_blk + idx) * kCedRow, enc_row - r0, run, true, st);
            idx += run;
          }
        }
        const comm::A2aSeg seg{send_buf, kCedRow, recv_buf, kCedRow, kCedRow};
        comm::alltoall_rows(ch, &seg, 1, cnt_blk, st, kRsBlocks);
        int idx = 0;
        while (idx < cnt_blk) {
          const int local_d = c0 + idx;
          if (local_d >= n_rep) break;
          const int d = r0_rep + local_d;
          const int k = d / kReplay, j = d - k * kReplay;
          const int g0 = off[k] + lens[k] - kReplay;
          const int src = (g0 + j) / Q;
          int run = 1;
          while (idx + run < cnt_blk && local_d + run < n_rep) {
            const int d2 = d + run;
            const int k2 = d2 / kReplay;
            if (k2 != k) break;
            if ((g0 + j + run) / Q != src) break;
            ++run;
          }
          unpack_stg(recv_buf + ((size_t)src * cnt_blk + idx) * kCedRow, local_d, run);
          idx += run;
        }
      }
    } else {
      for (int k = 0; k < N; ++k) {
        const int g0 = off[k] + lens[k] - kReplay;
        const int lo_g = std::max(g0, r0), hi_g = std::min(g0 + kReplay, r0 + n);
        if (lo_g < hi_g) ced_copy(p, p.ced_rows + (size_t)(lo_g - g0) * kCedRow, lo_g - r0, hi_g - lo_g, true, st);
        comm::allgather(pf_ag_ch(ch), p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
        const int d0 = std::max(k * kReplay, r0_rep), d1 = std::min((k + 1) * kReplay, r0_rep + n_rep);
        for (int d = d0; d < d1;) {
          const int j = d - k * kReplay;
          const int src = (g0 + j) / Q;
          int cnt = 1;
          while (d + cnt < d1 && (g0 + j + cnt) / Q == src) ++cnt;
          unpack_stg(p.ced_gath + ((size_t)src * kReplay + j) * kCedRow, d - r0_rep, cnt);
          d += cnt;
        }
      }
    }
    if (n_rep > 0) {
      CUDA_CHECK(cudaMemcpyAsync(p.x, p.mid, (size_t)n_rep * kHcDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.y, p.sub, (size_t)n_rep * kDim * 2, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.yq + (size_t)r0_rep * kDim, yq_stg, (size_t)n_rep * kDim, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.ys + (size_t)r0_rep * (kDim / 32), ys_stg, (size_t)n_rep * (kDim / 32),
                                 cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.a_pre, p.pm, (size_t)n_rep * kHc * 4, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.a_post, p.f_post, (size_t)n_rep * kHc * 4, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.a_comb, p.f_comb, (size_t)n_rep * kHc * kHc * 4, cudaMemcpyDeviceToDevice, st));
    }
    p.rq = Q_rep, p.r0 = r0_rep, p.n = n_rep;
    CUDA_CHECK(cudaMemcpyAsync(p.pos, rep_pos_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.seg_base, rep_seg_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.seg_len, rep_slen_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.slot_d, rep_slot_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(p.pb_win_lo_d, rep_wlo_h, (size_t)M_rep * 4, cudaMemcpyHostToDevice, st));
    for (int L = 20; L < kLayers; ++L) {
      if (L > 20 && p.glp_on && gs.has_layer(L - 1) && n_rep > 0)
        boundary_p(n_rep, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
      if (do_spec && L >= kSpecLayer0 && n_rep > 0) {
        for (int i = 0; i < n_rep; i += dspark::kMaxHidden) {
          const int m = std::min(dspark::kMaxHidden, n_rep - i);
          dspark::main_hidden(U(p.x) + (size_t)i * kHcDim, m, L - kSpecLayer0,
                              p.keys + (size_t)i * dspark::kMainK, false, st);
        }
      }
      attention_p_batch(L, M_rep, N, rep_off.data(), rep_lens.data(), slots, rep_pos0.data(), false, p.pb_win_lo_d);
      ffn_p(L, M_rep);
    }
  }
  // Populate DSpark KV windows for all N sessions in chunks of <= 256 rows (0 extra VRAM)
  if (do_spec) {
    int aoff = 0, ci = 0;
    for (int off_r = 0; off_r < Q_rep; off_r += 64, ++ci) {
      const int m_r = std::min(64, Q_rep - off_r);
      if (acc_chunk_live[ci]) {
        const comm::AgSeg seg{p.keys + (size_t)off_r * dspark::kMainK, spec->mh,
                              (size_t)m_r * dspark::kMainK * 2};
        comm::allgather_multi(ch, &seg, 1, st);
        spec->draft->accept_wide(spec->mh, kRanks * m_r, p.acc_pos_d + aoff, p.acc_slot_d + aoff, st);
      }
      aoff += kRanks * m_r;
    }
  }
  // Gather the N final prompt rows of p.yraw into decode yraw[0..N), run single-read coded LM head + sample
  k_gather_last_rows<<<N, 256, 0, st>>>(p.yraw, r0_rep, n_rep, p.pb_last_d, N, p.part + (size_t)rank * N * kDim);
  CUDA_CHECK(cudaGetLastError());
  const comm::AgSeg yseg{p.part + (size_t)rank * N * kDim, p.part, (size_t)N * kDim * 2};
  comm::allgather_multi(ch, &yseg, 1, st);
  k_pick_owner_rows<<<N, 256, 0, st>>>(p.part, p.pb_owner_d, N, yraw);
  CUDA_CHECK(cudaGetLastError());

  const uint64_t n_step = n_steps;
  if (n_step >= (uint64_t)ops::kInSlots) wait_done(n_step - ops::kInSlots);
  ops::StepIn& in = in_h[n_step % ops::kInSlots];
  in = ops::StepIn{};
  const int B_pad = std::max(kDecodeRows, N > kDecodeRows ? ops::spec_body_rows(N) : N);
  for (int r = 0; r < B_pad; ++r) {
    const int q = std::min(r, N - 1);
    in.tokens[r] = r < N ? tokens[off[r] + lens[r] - 1] : 0;
    in.pos[r] = (pos0 ? pos0[q] : 0) + lens[q] - 1;
    in.slot[r] = unit_of[slots[q]];
    in.sess[r] = q;
  }
  for (int k = 0; k < N; ++k) { const Sampling& sk = sp[k]; in.samp[k] = ops::StepSamp{sk.seed, sk.temperature, sk.top_p, sk.top_k, sk.n_top}; }
  in.rows = N;
  in.nsess = N;
  in.step = (uint32_t)n_step;
  in.sbatch = 0;
  in.spec = ops::kSpecOff;
  ops::step_in(in_h, in_ctr, fb, in_d, st);
  static const bool head_gemm = !getenv("DSGB10_HEAD_GEMM") || atoi(getenv("DSGB10_HEAD_GEMM")) != 0;
  if (N >= 32 && head_coded && head_gemm)
    dsk::gemm_bf16x_head(yraw, norm_w, kNormEps, N, head, kVocabPart, kDim, logits, hfin, st);
  else if (N > kDecodeRows)
    dsk::gemv_bf16_norm_rows(yraw, norm_w, kNormEps, N, head, head_coded, kVocabPart, kDim, logits, chead, st, hfin);
  else if (head_coded)
    dsk::gemv_bf16x_norm(yraw, norm_w, kNormEps, N, head, kVocabPart, kDim, logits, nullptr, chead, st);
  else
    dsk::gemv_bf16_norm(yraw, norm_w, kNormEps, N, head, kVocabPart, kDim, logits, nullptr, chead, st);
  ops::sample(ch, logits, kVocabPart * rank, in_d, ctl_h, out_h, fb, samp_ctr, st, nullptr, N > kDecodeRows ? N : ops::row_budget(N), dsml_state);
  n_steps = n_step + 1;
  CUDA_CHECK(cudaEventRecord(ev_end[ev_slot], st));
  return n_step;
}

// ---- Model -----------------------------------------------------------------------------------------

void Model::set_tokens(int pos0, int n, const int32_t* tokens) {
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  h.resize(pos0 + n);
  std::copy(tokens, tokens + n, h.begin() + pos0);
  ++d_->hist_gen;
  if (d_->pf) d_->pf->e_pos0[0] = d_->pf->e_pos0[1] = -1;
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

void Model::prefill_lookup(int a, int M) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  // Idempotent hit: already queued/ready for this exact (a, M, unit, gen) and NOT currently being torn down.
  for (int k = 0; k < 2; ++k)
    if (p.e_pos0[k] == a && p.e_n[k] == M && p.e_unit[k] == d_->cur_unit && p.e_gen[k] == d_->hist_gen) return;
  // Strictly NEVER overwrite p.e_gpu_set while the GPU stream has not been drained!
  const int pref[2] = {1 - p.e_last, p.e_last};
  int target = -1;
  for (int k : pref)
    if (k != p.e_gpu_set && p.e_pos0[k] < 0) {
      target = k;
      break;
    }
  if (target < 0)
    for (int k : pref)
      if (k != p.e_gpu_set && (p.e_unit[k] != d_->cur_unit || p.e_gen[k] != d_->hist_gen)) {
        target = k;
        break;
      }
  if (target < 0) {
    if (p.e_gpu_set >= 0) target = 1 - p.e_gpu_set;
    else target = 1 - p.e_recent;
  }
  d_->prefill_engram(a, M, target);
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced) {
  return d_->prefill(a, M, sp, handle, snaps, ced);
}

int Model::prefill_cap() const { return d_->pf ? d_->pf->cap : d_->opt.prefill_rows; }

uint64_t Model::prefill_batch(int N, const int* slots, const int* lens, const int32_t* tokens, const Sampling* sp,
                              bool spec_accept, const int* pos0, bool ced) {
  return d_->prefill_batch(N, slots, lens, tokens, sp, spec_accept, pos0, ced);
}

}  // namespace model
