// The many-row path (prefill.cu): buffers for chunks of up to `cap` rows, made on the first prefill.
#pragma once
#include "engram/dedup.h"
#include "kernels/prefill_attn.h"
#include "model/impl.h"

namespace model::detail {

// A window snapshot: the ring slots of positions [pos - 128, pos) of every layer (state.cu keeps them).
constexpr int kSnapRows = 128;
constexpr size_t kSnapKv = (size_t)kSnapRows * kHead;       // bytes per layer
constexpr size_t kSnapSc = (size_t)kSnapRows * kHead / 32;
constexpr size_t kSnapBytes = kLayers * (kSnapKv + kSnapSc);
inline uint8_t* snap_kv(uint8_t* b, int L) { return b + L * kSnapKv; }
inline uint8_t* snap_sc(uint8_t* b, int L) { return b + kLayers * kSnapKv + L * kSnapSc; }

// Sequence parallel: of a chunk of M rows, rank r owns rows [r q, r q + n) with q = q_rows(M) (n = q
// but for the last ranks): their residual stream, mixes, sublayer boundaries and the row-split work.
// Arrays of every row have 4q rows, rank r's at row r q, so that all-gathers fill them in place; the
// rows past M are padding.
inline int q_rows(int M) { return ((M + 3) / 4 + 7) & ~7; }

// CED (docs/ced.md): the decoder replays the last kReplay positions. Its input is layer 20's input as
// the encoder left it, kept per position (slot = position mod kReplay) in records of kCedRow bytes: the
// stream x, the normed input y with its act_quant (yq, ys) and layer 20's attention mixes.
constexpr int kReplay = 128;
// The dense index scans' rows per batch (dsk::index_topk_p: a batch's keys are selected while in L2).
constexpr int kIdxBatch = 128;
constexpr int kIdxMaxBatch = 256;  // adaptive batch cap when max_scan < kstride (reuses allocated keys/bkeys)
constexpr size_t kCedX = 0, kCedY = kCedX + (size_t)kHcDim * 2, kCedYq = kCedY + (size_t)kDim * 2,
                 kCedYs = kCedYq + kDim, kCedPre = kCedYs + kDim / 32, kCedPost = kCedPre + kHc * 4,
                 kCedComb = kCedPost + kHc * 4, kCedRow = kCedComb + kHc * kHc * 4;

// The MoE's down and combine run in column groups, and each group's reduce-scatter goes out on the
// comm stream while the next group computes.
constexpr int kColGroups = 4, kGroupCols = kDim / kColGroups;
constexpr int kRsBlocks = 8;  // blocks of a column group's reduce-scatter (the rest of the GPU keeps computing)
constexpr int kCombRsBlocks = 32;  // blocks of 256 threads of the MoE's combine fused into its reduce-scatter

// Weights the sequence-parallel parts need whole: every rank's slices, gathered on the first prefill.
struct PLayer {
  uint8_t *wqa = nullptr, *sqa = nullptr, *wkv = nullptr, *skv = nullptr;  // wq_a [1280], wkv [512] (L1), scales
  uint8_t *ckv = nullptr, *cgate = nullptr;  // compressor wkv / wgate [512] (kv sources), bf16 tiled (L2)
  uint8_t *ewkv = nullptr, *eskv = nullptr;  // Engram wkv: [rank][6400] (L1), scales [rank][200][192]
  uint8_t *wob = nullptr, *sob = nullptr;    // wo_b: [rank][5120][2048] (L1, each rank's K slice), scales
  // DP=4 encoder attention (DSGB10_PF_DP=1, layers 0..19): replicated 64-head weights
  uint8_t *wqb = nullptr, *sqb = nullptr;         // wq_b [32768][1280] (L1), scales
  uint8_t *woa = nullptr, *soa = nullptr;         // wo_a [8192][4096] (L1), scales
  uint8_t *wob_all = nullptr, *sob_all = nullptr; // wo_b [5120][8192] (L1, K-interleaved), scales
  uint8_t *wqb_4 = nullptr, *sqb_4 = nullptr;     // Wave 5B: L3 MXFP4 prefill dense (L=2..19)
  uint8_t *woa_4 = nullptr, *soa_4 = nullptr;     // Wave 11D: L3 MXFP4 DP wo_a (PF_DENSE_FP4 bit 2)
  uint8_t *wob_4 = nullptr, *sob_4 = nullptr;
  float* sink = nullptr;                          // [64]
  // DP=4 encoder shared expert (DSGB10_PF_SH=1, layers 0..19): overlapped with FFN all-gather
  uint8_t *sh_w1 = nullptr, *sh_s1 = nullptr, *sh_w3 = nullptr, *sh_s3 = nullptr;
  uint8_t *sh_w2 = nullptr, *sh_s2 = nullptr;     // [5120][2304] (L1, K-interleaved), scales
  // Phase-1 Track 3: cuBLASLt VEC32_UE8M0 swizzled scale buffers (encoder L < 20 only)
  uint8_t *sqa_swz = nullptr, *skv_swz = nullptr;
  uint8_t *sqb_swz = nullptr, *sob_all_swz = nullptr;
  uint8_t *sh_s2_swz = nullptr, *eskv_swz = nullptr;
  // Wave 11D: L3 MXFP4 DP shared expert (PF_DENSE_FP4 bit 8, L=2..19, 488T + saves 0.30 GiB/rank)
  uint8_t *sh_w1_4 = nullptr, *sh_s1_4 = nullptr, *sh_w3_4 = nullptr, *sh_s3_4 = nullptr;
  uint8_t *sh_w2_4 = nullptr, *sh_s2_4 = nullptr;
};

struct Prefill {
  int cap = 0, Q = 0;        // Q = q_rows(cap)
  bool glp_on = false;       // Model::set_glp(kCmdGlp): GLP spec v3 hooks in prefill (model/glp.h)
  bool dp_attn = false;      // DSGB10_PF_DP=1: row-sharded 64-head attention on encoder layers 0..19
  bool dp_attn32 = false;    // DSGB10_PF_ATTN32=1|3: 32-head fused DP sparse attention kernel
  bool woa_fp8 = false;      // DSGB10_PF_WOA_FP8=1: fused MXFP8 attn out + 244-TFLOPS FP8 wo_a
  bool dp_sh = false;        // DSGB10_PF_SH=1: replicated shared expert overlapped under FFN all-gather
  int moe_at = 0;            // DSGB10_PF_MOE_AT=G (4,5,8,10,20,40): L2-resident atomic strip combine + RS
  bool moe_at_bf16 = false;  // DSGB10_PF_MOE_AT_BF16=1: bf16 L2-resident strip (half L2 footprint!)
  bool moe_bf16rs = false;   // DSGB10_PF_MOE_BF16RS=1: bf16 wire in moe_strip_rs / moe_combine_rs
  bool moe_fp4 = false;      // DSGB10_PF_MOE_FP4=1: 488-TFLOPS MXFP4xMXFP4 MoE prefill + half-size MXFP4 agF
  int dense_fp4 = 0;         // DSGB10_PF_DENSE_FP4: 1=wqb, 4=wob (488T MXFP4 prefill dense, L=2..19)
  bool use_cublaslt = false; // DSGB10_PF_CUBLASLT=1: cuBLASLt VEC32_UE8M0 encoder GEMMs (L < 20)
  int prof_lvl = 0;          // DSGB10_PF_PROF=N: 0 off, 1 chunk sum, 2 per-layer breakdown on rank 0
  bool skip_h4b_active = false;  // DSGB10_PF_SKIP_H4B: deferred mHC boundary between attention and FFN
  enum ProfStage {
    kPrWqa, kPrAgAttn, kPrQproj, kPrKv, kPrIdx, kPrAttn, kPrWoa, kPrWob, kPrAttnBnd,
    kPrRouter, kPrAgFfn, kPrMoeUp, kPrMoeDownRs, kPrFfnBnd, kPrCount
  };
  double prof_ms[kPrCount]{};
  double eng_ms = 0.0, eng_layer_ms = 0.0;
  cudaEvent_t ev_pr[kPrCount + 1]{};
  cudaEvent_t ev_eng[2]{};
  int rq = 0, r0 = 0, n = 0;  // the chunk in progress: rows per rank, this rank's first row and count
  int ag_slices = 1;          // Wave 4A: slice-major bndA->agF slices in flight for current layer (1, 2, or 4)
  int a_cur = 0;              // vision: the chunk's (or the replay's) first position
  // this rank's rows (row 0 = the chunk's row r0)
  bf16 *x, *mid, *y, *yraw, *sub;
  // the mixes: the attention's own (post, comb) and the FFN's pre (from x), the FFN's own and the next
  // attention's pre (from mid)
  float *a_pre, *a_post, *a_comb, *pm, *f_post, *f_comb;
  float *ysum, *gl, *wpf;
  bf16 *iq, *e_kv;
  // every row
  bf16 *part, *qa, *kvx, *qr, *q, *o;
  float *ckvf, *cscf, *rwts, *ymoe;
  uint8_t *yq, *ys, *yq4 = nullptr, *ys4 = nullptr, *qq, *qs, *oq, *os, *gath;
  uint8_t *oqa, *osa;  // every rank's wo_a output (act_quant) for this rank's rows: [rank][Q][2048], scales
  uint8_t *lin_kv, *lin_sc;  // one layer's window: up to 127 positions before the chunk, then the chunk
  uint8_t *lin_kv_bnd = nullptr, *lin_sc_bnd = nullptr;  // DSGB10_PF_SWA_BOUNDARY_AG staging (256 rows/rank)
  int *tok, *pos, *ridx, *counters, *topk_mine, *topk[kIdxSlots], *pool;
  // Wave 7B-1 / 10C: packed multi-session prefill metadata (< 360 KB total)
  int *seg_base = nullptr, *seg_len = nullptr, *slot_d = nullptr, *acc_pos_d = nullptr, *acc_slot_d = nullptr;
  int *pb_last_d = nullptr, *pb_owner_d = nullptr, *pb_pre_d = nullptr, *pb_win_lo_d = nullptr, *pb_meta_h = nullptr;
  // keys: a batch of the dense scans' rows (kIdxBatch x kstride), or the Reindex scans' rows (Q x the pool)
  uint16_t *keys, *bkeys, *topkey, *poolkey;
  uint32_t* idx_gh = nullptr;  // [kIdxMaxBatch][2048] fused prefill indexer histograms (self-zeroed on select)
  uint8_t* iqf;  // the dense scans' queries (attn::IndexQ): codes, scales, head weights of this rank's rows
  uint32_t* iqsc;
  float* iqw;
  dsk::IdxSbCache idx_sb[3];  // Wave 1 Track C: persistent SB256 bounds for encoder kv_slots 0..2 (L=2,8,14)
  void* moe_ws;
  uint8_t* ymoe_strip[2]{};   // ping-pong L2-resident strip buffers [M4][kDim/moe_at] (fp32 or bf16)
  uint64_t* rs_sbase = nullptr;       // Wave 2: 8-byte device seq base for decoupled single-strip RS
  size_t ymoe_strip_alloc_bytes = 0;  // total bytes allocated in ymoe_strip[0] (2 * max strip_bytes)
  size_t ymoe_strip_dirty_bytes = 0;  // bytes dirtied after discard.global.L2 on ymoe_strip[0]; memset before reuse
  size_t l2_pin_limit_active = 0;     // active chunk-scoped cudaLimitPersistingL2CacheSize (mode 5)
  uint8_t *shq_dp = nullptr, *shs_dp = nullptr;  // dp_sh intermediate [Q][2304], scales
  bf16* sh_sub = nullptr;                        // dp_sh output [Q][5120]
  cudaStream_t cs = nullptr;  // the reduce-scatters of the column groups (high priority)
  cudaEvent_t ev_grp[40]{}, ev_rs_done[2]{}, ev_cs;
  int32_t* tok_h;  // pinned staging of the chunk's tokens
  // CED: this rank's records of the positions kept (its own rows of them), every rank's (the replay's
  // all-gather); per slot the position (-1: none) and the rank whose row it was; the end of the last
  // encoder chunk (a chunk that does not continue it starts a new run of positions)
  uint8_t *ced_rows, *ced_gath;
  int ced_pos[kReplay], ced_src[kReplay];
  int ced_end = -1;
  // Engram: two sets of lookups, so the next chunk's run while this one computes
  uint8_t *e_send[2][2], *e_gath, *e_xq, *e_xs, *e_part;
  uint32_t* e_off[2][2];
  uint64_t *e_done, *e_wait;  // pinned [set][layer]: the store's completion flags, the seqs to wait for
  size_t e_seg[2][2] = {};
  bool e_a2a[2][2] = {};  // DSGB10_PF_ENGRAM_A2A: set/e built as 264B sparse all-to-all buckets
  int32_t *e_uniq_src_h = nullptr, *e_row2uniq_h = nullptr;  // pinned [Q] dedup plan staging
  int32_t *e_uniq_src_d = nullptr, *e_row2uniq_d = nullptr;  // device [Q] dedup plan
  engram::DedupPlan e_dedup_plan;
  bool e_dedup_valid = false;
  int e_dedup_a = -1, e_dedup_n = 0;
  int e_pos0[2] = {-1, -1}, e_n[2] = {0, 0};  // the positions of each set's pending lookups (-1: none)
  int e_unit[2] = {-1, -1};                    // the unit / history generation the lookups were made for
  uint64_t e_gen[2] = {0, 0};
  int e_last = 1;  // the set of the chunk enqueued last: the next chunk's lookups go to the other
  int e_gpu_set = -1;  // the Engram set in use by an undrained GPU prefill/prefill_batch stream (-1: drained)
  int e_recent = 1;    // the Engram set most recently targeted by prefill_engram or consumed by prefill
  std::vector<uint32_t> ids[2];
  PLayer pl[kLayers];
};

}  // namespace model::detail
