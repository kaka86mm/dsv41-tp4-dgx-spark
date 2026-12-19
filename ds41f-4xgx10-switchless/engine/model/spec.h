// DSpark in the decode loop (spec.cu, DESIGN.md decision 7): the draft module, its collectives over the
// ring, and the spec step graphs, whose rows the device chooses.
#pragma once
#include <map>
#include <memory>

#include "dspark/dspark.h"
#include "model/impl.h"

namespace model::detail {

constexpr int kSpecLayer0 = 37;   // main_hidden: the inputs of layers 37, 38, 39
constexpr int kSpecPfRows = 256;  // a prefill chunk's last rows that enter the draft's windows (every slot)
// the draft module's windows as sessions keep them (state.cu): 3 rings of 256 slots of KV and scales
constexpr size_t kSpecSlot = (size_t)kHead + kHead / 32;
constexpr size_t kSpecSnapBytes = (size_t)dspark::kBlocks * 128 * kSpecSlot;     // positions [pos - 128, pos)
constexpr size_t kSpecEndBytes = (size_t)dspark::kBlocks * attn::kRing * kSpecSlot;  // the whole rings

class RingComm;

struct Spec {
  std::unique_ptr<RingComm> comm;
  std::unique_ptr<dspark::Draft> draft;
  std::vector<void*> whole;      // the drafter's mHC projections and router rows (gathered at bind), FP8 head
  float2* rope = nullptr;        // RoPE without YaRN, max_ctx + 8 positions (drafts run 5 past the anchor)
  uint16_t* mh = nullptr;        // main_hidden [kMaxRows][15360] of a spec step's rows
  uint16_t* mhd = nullptr;       // stack4 (DSGB10_MH_DUMP): pinned [kOutSlots][kMaxSessRows][15360], the steps' rows of mh
  ops::SpecState* ss = nullptr;  // device [kMaxSess]: [0] the one-session step's; a batch step's entry k's is [k]
  // a spec step per context bucket: spec_in, a switch over the row count (body R - 1: R rows), then the
  // sampling with the verdicts, accept, draft and spec_next
  std::map<int, cudaGraphExec_t> graphs;
  bool quiet = false;  // spec_graphs: one line for them all
  size_t nodes = 0;    // in the last graph's bodies
  // B3 (docs/batching.md): the batch spec step per context bucket, drafts across sessions: spec_in_batch
  // (the entries' rows laid out on the device), the same switch, the sampling with verdicts per entry,
  // then per entry an if node (on when the entry takes part) with its accept in its own slot, a switch
  // over the entries on whose body runs one draft pass over them all (phase 2a, passes of at most
  // dspark::kBatchEnts), one gate kernel over the entries, and the publication. The one-session graphs
  // above never run any of it.
  std::map<int, cudaGraphExec_t> bgraphs;
  // copy drafts (DSGB10_EXACT_SOLO): the graph of verify steps that carry a copy window (spec.cu spec_batch_graph)
  std::map<int, cudaGraphExec_t> cgraphs;
  size_t cnodes = 0;     // in the last copy graph's bodies
  int bents = 0;         // entries a batch step takes at most: min(kMaxSess, Options::slots)
  size_t bnodes = 0;     // in the last batch graph's bodies (the switch's and the ifs')
  int* row0 = nullptr;   // device [kMaxSess]: entry k's first row of the step
  int* acc_pos = nullptr;  // Wave 7A-4: device [kMaxRows]: accepted pos[r] (-1 skipped) for accept_wide
  int* stab = nullptr;   // device [kMaxSess][dspark::kMaxAcc]: entry k's slot table (every entry its slot)
  int* bent = nullptr;   // device [kMaxSess]: the entries on, in order (spec_batch_passes)
  int* pstab = nullptr;  // device [kMaxSess][ops::kDrafts]: the passes' slot tables, by the entries on
  unsigned* mism = nullptr;  // device: --bgraph-check's count of words a pass's drafts differ from draft()'s
  // Copy drafts (DSGB10_COPY, ops.h CopyWin; the batch graph only, and only when on at its capture): an entry's
  // rows may then pass kSessTok, so its final rows go to the draft module's windows dspark::kMaxAcc at a time (acc:
  // each entry's accept under its if, its last kMaxAcc final rows; clp: the loop over the ones before them), and a
  // wide step keeps its ratio-2 projections (csave) to put the compressor carries' last 16 FINAL rows back
  // (the carry holds a call's last 16 rows by position, the rejected ones too).
  bool copy = false;
  int* acc = nullptr;      // device [3][kMaxSess]: count, pos0, row0 of each entry's accept
  int* clp = nullptr;      // device [16]: the loop's accept: [0] count, [1] pos0, [2] row0, [3] its anchor (unused),
                           // [4] entry, [5] its rows done; [8 .. 16) the slot table
  float* csave = nullptr;  // device [3][2][kMaxRows][kHead]: kv source 0..2's projections and scores of the step's rows
  // prefill: main_hidden of the chunk's rows that enter the windows. Each rank computes the rows it owns
  // into its block of pf_mh ([4][C][15360] for C rows a rank at most), one all-gather shares them, then
  // accept() takes them kMaxAcc at a time.
  int pf_rows = 0, pf_groups = 0;  // capacities: 4 C rows, accept() calls
  uint16_t* pf_mh = nullptr;
  int* pf_acc = nullptr;    // device [pf_groups][2]: count, pos0
  int* pf_acc_h = nullptr;  // pinned staging
  // Consensus PLD (DSGB10_PLD, MIT-adapted from DeepSeek-V4.1-Flash-1214-Thor-TP4): extends greedy one-session
  // drafts past DSpark's 5..7 tokens up to 15 (R=1..16) with split accept (dspark::kMaxAcc == 8).
  int* pld_tok = nullptr;      // device [kDecodeRows]: combined drafts (DSpark + PLD)
  float* pld_surv = nullptr;   // device [kDecodeRows]: combined survival
  int* acc1_cnt = nullptr;     // device [1]: first accept chunk count (<= kMaxAcc)
  int* acc1_pos = nullptr;     // device [1]: first accept chunk pos0
  int* acc2_cnt = nullptr;     // device [1]: second accept chunk count (when count > kMaxAcc)
  int* acc2_pos = nullptr;     // device [1]: second accept chunk pos0
  int* pld_hist = nullptr;     // device [8192]: GPU ring of accepted prompt + reply tokens
  int* pld_lo = nullptr;       // device [1]: earliest valid position in pld_hist
  int* pld_stage_h = nullptr;  // pinned [8193]: host staging for prompt tail [0..8191] + lo [8192]
  ~Spec();
};

}  // namespace model::detail
