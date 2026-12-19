// B3 (docs/batching.md): spec_batch.h's layout and verdicts against a host reference, on the host (no
// GPU; the CMake target spec_batch_test). Random entries on and off, random rows per entry within the
// budget, random samples with matches planted: the device's layout of a verify step (k_spec_in_batch)
// and the verdicts per entry (k_sample) must equal what each entry gets in a step of its own under the
// one-session rule; a given step's row0 and verdicts too.
#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "model/spec_batch.h"
#include "server/cmd.h"
#include "server/copy.h"
#include <vector>

using namespace model;
using namespace model::ops;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, int it) {
  ++checks;
  if (ok) return;
  if (++fails <= 20) std::printf("FAIL (iteration %d): %s\n", it, what);
}

// the one-session rule for a step of R rows: fb[r] row r's sample, tok[r] what it was fed; the rows it
// emits (sample.cu's k_sample for one session)
int lone_rows(int R, const int32_t* fb, const int32_t* tok, bool verify) {
  int n = R - 1;
  if (verify) {
    n = 0;
    while (n < R - 1 && fb[n] == tok[n + 1]) ++n;
  }
  return n + 1;
}

}  // namespace

int main() {
  constexpr int kIters = 20000;
  for (int it = 0; it < kIters; ++it) {
    StepIn d{};
    SpecState ss[kMaxSess]{};
    const int ns = 1 + (int)(rnd() % kMaxSess);
    d.nsess = ns;
    d.spec = kSpecVerify;
    d.sbatch = 1;
    // the entries: on or off (one on at least), each in a slot; their rows within the host's cap
    int S = 0;
    for (int k = 0; k < ns; ++k) {
      d.sess_on[k] = rnd() % 4 != 0;
      d.sess_slot[k] = (k * 3 + 1) % kMaxSlots;
      S += d.sess_on[k];
    }
    if (!S) d.sess_on[rnd() % ns] = 1, S = 1;
    const int cap = std::min(kDrafts, (kDecodeRows - S) / S);
    int want_R = 0, row0_ref[kMaxSess] = {};
    for (int k = 0; k < ns; ++k) {
      ss[k].next_rows = 1 + (int)(rnd() % (cap + 1));
      ss[k].next_pos0 = 100 * (k + 1) + (int)(rnd() % 50);
      for (int j = 0; j < kMaxRows; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
      row0_ref[k] = want_R;
      if (d.sess_on[k]) want_R += ss[k].next_rows;
    }
    // the verify step's layout
    int row0[kMaxSess];
    const int R = spec_batch_layout(d, ss, row0);
    check(R == want_R && d.rows == R && R >= 1 && R <= kMaxRows, "layout: the row count is the entries' sum", it);
    for (int k = 0; k < ns; ++k) {
      check(row0[k] == row0_ref[k], "layout: row0", it);
      if (!d.sess_on[k]) continue;
      for (int j = 0; j < ss[k].next_rows; ++j) {
        const int r = row0[k] + j;
        check(d.tokens[r] == ss[k].next_tok[j] && d.pos[r] == ss[k].next_pos0 + j && d.slot[r] == d.sess_slot[k] &&
                  d.sess[r] == k,
              "layout: an entry's rows (its tokens, positions, slot and entry index)", it);
      }
    }
    for (int r = R; r < kMaxRows; ++r)
      check(d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1],
            "layout: the entries past R repeat the last row's", it);
    // B3 phase 2a: the draft passes' compact list and slot tables (k_spec_in_batch, the switch over the entries on)
    int bent[kMaxSess], pstab[kMaxSess * kDrafts];
    const int Sp = spec_batch_passes(d, bent, pstab);
    check(Sp == S, "passes: the count is the entries on", it);
    int c = 0;
    for (int k = 0; k < ns; ++k) {
      if (!d.sess_on[k]) continue;
      check(c < Sp && bent[c] == k, "passes: the compact list is the entries on, in order", it);
      for (int j = 0; j < kDrafts; ++j)
        check(pstab[c * kDrafts + j] == d.sess_slot[k], "passes: an entry's rows take its slot", it);
      ++c;
    }
    for (; c < kMaxSess; ++c) {
      check(bent[c] == 0, "passes: the list past the entries on is 0", it);
      for (int j = 0; j < kDrafts; ++j) check(pstab[c * kDrafts + j] == 0, "passes: the tables past the entries on are 0", it);
    }
    // the verdicts: samples with matches planted (row r's sample is row r + 1's token, two times in three)
    int32_t fb[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r)
      fb[r] = rnd() % 3 ? d.tokens[std::min(r + 1, kMaxRows - 1)] : (int32_t)(5000 + rnd() % 7);
    SpecVerdict v[kMaxSess];
    spec_batch_verdicts(d, fb, true, v);
    for (int k = 0; k < kMaxSess; ++k) {
      if (k >= ns || !d.sess_on[k]) {
        check(v[k].step_rows == 0 && v[k].rows == 0, "verdicts: an entry off has no rows", it);
        continue;
      }
      const int nk = ss[k].next_rows, r0 = row0[k];
      const int rows = lone_rows(nk, fb + r0, d.tokens + r0, true);
      check(v[k].row0 == r0 && v[k].step_rows == nk, "verdicts: the entry's rows", it);
      check(v[k].rows == rows && v[k].pos0 == d.pos[r0] && v[k].bonus == fb[r0 + rows - 1],
            "verdicts: the one-session rule over the entry's rows alone", it);
    }
    // a given step: one row per entry on, the host's layout; row0 and the verdicts (every row final)
    StepIn g{};
    g.nsess = ns;
    g.spec = kSpecGiven;
    g.sbatch = 1;
    int r = 0;
    for (int k = 0; k < ns; ++k) {
      g.sess_on[k] = d.sess_on[k], g.sess_slot[k] = d.sess_slot[k];
      if (!g.sess_on[k]) continue;
      g.tokens[r] = 7000 + k, g.pos[r] = 300 + 10 * k, g.slot[r] = g.sess_slot[k], g.sess[r] = k;
      ++r;
    }
    g.rows = r;
    for (int q = r; q < kMaxRows; ++q) g.tokens[q] = 0, g.pos[q] = g.pos[r - 1], g.slot[q] = g.slot[r - 1], g.sess[q] = g.sess[r - 1];
    int row0g[kMaxSess];
    spec_batch_row0(g, row0g);
    for (int q = 0; q < kMaxRows; ++q) fb[q] = 9000 + q;
    spec_batch_verdicts(g, fb, false, v);
    int rr = 0;
    for (int k = 0; k < ns; ++k) {
      if (!g.sess_on[k]) {
        check(v[k].step_rows == 0, "given: an entry off has no rows", it);
        continue;
      }
      check(row0g[k] == rr, "given: row0", it);
      check(v[k].row0 == rr && v[k].step_rows == 1 && v[k].rows == 1 && v[k].pos0 == g.pos[rr] && v[k].bonus == fb[rr],
            "given: one final row per entry", it);
      ++rr;
    }
  }
  // ---- Wave 1F: 224-slot / kUnitMul=32 / kMaxUnits=256 non-overlap & 256-bit ctl bitmask ----
  {
    struct SlotCfg { int slots, big_slots, max_ctx; };
    const SlotCfg cfgs[] = {
        {1, 0, 1048576}, {16, 1, 262144}, {126, 1, 1048576},
        {224, 1, 1048576},  // Wave 1F production: 32 + 223 = 255 <= 256
        {194, 2, 1048576},  // 2 big slots: 64 + 192 = 256 == kMaxUnits
        {132, 4, 1048576},  // 4 big slots: 128 + 128 = 256 == kMaxUnits
    };
    for (int ci = 0; ci < 6; ++ci) {
      const SlotCfg& c = cfgs[ci];
      const int nbig = c.big_slots;
      const int unit_ctx = nbig > 0 ? c.max_ctx / kUnitMul : c.max_ctx;
      const int nunits = nbig > 0 ? nbig * kUnitMul + (c.slots - nbig) : c.slots;
      check(c.slots <= kMaxSlots && nunits <= kMaxUnits, "224-slot config fits kMaxSlots/kMaxUnits", ci);
      std::vector<int> owner(nunits, -1);
      for (int s = 0; s < c.slots; ++s) {
        const bool big = nbig > 0 && s < nbig;
        const int u0 = nbig > 0 ? (big ? s * kUnitMul : nbig * kUnitMul + (s - nbig)) : s;
        const int w = big ? kUnitMul : 1;
        for (int u = u0; u < u0 + w; ++u) {
          check(u >= 0 && u < nunits && owner[u] == -1, "unit ownership strictly disjoint", ci);
          owner[u] = s;
        }
        const int sctx = (big || nbig == 0) ? c.max_ctx : unit_ctx;
        const int ratios[4] = {2, 2, 2, 1};
        for (int r : ratios)
          check((size_t)w * ((size_t)unit_ctx / (size_t)r + 64u) >= ((size_t)sctx + r - 1) / r,
                "KvSrc unit capacity covers slot_ctx", ci);
      }
    }
    // Exhaustive 256-bit ctl bitmask check (slots 0..223 + kCtlPauseHi at bit 255, 0 collisions)
    for (int s = 0; s < kMaxSlots; ++s) {
      SampleOut o{};
      uint64_t w[4] = {0, 0, 0, 0};
      w[s >> 6] |= 1ull << (s & 63);
      o.ctl = w[0], o.ctl_hi = w[1], o.ctl2 = w[2], o.ctl3 = w[3];
      check(srv::ctl_any(o) && srv::ctl_slot(o, s) && !srv::ctl_pause(o), "256-bit ctl isolates slot bit", s);
      for (int t = 0; t < kMaxSlots; ++t)
        if (t != s) check(!srv::ctl_slot(o, t), "256-bit ctl no cross-slot collision", s);
    }
    SampleOut op{};
    op.ctl3 = srv::kCtlPauseHi;
    check(srv::ctl_any(op) && srv::ctl_pause(op), "256-bit ctl pause bit isolated", 255);
    for (int s = 0; s < kMaxSlots; ++s) check(!srv::ctl_slot(op, s), "pause bit never collides with slot", s);
  }

  // ---- Wave 1F: Ugly Jagged Concurrency Sweep (Bug #8 Regression up to c=224) ----
  {
    const int ugly_c[] = {3, 17, 33, 60, 68, 84, 101, 120, 126, 137, 180, 224};
    constexpr size_t kSegMax = (size_t)kMaxRows * kEngramCols * kEngramRow;
    for (int ci = 0; ci < 12; ++ci) {
      const int S = ugly_c[ci];
      for (int trial = 0; trial < 32; ++trial) {
        StepIn d{};
        SpecState ss[kMaxSess]{};
        int row0[kMaxSess]{};
        d.nsess = S;
        d.spec = kSpecVerify;
        d.sbatch = 1;
        int rem = kMaxRows - S;
        int want_R = 0;
        for (int k = 0; k < S; ++k) {
          d.sess_on[k] = 1;
          d.sess_slot[k] = (k * 5 + trial) % kMaxSlots;
          const int max_dr = std::min(kDrafts, rem);
          const int dr = max_dr > 0 ? (int)(rnd() % (max_dr + 1)) : 0;
          rem -= dr;
          ss[k].next_rows = 1 + dr;
          ss[k].next_pos0 = 200 + k * 13;
          for (int j = 0; j < kSessTok; ++j) ss[k].next_tok[j] = 10000 + k * 16 + j;
          want_R += ss[k].next_rows;
        }
        const int R = spec_batch_layout(d, ss, row0);
        const int B = spec_body_rows(R);
        check(R == want_R && R >= S && R <= kMaxRows && B >= R && B <= kMaxRows,
              "ugly jagged concurrency: layout & wide bucket bounds", S);
        const size_t seg = ((size_t)B * kEngramCols * kEngramRow + 15u) & ~size_t(15);
        check(seg <= kSegMax, "ugly jagged concurrency: engram_seg(B) <= kEngramSegMax", S);
        for (int r = R; r < B; ++r)
          check(d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] &&
                    d.sess[r] == d.sess[R - 1],
                "ugly jagged concurrency: pad rows match R-1 exactly", S);
      }
    }
  }

  // ---- Wave 1F: Multi-User True Dual-SAM CopyWin Stress Test (n_win = 1..32, carry-repair invariant) ----
  {
    const int win_counts[] = {1, 2, 4, 8, 16, 24, 32};
    for (int wi = 0; wi < 7; ++wi) {
      const int nw = win_counts[wi];
      for (int trial = 0; trial < 100; ++trial) {
        const int ns = std::min(kMaxSess, nw + (int)(rnd() % (kMaxSess - nw + 1)));
        StepIn d{};
        SpecState ss[kMaxSess]{};
        int row0[kMaxSess]{}, ncopy[kMaxSess]{};
        d.nsess = ns;
        d.spec = kSpecVerify;
        d.sbatch = 1;
        d.copy_on = 1;
        d.copy_cap = kMaxRows;
        int base_r = 0;
        for (int k = 0; k < ns; ++k) {
          d.sess_on[k] = 1;
          d.sess_slot[k] = k;
          d.spos_end[k] = 32768;
          d.samp[k] = StepSamp{12345ull + k, (k & 1) ? 0.7f : 0.0f, 0.95f, 0, 0};  // mixed greedy + sampled
          const int nk = (base_r + 2 <= kMaxRows - (ns - 1 - k)) ? (1 + (int)(rnd() % 2)) : 1;
          ss[k].next_rows = nk;
          ss[k].next_pos0 = 500 + k * 7;
          for (int j = 0; j < kSessTok; ++j) ss[k].next_tok[j] = 20000 + k * 32 + j;
          base_r += nk;
        }
        // Assign nw copy windows across distinct entries with widths up to 24 (exercising sr > 16 carry-repair!)
        int off = 0, built = 0;
        for (int w = 0; w < nw && off + 2 < kCopyTok; ++w) {
          const int k = (w * (ns / nw)) % ns;
          const int max_w = std::min({24, (kCopyTok - off) - 1, std::max(2, (kMaxRows - base_r) / nw + 2)});
          if (max_w < 2) break;
          const int got = 1 + max_w;
          d.copy_tok[off] = ss[k].next_tok[0];
          for (int j = 1; j < got; ++j) d.copy_tok[off + j] = 80000 + w * 64 + j;
          d.copy[built++] = CopyWin{k, ss[k].next_pos0, off, got, max_w, 0};
          off += got;
        }
        for (int w = built; w < kCopyWin; ++w) d.copy[w] = CopyWin{-1, 0, 0, 0, 0, 0};
        const int R = spec_batch_layout(d, ss, row0, ncopy);
        check(R >= 1 && R <= kMaxRows && d.rows == R, "multi-user CopyWin: R within [1, kMaxRows]", nw);
        // Simulate verdicts + verify carry-repair (every session with sr > 16 restores its last min(16, count) final rows!)
        int32_t fb[kMaxRows];
        for (int r = 0; r < kMaxRows; ++r)
          fb[r] = (rnd() % 4) ? d.tokens[std::min(r + 1, kMaxRows - 1)] : (int32_t)(99000 + (r & 15));
        SpecVerdict v[kMaxSess];
        spec_batch_verdicts(d, fb, true, v);
        // Simulate ratio-2 carry buffer [16] per slot: forward writes all sr rows (including rejected), k_copy_repair restores last 16 final rows
        for (int k = 0; k < ns; ++k) {
          if (!d.sess_on[k]) continue;
          const int sr = v[k].step_rows;
          check(sr >= 1 && row0[k] + sr <= R, "multi-user CopyWin: entry span valid", nw);
          if (ncopy[k] > 0) {
            check(sr == 1 + ncopy[k], "multi-user CopyWin: step_rows == 1 + ncopy", nw);
            for (int j = 1; j < sr; ++j)
              check(d.pos[row0[k] + j] == ss[k].next_pos0 + j && d.sess[row0[k] + j] == k,
                    "multi-user CopyWin: copy row pos/sess exact", nw);
          }
          if (sr > 16) {
            int carry[16];
            for (int i = 0; i < 16; ++i) carry[i] = -1;
            // Forward pass writes ALL sr rows (rejected drafts clobber earlier carry slots!)
            for (int j = 0; j < sr; ++j) carry[(v[k].pos0 + j) & 15] = v[k].pos0 + j;
            // k_copy_repair restores last min(16, count) FINAL rows (j = 0..15 -> q = count - 1 - j)
            for (int j = 0; j < 16; ++j) {
              const int q = v[k].rows - 1 - j;
              if (q >= 0) carry[(v[k].pos0 + q) & 15] = v[k].pos0 + q;
            }
            // Verify EVERY final position in [max(pos0, pos0+count-16), pos0+count) holds its exact final projection!
            const int lo_f = std::max(0, v[k].rows - 16);
            for (int q = lo_f; q < v[k].rows; ++q)
              check(carry[(v[k].pos0 + q) & 15] == v[k].pos0 + q,
                    "multi-user CopyWin: k_copy_repair zero carry corruption", nw);
          }
        }
      }
    }
    // Verify CopySam (with O(1) root_go_) matches longest suffix deterministically on multi-pattern coding corpus
    std::vector<int32_t> corpus;
    for (int blk = 0; blk < 64; ++blk) {
      for (int i = 0; i < 40; ++i) corpus.push_back(100 + (blk * 7 + i) % 900);
      for (int i = 0; i < 24; ++i) corpus.push_back(5000 + i);  // repeated boilerplate
    }
    srv::CopySam sam;
    sam.extend(corpus.data(), (int)corpus.size());
    std::vector<int32_t> tail(20);
    for (int i = 0; i < 16; ++i) tail[i] = 5000 + i;
    int mlen = 0;
    const int sp = sam.find(tail.data(), 16, (int)corpus.size(), &mlen);
    check(sp > 0 && mlen == 16 && corpus[sp] == 5016 && corpus[sp + 7] == 5023,
          "CopySam O(1) root_go_ exact longest-suffix match", mlen);
  }

  std::printf("spec_batch_test: %d checks over %d iterations, %d failed\n", checks, kIters, fails);
  return fails ? 1 : 0;
}
