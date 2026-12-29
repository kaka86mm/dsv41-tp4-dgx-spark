// Copy drafts' host side (docs/copy.md): when a reply repeats text that is already in the prompt (a file rewrite, an
// edit, an agent echoing code) or in the client's `prediction`, the tokens that followed the same text there are
// offered to the verify step as drafts (model::ops::CopyWin). Every draft is verified by the model as the draft
// module's are, so they change which rows a step runs, never a token. Host-only and deterministic: every rank runs
// the same matcher over the same tokens and so writes the same StepIn.
//
// Knobs (environment, read once; the same on every rank). DSGB10_COPY=1 turns the feature on; unset or 0: nothing
// below is used and the engine's steps are the ones of before.
//   DSGB10_COPY_ROWS=R     rows of a step, at most, when one request decodes and copies (default 16: the decode
//                          kernels' steps; past 16 the step runs the wide body, whose rows differ from theirs by ulps)
//   DSGB10_COPY_SHARED=R   the same when several requests share the step (default: COPY_ROWS)
//   DSGB10_COPY_MATCH=M    tokens that must match before a copy is offered (default 8)
//   DSGB10_COPY_N0=N       drafts of the first copy step (default 15); each copy accepted whole doubles it (+1)
//   DSGB10_COPY_RESET=0|1  after a rejected copy: back to N0 (0, default) or half the width (1)
//   DSGB10_COPY_MODE=0|1   1: only when the draft module's own gated drafts agree with the copy
//   DSGB10_COPY_ENTER=M    one request alone: matched tokens that move it to copy steps (default 16)
//   DSGB10_COPY_EXIT=S     one request alone: steps without a copy that move it back (default 24)
//   DSGB10_COPY_BACKOFF=0|1 1 (default): every copy in a row that was not accepted whole doubles the match the next
//                          one needs (up to 8x); a copy accepted whole resets it. Text that only half repeats a
//                          source (numbered lines, reformatted code) then stops paying for rejected rows.
//   DSGB10_COPY_MINTOK=N   a reply's first N tokens never copy (default 0): short tool-call turns stay in the
//                          speculative loop and pay for no change of step kind
//   DSGB10_COPY_SW=1       copy drafts (docs/copy.md), one request alone: (a) a change of step kind waits for the step
//                          already queued and uses its tokens, and feeds no token twice (before: the queued step's
//                          tokens were dropped and one more step fed the last token); (b) a visit to copy steps that
//                          has not yet had COPY_ENTER copied tokens accepted ends at its first step without a copy
//                          (a productive one after COPY_EXIT such steps, as before); (c) every visit that ends
//                          unproductive doubles the match the next one needs (up to 8x), a productive one resets it.
//                          0 (default): the behaviour of before
//   DSGB10_COPY_DELTA=1    copy drafts: a request's prompt goes to the other ranks from the first token their history of
//                          the slot does not hold already (at most 3 before the restart point, as without copy
//                          drafts), with a hash of what is not sent; 0 (default): from position 0
//   DSGB10_COPY_LOG=1      a line per request on rank 0's stderr
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "model/spec_batch.h"

namespace srv {

struct CopyKnobs {
  int on = 0, rows = 16, shared = 16, match = 8, n0 = 15, reset = 0, mode = 0, enter = 16, exit = 24, log = 0, backoff = 1;
  int shared_match = 8, shared_mode = 0, shared_n0 = 15;
  int mintok = 0;
  int sw = 0, delta = 0, self = 0, sam = 0;  // copy drafts (+ Wave 2 self-gen + Wave 1E True O(1) SAM)
  static int env(const char* k, int d) {
    const char* v = getenv(k);
    return v && *v ? atoi(v) : d;
  }
  static const CopyKnobs& get() {
    static const CopyKnobs k = [] {
      CopyKnobs c;
      c.on = env("DSGB10_COPY", 0) > 0;
      const bool rows_explicit = getenv("DSGB10_COPY_ROWS") != nullptr;
      c.rows = std::max(2, env("DSGB10_COPY_ROWS", 16));
      // DSGB10_COPY_SHARED=0: no copy window in a step that holds two or more requests (a copy adds rows to the
      // shared step, and DSGB10_OEA's re-routing then couples the other requests' experts to them: their texts change)
      c.shared = env("DSGB10_COPY_SHARED", c.rows);
      if (c.shared != 0) c.shared = std::max(2, c.shared);
      c.match = std::max(1, env("DSGB10_COPY_MATCH", 8));
      c.n0 = std::max(1, env("DSGB10_COPY_N0", 15));
      // Prevent solo copy deadlock when DSGB10_EXACT_SOLO skips 9..16 (copy_fit clamps <=15 -> 7 < nk=8 at DRAFT_MAX=7):
      // auto-promote default n0 to the smallest exact solo bucket - 1 if user did not explicitly override DSGB10_COPY_N0.
      if (!getenv("DSGB10_COPY_N0")) {
        const int nb = std::min(model::ops::kNumWideBuckets, 24);
        const int xs = env("DSGB10_EXACT_SOLO", 0) & ((1 << nb) - 1);
        if (xs > 0) {
          for (int i = 0; i < nb; ++i)
            if ((xs >> i) & 1) { c.n0 = std::max(c.n0, model::ops::wide_bucket_rows(i) - 1); break; }
        }
      }
      if (!rows_explicit && c.n0 > c.rows - 1)
        c.rows = std::min(model::kMaxRows, std::max(c.rows, c.n0 + 1));
      c.reset = env("DSGB10_COPY_RESET", 0);
      c.mode = env("DSGB10_COPY_MODE", 0) != 0 ? 1 : 0;
      c.shared_match = std::max(1, env("DSGB10_COPY_SHARED_MATCH", c.match));
      c.shared_mode = env("DSGB10_COPY_SHARED_MODE", c.mode) != 0 ? 1 : 0;
      c.shared_n0 = std::max(1, env("DSGB10_COPY_SHARED_N0", c.n0));
      c.enter = std::max(1, env("DSGB10_COPY_ENTER", 16));
      c.exit = std::max(1, env("DSGB10_COPY_EXIT", 24));
      c.log = env("DSGB10_COPY_LOG", 0);
      c.backoff = env("DSGB10_COPY_BACKOFF", 1);
      c.mintok = std::max(0, env("DSGB10_COPY_MINTOK", 0));
      c.sw = env("DSGB10_COPY_SW", 0) > 0;
      c.delta = env("DSGB10_COPY_DELTA", 0) > 0;
      c.self = env("DSGB10_COPY_SELF", 0) > 0;
      c.sam = env("DSGB10_COPY_SAM", 0) > 0;
      return c;
    }();
    return k;
  }
};

// Where every run of kGram tokens of a corpus last ended, chained to the earlier ends of the same hash.
class CopyIndex {
 public:
  static constexpr int kGram = 4, kChain = 256, kBack = 64;
  void clear() {
    if (head_.capacity() > 32768) std::vector<int32_t>().swap(head_);
    else head_.clear();
    if (prev_.capacity() > 32768) std::vector<int32_t>().swap(prev_);
    else prev_.clear();
    n_ = 0;
  }
  int size() const { return n_; }
  // the corpus grew to n tokens (c[0 .. n_) are the ones indexed before)
  void extend(const int32_t* c, int n) {
    if (n <= n_) return;
    if ((size_t)n * 2 > head_.size()) {  // rehash: every gram again
      size_t cap = 1024;
      while (cap < (size_t)n * 3) cap *= 2;
      head_.assign(cap, -1);
      n_ = 0;
    }
    prev_.resize(n, -1);
    const uint32_t mask = (uint32_t)head_.size() - 1;
    for (int e = std::max(n_, kGram - 1); e < n; ++e) {
      const int32_t* g = c + e - kGram + 1;
      if ((g[0] | g[1] | g[2] | g[3]) < 0) continue;  // image positions, separators
      const uint32_t h = hash(g) & mask;
      prev_[e] = head_[h];
      head_[h] = e;
    }
    n_ = n;
  }
  // The corpus index after the occurrence whose text best matches the tail's end (the longest match backwards, up
  // to kBack tokens; among equals the latest), -1 for none; *len: the tokens matched. Occurrences ending at or after
  // `below` are skipped (the tail itself, when it is part of the corpus). near (>= 0): among equal matches the first
  // one at or after it (where the last copy stood: a rewrite goes on further down the same file).
  int find(const int32_t* c, const int32_t* tail, int tn, int below, int* len, int near = -1) const {
    *len = 0;
    if (tn < kGram || head_.empty()) return -1;
    const int32_t* g = tail + tn - kGram;
    if ((g[0] | g[1] | g[2] | g[3]) < 0) return -1;
    int best = -1;
    int e = head_[hash(g) & ((uint32_t)head_.size() - 1)];
    for (int walk = 0; e >= 0 && walk < kChain; e = prev_[e], ++walk) {
      if (e + 1 >= n_ || e >= below) continue;
      if (c[e + 1] < 0) continue;  // vision placeholder: never copy past it
      if (std::memcmp(c + e - kGram + 1, g, kGram * 4) != 0) continue;
      int l = kGram;
      while (l < tn && l < kBack && e - l >= 0 && c[e - l] == tail[tn - 1 - l] && c[e - l] >= 0) ++l;
      if (l > *len || (l == *len && near >= 0 && e + 1 >= near)) *len = l, best = e + 1;
    }
    return best;
  }

 private:
  static uint32_t hash(const int32_t* g) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < kGram; ++i) h = (h ^ (uint32_t)g[i]) * 16777619u, h ^= h >> 15;
    return h;
  }
  std::vector<int32_t> head_, prev_;
  int n_ = 0;
};

// Deterministic O(1)-amortized inline+flat-hash Suffix Automaton (DSGB10_COPY_SAM=1):
// - 2 inline edges per State (handles >95% of SAM states in L1 with zero pointer chase) + one flat open-addressed
//   (state, tok) -> to hash table for degree >= 3 states (root + depth-1 hubs): O(1) lookup, zero per-state heap allocs.
// - Dual first_endpos / last_endpos (bounded O(1) recency propagation): multi-turn code edits & repeated JSON schemas
//   match the most recent occurrence < below while falling back to earliest occurrence when last_endpos >= below.
// - True O(1) incremental Cursor for static corpora (1 edge lookup per feed instead of 128-token rescan) and O(1)
//   direct suffix-link lookup from last_ for self_gen; 100% deterministic across all TP ranks.
class CopySam {
 public:
  static constexpr int32_t kEmptyKey = INT32_MIN;
  static constexpr uint64_t kEmptyPair = ~0ull;
  static constexpr int kRecencyHops = 16;
  struct OvEdge {
    int32_t tok, nxt;
  };
  struct State {
    int32_t link = -1, len = 0, first_endpos = -1, prev_endpos = -1, last_endpos = -1;
    int32_t tok0 = kEmptyKey, to0 = -1, tok1 = kEmptyKey, to1 = -1;
    int32_t ov_head = -1;
  };
  struct Cursor {
    int32_t p = 0, l = 0;
    uint32_t gen = 0;
  };
  CopySam() { clear(); }
  void clear() {
    if (st_.capacity() > 32768) std::vector<State>().swap(st_);
    if (ov_edges_.capacity() > 16384) std::vector<OvEdge>().swap(ov_edges_);
    if (ht_k_.capacity() > 32768) {
      std::vector<uint64_t>().swap(ht_k_);
      std::vector<int32_t>().swap(ht_v_);
    }
    st_.clear();
    ov_edges_.clear();
    ht_k_.clear();
    ht_v_.clear();
    ht_cnt_ = 0;
    st_.push_back(State{});
    last_ = 0;
    n_ = 0;
    ++gen_;
  }
  uint32_t gen() const { return gen_; }
  int size() const { return n_; }

  int32_t go_state(int32_t p, int32_t tok) const {
    const State& s = st_[p];
    if (s.tok0 == tok) return s.to0;
    if (s.tok1 == tok) return s.to1;
    if (s.ov_head < 0) return -1;
    return ht_find(p, tok);
  }

  void extend(const int32_t* c, int n) {
    if (n <= n_) return;
    if (n - n_ > 64) {
      const size_t want_st = (size_t)n * 2 + 16;
      if (st_.capacity() < want_st) st_.reserve(want_st);
    }
    for (int pos = n_; pos < n; ++pos) {
      const int32_t tok = c[pos];
      if (tok < 0) {
        last_ = 0;
        continue;
      }
      const int32_t cur = (int32_t)st_.size();
      st_.push_back(State{-1, st_[last_].len + 1, pos, -1, pos, kEmptyKey, -1, kEmptyKey, -1, -1});
      int32_t p = last_;
      while (p >= 0 && go_state(p, tok) < 0) {
        set_go_state(p, tok, cur);
        p = st_[p].link;
      }
      if (p < 0) {
        st_[cur].link = 0;
      } else {
        const int32_t q = go_state(p, tok);
        if (st_[p].len + 1 == st_[q].len) {
          st_[cur].link = q;
        } else {
          const int32_t clone = (int32_t)st_.size();
          const State sq = st_[q];
          st_.push_back(State{sq.link, st_[p].len + 1, sq.first_endpos, sq.prev_endpos, sq.last_endpos,
                              sq.tok0, sq.to0, sq.tok1, sq.to1, -1});
          if (sq.ov_head >= 0) {
            for (int32_t e = sq.ov_head; e >= 0; e = ov_edges_[e].nxt) {
              const int32_t etok = ov_edges_[e].tok;
              const int32_t eto = ht_find(q, etok);
              ht_insert_new(clone, etok, eto);
              const int32_t ne = (int32_t)ov_edges_.size();
              ov_edges_.push_back(OvEdge{etok, st_[clone].ov_head});
              st_[clone].ov_head = ne;
            }
          }
          while (p >= 0 && go_state(p, tok) == q) {
            set_go_state(p, tok, clone);
            p = st_[p].link;
          }
          st_[q].link = st_[cur].link = clone;
        }
      }
      int32_t u = st_[cur].link;
      for (int h = 0; u > 0 && h < kRecencyHops && st_[u].last_endpos != pos; ++h) {
        if (st_[u].last_endpos >= 0) st_[u].prev_endpos = st_[u].last_endpos;
        st_[u].last_endpos = pos;
        u = st_[u].link;
      }
      last_ = cur;
    }
    n_ = n;
    ++gen_;
  }

  void sync_cursor(Cursor& cur, const int32_t* tail, int tn) const {
    cur.p = 0;
    cur.l = 0;
    cur.gen = gen_;
    if (st_.size() <= 1 || tn <= 0) return;
    const int kScan = std::min(tn, 128);
    for (int i = tn - kScan; i < tn; ++i) step_cursor(cur, tail[i]);
  }

  void advance(Cursor& cur, int32_t tok, const int32_t* tail, int tn) const {
    if (cur.gen != gen_) {
      sync_cursor(cur, tail, tn);
      return;
    }
    if (st_.size() <= 1) return;
    step_cursor(cur, tok);
  }

  // Near-aware 3-anchor endpos lookup: among valid {last_endpos, prev_endpos, first_endpos} < below,
  // prefers the closest forward continuation >= near (preserving locality down a file/code block),
  // otherwise selects the most recent exact occurrence. O(1) per state, deterministic across all ranks.
  int lookup_state(int32_t p, int l, int below, int* len, int near = -1, const int32_t* c = nullptr) const {
    *len = 0;
    while (p > 0) {
      const State& s = st_[p];
      int best_fwd = -1, best_rec = -1;
      const int32_t cands[3] = {s.last_endpos, s.prev_endpos, s.first_endpos};
      for (int i = 0; i < 3; ++i) {
        const int32_t e = cands[i];
        if (e < 0 || e >= below || e + 1 >= n_) continue;
        if (c && c[e + 1] < 0) continue;  // vision placeholder: never copy past it
        const int next_pos = e + 1;
        if (next_pos > best_rec) best_rec = next_pos;
        if (near >= 0 && next_pos >= near && (best_fwd < 0 || next_pos < best_fwd)) best_fwd = next_pos;
      }
      const int pick = best_fwd >= 0 ? best_fwd : best_rec;
      if (pick >= 0) {
        *len = std::min(l, s.len);
        return pick;
      }
      p = s.link;
      l = p >= 0 ? st_[p].len : 0;
    }
    return -1;
  }

  // O(1) lookup for self_gen (tail always ends with the corpus itself, so last_ is the exact SAM state!).
  int lookup_self(int below, int* len, int near = -1, const int32_t* c = nullptr) const {
    if (st_.size() <= 1 || last_ <= 0) {
      *len = 0;
      return -1;
    }
    return lookup_state(last_, st_[last_].len, below, len, near, c);
  }

  // Longest suffix of tail[0..tn) present strictly before `below`; returns corpus index after match (or -1).
  int find(const int32_t* tail, int tn, int below, int* len, int near = -1, const int32_t* c = nullptr) const {
    *len = 0;
    if (st_.size() <= 1 || tn <= 0) return -1;
    Cursor cur;
    sync_cursor(cur, tail, tn);
    return lookup_state(cur.p, cur.l, below, len, near, c);
  }

 private:
  static uint64_t pack_key(int32_t p, int32_t tok) {
    return ((uint64_t)(uint32_t)p << 32) | (uint32_t)tok;
  }
  static uint32_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return (uint32_t)k;
  }
  int32_t ht_find(int32_t p, int32_t tok) const {
    if (ht_k_.empty()) return -1;
    const uint64_t key = pack_key(p, tok);
    const uint32_t mask = (uint32_t)ht_k_.size() - 1;
    uint32_t idx = hash64(key) & mask;
    while (true) {
      const uint64_t k = ht_k_[idx];
      if (k == key) return ht_v_[idx];
      if (k == kEmptyPair) return -1;
      idx = (idx + 1) & mask;
    }
  }
  void ht_rehash(size_t ncap) {
    std::vector<uint64_t> nk(ncap, kEmptyPair);
    std::vector<int32_t> nv(ncap, -1);
    const uint32_t mask = (uint32_t)ncap - 1;
    for (size_t i = 0; i < ht_k_.size(); ++i) {
      const uint64_t k = ht_k_[i];
      if (k == kEmptyPair) continue;
      uint32_t idx = hash64(k) & mask;
      while (nk[idx] != kEmptyPair) idx = (idx + 1) & mask;
      nk[idx] = k;
      nv[idx] = ht_v_[i];
    }
    ht_k_.swap(nk);
    ht_v_.swap(nv);
  }
  // Returns true if inserted new key, false if updated existing key.
  bool ht_set(int32_t p, int32_t tok, int32_t to) {
    if (ht_k_.empty() || (ht_cnt_ + 1) * 2 >= ht_k_.size()) ht_rehash(ht_k_.empty() ? 1024 : ht_k_.size() * 2);
    const uint64_t key = pack_key(p, tok);
    const uint32_t mask = (uint32_t)ht_k_.size() - 1;
    uint32_t idx = hash64(key) & mask;
    while (true) {
      const uint64_t k = ht_k_[idx];
      if (k == key) {
        ht_v_[idx] = to;
        return false;
      }
      if (k == kEmptyPair) {
        ht_k_[idx] = key;
        ht_v_[idx] = to;
        ++ht_cnt_;
        return true;
      }
      idx = (idx + 1) & mask;
    }
  }
  void ht_insert_new(int32_t p, int32_t tok, int32_t to) { ht_set(p, tok, to); }
  void set_go_state(int32_t p, int32_t tok, int32_t to) {
    State& s = st_[p];
    if (s.tok0 == tok || s.tok0 == kEmptyKey) {
      s.tok0 = tok;
      s.to0 = to;
      return;
    }
    if (s.tok1 == tok || s.tok1 == kEmptyKey) {
      s.tok1 = tok;
      s.to1 = to;
      return;
    }
    if (ht_set(p, tok, to)) {
      const int32_t ne = (int32_t)ov_edges_.size();
      ov_edges_.push_back(OvEdge{tok, s.ov_head});
      s.ov_head = ne;
    }
  }
  void step_cursor(Cursor& cur, int32_t tok) const {
    if (tok < 0) {
      cur.p = 0;
      cur.l = 0;
      return;
    }
    int32_t p = cur.p, l = cur.l;
    while (p >= 0 && go_state(p, tok) < 0) {
      p = st_[p].link;
      l = p >= 0 ? st_[p].len : 0;
    }
    if (p >= 0) {
      cur.p = go_state(p, tok);
      cur.l = l + 1;
    } else {
      cur.p = 0;
      cur.l = 0;
    }
  }

  std::vector<State> st_;
  std::vector<OvEdge> ov_edges_;
  std::vector<uint64_t> ht_k_;
  std::vector<int32_t> ht_v_;
  size_t ht_cnt_ = 0;
  int32_t last_ = 0;
  int n_ = 0;
  uint32_t gen_ = 1;
};

// A corpus and its index; a session slot's prompt is kept between requests and extended when the new one starts
// with the old one (an agent's next turn).
struct CopyCorpus {
  std::vector<int32_t> c;
  CopyIndex ix;
  CopySam sam;
  void clear() {
    if (c.capacity() > 32768) std::vector<int32_t>().swap(c);
    else c.clear();
    ix.clear();
    sam.clear();
  }
  void set(const int32_t* t, int n) {
    size_t keep = c.size();
    if (keep > (size_t)n || (keep && std::memcmp(c.data(), t, keep * 4) != 0)) keep = 0, clear();
    c.insert(c.end(), t + keep, t + n);
    if (CopyKnobs::get().sam) sam.extend(c.data(), n);
    else ix.extend(c.data(), n);
  }
};

// One request's copy state: its sources (the prompt and, when the client sent one, the prediction), where the copy
// stands, how wide it may be, and its figures.
struct CopySrc {
  const CopyCorpus* prompt = nullptr;
  CopyCorpus pred;
  CopyCorpus self_gen;        // Wave 2 (DSGB10_COPY_SELF): rolling generated tokens (captures <think>->answer & code repeats)
  std::vector<int32_t> tail;  // the last tokens of the sequence (kBack at most are read)
  int src = -1, sp = -1;      // the copy: source (0 prompt, 1 prediction, 2 self_gen) and the index predicted next
  int mlen = 0;               // tokens in a row that matched behind it
  int near[3] = {-1, -1, -1}; // where the last copy of each source stood
  CopySam::Cursor cur_[2];    // O(1) incremental SAM cursors for static prompt (0) and pred (1)
  int width = 0;              // drafts of the next copy step
  int idle = 0;               // steps without a copy since the last one
  int fails = 0;              // copies in a row that were not accepted whole (CopyKnobs::backoff)
  int steps = 0, rows = 0, acc = 0, whole = 0;  // copy steps, their drafts, the accepted ones, steps accepted whole
  int visit0 = 0;             // copy drafts: acc when the request's current visit to copy steps began

  // hist: the sequence before this run (n tokens: the prompt and what was generated before); first: the token the
  // run starts from (at position n); pr: the prediction's tokens (may be empty)
  void init(const CopyCorpus* p, const int32_t* hist, int n, int32_t first, const std::vector<int32_t>& pr) {
    prompt = p;
    pred.clear();
    self_gen.clear();
    if (!pr.empty()) pred.set(pr.data(), (int)pr.size());
    const int t = std::min(n, (int)CopyIndex::kBack);
    tail.assign(hist + n - t, hist + n);
    src = sp = -1, mlen = 0, idle = 0, fails = 0;
    near[0] = near[1] = near[2] = -1;
    cur_[0] = CopySam::Cursor{};
    cur_[1] = CopySam::Cursor{};
    if (CopyKnobs::get().sam) {
      if (prompt) prompt->sam.sync_cursor(cur_[0], tail.data(), (int)tail.size());
      if (!pred.c.empty()) pred.sam.sync_cursor(cur_[1], tail.data(), (int)tail.size());
    }
    width = CopyKnobs::get().n0;
    feed(first);
  }
  const CopyCorpus* corpus(int s) const { return s == 1 ? &pred : (s == 2 ? &self_gen : prompt); }
  // a token the model wrote
  void feed(int32_t t) {
    const bool use_self = CopyKnobs::get().self;
    const int prev_self_n = (int)self_gen.c.size();
    tail.push_back(t);
    if (tail.size() > 4096) tail.erase(tail.begin(), tail.end() - CopyIndex::kBack);
    bool cont = false;
    if (sp >= 0) {
      const CopyCorpus* c = corpus(src);
      const int lim = (src == 2) ? prev_self_n : (int)c->c.size();
      if (sp < lim && c->c[sp] == t) {
        ++sp, ++mlen;
        if (sp < lim && c->c[sp] >= 0) cont = true;  // the copy goes on
      }
    }
    const bool use_sam = CopyKnobs::get().sam;
    const int n = (int)tail.size();
    if (use_sam) {
      if (prompt) prompt->sam.advance(cur_[0], t, tail.data(), n);
      if (!pred.c.empty()) pred.sam.advance(cur_[1], t, tail.data(), n);
    }
    if (use_self) {
      self_gen.c.push_back(t);
      if (use_sam) self_gen.sam.extend(self_gen.c.data(), (int)self_gen.c.size());
      else self_gen.ix.extend(self_gen.c.data(), (int)self_gen.c.size());
    }
    if (cont) {
      // When a prompt match crosses min_match outside a local forward prompt rewrite, check if
      // recent self_gen matches at least as long so revised <think>->answer / recent code wins.
      const int min_match = CopyKnobs::get().match;
      if (src == 0 && use_self && mlen == min_match) {
        const bool prompt_local = (near[0] >= 0 && sp >= near[0] && sp - near[0] <= 256);
        const int self_below = std::max(0, prev_self_n - CopyIndex::kGram);
        if (!prompt_local && self_below >= CopyIndex::kGram) {
          int l2 = 0;
          const int g = use_sam ? self_gen.sam.lookup_self(self_below, &l2, near[2], self_gen.c.data())
                                : self_gen.ix.find(self_gen.c.data(), tail.data(), n, self_below, &l2, near[2]);
          if (g >= 0 && l2 >= mlen) src = 2, sp = g, mlen = l2;
        }
      }
      return;
    }
    if (sp >= 0) near[src] = sp;
    src = sp = -1, mlen = 0;
    int l0 = 0, l1 = 0, l2 = 0;
    const int self_below = std::max(0, prev_self_n - CopyIndex::kGram);
    int a = -1, b = -1, g = -1;
    if (use_sam) {
      a = prompt ? prompt->sam.lookup_state(cur_[0].p, cur_[0].l, (int)prompt->c.size(), &l0, near[0],
                                            prompt->c.data())
                 : -1;
      b = pred.c.empty() ? -1
                         : pred.sam.lookup_state(cur_[1].p, cur_[1].l, (int)pred.c.size(), &l1, near[1],
                                                 pred.c.data());
      g = (use_self && self_below >= CopyIndex::kGram)
              ? self_gen.sam.lookup_self(self_below, &l2, near[2], self_gen.c.data())
              : -1;
    } else {
      a = prompt ? prompt->ix.find(prompt->c.data(), tail.data(), n, (int)prompt->c.size(), &l0, near[0]) : -1;
      b = pred.c.empty() ? -1 : pred.ix.find(pred.c.data(), tail.data(), n, (int)pred.c.size(), &l1, near[1]);
      g = (use_self && self_below >= CopyIndex::kGram)
              ? self_gen.ix.find(self_gen.c.data(), tail.data(), n, self_below, &l2, near[2])
              : -1;
    }
    // Dual-horizon longest-suffix selection: longest exact match wins; on equal length >= match, prefer
    // prediction > local forward prompt rewrite > recent self-gen output > prompt skeleton fallback.
    const int min_match = CopyKnobs::get().match;
    const bool prompt_local = (a >= 0 && near[0] >= 0 && a >= near[0] && a - near[0] <= 256);
    int best_l = 0;
    if (b >= 0 && l1 >= best_l) src = 1, sp = b, mlen = best_l = l1;
    if (a >= 0 && l0 > best_l) src = 0, sp = a, mlen = best_l = l0;
    if (g >= 0 && (l2 > best_l || (l2 == best_l && l2 >= min_match && src == 0 && !prompt_local)))
      src = 2, sp = g, mlen = best_l = l2;
  }
  bool ready(int min_match) const { return sp >= 0 && mlen >= (min_match << (CopyKnobs::get().backoff ? std::min(fails, 3) : 0)); }
  // the tokens predicted next, at most cap of them: how many
  int window(int32_t* out, int cap) const {
    if (sp < 0) return 0;
    const CopyCorpus* c = corpus(src);
    const int lim = (src == 2) ? std::max(0, (int)c->c.size() - 1) : (int)c->c.size();
    int n = 0;
    for (; n < cap && sp + n < lim && c->c[sp + n] >= 0; ++n) out[n] = c->c[sp + n];
    return n;
  }
  // a copy step of `drafts` drafts ended with `accepted` of them accepted
  void copied(int drafts, int accepted, int max_width, int base_n0 = -1) {
    const CopyKnobs& k = CopyKnobs::get();
    const int n0 = base_n0 > 0 ? base_n0 : k.n0;
    const int cur_w = (steps == 0) ? n0 : width;
    ++steps, rows += drafts, acc += accepted, idle = 0;
    if (accepted >= drafts) ++whole, fails = 0, width = std::min(2 * cur_w + 1, max_width);
    else ++fails, width = k.reset ? std::max(n0, cur_w / 2) : n0;
    width = std::max(1, std::min(width, max_width));
  }
};

// copy drafts (DSGB10_COPY_DELTA): a hash of n token ids (every rank's history of a slot below the first token sent)
inline uint64_t copy_hist_hash(const int32_t* t, int n) {
  uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
  int i = 0;
  for (; i + 2 <= n; i += 2) {
    uint64_t w;
    std::memcpy(&w, t + i, 8);
    h = (h ^ w) * 0xD6E8FEB86659FD93ull, h ^= h >> 32;
  }
  if (i < n) h = (h ^ (uint32_t)t[i]) * 0xD6E8FEB86659FD93ull, h ^= h >> 32;
  return h;
}

}  // namespace srv
