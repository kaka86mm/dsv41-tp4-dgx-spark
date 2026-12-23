// Exact 4-gram deduplication planner for Engram lookups.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "engram/engram.h"

namespace engram {

struct DedupPlan {
  bool active = false;
  int orig_n = 0;
  int unique_n = 0;
  std::vector<int32_t> unique_src;     // [unique_n]: local row in [0, orig_n)
  std::vector<int32_t> row_to_unique;  // [orig_n]:   unique index in [0, unique_n)
  struct Slot {
    int64_t t[4];
    int32_t u;
  };
  std::vector<Slot> scratch_tbl_;  // reusable open-addressing table (zero heap churn once sized)
};

namespace dedup_detail {

inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

inline uint64_t hash_4gram(const int64_t* t) {
  uint64_t a = splitmix64(uint64_t(t[0]) ^ (uint64_t(t[1]) * 0x9E3779B97F4A7C15ull));
  uint64_t b = splitmix64(uint64_t(t[2]) ^ (uint64_t(t[3]) * 0xBF58476D1CE4E5B9ull));
  return splitmix64(a ^ (b * 0x94D049BB133111EBull));
}

}  // namespace dedup_detail

// Builds exact 4-gram dedup plan for local rows [0, n) at global positions [a + r0, a + r0 + n).
// Activates only when saved >= min_saved (default 32) and unique_n * 100 <= n * max_unique_pct (default 95).
// Reuses plan.unique_src / plan.row_to_unique capacity with zero per-call heap churn once sized.
inline void build_4gram_dedup_plan(
    const int32_t* hist, int hist_len, int a, int r0, int n,
    const HashMap* map, DedupPlan& out,
    int min_saved = 32, int max_unique_pct = 95, const uint8_t* live = nullptr) {
  out.orig_n = n > 0 ? n : 0;
  out.unique_n = 0;
  out.active = false;
  out.unique_src.clear();
  out.row_to_unique.clear();
  if (n <= 0 || !hist || a < 0 || r0 < 0 || int64_t(a) + int64_t(r0) + int64_t(n) > int64_t(hist_len)) return;

  out.row_to_unique.resize(size_t(n));
  out.unique_src.reserve(size_t(n));

  size_t tsize = 64;
  const size_t want = std::max<size_t>(64, size_t(n) * 2);
  while (tsize < want) tsize <<= 1;
  if (out.scratch_tbl_.size() < tsize) out.scratch_tbl_.resize(tsize);
  DedupPlan::Slot* tbl = out.scratch_tbl_.data();
  std::memset(tbl, 0xFF, tsize * sizeof(DedupPlan::Slot));
  const size_t mask = tsize - 1;

  for (int r = 0; r < n; r++) {
    const int64_t pos = int64_t(a) + r0 + r;
    int64_t t[4];
    bool blocked = false;
    for (int s = 0; s < 4; s++) {
      const int64_t src = pos - s < 0 ? 0 : pos - s;
      const int32_t tok = (hist && src < hist_len) ? hist[src] : -1;
      if (map) {
        blocked = blocked || (pos < s) || (live && !live[src]) || (tok < 0) || (int64_t(tok) >= map->n_tokens);
        t[s] = blocked ? map->pad : map->token_map[tok];
      } else {
        blocked = blocked || (pos < s) || (live && !live[src]) || (tok < 0);
        t[s] = blocked ? -1 : tok;
      }
    }
    size_t idx = dedup_detail::hash_4gram(t) & mask;
    for (;;) {
      DedupPlan::Slot& sl = tbl[idx];
      if (sl.u < 0) {
        const int32_t u = int32_t(out.unique_src.size());
        sl.t[0] = t[0];
        sl.t[1] = t[1];
        sl.t[2] = t[2];
        sl.t[3] = t[3];
        sl.u = u;
        out.unique_src.push_back(r);
        out.row_to_unique[size_t(r)] = u;
        break;
      }
      if (sl.t[0] == t[0] && sl.t[1] == t[1] && sl.t[2] == t[2] && sl.t[3] == t[3]) {
        out.row_to_unique[size_t(r)] = sl.u;
        break;
      }
      idx = (idx + 1) & mask;
    }
  }

  out.unique_n = int(out.unique_src.size());
  const int saved = n - out.unique_n;
  out.active = saved >= min_saved && int64_t(out.unique_n) * 100 <= int64_t(n) * max_unique_pct;
}

}  // namespace engram
