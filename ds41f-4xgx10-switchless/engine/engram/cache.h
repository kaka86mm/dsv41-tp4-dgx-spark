// The hot-row cache's index: CLOCK replacement over a fixed number of slots, found through an
// open-addressing table (linear probing, backward-shift deletion). New rows enter unreferenced, so
// rows seen once leave before rows seen again. Shared by the store and the hit-rate simulator.
#pragma once
#include <sys/mman.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <vector>

#include "common/check.h"

namespace engram {

constexpr uint32_t kNoSlot = 0xffffffffu;
constexpr uint64_t kNoKey = ~uint64_t(0);

inline uint64_t mix64(uint64_t k) {
  k ^= k >> 33;
  k *= 0xff51afd7ed558ccdull;
  k ^= k >> 33;
  k *= 0xc4ceb9fe1a85ec53ull;
  k ^= k >> 33;
  return k;
}

inline void* big_alloc(size_t bytes) {
  if (!bytes) return nullptr;
  void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) die("engram: mmap %zu bytes: %s", bytes, strerror(errno));
#ifdef MADV_HUGEPAGE
  madvise(p, bytes, MADV_HUGEPAGE);
#endif
  return p;
}

// Slot indices in an open-addressing table; the keys live with the caller (key_of(slot)).
struct SlotTable {
  std::vector<uint32_t> t;
  size_t mask = 0;
  void init(size_t entries) {
    size_t n = 1;
    while (n < entries) n <<= 1;
    t.assign(n, kNoSlot);
    mask = n - 1;
  }
  void clear() { std::fill(t.begin(), t.end(), kNoSlot); }
  template <class KeyOf>
  uint32_t find(uint64_t key, KeyOf key_of) const {
    for (size_t h = mix64(key) & mask;; h = (h + 1) & mask) {
      const uint32_t s = t[h];
      if (s == kNoSlot || key_of(s) == key) return s;
    }
  }
  void insert(uint64_t key, uint32_t s) {
    size_t h = mix64(key) & mask;
    while (t[h] != kNoSlot) h = (h + 1) & mask;
    t[h] = s;
  }
  template <class KeyOf>
  void erase(uint64_t key, KeyOf key_of) {
    size_t i = mix64(key) & mask;
    while (key_of(t[i]) != key) i = (i + 1) & mask;
    for (size_t j = i;;) {
      j = (j + 1) & mask;
      if (t[j] == kNoSlot) break;
      const size_t k = mix64(key_of(t[j])) & mask;  // home of the entry at j
      const bool stays = i <= j ? (i < k && k <= j) : (i < k || k <= j);
      if (!stays) {
        t[i] = t[j];
        i = j;
      }
    }
    t[i] = kNoSlot;
  }
};

class ClockIndex {
 public:
  explicit ClockIndex(size_t slots = 0) { init(slots); }
  ~ClockIndex() {
    if (cap_) {
      munmap(keys_, cap_ * 8);
      munmap(ref_, cap_);
    }
  }
  ClockIndex(const ClockIndex&) = delete;
  ClockIndex& operator=(const ClockIndex&) = delete;

  void init(size_t slots) {
    if (cap_) {
      munmap(keys_, cap_ * 8);
      munmap(ref_, cap_);
      keys_ = nullptr;
      ref_ = nullptr;
      cap_ = 0;
    }
    cap_ = slots;
    if (!cap_) return;
    keys_ = static_cast<uint64_t*>(big_alloc(cap_ * 8));
    ref_ = static_cast<uint8_t*>(big_alloc(cap_));
    table_.init(cap_ * 2);
    clear();
  }
  void clear() {
    for (size_t i = 0; i < cap_; i++) keys_[i] = kNoKey;
    if (cap_) std::memset(ref_, 0, cap_);
    table_.clear();
    hand_ = 0;
  }
  size_t slots() const { return cap_; }

  // The slot holding `key`, marked referenced, or kNoSlot.
  uint32_t find(uint64_t key) {
    if (!cap_) return kNoSlot;
    const uint32_t s = table_.find(key, [this](uint32_t i) { return keys_[i]; });
    if (s != kNoSlot) ref_[s] = 1;
    return s;
  }
  // A slot for a new key (evicting by CLOCK if full); `evicted` says whether a row was dropped.
  uint32_t insert(uint64_t key, bool* evicted) {
    *evicted = false;
    if (!cap_) return kNoSlot;
    uint32_t s;
    for (;;) {
      s = uint32_t(hand_);
      hand_ = hand_ + 1 == cap_ ? 0 : hand_ + 1;
      if (keys_[s] == kNoKey) break;
      if (ref_[s]) {
        ref_[s] = 0;
        continue;
      }
      table_.erase(keys_[s], [this](uint32_t i) { return keys_[i]; });
      *evicted = true;
      break;
    }
    keys_[s] = key;
    ref_[s] = 0;
    table_.insert(key, s);
    return s;
  }

 private:
  size_t cap_ = 0, hand_ = 0;
  uint64_t* keys_ = nullptr;
  uint8_t* ref_ = nullptr;
  SlotTable table_;
};


// Zipfian 2-queue S3-FIFO (Small 10% + Main 90% + Ghost + top-5% hot-RAM pinning) frequency-pinned
// cache index. Small FIFO filters one-hit-wonder cold N-gram scans without polluting Main; Main
// retains frequently accessed N-grams with frequency-decay second chances; Ghost FIFO (keys only)
// detects re-referenced evicted keys and admits them directly to Main; top ~5% hottest keys
// (frequency >= kPinThresh) stay pinned in Main and bypass io_uring NVMe reads.
class S3FifoIndex {
 public:
  static constexpr uint8_t kPinThresh = 4;
  static constexpr uint8_t kMainMaxFreq = 3;

  explicit S3FifoIndex(size_t slots = 0) { init(slots); }
  ~S3FifoIndex() { release(); }
  S3FifoIndex(const S3FifoIndex&) = delete;
  S3FifoIndex& operator=(const S3FifoIndex&) = delete;

  void init(size_t slots) {
    release();
    cap_ = slots;
    if (!cap_) return;
    s_cap_ = std::max<size_t>(1, cap_ / 10);
    m_cap_ = cap_ - s_cap_;
    g_cap_ = std::max<size_t>(1, m_cap_ > 0 ? m_cap_ : s_cap_);
    pin_cap_ = std::max<size_t>(1, cap_ / 20);  // top ~5% hot-pinned budget
    keys_ = static_cast<uint64_t*>(big_alloc(cap_ * sizeof(uint64_t)));
    freq_ = static_cast<uint8_t*>(big_alloc(cap_));
    queue_ = static_cast<uint8_t*>(big_alloc(cap_));
    pinned_ = static_cast<uint8_t*>(big_alloc(cap_));
    s_ring_ = static_cast<uint32_t*>(big_alloc(s_cap_ * sizeof(uint32_t)));
    if (m_cap_) m_ring_ = static_cast<uint32_t*>(big_alloc(m_cap_ * sizeof(uint32_t)));
    g_keys_ = static_cast<uint64_t*>(big_alloc(g_cap_ * sizeof(uint64_t)));
    table_.init(cap_ * 2);
    g_table_.init(g_cap_ * 2);
    free_slots_.reserve(cap_);
    clear();
  }

  void clear() {
    if (!cap_) return;
    for (size_t i = 0; i < cap_; ++i) keys_[i] = kNoKey;
    std::memset(freq_, 0, cap_);
    std::memset(queue_, 0, cap_);
    std::memset(pinned_, 0, cap_);
    for (size_t i = 0; i < g_cap_; ++i) g_keys_[i] = kNoKey;
    table_.clear();
    g_table_.clear();
    free_slots_.clear();
    for (size_t i = cap_; i-- > 0;) free_slots_.push_back(uint32_t(i));
    s_head_ = s_tail_ = s_len_ = 0;
    m_head_ = m_tail_ = m_len_ = 0;
    g_tail_ = 0;
    pinned_cnt_ = 0;
    promotions_ = 0;
    ghost_hits_ = 0;
  }

  size_t slots() const { return cap_; }
  size_t small_cap() const { return s_cap_; }
  size_t main_cap() const { return m_cap_; }
  size_t ghost_cap() const { return g_cap_; }
  size_t pin_cap() const { return pin_cap_; }
  size_t pinned_count() const { return pinned_cnt_; }
  size_t pinned_slots() const { return pinned_cnt_; }
  uint64_t promotions() const { return promotions_; }
  uint64_t ghost_hits() const { return ghost_hits_; }
  bool is_pinned(uint32_t s) const { return s < cap_ && pinned_[s] != 0; }

  // Lookup `key`: increments frequency and promotes hot Main entries into pinned RAM if within top-5% budget.
  uint32_t find(uint64_t key) {
    if (!cap_) return kNoSlot;
    const uint32_t s = table_.find(key, [this](uint32_t i) { return keys_[i]; });
    if (s != kNoSlot) {
      if (freq_[s] < 255) ++freq_[s];
      if (queue_[s] == kQMain && !pinned_[s] && freq_[s] >= kPinThresh && pinned_cnt_ < pin_cap_) {
        pinned_[s] = 1;
        ++pinned_cnt_;
      }
    }
    return s;
  }

  // Insert `key` using S3-FIFO (Small -> Main via hit or Ghost re-entry), returning its slot index.
  uint32_t insert(uint64_t key, bool* evicted) {
    *evicted = false;
    if (!cap_) return kNoSlot;
    // Duplicate guard: never insert two live entries for the same key.
    const uint32_t existing = table_.find(key, [this](uint32_t i) { return keys_[i]; });
    if (existing != kNoSlot) {
      if (freq_[existing] < 255) ++freq_[existing];
      if (queue_[existing] == kQMain && !pinned_[existing] && freq_[existing] >= kPinThresh &&
          pinned_cnt_ < pin_cap_) {
        pinned_[existing] = 1;
        ++pinned_cnt_;
      }
      return existing;
    }

    const bool in_ghost = ghost_erase(key);
    if (in_ghost) ++ghost_hits_;
    const bool to_main = in_ghost && m_cap_ > 0;

    uint32_t s = kNoSlot;
    if (to_main) {
      if (m_len_ >= m_cap_) {
        s = evict_main();
        *evicted = true;
      } else if (!free_slots_.empty()) {
        s = free_slots_.back();
        free_slots_.pop_back();
      } else {
        s = evict_small_or_main(evicted);
      }
    } else {
      if (s_len_ >= s_cap_) {
        s = evict_small_or_main(evicted);
      } else if (!free_slots_.empty()) {
        s = free_slots_.back();
        free_slots_.pop_back();
      } else {
        s = evict_main();
        *evicted = true;
      }
    }

    keys_[s] = key;
    pinned_[s] = 0;
    freq_[s] = to_main ? 1 : 0;
    queue_[s] = to_main ? kQMain : kQSmall;
    table_.insert(key, s);
    if (to_main) m_push(s);
    else s_push(s);
    return s;
  }

 private:
  static constexpr uint8_t kQFree = 0, kQSmall = 1, kQMain = 2;

  void release() {
    if (!cap_) return;
    munmap(keys_, cap_ * sizeof(uint64_t));
    munmap(freq_, cap_);
    munmap(queue_, cap_);
    munmap(pinned_, cap_);
    munmap(s_ring_, s_cap_ * sizeof(uint32_t));
    if (m_ring_) munmap(m_ring_, m_cap_ * sizeof(uint32_t));
    munmap(g_keys_, g_cap_ * sizeof(uint64_t));
    keys_ = nullptr;
    freq_ = queue_ = pinned_ = nullptr;
    s_ring_ = m_ring_ = nullptr;
    g_keys_ = nullptr;
    cap_ = s_cap_ = m_cap_ = g_cap_ = pin_cap_ = 0;
    s_head_ = s_tail_ = s_len_ = 0;
    m_head_ = m_tail_ = m_len_ = 0;
    g_tail_ = 0;
    pinned_cnt_ = 0;
    promotions_ = 0;
    ghost_hits_ = 0;
    free_slots_.clear();
  }

  void s_push(uint32_t s) {
    s_ring_[s_tail_] = s;
    s_tail_ = (s_tail_ + 1 == s_cap_) ? 0 : s_tail_ + 1;
    ++s_len_;
  }
  uint32_t s_pop() {
    const uint32_t s = s_ring_[s_head_];
    s_head_ = (s_head_ + 1 == s_cap_) ? 0 : s_head_ + 1;
    --s_len_;
    return s;
  }
  void m_push(uint32_t s) {
    m_ring_[m_tail_] = s;
    m_tail_ = (m_tail_ + 1 == m_cap_) ? 0 : m_tail_ + 1;
    ++m_len_;
  }
  uint32_t m_pop() {
    const uint32_t s = m_ring_[m_head_];
    m_head_ = (m_head_ + 1 == m_cap_) ? 0 : m_head_ + 1;
    --m_len_;
    return s;
  }

  bool ghost_erase(uint64_t key) {
    const uint32_t gs = g_table_.find(key, [this](uint32_t i) { return g_keys_[i]; });
    if (gs == kNoSlot) return false;
    g_table_.erase(key, [this](uint32_t i) { return g_keys_[i]; });
    g_keys_[gs] = kNoKey;
    return true;
  }

  void ghost_insert(uint64_t key) {
    if (key == kNoKey) return;
    if (g_table_.find(key, [this](uint32_t i) { return g_keys_[i]; }) != kNoSlot) return;
    if (g_keys_[g_tail_] != kNoKey) {
      g_table_.erase(g_keys_[g_tail_], [this](uint32_t i) { return g_keys_[i]; });
      g_keys_[g_tail_] = kNoKey;
    }
    g_keys_[g_tail_] = key;
    g_table_.insert(key, uint32_t(g_tail_));
    g_tail_ = (g_tail_ + 1 == g_cap_) ? 0 : g_tail_ + 1;
  }

  uint32_t evict_main() {
    for (;;) {
      const uint32_t s = m_pop();
      if (pinned_[s]) {
        // Keep hot-pinned slot permanently resident whenever at least one unpinned slot exists in Main.
        if (m_len_ >= pinned_cnt_) {
          m_push(s);
          continue;
        }
        pinned_[s] = 0;
        --pinned_cnt_;
        freq_[s] = 0;
      }
      if (freq_[s] > 0) {
        const uint8_t capped = freq_[s] > kMainMaxFreq ? kMainMaxFreq : freq_[s];
        freq_[s] = uint8_t(capped - 1);
        m_push(s);
        continue;
      }
      table_.erase(keys_[s], [this](uint32_t i) { return keys_[i]; });
      keys_[s] = kNoKey;
      queue_[s] = kQFree;
      return s;
    }
  }

  uint32_t evict_small_or_main(bool* evicted) {
    while (s_len_ > 0) {
      const uint32_t s = s_pop();
      if (freq_[s] >= 1 && m_cap_ > 0) {
        ++promotions_;
        const bool want_pin = (freq_[s] >= kPinThresh && pinned_cnt_ < pin_cap_);
        const uint8_t next_f = freq_[s] > kMainMaxFreq ? kMainMaxFreq : freq_[s];
        if (m_len_ >= m_cap_) {
          const uint32_t v = evict_main();
          queue_[s] = kQMain;
          freq_[s] = next_f;
          if (want_pin) {
            pinned_[s] = 1;
            ++pinned_cnt_;
          }
          m_push(s);
          *evicted = true;
          return v;
        }
        queue_[s] = kQMain;
        freq_[s] = next_f;
        if (want_pin) {
          pinned_[s] = 1;
          ++pinned_cnt_;
        }
        m_push(s);
        if (!free_slots_.empty()) {
          const uint32_t v = free_slots_.back();
          free_slots_.pop_back();
          *evicted = false;
          return v;
        }
        continue;
      }
      const uint64_t old_k = keys_[s];
      table_.erase(old_k, [this](uint32_t i) { return keys_[i]; });
      keys_[s] = kNoKey;
      queue_[s] = kQFree;
      pinned_[s] = 0;
      ghost_insert(old_k);
      *evicted = true;
      return s;
    }
    if (!free_slots_.empty()) {
      const uint32_t v = free_slots_.back();
      free_slots_.pop_back();
      *evicted = false;
      return v;
    }
    *evicted = true;
    return evict_main();
  }

  size_t cap_ = 0, s_cap_ = 0, m_cap_ = 0, g_cap_ = 0, pin_cap_ = 0;
  size_t s_head_ = 0, s_tail_ = 0, s_len_ = 0;
  size_t m_head_ = 0, m_tail_ = 0, m_len_ = 0;
  size_t g_tail_ = 0;
  size_t pinned_cnt_ = 0;
  uint64_t promotions_ = 0, ghost_hits_ = 0;
  uint64_t* keys_ = nullptr;
  uint8_t* freq_ = nullptr;
  uint8_t* queue_ = nullptr;
  uint8_t* pinned_ = nullptr;
  uint32_t* s_ring_ = nullptr;
  uint32_t* m_ring_ = nullptr;
  uint64_t* g_keys_ = nullptr;
  std::vector<uint32_t> free_slots_;
  SlotTable table_;
  SlotTable g_table_;
};

// Hot-row cache: S3-FIFO index by default (DSGB10_ENGRAM_S3FIFO=1), or legacy CLOCK when 0.
struct RowCache {
  static constexpr size_t kSlotBytes = 264;  // keep in sync with engram::kRowBytes
  bool use_s3fifo = true;
  S3FifoIndex s3;
  ClockIndex clk;
  uint8_t* data = nullptr;
  size_t nslots = 0;

  void init(size_t bytes, bool s3_mode = true) {
    if (data) {
      munmap(data, nslots * kSlotBytes);
      data = nullptr;
    }
    nslots = 0;
    use_s3fifo = s3_mode;
    const size_t slots = bytes / kSlotBytes;
    if (!slots) {
      s3.init(0);
      clk.init(0);
      return;
    }
    nslots = slots;
    data = static_cast<uint8_t*>(big_alloc(slots * kSlotBytes));
    if (use_s3fifo) {
      s3.init(slots);
      clk.init(0);
    } else {
      clk.init(slots);
      s3.init(0);
    }
  }
  ~RowCache() {
    if (data) munmap(data, nslots * kSlotBytes);
  }
  void clear() {
    if (use_s3fifo) s3.clear();
    else clk.clear();
    if (data && nslots > 0) madvise(data, nslots * kSlotBytes, MADV_DONTNEED);
  }
  const uint8_t* find(uint64_t key) {
    const uint32_t s = use_s3fifo ? s3.find(key) : clk.find(key);
    return s == kNoSlot ? nullptr : data + size_t(s) * kSlotBytes;
  }
  // Returns true if a row was evicted.
  bool insert(uint64_t key, const uint8_t* rec) {
    bool evicted = false;
    const uint32_t s = use_s3fifo ? s3.insert(key, &evicted) : clk.insert(key, &evicted);
    if (s != kNoSlot) std::memcpy(data + size_t(s) * kSlotBytes, rec, kSlotBytes);
    return evicted;
  }
  size_t slots() const { return nslots; }
  size_t lazy_bytes() const {
    size_t b = nslots * kSlotBytes;
    if (use_s3fifo) b += (s3.small_cap() + s3.main_cap()) * sizeof(uint32_t);
    return b;
  }
  uint64_t promotions() const { return use_s3fifo ? s3.promotions() : 0; }
  uint64_t ghost_hits() const { return use_s3fifo ? s3.ghost_hits() : 0; }
  uint64_t pinned_slots() const { return use_s3fifo ? s3.pinned_slots() : 0; }
};

}  // namespace engram
