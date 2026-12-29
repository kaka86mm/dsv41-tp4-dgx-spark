// The Engram row store: one worker thread per store owns an io_uring, a hot-row cache and the
// bookkeeping of reads in flight. The control thread hands it Requests through a ring; the worker
// resolves each owned cell from the cache, by joining a read already in flight, or by a new
// O_DIRECT read of the smallest 512-byte-aligned window around the record.
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "common/check.h"
#include "engram/cache.h"
#include "engram/engram.h"
#include "engram/uring.h"
#include "weights/safetensors.h"

namespace engram {

namespace {

constexpr uint32_t kNone = kNoSlot;
constexpr unsigned kWin = 1024;  // the largest aligned window around a record of <= 264 bytes
constexpr uint8_t kMaxReadRetries = 16;
constexpr uint64_t kShardMagic = 0x31344E4531565344ull;
constexpr uint64_t kDiscard = uint64_t(1) << 63;  // user_data of reads whose data is not wanted:
constexpr uint64_t kKeepAlive = kDiscard | 1;       //   keeping the SSD awake
constexpr uint64_t kPad = kDiscard | 2;             //   rounding a batch up to read_batch
constexpr int kBulkSlots = 256;                     // bulk bounce slab slots per ring
constexpr uint32_t kBulkMaxSpan = 65536;            // bytes per bulk slot / largest coalesced read
constexpr int kBulkRingsMax = 6;
constexpr uint32_t kRowEmpty = 0xffffffffu;

int env_int_clamped(const char* name, int def, int lo, int hi) {
  const char* e = std::getenv(name);
  if (!e || !*e) return def;
  char* end = nullptr;
  const long v = std::strtol(e, &end, 10);
  if (end == e || *end != '\0') return def;
  if (v < long(lo)) return lo;
  if (v > long(hi)) return hi;
  return int(v);
}

inline uint64_t key_of(int layer, uint32_t row) { return (uint64_t(layer) << 32) | row; }
inline uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

size_t read_mem_available_bytes() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  size_t avail = 0;
  while (std::fgets(line, sizeof(line), f)) {
    unsigned long long kb = 0;
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
      avail = (size_t)kb * 1024ull;
      break;
    }
  }
  std::fclose(f);
  return avail;
}

}  // namespace

struct Store::Impl {
  StoreConfig cfg;
  Split sp;
  int64_t table_rows[kLayers];

  // where a layer's rows are read from
  struct Src {
    int file = -1, sfile = -1;  // registered file indices (sfile: the scale's file, Checkpoint only)
    uint64_t base = 0, sbase = 0;
    uint64_t lo = 0, hi = 0;  // rows this source holds
  } src[kLayers];
  std::vector<int> fds;
  bool two_part = false;
  int n_rings = 1;  // effective ring count; 1 disables the bulk sorted+coalesced path
  int coal_gap = 4096;
  int bulk_min_pos = 1024;

  std::unique_ptr<Uring> ring;
  int qd = 0;
  uint8_t* bounce = nullptr;  // qd slots x 2 parts x kWin, then one kWin for keep-alive reads
  size_t bounce_bytes = 0;
  uint64_t last_io = 0;       // when the last read was issued
  bool ka_inflight = false;
  uint32_t unseen = 0;        // reads submitted whose completions have not been reaped
  uint64_t ka_rnd = 0x9E3779B97F4A7C15ull;

  struct Slot {
    uint32_t miss = kNone;
    uint8_t parts_left = 0;
    uint16_t rec_off[2] = {0, 0};
    uint16_t need[2] = {0, 0};  // bytes the read must return (a window may run past the end of the file)
    uint8_t retries = 0;
    int part_file[2] = {-1, -1};
    uint64_t part_off[2] = {0, 0};
    unsigned part_len[2] = {0, 0};
  };
  struct Retry {
    uint32_t si;
    uint8_t idx;
  };
  std::vector<Slot> slots;
  std::vector<uint32_t> free_slots;
  std::vector<Retry> retry_q;

  struct Miss {
    uint64_t key = kNoKey;
    uint32_t waiters = kNone;  // head of the waiter list
    uint32_t next = kNone;     // pending FIFO link (pend or pf_pend)
    uint32_t prev = kNone;     // doubly-linked back pointer while in pf_pend (O(1) demand promotion)
    uint8_t in_pf_pend = 0;    // 1 while queued in pf_pend (not yet issued)
    uint8_t is_demand = 0;     // 1 once owned or joined by a demand request
  };
  std::vector<Miss> misses;
  std::vector<uint32_t> free_misses;
  uint32_t pend_head = kNone, pend_tail = kNone;
  uint32_t pend_cnt = 0;  // demand misses waiting in pend (not yet issued)
  uint32_t pf_pend_head = kNone, pf_pend_tail = kNone;
  uint32_t pf_pend_cnt = 0, pf_promoted = 0;
  SlotTable inflight;  // key -> miss
  uint32_t n_inflight_reads = 0;
  uint32_t n_demand_inflight = 0;

  void push_pend(uint32_t mi) {
    Miss& m = misses[mi];
    m.next = kNone;
    m.prev = kNone;
    if (pend_tail == kNone) pend_head = mi;
    else misses[pend_tail].next = mi;
    pend_tail = mi;
    ++pend_cnt;
  }
  void unlink_pf_pend(uint32_t mi) {
    Miss& m = misses[mi];
    const uint32_t pr = m.prev, nx = m.next;
    if (pr != kNone) misses[pr].next = nx;
    else pf_pend_head = nx;
    if (nx != kNone) misses[nx].prev = pr;
    else pf_pend_tail = pr;
    m.prev = m.next = kNone;
    m.in_pf_pend = 0;
    --pf_pend_cnt;
  }

  // Lock-free SPSC lookahead prefetch ring of (layer << 32) | row keys (control thread -> worker).
  static constexpr uint32_t kPfQ = 65536;
  std::vector<uint64_t> pf_q;
  std::atomic<uint32_t> pf_tail{0}, pf_head{0};

  struct Waiter {
    uint8_t* dest;
    uint32_t req;
    uint32_t next;
  };
  std::vector<Waiter> waiters;
  std::vector<uint32_t> free_waiters;

  RowCache cache;

  // requests: a single-producer ring; the worker scans them in order and they complete in any order
  static constexpr uint32_t kQ = 256;
  struct Active {
    Request r;
    int p = 0, c = 0;
    uint32_t k = 0, pending = 0;
    uint32_t k_d[kWorld] = {};
    bool scanned = false, complete = false;
  };
  Active q[kQ];
  std::atomic<uint32_t> q_tail{0}, q_head{0};
  uint32_t q_scan = 0;  // worker: next request to scan

  std::atomic<uint32_t> futex_word{0};
  std::atomic<bool> sleeping{false}, stop{false};
  std::atomic<int> clear_state{0};
  std::thread worker;

  std::atomic<uint64_t> st_requests{0}, st_lookups{0}, st_hits{0}, st_joined{0}, st_reads{0}, st_bytes{0},
      st_evictions{0}, st_pads{0}, st_pf_sub{0}, st_pf_hits{0}, st_pf_dedup{0}, st_pf_issued{0},
      st_s3_prom{0}, st_s3_ghost{0}, st_s3_pin{0};

  struct BulkMiss {
    uint32_t row = 0;
    uint64_t file_off = 0;
    uint32_t first_waiter = kNone;
  };
  struct BulkWaiter {
    uint8_t* dest = nullptr;
    uint32_t next = kNone;
  };
  struct BulkSpan {
    int file = -1;
    uint64_t file_off = 0;
    uint32_t read_len = 0;
    uint32_t need_bytes = 0;
    uint32_t miss_lo = 0, miss_hi = 0;
  };
  struct BulkRing {
    std::unique_ptr<Uring> ring;
    uint8_t* slab = nullptr;
    size_t slab_bytes = 0;
    std::thread thread;
    std::atomic<uint32_t> futex{0};
    std::atomic<uint32_t> work_gen{0};
    std::atomic<uint32_t> done_gen{0};
    std::atomic<uint32_t> done_futex{0};
    std::atomic<bool> stop{false};
    const std::vector<BulkSpan>* job_spans = nullptr;
    const std::vector<BulkMiss>* job_misses = nullptr;
    const std::vector<BulkWaiter>* job_waiters = nullptr;
    size_t job_lo = 0, job_hi = 0;

    ~BulkRing() {
      ring.reset();
      if (slab) munmap(slab, slab_bytes);
    }
    void execute_range(const std::vector<BulkSpan>& spans, const std::vector<BulkMiss>& misses,
                       const std::vector<BulkWaiter>& waiters, size_t span_lo, size_t span_hi);
  };
  BulkRing bulk_rings[kBulkRingsMax];
  uint32_t bulk_job_gen = 0;
  std::vector<uint32_t> bulk_dedup_keys, bulk_dedup_vals, bulk_dedup_touched;
  size_t bulk_dedup_mask = 0;
  std::vector<BulkMiss> bulk_misses, bulk_misses_tmp;
  std::vector<uint32_t> bulk_hist;
  std::vector<BulkWaiter> bulk_waiters;
  std::vector<BulkSpan> bulk_spans;

  Impl(const StoreConfig& c, const HashMap& m) : cfg(c), sp(Split::of(m)) {
    for (int l = 0; l < kLayers; l++) table_rows[l] = m.num_embeddings[l];
    if (cfg.rank < -1 || cfg.rank >= kWorld) die("engram: bad rank %d", cfg.rank);
    open_sources(m);
    qd = cfg.queue_depth < 1 ? 1 : cfg.queue_depth;
    ring = std::make_unique<Uring>(unsigned(2 * qd));
    ring->register_files(fds.data(), unsigned(fds.size()));
    bounce_bytes = (size_t(qd) * 2 + 1) * kWin;
    bounce = static_cast<uint8_t*>(big_alloc(bounce_bytes));
    std::memset(bounce, 0, bounce_bytes);
    iovec iov{bounce, bounce_bytes};
    ring->register_buffers(&iov, 1);
    slots.resize(qd);
    for (int i = qd - 1; i >= 0; i--) free_slots.push_back(uint32_t(i));
    retry_q.reserve(size_t(qd) * 2);
    const size_t max_miss = size_t(1) << 17, max_wait = size_t(1) << 19;
    misses.resize(max_miss);
    for (size_t i = max_miss; i-- > 0;) free_misses.push_back(uint32_t(i));
    inflight.init(max_miss * 2);
    waiters.resize(max_wait);
    for (size_t i = max_wait; i-- > 0;) free_waiters.push_back(uint32_t(i));
    pf_q.resize(kPfQ);
    const char* e_s3 = std::getenv("DSGB10_ENGRAM_S3FIFO");
    const bool use_s3 = !e_s3 || !*e_s3 || std::atoi(e_s3) != 0;
    HotCacheBudget hb{};
    const size_t eff_bytes = engram_hot_cache_bytes(cfg.cache_bytes, &hb);
    cache.init(eff_bytes, use_s3);
    if (hb.requested_bytes > 0 || cache.slots() > 0) {
      if (use_s3) {
        std::fprintf(stderr,
                     "engram: rank %d: S3-FIFO hot-RAM cache requested %.1f MiB -> clamped %.1f MiB "
                     "(MemAvailable %.1f MiB, min_avail %.1f MiB, %zu slots: small %zu, main %zu, ghost %zu, pin_cap %zu)\n",
                     cfg.rank, hb.requested_bytes / 1048576.0, eff_bytes / 1048576.0,
                     hb.avail_bytes / 1048576.0, hb.min_avail_bytes / 1048576.0,
                     cache.slots(), cache.s3.small_cap(), cache.s3.main_cap(),
                     cache.s3.ghost_cap(), cache.s3.pin_cap());
      } else {
        std::fprintf(stderr,
                     "engram: rank %d: CLOCK cache requested %.1f MiB -> clamped %.1f MiB "
                     "(MemAvailable %.1f MiB, min_avail %.1f MiB, %zu slots)\n",
                     cfg.rank, hb.requested_bytes / 1048576.0, eff_bytes / 1048576.0,
                     hb.avail_bytes / 1048576.0, hb.min_avail_bytes / 1048576.0, cache.slots());
      }
    }
    const int want_rings = env_int_clamped("DSGB10_ENGRAM_RINGS", 4, 1, kBulkRingsMax);
    coal_gap = env_int_clamped("DSGB10_ENGRAM_COAL_GAP", 4096, 0, 65536);
    bulk_min_pos = env_int_clamped("DSGB10_ENGRAM_BULK_MIN", 1024, 0, 1 << 30);
    n_rings = 1;
    if (!two_part && want_rings > 1) init_bulk_rings(want_rings);
    worker = std::thread([this] { run(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_seq_cst);
    wake();
    worker.join();
    stop_bulk_helpers();
    for (BulkRing& br : bulk_rings) {
      br.ring.reset();
      if (br.slab) {
        munmap(br.slab, br.slab_bytes);
        br.slab = nullptr;
        br.slab_bytes = 0;
      }
    }
    ring.reset();
    if (bounce) munmap(bounce, bounce_bytes);
    for (int fd : fds) close(fd);
  }

  void open_sources(const HashMap& m) {
    if (cfg.source == Source::KitShard) {
      if (cfg.rank < 0) die("engram: the kit shards hold one rank each; single-box mode reads the checkpoint");
      for (int l = 0; l < kLayers; l++) {
        const int fd = open(cfg.shard[l].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) die("engram: open %s: %s", cfg.shard[l].c_str(), strerror(errno));
        uint64_t h[6];
        if (pread(fd, h, sizeof(h), 0) != sizeof(h)) {
          // O_DIRECT may refuse a small unaligned read; fall back to a buffered descriptor
          const int bfd = open(cfg.shard[l].c_str(), O_RDONLY | O_CLOEXEC);
          if (bfd < 0 || pread(bfd, h, sizeof(h), 0) != sizeof(h)) die("engram: %s: header", cfg.shard[l].c_str());
          close(bfd);
        }
        if (h[0] != kShardMagic || h[5] != uint64_t(kRowBytes) || int64_t(h[1]) != m.layer_ids[l] ||
            int64_t(h[4]) != m.num_embeddings[l])
          die("engram: %s is not the layer-%lld shard of this model", cfg.shard[l].c_str(), (long long)m.layer_ids[l]);
        if (int64_t(h[2]) != sp.lo[l][cfg.rank] || int64_t(h[3]) != sp.lo[l][cfg.rank + 1])
          die("engram: %s holds rows [%llu, %llu), rank %d owns [%lld, %lld)", cfg.shard[l].c_str(),
              (unsigned long long)h[2], (unsigned long long)h[3], cfg.rank, (long long)sp.lo[l][cfg.rank],
              (long long)sp.lo[l][cfg.rank + 1]);
        struct stat fst;
        if (fstat(fd, &fst) != 0) die("engram: %s: fstat: %s", cfg.shard[l].c_str(), strerror(errno));
        if (!S_ISREG(fst.st_mode)) die("engram: %s is not a regular file", cfg.shard[l].c_str());
        const uint64_t need_bytes = 4096 + (h[3] - h[2]) * uint64_t(kRowBytes);
        if (fst.st_size < 0 || uint64_t(fst.st_size) < need_bytes)
          die("engram: %s: truncated shard (%lld bytes, needs at least %llu)", cfg.shard[l].c_str(),
              (long long)fst.st_size, (unsigned long long)need_bytes);
        src[l] = {int(fds.size()), -1, 4096, 0, h[2], h[3]};
        fds.push_back(fd);
      }
    } else {
      const dsw::Checkpoint ck = dsw::Checkpoint::open(cfg.checkpoint);
      two_part = true;
      std::vector<int> shard_file(ck.shards.size(), -1);
      std::vector<off_t> shard_size(ck.shards.size(), 0);
      auto file_of = [&](int shard) {
        if (shard_file[shard] < 0) {
          const int fd = open(ck.shards[shard].c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
          if (fd < 0) die("engram: open %s: %s", ck.shards[shard].c_str(), strerror(errno));
          struct stat fst;
          if (fstat(fd, &fst) != 0) die("engram: %s: fstat: %s", ck.shards[shard].c_str(), strerror(errno));
          if (!S_ISREG(fst.st_mode)) die("engram: %s is not a regular file", ck.shards[shard].c_str());
          shard_size[shard] = fst.st_size;
          shard_file[shard] = int(fds.size());
          fds.push_back(fd);
        }
        return shard_file[shard];
      };
      for (int l = 0; l < kLayers; l++) {
        const std::string pre = "layers." + std::to_string(m.layer_ids[l]) + ".engram.embed.";
        const dsw::SrcTensor& w = ck.at(pre + "weight");
        const dsw::SrcTensor& s = ck.at(pre + "scale");
        if (int64_t(w.shape[0]) != m.num_embeddings[l] || w.shape[1] != uint64_t(kWeightBytes) ||
            s.shape[1] != uint64_t(kRowBytes - kWeightBytes))
          die("engram: checkpoint table shapes do not match");
        const int wf = file_of(w.shard), sf = file_of(s.shard);
        const uint64_t wneed = w.offset + uint64_t(m.num_embeddings[l]) * kWeightBytes;
        const uint64_t sneed = s.offset + uint64_t(m.num_embeddings[l]) * (kRowBytes - kWeightBytes);
        if (shard_size[w.shard] < 0 || uint64_t(shard_size[w.shard]) < wneed || shard_size[s.shard] < 0 ||
            uint64_t(shard_size[s.shard]) < sneed)
          die("engram: checkpoint shard truncated for layer %d", m.layer_ids[l]);
        src[l] = {wf, sf, w.offset, s.offset, 0, uint64_t(m.num_embeddings[l])};
      }
    }
  }

  // ---- control thread side ----
  void submit(const Request& r) {
    if (r.bucket_q < 0) die("engram: bad bucket_q %d", r.bucket_q);
    if (r.bucket_q > 0 && (cfg.rank < 0 || r.bucket_stride < kRowBytes))
      die("engram: bad bucket request (rank=%d, bucket_q=%d, stride=%zu)", cfg.rank, r.bucket_q, r.bucket_stride);
    const uint32_t t = q_tail.load(std::memory_order_relaxed);
    while (t - q_head.load(std::memory_order_acquire) >= kQ) {
    }
    Active& a = q[t % kQ];
    a.r = r;
    a.p = a.c = 0;
    a.k = a.pending = 0;
    std::memset(a.k_d, 0, sizeof(a.k_d));
    a.scanned = a.complete = false;
    q_tail.store(t + 1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst)) wake();
  }
  void prefetch(int layer, const uint32_t* ids, int n_pos) {
    if (layer < 0 || layer >= kLayers || !ids || n_pos <= 0 || !cache.slots()) return;
    uint32_t t = pf_tail.load(std::memory_order_relaxed);
    const uint32_t h = pf_head.load(std::memory_order_acquire);
    uint64_t pushed = 0;
    for (int p = 0; p < n_pos; ++p) {
      const uint32_t* row_ids = ids + (size_t(p) * kLayers + layer) * kCols;
      for (int c = 0; c < kCols; ++c) {
        const uint32_t row = row_ids[c];
        if (cfg.rank >= 0 && sp.owner(layer, row) != cfg.rank) continue;
        if (t - h >= kPfQ) goto pf_done;
        pf_q[t & (kPfQ - 1)] = key_of(layer, row);
        ++t;
        ++pushed;
      }
    }
  pf_done:
    if (pushed) {
      st_pf_sub.fetch_add(pushed, std::memory_order_relaxed);
      pf_tail.store(t, std::memory_order_seq_cst);
      if (sleeping.load(std::memory_order_seq_cst)) wake();
    }
  }
  void wake() {
    futex_word.fetch_add(1, std::memory_order_seq_cst);
    syscall(SYS_futex, &futex_word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  void refresh_s3_stats() {
    if (!cache.use_s3fifo) return;
    st_s3_prom.store(cache.promotions(), std::memory_order_relaxed);
    st_s3_ghost.store(cache.ghost_hits(), std::memory_order_relaxed);
    st_s3_pin.store(cache.pinned_slots(), std::memory_order_relaxed);
  }

  // ---- worker ----
  void complete(Active& a) {
    a.complete = true;
    st_requests.fetch_add(1, std::memory_order_relaxed);
    a.r.done->store(a.r.seq, std::memory_order_release);
  }

  // Resolves the cells of requests in order until resources run out. Returns true on progress.
  // Yields after a batch of qd new misses (and at request boundaries) so issue()/submit() start
  // NVMe reads immediately instead of waiting for every layer's request to be scanned.
  bool scan() {
    if (pend_cnt >= uint32_t(qd) * 2) return false;
    bool did = false;
    const uint32_t tail = q_tail.load(std::memory_order_acquire);
    const uint32_t batch = uint32_t(qd);
    uint32_t queued = 0;
    uint64_t lookups = 0, hits = 0, joined = 0;
    while (q_scan != tail) {
      Active& a = q[q_scan % kQ];
      if (!two_part && n_rings > 1 && a.r.n_pos >= bulk_min_pos && a.p == 0 && a.c == 0 && !a.scanned) break;
      const Request& r = a.r;
      bool blocked = false, yield = false;
      for (; a.p < r.n_pos && !blocked && !yield; a.p++, a.c = 0) {
        const uint32_t* ids = r.ids + (size_t(a.p) * kLayers + r.layer) * kCols;
        for (; a.c < kCols; a.c++) {
          const uint32_t row = ids[a.c];
          uint8_t* dest;
          if (cfg.rank >= 0) {
            if (sp.owner(r.layer, row) != cfg.rank) continue;
            if (r.bucket_q > 0) {
              int d = a.p / r.bucket_q;
              if (d >= kWorld) d = kWorld - 1;
              if (size_t(a.k_d[d] + 1) * kRowBytes > r.bucket_stride)
                die("engram: bucket %d overflow (%u rows > stride %zu)", d, a.k_d[d] + 1, r.bucket_stride);
              dest = r.out + size_t(d) * r.bucket_stride + size_t(a.k_d[d]) * kRowBytes;
            } else {
              dest = r.out + size_t(a.k) * kRowBytes;
            }
          } else {
            dest = r.out + (size_t(a.p) * kCols + a.c) * kRowBytes;
          }
          const uint64_t key = key_of(r.layer, row);
          if (const uint8_t* hit = cache.find(key)) {
            std::memcpy(dest, hit, kRowBytes);
            hits++;
          } else {
            if (free_waiters.empty()) {
              blocked = true;
              break;
            }
            uint32_t mi = inflight.find(key, [this](uint32_t i) { return misses[i].key; });
            if (mi == kNone) {
              if (free_misses.empty()) {
                blocked = true;
                break;
              }
              mi = free_misses.back();
              free_misses.pop_back();
              Miss& m = misses[mi];
              m.key = key;
              m.waiters = kNone;
              m.next = kNone;
              m.prev = kNone;
              m.in_pf_pend = 0;
              m.is_demand = 1;
              inflight.insert(key, mi);
              push_pend(mi);
              ++queued;
            } else {
              if (misses[mi].in_pf_pend) {
                // O(1) demand promotion: unlink from pf_pend immediately so earlier prefetches cannot head-of-line block
                unlink_pf_pend(mi);
                ++pf_promoted;
                misses[mi].is_demand = 1;
                push_pend(mi);
              } else if (!misses[mi].is_demand) {
                misses[mi].is_demand = 1;
                ++n_demand_inflight;
              }
              joined++;
            }
            const uint32_t wi = free_waiters.back();
            free_waiters.pop_back();
            waiters[wi] = {dest, q_scan, misses[mi].waiters};
            misses[mi].waiters = wi;
            a.pending++;
          }
          lookups++;
          if (cfg.rank >= 0 && r.bucket_q > 0) {
            int d = a.p / r.bucket_q;
            if (d >= kWorld) d = kWorld - 1;
            ++a.k_d[d];
          }
          a.k++;
          did = true;
          if (queued >= batch || pend_cnt >= uint32_t(qd) * 2) {
            ++a.c;
            yield = true;
            break;
          }
        }
        if (blocked || yield) break;
      }
      if (blocked || yield) break;
      a.scanned = true;
      did = true;
      if (a.pending == 0) {
        if (lookups) st_lookups.fetch_add(lookups, std::memory_order_relaxed);
        if (hits) st_hits.fetch_add(hits, std::memory_order_relaxed);
        if (joined) st_joined.fetch_add(joined, std::memory_order_relaxed);
        lookups = hits = joined = 0;
        refresh_s3_stats();
        complete(a);
      }
      q_scan++;
      if (q_scan != tail) break;  // finish this request, then let issue()/submit() run
    }
    if (lookups) st_lookups.fetch_add(lookups, std::memory_order_relaxed);
    if (hits) st_hits.fetch_add(hits, std::memory_order_relaxed);
    if (joined) st_joined.fetch_add(joined, std::memory_order_relaxed);
    refresh_s3_stats();
    retire();
    return did;
  }

  void retire() {
    uint32_t h = q_head.load(std::memory_order_relaxed);
    while (h != q_scan && q[h % kQ].complete) h++;
    q_head.store(h, std::memory_order_release);
  }

  // Drains lookahead prefetch keys into pf_pend ONLY when no unscanned demand requests wait.
  bool scan_prefetch() {
    if (q_scan != q_tail.load(std::memory_order_acquire)) return false;
    const uint32_t tail = pf_tail.load(std::memory_order_acquire);
    uint32_t h = pf_head.load(std::memory_order_relaxed);
    if (h == tail) return false;
    const uint32_t max_pf_pend = uint32_t(qd) * 2;
    if (pf_pend_cnt >= max_pf_pend || free_misses.size() <= 256) return false;
    bool did = false;
    uint64_t hits = 0, dedup = 0;
    for (int step = 0; step < 256 && h != tail && pf_pend_cnt < max_pf_pend && free_misses.size() > 256; ++step) {
      const uint64_t key = pf_q[h & (kPfQ - 1)];
      ++h;
      did = true;
      if (cache.find(key)) { ++hits; continue; }
      if (inflight.find(key, [this](uint32_t i) { return misses[i].key; }) != kNone) { ++dedup; continue; }
      const uint32_t mi = free_misses.back();
      free_misses.pop_back();
      Miss& m = misses[mi];
      m.key = key;
      m.waiters = kNone;
      m.next = kNone;
      m.prev = pf_pend_tail;
      m.in_pf_pend = 1;
      m.is_demand = 0;
      inflight.insert(key, mi);
      if (pf_pend_tail == kNone) pf_pend_head = mi;
      else misses[pf_pend_tail].next = mi;
      pf_pend_tail = mi;
      ++pf_pend_cnt;
    }
    pf_head.store(h, std::memory_order_release);
    if (hits) st_pf_hits.fetch_add(hits, std::memory_order_relaxed);
    if (dedup) st_pf_dedup.fetch_add(dedup, std::memory_order_relaxed);
    refresh_s3_stats();
    return did;
  }

  // Re-issues transiently failed / short part reads without popping a new slot.
  bool issue_retries() {
    bool did = false;
    while (!retry_q.empty() && ring->sq_free() >= 1) {
      const Retry r = retry_q.back();
      retry_q.pop_back();
      Slot& s = slots[r.si];
      io_uring_sqe* q = ring->sqe();
      if (!q) {
        retry_q.push_back(r);
        break;
      }
      uint8_t* buf = bounce + size_t(r.si) * 2 * kWin + size_t(r.idx) * kWin;
      ring->prep_read_fixed(q, s.part_file[r.idx], buf, s.part_len[r.idx], s.part_off[r.idx], 0,
                            (uint64_t(r.si) << 1) | unsigned(r.idx));
      unseen++;
      did = true;
    }
    return did;
  }

  // Starts reads for pending misses while slots are free (strict demand priority over prefetch).
  bool issue() {
    bool did = false;
    const size_t reserve = qd <= 1 ? 0 : std::min<size_t>(16, std::max<size_t>(1, size_t(qd) / 4));
    while (!free_slots.empty()) {
      if (ring->sq_free() < (two_part ? 2u : 1u)) break;
      uint32_t mi = kNone;
      if (pend_head != kNone) {
        mi = pend_head;
        pend_head = misses[mi].next;
        if (pend_head == kNone) pend_tail = kNone;
        --pend_cnt;
        misses[mi].next = kNone;
        if (misses[mi].is_demand) ++n_demand_inflight;
      } else if (pf_pend_head != kNone && free_slots.size() > reserve) {
        mi = pf_pend_head;
        unlink_pf_pend(mi);
        st_pf_issued.fetch_add(1, std::memory_order_relaxed);
      } else {
        break;
      }
      const uint32_t si = free_slots.back();
      free_slots.pop_back();
      Slot& s = slots[si];
      s.miss = mi;
      s.retries = 0;
      const int layer = int(misses[mi].key >> 32);
      const uint64_t row = misses[mi].key & 0xffffffffu;
      const Src& sr = src[layer];
      uint8_t* buf = bounce + size_t(si) * 2 * kWin;
      auto part = [&](int idx, int file, uint64_t off, unsigned len) {
        const uint64_t a = off & ~uint64_t(511), e = (off + len + 511) & ~uint64_t(511);
        io_uring_sqe* q = ring->sqe();
        if (!q) die("engram: submission ring full");
        const unsigned rlen = unsigned(e - a);
        s.part_file[idx] = file;
        s.part_off[idx] = a;
        s.part_len[idx] = rlen;
        ring->prep_read_fixed(q, file, buf + idx * kWin, rlen, a, 0, (uint64_t(si) << 1) | unsigned(idx));
        unseen++;
        s.rec_off[idx] = uint16_t(off - a);
        s.need[idx] = uint16_t(off - a + len);
        st_bytes.fetch_add(e - a, std::memory_order_relaxed);
      };
      if (!two_part) {
        part(0, sr.file, sr.base + (row - sr.lo) * kRowBytes, kRowBytes);
        s.parts_left = 1;
      } else {
        part(0, sr.file, sr.base + row * kWeightBytes, kWeightBytes);
        part(1, sr.sfile, sr.sbase + row * (kRowBytes - kWeightBytes), kRowBytes - kWeightBytes);
        s.parts_left = 2;
      }
      n_inflight_reads++;
      st_reads.fetch_add(1, std::memory_order_relaxed);
      did = true;
    }
    if (!did) return false;
    // With nothing more to issue, round the reads outstanding up to a multiple of read_batch, so the
    // last completion trips the SSD's interrupt threshold instead of its timer. While misses are
    // still pending (deep prefill queues) completions keep coming and no padding is needed.
    if (cfg.read_batch > 1 && n_demand_inflight > 0 && pend_head == kNone)
      while (unseen % unsigned(cfg.read_batch) && discard_read(kPad)) st_pads.fetch_add(1, std::memory_order_relaxed);
    last_io = now_ns();
    return true;
  }

  // One 512-byte read of a random record window of layer 1's source, into a scratch window and
  // discarded on completion. Returns false if the submission ring is full.
  bool discard_read(uint64_t tag) {
    ka_rnd ^= ka_rnd << 13;
    ka_rnd ^= ka_rnd >> 7;
    ka_rnd ^= ka_rnd << 17;
    const Src& sr = src[0];
    if (sr.hi < sr.lo || sr.hi - sr.lo <= 2) return false;
    const uint64_t rows = (sr.hi - sr.lo) - 2;  // keep the window inside the table
    const uint64_t off = two_part ? sr.base + (ka_rnd % rows) * kWeightBytes : sr.base + (ka_rnd % rows) * kRowBytes;
    io_uring_sqe* q = ring->sqe();
    if (!q) return false;
    ring->prep_read_fixed(q, sr.file, bounce + size_t(qd) * 2 * kWin, 512, off & ~uint64_t(511), 0, tag);
    unseen++;
    return true;
  }
  void keepalive() {
    if (!discard_read(kKeepAlive)) return;
    ka_inflight = true;
    last_io = now_ns();
  }

  // Handles completed reads. Returns true if any of the store's own reads completed.
  bool reap() {
    const unsigned n = ring->cq_ready();
    if (!n) return false;
    bool did = false;
    for (unsigned i = 0; i < n; i++) {
      const io_uring_cqe& c = ring->cqe(i);
      if (c.user_data & kDiscard) {
        if (c.user_data == kKeepAlive) ka_inflight = false;
        continue;
      }
      did = true;
      const uint32_t si = uint32_t(c.user_data >> 1);
      const unsigned idx = unsigned(c.user_data & 1);
      Slot& s = slots[si];
      if (c.res < 0) {
        const int err = -c.res;
        if (err == EINTR || err == EAGAIN) {
          if (++s.retries > kMaxReadRetries)
            die("engram: read failed after %u retries: %s", unsigned(s.retries) - 1, strerror(err));
          retry_q.push_back(Retry{si, uint8_t(idx)});
          continue;
        }
        die("engram: read returned %d, needed %u", c.res, unsigned(s.need[idx]));
      }
      if (c.res == 0) die("engram: read returned 0, needed %u", unsigned(s.need[idx]));
      if (c.res < int(s.need[idx])) {
        if (++s.retries > kMaxReadRetries)
          die("engram: short read returned %d, needed %u after %u retries", c.res, unsigned(s.need[idx]),
              unsigned(s.retries) - 1);
        retry_q.push_back(Retry{si, uint8_t(idx)});
        continue;
      }
      if (--s.parts_left == 0) finish(si);
    }
    ring->cq_advance(n);
    unseen -= n;
    return did;
  }

  void finish(uint32_t si) {
    Slot& s = slots[si];
    const uint8_t* buf = bounce + size_t(si) * 2 * kWin;
    uint8_t tmp[kRowBytes];
    const uint8_t* rec = buf + s.rec_off[0];
    if (two_part) {
      std::memcpy(tmp, buf + s.rec_off[0], kWeightBytes);
      std::memcpy(tmp + kWeightBytes, buf + kWin + s.rec_off[1], kRowBytes - kWeightBytes);
      rec = tmp;
    }
    Miss& m = misses[s.miss];
    if (cache.insert(m.key, rec)) st_evictions.fetch_add(1, std::memory_order_relaxed);
    refresh_s3_stats();
    for (uint32_t wi = m.waiters; wi != kNone;) {
      const Waiter w = waiters[wi];
      std::memcpy(w.dest, rec, kRowBytes);
      Active& a = q[w.req % kQ];
      if (--a.pending == 0 && a.scanned) complete(a);
      free_waiters.push_back(wi);
      wi = w.next;
    }
    if (m.is_demand) {
      m.is_demand = 0;
      --n_demand_inflight;
    }
    inflight.erase(m.key, [this](uint32_t i) { return misses[i].key; });
    m.key = kNoKey;
    free_misses.push_back(s.miss);
    s.miss = kNone;
    free_slots.push_back(si);
    n_inflight_reads--;
    retire();
  }

  // ---- bulk multi-ring sorted + gap-coalesced path ----
  void init_bulk_rings(int want) {
    int created = 0;
    const size_t slab_bytes = size_t(kBulkSlots) * kBulkMaxSpan;
    for (int i = 0; i < want; ++i) {
      const int have_rings = std::max(1, created);
      std::unique_ptr<Uring> u = Uring::create_optional(512);
      if (!u) {
        std::fprintf(stderr, "engram: bulk ring %d setup failed: %s; using %d ring(s)\n", i, strerror(errno),
                     have_rings);
        break;
      }
      if (!u->try_register_files(fds.data(), unsigned(fds.size()))) {
        const int e = errno;
        std::fprintf(stderr, "engram: bulk ring %d register files failed: %s; using %d ring(s)\n", i, strerror(e),
                     have_rings);
        break;
      }
      uint8_t* slab =
          static_cast<uint8_t*>(mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      if (slab == MAP_FAILED) {
        const int e = errno;
        std::fprintf(stderr, "engram: bulk ring %d mmap %zu bytes failed: %s; using %d ring(s)\n", i, slab_bytes,
                     strerror(e), have_rings);
        break;
      }
      std::memset(slab, 0, slab_bytes);
      iovec iov{slab, slab_bytes};
      if (!u->try_register_buffers(&iov, 1)) {
        const int e = errno;
        std::fprintf(stderr, "engram: bulk ring %d register buffers failed: %s; using %d ring(s)\n", i, strerror(e),
                     have_rings);
        munmap(slab, slab_bytes);
        break;
      }
      BulkRing& br = bulk_rings[i];
      br.ring = std::move(u);
      br.slab = slab;
      br.slab_bytes = slab_bytes;
      br.futex.store(0, std::memory_order_relaxed);
      br.work_gen.store(0, std::memory_order_relaxed);
      br.done_gen.store(0, std::memory_order_relaxed);
      br.done_futex.store(0, std::memory_order_relaxed);
      br.stop.store(false, std::memory_order_relaxed);
      created = i + 1;
    }
    if (created <= 1) {
      for (int i = 0; i < created; ++i) {
        bulk_rings[i].ring.reset();
        if (bulk_rings[i].slab) {
          munmap(bulk_rings[i].slab, bulk_rings[i].slab_bytes);
          bulk_rings[i].slab = nullptr;
          bulk_rings[i].slab_bytes = 0;
        }
      }
      n_rings = 1;
      return;
    }
    n_rings = created;
    bulk_hist.assign(65536, 0);
    for (int i = 1; i < n_rings; ++i)
      bulk_rings[i].thread = std::thread([this, i] { bulk_helper_loop(i); });
  }

  void bulk_helper_loop(int idx) {
    BulkRing& br = bulk_rings[idx];
    uint32_t seen = 0;
    for (;;) {
      uint32_t g;
      while ((g = br.work_gen.load(std::memory_order_acquire)) == seen) {
        if (br.stop.load(std::memory_order_acquire)) return;
        const uint32_t v = br.futex.load(std::memory_order_seq_cst);
        if (br.work_gen.load(std::memory_order_acquire) != seen) continue;
        if (br.stop.load(std::memory_order_acquire)) return;
        syscall(SYS_futex, &br.futex, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
      }
      seen = g;
      br.execute_range(*br.job_spans, *br.job_misses, *br.job_waiters, br.job_lo, br.job_hi);
      br.done_gen.store(seen, std::memory_order_release);
      br.done_futex.fetch_add(1, std::memory_order_seq_cst);
      syscall(SYS_futex, &br.done_futex, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    }
  }

  void wait_bulk_done(int idx, uint32_t gen) {
    BulkRing& br = bulk_rings[idx];
    for (int spin = 0; spin < 10000; ++spin) {
      if (br.done_gen.load(std::memory_order_acquire) == gen) return;
    }
    for (;;) {
      if (br.done_gen.load(std::memory_order_acquire) == gen) return;
      const uint32_t v = br.done_futex.load(std::memory_order_seq_cst);
      if (br.done_gen.load(std::memory_order_acquire) == gen) return;
      syscall(SYS_futex, &br.done_futex, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
    }
  }

  void stop_bulk_helpers() {
    for (int i = 1; i < n_rings; ++i) {
      BulkRing& br = bulk_rings[i];
      br.stop.store(true, std::memory_order_release);
      br.futex.fetch_add(1, std::memory_order_seq_cst);
      syscall(SYS_futex, &br.futex, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    }
    for (int i = 1; i < n_rings; ++i) {
      if (bulk_rings[i].thread.joinable()) bulk_rings[i].thread.join();
    }
  }

  void bulk_dedup_reset(size_t min_entries) {
    for (uint32_t s : bulk_dedup_touched) bulk_dedup_keys[s] = kRowEmpty;
    bulk_dedup_touched.clear();
    if (!bulk_dedup_keys.empty() && bulk_dedup_keys.size() >= min_entries) return;
    size_t n = 1024;
    while (n < min_entries) n <<= 1;
    bulk_dedup_keys.assign(n, kRowEmpty);
    bulk_dedup_vals.assign(n, 0);
    bulk_dedup_mask = n - 1;
  }

  void bulk_dedup_rehash(size_t n) {
    bulk_dedup_keys.assign(n, kRowEmpty);
    bulk_dedup_vals.assign(n, 0);
    bulk_dedup_mask = n - 1;
    bulk_dedup_touched.clear();
    for (size_t i = 0; i < bulk_misses.size(); ++i) {
      const uint32_t row = bulk_misses[i].row;
      size_t h = mix64(row) & bulk_dedup_mask;
      while (bulk_dedup_keys[h] != kRowEmpty) h = (h + 1) & bulk_dedup_mask;
      bulk_dedup_keys[h] = row;
      bulk_dedup_vals[h] = uint32_t(i);
      bulk_dedup_touched.push_back(uint32_t(h));
    }
  }

  // Two-pass 16-bit LSD radix sort of bulk_misses by row (same layer, so also by file_off).
  void sort_bulk_misses() {
    const size_t n = bulk_misses.size();
    if (n <= 1) return;
    if (bulk_misses_tmp.size() < n) bulk_misses_tmp.resize(n);
    if (bulk_hist.size() < 65536) bulk_hist.assign(65536, 0);
    uint32_t* hist = bulk_hist.data();
    std::memset(hist, 0, 65536 * sizeof(uint32_t));
    for (size_t i = 0; i < n; ++i) hist[bulk_misses[i].row & 0xffffu]++;
    uint32_t sum = 0;
    for (size_t i = 0; i < 65536; ++i) {
      const uint32_t c = hist[i];
      hist[i] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; ++i) {
      const BulkMiss& m = bulk_misses[i];
      bulk_misses_tmp[hist[m.row & 0xffffu]++] = m;
    }
    std::memset(hist, 0, 65536 * sizeof(uint32_t));
    for (size_t i = 0; i < n; ++i) hist[bulk_misses_tmp[i].row >> 16]++;
    sum = 0;
    for (size_t i = 0; i < 65536; ++i) {
      const uint32_t c = hist[i];
      hist[i] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; ++i) {
      const BulkMiss& m = bulk_misses_tmp[i];
      bulk_misses[hist[m.row >> 16]++] = m;
    }
  }

  void run_bulk_request(Active& a) {
    // Discard unissued low-priority prefetch misses so they never head-of-line block demand prefill.
    while (pf_pend_head != kNone) {
      const uint32_t mi = pf_pend_head;
      unlink_pf_pend(mi);
      inflight.erase(misses[mi].key, [this](uint32_t i) { return misses[i].key; });
      misses[mi].key = kNoKey;
      free_misses.push_back(mi);
    }
    // Drain any single-ring in-flight / demand work so cache and inflight hold no pending reads.
    while (n_inflight_reads > 0 || !retry_q.empty() || pend_head != kNone) {
      bool progress = reap();
      if (issue_retries()) progress = true;
      if (issue()) progress = true;
      if (ring->sq_pending()) {
        ring->submit(n_inflight_reads ? 1 : 0);
        progress = true;
      } else if (n_inflight_reads > 0) {
        ring->submit(1);
        progress = true;
      }
      if (reap()) progress = true;
      if (!progress) {
        ring->poll();
        if (!reap()) sched_yield();
      }
    }

    const Request& r = a.r;
    const int layer = r.layer;
    const Src& sr = src[layer];
    bulk_misses.clear();
    bulk_waiters.clear();
    bulk_spans.clear();
    const size_t expected_cells = size_t(r.n_pos) * kCols;
    bulk_dedup_reset(expected_cells * 2);
    uint64_t lookups = 0, hits = 0, joined = 0;

    for (a.p = 0; a.p < r.n_pos; ++a.p) {
      const uint32_t* ids = r.ids + (size_t(a.p) * kLayers + layer) * kCols;
      for (a.c = 0; a.c < kCols; ++a.c) {
        const uint32_t row = ids[a.c];
        uint8_t* dest;
        if (cfg.rank >= 0) {
          if (sp.owner(layer, row) != cfg.rank) continue;
          if (r.bucket_q > 0) {
            int d = a.p / r.bucket_q;
            if (d >= kWorld) d = kWorld - 1;
            if (size_t(a.k_d[d] + 1) * kRowBytes > r.bucket_stride)
              die("engram: bucket %d overflow (%u rows > stride %zu)", d, a.k_d[d] + 1, r.bucket_stride);
            dest = r.out + size_t(d) * r.bucket_stride + size_t(a.k_d[d]) * kRowBytes;
          } else {
            dest = r.out + size_t(a.k) * kRowBytes;
          }
        } else {
          dest = r.out + (size_t(a.p) * kCols + a.c) * kRowBytes;
        }
        const uint64_t key = key_of(layer, row);
        if (const uint8_t* hit = cache.find(key)) {
          std::memcpy(dest, hit, kRowBytes);
          ++hits;
        } else {
          if (bulk_misses.size() * 2 >= bulk_dedup_keys.size()) {
            const size_t n = bulk_dedup_keys.empty() ? 1024 : bulk_dedup_keys.size() * 2;
            bulk_dedup_rehash(n);
          }
          size_t h = mix64(row) & bulk_dedup_mask;
          for (;;) {
            const uint32_t k = bulk_dedup_keys[h];
            if (k == kRowEmpty) {
              if (row < sr.lo || row >= sr.hi)
                die("engram: row %u out of source range %llu .. %llu", row, (unsigned long long)sr.lo,
                    (unsigned long long)sr.hi);
              const uint32_t mi = uint32_t(bulk_misses.size());
              const uint64_t file_off = sr.base + (uint64_t(row) - sr.lo) * kRowBytes;
              const uint32_t wi = uint32_t(bulk_waiters.size());
              bulk_waiters.push_back(BulkWaiter{dest, kNone});
              bulk_misses.push_back(BulkMiss{row, file_off, wi});
              bulk_dedup_keys[h] = row;
              bulk_dedup_vals[h] = mi;
              bulk_dedup_touched.push_back(uint32_t(h));
              break;
            }
            if (k == row) {
              const uint32_t mi = bulk_dedup_vals[h];
              const uint32_t wi = uint32_t(bulk_waiters.size());
              bulk_waiters.push_back(BulkWaiter{dest, bulk_misses[mi].first_waiter});
              bulk_misses[mi].first_waiter = wi;
              ++joined;
              break;
            }
            h = (h + 1) & bulk_dedup_mask;
          }
        }
        ++lookups;
        if (cfg.rank >= 0 && r.bucket_q > 0) {
          int d = a.p / r.bucket_q;
          if (d >= kWorld) d = kWorld - 1;
          ++a.k_d[d];
        }
        ++a.k;
      }
    }

    if (bulk_misses.empty()) {
      st_lookups.fetch_add(lookups, std::memory_order_relaxed);
      st_hits.fetch_add(hits, std::memory_order_relaxed);
      st_joined.fetch_add(joined, std::memory_order_relaxed);
      refresh_s3_stats();
      a.scanned = true;
      complete(a);
      ++q_scan;
      retire();
      return;
    }

    sort_bulk_misses();
    const uint64_t gap = uint64_t(coal_gap);
    const size_t nm = bulk_misses.size();
    size_t i = 0;
    while (i < nm) {
      const uint64_t cur_a = bulk_misses[i].file_off & ~uint64_t(511);
      uint64_t cur_e = (bulk_misses[i].file_off + kRowBytes + 511ull) & ~uint64_t(511);
      size_t j = i + 1;
      while (j < nm) {
        const uint64_t off = bulk_misses[j].file_off;
        const uint64_t a1 = off & ~uint64_t(511);
        const uint64_t e1 = (off + kRowBytes + 511ull) & ~uint64_t(511);
        if (a1 > cur_e + gap || (e1 - cur_a) > uint64_t(kBulkMaxSpan)) break;
        if (e1 > cur_e) cur_e = e1;
        ++j;
      }
      const uint64_t need = bulk_misses[j - 1].file_off + kRowBytes - cur_a;
      bulk_spans.push_back(BulkSpan{sr.file, cur_a, uint32_t(cur_e - cur_a), uint32_t(need), uint32_t(i), uint32_t(j)});
      i = j;
    }

    const int active = std::min<int>(n_rings, std::max<int>(1, int(bulk_spans.size() / 32)));
    if (++bulk_job_gen == 0) bulk_job_gen = 1;  // zero is never a valid bulk_job_gen
    const uint32_t gen = bulk_job_gen;
    for (int ri = 1; ri < active; ++ri) {
      const size_t lo = (bulk_spans.size() * size_t(ri)) / size_t(active);
      const size_t hi = (bulk_spans.size() * size_t(ri + 1)) / size_t(active);
      BulkRing& br = bulk_rings[ri];
      br.job_spans = &bulk_spans;
      br.job_misses = &bulk_misses;
      br.job_waiters = &bulk_waiters;
      br.job_lo = lo;
      br.job_hi = hi;
      br.work_gen.store(gen, std::memory_order_release);
      br.futex.fetch_add(1, std::memory_order_seq_cst);
      syscall(SYS_futex, &br.futex, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
    }
    const size_t hi0 = (bulk_spans.size() * size_t(1)) / size_t(active);
    bulk_rings[0].execute_range(bulk_spans, bulk_misses, bulk_waiters, 0, hi0);
    for (int ri = 1; ri < active; ++ri) wait_bulk_done(ri, gen);

    uint64_t evictions = 0;
    for (const BulkMiss& m : bulk_misses) {
      const uint8_t* rec = bulk_waiters[m.first_waiter].dest;
      if (cache.insert(key_of(layer, m.row), rec)) ++evictions;
    }
    refresh_s3_stats();
    uint64_t total_read_bytes = 0;
    for (const BulkSpan& s : bulk_spans) total_read_bytes += s.read_len;
    st_lookups.fetch_add(lookups, std::memory_order_relaxed);
    st_hits.fetch_add(hits, std::memory_order_relaxed);
    st_joined.fetch_add(joined, std::memory_order_relaxed);
    st_reads.fetch_add(bulk_spans.size(), std::memory_order_relaxed);
    st_bytes.fetch_add(total_read_bytes, std::memory_order_relaxed);
    st_evictions.fetch_add(evictions, std::memory_order_relaxed);
    last_io = now_ns();
    a.scanned = true;
    complete(a);
    ++q_scan;
    retire();
  }

  void run() {
    if (cfg.cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cfg.cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    const uint64_t spin_ns = resolve_engram_spin_ns(cfg.spin_us, std::getenv("DSGB10_ENGRAM_SPIN_US"));
    const int idle_ka_ms = cfg.idle_keepalive_ms >= 0
                               ? cfg.idle_keepalive_ms
                               : [] {
                                   const char* e = std::getenv("DSGB10_ENGRAM_IDLE_KA_MS");
                                   return (e && *e) ? std::atoi(e) : 50;
                                 }();
    uint64_t last = now_ns();
    last_io = last;
    for (;;) {
      bool did = false;
      if (reap()) did = true;
      bool bulk_ran = false;
      if (!two_part && n_rings > 1 && q_scan != q_tail.load(std::memory_order_acquire)) {
        Active& a = q[q_scan % kQ];
        if (a.r.n_pos >= bulk_min_pos && a.p == 0 && a.c == 0 && !a.scanned) {
          run_bulk_request(a);
          did = true;
          bulk_ran = true;
        }
      }
      if (!bulk_ran && pend_cnt < uint32_t(qd)) did |= scan();
      const bool retried = issue_retries();
      const bool issued = issue();
      if (issued || retried) did = true;
      if (issued || retried || ring->sq_pending()) {
        if (ring->submit() > 0) did = true;
      }
      if (reap()) did = true;
      if (!did && pend_cnt < uint32_t(qd) * 2) did |= scan();  // pre-fill pend while NVMe is busy
      if (!did && clear_state.load(std::memory_order_acquire) != 1) did = scan_prefetch();
      if (!did && ring->sq_pending()) {
        ring->poll();
        did = reap();
        if (stop.load(std::memory_order_relaxed)) break;
        if (!did) sched_yield();
      }
      if (did) {
        last = now_ns();
        continue;
      }
      if (stop.load(std::memory_order_relaxed)) break;
      if (clear_state.load(std::memory_order_acquire) == 1 && n_inflight_reads == 0 && pf_pend_head == kNone &&
          q_head.load(std::memory_order_relaxed) == q_tail.load(std::memory_order_acquire)) {
        pf_head.store(pf_tail.load(std::memory_order_acquire), std::memory_order_release);
        cache.clear();
        st_s3_prom.store(0, std::memory_order_relaxed);
        st_s3_ghost.store(0, std::memory_order_relaxed);
        st_s3_pin.store(0, std::memory_order_relaxed);
        clear_state.store(2, std::memory_order_release);
        continue;
      }
      const uint64_t t = now_ns();
      const uint64_t idle_ns = t > last ? (t - last) : 0;
      const uint64_t ka_ns = engram_keepalive_ns(idle_ns, cfg.keepalive_ms, idle_ka_ms);
      if (ka_ns && !ka_inflight && !n_inflight_reads && t - last_io >= ka_ns) {
        keepalive();
        ring->submit();
        continue;
      }
      if (idle_ns < spin_ns) continue;  // spin: lowest latency for the next request or completion
      if (n_inflight_reads || ring->sq_pending()) {
        ring->submit(n_inflight_reads ? 1 : 0);  // block until a read completes or flush pending SQEs
        continue;
      }
      // idle: sleep until submit() wakes us or the next keep-alive read is due
      timespec to, *top = nullptr;
      if (ka_ns) {
        const uint64_t due = last_io + ka_ns;
        const uint64_t rem = ka_inflight || due <= t ? 1000000 : due - t;
        to = {time_t(rem / 1000000000), long(rem % 1000000000)};
        top = &to;
      }
      const uint32_t v = futex_word.load(std::memory_order_seq_cst);
      sleeping.store(true, std::memory_order_seq_cst);
      if (q_tail.load(std::memory_order_seq_cst) == q_scan &&
          pf_tail.load(std::memory_order_seq_cst) == pf_head.load(std::memory_order_relaxed) &&
          !stop.load(std::memory_order_seq_cst) && clear_state.load(std::memory_order_seq_cst) != 1)
        syscall(SYS_futex, &futex_word, FUTEX_WAIT_PRIVATE, v, top, nullptr, 0);
      sleeping.store(false, std::memory_order_seq_cst);
      // `last` stays: a request that woke us counts as work on the next pass, a timeout does not
    }
  }
};

Store::Store(const StoreConfig& cfg, const HashMap& map) : impl_(std::make_unique<Impl>(cfg, map)) {}
void Store::Impl::BulkRing::execute_range(const std::vector<BulkSpan>& spans, const std::vector<BulkMiss>& misses,
                                          const std::vector<BulkWaiter>& waiters, size_t span_lo, size_t span_hi) {
  if (span_lo >= span_hi) return;
  uint32_t free_slots[kBulkSlots];
  int n_free = 0;
  for (int i = kBulkSlots - 1; i >= 0; --i) free_slots[n_free++] = uint32_t(i);
  uint32_t slot_span[kBulkSlots];
  uint8_t slot_retries[kBulkSlots];
  std::vector<uint32_t> retry_q;
  retry_q.reserve(kBulkSlots);
  size_t next_span = span_lo;
  uint32_t in_flight = 0;

  auto issue_all = [&]() -> bool {
    bool did = false;
    while (!retry_q.empty() && ring->sq_free() >= 1) {
      const uint32_t si = retry_q.back();
      retry_q.pop_back();
      const BulkSpan& sp = spans[slot_span[si]];
      io_uring_sqe* q = ring->sqe();
      if (!q) {
        retry_q.push_back(si);
        break;
      }
      ring->prep_read_fixed(q, sp.file, slab + size_t(si) * kBulkMaxSpan, sp.read_len, sp.file_off, 0, uint64_t(si));
      ++in_flight;
      did = true;
    }
    while (n_free > 0 && next_span < span_hi && ring->sq_free() >= 1) {
      const uint32_t si = free_slots[--n_free];
      const uint32_t sidx = uint32_t(next_span++);
      slot_span[si] = sidx;
      slot_retries[si] = 0;
      const BulkSpan& sp = spans[sidx];
      io_uring_sqe* q = ring->sqe();
      if (!q) {
        ++n_free;
        --next_span;
        break;
      }
      ring->prep_read_fixed(q, sp.file, slab + size_t(si) * kBulkMaxSpan, sp.read_len, sp.file_off, 0, uint64_t(si));
      ++in_flight;
      did = true;
    }
    return did;
  };

  while (next_span < span_hi || in_flight > 0 || !retry_q.empty()) {
    bool did = issue_all();
    if (ring->sq_pending()) {
      if (ring->submit(0) > 0) did = true;
    }
    const unsigned n = ring->cq_ready();
    if (n) {
      for (unsigned i = 0; i < n; ++i) {
        const io_uring_cqe& c = ring->cqe(i);
        const uint32_t si = uint32_t(c.user_data);
        const BulkSpan& sp = spans[slot_span[si]];
        if (c.res < 0) {
          const int err = -c.res;
          if (err == EINTR || err == EAGAIN) {
            if (++slot_retries[si] > kMaxReadRetries)
              die("engram: bulk read failed after %u retries: %s", unsigned(slot_retries[si]) - 1, strerror(err));
            retry_q.push_back(si);
            --in_flight;
            continue;
          }
          die("engram: bulk read returned %d, needed %u", c.res, unsigned(sp.need_bytes));
        }
        if (c.res == 0) die("engram: bulk read returned 0, needed %u", unsigned(sp.need_bytes));
        if (c.res < int(sp.need_bytes)) {
          if (++slot_retries[si] > kMaxReadRetries)
            die("engram: bulk short read returned %d, needed %u after %u retries", c.res, unsigned(sp.need_bytes),
                unsigned(slot_retries[si]) - 1);
          retry_q.push_back(si);
          --in_flight;
          continue;
        }
        const uint8_t* slot_buf = slab + size_t(si) * kBulkMaxSpan;
        for (uint32_t mi = sp.miss_lo; mi < sp.miss_hi; ++mi) {
          const BulkMiss& m = misses[mi];
          const uint8_t* rec = slot_buf + size_t(m.file_off - sp.file_off);
          for (uint32_t wi = m.first_waiter; wi != kNone; wi = waiters[wi].next)
            std::memcpy(waiters[wi].dest, rec, kRowBytes);
        }
        --in_flight;
        free_slots[n_free++] = si;
      }
      ring->cq_advance(n);
      did = true;
    }
    if (did) continue;
    if (in_flight > 0) {
      ring->submit(1);
      if (!ring->cq_ready()) ring->poll();
      continue;
    }
    if (retry_q.empty() && next_span >= span_hi) break;
    sched_yield();
  }
}

Store::~Store() = default;
void Store::submit(const Request& r) { impl_->submit(r); }
void Store::prefetch(int layer, const uint32_t* ids, int n_pos) { impl_->prefetch(layer, ids, n_pos); }
const Split& Store::split() const { return impl_->sp; }


std::string Store::debug_str() const {
  char buf[384];
  std::snprintf(buf, sizeof(buf),
                "engram: q=%u/%u/%u pf_q=%u/%u inflight=%u pend=%u pf_pend=%u pf_prom=%u free_slots=%zu free_miss=%zu sleep=%d rings=%d gap=%u",
                impl_->q_head.load(std::memory_order_relaxed), impl_->q_scan,
                impl_->q_tail.load(std::memory_order_relaxed),
                impl_->pf_head.load(std::memory_order_relaxed), impl_->pf_tail.load(std::memory_order_relaxed),
                impl_->n_inflight_reads, impl_->pend_cnt, impl_->pf_pend_cnt, impl_->pf_promoted,
                impl_->free_slots.size(), impl_->free_misses.size(), impl_->sleeping.load(std::memory_order_relaxed) ? 1 : 0,
                impl_->n_rings, unsigned(impl_->coal_gap));
  return std::string(buf);
}

StoreStats Store::stats() const {
  StoreStats s;
  s.requests = impl_->st_requests.load(std::memory_order_relaxed);
  s.lookups = impl_->st_lookups.load(std::memory_order_relaxed);
  s.hits = impl_->st_hits.load(std::memory_order_relaxed);
  s.joined = impl_->st_joined.load(std::memory_order_relaxed);
  s.reads = impl_->st_reads.load(std::memory_order_relaxed);
  s.read_bytes = impl_->st_bytes.load(std::memory_order_relaxed);
  s.evictions = impl_->st_evictions.load(std::memory_order_relaxed);
  s.pad_reads = impl_->st_pads.load(std::memory_order_relaxed);
  s.pf_submitted = impl_->st_pf_sub.load(std::memory_order_relaxed);
  s.pf_hits = impl_->st_pf_hits.load(std::memory_order_relaxed);
  s.pf_dedup = impl_->st_pf_dedup.load(std::memory_order_relaxed);
  s.pf_issued = impl_->st_pf_issued.load(std::memory_order_relaxed);
  s.s3_promotions = impl_->st_s3_prom.load(std::memory_order_relaxed);
  s.s3_ghost_hits = impl_->st_s3_ghost.load(std::memory_order_relaxed);
  s.s3_pinned_slots = impl_->st_s3_pin.load(std::memory_order_relaxed);
  return s;
}

size_t Store::lazy_cache_bytes() const { return impl_->cache.lazy_bytes(); }

HotCacheBudget clamp_engram_hot_cache_bytes(size_t requested_bytes, size_t mem_avail_bytes, size_t min_avail_bytes) {
  HotCacheBudget b{};
  b.requested_bytes = requested_bytes;
  b.avail_bytes = mem_avail_bytes;
  b.min_avail_bytes = min_avail_bytes;
  if (!requested_bytes) return b;
  size_t bytes = requested_bytes;
  if (mem_avail_bytes > 0) {
    if (mem_avail_bytes <= min_avail_bytes) {
      b.clamped_bytes = 0;
      return b;
    }
    // Worst-case S3-FIFO footprint per 264 B row: data (264 B) + keys/freq/queue/pinned/rings/ghost/
    // hash tables (worst-case pow2 doubling: ~56.6 B -> bounded conservatively by 60 B/slot -> 324 B total).
    const size_t headroom = mem_avail_bytes - min_avail_bytes;
    const size_t denom = size_t(kRowBytes + 60);
    const size_t max_data = (headroom / denom) * size_t(kRowBytes) +
                            ((headroom % denom) * size_t(kRowBytes)) / denom;
    if (bytes > max_data) bytes = max_data;
  }
  b.clamped_bytes = bytes;
  return b;
}

size_t engram_hot_cache_bytes(size_t requested_bytes, HotCacheBudget* budget) {
  constexpr size_t kDefaultHotBytes = size_t(1536) << 20;  // 1536 MiB/rank default when auto
  // Resolve explicit HOT_MIB override / auto default BEFORE any /proc/meminfo clamp, so a missing
  // /proc/meminfo (avail == 0) can never return ~size_t(0).
  size_t bytes = (requested_bytes == ~size_t(0)) ? kDefaultHotBytes : requested_bytes;
  if (const char* e = std::getenv("DSGB10_ENGRAM_HOT_MIB"); e && *e) {
    const long mib = std::atol(e);
    bytes = mib > 0 ? (size_t(mib) << 20) : 0;
  }
  size_t min_avail = size_t(6656) << 20;  // 6.5 GiB default RAM floor
  if (const char* m = std::getenv("DSGB10_ENGRAM_MIN_AVAIL_MIB"); m && *m) {
    const long mib = std::atol(m);
    min_avail = mib > 0 ? (size_t(mib) << 20) : 0;
  }
  // DSGB10_STORE_MIN_AVAIL_GIB is the RAM floor; DSGB10_KEEP_GIB is disk-tier only.
  if (const char* k = std::getenv("DSGB10_STORE_MIN_AVAIL_GIB"); k && *k) {
    const double gib = std::atof(k);
    if (gib > 0.0) {
      const size_t keep = (size_t)(gib * 1073741824.0);
      if (keep > min_avail) min_avail = keep;
    }
  }
  const HotCacheBudget b = clamp_engram_hot_cache_bytes(bytes, read_mem_available_bytes(), min_avail);
  if (budget) *budget = b;
  return b.clamped_bytes;
}

void Store::clear_cache() {
  impl_->clear_state.store(1, std::memory_order_seq_cst);
  impl_->wake();
  while (impl_->clear_state.load(std::memory_order_acquire) != 2) {
  }
  impl_->clear_state.store(0, std::memory_order_release);
}

}  // namespace engram
