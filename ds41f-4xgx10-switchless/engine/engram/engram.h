// Engram: the n-gram hash lookups at layers 1 and 14 (docs/engram.md).
//
// Every position hashes the 2-, 3- and 4-gram ending there into 24 rows per Engram layer
// (3 n-gram sizes x 8 heads). The rows live on NVMe in the kit's per-rank shards: rank r owns the
// rows [rows*r/4, rows*(r+1)/4) of each layer's table, as 264-byte records (256 e4m3 values and 8
// ue8m0 scales, one per 32). Each rank reads the rows it owns through io_uring, behind a hot-row
// cache, packs them in a fixed order, and the comm all-gather gives every rank all 24 rows.
#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace engram {

constexpr int kLayers = 2;               // Engram layers; model layers 1 and 14
constexpr int kMaxNgram = 4;             // n-grams of size 2..4
constexpr int kOrders = kMaxNgram - 1;
constexpr int kHeads = 8;
constexpr int kCols = kOrders * kHeads;  // rows per position per layer: order-major, then head
constexpr int kRowBytes = 264;           // 256 e4m3 + 8 ue8m0
constexpr int kWeightBytes = 256;
constexpr int kWorld = 4;

// ---- hashing --------------------------------------------------------------------------------

// The model constants hashing needs, from engram_hashmap.bin (engine/engram/py/make_hashmap_stdlib.py,
// or make_hashmap.py with the reference).
struct HashMap {
  int64_t n_tokens = 0, vocab = 0;
  int64_t pad = 0;  // compressed id that fills n-gram slots with no history
  int64_t layer_ids[kLayers] = {}, num_embeddings[kLayers] = {};
  int64_t mult[kLayers][kMaxNgram] = {};
  int64_t prime[kLayers][kOrders][kHeads] = {};
  int64_t offset[kLayers][kCols] = {};
  std::vector<int32_t> token_map;  // token id -> compressed id

  // Loads the file and checks the primes and offsets against its own recomputation.
  static HashMap load(const std::string& path);
};

// Row ids for positions [first, first + n) of a sequence whose raw token ids are tokens[0 ..
// first + n). Only tokens[first - 3 ..] are read. `live` may be null; a position with live == 0
// (an image span; never for text) blocks look-back, as in the reference; so does a negative token id
// (the engine's history marks image spans with -1, docs/vision.md).
// out: [n][kLayers][kCols], each id within its layer's table.
void hash_positions(const HashMap& m, const int32_t* tokens, const uint8_t* live, int64_t first, int n,
                    uint32_t* out);

// ---- who owns which rows --------------------------------------------------------------------

// The kit's split: rank r owns [rows*r/4, rows*(r+1)/4) of each layer's table.
struct Split {
  int64_t lo[kLayers][kWorld + 1] = {};
  static Split of(const HashMap& m);
  int owner(int layer, uint32_t row) const {
    int r = 0;
    while (r < kWorld - 1 && row >= lo[layer][r + 1]) r++;
    return r;
  }
};

// The hand-off to the all-gather, for one Engram layer of one step. Every rank builds the same map
// from the same row ids: cell (p, c) is record `index` of its owner's packed segment, and each
// rank's segment lists the cells it owns in (p, c) order. After the all-gather, the row of cell
// (p, c) is at seg[owner] + index * kRowBytes.
struct CellMap {
  int n_pos = 0;
  std::vector<uint8_t> owner;   // [n_pos * kCols]
  std::vector<uint32_t> index;  // [n_pos * kCols]
  uint32_t count[kWorld] = {};  // records in each rank's segment
  uint32_t count_a2a[kWorld][kWorld] = {};  // [owner][dst_rank]: records owned by `owner` needed by `dst_rank`
  int a2a_q = 0;                            // Q used by build_a2a (> 0 when built for A2A)
  void build(const Split& s, int layer, const uint32_t* ids, int n_pos);  // ids as hash_positions
  void build_a2a(const Split& s, int layer, const uint32_t* ids, int n_pos, int Q);

  // comm::allgather moves one size from every rank: the largest segment, rounded up to 16 bytes.
  // Each rank sends its count[rank] records followed by padding.
  size_t seg_bytes() const;
  // Where each cell's row lands in the gathered [seg_0 | seg_1 | seg_2 | seg_3]:
  // owner * seg_bytes() + index * kRowBytes. out: [n_pos * kCols], for the Engram kernel.
  void offsets(uint32_t* out) const;

  // Uniform per-peer byte stride for comm::alltoall_rows: max_{o,d}(count_a2a[o][d]) * kRowBytes
  // rounded up to 16 bytes (at least 16).
  size_t a2a_slot_bytes() const;
  // Byte offsets into the received [owner][a2a_slot_bytes()] buffer for dst_rank's positions
  // [r0, r0 + n). out: [n * kCols].
  void offsets_a2a(int dst_rank, int r0, int n, uint32_t* out) const;
};

// ---- the row store --------------------------------------------------------------------------

enum class Source {
  KitShard,    // the kit's packed per-rank shard: one read per row
  Checkpoint,  // the safetensors checkpoint itself: weight and scale are two reads (single box, checks)
};

struct StoreConfig {
  int rank = 0;                       // rows of this rank; -1 serves every row (single-box mode)
  Source source = Source::KitShard;
  std::string shard[kLayers];         // KitShard: engram-l1-r{rank}of4.bin, engram-l14-r{rank}of4.bin
  std::string checkpoint;             // Checkpoint: the checkpoint directory
  size_t cache_bytes = size_t(4) << 30;  // hot-row cache; 0 disables it
  int queue_depth = 128;              // reads in flight
  int spin_us = -2;                   // busy-poll duration after last work before sleeping;
                                      // -2: from DSGB10_ENGRAM_SPIN_US (default 200000 us = 200 ms);
                                      // -1: never sleeps; >= 0: explicit override (us)
  int keepalive_ms = 5;               // with no read for this long during active traffic (idle <= 5 s),
                                      // read one record anyway, so the SSD never idles into a slower state
                                      // (ESL01TBTLCZ: +50 us after ~10 ms; APST after 100 ms: 1.1 ms on the
                                      // ESL01TBTLCZ, 9.5 ms on the PM9C1a; after 2 s: 10-20 ms); 0: off
  int idle_keepalive_ms = -1;         // relaxed keep-alive interval (ms) after > 5 s idle;
                                      // -1: from DSGB10_ENGRAM_IDLE_KA_MS (default 50 ms, 10x fewer wakeups;
                                      // clamped >= keepalive_ms when > 0; 0: off while deeply idle)
  int read_batch = 1;                 // submit reads in multiples of this, padded with discarded reads:
                                      // 8 where the SSD coalesces interrupts (the Samsung PM9C1a signals
                                      // a completion once 8 are pending or after 200 us). The engine takes
                                      // it from the fleet file's RANK<r>_ENGRAM_READ_BATCH
  int cpu = -1;                       // pin the worker to this CPU (best: an otherwise idle X925 core)
};

// One Engram layer's rows for n_pos positions. The store fills the records it owns, packed in
// CellMap order (its all-gather segment), or, with rank -1, a full grid [n_pos][kCols][kRowBytes].
// `ids` and `out` must stay valid until done; `done` (any memory, e.g. pinned for the GPU or the
// proxy) is set to `seq` with release order once every record has landed.
struct Request {
  int layer = 0;
  const uint32_t* ids = nullptr;  // [n_pos][kLayers][kCols], as from hash_positions
  int n_pos = 0;
  uint8_t* out = nullptr;
  std::atomic<uint64_t>* done = nullptr;
  uint64_t seq = 0;
  int bucket_q = 0;          // > 0: pack owned cells into 4 dst-rank buckets (d = min(p / bucket_q, kWorld - 1))
  size_t bucket_stride = 0;  // byte stride between dst-rank buckets in `out` (from CellMap::a2a_slot_bytes())
};

struct StoreStats {
  uint64_t requests = 0, lookups = 0, hits = 0, joined = 0;  // joined: miss on a row already in flight
  uint64_t reads = 0, read_bytes = 0, evictions = 0;
  uint64_t pad_reads = 0;  // discarded reads that rounded a batch up to read_batch
  uint64_t pf_submitted = 0, pf_hits = 0, pf_dedup = 0, pf_issued = 0;
  uint64_t s3_promotions = 0, s3_ghost_hits = 0, s3_pinned_slots = 0;
};

struct HotCacheBudget {
  size_t requested_bytes = 0;
  size_t clamped_bytes = 0;
  size_t avail_bytes = 0;
  size_t min_avail_bytes = 0;
};

// Pure clamping helper: accounts for worst-case S3-FIFO metadata (~60 B/slot on 264 B rows) so
// MemAvailable after cache allocation remains >= min_avail_bytes (default 6656 MiB = 6.5 GiB).
HotCacheBudget clamp_engram_hot_cache_bytes(size_t requested_bytes, size_t mem_avail_bytes, size_t min_avail_bytes);

// Compute safe Engram hot-RAM cache budget honoring DSGB10_ENGRAM_HOT_MIB (default 1536 MiB when
// requested_bytes == ~size_t(0)), bounded by /proc/meminfo MemAvailable minus
// max(DSGB10_ENGRAM_MIN_AVAIL_MIB [default 6656], DSGB10_STORE_MIN_AVAIL_GIB).
// DSGB10_KEEP_GIB is a disk-tier (kept-session NVMe) setting and is deliberately NOT a RAM floor.
size_t engram_hot_cache_bytes(size_t requested_bytes, HotCacheBudget* budget = nullptr);

// Resolve Engram worker busy-spin duration (ns): explicit >= -1 wins (-1 = never sleep);
// -2 reads DSGB10_ENGRAM_SPIN_US (default 200000 us = 200 ms).
inline uint64_t resolve_engram_spin_ns(int cfg_spin_us, const char* env_spin_us = nullptr) {
  int v = cfg_spin_us;
  if (v == -2) v = (env_spin_us && *env_spin_us) ? std::atoi(env_spin_us) : 200000;
  return v < 0 ? ~uint64_t(0) : uint64_t(v) * 1000ull;
}

// Progressive Engram NVMe keep-alive interval (ns): active_ka_ms while idle <= 5 s,
// relaxed to idle_ka_ms (or DSGB10_ENGRAM_IDLE_KA_MS, default 50 ms) after > 5 s idle; 0 stays off.
inline uint64_t engram_keepalive_ns(uint64_t idle_ns, int active_ka_ms, int idle_ka_ms,
                                    const char* env_idle_ka_ms = nullptr) {
  if (active_ka_ms <= 0) return 0;
  if (idle_ns <= 5000000000ull) return uint64_t(active_ka_ms) * 1000000ull;
  int idle_ms = idle_ka_ms;
  if (idle_ms < 0) idle_ms = (env_idle_ka_ms && *env_idle_ka_ms) ? std::atoi(env_idle_ka_ms) : 50;
  if (idle_ms <= 0) return 0;
  if (idle_ms < active_ka_ms) idle_ms = active_ka_ms;
  return uint64_t(idle_ms) * 1000000ull;
}

class Store {
 public:
  explicit Store(const StoreConfig& cfg, const HashMap& map);
  ~Store();
  Store(const Store&) = delete;
  Store& operator=(const Store&) = delete;

  void submit(const Request& r);  // non-blocking, from one control thread
  // Fire-and-forget asynchronous RowCache warm for lookahead positions (non-blocking, demand-priority,
  // deduplicated against cache and in-flight misses). ids [n_pos][kLayers][kCols] need not outlive this call.
  void prefetch(int layer, const uint32_t* ids, int n_pos);
  static void wait(const Request& r) {
    while (r.done->load(std::memory_order_acquire) != r.seq) {
    }
  }
  StoreStats stats() const;
  size_t lazy_cache_bytes() const;
  std::string debug_str() const;  // approximate while requests are in flight
  void clear_cache();        // drop every cached row and return its physical pages via madvise(MADV_DONTNEED); call when idle
  const Split& split() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace engram
