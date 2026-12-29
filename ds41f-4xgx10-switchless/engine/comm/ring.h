// Collectives for the four-box ring (DESIGN.md decision 2, docs/ring.md): host side.
//
// Every collective is an all-exchange: each rank's contribution reaches every other rank, the two
// neighbours directly and the opposite rank through a neighbour's CPU proxy (half of it through
// each neighbour). Consumers then reduce in fixed rank order 0,1,2,3 (all-reduce) or read the four
// contributions in place (all-gather), so every rank computes bit-identical results. A
// reduce-scatter post sends each rank only its own quarter of the contribution, the same way; large
// all-reduces are a reduce-scatter and an all-gather of the reduced quarters (0.875 instead of 1.5
// times the payload per link and direction).
//
// Buffers live in one host region (cuMemCreate on the host NUMA node: CPU- and GPU-mapped at the
// same address, registered with every RDMA device). Collective s uses buffer set s % kSlots. A rank
// may post s once it has consumed s - (kSlots - 1) and seen every rank's s - 1 arrive; plain
// collectives (consume s - 1, then post s) always do, and the bulk all-reduce pipelines one deep
// within that rule (docs/ring.md has the argument). A CPU proxy thread
// turns GPU doorbells into RDMA writes and relays neighbours' data; GPUs only touch memory, so a
// whole step, collectives included, can be one CUDA graph.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

#include "comm/ring_config.h"

namespace comm {

// One cache line per flag. Writers set nbytes and op, then seq; waiters compare seq for equality.
struct alignas(64) Flag {
  uint32_t nbytes;
  uint32_t op;  // Op
  uint64_t seq;
  uint32_t pad[12];
};

// What a post sends. kOpAllExchange: the whole contribution to every rank. kOpReduceScatter: the
// contribution is four quarters, quarter k for rank k; rank k receives quarter k of every other
// rank's contribution, at the same offset as in the sender's buffer.
enum Op : uint32_t { kOpAllExchange = 0, kOpReduceScatter = 1 };

// The flags a rank waits on before reading a collective's contributions: both halves of each
// neighbour's direct write (they may travel on different PCI domains) and the two relayed halves.
enum WaitFlag {
  kWaitPrevA,
  kWaitPrevB,
  kWaitNextA,
  kWaitNextB,
  kWaitOpp0a,
  kWaitOpp0b,
  kWaitOpp1a,
  kWaitOpp1b,
  kNumWait
};

// Buffer sets: collective s uses set s % kSlots.
constexpr int kSlots = 4;

// What a kernel needs to take part in collectives. Plain data, passed by value.
struct DevChannel {
  int rank;
  uint32_t cap;                        // max bytes of one rank's contribution
  uint8_t* src[kSlots][kRanks];        // [slot][rank]: that rank's contribution (own: send buffer)
  Flag* wait[kSlots][kNumWait];        // [slot][WaitFlag]: all equal seq ⇒ src[slot][*] complete
  Flag* post[kSlots];                  // [slot]: GPU → proxy doorbell
  unsigned long long* seq;             // device memory: sequence number of the last finished collective
  unsigned long long* ready;           // device memory: last collective whose arrival block 0 has seen
  unsigned int* arrive;                // device memory: grid arrival counter for post_grid
  unsigned int* depart;                // device memory: grid departure counter for finish_grid
};

struct Options {
  std::string fleet;                   // the fleet file (ring_config.h); "": fleet.conf beside the executable
  int rank = -1;                       // -1: from the hostname (the fleet's RANK<r>_HOSTNAME)
  size_t cap = 1 << 20;                // max bytes of one rank's contribution (region: 4 * kSlots * cap)
  int port = 18620;                    // TCP bootstrap port on the ring-link addresses
  int bootstrap_timeout_s = 600;       // give up if a neighbour has not connected by then
  // Pin the proxy thread. X925 cores 5-8 are for comm proxies (9: Engram worker, 15: the engine's
  // main thread); a sleeping core takes up to 433 us to wake, so the proxy spins. -1: no pin.
  int proxy_cpu = 5;
  // After this long without traffic the proxy backs off progressively instead of spinning, so an
  // idle engine does not burn a core: Tier 1 [backoff, 2s) polls every idle_poll_us (50 us),
  // Tier 2 [2s, 10s) sleeps 250 us, Tier 3 (>= 10s) sleeps 1000 us.
  // -1: resolve via DSGB10_PROXY_SPIN / DSGB10_PROXY_BACKOFF_MS / DSGB10_RING_IDLE_MS (default 250 ms).
  // 0: always spin.
  int idle_backoff_ms = -1;
  int idle_poll_us = 50;
  bool verbose = false;
  // Single-box diagnostics, no network: kLoopProxy - the proxy answers each post by setting the
  // local wait flags itself (GPU → proxy → GPU); kLoopNone - no proxy at all (kernels fake arrival).
  enum Mode { kRing, kLoopProxy, kLoopNone } mode = kRing;
  int trace = 0;  // record proxy-side timestamps for the first `trace` collectives (diagnostics)
  // Contributions of at least this many bytes send their two halves on the two PCI domains at once
  // (each NIC function DMA-reads its half in parallel); smaller ones use domain 0 only.
  uint32_t split_domains_from = 4096;
  int relay_domain = 1;  // the PCI domain all-exchange relays travel on (reduce-scatter: the other)
  // Reduce-scatter: percent of the opposite rank's quarter that takes the path across the slow link
  // (kSlowLink); the rest goes the other way round. 50 splits it evenly. 25 would load L0 with 1.5
  // instead of 2 quarters per direction, as much as the busier PCI domain of a 200G link, but measured
  // slower (14.4 against 18.4 GB/s at 64 MiB): relays are store-and-forward, so a post's time follows
  // its larger relayed part over two hops, not the links' loads.
  int rs_slow_pct = 50;
  // Direct mode, for fleets where every rank reaches every other in one hop (a switch): each rank also
  // connects to the opposite rank and writes its contribution there itself, so no proxy relays anything
  // and the opposite rank's data takes one hop instead of two. The buffers, the six flags, the device
  // side and the order of every sum are unchanged, so results are the same bits. Every rank must agree
  // (checked at the bootstrap). -1: from the environment (DSGB10_RING_DIRECT=1), off if unset.
  // 2: also send a small contribution (below split_domains_from) to each neighbour as one write and one write of
  // both flags, instead of two halves with a flag each (the halves existed so a relay could start early).
  int direct = -1;
  // Direct mode, reduce-scatter posts of split_domains_from bytes or more: how a neighbour's quarter is spread over
  // the two PCI domains. 0 (today): the whole quarter on domain 1, so domain 0 carries 0.5 and domain 1 2.5 quarters
  // of a post. 1: each neighbour's quarter in two halves, one per domain (1.5 quarters each). 2: next's quarter on
  // domain 0, prev's on domain 1 (1.5 each, whole messages). Only the queue pair a byte travels on changes: the
  // buffers, the flags and every sum are the same. -1: from the environment (DSGB10_RING_RSBAL), 0 if unset.
  int rs_bal = -1;
  // Proxy-side statistics per (op, size class), printed to stderr every stats_s seconds while there is traffic
  // (diagnostics: every data chain is then signalled). -1: from the environment (DSGB10_COMM_STATS), 0 = off.
  int stats_s = -1;
  // Cut-through relay + dual-domain balanced all-exchange: when a relayed segment A is at least this many bytes
  // (and split across domains), split A into 4 pipelined slices so the neighbour relays slice 0 while slices 1..3
  // are still in flight, and alternate all-exchange relay slices across both PCI domains (0.75n / 0.75n).
  // -1: from DSGB10_RING_CUT (default 8192 when fast-path env is enabled, 0 otherwise); 0 = off.
  int cut_from = -1;
  // Env-gated RDMA fast-path controls (-1: read env / DSGB10_RING_FAST umbrella, default 0 = off):
  //   DSGB10_RING_RQP=0|1|2        dedicated relay QP per (peer, domain): 0=off, 1=both ax+rs, 2=ax-only (keeps rs on main qp)
  //   DSGB10_RING_RO=0|1|2         PCIe Relaxed Ordering (1: local DMA read lkey RO; 2: local+remote data RO, strict flag MR)
  //   DSGB10_RING_NSLICE=N         default cut-through relay slices for both ax & rs (default 4)
  //   DSGB10_RING_NSLICE_AX=N      cut-through slices for op=ax (1=off, or 2|4|8|16|32; overrides NSLICE)
  //   DSGB10_RING_NSLICE_RS=N      cut-through slices for op=rs (1=off, or 2..32; overrides NSLICE)
  //   DSGB10_RING_RSLACK=1|2       relay completion slack (2 safe with kSlots=4, removes inter-op relay stall)
  //   DSGB10_RING_PIPE=1           depth-2 in-flight pipelining in collectives.cu (allgather/reduce_scatter/alltoall)
  //   DSGB10_RING_FAST=1|2         umbrella: 1=(RQP=1,RO=1,NSLICE=8,RSLACK=2,PIPE=1), 2=(RQP=1,RO=2,NSLICE=16,RSLACK=2,PIPE=1)
  int rqp = -1;
  int ro = -1;
  int nslices = -1;
  int nslices_ax = -1;
  int nslices_rs = -1;
  int rslack = -1;
};

// Proxy-side timeline of one collective, CLOCK_MONOTONIC_RAW ns on this box (0: not seen).
struct TraceRec {
  uint64_t post;          // GPU doorbell seen
  uint64_t relay[2];      // relay posted: [0] to prev, [1] to next
  uint64_t arrive[kNumWait];  // wait flags seen by the CPU, WaitFlag order
};

struct ProxyStats {
  uint64_t posted;        // collectives sent for the local GPU
  uint64_t relayed[2];    // [0] next's data to prev, [1] prev's data to next
  uint64_t relay_waits;   // relays held back until the other direction's previous relay completed
  uint64_t post_retries;  // send-queue full
  uint64_t post_calls;    // ibv_post_send calls
  uint64_t post_ns;       // time spent in them
};

class Ring {
 public:
  explicit Ring(const Options& o);
  ~Ring();
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;

  int rank() const;
  const DevChannel& dev() const;
  ProxyStats stats() const;
  const TraceRec* trace() const;       // Options::trace records, indexed by seq (valid once idle)
  std::string describe() const;        // proxy and flag state, for diagnosing a hang

  // Host-side helpers over the bootstrap sockets (setup and tests only, ~100 µs).
  void barrier();
  void allgather_host(const void* mine, void* all, size_t n);  // all = 4 × n bytes, rank order
  // 2-hop pipelined broadcast from rank 0 over the bootstrap sockets (0 -> {1->2, 3}); zero extra copies.
  void bcast_host(void* data, size_t nbytes);
  void bcast_host_send(const void* data, size_t nbytes);       // rank 0 const-buffer overload

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Resolve effective proxy idle backoff in ms: explicit >= 0 wins; < 0 reads DSGB10_PROXY_SPIN,
// DSGB10_PROXY_BACKOFF_MS, then DSGB10_RING_IDLE_MS (default 250 ms).
inline int resolve_idle_backoff_ms(int opt_ms) {
  if (opt_ms >= 0) return opt_ms;
  if (const char* s = std::getenv("DSGB10_PROXY_SPIN"); s && std::atoi(s) != 0) return 0;
  if (const char* b = std::getenv("DSGB10_PROXY_BACKOFF_MS"); b && *b) {
    const int v = std::atoi(b);
    return v < 0 ? 0 : v;
  }
  if (const char* e = std::getenv("DSGB10_RING_IDLE_MS"); e && *e) {
    const int v = std::atoi(e);
    return v < 0 ? 0 : v;
  }
  return 250;
}

// 3-tier progressive proxy idle sleep (us): 0 during active burst (< backoff_ns),
// max(idle_poll_us, 50 us) in [backoff_ns, 2s), max(idle_poll_us, 250 us) in [2s, 10s),
// max(idle_poll_us, 1000 us) at >= 10s. Returns 0 when backoff_ns == 0 (always spin).
inline int ring_idle_sleep_us(uint64_t idle_ns, uint64_t backoff_ns, int idle_poll_us) {
  if (backoff_ns == 0 || idle_ns < backoff_ns) return 0;
  const int poll_us = idle_poll_us > 0 ? idle_poll_us : 50;
  if (idle_ns >= 10000000000ull) return std::max(poll_us, 1000);
  if (idle_ns >= 2000000000ull) return std::max(poll_us, 250);
  return poll_us;
}

// Convenience overload taking idle_us and backoff_ms (default idle_poll_us = 50 us).
inline uint32_t ring_idle_sleep_us(uint64_t idle_us, int backoff_ms) {
  const uint64_t backoff_ns = backoff_ms > 0 ? uint64_t(backoff_ms) * 1000000ull : 0;
  const uint64_t idle_ns = idle_us > ~uint64_t(0) / 1000ull ? ~uint64_t(0) : idle_us * 1000ull;
  return uint32_t(ring_idle_sleep_us(idle_ns, backoff_ns, 50));
}

int rank_from_hostname(const std::string& fleet_file = "");  // -1 if this box is not in the fleet

}  // namespace comm
