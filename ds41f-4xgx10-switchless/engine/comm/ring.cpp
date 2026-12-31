// Collectives for the four-box ring: bootstrap, RDMA setup and the proxy thread (see ring.h).
#include "comm/ring.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/time.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdarg>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "common/check.h"

#define CU_CHECK(x)                                                         \
  do {                                                                      \
    CUresult r_ = (x);                                                      \
    if (r_ != CUDA_SUCCESS) {                                               \
      const char* s_ = "?";                                                 \
      cuGetErrorString(r_, &s_);                                            \
      die("%s:%d: %s: %s", __FILE__, __LINE__, #x, s_);                     \
    }                                                                       \
  } while (0)

namespace comm {
namespace {

// Flags per buffer set, one cache line each. A/B: first and second half of a neighbour's direct write
// (A is the half this rank relays onward, so it is sent first).
constexpr int kMaxSlices = 32;  // max cut-through slices (private to CPU proxy)

enum FlagIdx {
  kFromPrevA,
  kFromPrevB,
  kFromNextA,
  kFromNextB,
  kOpp0a,
  kOpp0b,
  kOpp1a,
  kOpp1b,
  kFromPrevA0,                                   // kFromPrevA0 .. kFromPrevA0 + kMaxSlices - 2
  kFromNextA0 = kFromPrevA0 + (kMaxSlices - 1),  // kFromNextA0 .. kFromNextA0 + kMaxSlices - 2
  kPost = kFromNextA0 + (kMaxSlices - 1),
  kFlagsPerParity = kPost + 1
};

inline int slice_flag_idx(bool from_next, int s, int ns) {
  if (s + 1 == ns) return from_next ? kFromNextA : kFromPrevA;
  return (from_next ? kFromNextA0 : kFromPrevA0) + s;
}

// Byte offsets inside the region; identical on every rank, so remote address = peer base + offset.
struct Layout {
  size_t cap = 0, send[kSlots], from_prev[kSlots], from_next[kSlots], opp[kSlots], flags = 0, total = 0;
  size_t flag(int p, int k) const { return flags + (size_t)(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout make_layout(size_t cap) {
  Layout L;
  L.cap = (cap + 4095) & ~size_t(4095);
  for (int p = 0; p < kSlots; p++) {
    L.send[p] = (0 * kSlots + p) * L.cap;
    L.from_prev[p] = (1 * kSlots + p) * L.cap;
    L.from_next[p] = (2 * kSlots + p) * L.cap;
    L.opp[p] = (3 * kSlots + p) * L.cap;
  }
  L.flags = 4 * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}

// The relayed half of an n-byte contribution starts at h; [0, h) goes one way, [h, n) the other.
inline uint32_t split_at(uint32_t n) { return (n / 2) & ~63u; }

// Reduce-scatter: the opposite rank's quarter (q bytes) goes [0, h) through prev and [h, q) through
// next, slow_pct percent of it on the path that crosses the slow link.
inline uint32_t rs_split(int sender, uint32_t q, int slow_pct) {
  const uint32_t part = (uint32_t)((uint64_t)q * slow_pct / 100) & ~63u;
  // through next the path takes links sender and sender + 1 (link i joins ranks i and i + 1)
  const bool next_slow = sender == kSlowLink || (sender + 1) % kRanks == kSlowLink;
  return next_slow ? q - part : part;
}

// A byte range of a contribution; it lands at the same offset in the receiver's buffer.
struct Seg {
  uint32_t off, len;
};

// What `sender`'s post of kind op (n bytes) sends to one neighbour: A, the part that neighbour
// relays on to the sender's opposite rank (sent first, so the relay can start early), and B, the
// rest. All-exchange: the whole contribution; next relays [h, n), prev relays [0, h).
// Reduce-scatter: quarter k (q = n / 4 bytes) is for rank k; a neighbour gets its own quarter (B)
// and relays its share of the opposite rank's (A, rs_split).
void direct_segs(uint32_t op, int sender, bool to_next, uint32_t n, int slow_pct, Seg& a, Seg& b) {
  if (op == kOpReduceScatter) {
    const uint32_t q = n / 4, hq = rs_split(sender, q, slow_pct), opp = (sender + 2) % kRanks * q;
    if (to_next) {
      a = {opp + hq, q - hq};
      b = {(sender + 1) % kRanks * q, q};
    } else {
      a = {opp, hq};
      b = {(sender + kRanks - 1) % kRanks * q, q};
    }
  } else {
    const uint32_t h = split_at(n);
    if (to_next) {
      a = {h, n - h};
      b = {0, h};
    } else {
      a = {0, h};
      b = {h, n - h};
    }
  }
}

// The part of a neighbour's post that `rank` relays: to prev, what next sent it as A; to next,
// what prev sent it as A.
Seg relay_seg(uint32_t op, int rank, bool to_prev, uint32_t n, int slow_pct) {
  Seg a, b;
  if (to_prev)
    direct_segs(op, (rank + 1) % kRanks, false, n, slow_pct, a, b);
  else
    direct_segs(op, (rank + kRanks - 1) % kRanks, true, n, slow_pct, a, b);
  return a;
}

inline Seg cut_slice(Seg a, int s, int ns) {
  const uint32_t q = (a.len / (uint32_t)ns) & ~63u;
  return {a.off + (uint32_t)s * q, s + 1 < ns ? q : a.len - (uint32_t)(ns - 1) * q};
}

struct PeerInfo {
  uint32_t qpn, psn, rkey, data_rkey;
  uint32_t rqpn, rpsn;
  uint64_t base;
  uint8_t gid[16];
};

// One RC queue pair (plus a dedicated relay QP) to one neighbour on one PCI domain, with the region registered
// on its device.
struct Link {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_td* td = nullptr;
  ibv_pd* ppd = nullptr;     // parent domain (pd + td) for lockless single-thread mlx5 SQ/CQ
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_qp_ex* qpx = nullptr;  // extended WR builder (direct mlx5 WQE posting, 924B inline on CX-7)
  ibv_qp* rqp = nullptr;    // dedicated relay QP (shared PD/CQ/MRs; avoids HoL blocking behind direct writes)
  ibv_qp_ex* rqpx = nullptr;
  ibv_mr* mr = nullptr;     // strict PCIe ordering MR (always used for flag writes; fallback for data)
  ibv_mr* mr_ro = nullptr;  // PCIe Relaxed Ordering MR for data reads/writes (equals mr if RO unsupported)
  ibv_mtu mtu = IBV_MTU_4096;
  PeerInfo me{}, peer{};
  uint32_t max_inline = 0;
  int gid_index = 3;
  int unsignaled = 0;
  int r_unsignaled = 0;
  int pending_cqe = 0;
};

enum WrKind : uint64_t {
  kWrDirect = 0,
  kWrRelayToPrev = 1,
  kWrRelayToNext = 2,
  kWrStat = 3,
  kWrRelayToPrevA = 4,
  kWrRelayToPrevB = 5,
  kWrRelayToNextA = 6,
  kWrRelayToNextB = 7
};
inline uint64_t wr_id(WrKind k, uint64_t seq) { return (uint64_t(k) << 56) | seq; }

// ---------------------------------------------------------------- TCP bootstrap

int tcp_listen(const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  if (bind(s, (sockaddr*)&a, sizeof a)) die("bind %s:%d: %s", ip, port, strerror(errno));
  if (listen(s, 4)) die("listen: %s", strerror(errno));
  return s;
}

int tcp_connect(const char* ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s < 0) die("comm: socket: %s", strerror(errno));
    const int fl = fcntl(s, F_GETFL, 0);
    if (fl < 0) {
      const int err = errno;
      close(s);
      die("comm: fcntl: %s", strerror(err));
    }
    if (fcntl(s, F_SETFL, fl | O_NONBLOCK) < 0) {
      const int err = errno;
      close(s);
      die("comm: fcntl O_NONBLOCK: %s", strerror(err));
    }
    auto restore_blocking = [&]() {
      const int fl2 = fcntl(s, F_GETFL, 0);
      if (fl2 >= 0) fcntl(s, F_SETFL, fl2 & ~O_NONBLOCK);
    };
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      restore_blocking();
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    int err = errno;
    if (err == EINPROGRESS || err == EWOULDBLOCK || err == EINTR) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) {
        close(s);
        die("connect %s:%d: %s", ip, port, strerror(err));
      }
      int rem_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      if (rem_ms < 1) rem_ms = 1;
      pollfd pf{s, POLLOUT, 0};
      int pr = poll(&pf, 1, rem_ms);
      if (pr < 0) {
        if (errno == EINTR) {
          close(s);
          continue;
        }
        err = errno;
        close(s);
        die("poll: %s", strerror(err));
      }
      if (pr == 0) {
        close(s);
        die("connect %s:%d: timed out after %d s", ip, port, timeout_s);
      }
      int soerr = 0;
      socklen_t slen = sizeof soerr;
      if (getsockopt(s, SOL_SOCKET, SO_ERROR, &soerr, &slen)) {
        err = errno;
        close(s);
        die("getsockopt SO_ERROR: %s", strerror(err));
      }
      if (soerr == 0) {
        restore_blocking();
        int one = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        return s;
      }
      err = soerr;
    }
    close(s);
    if (std::chrono::steady_clock::now() >= deadline)
      die("connect %s:%d: %s", ip, port, strerror(err));
    usleep(100 * 1000);
  }
}

int tcp_accept(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  for (;;) {
    int r = poll(&pf, 1, timeout_s * 1000);
    if (r == 0) die("comm: the previous rank did not connect within %d s", timeout_s);
    if (r < 0) {
      if (errno == EINTR) continue;
      die("poll: %s", strerror(errno));
    }
    int c = accept(ls, nullptr, nullptr);
    if (c < 0) {
      if (errno == EINTR) continue;
      die("accept: %s", strerror(errno));
    }
    int one = 1;
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    return c;
  }
}

void send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = send(fd, c, n, MSG_NOSIGNAL);
    if (w < 0 && errno == EINTR) continue;
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void set_bootstrap_timeouts(int fd, int timeout_s) {
  if (timeout_s <= 0) return;
  timeval tv{};
  tv.tv_sec = timeout_s;
  tv.tv_usec = 0;
  if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv) ||
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv))
    die("comm: setsockopt bootstrap timeout: %s", strerror(errno));
}

void set_runtime_keepalive(int fd) {
  timeval tv{};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
#ifdef TCP_KEEPIDLE
  int idle = 15;
  setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle);
#endif
#ifdef TCP_KEEPINTVL
  int intvl = 5;
  setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl);
#endif
#ifdef TCP_KEEPCNT
  int cnt = 4;
  setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
#endif
#ifdef TCP_USER_TIMEOUT
  unsigned int uto = 30000;
  setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &uto, sizeof uto);
#endif
}

void recv_all(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("socket read: %s", r ? strerror(errno) : "peer closed");
    c += r;
    n -= r;
  }
}

// ---------------------------------------------------------------- RDMA setup

// The GID as text: a RoCE v2 GID of an IPv4 address (::ffff:a.b.c.d) as that address.
std::string gid_text(const uint8_t* g) {
  static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  char s[INET6_ADDRSTRLEN] = "?";
  if (!memcmp(g, v4, 12)) inet_ntop(AF_INET, g + 12, s, sizeof s);
  else inet_ntop(AF_INET6, g, s, sizeof s);
  return s;
}

// The link's device must carry the fleet's address for it (`key`=`ip`) at the fleet's GID index: a check
// that the fleet file describes this box, before anything waits on a neighbour.
void open_link(Link& L, const char* devname, int gid_index, const std::string& ip, const std::string& key,
               const std::string& fleet_file, void* region, size_t bytes, uint32_t psn) {
  setenv("MLX5_SINGLE_THREADED", "1", 0);
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  for (int i = 0; i < n && !L.ctx; i++)
    if (!strcmp(ibv_get_device_name(list[i]), devname)) L.ctx = ibv_open_device(list[i]);
  ibv_free_device_list(list);
  if (!L.ctx) die("RDMA device %s not found", devname);
  L.pd = ibv_alloc_pd(L.ctx);
  if (!L.pd) die("%s: alloc_pd", devname);
  // Lockless Thread Domain for the dedicated single proxy thread (eliminates mlx5 CQ/SQ/UAR spinlocks).
  {
    ibv_td_init_attr tda{};
    L.td = ibv_alloc_td(L.ctx, &tda);
    if (L.td) {
      ibv_parent_domain_init_attr pda{};
      pda.pd = L.pd;
      pda.td = L.td;
      L.ppd = ibv_alloc_parent_domain(L.ctx, &pda);
      if (!L.ppd) {
        ibv_dealloc_td(L.td);
        L.td = nullptr;
      }
    }
  }
  if (L.ppd) {
    ibv_cq_init_attr_ex cqa{};
    cqa.cqe = 4096;
    cqa.parent_domain = L.ppd;
    cqa.comp_mask = IBV_CQ_INIT_ATTR_MASK_PD;
    if (ibv_cq_ex* cqx = ibv_create_cq_ex(L.ctx, &cqa)) L.cq = ibv_cq_ex_to_cq(cqx);
  }
  if (!L.cq) L.cq = ibv_create_cq(L.ctx, 4096, nullptr, nullptr, 0);
  if (!L.cq) die("%s: cq", devname);
  // Prefer extended QP + Thread Domain with largest supported inline payload (924 B on ConnectX-7).
  // Create BOTH the main and dedicated relay QP on the parent domain, sharing the CQ.
  if (L.ppd) {
    for (uint32_t want_inl : {912u, 768u, 512u, 256u}) {
      ibv_qp_init_attr_ex qia{};
      qia.send_cq = L.cq;
      qia.recv_cq = L.cq;
      qia.qp_type = IBV_QPT_RC;
      qia.sq_sig_all = 0;
      qia.pd = L.ppd;
      qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
      qia.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE;
      qia.cap.max_send_wr = 2048;
      qia.cap.max_recv_wr = 1;
      qia.cap.max_send_sge = 1;
      qia.cap.max_recv_sge = 1;
      qia.cap.max_inline_data = want_inl;
      L.qp = ibv_create_qp_ex(L.ctx, &qia);
      if (!L.qp) continue;
      ibv_qp_init_attr_ex rqia = qia;
      L.rqp = ibv_create_qp_ex(L.ctx, &rqia);
      if (!L.rqp) {
        ibv_destroy_qp(L.qp);
        L.qp = nullptr;
        continue;
      }
      if (qia.cap.max_send_wr < 512 || rqia.cap.max_send_wr < 512)
        die("%s: send queue too small (%u/%u WRs, need at least 512)", devname, qia.cap.max_send_wr,
            rqia.cap.max_send_wr);
      L.qpx = ibv_qp_to_qp_ex(L.qp);
      L.rqpx = ibv_qp_to_qp_ex(L.rqp);
      L.max_inline = std::min(qia.cap.max_inline_data, rqia.cap.max_inline_data);
      break;
    }
  }
  if (!L.qp) {
    for (uint32_t want_inl : {768u, 512u, 256u}) {
      ibv_qp_init_attr qia{};
      qia.send_cq = L.cq;
      qia.recv_cq = L.cq;
      qia.qp_type = IBV_QPT_RC;
      qia.sq_sig_all = 0;
      qia.cap.max_send_wr = 2048;
      qia.cap.max_recv_wr = 1;
      qia.cap.max_send_sge = 1;
      qia.cap.max_recv_sge = 1;
      qia.cap.max_inline_data = want_inl;
      L.qp = ibv_create_qp(L.pd, &qia);
      if (!L.qp) continue;
      ibv_qp_init_attr rqia = qia;
      L.rqp = ibv_create_qp(L.pd, &rqia);
      if (!L.rqp) {
        ibv_destroy_qp(L.qp);
        L.qp = nullptr;
        continue;
      }
      if (qia.cap.max_send_wr < 512 || rqia.cap.max_send_wr < 512)
        die("%s: send queue too small (%u/%u WRs, need at least 512)", devname, qia.cap.max_send_wr,
            rqia.cap.max_send_wr);
      L.max_inline = std::min(qia.cap.max_inline_data, rqia.cap.max_inline_data);
      break;
    }
  }
  if (!L.qp || !L.rqp) die("%s: create_qp: %s", devname, strerror(errno));
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = 1;
  at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: qp init", devname);
  if (ibv_modify_qp(L.rqp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: rqp init", devname);
  // Strict MR (always used for flag writes so a flag never overtakes prior data writes).
  L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!L.mr) die("%s: ibv_reg_mr(%zu bytes): %s", devname, bytes, strerror(errno));
  // Optional PCIe Relaxed Ordering MR for data transfers (local DMA read bypass & optional remote data RO).
  L.mr_ro = ibv_reg_mr(L.pd, region, bytes,
                       IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_RELAXED_ORDERING);
  if (!L.mr_ro) L.mr_ro = L.mr;
  ibv_port_attr pa{};
  if (ibv_query_port(L.ctx, 1, &pa)) die("%s: query_port", devname);
  L.mtu = pa.active_mtu;
  uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  if (inet_pton(AF_INET, ip.c_str(), want + 12) != 1)
    die("comm: %s: %s=%s is not an IPv4 address", fleet_file.c_str(), key.c_str(), ip.c_str());
  int use_gid = gid_index;
  ibv_gid gid{};
  if (ibv_query_gid(L.ctx, 1, use_gid, &gid) || memcmp(gid.raw, want, 16) != 0) {
    int found = -1;
    for (int gi = 0; gi < 16; gi++) {
      ibv_gid cand{};
      if (ibv_query_gid(L.ctx, 1, gi, &cand) == 0 && memcmp(cand.raw, want, 16) == 0) {
        char tp[128];
        snprintf(tp, sizeof tp, "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", devname, gi);
        FILE* tf = fopen(tp, "r");
        char buf[32] = {0};
        if (tf) {
          if (!fgets(buf, sizeof buf, tf)) buf[0] = 0;
          fclose(tf);
        }
        if (strstr(buf, "RoCE v2")) {
          found = gi;
          gid = cand;
          break;
        }
      }
    }
    if (found >= 0) {
      fprintf(stderr, "comm: %s GID %d shifted -> auto-matched RoCE v2 GID %d (%s)\n", devname, gid_index, found,
              ip.c_str());
      use_gid = found;
    } else {
      char host[256] = {0};
      gethostname(host, sizeof host - 1);
      die("comm: on %s, %s's GID %d is %s, but the fleet file %s has %s=%s: this box's link is not addressed as "
          "the fleet file says, or this is not that rank's box",
          host, devname, gid_index, gid_text(gid.raw).c_str(), fleet_file.c_str(), key.c_str(), ip.c_str());
    }
  }
  L.gid_index = use_gid;
  L.me.qpn = L.qp->qp_num;
  L.me.psn = psn & 0xffffff;
  L.me.rqpn = L.rqp->qp_num;
  L.me.rpsn = (psn + 1) & 0xffffff;
  L.me.rkey = L.mr->rkey;
  L.me.data_rkey = L.mr_ro->rkey;
  L.me.base = (uint64_t)region;
  memcpy(L.me.gid, gid.raw, 16);
}

void connect_qp_pair(ibv_qp* qp, const Link& L, uint32_t dest_qpn, uint32_t rq_psn, uint32_t sq_psn,
                     const char* devname, const char* tag) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = L.mtu;
  at.dest_qp_num = dest_qpn;
  at.rq_psn = rq_psn;
  at.max_dest_rd_atomic = 1;
  at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1;
  memcpy(at.ah_attr.grh.dgid.raw, L.peer.gid, 16);
  at.ah_attr.grh.sgid_index = L.gid_index;
  at.ah_attr.grh.hop_limit = 1;
  at.ah_attr.port_num = 1;
  if (ibv_modify_qp(qp, &at,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    die("%s: %s rtr: %s", devname, tag, strerror(errno));
  memset(&at, 0, sizeof at);
  at.qp_state = IBV_QPS_RTS;
  at.timeout = 14;
  at.retry_cnt = 7;
  at.rnr_retry = 7;
  at.sq_psn = sq_psn;
  at.max_rd_atomic = 1;
  if (ibv_modify_qp(qp, &at,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                        IBV_QP_MAX_QP_RD_ATOMIC))
    die("%s: %s rts: %s", devname, tag, strerror(errno));
}

void connect_link(Link& L, const char* devname, int /*gid_index*/) {
  connect_qp_pair(L.qp, L, L.peer.qpn, L.peer.psn, L.me.psn, devname, "qp");
  if (L.rqp) connect_qp_pair(L.rqp, L, L.peer.rqpn, L.peer.rpsn, L.me.rpsn, devname, "rqp");
}

void close_link(Link& L) {
  if (L.rqp) ibv_destroy_qp(L.rqp);
  if (L.qp) ibv_destroy_qp(L.qp);
  if (L.mr_ro && L.mr_ro != L.mr) ibv_dereg_mr(L.mr_ro);
  if (L.mr) ibv_dereg_mr(L.mr);
  if (L.cq) ibv_destroy_cq(L.cq);
  if (L.ppd) ibv_dealloc_pd(L.ppd);
  if (L.td) ibv_dealloc_td(L.td);
  if (L.pd) ibv_dealloc_pd(L.pd);
  if (L.ctx) ibv_close_device(L.ctx);
  L = Link{};
}

// ---------------------------------------------------------------- host region

// cuMemCreate on the host NUMA node, mapped for the GPU and the CPU at one address: GPU reads run
// at full DRAM speed (cudaHostAlloc memory reads ~25 % slower, micro/hostmem.cu) and the NIC can
// register it.
struct HostRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

HostRegion alloc_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  CU_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostRegion R;
  R.size = (bytes + gran - 1) / gran * gran;
  CU_CHECK(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  CU_CHECK(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  CU_CHECK(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CU_CHECK(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = (void*)va;
  memset(R.ptr, 0, R.size);
  return R;
}

void free_region(HostRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap((CUdeviceptr)R.ptr, R.size);
  cuMemAddressFree((CUdeviceptr)R.ptr, R.size);
  cuMemRelease(R.handle);
  R = HostRegion{};
}

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}

inline uint64_t load_acquire(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint32_t load_relaxed(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
// Before handing data that another agent (GPU or NIC) wrote to the NIC: the flag load above is an
// acquire (LDAR); this also orders it against the doorbell for observers in the outer domain.
inline void io_fence() { asm volatile("dmb osh" ::: "memory"); }

}  // namespace

// ---------------------------------------------------------------- Ring

struct Ring::Impl {
  Options opt;
  const Fleet* F = nullptr;  // the fleet file (ring mode, or to find the rank)
  int rank = 0, next = 0, prev = 0;
  Layout L;
  HostRegion region;
  uint8_t* base = nullptr;
  Link to_next[kDomains], to_prev[kDomains];
  Link to_opp[kDomains];  // direct mode only: straight to the opposite rank
  bool direct = false;
  int direct_mode = 0;
  uint32_t direct_max_bytes = 0;  // DSGB10_RING_DIRECT_MAX: 0=unlimited; n > limit uses 0-drop RDMA relay
  bool use_direct(uint32_t n) const {
    return direct && (direct_max_bytes == 0 || n <= direct_max_bytes);
  }
  bool merge = false;
  bool ring_opp = false;  // DSGB10_RING_DIRECT=3: opposite rank via per-domain hairpinned ring transit
  int rs_bal = 0;      // direct mode: how a reduce-scatter's neighbour quarters use the two domains (Options::rs_bal)
  int cut_from = 0;    // cut-through + dual-domain balanced all-exchange threshold on relayed segment A (bytes; 0=off)
  int rqp_mode = 0;    // 0: off, 1: dedicated relay QP for all ops, 2: dedicated relay QP for op=ax only (rs stays on main qp)
  int ro_mode = 0;     // 0: strict MR, 1: local lkey RO, 2: local lkey + remote data rkey RO (strict flag MR)
  int nslices_ax = 4;  // cut-through slices for op=ax (1=off, or 2|4|8|16|32)
  int nslices_rs = 4;  // cut-through slices for op=rs (1=off, or 2..32)
  int relay_slack = 1; // relay completion slack (1 or 2; 2 safe with kSlots=4)
  bool rqp_for(uint32_t op) const {
    return rqp_mode == 1 || (rqp_mode == 2 && op != kOpReduceScatter);
  }
  int slices_for(uint32_t op, uint32_t a_len) const {
    int ns = (op == kOpReduceScatter) ? nslices_rs : nslices_ax;
    while (ns > 4 && a_len < (uint32_t)ns * 16384u) ns >>= 1;
    return ns < 2 ? 2 : ns;
  }
  bool use_cut(uint32_t op, uint32_t n, uint32_t a_len) const {
    const int ns_cfg = (op == kOpReduceScatter) ? nslices_rs : nslices_ax;
    if (use_direct(n) || cut_from <= 0 || ns_cfg <= 1 || n < opt.split_domains_from) return false;
    const int ns = slices_for(op, a_len);
    const uint32_t need = std::max<uint32_t>((uint32_t)cut_from, (uint32_t)ns * 64u);
    return a_len >= need;
  }
  // statistics (Options::stats_s): proxy thread only
  int stats_s = 0;
  struct StatPend {
    uint64_t post_ns, sent_ns, first_arr, last_arr;
    uint32_t nbytes, op;
    int chains, cqes, got;
  } sp[16]{};
  struct StatBucket {
    uint64_t n, bytes, all_ns, sent_ns, lag_ns, gap_ns, early_ns, piped, laggard;
    uint64_t gh[4], gs_ns;  // gaps under 25 us / 100 us / 1 ms / longer, and the sum of those under 1 ms
  } sb[2][33]{};
  uint64_t stat_arrival = 1, stat_fin = 1, stat_prev_last = 0, stat_last_print = 0, stat_printed_n = 0, stat_n = 0;
  void stat_sig(ibv_send_wr& w, uint64_t seq) {
    if (!stats_s) return;
    w.send_flags |= IBV_SEND_SIGNALED;
    w.wr_id = wr_id(kWrStat, seq);
    sp[seq % 16].chains++;
  }
  void stat_step();
  void stat_print();
  int sock_next = -1, sock_prev = -1, sock_listen = -1;
  DevChannel dev{};
  unsigned long long* d_seq = nullptr;
  unsigned int* d_counters = nullptr;
  std::thread proxy;
  std::atomic<bool> stop{false};
  // proxy state (proxy thread only, read racily by describe())
  uint64_t next_post = 1, next_relay_prev = 1, next_relay_next = 1;
  uint64_t done_relay_prev = 0, done_relay_next = 0;
  uint64_t done_mask_prev_a = 0, done_mask_prev_b = 0;
  uint64_t done_mask_next_a = 0, done_mask_next_b = 0;
  int relay_slice_prev = 0, relay_slice_next = 0;
  int relay_ns_prev = 4, relay_ns_next = 4;
  uint32_t relay_n_prev = 0, relay_op_prev = 0, relay_n_next = 0, relay_op_next = 0;
  uint64_t held_prev = 0, held_next = 0;  // last relay counted as held back
  ProxyStats st{};
  std::vector<TraceRec> tr;
  uint64_t next_arrival = 1;

  Flag* flag(int p, int k) { return (Flag*)(base + L.flag(p, k)); }

  void bootstrap();
  void proxy_loop();
  bool post_chain(Link& l, ibv_send_wr* wrs, int n, bool use_rqp = false);
  int poll(Link& l);
  static void mark_relay_done(uint64_t s, uint64_t& wm, uint64_t& ma, uint64_t& mb, bool is_a, bool is_b);
  void post_direct(uint64_t seq, uint32_t n, uint32_t op);
  void post_opp(uint64_t seq, uint32_t n, uint32_t op);
  void post_relay(bool to_prev, uint64_t seq, uint32_t n, uint32_t op);
  void post_relay_slices(bool to_prev, uint64_t seq, uint32_t n, uint32_t op, int s_beg, int s_end, int ns);
  void loopback_loop();
};

int rank_from_hostname(const std::string& fleet_file) {
  char h[256] = {0};
  gethostname(h, sizeof h - 1);
  const Fleet& F = fleet(fleet_file);
  for (int r = 0; r < kRanks; r++)
    if (!F.rank[r].hostname.empty() && F.rank[r].hostname == h) return r;
  return -1;
}

Ring::Ring(const Options& o) : impl_(new Impl) {
  Impl& I = *impl_;
  I.opt = o;
  I.opt.idle_backoff_ms = resolve_idle_backoff_ms(o.idle_backoff_ms);
  const bool net = o.mode == Options::kRing;
  if (net) {
    const char* e = std::getenv("DSGB10_RING_DIRECT");
    const int v = o.direct >= 0 ? o.direct : (e ? atoi(e) : 0);
    I.direct_mode = v;
    I.direct = v != 0;
    I.merge = v >= 2;
    I.ring_opp = v >= 3;
    const char* dm = std::getenv("DSGB10_RING_DIRECT_MAX");
    if (dm) {
      const char* p = dm;
      while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p;
      if (*p) {
        if (*p == '-') die("comm: DSGB10_RING_DIRECT_MAX must be >= 0");
        char* end = nullptr;
        errno = 0;
        const unsigned long parsed = std::strtoul(p, &end, 10);
        if (errno == ERANGE || end == p || parsed > 0xfffffffful)
          die("comm: bad DSGB10_RING_DIRECT_MAX '%s'", dm);
        while (*end && std::isspace(static_cast<unsigned char>(*end))) ++end;
        if (*end != '\0') die("comm: bad DSGB10_RING_DIRECT_MAX '%s'", dm);
        I.direct_max_bytes = uint32_t(parsed);
      }
    }
    const char* b = std::getenv("DSGB10_RING_RSBAL");
    I.rs_bal = o.rs_bal >= 0 ? o.rs_bal : (b ? atoi(b) : 0);
    const char* cs = std::getenv("DSGB10_COMM_STATS");
    I.stats_s = o.stats_s >= 0 ? o.stats_s : (cs ? atoi(cs) : 0);
    const char* ef = std::getenv("DSGB10_RING_FAST");
    const int fast = (ef && *ef) ? atoi(ef) : 0;
    const char* erqp = std::getenv("DSGB10_RING_RQP");
    const bool erqp_nonzero = erqp && *erqp && atoi(erqp) != 0;
    const char* ens = std::getenv("DSGB10_RING_NSLICE");
    const char* ens_ax = std::getenv("DSGB10_RING_NSLICE_AX");
    const char* ens_rs = std::getenv("DSGB10_RING_NSLICE_RS");
    const bool ens_set = (ens && *ens) || (ens_ax && *ens_ax) || (ens_rs && *ens_rs);
    const char* ct = std::getenv("DSGB10_RING_CUT");
    I.cut_from = o.cut_from >= 0 ? o.cut_from
                                 : (ct && *ct ? atoi(ct) : ((fast >= 1 || erqp_nonzero || ens_set) ? 8192 : 0));
    I.rqp_mode = o.rqp >= 0 ? o.rqp : (erqp && *erqp ? atoi(erqp) : (fast >= 1 ? 1 : 0));
    if (I.rqp_mode < 0) I.rqp_mode = 0;
    if (I.rqp_mode > 2) I.rqp_mode = 2;
    const char* ero = std::getenv("DSGB10_RING_RO");
    I.ro_mode = o.ro >= 0 ? o.ro : (ero && *ero ? atoi(ero) : (fast >= 2 ? 2 : (fast >= 1 ? 1 : 0)));
    if (I.ro_mode < 0) I.ro_mode = 0;
    if (I.ro_mode > 2) I.ro_mode = 2;
    auto clamp_ax = [](int v) {
      if (v <= 1) return 1;
      if (v >= 32) return 32;
      if (v >= 16) return 16;
      if (v >= 8) return 8;
      if (v >= 4) return 4;
      return 2;
    };
    auto clamp_rs = [](int v) {
      if (v <= 1) return 1;
      return v > kMaxSlices ? kMaxSlices : v;
    };
    const int ns_def = o.nslices > 0 ? o.nslices : (ens && *ens ? atoi(ens) : (fast >= 2 ? 16 : (fast >= 1 ? 8 : 4)));
    const int raw_ax = o.nslices_ax > 0 ? o.nslices_ax : (ens_ax && *ens_ax ? atoi(ens_ax) : ns_def);
    const int raw_rs = o.nslices_rs > 0 ? o.nslices_rs : (ens_rs && *ens_rs ? atoi(ens_rs) : ns_def);
    I.nslices_ax = clamp_ax(raw_ax);
    I.nslices_rs = clamp_rs(raw_rs);
    const char* esl = std::getenv("DSGB10_RING_RSLACK");
    const char* epipe = std::getenv("DSGB10_RING_PIPE");
    const int pipe_on = (epipe && *epipe) ? atoi(epipe) : (fast >= 1 ? 1 : 0);
    int sl = o.rslack >= 0 ? o.rslack
                           : (esl && *esl ? atoi(esl) : ((fast >= 1 || pipe_on) ? 2 : 1));
    if (sl < 1) sl = 1;
    if (sl > kSlots - 2) sl = kSlots - 2;
    if (pipe_on && sl < 2)
      die("comm: relay slack %d is too small for pipelined collectives (DSGB10_RING_RSLACK / rslack: need 2)", sl);
    I.relay_slack = sl;
  }
  if (net || o.rank < 0) I.F = &fleet(o.fleet);
  if (o.rank >= kRanks) die("comm: rank %d, but the ring has %d", o.rank, kRanks);
  I.rank = o.rank >= 0 ? o.rank : rank_from_hostname(o.fleet);
  if (I.rank < 0) {
    char h[256] = {0};
    gethostname(h, sizeof h - 1);
    die("comm: this host, %s, is no RANK<r>_HOSTNAME in the fleet file %s (or pass --rank)", h, I.F->file.c_str());
  }
  I.next = (I.rank + 1) % kRanks;
  I.prev = (I.rank + kRanks - 1) % kRanks;
  CUDA_CHECK(cudaFree(nullptr));  // create the primary context the driver calls below use
  CU_CHECK(cuInit(0));
  I.L = make_layout(o.cap);
  I.region = alloc_region(I.L.total);
  I.base = (uint8_t*)I.region.ptr;
  if (net) {
    const Fleet& F = *I.F;
    const RankAddr& me = F.rank[I.rank];
    const std::string key = "RANK" + std::to_string(I.rank) + "_";
    std::random_device rd;
    for (int d = 0; d < kDomains; d++) {
      const std::string dd = std::to_string(d);
      open_link(I.to_next[d], F.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      open_link(I.to_prev[d], F.prev_dev[d].c_str(), F.gid_index, me.prev_ip[d], key + "PREV_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      // Opposite rank: switched fleets use next_dev[d]; hairpinned switchless rings (DSGB10_RING_DIRECT=3)
      // pair opposite ranks across the same transit neighbor per domain: (rank>=2)^(d==1) selects prev_dev[d].
      if (I.direct) {
        const bool op = I.ring_opp && ((I.rank >= 2) ^ (d == 1));
        open_link(I.to_opp[d], (op ? F.prev_dev[d] : F.next_dev[d]).c_str(), F.gid_index,
                  op ? me.prev_ip[d] : me.next_ip[d], key + (op ? "PREV_IP" : "NEXT_IP") + dd, F.file,
                  I.region.ptr, I.region.size, rd());
      }
    }
    I.bootstrap();
    for (int d = 0; d < kDomains; d++) {
      connect_link(I.to_next[d], F.next_dev[d].c_str(), F.gid_index);
      connect_link(I.to_prev[d], F.prev_dev[d].c_str(), F.gid_index);
      if (I.direct) {
        const bool op = I.ring_opp && ((I.rank >= 2) ^ (d == 1));
        connect_link(I.to_opp[d], (op ? F.prev_dev[d] : F.next_dev[d]).c_str(), F.gid_index);
      }
    }
  }
  CUDA_CHECK(cudaMalloc(&I.d_seq, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&I.d_counters, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(I.d_seq, 0, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(I.d_counters, 0, 2 * sizeof(unsigned int)));

  DevChannel& D = I.dev;
  D.rank = I.rank;
  D.cap = (uint32_t)I.L.cap;
  for (int p = 0; p < kSlots; p++) {
    D.src[p][I.rank] = I.base + I.L.send[p];
    D.src[p][I.prev] = I.base + I.L.from_prev[p];
    D.src[p][I.next] = I.base + I.L.from_next[p];
    D.src[p][(I.rank + 2) % kRanks] = I.base + I.L.opp[p];
    D.wait[p][kWaitPrevA] = I.flag(p, kFromPrevA);
    D.wait[p][kWaitPrevB] = I.flag(p, kFromPrevB);
    D.wait[p][kWaitNextA] = I.flag(p, kFromNextA);
    D.wait[p][kWaitNextB] = I.flag(p, kFromNextB);
    D.wait[p][kWaitOpp0a] = I.flag(p, kOpp0a);
    D.wait[p][kWaitOpp0b] = I.flag(p, kOpp0b);
    D.wait[p][kWaitOpp1a] = I.flag(p, kOpp1a);
    D.wait[p][kWaitOpp1b] = I.flag(p, kOpp1b);
    D.post[p] = I.flag(p, kPost);
  }
  D.seq = I.d_seq;
  D.ready = I.d_seq + 1;
  D.arrive = I.d_counters;
  D.depart = I.d_counters + 1;

  I.tr.assign(o.trace > 0 ? o.trace + 2 : 0, TraceRec{});
  barrier();  // every QP is ready to receive before anyone sends
  if (o.mode != Options::kLoopNone) I.proxy = std::thread([&I] {
    int pcpu = I.opt.proxy_cpu;
    if (const char* ep = std::getenv("DSGB10_PROXY_CPU"); ep && *ep) pcpu = std::atoi(ep);
    else if (pcpu == 5 && sysconf(_SC_NPROCESSORS_ONLN) >= 20) pcpu = 19;
    const char* no_aff = std::getenv("DSGB10_NO_AFFINITY");
    if (pcpu >= 0 && pcpu < CPU_SETSIZE && !(no_aff && *no_aff && std::atoi(no_aff) != 0)) {
      cpu_set_t cs;
      CPU_ZERO(&cs);
      CPU_SET(pcpu, &cs);
      pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
#ifdef __linux__
#ifdef SYS_sched_getattr
    struct {
      uint32_t size, policy;
      uint64_t flags;
      int32_t nice;
      uint32_t prio;
      uint64_t rt, dl, per;
      uint32_t umin, umax;
    } sa{};
    sa.size = sizeof(sa);
    if (syscall(SYS_sched_getattr, 0, &sa, sizeof(sa), 0u) == 0) {
      sa.size = sizeof(sa);
      sa.flags |= 0x20ull;  // SCHED_ATTR_SIZE_VER1: uclamp_min/uclamp_max
      sa.umin = 1024u;
      syscall(SYS_sched_setattr, 0, &sa, 0u);
    }
#endif
    setpriority(PRIO_PROCESS, 0, -20);
    bool ok_fifo = false;
    if (I.opt.idle_backoff_ms > 0) {
      if (FILE* fp = std::fopen("/proc/sys/kernel/sched_rt_runtime_us", "r")) {
        long v = 0;
        if (std::fscanf(fp, "%ld", &v) == 1 && v < 0) ok_fifo = true;
        std::fclose(fp);
      }
    }
    if (ok_fifo) {
      sched_param sp{};
      sp.sched_priority = 50;
      pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp);
    }
#endif
    if (I.opt.mode == Options::kRing) I.proxy_loop();
    else I.loopback_loop();
  });
  barrier();
  if (o.verbose || I.direct)
    std::fprintf(stderr, "comm: rank %d (%s) up, region %zu bytes, cap %zu, mtu %d, inline %u%s%s\n", I.rank,
                 I.F ? I.F->rank[I.rank].name.c_str() : "loop", I.region.size, I.L.cap,
                 128 << I.to_next[0].mtu, I.to_next[0].max_inline, I.to_next[0].qpx ? " (td+qp_ex)" : "",
                 I.direct ? (I.direct_max_bytes > 0
                                 ? (I.ring_opp ? ", hybrid direct/relay (ring hairpin), merged small writes"
                                               : (I.merge ? ", hybrid direct/relay, merged small writes" : ", hybrid direct/relay"))
                                 : (I.ring_opp ? ", direct to the opposite rank (ring hairpin, no relays), merged small writes"
                                               : (I.merge ? ", direct to the opposite rank (no relays), merged small writes"
                                                          : ", direct to the opposite rank (no relays)")))
                            : "");
  if (I.direct && I.direct_max_bytes)
    std::fprintf(stderr, "comm: rank %d direct_max_bytes %u (n > %u uses 0-drop RDMA relay)\n", I.rank,
                 I.direct_max_bytes, I.direct_max_bytes);
  if (I.rs_bal || I.stats_s)
    std::fprintf(stderr, "comm: rank %d reduce-scatter domain balance %d%s, stats every %d s\n", I.rank, I.rs_bal,
                 I.direct ? "" : " (ignored: not direct)", I.stats_s);
  if (net && (I.rqp_mode || I.ro_mode || I.nslices_ax != 4 || I.nslices_rs != 4 || I.relay_slack != 1) && I.rank == 0)
    std::fprintf(stderr, "comm: fast-path rqp=%d ro=%d(hw=%d) nslice_ax=%d nslice_rs=%d rslack=%d cut=%d kSlots=%d\n",
                 I.rqp_mode, I.ro_mode, I.to_next[0].mr_ro != I.to_next[0].mr ? 1 : 0, I.nslices_ax,
                 I.nslices_rs, I.relay_slack, I.cut_from, kSlots);
}

Ring::~Ring() {
  Impl& I = *impl_;
  barrier();
  I.stop = true;
  if (I.proxy.joinable()) I.proxy.join();
  barrier();
  for (int d = 0; d < kDomains; d++) {
    close_link(I.to_next[d]);
    close_link(I.to_prev[d]);
    if (I.to_opp[d].ctx) close_link(I.to_opp[d]);
  }
  free_region(I.region);
  cudaFree(I.d_seq);
  cudaFree(I.d_counters);
  if (I.sock_next >= 0) close(I.sock_next);
  if (I.sock_prev >= 0) close(I.sock_prev);
  if (I.sock_listen >= 0) close(I.sock_listen);
}

int Ring::rank() const { return impl_->rank; }
const DevChannel& Ring::dev() const { return impl_->dev; }
ProxyStats Ring::stats() const { return impl_->st; }
const TraceRec* Ring::trace() const { return impl_->tr.empty() ? nullptr : impl_->tr.data(); }

// Rank r listens on its address towards r-1 and connects to r+1's address towards r: both on the
// cable between them. The two sockets then carry the QP details for both domains.
void Ring::Impl::bootstrap() {
  sock_listen = tcp_listen(F->rank[rank].prev_ip[0].c_str(), opt.port);
  sock_next = tcp_connect(F->rank[next].prev_ip[0].c_str(), opt.port, opt.bootstrap_timeout_s);
  set_bootstrap_timeouts(sock_next, opt.bootstrap_timeout_s);
  sock_prev = tcp_accept(sock_listen, opt.bootstrap_timeout_s);
  set_bootstrap_timeouts(sock_prev, opt.bootstrap_timeout_s);
  close(sock_listen);
  sock_listen = -1;
  PeerInfo mine_next[kDomains], mine_prev[kDomains], theirs_next[kDomains], theirs_prev[kDomains];
  for (int d = 0; d < kDomains; d++) {
    mine_next[d] = to_next[d].me;
    mine_prev[d] = to_prev[d].me;
  }
  int32_t hello[9] = {rank, (int32_t)L.cap, direct_mode, cut_from, nslices_ax, nslices_rs, ro_mode, relay_slack,
                      (int32_t)direct_max_bytes};
  int32_t got_n[9], got_p[9];
  send_all(sock_next, hello, sizeof hello);
  send_all(sock_prev, hello, sizeof hello);
  recv_all(sock_next, got_n, sizeof got_n);
  recv_all(sock_prev, got_p, sizeof got_p);
  if (got_n[0] != next || got_p[0] != prev) die("comm: ring order mismatch (%d, %d)", got_n[0], got_p[0]);
  if (got_n[1] != (int32_t)L.cap || got_p[1] != (int32_t)L.cap) die("comm: ranks disagree on cap");
  if (got_n[2] != hello[2] || got_p[2] != hello[2]) die("comm: ranks disagree on direct mode (DSGB10_RING_DIRECT)");
  if (got_n[3] != hello[3] || got_p[3] != hello[3])
    die("comm: ranks disagree on cut-through threshold (DSGB10_RING_CUT: %d/%d/%d)", hello[3], got_n[3], got_p[3]);
  if (got_n[4] != hello[4] || got_p[4] != hello[4])
    die("comm: ranks disagree on ax slices (DSGB10_RING_NSLICE_AX: %d/%d/%d)", hello[4], got_n[4], got_p[4]);
  if (got_n[5] != hello[5] || got_p[5] != hello[5])
    die("comm: ranks disagree on rs slices (DSGB10_RING_NSLICE_RS: %d/%d/%d)", hello[5], got_n[5], got_p[5]);
  if (got_n[6] != hello[6] || got_p[6] != hello[6])
    die("comm: ranks disagree on read-only mode (DSGB10_RING_RO: %d/%d/%d)", hello[6], got_n[6], got_p[6]);
  if (got_n[7] != hello[7] || got_p[7] != hello[7])
    die("comm: ranks disagree on relay slack (DSGB10_RING_RSLACK: %d/%d/%d)", hello[7], got_n[7], got_p[7]);
  if (got_n[8] != hello[8] || got_p[8] != hello[8])
    die("comm: ranks disagree on direct max bytes (DSGB10_RING_DIRECT_MAX: %u/%u/%u)", (uint32_t)hello[8],
        (uint32_t)got_n[8], (uint32_t)got_p[8]);
  send_all(sock_next, mine_next, sizeof mine_next);
  send_all(sock_prev, mine_prev, sizeof mine_prev);
  recv_all(sock_next, theirs_next, sizeof theirs_next);
  recv_all(sock_prev, theirs_prev, sizeof theirs_prev);
  for (int d = 0; d < kDomains; d++) {
    to_next[d].peer = theirs_next[d];
    to_prev[d].peer = theirs_prev[d];
  }
  if (direct) {
    // The opposite rank's queue pairs, passed two steps along the ring: each rank sends its own to next,
    // then forwards what prev sent; the second thing prev sends is the opposite rank's.
    PeerInfo mine_opp[kDomains], hop1[kDomains], hop2[kDomains];
    for (int d = 0; d < kDomains; d++) mine_opp[d] = to_opp[d].me;
    send_all(sock_next, mine_opp, sizeof mine_opp);
    recv_all(sock_prev, hop1, sizeof hop1);
    send_all(sock_next, hop1, sizeof hop1);
    recv_all(sock_prev, hop2, sizeof hop2);
    for (int d = 0; d < kDomains; d++) to_opp[d].peer = hop2[d];
  }
  set_runtime_keepalive(sock_next);
  set_runtime_keepalive(sock_prev);
}

// Token twice round the ring: the first lap proves everyone arrived, the second releases them.
void Ring::barrier() {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) return;
  char t = 0;
  for (int lap = 0; lap < 2; lap++) {
    if (I.rank == 0) {
      send_all(I.sock_next, &t, 1);
      recv_all(I.sock_prev, &t, 1);
    } else {
      recv_all(I.sock_prev, &t, 1);
      send_all(I.sock_next, &t, 1);
    }
  }
}

void Ring::allgather_host(const void* mine, void* all, size_t n) {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) {
    for (int k = 0; k < kRanks; k++) memcpy((char*)all + k * n, mine, n);
    return;
  }
  if (n > 65536) die("allgather_host: %zu bytes is too large for the bootstrap sockets", n);
  char* a = (char*)all;
  memcpy(a + I.rank * n, mine, n);
  for (int step = 0; step < kRanks - 1; step++) {
    int out = (I.rank - step + kRanks) % kRanks, in = (I.rank - step - 1 + kRanks) % kRanks;
    send_all(I.sock_next, a + out * n, n);
    recv_all(I.sock_prev, a + in * n, n);
  }
}

// 2-hop pipelined broadcast from rank 0: 0 -> {1 -> 2, 3} in 256 KiB chunks.
// Rank 0 writes next (the 2-hop critical path) before prev, pipelining both branches without deadlocking.
void Ring::bcast_host(void* data, size_t nbytes) {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing || nbytes == 0) return;
  constexpr size_t kChunk = 256 * 1024;
  uint8_t* p = static_cast<uint8_t*>(data);
  for (size_t off = 0; off < nbytes; off += kChunk) {
    const size_t n = std::min(kChunk, nbytes - off);
    if (I.rank == 0) {
      send_all(I.sock_next, p + off, n);
      send_all(I.sock_prev, p + off, n);
    } else if (I.rank == 1) {
      recv_all(I.sock_prev, p + off, n);
      send_all(I.sock_next, p + off, n);
    } else if (I.rank == 2) {
      recv_all(I.sock_prev, p + off, n);
    } else {
      recv_all(I.sock_next, p + off, n);
    }
  }
}

void Ring::bcast_host_send(const void* data, size_t nbytes) {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing || nbytes == 0) return;
  if (I.rank != 0) die("bcast_host_send: called on rank %d (rank 0 only)", I.rank);
  constexpr size_t kChunk = 256 * 1024;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  for (size_t off = 0; off < nbytes; off += kChunk) {
    const size_t n = std::min(kChunk, nbytes - off);
    send_all(I.sock_next, p + off, n);
    send_all(I.sock_prev, p + off, n);
  }
}

std::string Ring::describe() const {
  Impl& I = *impl_;
  char b[1536];
  int o = 0;
  b[0] = 0;
  auto put = [&](const char* fmt, ...) {
    if (o >= (int)sizeof b - 1) return;
    va_list ap;
    va_start(ap, fmt);
    int w = vsnprintf(b + o, sizeof b - o, fmt, ap);
    va_end(ap);
    if (w < 0) return;
    o += w;
    if (o >= (int)sizeof b) o = (int)sizeof b - 1;
  };
  put("rank %d proxy: next_post %lu relay(prev %lu next %lu) done(prev %lu next %lu) posted %lu "
      "relays %lu/%lu waits %lu retries %lu\n",
      I.rank, I.next_post, I.next_relay_prev, I.next_relay_next, I.done_relay_prev, I.done_relay_next,
      I.st.posted, I.st.relayed[0], I.st.relayed[1], I.st.relay_waits, I.st.post_retries);
  static const char* names[] = {"fromPrevA", "fromPrevB", "fromNextA", "fromNextB",
                                "opp0a",     "opp0b",     "opp1a",     "opp1b",
                                "post"};
  static const int idxs[] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB,
                             kOpp0a,     kOpp0b,     kOpp1a,     kOpp1b,
                             kPost};
  for (int p = 0; p < kSlots && o < (int)sizeof b - 1; p++) {
    put("  slot %d:", p);
    for (int k = 0; k < 9 && o < (int)sizeof b - 1; k++)
      put(" %s=%lu", names[k], (unsigned long)I.flag(p, idxs[k])->seq);
    put("\n");
  }
  return b;
}

// ---------------------------------------------------------------- proxy

void Ring::Impl::mark_relay_done(uint64_t s, uint64_t& wm, uint64_t& ma, uint64_t& mb, bool is_a, bool is_b) {
  if (s <= wm) return;
  const uint64_t diff = s - wm - 1;
  if (diff >= 64)
    die("comm: relay completion watermark lagging (wm %lu seq %lu)", (unsigned long)wm, (unsigned long)s);
  if (is_a) ma |= (1ull << diff);
  if (is_b) mb |= (1ull << diff);
  while ((ma & 1ull) && (mb & 1ull)) {
    ++wm;
    ma >>= 1;
    mb >>= 1;
  }
}

int Ring::Impl::poll(Link& l) {
  ibv_wc wc[16];
  int n = ibv_poll_cq(l.cq, 16, wc);
  if (n < 0) die("comm: poll_cq failed");
  if (n > 0) l.pending_cqe = l.pending_cqe > n ? l.pending_cqe - n : 0;
  for (int i = 0; i < n; i++) {
    if (wc[i].status != IBV_WC_SUCCESS)
      die("comm: rank %d work completion error %s (wr_id %lx)", rank, ibv_wc_status_str(wc[i].status),
          (unsigned long)wc[i].wr_id);
    uint64_t kind = wc[i].wr_id >> 56, seq = wc[i].wr_id & ((1ull << 56) - 1);
    if (kind == kWrRelayToPrev)
      mark_relay_done(seq, done_relay_prev, done_mask_prev_a, done_mask_prev_b, true, true);
    else if (kind == kWrRelayToPrevA)
      mark_relay_done(seq, done_relay_prev, done_mask_prev_a, done_mask_prev_b, true, false);
    else if (kind == kWrRelayToPrevB)
      mark_relay_done(seq, done_relay_prev, done_mask_prev_a, done_mask_prev_b, false, true);
    else if (kind == kWrRelayToNext)
      mark_relay_done(seq, done_relay_next, done_mask_next_a, done_mask_next_b, true, true);
    else if (kind == kWrRelayToNextA)
      mark_relay_done(seq, done_relay_next, done_mask_next_a, done_mask_next_b, true, false);
    else if (kind == kWrRelayToNextB)
      mark_relay_done(seq, done_relay_next, done_mask_next_a, done_mask_next_b, false, true);
    else if (kind == kWrStat) {
      StatPend& P = sp[seq % 16];
      if (++P.cqes == P.chains) P.sent_ns = now_ns();
    }
  }
  return n;
}

// Posts a chain of work requests; signals its last one if the queue has gone 256 without a
// completion (or the caller already asked for one).
bool Ring::Impl::post_chain(Link& l, ibv_send_wr* wrs, int n, bool use_rqp) {
  ibv_qp* qp = (use_rqp && l.rqp) ? l.rqp : l.qp;
  ibv_qp_ex* qpx = use_rqp ? (l.rqp ? l.rqpx : nullptr) : (l.qp ? l.qpx : nullptr);
  int& unsig = (use_rqp && l.rqp) ? l.r_unsignaled : l.unsignaled;
  unsig += n;
  bool sig = (wrs[n - 1].send_flags & IBV_SEND_SIGNALED) != 0;
  if (sig) {
    unsig = 0;
  } else if (unsig >= 256) {
    wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;
    unsig = 0;
    sig = true;
  }
  const bool time_post = opt.verbose || stats_s || !tr.empty();
  if (qpx) {
    for (;;) {
      uint64_t t0 = time_post ? now_ns() : 0;
      ibv_wr_start(qpx);
      for (int i = 0; i < n; i++) {
        qpx->wr_id = wrs[i].wr_id;
        qpx->wr_flags = wrs[i].send_flags;
        ibv_wr_rdma_write(qpx, wrs[i].wr.rdma.rkey, wrs[i].wr.rdma.remote_addr);
        const ibv_sge& sg = wrs[i].sg_list[0];
        if (wrs[i].send_flags & IBV_SEND_INLINE)
          ibv_wr_set_inline_data(qpx, reinterpret_cast<void*>(sg.addr), sg.length);
        else
          ibv_wr_set_sge(qpx, sg.lkey, sg.addr, sg.length);
      }
      int e = ibv_wr_complete(qpx);
      st.post_calls++;
      if (time_post) st.post_ns += now_ns() - t0;
      if (!e) {
        if (sig) l.pending_cqe++;
        return true;
      }
      if (e != ENOMEM) die("comm: ibv_wr_complete: %s", strerror(e));
      st.post_retries++;
      poll(l);
    }
  }
  for (int i = 0; i + 1 < n; i++) wrs[i].next = &wrs[i + 1];
  wrs[n - 1].next = nullptr;
  ibv_send_wr* bad = nullptr;
  for (;;) {
    uint64_t t0 = time_post ? now_ns() : 0;
    int e = ibv_post_send(qp, wrs, &bad);
    st.post_calls++;
    if (time_post) st.post_ns += now_ns() - t0;
    if (!e) {
      if (sig) l.pending_cqe++;
      return true;
    }
    if (e != ENOMEM) die("comm: post_send: %s", strerror(e));
    st.post_retries++;
    poll(l);
    wrs = bad;  // resume from the first request that was not taken
  }
}

namespace {
struct Chain {
  ibv_send_wr wr[2 * kMaxSlices];
  ibv_sge sg[2 * kMaxSlices];
  Flag flag[kMaxSlices];  // inline sources: copied into the request at post time
  int n = 0;
  void write(const Link& l, const uint8_t* local, uint32_t len, uint64_t remote_off, int ro_mode = 0) {
    if (!len) return;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)local;
    s.length = len;
    s.lkey = (ro_mode >= 1) ? l.mr_ro->lkey : l.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = len <= l.max_inline ? IBV_SEND_INLINE : 0;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = (ro_mode >= 2) ? l.peer.data_rkey : l.peer.rkey;
    n++;
  }
  void set_flag(const Link& l, int slot, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off) {
    flag[slot].seq = seq;
    flag[slot].nbytes = nbytes;
    flag[slot].op = op;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[slot];
    s.length = 16;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
  // Two flags that are neighbours in the region (remote_off is the first), in one inline write of the first
  // flag's line and the second's {seq, nbytes, op}.
  void set_flag_pair(const Link& l, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off) {
    for (int k = 0; k < 2; k++) {
      memset(&flag[k], 0, sizeof(Flag));
      flag[k].seq = seq;
      flag[k].nbytes = nbytes;
      flag[k].op = op;
    }
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[0];
    s.length = sizeof(Flag) + 16;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
};
}  // namespace

// This rank's contribution to collective seq goes to both neighbours (direct_segs). Each neighbour
// relays part A onward to the opposite rank, so A is sent first, with its own flag. Large
// contributions send A on domain 0 and B on domain 1 at the same time; consumers wait for both.
void Ring::Impl::post_direct(uint64_t seq, uint32_t n, uint32_t op) {
  const bool dir = use_direct(n);
  // In direct/hairpinned ring mode, the opposite rank traverses 2 hops (always the critical path).
  // Post to_opp first so it hits the wire ahead of 1-hop neighbor traffic (and runs domain 1 in parallel on small msgs).
  if (dir) post_opp(seq, n, op);
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  const bool split = n >= opt.split_domains_from;
  struct Side {
    Link* l[2];
    size_t buf, fa, fb;
    bool to_next;
  };
  const Side sides[2] = {
      {{&to_next[0], &to_next[split ? 1 : 0]}, L.from_prev[p], L.flag(p, kFromPrevA), L.flag(p, kFromPrevB), true},
      {{&to_prev[0], &to_prev[split ? 1 : 0]}, L.from_next[p], L.flag(p, kFromNextA), L.flag(p, kFromNextB), false},
  };
  static_assert(kFromPrevB == kFromPrevA + 1 && kFromNextB == kFromNextA + 1, "the A and B flags must be neighbours");
  if (!split) {
    for (const Side& sd : sides) {
      Seg a, b;
      direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);
      // Direct mode: nobody relays. An all-exchange still sends each neighbour all of it (A and B); a
      // reduce-scatter sends a neighbour only its own quarter (B), with A's flag for the waiters.
      if (dir && op == kOpReduceScatter) a.len = 0;
      Chain c;
      if (dir && merge) {
        // nobody relays, so A need not go first: the neighbour's bytes in one write, both flags in one
        if (op == kOpReduceScatter) c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off, ro_mode);
        else c.write(*sd.l[0], mine, n, sd.buf, ro_mode);
        c.set_flag_pair(*sd.l[0], seq, n, op, sd.fa);
      } else {
        c.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off, ro_mode);
        c.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off, ro_mode);
        c.set_flag(*sd.l[0], 1, seq, n, op, sd.fb);
      }
      stat_sig(c.wr[c.n - 1], seq);
      post_chain(*sd.l[0], c.wr, c.n);
    }
  } else {
    // Post both A chains (2-hop relay critical path) before both B chains.
    Chain ca[2], cb[2];
    for (int i = 0; i < 2; i++) {
      const Side& sd = sides[i];
      Seg a, b;
      direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);
      if (dir && op == kOpReduceScatter) a.len = 0;
      if (dir && op == kOpReduceScatter && rs_bal) {
        // nobody relays, so A is empty and today's B (the neighbour's whole quarter) loads domain 1 with 2.5 quarters
        // against domain 0's 0.5. Spread it: in halves (1), or next's on domain 0 and prev's on domain 1 (2). The
        // bytes land where they did; flag A follows what domain 0 carries, flag B what domain 1 carries.
        const uint32_t h = rs_bal == 1 ? split_at(b.len) : sd.to_next ? b.len : 0;
        ca[i].write(*sd.l[0], mine + b.off, h, sd.buf + b.off, ro_mode);
        ca[i].set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        cb[i].write(*sd.l[1], mine + b.off + h, b.len - h, sd.buf + b.off + h, ro_mode);
        cb[i].set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      } else if (use_cut(op, n, a.len)) {
        const int ns = slices_for(op, a.len);
        const bool remote_from_next = !sd.to_next;  // to_next writes remote's from_prev; to_prev writes remote's from_next
        for (int s = 0; s < ns; s++) {
          Seg sl = cut_slice(a, s, ns);
          ca[i].write(*sd.l[0], mine + sl.off, sl.len, sd.buf + sl.off, ro_mode);
          ca[i].set_flag(*sd.l[0], s, seq, n, op, L.flag(p, slice_flag_idx(remote_from_next, s, ns)));
        }
        cb[i].write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off, ro_mode);
        cb[i].set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      } else {
        ca[i].write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off, ro_mode);
        ca[i].set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        cb[i].write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off, ro_mode);
        cb[i].set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      }
      stat_sig(ca[i].wr[ca[i].n - 1], seq);
      stat_sig(cb[i].wr[cb[i].n - 1], seq);
    }
    post_chain(*sides[0].l[0], ca[0].wr, ca[0].n);
    post_chain(*sides[1].l[0], ca[1].wr, ca[1].n);
    post_chain(*sides[0].l[1], cb[0].wr, cb[0].n);
    post_chain(*sides[1].l[1], cb[1].wr, cb[1].n);
  }
  st.posted++;
}

// Direct mode: this rank's contribution (reduce-scatter: the opposite rank's quarter) straight into the
// opposite rank's opp buffer, at the offsets the relays would have used, then the two flags the relays
// would have set. Small ones go as one write on opt.relay_domain, so the two NIC functions share the
// three peers; large ones as two halves on the two domains, like the neighbours' parts.
void Ring::Impl::post_opp(uint64_t seq, uint32_t n, uint32_t op) {
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  uint32_t off = 0, len = n;
  if (op == kOpReduceScatter) {
    len = n / 4;
    off = (rank + 2) % kRanks * len;
  }
  static_assert(kOpp0b == kOpp0a + 1 && kOpp1b == kOpp1a + 1 && kOpp1a == kOpp0b + 1,
                "opp flags must be contiguous");
  if (n < opt.split_domains_from) {
    Link& l = to_opp[opt.relay_domain];
    Chain c;
    c.write(l, mine + off, len, L.opp[p] + off, ro_mode);
    c.set_flag_pair(l, seq, n, op, L.flag(p, kOpp0a));
    c.set_flag_pair(l, seq, n, op, L.flag(p, kOpp1a));
    stat_sig(c.wr[c.n - 1], seq);
    post_chain(l, c.wr, c.n);
  } else {
    const uint32_t h = split_at(len);
    Chain c0, c1;
    c0.write(to_opp[0], mine + off, h, L.opp[p] + off, ro_mode);
    c0.set_flag_pair(to_opp[0], seq, n, op, L.flag(p, kOpp0a));
    c1.write(to_opp[1], mine + off + h, len - h, L.opp[p] + off + h, ro_mode);
    c1.set_flag_pair(to_opp[1], seq, n, op, L.flag(p, kOpp1a));
    stat_sig(c0.wr[c0.n - 1], seq);
    stat_sig(c1.wr[c1.n - 1], seq);
    post_chain(to_opp[0], c0.wr, c0.n);
    post_chain(to_opp[1], c1.wr, c1.n);
  }
}

// Forward a neighbour's part A to the other neighbour, for whom it comes from the opposite rank:
// what next sent goes to prev as its opp flag pair, what prev sent goes to next as its opp flag pair.
// All-exchange relays alternate domains by sequence parity so multi-chunk pipelined allgathers
// balance 1:1 across the two adjacent links; reduce-scatter relays stay on the other domain,
// which then carries part A plus the relay while B has the first one to itself.
void Ring::Impl::post_relay(bool to_prev_side, uint64_t seq, uint32_t n, uint32_t op) {
  if (n > L.cap) die("comm: relay nbytes %u exceeds ring cap %zu", n, L.cap);
  static_assert(kOpp0b == kOpp0a + 1 && kOpp1b == kOpp1a + 1, "opp a/b flags must be neighbours");
  const int p = seq % kSlots;
  const Seg r = relay_seg(op, rank, to_prev_side, n, opt.rs_slow_pct);
  const int d = op == kOpReduceScatter ? 1 - opt.relay_domain : int(seq & 1);
  Chain c;
  const bool use_rqp = rqp_for(op);
  if (to_prev_side) {
    Link& l = to_prev[d];
    c.write(l, base + L.from_next[p] + r.off, r.len, L.opp[p] + r.off, ro_mode);
    c.set_flag_pair(l, seq, n, op, L.flag(p, kOpp0a));
    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
    c.wr[c.n - 1].wr_id = wr_id(kWrRelayToPrev, seq);
    post_chain(l, c.wr, c.n, use_rqp);
    st.relayed[0]++;
  } else {
    Link& l = to_next[d];
    c.write(l, base + L.from_prev[p] + r.off, r.len, L.opp[p] + r.off, ro_mode);
    c.set_flag_pair(l, seq, n, op, L.flag(p, kOpp1a));
    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
    c.wr[c.n - 1].wr_id = wr_id(kWrRelayToNext, seq);
    post_chain(l, c.wr, c.n, use_rqp);
    st.relayed[1]++;
  }
}

void Ring::Impl::post_relay_slices(bool to_prev_side, uint64_t seq, uint32_t n, uint32_t op, int s_beg, int s_end,
                                   int ns) {
  if (n > L.cap) die("comm: relay_slices nbytes %u exceeds ring cap %zu", n, L.cap);
  const int p = seq % kSlots;
  const Seg r = relay_seg(op, rank, to_prev_side, n, opt.rs_slow_pct);
  const uint8_t* src_base = base + (to_prev_side ? L.from_next[p] : L.from_prev[p]);
  const bool use_rqp = rqp_for(op);
  if (op == kOpReduceScatter) {
    // Reduce-scatter: all relay slices go on domain 0 (1.0q / 1.0q) and are contiguous -> coalesce [s_beg, s_end).
    const int d = 1 - opt.relay_domain;
    Link& l = to_prev_side ? to_prev[d] : to_next[d];
    const Seg first = cut_slice(r, s_beg, ns), last = cut_slice(r, s_end - 1, ns);
    const uint32_t off = first.off, len = (last.off + last.len) - first.off;
    Chain c;
    c.write(l, src_base + off, len, L.opp[p] + off, ro_mode);
    if (s_end == ns) {
      c.set_flag_pair(l, seq, n, op, L.flag(p, to_prev_side ? kOpp0a : kOpp1a));
      c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
      c.wr[c.n - 1].wr_id = wr_id(to_prev_side ? kWrRelayToPrev : kWrRelayToNext, seq);
      st.relayed[to_prev_side ? 0 : 1]++;
    }
    if (c.n > 0) post_chain(l, c.wr, c.n, use_rqp);
  } else {
    // All-exchange: alternate relay slices across both domains (0.75n / 0.75n) and batch ready slices per domain.
    const int de = opt.relay_domain, do_ = 1 - opt.relay_domain;
    Link& le = to_prev_side ? to_prev[de] : to_next[de];
    Link& lo = to_prev_side ? to_prev[do_] : to_next[do_];
    Chain ce, co;
    for (int s = s_beg; s < s_end; ++s) {
      const Seg sl = cut_slice(r, s, ns);
      if ((s & 1) == 0) {
        ce.write(le, src_base + sl.off, sl.len, L.opp[p] + sl.off, ro_mode);
        if (s + 2 == ns) {
          ce.set_flag(le, 0, seq, n, op, L.flag(p, to_prev_side ? kOpp0a : kOpp1a));
          ce.wr[ce.n - 1].send_flags |= IBV_SEND_SIGNALED;
          ce.wr[ce.n - 1].wr_id = wr_id(to_prev_side ? kWrRelayToPrevA : kWrRelayToNextA, seq);
        }
      } else {
        co.write(lo, src_base + sl.off, sl.len, L.opp[p] + sl.off, ro_mode);
        if (s + 1 == ns) {
          co.set_flag(lo, 0, seq, n, op, L.flag(p, to_prev_side ? kOpp0b : kOpp1b));
          co.wr[co.n - 1].send_flags |= IBV_SEND_SIGNALED;
          co.wr[co.n - 1].wr_id = wr_id(to_prev_side ? kWrRelayToPrevB : kWrRelayToNextB, seq);
          st.relayed[to_prev_side ? 0 : 1]++;
        }
      }
    }
    if (ce.n > 0) post_chain(le, ce.wr, ce.n, use_rqp);
    if (co.n > 0) post_chain(lo, co.wr, co.n, use_rqp);
  }
}

// Statistics (Options::stats_s), direct mode. Per collective, on this box's clock: `sent` = own doorbell seen -> the
// last of this rank's writes acknowledged (its data is in every peer's memory: time on the wire, with the peers'
// traffic on the same ports); `all` = own doorbell -> the last of the six arrival flags (what a kernel that posts and
// then waits sees; 0 and counted as `laggard` when everything was here before this rank posted); `lag` = all - sent
// when positive (the peers posted later than this rank, or their path was slower); `early` = how long before this
// rank's own post the last flag arrived, for the laggard ones; `gap` = the previous collective's last arrival -> this
// doorbell (the GPU side: reduce, compute, copy in; `piped` counts posts made before the previous one had arrived).
void Ring::Impl::stat_step() {
  static const int ks[kNumWait] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB,
                                   kOpp0a,     kOpp0b,     kOpp1a,     kOpp1b};
  {
    StatPend& A = sp[stat_arrival % 16];
    const int p = stat_arrival % kSlots;
    for (int k = 0; k < kNumWait; k++)
      if (!(A.got >> k & 1) && load_acquire(&flag(p, ks[k])->seq) == stat_arrival) {
        A.got |= 1 << k;
        A.last_arr = now_ns();
        if (!A.first_arr) A.first_arr = A.last_arr;
      }
    if (A.got == (1 << kNumWait) - 1) {
      A.got |= 1 << kNumWait;  // complete
      stat_arrival++;
    }
  }
  while (stat_fin < next_post && stat_fin < stat_arrival && sp[stat_fin % 16].sent_ns) {
    StatPend& P = sp[stat_fin % 16];
    int b = 0;
    while (b < 32 && (1u << b) < P.nbytes) b++;
    StatBucket& B = sb[P.op == kOpReduceScatter][b];
    B.n++, B.bytes += P.nbytes;
    B.sent_ns += P.sent_ns - P.post_ns;
    if (P.last_arr > P.post_ns) {
      B.all_ns += P.last_arr - P.post_ns;
      if (P.last_arr > P.sent_ns) B.lag_ns += P.last_arr - P.sent_ns;
    } else {
      B.laggard++, B.early_ns += P.post_ns - P.last_arr;
    }
    if (stat_prev_last) {
      if (P.post_ns >= stat_prev_last) {
        const uint64_t g = P.post_ns - stat_prev_last;
        if (g < 50000000ull) B.gap_ns += g;  // not the idle time
        B.gh[g < 25000 ? 0 : g < 100000 ? 1 : g < 1000000 ? 2 : 3]++;
        if (g < 1000000) B.gs_ns += g;
      } else {
        B.piped++;
      }
    }
    stat_prev_last = P.last_arr;
    P.got = 0, P.first_arr = P.last_arr = 0;
    stat_fin++, stat_n++;
  }
  if (!(++stat_last_print & 0xfff)) {
    static uint64_t next_ns = 0;
    const uint64_t t = now_ns();
    if (!next_ns) next_ns = t + (uint64_t)stats_s * 1000000000ull;
    if (t >= next_ns) {
      next_ns = t + (uint64_t)stats_s * 1000000000ull;
      if (stat_n != stat_printed_n) stat_print();
      stat_printed_n = stat_n;
    }
  }
}

void Ring::Impl::stat_print() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  for (int o = 0; o < 2; o++)
    for (int b = 0; b <= 32; b++) {
      const StatBucket& B = sb[o][b];
      if (!B.n) continue;
      std::fprintf(stderr,
                   "comm-stats t=%ld rank=%d op=%s le=%u n=%lu bytes=%lu all_us=%.0f sent_us=%.0f lag_us=%.0f gap_us=%.0f "
                   "early_us=%.0f piped=%lu laggard=%lu g25=%lu g100=%lu g1000=%lu gmore=%lu gshort_us=%.0f\n",
                   (long)ts.tv_sec, rank, o ? "rs" : "ax", b >= 32 ? 0xffffffffu : 1u << b, (unsigned long)B.n,
                   (unsigned long)B.bytes, B.all_ns / 1e3, B.sent_ns / 1e3, B.lag_ns / 1e3, B.gap_ns / 1e3, B.early_ns / 1e3,
                   (unsigned long)B.piped, (unsigned long)B.laggard, (unsigned long)B.gh[0], (unsigned long)B.gh[1],
                   (unsigned long)B.gh[2], (unsigned long)B.gh[3], B.gs_ns / 1e3);
    }
}

// Diagnostics: answer each GPU post by setting the eight wait flags locally.
void Ring::Impl::loopback_loop() {
  const uint64_t backoff_ns = (uint64_t)opt.idle_backoff_ms * 1000000ull;
  uint64_t last_work = backoff_ns ? now_ns() : 0;
  unsigned rounds = 0;
  bool worked = false;
  while (!stop.load(std::memory_order_relaxed)) {
    Flag* f = flag(next_post % kSlots, kPost);
    if (load_acquire(&f->seq) == next_post) {
      const int p = next_post % kSlots;
      for (int k : {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0a, kOpp0b, kOpp1a, kOpp1b})
        __atomic_store_n(&flag(p, k)->seq, next_post, __ATOMIC_RELEASE);
      st.posted++;
      next_post++;
      worked = true;
    }
    if (backoff_ns && ++rounds == 1024) {
      rounds = 0;
      const uint64_t t = now_ns();
      if (worked) {
        last_work = t;
        worked = false;
      } else {
        const uint64_t idle_ns = t > last_work ? t - last_work : 0;
        const int sleep_us = ring_idle_sleep_us(idle_ns, backoff_ns, opt.idle_poll_us);
        if (sleep_us > 0) {
          usleep(sleep_us);
          rounds = 1023;  // backed off: check after every round
        }
      }
    }
  }
}

// One thread, busy-polling: the GPU's doorbell, the two neighbours' "part A arrived" flags, and the
// completion queues. A relay of collective s may only be posted once the relay of s - 1 in the
// other direction has completed. The neighbour that next overwrites the buffer relay s - 1 read
// from (with s - 1 + kSlots) must first consume s, which needs relay s: so by then this rank's NIC
// is done with that buffer. The thread spins while there is traffic; after opt.idle_backoff_ms
// without any, it backs off in 3 tiers via ring_idle_sleep_us (checked every 1024 rounds, off the
// hot path).
void Ring::Impl::proxy_loop() {
  const uint64_t backoff_ns = (uint64_t)opt.idle_backoff_ms * 1000000ull;
  uint64_t last_work = now_ns();
  unsigned rounds = 0;
  bool worked = false;
  while (!stop.load(std::memory_order_relaxed)) {
    if (!direct || direct_max_bytes > 0) {
      const int p = next_relay_prev % kSlots;
      if (relay_slice_prev == 0) {
        Flag* fa_chk = flag(p, kFromNextA);
        if (direct && direct_max_bytes > 0 && load_acquire(&fa_chk->seq) == next_relay_prev &&
            use_direct(load_relaxed(&fa_chk->nbytes))) {
          if (done_relay_prev + 1 < next_relay_prev) {
            for (int d = 0; d < kDomains; d++)
              if (to_prev[d].pending_cqe > 0 && poll(to_prev[d])) worked = true;
          }
          if (done_relay_prev + (uint64_t)kSlots >= next_relay_prev) {
            mark_relay_done(next_relay_prev, done_relay_prev, done_mask_prev_a, done_mask_prev_b, true, true);
            next_relay_prev++;
            worked = true;
          }
        } else {
          if (done_relay_next + (uint64_t)relay_slack < next_relay_prev) {
            for (int d = 0; d < kDomains; d++)
              if (to_next[d].pending_cqe > 0 && poll(to_next[d])) worked = true;
          }
          if (done_relay_next + (uint64_t)relay_slack >= next_relay_prev) {
            Flag* f0 = flag(p, kFromNextA0);
            Flag* fa = flag(p, kFromNextA);
            if (load_acquire(&f0->seq) == next_relay_prev) {
              relay_n_prev = load_relaxed(&f0->nbytes);
              relay_op_prev = load_relaxed(&f0->op);
              const Seg r = relay_seg(relay_op_prev, rank, true, relay_n_prev, opt.rs_slow_pct);
              relay_ns_prev = slices_for(relay_op_prev, r.len);
              int s_end = 1;
              while (s_end < relay_ns_prev &&
                     load_acquire(&flag(p, slice_flag_idx(true, s_end, relay_ns_prev))->seq) == next_relay_prev)
                s_end++;
              io_fence();
              post_relay_slices(true, next_relay_prev, relay_n_prev, relay_op_prev, 0, s_end, relay_ns_prev);
              if (next_relay_prev < tr.size()) tr[next_relay_prev].relay[0] = now_ns();
              if (s_end == relay_ns_prev) {
                relay_slice_prev = 0;
                next_relay_prev++;
              } else {
                relay_slice_prev = s_end;
              }
              worked = true;
            } else if (load_acquire(&fa->seq) == next_relay_prev) {
              const uint32_t nb = load_relaxed(&fa->nbytes), op = load_relaxed(&fa->op);
              if (!use_direct(nb)) {
                const Seg r = relay_seg(op, rank, true, nb, opt.rs_slow_pct);
                if (!use_cut(op, nb, r.len)) {
                  io_fence();
                  post_relay(true, next_relay_prev, nb, op);
                  if (next_relay_prev < tr.size()) tr[next_relay_prev].relay[0] = now_ns();
                  next_relay_prev++;
                  worked = true;
                }
              }
            }
          } else if (held_prev != next_relay_prev) {
            Flag* f0_wait = flag(p, kFromNextA0);
            Flag* fa_wait = flag(p, kFromNextA);
            const bool a0_wait = (load_acquire(&f0_wait->seq) == next_relay_prev);
            const bool a_wait =
                (load_acquire(&fa_wait->seq) == next_relay_prev && !use_direct(load_relaxed(&fa_wait->nbytes)));
            if (a0_wait || a_wait) {
              held_prev = next_relay_prev;
              st.relay_waits++;
            }
          }
        }
      } else {
        int s_end = relay_slice_prev;
        while (s_end < relay_ns_prev &&
               load_acquire(&flag(p, slice_flag_idx(true, s_end, relay_ns_prev))->seq) == next_relay_prev)
          s_end++;
        if (s_end > relay_slice_prev) {
          io_fence();
          post_relay_slices(true, next_relay_prev, relay_n_prev, relay_op_prev, relay_slice_prev, s_end, relay_ns_prev);
          if (s_end == relay_ns_prev) {
            relay_slice_prev = 0;
            next_relay_prev++;
          } else {
            relay_slice_prev = s_end;
          }
          worked = true;
        }
      }
    }
    if (!direct || direct_max_bytes > 0) {
      const int p = next_relay_next % kSlots;
      if (relay_slice_next == 0) {
        Flag* fa_chk = flag(p, kFromPrevA);
        if (direct && direct_max_bytes > 0 && load_acquire(&fa_chk->seq) == next_relay_next &&
            use_direct(load_relaxed(&fa_chk->nbytes))) {
          if (done_relay_next + 1 < next_relay_next) {
            for (int d = 0; d < kDomains; d++)
              if (to_next[d].pending_cqe > 0 && poll(to_next[d])) worked = true;
          }
          if (done_relay_next + (uint64_t)kSlots >= next_relay_next) {
            mark_relay_done(next_relay_next, done_relay_next, done_mask_next_a, done_mask_next_b, true, true);
            next_relay_next++;
            worked = true;
          }
        } else {
          if (done_relay_prev + (uint64_t)relay_slack < next_relay_next) {
            for (int d = 0; d < kDomains; d++)
              if (to_prev[d].pending_cqe > 0 && poll(to_prev[d])) worked = true;
          }
          if (done_relay_prev + (uint64_t)relay_slack >= next_relay_next) {
            Flag* f0 = flag(p, kFromPrevA0);
            Flag* fa = flag(p, kFromPrevA);
            if (load_acquire(&f0->seq) == next_relay_next) {
              relay_n_next = load_relaxed(&f0->nbytes);
              relay_op_next = load_relaxed(&f0->op);
              const Seg r = relay_seg(relay_op_next, rank, false, relay_n_next, opt.rs_slow_pct);
              relay_ns_next = slices_for(relay_op_next, r.len);
              int s_end = 1;
              while (s_end < relay_ns_next &&
                     load_acquire(&flag(p, slice_flag_idx(false, s_end, relay_ns_next))->seq) == next_relay_next)
                s_end++;
              io_fence();
              post_relay_slices(false, next_relay_next, relay_n_next, relay_op_next, 0, s_end, relay_ns_next);
              if (next_relay_next < tr.size()) tr[next_relay_next].relay[1] = now_ns();
              if (s_end == relay_ns_next) {
                relay_slice_next = 0;
                next_relay_next++;
              } else {
                relay_slice_next = s_end;
              }
              worked = true;
            } else if (load_acquire(&fa->seq) == next_relay_next) {
              const uint32_t nb = load_relaxed(&fa->nbytes), op = load_relaxed(&fa->op);
              if (!use_direct(nb)) {
                const Seg r = relay_seg(op, rank, false, nb, opt.rs_slow_pct);
                if (!use_cut(op, nb, r.len)) {
                  io_fence();
                  post_relay(false, next_relay_next, nb, op);
                  if (next_relay_next < tr.size()) tr[next_relay_next].relay[1] = now_ns();
                  next_relay_next++;
                  worked = true;
                }
              }
            }
          } else if (held_next != next_relay_next) {
            Flag* f0_wait = flag(p, kFromPrevA0);
            Flag* fa_wait = flag(p, kFromPrevA);
            const bool a0_wait = (load_acquire(&f0_wait->seq) == next_relay_next);
            const bool a_wait =
                (load_acquire(&fa_wait->seq) == next_relay_next && !use_direct(load_relaxed(&fa_wait->nbytes)));
            if (a0_wait || a_wait) {
              held_next = next_relay_next;
              st.relay_waits++;
            }
          }
        }
      } else {
        int s_end = relay_slice_next;
        while (s_end < relay_ns_next &&
               load_acquire(&flag(p, slice_flag_idx(false, s_end, relay_ns_next))->seq) == next_relay_next)
          s_end++;
        if (s_end > relay_slice_next) {
          io_fence();
          post_relay_slices(false, next_relay_next, relay_n_next, relay_op_next, relay_slice_next, s_end, relay_ns_next);
          if (s_end == relay_ns_next) {
            relay_slice_next = 0;
            next_relay_next++;
          } else {
            relay_slice_next = s_end;
          }
          worked = true;
        }
      }
    }
    {
      Flag* f = flag(next_post % kSlots, kPost);
      if (load_acquire(&f->seq) == next_post) {
        bool can_post = true;
        if (direct && direct_max_bytes > 0) {
          const uint64_t eff_slack = (uint64_t)std::min(relay_slack, std::max(1, kSlots - 2));
          if (done_relay_prev + eff_slack < next_post || done_relay_next + eff_slack < next_post) {
            for (int d = 0; d < kDomains; d++) {
              if (poll(to_prev[d])) worked = true;
              if (poll(to_next[d])) worked = true;
            }
            if (done_relay_prev + eff_slack < next_post || done_relay_next + eff_slack < next_post)
              can_post = false;
          }
        }
        if (can_post) {
          io_fence();
          if (next_post < tr.size()) tr[next_post].post = now_ns();
          if (stats_s) {
            StatPend& P = sp[next_post % 16];
            P.post_ns = now_ns(), P.sent_ns = 0, P.chains = P.cqes = 0;
            P.nbytes = load_relaxed(&f->nbytes), P.op = load_relaxed(&f->op);
          }
          post_direct(next_post, load_relaxed(&f->nbytes), load_relaxed(&f->op));
          next_post++;
          worked = true;
        }
      }
    }
    for (int d = 0; d < kDomains; d++) {
      if (to_next[d].pending_cqe > 0 && poll(to_next[d])) worked = true;
      if (to_prev[d].pending_cqe > 0 && poll(to_prev[d])) worked = true;
      if (direct && to_opp[d].pending_cqe > 0 && poll(to_opp[d])) worked = true;
    }
    if (++rounds == 1024) {
      rounds = 0;
      // Periodic error-CQE safety sweep on all links (even unsignaled error CQEs are caught promptly).
      for (int d = 0; d < kDomains; d++) {
        if (poll(to_next[d])) worked = true;
        if (poll(to_prev[d])) worked = true;
        if (direct && poll(to_opp[d])) worked = true;
      }
      if (backoff_ns) {
        const uint64_t t = now_ns();
        if (worked) {
          last_work = t;
          worked = false;
        } else {
          const uint64_t idle_ns = t > last_work ? t - last_work : 0;
          const int sleep_us = ring_idle_sleep_us(idle_ns, backoff_ns, opt.idle_poll_us);
          if (sleep_us > 0) {
            usleep(sleep_us);
            rounds = 1023;  // backed off: check after every round
          }
        }
      }
    }
    if (stats_s) stat_step();
    if (next_arrival < tr.size()) {
      const int p = next_arrival % kSlots;
      static const int ks[kNumWait] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB,
                                       kOpp0a,     kOpp0b,     kOpp1a,     kOpp1b};
      int got = 0;
      for (int k = 0; k < kNumWait; k++) {
        uint64_t& t = tr[next_arrival].arrive[k];
        if (!t && load_acquire(&flag(p, ks[k])->seq) == next_arrival) t = now_ns();
        got += t != 0;
      }
      if (got == kNumWait) next_arrival++;
    }
  }
  if (stats_s && stat_n != stat_printed_n) stat_print();
}

}  // namespace comm
