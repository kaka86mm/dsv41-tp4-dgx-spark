// Rank 0 as a server (serve.h, docs/protocol.md).
//
// Threads: the reader takes the front-end's frames (a new connection replaces the old one, whose
// requests then count as cancelled); the writer sends HELLO / TOKENS / DONE, so the engine never
// blocks on the socket; the engine (the caller's thread) runs the requests, every model call mirrored on
// the other ranks by a command (cmd.h).
//
// Scheduling (docs/batching.md, B1 and B2). A request's first run prefills its prompt into a session slot
// and sends its first token; then it decodes with the others, as many as there are slots, a row each
// per step (batch_loop), or alone through the speculative loop (with drafts). A request that comes while
// others decode pauses them (prefill first), if it can have a slot: a free one, one whose session no
// request uses, or, with time-slicing (--slice), the slot of the paused request whose turn comes last.
// While more requests decode than there are slots, they take turns of --slice tokens. One slot is B1:
// one request decodes at a time, and a new one pauses it.
//
// Sessions. Each slot's working state (window rings, compressor carries, compressed caches) belongs to
// one session, live there. Every other kept session lives in the store (state.cu): its compressed
// caches by pages, an end snapshot (the whole ring and the carries at its last position) and window
// snapshots (the ring's last 128 positions) at the end of its last prompt and every snap_every positions,
// thinned further back (keep_snap). A request continues from the longest common prefix p of the session's history and its prompt
// (at most n - 1: the last prompt position runs again for its logits), restarting at the largest
// position q <= p from which the state can be rebuilt exactly:
//   - live: the working ring still holds q - 127 .. q - 1 when q >= E - 128 (E: the history's end),
//     and a ratio-2 entry completing at an odd q finds q - 1's projection in the carry when q - 1 >= E - 16;
//   - the end snapshot: the same about its position;
//   - a window snapshot at s: q = s (s even) or s - 1 (no carry is kept with it, so q is even);
//   - otherwise q = 0.
// The compressed caches are per position and append-only: entries below q are kept as they are (in the
// working buffers, or loaded from the store's pages); entries from q on are rewritten as the prefill
// passes them, and no row reads an entry beyond its own position.
// The ring's entries are exact for positions [max(lo, w - 256), end) and the carries' for [max(clo,
// w - 16), end): lo is where the state's lineage begins (a restored snapshot's first position), w past
// the last position anything wrote (a queued step, rejected drafts, the draft module's block keys).
// The draft module's windows (DSpark) follow the ring: every snapshot and restart carries them.
//
// CED (ServeOptions::ced, docs/ced.md): a turn of at least 128 new positions (n - q >= 128) runs the
// encoder over them and replays the decoder over [n - 128, n) from fresh rings, so it needs only the
// encoder's state at q; a shorter one runs every layer (an exact continuation) and needs the decoder
// layers' rings too. Those are not valid everywhere: window snapshots taken inside a CED prefill hold
// the encoder's rings only (Session::enc_snaps), and the live rings are valid from dec_lo on (from the
// replay's first position after a CED turn; nowhere after a cancelled one). The draft module's windows
// are the decoder's: the replay seeds them, and the encoder's snapshots hold none.
//
// Kept sessions (docs/engine.md): a planned stop moves the sessions to the disk tier and every rank
// indexes its file (state.cu); this server writes their histories beside it (keep). The next start
// whose store reused those files reads them back in (load_kept), and the front-end's session ids find
// their sessions as before the stop.
#include "dspark/dspark.h"
#include "server/serve.h"

#include <malloc.h>
#include "server/copy.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <unordered_set>
#include <vector>

#include <cuda_profiler_api.h>

#include "common/check.h"
#include "model/nvtx.h"
#include "common/frontend_protocol.h"
#include "common/keepfile.h"

namespace srv {
namespace {

// Image rows plus room for a 1M-token prompt and framing; matches frontend/src/protocol.rs.
constexpr uint32_t kMaxFrame = fe::kMaxImages * fe::kMaxImageRows * fe::kImageDim * 2u + (8u << 20);
static_assert(fe::kMaxImages <= 128);
constexpr int kIoCpu = 12;

std::atomic<bool> g_stop{false};
bool g_prof = false;  // rank 0 opened nsys's capture range (--profile-from-req)
void on_signal(int) { g_stop = true; }

bool read_all(int fd, void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  while (n > 0) {
    const ssize_t r = read(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

bool write_all(int fd, const void* p, size_t n) {
  auto* b = static_cast<const char*>(p);
  while (n > 0) {
    const ssize_t r = write(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

uint64_t us(double s) { return s > 0 ? uint64_t(s * 1e6) : 0; }

double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// P/D coexistence: live-reloadable prefill yield policy (rank 0 only; never in kRunEnv).
void read_live_pd_yield(int& y_chunk, int& y_steps, int& y_admit) {
  static const int env_chunk = [] {
    const char* e = std::getenv("DSGB10_PF_YIELD_CHUNK");
    return e ? std::max(0, std::atoi(e)) : 0;
  }();
  static const int env_steps = [] {
    const char* e = std::getenv("DSGB10_PF_YIELD_STEPS");
    return e ? std::clamp(std::atoi(e), 1, 64) : 2;
  }();
  static const int env_admit = [] {
    const char* e = std::getenv("DSGB10_PF_YIELD_ADMIT_MAX_TOK");
    return e ? std::clamp(std::atoi(e), 0, 4096) : 0;
  }();
  static const char* pf_path = std::getenv("DSGB10_PD_POLICY_FILE");
  static double last_chk = 0.0;
  static time_t last_mt_sec = 0;
  static long last_mt_nsec = -1;
  static off_t last_size = -1;
  static ino_t last_ino = 0;
  static int c_chunk = env_chunk;
  static int c_steps = env_steps;
  static int c_admit = env_admit;
  const double now = now_s();
  if (pf_path && *pf_path && (now - last_chk >= 0.2 || last_chk == 0.0)) {
    last_chk = now;
    struct stat st_buf{};
    if (stat(pf_path, &st_buf) == 0) {
#if defined(__APPLE__)
      const time_t mt_sec = st_buf.st_mtimespec.tv_sec;
      const long mt_nsec = st_buf.st_mtimespec.tv_nsec;
#else
      const time_t mt_sec = st_buf.st_mtim.tv_sec;
      const long mt_nsec = st_buf.st_mtim.tv_nsec;
#endif
      if (mt_sec != last_mt_sec || mt_nsec != last_mt_nsec || st_buf.st_size != last_size ||
          st_buf.st_ino != last_ino) {
        std::ifstream ifs(pf_path);
        if (ifs.is_open()) {
          last_mt_sec = mt_sec;
          last_mt_nsec = mt_nsec;
          last_size = st_buf.st_size;
          last_ino = st_buf.st_ino;
          std::string line, mode;
          int burst = 1, mins = 1;
          bool has_chunk = false, has_steps = false, has_admit = false;
          int ov_chunk = 0, ov_steps = 0, ov_admit = 0;
          auto trim = [](std::string& s) {
            size_t a = 0, b = s.size();
            while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
            while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
            if (a > 0 || b < s.size()) s = s.substr(a, b - a);
          };
          auto parse_int = [](const std::string& s, int& out) -> bool {
            errno = 0;
            char* end = nullptr;
            const long v = std::strtol(s.c_str(), &end, 10);
            if (end == s.c_str()) return false;
            while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
            if (*end != '\0') return false;
            if (errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
            out = (int)v;
            return true;
          };
          while (std::getline(ifs, line)) {
            const auto hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            trim(line);
            if (line.empty()) continue;
            const auto eq = line.find('=');
            if (eq == std::string::npos) continue;
            std::string k = line.substr(0, eq), v = line.substr(eq + 1);
            trim(k);
            trim(v);
            if (k == "mode") {
              mode = v;
              continue;
            }
            if (k != "burst_steps" && k != "min_steps" && k != "yield_chunk" && k != "yield_steps" &&
                k != "yield_admit_max_tok")
              continue;
            int iv = 0;
            if (!parse_int(v, iv)) {
              std::printf("serve: pd-policy ignoring invalid %s=%s\n", k.c_str(), v.c_str());
              continue;
            }
            if (k == "burst_steps") burst = std::clamp(iv, 1, 64);
            else if (k == "min_steps") mins = std::max(0, iv);
            else if (k == "yield_chunk") has_chunk = true, ov_chunk = std::max(0, iv);
            else if (k == "yield_steps") has_steps = true, ov_steps = std::clamp(iv, 1, 64);
            else has_admit = true, ov_admit = std::clamp(iv, 0, 4096);
          }
          if (mode == "prefill") { c_chunk = 0; c_steps = 1; c_admit = 0; }
          else if (mode == "auto") { c_chunk = 16384; c_steps = 2; c_admit = 4096; }
          else if (mode == "decode") { c_chunk = 8192; c_steps = 3; c_admit = 4096; }
          else if (mode == "custom") { c_chunk = (mins > 0 ? 16384 : 0); c_steps = std::max(1, burst); c_admit = (mins > 0 ? env_admit : 0); }
          else { c_chunk = env_chunk; c_steps = env_steps; c_admit = env_admit; }
          if (has_chunk) c_chunk = ov_chunk;
          if (has_steps) c_steps = ov_steps;
          if (has_admit) c_admit = ov_admit;
          if (c_chunk == 0) c_admit = 0;
          std::printf("serve: pd-policy reload mode=%s pf_yield_chunk=%d pf_yield_steps=%d pf_yield_admit=%d\n",
                      mode.c_str(), c_chunk, c_steps, c_admit);
        }
      }
    } else if (last_mt_nsec != -1 || last_size != -1) {
      last_mt_sec = 0;
      last_mt_nsec = -1;
      last_size = -1;
      last_ino = 0;
      c_chunk = env_chunk;
      c_steps = env_steps;
      c_admit = env_admit;
      std::printf("serve: pd-policy removed; revert pf_yield_chunk=%d pf_yield_steps=%d pf_yield_admit=%d\n",
                  c_chunk, c_steps, c_admit);
    }
  }
  y_chunk = c_chunk;
  y_steps = c_steps;
  y_admit = c_admit;
}

// A cancelled mid-prefill request keeps its computed prefix state in its session when it computed at least this many tokens.
int cancel_keep_min_tok() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_CANCEL_KEEP_MIN_TOK");
    return e ? std::max(0, std::atoi(e)) : 16384;
  }();
  return v;
}

// One front-end connection. Once it is closed or replaced its requests count as cancelled and frames
// for it are dropped; the descriptor closes with the last reference.
struct Conn {
  const int fd;
  std::atomic<bool> dead{false};
  std::mutex mu;
  std::set<uint64_t> cancel;  // CANCELs received (ids are per connection)
  explicit Conn(int f) : fd(f) {}
  ~Conn() { close(fd); }
  void kill() {
    if (!dead.exchange(true)) shutdown(fd, SHUT_RDWR);
  }
};
using ConnP = std::shared_ptr<Conn>;

struct Request {
  ConnP conn;
  fe::SubmitHeader h{};
  std::vector<int32_t> stop, prompt;
  double t_recv = 0;
  // vision (fe::kFlagImages): the image spans and their rows, bf16 [sum rows][kImageDim]; empty for text
  std::vector<fe::ImageSpan> spans;
  std::vector<uint8_t> span_present;  // sparse vision: 1 where spans[i]'s rows follow img; all-1 for dense
  std::vector<uint16_t> img;
  std::vector<int32_t> pred;  // copy drafts (fe::kFlagPrediction): the client's prediction as token ids
};

struct Event {
  bool release = false;
  uint64_t session = 0;  // release
  Request rq;            // submit
  size_t bytes = 0;      // accounted queue bytes
};

// A frame: header, fixed struct, then arrays.
struct Frame {
  std::vector<char> buf;
  explicit Frame(uint16_t type) : buf(sizeof(fe::FrameHeader)) {
    const fe::FrameHeader h{0, type, 0};
    std::memcpy(buf.data(), &h, sizeof h);
  }
  template <class T>
  Frame& add(const T* p, size_t n = 1) {
    const char* c = reinterpret_cast<const char*>(p);
    buf.insert(buf.end(), c, c + n * sizeof(T));
    return *this;
  }
  std::vector<char> take() {
    const uint32_t size = uint32_t(buf.size() - sizeof(fe::FrameHeader));
    std::memcpy(buf.data(), &size, sizeof size);
    return std::move(buf);
  }
};

class Io {
 public:
  Io(const std::string& path, std::vector<char> hello) : path_(path), hello_(std::move(hello)) {
    lfd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (lfd_ < 0 || path.size() >= sizeof addr.sun_path) die("serve: cannot make the socket %s", path.c_str());
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    unlink(path.c_str());
    const mode_t old = umask(0177);  // the socket is created 0600
    const int rc = bind(lfd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
    umask(old);
    if (rc != 0 || listen(lfd_, 4) != 0) die("serve: cannot listen on %s: %s", path.c_str(), std::strerror(errno));
    chmod(path.c_str(), 0600);
    rd_ = std::thread([this] {
      pin_self(kIoCpu);
      reader();
    });
    wr_ = std::thread([this] {
      pin_self(kIoCpu);
      writer();
    });
  }
  ~Io() {
    stop_ = true;
    {
      ConnP c;
      {
        std::lock_guard<std::mutex> l(cur_mu_);
        c = cur_;
      }
      if (c) shutdown(c->fd, SHUT_RDWR);
    }
    if (lfd_ >= 0) shutdown(lfd_, SHUT_RDWR);
    wcv_.notify_all();
    rd_.join();
    {
      ConnP c;
      {
        std::lock_guard<std::mutex> l(cur_mu_);
        c = cur_;
      }
      if (c) shutdown(c->fd, SHUT_RDWR);
    }
    wr_.join();
    close(lfd_);
    unlink(path_.c_str());
  }
  bool pop(Event& e, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    if (!cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return !ev_.empty(); })) return false;
    e = std::move(ev_.front());
    ev_bytes_ -= std::min(ev_bytes_, e.bytes);
    ev_.pop_front();
    return true;
  }
  // a SUBMIT waits to be taken (time-slicing pauses the decode in flight for it)
  bool submit_waiting() {
    std::lock_guard<std::mutex> l(mu_);
    for (const Event& e : ev_)
      if (!e.release && !e.rq.conn->dead) return true;
    return false;
  }
  // a SUBMIT waits that is not for a session already in flight (can actually pause for its run)
  bool submit_waiting_runnable(const std::set<uint64_t>& flying) {
    std::lock_guard<std::mutex> l(mu_);
    for (const Event& e : ev_)
      if (!e.release && !e.rq.conn->dead && !flying.count(e.rq.h.session_id)) return true;
    return false;
  }
  void send(const ConnP& c, std::vector<char> f) {
    if (c->dead) return;
    bool overflow = false;
    {
      constexpr size_t kOutCap = 64ull << 20;
      std::lock_guard<std::mutex> l(wmu_);
      if (out_bytes_ >= kOutCap || f.size() > kOutCap - out_bytes_) {
        overflow = true;  // a dead/stalled client: close it instead of queueing without bound
      } else {
        out_bytes_ += f.size();
        out_.emplace_back(c, std::move(f));
      }
    }
    if (overflow) {
      c->kill();
      return;
    }
    wcv_.notify_one();
  }
  static bool cancelled(const Request& r) {
    if (r.conn->dead || g_stop) return true;  // a stopping server ends the request in flight
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) > 0;
  }
  // the server's stop ends r, not its client or its front-end going away
  static bool stopping(const Request& r) {
    if (!g_stop || r.conn->dead) return false;
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) == 0;
  }
  static void forget(const Request& r) {
    std::lock_guard<std::mutex> l(r.conn->mu);
    r.conn->cancel.erase(r.h.req_id);
  }

 private:
  bool push(Event&& e, bool force = false) {
    {
      constexpr size_t kEvCapBytes = 2ull << 30;
      constexpr size_t kEvCapEvents = 512;
      std::lock_guard<std::mutex> l(mu_);
      if (!force && (ev_.size() >= kEvCapEvents || e.bytes > kEvCapBytes || ev_bytes_ > kEvCapBytes - e.bytes))
        return false;
      ev_bytes_ += e.bytes;
      ev_.push_back(std::move(e));
    }
    cv_.notify_one();
    return true;
  }

  // One frame from c: false when the connection is to be closed.
  bool frame(const ConnP& c) {
    fe::FrameHeader h;
    if (!read_all(c->fd, &h, sizeof h) || h.size > kMaxFrame) return false;
    std::vector<char> p(h.size);
    if (!p.empty() && !read_all(c->fd, p.data(), p.size())) return false;
    if (h.type == fe::kHello) {
      fe::HelloFe hi;
      if (p.size() < sizeof hi) return false;
      std::memcpy(&hi, p.data(), sizeof hi);
      if (hi.version != fe::kVersion) {
        std::fprintf(stderr, "serve: front-end speaks version %u, not %u\n", hi.version, fe::kVersion);
        return false;
      }
    } else if (h.type == fe::kSubmit) {
      Event e;
      Request& r = e.rq;
      if (p.size() < sizeof r.h) return false;
      std::memcpy(&r.h, p.data(), sizeof r.h);
      const size_t npred = (r.h.flags & fe::kFlagPrediction) ? r.h.reserved : 0;  // copy drafts: the prediction
      const size_t base = sizeof r.h + 4 * (size_t(r.h.n_stop_ids) + r.h.n_prompt + npred);
      if ((r.h.flags & fe::kFlagImagesSparse) && !(r.h.flags & fe::kFlagImages)) return false;
      if (!(r.h.flags & fe::kFlagImages) ? p.size() != base : p.size() < base + 4) return false;
      r.stop.resize(r.h.n_stop_ids);
      r.prompt.resize(r.h.n_prompt);
      const char* a = p.data() + sizeof r.h;
      if (!r.stop.empty()) std::memcpy(r.stop.data(), a, r.stop.size() * 4);
      if (!r.prompt.empty()) std::memcpy(r.prompt.data(), a + r.stop.size() * 4, r.prompt.size() * 4);
      if (npred) {
        r.pred.resize(std::min<size_t>(npred, 1u << 18));
        std::memcpy(r.pred.data(), a + (r.stop.size() + r.prompt.size()) * 4, r.pred.size() * 4);
        for (int32_t& t : r.pred)
          if (t < 0 || t >= model::kVocab) t = -1;  // never a draft
      }
      if (r.h.flags & fe::kFlagImages) {  // vision: n, the spans, their rows (or sparse presence mask + present rows)
        uint32_t ni = 0;
        std::memcpy(&ni, p.data() + base, 4);
        if (ni < 1 || ni > fe::kMaxImages || p.size() < base + 4 + ni * sizeof(fe::ImageSpan)) return false;
        r.spans.resize(ni);
        std::memcpy(r.spans.data(), p.data() + base + 4, ni * sizeof(fe::ImageSpan));
        for (const auto& s : r.spans)
          if (s.rows < 3 || s.rows > fe::kMaxImageRows) return false;
        size_t off = base + 4 + ni * sizeof(fe::ImageSpan);
        size_t rows = 0;
        if (r.h.flags & fe::kFlagImagesSparse) {
          if (p.size() < off + 16) return false;
          uint64_t mask_lo = 0, mask_hi = 0;
          std::memcpy(&mask_lo, p.data() + off, 8);
          std::memcpy(&mask_hi, p.data() + off + 8, 8);
          // No stray bit >= ni: every omitted/unused bit must be 0 (shifts stay < 64; kMaxImages <= 128).
          if (ni < 64) {
            if ((mask_lo >> ni) != 0 || mask_hi != 0) return false;
          } else if (ni == 64) {
            if (mask_hi != 0) return false;
          } else if (ni < 128) {
            if ((mask_hi >> (ni - 64)) != 0) return false;
          } else {
            return false;
          }
          r.span_present.resize(ni);
          for (uint32_t i = 0; i < ni; ++i) {
            const bool bit = i < 64 ? ((mask_lo >> i) & 1) != 0 : ((mask_hi >> (i - 64)) & 1) != 0;
            r.span_present[i] = bit ? 1 : 0;
            if (bit) rows += r.spans[i].rows;
          }
          off += 16;
          if (rows > (SIZE_MAX - off) / (fe::kImageDim * 2)) return false;
          if (p.size() != off + rows * fe::kImageDim * 2) return false;
          if (rows > 0) {
            r.img.resize(rows * fe::kImageDim);
            std::memcpy(r.img.data(), p.data() + off, r.img.size() * 2);
          }
        } else {
          r.span_present.assign(ni, 1);
          for (const auto& s : r.spans) rows += s.rows;
          if (rows > (SIZE_MAX - off) / (fe::kImageDim * 2)) return false;
          if (p.size() != off + rows * fe::kImageDim * 2) return false;
          r.img.resize(rows * fe::kImageDim);
          std::memcpy(r.img.data(), p.data() + off, r.img.size() * 2);
        }
      }
      r.conn = c;
      r.t_recv = now_s();
      e.bytes = sizeof(Event) + r.stop.size() * 4 + r.prompt.size() * 4 + r.spans.size() * sizeof(fe::ImageSpan) +
                r.img.size() * 2 + r.pred.size() * 4;
      const uint64_t rid = r.h.req_id;
      const uint32_t n_prompt = r.h.n_prompt;
      if (!push(std::move(e))) {
        static constexpr char kFull[] = "engine queue full";
        fe::DoneHeader d{};
        d.req_id = rid;
        d.reason = fe::kError;
        d.prompt_tokens = n_prompt;
        d.error_len = (uint32_t)(sizeof(kFull) - 1);
        send(c, Frame(fe::kDone).add(&d).add(kFull, d.error_len).take());
      }
    } else if (h.type == fe::kCancel) {
      fe::Cancel x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      std::lock_guard<std::mutex> l(c->mu);
      if (c->cancel.size() > 4096) {  // prune only the oldest half; recent cancellations stay intact
        auto it = c->cancel.begin();
        std::advance(it, (std::ptrdiff_t)(c->cancel.size() / 2));
        c->cancel.erase(c->cancel.begin(), it);
      }
      c->cancel.insert(x.req_id);
    } else if (h.type == fe::kRelease) {
      fe::Release x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      Event e;
      e.release = true;
      e.session = x.session_id;
      e.bytes = sizeof(Event);
      push(std::move(e), true);
    }  // other types are skipped
    return true;
  }

  void reader() {
    ConnP cur;
    while (!stop_) {
      pollfd fds[2] = {{lfd_, POLLIN, 0}, {cur ? cur->fd : -1, POLLIN, 0}};
      if (poll(fds, 2, 200) <= 0) continue;
      if (fds[0].revents & POLLIN) {
        const int fd = accept4(lfd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd >= 0) {
          timeval rtv{5, 0}, stv{5, 0};  // mid-frame stalls end the connection; writes bound shutdown
          setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof rtv);
          setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof stv);
          if (cur) cur->kill();  // the new front-end replaces the old one
          cur = std::make_shared<Conn>(fd);
          {
            std::lock_guard<std::mutex> l(cur_mu_);
            cur_ = cur;
          }
          send(cur, hello_);
          std::printf("serve: front-end connected\n");
        }
        continue;
      }
      if (cur && fds[1].revents && !frame(cur)) {
        {
          std::lock_guard<std::mutex> l(cur_mu_);
          if (cur_ == cur) cur_.reset();
        }
        cur->kill();
        cur.reset();
        std::printf("serve: front-end disconnected\n");
      }
    }
    if (cur) cur->kill();
    {
      std::lock_guard<std::mutex> l(cur_mu_);
      cur_.reset();
    }
  }

  void writer() {
    constexpr double kStopDrainS = 1.0;
    double stop_t = 0;
    for (;;) {
      std::pair<ConnP, std::vector<char>> f;
      {
        std::unique_lock<std::mutex> l(wmu_);
        wcv_.wait(l, [&] { return stop_ || !out_.empty(); });
        if (out_.empty()) {
          if (stop_) return;
          continue;
        }
        if (stop_) {
          if (stop_t == 0) stop_t = now_s();
          if (now_s() - stop_t >= kStopDrainS) return;
        }
        f = std::move(out_.front());
        out_bytes_ -= std::min(out_bytes_, f.second.size());
        out_.pop_front();
      }
      if (!f.first->dead && !write_all(f.first->fd, f.second.data(), f.second.size())) f.first->kill();
    }
  }

  std::string path_;
  std::vector<char> hello_;
  int lfd_ = -1;
  std::mutex cur_mu_;
  ConnP cur_;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Event> ev_;
  size_t ev_bytes_ = 0;
  std::mutex wmu_;
  std::condition_variable wcv_;
  std::deque<std::pair<ConnP, std::vector<char>>> out_;
  size_t out_bytes_ = 0;
  std::thread rd_, wr_;
};

struct Session {
  int h = 0;                   // the store's handle, the same on every rank
  int slot = -1;               // the slot whose working state is this session's (-1: none, the store's only)
  uint32_t mode_flags = 0;     // engine-side isolation: kFlagGlp | kFlagLoop of the state held
  std::vector<int32_t> hist;   // the tokens whose state the session holds: positions [0, size)
  uint64_t used = 0;           // LRU clock
  int pe_snap = -1;            // the snapshot at its last prompt's end (when not a multiple of snap_every)
  int tail_snap = -1;          // CED tail encoder-only snapshot near (n - 192) & ~1 for shared-prefix/even-len reuse
  int lo = 0, clo = 0, w = 0;  // the live state's exact ranges (the comment at the top)
  int end_lo = 0, end_clo = 0, end_w = 0;  // the end snapshot's
  // CED: the decoder layers' rings hold valid positions from dec_lo on (kNever: none), the end
  // snapshot's from end_dec_lo on; window snapshots holding the encoder layers' rings only
  int dec_lo = 0, end_dec_lo = 0;
  std::vector<int> enc_snaps;
  std::vector<fe::ImageSpan> img_spans;  // Wave 11E: image spans in hist for collision-free vision prefix reuse
  double t_used = 0;  // unix time of its last request (kept sessions age out by it)
  // WARM (DSGB10_REUSE_EXACT): positions [0, pf) of the history hold what the prefill path computed (a cold
  // prefill's bits); from pf on they are the decode step's (generated tokens, a step of prompt rows)
  int pf = 0;
  int presave_stuck_saved = -1;    // idle pre-save made no progress at this saved value (skip until clock_ moves)
  uint64_t presave_stuck_clock = 0;  // the store clock when it was marked stuck
};

// Chunked idle pre-save of big slots (DSGB10_IDLE_PRESAVE, default on): between requests, bring a big slot's
// store state (its compressed cache pages, then its end snapshot) up to date in chunks instead of one
// long synchronous persist when the slot is needed next. A short grace period first keeps a warm follow-up
// arriving within ~12 ms from waiting behind a chunk.
struct IdlePresaveOpts {
  bool on = true;
  int min_tok = 32768;
  int chunk_tok = 65536;
};
const IdlePresaveOpts& idle_presave_opts() {
  static const IdlePresaveOpts o = [] {
    IdlePresaveOpts x;
    if (const char* e = getenv("DSGB10_IDLE_PRESAVE")) x.on = atoi(e) != 0;
    if (const char* e = getenv("DSGB10_IDLE_PRESAVE_MIN")) x.min_tok = std::max(0, atoi(e));
    if (const char* e = getenv("DSGB10_IDLE_PRESAVE_CHUNK")) x.chunk_tok = std::max(4096, std::min(262144, atoi(e)));
    return x;
  }();
  return o;
}

// WARM: DSGB10_REUSE_EXACT=L (default 0: as before).
//   1: a prompt's short remainder (at most --small-rows positions after the restart point) runs through the prefill
//      path, not as a decode step. The step and the prefill sum in different orders, so the step's rerun of a
//      prefilled position left a state that is not the cold prefill's: the same request again (its whole prompt
//      reused but the last position) gave a different greedy text at close calls. With 1 it gives the cold text.
//   2: also, a request restarts only where every earlier position came from the prefill path (never inside or after
//      generated tokens, which the decode step computed), and where the turn runs as a cold prefill would (CED: at
//      least 128 positions before the prompt's end, when the prompt has 128). Then every reply is the cold reply of
//      its prompt, whatever the engine holds; a follow-up turn prefills the previous answer again.
// A time-sliced request's resume keeps the step (it reruns a position the step computed).
int reuse_exact() {
  static const int v = [] {
    const char* e = getenv("DSGB10_REUSE_EXACT");
    const int x = e ? atoi(e) : 0;
    if (x) std::printf("serve: DSGB10_REUSE_EXACT=%d\n", x);
    return x;
  }();
  return v;
}

// DSGB10_END_EARLY=1 (default 0: as before). A request that ends while others of its run go on (its stop id, its
// max_new_tokens, or its cancel seen) gets its DONE at that token, not when the run returns: its client's stream closes
// at once. Its session stays in flight until the run returns (finish() does the rest, unchanged), and from then on the
// next request that arrives pauses the run as an arrival does when a slot is free: the run returns, the ended requests'
// sessions are kept and their slots can be taken. No step's rows or arithmetic change; without an arrival nothing but
// the time of the DONE does.
bool end_early() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_END_EARLY");
    const bool x = e && atoi(e) > 0;
    if (x) std::printf("serve: DSGB10_END_EARLY=1: a request's DONE goes out at the step where it ends\n");
    return x;
  }();
  return v;
}

int parse_small_slot_headroom(const char* e) {
  if (!e) return 4096;
  char* end = nullptr;
  errno = 0;
  const long x = std::strtol(e, &end, 10);
  if (end == e) return 0;
  while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
  if (*end != '\0' || x <= 0) return 0;
  if (errno == ERANGE && x > 0) return 1 << 20;
  return (int)std::min<long>(x, 1L << 20);
}

int small_slot_headroom() {
  static const int v = [] {
    const char* e = getenv("DSGB10_SMALL_SLOT_HEADROOM");
    const int x = parse_small_slot_headroom(e);
    if (e) std::printf("serve: DSGB10_SMALL_SLOT_HEADROOM=%d\n", x);
    return x;
  }();
  return v;
}

// Wave 4A/4D: Unified batch-prefill env options (parsed once, shared by coalesce_ready and try_batch_start).
struct BatchPrefillOpts {
  int max_tok = 0, min_n = 9;
  int wait_probe_ms = 0, wait_gap_ms = 0, wait_max_ms = 0;
  bool warm = true, packed = true, accept = true;
  int max_len = 1024, min_tok = 384;
};

const BatchPrefillOpts& batch_prefill_opts() {
  static const BatchPrefillOpts o = [] {
    BatchPrefillOpts x;
    if (const char* e = getenv("DSGB10_BATCH_PREFILL")) {
      std::sscanf(e, "%d,%d", &x.max_tok, &x.min_n);
      if (x.min_n < 2) x.min_n = 2;
      if (x.max_tok > 0)
        std::printf("serve: DSGB10_BATCH_PREFILL=%d,%d (batch >=%d short prompts <=%d tok via kCmdBatchTf)\n",
                    x.max_tok, x.min_n, x.min_n, x.max_tok);
    }
    if (const char* e = getenv("DSGB10_BATCH_PREFILL_WAIT_MS"); e && *e) {
      int a = 0, b = 0, c = 0;
      const int n = std::sscanf(e, "%d,%d,%d", &a, &b, &c);
      if (n == 3 && c > 0) x.wait_probe_ms = a, x.wait_gap_ms = b, x.wait_max_ms = c;
      else if (n >= 1 && a > 0) x.wait_probe_ms = std::min(8, a), x.wait_gap_ms = std::min(12, a), x.wait_max_ms = a;
    }
    x.warm = !getenv("DSGB10_BATCH_PREFILL_WARM") || atoi(getenv("DSGB10_BATCH_PREFILL_WARM")) != 0;
    x.packed = !getenv("DSGB10_BATCH_PREFILL_PACKED") || atoi(getenv("DSGB10_BATCH_PREFILL_PACKED")) != 0;
    x.accept = !getenv("DSGB10_BATCH_PREFILL_ACCEPT") || atoi(getenv("DSGB10_BATCH_PREFILL_ACCEPT")) != 0;
    if (const char* s = getenv("DSGB10_BATCH_PREFILL_MAXLEN")) x.max_len = std::max(128, std::min(4096, atoi(s)));
    if (const char* s = getenv("DSGB10_BATCH_PREFILL_MINTOK")) x.min_tok = atoi(s);
    return x;
  }();
  return o;
}

// The server's index of a planned stop's kept sessions (keep(); keepfile.h: 0600 in a 0700 directory,
// whole or not at all): a header, then each session: id, handle, restart ranges, LRU clock and time,
// history, encoder-only snapshots.
constexpr char kSrvMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'S', '2'};
struct SrvHeader {
  char magic[8];
  uint64_t gen;  // the store's (state.cu): both indexes come from the same stop
  int64_t written;
  int32_t n_sess, next_h;
  uint64_t clock;
  uint64_t body_bytes, body_hash;
};

constexpr int kReplay = 128;          // CED's decoder replay
constexpr int kNever = 1 << 30;       // Session::dec_lo of rings that are valid nowhere

// The window snapshots a session keeps, by their distance d from its history's end E: every one (each
// `every` positions) while d < 8 * every; further back those at multiples of every * 2^k, k = 1, 2, ...
// as d passes 8, 16, 32, ... times every. That is four per doubling of d: a restart d positions before
// the end re-prefills at most d / 3 positions from the snapshot below it (at most a third of what the
// client dropped), and a session holds O(log E) snapshots (28 at 250k positions, not 245). As E grows
// the multiples coarsen, so a snapshot dropped once is never wanted again.
static bool snap_anchors_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_SNAP_ANCHORS");
    return !e || !*e || std::atoi(e) != 0;
  }();
  return on;
}

static bool keep_snap_impl(int s, int E, int every, bool anchors) {
  if (anchors && every > 0 &&
      (int64_t(s) == 8ll * every || int64_t(s) == 16ll * every || int64_t(s) == 32ll * every))
    return true;
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}

bool keep_snap(int s, int E, int every) { return keep_snap_impl(s, E, every, snap_anchors_on()); }

// Wave 11E: collision-free vision prefix guard — clamp common prefix before any differing image span
// (start/rows/hash), and never reuse text inside an image span.
int clamp_image_prefix(int p, const std::vector<fe::ImageSpan>& a, const std::vector<fe::ImageSpan>& b) {
  if (!a.empty() || !b.empty()) {
    const size_t ncmp = std::max(a.size(), b.size());
    for (size_t k = 0; k < ncmp; ++k) {
      const bool ha = k < a.size(), hb = k < b.size();
      if (ha && hb && a[k].start == b[k].start && a[k].rows == b[k].rows && a[k].hash == b[k].hash)
        continue;
      int cut = p;
      if (ha) cut = std::min(cut, (int)a[k].start);
      if (hb) cut = std::min(cut, (int)b[k].start);
      p = std::max(0, cut);
      break;
    }
    for (const fe::ImageSpan& sp : b)
      if ((int)sp.start < p && p < (int)(sp.start + sp.rows)) p = (int)sp.start;
  }
  return p;
}

enum { kCold, kLive, kEnd, kSnap };
const char* const kHow[] = {"cold", "live", "end", "snapshot"};
struct Plan {
  int q = 0, how = kCold, snap = -1;
};

int lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  while (i < n && a[i] == b[i]) ++i;
  return (int)i;
}

// A run's time split for the log: host ms from its start to the prompt's tokens and state operations
// issued (and their GPU time), the chunks' GPU time (Model::prefill_split; rows: steps of run_rows), host
// ms from the first token to the decode command, and from it to the first sample.
struct Turn {
  double ops_ms = 0, ops_gpu_ms = 0, rows_ms = 0, tail_ms = 0, dec1_ms = -1;
  float pf[4] = {};
  int chunks = 0;
  bool pending = false;  // the last chunk's split, read once the first token is out
  void add_split(const model::Model& m) {
    float f[4];
    m.prefill_split(f);
    for (int i = 0; i < 4; ++i) pf[i] += f[i];
  }
};

// A request from its start to its DONE. Between its runs (decode with the others, or alone) it waits in
// the turns; its next token to feed is out.back(), at position prompt + out - 1 (fed again if its KV is
// there already: the same values). A request whose session lost its slot resumes from the store: the
// prompt and the tokens sent so far, one row.
struct Flight {
  Request rq;
  model::Sampling sp;        // the seed fixed at the start: each run samples what one run would
  std::vector<int32_t> out;  // the tokens sent
  int q = 0;                 // the first run's restart point (DONE's cached tokens), its plan and split
  Plan pl;
  Turn tu;
  double t_start = 0, t_first = 0, t_paused = 0;
  double paused_s = 0, resume_s = 0, dec_s = 0;  // waiting in turn, resuming (to each first token), decoding
  int slices = 0, decoded = 0, batched = 0;  // runs; tokens decoded, of them in batches
  int prefilled = 0;                 // prompt positions actually computed by go() / try_batch_start() (0: none)
  bool had_session = false;          // go() started with the session already held (in-place cancel sync)
  DecodeEnd de;                      // the slices' drafts, summed
  double spec_tok = 1, spec_ms = 0;  // the drafts' rate (SpecRate) from slice to slice
  double t_done = 0;                 // DSGB10_END_EARLY: when its DONE went out inside its run (0: not yet), and its reason
  uint32_t why_done = 0;
  bool need_big = false;             // promoted from small slot after hitting kEndContext < max_ctx
};

// b's drafts and steps added to a's (a request's decode slices)
void add(DecodeEnd& a, const DecodeEnd& b) {
  a.vsteps += b.vsteps, a.verified += b.verified, a.accepted += b.accepted;
  for (int r = 0; r <= model::ops::kDrafts; ++r) a.rows_hist[r] += b.rows_hist[r];
  for (int r = 0; r <= model::kMaxRows; ++r) a.gpu_ms[r] += b.gpu_ms[r], a.gpu_n[r] += b.gpu_n[r];
  if (b.gate_n) {
    a.gate_min = a.gate_n ? std::min(a.gate_min, b.gate_min) : b.gate_min;
    a.gate_max = a.gate_n ? std::max(a.gate_max, b.gate_max) : b.gate_max;
    a.gate_sum += b.gate_sum, a.gate_n += b.gate_n;
  }
}

class Server {
 public:
  Server(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o, Io& io, size_t budget)
      : m_(m), ring_(ring), wd_(wd), o_(o), io_(io), budget_(budget), slot_(m.slots(), 0) {}

  // Requests let go after their session's last one ended first, then those that waited for a slot (when
  // one is there), then the front-end's frames, then a run of the requests decoding (run).
  void drain_io() {
    Event ev;
    while (io_.pop(ev, 0)) {
      if (ev.release) {
        if (flying_.count(ev.session)) later_.insert(ev.session);
        else release(ev.session);
      } else if (!ev.rq.conn->dead) {
        ready_.push_back(std::move(ev.rq));
      }
    }
  }

  void coalesce_ready(const BatchPrefillOpts& bp, uint64_t& last_req) {
    // Wave 7A/4D: adaptive burst coalescing when idle so simultaneous short prompts batch together
    // instead of stranding req #0 in a solo prefill (~165 ms penalty to reqs 1..N-1).
    if (bp.wait_max_ms <= 0 || !rot_.empty() || ready_.empty() || reuse_exact() >= 2) return;
    if (ready_.front().h.req_id == last_req) return;
    const Request& rf = ready_.front();
    // Skip coalescing sleep immediately for requests try_batch_start unconditionally rejects.
    const int rf_n = (int)rf.prompt.size();
    const int bp_max_len = std::min(bp.max_len, m_.prefill_cap());
    if (rf_n < 1 || rf_n >= o_.max_ctx || !rf.spans.empty() || (rf.h.flags & fe::kFlagLoop) || Io::cancelled(rf)) return;
    const bool cold_snap_ok = rf_n < o_.snap_every || (bp.packed && o_.ced && rf_n >= kReplay && rf_n <= bp_max_len);
    bool coal_ok = rf_n <= bp.max_tok && cold_snap_ok;
    const Session* s0 = find(rf.h.session_id);
    if (!s0 && rf.h.base_session_id) s0 = find(rf.h.base_session_id);
    if (s0 && s0->mode_flags != (rf.h.flags & (fe::kFlagGlp | fe::kFlagLoop))) s0 = nullptr;
    if (s0) {
      int p = std::min(lcp(s0->hist, rf.prompt), rf_n - 1);
      if (!s0->img_spans.empty()) p = std::min(p, (int)s0->img_spans[0].start);  // vision: no text reuse inside an image span
      const bool s0_live = s0->slot >= 0;
      const Plan pl = choose(*s0, s0_live, p, rf_n, /*allow_disk=*/true);
      const int new_tok = rf_n - pl.q;
      // Fast c=1 warm hit (<= small_rows new tokens, e.g. cached Agentic/Chat/JSON turn):
      // never pay a 14 ms coalescing sleep when solo prefill is already ~45 ms.
      if (ready_.size() == 1 && pl.how != kCold && new_tok <= o_.small_rows) return;
      if (!coal_ok && bp.warm && rf_n <= model::kPoolBlocks * 8 && !m_.state_info(s0->h).on_disk &&
          pl.how != kCold && new_tok <= bp.max_tok) {
        coal_ok = true;
      }
    }
    if (!coal_ok) return;
    last_req = ready_.front().h.req_id;
    const int cap_n = std::min<int>((int)slot_.size(), model::ops::kMaxSess);
    const double t0 = now_s();
    const double max_s = bp.wait_max_ms * 1e-3;
    while ((int)ready_.size() < cap_n) {
      const double rem = max_s - (now_s() - t0);
      if (rem <= 0) break;
      const int step_ms = ready_.size() == 1 ? bp.wait_probe_ms : bp.wait_gap_ms;
      const int wms = std::max(1, std::min<int>(step_ms, (int)std::ceil(rem * 1e3)));
      Event ev;
      if (!io_.pop(ev, wms)) break;
      if (ev.release) {
        if (flying_.count(ev.session)) later_.insert(ev.session);
        else release(ev.session);
      } else if (!ev.rq.conn->dead) {
        ready_.push_back(std::move(ev.rq));
      }
      drain_io();
    }
  }

  void loop() {
    const BatchPrefillOpts& bp = batch_prefill_opts();
    const size_t long_prefill_thr = (size_t)std::max(bp.max_tok, 1024);
    bool need_decode_turn = false;
    uint64_t coalesced_req = 0;
    while (!g_stop) {
      sweep();
      if (const int pw = promoted_waiting_count(); pw > 0 && pick_slot({}, o_.max_ctx) >= 0) {
        run();
        need_decode_turn = false;
        if (promoted_waiting_count() < pw) continue;
      }
      if (bp.max_tok > 0) {
        drain_admissible_wait(std::min<int>((int)slot_.size(), model::ops::kMaxSess));
        drain_io();
        coalesce_ready(bp, coalesced_req);
        if ((int)ready_.size() >= bp.min_n && try_batch_start(bp.max_tok, bp.min_n)) continue;
      }
      Event e;
      if (!ready_.empty()) {
        if (need_decode_turn && !rot_.empty() && ready_.front().prompt.size() > long_prefill_thr) {
          run();
          need_decode_turn = false;
          continue;
        }
        Request rq = std::move(ready_.front());
        ready_.pop_front();
        const bool is_long = rq.prompt.size() > long_prefill_thr;
        admit(std::move(rq));
        if (is_long && !rot_.empty()) need_decode_turn = true;
      } else if (auto wit = find_admissible_wait(); wit != wait_.end()) {
        Request rq = std::move(*wit);
        wait_.erase(wit);
        admit(std::move(rq));
      } else {
        const IdlePresaveOpts& ip = idle_presave_opts();
        const bool idle_work = rot_.empty() && ip.on && has_idle_presave_work(ip.min_tok);
        const bool got = io_.pop(e, idle_work ? 15 : (rot_.empty() ? 250 : 0));
        if (!got && idle_work && !g_stop) {
          if (rot_.empty() && ready_.empty() && wait_.empty()) {
            idle_presave_step(ip.min_tok, ip.chunk_tok);
            continue;
          }
        }
        if (got) {
          if (e.release) {
            if (flying_.count(e.session)) later_.insert(e.session);
            else release(e.session);
          } else if (!e.rq.conn->dead) {  // a gone front-end's requests need no answer
            if (bp.max_tok > 0) {
              ready_.push_back(std::move(e.rq));
              drain_io();
              coalesce_ready(bp, coalesced_req);
              if ((int)ready_.size() >= bp.min_n && try_batch_start(bp.max_tok, bp.min_n)) continue;
              if (need_decode_turn && !rot_.empty() && ready_.front().prompt.size() > long_prefill_thr) {
                run();
                need_decode_turn = false;
                continue;
              }
              Request rq = std::move(ready_.front());
              ready_.pop_front();
              const bool is_long = rq.prompt.size() > long_prefill_thr;
              admit(std::move(rq));
              if (is_long && !rot_.empty()) need_decode_turn = true;
            } else {
              if (need_decode_turn && !rot_.empty() && e.rq.prompt.size() > long_prefill_thr) {
                ready_.push_back(std::move(e.rq));
                run();
                need_decode_turn = false;
                continue;
              }
              const bool is_long = e.rq.prompt.size() > long_prefill_thr;
              admit(std::move(e.rq));
              if (is_long && !rot_.empty()) need_decode_turn = true;
            }
          }
        } else if (!rot_.empty()) {
          run();
          need_decode_turn = false;
        }
      }
    }
    // the stop ends what is paused or held with an error (Io::stopping): "the server is stopping"
    sweep();
    for (std::deque<Request>* d : {&ready_, &held_, &wait_}) {
      for (const Request& rq : *d) done(rq, fe::kCancelled, 0, 0, now_s(), 0), Io::forget(rq);
      d->clear();
    }
    keep();
    bcast(ring_, Cmd{});  // stop the other ranks
  }

  // The sessions an earlier run kept at its planned stop (keep), when the store reused that stop's
  // files (Model::state_kept: the same generation): their histories and ranges from o_.keep_index, which
  // goes once read, so that a crash from now on starts clean. Sessions it names that the store does not
  // hold on disk, or unused for keep_age_s, are dropped, and so are the store's sessions it does not name.
  void load_kept() {
    if (o_.keep_index.empty()) return;
    const double t0 = now_s();
    std::vector<uint8_t> f;
    std::string why;
    const bool got = keepfile::read_private(o_.keep_index, 16ull << 30, &f, &why);
    unlink(o_.keep_index.c_str());
    unlink((o_.keep_index + ".new").c_str());
    const uint64_t gen = m_.state_kept();
    std::map<uint64_t, Session> kept;
    SrvHeader hd{};
    if (got && f.size() >= sizeof hd) std::memcpy(&hd, f.data(), sizeof hd);
    if (!got) {
      // why: "" when there is none
    } else if (!gen) {
      why = "the store did not reuse its files";
    } else if (f.size() < sizeof hd || std::memcmp(hd.magic, kSrvMagic, sizeof kSrvMagic) != 0 || hd.gen != gen ||
               hd.body_bytes != f.size() - sizeof hd ||
               keepfile::fnv(f.data() + sizeof hd, hd.body_bytes) != hd.body_hash || hd.n_sess < 0) {
      why = "the index is not of the stop whose files the store reused";
    } else {
      keepfile::Reader r{f.data() + sizeof hd, (size_t)hd.body_bytes};
      const double wall = unix_now();
      for (int i = 0; i < hd.n_sess && r.ok; ++i) {
        const uint64_t id = r.get<uint64_t>();
        Session s;
        s.h = r.get<int32_t>(), s.pe_snap = r.get<int32_t>();
        s.end_lo = r.get<int32_t>(), s.end_clo = r.get<int32_t>(), s.end_w = r.get<int32_t>(), s.end_dec_lo = r.get<int32_t>();
        s.pf = r.get<int32_t>();
        s.mode_flags = r.get<uint32_t>() & (fe::kFlagGlp | fe::kFlagLoop);
        s.used = r.get<uint64_t>();
        s.t_used = r.get<double>();
        const int nh = r.get<int32_t>(), ne = r.get<int32_t>();
        if (!r.ok || nh < 0 || nh > o_.max_ctx || ne < 0 || ne > 4096) {
          r.ok = false;
          break;
        }
        s.hist.resize(nh);
        for (int32_t& t : s.hist) t = r.get<int32_t>();
        s.enc_snaps.resize(ne);
        for (int& e : s.enc_snaps) e = r.get<int32_t>();
        for (const int e : s.enc_snaps)
          if (e != s.pe_snap && e % o_.snap_every != 0) s.tail_snap = e;
        bool ok = r.ok && id && !kept.count(id) && s.h > 0 && wall - s.t_used <= o_.keep_age_s;
        for (const int32_t t : s.hist) ok = ok && t >= 0 && t < model::kVocab;
        const model::Model::StateInfo si = m_.state_info(s.h);
        ok = ok && si.on_disk && si.saved <= nh && si.end_pos <= nh;
        for (const auto& [k, x] : kept) ok = ok && x.h != s.h;
        s.lo = s.clo = s.w = s.dec_lo = 0;  // nothing is live
        if (ok) kept.emplace(id, std::move(s));
      }
      if (!r.ok || r.at != r.n) {
        kept.clear();
        why = "the index is damaged";
      }
    }
    // the store's sessions that no kept session names go
    std::vector<StateOp> v;
    std::set<int> named;
    for (const auto& [id, s] : kept) named.insert(s.h);
    int top = 0;
    for (const int h : m_.state_sessions()) {
      top = std::max(top, h);
      if (!named.count(h)) v.push_back({kStFree, h, 0, 0});
    }
    if (!v.empty()) state(v);
    next_h_ = std::max({next_h_, top + 1, kept.empty() ? 0 : hd.next_h});
    for (auto& [id, s] : kept) clock_ = std::max(clock_, s.used);
    size_t positions = 0;
    for (const auto& [id, s] : kept) positions += s.hist.size();
    if (!kept.empty()) clock_ = std::max<uint64_t>(clock_, hd.clock);
    sess_.insert(std::make_move_iterator(kept.begin()), std::make_move_iterator(kept.end()));
    if (!why.empty() || !sess_.empty() || !v.empty())
      std::printf("serve: kept sessions: %zu back (%zu positions, %.2f GiB on disk), %zu of the store's dropped, in %.1f ms%s%s\n",
                  sess_.size(), positions, m_.state_disk_bytes() / 1073741824.0, v.size(), 1e3 * (now_s() - t0),
                  why.empty() ? "" : "; ", why.c_str());
  }

 private:
  // Every rank: c's state operations, then c (rank 0's part of c.op is the caller's). c carries the
  // sessions live in the slots, which the store keeps (pinned).
  void issue(Cmd& c) {
    for (size_t s = 0; s < slot_.size(); ++s) {
      c.live[s] = 0;
      if (!slot_[s]) continue;
      if (auto it = sess_.find(slot_[s]); it != sess_.end()) c.live[s] = it->second.h;
    }
    bcast(ring_, c);
    apply_ops(m_, c);
  }
  // State operations on every rank, in commands of kMaxOps.
  void state(const std::vector<StateOp>& v) {
    for (size_t i = 0; i < v.size(); i += kMaxOps) {
      Cmd c{};
      c.op = kCmdState;
      c.n_ops = (int)std::min<size_t>(kMaxOps, v.size() - i);
      std::copy(v.begin() + i, v.begin() + i + c.n_ops, c.ops);
      issue(c);
    }
  }
  // A planned stop (SIGTERM): the sessions kept for the next start (load_kept; docs/engine.md). The slots'
  // sessions' states go to the store; sessions unused for keep_age_s are freed; those in device memory
  // are spilled to the disk tier, the most recently used first, as far as keep_bytes goes (the rest
  // freed); then every rank syncs its file and writes its index (kStKeep), and this server the kept
  // sessions' histories with the same generation. Spilling may drop the file's least recently used
  // sessions to make room (forget_evicted).
  void keep() {
    if (!o_.keep_bytes || o_.keep_index.empty()) return;
    const double t0 = now_s(), wall = unix_now();
    for (int s = 0; s < (int)slot_.size(); ++s) persist_slot(s, true);
    std::vector<StateOp> v;
    std::vector<std::pair<uint64_t, uint64_t>> ram;  // (used, id): the sessions in device memory
    int old = 0, before = 0;
    for (auto it = sess_.begin(); it != sess_.end();) {
      if (wall - it->second.t_used > o_.keep_age_s || !it->second.img_spans.empty() ||
          (it->second.mode_flags & fe::kFlagLoop)) {
        v.push_back({kStFree, it->second.h, 0, 0});
        it = sess_.erase(it);
        ++old;
        continue;
      }
      if (m_.state_info(it->second.h).on_disk) ++before;
      else ram.emplace_back(it->second.used, it->first);
      ++it;
    }
    std::sort(ram.rbegin(), ram.rend());
    size_t bytes = 0;
    int spilled = 0, freed = 0;
    for (const auto& [used, id] : ram) {
      const Session& s = sess_.at(id);
      const size_t b = m_.state_info(s.h).bytes;
      if (bytes + b <= o_.keep_bytes) {
        v.push_back({kStSpill, s.h, 0, 0});
        bytes += b, ++spilled;
      } else {
        v.push_back({kStFree, s.h, 0, 0});
        sess_.erase(id);
        ++freed;
      }
    }
    state(v);
    forget_evicted();  // dropped from the file to make room
    uint64_t gen = rng_();
    gen += !gen;
    state({{kStKeep, -1, (int32_t)(uint32_t)gen, (int32_t)(uint32_t)(gen >> 32)}});
    const double t1 = now_s();
    std::vector<uint8_t> f(sizeof(SrvHeader));
    using keepfile::put;
    int n = 0;
    for (const auto& [id, s] : sess_) {
      if (!m_.state_info(s.h).on_disk) continue;
      ++n;
      put<uint64_t>(f, id), put<int32_t>(f, s.h), put<int32_t>(f, s.pe_snap);
      put<int32_t>(f, s.end_lo), put<int32_t>(f, s.end_clo), put<int32_t>(f, s.end_w), put<int32_t>(f, s.end_dec_lo);
      put<int32_t>(f, s.pf);
      put<uint32_t>(f, s.mode_flags);
      put<uint64_t>(f, s.used), put<double>(f, s.t_used);
      put<int32_t>(f, (int32_t)s.hist.size()), put<int32_t>(f, (int32_t)s.enc_snaps.size());
      for (const int32_t t : s.hist) put<int32_t>(f, t);
      for (const int e : s.enc_snaps) put<int32_t>(f, e);
    }
    SrvHeader hd{};
    std::memcpy(hd.magic, kSrvMagic, sizeof kSrvMagic);
    hd.gen = gen, hd.written = (int64_t)unix_now(), hd.n_sess = n, hd.next_h = next_h_, hd.clock = clock_;
    hd.body_bytes = f.size() - sizeof hd;
    hd.body_hash = keepfile::fnv(f.data() + sizeof hd, hd.body_bytes);
    std::memcpy(f.data(), &hd, sizeof hd);
    std::string why;
    const bool ok = keepfile::write_atomic(o_.keep_index, f.data(), f.size(), &why);
    std::printf("serve: kept sessions: %d for the next start (%d on disk before, %d spilled now: %.2f GiB; %d freed past "
                "%.1f GiB, %d unused for %.0f days), the ranks' files synced and indexed in %.2f s; histories %.1f KiB "
                "in %.1f ms%s%s\n",
                ok ? n : 0, before, spilled, bytes / 1073741824.0, freed, o_.keep_bytes / 1073741824.0, old,
                o_.keep_age_s / 86400, t1 - t0, f.size() / 1024.0, 1e3 * (now_s() - t1), ok ? "" : ": NOT WRITTEN, ",
                why.c_str());
  }

  // Operations that move session x's working state (its slot's) into the store: its compressed caches as
  // far as its history goes, and its end snapshot. They act on its slot (the command's).
  void persist_ops(Session& x, std::vector<StateOp>& v) {
    const int E = (int)x.hist.size();
    const model::Model::StateInfo info = m_.state_info(x.h);
    if (info.on_disk) return;  // disk copy remains intact; never save onto an on_disk handle
    if (info.saved < E) v.push_back({kStSave, x.h, info.saved, E});
    if (E > 0 && info.end_pos != E) {
      v.push_back({kStSnapEnd, x.h, E, 0});
      x.end_lo = x.lo, x.end_clo = x.clo, x.end_w = x.w, x.end_dec_lo = x.dec_lo;
    }
  }
  // Slot s's session's state into the store, in a command of its own acting on s; `free`: the slot is let
  // go (its session then lives in the store only).
  void persist_slot(int s, bool free) {
    Session* x = slot_[s] ? find(slot_[s]) : nullptr;
    if (free) {
      slot_[s] = 0;
      if (x) x->slot = -1;
    }
    if (!x) return;
    std::vector<StateOp> v;
    persist_ops(*x, v);
    if (v.empty()) return;
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    c.n_ops = (int)v.size();
    std::copy(v.begin(), v.end(), c.ops);
    issue(c);
  }
  // A live, idle, non-loop big slot whose store state is behind its history.
  bool has_idle_presave_work(int min_tok) const {
    if (!rot_.empty() || !ready_.empty() || !wait_.empty()) return false;
    if (m_.state_disk_capacity() == 0 && m_.state_bytes() >= budget_) return false;
    for (size_t s = 0; s < slot_.size(); ++s) {
      const uint64_t id = slot_[s];
      if (!id || flying_.count(id)) continue;
      const auto it = sess_.find(id);
      if (it == sess_.end()) continue;
      const Session& x = it->second;
      if (x.mode_flags & fe::kFlagLoop) continue;
      const int E = (int)x.hist.size();
      if (E <= min_tok) continue;
      const model::Model::StateInfo info = m_.state_info(x.h);
      if (info.on_disk) continue;
      if (!(info.saved < E || info.end_pos != E)) continue;
      if (x.presave_stuck_clock == clock_ && x.presave_stuck_saved == info.saved) continue;
      return true;
    }
    return false;
  }
  // One chunk of idle pre-save on the oldest/least-recently-used big slot; keeps the session live in its
  // slot. Marks the session stuck at its current saved if the store made no progress (no busy spin).
  void idle_presave_step(int min_tok, int chunk_tok) {
    if (!rot_.empty() || !ready_.empty() || !wait_.empty()) return;
    Session* best = nullptr;
    uint64_t best_id = 0;
    int best_slot = -1;
    bool best_big = false;
    for (size_t s = 0; s < slot_.size(); ++s) {
      const uint64_t id = slot_[s];
      if (!id || flying_.count(id)) continue;
      const auto it = sess_.find(id);
      if (it == sess_.end()) continue;
      Session& x = it->second;
      if (x.mode_flags & fe::kFlagLoop) continue;
      const int E = (int)x.hist.size();
      if (E <= min_tok) continue;
      const model::Model::StateInfo info = m_.state_info(x.h);
      if (info.on_disk) continue;
      if (!(info.saved < E || info.end_pos != E)) continue;
      if (x.presave_stuck_clock == clock_ && x.presave_stuck_saved == info.saved) continue;
      const bool big = is_big_slot((int)s);
      if (!best || (big && !best_big) || (big == best_big && x.used < best->used)) {
        best = &x, best_id = id, best_slot = (int)s, best_big = big;
      }
    }
    if (!best) return;
    if (m_.state_disk_capacity() == 0) {
      if (m_.state_bytes() >= budget_) {
        best->presave_stuck_clock = clock_;
        best->presave_stuck_saved = m_.state_info(best->h).saved;
        return;
      }
    } else if (m_.state_bytes() > budget_) {
      evict(best_id, /*keep_live_slots=*/true);  // keep *best and live slots, evict others for store headroom first
      Session* xp = find(best_id);
      if (!xp || xp->slot != best_slot || m_.state_info(xp->h).on_disk) return;
      if (m_.state_bytes() >= budget_) {
        const model::Model::StateInfo cur = m_.state_info(xp->h);
        xp->presave_stuck_clock = clock_;
        xp->presave_stuck_saved = cur.saved;
        return;
      }
    }
    Session* xp = find(best_id);
    if (!xp || xp->slot != best_slot || m_.state_info(xp->h).on_disk) return;
    Session& x = *xp;
    const int E = (int)x.hist.size();
    const model::Model::StateInfo info = m_.state_info(x.h);
    const int saved0 = info.saved;
    std::vector<StateOp> v;
    bool snap_end = false;
    if (info.saved < E) {
      v.push_back({kStSave, x.h, info.saved, std::min(E, info.saved + chunk_tok)});
    } else if (E > 0 && info.end_pos != E) {
      snap_end = true;
      v.push_back({kStSnapEnd, x.h, E, 0});
    }
    if (v.empty()) return;
    Cmd c{};
    c.op = kCmdState;
    c.slot = best_slot;
    c.n_ops = (int)v.size();
    std::copy(v.begin(), v.end(), c.ops);
    issue(c);
    forget_evicted();
    const model::Model::StateInfo after = m_.state_info(x.h);
    if (snap_end && after.end_pos == E)
      x.end_lo = x.lo, x.end_clo = x.clo, x.end_w = x.w, x.end_dec_lo = x.dec_lo;
    const bool saved_ok = info.saved >= E || after.saved > saved0;
    const bool end_ok = !snap_end || after.end_pos == E;
    if (!saved_ok || !end_ok) {
      x.presave_stuck_clock = clock_;
      x.presave_stuck_saved = after.saved;
    }
  }
  void release(uint64_t id) {
    const auto it = sess_.find(id);
    if (it == sess_.end()) return;
    state({{kStFree, it->second.h, 0, 0}});
    if (it->second.slot >= 0) slot_[it->second.slot] = 0;
    sess_.erase(it);
  }
  // Session s's window snapshots that keep_snap no longer keeps at its history's end, dropped (not the
  // one at its last prompt's end).
  void thin(Session& s) {
    if (!o_.snap_thin) return;
    const int E = (int)s.hist.size();
    const bool keep_tail = s.tail_snap >= 0 && (E - s.tail_snap) < 8 * o_.snap_every;
    auto gone = [&](int sn) {
      return sn != s.pe_snap && !(keep_tail && sn == s.tail_snap) && !keep_snap(sn, E, o_.snap_every);
    };
    if (s.tail_snap >= 0 && !keep_tail) s.tail_snap = -1;
    std::vector<StateOp> v;
    for (const int sn : m_.state_info(s.h).snaps)
      if (gone(sn)) v.push_back({kStDropSnap, s.h, sn, 0});
    s.enc_snaps.erase(std::remove_if(s.enc_snaps.begin(), s.enc_snaps.end(), gone), s.enc_snaps.end());
    if (!v.empty()) state(v);
  }
  // Sessions the store evicted to make room (an operation found its pool full) are gone here too.
  void forget_evicted() {
    for (const int h : m_.state_evicted())
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->second.h == h) {
          if (flying_.count(it->first)) {
            std::printf("serve: warning: session %016llx evicted while in flight; keeping host entry\n",
                        (unsigned long long)it->first);
            break;
          }
          std::printf("serve: session %016llx evicted to make room\n", (unsigned long long)it->first);
          if (it->second.slot >= 0) slot_[it->second.slot] = 0;
          sess_.erase(it);
          break;
        }
  }
  size_t sess_hist_bytes() const {
    size_t total = 0;
    for (const auto& kv : sess_) {
      total += kv.second.hist.capacity() * sizeof(int32_t) + kv.second.enc_snaps.capacity() * sizeof(int) +
               kv.second.img_spans.capacity() * sizeof(fe::ImageSpan) + sizeof(Session);
    }
    return total;
  }

  // Proactive all-rank MemAvailable headroom check (throttled between requests; zero hot-path cost).
  // Drops spill page cache across all 4 ranks immediately if any rank dips below min_avail_bytes.
  void check_headroom(bool force = false) {
    if (!o_.min_avail_bytes) return;
    const double now = now_s();
    const uint64_t local_avail = host_mem_available();
    const bool local_low = local_avail > 0 && local_avail < o_.min_avail_bytes + (1ull << 30);
    ++mem_check_reqs_;
    const bool due = force || (local_low && (now - last_mem_check_s_ >= 5.0)) ||
                     (now - last_mem_check_s_ >= 30.0) ||
                     ((mem_check_reqs_ % 32 == 0) && (now - last_mem_check_s_ >= 15.0));
    if (!due) return;
    last_mem_check_s_ = now;
    const bool force_drop = force || (local_avail > 0 && local_avail < o_.min_avail_bytes);
    Cmd c{};
    c.op = kCmdMemCheck;
    c.n = (int32_t)std::min<uint64_t>(o_.min_avail_bytes >> 20, 0x7fffffffu);
    c.flags = force_drop ? 1u : 0u;
    issue(c);
    uint64_t all_avail[4]{};
    cluster_mem_reply(m_, ring_, o_.min_avail_bytes, force_drop, all_avail);
    uint64_t min_avail = UINT64_MAX;
    for (int r = 0; r < 4; ++r)
      if (all_avail[r] > 0 && all_avail[r] < min_avail) min_avail = all_avail[r];
    cluster_min_avail_ = min_avail;
    if (min_avail < o_.min_avail_bytes) {
      if (!force_drop) state({{kStDropCache, 0, 0, 0}});
      if (now - last_pressure_log_s_ >= 30.0) {
        last_pressure_log_s_ = now;
        std::printf("serve: headroom guard: MemAvailable ranks 0-3 = %.2f %.2f %.2f %.2f GiB (< %.2f GiB floor); "
                    "dropping spill page cache & trimming host history\n",
                    all_avail[0] / 1073741824.0, all_avail[1] / 1073741824.0,
                    all_avail[2] / 1073741824.0, all_avail[3] / 1073741824.0,
                    o_.min_avail_bytes / 1073741824.0);
      }
    }
  }

  // Bound rank-0 host history memory (prevents RSS bloat after 10K+ chaos sessions).
  void trim_hist(uint64_t keep) {
    const bool under_pressure = o_.min_avail_bytes > 0 && cluster_min_avail_ < o_.min_avail_bytes;
    const size_t hcap = under_pressure && o_.max_hist_bytes
                            ? std::min<size_t>(o_.max_hist_bytes, 64ull << 20)
                            : o_.max_hist_bytes;
    if (hcap <= 0) return;
    size_t hb = sess_hist_bytes();
    std::vector<StateOp> fv;
    while (hb > hcap) {
      auto victim = sess_.end();
      bool victim_disk = false;
      for (auto it = sess_.begin(); it != sess_.end(); ++it) {
        if (it->first == keep || flying_.count(it->first) || it->second.slot >= 0) continue;
        const bool on_disk = m_.state_info(it->second.h).on_disk;
        if (victim == sess_.end() || (on_disk && !victim_disk) ||
            (on_disk == victim_disk && it->second.used < victim->second.used)) {
          victim = it;
          victim_disk = on_disk;
        }
      }
      if (victim == sess_.end()) break;
      const size_t sb = victim->second.hist.capacity() * sizeof(int32_t) +
                        victim->second.enc_snaps.capacity() * sizeof(int) +
                        victim->second.img_spans.capacity() * sizeof(fe::ImageSpan) + sizeof(Session);
      fv.push_back({kStFree, victim->second.h, 0, 0});
      sess_.erase(victim);
      hb = hb > sb ? hb - sb : 0;
    }
    if (!fv.empty()) {
      state(fv);
      malloc_trim(0);
    }
  }

  // Least recently used sessions out until the store fits the budget:
  // spilled to the disk tier (one live in a slot saved first, and the slot let go), or freed without one.
  // Sessions in flight stay. Host MemAvailable pressure trims host memory / spill page cache instead of
  // shrinking the static store pool budget (spilling frees no OS memory inside the pool arena).
  void evict(uint64_t keep, bool keep_live_slots = false) {
    check_headroom(false);
    const size_t bytes_before = m_.state_bytes();
    const bool disk = m_.state_disk_capacity() > 0;
    const bool under_pressure = o_.min_avail_bytes > 0 && cluster_min_avail_ < o_.min_avail_bytes;
    const size_t eff_budget = budget_;
    std::vector<StateOp> v;
    std::unordered_set<uint64_t> picked;
    size_t bytes = m_.state_bytes();
    while (bytes > eff_budget) {
      auto victim = sess_.end();
      for (auto it = sess_.begin(); it != sess_.end(); ++it) {
        const model::Model::StateInfo si = m_.state_info(it->second.h);
        if (it->first == keep || flying_.count(it->first) || picked.count(it->first) ||
            si.bytes == 0 || si.exclusive_bytes == 0 || (disk && si.on_disk))
          continue;
        if (keep_live_slots && it->second.slot >= 0) continue;
        const bool better =
            victim == sess_.end() ||
            (((it->second.slot < 0) != (victim->second.slot < 0))
                 ? (it->second.slot < 0)
                 : (it->second.used < victim->second.used));
        if (better) victim = it;
      }
      if (victim == sess_.end()) break;
      const uint64_t vid = victim->first;
      const int vh = victim->second.h;
      const int vs = victim->second.slot;
      const size_t b = m_.state_info(vh).bytes;
      std::printf("serve: %s session %016llx (%.1f MiB, %zu positions%s)\n", disk ? "spill" : "evict",
                  (unsigned long long)vid, b / 1048576.0, victim->second.hist.size(),
                  under_pressure ? ", headroom-guard" : "");
      picked.insert(vid);
      if (disk) {
        if (vs >= 0) persist_slot(vs, true);  // what it holds live goes with it
        state({{kStSpill, vh, 0, 0}});        // persist + spill together per victim, then re-read usage
        bytes = m_.state_bytes();
        forget_evicted();  // dropped from the disk tier to make room
        continue;
      }
      v.push_back({kStFree, vh, 0, 0});
      if (vs >= 0) slot_[vs] = 0;
      sess_.erase(vid);
      state(v);  // free now, then re-read the exact store bytes (shared CoW snapshots may survive)
      v.clear();
      bytes = m_.state_bytes();
    }
    if (disk && under_pressure) v.push_back({kStDropCache, 0, 0, 0});
    if (!v.empty()) state(v);
    forget_evicted();  // dropped from the disk tier to make room
    trim_hist(keep);
    if (m_.state_bytes() < bytes_before)
      for (auto& kv : sess_) kv.second.presave_stuck_saved = -1, kv.second.presave_stuck_clock = 0;  // retry idle pre-save
  }
  // A request's session (or a fork's base) that was spilled comes back to the store before its plan
  // sees it. The slots' sessions stay where they are (every command pins them). MFlashKV-inspired
  // partial unspill (DSGB10_PARTIAL_UNSPILL=1, default): inspect the common prefix before touching SSD
  // — skip disk reads completely on cold starts, and trim discarded tail pages on disk before reading
  // when continuing an own session from an earlier snapshot.
  bool unspill(const Request& rq, const std::vector<int32_t>& prompt, const std::vector<fe::ImageSpan>& spans,
               bool allow_drop, bool resume = false) {
    if (Io::cancelled(rq)) return false;
    const fe::SubmitHeader& h = rq.h;
    Session* S = find(h.session_id);
    Session* x = S;
    uint64_t id = h.session_id;
    if (!x && h.base_session_id) x = find(h.base_session_id), id = h.base_session_id;
    if (!x) return false;
    const model::Model::StateInfo si = m_.state_info(x->h);
    if (!si.on_disk) return false;
    static const bool partial_on = [] {
      const char* e = std::getenv("DSGB10_PARTIAL_UNSPILL");
      return !e || !*e || std::atoi(e) != 0;
    }();
    size_t read_bytes = si.disk_bytes;
    int upto = 0;
    if (partial_on) {
      const int n = (int)prompt.size();
      const uint32_t h_mode = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
      const bool reuse_src = (x->mode_flags == h_mode);  // engine-side mode isolation
      int p = reuse_src ? std::min(lcp(x->hist, prompt), std::max(0, n - 1)) : 0;
      if (reuse_src) p = clamp_image_prefix(p, x->img_spans, spans);
      const Plan pre_pl = reuse_src ? choose(*x, false, p, n, /*allow_disk=*/true, resume) : Plan{};
      if (pre_pl.how == kCold) {
        if (!allow_drop) return false;  // leave go() to validate and drop cleanly
        if (x == S) {
          state({{kStDrop, x->h, 0, 0}});
          x->pe_snap = -1;
          x->tail_snap = -1;
          x->enc_snaps.clear();
        }
        std::printf("serve: session %016llx cold-skip disk unspill (%.1f MiB skipped, common prefix %d)\n",
                    (unsigned long long)id, si.disk_bytes / 1048576.0, p);
        return true;
      }
      if (allow_drop && x == S && pre_pl.how == kSnap) {
        const int drop_at = std::max(pre_pl.q, pre_pl.snap);
        if (drop_at < si.saved || si.end_pos > drop_at) upto = drop_at;
      }
    }
    if (!allow_drop) upto = 0;  // never trim/drop state before sparse kNeedImages is ruled out
    const double t0 = now_s();
    state({{kStUnspill, x->h, upto, 0}});
    m_.drain();
    const model::Model::StateInfo after = m_.state_info(x->h);
    if (!after.on_disk) {
      if (upto > 0) {  // non-destructive: trim host metadata only once the disk state came back trimmed
        if (x->pe_snap > upto) x->pe_snap = -1;
        if (x->tail_snap > upto) x->tail_snap = -1;
        x->enc_snaps.erase(std::remove_if(x->enc_snaps.begin(), x->enc_snaps.end(),
                                          [upto](int e) { return e > upto; }),
                           x->enc_snaps.end());
        std::printf("serve: session %016llx partial unspill <= %d of %zu positions (%.1f MiB disk state)\n",
                    (unsigned long long)id, upto, x->hist.size(), si.disk_bytes / 1048576.0);
      }
      std::printf("serve: session %016llx back from disk: %.1f MiB, %zu positions, in %.1f ms\n", (unsigned long long)id,
                  read_bytes / 1048576.0, x->hist.size(), 1e3 * (now_s() - t0));
    } else {
      std::printf("serve: session %016llx unspill deferred (store full)\n", (unsigned long long)id);
    }
    forget_evicted();
    return false;
  }

  // The earliest position a restart of s could start from (its snapshots, its end), for the log; -1:
  // none
  int first_restart(const Session& s) const {
    const model::Model::StateInfo info = m_.state_info(s.h);
    int r = info.end_pos;
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (r < 0 || q < r) r = q;
    }
    return r;
  }

  // The restart point for continuing session s (its state live or stored) after a common prefix of p,
  // for a prompt of n positions.
  Plan choose(const Session& s, bool live, int p, int n, bool allow_disk = false, bool resume = false) const {
    Plan best;
    const model::Model::StateInfo info = m_.state_info(s.h);
    p = live ? p : std::min(p, info.saved);  // a stored session's compressed caches go as far as its pages
    const int lvl = reuse_exact();
    if (lvl >= 2 && !resume) p = std::min(p, s.pf);  // WARM: never from positions the decode step computed
    auto consider = [&](int q, int how, int snap) {
      if (q > best.q) best = Plan{q, how, snap};
    };
    // CED: a restart at q leaving fewer than 128 positions needs the decoder's rings valid at q
    // (WARM level 2: and a prompt of 128 or more always runs CED, as its cold prefill does)
    auto usable = [&](int q, bool dec_ok) {
      if (!o_.ced) return true;
      if (lvl >= 2 && !resume) return n - q >= kReplay || (dec_ok && n < kReplay);
      return n - q >= kReplay || dec_ok;
    };
    // with the ring and the carries as they were at position `end` (exact for [max(lo, w - 256), end)
    // and [max(clo, w - 16), end)), at most at `cap`
    auto from_ring = [](int end, int cap, int lo, int clo, int w) {
      int q = std::min(cap, end);
      if ((q & 1) && q - 1 < std::max(clo, w - 16)) --q;
      return q >= 0 && std::max(0, q - 128) >= std::max(lo, w - 256) ? q : -1;
    };
    // CED: else the latest restart that replays the decoder
    auto ring = [&](int end, int lo, int clo, int w, int dec_lo) {
      const int q = from_ring(end, p, lo, clo, w);
      return q < 0 || usable(q, std::max(0, q - 127) >= dec_lo) ? q
                                                                 : from_ring(end, std::min(p, n - kReplay), lo, clo, w);
    };
    if (live && !info.on_disk) consider(ring((int)s.hist.size(), s.lo, s.clo, s.w, s.dec_lo), kLive, -1);
    // P0-6: loop mode's pass-1 rings are not serialized; only a live slot state may be reused
    if ((!info.on_disk || allow_disk) && (s.mode_flags & fe::kFlagLoop) == 0) {
      if (info.end_pos >= 0) consider(ring(info.end_pos, s.end_lo, s.end_clo, s.end_w, s.end_dec_lo), kEnd, -1);
      for (const int sn : info.snaps) {
        const int q = sn & 1 ? sn - 1 : sn;
        if (q <= p && usable(q, std::find(s.enc_snaps.begin(), s.enc_snaps.end(), sn) == s.enc_snaps.end()))
          consider(q, kSnap, sn);
      }
    }
    return best;
  }

  void tokens(const Request& rq, const model::SampleOut& o, int row) {
    const bool lp = rq.h.flags & fe::kFlagLogprobs;
    const int nt = lp ? (int)std::min<uint32_t>({rq.h.n_top_logprobs, (uint32_t)model::ops::kTopLogprobs,
                                                  (uint32_t)std::max(0, o.n_top)})
                      : 0;
    const fe::TokensHeader t{rq.h.req_id, 1, (lp ? fe::kTokLogprobs : 0u) | (nt ? fe::kTokTop : 0u)};
    const uint32_t id = (uint32_t)o.row[row].token;
    Frame f(fe::kTokens);
    f.add(&t).add(&id);
    if (lp) f.add(&o.row[row].logprob);
    for (int k = 0; k < nt; ++k) {
      const fe::TopLogprob x{(uint32_t)o.top_id[row][k], o.top_lp[row][k]};
      f.add(&x);
    }
    io_.send(rq.conn, f.take());
  }

  void done(const Request& rq, uint32_t reason, uint32_t cached, uint32_t sent, double t_start, double t_first,
            std::string err = "", uint32_t prefilled_tokens = 0) {
    // cut short by the server's stop, an answer is an error to its client, not a finished one
    if (reason == fe::kCancelled && Io::stopping(rq)) reason = fe::kError, err = "the server is stopping";
    const double t_end = now_s();
    if (t_first <= 0) t_first = t_end;
    fe::DoneHeader d{};
    d.req_id = rq.h.req_id;
    d.reason = reason;
    d.prompt_tokens = rq.h.n_prompt;
    d.cached_tokens = cached;
    d.completion_tokens = sent;
    d.queue_us = us(t_start - rq.t_recv);
    d.prefill_us = us(t_first - t_start);
    d.decode_us = us(t_end - t_first);
    d.error_len = (uint32_t)err.size();
    d.prefilled_tokens = (reason == fe::kError) ? 0u : prefilled_tokens;
    io_.send(rq.conn, Frame(fe::kDone).add(&d).add(err.data(), err.size()).take());
    if (!err.empty()) std::printf("serve: request %llu: %s\n", (unsigned long long)rq.h.req_id, err.c_str());
  }

  // A submit: held while its session is in flight (a session's requests run one at a time); waiting while
  // no slot can be had (every slot's session in flight, and no time-slicing); else started.
  void admit(Request&& rq) {
    forget_evicted();
    if (flying_.count(rq.h.session_id)) return held_.push_back(std::move(rq));
    const auto it = sess_.find(rq.h.session_id);
    const int need = admit_need(rq);
    if (needs_big_slot(need) && avail_big_for_new() <= 0) return wait_.push_back(std::move(rq));
    if ((it == sess_.end() || it->second.slot < 0 || !fits(it->second.slot, need)) && pick_slot({}, need) < 0)
      return wait_.push_back(std::move(rq));
    start(std::move(rq));
  }

  // Wave 4A / 10C: batch >= min_n simultaneous short cold or warm-prefix prompts (<= max_tok new tokens,
  // total context <= 16384 for warm) through kCmdBatchPrefill (packed DP=4 prefill) or kCmdBatchTf.
  bool try_batch_start(int max_tok, int min_n, uint64_t pin_sid = 0, int max_total_tok = 0) {
    if (reuse_exact() >= 2) return false;
    static constexpr int kBatchWarmMaxCtx = model::kPoolBlocks * 8;  // 16384: L=20 pool holds every block (exact)
    const BatchPrefillOpts& bpo = batch_prefill_opts();
    const bool bp_warm = bpo.warm, bp_accept = bpo.accept, bp_packed = bpo.packed;
    const int bp_max_len = std::min(bpo.max_len, m_.prefill_cap()), bp_min_tok = bpo.min_tok;
    const int cap_n = std::min<int>((int)slot_.size(), model::ops::kMaxSess);
    struct Cand {
      Request rq;
      int slot = -1;
      int need = 0;
      uint64_t src_id = 0;
      bool is_existing = false;
      bool src_live = false;
      Plan pl{};
    };
    forget_evicted();
    const int promo_big = promoted_waiting_count();
    const int avail_big = avail_big_for_new();
    int picked_big = 0;
    std::vector<char> own_res(slot_.size(), 0);
    std::vector<char> ref_src_slot(slot_.size(), 0);
    const size_t scan_lim = std::min<size_t>(ready_.size(), (size_t)cap_n * 2);
    if (bp_warm) {
      std::vector<char> persisted(slot_.size(), 0);
      bool did_persist = false;
      int unspilled = 0;
      const int unspill_cap = std::min<int>(cap_n, 32);
      for (size_t i = 0; i < scan_lim; ++i) {
        const Request& rq = ready_[i];
        const int n = (int)rq.prompt.size();
        if (n < 1 || n > kBatchWarmMaxCtx || !rq.spans.empty() || Io::cancelled(rq)) continue;
        Session* target = find(rq.h.session_id);
        if (!target && rq.h.base_session_id) target = find(rq.h.base_session_id);
        if (target && m_.state_info(target->h).on_disk) {
          // P2-9: under a total new-token cap, never unspill a request that cannot be admitted even cold
          // (n > max_total_tok) or warm (its best common prefix still leaves n - p > max_total_tok).
          bool skip_unspill = false;
          if (max_total_tok > 0 && n > max_total_tok) {
            const int p = std::min(lcp(target->hist, rq.prompt), n - 1);
            skip_unspill = n - p > max_total_tok;
          }
          if (!skip_unspill && unspilled < unspill_cap && m_.state_bytes() < budget_) {
            unspill(rq, rq.prompt, rq.spans, false);
            ++unspilled;
          }
        }
        if (Session* ex = find(rq.h.session_id)) {
          if (!flying_.count(rq.h.session_id) && ex->slot >= 0 && fits(ex->slot, admit_need(rq)) &&
              !(promo_big > 0 && is_big_slot(ex->slot) && avail_big <= 0))
            own_res[ex->slot] = 1;
        } else if (rq.h.base_session_id != 0) {
          if (Session* src = find(rq.h.base_session_id)) {
            if (!flying_.count(rq.h.base_session_id) && src->slot >= 0) {
              ref_src_slot[src->slot] = 1;
              if (!persisted[src->slot]) {
                persisted[src->slot] = 1;
                persist_slot(src->slot, false);
                did_persist = true;
              }
            }
          }
        }
      }
      if (did_persist) forget_evicted();
    }

    int cand_total_tok = 0;
    std::vector<Cand> cands;
    std::deque<Request> skipped;
    std::vector<std::pair<char, size_t>> order;  // 1: cands index, 0: skipped index, in ready_ FIFO order
    std::set<uint64_t> seen_sid;
    std::unordered_set<uint64_t> seen_base;
    std::vector<char> used_slot(slot_.size(), 0);
    const bool bw = big_waiting();
    auto pick_free = [&](int need) -> int {
      const int ns = (int)slot_.size();
      const bool protect_big = !needs_big_slot(need) && bw;
      for (int sz = 0; sz < 2; ++sz) {
        if (sz == 1 && protect_big) break;
        for (int s = 0; s < ns; ++s)
          if (!used_slot[s] && !own_res[s] && !slot_[s] && fits(s, need) && (sz == 1 || !is_big_slot(s)))
            return s;
      }
      for (int sz = 0; sz < 2; ++sz) {
        if (sz == 1 && protect_big) break;
        for (int pass = 0; pass < 2; ++pass) {
          int best = -1;
          uint64_t oldest = UINT64_MAX;
          for (int s = 0; s < ns; ++s) {
            if (used_slot[s] || own_res[s] || !fits(s, need) || flying_.count(slot_[s])) continue;
            if (sz == 0 && is_big_slot(s)) continue;
            if (pass == 0 && ref_src_slot[s]) continue;
            const auto it = sess_.find(slot_[s]);
            const uint64_t u = it == sess_.end() ? 0 : it->second.used;
            if (u < oldest) best = s, oldest = u;
          }
          if (best >= 0) return best;
        }
      }
      return -1;
    };

    auto plan_dec_ok = [](const Session& src, const Plan& pl) -> bool {
      if (pl.how == kSnap)
        return std::find(src.enc_snaps.begin(), src.enc_snaps.end(), pl.snap) == src.enc_snaps.end();
      if (pl.how == kEnd) return std::max(0, pl.q - 127) >= src.end_dec_lo;
      if (pl.how == kLive) return std::max(0, pl.q - 127) >= src.dec_lo;
      return true;
    };

    bool have_batch_glp = false, first_batch_glp = false;
    size_t scanned = 0;
    while (!ready_.empty() && (int)cands.size() < cap_n && scanned < scan_lim) {
      Request rq = std::move(ready_.front());
      ready_.pop_front();
      ++scanned;
      const fe::SubmitHeader& h = rq.h;
      const int n = (int)rq.prompt.size();
      bool ok = n >= 1 && n < o_.max_ctx && h.session_id != 0 && h.max_new_tokens >= 1 &&
                h.max_new_tokens <= (uint32_t)INT32_MAX &&
                rq.stop.size() <= (size_t)kMaxStop && rq.spans.empty() && !(h.flags & fe::kFlagLoop) && !Io::cancelled(rq) &&
                std::isfinite(h.temperature) && h.temperature >= 0.f &&
                std::isfinite(h.top_p) && h.top_p > 0.f && h.top_p <= 1.f &&
                !((h.flags & fe::kFlagGlp) && !m_.glp_loaded()) &&
                !flying_.count(h.session_id) && !seen_sid.count(h.session_id) && !seen_base.count(h.session_id);
      if (ok && pin_sid != 0 && h.base_session_id == pin_sid) ok = false;  // never fork an in-progress prefill session
      if (ok && have_batch_glp && (((h.flags & fe::kFlagGlp) != 0) != first_batch_glp)) ok = false;
      // a fork of a session that an earlier candidate of this batch already continues (or forks from) stays out
      if (ok && h.base_session_id != 0 && h.base_session_id != h.session_id && seen_sid.count(h.base_session_id))
        ok = false;
      if (ok) {
        for (const int32_t t : rq.prompt)
          if (t < 0 || t >= model::kVocab) { ok = false; break; }
      }
      const int need = ok ? admit_need(rq) : 0;
      if (ok && needs_big_slot(need) && picked_big >= avail_big) ok = false;
      uint64_t src_id = 0;
      bool is_existing = false, src_live = false;
      Plan pl{};
      int s = -1;
      if (ok) {
        Session* ex = find(h.session_id);
        Session* src = ex ? ex : (h.base_session_id ? find(h.base_session_id) : nullptr);
        if (ex) {
          is_existing = true;
          src_live = (ex->slot >= 0 && !used_slot[ex->slot] && fits(ex->slot, need) &&
                      !(is_big_slot(ex->slot) && promo_big > 0 && picked_big >= avail_big));
          const uint32_t h_mode = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
          bool warm_ok = false;
          if (bp_warm && ex->mode_flags == h_mode && n <= kBatchWarmMaxCtx && !m_.state_info(ex->h).on_disk) {
            int p = clamp_image_prefix(std::min(lcp(ex->hist, rq.prompt), n - 1), ex->img_spans, rq.spans);
            const Plan epl = choose(*ex, src_live, p, n);
            const int new_len = n - epl.q;
            const bool ced_ok = o_.ced && bp_packed && new_len >= kReplay && new_len <= bp_max_len;
            if (epl.how != kCold && epl.q > 0 && new_len >= 1 && new_len <= max_tok &&
                (!(min_n == 1 && bp_packed) || new_len <= bp_max_len) && (plan_dec_ok(*ex, epl) || ced_ok)) {
              pl = epl;
              warm_ok = true;
            }
          }
          if (warm_ok) {
            src_id = h.session_id;
            s = src_live ? ex->slot : pick_free(need);
            if (s < 0) ok = false;
          } else if (m_.state_info(ex->h).on_disk && ex->mode_flags == h_mode) {
            ok = false;  // don't cold-wipe a throttled on-disk own session's SSD KV; let go() unspill/reuse it
          } else if (n <= max_tok && (n < o_.snap_every || (bp_packed && o_.ced && n >= kReplay && n <= bp_max_len))) {
            // Wave 2 fix: allow existing sessions needing a cold restart (e.g. short prompt re-runs
            // with 0 snapshots or spilled history) to batch through kCmdBatchPrefill instead of
            // falling back to serial 110ms-per-request prefill!
            pl = Plan{0, kCold, -1};
            src_id = h.session_id;
            s = src_live ? ex->slot : pick_free(need);
            if (s < 0) ok = false;
          } else {
            ok = false;
          }
        } else {
          bool warm_fork = false;
          if (src) {
            const uint32_t h_mode = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
            if (src->mode_flags != h_mode) {
              src = nullptr;  // different mode: force a cold start, never reuse its KV/snapshots
            } else {
              int p = clamp_image_prefix(std::min(lcp(src->hist, rq.prompt), n - 1), src->img_spans, rq.spans);
              const Plan fpl = choose(*src, false, p, n, /*allow_disk=*/true);
              if (fpl.how != kCold) {
                if (m_.state_info(src->h).on_disk) {
                  ok = false;  // a warm fork needs src's blocks in the store
                } else {
                  const int new_len = n - fpl.q;
                  const bool ced_ok = o_.ced && bp_packed && new_len >= kReplay && new_len <= bp_max_len;
                  const bool fly_base = flying_.count(h.base_session_id) != 0;
                  const bool base_ok = !fly_base || (fpl.how == kSnap && m_.state_info(src->h).saved >= fpl.q);
                  if (bp_warm && n <= kBatchWarmMaxCtx && base_ok && fpl.q > 0 &&
                      new_len >= 1 && new_len <= max_tok &&
                      (!(min_n == 1 && bp_packed) || new_len <= bp_max_len) && (plan_dec_ok(*src, fpl) || ced_ok)) {
                    pl = fpl;
                    src_id = h.base_session_id;
                    warm_fork = true;
                  } else {
                    ok = false;
                  }
                }
              }
            }
          }
          if (ok && !warm_fork) {
            if (n > max_tok || (n >= o_.snap_every && !(bp_packed && o_.ced && n >= kReplay && n <= bp_max_len))) ok = false;
          }
          if (ok) {
            s = pick_free(need);
            if (s < 0) ok = false;
          }
        }
      }
      if (ok) {
        const int cand_new_tok = n - pl.q;
        if (max_total_tok > 0 && !cands.empty() && cand_total_tok + cand_new_tok > max_total_tok)
          ok = false;  // total new-token cap: skip (FIFO preserved via skipped)
        else
          cand_total_tok += cand_new_tok;
      }
      if (!ok) {
        skipped.push_back(std::move(rq));
        order.emplace_back(0, skipped.size() - 1);
        continue;
      }
      if (!have_batch_glp) {
        have_batch_glp = true;
        first_batch_glp = (h.flags & fe::kFlagGlp) != 0;
      }
      used_slot[s] = 1;
      if (is_big_slot(s)) ++picked_big;
      seen_sid.insert(h.session_id);
      if (h.base_session_id != 0 && h.base_session_id != h.session_id) seen_base.insert(h.base_session_id);
      cands.push_back(Cand{std::move(rq), s, need, src_id, is_existing, src_live, pl});
      order.emplace_back(1, cands.size() - 1);
    }
    if ((int)cands.size() < min_n) {
      // Restore the original ready_ FIFO order exactly, interleaving skipped and admitted entries.
      for (auto it = order.rbegin(); it != order.rend(); ++it) {
        if (it->first) ready_.push_front(std::move(cands[it->second].rq));
        else ready_.push_front(std::move(skipped[it->second]));
      }
      return false;
    }
    const bool batch_glp = (cands[0].rq.h.flags & fe::kFlagGlp) != 0;
    const int N_sel = (int)cands.size();
    const double t_batch0 = now_s();
    forget_evicted();
    std::vector<Flight> fl;
    std::vector<Session*> S;
    std::vector<int> src_pfs;
    std::vector<char> needs_ced;
    std::vector<BatchEntry> e;
    std::vector<std::vector<int32_t>> toks;
    fl.reserve(N_sel), S.reserve(N_sel), src_pfs.reserve(N_sel), needs_ced.reserve(N_sel);
    e.reserve(N_sel), toks.reserve(N_sel);
    std::vector<Request> bounced;  // downgraded warm candidates too large for a batch: back to ready_ for go()
    int total_tok = 0, n_warm = 0;
    static const int force_ntop = getenv("DSGB10_FORCE_NTOP") ? atoi(getenv("DSGB10_FORCE_NTOP")) : 0;
    static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
    static const bool delta_on = copy_on && CopyKnobs::get().delta;
    const int pcap = m_.prefill_cap();

    // Pin all selected sessions before the first command goes out (so no setup command can evict them).
    for (int k = 0; k < N_sel; ++k) flying_.insert(cands[k].rq.h.session_id);

    for (int k = 0; k < N_sel; ++k) {
      const uint64_t sid = cands[k].rq.h.session_id;
      Request rq = std::move(cands[k].rq);
      const int s = cands[k].slot;
      const int n = (int)rq.prompt.size();
      Plan pl = cands[k].pl;
      int q = pl.q;
      Session* src = cands[k].src_id ? find(cands[k].src_id) : nullptr;
      // P0-3: an existing session that lives in another slot: flush its old slot first (c.slot = old_s) so
      // kStSave/kStSnapEnd reads its working state from the slot that holds it, before migrating it to s.
      if (cands[k].is_existing) {
        Session* sp0 = find(sid);
        if (sp0 && sp0->slot >= 0 && sp0->slot != s) {
          const int old_s = sp0->slot;
          if (slot_[old_s] == sid) {
            persist_slot(old_s, true);
            forget_evicted();
          } else {
            slot_[old_s] = 0;
            sp0->slot = -1;
          }
          src = cands[k].src_id ? find(cands[k].src_id) : nullptr;
        }
      }
      char need_ced_k = 0;
      bool downgraded = false;
      if (!src && pl.how != kCold) {
        pl = Plan{0, kCold, -1};
        q = 0;
        downgraded = true;
      }
      if (src && pl.how != kCold) {
        // Wave 1E invariant guard: an earlier candidate's persist_ops/kStCopySnaps in this batch can evict
        // or spill src->h under VRAM pressure. Verify the full stored contract (pages, on_disk, snap, end_pos >= q)
        // without falsely downgrading valid kEnd reuses where q < end_pos within the 128-token ring tail.
        const model::Model::StateInfo si = m_.state_info(src->h);
        const bool snap_ok = pl.how != kSnap ||
                             std::find(si.snaps.begin(), si.snaps.end(), pl.snap) != si.snaps.end();
        const bool end_ok = pl.how != kEnd || (si.end_pos >= q && si.end_pos >= 0);
        const bool saved_ok = (cands[k].src_live || si.saved >= q) && !si.on_disk;
        if (!saved_ok || !snap_ok || !end_ok) {
          pl = Plan{0, kCold, -1};
          q = 0;
          need_ced_k = 0;
          downgraded = true;
        } else {
          need_ced_k = plan_dec_ok(*src, pl) ? 0 : 1;
        }
      }
      // A downgraded warm candidate with a long prompt must not enter batch_tf_loop (un-cancellable trap);
      // return it to ready_ so it runs through the normal chunked go().
      if (downgraded && (n > max_tok || n > bp_max_len || n > pcap)) {
        flying_.erase(sid);
        bounced.push_back(std::move(rq));
        continue;
      }
      Flight f;
      f.rq = std::move(rq);
      const fe::SubmitHeader& h = f.rq.h;
      f.t_start = now_s();
      f.sp.temperature = h.temperature;
      f.sp.top_p = h.top_p;
      f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (uint32_t)model::ops::kSampTopKMask), h.temperature, h.top_p,
                                        (h.flags & fe::kFlagSeed) != 0);
      if (h.flags & fe::kFlagExact) f.sp.top_k |= model::ops::kSampExact;
      if (h.flags & fe::kFlagGlp) f.sp.top_k |= model::ops::kSampGlp;
      f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
      if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
      f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();

      Session* sp = cands[k].is_existing ? find(h.session_id) : nullptr;
      std::vector<StateOp> v;
      if (slot_[s] && slot_[s] != h.session_id) {
        if (Session* y = find(slot_[s])) {
          persist_ops(*y, v);
          y->slot = -1;
        }
        slot_[s] = 0;
      }
      if (!sp) {
        Session ns;
        ns.h = next_h_++;
        sp = &sess_.emplace(h.session_id, std::move(ns)).first->second;
      }
      if (src && pl.how != kCold) {
        if (!cands[k].src_live && q > 0) v.push_back({kStLoad, src->h, q, 0});
        if (pl.how == kSnap) v.push_back({kStRestore, src->h, pl.snap, 0});
        if (pl.how == kEnd) v.push_back({kStRestoreEnd, src->h, 0, 0});
        if (src != sp) v.push_back({kStCopySnaps, src->h, sp->h, q});
        else v.push_back({kStDrop, sp->h, q, 0});
      } else if (src && src == sp) {
        // Existing session doing a cold restart in a batch: drop stale history/snapshots from pos 0.
        v.push_back({kStDrop, sp->h, 0, 0});
      }
      if (q > 0) ++n_warm;
      if (pl.how == kCold) {
        sp->lo = sp->clo = sp->w = 0;
      } else if (pl.how == kSnap) {
        sp->lo = pl.snap - 128; sp->clo = q; sp->w = q;
      } else {
        const int old_lo  = pl.how == kEnd ? src->end_lo  : src->lo;
        const int old_clo = pl.how == kEnd ? src->end_clo : src->clo;
        const int old_w   = pl.how == kEnd ? src->end_w   : src->w;
        sp->lo  = std::max(0, std::max(old_lo,  old_w - 256));
        sp->clo = std::min(q, std::max(0, std::max(old_clo, old_w - 16)));
        sp->w   = q;
      }
      slot_[s] = h.session_id;
      sp->slot = s;
      sp->mode_flags = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
      sp->used = ++clock_;
      sp->t_used = unix_now();
      sp->hist.assign(f.rq.prompt.begin(), f.rq.prompt.begin() + q);
      sp->img_spans.clear();  // try_batch_start only admits text-only requests
      if (sp->pe_snap > q) sp->pe_snap = -1;
      if (sp->tail_snap > q) sp->tail_snap = -1;
      if (src && src != sp && pl.how != kCold) sp->enc_snaps = src->enc_snaps;
      sp->enc_snaps.erase(std::remove_if(sp->enc_snaps.begin(), sp->enc_snaps.end(), [q](int x) { return x > q; }),
                          sp->enc_snaps.end());
      sp->dec_lo = !src || pl.how == kCold ? 0
                 : need_ced_k             ? kNever
                 : pl.how == kSnap         ? std::max(0, q - 127)
                 : pl.how == kEnd          ? src->end_dec_lo
                                           : src->dec_lo;
      f.q = q;
      f.pl = pl;

      Cmd c{};
      c.op = kCmdTokens;
      c.slot = s;
      c.pos0 = copy_on ? 0 : std::max(0, q - 3);
      if (delta_on && q > 3) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        while (L < lim && hh[L] == f.rq.prompt[L]) ++L;
        c.pos0 = L;
        c.delta = 1;
        c.hist_hash = copy_hist_hash(hh.data(), L);
      }
      c.n = n - c.pos0;
      c.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state ops in batch_start", v.size());
      c.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), c.ops);
      issue(c);
      bcast_payload(ring_, f.rq.prompt.data() + c.pos0, (size_t)c.n * 4, 0);
      m_.set_tokens(c.pos0, c.n, f.rq.prompt.data() + c.pos0);
      if (c.n > 0) m_.engram_prefetch_tokens(s, c.pos0, f.rq.prompt.data() + c.pos0, std::min(c.n, 2048));
      if (copy_on) {
        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), c.n_pred);
      }

      BatchEntry be{};
      be.slot = s;
      be.handle = sp->h;
      be.pos0 = q;
      be.max_new = n - q;
      be.limit = m_.slot_ctx(s);
      be.sp = f.sp;
      S.push_back(sp);
      src_pfs.push_back(src ? src->pf : 0);
      needs_ced.push_back(need_ced_k);
      e.push_back(be);
      toks.emplace_back(f.rq.prompt.begin() + q, f.rq.prompt.end());
      fl.push_back(std::move(f));
      total_tok += n - q;
    }
    for (auto it = bounced.rbegin(); it != bounced.rend(); ++it) ready_.push_front(std::move(*it));
    for (auto it = skipped.rbegin(); it != skipped.rend(); ++it) ready_.push_front(std::move(*it));
    const int N = (int)fl.size();
    if (N < 1) return false;

    int max_len = 0, min_len = e[0].max_new, n_ced_need = 0;
    bool any_needs_ced = false;
    for (int k = 0; k < N; ++k) {
      max_len = std::max(max_len, e[k].max_new);
      min_len = std::min(min_len, e[k].max_new);
      if (o_.ced && e[k].max_new >= kReplay) ++n_ced_need;
      if (needs_ced[k]) any_needs_ced = true;
    }
    const int eff_min_tok = n_warm > 0 ? std::min(bp_min_tok, 256) : bp_min_tok;
    // Bug #14C invariant: any candidate admitted on an encoder-only CED snapshot (needs_ced[k]) MUST run via
    // packed CED prefill even if a sibling was downgraded to kCold with max_new > bp_max_len.
    const bool use_packed = bp_packed && (any_needs_ced ||
                            ((N >= 2 || min_n == 1) && (n_warm > 0 || min_len >= 4) &&
                             (total_tok >= eff_min_tok || n_ced_need > 0) && max_len <= bp_max_len));

    std::vector<int32_t> tok0(N, 0);
    std::vector<char> sent(N, 0);
    std::vector<char> used_ced(N, 0);
    std::vector<char> used_packed(N, 0);
    auto run_tf_group = [&](const std::vector<int>& idxs) {
      const int sub_n = (int)idxs.size();
      if (sub_n <= 0) return;
      std::vector<BatchEntry> sub_e(sub_n);
      std::vector<std::vector<int32_t>> sub_t(sub_n);
      for (int i = 0; i < sub_n; ++i) {
        const int gk = idxs[i];
        if (needs_ced[gk])
          die("serve: Bug #14C invariant violation: encoder-only snapshot entry %d routed to kCmdBatchTf (pos0=%d len=%d)",
              gk, e[gk].pos0, e[gk].max_new);
        sub_e[i] = e[gk];
        sub_t[i] = toks[gk];
      }
      const int G = std::max(1, std::min<int>(model::kMaxSessRows, model::kMaxRows / sub_n));
      Cmd bc{};
      bc.op = kCmdBatchTf;
      bc.rows = G;
      bc.n = sub_n;
      bc.slot = sub_e[0].slot;
      bc.flags = model::kFlagNoHead | (bp_accept && m_.spec_batch_entries() >= 2 ? model::kFlagSpecAccept : 0) |
                 (batch_glp ? kCmdGlp : 0);
      issue(bc);
      bcast_tf(ring_, bc, sub_e, sub_t, 0);
      std::vector<int> seen(sub_n, 0);
      batch_tf_loop(m_, bc, sub_e, sub_t, wd_, [&](int i, const model::SampleOut& o, int row) {
        if (++seen[i] == sub_e[i].max_new) {
          const int gk = idxs[i];
          Flight& f = fl[gk];
          f.t_first = now_s();
          if (!Io::cancelled(f.rq)) {
            tok0[gk] = o.row[row].token;
            tokens(f.rq, o, row);
            f.out.push_back(tok0[gk]);
            sent[gk] = 1;
          }
        }
      });
    };
    if (use_packed) {
      std::vector<int> idx_ced, idx_ex, idx_tf;
      for (int k = 0; k < N; ++k) {
        const int end_k = e[k].pos0 + e[k].max_new;
        const bool fits_packed = e[k].max_new <= pcap && end_k <= model::kPoolBlocks * 8;
        if (needs_ced[k]) {
          if (!o_.ced || e[k].max_new < kReplay || !fits_packed)
            die("serve: Bug #14C invariant violation: needs_ced entry %d cannot fit packed CED (pos0=%d len=%d pcap=%d)",
                k, e[k].pos0, e[k].max_new, pcap);
          idx_ced.push_back(k);
        } else if (o_.ced && e[k].max_new >= kReplay && fits_packed) {
          idx_ced.push_back(k);
        } else if (e[k].max_new <= bp_max_len && fits_packed) {
          idx_ex.push_back(k);
        } else {
          idx_tf.push_back(k);
        }
      }
      auto run_packed_group = [&](const std::vector<int>& idxs, bool do_ced) {
        const int G_n = (int)idxs.size();
        const int max_sub_n =
            do_ced ? std::min<int>(model::ops::kMaxSess, std::max(1, pcap / kReplay))
                   : std::min<int>({(int)model::ops::kMaxSess, G_n, std::max(1, (pcap + 3) / 4)});
        for (int b0 = 0; b0 < G_n; ) {
          int b1 = b0, sub_tok = 0;
          while (b1 < G_n && (b1 == b0 || (sub_tok + e[idxs[b1]].max_new <= pcap && (b1 - b0) < max_sub_n))) {
            sub_tok += e[idxs[b1]].max_new;
            ++b1;
          }
          const int sub_n = b1 - b0;
          std::vector<int> sub_idx(idxs.begin() + b0, idxs.begin() + b1);
          if (sub_tok >= 4) {
            std::vector<BatchEntry> sub_e(sub_n);
            std::vector<std::vector<int32_t>> sub_t(sub_n);
            for (int i = 0; i < sub_n; ++i) {
              sub_e[i] = e[sub_idx[i]];
              sub_t[i] = toks[sub_idx[i]];
            }
            Cmd bc{};
            bc.op = kCmdBatchPrefill;
            bc.rows = sub_tok;
            bc.n = sub_n;
            bc.slot = sub_e[0].slot;
            bc.flags = (bp_accept && m_.spec_batch_entries() >= 2 ? model::kFlagSpecAccept : 0) |
                       (do_ced ? model::kFlagPrefillCed : 0) | (batch_glp ? kCmdGlp : 0);
            issue(bc);
            bcast_tf(ring_, bc, sub_e, sub_t, 0);
            batch_prefill_packed(m_, bc, sub_e, sub_t, wd_, [&](int i, const model::SampleOut& o, int row) {
              const int gk = sub_idx[i];
              Flight& f = fl[gk];
              f.t_first = now_s();
              used_packed[gk] = 1;
              if (do_ced) used_ced[gk] = 1;
              if (!Io::cancelled(f.rq)) {
                tok0[gk] = o.row[row].token;
                tokens(f.rq, o, row);
                f.out.push_back(tok0[gk]);
                sent[gk] = 1;
              }
            });
          } else {
            run_tf_group(sub_idx);
          }
          b0 = b1;
        }
      };
      if (!idx_ced.empty()) run_packed_group(idx_ced, true);
      if (!idx_ex.empty()) run_packed_group(idx_ex, false);
      if (!idx_tf.empty()) run_tf_group(idx_tf);
      const double dt_ms = 1e3 * (now_s() - t_batch0);
      std::printf("serve: batch_prefill_packed %d requests (%d warm, %zu ced, %zu tf, %d new tokens, max_len=%d) in %.1f ms (%.0f tok/s)\n",
                  N, n_warm, idx_ced.size(), idx_tf.size(), total_tok, max_len, dt_ms, total_tok / std::max(1e-6, dt_ms * 1e-3));
    } else {
      std::vector<int> all_idx(N);
      for (int k = 0; k < N; ++k) all_idx[k] = k;
      run_tf_group(all_idx);
      const int G = std::max(1, std::min<int>(model::kMaxSessRows, model::kMaxRows / N));
      const double dt_ms = 1e3 * (now_s() - t_batch0);
      std::printf("serve: batch_prefill %d requests (%d warm, %d new tokens, G=%d) in %.1f ms (%.0f tok/s)\n",
                  N, n_warm, total_tok, G, dt_ms, total_tok / std::max(1e-6, dt_ms * 1e-3));
    }

    for (int k = 0; k < N; ++k) {
      Flight& f = fl[k];
      const int n = (int)f.rq.prompt.size();
      Session* sk = find(f.rq.h.session_id);
      if (!sk) {
        ended(f, fe::kCancelled);
        continue;
      }
      sk->hist.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      f.prefilled = n;
      sk->w = std::max(sk->w, n);
      sk->pf = used_packed[k] && f.q <= src_pfs[k] ? n : std::min(src_pfs[k], f.q);
      if (used_ced[k]) sk->dec_lo = n - kReplay;
      if (!sent[k] || Io::cancelled(f.rq)) {
        ended(f, fe::kCancelled);
        continue;
      }
      // Save prompt-end window snapshot (matching go()) so multi-turn follow-ups that drop reasoning
      // hit kSnap at `n` instead of restarting cold after a batched prefill.
      if ((bp_accept || !m_.spec()) && n >= 128 && n % o_.snap_every != 0 && n != sk->pe_snap) {
        Cmd sc{};
        sc.op = kCmdState;
        sc.slot = e[k].slot;
        if (sk->pe_snap >= 0) sc.ops[sc.n_ops++] = {kStDropSnap, sk->h, sk->pe_snap, 0};
        sc.ops[sc.n_ops++] = {kStSnap, sk->h, n, 0};
        sk->pe_snap = n;
        issue(sc);
      }
      if (stop_id(f, tok0[k])) {
        ended(f, fe::kStop);
        continue;
      }
      if ((int)f.out.size() >= (int)f.rq.h.max_new_tokens) {
        ended(f, fe::kLength);
        continue;
      }
      f.t_paused = now_s();
      rot_.push_back(std::move(f));
    }
    return true;
  }

  // Tier 2B: admit up to 2 ready warm requests whose cumulative new tokens fit max_new_tok, for ANY
  // context length (up to 1M) strictly from in-RAM sessions (no disk unspill, no image injection).
  bool try_admit_short_warm(int max_new_tok, uint64_t pin_sid) {
    forget_evicted();
    if (max_new_tok <= 0) return false;
    static constexpr int kMaxAdmit = 2;
    const int cap_n = std::min<int>((int)slot_.size(), model::ops::kMaxSess);
    const size_t scan_lim = std::min<size_t>(ready_.size(), (size_t)cap_n * 2);
    int rem_budget = max_new_tok, admitted_count = 0;
    std::deque<Request> skipped;
    std::unordered_set<uint64_t> blocked_sid;
    bool bw = big_waiting();  // snapshot across pops (protects big slots even after a big request moves to skipped)
    size_t scanned = 0;
    while (!ready_.empty() && admitted_count < kMaxAdmit && scanned < scan_lim) {
      forget_evicted();
      bw = bw || big_waiting();
      Request rq = std::move(ready_.front());
      ready_.pop_front();
      ++scanned;
      const fe::SubmitHeader& h = rq.h;
      const int n = (int)rq.prompt.size();
      bool ok = n >= 1 && n < o_.max_ctx && h.session_id != 0 && h.max_new_tokens >= 1 &&
                h.max_new_tokens <= (uint32_t)INT32_MAX && rq.stop.size() <= (size_t)kMaxStop &&
                !(h.flags & fe::kFlagLoop) && !Io::cancelled(rq) && std::isfinite(h.temperature) &&
                h.temperature >= 0.f && std::isfinite(h.top_p) && h.top_p > 0.f && h.top_p <= 1.f &&
                !((h.flags & fe::kFlagGlp) && !m_.glp_loaded()) && !flying_.count(h.session_id) &&
                h.session_id != pin_sid && h.base_session_id != pin_sid &&
                !blocked_sid.count(h.session_id) && !(h.base_session_id && blocked_sid.count(h.base_session_id));
      Session* ex = ok ? find(h.session_id) : nullptr;
      Session* src = ok ? (ex ? ex : (h.base_session_id ? find(h.base_session_id) : nullptr)) : nullptr;
      const uint32_t h_mode = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
      if (ok && (!src || src->mode_flags != h_mode || m_.state_info(src->h).on_disk)) ok = false;
      if (ok && !ex && src->slot >= 0) ok = false;  // never persist a live base inside a yield
      if (ok && !rq.spans.empty()) {  // vision: spans valid and fully at/before restart point q (no new images)
        size_t end = 0;
        for (const fe::ImageSpan& sp : rq.spans) {
          if (sp.rows < 3 || sp.rows > fe::kMaxImageRows || sp.start < end ||
              (size_t)sp.start + sp.rows >= (size_t)n) {
            ok = false;
            break;
          }
          for (uint32_t k = 0; k < sp.rows; ++k)
            if ((uint32_t)rq.prompt[sp.start + k] != fe::kImageTokenId) {
              ok = false;
              break;
            }
          if (!ok) break;
          end = (size_t)sp.start + sp.rows;
        }
      }
      Plan pl{};
      if (ok) {
        const int p = clamp_image_prefix(std::min(lcp(src->hist, rq.prompt), n - 1), src->img_spans, rq.spans);
        const int need = admit_need(rq);
        const int promo_big = promoted_waiting_count();
        const int avail_big = avail_big_for_new();
        if (src->slot >= 0 && is_big_slot(src->slot) && promo_big > 0 && avail_big <= 0) {
          ok = false;
        } else if (needs_big_slot(need) && avail_big <= 0) {
          ok = false;
        } else {
          const bool src_live = src->slot >= 0 && fits(src->slot, need) &&
                                (src == ex || !flying_.count(h.base_session_id)) &&
                                !(is_big_slot(src->slot) && promo_big > 0 && avail_big <= 0);
          if (!src_live && pick_slot({pin_sid}, need, bw, /*allow_evict_rot=*/false) < 0) ok = false;
          if (ok) {
            pl = choose(*src, src_live, p, n, /*allow_disk=*/false, /*resume=*/false);
            if (pl.how == kCold || pl.q <= 0 || n - pl.q < 1 || n - pl.q > rem_budget) ok = false;
          }
        }
      }
      if (ok && !rq.spans.empty()) {
        for (const fe::ImageSpan& sp : rq.spans)
          if ((int)(sp.start + sp.rows) > pl.q) {
            ok = false;
            break;
          }
      }
      if (!ok) {
        blocked_sid.insert(h.session_id);
        skipped.push_back(std::move(rq));
        continue;
      }
      const int new_len = n - pl.q;
      if (start_one_no_yield(std::move(rq), pin_sid, bw)) {
        ++admitted_count;
        rem_budget -= new_len;
      }
    }
    for (auto it = skipped.rbegin(); it != skipped.rend(); ++it) ready_.push_front(std::move(*it));
    return admitted_count > 0;
  }

  // A request checked, then its flight's first run.
  bool prepare_flight(Request&& rq, Flight& f) {
    f.rq = std::move(rq);
    const fe::SubmitHeader& h = f.rq.h;
    f.t_start = now_s();
    const int n = (int)f.rq.prompt.size();
    std::string err;
    if (n < 1) err = "empty prompt";
    else if (n >= o_.max_ctx) err = "a prompt of " + std::to_string(n) + " tokens does not fit the context of " + std::to_string(o_.max_ctx);
    else if (h.session_id == 0) err = "session id 0";
    else if (h.max_new_tokens < 1) err = "max_new_tokens 0";
    else if (h.max_new_tokens > (uint32_t)INT32_MAX) err = "max_new_tokens too large";
    else if (f.rq.stop.size() > (size_t)kMaxStop) err = "more than " + std::to_string(kMaxStop) + " stop ids";
    else if (!std::isfinite(h.temperature) || !(h.temperature >= 0.f) || !std::isfinite(h.top_p) ||
             !(h.top_p > 0.f && h.top_p <= 1.f))
      err = "bad sampling parameters";
    else if ((h.flags & fe::kFlagGlp) && !m_.glp_loaded()) err = "GLP requested but engine started without --glp-file";
    for (const int32_t t : f.rq.prompt)
      if (err.empty() && (t < 0 || t >= model::kVocab)) err = "token id out of range";
    for (size_t i = 0, end = 0; err.empty() && i < f.rq.spans.size(); ++i) {  // vision: spans in order, all image ids
      const fe::ImageSpan& s = f.rq.spans[i];
      if (s.rows < 3 || s.start < end || (size_t)s.start + s.rows >= (size_t)n) err = "bad image span";
      for (uint32_t k = 0; err.empty() && k < s.rows; ++k)
        if ((uint32_t)f.rq.prompt[s.start + k] != fe::kImageTokenId) err = "image span over a text token";
      end = (size_t)s.start + s.rows;
    }
    if (!err.empty() || Io::cancelled(f.rq)) {
      done(f.rq, err.empty() ? fe::kCancelled : fe::kError, 0, 0, f.t_start, 0, err);
      Io::forget(f.rq);
      return false;
    }
    f.sp.temperature = h.temperature;
    f.sp.top_p = h.top_p;
    // couple (DSGB10_GSAMPLE): the Gumbel-path bit rides in top_k (model.h); without the variable this is the old value
    // (a top-k of 2^30 or more keeps every token either way)
    f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (uint32_t)model::ops::kSampTopKMask), h.temperature, h.top_p,
                                      (h.flags & fe::kFlagSeed) != 0);
    if (h.flags & fe::kFlagExact) f.sp.top_k |= model::ops::kSampExact;
    if (h.flags & fe::kFlagGlp) f.sp.top_k |= model::ops::kSampGlp;
    f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
    // stack4: a request that wants logprobs keeps the full head (the certified head gives the argmax, not the partition sum)
    if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
    {  // stack4 (DSGB10_FORCE_NTOP, measurement only): every request's rows carry their top logprobs in SampleOut (the step log)
      static const int force_ntop = getenv("DSGB10_FORCE_NTOP") ? atoi(getenv("DSGB10_FORCE_NTOP")) : 0;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
    }
    f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
    return true;
  }

  void start(Request&& rq) {
    Flight f;
    if (!prepare_flight(std::move(rq), f)) return;
    flying_.insert(f.rq.h.session_id);
    if (go(f, false)) {  // it decodes in the next run, first
      f.t_paused = now_s();
      rot_.push_front(std::move(f));
    }
  }

  bool start_one_no_yield(Request&& rq, uint64_t pin_sid, bool extra_bw = false) {
    Flight f;
    if (!prepare_flight(std::move(rq), f)) return false;
    flying_.insert(f.rq.h.session_id);
    if (go(f, false, {pin_sid}, /*allow_yield=*/false, extra_bw)) {
      f.t_paused = now_s();
      rot_.push_front(std::move(f));
    }
    return true;
  }

  // Flight f's prompt run in a slot: the request's first (resume false), or the resume of a request whose
  // session lost its slot, which runs the prompt and the tokens sent so far (the session holds them: it
  // restarts at their last position, exact continuation, one row; `keep`: the sessions whose slots it may
  // not take). Either way it sends a token, the flight's next to feed, and leaves its session live in the
  // slot; false when that token (or a cancel) ended the request. The sampler's noise is a function of the
  // seed and the position, so a request run in pieces samples what a single run would.
  bool go(Flight& f, bool resume, const std::set<uint64_t>& keep = {}, bool allow_yield = true,
          bool extra_bw = false) {
    const fe::SubmitHeader& h = f.rq.h;
    const double t0 = now_s();
    std::vector<int32_t> cont;
    if (resume) {
      if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);
      cont.reserve(f.rq.prompt.size() + f.out.size());
      cont.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      cont.insert(cont.end(), f.out.begin(), f.out.end());
      if ((int)cont.size() >= o_.max_ctx) return ended(f, fe::kContext);
    }
    if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);
    const std::vector<int32_t>& prompt = resume ? cont : f.rq.prompt;
    const int n = (int)prompt.size();
    Turn resumed;
    Turn& tu = resume ? resumed : f.tu;  // the log splits a request's first run
    forget_evicted();
    if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);
    const bool sparse_mask = !f.rq.spans.empty() && !f.rq.span_present.empty();
    int max_omitted_end = 0;
    if (!resume && sparse_mask) {
      if (f.rq.span_present.size() != f.rq.spans.size()) die("serve: span_present size mismatch");
      for (size_t i = 0; i < f.rq.spans.size(); ++i) {
        const fe::ImageSpan& sp = f.rq.spans[i];
        if (!f.rq.span_present[i]) max_omitted_end = std::max(max_omitted_end, (int)(sp.start + sp.rows));
      }
      if (max_omitted_end > 0) {
        // Rule out kNeedImages BEFORE unspill()/persist_slot() can drop or trim pre-existing session state.
        Session* pre_s = find(h.session_id);
        Session* pre_src = pre_s ? pre_s : (h.base_session_id ? find(h.base_session_id) : nullptr);
        const uint32_t pre_mode = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
        if (!pre_src || pre_src->mode_flags != pre_mode) {
          f.q = 0;
          return ended(f, fe::kNeedImages);
        }
        const int pre_p =
            clamp_image_prefix(std::min(lcp(pre_src->hist, prompt), n - 1), pre_src->img_spans, f.rq.spans);
        const Plan pre_pl = choose(*pre_src, pre_src->slot >= 0 && !m_.state_info(pre_src->h).on_disk, pre_p, n,
                                   /*allow_disk=*/true, /*resume=*/false);
        if (pre_pl.q < max_omitted_end) {
          f.q = pre_pl.q;
          f.pl = pre_pl;
          return ended(f, fe::kNeedImages);
        }
      }
    }
    const bool cold_skipped = unspill(f.rq, prompt, f.rq.spans, max_omitted_end == 0, resume);

    // ---- the slot, where the state comes from, and from which position on it is computed
    Session* S = find(h.session_id);
    if (!resume) f.had_session = (S != nullptr);
    Session* src = S;
    uint64_t src_id = h.session_id;
    if (!S && h.base_session_id) src = find(h.base_session_id), src_id = h.base_session_id;
    const uint32_t h_mode = h.flags & (fe::kFlagGlp | fe::kFlagLoop);
    bool reuse_src = src && src->mode_flags == h_mode;  // engine-side mode isolation
    // the session's own slot. A fork takes its base's when no request of the base is in flight: the base's
    // state goes to the store, and the fork goes on from it in place. A base in flight keeps its slot; its
    // state goes to the store, and the fork starts from there in a slot of its own.
    const int need = flight_need(f);
    int s = S ? S->slot : -1;
    if (s >= 0 && !fits(s, need)) {  // a small slot: the session moves to a big one
      persist_slot(s, true);
      forget_evicted();
      s = -1;
    }
    if (!S && src && src->slot >= 0) {
      if (!flying_.count(src_id) && fits(src->slot, need)) s = src->slot;
      else {
        persist_slot(src->slot, false);
        forget_evicted();
        src = find(src_id);
        if (!src) reuse_src = false;
      }
    }
    if (s < 0) s = pick_slot(keep, need, extra_bw);
    if (s < 0) die("serve: no slot for request %llu", (unsigned long long)h.req_id);  // admit() saw one
    const bool src_live = src && src->slot == s;
    if (reuse_src && m_.state_info(src->h).on_disk) {
      if (!cold_skipped)
        std::printf("serve: req %llu: unspill failed (store full), falling back to cold prefill\n",
                    (unsigned long long)h.req_id);
      reuse_src = false;
    }
    int p = reuse_src ? clamp_image_prefix(std::min(lcp(src->hist, prompt), n - 1), src->img_spans, f.rq.spans) : 0;
    const Plan pl = reuse_src ? choose(*src, src_live, p, n, /*allow_disk=*/false, resume) : Plan{};
    const int q = pl.q;
    int img_end = 0;
    for (const fe::ImageSpan& sp : f.rq.spans)
      if ((int)(sp.start + sp.rows) > q) img_end = std::max(img_end, (int)(sp.start + sp.rows));
    bool clear_imgs = (img_end > 0);
    const int lvl = reuse_exact();
    const int src_pf = reuse_src ? src->pf : 0;  // WARM: the source's prefill frontier (S may be src: read it now)
    bool all_pf = true;                    // every row of this run went through the prefill path
    NVTX_RANGE("req %llu new %d ctx %d %s", (unsigned long long)h.req_id, n - q, n, kHow[pl.how]);
    if (!resume) {
      f.q = q, f.pl = pl;
      // where the state came from, for the log (counts only), and why a start is cold: no base named
      // (the front-end found no session to continue), a session or base this engine does not hold (lost
      // at a restart, or evicted), or a common prefix short of every restart point of the one it holds.
      // A request's first run only: a resume continues from the session's own end.
      char from[192];
      if (!src) {
        if (h.base_session_id)
          std::snprintf(from, sizeof from, "a fork of %016llx, which this engine does not hold",
                        (unsigned long long)h.base_session_id);
        else
          std::snprintf(from, sizeof from, "no base named, and this engine does not hold the session");
      } else {
        const int k = S ? std::snprintf(from, sizeof from, "its own history: common prefix %d ids", p)
                        : std::snprintf(from, sizeof from, "a fork of %016llx: common prefix %d ids",
                                        (unsigned long long)h.base_session_id, p);
        if (pl.how == kCold && k > 0 && k < (int)sizeof from) {
          const int r = first_restart(*src);
          if (r < 0) std::snprintf(from + k, sizeof from - k, ", and it has no restart point");
          else if (p < r) std::snprintf(from + k, sizeof from - k, ", under its first restart point %d", r);
          else std::snprintf(from + k, sizeof from - k, ", and no restart point up to it is usable");
        }
      }
      std::printf("serve: req %llu restart: %s; reused %d (%s)\n", (unsigned long long)h.req_id, from, q, kHow[pl.how]);
    }
    if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);  // never mutate S or issue kStDrop/kCmdTokens for a cancelled request
    if (sparse_mask) {
      if (f.rq.span_present.size() != f.rq.spans.size()) die("serve: span_present size mismatch");
      for (size_t i = 0; i < f.rq.spans.size(); ++i) {
        const fe::ImageSpan& sp = f.rq.spans[i];
        if ((int)(sp.start + sp.rows) > q && !f.rq.span_present[i]) {
          if (resume) return ended(f, fe::kError);
          std::printf("serve: req %llu need-images (span %zu [%u..%u) > q=%d)\n", (unsigned long long)h.req_id, i,
                      sp.start, sp.start + sp.rows, q);
          return ended(f, fe::kNeedImages);
        }
      }
    }
    std::vector<StateOp> v;
    if (slot_[s] && slot_[s] != h.session_id) {  // the slot's session (a fork's base too) keeps its state in the store
      if (Session* y = find(slot_[s])) {
        persist_ops(*y, v);
        y->slot = -1;
      }
      slot_[s] = 0;
    }
    if (!S) {
      Session ns;
      ns.h = next_h_++;
      S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
    }
    if (reuse_src) {
      if (!src_live && q > 0) v.push_back({kStLoad, src->h, q, 0});
      if (pl.how == kSnap) v.push_back({kStRestore, src->h, pl.snap, 0});
      if (pl.how == kEnd) v.push_back({kStRestoreEnd, src->h, 0, 0});
      if (src != S && q > 0) v.push_back({kStCopySnaps, src->h, S->h, q});  // a fork: src's snapshots are S's too
      else if (src == S) v.push_back({kStDrop, S->h, q, 0});                // S forgets what follows q
    } else if (src == S) {
      v.push_back({kStDrop, S->h, 0, 0});  // mode changed on its own session: cold restart from 0
    }
    // the new live state's exact ranges: fold src's pre-fork high-water mark into lo/clo and reset w = q
    // so fresh writes over [q, n) establish valid carries without false ring_ok misses in run().
    if (pl.how == kCold) {
      S->lo = S->clo = S->w = 0;
    } else if (pl.how == kSnap) {
      S->lo = pl.snap - 128; S->clo = q; S->w = q;
    } else {
      const int old_lo  = pl.how == kEnd ? src->end_lo  : src->lo;
      const int old_clo = pl.how == kEnd ? src->end_clo : src->clo;
      const int old_w   = pl.how == kEnd ? src->end_w   : src->w;
      S->lo  = std::max(0, std::max(old_lo,  old_w - 256));
      S->clo = std::min(q, std::max(0, std::max(old_clo, old_w - 16)));
      S->w   = q;
    }
    slot_[s] = h.session_id;
    S->slot = s;
    S->mode_flags = h_mode;
    S->used = ++clock_;
    S->t_used = unix_now();
    S->hist.assign(prompt.begin(), prompt.begin() + q);
    S->img_spans = f.rq.spans;
    if (S->pe_snap > q) S->pe_snap = -1;  // dropped
    if (S->tail_snap > q) S->tail_snap = -1;
    // CED: S's encoder-only snapshots up to q (a fork's are src's), where its decoder rings are valid
    const bool enc_snap = reuse_src && pl.how == kSnap && src &&
                          std::find(src->enc_snaps.begin(), src->enc_snaps.end(), pl.snap) != src->enc_snaps.end();
    if (reuse_src && src != S) S->enc_snaps = src->enc_snaps;
    S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [q](int x) { return x > q; }),
                       S->enc_snaps.end());
    S->dec_lo = !reuse_src || pl.how == kCold ? 0
                : enc_snap                  ? kNever
                : pl.how == kSnap           ? std::max(0, q - 127)
                : pl.how == kEnd            ? src->end_dec_lo
                                            : src->dec_lo;
    const bool ced = o_.ced && n - q >= kReplay;  // else an exact continuation

    // ---- the prompt's tokens (Engram hashes 3 positions back), with the state operations, in the slot
    {
      Cmd c{};
      c.op = kCmdTokens;
      c.slot = s;
      // copy drafts (server/copy.h): every rank's matcher reads the whole prompt, so it goes from position 0
      static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
      c.pos0 = copy_on ? 0 : std::max(0, q - 3);
      // copy drafts (DSGB10_COPY_DELTA): every rank's history of the slot is this rank's (the same commands and steps); what
      // it holds of the prompt already is not sent again: from the first token that differs, at most q - 3 (the start
      // without copy drafts). A slot that held another sequence gets the whole prompt.
      static const bool delta_on = copy_on && CopyKnobs::get().delta;
      if (delta_on) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        if (f.rq.spans.empty()) {
          while (L < lim && hh[L] == prompt[L]) ++L;
        } else {  // vision: the history holds -1 at image positions
          std::vector<int32_t> w(prompt.begin(), prompt.begin() + lim);
          for (const fe::ImageSpan& sp : f.rq.spans)
            for (int k = sp.start; k < (int)(sp.start + sp.rows) && k < lim; ++k) w[k] = -1;
          while (L < lim && hh[L] == w[L]) ++L;
        }
        c.pos0 = L;
        c.delta = 1;
        c.hist_hash = copy_hist_hash(hh.data(), L);
      }
      c.n = n - c.pos0;
      c.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations for one command", v.size());
      c.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), c.ops);
      tu = Turn{};
      if (!resume && o_.profile_from_req && h.req_id == o_.profile_from_req && !g_prof) {
        c.flags |= model::kFlagProfile;  // the other ranks open it too (cmd.cpp follow)
        CUDA_CHECK(cudaProfilerStart());
        g_prof = true;
      }
      m_.mark(0);
      issue(c);
      m_.mark(1);
      if (f.rq.spans.empty()) {
        // Zero-copy text path (avoids up to 4 MiB prompt vector copy on 1M-token prompts).
        bcast_payload_send(ring_, prompt.data() + c.pos0, (size_t)c.n * 4);
        m_.set_tokens(c.pos0, c.n, prompt.data() + c.pos0);
        if (c.n > 0) m_.engram_prefetch_tokens(s, c.pos0, prompt.data() + c.pos0, std::min(c.n, 2048));
      } else {
        std::vector<int32_t> t(prompt.begin() + c.pos0, prompt.end());
        for (const fe::ImageSpan& sp : f.rq.spans)  // vision: image positions are dead to Engram (-1)
          for (int k = std::max<int>(sp.start, c.pos0); k < (int)(sp.start + sp.rows); ++k) t[k - c.pos0] = -1;
        bcast_payload_send(ring_, t.data(), t.size() * 4);
        m_.set_tokens(c.pos0, c.n, t.data());
        if (c.n > 0) m_.engram_prefetch_tokens(s, c.pos0, t.data(), std::min(c.n, 2048));
      }
      if (copy_on) {  // the request's prediction, to every rank (none: the slot's earlier one is dropped)
        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), c.n_pred);
      }
      if (clear_imgs) images(f.rq, q);
      tu.ops_ms = 1e3 * (now_s() - (resume ? t0 : f.t_start));
    }
    // ---- prefill [q, n): chunks of prefill_rows; a short remainder as one step
    int pos = q;
    model::SampleOut first{};
    int first_row = 0;
    bool cancelled = false;
    bool ops_gpu_captured = false;
    // Wave 4D: For a CED prefill whose latest snap_every multiple is >256 tokens behind n, schedule one
    // encoder-only tail snapshot near (n - 192) & ~1 on whichever chunk contains it. Slashes shared-system-prompt
    // agentic re-prefill (e.g. 753 -> 185 tokens) and recovers prefix reuse on repeated even-length prompts,
    // while staying above snap_test's d >= 300 forks and obeying Bug #14C's enc_snaps invariant.
    int want_tail_snap = -1;
    if (!resume && ced && n >= 256) {
      const int last_reg = ((n - kReplay) / o_.snap_every) * o_.snap_every;
      if (n - last_reg > 256) {
        const int sn_tail = std::max(128, (n - 192) & ~1);
        if (sn_tail > q && sn_tail < n && (n - sn_tail) >= kReplay &&
            (sn_tail % o_.snap_every) != 0 && sn_tail != S->pe_snap)
          want_tail_snap = sn_tail;
      }
    }
    int taken_tail_snap = -1;
    bool first_chunk = true;
    int pf_yield_chunk = 0, pf_yield_steps = 1, pf_admit_max_tok = 0;
    while (pos < n) {
      if (Io::cancelled(f.rq)) {
        cancelled = true;
        break;
      }
      read_live_pd_yield(pf_yield_chunk, pf_yield_steps, pf_admit_max_tok);
      const bool yield_cfg = allow_yield && !resume && !clear_imgs;
      const bool want_yield = yield_cfg && (pf_yield_chunk > 0 && !rot_.empty());
      const bool want_admit_cfg = yield_cfg && pf_admit_max_tok > 0;
      const int eff_chunk = (want_yield || want_admit_cfg) && pf_yield_chunk > 0 ? pf_yield_chunk : o_.prefill_rows;
      const int chunk_cap = std::min(o_.prefill_rows, std::max(std::max(256, o_.small_rows + 1), eff_chunk));
      if (first_chunk && ced) S->dec_lo = kNever;  // until the replay has run
      first_chunk = false;
      const int R = std::min(chunk_cap, n - pos);
      const bool last = pos + R == n;
      Cmd c{};
      c.slot = s;
      c.pos0 = pos;
      c.rows = R;
      c.sp = f.sp;
      c.handle = S->h;
      for (int sn = (pos / o_.snap_every + 1) * o_.snap_every; sn <= pos + R; sn += o_.snap_every)
        if (sn >= 128 && c.n_snaps < kMaxSnaps && (!o_.snap_thin || keep_snap(sn, n, o_.snap_every)))
          c.snaps[c.n_snaps++] = sn;  // none that the prompt's end would thin at once
      if (want_tail_snap > pos && want_tail_snap <= pos + R && c.n_snaps < kMaxSnaps &&
          std::find(c.snaps, c.snaps + c.n_snaps, want_tail_snap) == c.snaps + c.n_snaps) {
        c.snaps[c.n_snaps++] = want_tail_snap;
        std::sort(c.snaps, c.snaps + c.n_snaps);
        taken_tail_snap = want_tail_snap;
      }
      wd_.arm("prefill", R, pos, &m_);
      bool img = false;  // vision: rows of an image span take the chunk path (the step path has no injection)
      for (const fe::ImageSpan& sp : f.rq.spans) img = img || (int)(sp.start + sp.rows) > pos;
      // WARM: a prompt's remainder keeps the prefill path. INTEG: except a prompt of at most --small-rows positions, which a
      // cold run computes as one decode step (so with the level on, a cold short prompt still gives today's reply)
      const bool step_ok = resume || lvl < 1 || n <= o_.small_rows;
      if (R <= o_.small_rows && !ced && !img && step_ok) {
        all_pf = false;
        c.op = kCmdRows;
        if (h.flags & fe::kFlagLoop) c.flags |= kCmdLoop;
        if (h.flags & fe::kFlagGlp) c.flags |= kCmdGlp;
        std::copy(prompt.begin() + pos, prompt.begin() + pos + R, c.tokens);
        issue(c);
        const uint64_t k = run_rows(m_, c);
        first = m_.wait(k);
        tu.rows_ms += m_.last_gpu_ms();
        first_row = R - 1;
        S->w = std::max(S->w, pos + R + (m_.spec() ? std::max(dspark::draft_rows(), dspark::draft_rows_batch()) : 0));  // its draft's block keys
      } else {
        c.op = kCmdPrefill;
        c.flags = (last ? kPfSample : 0) | (ced ? kPfCed : 0) | ((h.flags & fe::kFlagLoop) ? kCmdLoop : 0) |
                  ((h.flags & fe::kFlagGlp) ? kCmdGlp : 0);
        const int rest = n - pos - R;
        const bool can_yield_after = allow_yield && !resume && (!clear_imgs || pos + R >= img_end);
        c.next = (!last && can_yield_after && pf_yield_chunk > 0 && (!rot_.empty() || pf_admit_max_tok > 0))
                     ? 0
                     : (rest > o_.small_rows || ((ced || !step_ok) && rest > 0) ? std::min(chunk_cap, rest) : 0);
        for (int i = 0; i < c.n_snaps; ++i)
          if (ced && c.snaps[i] < n) S->enc_snaps.push_back(c.snaps[i]);  // the replay covers only one at n
        issue(c);
        const uint64_t k = run_prefill(m_, c);
        if (k != ~0ull) first = m_.wait(k), first_row = 0;
        if (!last) m_.drain();  // the last chunk's tail (the draft windows' seeding) drains after tok0 is out
        if (!last) tu.add_split(m_);
        else tu.pending = true;
        ++tu.chunks;
        S->w = std::max(S->w, pos + R);
      }
      wd_.started = 0;
      if (!last && !ops_gpu_captured) {  // !last already drained; capture before mid-prefill admit/yield can overwrite marks
        tu.ops_gpu_ms = m_.mark_ms(0, 1);
        ops_gpu_captured = true;
      }
      S->hist.insert(S->hist.end(), prompt.begin() + pos, prompt.begin() + pos + R);
      pos += R;
      if (clear_imgs && pos >= img_end) {
        Cmd ic{};
        ic.op = kCmdImages;
        ic.n = 0;
        issue(ic);
        m_.set_images(0, nullptr, nullptr, nullptr);
        clear_imgs = false;
      }
      if (!last && allow_yield && !resume && !clear_imgs && !cancelled) {
        if (Io::cancelled(f.rq)) {
          cancelled = true;
          break;
        }
        // Tier 2B: admit newly arrived short requests (CED requires next chunk >= kReplay so prefill_batch resetting ced_end=-1 is safe)
        if (pf_yield_chunk > 0 && pf_admit_max_tok > 0 && (!ced || n - pos >= kReplay)) {
          drain_io();
          sweep();
          if (Io::cancelled(f.rq)) {
            cancelled = true;
            break;
          }
          drain_admissible_wait(std::min<int>((int)slot_.size(), model::ops::kMaxSess));
          const int eff_admit = std::min(pf_admit_max_tok, std::min(batch_prefill_opts().max_len, m_.prefill_cap()));
          bool admitted = false;
          if (eff_admit > 0 && !ready_.empty()) {
            if (try_batch_start(eff_admit, /*min_n=*/1, /*pin_sid=*/h.session_id, /*max_total_tok=*/eff_admit))
              admitted = true;
            else if (try_admit_short_warm(eff_admit, /*pin_sid=*/h.session_id))
              admitted = true;
          }
          if (admitted) {
            S = find(h.session_id);
            if (!S || S->slot != s) die("serve: pinned prefill session lost after mid-prefill admit");
          }
        }
        // Tier 2A: deterministic speculative decode burst (full DSpark/CopySam drafting, c.ahead=1)
        if (pf_yield_chunk > 0 && pf_yield_steps > 0 && !rot_.empty()) {
          if (Io::cancelled(f.rq)) {
            cancelled = true;
            break;
          }
          run(pf_yield_steps, h.session_id);
        }
      }
    }
    S = find(h.session_id);
    if (!S) die("serve: in-flight session lost during prefill");
    if (clear_imgs) {  // vision: the spans are for this prompt's chunks only
      Cmd c{};
      c.op = kCmdImages;
      c.n = 0;
      issue(c);
      m_.set_images(0, nullptr, nullptr, nullptr);
    }
    // WARM: [0, pos) is the prefill path's when this run was, from a restart at or below the source's frontier
    S->pf = all_pf && q <= src_pf ? pos : std::min(src_pf, q);
    const double t_first = now_s();
    if (resume) f.resume_s += t_first - t0;
    else f.t_first = t_first;
    if (ced && !cancelled) S->dec_lo = n - kReplay;
    auto drain = [&] {
      wd_.arm("prefill_tail", pos, n, &m_);
      m_.drain();
      wd_.started = 0;
    };
    const int drop_old_tail =
        (taken_tail_snap >= 0 && S->tail_snap >= 0 && S->tail_snap != taken_tail_snap &&
         S->tail_snap != S->pe_snap && S->tail_snap % o_.snap_every != 0)
            ? S->tail_snap
            : -1;
    if (cancelled || Io::cancelled(f.rq)) {
      if (cancelled) {  // keep only the image spans whose rows the completed chunks consumed
        const int old_pos = pos;
        int cut = pos;
        for (const fe::ImageSpan& sp : S->img_spans)
          if ((int)sp.start < pos && pos < (int)(sp.start + sp.rows)) cut = std::min(cut, (int)sp.start);
        if (cut < old_pos) {
          pos = cut;
          if ((int)S->hist.size() > pos) S->hist.resize(pos);  // never reuse a split image's KV as text
          // state_drop(h, from) forgets snapshots strictly past `from`, an end snapshot past it and saved
          // positions from it on (the snapshot at `from` itself stays): [0, pos) is all the session holds.
          Cmd dc{};
          dc.op = kCmdState;
          dc.slot = s;
          dc.ops[dc.n_ops++] = {kStDrop, S->h, pos, 0};
          issue(dc);
          S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(),
                                            [pos](int x) { return x > pos; }),
                             S->enc_snaps.end());
          if (S->pe_snap > pos) S->pe_snap = -1;
          if (S->tail_snap > pos) S->tail_snap = -1;
          if (S->pf > pos) S->pf = pos;
        }
        S->img_spans.erase(std::remove_if(S->img_spans.begin(), S->img_spans.end(),
                                          [pos](const fe::ImageSpan& sp) { return (int)(sp.start + sp.rows) > pos; }),
                           S->img_spans.end());
      }
      if (taken_tail_snap >= 0) {  // the tail snapshot exists: track it and drop the orphaned old one
        if (drop_old_tail >= 0) {
          Cmd sc{};
          sc.op = kCmdState;
          sc.slot = s;
          sc.ops[sc.n_ops++] = {kStDropSnap, S->h, drop_old_tail, 0};
          S->enc_snaps.erase(std::remove(S->enc_snaps.begin(), S->enc_snaps.end(), drop_old_tail),
                             S->enc_snaps.end());
          issue(sc);
        }
        if (taken_tail_snap > pos) {  // lies past the kept prefix: drop it rather than record it
          Cmd sc{};
          sc.op = kCmdState;
          sc.slot = s;
          sc.ops[sc.n_ops++] = {kStDropSnap, S->h, taken_tail_snap, 0};
          S->enc_snaps.erase(std::remove(S->enc_snaps.begin(), S->enc_snaps.end(), taken_tail_snap),
                             S->enc_snaps.end());
          issue(sc);
        } else {
          S->tail_snap = taken_tail_snap;
        }
      }
      if (!resume) f.prefilled = pos;
      drain();
      return ended(f, fe::kCancelled);
    }
    if (!resume) f.prefilled = pos;

    // ---- the token, the next to feed; then the last chunk's tail drains
    const int32_t tok0 = first.row[first_row].token;
    tokens(f.rq, first, first_row);
    f.out.push_back(tok0);
    drain();
    if (!ops_gpu_captured) tu.ops_gpu_ms = m_.mark_ms(0, 1);
    if (tu.pending) tu.add_split(m_);  // the last chunk's
    tu.tail_ms = 1e3 * (now_s() - t_first);
    // the window snapshot at the prompt's end (a first run's): a later request that keeps the prompt but
    // not what was generated after it (an agent dropping the reasoning, say) restarts there
    const bool want_pe = !resume && n >= 128 && n % o_.snap_every != 0 && n != S->pe_snap;
    if (want_pe || drop_old_tail >= 0) {
      Cmd c{};
      c.op = kCmdState;
      c.slot = s;
      if (drop_old_tail >= 0) {
        c.ops[c.n_ops++] = {kStDropSnap, S->h, drop_old_tail, 0};
        S->enc_snaps.erase(std::remove(S->enc_snaps.begin(), S->enc_snaps.end(), drop_old_tail), S->enc_snaps.end());
      }
      if (want_pe) {
        if (S->pe_snap >= 0) c.ops[c.n_ops++] = {kStDropSnap, S->h, S->pe_snap, 0};
        c.ops[c.n_ops++] = {kStSnap, S->h, n, 0};
        S->pe_snap = n;
      }
      issue(c);
    }
    if (taken_tail_snap >= 0) S->tail_snap = taken_tail_snap;
    if (stop_id(f, tok0)) return ended(f, fe::kStop);
    if ((int)f.out.size() >= (int)h.max_new_tokens) return ended(f, fe::kLength);
    return true;
  }

  // Vision: rq's spans and rows to every rank (kCmdImages), for the prefill chunks that follow. Only spans
  // whose rows extend past restart point q are sent (sparse submits may omit rows at/before q).
  void images(const Request& rq, int q) {
    const double t0 = now_s();
    std::vector<fe::ImageSpan> need_spans;
    std::vector<std::pair<size_t, size_t>> slices;  // (row offset in rq.img, rows)
    size_t row_off = 0, total_need_rows = 0;
    for (size_t i = 0; i < rq.spans.size(); ++i) {
      const bool present = rq.span_present.empty() || rq.span_present[i] != 0;
      const bool needed = (int)(rq.spans[i].start + rq.spans[i].rows) > q;
      if (needed) {
        if (!present) die("serve: missing image rows past q");
        need_spans.push_back(rq.spans[i]);
        slices.emplace_back(row_off, (size_t)rq.spans[i].rows);
        total_need_rows += rq.spans[i].rows;
      }
      if (present) row_off += rq.spans[i].rows;
    }
    if (need_spans.empty()) {
      Cmd c{};
      c.op = kCmdImages;
      c.n = 0;
      issue(c);
      m_.set_images(0, nullptr, nullptr, nullptr);
      return;
    }
    bool contiguous = true;
    for (size_t k = 1; k < slices.size(); ++k)
      if (slices[k].first != slices[k - 1].first + slices[k - 1].second) {
        contiguous = false;
        break;
      }
    std::vector<uint16_t> sub_img;
    const uint16_t* data = nullptr;
    if (contiguous) {
      data = rq.img.data() + slices[0].first * fe::kImageDim;
    } else {
      sub_img.resize(total_need_rows * fe::kImageDim);
      size_t dst = 0;
      for (const auto& sl : slices) {
        const size_t elems = sl.second * fe::kImageDim;
        std::memcpy(sub_img.data() + dst, rq.img.data() + sl.first * fe::kImageDim, elems * 2);
        dst += elems;
      }
      data = sub_img.data();
    }
    Cmd c{};
    c.op = kCmdImages;
    c.n = (int)need_spans.size();
    issue(c);
    std::vector<int32_t> lh(2 * need_spans.size());
    for (size_t i = 0; i < need_spans.size(); ++i)
      lh[i] = (int32_t)need_spans[i].start, lh[need_spans.size() + i] = (int32_t)(need_spans[i].start + need_spans[i].rows);
    bcast_payload(ring_, lh.data(), lh.size() * 4, 0);
    // Zero-copy image broadcast when the selected slices are contiguous.
    bcast_payload_send(ring_, data, total_need_rows * fe::kImageDim * 2);
    m_.set_images(c.n, lh.data(), lh.data() + c.n, data);
    std::printf("serve: req %llu images: %d/%zu spans, %zu rows, sent to every rank in %.1f ms\n",
                (unsigned long long)rq.h.req_id, c.n, rq.spans.size(), total_need_rows, 1e3 * (now_s() - t0));
  }

  bool ended(Flight& f, uint32_t why) {
    finish(f, why);
    return false;
  }
  static bool stop_id(const Flight& f, int32_t t) { return std::count(f.rq.stop.begin(), f.rq.stop.end(), t) > 0; }

  // Positions a request may reach: its prompt and every token it may generate (the slot must hold them).
  static int need_of(const Request& rq) {
    return (int)std::min<int64_t>((int64_t)rq.prompt.size() + rq.h.max_new_tokens, INT32_MAX / 2);
  }
  int need_clamped(const Request& rq) const { return std::min(need_of(rq), o_.max_ctx);
  }
  bool fits(int s, int need) const { return need <= m_.slot_ctx(s); }
  int small_slot_ctx() const {
    int sc = m_.slot_ctx(0);
    for (size_t s = 1; s < slot_.size(); ++s) sc = std::min(sc, m_.slot_ctx((int)s));
    return sc;
  }
  bool is_big_slot(int s) const { return m_.slot_ctx(s) > small_slot_ctx(); }
  bool needs_big_slot(int need) const { return need > small_slot_ctx(); }
  bool has_big_slots() const { return small_slot_ctx() < o_.max_ctx; }
  int admit_need(const Request& rq) const {
    if (small_slot_headroom() <= 0 || !has_big_slots() || (rq.h.flags & fe::kFlagLoop)) return need_clamped(rq);
    const int64_t lazy = (int64_t)rq.prompt.size() + std::min<int64_t>(rq.h.max_new_tokens, small_slot_headroom());
    return (int)std::min<int64_t>(lazy, o_.max_ctx);
  }
  int flight_need(const Flight& f) const {
    if (f.need_big) return o_.max_ctx;
    const int cur = (int)std::min<int64_t>((int64_t)f.rq.prompt.size() + (int64_t)f.out.size(), o_.max_ctx);
    return std::max(admit_need(f.rq), cur);
  }
  int promoted_waiting_count() const {
    if (!has_big_slots()) return 0;
    const int sc = small_slot_ctx();
    int n = 0;
    for (const Flight& f : rot_) {
      const int need = flight_need(f);
      if (need <= sc) continue;
      const auto x = sess_.find(f.rq.h.session_id);
      if (x == sess_.end() || x->second.slot < 0 || !fits(x->second.slot, need)) ++n;
    }
    return n;
  }
  int avail_big_for_new() const {
    int avail = 0;
    for (int s = 0; s < (int)slot_.size(); ++s)
      if (is_big_slot(s) && (!slot_[s] || !flying_.count(slot_[s]))) ++avail;
    if (o_.slice > 0) {
      for (const Flight& f : rot_) {
        const auto x = sess_.find(f.rq.h.session_id);
        if (x != sess_.end() && x->second.slot >= 0 && is_big_slot(x->second.slot) &&
            !needs_big_slot(flight_need(f)))
          ++avail;
      }
    }
    return std::max(0, avail - promoted_waiting_count());
  }
  bool big_waiting() const {
    if (promoted_waiting_count() > 0) return true;
    const int sc = small_slot_ctx();
    for (const Request& rq : wait_)
      if (!flying_.count(rq.h.session_id) && admit_need(rq) > sc) return true;
    for (const Request& rq : ready_)
      if (!flying_.count(rq.h.session_id) && admit_need(rq) > sc) return true;
    return false;
  }
  // A slot for a session that holds none, among those that hold `need` positions (with big slots, the small
  // ones first): a free one; else the least recently used one whose session no request uses (small slots
  // first, its state goes to the store); else, with time-slicing and allow_evict_rot, the slot of the paused
  // request whose turn comes last (small slots first, and never evicting an in-flight scarce big session to
  // NVMe). Never the slot of a session in `keep`. -1: none.
  int pick_slot(const std::set<uint64_t>& keep, int need = 0, bool extra_bw = false,
                bool allow_evict_rot = true) const {
    const int ns = (int)slot_.size();
    const bool protect_big = !needs_big_slot(need) && (extra_bw || big_waiting());
    for (int sz = 0; sz < 2; ++sz) {
      if (sz == 1 && protect_big) break;
      for (int s = 0; s < ns; ++s)
        if (!slot_[s] && fits(s, need) && (sz == 1 || !is_big_slot(s))) return s;
    }
    for (int sz = 0; sz < 2; ++sz) {
      if (sz == 1 && protect_big) break;
      int best = -1;
      uint64_t used = UINT64_MAX;
      for (int s = 0; s < ns; ++s) {
        if (!fits(s, need) || flying_.count(slot_[s]) || keep.count(slot_[s])) continue;
        if (sz == 0 && is_big_slot(s)) continue;
        const auto it = sess_.find(slot_[s]);
        const uint64_t u = it == sess_.end() ? 0 : it->second.used;
        if (u < used) best = s, used = u;
      }
      if (best >= 0) return best;
    }
    if (o_.slice <= 0 || !allow_evict_rot) return -1;
    for (int sz = 0; sz < 2; ++sz) {
      if (sz == 1 && protect_big) break;
      for (auto it = rot_.rbegin(); it != rot_.rend(); ++it) {
        const auto x = sess_.find(it->rq.h.session_id);
        if (x == sess_.end() || x->second.slot < 0 || keep.count(x->first) || !fits(x->second.slot, need)) continue;
        const int s = x->second.slot;
        if (sz == 0 && is_big_slot(s)) continue;
        // Bug #13: never time-slice-evict an in-flight scarce big session to NVMe
        if (is_big_slot(s) && needs_big_slot(flight_need(*it))) continue;
        return s;
      }
    }
    return -1;
  }
  bool can_admit_request(const Request& rq) const {
    if (flying_.count(rq.h.session_id)) return false;
    const auto it = sess_.find(rq.h.session_id);
    const int need = admit_need(rq);
    if (needs_big_slot(need) && avail_big_for_new() <= 0) return false;
    if (it != sess_.end() && it->second.slot >= 0 && fits(it->second.slot, need)) return true;
    return pick_slot({}, need) >= 0;
  }
  std::deque<Request>::iterator find_admissible_wait() {
    for (auto it = wait_.begin(); it != wait_.end(); ++it)
      if (can_admit_request(*it)) return it;
    return wait_.end();
  }
  bool has_admissible_wait() const {
    for (const Request& rq : wait_)
      if (can_admit_request(rq)) return true;
    return false;
  }
  // Zero-HoL drain of admissible requests from wait_ into ready_, bounded by available big/small capacity so
  // excess big requests stay in strict FIFO order in wait_ while small requests bypass waiting big requests.
  void drain_admissible_wait(int cap_n) {
    if (wait_.empty()) return;
    int avail_big = 0, avail_small = 0;
    const int ns = (int)slot_.size();
    for (int s = 0; s < ns; ++s) {
      const bool free_or_idle = !slot_[s] || !flying_.count(slot_[s]);
      if (is_big_slot(s)) {
        if (free_or_idle) ++avail_big;
      } else {
        if (free_or_idle) ++avail_small;
      }
    }
    if (o_.slice > 0) {
      for (const Flight& f : rot_) {
        const auto x = sess_.find(f.rq.h.session_id);
        if (x == sess_.end() || x->second.slot < 0) continue;
        if (is_big_slot(x->second.slot) && !needs_big_slot(flight_need(f))) ++avail_big;
      }
      avail_small = cap_n;
    }
    const int promo_big = promoted_waiting_count();
    avail_big = std::max(0, avail_big - promo_big);
    int pulled_big = 0, pulled_small = 0;
    for (auto it = wait_.begin(); it != wait_.end() && (int)ready_.size() < cap_n;) {
      if (!can_admit_request(*it)) {
        ++it;
        continue;
      }
      const int need = admit_need(*it);
      const auto sx = sess_.find(it->h.session_id);
      const bool own_live = sx != sess_.end() && sx->second.slot >= 0 && fits(sx->second.slot, need);
      if (needs_big_slot(need)) {
        if ((!own_live || promo_big > 0) && pulled_big >= avail_big) {
          ++it;
          continue;
        }
        if (!own_live || promo_big > 0) ++pulled_big;
      } else {
        if (!own_live && pulled_small >= avail_small) {
          ++it;
          continue;
        }
        if (!own_live) ++pulled_small;
      }
      ready_.push_back(std::move(*it));
      it = wait_.erase(it);
    }
  }
  // whether a submit that waits may pause the requests decoding: there is runnable queued work (not only
  // requests held for a session in flight) and it can have a slot
  bool has_runnable_ready() const {
    for (const Request& rq : ready_)
      if (!flying_.count(rq.h.session_id)) return true;
    return false;
  }
  bool has_admissible_submit() const { return io_.submit_waiting_runnable(flying_); }
  bool admissible() const {
    if (!has_runnable_ready() && !has_admissible_submit()) return false;
    return o_.slice > 0 || pick_slot({}) >= 0;
  }

  static constexpr uint32_t kPaused = ~0u, kTurn = ~0u - 1;  // a run's ends that are not the request's

  // A run: the requests at the front of the turns, as many as there are slots, each with its session live
  // in its slot (one that lost its slot resumes first, in a slot taken from a request further back), decode
  // together (batch_loop, a row of each per step) or one alone (the speculative loop, with drafts). Each runs
  // to its end, or until a new request that can have a slot pauses them all (prefill first), or, while
  // requests wait for a slot, for a turn of o_.slice tokens. Then they wait again: the paused ones first, in
  // their order, those whose turn is over last.
  void run(int yield_steps = 0, uint64_t pin_sid = 0) {
    std::vector<Flight> fl;
    std::set<uint64_t> keep;
    if (pin_sid != 0) keep.insert(pin_sid);
    std::deque<Flight> later;  // big_slots / loop isolation
    if (yield_steps == 0 && has_big_slots()) {
      const int sc = small_slot_ctx();
      std::deque<Flight> prio, rest;
      for (Flight& f : rot_) {
        const int need = flight_need(f);
        const auto x = sess_.find(f.rq.h.session_id);
        const bool big_wait = need > sc && (x == sess_.end() || x->second.slot < 0 || !fits(x->second.slot, need));
        (big_wait ? prio : rest).push_back(std::move(f));
      }
      rot_.clear();
      for (Flight& f : prio) rot_.push_back(std::move(f));
      for (Flight& f : rest) rot_.push_back(std::move(f));
    }
    bool have_loop_mode = false, want_loop = false;
    while (fl.size() < slot_.size() && !rot_.empty()) {
      Flight f = std::move(rot_.front());
      rot_.pop_front();
      const bool f_loop = (f.rq.h.flags & fe::kFlagLoop) != 0;
      if (have_loop_mode && f_loop != want_loop) {
        later.push_back(std::move(f));
        continue;
      }
      const auto it = sess_.find(f.rq.h.session_id);
      const int need = flight_need(f);
      Session* S = it != sess_.end() ? &it->second : nullptr;
      const bool have_slot = S && S->slot >= 0 && fits(S->slot, need);
      bool live = have_slot;
      if (live) {  // DSGB10_COPY: the live ring / carry must still cover the next token's position
        const int pos = (int)f.rq.prompt.size() + (int)f.out.size() - 1;
        const bool ring_ok = S && !((pos & 1) && pos - 1 < std::max(S->clo, S->w - 16)) &&
                             std::max(0, pos - 128) >= std::max(S->lo, S->w - 256);
        if (!ring_ok) live = false;
      }
      if (yield_steps > 0 && !live) {
        later.push_back(std::move(f));
        continue;
      }
      if (!have_slot && pick_slot(keep, need) < 0) {
        later.push_back(std::move(f));
        continue;
      }
      f.paused_s += now_s() - f.t_paused;
      if (!live && !go(f, true, keep)) continue;
      if (!have_loop_mode) { have_loop_mode = true; want_loop = f_loop; }
      keep.insert(f.rq.h.session_id);
      fl.push_back(std::move(f));
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) rot_.push_front(std::move(*it));
    if (fl.empty()) return;
    const bool turns = o_.slice > 0 && !rot_.empty();  // requests wait for a slot: a turn each
    std::vector<uint32_t> why(fl.size());
    if (fl.size() == 1) why[0] = decode_one(fl[0], turns, yield_steps);
    else decode_batch(fl, turns, why, yield_steps);
    std::vector<Flight> paused;
    std::vector<Flight> promoted;
    for (size_t k = 0; k < fl.size(); ++k) {
      fl[k].t_paused = now_s();
      Session* S = find(fl[k].rq.h.session_id);
      const bool in_small = S && S->slot >= 0 && m_.slot_ctx(S->slot) < o_.max_ctx;
      const int cur_len = (int)(fl[k].rq.prompt.size() + fl[k].out.size());
      const bool hit_small_limit =
          why[k] == fe::kContext || ((why[k] == kPaused || why[k] == kTurn) && in_small && cur_len > m_.slot_ctx(S->slot));
      const bool promote = hit_small_limit && !fl[k].need_big && fl[k].t_done <= 0 &&
                           in_small && has_big_slots() &&
                           (int)fl[k].out.size() < (int)fl[k].rq.h.max_new_tokens &&
                           cur_len < o_.max_ctx;
      if (promote) {
        fl[k].need_big = true;
        const int old_ctx = m_.slot_ctx(S->slot);
        persist_slot(S->slot, true);
        forget_evicted();
        std::printf("serve: req %llu promoting from small slot (%d) to big slot (%d) at pos %d\n",
                    (unsigned long long)fl[k].rq.h.req_id, old_ctx, o_.max_ctx, cur_len);
        promoted.push_back(std::move(fl[k]));
      } else if (why[k] == kPaused) {
        paused.push_back(std::move(fl[k]));
      } else if (why[k] == kTurn) {
        rot_.push_back(std::move(fl[k]));
      } else {
        finish(fl[k], why[k]);
      }
    }
    for (auto it = paused.rbegin(); it != paused.rend(); ++it) rot_.push_front(std::move(*it));
    for (auto it = promoted.rbegin(); it != promoted.rend(); ++it) rot_.push_front(std::move(*it));
  }

  // Session S's history for a run that feeds the flight's next token at pos: the positions before it (one
  // more, the token's own, when a run before fed it: it goes in again, with the same KV).
  void rejoin(Session& S, int pos, uint64_t req) {
    if ((int)S.hist.size() < pos)
      die("serve: req %llu: its session holds %zu positions, its next token goes at %d", (unsigned long long)req,
          S.hist.size(), pos);
    S.hist.resize(pos);
  }

  // Flight f's run alone, in its slot: the decode loop (speculative with drafts, unless --no-spec) from its
  // next token on. Its end (fe::k*), or kPaused / kTurn.
  uint32_t decode_one(Flight& f, bool turns, int yield_steps = 0) {
    const fe::SubmitHeader& h = f.rq.h;
    Session* S = find(h.session_id);
    if (!S) return ended(f, fe::kCancelled);  // defensive: session lost while in flight
    const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1, max_new = (int)h.max_new_tokens;
    const int left = max_new - (int)f.out.size();
    rejoin(*S, pos, h.req_id);
    Cmd c{};
    c.op = kCmdDecode;
    c.slot = S->slot;
    c.pos0 = pos;
    c.tokens[0] = f.out.back();
    c.sp = f.sp;
    c.max_new = turns ? std::min(left, o_.slice) : left;  // a turn while others wait for a slot
    c.limit = m_.slot_ctx(S->slot);
    c.n_stop = (int)f.rq.stop.size();
    std::copy(f.rq.stop.begin(), f.rq.stop.end(), c.stop);
    c.ahead = 1;
    c.max_steps = yield_steps;
    c.handle = S->h;
    c.snap_every = o_.snap_every;
    const bool is_loop = (h.flags & fe::kFlagLoop) != 0;
    if (is_loop) { c.flags |= kCmdLoop; c.ahead = 0; }
    if (h.flags & fe::kFlagGlp) c.flags |= kCmdGlp;
    c.spec = is_loop ? 0 : o_.spec;
    c.spec_drafts = o_.spec_drafts;
    c.spec_thresh = o_.spec_thresh;
    std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
    c.spec_gate = o_.spec_gate;
    std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    const double t_dec = now_s();
    issue(c);
    std::vector<int32_t> samples;
    bool ctl = false, cancel = false, pause = false;
    const DecodeEnd e = decode_loop(m_, c, wd_, [&](int, const model::SampleOut& o, int row) {
      samples.push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel) return;
      if (Io::cancelled(f.rq)) {
        if (!cancel) {  // every rank stops after the step that reads it
          m_.set_ctl(1, 0, 0, 0);
          ctl = cancel = true;
        }
        return;
      }
      tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
      f.out.push_back(o.row[row].token);
      if (!ctl && yield_steps == 0 && (((io_.submit_waiting() || !ready_.empty()) && admissible()) || has_admissible_wait())) {  // a new or admissible waiting request: pause for its prefill
        m_.set_ctl(1);
        ctl = pause = true;
      }
    });
    if (ctl) m_.set_ctl(0, 0, 0, 0);
    f.dec_s += now_s() - t_dec;
    f.decoded += e.sampled;
    f.spec_tok = e.spec_tok, f.spec_ms = e.spec_ms;
    add(f.de, e);
    ++f.slices;
    S->w = std::max(S->w, e.written);
    if (e.fed > 0) {  // the history: the token it started from, and the samples fed after it
      S->hist.push_back(c.tokens[0]);
      S->hist.insert(S->hist.end(), samples.begin(), samples.begin() + std::max(0, e.fed - 1));
    }
    // a pause's last token may be a stop id (the control word ends the loop before it checks them)
    return cancel || (e.why == kEndCancel && !pause) ? fe::kCancelled
           : e.why == kEndStop || stop_id(f, f.out.back()) ? fe::kStop
           : e.why == kEndContext                          ? fe::kContext
           : (int)f.out.size() >= max_new                  ? fe::kLength
           : (pause || e.why == kEndPause)                 ? kPaused
                                                           : kTurn;
  }

  // The flights' run together, each in its own slot: a row of each per step (batch_loop), or with drafts
  // (spec_batch_loop, B3) when the server has them and the batch is small enough for a draft each; with
  // drafts the last one left pauses, to go on alone. Each one's end (fe::k*), or kPaused / kTurn, in why.
  void decode_batch(std::vector<Flight>& fl, bool turns, std::vector<uint32_t>& why, int yield_steps = 0) {
    const int n = (int)fl.size();
    const bool want_loop = (fl[0].rq.h.flags & fe::kFlagLoop) != 0;
    const bool drafts = !want_loop && o_.spec && m_.spec() && n <= m_.spec_batch_rows() / 2 && n <= m_.spec_batch_entries();
    std::vector<BatchEntry> e(n);
    std::vector<Session*> S(n);
    for (int k = 0; k < n; ++k) S[k] = find(fl[k].rq.h.session_id);
    for (int k = 0; k < n; ++k) {
      if (S[k]) continue;
      for (int j = 0; j < n; ++j) why[j] = S[j] ? kPaused : fe::kCancelled;  // defensive: fail cleanly, never deref null
      return;
    }
    for (int k = 0; k < n; ++k) {
      const Flight& f = fl[k];
      const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
      rejoin(*S[k], pos, f.rq.h.req_id);
      BatchEntry& x = e[k];
      x.slot = S[k]->slot, x.handle = S[k]->h, x.pos0 = pos, x.token = f.out.back();
      const int left = (int)f.rq.h.max_new_tokens - (int)f.out.size();
      x.max_new = turns ? std::min(left, o_.slice) : left;  // a turn while others wait for a slot
      x.limit = m_.slot_ctx(S[k]->slot), x.snap_every = o_.snap_every;
      x.n_stop = (int)f.rq.stop.size();
      std::copy(f.rq.stop.begin(), f.rq.stop.end(), x.stop);
      x.sp = f.sp;
      x.spec_tok = f.spec_tok, x.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    }
    Cmd c{};
    c.op = drafts ? kCmdSpecBatch : kCmdBatch;
    c.n = n;
    c.slot = e[0].slot;
    c.ahead = 1;
    c.max_steps = yield_steps;
    c.snap_every = o_.snap_every;
    bool want_glp = false;
    for (int k = 0; k < n; ++k) want_glp = want_glp || ((fl[k].rq.h.flags & fe::kFlagGlp) != 0);
    c.flags = (o_.spec && !want_loop ? kBatchSolo : 0) | (want_loop ? kCmdLoop : 0) | (want_glp ? kCmdGlp : 0);
    if (drafts) {
      c.spec = 1;
      c.spec_drafts = o_.spec_drafts;
      c.spec_thresh = o_.spec_thresh;
      std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
      c.spec_gate = o_.spec_gate;
      std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    }
    const double t_dec = now_s();
    uint64_t ctl[4] = {0, 0, 0, 0};
    issue(c);
    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);
    std::vector<std::vector<int32_t>> samples(n);
    std::vector<char> cancel(n, 0);
    // DSGB10_END_EARLY: the requests of this run whose DONE went out already (ended or cancelled). Their sessions stay
    // in flight until the run returns, so a request that arrives pauses the run for them as it does for a free slot.
    const bool early = end_early();
    const bool wait_adm = has_admissible_wait();
    int gone = 0;
    int freed_max_ctx = 0;
    auto wait_wants_freed = [&](int max_ctx) -> bool {
      if (max_ctx <= 0) return false;
      for (const Request& rq : wait_)
        if (!flying_.count(rq.h.session_id) && admit_need(rq) <= max_ctx) return true;
      return false;
    };
    auto end_now = [&](Flight& f, uint32_t reason) {
      done(f.rq, reason, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first);
      f.t_done = now_s(), f.why_done = reason;
      ++gone;
    };
    const bool promo_waiting = promoted_waiting_count() > 0;
    const OnBatch cb = [&](int k, const model::SampleOut& o, int row) {
      Flight& f = fl[k];
      samples[k].push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel[k]) return;
      if (Io::cancelled(f.rq)) {  // its slot's bit: it ends after the step that reads it
        cancel[k] = 1;
        ctl[e[k].slot >> 6] |= 1ull << (e[k].slot & 63);
        m_.set_ctl(ctl[0], ctl[1], ctl[2], ctl[3]);
        freed_max_ctx = std::max(freed_max_ctx, m_.slot_ctx(e[k].slot));
        if (early && f.t_done <= 0) end_now(f, fe::kCancelled);  // its tokens stop here; the run's end says cancelled too
        if (!(ctl[3] & kCtlPauseHi) && yield_steps == 0 && (io_.submit_waiting() || !ready_.empty() || wait_adm || wait_wants_freed(freed_max_ctx) || (promo_waiting && freed_max_ctx >= o_.max_ctx))) {
          ctl[3] |= kCtlPauseHi;
          m_.set_ctl(ctl[0], ctl[1], ctl[2], ctl[3]);
        }
        return;
      }
      if (f.t_done > 0) return;  // never: an ended request has no further token
      const int32_t t = o.row[row].token;
      tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
      f.out.push_back(t);
      // a new request pauses the batch when it can have a slot; one waiting for a slot only pauses when an
      // admissible request is already in wait_ or a finishing flight frees a slot big enough for a waiting request
      const bool ends = stop_id(f, t) || (int)f.out.size() >= (int)f.rq.h.max_new_tokens;
      const int cur_len = (int)(f.rq.prompt.size() + f.out.size());
      const bool ends_ctx = ends || cur_len >= e[k].limit;
      const bool hit_promote = !ends && cur_len > e[k].limit && e[k].limit < o_.max_ctx;
      if (ends_ctx) freed_max_ctx = std::max(freed_max_ctx, m_.slot_ctx(e[k].slot));
      if (early && ends) end_now(f, stop_id(f, t) ? fe::kStop : fe::kLength);
      const bool want_io = (io_.submit_waiting() || !ready_.empty()) && (ends_ctx || gone > 0 || freed_max_ctx > 0 || admissible());
      const bool want_wait = !wait_.empty() && (wait_adm || wait_wants_freed(freed_max_ctx));
      const bool want_promo = hit_promote || (promo_waiting && freed_max_ctx >= o_.max_ctx);
      if (!(ctl[3] & kCtlPauseHi) && yield_steps == 0 && (want_io || want_wait || want_promo)) {
        ctl[3] |= kCtlPauseHi;
        m_.set_ctl(ctl[0], ctl[1], ctl[2], ctl[3]);
      }
    };
    std::vector<BatchEnd> end(n);
    std::vector<DecodeEnd> dend;
    SpecBatchStats st;
    if (drafts) {
      dend = spec_batch_loop(m_, c, e, wd_, cb, &st);
      for (int k = 0; k < n; ++k) end[k].sampled = dend[k].sampled, end[k].fed = dend[k].fed, end[k].why = dend[k].why;
    } else {
      end = batch_loop(m_, c, e, wd_, cb);
    }
    if (ctl[0] | ctl[1] | ctl[2] | ctl[3]) m_.set_ctl(0, 0, 0, 0);
    const double dt = now_s() - t_dec;
    std::string ends;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      const BatchEnd& x = end[k];
      f.dec_s += dt;
      f.decoded += x.sampled, f.batched += x.sampled;
      ++f.slices;
      if (drafts) {
        f.spec_tok = dend[k].spec_tok, f.spec_ms = dend[k].spec_ms;
        add(f.de, dend[k]);
        S[k]->w = std::max(S[k]->w, dend[k].written);
      } else {
        S[k]->w = std::max(S[k]->w, e[k].pos0 + x.fed);
      }
      if (x.fed > 0) {  // the history: the token it started from, and the samples fed after it
        S[k]->hist.push_back(e[k].token);
        S[k]->hist.insert(S[k]->hist.end(), samples[k].begin(), samples[k].begin() + std::max(0, x.fed - 1));
      }
      const int max_new = (int)f.rq.h.max_new_tokens;
      why[k] = cancel[k] || x.why == kEndCancel                ? fe::kCancelled
               : x.why == kEndStop || stop_id(f, f.out.back()) ? fe::kStop
               : x.why == kEndContext                          ? fe::kContext
               : (int)f.out.size() >= max_new                  ? fe::kLength
               : x.why == kEndPause                            ? kPaused
                                                               : kTurn;
      if (f.t_done > 0 && why[k] != f.why_done) {  // never: its DONE went out with the reason the run's end gives
        std::printf("serve: req %llu: DONE went out early with reason %u, the run ended it with %u\n",
                    (unsigned long long)f.rq.h.req_id, f.why_done, why[k]);
        why[k] = f.why_done;
      }
      char b[64];
      std::snprintf(b, sizeof b, "%s%llu %d %s", k ? ", " : "", (unsigned long long)f.rq.h.req_id, x.sampled,
                    why[k] == kPaused ? "paused" : why[k] == kTurn ? "turn" : why[k] == fe::kStop ? "stop"
                    : why[k] == fe::kLength ? "length" : why[k] == fe::kCancelled ? "cancelled" : "context");
      ends += b;
    }
    // the run for the log: its steps' median (g_t_wait: when each step's samples came); with drafts, the
    // tokens and rows per step, the drafts accepted of those verified, and the steps' GPU ms by rows
    std::vector<double> d;
    for (size_t i = 1; i < g_t_wait.size(); ++i) d.push_back(1e3 * (g_t_wait[i] - g_t_wait[i - 1]));
    std::sort(d.begin(), d.end());
    std::string dr;
    if (drafts) {
      int ver = 0, acc = 0;
      for (int k = 0; k < n; ++k) ver += dend[k].verified, acc += dend[k].accepted;
      char b[160];
      std::snprintf(b, sizeof b, "; drafts: %.2f tokens and %.2f rows per step, %d of %d drafts accepted; GPU ms by rows:",
                    st.steps ? (double)st.emitted / st.steps : 0.0, st.steps ? (double)st.rows / st.steps : 0.0, acc, ver);
      dr = b;
      for (int r = 1; r <= model::kMaxRows; ++r)
        if (st.gpu_n[r]) {
          std::snprintf(b, sizeof b, " %d: %.2f (%d)", r, st.gpu_ms[r] / st.gpu_n[r], st.gpu_n[r]);
          dr += b;
        }
    }
    std::printf("serve: batch of %d: %zu steps in %.1f ms, %.2f ms a step (median); req, tokens, end: %s%s\n", n,
                g_t_wait.size(), 1e3 * dt, d.empty() ? 0.0 : d[d.size() / 2], ends.c_str(), dr.c_str());
  }

  // Paused requests that their client cancelled, or that the server's stop ends, end now, not at their
  // turn; so do requests waiting for a slot, held for an in-flight session, or queued in ready_.
  void sweep() {
    for (auto it = ready_.begin(); it != ready_.end();) {
      if (!Io::cancelled(*it)) {
        ++it;
        continue;
      }
      done(*it, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(*it);
      it = ready_.erase(it);
    }
    for (auto it = held_.begin(); it != held_.end();) {
      if (!Io::cancelled(*it)) {
        ++it;
        continue;
      }
      done(*it, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(*it);
      it = held_.erase(it);
    }
    for (auto it = wait_.begin(); it != wait_.end();) {
      if (!Io::cancelled(*it)) {
        ++it;
        continue;
      }
      done(*it, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(*it);
      it = wait_.erase(it);
    }
    for (size_t i = 0; i < rot_.size();) {
      if (!Io::cancelled(rot_[i].rq)) {
        ++i;
        continue;
      }
      Flight f = std::move(rot_[i]);
      rot_.erase(rot_.begin() + (std::ptrdiff_t)i);
      f.paused_s += now_s() - f.t_paused;
      finish(f, fe::kCancelled);
    }
  }

  // DONE, then the session kept (its snapshots thinned) or freed, and the store held to its budget; the
  // requests held for the session go on.
  void finish(Flight& f, uint32_t why) {
    const fe::SubmitHeader& h = f.rq.h;
    const double t_end = f.t_done > 0 ? f.t_done : now_s();  // DSGB10_END_EARLY: its DONE went out inside its run
    flying_.erase(h.session_id);
    if (why == fe::kNeedImages) {  // sparse image submit omitted rows past q: answer, leave pre-existing state untouched
      done(f.rq, fe::kNeedImages, (uint32_t)f.q, 0, f.t_start, 0, "omitted image rows needed past restart point", 0);
      Io::forget(f.rq);
      if (later_.erase(h.session_id)) release(h.session_id);
      for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
        if (it->h.session_id == h.session_id) ready_.push_back(std::move(*it)), it = held_.erase(it);
        else ++it;
      return;
    }
    if (why == fe::kError) {  // sparse vision session state lost during resume: drop only this flight's broken session
      done(f.rq, fe::kError, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first,
           "sparse vision session state lost during resume", 0);
      Io::forget(f.rq);
      later_.erase(h.session_id);
      release(h.session_id);
      for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
        if (it->h.session_id == h.session_id) ready_.push_back(std::move(*it)), it = held_.erase(it);
        else ++it;
      return;
    }
    const bool released = later_.erase(h.session_id) > 0;  // the front-end let it go meanwhile
    forget_evicted();
    Session* S = (h.flags & fe::kFlagKeep) && !released ? find(h.session_id) : nullptr;
    uint32_t prefilled_kept = 0;
    const int min_keep = cancel_keep_min_tok();
    const bool stopping_cancel = (why == fe::kCancelled && Io::stopping(f.rq));
    if (stopping_cancel && f.out.empty()) {
      S = nullptr;  // done() turns a stopping cancel into kError with prefilled_tokens=0: never keep or spill it
    } else if (why == fe::kCancelled && !stopping_cancel && f.out.empty() && S && min_keep > 0 && f.prefilled > 0 &&
               (int)S->hist.size() >= f.prefilled) {
      const int eff_min = f.had_session ? 1 : min_keep;
      const int probe_n = std::max(f.prefilled, (int)h.n_prompt);
      const int probe_q = choose(*S, S->slot >= 0, f.prefilled, probe_n, /*allow_disk=*/false, /*resume=*/false).q;
      if (probe_q >= eff_min) {
        prefilled_kept = (uint32_t)probe_q;
      } else if (f.had_session) {
        S = nullptr;  // in-place session with no reusable prefix: release so dsfront stays in sync
      }
    }
    if (f.t_done <= 0) done(f.rq, why, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first, "", prefilled_kept);
    Io::forget(f.rq);
    if (S) thin(*S);
    const model::Model::StateInfo si = S ? m_.state_info(S->h) : model::Model::StateInfo{};
    const DecodeEnd* de = &f.de;
    if (de->vsteps) {
      char h67[48] = "";  // blk7: only with longer blocks, so the default log line is the old one
      if (dspark::draft_rows() > dspark::kDraftModel || dspark::draft_rows_batch() > dspark::kDraftModel)
        std::snprintf(h67, sizeof h67, " 6..7: %d %d;", de->rows_hist[6], de->rows_hist[7]);
      std::printf("serve: req %llu drafts: %d verify steps, %.2f drafts verified and %.2f accepted per step, "
                  "steps verifying 0..5: %d %d %d %d %d %d;%s gate %.3f (%.3f-%.3f); GPU ms by rows:",
                  (unsigned long long)h.req_id, de->vsteps, (double)de->verified / de->vsteps,
                  (double)de->accepted / de->vsteps, de->rows_hist[0], de->rows_hist[1], de->rows_hist[2],
                  de->rows_hist[3], de->rows_hist[4], de->rows_hist[5], h67,
                  de->gate_sum / std::max(1, de->gate_n),
                  de->gate_min, de->gate_max);
      for (int r = 1; r <= model::ops::kDrafts + 1; ++r)
        if (de->gpu_n[r]) std::printf(" %d: %.2f (%d)", r, de->gpu_ms[r] / de->gpu_n[r], de->gpu_n[r]);
      std::printf("\n");
    }
    // the decode's time: from the first token to the end, less the time paused and resuming
    const double t_dec = f.t_first > 0 ? std::max(0.0, t_end - f.t_first - f.paused_s - f.resume_s) : 0;
    char sl[224] = "";  // (a request waits a moment in the turns between its first token and its decode)
    if (f.slices > 1 || f.paused_s >= 0.005 || f.batched)
      std::snprintf(sl, sizeof sl, "; %d slices, paused %.2f s, resumes %.1f ms, %d tokens in batches", f.slices,
                    f.paused_s, 1e3 * f.resume_s, f.batched);
    if (f.t_done > 0) {
      const size_t at = std::strlen(sl);
      std::snprintf(sl + at, sizeof sl - at, "; done sent %.1f ms before its run returned", 1e3 * (now_s() - f.t_done));
    }
    if (prefilled_kept > 0) {
      const size_t at = std::strlen(sl);
      std::snprintf(sl + at, sizeof sl - at, "; kept %u prefilled prefix tokens", prefilled_kept);
    }
    const int pf_tok = f.prefilled > f.q ? f.prefilled - f.q : 0;
    const double pf_s = (f.t_first > f.t_start) ? (f.t_first - f.t_start) : 0.0;
    std::printf("serve: req %llu session %016llx: prompt %u, reused %d (%s), prefill %.1f ms (%.0f tok/s), %zu tokens "
                "in %.1f ms (%.1f tok/s), %s; store %.1f MiB; session %d positions, %.1f MiB, %zu window snapshots%s\n",
                (unsigned long long)h.req_id, (unsigned long long)h.session_id, h.n_prompt, f.q, kHow[f.pl.how],
                1e3 * (f.t_first > 0 ? f.t_first - f.t_start : 0.0),
                pf_s > 0.0 ? pf_tok / pf_s : 0.0, f.out.size(), 1e3 * t_dec,
                f.decoded / std::max(1e-9, t_dec),
                why == fe::kStop ? "stop" : why == fe::kLength ? "length" : why == fe::kCancelled ? "cancelled" : "context",
                m_.state_bytes() / 1048576.0, S ? (int)S->hist.size() : 0, si.bytes / 1048576.0, si.snaps.size(), sl);
    const Turn& u = f.tu;
    std::printf("serve: req %llu turn: state ops %.1f ms (GPU %.1f), %d chunks: layers 0-19 %.1f ms, replay %.1f ms, "
                "head %.1f ms, draft windows %.1f ms, rows %.1f ms; first token to decode %.1f ms, first decode step "
                "%.1f ms\n",
                (unsigned long long)h.req_id, u.ops_ms, u.ops_gpu_ms, u.chunks, u.pf[0], u.pf[1], u.pf[2], u.pf[3],
                u.rows_ms, u.tail_ms, u.dec1_ms);
    if (!S) release(h.session_id);
    for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
      if (it->h.session_id == h.session_id) ready_.push_back(std::move(*it)), it = held_.erase(it);
      else ++it;
    evict(h.session_id);
  }

  Session* find(uint64_t id) {
    const auto it = sess_.find(id);
    return it == sess_.end() ? nullptr : &it->second;
  }

  model::Model& m_;
  comm::Ring& ring_;
  Watchdog& wd_;
  const ServeOptions& o_;
  Io& io_;
  const size_t budget_;  // the store's bytes kept between requests (the rest: room for the next one)
  std::map<uint64_t, Session> sess_;
  std::vector<uint64_t> slot_;  // the session whose working state each slot holds (0: none)
  std::deque<Flight> rot_;      // requests between their first token and their end, in turn
  std::deque<Request> held_, ready_, wait_;  // submits for a session in flight; those let go when it ended;
                                             // those waiting for a slot
  std::set<uint64_t> flying_, later_;  // the sessions in flight; RELEASEs of them, applied at their end
  int next_h_ = 1;
  uint64_t clock_ = 0;
  double last_mem_check_s_ = 0.0;
  double last_pressure_log_s_ = 0.0;
  uint64_t mem_check_reqs_ = 0;
  uint64_t cluster_min_avail_ = UINT64_MAX;
  std::mt19937_64 rng_{std::random_device{}()};
};

}  // namespace

int serve(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o) {
  if (o.prefill_rows / o.snap_every > kMaxSnaps) die("serve: more than %d snapshots per prefill chunk", kMaxSnaps);
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  fe::HelloEngine hi{};
  hi.version = fe::kVersion;
  hi.max_context = (uint32_t)o.max_ctx;
  hi.vocab_size = model::kVocab;
  hi.eos_id = 1;
  // between requests the store keeps at most its pool less room for one long request (a 64k-position
  // one holds ~0.25 GiB); a request that needs more evicts in the store (model.h state_reserve)
  const size_t cap = std::min(o.budget, m.state_capacity());
  size_t room = std::max<size_t>(256ull << 20, cap / 8);
  if (const char* e = std::getenv("DSGB10_STORE_ROOM_MIB")) {
    const long long mb = std::atoll(e);
    const uint64_t max_mb = (cap / 2) >> 20;
    if (mb > 0) room = (size_t)std::min<uint64_t>((uint64_t)mb, max_mb) << 20;
  }
  if (room > cap / 2) room = cap / 2;
  const size_t budget = cap > room ? cap - room : 0;
  hi.max_sessions = (uint32_t)std::max<size_t>(1, budget / (64ull << 20));
  hi.name_len = (uint32_t)o.name.size();
  Io io(o.socket, Frame(fe::kHelloEngine).add(&hi).add(o.name.data(), o.name.size()).take());
  std::printf("serve: listening on %s (context %d, session store %.2f GiB, kept between requests %.2f GiB, "
              "headroom floor %.2f GiB, host hist cap %.0f MiB)\n",
              o.socket.c_str(), o.max_ctx, m.state_capacity() / 1073741824.0, budget / 1073741824.0,
              o.min_avail_bytes / 1073741824.0, o.max_hist_bytes / 1048576.0);
  end_early();  // its line in the start log
  small_slot_headroom();
  Server s(m, ring, wd, o, io, budget);
  s.load_kept();
  s.loop();
  if (g_prof) CUDA_CHECK(cudaProfilerStop());
  std::printf("serve: stopped\n");
  return 0;
}

}  // namespace srv
