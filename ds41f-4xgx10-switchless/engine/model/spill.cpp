// The store's disk tier (spill.h): O_DIRECT + high-QD io_uring batch reads & writes (MFlashKV-inspired
// wave submission on a standard file without kernel modules), with automatic fallback to pread/pwrite.
#include "model/spill.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "common/check.h"

namespace model::detail {

namespace {

constexpr size_t kReadBuf = 8 << 20;  // the largest block (an end snapshot with the drafter's) is ~6.1 MiB

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int env_int(const char* name, int def, int lo, int hi) {
  const char* e = std::getenv(name);
  if (!e || !*e) return def;
  return std::max(lo, std::min(hi, std::atoi(e)));
}

void mkdirs(const std::string& dir) {
  for (size_t i = 1; i <= dir.size(); ++i)
    if (i == dir.size() || dir[i] == '/') {
      const std::string d = dir.substr(0, i);
      if (mkdir(d.c_str(), 0700) == 0 || errno == EEXIST) continue;
      const int e = errno;
      struct stat st;
      if ((e == EACCES || e == EROFS) && stat(d.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) continue;
      die("spill: mkdir %s: %s", d.c_str(), std::strerror(e));
    }
}

void io_all(bool wr, int fd, uint8_t* buf, size_t n, size_t off, const std::string& path) {
  while (n) {
    const ssize_t r = wr ? pwrite(fd, buf, n, (off_t)off) : pread(fd, buf, n, (off_t)off);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) die("spill: %s %zu bytes at %zu of %s: %s", wr ? "write" : "read", n, off, path.c_str(),
                    r < 0 ? std::strerror(errno) : "end of file");
    buf += r, off += (size_t)r, n -= (size_t)r;
  }
}

struct UringChunk {
  int owner = -1;       // batch index (writer) or read slot index (read_batch)
  uint8_t* ptr = nullptr;
  size_t off = 0;
  unsigned len = 0;
  bool active = false;
};

}  // namespace

SpillFile::SpillFile(const std::string& base, size_t bytes, size_t staging, bool reuse) {
  const size_t cut = base.rfind('/');
  const std::string dir = cut == std::string::npos ? "." : (cut == 0 ? "/" : base.substr(0, cut));
  mkdirs(dir);
  struct stat ds;
  if (stat(dir.c_str(), &ds) == 0 && ds.st_uid == getuid() && (ds.st_mode & 077) && dir != "/" && dir != "/tmp" &&
      dir != "/var/tmp" && dir != "." && (ds.st_mode & S_ISVTX) == 0)
    chmod(dir.c_str(), 0700);
  path_ = base + ".spill";
  size_ = bytes / kPoolGrain * kPoolGrain;
  const char* buf_env = std::getenv("DSGB10_SPILL_BUFFERED");
  const bool force_buffered = buf_env && std::atoi(buf_env) != 0;
  if (reuse) {  // the sessions a planned stop kept: the file as it is (kept_check looked at it just now)
    if (!force_buffered) {
      fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
      if (fd_ < 0 && errno == EINVAL) direct_ = false, fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    } else {
      direct_ = false;
      fd_ = open(path_.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    }
    struct stat fs;
    if (fd_ < 0 || fstat(fd_, &fs) != 0 || !S_ISREG(fs.st_mode) || fs.st_uid != getuid() || (fs.st_mode & 0777) != 0600 ||
        (size_t)fs.st_size != size_) {
      unlink((base + ".index").c_str());  // the next start is a clean one
      die("spill: cannot reuse %s, which changed since it was checked", path_.c_str());
    }
    if (!direct_) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
  } else {
    unlink(path_.c_str());  // nothing persists from an earlier run
    if (!force_buffered) {
      fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT, 0600);
      if (fd_ < 0 && errno == EINVAL) {  // a filesystem without O_DIRECT: the page cache, dropped after use
        direct_ = false;
        fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
      }
    } else {
      direct_ = false;
      fd_ = open(path_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    }
    if (fd_ < 0) die("spill: open %s: %s", path_.c_str(), std::strerror(errno));
    const int e = posix_fallocate(fd_, 0, (off_t)size_);  // the space is reserved: no write finds the disk full
    if (e) die("spill: reserving %.1f GiB for %s: %s", size_ / 1073741824.0, path_.c_str(), std::strerror(e));
    if (!direct_) posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
    posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
  }
  const int want_uring = env_int("DSGB10_SPILL_URING", 1, 0, 1);
  write_qd_ = env_int("DSGB10_SPILL_QD", 32, 1, 64);
  read_qd_ = env_int("DSGB10_SPILL_READ_QD", 16, 1, 32);
  const int chunk_kb = env_int("DSGB10_SPILL_CHUNK_KB", 1024, 64, 4096);
  chunk_bytes_ = ((size_t)chunk_kb * 1024u + kPoolGrain - 1) / kPoolGrain * kPoolGrain;
  if (want_uring) {
    ruring_ = engram::Uring::create_optional(64);
    uring_on_.store(ruring_ != nullptr, std::memory_order_relaxed);
  }
  if (const int smib = env_int("DSGB10_SPILL_STAGING_MIB", 0, 0, 2048); smib > 0)
    staging = (size_t)smib << 20;
  staging = std::max<size_t>(staging / kPoolGrain * kPoolGrain, 2 * kReadBuf);
  CUDA_CHECK(cudaHostAlloc(&stage_, staging, cudaHostAllocDefault));
  stage_pool_.size = staging;
  stage_pool_.free.emplace(0, staging);
  for (int i = 0; i < kReadBufs; ++i) {
    CUDA_CHECK(cudaHostAlloc(&rbuf_[i], kReadBuf, cudaHostAllocDefault));
    CUDA_CHECK(cudaEventCreateWithFlags(&rev_[i], cudaEventDisableTiming));
  }
  slots_ = size_ / kPoolGrain;
  CUDA_CHECK(cudaHostAlloc(&sums_, 2 * slots_ * sizeof(uint64_t), cudaHostAllocDefault));
  th_ = std::thread([this] { writer(); });
}

SpillFile::~SpillFile() {
  {
    std::lock_guard<std::mutex> l(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (th_.joinable()) th_.join();
  for (cudaEvent_t e : {pre_, start_})
    if (e) cudaEventDestroy(e);
  for (int i = 0; i < kReadBufs; ++i) {
    cudaEventSynchronize(rev_[i]);
    cudaEventDestroy(rev_[i]);
    cudaFreeHost(rbuf_[i]);
  }
  ruring_.reset();
  cudaFreeHost(stage_);
  cudaFreeHost(sums_);
  if (fd_ >= 0) {
    if (keep_) drop_cache();
    close(fd_);
  }
  if (!keep_) unlink(path_.c_str());
}

uint64_t SpillFile::write(const void* src, size_t bytes, size_t off, cudaStream_t st) {
  if (bytes == 0) die("spill: a write of 0 bytes at %zu is not supported", off);
  const size_t n = Pool::round(bytes);
  if (off + n > size_) die("spill: a write of %zu bytes at %zu past the file's %zu", n, off, size_);
  size_t at;
  for (;;) {
    {
      std::lock_guard<std::mutex> l(mu_);
      at = stage_pool_.take_off(n);
    }
    if (at != Pool::kNone) break;
    flush(st);  // what waits in staging goes to the writer, which then makes room
    std::unique_lock<std::mutex> l(mu_);
    const size_t need = std::max(n, (size_t)64 << 20);
    // Wake for a meaningful watermark, not after every single block: a 1-block wakeup per flush past the
    // staging buffer stalls on the writer thread's fdatasync.
    cv_.wait(l, [&] { return q_.empty() || stage_pool_.largest() >= need; });
    if (q_.empty() && stage_pool_.largest() < n) die("spill: %zu bytes do not fit the staging buffer", n);
  }
  if (pending_.empty()) {  // a flush's first copy: timed from here
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventRecord(start_, st));
    batch_ = 0;
  }
  CUDA_CHECK(cudaMemcpyAsync(stage_ + at, src, n, cudaMemcpyDeviceToHost, st));
  pending_.push_back(Job{++seq_, at, off, n, nullptr, false});
  batch_ += n;
  return seq_;
}

void SpillFile::begin(cudaStream_t st) {
  if (pre_) return;
  CUDA_CHECK(cudaEventCreate(&pre_));
  CUDA_CHECK(cudaEventRecord(pre_, st));
}

void SpillFile::flush(cudaStream_t st) {
  if (pending_.empty()) return;
  cudaEvent_t ev;
  CUDA_CHECK(cudaEventCreate(&ev));
  CUDA_CHECK(cudaEventRecord(ev, st));
  for (auto& j : pending_) j.ev = ev;
  Job& l = pending_.back();
  l.last = true;
  l.pre = pre_, l.start = start_, l.batch = batch_;
  pre_ = start_ = nullptr;
  {
    std::lock_guard<std::mutex> l(mu_);
    q_.insert(q_.end(), pending_.begin(), pending_.end());
  }
  pending_.clear();
  cv_.notify_all();
}

void SpillFile::wait(uint64_t seq) {
  if (!pending_.empty() && seq >= pending_.front().seq) die("spill: waiting for write %llu before its flush", (unsigned long long)seq);
  std::unique_lock<std::mutex> l(mu_);
  cv_.wait(l, [&] { return done_ >= seq; });
}

void SpillFile::drop_cache() {
  if (fd_ < 0) return;
  if (!direct_) (void)fdatasync(fd_);
  posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
}

void SpillFile::sync() {
  if (!pending_.empty()) die("spill: a sync with writes not yet flushed");
  wait(seq_);
  if (fdatasync(fd_) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
  posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
}

void SpillFile::read(void* dst, size_t bytes, size_t off, cudaStream_t st) {
  const size_t n = Pool::round(bytes);
  if (n > kReadBuf || off + n > size_) die("spill: a read of %zu bytes at %zu", n, off);
  const int b = rnext_;
  rnext_ = (rnext_ + 1) % kReadBufs;
  CUDA_CHECK(cudaEventSynchronize(rev_[b]));  // its last copy has left the buffer
  io_all(false, fd_, rbuf_[b], n, off, path_);
  CUDA_CHECK(cudaMemcpyAsync(dst, rbuf_[b], n, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaEventRecord(rev_[b], st));
  if (!direct_) posix_fadvise(fd_, (off_t)off, (off_t)n, POSIX_FADV_DONTNEED);
}

void SpillFile::read_batch(const ReadReq* reqs, size_t n, cudaStream_t st,
                           void (*on_copied)(void* ctx, size_t idx), void* ctx) {
  if (n == 0) return;
  if (!ruring_) {
    for (size_t i = 0; i < n; ++i) {
      read(reqs[i].dst, reqs[i].bytes, reqs[i].off, st);
      if (on_copied) on_copied(ctx, i);
    }
    return;
  }
  struct Slot {
    bool active = false;
    size_t req_idx = 0;
    size_t total_n = 0;
    size_t sub_off = 0;
    size_t rem_bytes = 0;
  };
  Slot slots[kReadBufs];
  constexpr int kMaxTok = 64;
  UringChunk toks[kMaxTok];
  std::vector<int> retry_q;
  retry_q.reserve(kMaxTok);
  const int max_qd = std::min(read_qd_, (int)ruring_->sq_entries() / 2);
  size_t next_req = 0;
  int active_slots = 0;
  int inflight = 0;

  auto alloc_tok = [&]() -> int {
    for (int t = 0; t < kMaxTok; ++t)
      if (!toks[t].active) return t;
    return -1;
  };

  while (next_req < n || active_slots > 0) {
    // 1. Assign pending requests to free pinned read buffers.
    while (next_req < n && active_slots < kReadBufs) {
      int b = -1;
      for (int i = 0; i < kReadBufs; ++i) {
        const int cand = (rnext_ + i) % kReadBufs;
        if (!slots[cand].active) {
          b = cand;
          rnext_ = (cand + 1) % kReadBufs;
          break;
        }
      }
      if (b < 0) break;
      const size_t rn = Pool::round(reqs[next_req].bytes);
      if (rn == 0) {
        if (on_copied) on_copied(ctx, next_req);
        ++next_req;
        continue;
      }
      if (rn > kReadBuf || reqs[next_req].off + rn > size_)
        die("spill: a batch read of %zu bytes at %zu", rn, reqs[next_req].off);
      CUDA_CHECK(cudaEventSynchronize(rev_[b]));  // prior H2D copy finished reading rbuf_[b]
      slots[b] = Slot{true, next_req, rn, 0, rn};
      ++active_slots;
      ++next_req;
    }

    // 2. Re-submit any short/EAGAIN retries first, then submit new chunks up to max_qd.
    while (!retry_q.empty() && inflight < max_qd) {
      io_uring_sqe* sqe = ruring_->sqe();
      if (!sqe) break;
      const int tid = retry_q.back();
      retry_q.pop_back();
      const UringChunk& c = toks[tid];
      ruring_->prep_read(sqe, fd_, c.ptr, c.len, c.off, (uint64_t)tid);
      ++inflight;
    }
    for (int b = 0; b < kReadBufs && inflight < max_qd; ++b) {
      Slot& sl = slots[b];
      while (sl.active && sl.sub_off < sl.total_n && inflight < max_qd) {
        const int tid = alloc_tok();
        if (tid < 0) break;
        io_uring_sqe* sqe = ruring_->sqe();
        if (!sqe) break;
        const size_t clen = std::min(chunk_bytes_, sl.total_n - sl.sub_off);
        toks[tid] = UringChunk{b, rbuf_[b] + sl.sub_off, reqs[sl.req_idx].off + sl.sub_off, (unsigned)clen, true};
        ruring_->prep_read(sqe, fd_, toks[tid].ptr, toks[tid].len, toks[tid].off, (uint64_t)tid);
        sl.sub_off += clen;
        ++inflight;
      }
    }

    // 3. Submit queued SQEs and wait for at least 1 completion if anything is in flight.
    if (inflight > 0) ruring_->submit(1);
    const unsigned ready = ruring_->cq_ready();
    for (unsigned i = 0; i < ready; ++i) {
      const io_uring_cqe& cqe = ruring_->cqe(i);
      const int tid = (int)cqe.user_data;
      UringChunk& c = toks[tid];
      --inflight;
      if (cqe.res < 0) {
        const int err = -cqe.res;
        if (err == EINTR || err == EAGAIN) {
          retry_q.push_back(tid);
          continue;
        }
        die("spill: io_uring read %u bytes at %zu of %s: %s", c.len, c.off, path_.c_str(), std::strerror(err));
      }
      if (cqe.res == 0) die("spill: io_uring read %u bytes at %zu of %s: end of file", c.len, c.off, path_.c_str());
      const unsigned got = (unsigned)cqe.res;
      Slot& sl = slots[c.owner];
      sl.rem_bytes -= got;
      if (got < c.len) {
        c.ptr += got;
        c.off += got;
        c.len -= got;
        retry_q.push_back(tid);
        continue;
      }
      c.active = false;
      if (sl.rem_bytes == 0) {
        const size_t ridx = sl.req_idx;
        CUDA_CHECK(cudaMemcpyAsync(reqs[ridx].dst, rbuf_[c.owner], sl.total_n, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaEventRecord(rev_[c.owner], st));
        if (on_copied) on_copied(ctx, ridx);
        if (!direct_) posix_fadvise(fd_, (off_t)reqs[ridx].off, (off_t)sl.total_n, POSIX_FADV_DONTNEED);
        sl.active = false;
        --active_slots;
      }
    }
    if (ready) ruring_->cq_advance(ready);
  }
}

void SpillFile::writer() {
  std::unique_ptr<engram::Uring> wuring =
      uring_on_.load(std::memory_order_relaxed) ? engram::Uring::create_optional(128) : nullptr;
  if (!wuring) uring_on_.store(false, std::memory_order_relaxed);  // writer fell back to pwrite
  cudaEvent_t waited = nullptr;
  double t_landed = 0;
  for (;;) {
    std::vector<Job> batch;
    {
      std::unique_lock<std::mutex> l(mu_);
      cv_.wait(l, [&] { return stop_ || !q_.empty(); });
      if (q_.empty()) return;  // stopping, and every flushed write is in the file
      const cudaEvent_t ev = q_.front().ev;
      if (wuring) {
        for (const Job& j : q_) {
          if (j.ev != ev) break;
          batch.push_back(j);
        }
      } else {
        batch.push_back(q_.front());
      }
    }
    if (batch.front().ev != waited) {
      CUDA_CHECK(cudaEventSynchronize(batch.front().ev));  // the copies to staging have landed
      waited = batch.front().ev;
      t_landed = now_s();
    }

    if (wuring) {
      const size_t nj = batch.size();
      std::vector<size_t> sub_off(nj, 0), rem_bytes(nj, 0);
      std::vector<bool> job_done(nj, false);
      size_t next_job = 0, head_done = 0, total_done = 0;
      for (size_t k = 0; k < nj; ++k) {
        rem_bytes[k] = batch[k].n;
        if (batch[k].n == 0) {
          job_done[k] = true;
          ++total_done;
        }
      }
      bool init_notify = false;
      if (total_done > 0) {
        std::lock_guard<std::mutex> l(mu_);
        const size_t limit = (!direct_ && total_done == nj) ? nj - 1 : nj;
        while (head_done < limit && job_done[head_done]) {
          q_.pop_front();
          done_ = batch[head_done].seq;
          ++head_done;
          init_notify = true;
        }
      }
      if (init_notify) cv_.notify_all();
      constexpr int kMaxTok = 128;
      UringChunk toks[kMaxTok];
      std::vector<int> retry_q;
      retry_q.reserve(kMaxTok);
      const int max_qd = std::min(write_qd_, (int)wuring->sq_entries() / 2);
      int inflight = 0;

      auto alloc_tok = [&]() -> int {
        for (int t = 0; t < kMaxTok; ++t)
          if (!toks[t].active) return t;
        return -1;
      };

      while (total_done < nj) {
        while (!retry_q.empty() && inflight < max_qd) {
          io_uring_sqe* sqe = wuring->sqe();
          if (!sqe) break;
          const int tid = retry_q.back();
          retry_q.pop_back();
          const UringChunk& c = toks[tid];
          wuring->prep_write(sqe, fd_, c.ptr, c.len, c.off, (uint64_t)tid);
          ++inflight;
        }
        while (next_job < nj && inflight < max_qd) {
          if (sub_off[next_job] >= batch[next_job].n) {
            ++next_job;
            continue;
          }
          const int tid = alloc_tok();
          if (tid < 0) break;
          io_uring_sqe* sqe = wuring->sqe();
          if (!sqe) break;
          const Job& j = batch[next_job];
          const size_t clen = std::min(chunk_bytes_, j.n - sub_off[next_job]);
          toks[tid] = UringChunk{(int)next_job, stage_ + j.at + sub_off[next_job], j.off + sub_off[next_job],
                                 (unsigned)clen, true};
          wuring->prep_write(sqe, fd_, toks[tid].ptr, toks[tid].len, toks[tid].off, (uint64_t)tid);
          sub_off[next_job] += clen;
          ++inflight;
        }

        if (inflight > 0) wuring->submit(1);
        const unsigned ready = wuring->cq_ready();
        bool notify = false;
        for (unsigned i = 0; i < ready; ++i) {
          const io_uring_cqe& cqe = wuring->cqe(i);
          const int tid = (int)cqe.user_data;
          UringChunk& c = toks[tid];
          --inflight;
          if (cqe.res < 0) {
            const int err = -cqe.res;
            if (err == EINTR || err == EAGAIN) {
              retry_q.push_back(tid);
              continue;
            }
            die("spill: io_uring write %u bytes at %zu of %s: %s", c.len, c.off, path_.c_str(), std::strerror(err));
          }
          if (cqe.res == 0) die("spill: io_uring write %u bytes at %zu of %s: zero bytes written", c.len, c.off, path_.c_str());
          const unsigned wrote = (unsigned)cqe.res;
          rem_bytes[c.owner] -= wrote;
          if (wrote < c.len) {
            c.ptr += wrote;
            c.off += wrote;
            c.len -= wrote;
            retry_q.push_back(tid);
            continue;
          }
          c.active = false;
          if (rem_bytes[c.owner] == 0) {
            const int k = c.owner;
            job_done[k] = true;
            ++total_done;
            {
              std::lock_guard<std::mutex> l(mu_);
              stage_pool_.give_off(batch[k].at, batch[k].n);
              notify = true;  // staging space was freed: wake write() even if k > head_done
              // Buffered fallback: do not publish the final job of the batch until fdatasync and
              // fadvise(DONTNEED) have run below, so wait(seq) implies zero page-cache residency.
              const size_t limit = (!direct_ && total_done == nj) ? nj - 1 : nj;
              while (head_done < limit && job_done[head_done]) {
                q_.pop_front();
                done_ = batch[head_done].seq;
                ++head_done;
                notify = true;
              }
            }
          }
        }
        if (ready) wuring->cq_advance(ready);
        if (notify) cv_.notify_all();
      }
      if (!direct_) {
        if (fdatasync(fd_) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
        posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        {
          std::lock_guard<std::mutex> l(mu_);
          while (head_done < nj && job_done[head_done]) {
            q_.pop_front();
            done_ = batch[head_done].seq;
            ++head_done;
          }
        }
        cv_.notify_all();
      }
      const Job& last = batch.back();
      if (last.last) {
        float sum_ms = 0, copy_ms = 0;
        if (last.pre) CUDA_CHECK(cudaEventElapsedTime(&sum_ms, last.pre, last.start));
        CUDA_CHECK(cudaEventElapsedTime(&copy_ms, last.start, last.ev));
        const double w = now_s() - t_landed;
        std::printf("spill: %.1f MiB to staging in %.2f ms on the stream (%.1f GB/s; checksums before it %.2f ms), "
                    "then to the file in %.1f ms (%.2f GB/s, io_uring qd=%d)\n",
                    last.batch / 1048576.0, copy_ms, last.batch / std::max(1e-6, (double)copy_ms) / 1e6, sum_ms,
                    1e3 * w, last.batch / std::max(1e-9, w) / 1e9, max_qd);
        for (cudaEvent_t e : {last.pre, last.start, last.ev})
          if (e) CUDA_CHECK(cudaEventDestroy(e));
        waited = nullptr;
      }
    } else {
      const Job& j = batch.front();
      io_all(true, fd_, stage_ + j.at, j.n, j.off, path_);
      if (!direct_ && j.last) {
        if (fdatasync(fd_) != 0) die("spill: fdatasync %s: %s", path_.c_str(), std::strerror(errno));
        posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
      }
      if (j.last) {
        float sum_ms = 0, copy_ms = 0;
        if (j.pre) CUDA_CHECK(cudaEventElapsedTime(&sum_ms, j.pre, j.start));
        CUDA_CHECK(cudaEventElapsedTime(&copy_ms, j.start, j.ev));
        const double w = now_s() - t_landed;
        std::printf("spill: %.1f MiB to staging in %.2f ms on the stream (%.1f GB/s; checksums before it %.2f ms), "
                    "then to the file in %.1f ms (%.2f GB/s)\n",
                    j.batch / 1048576.0, copy_ms, j.batch / std::max(1e-6, (double)copy_ms) / 1e6, sum_ms, 1e3 * w,
                    j.batch / std::max(1e-9, w) / 1e9);
        for (cudaEvent_t e : {j.pre, j.start, j.ev})
          if (e) CUDA_CHECK(cudaEventDestroy(e));
        waited = nullptr;
      }
      {
        std::lock_guard<std::mutex> l(mu_);
        q_.pop_front();
        stage_pool_.give_off(j.at, j.n);
        done_ = j.seq;
      }
      cv_.notify_all();
    }
  }
}

}  // namespace model::detail
