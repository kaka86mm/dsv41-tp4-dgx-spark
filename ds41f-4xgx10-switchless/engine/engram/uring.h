// A minimal io_uring on raw syscalls (the boxes have the kernel UAPI header but no liburing).
// One thread owns a ring. SQEs are used in ring order, so the SQ index array is the identity.
#pragma once
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>

#include "common/check.h"

namespace engram {

class Uring {
 public:
  explicit Uring(unsigned entries, unsigned flags = 0) {
    if (!init(entries, flags, false)) die("io_uring_setup(%u): %s", entries, strerror(errno));
  }
  static std::unique_ptr<Uring> create_optional(unsigned entries, unsigned flags = 0) {
    std::unique_ptr<Uring> u(new Uring(NoDie{}));
    if (!u->init(entries, flags, true)) return nullptr;
    return u;
  }
  ~Uring() {
    if (sqes_) munmap(sqes_, sqes_sz_);
    if (cq_ptr_ && cq_ptr_ != sq_ptr_) munmap(cq_ptr_, cq_sz_);
    if (sq_ptr_) munmap(sq_ptr_, sq_sz_);
    if (fd_ >= 0) close(fd_);
  }
  Uring(const Uring&) = delete;
  Uring& operator=(const Uring&) = delete;

  unsigned sq_entries() const { return sq_entries_; }
  unsigned cq_entries() const { return cq_entries_; }
  unsigned sq_free() const { return sq_entries_ - (local_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE)); }
  bool sq_pending() const { return local_tail_ != __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE); }

  void register_files(const int* fds, unsigned n) {
    if (syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, fds, n) < 0)
      die("io_uring register files: %s", strerror(errno));
  }
  void register_buffers(const iovec* iov, unsigned n) {
    if (syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS, iov, n) < 0)
      die("io_uring register buffers: %s", strerror(errno));
  }
  // Non-fatal variants used by the bulk rings so a registry failure degrades to fewer rings.
  bool try_register_files(const int* fds, unsigned n) {
    return syscall(__NR_io_uring_register, fd_, IORING_REGISTER_FILES, fds, n) == 0;
  }
  bool try_register_buffers(const iovec* iovs, unsigned n) {
    return syscall(__NR_io_uring_register, fd_, IORING_REGISTER_BUFFERS, iovs, n) == 0;
  }

  // The next free SQE, zeroed, or nullptr when the ring is full.
  io_uring_sqe* sqe() {
    if (local_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE) >= sq_entries_) return nullptr;
    io_uring_sqe* s = &sqes_[local_tail_ & sq_mask_];
    local_tail_++;
    std::memset(s, 0, sizeof(*s));
    return s;
  }
  // A fixed-buffer, fixed-file read.
  void prep_read_fixed(io_uring_sqe* s, int file_index, void* buf, unsigned len, uint64_t off, unsigned buf_index,
                       uint64_t user_data) {
    s->opcode = IORING_OP_READ_FIXED;
    s->flags = IOSQE_FIXED_FILE;
    s->fd = file_index;
    s->addr = reinterpret_cast<uint64_t>(buf);
    s->len = len;
    s->off = off;
    s->buf_index = uint16_t(buf_index);
    s->user_data = user_data;
  }
  void prep_read(io_uring_sqe* s, int fd, void* buf, unsigned len, uint64_t off, uint64_t user_data) {
    s->opcode = IORING_OP_READ;
    s->fd = fd;
    s->addr = reinterpret_cast<uint64_t>(buf);
    s->len = len;
    s->off = off;
    s->user_data = user_data;
  }
  void prep_write(io_uring_sqe* s, int fd, const void* buf, unsigned len, uint64_t off, uint64_t user_data) {
    s->opcode = IORING_OP_WRITE;
    s->fd = fd;
    s->addr = reinterpret_cast<uint64_t>(buf);
    s->len = len;
    s->off = off;
    s->user_data = user_data;
  }

  // Publishes the queued SQEs and enters the kernel to submit them, optionally waiting for
  // `wait_nr` completions. Returns the number submitted.
  int submit(unsigned wait_nr = 0) {
    if (local_tail_ != published_) {
      __atomic_store_n(sq_tail_, local_tail_, __ATOMIC_RELEASE);
      published_ = local_tail_;
    }
    // The kernel may have consumed only part of the published SQEs (or refused the last enter
    // with EAGAIN/EBUSY), so submit everything still unconsumed in the shared SQ ring.
    const unsigned to_submit = local_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
    if (to_submit == 0 && !wait_nr) return 0;
    for (;;) {
      const long r = syscall(__NR_io_uring_enter, fd_, to_submit, wait_nr, wait_nr ? IORING_ENTER_GETEVENTS : 0,
                             nullptr, 0);
      if (r >= 0) return int(r);
      if (errno == EINTR) continue;
      if (errno == EAGAIN) return 0;  // completions pending; the caller reaps and retries
      if (errno == EBUSY) {
        if (!wait_nr) poll();  // flush kernel CQ overflow / task_work before returning
        return 0;
      }
      die("io_uring_enter: %s", strerror(errno));
    }
  }
  // Enters the kernel to run completion work without blocking.
  void poll() { syscall(__NR_io_uring_enter, fd_, 0, 0, IORING_ENTER_GETEVENTS, nullptr, 0); }

  unsigned cq_ready() const { return __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE) - *cq_head_; }
  const io_uring_cqe& cqe(unsigned i) const { return cqes_[(*cq_head_ + i) & cq_mask_]; }
  void cq_advance(unsigned n) { __atomic_store_n(cq_head_, *cq_head_ + n, __ATOMIC_RELEASE); }

 private:
  struct NoDie {};
  explicit Uring(NoDie) {}
  bool init(unsigned entries, unsigned flags, bool allow_fail) {
    io_uring_params p;
    std::memset(&p, 0, sizeof(p));
    p.flags = flags;
    fd_ = int(syscall(__NR_io_uring_setup, entries, &p));
    if (fd_ < 0) return false;
    sq_sz_ = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    cq_sz_ = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
    const bool single = p.features & IORING_FEAT_SINGLE_MMAP;
    if (single) sq_sz_ = cq_sz_ = sq_sz_ > cq_sz_ ? sq_sz_ : cq_sz_;
    sq_ptr_ = map(sq_sz_, IORING_OFF_SQ_RING, allow_fail);
    if (!sq_ptr_) return false;
    if (single) {
      cq_ptr_ = sq_ptr_;
    } else {
      cq_ptr_ = map(cq_sz_, IORING_OFF_CQ_RING, allow_fail);
      if (!cq_ptr_) return false;
    }
    sqes_sz_ = p.sq_entries * sizeof(io_uring_sqe);
    sqes_ = static_cast<io_uring_sqe*>(map(sqes_sz_, IORING_OFF_SQES, allow_fail));
    if (!sqes_) return false;
    auto* sq = static_cast<uint8_t*>(sq_ptr_);
    auto* cq = static_cast<uint8_t*>(cq_ptr_);
    sq_head_ = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
    sq_tail_ = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
    sq_mask_ = *reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
    sq_entries_ = p.sq_entries;
    auto* array = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
    for (unsigned i = 0; i < sq_entries_; i++) array[i] = i;
    cq_head_ = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
    cq_tail_ = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
    cq_mask_ = *reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
    cq_entries_ = p.cq_entries;
    cqes_ = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
    local_tail_ = published_ = *sq_tail_;
    return true;
  }
  void* map(size_t sz, uint64_t off, bool allow_fail) {
    void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd_, off);
    if (p == MAP_FAILED) {
      if (allow_fail) return nullptr;
      die("io_uring mmap: %s", strerror(errno));
    }
    return p;
  }

  int fd_ = -1;
  void *sq_ptr_ = nullptr, *cq_ptr_ = nullptr;
  size_t sq_sz_ = 0, cq_sz_ = 0, sqes_sz_ = 0;
  unsigned *sq_head_ = nullptr, *sq_tail_ = nullptr, *cq_head_ = nullptr, *cq_tail_ = nullptr;
  unsigned sq_mask_ = 0, cq_mask_ = 0, sq_entries_ = 0, cq_entries_ = 0;
  io_uring_sqe* sqes_ = nullptr;
  io_uring_cqe* cqes_ = nullptr;
  unsigned local_tail_ = 0, published_ = 0;
};

}  // namespace engram
