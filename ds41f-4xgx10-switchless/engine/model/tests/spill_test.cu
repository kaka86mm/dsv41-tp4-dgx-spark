// Standalone correctness + throughput benchmark for SpillFile (io_uring vs pwrite/pread) on real NVMe.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <unistd.h>

#include "common/check.h"
#include "model/spill.h"

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void fill_pattern(uint64_t* dst, size_t n_u64, uint64_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u64; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = seed ^ (i * 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    dst[i] = x ^ (x >> 27);
  }
}

__global__ void check_pattern(const uint64_t* src, size_t n_u64, uint64_t seed, unsigned long long* bad) {
  unsigned long long local = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u64; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = seed ^ (i * 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    if (src[i] != (x ^ (x >> 27))) ++local;
  }
  if (local) atomicAdd(bad, local);
}

void run_mode(const std::string& dir, int use_uring, int n_pages) {
  setenv("DSGB10_SPILL_URING", use_uring ? "1" : "0", 1);
  using namespace model::detail;
  constexpr size_t kBlock = kPageBytes;  // 3,645,440 B (~3.48 MiB)
  const size_t rblock = Pool::round(kBlock);
  const size_t total_bytes = (size_t)n_pages * rblock;
  const size_t file_bytes = std::max<size_t>(total_bytes + (64ull << 20), 512ull << 20);
  const std::string base = dir + "/spill_test_" + std::to_string(getpid()) + "_" + (use_uring ? "uring" : "sync");

  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));
  uint8_t *d_src = nullptr, *d_dst = nullptr;
  unsigned long long* d_bad = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, total_bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, total_bytes));
  CUDA_CHECK(cudaMalloc(&d_bad, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemsetAsync(d_dst, 0, total_bytes, st));
  CUDA_CHECK(cudaMemsetAsync(d_bad, 0, sizeof(unsigned long long), st));

  for (int i = 0; i < n_pages; ++i) {
    fill_pattern<<<64, 256, 0, st>>>(reinterpret_cast<uint64_t*>(d_src + (size_t)i * rblock), rblock / 8,
                                     0x123456789ABCDEF0ull + (uint64_t)i);
  }
  CUDA_CHECK(cudaStreamSynchronize(st));

  SpillFile sf(base, file_bytes, 512ull << 20, false);

  // Write benchmark (2 passes: warmup + timed)
  uint64_t seq = 0;
  double w_s = 0.0;
  for (int pass = 0; pass < 2; ++pass) {
    const double t0 = now_s();
    sf.begin(st);
    for (int i = 0; i < n_pages; ++i) seq = sf.write(d_src + (size_t)i * rblock, kBlock, (size_t)i * rblock, st);
    sf.flush(st);
    sf.wait(seq);
    const double t1 = now_s();
    if (pass == 1) w_s = t1 - t0;
  }

  // Read benchmark + full byte-exact verification
  const int step = n_pages <= 1 ? 1 : [&] {
    for (int st = 7;; ++st)
      if (std::gcd(st, n_pages) == 1) return st;
  }();
  std::vector<SpillFile::ReadReq> reqs(n_pages);
  for (int i = 0; i < n_pages; ++i) {
    // Interleave offsets slightly to mimic realistic multi-session fragmentation
    const int idx = (int)(((long long)i * step) % n_pages);
    reqs[i] = SpillFile::ReadReq{d_dst + (size_t)idx * rblock, kBlock, (size_t)idx * rblock};
  }
  const double rt0 = now_s();
  sf.read_batch(reqs.data(), reqs.size(), st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const double rt1 = now_s();

  for (int i = 0; i < n_pages; ++i) {
    check_pattern<<<64, 256, 0, st>>>(reinterpret_cast<const uint64_t*>(d_dst + (size_t)i * rblock), rblock / 8,
                                      0x123456789ABCDEF0ull + (uint64_t)i, d_bad);
  }
  unsigned long long bad = 0;
  CUDA_CHECK(cudaMemcpyAsync(&bad, d_bad, sizeof(bad), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::printf("RESULT mode=%s direct=%d uring=%d pages=%d total=%.1f MiB write=%.1f ms (%.2f GB/s) "
              "read=%.1f ms (%.2f GB/s) mismatches=%llu\n",
              use_uring ? "io_uring" : "pwrite/pread", sf.direct() ? 1 : 0, sf.using_uring() ? 1 : 0, n_pages,
              total_bytes / 1048576.0, w_s * 1e3, total_bytes / w_s / 1e9, (rt1 - rt0) * 1e3,
              total_bytes / (rt1 - rt0) / 1e9, bad);
  if (bad != 0) die("spill_test: %llu byte mismatches in mode=%s!", bad, use_uring ? "io_uring" : "pwrite/pread");

  CUDA_CHECK(cudaFree(d_bad));
  CUDA_CHECK(cudaFree(d_dst));
  CUDA_CHECK(cudaFree(d_src));
  CUDA_CHECK(cudaStreamDestroy(st));
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "/tmp";
  const int n_pages = argc > 2 ? std::atoi(argv[2]) : 64;
  run_mode(dir, 0, n_pages);
  run_mode(dir, 1, n_pages);
  std::printf("spill_test: PASS\n");
  return 0;
}
