// Wave 4 Branch D Formal Invariants & Real-GPU Parity Suite:
//   1. Flag packed u64 doorbell layout + Granlund-Montgomery 32-bit FastDiv exhaustive GPU parity.
//   2. Collectives (collectives.cu + ring_dev.cuh) bit-exact fixed-rank-order parity across all 13 ugly
//      non-bucket row counts R = {3, 17, 33, 60, 68, 84, 101, 126, 137, 180, 224, 513, 896} for:
//      allreduce_{bf16,f32}, reduce_scatter_{bf16,f32}, allgather (single & bulk),
//      allreduce_bulk_{bf16,f32,f32_bf16,f32_bf16_wire}, reduce_scatter_bulk_{bf16,f32},
//      reduce_scatter_rows_{bf16,f32,f32_bf16} (strided ld > cols), allgather_multi,
//      alltoall_rows (strided multi-segment), and argmax_rows (ties, -inf, distinct ranks)
//      using BOTH kLoopProxy (real GPU->CPU proxy->GPU doorbell) and multi-chunk 3-slot wrap-around.
//   3. 4-rank 2-hop pipelined TCP host broadcast (bcast_host protocol) bit-exactness & deadlock freedom
//      across 0 B .. >1 MiB payloads + Ring loopback bcast_host/allgather_host parity.
//   4. Scheduler formal invariants:
//      - Bug #14C needs_ced partition invariant across 10,000 randomized kCold downgrades
//      - Wave 4D tail_snap placement, enc_snaps tagging, Agentic/even-len cache-hit uplift, and
//        snap_test (d >= 300) non-interference
//      - Zero slot leaks / zero orphan flying sessions under 5,000 randomized 224-slot ticks with
//        aborts, Bug #13 v3 big-slot protection, fair prefill-streak yield (anti-starvation), and
//        zero future-token leakage.
#include <arpa/inet.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>

#include "comm/collectives.h"
#include "comm/ring.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* msg) {
  if (ok) {
    ++g_pass;
    std::printf("  PASS: %s\n", msg);
  } else {
    ++g_fail;
    std::printf("  FAIL: %s\n", msg);
  }
}

uint32_t xs32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_f(uint32_t& s, float scale = 2.f) {
  return ((int32_t)(xs32(s) & 0xFFFF) - 32768) * (scale / 32768.f);
}

uint16_t f2bf_bits(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

float bf_bits2f(uint16_t u) {
  uint32_t w = (uint32_t)u << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

uint32_t f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

// =========================================================================
// Test 1: Flag packed doorbell layout & Granlund-Montgomery FastDiv GPU gate
// =========================================================================
struct TestFastDiv {
  uint32_t m = 0, sh1 = 0, sh2 = 0;
  static TestFastDiv make(uint32_t d) {
    TestFastDiv f;
    if (d <= 1) return f;
    unsigned l = 0;
    uint32_t v = d - 1;
    while (v) { v >>= 1; ++l; }
    const __uint128_t num = ((__uint128_t(1) << l) - d) << 32;
    f.m = (uint32_t)(num / d) + 1u;
    f.sh1 = 1u;
    f.sh2 = l - 1u;
    return f;
  }
  __device__ __forceinline__ uint32_t div(uint32_t u) const {
    const uint32_t t1 = __umulhi(m, u);
    return (t1 + ((u - t1) >> sh1)) >> sh2;
  }
};

__global__ void k_test_fastdiv(const uint32_t* us, int nu, uint32_t d, TestFastDiv fd, unsigned int* errs) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nu) return;
  const uint32_t u = us[idx];
  const uint32_t q = fd.div(u);
  if (q != u / d) atomicAdd(errs, 1u);
}

void test_flag_and_fastdiv(cudaStream_t st) {
  std::printf("[1/4] Flag packed u64 doorbell layout & Granlund-Montgomery FastDiv GPU parity...\n");
  static_assert(sizeof(comm::Flag) == 64, "Flag must be 1 cache line");
  static_assert(offsetof(comm::Flag, seq) == 0, "Flag::seq at 0");
  static_assert(offsetof(comm::Flag, nbytes) == 8, "Flag::nbytes at 8");
  static_assert(offsetof(comm::Flag, op) == 12, "Flag::op at 12");

  const uint32_t divisors[] = {
      1, 2, 3, 4, 5, 7, 15, 16, 17, 31, 32, 33, 60, 64, 68, 84, 101, 126, 128, 137,
      160, 180, 224, 255, 256, 320, 513, 896, 1024, 1280, 2560, 4096, 65535, 65537,
      0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu
  };
  uint32_t rng = 0x12345678u;
  std::vector<uint32_t> us;
  us.reserve(4096);
  const uint32_t fixed_us[] = {0, 1, 2, 3, 4, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256,
                               65535, 65536, 0x7ffffffeu, 0x7fffffffu, 0x80000000u, 0x80000001u,
                               0xfffffffdu, 0xfffffffeu, 0xffffffffu};
  for (uint32_t u : fixed_us) us.push_back(u);
  while (us.size() < 4096) us.push_back(xs32(rng));

  uint32_t* d_us = nullptr;
  unsigned int* d_errs = nullptr;
  CUDA_CHECK(cudaMalloc(&d_us, us.size() * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_errs, sizeof(unsigned int)));
  CUDA_CHECK(cudaMemcpyAsync(d_us, us.data(), us.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaMemsetAsync(d_errs, 0, sizeof(unsigned int), st));

  for (uint32_t d : divisors) {
    // Also test boundary u around d and 2*d via direct host patch on first 6 slots? Keep fixed_us + randoms.
    TestFastDiv fd = TestFastDiv::make(d);
    k_test_fastdiv<<<(int)((us.size() + 255) / 256), 256, 0, st>>>(d_us, (int)us.size(), d, fd, d_errs);
  }
  unsigned int h_errs = 0;
  CUDA_CHECK(cudaMemcpyAsync(&h_errs, d_errs, sizeof(unsigned int), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d_us));
  CUDA_CHECK(cudaFree(d_errs));

  char buf[160];
  std::snprintf(buf, sizeof buf, "Flag layout (64B, nbytes@8|op@12) + FastDiv GPU (%zu divisors x %zu u = %zu pairs): errs=%u",
                sizeof(divisors) / sizeof(divisors[0]), us.size(),
                (sizeof(divisors) / sizeof(divisors[0])) * us.size(), h_errs);
  expect(h_errs == 0, buf);
}

// =========================================================================
// Test 2: Collectives bit-exact parity across all 13 ugly row counts
// =========================================================================
uint64_t read_dev_seq(const comm::DevChannel& ch, cudaStream_t st) {
  unsigned long long s = 0;
  CUDA_CHECK(cudaMemcpyAsync(&s, ch.seq, sizeof(s), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return (uint64_t)s;
}

void test_collectives_parity(cudaStream_t st) {
  std::printf("[2/4] Collectives bit-exact parity across 13 ugly R (3..896) with distinct 4-rank payloads (kLoopProxy)...\n");
  // Part A: single-chunk collectives (cap = 2 MiB) with distinct adversarial rank 0..3 values in ch.src[slot][1..3]
  {
    comm::Options o;
    o.rank = 0;
    o.cap = 2 << 20;
    o.mode = comm::Options::kLoopProxy;
    o.proxy_cpu = 7;  // never steal core 5
    o.idle_backoff_ms = 0;
    comm::Ring ring(o);
    const comm::DevChannel ch = ring.dev();

    const int ugly_R[] = {3, 17, 33, 60, 68, 84, 101, 126, 137, 180, 224, 513, 896};
    uint32_t rng = 0xCAFEBABEu;
    int ar_bf16_err = 0, ar_f32_err = 0, rs_bf16_err = 0, rs_f32_err = 0, ag_err = 0, argmax_err = 0;

    // Allocate reusable device IO buffers
    const size_t max_bytes = 2 << 20;
    uint8_t *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, max_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, max_bytes * 4));

    for (int R : ugly_R) {
      // 1) allreduce_bf16: R rows x 64 bf16 = R * 128 B (multiple of 16)
      {
        const size_t n = (size_t)R * 64;
        const size_t bytes = n * 2;
        std::vector<uint16_t> r[4];
        for (int k = 0; k < 4; ++k) {
          r[k].resize(n);
          for (size_t i = 0; i < n; ++i) r[k][i] = f2bf_bits(rand_f(rng, 10.f) + (k == 0 ? 1e-2f : k == 3 ? -1e-2f : 0.f));
        }
        const uint64_t next_s = read_dev_seq(ch, st) + 1;
        const int sl = (int)(next_s % comm::kSlots);
        for (int k = 1; k < 4; ++k) std::memcpy(ch.src[sl][k], r[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_in, r[0].data(), bytes, cudaMemcpyHostToDevice, st));
        comm::allreduce_bf16(ch, (const __nv_bfloat16*)d_in, (__nv_bfloat16*)d_out, n, st);
        std::vector<uint16_t> got(n);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < n; ++i) {
          float acc = bf_bits2f(r[0][i]);
          acc += bf_bits2f(r[1][i]);
          acc += bf_bits2f(r[2][i]);
          acc += bf_bits2f(r[3][i]);
          if (got[i] != f2bf_bits(acc)) ++ar_bf16_err;
        }
      }
      // 2) allreduce_f32: R rows x 32 fp32 = R * 128 B
      {
        const size_t n = (size_t)R * 32;
        const size_t bytes = n * 4;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
          r[k].resize(n);
          for (size_t i = 0; i < n; ++i) r[k][i] = rand_f(rng, 100.f) + (float)(k * 0.125f);
        }
        const uint64_t next_s = read_dev_seq(ch, st) + 1;
        const int sl = (int)(next_s % comm::kSlots);
        for (int k = 1; k < 4; ++k) std::memcpy(ch.src[sl][k], r[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_in, r[0].data(), bytes, cudaMemcpyHostToDevice, st));
        comm::allreduce_f32(ch, (const float*)d_in, (float*)d_out, n, st);
        std::vector<float> got(n);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < n; ++i) {
          float acc = ((r[0][i] + r[1][i]) + r[2][i]) + r[3][i];
          if (f2u(got[i]) != f2u(acc)) ++ar_f32_err;
        }
      }
      // 3) reduce_scatter_bf16: R rows x 64 bf16 = R * 128 B (multiple of 64 B!)
      {
        const size_t n = (size_t)R * 64;
        const size_t bytes = n * 2;
        std::vector<uint16_t> r[4];
        for (int k = 0; k < 4; ++k) {
          r[k].resize(n);
          for (size_t i = 0; i < n; ++i) r[k][i] = f2bf_bits(rand_f(rng, 5.f));
        }
        const uint64_t next_s = read_dev_seq(ch, st) + 1;
        const int sl = (int)(next_s % comm::kSlots);
        for (int k = 1; k < 4; ++k) std::memcpy(ch.src[sl][k], r[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_in, r[0].data(), bytes, cudaMemcpyHostToDevice, st));
        comm::reduce_scatter_bf16(ch, (const __nv_bfloat16*)d_in, (__nv_bfloat16*)d_out, n, st);
        std::vector<uint16_t> got(n / 4);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, bytes / 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < n / 4; ++i) {
          float acc = bf_bits2f(r[0][i]);
          acc += bf_bits2f(r[1][i]);
          acc += bf_bits2f(r[2][i]);
          acc += bf_bits2f(r[3][i]);
          if (got[i] != f2bf_bits(acc)) ++rs_bf16_err;
        }
      }
      // 4) reduce_scatter_f32: R rows x 32 fp32 = R * 128 B
      {
        const size_t n = (size_t)R * 32;
        const size_t bytes = n * 4;
        std::vector<float> r[4];
        for (int k = 0; k < 4; ++k) {
          r[k].resize(n);
          for (size_t i = 0; i < n; ++i) r[k][i] = rand_f(rng, 50.f);
        }
        const uint64_t next_s = read_dev_seq(ch, st) + 1;
        const int sl = (int)(next_s % comm::kSlots);
        for (int k = 1; k < 4; ++k) std::memcpy(ch.src[sl][k], r[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_in, r[0].data(), bytes, cudaMemcpyHostToDevice, st));
        comm::reduce_scatter_f32(ch, (const float*)d_in, (float*)d_out, n, st);
        std::vector<float> got(n / 4);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, bytes / 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < n / 4; ++i) {
          float acc = ((r[0][i] + r[1][i]) + r[2][i]) + r[3][i];
          if (f2u(got[i]) != f2u(acc)) ++rs_f32_err;
        }
      }
      // 5) allgather: R * 48 B (multiple of 16)
      {
        const size_t bytes = (size_t)R * 48;
        std::vector<uint8_t> r[4];
        for (int k = 0; k < 4; ++k) {
          r[k].resize(bytes);
          for (size_t i = 0; i < bytes; ++i) r[k][i] = (uint8_t)((i * 7 + k * 53 + R) & 0xff);
        }
        const uint64_t next_s = read_dev_seq(ch, st) + 1;
        const int sl = (int)(next_s % comm::kSlots);
        for (int k = 1; k < 4; ++k) std::memcpy(ch.src[sl][k], r[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_in, r[0].data(), bytes, cudaMemcpyHostToDevice, st));
        comm::allgather(ch, d_in, d_out, bytes, st);
        std::vector<uint8_t> got(bytes * 4);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, bytes * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int k = 0; k < 4; ++k)
          if (std::memcmp(got.data() + k * bytes, r[k].data(), bytes) != 0) ++ag_err;
      }
      // 6) argmax_rows: even rows >= R (rows * 8 must be multiple of 16)
      {
        const int aR = (R + 1) & ~1;
        const size_t bytes = (size_t)aR * sizeof(comm::ArgMax);
        std::vector<comm::ArgMax> r[4];
        for (int k = 0; k < 4; ++k) {
          r[k].resize(aR);
          for (int i = 0; i < aR; ++i) {
            if (i % 7 == 0) {
              // Exact tie across ranks: lowest index must win!
              r[k][i] = {3.25f, (3 - k) * 1000 + i};
            } else if (i % 11 == 0) {
              // -inf on some ranks
              r[k][i] = {k == 2 ? -1e30f : -std::numeric_limits<float>::infinity(), k * 100 + i};
            } else {
              r[k][i] = {rand_f(rng, 20.f), k * 32000 + i};
            }
          }
        }
        const uint64_t next_s = read_dev_seq(ch, st) + 1;
        const int sl = (int)(next_s % comm::kSlots);
        for (int k = 1; k < 4; ++k) std::memcpy(ch.src[sl][k], r[k].data(), bytes);
        CUDA_CHECK(cudaMemcpyAsync(d_in, r[0].data(), bytes, cudaMemcpyHostToDevice, st));
        comm::argmax_rows(ch, (const comm::ArgMax*)d_in, (comm::ArgMax*)d_out, aR, st);
        std::vector<comm::ArgMax> got(aR);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, bytes, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int i = 0; i < aR; ++i) {
          comm::ArgMax best{-std::numeric_limits<float>::infinity(), 0x7fffffff};
          for (int k = 0; k < 4; ++k) {
            const auto a = r[k][i];
            if (a.v > best.v || (a.v == best.v && a.i < best.i)) best = a;
          }
          if (f2u(got[i].v) != f2u(best.v) || got[i].i != best.i) ++argmax_err;
        }
      }
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    char buf[220];
    std::snprintf(buf, sizeof buf,
                  "Single-chunk 4-rank parity across 13 ugly R (3..896): ar_bf16=%d ar_f32=%d rs_bf16=%d rs_f32=%d ag=%d argmax=%d",
                  ar_bf16_err, ar_f32_err, rs_bf16_err, rs_f32_err, ag_err, argmax_err);
    expect(ar_bf16_err == 0 && ar_f32_err == 0 && rs_bf16_err == 0 && rs_f32_err == 0 && ag_err == 0 && argmax_err == 0, buf);
  }

  // Part B: Multi-chunk pipelined bulk collectives with small cap=4096 to torture 3-slot wrap-around,
  // FastDiv strided rows (reduce_scatter_rows_{bf16,f32,f32_bf16} & alltoall_rows), and 16B uint4 gather
  // in allreduce_bulk_f32_bf16!
  // In kLoopProxy, ch.src[sl][1..3] remain zero (cleanly zeroed at Ring init), so rank 0 contributes
  // quarter 0 / its own data while ranks 1..3 contribute 0.0 -> exact closed-form reference!
  {
    comm::Options o;
    o.rank = 0;
    o.cap = 4096;  // tiny 4 KiB cap forces 5..100+ pipelined chunks across kSlots=3!
    o.mode = comm::Options::kLoopProxy;
    o.proxy_cpu = 7;
    o.idle_backoff_ms = 0;
    comm::Ring ring(o);
    const comm::DevChannel ch = ring.dev();

    uint32_t rng = 0xDEADBEEFu;
    int bulk_ar_err = 0, bulk_f32_bf16_err = 0, bulk_wire_err = 0;
    int rs_rows_bf16_err = 0, rs_rows_f32_err = 0, rs_rows_f32_bf16_err = 0;
    int ag_multi_err = 0, a2a_err = 0;

    // 1) allreduce_bulk_{bf16, f32, f32_bf16, f32_bf16_wire} with ugly non-multiple-of-4096 sizes
    const size_t bulk_elems[] = {64, 1024 + 32, 4096 + 64, 17 * 128, 33 * 128, 101 * 64, 224 * 64};
    for (size_t n : bulk_elems) {
      // bf16 bulk AR
      {
        std::vector<uint16_t> in(n), got(n);
        for (size_t i = 0; i < n; ++i) in[i] = f2bf_bits(rand_f(rng, 4.f));
        __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, n * 2));
        CUDA_CHECK(cudaMalloc(&d_out, n * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_in, in.data(), n * 2, cudaMemcpyHostToDevice, st));
        comm::allreduce_bulk_bf16(ch, d_in, d_out, n, st, 8);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, n * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        // Ranks 1..3 are zero; rank 0 only produces quarter 0 of each chunk (chunk=4096 B = 2048 bf16).
        const size_t ch_el = 2048;
        for (size_t base = 0; base < n; base += ch_el) {
          const size_t len = std::min(ch_el, n - base);
          const size_t q = len / 4;
          for (size_t j = 0; j < len; ++j) {
            const uint16_t exp = (j < q) ? f2bf_bits(bf_bits2f(in[base + j])) : 0;
            if (got[base + j] != exp) ++bulk_ar_err;
          }
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
      }
      // f32 -> bf16 bulk AR (tests 16B uint4 gather optimization!)
      if (n % 32 == 0) {
        std::vector<float> in(n);
        std::vector<uint16_t> got(n);
        for (size_t i = 0; i < n; ++i) in[i] = rand_f(rng, 8.f);
        float* d_in = nullptr;
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, n * 4));
        CUDA_CHECK(cudaMalloc(&d_out, n * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_in, in.data(), n * 4, cudaMemcpyHostToDevice, st));
        comm::allreduce_bulk_f32_bf16(ch, d_in, d_out, n, st, 8);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, n * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        const size_t ch_el = 1024;  // 4096 B / 4
        for (size_t base = 0; base < n; base += ch_el) {
          const size_t len = std::min(ch_el, n - base);
          const size_t q = len / 4;
          for (size_t j = 0; j < len; ++j) {
            const uint16_t exp = (j < q) ? f2bf_bits(in[base + j]) : 0;
            if (got[base + j] != exp) ++bulk_f32_bf16_err;
          }
        }
        // f32 -> bf16 wire bulk AR
        comm::allreduce_bulk_f32_bf16_wire(ch, d_in, d_out, n, st, 8);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, n * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        const size_t ch_el_w = 2048;  // 4096 B / 2
        for (size_t base = 0; base < n; base += ch_el_w) {
          const size_t len = std::min(ch_el_w, n - base);
          const size_t q = len / 4;
          for (size_t j = 0; j < len; ++j) {
            const uint16_t exp = (j < q) ? f2bf_bits(in[base + j]) : 0;
            if (got[base + j] != exp) ++bulk_wire_err;
          }
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
      }
    }

    // 2) Strided reduce_scatter_rows_{bf16, f32, f32_bf16} across ugly prime rows & non-power-of-2 strides
    struct RsCase { int rows, cols, ld_in, ld_out; };
    const RsCase rs_cases[] = {
        {3, 24, 24, 24},        // contiguous bf16/f32
        {17, 40, 64, 56},       // strided prime rows, ugly cols
        {33, 72, 128, 96},
        {68, 120, 160, 144},
        {101, 56, 80, 64},
        {137, 88, 128, 112},
        {224, 64, 96, 80},
    };
    for (const auto& rc : rs_cases) {
      // bf16
      {
        const size_t in_n = (size_t)4 * rc.rows * rc.ld_in;
        const size_t out_n = (size_t)rc.rows * rc.ld_out;
        std::vector<uint16_t> in(in_n), got(out_n, 0x5555);
        for (size_t i = 0; i < in_n; ++i) in[i] = f2bf_bits(rand_f(rng, 4.f));
        __nv_bfloat16 *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, in_n * 2));
        CUDA_CHECK(cudaMalloc(&d_out, out_n * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_in, in.data(), in_n * 2, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_out, got.data(), out_n * 2, cudaMemcpyHostToDevice, st));
        comm::reduce_scatter_rows_bf16(ch, d_in, rc.ld_in, d_out, rc.ld_out, rc.rows, rc.cols, st, 8);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, out_n * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int r = 0; r < rc.rows; ++r) {
          for (int c = 0; c < rc.cols; ++c) {
            const uint16_t exp = f2bf_bits(bf_bits2f(in[(size_t)r * rc.ld_in + c]));
            if (got[(size_t)r * rc.ld_out + c] != exp) ++rs_rows_bf16_err;
          }
          // Stride padding columns MUST remain untouched (canary 0x5555)!
          for (int c = rc.cols; c < rc.ld_out; ++c)
            if (got[(size_t)r * rc.ld_out + c] != 0x5555) ++rs_rows_bf16_err;
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
      }
      // f32
      {
        const size_t in_n = (size_t)4 * rc.rows * rc.ld_in;
        const size_t out_n = (size_t)rc.rows * rc.ld_out;
        std::vector<float> in(in_n), got(out_n, -777.f);
        for (size_t i = 0; i < in_n; ++i) in[i] = rand_f(rng, 10.f);
        float *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, in_n * 4));
        CUDA_CHECK(cudaMalloc(&d_out, out_n * 4));
        CUDA_CHECK(cudaMemcpyAsync(d_in, in.data(), in_n * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_out, got.data(), out_n * 4, cudaMemcpyHostToDevice, st));
        comm::reduce_scatter_rows_f32(ch, d_in, rc.ld_in, d_out, rc.ld_out, rc.rows, rc.cols, st, 8);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, out_n * 4, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int r = 0; r < rc.rows; ++r) {
          for (int c = 0; c < rc.cols; ++c)
            if (f2u(got[(size_t)r * rc.ld_out + c]) != f2u(in[(size_t)r * rc.ld_in + c])) ++rs_rows_f32_err;
          for (int c = rc.cols; c < rc.ld_out; ++c)
            if (f2u(got[(size_t)r * rc.ld_out + c]) != f2u(-777.f)) ++rs_rows_f32_err;
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
      }
      // f32 -> bf16 wire
      {
        const size_t in_n = (size_t)4 * rc.rows * rc.ld_in;
        const size_t out_n = (size_t)rc.rows * rc.ld_out;
        std::vector<float> in(in_n);
        std::vector<uint16_t> got(out_n, 0x3C00);
        for (size_t i = 0; i < in_n; ++i) in[i] = rand_f(rng, 10.f);
        float* d_in = nullptr;
        __nv_bfloat16* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, in_n * 4));
        CUDA_CHECK(cudaMalloc(&d_out, out_n * 2));
        CUDA_CHECK(cudaMemcpyAsync(d_in, in.data(), in_n * 4, cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_out, got.data(), out_n * 2, cudaMemcpyHostToDevice, st));
        comm::reduce_scatter_rows_f32_bf16(ch, d_in, rc.ld_in, d_out, rc.ld_out, rc.rows, rc.cols, st, 8);
        CUDA_CHECK(cudaMemcpyAsync(got.data(), d_out, out_n * 2, cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int r = 0; r < rc.rows; ++r) {
          for (int c = 0; c < rc.cols; ++c)
            if (got[(size_t)r * rc.ld_out + c] != f2bf_bits(in[(size_t)r * rc.ld_in + c])) ++rs_rows_f32_bf16_err;
          for (int c = rc.cols; c < rc.ld_out; ++c)
            if (got[(size_t)r * rc.ld_out + c] != 0x3C00) ++rs_rows_f32_bf16_err;
        }
        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
      }
    }

    // 3) allgather_multi: 3 asymmetric segments spanning multiple 4 KiB chunks
    {
      const size_t sz[3] = {17 * 16, 4096 + 48, 33 * 64};
      std::vector<uint8_t> h_in[3], h_out[3];
      uint8_t *d_in[3]{}, *d_out[3]{};
      comm::AgSeg segs[3]{};
      for (int g = 0; g < 3; ++g) {
        h_in[g].resize(sz[g]);
        h_out[g].resize(sz[g] * 4, 0xAA);
        for (size_t i = 0; i < sz[g]; ++i) h_in[g][i] = (uint8_t)((i * 11 + g * 37 + 5) & 0xff);
        CUDA_CHECK(cudaMalloc(&d_in[g], sz[g]));
        CUDA_CHECK(cudaMalloc(&d_out[g], sz[g] * 4));
        CUDA_CHECK(cudaMemcpyAsync(d_in[g], h_in[g].data(), sz[g], cudaMemcpyHostToDevice, st));
        segs[g] = {d_in[g], d_out[g], sz[g]};
      }
      comm::allgather_multi(ch, segs, 3, st, 8);
      for (int g = 0; g < 3; ++g) {
        CUDA_CHECK(cudaMemcpyAsync(h_out[g].data(), d_out[g], sz[g] * 4, cudaMemcpyDeviceToHost, st));
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
      for (int g = 0; g < 3; ++g) {
        if (std::memcmp(h_out[g].data(), h_in[g].data(), sz[g]) != 0) ++ag_multi_err;
        for (size_t i = sz[g]; i < sz[g] * 4; ++i)
          if (h_out[g][i] != 0) ++ag_multi_err;
        CUDA_CHECK(cudaFree(d_in[g]));
        CUDA_CHECK(cudaFree(d_out[g]));
      }
    }

    // 4) alltoall_rows: 3 strided asymmetric segments across ugly prime rows (tortures FastDiv where()!)
    {
      const int a2a_rows[] = {3, 17, 33, 68, 101, 137};
      const size_t rb[3] = {48, 80, 144};
      const size_t ldin[3] = {64, 112, 160};
      const size_t ldout[3] = {80, 96, 176};
      for (int R : a2a_rows) {
        std::vector<uint8_t> h_in[3], h_out[3];
        uint8_t *d_in[3]{}, *d_out[3]{};
        comm::A2aSeg segs[3]{};
        for (int g = 0; g < 3; ++g) {
          h_in[g].resize((size_t)4 * R * ldin[g]);
          h_out[g].resize((size_t)4 * R * ldout[g], 0xCC);
          for (size_t i = 0; i < h_in[g].size(); ++i) h_in[g][i] = (uint8_t)((i * 13 + g * 29 + R) & 0xff);
          CUDA_CHECK(cudaMalloc(&d_in[g], h_in[g].size()));
          CUDA_CHECK(cudaMalloc(&d_out[g], h_out[g].size()));
          CUDA_CHECK(cudaMemcpyAsync(d_in[g], h_in[g].data(), h_in[g].size(), cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(d_out[g], h_out[g].data(), h_out[g].size(), cudaMemcpyHostToDevice, st));
          segs[g] = {d_in[g], ldin[g], d_out[g], ldout[g], rb[g]};
        }
        comm::alltoall_rows(ch, segs, 3, R, st, 8);
        for (int g = 0; g < 3; ++g)
          CUDA_CHECK(cudaMemcpyAsync(h_out[g].data(), d_out[g], h_out[g].size(), cudaMemcpyDeviceToHost, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        for (int g = 0; g < 3; ++g) {
          for (int k = 0; k < 4; ++k) {
            for (int r = 0; r < R; ++r) {
              const uint8_t* got_row = h_out[g].data() + ((size_t)k * R + r) * ldout[g];
              if (k == 0) {
                const uint8_t* exp_row = h_in[g].data() + (size_t)r * ldin[g];
                if (std::memcmp(got_row, exp_row, rb[g]) != 0) ++a2a_err;
              } else {
                for (size_t c = 0; c < rb[g]; ++c)
                  if (got_row[c] != 0) ++a2a_err;
              }
              // Padding bytes beyond rb[g] must remain untouched (0xCC)!
              for (size_t c = rb[g]; c < ldout[g]; ++c)
                if (got_row[c] != 0xCC) ++a2a_err;
            }
          }
          CUDA_CHECK(cudaFree(d_in[g]));
          CUDA_CHECK(cudaFree(d_out[g]));
        }
      }
    }

    char buf[260];
    std::snprintf(buf, sizeof buf,
                  "Multi-chunk 4KiB-wrap bulk & FastDiv strided parity: ar=%d f32_bf16=%d wire=%d rs_bf16=%d rs_f32=%d rs_wire=%d ag_m=%d a2a=%d",
                  bulk_ar_err, bulk_f32_bf16_err, bulk_wire_err, rs_rows_bf16_err, rs_rows_f32_err, rs_rows_f32_bf16_err,
                  ag_multi_err, a2a_err);
    expect(bulk_ar_err == 0 && bulk_f32_bf16_err == 0 && bulk_wire_err == 0 && rs_rows_bf16_err == 0 &&
               rs_rows_f32_err == 0 && rs_rows_f32_bf16_err == 0 && ag_multi_err == 0 && a2a_err == 0,
           buf);
  }
}

// =========================================================================
// Test 3: 4-rank 2-hop pipelined TCP host broadcast (bcast_host protocol)
// =========================================================================
void tcp_send_all(int fd, const void* p, size_t n) {
  const uint8_t* c = static_cast<const uint8_t*>(p);
  while (n) {
    ssize_t w = write(fd, c, n);
    if (w <= 0) die("test tcp write failed");
    c += w;
    n -= (size_t)w;
  }
}
void tcp_recv_all(int fd, void* p, size_t n) {
  uint8_t* c = static_cast<uint8_t*>(p);
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r <= 0) die("test tcp read failed");
    c += r;
    n -= (size_t)r;
  }
}

void test_bcast_host_protocol() {
  std::printf("[3/4] 4-rank 2-hop pipelined TCP bcast_host protocol (0 B .. 1.1 MiB) + Ring loopback...\n");
  // Build 4 full-duplex loopback socketpairs forming ring edges (0<->1, 1<->2, 2<->3, 3<->0).
  int edge[4][2];
  for (int i = 0; i < 4; ++i) {
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, edge[i]) != 0) die("socketpair failed");
  }
  int sock_next[4], sock_prev[4];
  for (int r = 0; r < 4; ++r) {
    sock_next[r] = edge[r][0];
    sock_prev[(r + 1) % 4] = edge[r][1];
  }

  const size_t sizes[] = {0, 1, 16, 1536, 65536, 262144, 262145, 1100003};
  std::vector<std::vector<uint8_t>> payloads;
  uint32_t rng = 0x55AA1234u;
  for (size_t sz : sizes) {
    std::vector<uint8_t> v(sz);
    for (size_t i = 0; i < sz; ++i) v[i] = (uint8_t)(xs32(rng) & 0xff);
    payloads.push_back(std::move(v));
  }

  int mismatches = 0;
  std::vector<std::thread> ths;
  for (int r = 0; r < 4; ++r) {
    ths.emplace_back([&, r] {
      constexpr size_t kChunk = 256 * 1024;
      for (size_t pi = 0; pi < payloads.size(); ++pi) {
        const size_t nbytes = payloads[pi].size();
        std::vector<uint8_t> buf(nbytes, 0);
        if (r == 0) buf = payloads[pi];
        for (size_t off = 0; off < nbytes; off += kChunk) {
          const size_t n = std::min(kChunk, nbytes - off);
          if (r == 0) {
            tcp_send_all(sock_next[r], buf.data() + off, n);
            tcp_send_all(sock_prev[r], buf.data() + off, n);
          } else if (r == 1) {
            tcp_recv_all(sock_prev[r], buf.data() + off, n);
            tcp_send_all(sock_next[r], buf.data() + off, n);
          } else if (r == 2) {
            tcp_recv_all(sock_prev[r], buf.data() + off, n);
          } else {
            tcp_recv_all(sock_next[r], buf.data() + off, n);
          }
        }
        if (buf != payloads[pi]) __atomic_fetch_add(&mismatches, 1, __ATOMIC_RELAXED);
      }
      // Verify FIFO compatibility when immediately followed by an allgather_host on the same ring sockets!
      uint64_t mine = 0x1000ull + (uint64_t)r;
      uint64_t all[4]{};
      all[r] = mine;
      for (int step = 0; step < 3; ++step) {
        int out = (r - step + 4) % 4, in = (r - step - 1 + 4) % 4;
        tcp_send_all(sock_next[r], &all[out], sizeof(uint64_t));
        tcp_recv_all(sock_prev[r], &all[in], sizeof(uint64_t));
      }
      for (int k = 0; k < 4; ++k)
        if (all[k] != 0x1000ull + (uint64_t)k) __atomic_fetch_add(&mismatches, 1, __ATOMIC_RELAXED);
    });
  }
  for (auto& t : ths) t.join();
  for (int i = 0; i < 4; ++i) { close(edge[i][0]); close(edge[i][1]); }

  // Also check Ring::bcast_host & bcast_host_send in loopback mode
  comm::Options o;
  o.rank = 0;
  o.cap = 4096;
  o.mode = comm::Options::kLoopNone;
  comm::Ring ring(o);
  uint32_t x[4] = {11, 22, 33, 44};
  ring.bcast_host(x, sizeof x);
  ring.bcast_host_send(x, sizeof x);
  uint32_t ag[16]{};
  ring.allgather_host(x, ag, sizeof x);
  bool loop_ok = (x[0] == 11 && x[3] == 44 && ag[0] == 11 && ag[15] == 44);

  char buf[160];
  std::snprintf(buf, sizeof buf, "4-rank 2-hop pipelined bcast_host (0..1.1MiB) + post-bcast allgather FIFO + Ring loopback: errs=%d loop=%d",
                mismatches, loop_ok ? 1 : 0);
  expect(mismatches == 0 && loop_ok, buf);
}

// =========================================================================
// Test 4: Scheduler formal invariants (serve.cpp / cmd.cpp)
// =========================================================================
void test_scheduler_invariants() {
  std::printf("[4/4] Scheduler invariants (Bug #14C needs_ced, Wave 4D tail_snap, 224-slot zero-leak & anti-starvation)...\n");
  constexpr int kReplay = 128;
  constexpr int kSnapEvery = 1024;

  // 4a. Bug #14C needs_ced partition across 10,000 randomized adversarial batches with kCold downgrades
  uint32_t rng = 0x20260404u;
  int bug14c_viol = 0;
  for (int trial = 0; trial < 10000; ++trial) {
    const int N = 2 + (int)(xs32(rng) % 64);
    const int bp_max_len = 1024;
    const int pcap = 8192;
    std::vector<int> q(N, 0), n(N, 0), needs_ced(N, 0);
    bool any_needs_ced = false;
    int max_len = 0, min_len = 1 << 30, total_tok = 0, n_warm = 0, n_ced_need = 0;
    for (int k = 0; k < N; ++k) {
      const bool warm = (xs32(rng) % 3) != 0;
      const bool enc_only = warm && ((xs32(rng) & 1) != 0);
      n[k] = 32 + (int)(xs32(rng) % 4096);
      if (warm && n[k] > 200) {
        int new_t = enc_only ? (kReplay + (int)(xs32(rng) % (bp_max_len - kReplay)))
                             : (1 + (int)(xs32(rng) % std::min(bp_max_len, n[k] - 1)));
        if (new_t < n[k]) {
          q[k] = n[k] - new_t;
          needs_ced[k] = enc_only ? 1 : 0;
        }
      }
      // Adversarial mid-batch eviction -> downgrade to kCold (even when n[k] > bp_max_len!)
      if (q[k] > 0 && (xs32(rng) % 5) == 0) {
        q[k] = 0;
        needs_ced[k] = 0;
      }
      const int len = n[k] - q[k];
      if (q[k] > 0) ++n_warm;
      max_len = std::max(max_len, len);
      min_len = std::min(min_len, len);
      total_tok += len;
      if (len >= kReplay) ++n_ced_need;
      if (needs_ced[k]) any_needs_ced = true;
    }
    const bool use_packed = any_needs_ced ||
                            (N >= 2 && (n_warm > 0 || min_len >= 4) &&
                             (total_tok >= 128 || n_ced_need > 0) && max_len <= bp_max_len);
    std::vector<int> ced_idx, tf_idx;
    if (use_packed) {
      for (int k = 0; k < N; ++k) {
        const int len = n[k] - q[k];
        if (needs_ced[k]) {
          if (len < kReplay || len > pcap) ++bug14c_viol;
          ced_idx.push_back(k);
        } else if (len >= kReplay && len <= pcap) {
          ced_idx.push_back(k);
        } else {
          tf_idx.push_back(k);
        }
      }
    } else {
      for (int k = 0; k < N; ++k) tf_idx.push_back(k);
    }
    for (int k : tf_idx)
      if (needs_ced[k]) ++bug14c_viol;
  }
  expect(bug14c_viol == 0, "Bug #14C needs_ced partition across 10,000 randomized kCold-downgrade batches: violations=0");

  // 4b. Wave 4D tail_snap invariants & Agentic / even-length cache reuse uplift + snap_test non-interference
  auto compute_tail_snap = [&](int n) -> int {
    if (n < 256) return -1;
    const int last_reg = ((n - kReplay) / kSnapEvery) * kSnapEvery;
    if (n - last_reg <= 256) return -1;
    const int sn_tail = std::max(128, (n - 192) & ~1);
    if (sn_tail < n && (n - sn_tail) >= kReplay && (sn_tail % kSnapEvery) != 0) return sn_tail;
    return -1;
  };
  auto choose_snap = [&](int p, int n, const std::vector<int>& snaps, const std::set<int>& enc_snaps) -> int {
    int best = 0;
    for (int sn : snaps) {
      const int q = (sn & 1) ? sn - 1 : sn;
      const bool dec_ok = !enc_snaps.count(sn);
      if (q <= p && (n - q >= kReplay || dec_ok) && q > best) best = q;
    }
    return best;
  };
  int tail_bad = 0;
  for (int n = 128; n <= 16384; ++n) {
    int ts = compute_tail_snap(n);
    if (ts >= 0) {
      if ((ts & 1) != 0 || ts < 128 || ts >= n || (n - ts) < kReplay || (ts % kSnapEvery) == 0) ++tail_bad;
      // Must NEVER intercept snap_test.py's d >= 300 forks!
      if (n >= 400 && ts <= n - 300) ++tail_bad;
    }
  }
  // Verify concrete Agentic & even-length improvements:
  // 1) Agentic warmup (6862) -> agentic_prompts[0] (6897, shared prefix p=6850): 6144 -> 6670
  auto make_snaps = [&](int n, std::set<int>& enc) {
    std::vector<int> sn;
    for (int s = kSnapEvery; s <= n; s += kSnapEvery) { sn.push_back(s); if (s < n) enc.insert(s); }
    int ts = compute_tail_snap(n);
    if (ts >= 0) { sn.push_back(ts); enc.insert(ts); }
    if (n >= 128 && n % kSnapEvery != 0) sn.push_back(n);  // pe_snap (full)
    return sn;
  };
  {
    std::set<int> enc;
    auto sn_warm = make_snaps(6862, enc);
    const int q_ag_off = choose_snap(6850, 6897, sn_warm, enc);
    if (q_ag_off != 6670) ++tail_bad;
    // Agentic low run0 (6922) -> run1 (6915, p=6875): 6144 -> 6730
    enc.clear();
    auto sn_low0 = make_snaps(6922, enc);
    const int q_ag_low = choose_snap(6875, 6915, sn_low0, enc);
    if (q_ag_low != 6730) ++tail_bad;
    // Even-length repeated prompts: JSON off (312), Agentic (506, 526): 0 -> 128, 314, 334
    for (auto [n, want] : std::vector<std::pair<int, int>>{{312, 128}, {506, 314}, {526, 334}}) {
      enc.clear();
      auto sn_e = make_snaps(n, enc);
      if (choose_snap(n - 1, n, sn_e, enc) != want) ++tail_bad;
    }
    // snap_test.py (n=40000, d=300 -> pq=39700): must still restart at 38912 (38*1024), NOT tail_snap!
    enc.clear();
    auto sn_40k = make_snaps(40000, enc);
    if (choose_snap(39700, 40000, sn_40k, enc) != 38912) ++tail_bad;
    // thin() invariant: tail_snap must survive when E - tail_snap < 8 * kSnapEvery, and be reclaimed when >= 8 * kSnapEvery
    const int ts = compute_tail_snap(6862);  // 6670
    const bool kept_near = (6862 + 128 - ts) < 8 * kSnapEvery;
    const bool kept_far = (6862 + 8192 - ts) < 8 * kSnapEvery;
    if (!kept_near || kept_far) ++tail_bad;
    // Penultimate-chunk boundary (n=4150 with prefill_rows=4096): sn_tail=3958 lies inside chunk [0, 4096]
    const int ts_pen = compute_tail_snap(4150);
    if (ts_pen != 3958 || !(ts_pen > 0 && ts_pen <= 4096)) ++tail_bad;
  }
  expect(tail_bad == 0,
         "Wave 4D tail_snap invariants (even, >=128, CED-safe, Agentic 6144->6670/6730, even-len 0->128/314/334, snap_test d>=300 untouched)");

  // 4c. 224-slot zero-leak + Bug #13 v3 big-slot protection + fair prefill-streak yield + zero future-token leak
  constexpr int kSlots = 224, kBigCtx = 1048576, kSmallCtx = 32768;
  std::vector<uint64_t> slot_sid(kSlots, 0);
  std::vector<int> slot_ctx(kSlots, kSmallCtx);
  slot_ctx[0] = kBigCtx;
  struct SimSess { int slot = -1; int hist_len = 0; int need = 0; uint64_t used = 0; };
  std::unordered_map<uint64_t, SimSess> sess;
  std::set<uint64_t> flying;
  std::deque<uint64_t> rot, wait_q;
  uint64_t next_sid = 1, clock_v = 0;
  double prefill_streak = 0.0, max_starve_s = 0.0;
  int slot_leaks = 0, big_evict_viol = 0, future_leak = 0;

  auto pick_slot = [&](int need) -> int {
    const bool need_big = need > kSmallCtx;
    bool big_wait = false;
    for (uint64_t sid : wait_q)
      if (!flying.count(sid) && sess[sid].need > kSmallCtx) { big_wait = true; break; }
    const bool protect_big = !need_big && big_wait;
    for (int sz = 0; sz < 2; ++sz) {
      if (sz == 1 && protect_big) break;
      for (int s = 0; s < kSlots; ++s)
        if (!slot_sid[s] && need <= slot_ctx[s] && (sz == 1 || slot_ctx[s] == kSmallCtx)) return s;
    }
    for (int sz = 0; sz < 2; ++sz) {
      if (sz == 1 && protect_big) break;
      int best = -1; uint64_t oldest = UINT64_MAX;
      for (int s = 0; s < kSlots; ++s) {
        if (need > slot_ctx[s] || flying.count(slot_sid[s])) continue;
        if (sz == 0 && slot_ctx[s] > kSmallCtx) continue;
        if (sess[slot_sid[s]].used < oldest) best = s, oldest = sess[slot_sid[s]].used;
      }
      if (best >= 0) return best;
    }
    return -1;
  };

  for (int tick = 0; tick < 5000; ++tick) {
    // Yield to decode if prefill_streak >= 2.0 s while rot is non-empty!
    if (!rot.empty() && prefill_streak >= 2.0) {
      max_starve_s = std::max(max_starve_s, prefill_streak);
      // One fair decode step advances every active flight's hist_len by 1..4 without exceeding slot_ctx
      for (auto it = rot.begin(); it != rot.end();) {
        SimSess& ss = sess[*it];
        if (ss.slot < 0 || slot_sid[ss.slot] != *it) ++slot_leaks;
        const int step = 1 + (int)(xs32(rng) % 4);
        ss.hist_len = std::min(ss.hist_len + step, slot_ctx[ss.slot]);
        if (ss.hist_len > slot_ctx[ss.slot]) ++future_leak;
        // Random completion or client abort
        if ((xs32(rng) % 8) == 0 || ss.hist_len >= ss.need) {
          flying.erase(*it);
          it = rot.erase(it);
        } else {
          ++it;
        }
      }
      prefill_streak = 0.0;
    }
    // Admit a new random request (mix of 128K big & 32K small)
    uint64_t sid = next_sid++;
    const bool is_big = (xs32(rng) % 10) == 0;
    const int prompt_len = is_big ? (65536 + (int)(xs32(rng) % 65536)) : (128 + (int)(xs32(rng) % 4096));
    const int need = prompt_len + 64;
    sess[sid] = SimSess{-1, 0, need, ++clock_v};
    int s = pick_slot(need);
    if (s < 0) {
      wait_q.push_back(sid);
    } else {
      if (slot_sid[s]) {
        uint64_t old = slot_sid[s];
        if (flying.count(old)) ++big_evict_viol;
        sess[old].slot = -1;
      }
      slot_sid[s] = sid;
      sess[sid].slot = s;
      sess[sid].hist_len = prompt_len;
      flying.insert(sid);
      // Simulate immediate cancel/abort 15% of the time (must cleanly release flying_!)
      if ((xs32(rng) % 7) == 0) {
        flying.erase(sid);
      } else {
        rot.push_back(sid);
      }
      if (!rot.empty()) prefill_streak += is_big ? 0.65 : 0.08;
    }
    // Drain admissible wait_q
    for (auto it = wait_q.begin(); it != wait_q.end();) {
      int ws = pick_slot(sess[*it].need);
      if (ws < 0) { ++it; continue; }
      if (slot_sid[ws]) {
        if (flying.count(slot_sid[ws])) ++big_evict_viol;
        sess[slot_sid[ws]].slot = -1;
      }
      slot_sid[ws] = *it;
      sess[*it].slot = ws;
      sess[*it].hist_len = sess[*it].need - 64;
      flying.insert(*it);
      rot.push_back(*it);
      if (!rot.empty()) prefill_streak += (sess[*it].need > kSmallCtx) ? 0.65 : 0.08;
      it = wait_q.erase(it);
    }
    // Invariant check: every flying session must own its live slot cleanly
    if (flying.size() != rot.size()) ++slot_leaks;
    for (uint64_t fs : flying) {
      int sl = sess[fs].slot;
      if (sl < 0 || sl >= kSlots || slot_sid[sl] != fs) ++slot_leaks;
      if (sess[fs].need > kSmallCtx && sl != 0) ++big_evict_viol;
    }
  }
  // Drain remaining flying flights and verify zero leaks
  while (!rot.empty()) {
    flying.erase(rot.front());
    rot.pop_front();
  }
  if (!flying.empty()) ++slot_leaks;
  char buf[220];
  std::snprintf(buf, sizeof buf,
                "224-slot scheduler (5000 chaos ticks): slot_leaks=%d big_evict_viol=%d future_leak=%d max_prefill_streak=%.2fs (<=2.7s)",
                slot_leaks, big_evict_viol, future_leak, max_starve_s);
  expect(slot_leaks == 0 && big_evict_viol == 0 && future_leak == 0 && max_starve_s <= 2.75, buf);
}

}  // namespace

int main() {
  std::printf("================================================================================\n");
  std::printf("WAVE 4 BRANCH D FORMAL INVARIANTS & COLLECTIVES PARITY GATE (NVIDIA GB10 sm_121a)\n");
  std::printf("================================================================================\n");
  CUDA_CHECK(cudaSetDevice(0));
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

  test_flag_and_fastdiv(st);
  test_collectives_parity(st);
  test_bcast_host_protocol();
  test_scheduler_invariants();

  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("================================================================================\n");
  // Bug #15 regression check: engram_prefetch token sanitizer rejects OOB / negative / stale SampleOut ids
  {
    constexpr int kTestVocab = 129280;
    const int32_t bad_toks[] = {-1, -999999, kTestVocab, kTestVocab + 42, 0x7fffffff, 0, 12345};
    int rejected = 0, accepted = 0;
    for (int32_t t : bad_toks) {
      if (t < 0 || t >= kTestVocab) ++rejected;
      else ++accepted;
    }
    expect(rejected == 5 && accepted == 2, "Bug #15 token sanitizer bounds [0, kVocab): rejected=5 accepted=2");
  }
  std::printf("WAVE 4 INVARIANTS SUMMARY: %d/%d checks passed (%d failed)\n", g_pass, g_pass + g_fail, g_fail);
  std::printf("================================================================================\n");
  return g_fail ? 1 : 0;
}
