// Standalone collectives on the ring (collectives.h), built from the ring_dev.cuh halves.
#include <cstdlib>
#include "comm/collectives.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"

namespace comm {
namespace {

constexpr int kThreads = 1024;  // one 16-byte chunk per thread up to 16 KiB in a single block

// Exact unsigned 32-bit division by host-known divisor d >= 1 (Granlund-Montgomery Fig. 4.1).
// Eliminates 64-bit MUFU.RCP software division in inner loops of reduce_scatter_bulk & alltoall_rows.
struct FastDiv {
  uint32_t m = 0, sh1 = 0, sh2 = 0;
  static FastDiv make(uint32_t d) {
    FastDiv f;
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

#ifdef DSGB10_COMM_TEST_HOOKS
// Test only: compiled into ring_test's copy of this library (dsgb10_comm_test) and out of every other build. One
// block of a pipelined reduce-scatter, all-to-all or multi-buffer all-gather stalls for ns after posting piece
// i + 1 and before reading piece i, at i = `piece` (or npieces - 5 if negative: the last piece whose send buffer
// the short last piece reuses). That holds open the window wait_posted closes (docs/ring.md, the pipelined
// reduce-scatters' race); the all-gather needs no wait, as each unit of its send buffer has one thread.
struct TestStall {
  uint32_t ns;
  int block, piece;
};
__device__ TestStall g_test_stall;
__device__ __forceinline__ void stall_for_test(size_t i, size_t npieces) {
  const TestStall t = g_test_stall;
  if (!t.ns || (int)blockIdx.x != t.block || (long)i != (t.piece < 0 ? (long)npieces - 5 : (long)t.piece)) return;
  if (threadIdx.x == 0) {
    uint64_t t0, tn;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tn));
    while (tn - t0 < t.ns);
  }
  __syncthreads();
}
#define TEST_STALL(i, npieces) stall_for_test(i, npieces)
#else
#define TEST_STALL(i, npieces) ((void)0)
#endif

// The sum of the four contributions' 16 bytes at offset off, as 16 bytes of the same element type.
template <bool kBf16>
__device__ __forceinline__ uint4 reduce16(const DevChannel& ch, uint64_t s, size_t off) {
  if constexpr (kBf16) {
    float f[8];
    sum8_bf16(ch, s, off, f);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
      w[j] = *(uint32_t*)&b;
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  } else {
    float4 a = sum4_f32(ch, s, off);
    return make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w));
  }
}

template <bool kBf16>
__global__ void __launch_bounds__(kThreads) allreduce_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes);
  wait_all(ch, s);
  for (uint32_t c = t0; c < chunks; c += stride) out[c] = reduce16<kBf16>(ch, s, (size_t)c * 16);
  finish_grid(ch, s);
}

template <bool kBf16>
__global__ void __launch_bounds__(kThreads) reduce_scatter_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16, qchunks = chunks / 4;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes, kOpReduceScatter);
  wait_all(ch, s);
  const size_t qoff = (size_t)ch.rank * qchunks * 16;
  for (uint32_t c = t0; c < qchunks; c += stride) out[c] = reduce16<kBf16>(ch, s, qoff + (size_t)c * 16);
  finish_grid(ch, s);
}

// Two collectives per chunk: reduce-scatter s (each rank sums its quarter, straight into its send
// buffer for s + 1) and all-gather s + 1. Pipelined one deep: chunk i + 1's reduce-scatter is
// posted as soon as chunk i's all-gather has arrived, and chunk i is copied out while it travels.
// That posts s + 2 before s + 1 is consumed, which the three buffer sets allow (ring.h). wait_all's
// grid barrier keeps blocks in step, so no block overwrites a buffer another block still reads.
template <bool kBf16>
__global__ void __launch_bounds__(kThreads) allreduce_bulk_kernel(DevChannel ch, const uint4* in, uint4* out, size_t nbytes,
                                                                  uint32_t chunk) {
  static_assert(kSlots >= 3, "the pipelined bulk all-reduce needs three buffer sets");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  // copy chunk i in and post its reduce-scatter (seq s)
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint4* cin = in + i * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  // reduce this rank's quarter of chunk i's reduce-scatter s and post it as all-gather s + 1
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    wait_all(ch, s);
    uint4* red = (uint4*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) red[j] = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
    post_grid(ch, s + 1, len(i) / 4);
  };
  // copy chunk i's all-gather s + 1 out (it has arrived)
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    uint4* cout = out + i * (chunk / 16);
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* p = src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) cout[(size_t)k * qchunks + j] = ld_cv16(p + (size_t)j * 16);
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

// allreduce_bulk_kernel<false> with the reduced quarter rounded to bf16 before its all-gather (collectives.h:
// allreduce_bulk_f32_bf16). A 16-byte unit of the fp32 chunk becomes an 8-byte unit of the all-gather and of out.
__global__ void __launch_bounds__(kThreads) allreduce_bulk_f32_bf16_kernel(DevChannel ch, const uint4* in, uint2* out,
                                                                           size_t nbytes, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint4* cin = in + i * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    wait_all(ch, s);
    uint2* red = (uint2*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) {
      const float4 a = sum4_f32(ch, s, qoff + (size_t)j * 16);
      __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                            __float2bfloat16_rn(a.w)};
      red[j] = *(const uint2*)b;
    }
    post_grid(ch, s + 1, len(i) / 8);
  };
  auto gather = [&](size_t i, uint64_t s) {
    // bytes % 128 == 0 and chunk % 128 == 0 => qchunks = len(i) / 64 is always even -> 16B uint4 vector loads/stores!
    const uint32_t qchunks16 = len(i) / 128;
    uint4* cout16 = (uint4*)(out + i * (chunk / 16));
    for (int k = 0; k < kRanks; k++) {
      const uint4* p = (const uint4*)src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks16; j += stride) cout16[(size_t)k * qchunks16 + j] = __ldcv(p + j);
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

// Bulk all-reduce: fp32 input converted to bf16 into send_buf before RS (half RS wire traffic, 1 chunk <= 4 MiB).
__global__ void __launch_bounds__(kThreads) allreduce_bulk_f32_bf16_wire_kernel(DevChannel ch, const float4* in,
                                                                                uint4* out, size_t nbytes,
                                                                                uint32_t chunk) {
  static_assert(kSlots >= 3, "the pipelined bulk all-reduce needs three buffer sets");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;  // 8 bf16 elements = 2 float4s per unit
    const float4* fin = in + i * (size_t)(chunk / 8);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < chunks; j += stride) {
      const float4 a = fin[2 * j], b = fin[2 * j + 1];
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
      const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
      sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
    }
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    wait_all(ch, s);
    uint4* red = (uint4*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) red[j] = reduce16<true>(ch, s, qoff + (size_t)j * 16);
    post_grid(ch, s + 1, len(i) / 4);
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    uint4* cout = out + i * (size_t)(chunk / 16);
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* p = src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) cout[(size_t)k * qchunks + j] = ld_cv16(p + (size_t)j * 16);
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

__global__ void __launch_bounds__(kThreads) allgather_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes);
  wait_all(ch, s);
  for (int k = 0; k < kRanks; k++) {
    const uint8_t* p = src(ch, s, k);
    for (uint32_t c = t0; c < chunks; c += stride) out[(size_t)k * chunks + c] = ld_cv16(p + (size_t)c * 16);
  }
  finish_grid(ch, s);
}

// All-gather of more than cap bytes per rank: chunks of up to cap bytes, pipelined one deep like
// the bulk all-reduce (chunk j + 1 is posted as soon as chunk j has arrived, and chunk j is copied
// out while j + 1 travels).
template <bool kPipe2 = false>
__global__ void __launch_bounds__(kThreads) allgather_bulk_kernel(DevChannel ch, const uint4* in, uint4* out, size_t nbytes,
                                                                  uint32_t chunk) {
  static_assert(!kPipe2 || kSlots >= 4, "depth-2 pipeline requires kSlots >= 4");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t j) { return (uint32_t)(nbytes - j * chunk < chunk ? nbytes - j * chunk : chunk); };
  auto copy = [&](size_t j, uint64_t s) {
    const uint32_t chunks = len(j) / 16;
    const uint4* cin = in + j * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t i = t0; i < chunks; i += stride) sb[i] = cin[i];
  };
  copy(0, s0);
  post_grid(ch, s0, len(0));
  if (nchunks > 1) {
    copy(1, s0 + 1);
    if constexpr (kPipe2) {
      wait_posted(ch, s0);  // ensure all blocks exited post_grid(s0) & reset ch.arrive before post_grid(s0+1)
      post_grid(ch, s0 + 1, len(1));
    }
  }
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if constexpr (!kPipe2) {
      if (j + 1 < nchunks) post_grid(ch, s + 1, len(j + 1));
    }
    const uint32_t chunks = len(j) / 16;
    for (int k = 0; k < kRanks; k++) {
      if (k == ch.rank && (const uint8_t*)out + (size_t)k * nbytes == (const uint8_t*)in) continue;
      const uint8_t* p = src(ch, s, k);
      uint4* o = out + ((size_t)k * nbytes + j * chunk) / 16;
      for (uint32_t i = t0; i < chunks; i += stride) o[i] = ld_cv16(p + (size_t)i * 16);
    }
    if (j + 2 < nchunks) {
      copy(j + 2, s + 2);
      if constexpr (kPipe2) {
        wait_posted(ch, s + 1);  // ensure all blocks exited post_grid(s+1) & reset ch.arrive
        post_grid(ch, s + 2, len(j + 2));
      }
    }
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// Reduce-scatter of more than cap bytes: post i carries piece i (`piece` bytes, the last one shorter)
// of every quarter, so quarter k of the send buffer is again rank k's. A quarter is `rows` rows of
// `rb` bytes (row r of quarter k at in + (k rows + r) ld_in bytes; its sum at out + r ld_out), taken
// as one stream of rows * rb bytes. Pipelined with the copies ahead:
// piece i + 1 is copied into its send buffer while i travels, so that it is posted the moment i has
// arrived; then i is reduced and i + 2 copied in while i + 1 travels. The copy of s + 2 reuses the
// send buffer of s - 1, which every neighbour had received before it posted s (ring.h's rule), so the
// NIC is done with it once s has arrived. This grid's own blocks read their parts of its quarter
// while they reduce s - 1, which a slow block may still do: quarter k is at k len(i), so with a
// shorter last piece one block's copy lands on another block's part. So the copy first waits until
// every block has posted s + 1, which each does only after reducing s - 1.
template <bool kBf16, bool kInF32 = false, bool kPipe2 = false>
__global__ void __launch_bounds__(kThreads) reduce_scatter_bulk_kernel(DevChannel ch, const uint8_t* in, size_t ld_in,
                                                                       uint8_t* out, size_t ld_out, uint32_t rows,
                                                                       uint32_t rb, uint32_t piece, FastDiv upr_div) {
  static_assert(!kPipe2 || kSlots >= 4, "depth-2 pipeline requires kSlots >= 4");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)rows * rb, npieces = (qbytes + piece - 1) / piece;
  const uint32_t upr = rb >> 4;  // 16-byte wire units per row (8 bf16 when kBf16)
  const bool contig_in = ld_in == (kInF32 ? (size_t)rb * 2 : (size_t)rb);
  const bool contig_out = ld_out == (size_t)rb;
  const size_t qstride_in = (size_t)rows * ld_in;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto off_of = [&](uint32_t u, size_t ld, bool contig, uint32_t unit_shift) -> size_t {
    if (contig) return (size_t)u << unit_shift;
    const uint32_t row = upr_div.div(u);
    const uint32_t col = u - row * upr;
    return (size_t)row * ld + ((size_t)col << unit_shift);
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) >> 4;
    const uint32_t u0 = (uint32_t)(i * (piece >> 4));
    uint4* sb = (uint4*)send_buf(ch, s);
    constexpr uint32_t kInShift = kInF32 ? 5u : 4u;
    if constexpr (kInF32) {
      for (uint32_t j = t0; j < pl; j += stride) {
        const size_t o = off_of(u0 + j, ld_in, contig_in, kInShift);
#pragma unroll
        for (int k = 0; k < kRanks; k++) {
          const float4* fp = (const float4*)(in + (size_t)k * qstride_in + o);
          const float4 a = fp[0], b = fp[1];
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
          const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
          sb[(size_t)k * pl + j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1,
                                              *(const uint32_t*)&b2, *(const uint32_t*)&b3);
        }
      }
    } else {
      for (uint32_t j = t0; j < pl; j += stride) {
        const size_t o = off_of(u0 + j, ld_in, contig_in, kInShift);
        uint4 v[kRanks];
#pragma unroll
        for (int k = 0; k < kRanks; k++) v[k] = *(const uint4*)(in + (size_t)k * qstride_in + o);
#pragma unroll
        for (int k = 0; k < kRanks; k++) sb[(size_t)k * pl + j] = v[k];
      }
    }
  };
  copy(0, s0);
  post_grid(ch, s0, 4 * len(0), kOpReduceScatter);
  if (npieces > 1) {
    copy(1, s0 + 1);
    if constexpr (kPipe2) {
      wait_posted(ch, s0);
      post_grid(ch, s0 + 1, 4 * len(1), kOpReduceScatter);
    }
  }
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    wait_all(ch, s);
    if constexpr (!kPipe2) {
      if (i + 1 < npieces) post_grid(ch, s + 1, 4 * len(i + 1), kOpReduceScatter);
    }
    TEST_STALL(i, npieces);
    const uint32_t pl = len(i) >> 4;
    const uint32_t u0 = (uint32_t)(i * (piece >> 4));
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride)
      *(uint4*)(out + off_of(u0 + j, ld_out, contig_out, 4u)) = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
    if (i + 2 < npieces) {
      if constexpr (kPipe2) {
        copy(i + 2, s + 2);
        wait_posted(ch, s + 1);
        post_grid(ch, s + 2, 4 * len(i + 2), kOpReduceScatter);
      } else {
        if (i > 0) wait_posted(ch, s + 1);
        copy(i + 2, s + 2);
      }
    }
  }
  finish_grid(ch, s0 + npieces - 1);
}

// All-gather of several buffers: per rank they are one stream (the segments one after another),
// sent in chunks of up to cap bytes, the copies ahead as in reduce_scatter_bulk_kernel.
struct AgArgs {
  const uint8_t* in[kMaxAgSegs];
  uint8_t* out[kMaxAgSegs];
  size_t bytes[kMaxAgSegs];
  size_t off[kMaxAgSegs + 1];  // stream offset of each segment; off[nseg] = total
  int nseg;
};

template <bool kPipe2 = false>
__global__ void __launch_bounds__(kThreads) allgather_multi_kernel(DevChannel ch, AgArgs a, uint32_t chunk) {
  static_assert(!kPipe2 || kSlots >= 4, "depth-2 pipeline requires kSlots >= 4");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t total = a.off[a.nseg], nchunks = (total + chunk - 1) / chunk;
  auto len = [&](size_t j) { return (uint32_t)(total - j * chunk < chunk ? total - j * chunk : chunk); };
  auto seg_of = [&](size_t x) {
    int g = 0;
    while (g + 1 < a.nseg && x >= a.off[g + 1]) ++g;
    return g;
  };
  auto copy = [&](size_t j, uint64_t s) {
    const uint32_t units = len(j) / 16;
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t i = t0; i < units; i += stride) {
      const size_t x = j * chunk + (size_t)i * 16;
      const int g = seg_of(x);
      sb[i] = *(const uint4*)(a.in[g] + (x - a.off[g]));
    }
  };
  copy(0, s0);
  post_grid(ch, s0, len(0));
  if (nchunks > 1) {
    copy(1, s0 + 1);
    if constexpr (kPipe2) {
      wait_posted(ch, s0);
      post_grid(ch, s0 + 1, len(1));
    }
  }
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if constexpr (!kPipe2) {
      if (j + 1 < nchunks) post_grid(ch, s + 1, len(j + 1));
    }
    TEST_STALL(j, nchunks);
    const uint32_t units = len(j) / 16;
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* p = src(ch, s, k);
      for (uint32_t i = t0; i < units; i += stride) {
        const size_t x = j * chunk + (size_t)i * 16;
        const int g = seg_of(x);
        // In-place all-gather: this rank's own segment already sits at its final destination.
        if (k == ch.rank && a.out[g] + (size_t)k * a.bytes[g] == a.in[g]) continue;
        *(uint4*)(a.out[g] + k * a.bytes[g] + (x - a.off[g])) = ld_cv16(p + (size_t)i * 16);
      }
    }
    if (j + 2 < nchunks) {
      copy(j + 2, s + 2);
      if constexpr (kPipe2) {
        wait_posted(ch, s + 1);
        post_grid(ch, s + 2, len(j + 2));
      }
    }
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// All-to-all by rows (alltoall_rows): the bulk reduce-scatter's pieces and pipeline, with every
// contribution's piece of this rank's quarter copied out to its own place instead of summed.
struct A2aArgs {
  const uint8_t* in[kMaxA2aSegs];  // quarter k of segment g at in[g] + k rows ld_in[g]
  uint8_t* out[kMaxA2aSegs];       // rank k's quarter for this rank at out[g] + k rows ld_out[g]
  size_t ld_in[kMaxA2aSegs], ld_out[kMaxA2aSegs], rb[kMaxA2aSegs];
  size_t off[kMaxA2aSegs + 1];  // stream offset of each segment's rows within a quarter; off[nseg] = total
  FastDiv rb16_div[kMaxA2aSegs];
  uint32_t rb16[kMaxA2aSegs];
  int nseg, rows;
};

constexpr int kA2aThreads = 256;

template <bool kPipe2 = false>
__global__ void __launch_bounds__(kA2aThreads) alltoall_rows_kernel(DevChannel ch, A2aArgs a, uint32_t piece) {
  static_assert(!kPipe2 || kSlots >= 4, "depth-2 pipeline requires kSlots >= 4");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = a.off[a.nseg], npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto where = [&](size_t x, int& g, size_t& o_in, size_t& o_out) {
    g = 0;
    while (g + 1 < a.nseg && x >= a.off[g + 1]) ++g;
    const uint32_t lu = (uint32_t)((x - a.off[g]) >> 4);
    const uint32_t row = a.rb16_div[g].div(lu);
    const size_t col = (size_t)(lu - row * a.rb16[g]) << 4;
    o_in = (size_t)row * a.ld_in[g] + col, o_out = (size_t)row * a.ld_out[g] + col;
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      int g;
      size_t oi, oo;
      where(i * piece + (size_t)j * 16, g, oi, oo);
      const size_t qs = (size_t)a.rows * a.ld_in[g];
      uint4 v[kRanks];
#pragma unroll
      for (int k = 0; k < kRanks; k++) v[k] = *(const uint4*)(a.in[g] + k * qs + oi);
#pragma unroll
      for (int k = 0; k < kRanks; k++) sb[(size_t)k * pl + j] = v[k];
    }
  };
  copy(0, s0);
  post_grid(ch, s0, 4 * len(0), kOpReduceScatter);
  if (npieces > 1) {
    copy(1, s0 + 1);
    if constexpr (kPipe2) {
      wait_posted(ch, s0);
      post_grid(ch, s0 + 1, 4 * len(1), kOpReduceScatter);
    }
  }
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    wait_all(ch, s);
    if constexpr (!kPipe2) {
      if (i + 1 < npieces) post_grid(ch, s + 1, 4 * len(i + 1), kOpReduceScatter);
    }
    TEST_STALL(i, npieces);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      int g;
      size_t oi, oo;
      where(i * piece + (size_t)j * 16, g, oi, oo);
      const size_t qs = (size_t)a.rows * a.ld_out[g];
      uint4 v[kRanks];
#pragma unroll
      for (int k = 0; k < kRanks; k++) v[k] = ld_cv16(src(ch, s, k) + qoff + (size_t)j * 16);
#pragma unroll
      for (int k = 0; k < kRanks; k++) *(uint4*)(a.out[g] + k * qs + oo) = v[k];
    }
    if (i + 2 < npieces) {
      if constexpr (kPipe2) {
        copy(i + 2, s + 2);
        wait_posted(ch, s + 1);
        post_grid(ch, s + 2, 4 * len(i + 2), kOpReduceScatter);
      } else {
        if (i > 0) wait_posted(ch, s + 1);  // every block is done with s - 1's send buffer (see above)
        copy(i + 2, s + 2);
      }
    }
  }
  finish_grid(ch, s0 + npieces - 1);
}

__global__ void __launch_bounds__(256) argmax_kernel(DevChannel ch, const ArgMax* in, ArgMax* out, int rows) {
  const uint64_t s = next_seq(ch);
  ArgMax* sb = (ArgMax*)send_buf(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in[r];
  post_grid(ch, s, rows * sizeof(ArgMax));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax best{-__int_as_float(0x7f800000), 0x7fffffff};
    for (int k = 0; k < kRanks; k++) {
      const uint2 w = __ldcv((const uint2*)(src(ch, s, k)) + r);
      const ArgMax a{__uint_as_float(w.x), (int)w.y};
      if (a.v > best.v || (a.v == best.v && a.i < best.i)) best = a;
    }
    out[r] = best;
  }
  finish_grid(ch, s);
}

void check_size(const DevChannel& ch, size_t bytes, size_t align = 16) {
  if (bytes % align || bytes > ch.cap || !bytes)
    die("comm: collective of %zu bytes (a multiple of %zu, at most %u)", bytes, align, ch.cap);
}

static bool ring_pipe_enabled() {
  static const bool en = [] {
    if (const char* e = std::getenv("DSGB10_RING_PIPE")) return *e && std::atoi(e) != 0;
    if (const char* f = std::getenv("DSGB10_RING_FAST")) return *f && std::atoi(f) != 0;
    return false;
  }();
  return en;
}

static uint32_t bulk_chunk_for(uint32_t cap, uint32_t mask) {
  static const uint32_t env_c = [] {
    const char* e = std::getenv("DSGB10_BULK_CHUNK");
    return e ? (uint32_t)std::strtoul(e, nullptr, 0) : 0u;
  }();
  uint32_t c = (env_c && env_c < cap) ? env_c : cap;
  c &= ~mask;
  if (c < 128u) c = cap & ~mask;
  return c;
}

template <bool kBf16>
void bulk(const DevChannel& ch, const void* in, void* out, size_t bytes, cudaStream_t st, int blocks) {
  if (bytes % 64 || !bytes) die("comm: bulk all-reduce of %zu bytes (a multiple of 64)", bytes);
  const uint32_t chunk = bulk_chunk_for(ch.cap, 63u);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  allreduce_bulk_kernel<kBf16><<<blocks, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

// rows of rb bytes per quarter (a multiple of 16), row strides in bytes
template <bool kBf16>
void rs_bulk(const DevChannel& ch, const void* in, size_t ld_in, void* out, size_t ld_out, size_t rows, size_t rb,
             cudaStream_t st, int blocks) {
  if (rb % 16 || !rb || !rows || rows * rb > 0xffffffffull * 16 || rb > 0xffffffffu || rows > 0xffffffffu)
    die("comm: bulk reduce-scatter of %zu rows of %zu bytes per quarter (a multiple of 16)", rows, rb);
  const uint32_t piece = (ch.cap / 4) & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if (ring_pipe_enabled())
    reduce_scatter_bulk_kernel<kBf16, false, true><<<blocks, kThreads, 0, st>>>(
        ch, (const uint8_t*)in, ld_in, (uint8_t*)out, ld_out, (uint32_t)rows, (uint32_t)rb, piece,
        FastDiv::make((uint32_t)(rb >> 4)));
  else
    reduce_scatter_bulk_kernel<kBf16, false, false><<<blocks, kThreads, 0, st>>>(
        ch, (const uint8_t*)in, ld_in, (uint8_t*)out, ld_out, (uint32_t)rows, (uint32_t)rb, piece,
        FastDiv::make((uint32_t)(rb >> 4)));
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int grid_for(size_t bytes) {
  const size_t chunks = (bytes + 15) / 16;
  int g = (int)((chunks + kThreads - 1) / kThreads);
  return g < 1 ? 1 : g > 48 ? 48 : g;
}

int block_for(size_t bytes) {
  const size_t chunks = (bytes + 15) / 16;
  return chunks >= kThreads ? kThreads : (int)((chunks + 31) / 32 * 32);
}

void allreduce_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 2;
  check_size(ch, bytes);
  allreduce_kernel<true><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 4;
  check_size(ch, bytes);
  allreduce_kernel<false><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allgather(const DevChannel& ch, const void* in, void* out, size_t nbytes, cudaStream_t st) {
  if (nbytes > ch.cap) {
    if (nbytes % 16) die("comm: all-gather of %zu bytes (a multiple of 16)", nbytes);
    if (ring_pipe_enabled())
      allgather_bulk_kernel<true><<<16, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, nbytes, ch.cap & ~63u);
    else
      allgather_bulk_kernel<false><<<16, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, nbytes, ch.cap & ~63u);
  } else {
    check_size(ch, nbytes);
    allgather_kernel<<<grid_for(nbytes), block_for(nbytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)nbytes);
  }
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 2;
  check_size(ch, bytes, 64);
  reduce_scatter_kernel<true><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 4;
  check_size(ch, bytes, 64);
  reduce_scatter_kernel<false><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st, int blocks) {
  bulk<true>(ch, in, out, n * 2, st, blocks);
}

void allreduce_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks) {
  bulk<false>(ch, in, out, n * 4, st, blocks);
}

void allreduce_bulk_f32_bf16(const DevChannel& ch, const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                             int blocks) {
  const size_t bytes = n * 4;
  // every chunk's quarter must be whole 16-byte units of bf16: chunks of a multiple of 128 bytes
  if (bytes % 128 || !bytes) die("comm: bulk all-reduce to bf16 of %zu bytes (a multiple of 128)", bytes);
  const uint32_t chunk = bulk_chunk_for(ch.cap, 127u);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  allreduce_bulk_f32_bf16_kernel<<<blocks, kThreads, 0, st>>>(ch, (const uint4*)in, (uint2*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_bulk_f32_bf16_wire(const DevChannel& ch, const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                                  int blocks) {
  const size_t bytes = n * 2;
  if (bytes % 64 || !bytes) die("comm: bulk all-reduce bf16-wire of %zu bytes (a multiple of 64)", bytes);
  const uint32_t chunk = bulk_chunk_for(ch.cap, 63u);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  allreduce_bulk_f32_bf16_wire_kernel<<<blocks, kThreads, 0, st>>>(ch, (const float4*)in, (uint4*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n,
                              cudaStream_t st, int blocks) {
  if (n * 2 % 64) die("comm: bulk reduce-scatter of %zu bytes (a multiple of 64)", n * 2);
  rs_bulk<true>(ch, in, n / 2, out, n / 2, 1, n / 2, st, blocks);
}

void reduce_scatter_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks) {
  if (n * 4 % 64) die("comm: bulk reduce-scatter of %zu bytes (a multiple of 64)", n * 4);
  rs_bulk<false>(ch, in, n, out, n, 1, n, st, blocks);
}

void reduce_scatter_rows_bf16(const DevChannel& ch, const __nv_bfloat16* in, size_t ld_in, __nv_bfloat16* out,
                              size_t ld_out, int rows, int cols, cudaStream_t st, int blocks) {
  if (rows < 1 || cols < 1) die("comm: reduce_scatter_rows_bf16 rows=%d cols=%d", rows, cols);
  rs_bulk<true>(ch, in, ld_in * 2, out, ld_out * 2, rows, (size_t)cols * 2, st, blocks);
}

void reduce_scatter_rows_f32(const DevChannel& ch, const float* in, size_t ld_in, float* out, size_t ld_out, int rows,
                             int cols, cudaStream_t st, int blocks) {
  rs_bulk<false>(ch, in, ld_in * 4, out, ld_out * 4, rows, (size_t)cols * 4, st, blocks);
}

void reduce_scatter_rows_f32_bf16(const DevChannel& ch, const float* in, size_t ld_in, __nv_bfloat16* out,
                                  size_t ld_out, int rows, int cols, cudaStream_t st, int blocks) {
  const size_t rb = (size_t)cols * 2;
  if (cols < 1 || rows < 1 || rb % 16 || !rb)
    die("comm: reduce_scatter_rows_f32_bf16 rows=%d cols=%d", rows, cols);
  const uint32_t piece = (ch.cap / 4) & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if ((size_t)rows * rb > 0xffffffffull * 16) die("comm: reduce_scatter_rows_f32_bf16 too large");
  if (ring_pipe_enabled())
    reduce_scatter_bulk_kernel<true, true, true><<<blocks, kThreads, 0, st>>>(
        ch, (const uint8_t*)in, ld_in * 4, (uint8_t*)out, ld_out * 2, (uint32_t)rows, (uint32_t)rb, piece,
        FastDiv::make((uint32_t)(rb >> 4)));
  else
    reduce_scatter_bulk_kernel<true, true, false><<<blocks, kThreads, 0, st>>>(
        ch, (const uint8_t*)in, ld_in * 4, (uint8_t*)out, ld_out * 2, (uint32_t)rows, (uint32_t)rb, piece,
        FastDiv::make((uint32_t)(rb >> 4)));
  CUDA_CHECK(cudaGetLastError());
}

void allgather_multi(const DevChannel& ch, const AgSeg* segs, int nseg, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxAgSegs) die("comm: all-gather of %d segments (1 to %d)", nseg, kMaxAgSegs);
  AgArgs a{};
  a.nseg = nseg;
  for (int g = 0; g < nseg; ++g) {
    if (segs[g].bytes % 16 || !segs[g].bytes) die("comm: all-gather segment of %zu bytes (a multiple of 16)", segs[g].bytes);
    a.in[g] = (const uint8_t*)segs[g].in, a.out[g] = (uint8_t*)segs[g].out, a.bytes[g] = segs[g].bytes;
    a.off[g + 1] = a.off[g] + segs[g].bytes;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if (ring_pipe_enabled())
    allgather_multi_kernel<true><<<blocks, kThreads, 0, st>>>(ch, a, ch.cap & ~63u);
  else
    allgather_multi_kernel<false><<<blocks, kThreads, 0, st>>>(ch, a, ch.cap & ~63u);
  CUDA_CHECK(cudaGetLastError());
}

void alltoall_rows(const DevChannel& ch, const A2aSeg* segs, int nseg, int rows, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxA2aSegs || rows < 1) die("comm: all-to-all of %d segments of %d rows", nseg, rows);
  A2aArgs a{};
  a.nseg = nseg, a.rows = rows;
  for (int g = 0; g < nseg; ++g) {
    const A2aSeg& e = segs[g];
    if (!e.rb || e.rb % 16 || e.ld_in % 16 || e.ld_out % 16 || e.rb > e.ld_in || e.rb > e.ld_out)
      die("comm: all-to-all segment of %zu-byte rows (strides %zu, %zu; multiples of 16)", e.rb, e.ld_in, e.ld_out);
    a.in[g] = (const uint8_t*)e.in, a.out[g] = (uint8_t*)e.out;
    if ((size_t)rows * e.rb > 0xffffffffull * 16 || (e.rb >> 4) > 0xffffffffu)
      die("comm: all-to-all segment too large");
    a.ld_in[g] = e.ld_in, a.ld_out[g] = e.ld_out, a.rb[g] = e.rb;
    a.rb16[g] = (uint32_t)(e.rb >> 4);
    a.rb16_div[g] = FastDiv::make(a.rb16[g]);
    a.off[g + 1] = a.off[g] + (size_t)rows * e.rb;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if (ring_pipe_enabled())
    alltoall_rows_kernel<true><<<blocks, kA2aThreads, 0, st>>>(ch, a, (ch.cap / 4) & ~63u);
  else
    alltoall_rows_kernel<false><<<blocks, kA2aThreads, 0, st>>>(ch, a, (ch.cap / 4) & ~63u);
  CUDA_CHECK(cudaGetLastError());
}

#ifdef DSGB10_COMM_TEST_HOOKS
void test_stall(uint32_t ns, int block, int piece, cudaStream_t st) {
  const TestStall t{ns, block, piece};
  CUDA_CHECK(cudaMemcpyToSymbolAsync(g_test_stall, &t, sizeof t, 0, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
}
#endif

void argmax_rows(const DevChannel& ch, const ArgMax* in, ArgMax* out, int rows, cudaStream_t st) {
  check_size(ch, rows * sizeof(ArgMax));
  argmax_kernel<<<1, 256, 0, st>>>(ch, in, out, rows);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace comm
