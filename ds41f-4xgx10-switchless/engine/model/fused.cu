// Collectives fused with the work around them (ops.h), from the ring_dev.cuh halves: each kernel
// copies this rank's contribution, posts it, lets the next kernel launch (PDL: the following GEMV
// loads its first weights while the contributions travel), waits, and consumes the four
// contributions in place, in rank order, exactly as the standalone collective plus the kernels it
// replaces would.
#include <algorithm>
#include <cstdlib>
#include <type_traits>

#include "attn/launch.h"
#include "attn/mhc_dev.cuh"
#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "model/ops.h"

namespace model::ops {
namespace {

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// Before next_seq: the kernel before this one (and so every earlier collective) has finished.
__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
// DSGB10_BULK_PDL=0 disables PDL on the bulk all-reduce kernels (default: on, like allreduce_hc).
bool bulk_pdl_enabled() {
  static const bool bulk_pdl = !getenv("DSGB10_BULK_PDL") || atoi(getenv("DSGB10_BULK_PDL")) != 0;
  return bulk_pdl;
}

// allreduce_hc's grid: block b takes columns [128 b, 128 b + 128) of every row, in items of 16 bytes of
// each contribution (8 columns of bf16 partial sums, 4 of fp32), one item per thread from warp 1 on. So
// the epilogue's 40 KB per row of hc_post and collapse is spread over 40 SMs (a kernel that waits may
// have at most 48 blocks), and a warp reads contiguous host memory (fp32 items of 8 columns, two loads
// 16 bytes apart, ran 2-4x slower). With the mixes riding along, warp w < R of block 0 works them out
// for row w before the other blocks are let go (wait_all's hook): 40 blocks reading the same few lines
// of host memory instead queue up for them (~11 µs at one row).
// The block holds the rows (an item per thread), so the kernels whose block size depends on the rows come in
// two instances by the row budget RB (ops.h row_budget): kLowRows, the kernels and launches of before B4, for
// steps of at most 8 rows; kDecodeRows for 9..16. wide64: 17..kMaxRows rows take k_allreduce_hc_wide (1024
// threads, items in a loop): each item's arithmetic is the same, so every output has the same bits.
constexpr int kArGrid = 40;
constexpr int kArCols = kDim / kArGrid;  // 128
// (kMixStride, ops.h: floats per row of the mix partials, after the partial sums)
constexpr int kMaxChunks = kDim / 512;   // attn::hc_project chunks of one copy
static_assert(kDim % kArGrid == 0, "allreduce_hc columns");
template <bool kF32, int RB>
struct ArShape {
  static constexpr int kCols = kF32 ? 4 : 8;      // columns per item
  static constexpr int kItems = kArCols / kCols;  // per row and block
  // >= 8 warps (up to kLowRows rows: as before B4); past them a warp per row and one more, for the mixes' hook
  static constexpr int kMin = RB <= kLowRows ? 256 : 32 * (RB + 1);
  static constexpr int kThreads = 32 + RB * kItems < kMin ? kMin : 32 + RB * kItems;
};
template <int N>
using BfVec = std::conditional_t<N == 8, uint4, uint2>;  // N bf16 values

template <bool kLdCg>
__device__ __forceinline__ void hc_post_pre_u2(uint2 sv2, int r, int d0, const uint16_t* __restrict__ res,
                                            const float* __restrict__ post, const float* __restrict__ comb,
                                            const float* __restrict__ pre, uint16_t* __restrict__ stream,
                                            uint16_t* __restrict__ yraw) {
  const uint2 x0v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)0 * kDim + d0);
  const uint2 x1v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)1 * kDim + d0);
  const uint2 x2v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)2 * kDim + d0);
  const uint2 x3v = *reinterpret_cast<const uint2*>(res + (size_t)r * kHcDim + (size_t)3 * kDim + d0);
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  uint16_t* so = stream + (size_t)r * kHcDim;
  const float* cb_r = comb + r * kHc * kHc;
  const float v0 = bf2f((uint16_t)(sv2.x & 0xffffu));
  const float v1 = bf2f((uint16_t)(sv2.x >> 16));
  const float v2 = bf2f((uint16_t)(sv2.y & 0xffffu));
  const float v3 = bf2f((uint16_t)(sv2.y >> 16));
#pragma unroll 1
  for (int c = 0; c < kHc; ++c) {
    const float poc = kLdCg ? __ldcg(post + r * kHc + c) : post[r * kHc + c];
    const float c0 = kLdCg ? __ldcg(cb_r + c) : cb_r[c];
    const float c1 = kLdCg ? __ldcg(cb_r + 4 + c) : cb_r[4 + c];
    const float c2 = kLdCg ? __ldcg(cb_r + 8 + c) : cb_r[8 + c];
    const float c3 = kLdCg ? __ldcg(cb_r + 12 + c) : cb_r[12 + c];
    const float prc = yraw ? (kLdCg ? __ldcg(pre + r * kHc + c) : pre[r * kHc + c]) : 0.f;
    auto one = [&](uint16_t u0, uint16_t u1, uint16_t u2, uint16_t u3, float vm) -> uint16_t {
      float a = __fadd_rn(__fmul_rn(c0, bf2f(u0)), __fmul_rn(c1, bf2f(u1)));
      a = __fadd_rn(a, __fmul_rn(c2, bf2f(u2)));
      a = __fadd_rn(a, __fmul_rn(c3, bf2f(u3)));
      return f2bf(__fadd_rn(__fmul_rn(poc, vm), a));
    };
    const uint16_t y0 = one((uint16_t)x0v.x, (uint16_t)x1v.x, (uint16_t)x2v.x, (uint16_t)x3v.x, v0);
    const uint16_t y1 = one((uint16_t)(x0v.x >> 16), (uint16_t)(x1v.x >> 16), (uint16_t)(x2v.x >> 16), (uint16_t)(x3v.x >> 16), v1);
    const uint16_t y2 = one((uint16_t)x0v.y, (uint16_t)x1v.y, (uint16_t)x2v.y, (uint16_t)x3v.y, v2);
    const uint16_t y3 = one((uint16_t)(x0v.y >> 16), (uint16_t)(x1v.y >> 16), (uint16_t)(x2v.y >> 16), (uint16_t)(x3v.y >> 16), v3);
    *reinterpret_cast<uint2*>(so + (size_t)c * kDim + d0) =
        make_uint2((uint32_t)y0 | ((uint32_t)y1 << 16), (uint32_t)y2 | ((uint32_t)y3 << 16));
    if (yraw) {
      const float t0 = __fmul_rn(prc, bf2f(y0)), t1 = __fmul_rn(prc, bf2f(y1));
      const float t2 = __fmul_rn(prc, bf2f(y2)), t3 = __fmul_rn(prc, bf2f(y3));
      acc0 = (c == 0) ? t0 : __fadd_rn(acc0, t0);
      acc1 = (c == 0) ? t1 : __fadd_rn(acc1, t1);
      acc2 = (c == 0) ? t2 : __fadd_rn(acc2, t2);
      acc3 = (c == 0) ? t3 : __fadd_rn(acc3, t3);
    }
  }
  if (yraw) {
    *reinterpret_cast<uint2*>(yraw + (size_t)r * kDim + d0) =
        make_uint2((uint32_t)f2bf(acc0) | ((uint32_t)f2bf(acc1) << 16),
                   (uint32_t)f2bf(acc2) | ((uint32_t)f2bf(acc3) << 16));
  }
}

template <int N>
__device__ __forceinline__ BfVec<N> pack_bf16(const float* f) {
  BfVec<N> o;
  uint32_t* w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < N / 2; ++j) w[j] = (uint32_t)f2bf(f[2 * j]) | ((uint32_t)f2bf(f[2 * j + 1]) << 16);
  return o;
}

// The sum of this rank's nchunks hc_project chunks [nchunks][R][25] of row r, value v < 25, in chunk order.
__device__ __forceinline__ float chunk_sum(const float* chunks, int nchunks, int R, int r, int v) {
  float pc[kMaxChunks], m = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) pc[c] = c < nchunks ? chunks[((size_t)c * R + r) * 25 + v] : 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c)
    if (c < nchunks) m = __fadd_rn(m, pc[c]);
  return m;
}

// kMixes: chunks [nchunks][R][25] (this rank's hc_project of its copy) are summed in chunk order and sent
// along; pre, post and comb are outputs. Otherwise they are inputs.
template <bool kF32, bool kMixes, int RB>
__global__ void __launch_bounds__((ArShape<kF32, RB>::kThreads))
    k_allreduce_hc(comm::DevChannel ch, const uint8_t* part, int R, const float* chunks, int nchunks,
                   const float* scale, const float* base, const uint16_t* res, float* pre, float* post, float* comb,
                   uint16_t* stream, uint16_t* yraw, uint16_t* sub) {
  constexpr int N = ArShape<kF32, RB>::kCols, kItems = ArShape<kF32, RB>::kItems, ES = kF32 ? 4 : 2;
  using Vec = BfVec<N>;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31, i = t - 32;
  const bool item = i >= 0 && i < R * kItems;
  const int r = item ? i / kItems : 0, d0 = blockIdx.x * kArCols + (item ? i % kItems : 0) * N;
  float sc = 0.f, bs = 0.f;  // weights, read before the PDL wait
  if (kMixes && blockIdx.x == 0 && warp < R) {
    sc = attn::hc_lane_scale(scale, lane);
    bs = attn::hc_lane_base(base, lane);
  }
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  const size_t off = ((size_t)r * kDim + d0) * ES;  // the item's 16 bytes of each contribution
  if (item) *reinterpret_cast<uint4*>(sb + off) = *reinterpret_cast<const uint4*>(part + off);
  const size_t moff = (size_t)R * kDim * ES;    // mix partials [R][kMixStride]
  if (kMixes && blockIdx.x < R && t < 25)  // row b's 25 partials over this rank's copy
    reinterpret_cast<float*>(sb + moff)[blockIdx.x * kMixStride + t] = chunk_sum(chunks, nchunks, R, blockIdx.x, t);
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();
  // the stream's four copies at this item (and the mixes, when they are inputs) while the contributions travel
  Vec xin[kHc];
  float po[kHc], pr[kHc], cb[kHc * kHc];
  if (item) {
#pragma unroll
    for (int c = 0; c < kHc; ++c) xin[c] = *reinterpret_cast<const Vec*>(res + (size_t)r * kHcDim + (size_t)c * kDim + d0);
    if (!kMixes) {
#pragma unroll
      for (int j = 0; j < kHc; ++j) po[j] = post[r * kHc + j], pr[j] = yraw ? pre[r * kHc + j] : 0.f;
#pragma unroll
      for (int j = 0; j < kHc * kHc; ++j) cb[j] = comb[r * kHc * kHc + j];
    }
  }
  if constexpr (kMixes) {
    // block 0, warp w < R: row w's partials, the four ranks' added in rank order, and attn::hc_finish's
    // arithmetic into pre, post and comb, which the other blocks read once their wait_all returns
    comm::wait_all(ch, s, [&] {
      if (warp >= R) return;
      float mv = 0.f;
      if (lane < 25) {
        const size_t o = moff + ((size_t)warp * kMixStride + lane) * 4;
        mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
        for (int k = 1; k < kRanks; ++k)
          mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
      }
      const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
      if (lane < kHc) pre[warp * kHc + lane] = m;
      else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
      else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
    });
    if (item) {
#pragma unroll
      for (int j = 0; j < kHc; ++j) po[j] = __ldcg(post + r * kHc + j), pr[j] = __ldcg(pre + r * kHc + j);
#pragma unroll
      for (int j = 0; j < kHc * kHc; ++j) cb[j] = __ldcg(comb + r * kHc * kHc + j);
    }
  } else {
    comm::wait_all(ch, s);
  }
  float v[N];  // the reduced sublayer output, rounded to bf16 as the standalone all-reduce (+ f32_to_bf16)
  if (item) {
    if constexpr (kF32) {
      const float4 a = comm::sum4_f32(ch, s, off);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
      comm::sum8_bf16(ch, s, off, v);
    }
  }
  comm::finish_grid(ch, s);  // thread 0 has no item
  if (!item) return;
#pragma unroll
  for (int j = 0; j < N; ++j) v[j] = bf2f(f2bf(v[j]));
  if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = pack_bf16<N>(v);
  // hc_post (attn::hc_post's arithmetic): y[i] = bf16(post[i] v + (((c0i x0 + c1i x1) + c2i x2) + c3i x3))
  float y[kHc][N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float x[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) x[c] = bf2f(reinterpret_cast<const uint16_t*>(&xin[c])[j]);
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
      float a = __fadd_rn(__fmul_rn(cb[c], x[0]), __fmul_rn(cb[4 + c], x[1]));
      a = __fadd_rn(a, __fmul_rn(cb[8 + c], x[2]));
      a = __fadd_rn(a, __fmul_rn(cb[12 + c], x[3]));
      y[c][j] = bf2f(f2bf(__fadd_rn(__fmul_rn(po[c], v[j]), a)));
    }
  }
  uint16_t* so = stream + (size_t)r * kHcDim;
#pragma unroll
  for (int c = 0; c < kHc; ++c) *reinterpret_cast<Vec*>(so + (size_t)c * kDim + d0) = pack_bf16<N>(y[c]);
  if (!yraw) return;
  // the next sublayer's collapse (attn::hc_pre without the norm): bf16(((p0 y0 + p1 y1) + p2 y2) + p3 y3)
  float a[N];
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float q = __fadd_rn(__fmul_rn(pr[0], y[0][j]), __fmul_rn(pr[1], y[1][j]));
    q = __fadd_rn(q, __fmul_rn(pr[2], y[2][j]));
    a[j] = __fadd_rn(q, __fmul_rn(pr[3], y[3][j]));
  }
  *reinterpret_cast<Vec*>(yraw + (size_t)r * kDim + d0) = pack_bf16<N>(a);
}

// The attention projections' all-gather, unpacked on the way out (ops::unpack_attn's layout).
// grid kRanks blocks (block k unpacks rank k's contribution). With chunks, the attention's mix partials
// ride along: their sums [R][kMixStride] follow the pack, and block k copies rank k's to mix[k].
__global__ void __launch_bounds__(256) k_allgather_attn(comm::DevChannel ch, const uint8_t* pack, int R, int ncomp,
                                                        uint32_t per_rank, bf16* qa, bf16* kv, float* ckv, float* csc,
                                                        const float* chunks, int nchunks, float* mix) {
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < per_rank / 16; i += gridDim.x * blockDim.x)
    reinterpret_cast<uint4*>(sb)[i] = reinterpret_cast<const uint4*>(pack)[i];
  // mix value gi % kMixStride of row gi / kMixStride (wide64: a loop past the grid's 1024 threads)
  for (int gi = blockIdx.x * blockDim.x + threadIdx.x; chunks && gi < R * kMixStride; gi += gridDim.x * blockDim.x) {
    const int v = gi % kMixStride;
    reinterpret_cast<float*>(sb + per_rank)[gi] = v < 25 ? chunk_sum(chunks, nchunks, R, gi / kMixStride, v) : 0.f;
  }
  comm::post_grid(ch, s, per_rank + (chunks ? (uint32_t)R * kMixStride * 4 : 0));
  comm::wait_all(ch, s);
  launch_dependents();
  const int k = blockIdx.x;
  const uint8_t* b = comm::src(ch, s, k);
  constexpr int cq = kQaPart / 8, ck = kKvPart / 8, cc = kCompPart / 4;  // 16-byte chunks per row
  const int per_row = cq + ck + ncomp * cc;
  for (int i = threadIdx.x; i < R * per_row; i += blockDim.x) {
    const int p = i / per_row;
    int j = i % per_row;
    const uint8_t* from;
    uint8_t* to;
    if (j < cq) {
      from = b + ((size_t)p * kQaPart + 8 * j) * 2;
      to = reinterpret_cast<uint8_t*>(qa + (size_t)p * kQLora + kQaPart * k + 8 * j);
    } else if ((j -= cq) < ck) {
      from = b + (size_t)R * kQaPart * 2 + ((size_t)p * kKvPart + 8 * j) * 2;
      to = reinterpret_cast<uint8_t*>(kv + (size_t)p * kHead + kKvPart * k + 8 * j);
    } else {
      j -= ck;
      const int which = j / cc;  // 0: ckv, 1: csc
      j %= cc;
      from = b + (size_t)R * (kQaPart + kKvPart) * 2 + (size_t)which * R * kCompPart * 4 + ((size_t)p * kCompPart + 4 * j) * 4;
      to = reinterpret_cast<uint8_t*>((which ? csc : ckv) + (size_t)p * kHead + kCompPart * k + 4 * j);
    }
    *reinterpret_cast<uint4*>(to) = comm::ld_cv16(from);
  }
  if (chunks)
    for (int i = threadIdx.x; i < R * kMixStride / 4; i += blockDim.x)
      reinterpret_cast<uint4*>(mix + (size_t)k * R * kMixStride)[i] = comm::ld_cv16(b + per_rank + 16 * i);
  comm::finish_grid(ch, s);
}

// A sublayer's mixes as a collective of their own, for a side stream: this rank's chunk sums [R][kMixStride]
// go out, and warp w < R adds row w's four in rank order and runs attn::hc_finish's arithmetic (as
// allreduce_hc_mix's hook does). One block of a warp per row of the budget RB (kLowRows: the 256 threads of
// before B4). Launched without PDL behind an event, after the kernel that finished the previous collective,
// so next_seq is this one's.
// wide64: RB = kMaxRows runs 32 warps, each over rows warp, warp + 32 (the same per-row arithmetic).
template <int RB>
__global__ void __launch_bounds__(32 * (RB < 32 ? RB : 32)) k_mix_allreduce(comm::DevChannel ch, const float* chunks,
                                                                           int nchunks, int R, const float* scale,
                                                                           const float* base, float* pre, float* post,
                                                                           float* comb) {
  const int t = threadIdx.x, lane = t & 31;
  constexpr int kNT = 32 * (RB < 32 ? RB : 32);
  constexpr int kWPB = kNT / 32;
  const int w0 = blockIdx.x * kWPB + (t >> 5);
  float sc = 0.f, bs = 0.f;
  if (w0 < R) sc = attn::hc_lane_scale(scale, lane), bs = attn::hc_lane_base(base, lane);
  const uint64_t s = comm::next_seq(ch);
  const int gstride = gridDim.x * kNT;
  for (int i = blockIdx.x * kNT + t; i < R * kMixStride; i += gstride) {
    const int v = i % kMixStride;
    reinterpret_cast<float*>(comm::send_buf(ch, s))[i] = v < 25 ? chunk_sum(chunks, nchunks, R, i / kMixStride, v) : 0.f;
  }
  comm::post_grid(ch, s, (uint32_t)R * kMixStride * 4);
  comm::wait_all(ch, s);
  for (int warp = w0; warp < R; warp += gridDim.x * kWPB) {
    float mv = 0.f;
    if (lane < 25) {
      const size_t o = ((size_t)warp * kMixStride + lane) * 4;
      mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
      for (int k = 1; k < kRanks; ++k) mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
    }
    const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
    if (lane < kHc) pre[warp * kHc + lane] = m;
    else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
    else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
  }
  comm::finish_grid(ch, s);
}

// The mixes from the four ranks' partial sums mix [kRanks][R][kMixStride], added in rank order (warp w:
// row w), with attn::hc_finish's arithmetic: allreduce_hc_mix's hook, as a kernel of its own. One block of a
// warp per row (R <= kMaxRows).
__global__ void __launch_bounds__(32 * kDecodeRows) k_mix_ranks(const float* mix, int R, const float* scale,
                                                                const float* base, float* pre, float* post, float* comb) {
  const int lane = threadIdx.x & 31;
  const float sc = attn::hc_lane_scale(scale, lane), bs = attn::hc_lane_base(base, lane);
  const int w0 = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  for (int warp = w0; warp < R; warp += gridDim.x * (blockDim.x >> 5)) {  // Wave 1F: multi-block across SMs
  float mv = 0.f;
  if (lane < 25) {
    mv = mix[warp * kMixStride + lane];
#pragma unroll
    for (int k = 1; k < kRanks; ++k) mv = __fadd_rn(mv, mix[((size_t)k * R + warp) * kMixStride + lane]);
  }
  const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
  if (lane < kHc) pre[warp * kHc + lane] = m;
  else if (lane < 2 * kHc) post[warp * kHc + lane - kHc] = m;
  else if (lane < kMix) comb[warp * kHc * kHc + lane - 2 * kHc] = m;
  }
}

// wide64: k_allreduce_hc for 17..kMaxRows rows. The same per-item arithmetic as k_allreduce_hc (so the same bits),
// the items in a loop over 1023 threads (warp 0 keeps no item, as there), the mixes' hook a loop over the rows.
constexpr int kWideThreads = 1024;
template <bool kF32, bool kMixes>
__global__ void __launch_bounds__(kWideThreads)
    k_allreduce_hc_wide(comm::DevChannel ch, const uint8_t* part, int R, const float* chunks, int nchunks,
                        const float* scale, const float* base, const uint16_t* res, float* pre, float* post, float* comb,
                        uint16_t* stream, uint16_t* yraw, uint16_t* sub) {
  constexpr int N = kF32 ? 4 : 8, kItems = kArCols / N, ES = kF32 ? 4 : 2;
  using Vec = BfVec<N>;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  constexpr int kNW = kWideThreads / 32;
  float sc = 0.f, bs = 0.f;
  if (kMixes && blockIdx.x == 0) {
    sc = attn::hc_lane_scale(scale, lane);
    bs = attn::hc_lane_base(base, lane);
  }
  wait_prev();
  const uint64_t s = comm::next_seq(ch);
  uint8_t* sb = comm::send_buf(ch, s);
  const int nitems = R * kItems;
  for (int i = t - 32; i < nitems; i += kWideThreads - 32) {
    if (i < 0) continue;
    const int r = i / kItems, d0 = blockIdx.x * kArCols + (i % kItems) * N;
    const size_t off = ((size_t)r * kDim + d0) * ES;
    *reinterpret_cast<uint4*>(sb + off) = *reinterpret_cast<const uint4*>(part + off);
  }
  const size_t moff = (size_t)R * kDim * ES;
  if (kMixes)
    for (int rb = blockIdx.x; rb < R; rb += gridDim.x)
      if (t < 25) reinterpret_cast<float*>(sb + moff)[rb * kMixStride + t] = chunk_sum(chunks, nchunks, R, rb, t);
  comm::post_grid(ch, s, (uint32_t)(moff + (kMixes ? (size_t)R * kMixStride * 4 : 0)));
  launch_dependents();
  if constexpr (kMixes) {
    comm::wait_all(ch, s, [&] {
      for (int w = warp; w < R; w += kNW) {
        float mv = 0.f;
        if (lane < 25) {
          const size_t o = moff + ((size_t)w * kMixStride + lane) * 4;
          mv = __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, 0) + o));
#pragma unroll
          for (int k = 1; k < kRanks; ++k)
            mv = __fadd_rn(mv, __ldcv(reinterpret_cast<const float*>(comm::src(ch, s, k) + o)));
        }
        const float m = attn::hc_sinkhorn_warp(mv, lane, sc, bs);
        if (lane < kHc) pre[w * kHc + lane] = m;
        else if (lane < 2 * kHc) post[w * kHc + lane - kHc] = m;
        else if (lane < kMix) comb[w * kHc * kHc + lane - 2 * kHc] = m;
      }
    });
  } else {
    comm::wait_all(ch, s);
  }
  for (int i = t - 32; i < nitems; i += kWideThreads - 32) {
    if (i < 0) continue;
    const int r = i / kItems, d0 = blockIdx.x * kArCols + (i % kItems) * N;
    const size_t off = ((size_t)r * kDim + d0) * ES;
    float v[N];
    if constexpr (kF32) {
      const float4 a = comm::sum4_f32(ch, s, off);
      v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    } else {
      comm::sum8_bf16(ch, s, off, v);
    }
    const Vec sv = pack_bf16<N>(v);
    if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
    if constexpr (N == 8) {
      hc_post_pre_u2<kMixes>(make_uint2(sv.x, sv.y), r, d0, res, post, comb, pre, stream, yraw);
      hc_post_pre_u2<kMixes>(make_uint2(sv.z, sv.w), r, d0 + 4, res, post, comb, pre, stream, yraw);
    } else {
      hc_post_pre_u2<kMixes>(sv, r, d0, res, post, comb, pre, stream, yraw);
    }
  }
  comm::finish_grid(ch, s);
}

template <bool kF32, bool kMixes>
void launch_allreduce_hc(const comm::DevChannel& ch, const void* part, int R, const float* chunks, int nchunks,
                         const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                         bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  const size_t bytes = (size_t)R * kDim * (kF32 ? 4 : 2) + (kMixes ? (size_t)R * kMixStride * 4 : 0);
  if (R < 1 || R > kMaxRows || bytes > ch.cap || (kMixes && (nchunks < 1 || nchunks > kMaxChunks)))
    die("allreduce_hc: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  if (R <= kLowRows)
    attn::launch(k_allreduce_hc<kF32, kMixes, kLowRows>, dim3(kArGrid), dim3((ArShape<kF32, kLowRows>::kThreads)), 0, s,
                 true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  else if (R > kDecodeRows)
    attn::launch(k_allreduce_hc_wide<kF32, kMixes>, dim3(kArGrid), dim3(kWideThreads), 0, s, true, ch,
                 static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
  else
    attn::launch(k_allreduce_hc<kF32, kMixes, kDecodeRows>, dim3(kArGrid), dim3((ArShape<kF32, kDecodeRows>::kThreads)), 0, s,
                 true, ch, static_cast<const uint8_t*>(part), R, chunks, nchunks, scale, base,
                 reinterpret_cast<const uint16_t*>(res), pre, post, comb, reinterpret_cast<uint16_t*>(stream),
                 reinterpret_cast<uint16_t*>(yraw), reinterpret_cast<uint16_t*>(sub));
}

}  // namespace

template <bool kInF32, bool kBf16Wire>
__global__ void __launch_bounds__(1024)
    k_allreduce_bulk_hc(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                        const uint16_t* __restrict__ res, const float* __restrict__ post,
                        const float* __restrict__ comb, const float* __restrict__ pre,
                        uint16_t* __restrict__ stream, uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  static_assert(kDim % N == 0, "kDim aligned to bulk vector width");
  wait_prev();  // PDL: part/res and the ring's seq are ready before we read them or call next_seq
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part) + i * (size_t)(chunk / 8);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const float4 a = fin[2 * j], b = fin[2 * j + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      const uint4* cin = reinterpret_cast<const uint4*>(part) + i * (size_t)(chunk / 16);
      for (uint32_t j = t0; j < chunks; j += stride) sb[j] = cin[j];
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const uint32_t elem = (uint32_t)(elem_base + ((size_t)k * qchunks + j) * N);
        const int r = (int)(elem / (uint32_t)kDim), d0 = (int)(elem % (uint32_t)kDim);
        if (sub) *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        if constexpr (N == 8) {
          hc_post_pre_u2<false>(make_uint2(sv.x, sv.y), r, d0, res, post, comb, pre, stream, yraw);
          hc_post_pre_u2<false>(make_uint2(sv.z, sv.w), r, d0 + 4, res, post, comb, pre, stream, yraw);
        } else {
          hc_post_pre_u2<false>(sv, r, d0, res, post, comb, pre, stream, yraw);
        }
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
  launch_dependents();  // after the final stream/yraw writes (all blocks)
}

void allreduce_bulk_hc(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R, const bf16* res,
                       const float* post, const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub,
                       cudaStream_t s) {
  static const int blocks = [] {
    int b = getenv("DSGB10_WIDE_AR_BLOCKS") ? atoi(getenv("DSGB10_WIDE_AR_BLOCKS")) : 32;
    return b < 1 ? 1 : b > 48 ? 48 : b;
  }();
  if (R < 1 || R > kMaxRows) die("allreduce_bulk_hc: %d rows", R);
  const bool wire_bf16 = !f32 || bf16_wire;
  const size_t nbytes = (size_t)R * kDim * (wire_bf16 ? 2 : 4);
  static const uint32_t env_chunk = [] {
    const char* e = getenv("DSGB10_BULK_CHUNK");
    return (e && *e) ? (uint32_t)std::strtoul(e, nullptr, 0) : 0u;
  }();
  const uint32_t mask = wire_bf16 ? 63u : 127u;
  const uint32_t raw_cap = (env_chunk && env_chunk < ch.cap) ? env_chunk : ch.cap;
  uint32_t chunk = raw_cap & ~mask;
  if (chunk < 128u) chunk = ch.cap & ~mask;
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub);
  const bool pdl = bulk_pdl_enabled();
  if (!f32)
    attn::launch(k_allreduce_bulk_hc<false, true>, dim3(blocks), dim3(1024), 0, s, pdl, ch, p, nbytes, chunk, r, post,
                 comb, pre, st_o, yr_o, sb_o);
  else if (bf16_wire)
    attn::launch(k_allreduce_bulk_hc<true, true>, dim3(blocks), dim3(1024), 0, s, pdl, ch, p, nbytes, chunk, r, post,
                 comb, pre, st_o, yr_o, sb_o);
  else
    attn::launch(k_allreduce_bulk_hc<true, false>, dim3(blocks), dim3(1024), 0, s, pdl, ch, p, nbytes, chunk, r, post,
                 comb, pre, st_o, yr_o, sb_o);
  CUDA_CHECK(cudaGetLastError());
}

__device__ __forceinline__ bool glp_strip_row_on(const StepIn* in_d, int r) {
  if (in_d == nullptr) return true;
  if (!(r < in_d->rows)) return false;
  int s = in_d->sess[r];
  s = s < 0 ? 0 : (s >= kMaxSess ? kMaxSess - 1 : s);
  return (in_d->samp[s].top_k & kSampGlp) != 0;
}

template <bool kInF32, bool kBf16Wire>
__global__ void __launch_bounds__(1024)
    k_allreduce_bulk_hc_strip(comm::DevChannel ch, const uint8_t* __restrict__ part, size_t nbytes, uint32_t chunk,
                              int col0, int cols, int part_stride, int part_col0, const uint16_t* __restrict__ res,
                              const float* __restrict__ post, const float* __restrict__ comb,
                              const float* __restrict__ pre, uint16_t* __restrict__ stream,
                              uint16_t* __restrict__ yraw, uint16_t* __restrict__ sub,
                              const StepIn* __restrict__ glp_in_d) {
  constexpr bool kWireBf16 = !kInF32 || kBf16Wire;
  constexpr int N = kWireBf16 ? 8 : 4;
  using Vec = std::conditional_t<kWireBf16, uint4, uint2>;
  wait_prev();  // PDL: part/res and the ring's seq are ready before we read them or call next_seq
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    if constexpr (kInF32 && kBf16Wire) {
      const float4* fin = reinterpret_cast<const float4*>(part);
      for (uint32_t j = t0; j < chunks; j += stride) {
        const uint32_t elem = (uint32_t)(elem_base + (size_t)j * 8);
        const int r = (int)(elem / (uint32_t)cols), d_rel = (int)(elem % (uint32_t)cols);
        const size_t idx4 = ((size_t)r * part_stride + part_col0 + d_rel) >> 2;
        const float4 a = fin[idx4], b = fin[idx4 + 1];
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a.x, a.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a.z, a.w);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(b.x, b.y);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(b.z, b.w);
        sb[j] = make_uint4(*(const uint32_t*)&b0, *(const uint32_t*)&b1, *(const uint32_t*)&b2, *(const uint32_t*)&b3);
      }
    } else {
      constexpr int kElemBytes = kInF32 ? 4 : 2;
      for (uint32_t j = t0; j < chunks; j += stride) {
        const uint32_t elem = (uint32_t)(elem_base + (size_t)j * N);
        const int r = (int)(elem / (uint32_t)cols), d_rel = (int)(elem % (uint32_t)cols);
        const size_t off = ((size_t)r * part_stride + part_col0 + d_rel) * kElemBytes;
        sb[j] = *reinterpret_cast<const uint4*>(part + off);
      }
    }
    comm::post_grid(ch, s, len(i), comm::kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    comm::wait_all(ch, s);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    if constexpr (kWireBf16) {
      uint4* red = reinterpret_cast<uint4*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        uint32_t w[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * m], f[2 * m + 1]);
          w[m] = *(const uint32_t*)&b;
        }
        red[j] = make_uint4(w[0], w[1], w[2], w[3]);
      }
      comm::post_grid(ch, s + 1, len(i) / 4);
    } else {
      uint2* red = reinterpret_cast<uint2*>(comm::send_buf(ch, s + 1));
      for (uint32_t j = t0; j < qchunks; j += stride) {
        const float4 a = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        const __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                    __float2bfloat16_rn(a.w)};
        red[j] = *(const uint2*)b;
      }
      comm::post_grid(ch, s + 1, len(i) / 8);
    }
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / 64;
    const size_t elem_base = i * (size_t)(kWireBf16 ? (chunk / 2) : (chunk / 4));
    for (int k = 0; k < kRanks; ++k) {
      const uint8_t* p = comm::src(ch, s + 1, k);
      for (uint32_t j = t0; j < qchunks; j += stride) {
        Vec sv;
        if constexpr (kWireBf16) sv = comm::ld_cv16(p + (size_t)j * 16);
        else sv = __ldcv(reinterpret_cast<const uint2*>(p) + j);
        const uint32_t elem = (uint32_t)(elem_base + ((size_t)k * qchunks + j) * N);
        const int r = (int)(elem / (uint32_t)cols), d0 = col0 + (int)(elem % (uint32_t)cols);
        if (sub && glp_strip_row_on(glp_in_d, r))
          *reinterpret_cast<Vec*>(sub + (size_t)r * kDim + d0) = sv;
        if constexpr (N == 8) {
          hc_post_pre_u2<false>(make_uint2(sv.x, sv.y), r, d0, res, post, comb, pre, stream, yraw);
          hc_post_pre_u2<false>(make_uint2(sv.z, sv.w), r, d0 + 4, res, post, comb, pre, stream, yraw);
        } else {
          hc_post_pre_u2<false>(sv, r, d0, res, post, comb, pre, stream, yraw);
        }
      }
    }
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; ++i) {
    const uint64_t s = s0 + 2 * i;
    comm::wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  comm::finish_grid(ch, s0 + 2 * nchunks - 1);
  launch_dependents();  // after the final stream/yraw writes (all blocks)
}

void allreduce_bulk_hc_strip(const comm::DevChannel& ch, const void* part, bool f32, bool bf16_wire, int R, int col0,
                             int cols, int part_stride, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* stream, bf16* yraw, bf16* sub, int blocks, cudaStream_t s,
                             const StepIn* glp_in_d) {
  if (R < 1 || R > kMaxRows) die("allreduce_bulk_hc_strip: %d rows", R);
  if (col0 < 0 || (col0 & 7) || cols < 128 || (cols & 127) || col0 + cols > kDim)
    die("allreduce_bulk_hc_strip: bad strip col0=%d cols=%d", col0, cols);
  const int b = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const bool wire_bf16 = !f32 || bf16_wire;
  const size_t nbytes = (size_t)R * cols * (wire_bf16 ? 2 : 4);
  if (nbytes % (wire_bf16 ? 64 : 128))
    die("allreduce_bulk_hc_strip: unaligned nbytes=%zu (R=%d cols=%d)", nbytes, R, cols);
  static const uint32_t env_chunk = [] {
    const char* e = getenv("DSGB10_BULK_CHUNK");
    return (e && *e) ? (uint32_t)std::strtoul(e, nullptr, 0) : 0u;
  }();
  const uint32_t mask = wire_bf16 ? 63u : 127u;
  const uint32_t raw_cap = (env_chunk && env_chunk < ch.cap) ? env_chunk : ch.cap;
  uint32_t chunk = raw_cap & ~mask;
  if (chunk < 128u) chunk = ch.cap & ~mask;
  const int part_col0 = (part_stride == kDim) ? col0 : 0;
  const uint8_t* p = static_cast<const uint8_t*>(part);
  const uint16_t* r = reinterpret_cast<const uint16_t*>(res);
  uint16_t* st_o = reinterpret_cast<uint16_t*>(stream);
  uint16_t* yr_o = reinterpret_cast<uint16_t*>(yraw);
  uint16_t* sb_o = reinterpret_cast<uint16_t*>(sub);
  const bool pdl = bulk_pdl_enabled();
  if (!f32)
    attn::launch(k_allreduce_bulk_hc_strip<false, true>, dim3(b), dim3(1024), 0, s, pdl, ch, p, nbytes, chunk, col0, cols,
                 part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o, glp_in_d);
  else if (bf16_wire)
    attn::launch(k_allreduce_bulk_hc_strip<true, true>, dim3(b), dim3(1024), 0, s, pdl, ch, p, nbytes, chunk, col0, cols,
                 part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o, glp_in_d);
  else
    attn::launch(k_allreduce_bulk_hc_strip<true, false>, dim3(b), dim3(1024), 0, s, pdl, ch, p, nbytes, chunk, col0, cols,
                 part_stride, part_col0, r, post, comb, pre, st_o, yr_o, sb_o, glp_in_d);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_hc(const comm::DevChannel& ch, const void* part, bool f32, int R, const bf16* res, const float* post,
                  const float* comb, const float* pre, bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  float *pr = const_cast<float*>(pre), *po = const_cast<float*>(post), *cb = const_cast<float*>(comb);
  if (f32) launch_allreduce_hc<true, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, stream, yraw, sub, s);
  else launch_allreduce_hc<false, false>(ch, part, R, nullptr, 0, nullptr, nullptr, res, pr, po, cb, stream, yraw, sub, s);
}

void allreduce_hc_mix(const comm::DevChannel& ch, const void* part, bool f32, int R, const float* chunks, int nchunks,
                      const float* scale, const float* base, const bf16* res, float* pre, float* post, float* comb,
                      bf16* stream, bf16* yraw, bf16* sub, cudaStream_t s) {
  if (f32) launch_allreduce_hc<true, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw, sub, s);
  else launch_allreduce_hc<false, true>(ch, part, R, chunks, nchunks, scale, base, res, pre, post, comb, stream, yraw, sub, s);
}

void allgather_attn(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, bf16* qa, bf16* kv, float* ckv,
                    float* csc, cudaStream_t s) {
  const size_t bytes = attn_pack_bytes(R, ncomp);
  if (R < 1 || R > kMaxRows || ncomp < 0 || ncomp > 2 || bytes > ch.cap)
    die("allgather_attn: %d rows, ncomp %d, %zu bytes (cap %u)", R, ncomp, bytes, ch.cap);
  attn::launch(k_allgather_attn, dim3(kRanks), dim3(256), 0, s, true, ch, pack, R, ncomp,
               (uint32_t)bytes, qa, kv, ckv, csc, nullptr, 0, nullptr);
}

void allgather_attn_mix(const comm::DevChannel& ch, const uint8_t* pack, int R, int ncomp, const float* chunks,
                        int nchunks, bf16* qa, bf16* kv, float* ckv, float* csc, float* mix, cudaStream_t s) {
  const size_t bytes = attn_pack_bytes(R, ncomp) + (size_t)R * kMixStride * 4;
  if (R < 1 || R > kMaxRows || nchunks < 1 || nchunks > kMaxChunks || bytes > ch.cap)
    die("allgather_attn_mix: %d rows, %d chunks, %zu bytes (cap %u)", R, nchunks, bytes, ch.cap);
  attn::launch(k_allgather_attn, dim3(kRanks), dim3(256), 0, s, true, ch, pack, R, ncomp,
               (uint32_t)attn_pack_bytes(R, ncomp), qa, kv, ckv, csc, chunks, nchunks, mix);
}

void mix_allreduce(const comm::DevChannel& ch, const float* chunks, int nchunks, int R, const float* scale,
                   const float* base, float* pre, float* post, float* comb, cudaStream_t s) {
  if (R < 1 || R > kMaxRows || nchunks < 1 || nchunks > kMaxChunks || (size_t)R * kMixStride * 4 > ch.cap)
    die("mix_allreduce: %d rows, %d chunks (cap %u)", R, nchunks, ch.cap);
  if (R <= kLowRows)
    attn::launch(k_mix_allreduce<kLowRows>, dim3(1), dim3(32 * kLowRows), 0, s, false, ch, chunks, nchunks, R, scale, base,
                 pre, post, comb);
  else if (R <= kDecodeRows)
    attn::launch(k_mix_allreduce<kDecodeRows>, dim3(1), dim3(32 * kDecodeRows), 0, s, false, ch, chunks, nchunks, R, scale,
                 base, pre, post, comb);
  else {
    // Single-block side-stream collective: overlaps moe_prefill with 0 exposed latency and zero grid-barrier SM starvation risk
    attn::launch(k_mix_allreduce<kMaxRows>, dim3(1), dim3(32 * 32), 0, s, false, ch, chunks, nchunks, R, scale, base, pre,
                 post, comb);
  }
}

void mix_ranks(const float* mix, int R, const float* scale, const float* base, float* pre, float* post, float* comb,
               cudaStream_t s) {
  if (R < 1 || R > kMaxRows) die("mix_ranks: %d rows", R);
  const int wpb = std::min(R, kDecodeRows);
  const int nb = std::min((R + wpb - 1) / wpb, 2);
  attn::launch(k_mix_ranks, dim3(nb), dim3(32 * wpb), 0, s, false, mix, R, scale, base, pre, post, comb);
}

}  // namespace model::ops
