// FP8 x FP8 block-scaled GEMV for a few activation rows (decode / verify).
//
// Tensor-core version: each warp owns MT tiles of 8 weight rows and a range of k (split-K across
// the warps of a CTA). One m16n8k32 block-scaled MMA per (tile, k-block): A = the activation rows
// (rows >= M are zero; up to 8 rows so are 8..15), B = 8 weight rows. The k order inside a block is permuted so that
// loads are 16 bytes wide and coalesced; the scales are per block, so the permutation is invisible
// in the result. Several weight matrices sharing an input can go in one launch (segments).
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5c_codec.cuh"

#include <algorithm>

namespace dsk {

namespace {

constexpr int kU = 4;

__device__ __forceinline__ uint4 ldg_stream128_ef(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}  // 64-byte steps loaded per batch: MT * kU 16-byte loads in flight per lane

struct Segs {
  Fp8Seg s[kMaxSegs];
  int row0[kMaxSegs + 1];  // prefix sums of N
  int n;
};

// Activations and their scales are read through L1 (they are tiny and every warp reuses them);
// weights stream past L1. Shared memory holds the cross-warp (split-K) partial sums and, with NORM,
// the activations: each CTA computes RMSNorm + act_quant of x itself, while its first weights load.
// RB: the rows it is built for, 8 (k_gemv_fp8) or 16 (k_gemv_fp8_r16: rows 8..15 in the MMAs' upper
// half, lane group g has rows g and g + 8, the odd lanes give row g + 8's scales; the same weight loads
// and MMAs, the activations of half a batch of steps at a time).
// Low-register, load-balanced bit-exact RMSNorm + FP8 quant prologue.
// Pass 1 keeps stride-nt per-row order (100% bit-exact with rmsnorm_scale);
// Pass 2 flattens (row, c) across all threads (100% warp utilization, 2x load pipelining, row-owner global writes).
template <int RB>
__device__ __forceinline__ void rmsnorm_rows_fp8(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                 int M, int K, float eps, float* red, __nv_bfloat16* gy,
                                                 uint8_t* sq, int ldq, uint8_t* ss, uint8_t* gq, uint8_t* gqs) {
  rmsnorm_scale<RB>(x, K, M, K, eps, red);
  const int nc = K / 8, tid = threadIdx.x, nt = blockDim.x;
  const bool multi_owner = gridDim.x >= (unsigned)M;
  const int bid = (int)blockIdx.x;
  const int tot = M * nc;
  const int step_r = nt / nc, step_c = nt - step_r * nc;
  int r0 = tid / nc, c0 = tid - r0 * nc;
  auto do_one = [&](int row, int c, uint4 v, uint4 wv) {
    const float r = red[256 + row];
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
      y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
    }
    const bool owner = multi_owner ? (bid == row) : (bid == 0);
    if (owner && gy) {
      uint4 o;
      o.x = pack_bf16x2(y[0], y[1]), o.y = pack_bf16x2(y[2], y[3]);
      o.z = pack_bf16x2(y[4], y[5]), o.w = pack_bf16x2(y[6], y[7]);
      *reinterpret_cast<uint4*>(gy + (size_t)row * K + 8 * c) = o;
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                       fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                                e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
    *reinterpret_cast<uint2*>(sq + (size_t)row * ldq + 8 * c) = qv;
    if (owner && gq) *reinterpret_cast<uint2*>(gq + (size_t)row * K + 8 * c) = qv;
    if ((tid & 3) == 0) {
      ss[(size_t)row * (K / 32) + (c >> 2)] = (uint8_t)e;
      if (owner && gqs) gqs[(size_t)row * (K / 32) + (c >> 2)] = (uint8_t)e;
    }
  };
  auto adv = [&](int& r, int& c) {
    r += step_r;
    c += step_c;
    if (c >= nc) { c -= nc; ++r; }
  };
  for (int idx = tid; idx < tot; idx += 2 * nt) {
    int r1 = r0, c1 = c0;
    adv(r1, c1);
    const bool has1 = idx + nt < tot;
    const uint4 v0 = *reinterpret_cast<const uint4*>(x + (size_t)r0 * K + 8 * c0);
    const uint4 w0 = *reinterpret_cast<const uint4*>(w + 8 * c0);
    uint4 v1 = make_uint4(0, 0, 0, 0), w1 = v1;
    if (has1) {
      v1 = *reinterpret_cast<const uint4*>(x + (size_t)r1 * K + 8 * c1);
      w1 = *reinterpret_cast<const uint4*>(w + 8 * c1);
    }
    do_one(r0, c0, v0, w0);
    if (has1) do_one(r1, c1, v1, w1);
    r0 = r1; c0 = c1;
    adv(r0, c0);
  }
}

template <int MT, bool TILED, bool NORM, int RB>
__device__ __forceinline__ void gemv_fp8_body(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                                              const Segs& segs, int K, int wn, int wk, NormIn nin) {
  extern __shared__ float red[];  // [wk][RB][rows_cta] (>= 256 + RB); NORM: then q [M][K + 32], s [M][K/32]
  constexpr bool kHi = RB > kLowRows;
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int r_cta = blockIdx.x * rows_cta;
  int si = 0;
  while (si + 1 < segs.n && r_cta >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ W = segs.s[si].W;
  const uint8_t* __restrict__ S = segs.s[si].S;
  const int N = segs.s[si].N;
  const int n_cta = r_cta - segs.row0[si];
  const int n0 = n_cta + wi_n * 8 * MT;
  const int KB = K / 32;

  // 64-byte steps (two k-blocks): lane (g, t) loads 16 bytes of its row at 16t, then trades half
  // with lane t^2 so that it holds 8 bytes of each block at offset 16(t&1) + 8(t>>1).
  const int P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  float c[MT][4];
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
    int n = n0 + 8 * i;
    n = n < N ? n : 0;
    // natural: row-major [N][K]; tiled: [N/8][K/64][8 rows][64 bytes], so a warp's 16-byte loads
    // for one 64-byte step of 8 rows are 512 contiguous bytes
    wrow[i] = TILED ? W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t : W + (size_t)(n + g) * K + 16 * t;
    srow[i] = S + (size_t)(n / 32) * KB;
  }
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && g + 8 < M;
  const int red_n = max(wk * RB * rows_cta, 256 + RB), ldq = NORM ? K + 32 : K;  // +32: no bank conflicts
  uint8_t* sq = reinterpret_cast<uint8_t*>(red + red_n);
  uint8_t* ss = sq + (size_t)M * ldq;
  const uint8_t* arow = (NORM ? sq : xq) + (size_t)(arow_live ? g : 0) * ldq + off;
  const uint8_t* srowa = (NORM ? ss : xs) + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;
  // kHi: row g + 8, and the scale row this lane gives the MMA (row g + 8 for odd lanes)
  const uint8_t* arow2 = (NORM ? sq : xq) + (size_t)(arow_live2 ? g + 8 : 0) * ldq + off;
  const uint8_t* srowm = odd ? (NORM ? ss : xs) + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  const bool slive = odd ? arow_live2 : arow_live;

  // Software pipeline: the weights of the next batch are in flight while this one computes. The
  // first batch is requested before waiting on the previous kernel (PDL), since weights never
  // depend on it.
  // Per-MT prefetch depth (STACK:0 across MT=1,2,4) + packed uint16_t dual scale loads with hardware mma_e4m3_e4m3_b<0/1>.
  constexpr int KU = MT == 1 ? kU : (MT == 2 ? 2 : 1);
  uint4 ba[KU][MT], bb[KU][MT];
  auto load_w = [&](uint4 (&b)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) b[u][i] = ldg_stream128(wrow[i] + (p + u) * (TILED ? 512 : 64));
  };
  auto comp8 = [&](const uint4 (&b)[KU][MT], int p) {  // up to 8 rows
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int kb = 2 * (p + u);
      uint2 a[2];
      uint32_t sfa16;
      if constexpr (NORM) {
        a[0] = arow_live ? *reinterpret_cast<const uint2*>(arow + kb * 32) : make_uint2(0, 0);
        a[1] = arow_live ? *reinterpret_cast<const uint2*>(arow + (kb + 1) * 32) : make_uint2(0, 0);
        sfa16 = (odd || !arow_live) ? 0x7F7Fu : (uint32_t)*reinterpret_cast<const uint16_t*>(srowa + kb);
      } else {
        a[0] = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
        a[1] = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32)) : make_uint2(0, 0);
        sfa16 = (odd || !arow_live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srowa + kb));
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb));
        const uint4 w = b[u][i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3_b<0>(c[i], a[0].x, 0u, a[0].y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
        mma_e4m3_e4m3_b<1>(c[i], a[1].x, 0u, a[1].y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
      }
    }
  };
  // 9..16 rows: packed uint16_t dual scale loads + hardware Blackwell mma_e4m3_e4m3_b<0/1> (0-bit diff, lower reg)
  auto comp16 = [&](const uint4 (&b)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int kb = 2 * (p + u);
      uint2 a0 = make_uint2(0, 0), a1 = a0, d0 = a0, d1 = a0;
      uint32_t sfa16;
      if constexpr (NORM) {
        if (arow_live) {
          a0 = *reinterpret_cast<const uint2*>(arow + kb * 32);
          a1 = *reinterpret_cast<const uint2*>(arow + (kb + 1) * 32);
        }
        if (arow_live2) {
          d0 = *reinterpret_cast<const uint2*>(arow2 + kb * 32);
          d1 = *reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32);
        }
        sfa16 = slive ? (uint32_t)*reinterpret_cast<const uint16_t*>(srowm + kb) : 0x7F7Fu;
      } else {
        if (arow_live) {
          a0 = __ldg(reinterpret_cast<const uint2*>(arow + kb * 32));
          a1 = __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32));
        }
        if (arow_live2) {
          d0 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32));
          d1 = __ldg(reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32));
        }
        sfa16 = slive ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srowm + kb)) : 0x7F7Fu;
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb));
        const uint4 w = b[u][i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3_b<0>(c[i], a0.x, d0.x, a0.y, d0.y, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
        mma_e4m3_e4m3_b<1>(c[i], a1.x, d1.x, a1.y, d1.y, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
      }
    }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], int p) {
    if constexpr (kHi) comp16(b, p);
    else comp8(b, p);
  };
  // Dual-weight register preload (pre2) before pdl_wait() (0-bit identical; inspired by https://github.com/blaesus/dsgx10).
  load_w(ba, p0);
  if (p0 + KU < p1) load_w(bb, p0 + KU);
  if constexpr (NORM) {
    if ((lane & (TILED ? 7 : 3)) == 0) {
      const int p_end = min(p1, p0 + 2 * KU + 16);
      for (int p = p0 + 2 * KU; p < p_end; ++p)
#pragma unroll
        for (int i = 0; i < MT; ++i)
          asm volatile("prefetch.global.L2 [%0];" :: "l"(wrow[i] + p * (TILED ? 512 : 64)));
    }
  }
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_rows_fp8<RB>(nin.x, nin.w, M, K, nin.eps, red, nin.y, sq, ldq, ss, nin.q, nin.qs);
    __syncthreads();
  }
  for (int p = p0; p < p1; p += 2 * KU) {
    comp(ba, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
    comp(bb, p + KU);
    if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
  }

  // Partial sums per k-slice -> smem [wk][m][row], then a fixed-order sum over the slices.
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    int r = wi_n * 8 * MT + 8 * i + 2 * t;
    *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[i][0], c[i][1]);
    if constexpr (kHi)
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g + 8) * rows_cta + r]) = make_float2(c[i][2], c[i][3]);
  }
  __syncthreads();
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    if (n_cta + r2 >= N) continue;
    float v0 = 0.f, v1 = 0.f;
    for (int j = 0; j < wk; ++j) {
      const float2 p = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += p.x;
      v1 += p.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int MT, bool TILED, bool NORM>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                   int M, Segs segs, int K, int wn, int wk, NormIn nin) {
  gemv_fp8_body<MT, TILED, NORM, kLowRows>(xq, xs, M, segs, K, wn, wk, nin);
}

// 9..16 rows, one tile per warp. (512, 1): up to 128 registers.
template <bool TILED, bool NORM>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8_r16(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                          int M, Segs segs, int K, int wn, int wk, NormIn nin) {
  gemv_fp8_body<1, TILED, NORM, kMaxRows>(xq, xs, M, segs, K, wn, wk, nin);
}

template <int MT, bool TILED, bool NORM, int RB>
constexpr auto gemv_fp8_kernel() {
  if constexpr (RB == kLowRows) return k_gemv_fp8<MT, TILED, NORM>;
  else return k_gemv_fp8_r16<TILED, NORM>;
}

// exact wide: the row-group GEMV for wide steps (17..64 rows). k_gemv_fp8_r16 (one tile per warp) for G groups of 16
// activation rows in one launch: every weight step is loaded once (the 16-row kernel's loads), then each group's MMAs
// run on it. A row keeps the 16-row kernel's arithmetic: its warp's k slice, the MMAs in step order, the fixed-order
// sum over the slices, one bf16 rounding. So the outputs are those of G calls of at most 16 rows (and of 8-row calls),
// bit for bit, for 1/G of the weight bytes.
template <bool TILED, int G, int MT>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8_rg(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                         int M, Segs segs, int K, int wn, int wk) {
  constexpr int RB = kMaxRows, KUL = (MT == 1 && G <= 2) ? kU : (MT == 1 ? 2 : 1);  // zero-spill register budget
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int r_cta = blockIdx.x * rows_cta;
  int si = 0;
  while (si + 1 < segs.n && r_cta >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ W = segs.s[si].W;
  const uint8_t* __restrict__ S = segs.s[si].S;
  const int N = segs.s[si].N;
  const int n_cta = r_cta - segs.row0[si];
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  // Per-warp row bases for the MT == 2 && G >= 4 wide branch: kept in shared memory (volatile
  // so the loop reloads them) instead of 4 live 64-bit registers across the p loop, which
  // spilled 8 bytes at REG:128 / STACK:8 with c[4][2][4].
  __shared__ const uint8_t* volatile s_wbase[16][MT];
  __shared__ const uint8_t* volatile s_sbase[16][MT];
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
  if constexpr (!(MT == 2 && G >= 4)) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      int n = n_cta + wi_n * 8 * MT + 8 * i;
      n = n < N ? n : 0;
      wrow[i] = TILED ? W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t : W + (size_t)(n + g) * K + 16 * t;
      srow[i] = S + (size_t)(n / 32) * KB;
    }
  }
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool odd = lane & 1, lo = t < 2;
  const uint8_t* xa = xq + (size_t)g * K + off;                 // group 0's row g; row g + 8 at + 8 K, group q at + 16 q K
  const uint8_t* xsm = xs + (size_t)(odd ? g + 8 : g) * KB;     // the scale row this lane gives the MMA
  uint32_t lm = 0, lm2 = 0;                                     // bit q: group q's row g / g + 8 is live
#pragma unroll
  for (int q = 0; q < G; ++q) {
    const int mq = M - RB * q;
    lm |= (uint32_t)(g < mq) << q, lm2 |= (uint32_t)(g + 8 < mq) << q;
  }
  float c[G][MT][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) c[q][i][0] = c[q][i][1] = c[q][i][2] = c[q][i][3] = 0.f;

  auto comp_step = [&](int p, int i, uint4 w, const uint8_t* srow_i) {
    const int kb = 2 * p;
    const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow_i + kb));
    const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    const uint32_t b00 = lo ? w.x : r0, b01 = lo ? w.y : r1, b10 = lo ? r0 : w.z, b11 = lo ? r1 : w.w;
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const bool v1 = lm >> q & 1u, v2 = lm2 >> q & 1u, sv = odd ? v2 : v1;
      const uint8_t* ar = xa + (size_t)q * RB * K + kb * 32;
      const uint32_t f16 = sv ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(xsm + (size_t)q * RB * KB + kb)) : 0x7F7Fu;
      {
        const uint2 a0 = v1 ? __ldg(reinterpret_cast<const uint2*>(ar)) : make_uint2(0, 0);
        const uint2 d0 = v2 ? __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * K)) : make_uint2(0, 0);
        mma_e4m3_e4m3_b<0>(c[q][i], a0.x, d0.x, a0.y, d0.y, b00, b01, f16, sfb16);
      }
      {
        const uint2 a1 = v1 ? __ldg(reinterpret_cast<const uint2*>(ar + 32)) : make_uint2(0, 0);
        const uint2 d1 = v2 ? __ldg(reinterpret_cast<const uint2*>(ar + (size_t)8 * K + 32)) : make_uint2(0, 0);
        mma_e4m3_e4m3_b<1>(c[q][i], a1.x, d1.x, a1.y, d1.y, b10, b11, f16, sfb16);
      }
    }
  };
  if constexpr (MT == 2 && G >= 4) {
    pdl_launch_dependents();
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        int n = n_cta + wi_n * 8 * MT + 8 * i;
        n = n < N ? n : 0;
        s_wbase[warp][i] = TILED ? W + (size_t)(n / 8) * 8 * K : W + (size_t)n * K;
        s_sbase[warp][i] = S + (size_t)(n / 32) * KB;
      }
    }
    __syncthreads();
    pdl_wait();
    const int wlo = TILED ? g * 64 + 16 * t : g * K + 16 * t;
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      const uint8_t* wb0 = s_wbase[warp][0];
      const uint8_t* sb0 = s_sbase[warp][0];
      comp_step(p, 0, ldg_stream128(wb0 + wlo + p * (TILED ? 512 : 64)), sb0);
      const uint8_t* wb1 = s_wbase[warp][1];
      const uint8_t* sb1 = s_sbase[warp][1];
      comp_step(p, 1, ldg_stream128(wb1 + wlo + p * (TILED ? 512 : 64)), sb1);
    }
  } else if constexpr (MT == 2 && G <= 2) {
    uint4 w0 = p0 < p1 ? ldg_stream128(wrow[0] + p0 * (TILED ? 512 : 64)) : make_uint4(0, 0, 0, 0);
    uint4 w1 = p0 < p1 ? ldg_stream128(wrow[1] + p0 * (TILED ? 512 : 64)) : make_uint4(0, 0, 0, 0);
    pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      comp_step(p, 0, w0, srow[0]);
      if (p + 1 < p1) w0 = ldg_stream128(wrow[0] + (p + 1) * (TILED ? 512 : 64));
      comp_step(p, 1, w1, srow[1]);
      if (p + 1 < p1) w1 = ldg_stream128(wrow[1] + (p + 1) * (TILED ? 512 : 64));
    }
  } else if constexpr (MT == 2) {
    // G == 3: single-weight preload keeps REG:128 STACK:0 LOCAL:0 (avoiding spill on 33..48-row wide steps).
    uint4 w0 = p0 < p1 ? ldg_stream128(wrow[0] + p0 * (TILED ? 512 : 64)) : make_uint4(0, 0, 0, 0);
    pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      const uint4 w1 = ldg_stream128(wrow[1] + p * (TILED ? 512 : 64));
      comp_step(p, 0, w0, srow[0]);
      if (p + 1 < p1) w0 = ldg_stream128(wrow[0] + (p + 1) * (TILED ? 512 : 64));
      comp_step(p, 1, w1, srow[1]);
    }
  } else {
    uint4 ba[KUL][MT], bb[KUL][MT];
    auto load_w = [&](uint4 (&b)[KUL][MT], int p) {
#pragma unroll
      for (int u = 0; u < KUL; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < MT; ++i) b[u][i] = ldg_stream128(wrow[i] + (p + u) * (TILED ? 512 : 64));
    };
    auto comp = [&](const uint4 (&b)[KUL][MT], int p) {
#pragma unroll
      for (int u = 0; u < KUL; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < MT; ++i) comp_step(p + u, i, b[u][i], srow[i]);
    };
    load_w(ba, p0);
    if (p0 + KUL < p1) load_w(bb, p0 + KUL);
    pdl_launch_dependents();
    pdl_wait();
    for (int p = p0; p < p1; p += 2 * KUL) {
      comp(ba, p);
      if (p + KUL >= p1) break;
      if (p + 2 * KUL < p1) load_w(ba, p + 2 * KUL);
      comp(bb, p + KUL);
      if (p + 3 * KUL < p1) load_w(bb, p + 3 * KUL);
    }
  }
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
#pragma unroll
  for (int q = 0; q < G; ++q) {  // each group through the 16-row kernel's reduction
    const int mq = min(RB, M - RB * q);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][1];
      red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][2];
      red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][3];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < mq * rows_cta; idx += blockDim.x) {
      const int m = idx / rows_cta, rr = idx - m * rows_cta;
      if (n_cta + rr >= N) continue;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + rr];
      y[(size_t)(RB * q + m) * N + n_cta + rr] = __float2bfloat16_rn(v);
    }
    __syncthreads();
  }
}

template <bool TILED, int G, int MT>
void launch_fp8_rg(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  for (int i = 0; i < segs.n; ++i)
    if (segs.s[i].N % rows_cta) die("gemv_fp8 (groups): segment %d has N=%d, not a multiple of %d", i, segs.s[i].N, rows_cta);
  const size_t smem = (size_t)std::max(cfg.wk * kMaxRows * rows_cta, 256 + kMaxRows) * sizeof(float);
  launch_pdl(k_gemv_fp8_rg<TILED, G, MT>, dim3(segs.row0[segs.n] / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
             xq, xs, M, segs, K, cfg.wn, cfg.wk);
}

// Persistent version: k_gemv_fp8's arithmetic for mt = wn = 1 (tiles of 8 weight rows, wk warps along
// K) with tiled weights, on a grid of about one CTA per SM, each taking a contiguous run of tiles.
// Warp w streams slice w of every tile of its run through a ring of S 512-byte stages in shared
// memory, filled by cp.async: lane l copies (and later reads) bytes 16l..16l+15 of each 64-byte step
// of the 8 rows, the bytes k_gemv_fp8's lane l loads, so no lane waits on another's copies; lane 0
// also copies the step's two block scales, which the warp reads after a __syncwarp. The ring holds
// no registers, so a CTA requests S stages per warp before waiting on the previous kernel (PDL: during
// a collective, while the DRAM has nothing else to do) and keeps S in flight until its run ends,
// with no waves. Per tile the slices' partial sums meet in shared memory (two buffers, one barrier
// per tile) and are added in slice order: the outputs are k_gemv_fp8's with the same wk, bit for bit.
constexpr int kRingS[] = {16, 12, 8, 4};  // ring depths instantiated, deepest first
constexpr size_t kRingBudget = 80 * 1024;  // the auto ring's shared memory per CTA: hc_project's 16 KB
                                           // still fits beside it on the SM

size_t fp8p_smem(int S, int wk, int M, int K, bool norm) {
  return (size_t)wk * S * 516 + (size_t)std::max(2 * wk * 64, 264) * sizeof(float) +
         (norm ? (size_t)M * (K + 32) + (size_t)M * (K / 32) : 0);
}

template <int S, bool NORM>
__global__ void __launch_bounds__(512) k_gemv_fp8p(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                    int M, Segs segs, int K, int ntile, NormIn nin) {
  // ring [wk][S][512] | the steps' scale words [wk][S] | red [2][wk][8][8] | NORM: q [M][K + 32], s [M][K/32]
  extern __shared__ __align__(16) uint8_t sm[];
  const int wk = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int P = K / 64, KB = K / 32, ldq = NORM ? K + 32 : K;
  uint8_t* const ring = sm + (size_t)warp * S * 512 + 16 * lane;
  uint32_t* const ssc = reinterpret_cast<uint32_t*>(sm + (size_t)wk * S * 512) + warp * S;
  float* const red = reinterpret_cast<float*>(sm + (size_t)wk * S * 516);
  uint8_t* const sq = reinterpret_cast<uint8_t*>(red + max(2 * wk * 64, 264));
  uint8_t* const ss = sq + (size_t)M * ldq;
  const int p0 = (P * warp) / wk, p1 = (P * (warp + 1)) / wk;
  const int t0 = (int)((long long)ntile * blockIdx.x / gridDim.x);
  const int t1 = (int)((long long)ntile * (blockIdx.x + 1) / gridDim.x);

  // the issue cursor: tile it of segment is, step ip, ring slot si
  int it = t0, ip = p0, is = 0, si = 0;
  while (is + 1 < segs.n && 8 * it >= segs.row0[is + 1]) ++is;
  auto issue = [&]() {
    if (it < t1) {
      const int n = 8 * it - segs.row0[is];
      cp_async16(ring + si * 512, segs.s[is].W + (size_t)n * K + (size_t)ip * 512 + 16 * lane);
      if (lane == 0) {  // the aligned word holding blocks 2 ip, 2 ip + 1 of the tile's scale row
        const uintptr_t a = reinterpret_cast<uintptr_t>(segs.s[is].S + (size_t)(n / 32) * KB + 2 * ip);
        cp_async4(ssc + si, reinterpret_cast<const void*>(a & ~(uintptr_t)3));
      }
      if (++ip == p1) {
        ip = p0;
        if (++it < t1)
          while (is + 1 < segs.n && 8 * it >= segs.row0[is + 1]) ++is;
      }
    }
    cp_async_commit();  // empty past the run's end: every stage is one group
    si = si + 1 == S ? 0 : si + 1;
  };
#pragma unroll 1
  for (int i = 0; i < S; ++i) issue();
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_rows_fp8<kLowRows>(nin.x, nin.w, M, K, nin.eps, red, nin.y, sq, ldq, ss, nin.q, nin.qs);
    __syncthreads();
  }
  const bool live = g < M, odd = lane & 1, lo = t < 2;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const uint8_t* arow = (NORM ? sq : xq) + (size_t)(live ? g : 0) * ldq + off;
  const uint8_t* srowa = (NORM ? ss : xs) + (size_t)(live ? g : 0) * KB;
  int slot = 0, cs = 0;
  while (cs + 1 < segs.n && 8 * t0 >= segs.row0[cs + 1]) ++cs;
#pragma unroll 1
  for (int tl = t0; tl < t1; ++tl) {
    while (cs + 1 < segs.n && 8 * tl >= segs.row0[cs + 1]) ++cs;
    const int n = 8 * tl - segs.row0[cs];
    const int sb = (int)(reinterpret_cast<uintptr_t>(segs.s[cs].S + (size_t)(n / 32) * KB) & 3);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      cp_async_wait<S - 1>();  // this stage's group, and lane 0's scale word once the warp syncs
      __syncwarp();
      const uint4 w = *reinterpret_cast<const uint4*>(ring + slot * 512);
      const uint32_t sw = ssc[slot] >> (8 * ((sb + 2 * p) & 3));
      __syncwarp();  // the slot is read: refill it
      issue();
      slot = slot + 1 == S ? 0 : slot + 1;
      uint2 a[2];
      uint32_t sfa[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int kb = 2 * p + h;
        if constexpr (NORM) {
          a[h] = live ? *reinterpret_cast<const uint2*>(arow + kb * 32) : make_uint2(0, 0);
          sfa[h] = (odd || !live) ? 127u : srowa[kb];
        } else {
          a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
          sfa[h] = (odd || !live) ? 127u : __ldg(srowa + kb);
        }
      }
      const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
      const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
      mma_e4m3_e4m3_sb<0>(c, a[0].x, 0u, a[0].y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa[0], sw);
      mma_e4m3_e4m3_sb<1>(c, a[1].x, 0u, a[1].y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa[1], sw);
    }
    // the slices' partial sums, then k_gemv_fp8's fixed-order sum over them
    float* rd = red + (tl & 1) * wk * 64;
    rd[(warp * 8 + g) * 8 + 2 * t] = c[0];
    rd[(warp * 8 + g) * 8 + 2 * t + 1] = c[1];
    __syncthreads();
    if (threadIdx.x < M * 8) {
      const int m = threadIdx.x >> 3, r = threadIdx.x & 7;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += rd[(j * 8 + m) * 8 + r];
      segs.s[cs].y[(size_t)m * segs.s[cs].N + n + r] = __float2bfloat16_rn(v);
    }
  }
}

// CUDA-core version: one warp per weight row pair, lanes across K in 16-byte chunks, fp32 FMAs.
template <int M_>
__global__ void __launch_bounds__(256) k_gemv_fp8_cc(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                     const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                     int N, int K, __nv_bfloat16* __restrict__ y) {
  extern __shared__ __align__(16) uint8_t smem[];
  const int KB = K / 32;
  uint8_t* sa = smem;                                     // [M_][K]
  float* ssc = reinterpret_cast<float*>(smem + M_ * K);   // [M_][KB] scales as fp32
  for (int i = threadIdx.x; i < M_ * K / 16; i += blockDim.x)
    reinterpret_cast<uint4*>(sa)[i] = __ldg(reinterpret_cast<const uint4*>(xq) + i);
  for (int i = threadIdx.x; i < M_ * KB; i += blockDim.x) ssc[i] = ue8m0_to_f32(xs[i]);
  __syncthreads();

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = (blockIdx.x * (blockDim.x >> 5) + warp) * 2;
  if (n >= N) return;
  float acc[2][M_];
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int m = 0; m < M_; ++m) acc[r][m] = 0.f;
  const int nch = K / 16;
  for (int ch = lane; ch < nch; ch += 32) {
    const int kb = ch >> 1;
    uint4 w[2];
    w[0] = ldg_stream128(W + (size_t)n * K + ch * 16);
    w[1] = ldg_stream128(W + (size_t)(n + 1) * K + ch * 16);
    float wf[2][16];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t* wv = &w[r].x;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(wv[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        wf[r][2 * j] = f.x;
        wf[r][2 * j + 1] = f.y;
      }
    }
    const float sw0 = ue8m0_to_f32(__ldg(S + (size_t)(n / 32) * KB + kb));
#pragma unroll
    for (int m = 0; m < M_; ++m) {
      uint4 av = *reinterpret_cast<const uint4*>(sa + m * K + ch * 16);
      const uint32_t* a32 = &av.x;
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(a32[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
        float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
        p0 = fmaf(f.x, wf[0][2 * j], fmaf(f.y, wf[0][2 * j + 1], p0));
        p1 = fmaf(f.x, wf[1][2 * j], fmaf(f.y, wf[1][2 * j + 1], p1));
      }
      const float sc = ssc[m * KB + kb] * sw0;
      acc[0][m] = fmaf(p0, sc, acc[0][m]);
      acc[1][m] = fmaf(p1, sc, acc[1][m]);
    }
  }
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int m = 0; m < M_; ++m) {
      float v = warp_sum(acc[r][m]);
      if (lane == 0) y[(size_t)m * N + n + r] = __float2bfloat16_rn(v);
    }
}

template <int MT, bool TILED, bool NORM, int RB = kLowRows>
void launch_fp8(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, GemvCfg cfg, const NormIn& nin,
                cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  for (int i = 0; i < segs.n; ++i)
    if (segs.s[i].N % rows_cta) die("gemv_fp8: segment %d has N=%d, not a multiple of %d", i, segs.s[i].N, rows_cta);
  size_t smem = (size_t)std::max(cfg.wk * RB * rows_cta, 256 + RB) * sizeof(float);
  if (NORM) smem += (size_t)M * (K + 32) + (size_t)M * (K / 32);
  if (smem > 96 * 1024) die("gemv_fp8: M=%d K=%d wk=%d needs %zu bytes of shared memory", M, K, cfg.wk, smem);
  static bool attr = false;
  if (NORM && !attr) {
    CUDA_CHECK(cudaFuncSetAttribute(gemv_fp8_kernel<MT, TILED, NORM, RB>(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    96 * 1024));
    CUDA_CHECK(cudaFuncSetAttribute(gemv_fp8_kernel<MT, TILED, NORM, RB>(), cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  dim3 grid(segs.row0[segs.n] / rows_cta), block(32 * cfg.wn * cfg.wk);
  launch_pdl(gemv_fp8_kernel<MT, TILED, NORM, RB>(), grid, block, smem, st, cfg.pdl, xq, xs, M, segs, K, cfg.wn, cfg.wk,
             nin);
}

int sm_count() {
  static const int n = [] {
    int d = 0, c = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d));
    return c;
  }();
  return n;
}

template <int S, bool NORM>
void launch_fp8p(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, int wk, int ctas, size_t smem,
                 bool pdl, const NormIn& nin, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8p<S, NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8p<S, NORM>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  launch_pdl(k_gemv_fp8p<S, NORM>, dim3(ctas), dim3(32 * wk), smem, st, pdl, xq, xs, M, segs, K, segs.row0[segs.n] / 8,
             nin);
}

// The persistent kernel's grid and ring: as asked, or one CTA per SM (at most one per tile) and the
// deepest ring within kRingBudget, but no deeper than a warp's whole run. False when even the
// shallowest ring does not fit: the caller runs k_gemv_fp8.
template <bool NORM>
bool persist_fp8(const uint8_t* xq, const uint8_t* xs, int M, const Segs& segs, int K, GemvCfg cfg, const NormIn& nin,
                 cudaStream_t st) {
  const int ntile = segs.row0[segs.n] / 8, wk = cfg.wk;
  const int ctas = std::min(ntile, cfg.ctas > 0 ? cfg.ctas : sm_count());
  int S = cfg.ring;
  if (S == 0) {
    const int run = (ntile + ctas - 1) / ctas * ((K / 64 + wk - 1) / wk);  // a warp's stages at most
    for (int s : kRingS)
      if (fp8p_smem(s, wk, M, K, NORM) <= kRingBudget && (S == 0 || s >= run)) S = s;
    if (S == 0) S = 4;
  }
  const size_t smem = fp8p_smem(S, wk, M, K, NORM);
  if (smem > 99 * 1024) return false;
  if (wk > 16 || wk > K / 64) die("gemv_fp8: persistent kernel, wk=%d S=%d", wk, S);
  switch (S) {
    case 16: launch_fp8p<16, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 12: launch_fp8p<12, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 8: launch_fp8p<8, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 4: launch_fp8p<4, NORM>(xq, xs, M, segs, K, wk, ctas, smem, cfg.pdl, nin, st); break;
    default: die("gemv_fp8: ring %d (4, 8, 12 or 16)", S);
  }
  return true;
}

// Target 2-A: P2 mode selection (bit 0: !NORM, bit 1: NORM) for M <= kLowRows; -1 = read env.
int g_gemv_fp8_p2_mode = -1;  // test override: -1 read env, 0..3 force
int gemv_fp8_p2_mode() {
  if (g_gemv_fp8_p2_mode >= 0) return g_gemv_fp8_p2_mode;
  static int v = -2;
  if (v == -2) {
    const char* e = getenv("DSGB10_GEMV_FP8_P2");
    v = e ? atoi(e) : 3;
  }
  return v;
}

// Wave 4C Evolved Pareto Winner (WQA_NORM_FP8 G04, 0-bit diff, REG:80 STACK:0):
// Persistent 1-CTA/SM normed FP8 GEMV (KU=2 double-buf, L2::evict_first, 8-step L2 prefetch, packed uint16 scales)
// eliminates Wave-2 tail rmsnorm recomputation for 1..2 tiled segments (e.g. wqa+wkv 448x5120: -3.9us@R8, -9.3us@R16).
// Target 2-A: generalized to NORM=false (prequantized xq/xs read directly from global) and cross-tile
// double buffering: the first KU steps of tile tl+gridDim.x are loaded during tile tl's last KU MMAs.
template <int RB, bool NORM = true>
__global__ void __launch_bounds__(512, 1) k_gemv_fp8_norm_p(
    const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
    int M, const uint8_t* __restrict__ W0p, const uint8_t* __restrict__ S0p, __nv_bfloat16* __restrict__ y0p, int N0p,
    const uint8_t* __restrict__ W1p, const uint8_t* __restrict__ S1p, __nv_bfloat16* __restrict__ y1p, int N1p,
    int K, int wk, NormIn nin) {
  constexpr bool kHi = RB > kLowRows;
  constexpr int KU = 2, rows_cta = 8;
  extern __shared__ float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * warp) / wk, p1 = (P * (warp + 1)) / wk;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && g + 8 < M;
  const int red_n = max(wk * RB * rows_cta, 256 + RB), ldq = NORM ? K + 32 : K;
  const bool odd = lane & 1, lo = t < 2;
  uint8_t* sq = nullptr;
  uint8_t* ss = nullptr;
  const uint8_t* arow = nullptr;
  const uint8_t* srowa = nullptr;
  const uint8_t* arow2 = nullptr;
  const uint8_t* srowm = nullptr;
  if constexpr (NORM) {
    sq = reinterpret_cast<uint8_t*>(red + red_n);
    ss = sq + (size_t)M * ldq;
    arow = sq + (size_t)(arow_live ? g : 0) * ldq + off;
    srowa = ss + (size_t)(arow_live ? g : 0) * KB;
    arow2 = sq + (size_t)(arow_live2 ? g + 8 : 0) * ldq + off;
    srowm = odd ? ss + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  } else {
    arow = xq + (size_t)(arow_live ? g : 0) * K + off;
    srowa = xs + (size_t)(arow_live ? g : 0) * KB;
    if constexpr (kHi) {
      arow2 = xq + (size_t)(arow_live2 ? g + 8 : 0) * K + off;
      srowm = odd ? xs + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
    } else {
      arow2 = arow;
      srowm = srowa;
    }
  }
  const bool slive = odd ? arow_live2 : arow_live;
  const uint64_t pol = l2_policy_ef();
  const int ntiles = (N0p + N1p) / rows_cta;
  const int stride = (int)gridDim.x;

  auto tile_ptrs = [&](int tl, const uint8_t*& wr, const uint8_t*& sr, __nv_bfloat16*& y, int& N, int& n_cta) {
    const int r_cta = tl * rows_cta;
    const bool s1 = r_cta >= N0p;
    N = s1 ? N1p : N0p;
    n_cta = r_cta - (s1 ? N0p : 0);
    const uint8_t* Wp = s1 ? W1p : W0p;
    const uint8_t* Sp = s1 ? S1p : S0p;
    wr = Wp + (size_t)(n_cta / 8) * 8 * K + g * 64 + 16 * t;
    sr = Sp + (size_t)(n_cta / 32) * KB;
    y = s1 ? y1p : y0p;
  };

  uint4 ba[KU], bb[KU];
  auto load_b = [&](const uint8_t* wr, uint4 (&b)[KU], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1) b[u] = ldg_stream128_ef(wr + (p + u) * 512, pol);
  };

  if ((int)blockIdx.x < ntiles) {
    const uint8_t *w0, *s0;
    __nv_bfloat16* y0;
    int N0, nc0;
    tile_ptrs((int)blockIdx.x, w0, s0, y0, N0, nc0);
    load_b(w0, ba, p0);
    if ((lane & 7) == 0) {
      const int pe = min(p1, p0 + KU + 8);
      for (int p = p0 + KU; p < pe; ++p)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + p * 512));
    }
  }
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_rows_fp8<RB>(nin.x, nin.w, M, K, nin.eps, red, nin.y, sq, ldq, ss, nin.q, nin.qs);
    __syncthreads();
  }

  auto comp_step = [&](float (&c)[4], const uint8_t* sr, uint4 w, int p) {
    const int kb = 2 * p;
    uint2 a0 = make_uint2(0, 0), a1 = make_uint2(0, 0);
    if constexpr (NORM) {
      a0 = arow_live ? *reinterpret_cast<const uint2*>(arow + kb * 32) : make_uint2(0, 0);
      a1 = arow_live ? *reinterpret_cast<const uint2*>(arow + (kb + 1) * 32) : make_uint2(0, 0);
    } else {
      if (arow_live) {
        a0 = __ldg(reinterpret_cast<const uint2*>(arow + kb * 32));
        a1 = __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32));
      }
    }
    uint2 d0 = make_uint2(0, 0), d1 = make_uint2(0, 0);
    if constexpr (kHi) {
      if (arow_live2) {
        if constexpr (NORM) {
          d0 = *reinterpret_cast<const uint2*>(arow2 + kb * 32);
          d1 = *reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32);
        } else {
          d0 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32));
          d1 = __ldg(reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32));
        }
      }
    }
    uint32_t sfa16 = 0x7F7Fu;
    if constexpr (NORM) {
      sfa16 = (kHi ? slive : (!odd && arow_live))
                  ? (uint32_t)*reinterpret_cast<const uint16_t*>((kHi ? srowm : srowa) + kb)
                  : 0x7F7Fu;
    } else {
      sfa16 = (kHi ? slive : (!odd && arow_live))
                  ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>((kHi ? srowm : srowa) + kb))
                  : 0x7F7Fu;
    }
    const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sr + kb));
    const uint32_t s0_ = lo ? w.z : w.x, s1_ = lo ? w.w : w.y;
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0_, 2), r1 = __shfl_xor_sync(0xffffffffu, s1_, 2);
    mma_e4m3_e4m3_b<0>(c, a0.x, kHi ? d0.x : 0u, a0.y, kHi ? d0.y : 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
    mma_e4m3_e4m3_b<1>(c, a1.x, kHi ? d1.x : 0u, a1.y, kHi ? d1.y : 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
  };

  const int nch = (p1 - p0 + KU - 1) / KU;
  const bool nxt_in_bb = (nch & 1) != 0;
  for (int tl = (int)blockIdx.x; tl < ntiles; tl += stride) {
    const uint8_t *wr, *sr;
    __nv_bfloat16* y;
    int N, n_cta;
    tile_ptrs(tl, wr, sr, y, N, n_cta);
    const int tl_nxt = tl + stride;
    const bool has_nxt = tl_nxt < ntiles;
    const int tl_nxt2 = tl + 2 * stride;
    const bool has_nxt2 = tl_nxt2 < ntiles;
    const uint8_t* wr_nxt = wr;
    if (has_nxt) {
      const uint8_t *ws;
      __nv_bfloat16* ys;
      int Ns, ncs;
      tile_ptrs(tl_nxt, wr_nxt, ws, ys, Ns, ncs);
    }
    const uint8_t* wr_nxt2 = wr_nxt;
    if (has_nxt2 && p1 - p0 <= KU) {
      const uint8_t *ws;
      __nv_bfloat16* ys;
      int Ns, ncs;
      tile_ptrs(tl_nxt2, wr_nxt2, ws, ys, Ns, ncs);
    }
    auto prefetch_next = [&]() {
      if ((lane & 7) != 0) return;
      if (p1 - p0 > KU) {
        const int pe = min(p1, p0 + KU + 8);
        for (int p = p0 + KU; p < pe; ++p)
          asm volatile("prefetch.global.L2 [%0];" :: "l"(wr_nxt + p * 512));
      } else if (has_nxt2) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wr_nxt2 + p0 * 512));
        if (p0 + 1 < p1) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr_nxt2 + (p0 + 1) * 512));
      }
    };
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int p = p0; p < p1; p += 2 * KU) {
      if (p + KU < p1) {
        load_b(wr, bb, p + KU);
      } else if (has_nxt) {
        load_b(wr_nxt, bb, p0);
        prefetch_next();
      }
#pragma unroll
      for (int u = 0; u < KU; ++u)
        if (p + u < p1) comp_step(c, sr, ba[u], p + u);
      if (p + KU >= p1) break;
      if (p + 2 * KU < p1) {
        load_b(wr, ba, p + 2 * KU);
      } else if (has_nxt) {
        load_b(wr_nxt, ba, p0);
        prefetch_next();
      }
#pragma unroll
      for (int u = 0; u < KU; ++u)
        if (p + KU + u < p1) comp_step(c, sr, bb[u], p + KU + u);
    }
    if (tl != (int)blockIdx.x) __syncthreads();
    *reinterpret_cast<float2*>(&red[(warp * RB + g) * rows_cta + 2 * t]) = make_float2(c[0], c[1]);
    if constexpr (kHi)
      *reinterpret_cast<float2*>(&red[(warp * RB + g + 8) * rows_cta + 2 * t]) = make_float2(c[2], c[3]);
    __syncthreads();
    const int pairs = rows_cta >> 1;
    for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
      const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
      float v0 = 0.f, v1 = 0.f;
      for (int j = 0; j < wk; ++j) {
        const float2 pr = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
        v0 += pr.x;
        v1 += pr.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(y + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
    }
    if (has_nxt && nxt_in_bb) {
#pragma unroll
      for (int u = 0; u < KU; ++u) ba[u] = bb[u];
    }
  }
}

template <int RB, bool NORM = true>
bool launch_fp8_norm_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                       const NormIn& nin, cudaStream_t st) {
  const int n0 = seg[0].N, n1 = nseg > 1 ? seg[1].N : 0;
  if ((n0 % 8) || (n1 % 8)) return false;
  if (cfg.wk < 1 || cfg.wk > 16 || cfg.wk > K / 64) return false;
  if (reinterpret_cast<uintptr_t>(seg[0].S) % 2 || (nseg > 1 && reinterpret_cast<uintptr_t>(seg[1].S) % 2))
    return false;
  if (reinterpret_cast<uintptr_t>(seg[0].W) % 16 || (nseg > 1 && reinterpret_cast<uintptr_t>(seg[1].W) % 16))
    return false;
  if constexpr (!NORM) {
    if (reinterpret_cast<uintptr_t>(xs) % 2 || reinterpret_cast<uintptr_t>(xq) % 8) return false;
  }
  const int ntiles = (n0 + n1) / 8;
  const int sm = sm_count();
  if (ntiles <= sm) return false;
  const size_t red_bytes = (size_t)std::max(cfg.wk * RB * 8, 256 + RB) * sizeof(float);
  const size_t smem = NORM ? red_bytes + (size_t)M * (K + 32 + K / 32) : red_bytes;
  if (smem > 96 * 1024) return false;
  if (smem > 48 * 1024) {
    static bool attr = false;
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8_norm_p<RB, NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      96 * 1024));
      CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8_norm_p<RB, NORM>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
      attr = true;
    }
  }
  const uint8_t* W1 = nseg > 1 ? seg[1].W : seg[0].W;
  const uint8_t* S1 = nseg > 1 ? seg[1].S : seg[0].S;
  __nv_bfloat16* y1 = nseg > 1 ? seg[1].y : seg[0].y;
  launch_pdl(k_gemv_fp8_norm_p<RB, NORM>, dim3(sm), dim3(32 * cfg.wk), smem, st, cfg.pdl, xq, xs, M, seg[0].W,
             seg[0].S, seg[0].y, n0, W1, S1, y1, n1, K, cfg.wk, nin);
  return true;
}

template <bool NORM>
void dispatch_fp8(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                  const NormIn& nin, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || K % 64 || nseg < 1 || nseg > kMaxSegs || cfg.wn * cfg.wk > 16 || (NORM && K % 256))
    die("gemv_fp8: unsupported call M=%d K=%d nseg=%d", M, K, nseg);
  Segs segs{};
  segs.n = nseg;
  segs.row0[0] = 0;
  bool aligned = true;  // the persistent kernel copies scales as aligned words
  for (int i = 0; i < nseg; ++i) {
    segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
    aligned = aligned && reinterpret_cast<uintptr_t>(seg[i].S) % 4 == 0 && reinterpret_cast<uintptr_t>(seg[i].W) % 16 == 0;
  }
  if (M > kLowRows) {  // 9..16 rows: one tile per warp (the same bits as any mt; mt 2 and 4 would spill)
    if constexpr (NORM)
      if ((gemv_fp8_p2_mode() & 2) && cfg.tiled && cfg.wn == 1 && nseg <= 2 &&
          launch_fp8_norm_p<kMaxRows, true>(xq, xs, M, seg, nseg, K, cfg, nin, st))
        return;
    if (cfg.tiled) launch_fp8<1, true, NORM, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
    else launch_fp8<1, false, NORM, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
    return;
  }
  if (cfg.ring < 0 && cfg.tiled && cfg.wn == 1 && nseg <= 2) {
    const int p2m = gemv_fp8_p2_mode();
    if (p2m & (NORM ? 2 : 1))
      if (launch_fp8_norm_p<kLowRows, NORM>(xq, xs, M, seg, nseg, K, cfg, nin, st)) return;
  }
  if (NORM && cfg.ring < 0 && cfg.tiled && M <= persist_rows()) cfg.ring = 0, cfg.mt = cfg.wn = 1;
  if (cfg.ring >= 0 && cfg.tiled && cfg.mt == 1 && cfg.wn == 1 && aligned) {
    for (int i = 0; i < nseg; ++i)
      if (seg[i].N % 8) die("gemv_fp8: segment %d has N=%d, not a multiple of 8", i, seg[i].N);
    if (persist_fp8<NORM>(xq, xs, M, segs, K, cfg, nin, st)) return;
  }
  switch (cfg.mt * 2 + cfg.tiled) {
    case 2: launch_fp8<1, false, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 3: launch_fp8<1, true, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 4: launch_fp8<2, false, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 5: launch_fp8<2, true, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 8: launch_fp8<4, false, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    case 9: launch_fp8<4, true, NORM>(xq, xs, M, segs, K, cfg, nin, st); break;
    default: die("gemv_fp8: mt=%d", cfg.mt);
  }
}

template <int M_>
void launch_fp8_cc(const uint8_t* xq, const uint8_t* xs, const uint8_t* W, const uint8_t* S, int N, int K,
                   __nv_bfloat16* y, cudaStream_t st) {
  size_t smem = (size_t)M_ * K + (size_t)M_ * (K / 32) * 4;
  static bool attr_set = false;
  if (!attr_set) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8_cc<M_>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    attr_set = true;
  }
  int warps = 8;
  k_gemv_fp8_cc<M_><<<(N / 2 + warps - 1) / warps, 32 * warps, smem, st>>>(xq, xs, W, S, N, K, y);
  CUDA_CHECK(cudaGetLastError());
}

// natural [N][K] -> tiled [N/8][K/64][8][64]
__global__ void k_tile_fp8(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int P = K / 64;
  size_t n16 = (size_t)N * K / 16;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    size_t row = i / (K / 16), c = i % (K / 16);  // source row, 16-byte chunk
    size_t p = c / 4, q = c % 4;
    size_t d = ((row / 8) * P + p) * 512 + (row % 8) * 64 + q * 16;
    reinterpret_cast<uint4*>(dst)[d / 16] = reinterpret_cast<const uint4*>(src)[i];
  }
}


// =============================================================================================
// Wave 1F: 244-TFLOPS Blackwell FP8xFP8 coarse LM-head GEMM with fused Cauchy-Schwarz bounds,
// optional Gumbel-Max noise, per-row lower-bound argmax (atomicMax), and per-8-vocab-tile max
// upper bound H_tile[M][N/8] (fits 100% in L2; zero 82 MB coarse-logit round-trip; STACK: 0).
__device__ __forceinline__ uint64_t cert_mix64(uint64_t x) {
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  x *= 0x94D049BB133111EBull;
  x ^= x >> 32;
  return x;
}
__device__ __forceinline__ float cert_gumbel_noise(uint64_t h) {
  const float v = fminf(((float)(h >> 32) + 0.5f) * (1.0f / 4294967296.0f), 0.99999994f);
  return -logf(-log1pf(-v));
}
__device__ __forceinline__ uint64_t cert_pack_argmax(float v, int idx) {
  if (v == 0.f) v = 0.f;  // canonicalize -0.0f -> +0.0f
  const uint32_t u = __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return ((uint64_t)ord << 32) | (uint32_t)(~((uint32_t)idx));
}
__device__ __forceinline__ void cp_async16_pred_cert(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void ldsm4_cert(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}

template <int BM, int BN, int WM, int WN, int STAGES>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, 2)
    k_gemm_fp8_cert_coarse(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M,
                           const uint8_t* __restrict__ W8, const uint8_t* __restrict__ S8, int N, int K, int vocab0,
                           const float* __restrict__ Bw, const float* __restrict__ Bw8,
                           const CertWideRow* __restrict__ row_meta, uint64_t* __restrict__ cand64,
                           float* __restrict__ htile, float* __restrict__ clog_out) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && WN % 32 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "cert fp8 tile");
  extern __shared__ __align__(128) uint8_t smem_cert[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int KT = K / 64, KB = K / 32;
  // swap_xy: M-tiles along blockIdx.x, N-tiles along blockIdx.y so all M-tiles share each W8 tile in L2!
  const int m0 = (int)blockIdx.x * BM;
  const int n_base = (int)blockIdx.y * BN;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = xq + (size_t)(aok[j] ? row : 0) * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, n = n_base + r;
    bsrc[j] = W8 + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(xs + (size_t)row * KB);
  }
  constexpr int NSFB = (NI + 3) / 4;
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int s = 0; s < NSFB; ++s) {
    const int n = n_base + wn * WN + s * 32;
    sfb_p[s] = reinterpret_cast<const uint16_t*>(S8 + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb_n[s] = __ldg(sfb_p[s] + kt);
  };
  const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(smem_cert);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16_pred_cert(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16_pred_cert(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  load_sf(0);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa[MI], sfb[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa[mi] = sfa_n[mi];
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb[s] = sfb_n[s];
    if (kt + 1 < KT) load_sf(kt + 1);
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    const uint32_t sa0 = s_base + (kt % STAGES) * STG, sb0 = sa0 + SA;
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
      uint32_t af[MI][4], bfr[NI][2];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + (lane & 7) + 8 * ((lane >> 3) & 1), c = 2 * kb + (lane >> 4);
        ldsm4_cert(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4_cert(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
                   bfr[2 * nj + 1][1]);
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          if (kb == 0)
            mma_e4m3_e4m3_b<0>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                               sfa[mi], sfb[ni >> 2]);
          else
            mma_e4m3_e4m3_b<1>(acc[mi][ni], af[mi][0], af[mi][1], af[mi][2], af[mi][3], bfr[ni][0], bfr[ni][1],
                               sfa[mi], sfb[ni >> 2]);
        }
    }
  }
  cp_async_wait<0>();

  // Fused epilogue directly from MMA registers (zero smem round-trip!):
  // Each quad (same g, lanes t=0..3) owns 1 complete 8-vocab tile per ni -> 2-shuffle max!
  const int n_tiles_tot = N >> 3;
  const int nt_base = (n_base + wn * WN) >> 3;
  const uint32_t qmask = 0xFu << (4 * g);
  float2 bw_v[NI], b8_v[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) {
    const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
    bw_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw + v0));
    b8_v[ni] = __ldg(reinterpret_cast<const float2*>(Bw8 + v0));
  }

#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = m0 + wm * WM + mi * 16 + g + 8 * h;
      if (r < M) {
        const CertWideRow rm = row_meta[r];
        const bool skip_fb = (rm.flags & 2u) != 0u;
        const bool use_gum = (rm.flags & 1u) != 0u;
        if (clog_out) {
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            *reinterpret_cast<float2*>(clog_out + (size_t)r * N + v0) = make_float2(c0, c1);
          }
        }
        if (!skip_fb) {
          float best_lo = -INFINITY;
          int best_id = 0x7fffffff;
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            const float c0 = (h == 0) ? acc[mi][ni][0] : acc[mi][ni][2];
            const float c1 = (h == 0) ? acc[mi][ni][1] : acc[mi][ni][3];
            const int v0 = n_base + wn * WN + ni * 8 + 2 * t;
            float s0 = c0, s1 = c1;
            if (use_gum) {
              s0 = c0 * rm.invT + cert_gumbel_noise(cert_mix64(rm.base + (uint64_t)(vocab0 + v0) * 0xD1B54A32D192ED03ull));
              s1 = c1 * rm.invT + cert_gumbel_noise(cert_mix64(rm.base + (uint64_t)(vocab0 + v0 + 1) * 0xD1B54A32D192ED03ull));
            }
            const float e0 = fmaf(rm.xn, bw_v[ni].x, rm.xd * b8_v[ni].x);
            const float e1 = fmaf(rm.xn, bw_v[ni].y, rm.xd * b8_v[ni].y);
            const float lo0 = s0 - e0, lo1 = s1 - e1;
            if (lo0 > best_lo || (lo0 == best_lo && vocab0 + v0 < best_id)) best_lo = lo0, best_id = vocab0 + v0;
            if (lo1 > best_lo || (lo1 == best_lo && vocab0 + v0 + 1 < best_id)) best_lo = lo1, best_id = vocab0 + v0 + 1;
            float hi_t = fmaxf(s0 + e0 + rm.eps, s1 + e1 + rm.eps);
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 1));
            hi_t = fmaxf(hi_t, __shfl_xor_sync(qmask, hi_t, 2));
            if (t == 0) htile[(size_t)r * n_tiles_tot + nt_base + ni] = hi_t;
          }
#pragma unroll
          for (int o = 1; o <= 2; o <<= 1) {
            const float ov = __shfl_xor_sync(qmask, best_lo, o);
            const int oi = __shfl_xor_sync(qmask, best_id, o);
            if (ov > best_lo || (ov == best_lo && oi < best_id)) best_lo = ov, best_id = oi;
          }
          if (t == 0) {
            const float vc = best_lo - rm.eps;
            if (vc > -INFINITY && !isnan(vc)) {
              const uint64_t key = cert_pack_argmax(vc, best_id);
              if (key > *reinterpret_cast<const volatile uint64_t*>(cand64 + r))
                atomicMax(reinterpret_cast<unsigned long long*>(cand64 + r), (unsigned long long)key);
            }
          }
        }
      }
    }
  }
}

}  // namespace

void tile_fp8(const uint8_t* src, uint8_t* dst, int N, int K, cudaStream_t st) {
  if (N % 8 || K % 64) die("tile_fp8: N=%d K=%d", N, K);
  k_tile_fp8<<<1024, 256, 0, st>>>(src, dst, N, K);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_fp8_p2_override(int mode) { g_gemv_fp8_p2_mode = mode; }

void gemv_fp8_multi(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                    cudaStream_t st) {
  dispatch_fp8<false>(xq, xs, M, seg, nseg, K, cfg, NormIn{}, st);
}

void gemv_fp8_rows(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* seg, int nseg, int K, GemvCfg cfg,
                   cudaStream_t st) {
  if (M <= kMaxRows) return gemv_fp8_multi(xq, xs, M, seg, nseg, K, cfg, st);
  if (M > 4 * kMaxRows || K % 64 || nseg < 1 || nseg > kMaxSegs || cfg.wn * cfg.wk > 16)
    die("gemv_fp8_rows: unsupported call M=%d K=%d nseg=%d", M, K, nseg);
  Segs segs{};
  segs.n = nseg;
  segs.row0[0] = 0;
  for (int i = 0; i < nseg; ++i) segs.s[i] = seg[i], segs.row0[i + 1] = segs.row0[i] + seg[i].N;
  if (cfg.mt != 1 && cfg.mt != 2) die("gemv_fp8_rows: mt=%d (1 or 2)", cfg.mt);
  switch (((M + kMaxRows - 1) / kMaxRows * 2 + cfg.tiled) * 2 + (cfg.mt == 2)) {
    case 8: launch_fp8_rg<false, 2, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 9: launch_fp8_rg<false, 2, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 10: launch_fp8_rg<true, 2, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 11: launch_fp8_rg<true, 2, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 12: launch_fp8_rg<false, 3, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 13: launch_fp8_rg<false, 3, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 14: launch_fp8_rg<true, 3, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 15: launch_fp8_rg<true, 3, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 16: launch_fp8_rg<false, 4, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 17: launch_fp8_rg<false, 4, 2>(xq, xs, M, segs, K, cfg, st); break;
    case 18: launch_fp8_rg<true, 4, 1>(xq, xs, M, segs, K, cfg, st); break;
    case 19: launch_fp8_rg<true, 4, 2>(xq, xs, M, segs, K, cfg, st); break;
  }
}

void gemv_fp8_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const Fp8Seg* seg, int nseg,
                   int K, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* y_out, uint8_t* q_out, uint8_t* qs_out) {
  dispatch_fp8<true>(nullptr, nullptr, M, seg, nseg, K, cfg, NormIn{x, norm_w, eps, y_out, q_out, qs_out}, st);
}

void gemv_fp8(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
              __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  Fp8Seg seg{W, S, y, N};
  gemv_fp8_multi(xq, xs, M, &seg, 1, K, cfg, st);
}

void gemv_fp8_cc(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                 __nv_bfloat16* y, cudaStream_t st) {
  if (K % 32 || N % 2) die("gemv_fp8_cc: unsupported shape");
  switch (M) {
    case 1: launch_fp8_cc<1>(xq, xs, W, S, N, K, y, st); break;
    case 2: launch_fp8_cc<2>(xq, xs, W, S, N, K, y, st); break;
    case 4: launch_fp8_cc<4>(xq, xs, W, S, N, K, y, st); break;
    case 6: launch_fp8_cc<6>(xq, xs, W, S, N, K, y, st); break;
    case 8: launch_fp8_cc<8>(xq, xs, W, S, N, K, y, st); break;
    default: die("gemv_fp8_cc: M=%d not instantiated", M);
  }
}


void gemm_fp8_cert_coarse(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W8, const uint8_t* S8,
                          int N, int K, int vocab0, const float* Bw, const float* Bw8,
                          const CertWideRow* row_meta, uint64_t* cand64, float* htile, float* clog_out,
                          cudaStream_t st) {
  if (M < 1 || M > 1024 || (N & 63) || (K & 63))
    die("gemm_fp8_cert_coarse: unsupported M=%d N=%d K=%d", M, N, K);
  const int ntiles = N / 64;
  if (M <= 64) {
    constexpr int BM = 64, BN = 64, WM = 32, WN = 32, STAGES = 3;
    const size_t smem = (size_t)STAGES * (BM + BN) * 64;
    const dim3 grid((M + BM - 1) / BM, ntiles), blk(BM / WM * (BN / WN) * 32);
    launch_pdl(k_gemm_fp8_cert_coarse<BM, BN, WM, WN, STAGES>, grid, blk, smem, st, true,
               xq, xs, M, W8, S8, N, K, vocab0, Bw, Bw8, row_meta, cand64, htile, clog_out);
  } else {
    constexpr int BM = 128, BN = 64, WM = 32, WN = 32, STAGES = 3;
    const size_t smem = (size_t)STAGES * (BM + BN) * 64;
    const dim3 grid((M + BM - 1) / BM, ntiles), blk(BM / WM * (BN / WN) * 32);
    launch_pdl(k_gemm_fp8_cert_coarse<BM, BN, WM, WN, STAGES>, grid, blk, smem, st, true,
               xq, xs, M, W8, S8, N, K, vocab0, Bw, Bw8, row_meta, cand64, htile, clog_out);
  }
}

// ---- Wave 5 Track C / Sprint 2A: Bit-exact lossless FP8H-P2144 codec + in-register decoding GEMV/GEMM ----
namespace {

__device__ __forceinline__ uint32_t fp8x_e4m3x2_to_bf16x2(uint32_t u) {
  return ((u << 8) & 0x80008000u) | ((u << 4) & 0x07F007F0u);
}

__device__ __forceinline__ void fp8x_widen_mma4(float (&c)[4], uint32_t wword, __nv_bfloat162 f,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  const uint32_t lo = fp8x_e4m3x2_to_bf16x2(__byte_perm(wword, 0, 0x4140));
  const uint32_t hi = fp8x_e4m3x2_to_bf16x2(__byte_perm(wword, 0, 0x4342));
  const __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&lo), f);
  const __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&hi), f);
  mma_bf16(c, a0, a1, a2, a3, *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}

// Pass 0 (encode): 1-CTA strided histogram over tile_fp8 W -> optimal 7 strictly-distinct exponents lut7.
__global__ void __launch_bounds__(256) k_fp8x_sample_lut7(const uint8_t* __restrict__ W, size_t T,
                                                          uint32_t* __restrict__ d_lut7) {
  __shared__ uint32_t s_hist[8][16];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane < 16) s_hist[warp][lane] = 0u;
  __syncthreads();

  const size_t n_samp = T < 256u ? T : 256u;
  for (size_t s = warp; s < n_samp; s += 8) {
    const size_t tile = (s * T) / n_samp;
    const uint4 v = *reinterpret_cast<const uint4*>(W + tile * 512 + (size_t)lane * 16);
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t e = (ww[i] >> (8 * k + 3)) & 0xFu;
        atomicAdd(&s_hist[warp][e], 1u);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    uint32_t cnt[16];
    for (int e = 0; e < 16; ++e) {
      uint32_t sum = 0u;
      for (int w = 0; w < 8; ++w) sum += s_hist[w][e];
      cnt[e] = sum;
    }
    uint32_t lut7 = 0u;
    bool used[16] = {};
    for (int r = 0; r < 7; ++r) {
      int best_e = -1;
      uint32_t best_c = 0u;
      for (int e = 0; e < 16; ++e) {
        if (!used[e] && (best_e < 0 || cnt[e] > best_c)) {
          best_e = e;
          best_c = cnt[e];
        }
      }
      used[best_e] = true;
      lut7 |= ((uint32_t)best_e << (r * 4));
    }
    *d_lut7 = lut7;
  }
}

// Pass 1 (encode): 4 warps/CTA count exact tail u32 words (zero temp VRAM).
__global__ void __launch_bounds__(128) k_fp8x_p2144_count(const uint8_t* __restrict__ W, size_t T,
                                                          const uint32_t* __restrict__ d_lut7,
                                                          uint32_t* __restrict__ d_total_tail) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t tile = (size_t)blockIdx.x * 4u + (size_t)warp;
  __shared__ uint32_t s_nw[4];
  int n_words = 0;
  if (tile < T) {
    const uint32_t lut7 = __ldg(d_lut7);
    const uint4 v = *reinterpret_cast<const uint4*>(W + tile * 512 + (size_t)lane * 16);
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
    int nb1 = 0, nb2 = 0, ne = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const uint32_t e = (ww[i] >> (8 * k + 3)) & 0xFu;
        const int rk = fp8x_lut7_rank(lut7, e);
        if (rk >= 2) ++nb1;
        if (rk >= 4) ++nb2;
        if (rk == 7) ++ne;
      }
    }
    int o1, t1, o2, t2, te;
    fp8x_warp_scan_exc2(nb1, nb2, lane, o1, t1, o2, t2);
    fp8x_warp_scan_exc(ne, lane, te);
    n_words = (t1 + t2 + te * 4 + 31) >> 5;
  }
  if (lane == 0) s_nw[warp] = (uint32_t)n_words;
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t tot = s_nw[0] + s_nw[1] + s_nw[2] + s_nw[3];
    if (tot > 0u) atomicAdd(d_total_tail, tot);
  }
}

// Pass 2 (encode): 4 warps/CTA pack base_u32, grp_u2, and tail_u32 directly into exact-sized X.
__global__ void __launch_bounds__(128) k_fp8x_p2144_pack(const uint8_t* __restrict__ W, size_t T,
                                                         const uint32_t* __restrict__ d_lut7,
                                                         uint32_t* __restrict__ base_u32,
                                                         uint2* __restrict__ grp_u2,
                                                         uint32_t* __restrict__ tail_u32,
                                                         uint32_t* __restrict__ d_tail_cursor,
                                                         uint32_t tail_cap_u32) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t grp_idx = (size_t)blockIdx.x;
  const size_t tile = grp_idx * 4u + (size_t)warp;
  const bool valid = tile < T;

  __shared__ uint32_t s_nw[4];
  __shared__ uint32_t s_off_w[4];
  __shared__ uint32_t s_base_w;
  __shared__ uint32_t s_tail[4][kFp8xTailMaxU32];

  uint32_t my_b1 = 0u, my_b2 = 0u;
  uint32_t esc0 = 0u, esc1 = 0u;
  int nb1 = 0, nb2 = 0, ne = 0;
  int o1 = 0, t1 = 0, o2 = 0, t2 = 0, off_e = 0, te = 0;
  int n_words = 0;

  if (valid) {
    const uint32_t lut7 = __ldg(d_lut7);
    const uint4 v = *reinterpret_cast<const uint4*>(W + tile * 512 + (size_t)lane * 16);
    const uint32_t ww[4] = {v.x, v.y, v.z, v.w};
    const uint32_t sm0 = fp8x_pack_sm8(v.x, v.y);
    const uint32_t sm1 = fp8x_pack_sm8(v.z, v.w);
    uint32_t p0 = 0u, p1 = 0u;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t b0 = ww[j * 2], b4 = ww[j * 2 + 1];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const uint32_t byte = (((k < 4) ? b0 : b4) >> ((k & 3) * 8)) & 0xFFu;
        const uint32_t e = (byte >> 3) & 0xFu;
        const int rke = fp8x_lut7_rank(lut7, e);
        const uint32_t bp = 1u << (j * 8 + k);
        if (rke == 0) {
        } else if (rke == 1) {
          p0 |= bp;
        } else if (rke == 2) {
          p1 |= bp;
          ++nb1;
        } else if (rke == 3) {
          p1 |= bp;
          my_b1 |= 1u << nb1;
          ++nb1;
        } else if (rke == 4) {
          p1 |= bp;
          p0 |= bp;
          ++nb1;
          ++nb2;
        } else if (rke == 5) {
          p1 |= bp;
          p0 |= bp;
          my_b2 |= 1u << nb2;
          ++nb1;
          ++nb2;
        } else if (rke == 6) {
          p1 |= bp;
          p0 |= bp;
          my_b1 |= 1u << nb1;
          ++nb1;
          ++nb2;
        } else {
          p1 |= bp;
          p0 |= bp;
          my_b1 |= 1u << nb1;
          my_b2 |= 1u << nb2;
          ++nb1;
          ++nb2;
          const uint32_t nib = e << ((ne & 7) * 4);
          if (ne < 8) esc0 |= nib;
          else esc1 |= nib;
          ++ne;
        }
      }
    }
    uint32_t* tb = base_u32 + tile * kFp8xBaseU32;
    *reinterpret_cast<uint2*>(tb + lane * 2) = make_uint2(sm0, sm1);
    tb[64 + lane] = p0 | (p1 << 16);

    fp8x_warp_scan_exc2(nb1, nb2, lane, o1, t1, o2, t2);
    off_e = fp8x_warp_scan_exc(ne, lane, te);
    n_words = (t1 + t2 + te * 4 + 31) >> 5;
  }

  if (lane == 0) s_nw[warp] = (uint32_t)n_words;
  __syncthreads();

  if (threadIdx.x == 0) {
    const uint32_t w0 = s_nw[0], w1 = s_nw[1], w2 = s_nw[2], w3 = s_nw[3];
    const uint32_t tot_w = w0 + w1 + w2 + w3;
    const uint32_t bw = tot_w > 0u ? atomicAdd(d_tail_cursor, tot_w) : 0u;
    s_base_w = bw;
    s_off_w[0] = 0u;
    s_off_w[1] = w0;
    s_off_w[2] = w0 + w1;
    s_off_w[3] = w0 + w1 + w2;
    grp_u2[grp_idx] = make_uint2(bw, w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
  }
  __syncthreads();

  if (valid && n_words > 0) {
    const uint32_t dst_off = s_base_w + s_off_w[warp];
    if (dst_off + (uint32_t)n_words <= tail_cap_u32) {
      for (int i = lane; i < n_words; i += 32) s_tail[warp][i] = 0u;
      __syncwarp();
      fp8x_smem_put_bits(s_tail[warp], o1, my_b1, nb1);
      fp8x_smem_put_bits(s_tail[warp], t1 + o2, my_b2, nb2);
      int rem = ne * 4, epos = t1 + t2 + off_e * 4;
      if (rem > 0) {
        const int tk = rem > 32 ? 32 : rem;
        fp8x_smem_put_bits(s_tail[warp], epos, esc0, tk);
        epos += tk;
        rem -= tk;
      }
      if (rem > 0) fp8x_smem_put_bits(s_tail[warp], epos, esc1, rem);
      __syncwarp();
      for (int i = lane; i < n_words; i += 32) tail_u32[(size_t)dst_off + i] = s_tail[warp][i];
    }
  }
}

__global__ void __launch_bounds__(256) k_fp8x_check(const uint8_t* __restrict__ X, const uint8_t* __restrict__ W,
                                                    size_t T, unsigned long long* __restrict__ bad) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t tile = ((size_t)blockIdx.x * (blockDim.x >> 5)) + warp;
  if (tile >= T) return;
  const Fp8xView xv = fp8x_view(X);
  const uint64_t pol = l2_policy_ef();
  const Fp8xRaw raw = fp8x_load_raw(xv, tile, lane, pol);
  const uint4 d = fp8x_decode(raw, xv, lane);
  const uint4 v = *reinterpret_cast<const uint4*>(W + tile * 512 + (size_t)lane * 16);
  if (d.x != v.x || d.y != v.y || d.z != v.z || d.w != v.w) atomicAdd(bad, 1ull);
}

// Double-buffered, zero-spill FP8H-P2144 decode GEMV -> fp32 (bit-exact with gemv_fp8w_f32 for M = 1..16).
template <int MT, int RB>
__global__ void __launch_bounds__(512, (MT == 1 && RB == kLowRows) ? 2 : 1) k_gemv_fp8x_f32(
    const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ X, const uint8_t* __restrict__ S, int N,
    int K, float* __restrict__ yf, int wn, int wk) {
  constexpr bool kHi = RB > kLowRows;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M);

  const Fp8xView xv = fp8x_view(X);
  const uint64_t pol = l2_policy_ef();

  size_t trow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    trow[i] = (size_t)(n / 8) * P;
    srow[i] = S + (size_t)(n / 32) * (K / 32) + (t >> 1);
  }
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;
  const __nv_bfloat16* xrow2 = x + (size_t)(live2 ? g + 8 : 0) * K + 16 * t;

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  Fp8xRaw ra[MT], rb[MT];
  uint32_t sa[MT], sb[MT];

  auto load_step = [&](Fp8xRaw (&r)[MT], uint32_t (&s)[MT], int p) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      r[i] = fp8x_load_raw(xv, trow[i] + (size_t)p, lane, pol);
      s[i] = __ldg(srow[i] + 2 * p);
    }
  };
  auto prefetch_tails = [&](const Fp8xRaw (&r)[MT]) {
#pragma unroll
    for (int i = 0; i < MT; ++i) fp8x_prefetch_tail(xv, r[i].gd, r[i].tile_sub, lane);
  };

  auto comp_step = [&](const Fp8xRaw (&r)[MT], const uint32_t (&s)[MT], int p, bool has_next,
                       const Fp8xRaw (&next_r)[MT]) {
    const int k0 = p * 64;
    if constexpr (!kHi) {
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
      if (live) {
        a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
        a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = fp8x_decode(r[i], xv, lane);
        if (has_next) fp8x_prefetch_tail(xv, next_r[i].gd, next_r[i].tile_sub, lane);
        const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s[i] + 120u) << 7)));
        fp8x_widen_mma4(c[i], w.x, f, a0.x, 0u, a0.y, 0u);
        fp8x_widen_mma4(c[i], w.y, f, a0.z, 0u, a0.w, 0u);
        fp8x_widen_mma4(c[i], w.z, f, a1.x, 0u, a1.y, 0u);
        fp8x_widen_mma4(c[i], w.w, f, a1.z, 0u, a1.w, 0u);
      }
    } else {
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;
      if (live) {
        a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
        a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
      }
      if (live2) {
        a2 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0));
        a3 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = fp8x_decode(r[i], xv, lane);
        if (has_next) fp8x_prefetch_tail(xv, next_r[i].gd, next_r[i].tile_sub, lane);
        const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s[i] + 120u) << 7)));
        fp8x_widen_mma4(c[i], w.x, f, a0.x, a2.x, a0.y, a2.y);
        fp8x_widen_mma4(c[i], w.y, f, a0.z, a2.z, a0.w, a2.w);
        fp8x_widen_mma4(c[i], w.z, f, a1.x, a3.x, a1.y, a3.y);
        fp8x_widen_mma4(c[i], w.w, f, a1.z, a3.z, a1.w, a3.w);
      }
    }
  };

  if (p0 < p1) load_step(ra, sa, p0);
  pdl_launch_dependents();
  pdl_wait();
  if (p0 < p1) prefetch_tails(ra);

  for (int p = p0; p < p1; p += 2) {
    const bool has1 = p + 1 < p1;
    if (has1) load_step(rb, sb, p + 1);
    comp_step(ra, sa, p, has1, rb);
    if (!has1) break;
    const bool has2 = p + 2 < p1;
    if (has2) load_step(ra, sa, p + 2);
    comp_step(rb, sb, p + 1, has2, ra);
  }

  if (live) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[i][0], c[i][1]);
    }
  }
  if constexpr (kHi) {
    if (live2) {
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        *reinterpret_cast<float2*>(&red[(wi_k * RB + g + 8) * rows_cta + r]) = make_float2(c[i][2], c[i][3]);
      }
    }
  }
  __syncthreads();
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    float v0 = 0.f, v1 = 0.f;
    for (int j = 0; j < wk; ++j) {
      const float2 pv = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += pv.x;
      v1 += pv.y;
    }
    *reinterpret_cast<float2*>(yf + (size_t)m * N + n_cta + r2) = make_float2(v0, v1);
  }
}

size_t fp8x_tiles(int N, int K) {
  if (N <= 0 || K <= 0 || (N & 7) || (K & 63)) die("fp8x: N=%d K=%d (N multiple of 8, K multiple of 64)", N, K);
  return (size_t)(N / 8) * (size_t)(K / 64);
}

}  // namespace

uint8_t* fp8x_encode(const uint8_t* W, int N, int K, size_t* bytes, int* raw, cudaStream_t st) {
  const size_t T = fp8x_tiles(N, K);
  const unsigned groups = (unsigned)((T + 3u) >> 2);
  uint32_t* d_scratch = nullptr;  // [0]=lut7, [1]=total_tail, [2]=tail_cursor
  CUDA_CHECK(cudaMalloc(&d_scratch, 3 * sizeof(uint32_t)));
  CUDA_CHECK(cudaMemsetAsync(d_scratch, 0, 3 * sizeof(uint32_t), st));

  k_fp8x_sample_lut7<<<1, 256, 0, st>>>(W, T, d_scratch);
  CUDA_CHECK(cudaGetLastError());
  k_fp8x_p2144_count<<<groups, 128, 0, st>>>(W, T, d_scratch, d_scratch + 1);
  CUDA_CHECK(cudaGetLastError());

  uint32_t h_info[2] = {0u, 0u};
  CUDA_CHECK(cudaMemcpyAsync(h_info, d_scratch, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  const uint32_t h_lut7 = h_info[0];
  const uint32_t h_total_tail = h_info[1];

  const size_t base_off = fp8x_base_off();
  const size_t grp_off = fp8x_grp_off(T);
  const size_t tail_off = fp8x_tail_off(T);
  const size_t tail_bytes = ((size_t)h_total_tail + kFp8xTailGuardU32) * sizeof(uint32_t);
  const size_t total_bytes = tail_off + tail_bytes;

  uint8_t* X = nullptr;
  CUDA_CHECK(cudaMalloc(&X, total_bytes));
  CUDA_CHECK(cudaMemsetAsync(X, 0, kFp8xHeaderBytes, st));
  CUDA_CHECK(cudaMemsetAsync(X + tail_off + (size_t)h_total_tail * sizeof(uint32_t), 0,
                             kFp8xTailGuardU32 * sizeof(uint32_t), st));

  Fp8xHeader hdr{};
  hdr.magic = kFp8xMagic;
  hdr.lut7 = h_lut7;
  hdr.n_tiles = (uint64_t)T;
  hdr.base_off = (uint64_t)base_off;
  hdr.grp_off = (uint64_t)grp_off;
  hdr.tail_off = (uint64_t)tail_off;
  hdr.total_bytes = (uint64_t)total_bytes;
  CUDA_CHECK(cudaMemcpyAsync(X, &hdr, sizeof(hdr), cudaMemcpyHostToDevice, st));

  k_fp8x_p2144_pack<<<groups, 128, 0, st>>>(W, T, d_scratch, reinterpret_cast<uint32_t*>(X + base_off),
                                            reinterpret_cast<uint2*>(X + grp_off),
                                            reinterpret_cast<uint32_t*>(X + tail_off), d_scratch + 2, h_total_tail);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(d_scratch));

  if (bytes) *bytes = total_bytes;
  if (raw) *raw = (total_bytes >= T * 512u) ? (int)T : 0;
  return X;
}

uint64_t fp8x_check(const uint8_t* X, const uint8_t* W, int N, int K, cudaStream_t st) {
  const size_t T = fp8x_tiles(N, K);
  unsigned long long* bad = nullptr;
  CUDA_CHECK(cudaMalloc(&bad, sizeof(*bad)));
  CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof(*bad), st));
  const unsigned blocks = (unsigned)((T * 32 + 255) / 256);
  k_fp8x_check<<<blocks, 256, 0, st>>>(X, W, T, bad);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long n = 0;
  CUDA_CHECK(cudaMemcpyAsync(&n, bad, sizeof(n), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(bad));
  return n;
}

void gemv_fp8x_f32(const __nv_bfloat16* x, int M, const uint8_t* X, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || (K & 63) || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 ||
      (cfg.mt != 1 && cfg.mt != 2))
    die("gemv_fp8x_f32: unsupported call M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  const int rows_cta = cfg.wn * 8 * cfg.mt;
  if (N % rows_cta) die("gemv_fp8x_f32: N=%d not divisible by rows_cta=%d", N, rows_cta);
  const int rb = row_budget(M);
  const dim3 grid(N / rows_cta), blk(cfg.wn * cfg.wk * 32);
  const size_t smem = (size_t)cfg.wk * rb * rows_cta * sizeof(float);
  if (rb == kLowRows) {
    if (cfg.mt == 1) launch_pdl(k_gemv_fp8x_f32<1, kLowRows>, grid, blk, smem, st, cfg.pdl, x, M, X, S, N, K, yf, cfg.wn, cfg.wk);
    else launch_pdl(k_gemv_fp8x_f32<2, kLowRows>, grid, blk, smem, st, cfg.pdl, x, M, X, S, N, K, yf, cfg.wn, cfg.wk);
  } else {
    if (cfg.mt == 1) launch_pdl(k_gemv_fp8x_f32<1, kMaxRows>, grid, blk, smem, st, cfg.pdl, x, M, X, S, N, K, yf, cfg.wn, cfg.wk);
    else launch_pdl(k_gemv_fp8x_f32<2, kMaxRows>, grid, blk, smem, st, cfg.pdl, x, M, X, S, N, K, yf, cfg.wn, cfg.wk);
  }
}

}  // namespace dsk
