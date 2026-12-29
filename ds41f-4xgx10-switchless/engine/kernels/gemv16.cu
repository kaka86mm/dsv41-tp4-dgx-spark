// Weight-streaming GEMVs with 16-bit activations, for a few rows (decode / verify):
//  - bf16 weights, fp32 math: the head (fp32 logits) and the router's gate;
//  - wo_a: FP8 weights widened to bf16 in registers (times their 32x32 block scale, exact), block-
//    diagonal over groups of rows that each read their own slice of the input, bf16 out.
// Weights are in the tile_fp8 byte layout ([N/8][row bytes/64][8 rows][64 B]), activations bf16
// [M][K] read through L1. Tensor cores (m16n8k16 bf16, fp32 accumulation) or, for comparison, CUDA
// cores (fp32 FMAs), with the same loads; split-K across the warps of a CTA, fixed-order reduction.
// NORM (bf16 weights, tensor cores): the input is RMSNorm(x), computed by every CTA into shared
// memory while its first weights load; CTA 0 also writes its act_quant (the MoE's input). From 9 rows
// (RB = 16) the normed rows would crowd out the reduction, so the CTAs compute only the rows' 1/rms and
// normalise x as they read it, with the same bits.
// kBF16X: bf16 weights coded exactly in fewer bytes (bf16x_encode, the vocab head): each warp step's tile of
// 8 rows x 32 values keeps its signs and mantissas, and its exponents as 4-bit offsets from the tile's least;
// a tile whose exponents span more than 16 values stays raw. A lane widens its coded step back to the raw
// step's 16 bytes and runs kBF16's MMAs on them: the same bits as kBF16 on the raw weights.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"

#include <algorithm>
#include <vector>

namespace dsk {

namespace {

enum Fmt { kBF16 = 0, kWOA = 1, kBF16X = 2 };

// Two e4m3 bytes (bits 7:0 and 23:16 of u) -> bf16x2 of value * 2^-120: the e4m3 bits moved into
// bf16's fields (subnormals included); the caller's multiply restores the exponent bias.
__device__ __forceinline__ uint32_t e4m3x2_bits_to_bf16x2(uint32_t u) {
  return ((u << 8) & 0x80008000u) | ((u << 4) & 0x07F007F0u);
}

// 16 e4m3 weights -> 8 bf16x2 words of w * 2^(s-127): the bit move, then one multiply by 2^(s-7)
// (exact; needs s <= 134, i.e. block scales <= 2^7, which holds for the checkpoint's weights).
__device__ __forceinline__ void widen16(const uint4& w, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t* v = &w.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t lo = e4m3x2_bits_to_bf16x2(__byte_perm(v[j], 0, 0x4140));
    uint32_t hi = e4m3x2_bits_to_bf16x2(__byte_perm(v[j], 0, 0x4342));
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// Streaming widen of 4 e4m3 weights (one u32) -> 2 bf16x2 words -> 1 mma_bf16 (2 live regs instead of 8, bit-exact).
__device__ __forceinline__ void widen_mma4(float (&c)[4], uint32_t wword, __nv_bfloat162 f,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  uint32_t lo = e4m3x2_bits_to_bf16x2(__byte_perm(wword, 0, 0x4140));
  uint32_t hi = e4m3x2_bits_to_bf16x2(__byte_perm(wword, 0, 0x4342));
  __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
  __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
  mma_bf16(c, a0, a1, a2, a3, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
}

// Quantize RMSNormed rows directly into global FP8 q/qs distributed across CTAs in 1024-elem (32B qs-sector) chunks.
// 100% bit-exact with rmsnorm_rows; zero cache-sector false sharing; 1 pass per CTA at K=5120, M<=8, grid=48.
__device__ __forceinline__ void quant_norm_chunks(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int M, int K, const float* __restrict__ r_arr, uint8_t* __restrict__ gq,
                                                  uint8_t* __restrict__ gqs) {
  // Wave 4C Evolved G04: split 512-thread CTA into sub-groups of 128 threads so multi-chunk CTAs (M=16)
  // quantize up to 4 chunks in parallel with zero cache-sector false sharing and 0-bit diff.
  const int nc = K / 8, tid = threadIdx.x, nt = blockDim.x;
  const int chunk_c = (nc % 128 == 0) ? 128 : nc;  // 128*8 = 1024 elems (32B qs sector) when K%1024==0
  const int cpr = nc / chunk_c;                    // chunks per row (5 at K=5120)
  const int tot_ch = M * cpr;
  const int n_sub = (chunk_c == 128 && (nt & 127) == 0) ? (nt >> 7) : 1;
  const int sub_id = n_sub > 1 ? (tid >> 7) : 0;
  const int sub_t = n_sub > 1 ? (tid & 127) : tid;
  const int sub_nt = n_sub > 1 ? 128 : nt;
  for (int ch = (int)blockIdx.x + sub_id * (int)gridDim.x; ch < tot_ch; ch += n_sub * (int)gridDim.x) {
    const int row = ch / cpr, c0 = (ch - row * cpr) * chunk_c;
    const float r = r_arr[row];
    for (int dc = sub_t; dc < chunk_c; dc += sub_nt) {
      const int c = c0 + dc;
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + 8 * c));
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * K + 8 * c));
      const uint32_t* wp = &wv.x;
      const uint32_t* vv = &xv.x;
      float y[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
        y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
      }
      float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                         fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t e = act_scale_byte(amax);
      const float inv = __uint_as_float((254u - e) << 23);
      const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                                  e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
      *reinterpret_cast<uint2*>(gq + (size_t)row * K + 8 * c) = qv;
      if ((dc & 3) == 0 && gqs) gqs[(size_t)row * (K / 32) + (c >> 2)] = (uint8_t)e;
    }
  }
}

// kBF16X's bytes, for T = N/8 * 2K/64 tiles (tile i: the i-th 512 bytes of the tile_fp8 layout; lane l
// holds its bytes 16l .. 16l + 15, 8 values):
//   [T][256 B]  sign and mantissa bytes (sign << 7 | mantissa): lane l's 8 values at 8l
//   [T][128 B]  exponent offsets: lane l's u32 at 4l, nibble j (bits 4j) value 2j, nibble 4 + j value 2j + 1
//   [T] u32     header: (b << 23) | (b << 7), b the tile's least exponent; raw tile r: 0x80000000 | r
//   [R][512 B]  the raw tiles as they were, from the first multiple of 256 bytes after the headers
__host__ __device__ constexpr size_t bf16x_raw_off(size_t T) { return (T * 388 + 255) & ~(size_t)255; }

// a * M + c as one multiply-add (nvcc would make it a shift, a mask and an add)
template <uint32_t M>
__device__ __forceinline__ uint32_t mad_imm(uint32_t a, uint32_t c) {
  uint32_t d;
  asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "n"(M), "r"(c));
  return d;
}

// A lane's 8 values of a coded tile (s0, s1: their sign-mantissa bytes; e: their exponent offsets; hb: the
// tile's header) -> the raw step's 4 words (bf16 pairs)
__device__ __forceinline__ uint4 bf16x_dec(uint32_t s0, uint32_t s1, uint32_t e, uint32_t hb) {
  const uint32_t e2 = e >> 8;
  uint4 o;
  o.x = (__byte_perm(s0, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e & 0x000F000Fu, hb);
  o.y = (__byte_perm(s0, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e & 0x00F000F0u, hb);
  o.z = (__byte_perm(s1, 0, 0x1100) & 0x807F807Fu) | mad_imm<128>(e2 & 0x000F000Fu, hb);
  o.w = (__byte_perm(s1, 0, 0x3322) & 0x807F807Fu) | mad_imm<8>(e2 & 0x00F000F0u, hb);
  return o;
}

// A lane's load of a kBF16X step by the tile's header h: a raw tile's 16 bytes at r, or a coded one's 8 at s
// and 4 at e (x, y; z), tagged L2::evict_first so the 256 MB LM head never evicts activations or L2-hot weights.
__device__ __forceinline__ uint4 ldg_bf16x(uint32_t h, const uint8_t* r, const uint8_t* s, const uint8_t* e,
                                           uint64_t pol) {
  uint4 v;
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.lt.s32 p, %4, 0;\n\t"
      "@p ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%5], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%6], %8;\n\t"
      "@!p ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %2, [%7], %8;\n\t}"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "r"(h), "l"(r), "l"(s), "l"(e), "l"(pol));
  return v;
}
__device__ __forceinline__ void cp_async16_pred(void* smem, const void* gmem, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem), "r"(pred ? 16 : 0)
               : "memory");
}

// Per 64-byte step of a row: kBF16 (and kBF16X) = 32 values (lane t: k = 8t..8t+7), kWOA = 64 values
// (lane t: k = 16t..16t+15, one 32-block). The k order inside an MMA is permuted identically for A and B.
// RB: the rows it is built for, 8 (k_gemv16) or 16 (k_gemv16_r16: rows 8..15 in the MMAs' upper half,
// lane group g has rows g and g + 8; the same weight loads and MMAs).
template <int FMT, int MT, bool CC, bool NORM, int RB>
__device__ __forceinline__ void gemv16_body(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                                            const uint8_t* __restrict__ S, int N, int K, int group_rows,
                                            float* __restrict__ yf, __nv_bfloat16* __restrict__ yb,
                                            uint8_t* __restrict__ q, uint8_t* __restrict__ qs, int wn, int wk,
                                            NormIn nin) {
  static_assert(!NORM || !CC, "the norm prologue is for the tensor-core path");
  static_assert(RB == kLowRows || (RB == kMaxRows && !CC), "9..16 rows: tensor cores");
  constexpr bool kHi = RB > kLowRows;     // rows 8..15 in the upper half
  constexpr bool kSx = false;  // on-the-fly rmsnorm8 keeps smem <= 4KB and full 100KB L1 cache active      // the normed rows in shared memory (otherwise normed as read)
  constexpr bool kB16 = FMT != kWOA;      // bf16 values (kBF16X: once decoded)
  constexpr int KU = (MT >= 4) ? 1 : ((FMT == kBF16X && MT == 2) ? 2 : (kB16 ? 4 : 2));
  constexpr int VPS = kB16 ? 32 : 64;  // k values per 64-byte step
  extern __shared__ float red[];  // [wk][RB][rows_cta] (NORM: >= 256 + RB), up to 8 rows NORM: then x [M][K + 32] bf16
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int rowb = kB16 ? 2 * K : K;  // weight bytes per row (kBF16X: before the coding)
  const int P = rowb / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const int ldx = FMT == kWOA ? K * (N / group_rows) : K;
  const int xoff = FMT == kWOA ? (n_cta / group_rows) * K : 0;  // a CTA's rows share a group
  const bool live = g < M, live2 = kHi && g + 8 < M;

  const uint8_t* wrow[MT];   // kBF16X: the sign-mantissa bytes
  const uint8_t* srow[MT];   // kWOA: the block scales; kBF16X: the exponent offsets
  const uint32_t* hrow[MT];  // kBF16X: the headers, hrow[i][p] tile (i, p)'s (every lane reads it: L1)
  const size_t T = (size_t)(N / 8) * P;  // kBF16X's tiles
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    if constexpr (FMT == kBF16X) {
      wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
      srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
      hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
    } else {
      wrow[i] = W + (size_t)(n / 8) * 8 * rowb + g * 64 + 16 * t;
      srow[i] = FMT == kWOA ? S + (size_t)(n / 32) * (K / 32) + (t >> 1) : nullptr;
    }
  }
  // kBF16X: the lane's bytes of raw tile 0, less 2^40: raw tile r (header h = 2^31 + r) at rawq + 512 h
  const uint64_t rawq = FMT == kBF16X ? reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40) : 0;
  // MMA: this lane's activation row (kHi: and row g + 8); CC: all rows, read per step
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(red + max(wk * RB * rows_cta, 256 + RB));
  const __nv_bfloat16* xrow = kSx ? sx + (live ? g : 0) * (K + 32) + (kB16 ? 8 : 16) * t
                                  : (NORM ? nin.x : x) + (size_t)(live ? g : 0) * ldx + xoff + (kB16 ? 8 : 16) * t;
  const __nv_bfloat16* xrow2 = (NORM ? nin.x : x) + (size_t)(live2 ? g + 8 : 0) * ldx + xoff + (kB16 ? 8 : 16) * t;
  const __nv_bfloat16* nwrow = NORM ? nin.w + (kB16 ? 8 : 16) * t : nullptr;  // kHi NORM: the norm weight, and the rows' 1/rms
  float rr = 0.f, rr2 = 0.f;

  float c[MT][4];
  float acc[MT][RB];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
#pragma unroll
    for (int m = 0; m < RB; ++m) acc[i][m] = 0.f;
  }

  const uint64_t pol_ef = FMT == kBF16X ? l2_policy_ef() : 0ull;
  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          if constexpr (FMT == kBF16X) {
            const uint32_t h = __ldg(hrow[i] + p + u);
            b[u][i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                                wrow[i] + (size_t)(p + u) * 256, srow[i] + (size_t)(p + u) * 128, pol_ef);
          } else {
            b[u][i] = ldg_stream128(wrow[i] + (p + u) * 512);
            if (FMT == kWOA) s[u][i] = __ldg(srow[i] + 2 * (p + u));
          }
        }
  };
  // a lane's 16 bytes of bf16 of the warp's tile (i, p), as kBF16 loads them: kBF16X decodes a coded tile
  // in place (the header read again rather than kept: 16 registers fewer)
  auto w16 = [&](uint4& b, int i, int p) -> const uint4& {
    if constexpr (FMT == kBF16X) {
      const uint32_t h = __ldg(hrow[i] + p);
      if ((int)h >= 0) b = bf16x_dec(b.x, b.y, b.z, h);
    }
    return b;
  };
  auto comp = [&](uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * VPS;
      if constexpr (!CC && !kHi) {
        if constexpr (kB16) {
          uint4 a = make_uint4(0, 0, 0, 0);
          if constexpr (NORM) {
            const uint4 wn8 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));
            if (live) a = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0)), wn8, rr);
          } else {
            if (live) a = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
          }
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const uint4& w = w16(b[u][i], i, p + u);
            mma_bf16(c[i], a.x, 0u, a.y, 0u, w.x, w.y);
            mma_bf16(c[i], a.z, 0u, a.w, 0u, w.z, w.w);
          }
        } else {
          uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
          if constexpr (NORM) {
            const uint4 wn0 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));
            const uint4 wn1 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0 + 8));
            if (live) {
              a0 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0)), wn0, rr);
              a1 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8)), wn1, rr);
            }
          } else {
            if (live) {
              a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
              a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
            }
          }
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s[u][i] + 120u) << 7)));
            widen_mma4(c[i], b[u][i].x, f, a0.x, 0u, a0.y, 0u);
            widen_mma4(c[i], b[u][i].y, f, a0.z, 0u, a0.w, 0u);
            widen_mma4(c[i], b[u][i].z, f, a1.x, 0u, a1.y, 0u);
            widen_mma4(c[i], b[u][i].w, f, a1.z, 0u, a1.w, 0u);
          }
        }
      } else if constexpr (!CC) {  // 9..16 rows: rows g and g + 8
        if constexpr (kB16) {
          uint4 a = make_uint4(0, 0, 0, 0), a2 = a;
          if constexpr (NORM) {
            const uint4 wn8 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));
            if (live) a = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0)), wn8, rr);
            if (live2) a2 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), wn8, rr2);
          } else {
            if (live) a = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
            if (live2) a2 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0));
          }
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const uint4& w = w16(b[u][i], i, p + u);
            mma_bf16(c[i], a.x, a2.x, a.y, a2.y, w.x, w.y);
            mma_bf16(c[i], a.z, a2.z, a.w, a2.w, w.z, w.w);
          }
        } else {
          uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;  // row g: a0, a1; row g + 8: a2, a3
          if constexpr (NORM) {
            const uint4 wn0 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));
            const uint4 wn1 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0 + 8));
            if (live) {
              a0 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0)), wn0, rr);
              a1 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8)), wn1, rr);
            }
            if (live2) {
              a2 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), wn0, rr2);
              a3 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8)), wn1, rr2);
            }
          } else {
            if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
            if (live2)
              a2 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), a3 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
          }
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s[u][i] + 120u) << 7)));
            widen_mma4(c[i], b[u][i].x, f, a0.x, a2.x, a0.y, a2.y);
            widen_mma4(c[i], b[u][i].y, f, a0.z, a2.z, a0.w, a2.w);
            widen_mma4(c[i], b[u][i].z, f, a1.x, a3.x, a1.y, a3.y);
            widen_mma4(c[i], b[u][i].w, f, a1.z, a3.z, a1.w, a3.w);
          }
        }
      } else {
        constexpr int NV = kB16 ? 8 : 16;  // weight values per lane and step
        float wf[MT][NV];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          if constexpr (kB16) {
            const uint4& w = w16(b[u][i], i, p + u);
            const uint32_t* v = &w.x;
#pragma unroll
            for (int j = 0; j < 4; ++j) wf[i][2 * j] = bf16_lo(v[j]), wf[i][2 * j + 1] = bf16_hi(v[j]);
          } else {
            uint32_t wv[8];
            widen16(b[u][i], s[u][i], wv);
#pragma unroll
            for (int j = 0; j < 8; ++j) wf[i][2 * j] = bf16_lo(wv[j]), wf[i][2 * j + 1] = bf16_hi(wv[j]);
          }
        }
#pragma unroll
        for (int m = 0; m < RB; ++m) {
          if (m >= M) break;
          const __nv_bfloat16* xr = x + (size_t)m * ldx + xoff + NV * t + k0;
          float xv[NV];
#pragma unroll
          for (int h = 0; h < NV / 8; ++h) {
            const uint4 a = __ldg(reinterpret_cast<const uint4*>(xr + 8 * h));
            const uint32_t* av = &a.x;
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[8 * h + 2 * j] = bf16_lo(av[j]), xv[8 * h + 2 * j + 1] = bf16_hi(av[j]);
          }
#pragma unroll
          for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int j = 0; j < NV; ++j) acc[i][m] = fmaf(xv[j], wf[i][j], acc[i][m]);
        }
      }
    }
  };

  // Dual-weight register preload (pre2) before pdl_wait() (0-bit identical; inspired by https://github.com/blaesus/dsgx10).
  load(ba, sa, p0);
  if (p0 + KU < p1) load(bb, sb, p0 + KU);
  if constexpr (NORM && FMT != kBF16X) {
    if ((lane & 7) == 0) {
      const int p_end = min(p1, p0 + 2 * KU + 16);
      for (int p = p0 + 2 * KU; p < p_end; ++p)
#pragma unroll
        for (int i = 0; i < MT; ++i)
          asm volatile("prefetch.global.L2 [%0];" :: "l"(wrow[i] + p * 512));
    }
  }
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_scale<RB>(nin.x, K, M, K, nin.eps, red);
    rr = red[256 + (live ? g : 0)];
    if constexpr (kHi) rr2 = red[256 + (live2 ? g + 8 : 0)];
    if (nin.q) quant_norm_chunks(nin.x, nin.w, M, K, red + 256, nin.q, nin.qs);
    __syncthreads();  // read before the partial sums reuse red
  }
  for (int p = p0; p < p1; p += 2 * KU) {
    comp(ba, sa, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, sa, p + 2 * KU);
    comp(bb, sb, p + KU);
    if (p + 3 * KU < p1) load(bb, sb, p + 3 * KU);
  }

  if constexpr (!CC) {
    if (live)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[i][0], c[i][1]);
      }
    if constexpr (kHi)
      if (live2)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const int r = wi_n * 8 * MT + 8 * i + 2 * t;
          *reinterpret_cast<float2*>(&red[(wi_k * RB + g + 8) * rows_cta + r]) = make_float2(c[i][2], c[i][3]);
        }
  } else {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int m = 0; m < RB; ++m) {
        if (m >= M) break;
        float v = acc[i][m];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        if (t == 0) red[(wi_k * RB + m) * rows_cta + wi_n * 8 * MT + 8 * i + g] = v;
      }
  }
  __syncthreads();
  if (q) {  // bf16 out and its act_quant: one warp per (row, 32 outputs)
    const int nblk = rows_cta / 32;
    for (int pr = warp; pr < M * nblk; pr += blockDim.x >> 5) {
      const int m = pr / nblk, r = 32 * (pr % nblk) + lane;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
      const __nv_bfloat16 vb = __float2bfloat16_rn(v);
      if (yb) yb[(size_t)m * N + n_cta + r] = vb;
      const float vf = __bfloat162float(vb);
      const uint32_t e = act_scale_byte(warp_max(fabsf(vf)));
      q[(size_t)m * N + n_cta + r] = (uint8_t)quant_e4m3(vf, e);
      if (lane == 0) qs[(size_t)m * (N / 32) + (n_cta + r) / 32] = (uint8_t)e;
    }
    return;
  }
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    float v0 = 0.f, v1 = 0.f;
    for (int j = 0; j < wk; ++j) {
      const float2 p = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += p.x;
      v1 += p.y;
    }
    if (yf) *reinterpret_cast<float2*>(yf + (size_t)m * N + n_cta + r2) = make_float2(v0, v1);
    else *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
  }
}

template <int FMT, int MT, bool CC, bool NORM>
__global__ void __launch_bounds__(512, (FMT == kWOA && MT == 1 && !CC && !NORM) ? 2 : 1) k_gemv16(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                                                 const uint8_t* __restrict__ S, int N, int K, int group_rows,
                                                 float* __restrict__ yf, __nv_bfloat16* __restrict__ yb,
                                                 uint8_t* __restrict__ q, uint8_t* __restrict__ qs, int wn, int wk,
                                                 NormIn nin) {
  gemv16_body<FMT, MT, CC, NORM, kLowRows>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, wn, wk, nin);
}

// 9..16 rows. (512, 1): ptxas would otherwise hold some at 64 registers and spill.
template <int FMT, int MT, bool NORM>
__global__ void __launch_bounds__(512, 1) k_gemv16_r16(const __nv_bfloat16* __restrict__ x, int M,
                                                        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                        int N, int K, int group_rows, float* __restrict__ yf,
                                                        __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ q,
                                                        uint8_t* __restrict__ qs, int wn, int wk, NormIn nin) {
  gemv16_body<FMT, MT, false, NORM, kMaxRows>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, wn, wk, nin);
}

// stack4 (the certified head): k_gemv16 for the CTAs whose mask byte is set; the others return without reading a weight
// or writing an output. A CTA that runs is gemv16_body, the kernel's own arithmetic for its rows.
template <int FMT, int MT, bool NORM>
__global__ void __launch_bounds__(512) k_gemv16_masked(const uint8_t* __restrict__ mask, const __nv_bfloat16* __restrict__ x,
                                                        int M, const uint8_t* __restrict__ W,
                                                        const uint8_t* __restrict__ S, int N, int K, int group_rows,
                                                        float* __restrict__ yf, __nv_bfloat16* __restrict__ yb,
                                                        uint8_t* __restrict__ q, uint8_t* __restrict__ qs, int wn, int wk,
                                                        NormIn nin) {
  pdl_wait();
  if (!mask[blockIdx.x]) return;
  gemv16_body<FMT, MT, false, NORM, kLowRows>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, wn, wk, nin);
}

template <int FMT, int MT, bool CC, bool NORM, int RB>
constexpr auto gemv16_kernel() {
  if constexpr (RB == kLowRows) return k_gemv16<FMT, MT, CC, NORM>;
  else return k_gemv16_r16<FMT, MT, NORM>;
}

// wide64, the coded-head GEMM: the head of a wide step (17..64 rows) in one read of the weights. gemv16_body's
// 9..16-row NORM path for G groups of 16 rows at once: each weight step is loaded (and, kBF16X, decoded) once, then
// every group's MMAs run on it; each row keeps the 16-row kernel's chain (its warp's k slice, the MMA order, the
// rows' 1/rms from rmsnorm_scale<16> over its own group, the fixed-order split-K sum), so the outputs are those of
// G calls of at most 16 rows, bit for bit, for 1/G of the weight bytes.
// the rows of a wide head call normalised once (gemv_bf16_norm_rows with pre): CTA q (of the head
// kernel's shape, so rmsnorm_scale<16> adds a row's squares in the same order) computes group q's 1/rms and writes
// rmsnorm8 of every 8 values of its rows to xn [M][K]. PRE = true below then loads xn instead of computing both in
// every CTA.
__global__ void __launch_bounds__(512, 1) k_gemv16_prenorm(NormIn nin, int M, int K, __nv_bfloat16* __restrict__ xn) {
  constexpr int RB = kMaxRows;
  __shared__ float red[256 + RB];
  pdl_launch_dependents();
  pdl_wait();
  const int q = blockIdx.x, mg = min(RB, M - RB * q), nc = K / 8;
  const __nv_bfloat16* x = nin.x + (size_t)RB * q * K;
  rmsnorm_scale<RB>(x, K, mg, K, nin.eps, red);
  for (int idx = threadIdx.x; idx < mg * nc; idx += blockDim.x) {
    const int m = idx / nc, c = idx - m * nc;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c));
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(nin.w + 8 * c));
    *reinterpret_cast<uint4*>(xn + (size_t)(RB * q + m) * K + 8 * c) = rmsnorm8(xv, wv, red[256 + m]);
  }
}

template <int FMT, int MT, int G, bool PRE>
__global__ void __launch_bounds__(512, 1) k_gemv16_rg(NormIn nin, int M, const uint8_t* __restrict__ W, int N, int K,
                                                       float* __restrict__ yf, int wn, int wk) {
  static_assert(FMT == kBF16 || FMT == kBF16X, "bf16 heads");
  constexpr int RB = kMaxRows, KU = (G * MT >= 4 ? 1 : 2), VPS = 32;
  extern __shared__ float red[];  // [wk][RB][rows_cta], at least 256 + RB
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int rowb = 2 * K, P = rowb / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
  const uint32_t* hrow[MT];
  const uint32_t T = (uint32_t)((size_t)(N / 8) * P);
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    if constexpr (FMT == kBF16X) {
      wrow[i] = W + (size_t)(n / 8) * P * 256 + 8 * lane;
      srow[i] = W + T * 256 + (size_t)(n / 8) * P * 128 + 4 * lane;
      hrow[i] = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n / 8) * P;
    } else {
      wrow[i] = W + (size_t)(n / 8) * 8 * rowb + g * 64 + 16 * t;
      srow[i] = nullptr, hrow[i] = nullptr;
    }
  }
  const uint64_t rawq = FMT == kBF16X ? reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40) : 0;
  const __nv_bfloat16* nwrow = nin.w + 8 * t;
  float rr[PRE ? 1 : G], rr2[PRE ? 1 : G];
  auto mq_of = [&](int q) { return min(RB, M - RB * q); };

  float c[G][MT][4];
#pragma unroll
  for (int q = 0; q < G; ++q)
#pragma unroll
    for (int i = 0; i < MT; ++i) c[q][i][0] = c[q][i][1] = c[q][i][2] = c[q][i][3] = 0.f;

  const uint64_t pol_ef = (FMT == kBF16X && G < 12) ? l2_policy_ef() : 0ull;
  constexpr bool kSingleBuf = (G * MT >= 6);
  auto load_one = [&](uint4 (&b)[MT], int p) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if constexpr (FMT == kBF16X) {
        if constexpr (G >= 12) {
          const size_t ti = (size_t)((n0 + 8 * i) / 8) * P + p;
          const uint32_t h = __ldg(reinterpret_cast<const uint32_t*>(W + T * 384) + ti);
          const uint64_t rq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
          b[i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rq + (uint64_t)h * 512),
                           W + ti * 256 + 8 * lane, W + T * 256 + ti * 128 + 4 * lane, l2_policy_ef());
        } else {
          const uint32_t h = __ldg(hrow[i] + p);
          b[i] = ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                           wrow[i] + (size_t)p * 256, srow[i] + (size_t)p * 128, pol_ef);
        }
      } else {
        if constexpr (G >= 12)
          b[i] = ldg_stream128(W + (size_t)((n0 + 8 * i) / 8) * 8 * rowb + p * 512 + g * 64 + 16 * t);
        else
          b[i] = ldg_stream128(wrow[i] + p * 512);
      }
    }
  };
  auto comp_one = [&](uint4 (&w)[MT], int p) {
    const int k0 = p * VPS;
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      if constexpr (FMT == kBF16X) {
        const uint32_t h = (G >= 12)
            ? __ldg(reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)((n0 + 8 * i) / 8) * P + p)
            : __ldg(hrow[i] + p);
        if ((int)h >= 0) w[i] = bf16x_dec(w[i].x, w[i].y, w[i].z, h);
      }
    }
    uint4 wn8 = make_uint4(0, 0, 0, 0);
    if constexpr (!PRE) wn8 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));
    const __nv_bfloat16* xbase = nin.x + (size_t)k0 + 8 * t;
    if constexpr (G >= 6) asm("" : "+l"(xbase));
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const int mq = mq_of(q);
      const __nv_bfloat16* xq = xbase + (size_t)(RB * q + g) * K;
      uint4 a = make_uint4(0, 0, 0, 0), a2 = a;
      if constexpr (PRE) {  // nin.x is the normalised copy (k_gemv16_prenorm)
        if (g < mq) a = __ldg(reinterpret_cast<const uint4*>(xq));
        if (g + 8 < mq) a2 = __ldg(reinterpret_cast<const uint4*>(xq + (size_t)8 * K));
      } else {
        if (g < mq) a = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xq)), wn8, rr[PRE ? 0 : q]);
        if (g + 8 < mq) a2 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xq + (size_t)8 * K)), wn8, rr2[PRE ? 0 : q]);
      }
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        mma_bf16(c[q][i], a.x, a2.x, a.y, a2.y, w[i].x, w[i].y);
        mma_bf16(c[q][i], a.z, a2.z, a.w, a2.w, w[i].z, w[i].w);
      }
      if constexpr (G >= 6 || (G * MT >= 8)) asm volatile("" ::: "memory");
    }
  };
  if constexpr (kSingleBuf) {
    pdl_launch_dependents();
    pdl_wait();
    if constexpr (!PRE) {
#pragma unroll
      for (int q = 0; q < G; ++q) {
        const int mq = mq_of(q);
        rmsnorm_scale<RB>(nin.x + (size_t)RB * q * K, K, mq, K, nin.eps, red);
        rr[PRE ? 0 : q] = red[256 + (g < mq ? g : 0)], rr2[PRE ? 0 : q] = red[256 + (g + 8 < mq ? g + 8 : 0)];
        __syncthreads();
      }
    } else {
      rr[0] = rr2[0] = 0.f;
    }
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      uint4 wv[MT];
      load_one(wv, p);
      comp_one(wv, p);
    }
  } else {
    uint4 ba[KU][MT], bb[KU][MT];
    auto load = [&](uint4 (&b)[KU][MT], int p) {
#pragma unroll
      for (int u = 0; u < KU; ++u)
        if (p + u < p1) load_one(b[u], p + u);
    };
    auto comp = [&](uint4 (&b)[KU][MT], int p) {
#pragma unroll
      for (int u = 0; u < KU; ++u)
        if (p + u < p1) comp_one(b[u], p + u);
    };
    load(ba, p0);
    pdl_launch_dependents();
    pdl_wait();
    if constexpr (!PRE) {
#pragma unroll
      for (int q = 0; q < G; ++q) {
        const int mq = mq_of(q);
        rmsnorm_scale<RB>(nin.x + (size_t)RB * q * K, K, mq, K, nin.eps, red);
        rr[PRE ? 0 : q] = red[256 + (g < mq ? g : 0)], rr2[PRE ? 0 : q] = red[256 + (g + 8 < mq ? g + 8 : 0)];
        __syncthreads();
      }
    } else {
      rr[0] = rr2[0] = 0.f;
    }
    for (int p = p0; p < p1; p += 2 * KU) {
      if (p + KU < p1) load(bb, p + KU);
      comp(ba, p);
      if (p + KU >= p1) break;
      if (p + 2 * KU < p1) load(ba, p + 2 * KU);
      comp(bb, p + KU);
    }
  }
  {
    int e_tid = threadIdx.x, e_wn_p = wn;
    if constexpr (G >= 10) { asm("" : "+r"(e_tid), "+r"(e_wn_p)); }
    const int e_rc = e_wn_p * 8 * MT;
    const int e_w = e_tid >> 5, e_l = e_tid & 31, e_g = e_l >> 2, e_t = e_l & 3;
    const int e_wn = e_w % e_wn_p, e_wk = e_w / e_wn_p;
    float* yf_base = yf + (size_t)blockIdx.x * e_rc;
#pragma unroll
    for (int q = 0; q < G; ++q) {
      const int mq = min(RB, M - RB * q);
      if (e_g < mq)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const int r = e_wn * 8 * MT + 8 * i + 2 * e_t;
          *reinterpret_cast<float2*>(&red[(e_wk * RB + e_g) * e_rc + r]) = make_float2(c[q][i][0], c[q][i][1]);
        }
      if (e_g + 8 < mq)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          const int r = e_wn * 8 * MT + 8 * i + 2 * e_t;
          *reinterpret_cast<float2*>(&red[(e_wk * RB + e_g + 8) * e_rc + r]) = make_float2(c[q][i][2], c[q][i][3]);
        }
      __syncthreads();
      const int pairs = e_rc >> 1;
      for (int idx = threadIdx.x; idx < mq * pairs; idx += blockDim.x) {
        const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
        float v0 = 0.f, v1 = 0.f;
        for (int j = 0; j < wk; ++j) {
          const float2 fp = *reinterpret_cast<const float2*>(&red[(j * RB + m) * e_rc + r2]);
          v0 += fp.x;
          v1 += fp.y;
        }
        *reinterpret_cast<float2*>(yf_base + (size_t)(RB * q + m) * N + r2) = make_float2(v0, v1);
      }
      __syncthreads();
    }
  }
}

template <int FMT, int MT, int G, bool PRE>
void launch16rg(const NormIn& nin, int M, const uint8_t* W, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  if (N % rows_cta) die("gemv16 (groups): N=%d not a multiple of %d", N, rows_cta);
  const size_t smem = (size_t)std::max(cfg.wk * kMaxRows * rows_cta, 256 + kMaxRows) * sizeof(float);
  static bool attr = false;
  if (!attr && smem > 48 * 1024) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv16_rg<FMT, MT, G, PRE>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  launch_pdl(k_gemv16_rg<FMT, MT, G, PRE>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, nin, M, W, N, K,
             yf, cfg.wn, cfg.wk);
}

template <int FMT, bool PRE>
void dispatch16rg(const NormIn& nin, int M, const uint8_t* W, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st) {
  const int G = (M + kMaxRows - 1) / kMaxRows;
  if (cfg.mt != 2 && cfg.mt != 1) die("gemv16 (groups): mt=%d", cfg.mt);
  if constexpr (PRE) {
    if (G >= 5) {
      // Cap G at 4 per launch (zero register spill): process chunks of up to 4 row groups
      // (64 rows), each a k_gemv16_rg<MT=1, G<=4> with the same per-row arithmetic and bits.
      cfg.mt = 1;
      for (int r0 = 0; r0 < M; r0 += 4 * kMaxRows) {
        const int m = std::min(4 * kMaxRows, M - r0);
        const int g = (m + kMaxRows - 1) / kMaxRows;
        NormIn nin2 = nin;
        nin2.x += (size_t)r0 * K;
        float* yf2 = yf + (size_t)r0 * N;
        switch (g) {
          case 1: launch16rg<FMT, 1, 1, true>(nin2, m, W, N, K, yf2, cfg, st); break;
          case 2: launch16rg<FMT, 1, 2, true>(nin2, m, W, N, K, yf2, cfg, st); break;
          case 3: launch16rg<FMT, 1, 3, true>(nin2, m, W, N, K, yf2, cfg, st); break;
          case 4: launch16rg<FMT, 1, 4, true>(nin2, m, W, N, K, yf2, cfg, st); break;
          default: die("gemv16 (groups pre): %d rows", m);
        }
      }
      return;
    }
  }
  switch (G * 4 + cfg.mt) {
    case 2 * 4 + 1: launch16rg<FMT, 1, 2, PRE>(nin, M, W, N, K, yf, cfg, st); break;
    case 2 * 4 + 2: launch16rg<FMT, 2, 2, PRE>(nin, M, W, N, K, yf, cfg, st); break;
    case 3 * 4 + 1: launch16rg<FMT, 1, 3, PRE>(nin, M, W, N, K, yf, cfg, st); break;
    case 3 * 4 + 2: launch16rg<FMT, 2, 3, PRE>(nin, M, W, N, K, yf, cfg, st); break;
    case 4 * 4 + 1: launch16rg<FMT, 1, 4, PRE>(nin, M, W, N, K, yf, cfg, st); break;
    case 4 * 4 + 2: launch16rg<FMT, 2, 4, PRE>(nin, M, W, N, K, yf, cfg, st); break;
    default: die("gemv16 (groups): %d rows", M);
  }
}

// exact wide: the row-group GEMV for wide steps (17..64 rows), plain input: gemv16_body's 9..16-row path (bf16 weights:
// the gate; kWOA: wo_a with its act_quant) for G groups of 16 rows at once. Every weight step is loaded (kWOA: widened)
// once, then each group's MMAs run on it; a row keeps the 16-row kernel's chain (its warp's k slice, the MMA order, the
// fixed-order split-K sum, kWOA: the bf16 rounding and act_quant), so the outputs are those of G calls of at most 16
// rows, bit for bit, for 1/G of the weight bytes.
template <int FMT, int MT, int G>
__global__ void __launch_bounds__(512, 1) k_gemv16_rgx(const __nv_bfloat16* __restrict__ x, int M,
                                                        const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                                                        int N, int K, int group_rows, float* __restrict__ yf,
                                                        __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ qo,
                                                        uint8_t* __restrict__ qso, int wn, int wk) {
  static_assert(FMT == kBF16 || FMT == kWOA, "bf16 or widened FP8 weights");
  constexpr int RB = kMaxRows;
  constexpr bool kB16 = FMT != kWOA;
  constexpr int KU = kB16 ? 4 : (G >= 3 ? 1 : 2), VPS = kB16 ? 32 : 64;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int rowb = kB16 ? 2 * K : K, P = rowb / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const int ldx = FMT == kWOA ? K * (N / group_rows) : K;
  const int xoff = FMT == kWOA ? (n_cta / group_rows) * K : 0;
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * 8 * rowb + g * 64 + 16 * t;
    srow[i] = FMT == kWOA ? S + (size_t)(n / 32) * (K / 32) + (t >> 1) : nullptr;
  }
  const __nv_bfloat16* xa = x + (size_t)g * ldx + xoff + (kB16 ? 8 : 16) * t;  // group 0's row g
  uint32_t lm = 0, lm2 = 0;  // bit q: group q's row g / g + 8 is live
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

  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (p + u) * 512);
          if (FMT == kWOA) s[u][i] = __ldg(srow[i] + 2 * (p + u));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int p) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (p + u >= p1) break;
      const int k0 = (p + u) * VPS;
      if constexpr (kB16) {
#pragma unroll
        for (int q = 0; q < G; ++q) {
          const __nv_bfloat16* xr = xa + (size_t)q * RB * ldx + k0;
          uint4 a = make_uint4(0, 0, 0, 0), a2 = a;
          if (lm >> q & 1u) a = __ldg(reinterpret_cast<const uint4*>(xr));
          if (lm2 >> q & 1u) a2 = __ldg(reinterpret_cast<const uint4*>(xr + (size_t)8 * ldx));
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            const uint4 w = b[u][i];
            mma_bf16(c[q][i], a.x, a2.x, a.y, a2.y, w.x, w.y);
            mma_bf16(c[q][i], a.z, a2.z, a.w, a2.w, w.z, w.w);
          }
        }
      } else {
        uint32_t wv[MT][8];
#pragma unroll
        for (int i = 0; i < MT; ++i) widen16(b[u][i], s[u][i], wv[i]);
#pragma unroll
        for (int q = 0; q < G; ++q) {
          const __nv_bfloat16* xr = xa + (size_t)q * RB * ldx + k0;
          uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;  // row g: a0, a1; row g + 8: a2, a3
          if (lm >> q & 1u) a0 = __ldg(reinterpret_cast<const uint4*>(xr)), a1 = __ldg(reinterpret_cast<const uint4*>(xr + 8));
          if (lm2 >> q & 1u)
            a2 = __ldg(reinterpret_cast<const uint4*>(xr + (size_t)8 * ldx)),
            a3 = __ldg(reinterpret_cast<const uint4*>(xr + (size_t)8 * ldx + 8));
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            mma_bf16(c[q][i], a0.x, a2.x, a0.y, a2.y, wv[i][0], wv[i][1]);
            mma_bf16(c[q][i], a0.z, a2.z, a0.w, a2.w, wv[i][2], wv[i][3]);
            mma_bf16(c[q][i], a1.x, a3.x, a1.y, a3.y, wv[i][4], wv[i][5]);
            mma_bf16(c[q][i], a1.z, a3.z, a1.w, a3.w, wv[i][6], wv[i][7]);
          }
        }
      }
    }
  };
  load(ba, sa, p0);
  pdl_launch_dependents();
  pdl_wait();
  for (int p = p0; p < p1; p += 2 * KU) {
    if (p + KU < p1) load(bb, sb, p + KU);
    comp(ba, sa, p);
    if (p + KU >= p1) break;
    if (p + 2 * KU < p1) load(ba, sa, p + 2 * KU);
    comp(bb, sb, p + KU);
  }
#pragma unroll
  for (int q = 0; q < G; ++q) {  // each group through the 16-row kernel's reduction and epilogue
    const int mq = min(RB, M - RB * q);
    if (g < mq)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g) * rows_cta + r] = c[q][i][0];
        red[(wi_k * RB + g) * rows_cta + r + 1] = c[q][i][1];
      }
    if (g + 8 < mq)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[q][i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[q][i][3];
      }
    __syncthreads();
    if (qo) {  // bf16 out and its act_quant: one warp per (row, 32 outputs)
      const int nblk = rows_cta / 32;
      for (int pr = warp; pr < mq * nblk; pr += blockDim.x >> 5) {
        const int m = pr / nblk, r = 32 * (pr % nblk) + lane;
        float v = 0.f;
        for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
        const __nv_bfloat16 vb = __float2bfloat16_rn(v);
        if (yb) yb[(size_t)(RB * q + m) * N + n_cta + r] = vb;
        const float vf = __bfloat162float(vb);
        const uint32_t e = act_scale_byte(warp_max(fabsf(vf)));
        qo[(size_t)(RB * q + m) * N + n_cta + r] = (uint8_t)quant_e4m3(vf, e);
        if (lane == 0) qso[(size_t)(RB * q + m) * (N / 32) + (n_cta + r) / 32] = (uint8_t)e;
      }
    } else {
      for (int idx = threadIdx.x; idx < mq * rows_cta; idx += blockDim.x) {
        const int m = idx / rows_cta, r = idx - m * rows_cta;
        float v = 0.f;
        for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * rows_cta + r];
        if (yf) yf[(size_t)(RB * q + m) * N + n_cta + r] = v;
        else yb[(size_t)(RB * q + m) * N + n_cta + r] = __float2bfloat16_rn(v);
      }
    }
    __syncthreads();
  }
}

template <int FMT, int G>
void launch16rgx(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows, float* yf,
                 __nv_bfloat16* yb, uint8_t* q, uint8_t* qs, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8;
  if (cfg.mt != 1 || N % rows_cta || (FMT == kWOA && group_rows % rows_cta) || cfg.wn * cfg.wk > 16 ||
      (FMT != kWOA ? 2 * K : K) % 64)
    die("gemv16 (row groups): mt=%d N=%d K=%d", cfg.mt, N, K);
  if (q && rows_cta % 32) die("gemv16 (row groups): fused act_quant needs 32 rows per CTA, got %d", rows_cta);
  const size_t smem = (size_t)cfg.wk * kMaxRows * rows_cta * sizeof(float);
  launch_pdl(k_gemv16_rgx<FMT, 1, G>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, x, M, W, S, N, K,
             group_rows, yf, yb, q, qs, cfg.wn, cfg.wk);
}

template <int FMT>
void dispatch16rgx(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows, float* yf,
                   __nv_bfloat16* yb, uint8_t* q, uint8_t* qs, GemvCfg cfg, cudaStream_t st) {
  switch ((M + kMaxRows - 1) / kMaxRows) {
    case 2: launch16rgx<FMT, 2>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
    case 3: launch16rgx<FMT, 3>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
    case 4: launch16rgx<FMT, 4>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
    default: die("gemv16 (row groups): %d rows", M);
  }
}

// Persistent version of the bf16 tensor-core path for mt = wn = 1 (tiles of 8 rows, wk warps along K),
// as gemv_fp8.cu's k_gemv_fp8p: a grid of about one CTA per SM, each a contiguous run of tiles; warp w
// streams slice w of every tile through a ring of S 512-byte stages in shared memory (cp.async, lane
// l's own 16 bytes of each step, no scales), S stages per warp requested before the PDL wait; per
// tile one barrier and k_gemv16's fixed-order sum over the slices, so the bits are k_gemv16's.
constexpr int kRingS[] = {16, 12, 8, 4};
constexpr size_t kRingBudget = 80 * 1024;  // as gemv_fp8.cu: hc_project's 16 KB still fits on the SM

size_t g16p_smem(int S, int wk, int M, int K, bool norm) {
  return (size_t)wk * S * 512 + (size_t)std::max(2 * wk * 64, 264) * sizeof(float) + (norm ? (size_t)M * (K + 32) * 2 : 0);
}

template <int S, bool NORM>
__global__ void __launch_bounds__(512) k_gemv16p(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                                                  int N, int K, float* __restrict__ yf, __nv_bfloat16* __restrict__ yb,
                                                  NormIn nin) {
  extern __shared__ __align__(16) uint8_t sm[];  // ring [wk][S][512] | red [2][wk][8][8] | NORM: x [M][K + 32] bf16
  const int wk = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int rowb = 2 * K, P = rowb / 64, ntile = N / 8;
  uint8_t* const ring = sm + (size_t)warp * S * 512 + 16 * lane;
  float* const red = reinterpret_cast<float*>(sm + (size_t)wk * S * 512);
  __nv_bfloat16* const sx = reinterpret_cast<__nv_bfloat16*>(red + std::max(2 * wk * 64, 264));
  const int p0 = (P * warp) / wk, p1 = (P * (warp + 1)) / wk;
  const int t0 = (int)((long long)ntile * blockIdx.x / gridDim.x);
  const int t1 = (int)((long long)ntile * (blockIdx.x + 1) / gridDim.x);
  int it = t0, ip = p0, si = 0;  // the issue cursor
  auto issue = [&]() {
    if (it < t1) {
      cp_async16(ring + si * 512, W + (size_t)it * 8 * rowb + (size_t)ip * 512 + 16 * lane);
      if (++ip == p1) ip = p0, ++it;
    }
    cp_async_commit();
    si = si + 1 == S ? 0 : si + 1;
  };
#pragma unroll 1
  for (int i = 0; i < S; ++i) issue();
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_rows(nin.x, K, nin.w, M, K, nin.eps, red, sx, K + 32, blockIdx.x == 0 ? nin.q : nullptr, K,
                 blockIdx.x == 0 ? nin.qs : nullptr, nullptr, nullptr);
    __syncthreads();
  }
  const bool live = g < M;
  const __nv_bfloat16* xrow = NORM ? sx + (live ? g : 0) * (K + 32) + 8 * t : x + (size_t)(live ? g : 0) * K + 8 * t;
  int slot = 0;
#pragma unroll 1
  for (int tl = t0; tl < t1; ++tl) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      cp_async_wait<S - 1>();  // lane l reads only its own copy: no warp sync
      const uint4 b = *reinterpret_cast<const uint4*>(ring + slot * 512);
      issue();
      slot = slot + 1 == S ? 0 : slot + 1;
      uint4 a = make_uint4(0, 0, 0, 0);
      if (live)
        a = NORM ? *reinterpret_cast<const uint4*>(xrow + p * 32) : __ldg(reinterpret_cast<const uint4*>(xrow + p * 32));
      mma_bf16(c, a.x, 0u, a.y, 0u, b.x, b.y);
      mma_bf16(c, a.z, 0u, a.w, 0u, b.z, b.w);
    }
    float* rd = red + (tl & 1) * wk * 64;
    if (live) rd[(warp * 8 + g) * 8 + 2 * t] = c[0], rd[(warp * 8 + g) * 8 + 2 * t + 1] = c[1];
    __syncthreads();
    if (threadIdx.x < M * 8) {
      const int m = threadIdx.x >> 3, r = threadIdx.x & 7;
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += rd[(j * 8 + m) * 8 + r];
      if (yf) yf[(size_t)m * N + 8 * tl + r] = v;
      else yb[(size_t)m * N + 8 * tl + r] = __float2bfloat16_rn(v);
    }
  }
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
void launch16p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* yf, __nv_bfloat16* yb, int wk,
               int ctas, size_t smem, bool pdl, const NormIn& nin, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv16p<S, NORM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024));
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv16p<S, NORM>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  launch_pdl(k_gemv16p<S, NORM>, dim3(ctas), dim3(32 * wk), smem, st, pdl, x, M, W, N, K, yf, yb, nin);
}

// Grid and ring as gemv_fp8.cu's persist_fp8: as asked, or one CTA per SM and the deepest ring within
// kRingBudget, no deeper than a warp's run. False when even the shallowest ring does not fit beside
// the normed input (8 rows of 5120: 80 KB): the caller runs k_gemv16.
template <bool NORM>
bool persist16(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* yf, __nv_bfloat16* yb, GemvCfg cfg,
               const NormIn& nin, cudaStream_t st) {
  if (N % 8 || reinterpret_cast<uintptr_t>(W) % 16) die("gemv16: persistent kernel, N=%d", N);
  const int ntile = N / 8, wk = cfg.wk;
  const int ctas = std::min(ntile, cfg.ctas > 0 ? cfg.ctas : sm_count());
  int S = cfg.ring;
  if (S == 0) {
    const int run = (ntile + ctas - 1) / ctas * ((2 * K / 64 + wk - 1) / wk);
    for (int s : kRingS)
      if (g16p_smem(s, wk, M, K, NORM) <= kRingBudget && (S == 0 || s >= run)) S = s;
    if (S == 0) S = 4;
  }
  const size_t smem = g16p_smem(S, wk, M, K, NORM);
  if (smem > 99 * 1024) return false;
  if (wk > 16 || wk > 2 * K / 64) die("gemv16: persistent kernel, wk=%d S=%d", wk, S);
  switch (S) {
    case 16: launch16p<16, NORM>(x, M, W, N, K, yf, yb, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 12: launch16p<12, NORM>(x, M, W, N, K, yf, yb, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 8: launch16p<8, NORM>(x, M, W, N, K, yf, yb, wk, ctas, smem, cfg.pdl, nin, st); break;
    case 4: launch16p<4, NORM>(x, M, W, N, K, yf, yb, wk, ctas, smem, cfg.pdl, nin, st); break;
    default: die("gemv16: ring %d (4, 8, 12 or 16)", S);
  }
  return true;
}

template <int FMT, int MT, bool CC, bool NORM = false, int RB = kLowRows>
void launch16(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows, float* yf,
              __nv_bfloat16* yb, uint8_t* q, uint8_t* qs, GemvCfg cfg, cudaStream_t st, const NormIn& nin = NormIn{}) {
  const int rows_cta = cfg.wn * 8 * MT;
  if (N % rows_cta || (FMT == kWOA && group_rows % rows_cta)) die("gemv16: N=%d not a multiple of %d", N, rows_cta);
  if (q && rows_cta % 32) die("gemv16: fused act_quant needs 32 rows per CTA (mt*wn = 4), got %d", rows_cta);
  size_t smem = (size_t)cfg.wk * RB * rows_cta * sizeof(float);
  if (NORM) {
    smem = (size_t)std::max(cfg.wk * RB * rows_cta, 256 + RB) * sizeof(float);
    static size_t attr = 48 * 1024;
    if (smem > attr) {
      CUDA_CHECK(cudaFuncSetAttribute(gemv16_kernel<FMT, MT, CC, NORM, RB>(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      (int)smem));
      attr = smem;
    }
  }
  launch_pdl(gemv16_kernel<FMT, MT, CC, NORM, RB>(), dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, x,
             M, W, S, N, K, group_rows, yf, yb, q, qs, cfg.wn, cfg.wk, nin);
}

template <int FMT>
void dispatch16(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows, float* yf,
                __nv_bfloat16* yb, uint8_t* q, uint8_t* qs, GemvCfg cfg, bool cc, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || cfg.wn * cfg.wk > 16 || (FMT != kWOA ? 2 * K : K) % 64)
    die("gemv16: unsupported call M=%d K=%d", M, K);
  if (M > kLowRows) {  // 9..16 rows: tensor cores, mt 1 or 2 (4 spills at 8 rows already)
    if (cc) die("gemv16: CUDA cores take up to %d rows, not %d", kLowRows, M);
    switch (cfg.mt) {
      case 1: launch16<FMT, 1, false, false, kMaxRows>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      case 2: launch16<FMT, 2, false, false, kMaxRows>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      default: die("gemv16: mt=%d at %d rows (1 or 2)", cfg.mt, M);
    }
    return;
  }
  if constexpr (FMT == kBF16X) {  // tensor cores, mt 1 or 2
    switch (cfg.mt * 2 + cc) {
      case 2: launch16<FMT, 1, false>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      case 4: launch16<FMT, 2, false>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      default: die("gemv_bf16x: mt=%d cc=%d (mt 1 or 2, tensor cores)", cfg.mt, cc);
    }
  } else {
    switch (cfg.mt * 2 + cc) {
      case 2: launch16<FMT, 1, false>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      case 3: launch16<FMT, 1, true>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      case 4: launch16<FMT, 2, false>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      case 5: launch16<FMT, 2, true>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      case 8: launch16<FMT, 4, false>(x, M, W, S, N, K, group_rows, yf, yb, q, qs, cfg, st); break;
      default: die("gemv16: mt=%d cc=%d", cfg.mt, cc);
    }
  }
}

// ---- kBF16X: the coding (a warp per tile)

// A tile's least and greatest exponent -> its header; a raw tile's is 0x80000000 until the host numbers it
__global__ void k_bf16x_scan(const uint8_t* __restrict__ W, size_t T, uint32_t* __restrict__ hdr) {
  const size_t tile = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tile >= T) return;  // the whole warp
  const uint4 v = ldg_stream128(W + tile * 512 + 16 * lane);
  const uint32_t* w = &v.x;
  uint32_t lo = 255, hi = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t e = (w[j / 2] >> (7 + 16 * (j & 1))) & 0xFF;
    lo = min(lo, e), hi = max(hi, e);
  }
  lo = __reduce_min_sync(0xffffffffu, lo), hi = __reduce_max_sync(0xffffffffu, hi);
  if (lane == 0) hdr[tile] = hi - lo <= 15 ? (lo << 23) | (lo << 7) : 0x80000000u;
}

// A tile into X by its header: coded, or copied to its raw slot
__global__ void k_bf16x_pack(const uint8_t* __restrict__ W, size_t T, const uint32_t* __restrict__ hdr,
                             uint8_t* __restrict__ X) {
  const size_t tile = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tile >= T) return;
  const uint4 v = ldg_stream128(W + tile * 512 + 16 * lane);
  const uint32_t h = hdr[tile];
  if (lane == 0) reinterpret_cast<uint32_t*>(X + T * 384)[tile] = h;
  if (h >> 31) {
    *reinterpret_cast<uint4*>(X + bf16x_raw_off(T) + (size_t)(h & 0x7FFFFFFFu) * 512 + 16 * lane) = v;
    return;
  }
  const uint32_t base = (h >> 7) & 0xFF;
  const uint32_t* w = &v.x;
  uint32_t s[2] = {0, 0}, e = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {  // value j: bits 16 (j & 1) of word j / 2
    const uint32_t b = (w[j / 2] >> (16 * (j & 1))) & 0xFFFF;
    s[j / 4] |= (((b >> 8) & 0x80) | (b & 0x7F)) << (8 * (j % 4));
    e |= (((b >> 7) & 0xFF) - base) << (j & 1 ? 16 + 4 * (j / 2) : 4 * (j / 2));
  }
  *reinterpret_cast<uint2*>(X + tile * 256 + 8 * lane) = make_uint2(s[0], s[1]);
  reinterpret_cast<uint32_t*>(X + T * 256 + tile * 128)[lane] = e;
}

// Every lane's 16 bytes of every tile, decoded as the GEMV does, against W: the differing ones into *bad
__global__ void k_bf16x_check(const uint8_t* __restrict__ X, const uint8_t* __restrict__ W, size_t T,
                              unsigned long long* bad) {
  const size_t tile = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (tile >= T) return;
  const uint32_t h = reinterpret_cast<const uint32_t*>(X + T * 384)[tile];
  uint4 d;
  if (h >> 31) {  // the GEMV's address
    const uint64_t rawq = reinterpret_cast<uint64_t>(X + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
    d = *reinterpret_cast<const uint4*>(rawq + (uint64_t)h * 512);
  } else {
    const uint2 sm = *reinterpret_cast<const uint2*>(X + tile * 256 + 8 * lane);
    d = bf16x_dec(sm.x, sm.y, reinterpret_cast<const uint32_t*>(X + T * 256 + tile * 128)[lane], h);
  }
  const uint4 v = *reinterpret_cast<const uint4*>(W + tile * 512 + 16 * lane);
  if (d.x != v.x || d.y != v.y || d.z != v.z || d.w != v.w) atomicAdd(bad, 1ull);
}

size_t bf16x_tiles(int N, int K) {
  if (N % 8 || (2 * K) % 64) die("bf16x: N=%d K=%d (N a multiple of 8, K of 32)", N, K);
  const size_t T = (size_t)(N / 8) * (2 * K / 64);
  if (T >= (1u << 31)) die("bf16x: %zu tiles, fewer than 2^31 needed", T);
  return T;
}

}  // namespace

uint8_t* bf16x_encode(const uint8_t* W, int N, int K, size_t* bytes, int* raw, cudaStream_t st) {
  const size_t T = bf16x_tiles(N, K);
  const unsigned blocks = (unsigned)((T * 32 + 255) / 256);
  uint32_t* hdr = nullptr;
  CUDA_CHECK(cudaMalloc(&hdr, T * 4));
  k_bf16x_scan<<<blocks, 256, 0, st>>>(W, T, hdr);
  CUDA_CHECK(cudaGetLastError());
  std::vector<uint32_t> h(T);
  CUDA_CHECK(cudaMemcpyAsync(h.data(), hdr, T * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  uint32_t r = 0;  // the raw tiles in tile order
  for (uint32_t& x : h)
    if (x >> 31) x = 0x80000000u | r++;
  CUDA_CHECK(cudaMemcpyAsync(hdr, h.data(), T * 4, cudaMemcpyHostToDevice, st));
  *bytes = bf16x_raw_off(T) + (size_t)r * 512;
  *raw = (int)r;
  uint8_t* X = nullptr;
  CUDA_CHECK(cudaMalloc(&X, *bytes));
  CUDA_CHECK(cudaMemsetAsync(X, 0, *bytes, st));  // the padding after the headers
  k_bf16x_pack<<<blocks, 256, 0, st>>>(W, T, hdr, X);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(hdr));
  return X;
}

uint64_t bf16x_check(const uint8_t* X, const uint8_t* W, int N, int K, cudaStream_t st) {
  const size_t T = bf16x_tiles(N, K);
  unsigned long long* bad = nullptr;
  CUDA_CHECK(cudaMalloc(&bad, sizeof *bad));
  CUDA_CHECK(cudaMemsetAsync(bad, 0, sizeof *bad, st));
  k_bf16x_check<<<(unsigned)((T * 32 + 255) / 256), 256, 0, st>>>(X, W, T, bad);
  CUDA_CHECK(cudaGetLastError());
  unsigned long long n = 0;
  CUDA_CHECK(cudaMemcpyAsync(&n, bad, sizeof n, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaFree(bad));
  return n;
}

void gemv_bf16(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* yf, __nv_bfloat16* yb, GemvCfg cfg,
               bool cuda_cores, cudaStream_t st) {
  if (cfg.ring >= 0 && cfg.mt == 1 && cfg.wn == 1 && !cuda_cores && M >= 1 && M <= kLowRows && (2 * K) % 64 == 0 &&
      persist16<false>(x, M, W, N, K, yf, yb, cfg, NormIn{}, st))
    return;
  dispatch16<kBF16>(x, M, W, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, cuda_cores, st);
}

void gemv_bf16_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W, int N, int K,
                    float* yf, __nv_bfloat16* yb, GemvCfg cfg, cudaStream_t st, uint8_t* q_out, uint8_t* qs_out) {
  if (M < 1 || M > kMaxRows || cfg.wn * cfg.wk > 16 || K % 256) die("gemv_bf16_norm: unsupported call M=%d K=%d", M, K);
  const NormIn nin{x, norm_w, eps, nullptr, q_out, qs_out};
  if (M > kLowRows) {  // 9..16 rows: x normalised as the kernel reads it
    switch (cfg.mt) {
      case 1: launch16<kBF16, 1, false, true, kMaxRows>(nullptr, M, W, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
      case 2: launch16<kBF16, 2, false, true, kMaxRows>(nullptr, M, W, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
      default: die("gemv_bf16_norm: mt=%d", cfg.mt);
    }
    return;
  }
  if (cfg.ring < 0 && cfg.mt == 1 && cfg.wn == 1 && M <= persist_rows()) cfg.ring = 0;
  if (cfg.ring >= 0 && cfg.mt == 1 && cfg.wn == 1 && persist16<true>(nullptr, M, W, N, K, yf, yb, cfg, nin, st)) return;
  switch (cfg.mt) {
    case 1: launch16<kBF16, 1, false, true>(nullptr, M, W, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
    case 2: launch16<kBF16, 2, false, true>(nullptr, M, W, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
    default: die("gemv_bf16_norm: mt=%d", cfg.mt);
  }
}

void gemv_bf16x(const __nv_bfloat16* x, int M, const uint8_t* X, int N, int K, float* yf, __nv_bfloat16* yb, GemvCfg cfg,
                cudaStream_t st) {
  dispatch16<kBF16X>(x, M, X, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, false, st);
}

void gemv_bf16x_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* X, int N, int K,
                     float* yf, __nv_bfloat16* yb, GemvCfg cfg, cudaStream_t st, uint8_t* q_out, uint8_t* qs_out) {
  if (M < 1 || M > kMaxRows || cfg.wn * cfg.wk > 16 || K % 256) die("gemv_bf16x_norm: unsupported call M=%d K=%d", M, K);
  const NormIn nin{x, norm_w, eps, nullptr, q_out, qs_out};
  if (M > kLowRows) {
    switch (cfg.mt) {
      case 1: launch16<kBF16X, 1, false, true, kMaxRows>(nullptr, M, X, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
      case 2: launch16<kBF16X, 2, false, true, kMaxRows>(nullptr, M, X, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
      default: die("gemv_bf16x_norm: mt=%d", cfg.mt);
    }
    return;
  }
  switch (cfg.mt) {
    case 1: launch16<kBF16X, 1, false, true>(nullptr, M, X, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
    case 2: launch16<kBF16X, 2, false, true>(nullptr, M, X, nullptr, N, K, N, yf, yb, nullptr, nullptr, cfg, st, nin); break;
    default: die("gemv_bf16x_norm: mt=%d", cfg.mt);
  }
}

void gemv_bf16x_norm_masked(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* X, int N,
                            int K, float* yf, GemvCfg cfg, const uint8_t* mask, cudaStream_t st) {
  if (M < 1 || M > kLowRows || cfg.mt != 2 || cfg.wn * cfg.wk > 16 || K % 256)
    die("gemv_bf16x_norm_masked: unsupported call M=%d K=%d mt=%d", M, K, cfg.mt);
  const NormIn nin{x, norm_w, eps, nullptr, nullptr, nullptr};
  const int rows_cta = cfg.wn * 8 * 2;
  if (N % rows_cta) die("gemv_bf16x_norm_masked: N=%d not a multiple of %d", N, rows_cta);
  const size_t smem = (size_t)std::max(cfg.wk * kLowRows * rows_cta, 256 + kLowRows) * sizeof(float);
  static size_t attr = 48 * 1024;
  if (smem > attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv16_masked<kBF16X, 2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = smem;
  }
  launch_pdl(k_gemv16_masked<kBF16X, 2, true>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, mask,
             (const __nv_bfloat16*)nullptr, M, X, (const uint8_t*)nullptr, N, K, N, yf, (__nv_bfloat16*)nullptr,
             (uint8_t*)nullptr, (uint8_t*)nullptr, cfg.wn, cfg.wk, nin);
}

// Wave 8A: Single-read tiled BF16X LM-head GEMM (64 vocab cols/CTA, 8 warps, wk=1, cooperative sA[2][64][32]).
// Reads the coded LM head weights ONCE for any M up to 576 (no 256-row split, 4x fewer CTAs than k_gemv16_rg).
template <int MAXG>
__global__ void __launch_bounds__(256, MAXG <= 4 ? 2 : 1)
    k_gemm_bf16x_head(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W, int N, int K,
                      float* __restrict__ yf) {
  // 3-stage cp.async ring (24 KB smem -> 4 CTAs/SM, 0 bank conflicts on all 4 LDS.128 phases):
  // overlaps x loads asynchronously with bf16x weight decode and mma_bf16 with only 1 barrier per 64-row tile.
  __shared__ __align__(16) __nv_bfloat16 sA[3][64][32];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 64 + warp * 8;
  const int P = K / 32;
  const size_t T = (size_t)(N / 8) * P;
  const uint8_t* wrow = W + (size_t)(n0 / 8) * P * 256 + 8 * lane;
  const uint8_t* srow = W + T * 256 + (size_t)(n0 / 8) * P * 128 + 4 * lane;
  const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)(n0 / 8) * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint64_t pol_ef = l2_policy_ef();

  auto load_w = [&](int p, uint32_t& h_out) -> uint4 {
    const uint32_t h = __ldg(hrow + p);
    h_out = h;
    return ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                     wrow + (size_t)p * 256, srow + (size_t)p * 128, pol_ef);
  };

  const int sr = tid >> 2, sc = (tid & 3) * 8;
  auto stage_a = [&](int sl, int p_idx, int qi) {
    const int gr = qi * 64 + sr;
    cp_async16_pred(&sA[sl][sr][sc], x + (size_t)(gr < M ? gr : 0) * K + p_idx * 32 + sc, gr < M);
    cp_async_commit();
  };

  float c[MAXG][4];
#pragma unroll
  for (int q = 0; q < MAXG; ++q) c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0.f;

  // Issue first weight fetch before pdl_wait (static W overlaps rmsnorm tail); stage_a waits for x.
  pdl_launch_dependents();
  uint32_t h_cur = 0;
  uint4 b_cur = load_w(0, h_cur);
  pdl_wait();
  stage_a(0, 0, 0);

  constexpr int NQB = (MAXG + 3) / 4;
  int slot = 0, nxt_slot = 1;

  for (int p = 0; p < P; ++p) {
    uint32_t h_nxt = 0;
    uint4 b_nxt = (p + 1 < P) ? load_w(p + 1, h_nxt) : make_uint4(0, 0, 0, 0);
    const uint4 wv = ((int)h_cur >= 0) ? bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
    b_cur = b_nxt;
    h_cur = h_nxt;
#pragma unroll
    for (int qi = 0; qi < NQB; ++qi) {
      const int qb = qi * 4;
      if (qb * 16 >= M) break;
      const int nqi = (qi + 1 < NQB && (qi + 1) * 64 < M) ? (qi + 1) : 0;
      const int np = (nqi != 0) ? p : (p + 1);
      if (np < P) {
        stage_a(nxt_slot, np, nqi);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
#pragma unroll
      for (int dq = 0; dq < 4; ++dq) {
        const int q = qb + dq;
        if (q < MAXG && q * 16 < M) {
          const uint4 a = *reinterpret_cast<const uint4*>(&sA[slot][dq * 16 + g][8 * t]);
          const uint4 a2 = *reinterpret_cast<const uint4*>(&sA[slot][dq * 16 + g + 8][8 * t]);
          mma_bf16(c[q], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
          mma_bf16(c[q], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
        }
      }
      slot = nxt_slot;
      nxt_slot = (nxt_slot == 2) ? 0 : (nxt_slot + 1);
    }
  }

#pragma unroll
  for (int q = 0; q < MAXG; ++q) {
    const int r0 = q * 16 + g;
    if (r0 < M)
      *reinterpret_cast<float2*>(yf + (size_t)r0 * N + n0 + 2 * t) = make_float2(c[q][0], c[q][1]);
    const int r1 = r0 + 8;
    if (r1 < M)
      *reinterpret_cast<float2*>(yf + (size_t)r1 * N + n0 + 2 * t) = make_float2(c[q][2], c[q][3]);
  }
}

// Wave 1F + Wave 3B: 2D-masked exact BF16X LM-head GEMM for Wide CERT=2 (R = 17..1024).
// One CTA per 8-vocab tile (N/8 = 4040); dead tiles (~91%) exit immediately; alive tiles stream BF16X
// weights across 8 split-K warps and compute exact mma_bf16 ONLY for set bits q in mask2d[tile].
// Wave 3B: batch up to BG=12 surviving 16-row groups (192 rows) per weight pass (3x fewer DRAM re-reads
// on hot/fallback vocab tiles, 16 KB reused epilogue SMEM, conditional evict_first only on final pass, 0 stack).
__global__ void __launch_bounds__(256, 2)
    k_gemm_bf16x_head_masked2d(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                               int N, int K, const uint64_t* __restrict__ mask2d, float* __restrict__ yf) {
  constexpr int BG = 12;
  pdl_wait();
  uint64_t m = mask2d[blockIdx.x];
  // Bug #14B: dead tiles (~91% of 4040 CTAs) must NOT fire pdl_launch_dependents() while live tiles wait to schedule.
  if (m == 0ull) return;

  __shared__ float red[8][4][16][8];  // 16 KB (reused in 4-group epilogue chunks -> high occupancy)
  __shared__ int s_qg[BG];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 8;
  const int P = K / 32;
  const int p0 = (P * warp) / 8, p1 = (P * (warp + 1)) / 8;
  const size_t T = (size_t)(N / 8) * P;
  const uint8_t* wrow = W + (size_t)blockIdx.x * P * 256 + 8 * lane;
  const uint8_t* srow = W + T * 256 + (size_t)blockIdx.x * P * 128 + 4 * lane;
  const uint32_t* hrow = reinterpret_cast<const uint32_t*>(W + T * 384) + (size_t)blockIdx.x * P;
  const uint64_t rawq = reinterpret_cast<uint64_t>(W + bf16x_raw_off(T) + 16 * lane) - (1ull << 40);
  const uint64_t pol_ef = l2_policy_ef();
  uint64_t pol_norm;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));

  auto load_w = [&](int p, uint32_t& h_out, uint64_t pol) -> uint4 {
    const uint32_t h = __ldg(hrow + p);
    h_out = h;
    return ldg_bf16x(h, reinterpret_cast<const uint8_t*>(rawq + (uint64_t)h * 512),
                     wrow + (size_t)p * 256, srow + (size_t)p * 128, pol);
  };

  while (m != 0ull) {
    int qg[BG];
    int nb = 0;
#pragma unroll
    for (int bi = 0; bi < BG; ++bi) {
      if (m != 0ull) {
        qg[bi] = __ffsll((long long)m) - 1;
        m &= (m - 1ull);
        ++nb;
      } else {
        qg[bi] = 0;
      }
    }
    if (tid == 0) {
#pragma unroll
      for (int bi = 0; bi < BG; ++bi) s_qg[bi] = qg[bi];
    }
    // Use evict_first only on the final pass over this vocab tile; keep weights L2-cached across multi-pass tiles
    const uint64_t pol = (m == 0ull) ? pol_ef : pol_norm;
    float c[BG][4];
#pragma unroll
    for (int bi = 0; bi < BG; ++bi) c[bi][0] = c[bi][1] = c[bi][2] = c[bi][3] = 0.f;

    uint32_t h_cur = 0;
    uint4 b_cur = (p0 < p1) ? load_w(p0, h_cur, pol) : make_uint4(0, 0, 0, 0);
    if (nb == 1) {
      const int gr0 = qg[0] * 16 + g, gr1 = gr0 + 8;
      const bool ok0 = gr0 < M, ok1 = gr1 < M;
      const __nv_bfloat16* x0 = x + (size_t)(ok0 ? gr0 : 0) * K + 8 * t;
      const __nv_bfloat16* x1 = x + (size_t)(ok1 ? gr1 : 0) * K + 8 * t;
      for (int p = p0; p < p1; ++p) {
        uint32_t h_nxt = 0;
        uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
        const uint4 wv = ((int)h_cur >= 0) ? bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
        b_cur = b_nxt;
        h_cur = h_nxt;
        const uint4 a = ok0 ? __ldg(reinterpret_cast<const uint4*>(x0 + p * 32)) : make_uint4(0, 0, 0, 0);
        const uint4 a2 = ok1 ? __ldg(reinterpret_cast<const uint4*>(x1 + p * 32)) : make_uint4(0, 0, 0, 0);
        mma_bf16(c[0], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
        mma_bf16(c[0], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
      }
    } else if (nb <= 4) {
      for (int p = p0; p < p1; ++p) {
        uint32_t h_nxt = 0;
        uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
        const uint4 wv = ((int)h_cur >= 0) ? bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
        b_cur = b_nxt;
        h_cur = h_nxt;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
          if (bi < nb) {
            const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
            const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr0 * K + p * 32 + 8 * t))
                                    : make_uint4(0, 0, 0, 0);
            const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr1 * K + p * 32 + 8 * t))
                                     : make_uint4(0, 0, 0, 0);
            mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
            mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
          }
        }
      }
    } else {
      for (int p = p0; p < p1; ++p) {
        uint32_t h_nxt = 0;
        uint4 b_nxt = (p + 1 < p1) ? load_w(p + 1, h_nxt, pol) : make_uint4(0, 0, 0, 0);
        const uint4 wv = ((int)h_cur >= 0) ? bf16x_dec(b_cur.x, b_cur.y, b_cur.z, h_cur) : b_cur;
        b_cur = b_nxt;
        h_cur = h_nxt;
#pragma unroll
        for (int bi = 0; bi < BG; ++bi) {
          if (bi < nb) {
            const int gr0 = qg[bi] * 16 + g, gr1 = gr0 + 8;
            const uint4 a = gr0 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr0 * K + p * 32 + 8 * t))
                                    : make_uint4(0, 0, 0, 0);
            const uint4 a2 = gr1 < M ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)gr1 * K + p * 32 + 8 * t))
                                     : make_uint4(0, 0, 0, 0);
            mma_bf16(c[bi], a.x, a2.x, a.y, a2.y, wv.x, wv.y);
            mma_bf16(c[bi], a.z, a2.z, a.w, a2.w, wv.z, wv.w);
          }
        }
      }
    }

    // Reduce & write in chunks of 4 groups reusing 16 KB SMEM (exact same w=0..7 sum order)
    for (int base = 0; base < nb; base += 4) {
      const int cnt = (nb - base < 4) ? (nb - base) : 4;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const int bi = base + sub;
        if (bi < nb) {
          float c0, c1, c2, c3;
          // Static unrolled select to keep c[BG][4] purely in registers (0 local/stack spill)
          switch (bi) {
            case 0:  c0 = c[0][0];  c1 = c[0][1];  c2 = c[0][2];  c3 = c[0][3];  break;
            case 1:  c0 = c[1][0];  c1 = c[1][1];  c2 = c[1][2];  c3 = c[1][3];  break;
            case 2:  c0 = c[2][0];  c1 = c[2][1];  c2 = c[2][2];  c3 = c[2][3];  break;
            case 3:  c0 = c[3][0];  c1 = c[3][1];  c2 = c[3][2];  c3 = c[3][3];  break;
            case 4:  c0 = c[4][0];  c1 = c[4][1];  c2 = c[4][2];  c3 = c[4][3];  break;
            case 5:  c0 = c[5][0];  c1 = c[5][1];  c2 = c[5][2];  c3 = c[5][3];  break;
            case 6:  c0 = c[6][0];  c1 = c[6][1];  c2 = c[6][2];  c3 = c[6][3];  break;
            case 7:  c0 = c[7][0];  c1 = c[7][1];  c2 = c[7][2];  c3 = c[7][3];  break;
            case 8:  c0 = c[8][0];  c1 = c[8][1];  c2 = c[8][2];  c3 = c[8][3];  break;
            case 9:  c0 = c[9][0];  c1 = c[9][1];  c2 = c[9][2];  c3 = c[9][3];  break;
            case 10: c0 = c[10][0]; c1 = c[10][1]; c2 = c[10][2]; c3 = c[10][3]; break;
            default: c0 = c[11][0]; c1 = c[11][1]; c2 = c[11][2]; c3 = c[11][3]; break;
          }
          red[warp][sub][g][2 * t] = c0;
          red[warp][sub][g][2 * t + 1] = c1;
          red[warp][sub][g + 8][2 * t] = c2;
          red[warp][sub][g + 8][2 * t + 1] = c3;
        }
      }
      __syncthreads();
      for (int idx = tid; idx < cnt * 128; idx += 256) {
        const int sub = idx >> 7, r = (idx >> 3) & 15, col = idx & 7;
        const int gr = s_qg[base + sub] * 16 + r;
        if (gr < M) {
          float sum = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) sum += red[w][sub][r][col];
          yf[(size_t)gr * N + n0 + col] = sum;
        }
      }
      if (base + 4 < nb || m != 0ull) __syncthreads();
    }
  }
  pdl_launch_dependents();
}

void gemm_bf16x_head_masked2d(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K,
                              const uint64_t* mask2d, float* yf, cudaStream_t st) {
  if (M < 1 || M > 1024 || (N & 7) || (K & 31))
    die("gemm_bf16x_head_masked2d: unsupported M=%d N=%d K=%d", M, N, K);
  launch_pdl(k_gemm_bf16x_head_masked2d, dim3(N / 8), dim3(256), 0, st, true, x, M, W, N, K, mask2d, yf);
}

void gemm_bf16x_head(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W,
                     int N, int K, float* yf, __nv_bfloat16* pre, cudaStream_t st) {
  if (M < 1 || M > 1024 || (N & 63) || (K & 31) || !pre)
    die("gemm_bf16x_head: unsupported M=%d N=%d K=%d", M, N, K);
  rmsnorm(x, norm_w, M, K, eps, pre, nullptr, nullptr, st, 0);
  const dim3 grid(N / 64), blk(256);
  auto launch_chunk = [&](const __nv_bfloat16* xp, int m, float* yp) {
    const int G = (m + 15) / 16;
    if (G <= 4)       launch_pdl(k_gemm_bf16x_head<4>,  grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 8)  launch_pdl(k_gemm_bf16x_head<8>,  grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 12) launch_pdl(k_gemm_bf16x_head<12>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 16) launch_pdl(k_gemm_bf16x_head<16>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 20) launch_pdl(k_gemm_bf16x_head<20>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 24) launch_pdl(k_gemm_bf16x_head<24>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 30) launch_pdl(k_gemm_bf16x_head<30>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else if (G <= 36) launch_pdl(k_gemm_bf16x_head<36>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
    else              launch_pdl(k_gemm_bf16x_head<40>, grid, blk, 0, st, true, xp, m, W, N, K, yp);
  };
  if (M <= 640) {
    launch_chunk(pre, M, yf);
  } else {
    // Zero-spill balanced split for M=641..1024 (avoids k_gemm_bf16x_head<48> 255-reg/80B-stack spill)
    const int m0 = ((M + 1) / 2 + 15) & ~15;
    launch_chunk(pre, m0, yf);
    launch_chunk(pre + (size_t)m0 * K, M - m0, yf + (size_t)m0 * N);
  }
}

void gemv_bf16_norm_rows(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W,
                         bool coded, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* pre) {
  if (M <= kMaxRows) {
    if (coded) gemv_bf16x_norm(x, norm_w, eps, M, W, N, K, yf, nullptr, cfg, st);
    else gemv_bf16_norm(x, norm_w, eps, M, W, N, K, yf, nullptr, cfg, st);
    return;
  }
  const int max_m = pre ? 16 * kMaxRows : 4 * kMaxRows;
  if (M > max_m || cfg.wn * cfg.wk > 16 || K % 256) die("gemv_bf16_norm_rows: unsupported call M=%d K=%d", M, K);
  const NormIn nin{x, norm_w, eps, nullptr, nullptr, nullptr};
  if (pre) {  // the rows normalised once, by a CTA of the head kernel's shape per group of 16
    __nv_bfloat16* xn = pre;  // [M][K], the caller's (no allocation here: this may run inside a graph capture)
    const int G = (M + kMaxRows - 1) / kMaxRows;
    launch_pdl(k_gemv16_prenorm, dim3(G), dim3(32 * cfg.wn * cfg.wk), 0, st, cfg.pdl, nin, M, K, xn);
    const NormIn nin2{xn, norm_w, eps, nullptr, nullptr, nullptr};
    if (coded) dispatch16rg<kBF16X, true>(nin2, M, W, N, K, yf, cfg, st);
    else dispatch16rg<kBF16, true>(nin2, M, W, N, K, yf, cfg, st);
    return;
  }
  if (coded) dispatch16rg<kBF16X, false>(nin, M, W, N, K, yf, cfg, st);
  else dispatch16rg<kBF16, false>(nin, M, W, N, K, yf, cfg, st);
}

void gemv_woa(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
              __nv_bfloat16* y, GemvCfg cfg, bool cuda_cores, cudaStream_t st, uint8_t* q, uint8_t* qs) {
  dispatch16<kWOA>(x, M, W, S, N, K, group_rows, nullptr, y, q, qs, cfg, cuda_cores, st);
}

void gemv_bf16_rows(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st) {
  if (M <= kMaxRows) return gemv_bf16(x, M, W, N, K, yf, nullptr, cfg, false, st);
  dispatch16rgx<kBF16>(x, M, W, nullptr, N, K, N, yf, nullptr, nullptr, nullptr, cfg, st);
}

void gemv_woa_rows(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                   __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st, uint8_t* q, uint8_t* qs) {
  if (M <= kMaxRows) return gemv_woa(x, M, W, S, N, K, group_rows, y, cfg, false, st, q, qs);
  dispatch16rgx<kWOA>(x, M, W, S, N, K, group_rows, nullptr, y, q, qs, cfg, st);
}

void gemv_fp8w_f32(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st) {
  dispatch16<kWOA>(x, M, W, S, N, K, N, yf, nullptr, nullptr, nullptr, cfg, false, st);
}

void gemv_fp8w_f32_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W,
                        const uint8_t* S, int N, int K, float* yf, GemvCfg cfg, cudaStream_t st, uint8_t* q_out,
                        uint8_t* qs_out) {
  if (M < 1 || M > kMaxRows || cfg.wn * cfg.wk > 16 || K % 256)
    die("gemv_fp8w_f32_norm: unsupported call M=%d K=%d", M, K);
  const NormIn nin{x, norm_w, eps, nullptr, q_out, qs_out};
  if (M > kLowRows) {
    switch (cfg.mt) {
      case 1: launch16<kWOA, 1, false, true, kMaxRows>(nullptr, M, W, S, N, K, N, yf, nullptr, nullptr, nullptr, cfg, st, nin); break;
      case 2: launch16<kWOA, 2, false, true, kMaxRows>(nullptr, M, W, S, N, K, N, yf, nullptr, nullptr, nullptr, cfg, st, nin); break;
      default: die("gemv_fp8w_f32_norm: mt=%d", cfg.mt);
    }
    return;
  }
  switch (cfg.mt) {
    case 1: launch16<kWOA, 1, false, true>(nullptr, M, W, S, N, K, N, yf, nullptr, nullptr, nullptr, cfg, st, nin); break;
    case 2: launch16<kWOA, 2, false, true>(nullptr, M, W, S, N, K, N, yf, nullptr, nullptr, nullptr, cfg, st, nin); break;
    default: die("gemv_fp8w_f32_norm: mt=%d", cfg.mt);
  }
}

}  // namespace dsk
