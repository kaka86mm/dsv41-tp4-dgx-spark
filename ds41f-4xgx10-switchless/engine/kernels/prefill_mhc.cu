// mHC for prefill chunks (M5): the residual stream's work at a sublayer boundary in one pass.
//
// Between two sublayers model.py's Block.forward does, per row: y = hc_post(sub, res, post, comb) (the
// sublayer output back into the 4-copy stream), x = norm(hc_pre(y, pre)) (the next sublayer's input) and
// the next coefficients, Sinkhorn(hc_fn . y * rsqrt(mean(y^2) + eps)). Single-pass mHC takes pre, post and
// comb from the previous boundary, so all three need only y and one pass over the stream does them all.
// A CTA owns R rows (32, or 16, 8, 4 for small chunks, whose few 32-row CTAs leave most SMs idle) and
// streams sub and res through shared memory in blocks of 64 columns (of each copy), 96 / R blocks deep
// (at most 12): it writes y and the unnormalised x, sums x^2 in attn::hc_pre's order and projects y on
// tensor cores, hc_fn's fp32 weights split into three bf16 parts (exact), bf16 MMA with fresh fp32 partial
// sums per block. Every CTA reads all 2.9 MB of parts from L2, which costs (16-row CTAs: +20 % on the
// boundary at 8192 rows), and each warp loads its parts for the next block into registers while the
// current one streams. Then the Sinkhorn per row (4 lanes per row) and the norm of x, re-read by the warp
// that wrote it, act_quant optional. A row's thread roles and sums are the same for every R: the same bits.
// Optionally the CTA prefetches into L2 the parts and its rows of the block pfd blocks ahead: a chunk of few
// CTAs pulls hc_fn's parts (cold: each boundary has its own) and res from DRAM only a block or two ahead.
// hc_post, hc_pre, the norm and the Sinkhorn are attn's op for op (bit-identical); the projection
// differs from attn::hc_partial (and cuBLAS) in summation order only.
#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kDim;
using attn::kHcDim;

constexpr int kBCols = 64;                       // columns of each copy per block
constexpr int kBThreads = 256;
constexpr int kNBlk = kDim / kBCols;             // 80 blocks
constexpr int kEPerRow = kBCols / 8;             // elementwise threads per row, 8 columns each
constexpr int kYStride = 4 * kBCols * 2 + 16;    // y tile row (bytes): ldmatrix without bank conflicts
constexpr int kFnPairs = kHcDim / 32;            // pairs of k16 steps
constexpr int kFnU32 = 36;                       // per lane and pair: 2 steps x 3 n-tiles x 3 parts x 2
constexpr int kFnU4 = kFnU32 / 4;
static_assert(32 * kEPerRow == kBThreads && 4 * kBCols == 32 * (kBThreads / 32), "a pair of k16 steps per warp");
static_assert(kBCols == 64 && kNBlk % 4 == 0, "the norm's column classes (below)");

template <int R, int S_OVR = 0>
struct BSmem {
  static constexpr int S = S_OVR > 0 ? S_OVR : (R >= 32 ? 3 : R == 16 ? 6 : 12);  // stages: 60 KB (or 2-stage 31 KB for R=16)
  static constexpr int MT = (R + 15) / 16;                   // m16 tiles of the projection
  uint8_t stage[S][5 * R * kBCols * 2];  // sub + the 4 copies of res; reused for the warps' projection partials
  uint8_t ytile[16 * MT * kYStride];
  float mix[R][24];                      // pre, post, comb of the previous boundary
  float raw[R][25];                      // projection, sum of squares
  static_assert(sizeof(float) * 8 * 16 * MT * 24 <= sizeof(stage), "partials alias");
};

// The stream is read and written once: evict_first, so that x (re-read at the end) and hc_fn's parts (read
// by every CTA) stay in L2.
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t policy_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 ld16_cg_pol(const void* p, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ld16_nc_pol(const void* p, uint64_t pol) {
  uint4 v;
  asm("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint4 ld16_ef(const void* p) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ void st16_ef(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
// (ptxas 13.0 gave cp.async with a cache hint here a misaligned uniform descriptor, desc[UR1]: illegal
// instruction. The loads go without the hint.)
__device__ __forceinline__ void cp16_pol(void* dst, const void* src, bool pred, uint64_t) { pa::cp16(dst, src, pred); }
__device__ __forceinline__ void st16_pol(void* p, uint4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void discard_l2_128(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;" ::"l"(p) : "memory");
}
__device__ __forceinline__ void unpack8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) v[2 * i] = __uint_as_float(w[i] << 16), v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
}
// 8 values that are bf16 already -> packed bf16 (exact)
__device__ __forceinline__ uint4 pack8(const float (&v)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w[i] = (__float_as_uint(v[2 * i]) >> 16) | (__float_as_uint(v[2 * i + 1]) & 0xffff0000u);
  return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ float sigmoidf_ref(float v) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v))); }
// torch's 4-element sums (attn/mhc.cu): over the last dim (a+c)+(b+d), over dim -2 ((a+b)+c)+d
__device__ __forceinline__ float sum4_last(float a, float b, float c, float d) {
  return __fadd_rn(__fadd_rn(a, c), __fadd_rn(b, d));
}
__device__ __forceinline__ float sum4_seq(float a, float b, float c, float d) {
  return __fadd_rn(__fadd_rn(__fadd_rn(a, b), c), d);
}

// fn [24][20480] -> three bf16 parts (hi, mid, lo: their sum is fn exactly) as B fragments of
// m16n8k16 (n = output): per pair of k16 steps and lane 36 words [step u][n-tile][part][b0, b1], stored
// as [pair][uint4 of the 36 words][lane] so that a warp's loads coalesce.
__global__ void hc_fn_parts_kernel(const float* __restrict__ fn, uint32_t* __restrict__ parts) {
  const int n = kFnPairs * 32 * kFnU32;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += gridDim.x * blockDim.x) {
    const int i = idx % kFnU32, lane = (idx / kFnU32) % 32, pair = idx / (kFnU32 * 32);
    // Part-outer layout: p=0 (hi) in words 0..11 (fr[0..2]), p=1 (mid) in 12..23 (fr[3..5]), p=2 (lo) in 24..35 (fr[6..8])
    const int p = i / 12, rem = i % 12, u = rem / 6, nt = (rem % 6) / 2, reg = rem & 1;
    const int g = lane >> 2, t = lane & 3, o = 8 * nt + g, k = 16 * (2 * pair + u) + 2 * t + 8 * reg;
    uint32_t w = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float f = fn[(size_t)o * kHcDim + k + h];
      const float hi = attn::bfround(f), r = __fsub_rn(f, hi), mid = attn::bfround(r), lo = attn::bfround(__fsub_rn(r, mid));
      const float v = p == 0 ? hi : p == 1 ? mid : lo;
      w |= (__float_as_uint(v) >> 16) << (16 * h);
    }
    parts[(((size_t)pair * kFnU4 + i / 4) * 32 + lane) * 4 + (i & 3)] = w;
  }
}

template <int R, bool POST, int NP = 3, int S_OVR = 0>
__global__ void __launch_bounds__(kBThreads) hc_boundary_kernel(HcBoundary a, int rows, int pfd) {
  constexpr int kBRows = R, kBStages = BSmem<R, S_OVR>::S, kMT = BSmem<R, S_OVR>::MT, kRowsP = 16 * kMT;
  constexpr int kSubBytes = kBRows * kBCols * 2;  // sub per block
  extern __shared__ __align__(16) uint8_t smem_raw[];
  BSmem<R, S_OVR>& sm = *reinterpret_cast<BSmem<R, S_OVR>*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * kBRows, nr = min(kBRows, rows - r0);
  const bool proj = a.fn_parts != nullptr;
  for (int i = tid; i < kBRows * 24; i += kBThreads) {
    const int rr = i / 24, k = i % 24, r = r0 + rr;
    float v = 0.f;
    if (rr < nr) v = k < 4 ? a.pre[r * 4 + k] : !POST ? 0.f : k < 8 ? a.post[r * 4 + k - 4] : a.comb[r * 16 + k - 8];
    sm.mix[rr][k] = v;
  }
  if constexpr (kBRows < kRowsP)  // the m16 tile's rows past R: zeros, never read back
    for (int i = tid; i < (kRowsP - kBRows) * kYStride / 16; i += kBThreads)
      reinterpret_cast<uint4*>(sm.ytile + kBRows * kYStride)[i] = make_uint4(0, 0, 0, 0);
  const uint64_t pol_stream = policy_evict_first();
  auto load = [&](int cb, int st) {
    uint8_t* s0 = sm.stage[st];
    constexpr int kSubChunks = kBRows * kEPerRow;
#pragma unroll
    for (int i = POST ? tid : tid + kSubChunks; i < 5 * kSubChunks; i += kBThreads) {
      if (i < kSubChunks) {
        const int rr = i / kEPerRow, c = i % kEPerRow;
        const bool ok = rr < nr;
        cp16_pol(s0 + rr * (kBCols * 2) + c * 16, a.sub + (size_t)(ok ? r0 + rr : 0) * kDim + cb * kBCols + c * 8, ok,
                 pol_stream);
      } else {
        const int i2 = i - kSubChunks, rr = i2 / (4 * kEPerRow), j = (i2 / kEPerRow) & 3, c = i2 % kEPerRow;
        const bool ok = rr < nr;
        cp16_pol(s0 + kSubBytes + (rr * 4 + j) * (kBCols * 2) + c * 16,
                 a.res + (size_t)(ok ? r0 + rr : 0) * kHcDim + j * kDim + cb * kBCols + c * 8, ok, pol_stream);
      }
    }
  };

  // elementwise slot: row er (a warp has 4 rows), columns 8 ec .. 8 ec + 7 of each block; projection slot:
  // warp w takes copy w / 2, columns 32 (w & 1) .. + 31 of each block (a pair of k16 steps), both m16 tiles
  const int er = tid / kEPerRow, ec = tid % kEPerRow, pj = warp >> 1, ph = warp & 1;
  const bool erow = er < nr;
  constexpr int kLoadU4 = NP * 3;
  uint4 fr[kLoadU4];  // the warp's active parts for the current block (3 uint4s per part)
  auto fn_load = [&](int cb) {
    const uint4* fp = reinterpret_cast<const uint4*>(a.fn_parts) +
                      (size_t)((pj * kDim + cb * kBCols + ph * 32) >> 5) * kFnU4 * 32 + lane;
#pragma unroll
    for (int i = 0; i < kLoadU4; ++i) fr[i] = __ldg(fp + i * 32);
  };
  if (proj) fn_load(0);
  float acc[kMT][3][4] = {};
  float ssy = 0.f, sx[4][8] = {};  // y^2; x^2 by column class, the current block's first (the norm's order)
#pragma unroll
  for (int s = 0; s < kBStages - 1; ++s) {
    load(s, s);
    pa::cp_commit();
  }
#pragma unroll 1
  for (int cb = 0; cb < kNBlk; ++cb) {
    pa::cp_wait<kBStages - 2>();
    __syncthreads();
    if (cb + kBStages - 1 < kNBlk) load(cb + kBStages - 1, (cb + kBStages - 1) % kBStages);
    pa::cp_commit();
    if (pfd && cb + pfd < kNBlk) {  // block cb + pfd into L2: each copy's two pairs of parts (72 lines), the rows
      const int pb = cb + pfd;
      for (int i = tid; i < 4 * 72 + 5 * kBRows; i += kBThreads) {
        const void* p;
        if (i < 4 * 72) {
          if (!proj) continue;
          p = reinterpret_cast<const uint8_t*>(a.fn_parts) + (size_t)((i / 72) * (kDim / 32) + 2 * pb) * (kFnU4 * 512) +
              (i % 72) * 128;
        } else {
          const int rr = (i - 4 * 72) / 5, j = (i - 4 * 72) % 5;
          if (rr >= nr || (j == 4 && !POST)) continue;
          p = j < 4 ? a.res + (size_t)(r0 + rr) * kHcDim + j * kDim + pb * kBCols : a.sub + (size_t)(r0 + rr) * kDim + pb * kBCols;
        }
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
      }
    }
    const uint8_t* s0 = sm.stage[cb % kBStages];
    if (er < kBRows) {
      const float* m = sm.mix[er];
      float y[4][8];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        unpack8(*reinterpret_cast<const uint4*>(s0 + kSubBytes + (er * 4 + j) * (kBCols * 2) + ec * 16), y[j]);
      if constexpr (POST) {  // y[j] = bf16(post[j] sub + (((c0j x0 + c1j x1) + c2j x2) + c3j x3)), attn::hc_post
        if (a.sub_prev != nullptr) {
          // Phase-1 skip_h4b: recompute previous boundary's stream mid = hc_post(sub_prev, res, post_prev, comb_prev)
          // exactly into y (y holds this boundary's res copies), then apply this boundary's hc_post to mid.
          float pp[4], cp[16], spf[8];
          if (er < nr) {
            const int r = r0 + er;
#pragma unroll
            for (int j = 0; j < 4; ++j) pp[j] = a.post_prev[r * 4 + j];
#pragma unroll
            for (int i = 0; i < 16; ++i) cp[i] = a.comb_prev[r * 16 + i];
            unpack8(*reinterpret_cast<const uint4*>(a.sub_prev + (size_t)r * kDim + cb * kBCols + ec * 8), spf);
          } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) pp[j] = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) cp[i] = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) spf[e] = 0.f;
          }
          __syncwarp();
          if (er < nr && ec == 0 && a.discard_sub_prev)
            discard_l2_128(a.sub_prev + (size_t)(r0 + er) * kDim + cb * kBCols);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float x0 = y[0][e], x1 = y[1][e], x2 = y[2][e], x3 = y[3][e];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              float v = __fadd_rn(__fmul_rn(cp[0 * 4 + j], x0), __fmul_rn(cp[1 * 4 + j], x1));
              v = __fadd_rn(v, __fmul_rn(cp[2 * 4 + j], x2));
              v = __fadd_rn(v, __fmul_rn(cp[3 * 4 + j], x3));
              y[j][e] = attn::bfround(__fadd_rn(__fmul_rn(pp[j], spf[e]), v));
            }
          }
        }
        float sf[8];
        unpack8(*reinterpret_cast<const uint4*>(s0 + er * (kBCols * 2) + ec * 16), sf);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float x0 = y[0][e], x1 = y[1][e], x2 = y[2][e], x3 = y[3][e];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v = __fadd_rn(__fmul_rn(m[8 + j], x0), __fmul_rn(m[12 + j], x1));
            v = __fadd_rn(v, __fmul_rn(m[16 + j], x2));
            v = __fadd_rn(v, __fmul_rn(m[20 + j], x3));
            y[j][e] = attn::bfround(__fadd_rn(__fmul_rn(m[4 + j], sf[e]), v));
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 pk = pack8(y[j]);
        if (POST && erow && a.y) st16_pol(a.y + (size_t)(r0 + er) * kHcDim + j * kDim + cb * kBCols + ec * 8, pk, pol_stream);
        *reinterpret_cast<uint4*>(sm.ytile + er * kYStride + (j * kBCols + ec * 8) * 2) = pk;
#pragma unroll
        for (int e = 0; e < 8; ++e) ssy = __fmaf_rn(y[j][e], y[j][e], ssy);
      }
      // x = bf16(((p0 y0 + p1 y1) + p2 y2) + p3 y3), attn::hc_pre (normalised at the end)
      float xv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = __fadd_rn(__fmul_rn(m[0], y[0][e]), __fmul_rn(m[1], y[1][e]));
        v = __fadd_rn(v, __fmul_rn(m[2], y[2][e]));
        v = __fadd_rn(v, __fmul_rn(m[3], y[3][e]));
        xv[e] = attn::bfround(v);
        sx[0][e] = __fadd_rn(sx[0][e], __fmul_rn(xv[e], xv[e]));
        const float s3 = sx[0][e];
        sx[0][e] = sx[1][e], sx[1][e] = sx[2][e], sx[2][e] = sx[3][e], sx[3][e] = s3;
      }
      if (erow && a.x_out) *reinterpret_cast<uint4*>(a.x_out + (size_t)(r0 + er) * kDim + cb * kBCols + ec * 8) = pack8(xv);
    }
    if constexpr (POST) {
      if (a.discard_sub && tid < nr) discard_l2_128(a.sub + (size_t)(r0 + tid) * kDim + cb * kBCols);
    }
    if (a.discard_res && tid < nr * 4) {
      const int rr = tid >> 2, j = tid & 3;
      discard_l2_128(a.res + (size_t)(r0 + rr) * kHcDim + j * kDim + cb * kBCols);
    }
    if (!proj) continue;
    __syncthreads();
    {
      float part[kMT][3][4] = {};
      const uint32_t* fw = reinterpret_cast<const uint32_t*>(fr);
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
          uint32_t af[4];
          pa::ldsm_x4(af, sm.ytile + ((lane & 15) + 16 * mt) * kYStride +
                              (pj * kBCols + ph * 32 + u * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int p = NP - 1; p >= 0; --p)  // smallest part first
              pa::mma_bf16(part[mt][nt], af, fw[((p * 2 + u) * 3 + nt) * 2], fw[((p * 2 + u) * 3 + nt) * 2 + 1]);
        }
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 3; ++nt)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], part[mt][nt][i]);
    }
    if (cb + 1 < kNBlk) fn_load(cb + 1);
  }
  pa::cp_wait_all();
  __syncthreads();

  // The norm's sum of squares, attn::hc_pre's order: its thread 32 w + l adds the columns 32 w + l + 256 i
  // over i, then warp_sum (lanes xor 16, 8, 4, 2, 1), then the 8 warps in order. This thread holds columns
  // 64 h + 8 ec + e of the blocks of class h = cb & 3, so w = 2 h + ec / 4 and l = 8 (ec & 3) + e: xor 16
  // and 8 are lanes xor 2 and 1 here, xor 4, 2 and 1 are within e. rsx: rs of the row (the warp's 4 rows).
  float rsx = 0.f;
  if (a.norm_w) {
    float r[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float sv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) sv[e] = sx[h][e];
#pragma unroll
      for (int o = 2; o > 0; o >>= 1)
#pragma unroll
        for (int e = 0; e < 8; ++e) sv[e] = __fadd_rn(sv[e], __shfl_xor_sync(0xffffffffu, sv[e], o));
#pragma unroll
      for (int o = 4; o > 0; o >>= 1)
#pragma unroll
        for (int e = 0; e < o; ++e) sv[e] = __fadd_rn(sv[e], sv[e + o]);
      r[h] = sv[0];
    }
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, __shfl_sync(0xffffffffu, r[w >> 1], (lane & 24) + 4 * (w & 1)));
    rsx = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / kDim), attn::kNormEps));
  }

  if (proj) {
    // sum of squares per row (a row's 8 threads are 8 lanes); the warps' partials, summed in warp order
#pragma unroll
    for (int o = kEPerRow / 2; o > 0; o >>= 1) ssy += __shfl_xor_sync(0xffffffffu, ssy, o);
    if (ec == 0 && er < kBRows) sm.raw[er][24] = ssy;
    float(*red)[kRowsP][24] = reinterpret_cast<float(*)[kRowsP][24]>(&sm.stage[0][0]);
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        red[warp][16 * mt + g][8 * nt + 2 * t] = acc[mt][nt][0];
        red[warp][16 * mt + g][8 * nt + 2 * t + 1] = acc[mt][nt][1];
        red[warp][16 * mt + g + 8][8 * nt + 2 * t] = acc[mt][nt][2];
        red[warp][16 * mt + g + 8][8 * nt + 2 * t + 1] = acc[mt][nt][3];
      }
    __syncthreads();
    for (int i = tid; i < kBRows * 24; i += kBThreads) {
      const int rr = i / 24, o = i % 24;
      float s = red[0][rr][o];
#pragma unroll
      for (int w = 1; w < 8; ++w) s = __fadd_rn(s, red[w][rr][o]);
      sm.raw[rr][o] = s;
    }
    __syncthreads();
    // attn::hc_finish with the 4x4 matrix spread over a lane quad (lane j of the quad holds row j); whole
    // warps run (at least one), rows past nr only compute (rows past R: row R - 1's)
    if (tid < (kBRows < 8 ? 32 : 4 * kBRows)) {
      const int rr = tid >> 2, j = tid & 3, r = r0 + rr;
      const bool valid = rr < nr;
      const float* p = sm.raw[rr < kBRows ? rr : kBRows - 1];
      if (valid && a.proj_out && j == 0)
        for (int i = 0; i < 25; ++i) a.proj_out[(size_t)r * 25 + i] = p[i];
      const float rs = rsqrtf(__fadd_rn(__fmul_rn(p[24], 1.0f / kHcDim), attn::kNormEps));
      const float s0 = a.scale[0], s1 = a.scale[1], s2 = a.scale[2];
      const float pre = __fadd_rn(sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[j], rs), s0), a.base[j])), attn::kHcEps);
      const float post = __fmul_rn(2.0f, sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[4 + j], rs), s1), a.base[4 + j])));
      if (valid) a.pre_out[r * 4 + j] = pre, a.post_out[r * 4 + j] = post;
      float c[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fmul_rn(__fmul_rn(p[8 + 4 * j + k], rs), s2), a.base[8 + 4 * j + k]);
      {
        const float mx = fmaxf(fmaxf(c[0], c[1]), fmaxf(c[2], c[3]));
        float e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) e[k] = expf(__fsub_rn(c[k], mx));
        const float sum = sum4_last(e[0], e[1], e[2], e[3]);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fdiv_rn(e[k], sum), attn::kHcEps);
      }
      const int qb = lane & ~3;
      auto colnorm = [&]() {
        float col[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int k = 0; k < 4; ++k) col[i][k] = __shfl_sync(0xffffffffu, c[k], qb + i);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float d = __fadd_rn(sum4_seq(col[0][k], col[1][k], col[2][k], col[3][k]), attn::kHcEps);
          c[k] = __fdiv_rn(c[k], d);
        }
      };
      colnorm();
#pragma unroll 1
      for (int it = 1; it < 20; ++it) {
        const float d = __fadd_rn(sum4_last(c[0], c[1], c[2], c[3]), attn::kHcEps);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __fdiv_rn(c[k], d);
        colnorm();
      }
      if (valid)
#pragma unroll
        for (int k = 0; k < 4; ++k) a.comb_out[r * 16 + 4 * j + k] = c[k];
    }
  }

  // RMSNorm of x (and act_quant): warp w re-reads its 4 rows, lane l columns 8 (l + 32 i) .. + 7, so a lane
  // quad is one act_quant group
  if (a.norm_w) {
    const uint4* nw = reinterpret_cast<const uint4*>(a.norm_w);
#pragma unroll 1
    for (int k = 0; k < 32 / kEPerRow; ++k) {
      const int rr = warp * (32 / kEPerRow) + k;
      const float rs = __shfl_sync(0xffffffffu, rsx, kEPerRow * k);
      if (rr >= nr) break;
      const size_t ro = (size_t)(r0 + rr) * kDim;
      uint4* xr = reinterpret_cast<uint4*>(a.x_out + ro);
      uint4 xv[kDim / 256];
#pragma unroll
      for (int i = 0; i < kDim / 256; ++i) xv[i] = __ldcg(xr + lane + 32 * i);
#pragma unroll
      for (int i = 0; i < kDim / 256; ++i) {
        const int c = lane + 32 * i;
        float v[8], w[8], o[8];
        unpack8(xv[i], v);
        unpack8(__ldg(nw + c), w);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = attn::bf2f(attn::f2bf(__fmul_rn(w[e], __fmul_rn(v[e], rs))));
        xr[c] = pack8(o);
        if (a.xq || a.xq4) {
          float mx = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(o[e]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          if (a.xq) {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint2 qv = make_uint2(e4m3x4_hw(o[0], o[1], o[2], o[3], inv), e4m3x4_hw(o[4], o[5], o[6], o[7], inv));
            *reinterpret_cast<uint2*>(a.xq + ro + 8 * c) = qv;
            if ((lane & 3) == 0) a.xs[(size_t)(r0 + rr) * (kDim / 32) + c / 4] = (uint8_t)sb;
          }
          if (a.xq4) {
            const uint32_t sb4 = act_scale_byte_fp4(mx);
            const float inv4 = __uint_as_float((254u - sb4) << 23);
            const uint32_t q4 = e2m1x2_pack(o[0] * inv4, o[1] * inv4)
                              | (e2m1x2_pack(o[2] * inv4, o[3] * inv4) << 8)
                              | (e2m1x2_pack(o[4] * inv4, o[5] * inv4) << 16)
                              | (e2m1x2_pack(o[6] * inv4, o[7] * inv4) << 24);
            *reinterpret_cast<uint32_t*>(a.xq4 + (size_t)(r0 + rr) * (kDim / 2) + 4 * c) = q4;
            if ((lane & 3) == 0) a.xs4[(size_t)(r0 + rr) * (kDim / 32) + c / 4] = (uint8_t)sb4;
          }
        }
      }
    }
  }
}


// The split boundary (hc_boundary_split; up to 512 rows): the default kernel's sums on more SMs. A CTA takes
// R rows (4, 8 or 16) and one half of each block's columns (blockIdx.y), so 32 rows run on 16, 8 or 4 CTAs
// instead of one. Every chain stays in one thread, in the default kernel's order: the projection's (copy,
// half) warp slot over the blocks, y^2 and x^2 per row and 8-column slot. The stream and hc_fn's parts come
// through shared memory S blocks ahead (cp.async), so no block waits on a load issued one block before;
// y goes through a tile that the chain and projection roles read. Each CTA leaves its partials in a scratch
// (the 4 warp slots' sums, y^2 and x^2 per slot); the second CTA of a row group to finish sums them in the
// default kernel's orders (warps 0..7, the lanes' butterflies), runs the Sinkhorn and the norm of x.
constexpr int kSHalf = kBCols / 2;              // columns of each copy per block and CTA
constexpr int kSThreads = 128;
constexpr int kSYStride = 4 * kSHalf * 2 + 16;  // y tile row (bytes): ldmatrix without bank conflicts
constexpr int kSPartU4 = kFnU4 * 32;            // a warp slot's parts per block (uint4)
constexpr int kSScr = 8 * 24 + 8 + 8 * 32;      // scratch floats a row: 8 slots' sums, y^2 and x^2 per slot
constexpr int kSMaxRows = 512;

template <int R, int NP = 3>
struct SSmem {
  static constexpr int S = R <= 8 ? 4 : 3;  // blocks in flight
  static constexpr int MT = (R + 15) / 16;
  static constexpr int kLoadU4 = NP * 3;
  static constexpr int kLoadPartU4 = kLoadU4 * 32;
  uint4 parts[S][4][kLoadPartU4];
  uint8_t stream[S][5 * R * kSHalf * 2];  // sub + the 4 copies of res, this half's columns
  uint8_t ytile[16 * MT * kSYStride];
  float mix[R][24];
  float raw[R][25];
  float rsx[R];
  int last;
};

template <int R, bool POST, int NP = 3>
__global__ void __launch_bounds__(kSThreads) hc_bsplit_kernel(HcBoundary a, int rows, float* scr, int* cnt) {
  constexpr int kS = SSmem<R, NP>::S, kMT = SSmem<R, NP>::MT, kRowsP = 16 * kMT, kSubB = R * kSHalf * 2;
  constexpr int kLoadU4 = SSmem<R, NP>::kLoadU4, kLoadPartU4 = SSmem<R, NP>::kLoadPartU4;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  SSmem<R, NP>& sm = *reinterpret_cast<SSmem<R, NP>*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, ph = blockIdx.y;
  const int r0 = blockIdx.x * R, nr = min(R, rows - r0), c0 = ph * kSHalf;
  const bool proj = a.fn_parts != nullptr;
  for (int i = tid; i < R * 24; i += kSThreads) {
    const int rr = i / 24, k = i % 24, r = r0 + rr;
    float v = 0.f;
    if (rr < nr) v = k < 4 ? a.pre[r * 4 + k] : !POST ? 0.f : k < 8 ? a.post[r * 4 + k - 4] : a.comb[r * 16 + k - 8];
    sm.mix[rr][k] = v;
  }
  for (int i = tid; i < (kRowsP - R) * kSYStride / 16; i += kSThreads)
    reinterpret_cast<uint4*>(sm.ytile + R * kSYStride)[i] = make_uint4(0, 0, 0, 0);
  const uint64_t pol_stream = policy_evict_first();
  auto load = [&](int cb, int st) {
    uint8_t* s0 = sm.stream[st];
    constexpr int kCh = R * (kSHalf / 8);
    for (int i = POST ? tid : tid + kCh; i < 5 * kCh; i += kSThreads) {
      if (i < kCh) {
        const int rr = i / 4, c = i % 4;
        const bool ok = rr < nr;
        pa::cp16(s0 + rr * (kSHalf * 2) + c * 16, a.sub + (size_t)(ok ? r0 + rr : 0) * kDim + cb * kBCols + c0 + c * 8, ok);
      } else {
        const int i2 = i - kCh, rr = i2 / 16, j = (i2 / 4) & 3, c = i2 % 4;
        const bool ok = rr < nr;
        pa::cp16(s0 + kSubB + (rr * 4 + j) * (kSHalf * 2) + c * 16,
                 a.res + (size_t)(ok ? r0 + rr : 0) * kHcDim + j * kDim + cb * kBCols + c0 + c * 8, ok);
      }
    }
    if (proj)
      for (int i = tid; i < 4 * kLoadPartU4; i += kSThreads) {
        const int pj = i / kLoadPartU4, k = i % kLoadPartU4;
        pa::cp16(&sm.parts[st][pj][k],
                 reinterpret_cast<const uint4*>(a.fn_parts) + (size_t)((pj * kDim + cb * kBCols + c0) >> 5) * kSPartU4 + k, true);
      }
  };
  // chain slot: row cr, columns 8 cec .. + 7 of the half (slot 4 ph + cec of the default kernel's 8);
  // projection slot: warp pj takes copy pj (the default kernel's warp 2 pj + ph)
  const int cr = tid >> 2, cec = tid & 3, pj = warp;
  const bool chain = tid < 4 * R;
  float acc[kMT][3][4] = {};
  float ssy = 0.f, sx[4][8] = {};
#pragma unroll
  for (int s = 0; s < kS - 1; ++s) {
    load(s, s);
    pa::cp_commit();
  }
#pragma unroll 1
  for (int cb = 0; cb < kNBlk; ++cb) {
    pa::cp_wait<kS - 2>();
    __syncthreads();
    if (cb + kS - 1 < kNBlk) load(cb + kS - 1, (cb + kS - 1) % kS);
    pa::cp_commit();
    const int st = cb % kS;
    const uint8_t* s0 = sm.stream[st];
    for (int u = tid; u < R * 16; u += kSThreads) {  // y: row, slot, copy
      const int rr = u >> 4, ec = (u >> 2) & 3, j = u & 3;
      float y[8];
      unpack8(*reinterpret_cast<const uint4*>(s0 + kSubB + (rr * 4 + j) * (kSHalf * 2) + ec * 16), y);
      if constexpr (POST) {  // attn::hc_post, as the default kernel
        const float* m = sm.mix[rr];
        float xs[4][8], sf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) unpack8(*reinterpret_cast<const uint4*>(s0 + kSubB + (rr * 4 + i) * (kSHalf * 2) + ec * 16), xs[i]);
        unpack8(*reinterpret_cast<const uint4*>(s0 + rr * (kSHalf * 2) + ec * 16), sf);
        if (a.sub_prev != nullptr) {
          // Phase-1 skip_h4b: xs <- mid = hc_post(sub_prev, res, post_prev, comb_prev), in place (xs copies res).
          float pp[4], cp[16], spf[8];
          if (rr < nr) {
            const int r = r0 + rr;
#pragma unroll
            for (int i = 0; i < 4; ++i) pp[i] = a.post_prev[r * 4 + i];
#pragma unroll
            for (int i = 0; i < 16; ++i) cp[i] = a.comb_prev[r * 16 + i];
            unpack8(*reinterpret_cast<const uint4*>(a.sub_prev + (size_t)r * kDim + cb * kBCols + c0 + ec * 8), spf);
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) pp[i] = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) cp[i] = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) spf[e] = 0.f;
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float x0 = xs[0][e], x1 = xs[1][e], x2 = xs[2][e], x3 = xs[3][e];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              float v = __fadd_rn(__fmul_rn(cp[0 * 4 + i], x0), __fmul_rn(cp[1 * 4 + i], x1));
              v = __fadd_rn(v, __fmul_rn(cp[2 * 4 + i], x2));
              v = __fadd_rn(v, __fmul_rn(cp[3 * 4 + i], x3));
              xs[i][e] = attn::bfround(__fadd_rn(__fmul_rn(pp[i], spf[e]), v));
            }
          }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float v = __fadd_rn(__fmul_rn(m[8 + j], xs[0][e]), __fmul_rn(m[12 + j], xs[1][e]));
          v = __fadd_rn(v, __fmul_rn(m[16 + j], xs[2][e]));
          v = __fadd_rn(v, __fmul_rn(m[20 + j], xs[3][e]));
          y[e] = attn::bfround(__fadd_rn(__fmul_rn(m[4 + j], sf[e]), v));
        }
      }
      const uint4 pk = pack8(y);
      if (POST && a.y && rr < nr) st16_pol(a.y + (size_t)(r0 + rr) * kHcDim + j * kDim + cb * kBCols + c0 + ec * 8, pk, pol_stream);
      *reinterpret_cast<uint4*>(sm.ytile + rr * kSYStride + (j * kSHalf + ec * 8) * 2) = pk;
    }
    __syncthreads();
    if (chain) {  // y^2 and x = hc_pre(y), x^2 by column class: the default kernel's chains
      const float* m = sm.mix[cr];
      float y[4][8];
#pragma unroll
      for (int j = 0; j < 4; ++j) unpack8(*reinterpret_cast<const uint4*>(sm.ytile + cr * kSYStride + (j * kSHalf + cec * 8) * 2), y[j]);
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) ssy = __fmaf_rn(y[j][e], y[j][e], ssy);
      float xv[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = __fadd_rn(__fmul_rn(m[0], y[0][e]), __fmul_rn(m[1], y[1][e]));
        v = __fadd_rn(v, __fmul_rn(m[2], y[2][e]));
        v = __fadd_rn(v, __fmul_rn(m[3], y[3][e]));
        xv[e] = attn::bfround(v);
        sx[0][e] = __fadd_rn(sx[0][e], __fmul_rn(xv[e], xv[e]));
        const float s3 = sx[0][e];
        sx[0][e] = sx[1][e], sx[1][e] = sx[2][e], sx[2][e] = sx[3][e], sx[3][e] = s3;
      }
      if (cr < nr && a.x_out) *reinterpret_cast<uint4*>(a.x_out + (size_t)(r0 + cr) * kDim + cb * kBCols + c0 + cec * 8) = pack8(xv);
    }
    if (proj) {
      uint4 fr[kLoadU4];
#pragma unroll
      for (int i = 0; i < kLoadU4; ++i) fr[i] = sm.parts[st][pj][i * 32 + lane];
      const uint32_t* fw = reinterpret_cast<const uint32_t*>(fr);
      float part[kMT][3][4] = {};
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
          uint32_t af[4];
          pa::ldsm_x4(af, sm.ytile + ((lane & 15) + 16 * mt) * kSYStride + (pj * kSHalf + u * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int p = NP - 1; p >= 0; --p)
              pa::mma_bf16(part[mt][nt], af, fw[((p * 2 + u) * 3 + nt) * 2], fw[((p * 2 + u) * 3 + nt) * 2 + 1]);
        }
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < 3; ++nt)
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], part[mt][nt][i]);
    }
  }
  pa::cp_wait_all();
  if (chain && cr < nr) {
    float* p = scr + (size_t)(r0 + cr) * kSScr;
    const int ec = 4 * ph + cec;
    p[192 + ec] = ssy;
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int e = 0; e < 8; ++e) p[200 + ec * 32 + h * 8 + e] = sx[h][e];
  }
  if (proj) {
    const int w = 2 * pj + ph;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 3; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rr = 16 * mt + g + 8 * (i >> 1), o = 8 * nt + 2 * t + (i & 1);
          if (rr < nr) scr[(size_t)(r0 + rr) * kSScr + w * 24 + o] = acc[mt][nt][i];
        }
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) sm.last = atomicAdd(cnt + blockIdx.x, 1) == 1;
  __syncthreads();
  if (!sm.last) return;
  __threadfence();
  if (tid == 0) cnt[blockIdx.x] = 0;
  if (proj)
    for (int i = tid; i < nr * 25; i += kSThreads) {  // warps 0..7 in order; y^2's butterfly (lanes xor 4, 2, 1)
      const int rr = i / 25, o = i % 25;
      const float* p = scr + (size_t)(r0 + rr) * kSScr;
      float s;
      if (o < 24) {
        s = __ldcg(p + o);
#pragma unroll
        for (int w = 1; w < 8; ++w) s = __fadd_rn(s, __ldcg(p + w * 24 + o));
      } else {
        float q[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = __ldcg(p + 192 + k);
        s = __fadd_rn(__fadd_rn(__fadd_rn(q[0], q[4]), __fadd_rn(q[2], q[6])), __fadd_rn(__fadd_rn(q[1], q[5]), __fadd_rn(q[3], q[7])));
      }
      sm.raw[rr][o] = s;
    }
  if (a.norm_w)
    for (int rr = tid; rr < nr; rr += kSThreads) {  // x^2: lanes xor 2, 1; within e; the 8 warps in order
      const float* p = scr + (size_t)(r0 + rr) * kSScr + 200;
      float r[8];
#pragma unroll
      for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int e0 = 4 * q;
          float v[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float s0 = __ldcg(p + (e0 + 0) * 32 + h * 8 + e), s1 = __ldcg(p + (e0 + 1) * 32 + h * 8 + e);
            const float s2 = __ldcg(p + (e0 + 2) * 32 + h * 8 + e), s3 = __ldcg(p + (e0 + 3) * 32 + h * 8 + e);
            v[e] = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
          }
#pragma unroll
          for (int o = 4; o > 0; o >>= 1)
#pragma unroll
            for (int e = 0; e < o; ++e) v[e] = __fadd_rn(v[e], v[e + o]);
          r[2 * h + q] = v[0];
        }
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, r[w]);
      sm.rsx[rr] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / kDim), attn::kNormEps));
    }
  __syncthreads();
  if (proj && tid < (R < 8 ? 32 : 4 * R)) {  // attn::hc_finish, as the default kernel
    const int rr = tid >> 2, j = tid & 3, r = r0 + rr;
    const bool valid = rr < nr;
    const float* p = sm.raw[rr < nr ? rr : nr - 1];
    if (valid && a.proj_out && j == 0)
      for (int i = 0; i < 25; ++i) a.proj_out[(size_t)r * 25 + i] = p[i];
    const float rs = rsqrtf(__fadd_rn(__fmul_rn(p[24], 1.0f / kHcDim), attn::kNormEps));
    const float s0 = a.scale[0], s1 = a.scale[1], s2 = a.scale[2];
    const float pre = __fadd_rn(sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[j], rs), s0), a.base[j])), attn::kHcEps);
    const float post = __fmul_rn(2.0f, sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[4 + j], rs), s1), a.base[4 + j])));
    if (valid) a.pre_out[r * 4 + j] = pre, a.post_out[r * 4 + j] = post;
    float c[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fmul_rn(__fmul_rn(p[8 + 4 * j + k], rs), s2), a.base[8 + 4 * j + k]);
    {
      const float mx = fmaxf(fmaxf(c[0], c[1]), fmaxf(c[2], c[3]));
      float e[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) e[k] = expf(__fsub_rn(c[k], mx));
      const float sum = sum4_last(e[0], e[1], e[2], e[3]);
#pragma unroll
      for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fdiv_rn(e[k], sum), attn::kHcEps);
    }
    const int qb = lane & ~3;
    auto colnorm = [&]() {
      float col[4][4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) col[i][k] = __shfl_sync(0xffffffffu, c[k], qb + i);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float d = __fadd_rn(sum4_seq(col[0][k], col[1][k], col[2][k], col[3][k]), attn::kHcEps);
        c[k] = __fdiv_rn(c[k], d);
      }
    };
    colnorm();
#pragma unroll 1
    for (int it = 1; it < 20; ++it) {
      const float d = __fadd_rn(sum4_last(c[0], c[1], c[2], c[3]), attn::kHcEps);
#pragma unroll
      for (int k = 0; k < 4; ++k) c[k] = __fdiv_rn(c[k], d);
      colnorm();
    }
    if (valid)
#pragma unroll
      for (int k = 0; k < 4; ++k) a.comb_out[r * 16 + 4 * j + k] = c[k];
  }
  if (a.norm_w) {  // RMSNorm of x and act_quant; split columns across warps when R < 4 so all 4 warps work
    const uint4* nw = reinterpret_cast<const uint4*>(a.norm_w);
    const bool wx = !(a.skip_x_out && (a.xq || a.xq4));
    constexpr int kWPerRow = (R == 2) ? 2 : 1;
    constexpr int kColsPerW = (kDim / 256) / kWPerRow;
    const int rr0 = warp / kWPerRow, wsub = warp % kWPerRow;
#pragma unroll 1
    for (int rr = rr0; rr < nr; rr += (kSThreads / 32) / kWPerRow) {
      const float rs = sm.rsx[rr];
      const size_t ro = (size_t)(r0 + rr) * kDim;
      uint4* xr = reinterpret_cast<uint4*>(a.x_out + ro);
      uint4 xv[kColsPerW];
#pragma unroll
      for (int ii = 0; ii < kColsPerW; ++ii) xv[ii] = __ldcg(xr + lane + 32 * (wsub * kColsPerW + ii));
#pragma unroll
      for (int ii = 0; ii < kColsPerW; ++ii) {
        const int c = lane + 32 * (wsub * kColsPerW + ii);
        float v[8], w[8], o[8];
        unpack8(xv[ii], v);
        unpack8(__ldg(nw + c), w);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = attn::bf2f(attn::f2bf(__fmul_rn(w[e], __fmul_rn(v[e], rs))));
        if (wx) xr[c] = pack8(o);
        if (a.xq || a.xq4) {
          float mx = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(o[e]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          if (a.xq) {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint2 qv = make_uint2(e4m3x4_hw(o[0], o[1], o[2], o[3], inv), e4m3x4_hw(o[4], o[5], o[6], o[7], inv));
            *reinterpret_cast<uint2*>(a.xq + ro + 8 * c) = qv;
            if ((lane & 3) == 0) a.xs[(size_t)(r0 + rr) * (kDim / 32) + c / 4] = (uint8_t)sb;
          }
          if (a.xq4) {
            const uint32_t sb4 = act_scale_byte_fp4(mx);
            const float inv4 = __uint_as_float((254u - sb4) << 23);
            const uint32_t q4 = e2m1x2_pack(o[0] * inv4, o[1] * inv4)
                              | (e2m1x2_pack(o[2] * inv4, o[3] * inv4) << 8)
                              | (e2m1x2_pack(o[4] * inv4, o[5] * inv4) << 16)
                              | (e2m1x2_pack(o[6] * inv4, o[7] * inv4) << 24);
            *reinterpret_cast<uint32_t*>(a.xq4 + (size_t)(r0 + rr) * (kDim / 2) + 4 * c) = q4;
            if ((lane & 3) == 0) a.xs4[(size_t)(r0 + rr) * (kDim / 32) + c / 4] = (uint8_t)sb4;
          }
        }
      }
    }
  }
}

}  // namespace

size_t hc_fn_parts_bytes() { return (size_t)kFnPairs * 32 * kFnU32 * 4; }

void hc_fn_parts(const float* fn, uint32_t* parts, cudaStream_t s) {
  hc_fn_parts_kernel<<<240, 256, 0, s>>>(fn, parts);
  CUDA_CHECK(cudaGetLastError());
}

namespace {
// Rows per CTA by the chunk's rows (<= 128: 4, <= 768: 16, else 32) and the L2 prefetch distance in blocks:
// off (32 rows, no prefetch): with the MoE picks, the turns gained too little for a default (docs/engine.md);
// hc_boundary_tuning overrides both.
constexpr bool kHcRowsByChunk = false;
constexpr int kHcPrefetch = 0;
int g_hc_rows = 0, g_hc_pf = -1;  // hc_boundary_tuning: 0 / -1 the defaults

template <int R, int NP, int S_OVR = 0>
void launch_boundary_np(const HcBoundary& a, int rows, int pfd, cudaStream_t s) {
  const size_t smem = sizeof(BSmem<R, S_OVR>);
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(hc_boundary_kernel<R, true, NP, S_OVR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    CUDA_CHECK(cudaFuncSetAttribute(hc_boundary_kernel<R, false, NP, S_OVR>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  const dim3 grid((rows + R - 1) / R);
  if (a.sub)
    hc_boundary_kernel<R, true, NP, S_OVR><<<grid, kBThreads, smem, s>>>(a, rows, pfd);
  else
    hc_boundary_kernel<R, false, NP, S_OVR><<<grid, kBThreads, smem, s>>>(a, rows, pfd);
  CUDA_CHECK(cudaGetLastError());
}
template <int R, int S_OVR = 0>
void launch_boundary(const HcBoundary& a, int rows, int pfd, cudaStream_t s) {
  static const int np = [] {
    const char* e = std::getenv("DSGB10_PF_MHC_PARTS");
    int v = e ? std::atoi(e) : 3;
    if (v < 1 || v > 3) v = 3;
    return v;
  }();
  if (np == 1) launch_boundary_np<R, 1, S_OVR>(a, rows, pfd, s);
  else if (np == 2) launch_boundary_np<R, 2, S_OVR>(a, rows, pfd, s);
  else launch_boundary_np<R, 3, S_OVR>(a, rows, pfd, s);
}

// ======================================================================================================
// Wave 13: R=4, 2 CTAs/SM, x_raw 100% inside 40 KB shared memory (ZERO global write/read for x_raw!),
// all 8 warps active in RMSNorm + act_quant, optional skip_x_out when caller does not read p.y.
// Bit-for-bit identical to hc_boundary_kernel on y, x_out, xq/xs, xq4/xs4, pre_out, post_out, comb_out.
// ======================================================================================================
struct SmemR4 {
  uint4 x_raw[4][kDim / 8];              // 40,960 B (eliminates 42 MB DRAM round-trip per boundary!)
  uint8_t stage[2][5 * 4 * kBCols * 2];  // 5,120 B (2-stage cp.async; aliases red[8][4][24] = 3,072 B)
  uint8_t ytile[4 * kYStride];           // 2,112 B
  float mix[4][24];                      // 384 B
  float raw[4][25];                      // 400 B
  float rsx[4];                          // 16 B
  float sx_red[4][2][4];                 // 128 B
  float ssy_red[4][2];                   // 32 B
  uint8_t stage_sp[2][4 * kBCols * 2];   // 1,024 B: adjacent sublayer output for skip_h4b
  float mix_prev[4][20];                 // 320 B: previous post (4) + comb (16) for skip_h4b
};
static_assert(sizeof(SmemR4) <= 50688, "SmemR4 fits 2 CTAs/SM on SM121");
static_assert(sizeof(float) * 8 * 4 * 24 <= sizeof(SmemR4::stage), "red aliases stage");

__device__ __forceinline__ void unpack4(const uint2& u, float (&v)[4]) {
  v[0] = __uint_as_float(u.x << 16);
  v[1] = __uint_as_float(u.x & 0xffff0000u);
  v[2] = __uint_as_float(u.y << 16);
  v[3] = __uint_as_float(u.y & 0xffff0000u);
}
__device__ __forceinline__ uint2 pack4(const float (&v)[4]) {
  return make_uint2((__float_as_uint(v[0]) >> 16) | (__float_as_uint(v[1]) & 0xffff0000u),
                    (__float_as_uint(v[2]) >> 16) | (__float_as_uint(v[3]) & 0xffff0000u));
}

template <bool POST, int NP, bool WRITE_X, bool SKIP_H4B = false>
__global__ void __launch_bounds__(kBThreads, 2) hc_boundary_r4_smem(HcBoundary a, int rows) {
  constexpr int kBRows = 4, kSubB = kBRows * kBCols * 2;
  extern __shared__ __align__(16) uint8_t smem_raw[];
  SmemR4& sm = *reinterpret_cast<SmemR4*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int r0 = blockIdx.x * kBRows, nr = min(kBRows, rows - r0);
  const bool proj = a.fn_parts != nullptr;

  if (tid < kBRows * 24) {
    const int rr = tid / 24, k = tid % 24, r = r0 + rr;
    float v = 0.f;
    if (rr < nr) v = k < 4 ? a.pre[r * 4 + k] : !POST ? 0.f : k < 8 ? a.post[r * 4 + k - 4] : a.comb[r * 16 + k - 8];
    sm.mix[rr][k] = v;
  }
  if constexpr (SKIP_H4B) {
    if (tid < kBRows * 20) {
      const int rr = tid / 20, k = tid % 20, r = r0 + rr;
      float v = 0.f;
      if (rr < nr) v = k < 4 ? a.post_prev[r * 4 + k] : a.comb_prev[r * 16 + (k - 4)];
      sm.mix_prev[rr][k] = v;
    }
  }
  const uint64_t pol_stream = policy_evict_first();
  auto load = [&](int cb, int st) {
    uint8_t* s0 = sm.stage[st];
    constexpr int kSubC = kBRows * kEPerRow;
    const int i = POST ? tid : tid + kSubC;
    if (i < 5 * kSubC) {
      if (i < kSubC) {
        const int rr = i >> 3, c = i & 7;
        const bool ok = rr < nr;
        pa::cp16(s0 + rr * 128 + c * 16, a.sub + (size_t)(ok ? r0 + rr : 0) * kDim + cb * kBCols + c * 8, ok);
        if constexpr (POST && SKIP_H4B) {
          pa::cp16(sm.stage_sp[st] + rr * 128 + c * 16,
                   a.sub_prev + (size_t)(ok ? r0 + rr : 0) * kDim + cb * kBCols + c * 8, ok);
        }
      } else {
        const int i2 = i - kSubC, rr = i2 >> 5, j = (i2 >> 3) & 3, c = i2 & 7;
        const bool ok = rr < nr;
        pa::cp16(s0 + kSubB + (rr * 4 + j) * 128 + c * 16,
                 a.res + (size_t)(ok ? r0 + rr : 0) * kHcDim + j * kDim + cb * kBCols + c * 8, ok);
      }
    }
  };

  // Wave 1F: 64-thread (2 warps) 64-bit vectorized elementwise (er = 0..3, col16 = 0..15, 4 BF16s/thread)!
  // Halves register pressure vs 32-thread uint4 (STACK:0!) while cutting SMEM MIO ops 4x vs 256-thread u16,
  // AND issues coalesced st16_pol(a.y) BEFORE __syncthreads() via 1-cycle warp shuffle!
  const int er = tid >> 4, col16 = tid & 15;
  const bool erow = er < nr;
  const int pj = warp >> 1, ph = warp & 1;

  constexpr int kLoadU4 = NP * 3;
  uint4 fr[kLoadU4];
  auto fn_load = [&](int cb) {
    const uint4* fp = reinterpret_cast<const uint4*>(a.fn_parts) +
                      (size_t)((pj * kDim + cb * kBCols + ph * 32) >> 5) * kFnU4 * 32 + lane;
#pragma unroll
    for (int i = 0; i < kLoadU4; ++i) fr[i] = __ldg(fp + i * 32);
  };
  if (proj) fn_load(0);
  load(0, 0);
  pa::cp_commit();

  float acc[3][4] = {};
  float ssy = 0.f, sx[4][4] = {};

#pragma unroll 1
  for (int cb = 0; cb < kNBlk; ++cb) {
    pa::cp_wait<0>();
    __syncthreads();
    if (cb + 1 < kNBlk) load(cb + 1, (cb + 1) & 1);
    pa::cp_commit();

    if (er < kBRows) {
      const uint8_t* s0 = sm.stage[cb & 1];
      const float* m = sm.mix[er];
      float y[4][4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        unpack4(*reinterpret_cast<const uint2*>(s0 + kSubB + (er * 4 + j) * 128 + col16 * 8), y[j]);
      if constexpr (POST && SKIP_H4B) {
        const float* mp = sm.mix_prev[er];
        float spf[4];
        unpack4(*reinterpret_cast<const uint2*>(sm.stage_sp[cb & 1] + er * 128 + col16 * 8), spf);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x0 = y[0][e], x1 = y[1][e], x2 = y[2][e], x3 = y[3][e];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v = __fadd_rn(__fmul_rn(mp[4 + j], x0), __fmul_rn(mp[8 + j], x1));
            v = __fadd_rn(v, __fmul_rn(mp[12 + j], x2));
            v = __fadd_rn(v, __fmul_rn(mp[16 + j], x3));
            y[j][e] = attn::bfround(__fadd_rn(__fmul_rn(mp[j], spf[e]), v));
          }
        }
      }
      if constexpr (POST) {
        float sf[4];
        unpack4(*reinterpret_cast<const uint2*>(s0 + er * 128 + col16 * 8), sf);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float x0 = y[0][e], x1 = y[1][e], x2 = y[2][e], x3 = y[3][e];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float v = __fadd_rn(__fmul_rn(m[8 + j], x0), __fmul_rn(m[12 + j], x1));
            v = __fadd_rn(v, __fmul_rn(m[16 + j], x2));
            v = __fadd_rn(v, __fmul_rn(m[20 + j], x3));
            y[j][e] = attn::bfround(__fadd_rn(__fmul_rn(m[4 + j], sf[e]), v));
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint2 p4 = pack4(y[j]);
        *reinterpret_cast<uint2*>(sm.ytile + er * kYStride + (j * kBCols + col16 * 4) * 2) = p4;
        if constexpr (POST) {
          if (a.y) {
            const uint32_t hi_x = __shfl_xor_sync(0xffffffffu, p4.x, 1);
            const uint32_t hi_y = __shfl_xor_sync(0xffffffffu, p4.y, 1);
            if (erow && (col16 & 1) == 0) {
              const uint4 pk = make_uint4(p4.x, p4.y, hi_x, hi_y);
              st16_pol(a.y + (size_t)(r0 + er) * kHcDim + j * kDim + cb * kBCols + col16 * 4, pk, pol_stream);
            }
          }
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) ssy = __fmaf_rn(y[j][e], y[j][e], ssy);
      }
      float xv[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float v = __fadd_rn(__fmul_rn(m[0], y[0][e]), __fmul_rn(m[1], y[1][e]));
        v = __fadd_rn(v, __fmul_rn(m[2], y[2][e]));
        v = __fadd_rn(v, __fmul_rn(m[3], y[3][e]));
        xv[e] = attn::bfround(v);
        sx[0][e] = __fadd_rn(sx[0][e], __fmul_rn(xv[e], xv[e]));
        const float s3 = sx[0][e];
        sx[0][e] = sx[1][e], sx[1][e] = sx[2][e], sx[2][e] = sx[3][e], sx[3][e] = s3;
      }
      reinterpret_cast<uint2*>(&sm.x_raw[er][cb * 8])[col16] = pack4(xv);
    } else if (tid >= 64) {
      // Idle warps 2..7 issue L2 discards in parallel with warps 0..1 elementwise (zero contention!)
      const int d_id = tid - 64;
      if constexpr (POST) {
        if (a.discard_sub && d_id < nr) discard_l2_128(a.sub + (size_t)(r0 + d_id) * kDim + cb * kBCols);
      }
      if constexpr (POST && SKIP_H4B) {
        if (a.discard_sub_prev && d_id < nr)
          discard_l2_128(a.sub_prev + (size_t)(r0 + d_id) * kDim + cb * kBCols);
      }
      if (a.discard_res && d_id < nr * 4) {
        const int rr = d_id >> 2, j = d_id & 3;
        discard_l2_128(a.res + (size_t)(r0 + rr) * kHcDim + j * kDim + cb * kBCols);
      }
    }
    if (!proj) continue;
    __syncthreads();
    {
      float part[3][4] = {};
      const uint32_t* fw = reinterpret_cast<const uint32_t*>(fr);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t af[4];
        pa::ldsm_x4(af, sm.ytile + (lane & 3) * kYStride +
                            (pj * kBCols + ph * 32 + u * 16 + (lane >> 4) * 8) * 2);
#pragma unroll
        for (int nt = 0; nt < 3; ++nt)
#pragma unroll
          for (int p = NP - 1; p >= 0; --p)
            pa::mma_bf16(part[nt], af, fw[((p * 2 + u) * 3 + nt) * 2], fw[((p * 2 + u) * 3 + nt) * 2 + 1]);
      }
#pragma unroll
      for (int nt = 0; nt < 3; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = __fadd_rn(acc[nt][i], part[nt][i]);
    }
    if (cb + 1 < kNBlk) fn_load(cb + 1);
  }
  pa::cp_wait_all();
  __syncthreads();

  // Exact bit-identical sx reduction across 64 threads (er = 0..3, col16 = 2*ec + e_hi):
  // ec = col16 >> 1 (0..7), e_hi = col16 & 1 (0..1), e_lo = 0..3
  // Order: ec^2 (col16^4), ec^1 (col16^2), then e: (e0+e4)=col16^1, (e0+e2), (e0+e1)!
  if (a.norm_w && er < kBRows) {
    float r[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float sv[4] = {sx[h][0], sx[h][1], sx[h][2], sx[h][3]};
#pragma unroll
      for (int o = 4; o >= 2; o >>= 1)
#pragma unroll
        for (int e = 0; e < 4; ++e) sv[e] = __fadd_rn(sv[e], __shfl_xor_sync(0xffffffffu, sv[e], o));
#pragma unroll
      for (int e = 0; e < 4; ++e) sv[e] = __fadd_rn(sv[e], __shfl_xor_sync(0xffffffffu, sv[e], 1));
      sv[0] = __fadd_rn(sv[0], sv[2]);
      sv[1] = __fadd_rn(sv[1], sv[3]);
      r[h] = __fadd_rn(sv[0], sv[1]);
    }
    float tot = 0.f;
    // ec_hi=0 is col16=0 (lane&16), ec_hi=1 is col16=8 ((lane&16)+8)
#pragma unroll
    for (int w = 0; w < 8; ++w) tot = __fadd_rn(tot, __shfl_sync(0xffffffffu, r[w >> 1], (lane & 16) + 8 * (w & 1)));
    if (col16 == 0) sm.rsx[er] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / kDim), attn::kNormEps));
  }

  if (proj) {
    if (er < kBRows) {
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) ssy += __shfl_xor_sync(0xffffffffu, ssy, o);
      if (col16 == 0) sm.raw[er][24] = ssy;
    }
    float(*red)[4][24] = reinterpret_cast<float(*)[4][24]>(&sm.stage[0][0]);
    if (g < 4) {
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        red[warp][g][8 * nt + 2 * t] = acc[nt][0];
        red[warp][g][8 * nt + 2 * t + 1] = acc[nt][1];
      }
    }
    __syncthreads();
    if (tid < 4 * 24) {
      const int rr = tid / 24, o = tid % 24;
      float s = red[0][rr][o];
#pragma unroll
      for (int w = 1; w < 8; ++w) s = __fadd_rn(s, red[w][rr][o]);
      sm.raw[rr][o] = s;
    }
    __syncthreads();
    if (tid < 32) {
      const int rr = tid >> 2, j = tid & 3, r = r0 + rr;
      const bool valid = rr < nr;
      const float* p = sm.raw[rr < 4 ? rr : 3];
      if (valid && a.proj_out && j == 0)
        for (int i = 0; i < 25; ++i) a.proj_out[(size_t)r * 25 + i] = p[i];
      const float rs = rsqrtf(__fadd_rn(__fmul_rn(p[24], 1.0f / kHcDim), attn::kNormEps));
      const float s0 = a.scale[0], s1 = a.scale[1], s2 = a.scale[2];
      const float pre = __fadd_rn(sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[j], rs), s0), a.base[j])), attn::kHcEps);
      const float post = __fmul_rn(2.0f, sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[4 + j], rs), s1), a.base[4 + j])));
      if (valid) a.pre_out[r * 4 + j] = pre, a.post_out[r * 4 + j] = post;
      float c[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fmul_rn(__fmul_rn(p[8 + 4 * j + k], rs), s2), a.base[8 + 4 * j + k]);
      {
        const float mx = fmaxf(fmaxf(c[0], c[1]), fmaxf(c[2], c[3]));
        float e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) e[k] = expf(__fsub_rn(c[k], mx));
        const float sum = sum4_last(e[0], e[1], e[2], e[3]);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fdiv_rn(e[k], sum), attn::kHcEps);
      }
      const int qb = lane & ~3;
      auto colnorm = [&]() {
        float col[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
          for (int k = 0; k < 4; ++k) col[i][k] = __shfl_sync(0xffffffffu, c[k], qb + i);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float d = __fadd_rn(sum4_seq(col[0][k], col[1][k], col[2][k], col[3][k]), attn::kHcEps);
          c[k] = __fdiv_rn(c[k], d);
        }
      };
      colnorm();
#pragma unroll 1
      for (int it = 1; it < 20; ++it) {
        const float d = __fadd_rn(sum4_last(c[0], c[1], c[2], c[3]), attn::kHcEps);
#pragma unroll
        for (int k = 0; k < 4; ++k) c[k] = __fdiv_rn(c[k], d);
        colnorm();
      }
      if (valid)
#pragma unroll
        for (int k = 0; k < 4; ++k) a.comb_out[r * 16 + 4 * j + k] = c[k];
    }
  } else {
    __syncthreads();
  }

  if (a.norm_w) {
    const int rr = warp >> 1, half = warp & 1;
    if (rr < nr) {
      const float rs = sm.rsx[rr];
      const uint4* nw = reinterpret_cast<const uint4*>(a.norm_w);
      const size_t ro = (size_t)(r0 + rr) * kDim;
      uint4* xr = WRITE_X ? reinterpret_cast<uint4*>(a.x_out + ro) : nullptr;
#pragma unroll
      for (int ii = 0; ii < (kDim / 256) / 2; ++ii) {
        const int i = half * ((kDim / 256) / 2) + ii;
        const int c = lane + 32 * i;
        float v[8], w[8], o[8];
        unpack8(sm.x_raw[rr][c], v);
        unpack8(__ldg(nw + c), w);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[e] = attn::bf2f(attn::f2bf(__fmul_rn(w[e], __fmul_rn(v[e], rs))));
        if constexpr (WRITE_X) xr[c] = pack8(o);
        if (a.xq || a.xq4) {
          float mx = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(o[e]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          if (a.xq) {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint2 qv = make_uint2(e4m3x4_hw(o[0], o[1], o[2], o[3], inv), e4m3x4_hw(o[4], o[5], o[6], o[7], inv));
            *reinterpret_cast<uint2*>(a.xq + ro + 8 * c) = qv;
            if ((lane & 3) == 0) a.xs[(size_t)(r0 + rr) * (kDim / 32) + c / 4] = (uint8_t)sb;
          }
          if (a.xq4) {
            const uint32_t sb4 = act_scale_byte_fp4(mx);
            const float inv4 = __uint_as_float((254u - sb4) << 23);
            const uint32_t q4 = e2m1x2_pack(o[0] * inv4, o[1] * inv4)
                              | (e2m1x2_pack(o[2] * inv4, o[3] * inv4) << 8)
                              | (e2m1x2_pack(o[4] * inv4, o[5] * inv4) << 16)
                              | (e2m1x2_pack(o[6] * inv4, o[7] * inv4) << 24);
            *reinterpret_cast<uint32_t*>(a.xq4 + (size_t)(r0 + rr) * (kDim / 2) + 4 * c) = q4;
            if ((lane & 3) == 0) a.xs4[(size_t)(r0 + rr) * (kDim / 32) + c / 4] = (uint8_t)sb4;
          }
        }
      }
    }
  }
}

template <int NP, bool WRITE_X>
void launch_r4_smem_np(const HcBoundary& a, int rows, cudaStream_t s) {
  const size_t smem = sizeof(SmemR4);
  const dim3 grid((rows + 3) / 4);
  if (a.sub && a.sub_prev) {
    static bool attr_skip = false;
    if (!attr_skip) {
      CUDA_CHECK(cudaFuncSetAttribute(hc_boundary_r4_smem<true, NP, WRITE_X, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
      attr_skip = true;
    }
    hc_boundary_r4_smem<true, NP, WRITE_X, true><<<grid, kBThreads, smem, s>>>(a, rows);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(hc_boundary_r4_smem<true, NP, WRITE_X>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    CUDA_CHECK(cudaFuncSetAttribute(hc_boundary_r4_smem<false, NP, WRITE_X>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  if (a.sub) hc_boundary_r4_smem<true, NP, WRITE_X><<<grid, kBThreads, smem, s>>>(a, rows);
  else hc_boundary_r4_smem<false, NP, WRITE_X><<<grid, kBThreads, smem, s>>>(a, rows);
  CUDA_CHECK(cudaGetLastError());
}

void launch_r4_smem(const HcBoundary& a, int rows, cudaStream_t s) {
  static const int np = [] {
    const char* e = std::getenv("DSGB10_PF_MHC_PARTS");
    int v = e ? std::atoi(e) : 3;
    if (v < 1 || v > 3) v = 3;
    return v;
  }();
  const bool wx = !(a.skip_x_out && (a.xq || a.xq4));
  if (np == 1) { if (wx) launch_r4_smem_np<1, true>(a, rows, s); else launch_r4_smem_np<1, false>(a, rows, s); }
  else if (np == 2) { if (wx) launch_r4_smem_np<2, true>(a, rows, s); else launch_r4_smem_np<2, false>(a, rows, s); }
  else { if (wx) launch_r4_smem_np<3, true>(a, rows, s); else launch_r4_smem_np<3, false>(a, rows, s); }
}

// Runtime test override hook (prefill_mhc_override); -1: read DSGB10_PF_HC_V2 once.
int g_test_hc_v2 = -1;
constexpr int kV2SMs = 48;
constexpr size_t kV2ScratchElems = (size_t)kV2SMs * 32 * kDim;
struct HcV2State {
  uint16_t* x_tmp = nullptr;
  int* ctr = nullptr;
};
HcV2State& hc_v2_state(cudaStream_t s) {
  static HcV2State st;
  if (!st.x_tmp) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaError_t ce = cudaStreamIsCapturing(s, &cap);
    if (ce != cudaSuccess) {
      cudaGetLastError();
      cap = cudaStreamCaptureStatusNone;
    }
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cap == cudaStreamCaptureStatusActive) CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    CUDA_CHECK(cudaMalloc(&st.x_tmp, kV2ScratchElems * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&st.ctr, 2 * sizeof(int)));
    CUDA_CHECK(cudaMemset(st.ctr, 0, 2 * sizeof(int)));
    CUDA_CHECK(cudaStreamSynchronize(0));
    if (cap == cudaStreamCaptureStatusActive) CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
  }
  return st;
}
int hc_v2_mode() {
  if (g_test_hc_v2 >= 0) return g_test_hc_v2;
  static const int m = [] {
    const char* e = std::getenv("DSGB10_PF_HC_V2");
    int v = (e && *e) ? std::atoi(e) : 0;
    return (v >= 1 && v <= 6) ? v : 0;
  }();
  return m;
}
template <int NP>
void launch_boundary_v5_np(const HcBoundary& a, int rows, cudaStream_t s);
void launch_boundary_v5(const HcBoundary& a, int rows, int np, cudaStream_t s);

struct BSmemV5 {
  static constexpr int R = 8;
  static constexpr int kYRows = 9;
  uint8_t ytile[2][kYRows * kYStride];  // 9,504 B (double-buffered; row 8 zeroed once at kernel entry)
  float sx[R][4][kEPerRow][8];          // 8,192 B (frees 32 regs/thread -> enables 2 CTAs/SM!)
  float red[8][16][24];                 // 12,288 B
  float mix[R][24];                     // 768 B
  float mix_prev[R][20];                // 640 B (skip_h4b: previous post + comb)
  float raw[R][25];                     // 800 B
  float rsx[R];                         // 32 B
  int tile_idx;
};
static_assert(sizeof(BSmemV5) <= 49152, "BSmemV5 must fit 2 CTAs/SM on GB10");

template <bool POST, int NP = 3, bool SKIP_H4B = false>
__global__ void __launch_bounds__(kBThreads, 2)
hc_boundary_v5_kernel(HcBoundary a, int rows, int total_tiles, uint16_t* __restrict__ x_tmp, int* __restrict__ ctr) {
  constexpr int R = BSmemV5::R;
  constexpr int kS = 2;
  static_assert(kNBlk % kS == 0, "kNBlk divisible by kS");
  extern __shared__ __align__(16) uint8_t smem_raw[];
  BSmemV5& sm = *reinterpret_cast<BSmemV5*>(smem_raw);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int cj = lane >> 3, ec = lane & 7;
  const int pj = warp >> 1, ph = warp & 1;
  const bool proj = a.fn_parts != nullptr;
  const bool write_x_out = !(a.skip_x_out && (a.xq || a.xq4));
  const uint64_t pol_stream = policy_evict_first();
  const uint64_t pol_persist = policy_evict_last();
  uint16_t* const x_tmp_cta = x_tmp + (size_t)blockIdx.x * R * kDim;
  const uint4* const fn_base =
      proj ? reinterpret_cast<const uint4*>(a.fn_parts) + (size_t)((pj * kDim + ph * 32) >> 5) * kFnU4 * 32 + lane
           : nullptr;
  const int base_rows = rows / total_tiles;
  const int rem_rows = rows % total_tiles;

  // Zero permanent zero row 8 of both ytile buffers once at kernel entry (never overwritten)
  for (int i = tid; i < kYStride / 16; i += kBThreads) {
    reinterpret_cast<uint4*>(sm.ytile[0] + 8 * kYStride)[i] = make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4*>(sm.ytile[1] + 8 * kYStride)[i] = make_uint4(0, 0, 0, 0);
  }

  while (true) {
    if (tid == 0) sm.tile_idx = atomicAdd(&ctr[0], 1);
    __syncthreads();
    const int ti = sm.tile_idx;
    if (ti >= total_tiles) break;

    const int r0 = ti * base_rows + min(ti, rem_rows);
    const int nr = base_rows + (ti < rem_rows ? 1 : 0);
    const bool wrow = warp < nr;

    for (int i = tid; i < R * 24; i += kBThreads) {
      const int rr = i / 24, k = i % 24, r = r0 + rr;
      float v = 0.f;
      if (rr < nr) v = k < 4 ? a.pre[r * 4 + k] : !POST ? 0.f : k < 8 ? a.post[r * 4 + k - 4] : a.comb[r * 16 + k - 8];
      sm.mix[rr][k] = v;
    }
    if constexpr (SKIP_H4B) {
      for (int i = tid; i < R * 20; i += kBThreads) {
        const int rr = i / 20, k = i % 20, r = r0 + rr;
        float v = 0.f;
        if (rr < nr) v = k < 4 ? a.post_prev[r * 4 + k] : a.comb_prev[r * 16 + (k - 4)];
        sm.mix_prev[rr][k] = v;
      }
    }
    if (a.norm_w) {
      uint4* sx4 = reinterpret_cast<uint4*>(sm.sx);
#pragma unroll
      for (int i = 0; i < (int)(sizeof(sm.sx) / 16); i += kBThreads) sx4[i + tid] = make_uint4(0, 0, 0, 0);
    }

    const size_t gr = (size_t)(wrow ? r0 + warp : 0);
    const uint16_t* const res_p = a.res + gr * kHcDim + cj * kDim + ec * 8;
    const uint16_t* const sub_p = POST ? (a.sub + gr * kDim + ec * 8) : nullptr;
    const uint16_t* sp_p = nullptr;
    if constexpr (SKIP_H4B) sp_p = a.sub_prev + gr * kDim + ec * 8;

    uint4 r_st[kS];
    uint4 s_st[kS];
    uint4 sp_st[kS] = {};
    auto load_slot = [&](int cb, uint4& rd, uint4& sd, uint4& spd) {
      if (wrow) {
        rd = ld16_ef(res_p + cb * kBCols);
        if constexpr (POST) {
          if (cj == 0) sd = ld16_ef(sub_p + cb * kBCols);
        }
        if constexpr (SKIP_H4B) {
          if (cj == 0) spd = ld16_ef(sp_p + cb * kBCols);
          else spd = make_uint4(0, 0, 0, 0);
        }
      } else {
        rd = make_uint4(0, 0, 0, 0);
        if constexpr (POST) sd = make_uint4(0, 0, 0, 0);
        if constexpr (SKIP_H4B) spd = make_uint4(0, 0, 0, 0);
      }
    };

    constexpr int kLoadU4 = NP * 3;
    uint4 fr[kLoadU4];
    auto fn_load_range = [&](int cb, int i0, int i1) {
      const uint4* fp = fn_base + (size_t)(cb * 2) * kFnU4 * 32;
#pragma unroll
      for (int i = i0; i < i1; ++i) fr[i] = ld16_nc_pol(fp + i * 32, pol_persist);
    };

#pragma unroll
    for (int s = 0; s < kS; ++s) load_slot(s, r_st[s], s_st[s], sp_st[s]);
    if (proj) fn_load_range(0, 0, kLoadU4);
    __syncthreads();

    float acc[3][4] = {};
    float ssy = 0.f;

#pragma unroll 1
    for (int cb_base = 0; cb_base < kNBlk; cb_base += kS) {
#pragma unroll
      for (int st = 0; st < kS; ++st) {
        const int cb = cb_base + st;
        constexpr int kPfLinesPerPair = NP * 12;
        if (proj && ti < 4 && cb + 4 < kNBlk && tid < 2 * kPfLinesPerPair) {
          const int pair_off = tid / kPfLinesPerPair;
          const int line_in_pair = tid % kPfLinesPerPair;
          const uint8_t* pf_p = reinterpret_cast<const uint8_t*>(a.fn_parts) +
                                (size_t)(ti * (kDim / 32) + 2 * (cb + 4) + pair_off) * (kFnU4 * 512) +
                                line_in_pair * 128;
          asm volatile("prefetch.global.L2 [%0];" ::"l"(pf_p));
        }

        if (wrow) {
          const float* m = sm.mix[warp];
          uint4 ypk;
          if constexpr (POST) {
            const float pj_m = m[4 + cj], c0 = m[8 + cj], c1 = m[12 + cj], c2 = m[16 + cj], c3 = m[20 + cj];
            float spj = 0.f, sc0 = 0.f, sc1 = 0.f, sc2 = 0.f, sc3 = 0.f;
            if constexpr (SKIP_H4B) {
              const float* mp = sm.mix_prev[warp];
              spj = mp[cj];
              sc0 = mp[4 + cj];
              sc1 = mp[8 + cj];
              sc2 = mp[12 + cj];
              sc3 = mp[16 + cj];
            }
            uint32_t yw[4];
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              uint32_t w0 = __shfl_sync(0xffffffffu, pa::word_of(r_st[st], w), ec);
              uint32_t w1 = __shfl_sync(0xffffffffu, pa::word_of(r_st[st], w), 8 + ec);
              uint32_t w2 = __shfl_sync(0xffffffffu, pa::word_of(r_st[st], w), 16 + ec);
              uint32_t w3 = __shfl_sync(0xffffffffu, pa::word_of(r_st[st], w), 24 + ec);
              const uint32_t sw = __shfl_sync(0xffffffffu, pa::word_of(s_st[st], w), ec);
              if constexpr (SKIP_H4B) {
                // Phase-1 skip_h4b: mid = bf16(post_prev * sub_prev + comb_prev . res), exact FP32 ops + bfround.
                const uint32_t spw = __shfl_sync(0xffffffffu, pa::word_of(sp_st[st], w), ec);
                float mv0 = __fadd_rn(__fmul_rn(sc0, __uint_as_float(w0 << 16)), __fmul_rn(sc1, __uint_as_float(w1 << 16)));
                mv0 = __fadd_rn(mv0, __fmul_rn(sc2, __uint_as_float(w2 << 16)));
                mv0 = __fadd_rn(mv0, __fmul_rn(sc3, __uint_as_float(w3 << 16)));
                const float mid0 = attn::bfround(__fadd_rn(__fmul_rn(spj, __uint_as_float(spw << 16)), mv0));
                float mv1 = __fadd_rn(__fmul_rn(sc0, __uint_as_float(w0 & 0xffff0000u)),
                                      __fmul_rn(sc1, __uint_as_float(w1 & 0xffff0000u)));
                mv1 = __fadd_rn(mv1, __fmul_rn(sc2, __uint_as_float(w2 & 0xffff0000u)));
                mv1 = __fadd_rn(mv1, __fmul_rn(sc3, __uint_as_float(w3 & 0xffff0000u)));
                const float mid1 = attn::bfround(__fadd_rn(__fmul_rn(spj, __uint_as_float(spw & 0xffff0000u)), mv1));
                const uint32_t mw = (__float_as_uint(mid0) >> 16) | (__float_as_uint(mid1) & 0xffff0000u);
                w0 = __shfl_sync(0xffffffffu, mw, ec);
                w1 = __shfl_sync(0xffffffffu, mw, 8 + ec);
                w2 = __shfl_sync(0xffffffffu, mw, 16 + ec);
                w3 = __shfl_sync(0xffffffffu, mw, 24 + ec);
              }
              float v0 = __fadd_rn(__fmul_rn(c0, __uint_as_float(w0 << 16)), __fmul_rn(c1, __uint_as_float(w1 << 16)));
              v0 = __fadd_rn(v0, __fmul_rn(c2, __uint_as_float(w2 << 16)));
              v0 = __fadd_rn(v0, __fmul_rn(c3, __uint_as_float(w3 << 16)));
              const float y0 = attn::bfround(__fadd_rn(__fmul_rn(pj_m, __uint_as_float(sw << 16)), v0));
              float v1 = __fadd_rn(__fmul_rn(c0, __uint_as_float(w0 & 0xffff0000u)),
                                   __fmul_rn(c1, __uint_as_float(w1 & 0xffff0000u)));
              v1 = __fadd_rn(v1, __fmul_rn(c2, __uint_as_float(w2 & 0xffff0000u)));
              v1 = __fadd_rn(v1, __fmul_rn(c3, __uint_as_float(w3 & 0xffff0000u)));
              const float y1 = attn::bfround(__fadd_rn(__fmul_rn(pj_m, __uint_as_float(sw & 0xffff0000u)), v1));
              yw[w] = (__float_as_uint(y0) >> 16) | (__float_as_uint(y1) & 0xffff0000u);
            }
            ypk = make_uint4(yw[0], yw[1], yw[2], yw[3]);
            if (a.y) st16_ef(a.y + (size_t)(r0 + warp) * kHcDim + cj * kDim + cb * kBCols + ec * 8, ypk);
          } else {
            ypk = r_st[st];
          }
          *reinterpret_cast<uint4*>(sm.ytile[st] + warp * kYStride + (cj * kBCols + ec * 8) * 2) = ypk;
          __syncwarp();
          if (cj == 0) {
            const uint8_t* yr = sm.ytile[st] + warp * kYStride + ec * 16;
            if (proj) {
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const uint4 yj = *reinterpret_cast<const uint4*>(yr + j * (kBCols * 2));
                const uint32_t uw[4] = {yj.x, yj.y, yj.z, yj.w};
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                  const float f0 = __uint_as_float(uw[w] << 16);
                  const float f1 = __uint_as_float(uw[w] & 0xffff0000u);
                  ssy = __fmaf_rn(f0, f0, ssy);
                  ssy = __fmaf_rn(f1, f1, ssy);
                }
              }
            }
            if (a.norm_w || write_x_out) {
              const float p0 = m[0], p1 = m[1], p2 = m[2], p3 = m[3];
              const int h = cb & 3;
              float* sxp = sm.sx[warp][h][ec];
              uint32_t xw[4];
#pragma unroll
              for (int w = 0; w < 4; ++w) {
                const uint32_t u0 = *reinterpret_cast<const uint32_t*>(yr + 0 * (kBCols * 2) + w * 4);
                const uint32_t u1 = *reinterpret_cast<const uint32_t*>(yr + 1 * (kBCols * 2) + w * 4);
                const uint32_t u2 = *reinterpret_cast<const uint32_t*>(yr + 2 * (kBCols * 2) + w * 4);
                const uint32_t u3 = *reinterpret_cast<const uint32_t*>(yr + 3 * (kBCols * 2) + w * 4);
                float v0 = __fadd_rn(__fmul_rn(p0, __uint_as_float(u0 << 16)), __fmul_rn(p1, __uint_as_float(u1 << 16)));
                v0 = __fadd_rn(v0, __fmul_rn(p2, __uint_as_float(u2 << 16)));
                v0 = __fadd_rn(v0, __fmul_rn(p3, __uint_as_float(u3 << 16)));
                const float x0 = attn::bfround(v0);
                float v1 = __fadd_rn(__fmul_rn(p0, __uint_as_float(u0 & 0xffff0000u)),
                                     __fmul_rn(p1, __uint_as_float(u1 & 0xffff0000u)));
                v1 = __fadd_rn(v1, __fmul_rn(p2, __uint_as_float(u2 & 0xffff0000u)));
                v1 = __fadd_rn(v1, __fmul_rn(p3, __uint_as_float(u3 & 0xffff0000u)));
                const float x1 = attn::bfround(v1);
                xw[w] = (__float_as_uint(x0) >> 16) | (__float_as_uint(x1) & 0xffff0000u);
                if (a.norm_w) {
                  sxp[2 * w] = __fadd_rn(sxp[2 * w], __fmul_rn(x0, x0));
                  sxp[2 * w + 1] = __fadd_rn(sxp[2 * w + 1], __fmul_rn(x1, x1));
                }
              }
              const uint4 xpk = make_uint4(xw[0], xw[1], xw[2], xw[3]);
              if (a.norm_w)
                st16_pol(x_tmp_cta + (size_t)warp * kDim + cb * kBCols + ec * 8, xpk, pol_persist);
              else
                st16_ef(a.x_out + (size_t)(r0 + warp) * kDim + cb * kBCols + ec * 8, xpk);
            }
          }
        } else if (proj) {
          *reinterpret_cast<uint4*>(sm.ytile[st] + warp * kYStride + (cj * kBCols + ec * 8) * 2) = make_uint4(0, 0, 0, 0);
        }

        // Refill register slot st with block cb + kS directly (zero shift MOVs, overlaps with MMA!)
        if (cb + kS < kNBlk) load_slot(cb + kS, r_st[st], s_st[st], sp_st[st]);

        if (!proj) continue;
        // SINGLE __syncthreads() per cb (double-buffered ytile[2] eliminates the post-MMA barrier!)
        __syncthreads();
        {
          const int mrow = (lane & 15) < 8 ? (lane & 15) : 8;
          float part[3][4] = {};
          uint32_t af[4];
          pa::ldsm_x4(af, sm.ytile[st] + mrow * kYStride + (pj * kBCols + ph * 32 + (lane >> 4) * 8) * 2);
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int p = NP - 1; p >= 0; --p) {
              const int idx = p * 12 + nt * 2;
              pa::mma_bf16(part[nt], af, pa::word_of(fr[idx >> 2], idx & 3),
                           pa::word_of(fr[(idx + 1) >> 2], (idx + 1) & 3));
            }
          pa::ldsm_x4(af, sm.ytile[st] + mrow * kYStride + (pj * kBCols + ph * 32 + 16 + (lane >> 4) * 8) * 2);
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int p = NP - 1; p >= 0; --p) {
              const int idx = p * 12 + 6 + nt * 2;
              pa::mma_bf16(part[nt], af, pa::word_of(fr[idx >> 2], idx & 3),
                           pa::word_of(fr[(idx + 1) >> 2], (idx + 1) & 3));
            }
#pragma unroll
          for (int nt = 0; nt < 3; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] = __fadd_rn(acc[nt][i], part[nt][i]);
          if (cb + 1 < kNBlk) fn_load_range(cb + 1, 0, kLoadU4);
        }
      }
    }

    if (a.norm_w) {
      float r[4];
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float sv[8];
        const float* sxp = sm.sx[warp][h][ec];
#pragma unroll
        for (int e = 0; e < 8; ++e) sv[e] = (cj == 0) ? sxp[e] : 0.f;
#pragma unroll
        for (int o = 2; o > 0; o >>= 1)
#pragma unroll
          for (int e = 0; e < 8; ++e) sv[e] = __fadd_rn(sv[e], __shfl_xor_sync(0xffffffffu, sv[e], o));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1)
#pragma unroll
          for (int e = 0; e < o; ++e) sv[e] = __fadd_rn(sv[e], sv[e + o]);
        r[h] = sv[0];
      }
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w)
        tot = __fadd_rn(tot, __shfl_sync(0xffffffffu, r[w >> 1], 4 * (w & 1)));
      const float rsx = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / kDim), attn::kNormEps));
      if (lane == 0) sm.rsx[warp] = rsx;
    }

    if (proj) {
#pragma unroll
      for (int o = kEPerRow / 2; o > 0; o >>= 1) ssy += __shfl_xor_sync(0xffffffffu, ssy, o);
      if (lane == 0) sm.raw[warp][24] = ssy;
#pragma unroll
      for (int nt = 0; nt < 3; ++nt) {
        sm.red[warp][g][8 * nt + 2 * t] = acc[nt][0];
        sm.red[warp][g][8 * nt + 2 * t + 1] = acc[nt][1];
        sm.red[warp][g + 8][8 * nt + 2 * t] = acc[nt][2];
        sm.red[warp][g + 8][8 * nt + 2 * t + 1] = acc[nt][3];
      }
      __syncthreads();
      for (int i = tid; i < R * 24; i += kBThreads) {
        const int rr = i / 24, o = i % 24;
        float s = sm.red[0][rr][o];
#pragma unroll
        for (int w = 1; w < 8; ++w) s = __fadd_rn(s, sm.red[w][rr][o]);
        sm.raw[rr][o] = s;
      }
      __syncthreads();
      if (tid < 4 * R) {
        const int rr = tid >> 2, j = tid & 3, r = r0 + rr;
        const bool valid = rr < nr;
        const float* p = sm.raw[rr];
        if (valid && a.proj_out && j == 0)
          for (int i = 0; i < 25; ++i) a.proj_out[(size_t)r * 25 + i] = p[i];
        const float rs = rsqrtf(__fadd_rn(__fmul_rn(p[24], 1.0f / kHcDim), attn::kNormEps));
        const float s0 = a.scale[0], s1 = a.scale[1], s2 = a.scale[2];
        const float pre = __fadd_rn(sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[j], rs), s0), a.base[j])), attn::kHcEps);
        const float post =
            __fmul_rn(2.0f, sigmoidf_ref(__fadd_rn(__fmul_rn(__fmul_rn(p[4 + j], rs), s1), a.base[4 + j])));
        if (valid) a.pre_out[r * 4 + j] = pre, a.post_out[r * 4 + j] = post;
        float c[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
          c[k] = __fadd_rn(__fmul_rn(__fmul_rn(p[8 + 4 * j + k], rs), s2), a.base[8 + 4 * j + k]);
        {
          const float mx = fmaxf(fmaxf(c[0], c[1]), fmaxf(c[2], c[3]));
          float e[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) e[k] = expf(__fsub_rn(c[k], mx));
          const float sum = sum4_last(e[0], e[1], e[2], e[3]);
#pragma unroll
          for (int k = 0; k < 4; ++k) c[k] = __fadd_rn(__fdiv_rn(e[k], sum), attn::kHcEps);
        }
        const int qb = lane & ~3;
        auto colnorm = [&]() {
          float col[4][4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int k = 0; k < 4; ++k) col[i][k] = __shfl_sync(0xffffffffu, c[k], qb + i);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float d = __fadd_rn(sum4_seq(col[0][k], col[1][k], col[2][k], col[3][k]), attn::kHcEps);
            c[k] = __fdiv_rn(c[k], d);
          }
        };
        colnorm();
#pragma unroll 1
        for (int it = 1; it < 20; ++it) {
          const float d = __fadd_rn(sum4_last(c[0], c[1], c[2], c[3]), attn::kHcEps);
#pragma unroll
          for (int k = 0; k < 4; ++k) c[k] = __fdiv_rn(c[k], d);
          colnorm();
        }
        if (valid)
#pragma unroll
          for (int k = 0; k < 4; ++k) a.comb_out[r * 16 + 4 * j + k] = c[k];
      }
    } else if (a.norm_w) {
      __syncwarp();
    }

    if (a.norm_w && wrow) {
      const uint4* nw = reinterpret_cast<const uint4*>(a.norm_w);
      const bool last_wave = (ti + (int)gridDim.x >= total_tiles);
      const uint64_t x_rd_pol = last_wave ? pol_stream : pol_persist;
      const int se = (lane & 15) * 2;
      const int sb_base = (lane & 1) * 16;
      const float rs = sm.rsx[warp];
      const size_t ro = (size_t)(r0 + warp) * kDim;
      const uint4* xtmp_r = reinterpret_cast<const uint4*>(x_tmp_cta + (size_t)warp * kDim);
      uint4* xout_r = reinterpret_cast<uint4*>(a.x_out + ro);
#pragma unroll 1
      for (int pair_i = 0; pair_i < kDim / 512; ++pair_i) {
        const int c0 = lane + 64 * pair_i;
        const int c1 = c0 + 32;
        const uint4 xv0 = ld16_cg_pol(xtmp_r + c0, x_rd_pol);
        const uint4 xv1 = ld16_cg_pol(xtmp_r + c1, x_rd_pol);
        uint2 qv0 = make_uint2(0, 0), qv1 = make_uint2(0, 0);
        uint32_t sb0 = 0, sb1 = 0;
        {
          float v[8], w[8], o[8];
          unpack8(xv0, v);
          unpack8(__ldg(nw + c0), w);
#pragma unroll
          for (int e = 0; e < 8; ++e) o[e] = attn::bf2f(attn::f2bf(__fmul_rn(w[e], __fmul_rn(v[e], rs))));
          if (write_x_out) st16_ef(xout_r + c0, pack8(o));
          if (a.xq) {
            float mx = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(o[e]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            sb0 = act_scale_byte(mx);
            const float inv0 = __uint_as_float((254u - sb0) << 23);
            qv0 = make_uint2(e4m3x4_hw(o[0], o[1], o[2], o[3], inv0), e4m3x4_hw(o[4], o[5], o[6], o[7], inv0));
          }
        }
        {
          float v[8], w[8], o[8];
          unpack8(xv1, v);
          unpack8(__ldg(nw + c1), w);
#pragma unroll
          for (int e = 0; e < 8; ++e) o[e] = attn::bf2f(attn::f2bf(__fmul_rn(w[e], __fmul_rn(v[e], rs))));
          if (write_x_out) st16_ef(xout_r + c1, pack8(o));
          if (a.xq) {
            float mx = 0.f;
#pragma unroll
            for (int e = 0; e < 8; ++e) mx = fmaxf(mx, fabsf(o[e]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            sb1 = act_scale_byte(mx);
            const float inv1 = __uint_as_float((254u - sb1) << 23);
            qv1 = make_uint2(e4m3x4_hw(o[0], o[1], o[2], o[3], inv1), e4m3x4_hw(o[4], o[5], o[6], o[7], inv1));
          }
        }
        if (a.xq) {
          const uint32_t qe0x = __shfl_sync(0xffffffffu, qv0.x, se);
          const uint32_t qe0y = __shfl_sync(0xffffffffu, qv0.y, se);
          const uint32_t qo0x = __shfl_sync(0xffffffffu, qv0.x, se + 1);
          const uint32_t qo0y = __shfl_sync(0xffffffffu, qv0.y, se + 1);
          const uint32_t qe1x = __shfl_sync(0xffffffffu, qv1.x, se);
          const uint32_t qe1y = __shfl_sync(0xffffffffu, qv1.y, se);
          const uint32_t qo1x = __shfl_sync(0xffffffffu, qv1.x, se + 1);
          const uint32_t qo1y = __shfl_sync(0xffffffffu, qv1.y, se + 1);
          const uint4 q128 = (lane < 16) ? make_uint4(qe0x, qe0y, qo0x, qo0y) : make_uint4(qe1x, qe1y, qo1x, qo1y);
          st16_ef(a.xq + ro + 512 * pair_i + 16 * lane, q128);
          const uint32_t b0 = __shfl_sync(0xffffffffu, sb0, sb_base + 0);
          const uint32_t b1 = __shfl_sync(0xffffffffu, sb0, sb_base + 4);
          const uint32_t b2 = __shfl_sync(0xffffffffu, sb0, sb_base + 8);
          const uint32_t b3 = __shfl_sync(0xffffffffu, sb0, sb_base + 12);
          const uint32_t d0 = __shfl_sync(0xffffffffu, sb1, sb_base + 0);
          const uint32_t d1 = __shfl_sync(0xffffffffu, sb1, sb_base + 4);
          const uint32_t d2 = __shfl_sync(0xffffffffu, sb1, sb_base + 8);
          const uint32_t d3 = __shfl_sync(0xffffffffu, sb1, sb_base + 12);
          if (lane < 4) {
            const uint32_t sp = (lane < 2) ? (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
                                           : (d0 | (d1 << 8) | (d2 << 16) | (d3 << 24));
            *reinterpret_cast<uint32_t*>(a.xs + (size_t)(r0 + warp) * (kDim / 32) + 16 * pair_i + 4 * lane) = sp;
          }
        }
      }
    }
    __syncthreads();
  }

  __threadfence();
  if (tid == 0) {
    if (atomicAdd(&ctr[1], 1) + 1 == (int)gridDim.x) {
      atomicExch(&ctr[0], 0);
      atomicExch(&ctr[1], 0);
    }
  }
}

template <int NP>
void launch_boundary_v5_np(const HcBoundary& a, int rows, cudaStream_t s) {
  const size_t smem = sizeof(BSmemV5);
  HcV2State& st = hc_v2_state(s);
  constexpr int R = BSmemV5::R;
  constexpr int kMaxCtas = kV2SMs * 2;  // 96 CTAs (2 CTAs/SM)
  const int min_tiles = (rows + R - 1) / R;
  const int waves_sm = (min_tiles + kV2SMs - 1) / kV2SMs;
  const int total_tiles = rows < kV2SMs ? rows : waves_sm * kV2SMs;
  const int grid_x = total_tiles < kMaxCtas ? total_tiles : kMaxCtas;
  if (a.sub && a.sub_prev)
    hc_boundary_v5_kernel<true, NP, true><<<grid_x, kBThreads, smem, s>>>(a, rows, total_tiles, st.x_tmp, st.ctr);
  else if (a.sub)
    hc_boundary_v5_kernel<true, NP, false><<<grid_x, kBThreads, smem, s>>>(a, rows, total_tiles, st.x_tmp, st.ctr);
  else
    hc_boundary_v5_kernel<false, NP, false><<<grid_x, kBThreads, smem, s>>>(a, rows, total_tiles, st.x_tmp, st.ctr);
  CUDA_CHECK(cudaGetLastError());
}
void launch_boundary_v5(const HcBoundary& a, int rows, int np, cudaStream_t s) {
  if (np == 1) launch_boundary_v5_np<1>(a, rows, s);
  else if (np == 2) launch_boundary_v5_np<2>(a, rows, s);
  else launch_boundary_v5_np<3>(a, rows, s);
}

float* g_split_scr = nullptr;  // hc_boundary_split: the partials (kSMaxRows rows) and a counter per row group
int* g_split_cnt = nullptr;
int g_split_max = 0, g_split_rows = 0;

template <int R, int NP>
void launch_bsplit_np(const HcBoundary& a, int rows, cudaStream_t s) {
  const size_t smem = sizeof(SSmem<R, NP>);
  static bool attr = false;
  if (!attr) {
    CUDA_CHECK(cudaFuncSetAttribute(hc_bsplit_kernel<R, true, NP>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    CUDA_CHECK(cudaFuncSetAttribute(hc_bsplit_kernel<R, false, NP>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  const dim3 grid((rows + R - 1) / R, 2);
  if (a.sub)
    hc_bsplit_kernel<R, true, NP><<<grid, kSThreads, smem, s>>>(a, rows, g_split_scr, g_split_cnt);
  else
    hc_bsplit_kernel<R, false, NP><<<grid, kSThreads, smem, s>>>(a, rows, g_split_scr, g_split_cnt);
  CUDA_CHECK(cudaGetLastError());
}

template <int R>
void launch_bsplit(const HcBoundary& a, int rows, cudaStream_t s) {
  static const int np = [] {
    const char* e = std::getenv("DSGB10_PF_MHC_PARTS");
    int v = e ? std::atoi(e) : 3;
    if (v < 1 || v > 3) v = 3;
    return v;
  }();
  if (np == 1) launch_bsplit_np<R, 1>(a, rows, s);
  else if (np == 2) launch_bsplit_np<R, 2>(a, rows, s);
  else launch_bsplit_np<R, 3>(a, rows, s);
}
}  // namespace

void hc_boundary_split(int max_rows, int rows_per_cta) {
  if (max_rows < 0 || max_rows > kSMaxRows) die("hc_boundary_split: %d rows (at most %d)", max_rows, kSMaxRows);
  if (rows_per_cta != 0 && rows_per_cta != 4 && rows_per_cta != 8 && rows_per_cta != 16)
    die("hc_boundary_split: %d rows per CTA (4, 8 or 16)", rows_per_cta);
  if (max_rows > 0 && !g_split_scr) {
    CUDA_CHECK(cudaMalloc(&g_split_scr, sizeof(float) * kSMaxRows * kSScr));
    CUDA_CHECK(cudaMalloc(&g_split_cnt, sizeof(int) * kSMaxRows));
    CUDA_CHECK(cudaMemset(g_split_cnt, 0, sizeof(int) * kSMaxRows));
    CUDA_CHECK(cudaStreamSynchronize(0));
  }
  g_split_max = max_rows, g_split_rows = rows_per_cta;
}

void hc_boundary_tuning(int rows_per_cta, int prefetch_blocks) { g_hc_rows = rows_per_cta, g_hc_pf = prefetch_blocks; }

void hc_boundary_p(const HcBoundary& a_in, int rows, cudaStream_t s) {
  HcBoundary a = a_in;
  if (a.y && a.y == a.res) a.discard_res = false;  // in-place y == res: never discard the lines we write
  if (rows < 1 || !a.res || !a.pre || (!a.x_out && a.norm_w) || (a.sub && (!a.post || !a.comb)) ||
      (a.sub_prev && (!a.sub || !a.post_prev || !a.comb_prev)) ||
      (a.fn_parts && (!a.scale || !a.base || !a.pre_out || !a.post_out || !a.comb_out)) || ((a.xq || a.xq4) && !a.norm_w))
    die("hc_boundary_p: bad arguments (rows %d)", rows);
  if (g_split_max > 0 && rows <= g_split_max) {  // the split kernel: rows per CTA by the chunk's rows
    static const int env_bsr = std::getenv("DSGB10_PF_MHC_BSPLIT_R") ? std::atoi(std::getenv("DSGB10_PF_MHC_BSPLIT_R")) : 0;
    const int r = env_bsr ? env_bsr : (g_split_rows ? g_split_rows : rows <= 128 ? 2 : rows <= 256 ? 8 : 16);
    if (r == 2) launch_bsplit<2>(a, rows, s);
    else if (r == 4) launch_bsplit<4>(a, rows, s);
    else if (r == 8) launch_bsplit<8>(a, rows, s);
    else launch_bsplit<16>(a, rows, s);
    return;
  }
  static const int mhc_parts = [] {
    const char* e = std::getenv("DSGB10_PF_MHC_PARTS");
    int v = e ? std::atoi(e) : 3;
    if (v < 1 || v > 3) v = 3;
    return v;
  }();
  if (hc_v2_mode() == 6 && a.norm_w && a.xq4 == nullptr && a.fn_parts != nullptr) {
    launch_boundary_v5(a, rows, mhc_parts, s);
    return;
  }
  static const int env_w13_r4 = std::getenv("DSGB10_PF_MHC_R4") ? std::atoi(std::getenv("DSGB10_PF_MHC_R4")) : 1;
  if (env_w13_r4 && g_hc_rows == 0 && g_hc_pf < 0 && a.norm_w && rows >= 345) {
    launch_r4_smem(a, rows, s);
    return;
  }
  static const int env_r = std::getenv("DSGB10_PF_MHC_R") ? std::atoi(std::getenv("DSGB10_PF_MHC_R")) : 0;
  // small chunks: CTAs of fewer rows, so that more SMs stream
  const bool by_chunk = g_hc_rows < 0 || (g_hc_rows == 0 && kHcRowsByChunk);
  const int r = env_r ? env_r : (by_chunk ? (rows <= 128 ? 4 : rows <= 768 ? 16 : 32) : g_hc_rows ? g_hc_rows : 32);
  const int pfd = g_hc_pf >= 0 ? g_hc_pf : kHcPrefetch;
  if (pfd < 0 || pfd >= kNBlk) die("hc_boundary_p: prefetch distance %d", pfd);
  if (r == 4) launch_boundary<4>(a, rows, pfd, s);
  else if (r == 8) launch_boundary<8>(a, rows, pfd, s);
  else if (r == 16 && env_r == 16) launch_boundary<16, 2>(a, rows, pfd, s);
  else if (r == 16) launch_boundary<16>(a, rows, pfd, s);
  else if (r == 32) launch_boundary<32>(a, rows, pfd, s);
  else die("hc_boundary_p: %d rows per CTA (4, 8, 16 or 32)", r);
}

void prefill_mhc_override(int hc_v2) { g_test_hc_v2 = hc_v2; }

}  // namespace dsk
