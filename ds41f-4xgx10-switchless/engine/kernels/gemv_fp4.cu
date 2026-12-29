// Weight-streaming GEMV with MXFP4 weights (e2m1 under a power-of-two scale per 32 values of a row) and bf16
// activations, fp32 out, for a few rows: the drafter's head as MXFP4 (docs/engine.md, "The draft pass's
// approximations"). A lane widens its e2m1 values to bf16 in registers (times their group's scale, exact) and
// runs gemv16.cu's kWOA MMAs on them (m16n8k16 bf16, fp32 accumulation; split-K across the warps of a CTA,
// fixed-order reduction), the same steps in the same order: on weights that the FP8 head also holds, with the
// same wk, gemv_fp4w_f32 gives gemv_fp8w_f32's bits at half the weight bytes.
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/w5c_codec.cuh"

#include <algorithm>
#include <cstdlib>

namespace dsk {

namespace {

__device__ __forceinline__ uint4 ldg_stream128_ef(const void* p, uint64_t pol) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}

int sm_count_fp4() {
  static const int n = [] {
    int d = 0, c = 0;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, d));
    return c;
  }();
  return n;
}

// 16 e2m1 weights (8 bytes in lo, hi; value 2i in byte i's low nibble) -> 8 bf16x2 words of w * 2^(s-127),
// word i holding values 2i, 2i + 1 (widen16's order): each nibble's sign, exponent and mantissa bits moved into
// bf16's fields (the value times 2^-126, the subnormal 0.5 included), then one multiply by 2^(s-1) (exact;
// needs s <= 128, scales <= 2).
__device__ __forceinline__ void widen16_fp4(uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // byte j's low nibble at bits 3:0 and its high nibble at bits 19:16 (the other bits are not read)
      const uint32_t y = __byte_perm(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

// W [N/8][K/128][8 rows][4][16 B]: lane (g, t) of tile (n/8, j) holds row g's values k = 128j + 16t + i (bytes
// 0-7, i = 0..15: kWOA's step 2j) and k = 128j + 64 + 16t + i (bytes 8-15: step 2j + 1); S [N/8][K/128][8 rows]
// [4]: row g's scales of the groups 4j .. 4j + 3. Warp wi_k takes kWOA's steps p0 .. p1 - 1 (even bounds: the
// host checks), in batches of KU tiles, double-buffered, the scales beside their tiles.
template <int MT, bool kHi = false>
__global__ void __launch_bounds__(512) k_gemv_fp4w(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                                                    const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf,
                                                    int wn, int wk) {
  constexpr int RB = kHi ? kMaxRows : kLowRows, KU = (MT >= 4) ? 1 : 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta]
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 8 * MT;
  const int J = K / 128, P = K / 64;
  const int j0 = (P * wi_k) / wk / 2, j1 = (P * (wi_k + 1)) / wk / 2;
  const bool live = g < M, live2 = kHi && (g + 8 < M);

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * J * 512 + 16 * lane;
    srow[i] = S + (size_t)(n / 8) * J * 32 + 4 * g;
  }
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;
  const __nv_bfloat16* xrow2 = x + (size_t)(live2 ? g + 8 : 0) * K + 16 * t;
  const int sh = 8 * (t >> 1);

  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;

  constexpr bool kEf = (MT >= 2) || !kHi;
  const uint64_t pol_ef = kEf ? l2_policy_ef() : 0ull;
  uint4 ba[KU][MT], bb[KU][MT];
  uint32_t sa[KU][MT], sb[KU][MT];
  auto load = [&](uint4 (&b)[KU][MT], uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
      if (j + u < j1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          if constexpr (kEf)
            b[u][i] = ldg_stream128_ef(wrow[i] + (size_t)(j + u) * 512, pol_ef);
          else
            b[u][i] = ldg_stream128(wrow[i] + (size_t)(j + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[KU][MT], const uint32_t (&s)[KU][MT], int j) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      if (j + u >= j1) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int k0 = (2 * (j + u) + h) * 64;
        uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;
        if (live) a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0)), a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
        if constexpr (kHi)
          if (live2) a2 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), a3 = __ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8));
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          uint32_t wv[8];
          widen16_fp4(h ? b[u][i].z : b[u][i].x, h ? b[u][i].w : b[u][i].y, (s[u][i] >> (sh + 16 * h)) & 0xFFu, wv);
          mma_bf16(c[i], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, wv[0], wv[1]);
          mma_bf16(c[i], a0.z, kHi ? a2.z : 0u, a0.w, kHi ? a2.w : 0u, wv[2], wv[3]);
          mma_bf16(c[i], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, wv[4], wv[5]);
          mma_bf16(c[i], a1.z, kHi ? a3.z : 0u, a1.w, kHi ? a3.w : 0u, wv[6], wv[7]);
        }
      }
    }
  };

  load(ba, sa, j0);
  pdl_launch_dependents();
  pdl_wait();
  for (int j = j0; j < j1; j += 2 * KU) {
    if (j + KU < j1) load(bb, sb, j + KU);
    comp(ba, sa, j);
    if (j + KU >= j1) break;
    if (j + 2 * KU < j1) load(ba, sa, j + 2 * KU);
    comp(bb, sb, j + KU);
  }

  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 8 * MT + 8 * i + 2 * t;
      red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
      red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    }
  if constexpr (kHi)
    if (live2)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 8 * MT + 8 * i + 2 * t;
        red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
        red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
      }
  __syncthreads();
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    float v0 = 0.f, v1 = 0.f;
    for (int j = 0; j < wk; ++j) {
      const float2 p = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += p.x;
      v1 += p.y;
    }
    *reinterpret_cast<float2*>(yf + (size_t)m * N + n_cta + r2) = make_float2(v0, v1);
  }
}

template <int MT>
void launch_fp4w(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf, GemvCfg cfg,
                 cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  if (N % rows_cta) die("gemv_fp4w_f32: N=%d not a multiple of %d", N, rows_cta);
  if (M > kLowRows)
    launch_pdl(k_gemv_fp4w<MT, true>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), (size_t)cfg.wk * kMaxRows * rows_cta * 4,
               st, cfg.pdl, x, M, W, S, N, K, yf, cfg.wn, cfg.wk);
  else
    launch_pdl(k_gemv_fp4w<MT, false>, dim3(N / rows_cta), dim3(32 * cfg.wn * cfg.wk), (size_t)cfg.wk * kLowRows * rows_cta * 4,
               st, cfg.pdl, x, M, W, S, N, K, yf, cfg.wn, cfg.wk);
}

}  // namespace

void gemv_fp4w_f32(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                   GemvCfg cfg, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % (128 * cfg.wk))
    die("gemv_fp4w_f32: unsupported call M=%d K=%d wn=%d wk=%d", M, K, cfg.wn, cfg.wk);
  switch (cfg.mt) {
    case 1: launch_fp4w<1>(x, M, W, S, N, K, yf, cfg, st); break;
    case 2: launch_fp4w<2>(x, M, W, S, N, K, yf, cfg, st); break;
    case 4: launch_fp4w<4>(x, M, W, S, N, K, yf, cfg, st); break;
    default: die("gemv_fp4w_f32: mt=%d (1, 2 or 4)", cfg.mt);
  }
}

namespace {

// Wave 10A: 2D-tiled MXFP4-weight x BF16-act -> fp32 LM-head GEMM (64 vocab cols/CTA, BM <= 192 rows/CTA,
// 8 warps, <=104 regs -> 2 CTAs/SM, 0 spills, double-buffered sA[2][64][64]).
// Reads 88 MB w_.head4 once for M<=192, twice for M=193..384 (176 MB vs 513 MB for FP8 BM=128), 3x for M=385..576.
template <int MAXG>
__global__ void __launch_bounds__(256, 2)
    k_gemm_fp4w_head(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
                     const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf) {
  __shared__ __align__(16) __nv_bfloat16 sA[2][64][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 64 + warp * 8;
  const int m0 = blockIdx.y * (MAXG * 16);
  const int m_rem = min(MAXG * 16, M - m0);
  if (m_rem <= 0) return;
  const int J = K / 128;
  const uint8_t* wrow = W + (size_t)(n0 / 8) * J * 512 + 16 * lane;
  const uint8_t* srow = S + (size_t)(n0 / 8) * J * 32 + 4 * g;
  const int sh = 8 * (t >> 1);

  float c[MAXG][4];
#pragma unroll
  for (int q = 0; q < MAXG; ++q) c[q][0] = c[q][1] = c[q][2] = c[q][3] = 0.f;

  uint4 b_cur = ldg_stream128(wrow);
  uint32_t s_cur = __ldg(reinterpret_cast<const uint32_t*>(srow));

  pdl_launch_dependents();
  pdl_wait();

  int buf = 0;
  const int sr0 = tid >> 3, sc = (tid & 7) * 8;

  for (int j = 0; j < J; ++j) {
    uint4 b_nxt = (j + 1 < J) ? ldg_stream128(wrow + (size_t)(j + 1) * 512) : make_uint4(0, 0, 0, 0);
    uint32_t s_nxt = (j + 1 < J) ? __ldg(reinterpret_cast<const uint32_t*>(srow + (size_t)(j + 1) * 32)) : 0u;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t wv[8];
      widen16_fp4(h ? b_cur.z : b_cur.x, h ? b_cur.w : b_cur.y, (s_cur >> (sh + 16 * h)) & 0xFFu, wv);
      const int k0 = (2 * j + h) * 64;
#pragma unroll
      for (int qb = 0; qb < MAXG; qb += 4) {
        if (qb * 16 >= m_rem) break;
        const int lr0 = qb * 16 + sr0;
        const int lr1 = lr0 + 32;
        *reinterpret_cast<uint4*>(&sA[buf][sr0][sc]) =
            (lr0 < m_rem) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + lr0) * K + k0 + sc))
                          : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sA[buf][sr0 + 32][sc]) =
            (lr1 < m_rem) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(m0 + lr1) * K + k0 + sc))
                          : make_uint4(0, 0, 0, 0);
        __syncthreads();
#pragma unroll
        for (int dq = 0; dq < 4; ++dq) {
          const int q = qb + dq;
          if (q < MAXG && q * 16 < m_rem) {
            const uint4 a0 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g][16 * t]);
            const uint4 a1 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g][16 * t + 8]);
            const uint4 a2 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g + 8][16 * t]);
            const uint4 a3 = *reinterpret_cast<const uint4*>(&sA[buf][dq * 16 + g + 8][16 * t + 8]);
            mma_bf16(c[q], a0.x, a2.x, a0.y, a2.y, wv[0], wv[1]);
            mma_bf16(c[q], a0.z, a2.z, a0.w, a2.w, wv[2], wv[3]);
            mma_bf16(c[q], a1.x, a3.x, a1.y, a3.y, wv[4], wv[5]);
            mma_bf16(c[q], a1.z, a3.z, a1.w, a3.w, wv[6], wv[7]);
          }
        }
        buf ^= 1;
      }
    }
    b_cur = b_nxt;
    s_cur = s_nxt;
  }

#pragma unroll
  for (int q = 0; q < MAXG; ++q) {
    const int r0 = m0 + q * 16 + g;
    if (r0 < M) {
      yf[(size_t)r0 * N + n0 + 2 * t] = c[q][0];
      yf[(size_t)r0 * N + n0 + 2 * t + 1] = c[q][1];
    }
    const int r1 = r0 + 8;
    if (r1 < M) {
      yf[(size_t)r1 * N + n0 + 2 * t] = c[q][2];
      yf[(size_t)r1 * N + n0 + 2 * t + 1] = c[q][3];
    }
  }
}

}  // namespace

void gemm_fp4w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* yf,
                     cudaStream_t st) {
  if (M < 1 || (N & 63) || (K & 127))
    die("gemm_fp4w_f32_p: unsupported M=%d N=%d K=%d", M, N, K);
  const dim3 blk(256);
  if (M <= 64)       launch_pdl(k_gemm_fp4w_head<4>,  dim3(N / 64, 1), blk, 0, st, true, x, M, W, S, N, K, yf);
  else if (M <= 128) launch_pdl(k_gemm_fp4w_head<8>,  dim3(N / 64, 1), blk, 0, st, true, x, M, W, S, N, K, yf);
  else               launch_pdl(k_gemm_fp4w_head<12>, dim3(N / 64, (M + 191) / 192), blk, 0, st, true, x, M, W, S, N, K, yf);
}

namespace {

// Convert tiled FP8-L1 [N/8][K/64][8 rows][64 B] + S8 [(N+31)/32][K/32] -> L3 MXFP4 [N/16][K/64][32 lanes][16 B]
// + S4 [N/16][K/64][8 g][4 B] (exact tile_fp4 layout) with MSE-optimal {e0, e0-1} ue8m0 block-32 scale choice.
__global__ void __launch_bounds__(256) k_quant_fp8_to_mxf4_l3(const uint8_t* __restrict__ W8,
                                                              const uint8_t* __restrict__ S8,
                                                              uint8_t* __restrict__ W4, uint8_t* __restrict__ S4,
                                                              int N, int K) {
  const size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int KB = K / 32, P = K / 64;
  const size_t total = (size_t)N * KB;
  if (wid >= total) return;
  const int row = (int)(wid / KB), blk = (int)(wid % KB);
  const size_t w8_off = ((size_t)(row / 8) * P + (blk / 2)) * 512 + (row & 7) * 64 + (blk & 1) * 32 + lane;
  const uint32_t q8 = W8[w8_off];
  const uint32_t e8 = S8[(size_t)(row / 32) * KB + blk];
  const float v = e4m3_to_f32(q8) * ue8m0_to_f32(e8);
  const float amax = warp_max(fabsf(v));

  uint32_t best_e = 1u;
  uint32_t q_nib = 0u;
  if (amax > 0.f) {
    const float sr = fmaxf(amax, 1e-30f) * (1.0f / 6.0f);
    const uint32_t fb = __float_as_uint(sr);
    uint32_t e0 = ((fb >> 23) & 0xFFu) + ((fb & 0x7FFFFFu) != 0);
    e0 = e0 < 1u ? 1u : (e0 > 253u ? 253u : e0);
    const uint32_t e1 = e0 > 1u ? e0 - 1u : 1u;

    auto eval_e = [&](uint32_t ex, uint32_t& nib_out) -> float {
      const float inv = __uint_as_float((254u - ex) << 23);
      const float qv = v * inv;
      const uint32_t nb = e2m1x2_pack(qv, 0.f) & 0xFu;
      nib_out = nb;
      const float dq = e2m1_nibble_to_f32(nb) * ue8m0_to_f32(ex);
      const float d = dq - v;
      float err = d * d;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) err += __shfl_xor_sync(0xffffffffu, err, o);
      return err;
    };
    uint32_t n0 = 0u, n1 = 0u;
    const float err0 = eval_e(e0, n0);
    const float err1 = eval_e(e1, n1);
    if (err1 < err0) best_e = e1, q_nib = n1;
    else best_e = e0, q_nib = n0;
  }

  // Pack pairs (even, odd) into bytes, then 4 bytes per word[t] (t=0..3, elements [8t..8t+7])
  const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q_nib, 1);
  const uint32_t p2 = (q_nib & 0xFu) | ((q_hi & 0xFu) << 4);
  const uint32_t b0 = __shfl_sync(0xffffffffu, p2, 8 * lane + 0);
  const uint32_t b1 = __shfl_sync(0xffffffffu, p2, 8 * lane + 2);
  const uint32_t b2 = __shfl_sync(0xffffffffu, p2, 8 * lane + 4);
  const uint32_t b3 = __shfl_sync(0xffffffffu, p2, 8 * lane + 6);
  const int n16 = row >> 4, r16 = row & 15, g = r16 & 7, h = r16 >> 3;
  const int p = blk >> 1, b = blk & 1, j = 2 * h + b;
  const size_t tile_id = (size_t)n16 * P + p;
  if (lane < 4) {
    uint32_t* dst = reinterpret_cast<uint32_t*>(W4 + (tile_id * 32 + g * 4 + lane) * 16);
    dst[j] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  if (lane == 0) S4[(tile_id * 8 + g) * 4 + j] = (uint8_t)best_e;
}

// MXFP8 activations x L3 MXFP4 weights GEMV (M <= kLowRows = 8) using 244-TFLOPS mma_e4m3_e2m1.
// Each warp owns MT tiles of 16 rows (rows_cta = wn * 16 * MT). kWoa=true: block-diagonal wo_a with fused act_quant out.
__global__ void __launch_bounds__(256) k_quant_bf16_l2_to_fp8_l1(const uint8_t* __restrict__ W16,
                                                                 uint8_t* __restrict__ W8, uint8_t* __restrict__ S8,
                                                                 int N, int K) {
  const int blk = (blockIdx.x * 256 + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  const int KB = K / 32;
  if (blk >= (N / 32) * KB) return;
  const int n0 = (blk / KB) * 32, k = (blk % KB) * 32 + lane;
  float v[32], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    const size_t off = ((size_t)(n / 8) * KB + (k / 32)) * 512 + (n & 7) * 64 + (k & 31) * 2;
    v[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(W16 + off));
    amax = fmaxf(amax, fabsf(v[i]));
  }
  const uint32_t e = act_scale_byte(warp_max(amax));
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const int n = n0 + i;
    W8[((size_t)(n / 8) * (K / 64) + k / 64) * 512 + (n & 7) * 64 + (k & 63)] = (uint8_t)quant_e4m3(v[i], e);
  }
  if (lane == 0) S8[blk] = (uint8_t)e;
}

// Direct lo/hi nibble expansion without pre-shift/mask, plus hardware Blackwell ue8m0 scale byte selector.
__device__ __forceinline__ uint32_t e2m1x4_lo(uint32_t w) {
  const uint32_t p = __byte_perm(w, 0, 0x1100);
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}
__device__ __forceinline__ uint32_t e2m1x4_hi(uint32_t w) {
  const uint32_t p = __byte_perm(w, 0, 0x3322);
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}

template <int BIDA, int BIDB>
__device__ __forceinline__ void mma_e4m3_e2m1_ab(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  if constexpr (BIDA == 0 && BIDB == 0)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else if constexpr (BIDA == 1 && BIDB == 1)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{1,0},%11,{1,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else if constexpr (BIDA == 0 && BIDB == 2)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{2,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{1,0},%11,{3,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

// Low-register, M-tight bit-exact RMSNorm + FP8 quant prologue (distributes global q/qs writes across CTAs).
template <int RB = kLowRows>
__device__ __forceinline__ void rmsnorm_rows_mxf4(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                  int M, int K, float eps, float* red, uint8_t* sxq, int ldq,
                                                  uint8_t* sxs, uint8_t* gq, uint8_t* gqs) {
  const int nc = K / 8, tid = threadIdx.x, nt = blockDim.x, warp = tid >> 5, lane = tid & 31;
  // When nt >= 2*nc (e.g. wq_b: K=1280 -> nc=160, blockDim=320), split CTA into g_par = nt/nc parallel row groups!
  // Each group of nw_g = nc/32 warps reduces its row in identical warp order 0..nw_g-1 -> 100% bit-exact, 2x faster!
  const int g_par = (nt >= 2 * nc && (nc & 31) == 0) ? (nt / nc) : 1;
  const int g_id = g_par > 1 ? (tid / nc) : 0;
  const int c_tid = g_par > 1 ? (tid - g_id * nc) : tid;
  const int nw_g = g_par > 1 ? (nc >> 5) : (nt >> 5);
  const int w_in_g = g_par > 1 ? (c_tid >> 5) : warp;

  if (g_id < g_par) {
#pragma unroll 1
    for (int m = g_id; m < M; m += g_par) {
      float ss = 0.f;
      if (g_par > 1) {
        const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c_tid);
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float lo = bf16_lo(vv[j]), hi = bf16_hi(vv[j]);
          ss = fmaf(lo, lo, ss);
          ss = fmaf(hi, hi, ss);
        }
      } else {
        for (int c = tid; c < nc; c += nt) {
          const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c);
          const uint32_t* vv = &v.x;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float lo = bf16_lo(vv[j]), hi = bf16_hi(vv[j]);
            ss = fmaf(lo, lo, ss);
            ss = fmaf(hi, hi, ss);
          }
        }
      }
      const float s = warp_sum(ss);
      if (lane == 0) red[w_in_g * RB + m] = s;
    }
  }
  __syncthreads();
  if (tid < M) {
    float s = 0.f;
    for (int i = 0; i < nw_g; ++i) s += red[i * RB + tid];
    red[256 + tid] = rsqrtf(s * (1.0f / (float)K) + eps);
  }
  __syncthreads();
  if (g_id < g_par) {
    const int c_step = g_par > 1 ? nc : nt;
    for (int c = c_tid; c < nc; c += c_step) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w + 8 * c);
      const uint32_t* wp = &wv.x;
#pragma unroll 1
      for (int m = g_id; m < M; m += g_par) {
        const float r = red[256 + m];
        const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c);
        const uint32_t* vv = &v.x;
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
        *reinterpret_cast<uint2*>(sxq + (size_t)m * ldq + 8 * c) = qv;
        const bool wg = (gq != nullptr) && (gridDim.x >= (unsigned)M ? ((int)blockIdx.x == m) : (blockIdx.x == 0));
        if (wg) *reinterpret_cast<uint2*>(gq + (size_t)m * K + 8 * c) = qv;
        if ((c & 3) == 0) {
          sxs[(size_t)m * (K / 32) + (c >> 2)] = (uint8_t)e;
          if (wg) gqs[(size_t)m * (K / 32) + (c >> 2)] = (uint8_t)e;
        }
      }
    }
  }
}

template <int MT, bool kWoa, bool kHi = false, bool NORM = false>
__global__ void __launch_bounds__(512) k_gemv_mxf4(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                                   int M, const uint8_t* __restrict__ W4,
                                                   const uint8_t* __restrict__ S4, int N, int K, int group_rows,
                                                   __nv_bfloat16* __restrict__ yb, uint8_t* __restrict__ oq,
                                                   uint8_t* __restrict__ os, int wn, int wk, NormIn nin) {
  static_assert(!NORM || (!kWoa && !kHi), "k_gemv_mxf4 NORM supports non-woa M <= kLowRows");
  constexpr int RB = kHi ? kMaxRows : kLowRows, kU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta] (NORM: >= 256+RB, then sxq[M][K+32] + sxs[M][K/32])
  const int rows_cta = wn * 16 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int n_cta = blockIdx.x * rows_cta, n0 = n_cta + wi_n * 16 * MT;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, live2 = kHi && (g + 8 < M), odd = (lane & 1) != 0;
  const bool slive = odd ? live2 : live;

  uint8_t* const sxq = reinterpret_cast<uint8_t*>(red + max(wk * RB * rows_cta, 256 + RB));
  uint8_t* const sxs = sxq + (size_t)M * (K + 32);
  const int grp = kWoa ? (n_cta / group_rows) : 0;
  const int ng = kWoa ? (N / group_rows) : 1;
  const int ldx = NORM ? (K + 32) : ng * K, lds = NORM ? KB : ng * KB;
  const uint8_t* arow = (NORM ? sxq : xq) + (size_t)(live ? g : 0) * ldx + (size_t)grp * K + 8 * t;
  const uint8_t* arow2 = xq + (size_t)(live2 ? g + 8 : 0) * ldx + (size_t)grp * K + 8 * t;
  const uint8_t* srowa = (NORM ? sxs : xs) + (size_t)(slive ? (odd ? g + 8 : g) : 0) * lds + (size_t)grp * KB;

  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int n = n0 + 16 * i;
    wrow[i] = W4 + ((size_t)(n / 16) * P * 32 + lane) * 16;
    srow[i] = S4 + ((size_t)(n / 16) * P * 8 + g) * 4;
  }

  float c[MT][2][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) c[i][h][0] = c[i][h][1] = c[i][h][2] = c[i][h][3] = 0.f;

  uint4 ba[kU][MT], bb[kU][MT];
  uint32_t sa[kU][MT], sb[kU][MT];
  auto load = [&](uint4 (&b)[kU][MT], uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          b[u][i] = ldg_stream128(wrow[i] + (size_t)(p + u) * 512);
          s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(p + u) * 32));
        }
  };
  auto comp = [&](const uint4 (&b)[kU][MT], const uint32_t (&s)[kU][MT], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
      const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
      const uint2 a0 = live ? (NORM ? *reinterpret_cast<const uint2*>(arow + kb0 * 32)
                                    : __ldg(reinterpret_cast<const uint2*>(arow + kb0 * 32)))
                            : make_uint2(0, 0);
      const uint2 a1 = live ? (NORM ? *reinterpret_cast<const uint2*>(arow + kb1 * 32)
                                    : __ldg(reinterpret_cast<const uint2*>(arow + kb1 * 32)))
                            : make_uint2(0, 0);
      uint2 a2 = make_uint2(0, 0), a3 = make_uint2(0, 0);
      if constexpr (kHi) {
        if (live2) {
          a2 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb0 * 32));
          a3 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb1 * 32));
        }
      }
      const uint32_t sfa16 = slive ? (NORM ? (uint32_t)*reinterpret_cast<const uint16_t*>(srowa + kb0)
                                           : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srowa + kb0)))
                                   : 0x7F7Fu;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint4 w = b[u][i];
        const uint32_t sc = s[u][i];
        mma_e4m3_e2m1_ab<0, 0>(c[i][0], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, e2m1x4_lo(w.x), e2m1x4_hi(w.x), sfa16, sc);
        mma_e4m3_e2m1_ab<1, 1>(c[i][0], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, e2m1x4_lo(w.y), e2m1x4_hi(w.y), sfa16, sc);
        mma_e4m3_e2m1_ab<0, 2>(c[i][1], a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u, e2m1x4_lo(w.z), e2m1x4_hi(w.z), sfa16, sc);
        mma_e4m3_e2m1_ab<1, 3>(c[i][1], a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u, e2m1x4_lo(w.w), e2m1x4_hi(w.w), sfa16, sc);
      }
    }
  };

  load(ba, sa, p0);
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_rows_mxf4<RB>(nin.x, nin.w, M, K, nin.eps, red, sxq, K + 32, sxs, nin.q, nin.qs);
    __syncthreads();
  }
  for (int p = p0; p < p1; p += 2 * kU) {
    if (p + kU < p1) load(bb, sb, p + kU);
    comp(ba, sa, p);
    if (p + kU >= p1) break;
    if (p + 2 * kU < p1) load(ba, sa, p + 2 * kU);
    comp(bb, sb, p + kU);
  }

  if (live)
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int r = wi_n * 16 * MT + 16 * i + 2 * t;
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[i][0][0], c[i][0][1]);
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r + 8]) = make_float2(c[i][1][0], c[i][1][1]);
    }
  if constexpr (kHi)
    if (live2)
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wi_n * 16 * MT + 16 * i + 2 * t;
        *reinterpret_cast<float2*>(&red[(wi_k * RB + g + 8) * rows_cta + r]) = make_float2(c[i][0][2], c[i][0][3]);
        *reinterpret_cast<float2*>(&red[(wi_k * RB + g + 8) * rows_cta + r + 8]) = make_float2(c[i][1][2], c[i][1][3]);
      }
  __syncthreads();
  if constexpr (kWoa) {
    // rows_cta == 32: warps loop over rows m < M to quantize 32 output cols directly into oq/os
    const int nwarps = blockDim.x >> 5;
    for (int m = warp; m < M; m += nwarps) {
      float v = 0.f;
      for (int j = 0; j < wk; ++j) v += red[(j * RB + m) * 32 + lane];
      v = __bfloat162float(__float2bfloat16_rn(v));
      const uint32_t e = act_scale_byte(warp_max(fabsf(v)));
      const float inv = __uint_as_float((254u - e) << 23);
      const float qv = fminf(fmaxf(v * inv, -448.0f), 448.0f);
      const float qv1 = __shfl_xor_sync(0xffffffffu, qv, 1);
      uint16_t q2;
      asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q2) : "f"(qv1), "f"(qv));
      const uint32_t q2_hi = __shfl_xor_sync(0xffffffffu, (uint32_t)q2, 2);
      if ((lane & 3) == 0)
        *reinterpret_cast<uint32_t*>(oq + (size_t)m * N + n_cta + lane) = (uint32_t)q2 | (q2_hi << 16);
      if (lane == 0) os[(size_t)m * (N / 32) + n_cta / 32] = (uint8_t)e;
    }
  } else {
    const int pairs = rows_cta >> 1;
    for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
      const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
      float v0 = 0.f, v1 = 0.f;
      for (int j = 0; j < wk; ++j) {
        const float2 p = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
        v0 += p.x;
        v1 += p.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
    }
  }
}

}  // namespace

void quant_fp8_to_mxf4_l3(const uint8_t* W8, const uint8_t* S8, uint8_t* W4, uint8_t* S4, int N, int K,
                          cudaStream_t st) {
  if (N % 16 || K % 64) die("quant_fp8_to_mxf4_l3: N=%d K=%d", N, K);
  const size_t total_warps = (size_t)N * (K / 32);
  const unsigned blocks = (unsigned)((total_warps + 7) / 8);
  k_quant_fp8_to_mxf4_l3<<<blocks, 256, 0, st>>>(W8, S8, W4, S4, N, K);
  CUDA_CHECK(cudaGetLastError());
}

void quant_bf16_l2_to_fp8_l1(const uint8_t* W16, uint8_t* W8, uint8_t* S8, int N, int K, cudaStream_t st) {
  if (N % 32 || K % 64) die("quant_bf16_l2_to_fp8_l1: N=%d K=%d", N, K);
  const unsigned blocks = (unsigned)(((size_t)(N / 32) * (K / 32) + 7) / 8);
  k_quant_bf16_l2_to_fp8_l1<<<blocks, 256, 0, st>>>(W16, W8, S8, N, K);
  CUDA_CHECK(cudaGetLastError());
}

void gemv_mxf4(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
               __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M < 1 || M > kMaxRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 64 || N % rows_cta)
    die("gemv_mxf4: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * rows_cta * 4;
  switch (cfg.mt) {
    case 1:
      launch_pdl(hi ? k_gemv_mxf4<1, false, true, false> : k_gemv_mxf4<1, false, false, false>, dim3(N / rows_cta),
                 dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk,
                 NormIn{});
      break;
    case 2:
      launch_pdl(hi ? k_gemv_mxf4<2, false, true, false> : k_gemv_mxf4<2, false, false, false>, dim3(N / rows_cta),
                 dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, 0, y, nullptr, nullptr, cfg.wn, cfg.wk,
                 NormIn{});
      break;
    default: die("gemv_mxf4: mt=%d", cfg.mt);
  }
}

// Wave 4C Evolved Pareto Winner (WQB4_NORM G05, 0-bit diff, REG:72 STACK:0):
// Persistent 3*SMs CTA grid (144 CTAs on GB10) computes rmsnorm_rows_mxf4 ONCE per CTA and reuses sxq/sxs
// across multiple N-tiles with KU=2 double-buffering + L2::evict_first weight loads (-2.2 us/layer at R=8).
__global__ void __launch_bounds__(512) k_gemv_mxf4_norm_p(
    int M, const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4, int N, int K,
    __nv_bfloat16* __restrict__ yb, int wn, int wk, NormIn nin) {
  constexpr int RB = kLowRows, kU = 2;
  extern __shared__ float red[];  // [wk][RB][rows_cta] (>= 256+RB), then sxq[M][K+32] + sxs[M][K/32]
  const int rows_cta = wn * 16;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, odd = (lane & 1) != 0;
  const bool slive = !odd && live;
  const uint64_t pol = l2_policy_ef();

  uint8_t* const sxq = reinterpret_cast<uint8_t*>(red + max(wk * RB * rows_cta, 256 + RB));
  uint8_t* const sxs = sxq + (size_t)M * (K + 32);
  const int ldx = K + 32;
  const uint8_t* arow = sxq + (size_t)(live ? g : 0) * ldx + 8 * t;
  const uint8_t* srowa = sxs + (size_t)(slive ? g : 0) * KB;
  const int ntiles = N / rows_cta;

  uint4 ba[kU], bb[kU];
  uint32_t sa[kU], sb[kU];
  auto load = [&](const uint8_t* wr, const uint8_t* sr, uint4 (&b)[kU], uint32_t (&s)[kU], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u)
      if (p + u < p1) {
        b[u] = ldg_stream128_ef(wr + (size_t)(p + u) * 512, pol);
        s[u] = __ldg(reinterpret_cast<const uint32_t*>(sr + (size_t)(p + u) * 32));
      }
  };
  auto comp = [&](float (&c)[2][4], const uint4 (&b)[kU], const uint32_t (&s)[kU], int p) {
#pragma unroll
    for (int u = 0; u < kU; ++u) {
      if (p + u >= p1) break;
      const int kb0 = 2 * (p + u), kb1 = kb0 + 1;
      const uint2 a0 = live ? *reinterpret_cast<const uint2*>(arow + kb0 * 32) : make_uint2(0, 0);
      const uint2 a1 = live ? *reinterpret_cast<const uint2*>(arow + kb1 * 32) : make_uint2(0, 0);
      const uint32_t sfa16 = slive ? (uint32_t)*reinterpret_cast<const uint16_t*>(srowa + kb0) : 0x7F7Fu;
      const uint4 w = b[u];
      const uint32_t sc = s[u];
      mma_e4m3_e2m1_ab<0, 0>(c[0], a0.x, 0u, a0.y, 0u, e2m1x4_lo(w.x), e2m1x4_hi(w.x), sfa16, sc);
      mma_e4m3_e2m1_ab<1, 1>(c[0], a1.x, 0u, a1.y, 0u, e2m1x4_lo(w.y), e2m1x4_hi(w.y), sfa16, sc);
      mma_e4m3_e2m1_ab<0, 2>(c[1], a0.x, 0u, a0.y, 0u, e2m1x4_lo(w.z), e2m1x4_hi(w.z), sfa16, sc);
      mma_e4m3_e2m1_ab<1, 3>(c[1], a1.x, 0u, a1.y, 0u, e2m1x4_lo(w.w), e2m1x4_hi(w.w), sfa16, sc);
    }
  };

  if ((int)blockIdx.x < ntiles) {
    const int n0 = (int)blockIdx.x * rows_cta + wi_n * 16;
    const uint8_t* w0 = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
    const uint8_t* s0 = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
    load(w0, s0, ba, sa, p0);
  }
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows_mxf4<RB>(nin.x, nin.w, M, K, nin.eps, red, sxq, ldx, sxs, nin.q, nin.qs);
  __syncthreads();

  for (int tl = (int)blockIdx.x; tl < ntiles; tl += (int)gridDim.x) {
    const int n_cta = tl * rows_cta, n0 = n_cta + wi_n * 16;
    const uint8_t* wr = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
    const uint8_t* sr = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
    if (tl != (int)blockIdx.x) load(wr, sr, ba, sa, p0);
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    for (int p = p0; p < p1; p += 2 * kU) {
      if (p + kU < p1) load(wr, sr, bb, sb, p + kU);
      comp(c, ba, sa, p);
      if (p + kU >= p1) break;
      if (p + 2 * kU < p1) load(wr, sr, ba, sa, p + 2 * kU);
      comp(c, bb, sb, p + kU);
    }
    if (tl != (int)blockIdx.x) __syncthreads();
    if (live) {
      const int r = wi_n * 16 + 2 * t;
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[0][0], c[0][1]);
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r + 8]) = make_float2(c[1][0], c[1][1]);
    }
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
      *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
    }
  }
}

template <int MT>
void launch_mxf4_norm(const NormIn& nin, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                      __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * MT;
  const int ntiles = N / rows_cta;
  const size_t smem = (size_t)std::max(cfg.wk * kLowRows * rows_cta, 256 + kLowRows) * sizeof(float) +
                      (size_t)M * (K + 32 + K / 32);
  if constexpr (MT == 1) {
    const int pgrid = 3 * sm_count_fp4();
    if (ntiles > pgrid) {
      static size_t attr_p = 48 * 1024;
      if (smem > attr_p) {
        CUDA_CHECK(cudaFuncSetAttribute(k_gemv_mxf4_norm_p, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr_p = smem;
      }
      launch_pdl(k_gemv_mxf4_norm_p, dim3(pgrid), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl, M, W4, S4, N, K, y,
                 cfg.wn, cfg.wk, nin);
      return;
    }
  }
  static size_t attr = 48 * 1024;
  if (smem > attr) {
    CUDA_CHECK(cudaFuncSetAttribute(k_gemv_mxf4<MT, false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = smem;
  }
  launch_pdl(k_gemv_mxf4<MT, false, false, true>, dim3(ntiles), dim3(32 * cfg.wn * cfg.wk), smem, st, cfg.pdl,
             (const uint8_t*)nullptr, (const uint8_t*)nullptr, M, W4, S4, N, K, 0, y, (uint8_t*)nullptr,
             (uint8_t*)nullptr, cfg.wn, cfg.wk, nin);
}

void gemv_mxf4_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const uint8_t* W4,
                    const uint8_t* S4, int N, int K, __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st, uint8_t* q_out,
                    uint8_t* qs_out) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M < 1 || M > kLowRows || cfg.wn < 1 || cfg.wk < 1 || cfg.wn * cfg.wk > 16 || K % 256 || N % rows_cta)
    die("gemv_mxf4_norm: M=%d N=%d K=%d mt=%d wn=%d wk=%d", M, N, K, cfg.mt, cfg.wn, cfg.wk);
  const NormIn nin{x, norm_w, eps, nullptr, q_out, qs_out};
  switch (cfg.mt) {
    case 1: launch_mxf4_norm<1>(nin, M, W4, S4, N, K, y, cfg, st); break;
    case 2: launch_mxf4_norm<2>(nin, M, W4, S4, N, K, y, cfg, st); break;
    default: die("gemv_mxf4_norm: mt=%d", cfg.mt);
  }
}

void gemv_mxf4_woa(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                   int group_rows, uint8_t* oq, uint8_t* os, GemvCfg cfg, cudaStream_t st) {
  const int rows_cta = cfg.wn * 16 * cfg.mt;
  if (M < 1 || M > kMaxRows || cfg.mt != 1 || rows_cta != 32 || cfg.wn * cfg.wk > 16 || K % 64 || N % 32 || group_rows % 32)
    die("gemv_mxf4_woa: M=%d N=%d K=%d gr=%d mt=%d wn=%d wk=%d", M, N, K, group_rows, cfg.mt, cfg.wn, cfg.wk);
  const bool hi = M > kLowRows;
  const size_t smem = (size_t)cfg.wk * (hi ? kMaxRows : kLowRows) * 32 * 4;
  launch_pdl(hi ? k_gemv_mxf4<1, true, true, false> : k_gemv_mxf4<1, true, false, false>, dim3(N / 32), dim3(32 * cfg.wn * cfg.wk),
             smem, st, cfg.pdl, xq, xs, M, W4, S4, N, K, group_rows, nullptr, oq, os, cfg.wn, cfg.wk, NormIn{});
}


namespace {

// Wave 5B: Blackwell 488-TFLOPS MXFP4 x MXFP4 prefill GEMM (BM=64, BN=128, 4 warps, 3 CTAs/SM, REG:140 STACK:0, L2-cached W4).
__global__ void __launch_bounds__(128, 3) k_gemm_mxf4_k64_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, __nv_bfloat16* __restrict__ yb) {
  constexpr int kStages = 2;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 128 + 32 * warp;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, KB = K / 32, ldx = K / 2;

  const uint8_t* w0row = W4 + ((size_t)(n0 / 16 + 0) * P * 32 + lane) * 16;
  const uint8_t* s0row = S4 + ((size_t)(n0 / 16 + 0) * P * 8 + g) * 4;
  const uint8_t* w1row = W4 + ((size_t)(n0 / 16 + 1) * P * 32 + lane) * 16;
  const uint8_t* s1row = S4 + ((size_t)(n0 / 16 + 1) * P * 8 + g) * 4;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq4 + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs4 + (size_t)gr * KB + 2 * p + blk) : 127u;
  };

  uint4 wa0, wa1, wb0, wb1;
  uint32_t sa0, sa1, sb0, sb1;
  auto load_w = [&](int p, uint4& w0, uint32_t& s0, uint4& w1, uint32_t& s1) {
    w0 = __ldg(reinterpret_cast<const uint4*>(w0row + (size_t)p * 512));
    s0 = __ldg(reinterpret_cast<const uint32_t*>(s0row + (size_t)p * 32));
    w1 = __ldg(reinterpret_cast<const uint4*>(w1row + (size_t)p * 512));
    s1 = __ldg(reinterpret_cast<const uint32_t*>(s1row + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, wa0, sa0, wa1, sa1);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, wb0, sb0, wb1, sb1);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf00 = sa0 & 0xFFFFu, sf01 = sa0 >> 16;
    const uint32_t sf10 = sa1 & 0xFFFFu, sf11 = sa1 >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(acc[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa0.x, wa0.y, sfa[mi], sf00);
        mma_mxf4_k64(acc[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa0.z, wa0.w, sfa[mi], sf01);
        mma_mxf4_k64(acc[mi][2], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa1.x, wa1.y, sfa[mi], sf10);
        mma_mxf4_k64(acc[mi][3], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa1.z, wa1.w, sfa[mi], sf11);
      }
    }
    wa0 = wb0; sa0 = sb0; wa1 = wb1; sa1 = sb1;
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r0 = m0 + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = n0 + 8 * j + 2 * t;
      if (r0 < M)
        *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)r0 * N + c0) =
            __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      if (r1 < M)
        *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)r1 * N + c0) =
            __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
}

}  // namespace

__device__ __forceinline__ void epi_quant_fp4_64x64(__nv_bfloat16* sC, int tid, int lane, int m0, int M, int n_cta,
                                                    int N, uint8_t* oq4, uint8_t* os4) {
  constexpr int LDC = 72;  // 64 + 8 bf16 = 144 B (16B aligned, bank-conflict free)
  const int sub = lane & 3;
#pragma unroll
  for (int u0 = 0; u0 < 128; u0 += 32) {
    const int u = u0 + (tid >> 2), r = u >> 1, jb = u & 1, row = m0 + r, c = 32 * jb + 8 * sub;
    const uint4 pk = *reinterpret_cast<const uint4*>(&sC[r * LDC + c]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.w));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t ex = act_scale_byte_fp4(amax);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t b0 = e2m1x2_pack(f0.x * inv, f0.y * inv);
    const uint32_t b1 = e2m1x2_pack(f1.x * inv, f1.y * inv);
    const uint32_t b2 = e2m1x2_pack(f2.x * inv, f2.y * inv);
    const uint32_t b3 = e2m1x2_pack(f3.x * inv, f3.y * inv);
    if (row < M) {
      *reinterpret_cast<uint32_t*>(oq4 + (size_t)row * (N / 2) + (n_cta / 2) + 16 * jb + 4 * sub) =
          b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      if (sub == 0) os4[(size_t)row * (N / 32) + (n_cta / 32) + jb] = (uint8_t)ex;
    }
  }
}

// Wave 6A: 488-TFLOPS MXFP4 block-diagonal wo_a (BM=64, BN=64, 4 warps, 4 CTAs/SM) -> MXFP4 oq4/os4.
__global__ void __launch_bounds__(128, 4) k_gemm_mxf4_woa_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, int group_rows, uint8_t* __restrict__ oq4, uint8_t* __restrict__ os4) {
  constexpr int kStages = 2, LDC = 72;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n_cta = blockIdx.y * 64;
  const int n0 = n_cta + 16 * warp;
  const int grp = n_cta / group_rows;
  const int ngrp = N / group_rows;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, ldx = ngrp * (K / 2), lds = ngrp * (K / 32);
  const uint8_t* xq_g = xq4 + (size_t)grp * (K / 2);
  const uint8_t* xs_g = xs4 + (size_t)grp * (K / 32);

  const uint8_t* wrow = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* srow = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;

  float acc[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq_g + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs_g + (size_t)gr * lds + 2 * p + blk) : 127u;
  };

  uint4 wa, wb;
  uint32_t sa, sb;
  auto load_w = [&](int p, uint4& w, uint32_t& s) {
    w = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)p * 512));
    s = __ldg(reinterpret_cast<const uint32_t*>(srow + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, wa, sa);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, wb, sb);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf0 = sa & 0xFFFFu, sf1 = sa >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(acc[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.x, wa.y, sfa[mi], sf0);
        mma_mxf4_k64(acc[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.z, wa.w, sfa[mi], sf1);
      }
    }
    wa = wb; sa = sb;
    __syncthreads();
  }

  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 16 * warp + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();
  epi_quant_fp4_64x64(sC, tid, lane, m0, M, n_cta, N, oq4, os4);
}

// Wave 6A: 488-TFLOPS MXFP4 fused SwiGLU (BM=64, BN=64, 4 warps, 3 CTAs/SM) -> MXFP4 hq4/hs4.
__global__ void __launch_bounds__(128, 3) k_gemm_mxf4_swiglu_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    int N, int K, uint8_t* __restrict__ hq4, uint8_t* __restrict__ hs4) {
  constexpr int kStages = 2, LDC = 72;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n_cta = blockIdx.y * 64;
  const int n0 = n_cta + 16 * warp;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, KB = K / 32, ldx = K / 2;

  const uint8_t* w1row = W1 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* s1row = S1 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
  const uint8_t* w3row = W3 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* s3row = S3 + ((size_t)(n0 / 16) * P * 8 + g) * 4;

  float a1[4][2][4], a3[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      a1[mi][j][0] = a1[mi][j][1] = a1[mi][j][2] = a1[mi][j][3] = 0.f;
      a3[mi][j][0] = a3[mi][j][1] = a3[mi][j][2] = a3[mi][j][3] = 0.f;
    }

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq4 + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs4 + (size_t)gr * KB + 2 * p + blk) : 127u;
  };

  uint4 w1a, w3a, w1b, w3b;
  uint32_t s1a, s3a, s1b, s3b;
  auto load_w = [&](int p, uint4& w1, uint32_t& s1, uint4& w3, uint32_t& s3) {
    w1 = __ldg(reinterpret_cast<const uint4*>(w1row + (size_t)p * 512));
    s1 = __ldg(reinterpret_cast<const uint32_t*>(s1row + (size_t)p * 32));
    w3 = __ldg(reinterpret_cast<const uint4*>(w3row + (size_t)p * 512));
    s3 = __ldg(reinterpret_cast<const uint32_t*>(s3row + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, w1a, s1a, w3a, s3a);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, w1b, s1b, w3b, s3b);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf10 = s1a & 0xFFFFu, sf11 = s1a >> 16;
    const uint32_t sf30 = s3a & 0xFFFFu, sf31 = s3a >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(a1[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w1a.x, w1a.y, sfa[mi], sf10);
        mma_mxf4_k64(a1[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w1a.z, w1a.w, sfa[mi], sf11);
        mma_mxf4_k64(a3[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w3a.x, w3a.y, sfa[mi], sf30);
        mma_mxf4_k64(a3[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], w3a.z, w3a.w, sfa[mi], sf31);
      }
    }
    w1a = w1b; s1a = s1b; w3a = w3b; s3a = s3b;
    __syncthreads();
  }

  auto swiglu = [](float gt, float up) { up = fminf(fmaxf(up, -10.f), 10.f); gt = fminf(gt, 10.f); return gt / (1.f + __expf(-gt)) * up; };
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 16 * warp + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][0], a3[mi][j][0]), swiglu(a1[mi][j][1], a3[mi][j][1]));
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][2], a3[mi][j][2]), swiglu(a1[mi][j][3], a3[mi][j][3]));
    }
  }
  __syncthreads();
  epi_quant_fp4_64x64(sC, tid, lane, m0, M, n_cta, N, hq4, hs4);
}

// Wave 11C: Blackwell 488-TFLOPS MXFP4 x MXFP4 FP32-output GEMM (BM=64, BN=64, 4 warps, 4 CTAs/SM, N%64==0)
// for 100%-output-lossless DSpark batch vocab head (N=32320, K=5120, 82.7 MB vs 165.4 MB FP8).
__global__ void __launch_bounds__(128, 4) k_gemm_mxf4_k64_f32_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, float* __restrict__ yf) {
  constexpr int kStages = 2;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sS0 = smem + kStages * 2048;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int m0 = blockIdx.x * 64;
  const int n0 = blockIdx.y * 64 + 16 * warp;
  const int mt = min(4, (M - m0 + 15) / 16);
  const int P = K / 64, KB = K / 32, ldx = K / 2;

  const uint8_t* wrow = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* srow = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;

  float acc[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  auto load_a = [&](int buf, int p) {
    const int r = tid >> 1, blk = tid & 1;
    const int gr = m0 + r;
    const uint8_t* src = xq4 + (size_t)(gr < M ? gr : 0) * ldx + p * 32 + blk * 16;
    const uint32_t dst = sA_base + buf * 2048u + r * 32 + blk * 16;
    const int sz = gr < M ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(sz) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    sS0[buf * 128 + tid] = (gr < M) ? __ldg(xs4 + (size_t)gr * KB + 2 * p + blk) : 127u;
  };

  uint4 wa, wb;
  uint32_t sa, sb;
  auto load_w = [&](int p, uint4& w, uint32_t& s) {
    w = __ldg(reinterpret_cast<const uint4*>(wrow + (size_t)p * 512));
    s = __ldg(reinterpret_cast<const uint32_t*>(srow + (size_t)p * 32));
  };

  pdl_launch_dependents();
  pdl_wait();

  load_a(0, 0);
  load_w(0, wa, sa);
  for (int p = 0; p < P; ++p) {
    const int buf = p & 1;
    if (p + 1 < P) {
      load_a(buf ^ 1, p + 1);
      load_w(p + 1, wb, sb);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint8_t* A = sA0 + buf * 2048;
    const uint8_t* S = sS0 + buf * 128;
    uint32_t af[4][4], sfa[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 4 * t);
      af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 4 * t);
      af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * 32 + 16 + 4 * t);
      af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * 32 + 16 + 4 * t);
      const int ar = r0 + 8 * (lane & 1);
      sfa[mi] = (uint32_t)S[ar * 2 + 0] | ((uint32_t)S[ar * 2 + 1] << 8);
    }
    const uint32_t sf0 = sa & 0xFFFFu, sf1 = sa >> 16;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi < mt) {
        mma_mxf4_k64(acc[mi][0], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.x, wa.y, sfa[mi], sf0);
        mma_mxf4_k64(acc[mi][1], af[mi][0], af[mi][1], af[mi][2], af[mi][3], wa.z, wa.w, sfa[mi], sf1);
      }
    }
    wa = wb; sa = sb;
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r0 = m0 + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = n0 + 8 * j + 2 * t;
      if (r0 < M)
        *reinterpret_cast<float2*>(yf + (size_t)r0 * N + c0) = make_float2(acc[mi][j][0], acc[mi][j][1]);
      if (r1 < M)
        *reinterpret_cast<float2*>(yf + (size_t)r1 * N + c0) = make_float2(acc[mi][j][2], acc[mi][j][3]);
    }
  }
}

// Wave 11D: 256-thread coalesced MXFP4 epilogue for 64 rows x BN cols (BN = 64 or 128) in sC[64][BN+8].
template <int BN>
__device__ __forceinline__ void epi_quant_fp4_64xN_256(const __nv_bfloat16* sC, int tid, int m0_half, int M,
                                                       int n_cta, int N, uint8_t* oq4, uint8_t* os4) {
  constexpr int LDC = BN + 8;
  constexpr int NBLK = BN / 32;  // 2 or 4 blocks of 32 per row
  const int r = tid >> 2, sub = tid & 3;  // 64 quads = 1 quad per row!
  const int row = m0_half + r;
#pragma unroll
  for (int jb = 0; jb < NBLK; ++jb) {
    const int c = 32 * jb + 8 * sub;
    const uint4 pk = *reinterpret_cast<const uint4*>(&sC[r * LDC + c]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pk.w));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t ex = act_scale_byte_fp4(amax);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t b0 = e2m1x2_pack(f0.x * inv, f0.y * inv);
    const uint32_t b1 = e2m1x2_pack(f1.x * inv, f1.y * inv);
    const uint32_t b2 = e2m1x2_pack(f2.x * inv, f2.y * inv);
    const uint32_t b3 = e2m1x2_pack(f3.x * inv, f3.y * inv);
    if (row < M) {
      *reinterpret_cast<uint32_t*>(oq4 + (size_t)row * (N / 2) + (n_cta / 2) + 16 * jb + 4 * sub) =
          b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      if (sub == 0) os4[(size_t)row * (N / 32) + (n_cta / 32) + jb] = (uint8_t)ex;
    }
  }
}

// Wave 13 V2b: 2-stage BK=128 SMEM A+B (34816 B -> 2 CTAs/SM) + LDSM.16.M88.4 + async sSA/sSB + L2 4-N swizzle + 1-sync epilogue.
// Cuts W4 L2 traffic 2x (shared across both M-warps in SMEM), removes all K-loop WARPSYNC/BRA/PLOP3, 100% bit-exact.
__device__ __forceinline__ void ldmatrix_x4_mxf4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                                 uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}

__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_k128_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, __nv_bfloat16* __restrict__ yb) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B (2 CTAs/SM)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  const int b_tile = n_cta / 16 + warp;
  const uint8_t* wp = W4 + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512) : "memory");
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s) : "memory");
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  constexpr int LDC = 136;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 32 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + 256 * it, r = idx >> 4, c8 = idx & 15;
    if (m0 + r < M)
      *reinterpret_cast<uint4*>(yb + (size_t)(m0 + r) * N + n_cta + 8 * c8) =
          *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
  }
}

// Wave 13 V2b: 2-stage BK=128 SMEM A+B block-diagonal wo_a -> MXFP4 oq4/os4 (34816 B, 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_woa_128_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, int group_rows, uint8_t* __restrict__ oq4, uint8_t* __restrict__ os4) {
  constexpr int LDC = 136;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;
  uint8_t* sB0 = smem + 16384;
  uint8_t* sSA = smem + 32768;
  uint8_t* sSB = smem + 33792;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int grp = n_cta / group_rows;
  const int ngrp = N / group_rows;
  const int P = K / 64, P2 = K / 128, ldx = ngrp * (K / 2), lds = ngrp * (K / 32);
  const uint8_t* xq_g = xq4 + (size_t)grp * (K / 2);
  const uint8_t* xs_g = xs4 + (size_t)grp * (K / 32);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq_g + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq_g + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs_g + (size_t)(sz_s ? gr_s : 0) * lds;

  const int b_tile = n_cta / 16 + warp;
  const uint8_t* wp = W4 + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512) : "memory");
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s) : "memory");
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = 32 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) = __floats2bfloat162_rn(acc[mi][j][2], acc[mi][j][3]);
    }
  }
  __syncthreads();
  epi_quant_fp4_64xN_256<128>(sC, tid, m0, M, n_cta, N, oq4, os4);
  epi_quant_fp4_64xN_256<128>(sC + 64 * LDC, tid, m0 + 64, M, n_cta, N, oq4, os4);
}

// Wave 13 V2b: 2-stage BK=128 SMEM A+(W1,W3) fused SwiGLU -> MXFP4 hq4/hs4 (34816 B, 2 CTAs/SM).
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_swiglu_128_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W1, const uint8_t* __restrict__ S1,
    const uint8_t* __restrict__ W3, const uint8_t* __restrict__ S3,
    int N, int K, uint8_t* __restrict__ hq4, uint8_t* __restrict__ hs4) {
  constexpr int LDC = 72;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B (warps 0..3: W1[0..3], warps 4..7: W3[0..3])
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 64;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float a1[4][2][4], a3[4][2][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      a1[mi][j][0] = a1[mi][j][1] = a1[mi][j][2] = a1[mi][j][3] = 0.f;
      a3[mi][j][0] = a3[mi][j][1] = a3[mi][j][2] = a3[mi][j][3] = 0.f;
    }

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  // Warps 0..3 load W1 tiles 0..3 into sB[buf][u][0..3]; warps 4..7 load W3 tiles 0..3 into sB[buf][u][4..7]
  const int b_tile = n_cta / 16 + wn;
  const uint8_t* wp = (wm == 0 ? W1 : W3) + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = (wm == 0 ? S1 : S3) + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512) : "memory");
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s) : "memory");
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int w1_rd_off = (wn * 32 + lane) * 16;
  const int w3_rd_off = ((4 + wn) * 32 + lane) * 16;
  const int s1_rd_off = (wn * 8 + g) * 4;
  const int s3_rd_off = ((4 + wn) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + w1_rd_off);
      const uint4 w3 = *reinterpret_cast<const uint4*>(B + u * 4096 + w3_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + s1_rd_off);
      const uint32_t s3 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + s3_rd_off);
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t sf30 = s3 & 0xFFFFu, sf31 = s3 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(a1[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(a1[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
        mma_mxf4_k64(a3[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w3.x, w3.y, sfa, sf30);
        mma_mxf4_k64(a3[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w3.z, w3.w, sfa, sf31);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

  auto swiglu = [](float gt, float up) { up = fminf(fmaxf(up, -10.f), 10.f); gt = fminf(gt, 10.f); return gt / (1.f + __expf(-gt)) * up; };
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c0 = 16 * wn + 8 * j + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&sC[r0 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][0], a3[mi][j][0]), swiglu(a1[mi][j][1], a3[mi][j][1]));
      *reinterpret_cast<__nv_bfloat162*>(&sC[r1 * LDC + c0]) =
          __floats2bfloat162_rn(swiglu(a1[mi][j][2], a3[mi][j][2]), swiglu(a1[mi][j][3], a3[mi][j][3]));
    }
  }
  __syncthreads();
  epi_quant_fp4_64xN_256<64>(sC, tid, m0, M, n_cta, N, hq4, hs4);
  epi_quant_fp4_64xN_256<64>(sC + 64 * LDC, tid, m0 + 64, M, n_cta, N, hq4, hs4);
}

void gemm_mxf4_k64_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                     __nv_bfloat16* y, cudaStream_t st) {
  if (M < 1 || N % 128 || K % 64) die("gemm_mxf4_k64_p: M=%d N=%d K=%d", M, N, K);
  if (M >= 128 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_k128_p, dim3((M + 127) / 128, N / 128), dim3(256), 34816, st, true, xq4, xs4, M, W4, S4, N,
               K, y);
  else
    launch_pdl(k_gemm_mxf4_k64_p, dim3((M + 63) / 64, N / 128), dim3(128), 4352, st, true, xq4, xs4, M, W4, S4, N, K,
               y);
}

// Wave 4C: 2-stage BK=128 SMEM A+B FP32-out MXFP4xMXFP4 GEMM (34816 B, 2 CTAs/SM, LDSM.x4, 4-N L2 swizzle)
// Safe for all N%64==0 (including kVocabRank=32320 where N%128==64) for DSpark w_.head4_l3 batch vocab head.
__global__ void __launch_bounds__(256, 2) k_gemm_mxf4_k128_f32_p(
    const uint8_t* __restrict__ xq4, const uint8_t* __restrict__ xs4, int M,
    const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
    int N, int K, float* __restrict__ yf) {
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* sA0 = smem;              // 2 * 8192 = 16384 B
  uint8_t* sB0 = smem + 16384;      // 2 * 8192 = 16384 B
  uint8_t* sSA = smem + 32768;      // 2 * 512  = 1024 B
  uint8_t* sSB = smem + 33792;      // 2 * 512  = 1024 B  -> 34816 B (2 CTAs/SM)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;

  constexpr int kGroupN = 4;
  const int n_tiles = gridDim.y, m_tiles = gridDim.x;
  const int flat = blockIdx.y * m_tiles + blockIdx.x;
  const int grp_sz = kGroupN * m_tiles;
  const int grp_id = flat / grp_sz;
  const int grp_n0 = grp_id * kGroupN;
  const int gn = min(kGroupN, n_tiles - grp_n0);
  const int rem = flat - grp_id * grp_sz;
  const int bm = rem / gn;
  const int bn = grp_n0 + (rem % gn);

  const int m0 = bm * 128;
  const int n_cta = bn * 128;
  const int P = K / 64, P2 = K / 128, KB = K / 32, ldx = K / 2;

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA0));
  const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB0));
  const uint32_t sSA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSA));
  const uint32_t sSB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sSB));

  const int r0_c = tid >> 2, c16_0 = tid & 3;
  const int r1_c = (tid + 256) >> 2, c16_1 = (tid + 256) & 3;
  const int gr0 = m0 + r0_c, gr1 = m0 + r1_c;
  const int sz0 = gr0 < M ? 16 : 0, sz1 = gr1 < M ? 16 : 0;
  const uint8_t* src0 = xq4 + (size_t)(gr0 < M ? gr0 : 0) * ldx + c16_0 * 16;
  const uint8_t* src1 = xq4 + (size_t)(gr1 < M ? gr1 : 0) * ldx + c16_1 * 16;
  const uint32_t dst0_off = (uint32_t)(r0_c * 64 + 16 * (c16_0 ^ (r0_c & 3)));
  const uint32_t dst1_off = (uint32_t)(r1_c * 64 + 16 * (c16_1 ^ (r1_c & 3)));
  const int gr_s = m0 + tid;
  const int sz_s = (tid < 128 && gr_s < M) ? 4 : 0;
  const uint8_t* xs_p = xs4 + (size_t)(sz_s ? gr_s : 0) * KB;

  // Clamp b_tile for final half-tile when N % 128 == 64 (e.g. N = 32320) -> 0 OOB global reads
  const int max_btile = N / 16 - 1;
  const int b_tile = min(n_cta / 16 + warp, max_btile);
  const uint8_t* wp = W4 + ((size_t)b_tile * P * 32 + lane) * 16;
  const uint8_t* sp = S4 + ((size_t)b_tile * P * 8 + g) * 4;
  const uint32_t sb_u0_off = (uint32_t)((warp * 32 + lane) * 16);
  const uint32_t sb_u1_off = sb_u0_off + 4096u;
  const uint32_t ssb_u0_off = (uint32_t)((warp * 8 + g) * 4);
  const uint32_t ssb_u1_off = ssb_u0_off + 256u;

  auto load_ab = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint32_t bB = sB_base + (uint32_t)buf * 8192u;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst0_off), "l"(src0), "r"(sz0) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(bA + dst1_off), "l"(src1), "r"(sz1) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u0_off), "l"(wp) : "memory");
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(bB + sb_u1_off), "l"(wp + 512) : "memory");
    if (tid < 128)
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(sSA_base + (uint32_t)buf * 512u + (uint32_t)(tid * 4)), "l"(xs_p), "r"(sz_s) : "memory");
    if (t == 0) {
      const uint32_t bSB = sSB_base + (uint32_t)buf * 512u;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u0_off), "l"(sp) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(bSB + ssb_u1_off), "l"(sp + 32) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    src0 += 64; src1 += 64; xs_p += 4;
    wp += 1024; sp += 64;
  };

  const int lm_r = wm * 64 + (lane & 15);
  const int lm_c = (lane >> 4) & 1;
  const uint32_t lm_u0_off = (uint32_t)(lm_r * 64 + 16 * ((0 + lm_c) ^ (lm_r & 3)));
  const uint32_t lm_u1_off = (uint32_t)(lm_r * 64 + 16 * ((2 + lm_c) ^ (lm_r & 3)));
  const int sc_r0 = wm * 64 + g + 8 * (lane & 1);
  const int b0_rd_off = ((2 * wn + 0) * 32 + lane) * 16;
  const int b1_rd_off = ((2 * wn + 1) * 32 + lane) * 16;
  const int sb0_rd_off = ((2 * wn + 0) * 8 + g) * 4;
  const int sb1_rd_off = ((2 * wn + 1) * 8 + g) * 4;

  auto compute_buf = [&](int buf) {
    const uint32_t bA = sA_base + (uint32_t)buf * 8192u;
    const uint8_t* B = sB0 + buf * 8192;
    const uint8_t* SA = sSA + buf * 512;
    const uint8_t* SB = sSB + buf * 512;
    uint32_t sc4[4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
      sc4[mi] = *reinterpret_cast<const uint32_t*>(SA + (sc_r0 + mi * 16) * 4);

#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const uint4 w0 = *reinterpret_cast<const uint4*>(B + u * 4096 + b0_rd_off);
      const uint4 w1 = *reinterpret_cast<const uint4*>(B + u * 4096 + b1_rd_off);
      const uint32_t s0 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb0_rd_off);
      const uint32_t s1 = *reinterpret_cast<const uint32_t*>(SB + u * 256 + sb1_rd_off);
      const uint32_t sf00 = s0 & 0xFFFFu, sf01 = s0 >> 16;
      const uint32_t sf10 = s1 & 0xFFFFu, sf11 = s1 >> 16;
      const uint32_t base_a = bA + (u == 0 ? lm_u0_off : lm_u1_off);
      uint32_t af[2][4];
      ldmatrix_x4_mxf4(af[0][0], af[0][1], af[0][2], af[0][3], base_a);
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi < 3)
          ldmatrix_x4_mxf4(af[(mi + 1) & 1][0], af[(mi + 1) & 1][1], af[(mi + 1) & 1][2], af[(mi + 1) & 1][3],
                           base_a + (uint32_t)((mi + 1) * 1024));
        const int cur = mi & 1;
        const uint32_t sfa = (u == 0) ? (sc4[mi] & 0xFFFFu) : (sc4[mi] >> 16);
        mma_mxf4_k64(acc[mi][0], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.x, w0.y, sfa, sf00);
        mma_mxf4_k64(acc[mi][1], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w0.z, w0.w, sfa, sf01);
        mma_mxf4_k64(acc[mi][2], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.x, w1.y, sfa, sf10);
        mma_mxf4_k64(acc[mi][3], af[cur][0], af[cur][1], af[cur][2], af[cur][3], w1.z, w1.w, sfa, sf11);
      }
    }
  };

  pdl_launch_dependents();
  pdl_wait();

  load_ab(0);
  for (int p2 = 0; p2 < P2 - 1; ++p2) {
    const int cur = p2 & 1;
    load_ab(cur ^ 1);
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    __syncthreads();
    compute_buf(cur);
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  __syncthreads();
  compute_buf((P2 - 1) & 1);

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int r0 = m0 + 64 * wm + 16 * mi + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = n_cta + 32 * wn + 8 * j + 2 * t;
      if (c0 < N) {
        if (r0 < M)
          *reinterpret_cast<float2*>(yf + (size_t)r0 * N + c0) = make_float2(acc[mi][j][0], acc[mi][j][1]);
        if (r1 < M)
          *reinterpret_cast<float2*>(yf + (size_t)r1 * N + c0) = make_float2(acc[mi][j][2], acc[mi][j][3]);
      }
    }
  }
}

void gemm_mxf4_k64_f32_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N,
                         int K, float* yf, cudaStream_t st) {
  if (M < 1 || N % 64 || K % 64) die("gemm_mxf4_k64_f32_p: M=%d N=%d K=%d", M, N, K);
  if (M >= 65 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_k128_f32_p, dim3((M + 127) / 128, (N + 127) / 128), dim3(256), 34816, st, true, xq4, xs4,
               M, W4, S4, N, K, yf);
  else
    launch_pdl(k_gemm_mxf4_k64_f32_p, dim3((M + 63) / 64, N / 64), dim3(128), 4352, st, true, xq4, xs4, M, W4, S4, N, K,
               yf);
}

void gemm_mxf4_woa_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W4, const uint8_t* S4, int N, int K,
                     int group_rows, uint8_t* oq4, uint8_t* os4, cudaStream_t st) {
  if (M < 1 || N % 64 || K % 64 || group_rows % 64 || N % group_rows)
    die("gemm_mxf4_woa_p: M=%d N=%d K=%d gr=%d", M, N, K, group_rows);
  if (M >= 128 && N % 128 == 0 && group_rows % 128 == 0 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_woa_128_p, dim3((M + 127) / 128, N / 128), dim3(256), 34816, st, true, xq4, xs4, M, W4, S4,
               N, K, group_rows, oq4, os4);
  else
    launch_pdl(k_gemm_mxf4_woa_p, dim3((M + 63) / 64, N / 64), dim3(128), 64 * 72 * 2, st, true, xq4, xs4, M, W4, S4, N,
               K, group_rows, oq4, os4);
}

void gemm_mxf4_swiglu_p(const uint8_t* xq4, const uint8_t* xs4, int M, const uint8_t* W1, const uint8_t* S1,
                        const uint8_t* W3, const uint8_t* S3, int N, int K, uint8_t* hq4, uint8_t* hs4,
                        cudaStream_t st) {
  if (M < 1 || N % 64 || K % 64) die("gemm_mxf4_swiglu_p: M=%d N=%d K=%d", M, N, K);
  if (M >= 128 && K % 128 == 0 && K >= 256)
    launch_pdl(k_gemm_mxf4_swiglu_128_p, dim3((M + 127) / 128, N / 64), dim3(256), 34816, st, true, xq4, xs4, M, W1, S1,
               W3, S3, N, K, hq4, hs4);
  else
    launch_pdl(k_gemm_mxf4_swiglu_p, dim3((M + 63) / 64, N / 64), dim3(128), 64 * 72 * 2, st, true, xq4, xs4, M, W1, S1,
               W3, S3, N, K, hq4, hs4);
}

namespace {

// ---- Bit-exact MXFP8 x FP8X -> BF16 decode GEMV (0 bit diffs vs gemv_fp8 / gemv_fp8_norm) ----

struct Fp8xSegs {
  Fp8xSeg s[kMaxSegs];
  int row0[kMaxSegs + 1];
  int n;
};

struct Fp8xNormIn {
  const __nv_bfloat16 *x, *w;
  float eps;
  __nv_bfloat16* y;
  uint8_t *q, *qs;
};

template <int RB>
__device__ __forceinline__ void rmsnorm_rows_fp8_w5f(const __nv_bfloat16* __restrict__ x,
                                                     const __nv_bfloat16* __restrict__ w, int M, int K, float eps,
                                                     float* red, __nv_bfloat16* gy, uint8_t* sq, int ldq, uint8_t* ss,
                                                     uint8_t* gq, uint8_t* gqs) {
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

template <int MT, bool NORM, int RB>
__global__ void __launch_bounds__(512, (MT == 1 && !NORM && RB == kLowRows) ? 2 : 1)
    k_gemv_fp8x_bf16(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, Fp8xSegs segs, int K,
                     int wn, int wk, Fp8xNormIn nin) {
  extern __shared__ float red[];  // [wk][RB][rows_cta] (>= 256 + RB); NORM: then q [M][K + 32], s [M][K/32]
  constexpr bool kHi = RB > kLowRows;
  const int rows_cta = wn * 8 * MT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int r_cta = (int)blockIdx.x * rows_cta;
  int si = 0;
  while (si + 1 < segs.n && r_cta >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ X = segs.s[si].X;
  const uint8_t* __restrict__ S = segs.s[si].S;
  const int N = segs.s[si].N;
  const int n_cta = r_cta - segs.row0[si];
  const int n0 = n_cta + wi_n * 8 * MT;
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;

  const int red_n = max(wk * RB * rows_cta, 256 + RB), ldq = NORM ? K + 32 : K;
  uint8_t* sq = reinterpret_cast<uint8_t*>(red + red_n);
  uint8_t* ss = sq + (size_t)M * ldq;

  const Fp8xView xv = fp8x_view(X);
  const uint64_t pol = l2_policy_ef();

  size_t trow[MT];
  const uint8_t* srow[MT];
  float c[MT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
    int n = n0 + 8 * i;
    n = n < N ? n : 0;
    trow[i] = (size_t)(n / 8) * P;
    srow[i] = S + (size_t)(n / 32) * KB;
  }

  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && (g + 8 < M);
  const uint8_t* arow = (NORM ? sq : xq) + (size_t)(arow_live ? g : 0) * ldq + off;
  const uint8_t* srowa = (NORM ? ss : xs) + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;
  const uint8_t* arow2 = (NORM ? sq : xq) + (size_t)(arow_live2 ? g + 8 : 0) * ldq + off;
  const uint8_t* srowm = odd ? (NORM ? ss : xs) + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  const bool slive = odd ? arow_live2 : arow_live;

  Fp8xRaw ra[MT], rb[MT];
  auto load_step = [&](Fp8xRaw (&r)[MT], int p) {
#pragma unroll
    for (int i = 0; i < MT; ++i) r[i] = fp8x_load_raw(xv, trow[i] + (size_t)p, lane, pol);
  };
  auto prefetch_tails = [&](const Fp8xRaw (&r)[MT]) {
#pragma unroll
    for (int i = 0; i < MT; ++i) fp8x_prefetch_tail(xv, r[i].gd, r[i].tile_sub, lane);
  };
  auto comp_step = [&](const Fp8xRaw (&r)[MT], int p, bool has_next, const Fp8xRaw (&next_r)[MT]) {
    const int kb = 2 * p;
    uint2 a0 = make_uint2(0, 0), a1 = a0;
    uint2 d0 = make_uint2(0, 0), d1 = d0;
    uint32_t sfa16;
    if constexpr (!kHi) {
      if constexpr (NORM) {
        if (arow_live) {
          a0 = *reinterpret_cast<const uint2*>(arow + kb * 32);
          a1 = *reinterpret_cast<const uint2*>(arow + (kb + 1) * 32);
        }
        sfa16 = (odd || !arow_live) ? 0x7F7Fu : (uint32_t)*reinterpret_cast<const uint16_t*>(srowa + kb);
      } else {
        if (arow_live) {
          a0 = __ldg(reinterpret_cast<const uint2*>(arow + kb * 32));
          a1 = __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32));
        }
        sfa16 = (odd || !arow_live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srowa + kb));
      }
    } else {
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
    }
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb));
      const uint4 w = fp8x_decode(r[i], xv, lane);
      if (has_next) fp8x_prefetch_tail(xv, next_r[i].gd, next_r[i].tile_sub, lane);
      const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
      const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
      if constexpr (!kHi) {
        mma_e4m3_e4m3_b<0>(c[i], a0.x, 0u, a0.y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
        mma_e4m3_e4m3_b<1>(c[i], a1.x, 0u, a1.y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
      } else {
        mma_e4m3_e4m3_b<0>(c[i], a0.x, d0.x, a0.y, d0.y, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
        mma_e4m3_e4m3_b<1>(c[i], a1.x, d1.x, a1.y, d1.y, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
      }
    }
  };

  // Dual-weight register preload (pre2) before pdl_wait() (0-bit identical; inspired by https://github.com/blaesus/dsgx10).
  if (p0 < p1) load_step(ra, p0);
  if (p0 + 1 < p1) load_step(rb, p0 + 1);
  pdl_launch_dependents();
  pdl_wait();
  if constexpr (NORM) {
    rmsnorm_rows_fp8_w5f<RB>(nin.x, nin.w, M, K, nin.eps, red, nin.y, sq, ldq, ss, nin.q, nin.qs);
    __syncthreads();
  }
  if (p0 < p1) prefetch_tails(ra);
  for (int p = p0; p < p1; p += 2) {
    const bool has1 = p + 1 < p1;
    comp_step(ra, p, has1, rb);
    if (!has1) break;
    const bool has2 = p + 2 < p1;
    if (has2) load_step(ra, p + 2);
    comp_step(rb, p + 1, has2, ra);
    if (p + 3 < p1) load_step(rb, p + 3);
  }

#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int r = wi_n * 8 * MT + 8 * i + 2 * t;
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
      const float2 pv = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += pv.x;
      v1 += pv.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
  }
}

// High-occupancy 1xWK FP8H-P2144 GEMV (WN=1, WK=4/8, STACK:0 LOCAL:0, 288-314 eff GB/s on wob/wqb+ix!).
template <int WK, bool HI, bool DBUF>
__global__ void __launch_bounds__(WK * 32, (WK <= 4) ? (HI ? 5 : 6) : (HI ? 2 : 3))
    k_fp8h_1xwk(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs, int M, Fp8xSegs segs, int K) {
  constexpr int RB = HI ? kMaxRows : kLowRows;
  __shared__ float red[WK * RB * 8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const bool odd = (lane & 1) != 0, lo = t < 2;
  const int n_g = (int)blockIdx.x * 8;
  int si = 0;
  while (si + 1 < segs.n && n_g >= segs.row0[si + 1]) ++si;
  const uint8_t* __restrict__ X = segs.s[si].X;
  const uint8_t* __restrict__ S = segs.s[si].S;
  __nv_bfloat16* __restrict__ y = segs.s[si].y;
  const int N = segs.s[si].N;
  const int n = n_g - segs.row0[si];

  const Fp8xView xv = fp8x_view(X);
  const uint64_t pol = l2_policy_ef();
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * warp) / WK, p1 = (P * (warp + 1)) / WK;
  const size_t trow = (size_t)(n / 8) * (size_t)P;
  const uint8_t* srow = S + (size_t)(n / 32) * (size_t)KB;

  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool live0 = g < M, live1 = HI && (g + 8 < M);
  const uint8_t* arow0 = xq + (size_t)(live0 ? g : 0) * K + off;
  const uint8_t* arow1 = xq + (size_t)(live1 ? g + 8 : 0) * K + off;
  const uint8_t* srowa = xs + (size_t)(live0 ? g : 0) * KB;
  const uint8_t* srowm = odd ? (xs + (size_t)(live1 ? g + 8 : 0) * KB) : srowa;
  const bool slive = odd ? live1 : live0;

  float c[4] = {0.f, 0.f, 0.f, 0.f};

  auto do_comp = [&](const Fp8xRaw& r, int p, bool has_next, const Fp8xRaw& nr) {
    const int kb = 2 * p;
    uint2 a0 = make_uint2(0, 0), a1 = a0, d0 = a0, d1 = a0;
    if (live0) {
      a0 = __ldg(reinterpret_cast<const uint2*>(arow0 + kb * 32));
      a1 = __ldg(reinterpret_cast<const uint2*>(arow0 + (kb + 1) * 32));
    }
    if constexpr (HI) {
      if (live1) {
        d0 = __ldg(reinterpret_cast<const uint2*>(arow1 + kb * 32));
        d1 = __ldg(reinterpret_cast<const uint2*>(arow1 + (kb + 1) * 32));
      }
    }
    const uint32_t sfa16 = (HI ? slive : (!odd && live0))
                               ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>((HI ? srowm : srowa) + kb))
                               : 0x7F7Fu;
    const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + kb));
    const uint4 w = fp8x_decode(r, xv, lane);
    if constexpr (DBUF) {
      if (has_next) fp8x_prefetch_tail(xv, nr.gd, nr.tile_sub, lane);
    }
    const uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
    if constexpr (!HI) {
      mma_e4m3_e4m3_b<0>(c, a0.x, 0u, a0.y, 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
      mma_e4m3_e4m3_b<1>(c, a1.x, 0u, a1.y, 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
    } else {
      mma_e4m3_e4m3_b<0>(c, a0.x, d0.x, a0.y, d0.y, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
      mma_e4m3_e4m3_b<1>(c, a1.x, d1.x, a1.y, d1.y, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
    }
  };

  if constexpr (DBUF) {
    Fp8xRaw ra, rb;
    // Dual-weight register preload (pre2) before pdl_wait() (0-bit identical; inspired by https://github.com/blaesus/dsgx10).
    if (p0 < p1) ra = fp8x_load_raw(xv, trow + (size_t)p0, lane, pol);
    if (p0 + 1 < p1) rb = fp8x_load_raw(xv, trow + (size_t)(p0 + 1), lane, pol);
    pdl_launch_dependents();
    pdl_wait();
    if (p0 < p1) fp8x_prefetch_tail(xv, ra.gd, ra.tile_sub, lane);
#pragma unroll 1
    for (int p = p0; p < p1; p += 2) {
      const bool h1 = p + 1 < p1;
      do_comp(ra, p, h1, rb);
      if (!h1) break;
      const bool h2 = p + 2 < p1;
      if (h2) ra = fp8x_load_raw(xv, trow + (size_t)(p + 2), lane, pol);
      do_comp(rb, p + 1, h2, ra);
      if (p + 3 < p1) rb = fp8x_load_raw(xv, trow + (size_t)(p + 3), lane, pol);
    }
  } else {
    pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int p = p0; p < p1; ++p) {
      const Fp8xRaw r = fp8x_load_raw(xv, trow + (size_t)p, lane, pol);
      do_comp(r, p, false, r);
    }
  }

  if (live0) *reinterpret_cast<float2*>(&red[(warp * RB + g) * 8 + 2 * t]) = make_float2(c[0], c[1]);
  if constexpr (HI) {
    if (live1) *reinterpret_cast<float2*>(&red[(warp * RB + g + 8) * 8 + 2 * t]) = make_float2(c[2], c[3]);
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * 4; idx += blockDim.x) {
    const int m = idx >> 2, r2 = (idx & 3) << 1;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int j = 0; j < WK; ++j) {
      const float2 pv = *reinterpret_cast<const float2*>(&red[(j * RB + m) * 8 + r2]);
      v0 += pv.x;
      v1 += pv.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(y + (size_t)m * N + n + r2) = __floats2bfloat162_rn(v0, v1);
  }
}

bool fp8x_fast_wk_enabled() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_FP8X_FAST_WK");
    if (e && e[0]) return !(e[0] == '0' && !e[1]);
    const char* ne = std::getenv("DSGB10_NORM_EXACT");
    return !(ne && std::atoi(ne) != 0);
  }();
  return on;
}

template <int MT, bool NORM, int RB>
void launch_fp8x_bf16(const uint8_t* xq, const uint8_t* xs, int M, const Fp8xSegs& segs, int K, GemvCfg cfg,
                      const Fp8xNormIn& nin, cudaStream_t st) {
  const int rows_cta = cfg.wn * 8 * MT;
  const int red_n = std::max(cfg.wk * RB * rows_cta, 256 + RB);
  size_t smem = (size_t)red_n * sizeof(float);
  if constexpr (NORM) smem += (size_t)M * (K + 32) + (size_t)M * (K / 32);
  if (smem > 96 * 1024) die("gemv_fp8x_bf16: M=%d K=%d wk=%d needs %zu B smem", M, K, cfg.wk, smem);
  static bool attr = false;
  if constexpr (NORM) {
    if (!attr) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8x_bf16<MT, NORM, RB>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      96 * 1024));
      CUDA_CHECK(cudaFuncSetAttribute(k_gemv_fp8x_bf16<MT, NORM, RB>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                      cudaSharedmemCarveoutMaxShared));
      attr = true;
    }
  }
  const dim3 grid(segs.row0[segs.n] / rows_cta), blk(32 * cfg.wn * cfg.wk);
  launch_pdl(k_gemv_fp8x_bf16<MT, NORM, RB>, grid, blk, smem, st, cfg.pdl, xq, xs, M, segs, K, cfg.wn, cfg.wk, nin);
}

template <bool NORM>
void dispatch_fp8x_bf16(const uint8_t* xq, const uint8_t* xs, int M, const Fp8xSeg* seg, int nseg, int K, GemvCfg cfg,
                        const Fp8xNormIn& nin, cudaStream_t st) {
  if (M < 1 || M > kMaxRows || (K & 63) || nseg < 1 || nseg > kMaxSegs || cfg.wn < 1 || cfg.wk < 1 ||
      cfg.wn * cfg.wk > 16 || (cfg.mt != 1 && (NORM || cfg.mt != 2)))
    die("gemv_fp8x_bf16: unsupported call M=%d K=%d nseg=%d mt=%d wn=%d wk=%d norm=%d", M, K, nseg, cfg.mt, cfg.wn,
        cfg.wk, (int)NORM);
  if constexpr (NORM) {
    if (K % 256) die("gemv_fp8x_norm_bf16: K=%d must be multiple of 256", K);
  }
  const int rows_cta = cfg.wn * 8 * cfg.mt;
  Fp8xSegs segs{};
  segs.n = nseg;
  segs.row0[0] = 0;
  for (int i = 0; i < nseg; ++i) {
    if (seg[i].N <= 0 || seg[i].N % rows_cta)
      die("gemv_fp8x_bf16: seg %d N=%d not divisible by rows_cta=%d", i, seg[i].N, rows_cta);
    segs.s[i] = seg[i];
    segs.row0[i + 1] = segs.row0[i] + seg[i].N;
  }
  const int rb = row_budget(M);
  const int total_n = segs.row0[segs.n];
  if constexpr (!NORM) {
    if (cfg.mt == 1 && cfg.wn == 1 && total_n >= 4096 && K >= 1024 && fp8x_fast_wk_enabled()) {
      const dim3 grid(total_n / 8);
      if (rb == kLowRows) {
        launch_pdl(k_fp8h_1xwk<4, false, true>, grid, dim3(128), 0, st, cfg.pdl, xq, xs, M, segs, K);
      } else {
        if (K >= 2048) launch_pdl(k_fp8h_1xwk<8, true, true>, grid, dim3(256), 0, st, cfg.pdl, xq, xs, M, segs, K);
        else launch_pdl(k_fp8h_1xwk<4, true, true>, grid, dim3(128), 0, st, cfg.pdl, xq, xs, M, segs, K);
      }
      return;
    }
  }
  if (rb == kLowRows) {
    if constexpr (NORM) {
      launch_fp8x_bf16<1, true, kLowRows>(xq, xs, M, segs, K, cfg, nin, st);
    } else {
      if (cfg.mt == 1) launch_fp8x_bf16<1, false, kLowRows>(xq, xs, M, segs, K, cfg, nin, st);
      else launch_fp8x_bf16<2, false, kLowRows>(xq, xs, M, segs, K, cfg, nin, st);
    }
  } else {
    if constexpr (NORM) {
      launch_fp8x_bf16<1, true, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
    } else {
      if (cfg.mt == 1) launch_fp8x_bf16<1, false, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
      else launch_fp8x_bf16<2, false, kMaxRows>(xq, xs, M, segs, K, cfg, nin, st);
    }
  }
}

}  // namespace

void gemv_fp8x_bf16(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* X, const uint8_t* S, int N, int K,
                    __nv_bfloat16* y, GemvCfg cfg, cudaStream_t st) {
  const Fp8xSeg seg{X, S, y, N};
  dispatch_fp8x_bf16<false>(xq, xs, M, &seg, 1, K, cfg, Fp8xNormIn{}, st);
}

void gemv_fp8x_multi_bf16(const uint8_t* xq, const uint8_t* xs, int M, const Fp8xSeg* segs, int nseg, int K,
                          GemvCfg cfg, cudaStream_t st) {
  dispatch_fp8x_bf16<false>(xq, xs, M, segs, nseg, K, cfg, Fp8xNormIn{}, st);
}

void gemv_fp8x_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, float eps, int M, const Fp8xSeg* segs,
                         int nseg, int K, GemvCfg cfg, cudaStream_t st, __nv_bfloat16* y_out, uint8_t* q_out,
                         uint8_t* qs_out) {
  const Fp8xNormIn nin{x, norm_w, eps, y_out, q_out, qs_out};
  dispatch_fp8x_bf16<true>(nullptr, nullptr, M, segs, nseg, K, cfg, nin, st);
}


}  // namespace dsk
