// Sparse attention over a row's window and its selected compressed entries (MQA: one 512-wide latent
// per key serves all 16 local heads as both K and V). Online softmax in blocks of 64 keys as the
// reference's tilelang kernel: running max from -1e30, fp32 P summed, P rounded to bf16 for PV, the
// sink added to the denominator at the end. Keys are dequantised to bf16 in shared memory (exactly:
// e4m3 x 2^k and e2m1 x e4m3 both fit bf16) and multiplied with bf16 mma.sync m16n8k16.
#include <cmath>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/launch.h"
#include "common/check.h"

namespace attn {
namespace {

constexpr int kBlk = 64;          // keys per block
constexpr int kRowS = kHead + 8;  // padded smem row (bf16 elements): 16 B shift per row, no ldmatrix conflicts
constexpr int kPS = kBlk + 8;
constexpr int kWinBlocks = kWindow / kBlk;
constexpr int kWinBlocksMax = 3;     // with explicit bounds: up to 192 window keys (DSpark: 128 main + the 5 drafts)
constexpr size_t kAttnSmem = (size_t)(kHeads + kBlk) * kRowS * 2 + kHeads * kPS * 2 + 2 * 4 * kHeads * 4 + kBlk * 4;
constexpr size_t kAttnWideSmem = (size_t)(kHeads + kBlk) * kRowS * 2 + kHeads * kPS * 2 + 2 * 8 * kHeads * 4;

__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) { return (uint32_t)f2bf(lo) | (uint32_t)f2bf(hi) << 16; }

// Blackwell native hardware dequantization (verified 0-bit diff across all 65,536 pairs):
// e2m1x2 (1 byte = 2 nibbles) * e4m3 scale (pre-converted to half2) -> bf16x2
__device__ __forceinline__ uint32_t deq_e2m1x2_hw(uint32_t byte2, __half2 sh2) {
  uint32_t h2;
  asm("{ .reg .b8 b, z; mov.b16 {b, z}, %1; cvt.rn.f16x2.e2m1x2 %0, b; }" : "=r"(h2) : "h"((uint16_t)(byte2 & 0xFFu)));
  const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&h2), sh2);
  const float2 f = __half22float2(prod);
  const __nv_bfloat162 b2 = __float22bfloat162_rn(f);
  return *reinterpret_cast<const uint32_t*>(&b2);
}

// e4m3x2 (2 bytes) * ue8m0 float scale -> bf16x2
__device__ __forceinline__ uint32_t deq_e4m3x2_hw(uint16_t pair, float s) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(__fmul_rn(f.x, s), __fmul_rn(f.y, s)));
  return *reinterpret_cast<const uint32_t*>(&b2);
}

// Hardware saturating e4m3x2 quant for power-of-two scale (inv = pow2_inv(s)), bit-exact with fp8_code
__device__ __forceinline__ uint16_t q_e4m3x2_hw(float a, float b, float inv) {
  uint16_t q2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(q2) : "f"(__fmul_rn(a, inv)), "f"(__fmul_rn(b, inv)));
  return q2;
}

__device__ __forceinline__ void deq_e2m1x8_hw(uint32_t word, __half2 sh2, uint32_t (&out)[4]) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(word));
  auto cvt = [&](uint32_t h) -> uint32_t {
    const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&h), sh2);
    const float2 f = __half22float2(prod);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b2);
  };
  out[0] = cvt(h0);
  out[1] = cvt(h1);
  out[2] = cvt(h2);
  out[3] = cvt(h3);
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  return pol;
}
__device__ __forceinline__ uint2 ldg64_ef(const void* p, uint64_t pol) {
  uint2 v;
  asm volatile("ld.global.nc.L1::evict_normal.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(pol));
  return v;
}
__device__ __forceinline__ uint32_t ldg8_ef(const uint8_t* p, uint64_t pol) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::evict_normal.L2::cache_hint.u8 %0, [%1], %2;"
               : "=r"(v)
               : "l"(p), "l"(pol));
  return v;
}

__device__ __forceinline__ __half2 e4m3_to_h2(uint32_t sc) {
  const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)(sc & 0xFFu), __NV_E4M3);
  return __half2half2(__half(hr));
}

struct AttnArgs {
  const uint16_t* q;
  const int* pos;
  WinBounds wb;
  const float2* table;
  Window win;
  Compressed ckv;
  const int* topk;
  int kmax;
  const float* sink;
  float scale;
  int nwin, nblocks, per_split, splits;
  uint16_t* out;
  uint8_t* out_q;
  uint8_t* out_s;
  float* po;
  float* pml;
};

// o (bf16) of heads h, dims (d, d+1), with the inverse RoPE on dims 448..511 applied to the bf16 values
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, bool rope, float2 cs) {
  x0 = bfround(x0);
  x1 = bfround(x1);
  if (rope) rope_pair(x0, x1, cs.x, cs.y, true);
  return pack_bf16(x0, x1);
}
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  bool rope = d >= kHead - kRope;
  return finish_pair(x0, x1, rope, rope ? tb[(d - (kHead - kRope)) >> 1] : make_float2(0.f, 0.f));
}

// grid (splits, rows), 4 warps. Used for split-K (splits > 1, small-R decode/spec steps).
// Block b of a row: b < nwin are window positions wlo + 64b + i (up to whi),
// the rest compressed entries topk[r][64(b-nwin) + i]. Warp w scores keys 16w..16w+15 and owns output dims
// 128w..128w+127.
__global__ void __launch_bounds__(128) attn_kernel(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  pdl_trigger();
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);  // [16][kRowS]
  uint16_t* ks = qs + kHeads * kRowS;                    // [64][kRowS]
  uint16_t* ps = ks + kBlk * kRowS;                      // [16][kPS]
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);  // [2][4][16]
  int* kvalid = reinterpret_cast<int*>(red + 2 * 4 * kHeads);
  int r = blockIdx.y, split = blockIdx.x;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  int p = a.pos[r];
  const Window win = win_at(a.win, r);  // the row's session's
  const Compressed ckv = ckv_at(a.ckv, r);
  int whi = a.wb.hi ? a.wb.hi[r] : p, wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 128; ++it) {  // every load in flight at once
    int i = threadIdx.x + 128 * it;
    int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g and g+8 (every warp keeps the same copy)
  float o[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  int b0 = split * a.per_split, b1 = min(a.nblocks, b0 + a.per_split);
  for (int blk = b0; blk < b1; ++blk) {
    if (blk < a.nwin && wlo + blk * kBlk > whi) continue;  // past this row's window (uniform in the CTA)
    __syncthreads();  // the previous block's ks/ps are consumed (and qs is ready)
    int my_kp = -1;
    if (lane < 16) {
      int key = warp * 16 + lane;
      if (blk < a.nwin) {
        int kp = wlo + blk * kBlk + key;
        my_kp = kp <= whi ? kp : -1;
      } else {
        my_kp = a.topk[(size_t)r * a.kmax + (blk - a.nwin) * kBlk + key];
      }
      kvalid[key] = my_kp >= 0;
    }
    if (blk >= a.nwin && __syncthreads_count(lane < 16 && my_kp >= 0) == 0) continue;
    if (blk < a.nwin) {  // e4m3 x ue8m0 per 32: lane holds elements 16 lane .. +15
      uint4 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk), slot = (kp - win.base) & win.mask;
        c[kk] = kp >= 0 ? *reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + lane * 16)
                        : make_uint4(0, 0, 0, 0);
        e[kk] = kp >= 0 ? win.sc[slot * 16 + lane / 2] : 127u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        float s = ue8m0_to_f(e[kk]);
        const uint32_t cw[4] = {c[kk].x, c[kk].y, c[kk].z, c[kk].w};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint16_t pair = (uint16_t)(cw[j >> 1] >> (16 * (j & 1)));
          w[j] = deq_e4m3x2_hw(pair, s);
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    } else {  // e2m1 x e4m3 per 16: lane holds elements 16 lane .. +15
      uint2 c[16];
      uint32_t e[16];
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        int kp = __shfl_sync(0xffffffffu, my_kp, kk);
        c[kk] = kp >= 0 ? *reinterpret_cast<const uint2*>(ckv.kv + (size_t)kp * (kHead / 2) + lane * 8)
                        : make_uint2(0, 0);
        e[kk] = kp >= 0 ? ckv.sc[(size_t)kp * 32 + lane] : 0u;
      }
#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        __half2 sh2 = e4m3_to_h2(e[kk]);
        const uint32_t cw[2] = {c[kk].x, c[kk].y};
        uint32_t w[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t b = cw[j >> 2] >> (8 * (j & 3));
          w[j] = deq_e2m1x2_hw(b, sh2);
        }
        uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 16 + kk) * kRowS + lane * 16);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
    __syncthreads();
    // S = q . k for this warp's 16 keys (two n-tiles), all 16 heads
    float s[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll 8
    for (int kk = 0; kk < kHead / 16; ++kk) {
      uint32_t af[4], bf[4];
      ldsm_x4(af, qs + (lane & 15) * kRowS + kk * 16 + (lane >> 4) * 8);
      ldsm_x4(bf, ks + (warp * 16 + (lane & 7) + ((lane >> 4) << 3)) * kRowS + kk * 16 + ((lane >> 3) & 1) * 8);
      mma_bf16(s[0], af, bf[0], bf[1]);
      mma_bf16(s[1], af, bf[2], bf[3]);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int key = warp * 16 + nt * 8 + 2 * t + (j & 1);
        s[nt][j] = kvalid[key] ? __fmul_rn(s[nt][j], a.scale) : -INFINITY;
        if (j < 2)
          mx0 = fmaxf(mx0, s[nt][j]);
        else
          mx1 = fmaxf(mx1, s[nt][j]);
      }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
    }
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      float p0 = expf(__fsub_rn(s[nt][0], mn0)), p1 = expf(__fsub_rn(s[nt][1], mn0));
      float p2 = expf(__fsub_rn(s[nt][2], mn1)), p3 = expf(__fsub_rn(s[nt][3], mn1));
      sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
      sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
      int col = warp * 16 + nt * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
      *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    }
#pragma unroll
    for (int o2 = 1; o2 < 4; o2 <<= 1) {
      sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, o2));
      sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, o2));
    }
    if (t == 0) {
      red[4 * kHeads + warp * kHeads + g] = sum0;
      red[4 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      bs0 = __fadd_rn(bs0, red[4 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[4 * kHeads + w * kHeads + g + 8]);
    }
    l0 = __fadd_rn(__fmul_rn(l0, al0), bs0);
    l1 = __fadd_rn(__fmul_rn(l1, al1), bs1);
    m0 = mn0;
    m1 = mn1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      o[i][0] = __fmul_rn(o[i][0], al0);
      o[i][1] = __fmul_rn(o[i][1], al0);
      o[i][2] = __fmul_rn(o[i][2], al1);
      o[i][3] = __fmul_rn(o[i][3], al1);
    }
    // O += P V over the block's 64 keys, this warp's 128 dims
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < 8; ++np) {
        uint32_t bf[4];
        ldsm_x4_t(bf, ks + (kk * 16 + (lane & 15)) * kRowS + warp * 128 + np * 16 + (lane >> 4) * 8);
        mma_bf16(o[2 * np], af, bf[0], bf[1]);
        mma_bf16(o[2 * np + 1], af, bf[2], bf[3]);
      }
    }
  }
  size_t base = ((size_t)r * a.splits + split) * kHeads;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int d = warp * 128 + i * 8 + 2 * t;
    *reinterpret_cast<float2*>(a.po + (base + g) * kHead + d) = make_float2(o[i][0], o[i][1]);
    *reinterpret_cast<float2*>(a.po + (base + g + 8) * kHead + d) = make_float2(o[i][2], o[i][3]);
  }
  if (warp == 0 && t == 0) {
    *reinterpret_cast<float2*>(a.pml + (base + g) * 2) = make_float2(m0, l0);
    *reinterpret_cast<float2*>(a.pml + (base + g + 8) * 2) = make_float2(m1, l1);
  }
}

// Wide / 1-split sparse attention: 8 warps (256 threads, 1 CTA/SM, <200 regs, 0 spills),
// native Blackwell 4-byte cvt.rn.f16x2.e2m1x2 dequant, L2::evict_first streaming compressed KV loads
// overlapped in-place with double-buffered ldmatrix QK + mn==m skip online softmax + PV MMAs,
// and coalesced SMEM-staged BF16/FP8 epilogue (reusing dead qs). Bit-exact (0-diff).
__global__ void __launch_bounds__(256, 1) attn_wide_kernel(AttnArgs a) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  pdl_trigger();
  pdl_wait();
  uint16_t* qs = reinterpret_cast<uint16_t*>(smem_raw);       // [16][kRowS]
  uint16_t* ks = qs + kHeads * kRowS;                         // [64][kRowS]
  uint16_t* ps = ks + kBlk * kRowS;                           // [16][kPS]
  float* red = reinterpret_cast<float*>(ps + kHeads * kPS);   // [2][8][16]
  const int r = blockIdx.y;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int p = a.pos[r];
  const Window win = win_at(a.win, r);
  const Compressed ckv = ckv_at(a.ckv, r);
  const int whi = a.wb.hi ? a.wb.hi[r] : p;
  const int wlo = max(0, a.wb.lo ? a.wb.lo[r] : whi - (kWindow - 1));
  const float2* tb = a.table + (size_t)p * 32;
  const uint16_t* qrow = a.q + (size_t)r * kHeads * kHead;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 256; ++it) {
    const int i = threadIdx.x + 256 * it;
    const int h = i >> 6, c = (i & 63) * 8;
    uint4 v = *reinterpret_cast<const uint4*>(qrow + h * kHead + c);
    if (c >= kHead - kRope) {
      uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x0 = __uint_as_float(w[j] << 16), x1 = __uint_as_float(w[j] & 0xffff0000u);
        float2 cs = tb[((c - (kHead - kRope)) >> 1) + j];
        rope_pair(x0, x1, cs.x, cs.y, false);
        w[j] = pack_bf16(x0, x1);
      }
      v = make_uint4(w[0], w[1], w[2], w[3]);
    }
    *reinterpret_cast<uint4*>(qs + h * kRowS + c) = v;
  }

  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

  auto run_qk_pv = [&](uint32_t vmask) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    const int krow_base = warp * 8 + (lane & 7);
    const int kcol_off = ((lane >> 3) & 1) * 8;
    const uint16_t* q_ld = qs + (lane & 15) * kRowS + (lane >> 4) * 8;
    const uint16_t* k_ld = ks + krow_base * kRowS + kcol_off;
    uint32_t af0[4], af1[4], bf0[2], bf1[2];
    ldsm_x4(af0, q_ld);
    ldsm_x2(bf0, k_ld);
#pragma unroll 8
    for (int kk = 0; kk < kHead / 16 - 1; ++kk) {
      if ((kk & 1) == 0) {
        ldsm_x4(af1, q_ld + (kk + 1) * 16);
        ldsm_x2(bf1, k_ld + (kk + 1) * 16);
        mma_bf16(s, af0, bf0[0], bf0[1]);
      } else {
        ldsm_x4(af0, q_ld + (kk + 1) * 16);
        ldsm_x2(bf0, k_ld + (kk + 1) * 16);
        mma_bf16(s, af1, bf1[0], bf1[1]);
      }
    }
    mma_bf16(s, af1, bf1[0], bf1[1]);
    const bool v0 = ((vmask >> (2 * t)) & 1u) != 0u;
    const bool v1 = ((vmask >> (2 * t + 1)) & 1u) != 0u;
    s[0] = v0 ? __fmul_rn(s[0], a.scale) : -INFINITY;
    s[1] = v1 ? __fmul_rn(s[1], a.scale) : -INFINITY;
    s[2] = v0 ? __fmul_rn(s[2], a.scale) : -INFINITY;
    s[3] = v1 ? __fmul_rn(s[3], a.scale) : -INFINITY;
    float mx0 = fmaxf(s[0], s[1]);
    float mx1 = fmaxf(s[2], s[3]);
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    if (t == 0) {
      red[warp * kHeads + g] = mx0;
      red[warp * kHeads + g + 8] = mx1;
    }
    __syncthreads();
    float mn0 = m0, mn1 = m1;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      mn0 = fmaxf(mn0, red[w * kHeads + g]);
      mn1 = fmaxf(mn1, red[w * kHeads + g + 8]);
    }
    const float p0 = expf(__fsub_rn(s[0], mn0)), p1 = expf(__fsub_rn(s[1], mn0));
    const float p2 = expf(__fsub_rn(s[2], mn1)), p3 = expf(__fsub_rn(s[3], mn1));
    const int col = warp * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pack_bf16(p0, p1);
    *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pack_bf16(p2, p3);
    float sum0 = __fadd_rn(p0, p1);
    float sum1 = __fadd_rn(p2, p3);
    sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, 1));
    sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, 2));
    sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, 1));
    sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, 2));
    if (t == 0) {
      red[8 * kHeads + warp * kHeads + g] = sum0;
      red[8 * kHeads + warp * kHeads + g + 8] = sum1;
    }
    __syncthreads();
    const bool upd0 = (mn0 != m0), upd1 = (mn1 != m1);
    const float al0 = upd0 ? expf(__fsub_rn(m0, mn0)) : 1.f;
    const float al1 = upd1 ? expf(__fsub_rn(m1, mn1)) : 1.f;
    float bs0 = 0.f, bs1 = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      bs0 = __fadd_rn(bs0, red[8 * kHeads + w * kHeads + g]);
      bs1 = __fadd_rn(bs1, red[8 * kHeads + w * kHeads + g + 8]);
    }
    l0 = upd0 ? __fadd_rn(__fmul_rn(l0, al0), bs0) : __fadd_rn(l0, bs0);
    l1 = upd1 ? __fadd_rn(__fmul_rn(l1, al1), bs1) : __fadd_rn(l1, bs1);
    m0 = mn0;
    m1 = mn1;
    if (upd0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i][0] = __fmul_rn(o[i][0], al0);
        o[i][1] = __fmul_rn(o[i][1], al0);
      }
    }
    if (upd1) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        o[i][2] = __fmul_rn(o[i][2], al1);
        o[i][3] = __fmul_rn(o[i][3], al1);
      }
    }
#pragma unroll
    for (int kk = 0; kk < kBlk / 16; ++kk) {
      uint32_t af[4], bf0[4], bf1[4];
      ldsm_x4(af, ps + (lane & 15) * kPS + kk * 16 + (lane >> 4) * 8);
      const uint16_t* vbase = ks + (kk * 16 + (lane & 15)) * kRowS + warp * 64 + (lane >> 4) * 8;
      ldsm_x4_t(bf0, vbase);
      ldsm_x4_t(bf1, vbase + 16);
      mma_bf16(o[0], af, bf0[0], bf0[1]);
      mma_bf16(o[1], af, bf0[2], bf0[3]);
      ldsm_x4_t(bf0, vbase + 32);
      mma_bf16(o[2], af, bf1[0], bf1[1]);
      mma_bf16(o[3], af, bf1[2], bf1[3]);
      ldsm_x4_t(bf1, vbase + 48);
      mma_bf16(o[4], af, bf0[0], bf0[1]);
      mma_bf16(o[5], af, bf0[2], bf0[3]);
      mma_bf16(o[6], af, bf1[0], bf1[1]);
      mma_bf16(o[7], af, bf1[2], bf1[3]);
    }
  };

  // Phase 1: Window blocks (e4m3 x ue8m0, 8 keys per warp) + prefetch first compressed block during last window block
  const uint64_t ef_pol = l2_evict_first_policy();
  uint2 c_cur[8];
  uint32_t e_cur[8];
  uint32_t vm_cur = 0u, vm_nxt = 0u;
  auto load_comp = [&](int blk, uint2 (&c)[8], uint32_t (&e)[8], uint32_t& vmask) {
    int my_kp = -1;
    if (lane < 8) my_kp = __ldg(a.topk + (size_t)r * a.kmax + (blk - a.nwin) * kBlk + warp * 8 + lane);
    vmask = __ballot_sync(0xffffffffu, lane < 8 && my_kp >= 0) & 0xFFu;
    if (vmask) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const int kp = __shfl_sync(0xffffffffu, my_kp, kk);
        if (kp >= 0) {
          c[kk] = ldg64_ef(ckv.kv + (size_t)kp * (kHead / 2) + lane * 8, ef_pol);
          e[kk] = ldg8_ef(ckv.sc + (size_t)kp * 32 + lane, ef_pol);
        } else {
          c[kk] = make_uint2(0, 0);
          e[kk] = 0u;
        }
      }
    }
  };
  bool comp_prefetched = false;
  for (int blk = 0; blk < a.nwin; ++blk) {
    if (wlo + blk * kBlk > whi) continue;
    __syncthreads();
    int my_kp = -1;
    if (lane < 8) {
      const int kp = wlo + blk * kBlk + warp * 8 + lane;
      my_kp = kp <= whi ? kp : -1;
    }
    const uint32_t vmask = __ballot_sync(0xffffffffu, lane < 8 && my_kp >= 0) & 0xFFu;
    uint4 c[8];
    uint32_t e[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const int kp = __shfl_sync(0xffffffffu, my_kp, kk);
      const int slot = (kp - win.base) & win.mask;
      c[kk] = kp >= 0 ? __ldg(reinterpret_cast<const uint4*>(win.kv + (size_t)slot * kHead + lane * 16))
                      : make_uint4(0, 0, 0, 0);
      e[kk] = kp >= 0 ? (uint32_t)__ldg(win.sc + slot * 16 + (lane >> 1)) : 127u;
    }
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const float s = ue8m0_to_f(e[kk]);
      const uint32_t cw[4] = {c[kk].x, c[kk].y, c[kk].z, c[kk].w};
      uint32_t w[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const uint16_t pair = (uint16_t)(cw[j >> 1] >> (16 * (j & 1)));
        w[j] = deq_e4m3x2_hw(pair, s);
      }
      uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 8 + kk) * kRowS + lane * 16);
      dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
      dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    }
    const bool is_last_win = (blk + 1 >= a.nwin) || (wlo + (blk + 1) * kBlk > whi);
    if (is_last_win && a.nwin < a.nblocks) {
      load_comp(a.nwin, c_cur, e_cur, vm_cur);
      comp_prefetched = true;
    }
    __syncthreads();
    run_qk_pv(vmask);
  }

  // Phase 2: Compressed KV blocks (e2m1 x e4m3, software-pipelined in-place into c_cur/e_cur)
  if (a.nwin < a.nblocks) {
    if (!comp_prefetched) load_comp(a.nwin, c_cur, e_cur, vm_cur);
    for (int blk = a.nwin; blk < a.nblocks; ++blk) {
      const bool any_cur = __syncthreads_count(vm_cur != 0u) != 0;
      if (any_cur) {
        if (vm_cur) {
#pragma unroll
          for (int kk = 0; kk < 8; ++kk) {
            const __half2 sh2 = e4m3_to_h2(e_cur[kk]);
            uint32_t w0[4], w1[4];
            deq_e2m1x8_hw(c_cur[kk].x, sh2, w0);
            deq_e2m1x8_hw(c_cur[kk].y, sh2, w1);
            uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 8 + kk) * kRowS + lane * 16);
            dst[0] = make_uint4(w0[0], w0[1], w0[2], w0[3]);
            dst[1] = make_uint4(w1[0], w1[1], w1[2], w1[3]);
          }
        } else {
#pragma unroll
          for (int kk = 0; kk < 8; ++kk) {
            uint4* dst = reinterpret_cast<uint4*>(ks + (warp * 8 + kk) * kRowS + lane * 16);
            dst[0] = make_uint4(0, 0, 0, 0);
            dst[1] = make_uint4(0, 0, 0, 0);
          }
        }
      }
      if (blk + 1 < a.nblocks) load_comp(blk + 1, c_cur, e_cur, vm_nxt);
      if (any_cur) {
        __syncthreads();
        run_qk_pv(vm_cur);
      }
      if (blk + 1 < a.nblocks) vm_cur = vm_nxt;
    }
  }

  // Coalesced SMEM-staged epilogue (reusing dead qs): sink, normalize, inverse RoPE, BF16 / fused FP8 quant
  __syncthreads();
  const float d0 = __fadd_rn(l0, expf(__fsub_rn(a.sink[g], m0)));
  const float d1 = __fadd_rn(l1, expf(__fsub_rn(a.sink[g + 8], m1)));
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = warp * 64 + i * 8 + 2 * t;
    *reinterpret_cast<uint32_t*>(qs + g * kRowS + d) =
        finish_pair(__fdiv_rn(o[i][0], d0), __fdiv_rn(o[i][1], d0), d, tb);
    *reinterpret_cast<uint32_t*>(qs + (g + 8) * kRowS + d) =
        finish_pair(__fdiv_rn(o[i][2], d1), __fdiv_rn(o[i][3], d1), d, tb);
  }
  __syncthreads();
  uint16_t* orow = a.out ? a.out + (size_t)r * kHeads * kHead : nullptr;
  uint8_t* oqrow = a.out_q ? a.out_q + (size_t)r * kHeads * kHead : nullptr;
  uint8_t* srow = a.out_s ? a.out_s + (size_t)r * kHeads * (kHead / 32) : nullptr;
#pragma unroll
  for (int it = 0; it < kHeads * kHead / 8 / 256; ++it) {
    const int i = threadIdx.x + 256 * it;
    const int h = i >> 6, c = (i & 63) * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(qs + h * kRowS + c);
    if (orow) *reinterpret_cast<uint4*>(orow + h * kHead + c) = v;
    if (oqrow) {
      const float f0 = bf2f((uint16_t)(v.x & 0xFFFFu)), f1 = bf2f((uint16_t)(v.x >> 16));
      const float f2 = bf2f((uint16_t)(v.y & 0xFFFFu)), f3 = bf2f((uint16_t)(v.y >> 16));
      const float f4 = bf2f((uint16_t)(v.z & 0xFFFFu)), f5 = bf2f((uint16_t)(v.z >> 16));
      const float f6 = bf2f((uint16_t)(v.w & 0xFFFFu)), f7 = bf2f((uint16_t)(v.w >> 16));
      float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                         fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const float sc = fp8_block_scale(amax);
      const float inv = __uint_as_float((254u << 23) - __float_as_uint(sc));
      const uint32_t q0 = (uint32_t)q_e4m3x2_hw(f0, f1, inv) | ((uint32_t)q_e4m3x2_hw(f2, f3, inv) << 16);
      const uint32_t q1 = (uint32_t)q_e4m3x2_hw(f4, f5, inv) | ((uint32_t)q_e4m3x2_hw(f6, f7, inv) << 16);
      *reinterpret_cast<uint2*>(oqrow + h * kHead + c) = make_uint2(q0, q1);
      if ((threadIdx.x & 3) == 0 && srow) srow[h * (kHead / 32) + (c >> 5)] = f_to_ue8m0(sc);
    }
  }
}

// one CTA per (row, head): merge the splits' (m, l, O), add the sink, normalise, inverse RoPE (the sink loads
// before the PDL wait)
__global__ void __launch_bounds__(128) attn_combine_kernel(const float* po, const float* pml, const float* sink,
                                                           const int* pos, const float2* table, int splits,
                                                           uint16_t* out, uint8_t* out_q, uint8_t* out_s) {
  int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x * 4;
  pdl_trigger();
  float sk = sink[h];
  pdl_wait();
  const float2* tb = table + (size_t)pos[r] * 32;
  bool rope = d >= kHead - kRope;
  float2 cs0 = make_float2(0.f, 0.f), cs1 = cs0;
  if (rope) {
    cs0 = tb[(d - (kHead - kRope)) >> 1];
    cs1 = tb[(d + 2 - (kHead - kRope)) >> 1];
  }
  size_t base = (size_t)r * splits * kHeads + h;
  float m = -1e30f;
  for (int s = 0; s < splits; ++s) m = fmaxf(m, pml[(base + (size_t)s * kHeads) * 2]);
  float l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < splits; ++s) {
    float2 ml = *reinterpret_cast<const float2*>(pml + (base + (size_t)s * kHeads) * 2);
    float f = expf(__fsub_rn(ml.x, m));
    l = __fadd_rn(l, __fmul_rn(ml.y, f));
    float4 v = *reinterpret_cast<const float4*>(po + (base + (size_t)s * kHeads) * kHead + d);
    acc[0] = __fadd_rn(acc[0], __fmul_rn(v.x, f));
    acc[1] = __fadd_rn(acc[1], __fmul_rn(v.y, f));
    acc[2] = __fadd_rn(acc[2], __fmul_rn(v.z, f));
    acc[3] = __fadd_rn(acc[3], __fmul_rn(v.w, f));
  }
  l = __fadd_rn(l, expf(__fsub_rn(sk, m)));
  uint32_t w0 = finish_pair(__fdiv_rn(acc[0], l), __fdiv_rn(acc[1], l), rope, cs0);
  uint32_t w1 = finish_pair(__fdiv_rn(acc[2], l), __fdiv_rn(acc[3], l), rope, cs1);
  const size_t rh = (size_t)r * kHeads + h;
  if (out) *reinterpret_cast<uint2*>(out + rh * kHead + d) = make_uint2(w0, w1);
  if (out_q) {
    const float f0 = bf2f((uint16_t)(w0 & 0xFFFFu)), f1 = bf2f((uint16_t)(w0 >> 16));
    const float f2 = bf2f((uint16_t)(w1 & 0xFFFFu)), f3 = bf2f((uint16_t)(w1 >> 16));
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc = fp8_block_scale(amax);
    const float inv = __uint_as_float((254u << 23) - __float_as_uint(sc));
    const uint32_t q4 = (uint32_t)q_e4m3x2_hw(f0, f1, inv) | ((uint32_t)q_e4m3x2_hw(f2, f3, inv) << 16);
    *reinterpret_cast<uint32_t*>(out_q + rh * kHead + d) = q4;
    if ((threadIdx.x & 7) == 0 && out_s) out_s[rh * (kHead / 32) + (threadIdx.x >> 3)] = f_to_ue8m0(sc);
  }
}

}  // namespace

void sparse_attn(const uint16_t* q_pre, const int* pos, WinBounds wb, int rows, const float2* table, Window win,
                 Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, int splits,
                 AttnScratch scratch, cudaStream_t s, bool pdl, uint8_t* out_q, uint8_t* out_s) {
  static bool once = [] {
    CUDA_CHECK(cudaFuncSetAttribute(attn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kAttnWideSmem));
    return true;
  }();
  (void)once;
  if (kmax % kBlk) die("sparse_attn: kmax %d", kmax);
  check_slots(win, "sparse_attn");
  check_slots(ckv, "sparse_attn");
  AttnArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.wb = wb;
  a.nwin = wb.lo || wb.hi ? kWinBlocksMax : kWinBlocks;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.nblocks = a.nwin + kmax / kBlk;
  splits = std::max(1, std::min(splits, a.nblocks));
  a.per_split = (a.nblocks + splits - 1) / splits;
  a.splits = (a.nblocks + a.per_split - 1) / a.per_split;
  if (a.splits > 1 && a.splits > scratch.max_splits) die("sparse_attn: %d splits, scratch for %d", a.splits, scratch.max_splits);
  a.out = out;
  a.out_q = out_q;
  a.out_s = out_s;
  a.po = scratch.o;
  a.pml = scratch.ml;
  if (a.splits == 1) {
    launch(attn_wide_kernel, dim3(1, rows), dim3(256), kAttnWideSmem, s, pdl, a);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  launch(attn_kernel, dim3(a.splits, rows), dim3(128), kAttnSmem, s, pdl, a);
  CUDA_CHECK(cudaGetLastError());
  launch(attn_combine_kernel, dim3(rows, kHeads), dim3(kHead / 4), 0, s, pdl, (const float*)scratch.o,
         (const float*)scratch.ml, sink, pos, table, a.splits, out, out_q, out_s);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace attn
