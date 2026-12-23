// Sparse attention for prefill chunks (M5): attn::sparse_attn's math for thousands of rows.
//
// Each row is 16 heads (MMA M = 16) against its own 640 keys (2 window blocks of 64, fp8 + ue8m0/32,
// then kmax/64 blocks of selected entries, e2m1 + e4m3/16). With M = 16 the tensor cores starve on
// operand traffic if keys are widened to bf16 in shared memory (the decode kernel's 3 x 64 KB per block),
// so here a block's keys stay packed in shared memory (cp.async, two stages) and every warp widens just
// the operands it needs to f16 in registers (cvt e4m3x2 / e2m1x2 -> f16x2, times the scale in f16: exact
// for these formats; q and P are bf16 values, exact in f16 too). The 8 warps split a 64-key block twice:
//   QK  warp w = (kg = w>>1, dg = w&1): keys 16kg..+15 over dims 256dg..+255, q in registers (64 regs,
//       k-dims permuted so each lane reads 64 contiguous code bits per key); the two dim halves add their
//       partial scores through shared memory (a pair barrier, not the whole CTA).
//   PV  warp w: output dims 64w..+63 for all 64 keys, P (bf16-rounded) from shared memory.
// Online softmax as the reference (fp32 sums, P rounded to bf16, sink in the denominator) with a lazy
// running max: P is taken against the current reference max m and only when a block's max exceeds
// m + 8 does the CTA agree on a new max (one extra barrier), so most blocks need two CTA barriers.
// One CTA (99 KB of shared memory) per SM walks its rows; the next block's keys and the next row's q and
// topk are prefetched while the current block computes.
#include <algorithm>
#include <cmath>

#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/pa_common.cuh"
#include "kernels/prefill_attn.h"

namespace dsk {
namespace {

using attn::kHead;
using attn::kHeads;
using attn::kRope;
using attn::kWindow;

constexpr int kThreads = 256;
constexpr int kBlk = 64;      // keys per block
constexpr int kMaxK = 512;    // compressed entries per row
constexpr float kLazy = 8.0f;  // P may reach e^8 before the reference max moves

constexpr int kCodeB = kBlk * 512;  // a block's packed keys, 512 B (fp8) or 256 B (fp4) per key row
constexpr int kSclB = kBlk * 32;    // scales, 16 B (fp8) or 32 B (fp4) per key
constexpr int kPS = kBlk + 8;       // P row stride (halves)
constexpr int kOffCode = 0;
constexpr int kOffScl = kOffCode + 2 * kCodeB;
constexpr int kOffValid = kOffScl + 2 * kSclB;
constexpr int kOffQ = kOffValid + 2 * kBlk;
constexpr int kOffTk = kOffQ + kHeads * kHead * 2;
constexpr int kOffSx = kOffTk + kMaxK * 4;
constexpr int kOffRed = kOffSx + 8 * 32 * 8 * 4;
constexpr int kOffP = kOffRed + 2 * 4 * kHeads * 4;
constexpr int kOffTab = kOffP + kHeads * kPS * 2;  // RoPE cos/sin of dims 448..511 at a row's pos, 2 slots
constexpr int kSmem = kOffTab + 2 * (kRope / 2) * 8;
static_assert(kSmem <= 101376, "shared memory");

// 16-byte chunk c of key row k: the low three chunk bits XORed with k and with bit 3 of c, so the QK reads
// (2 keys x 4 dim groups per phase) and the PV reads (4 keys x 2 chunks per phase) hit distinct banks.
__device__ __forceinline__ int swz(int k, int c) { return c ^ ((k ^ ((c >> 2) & 2)) & 7); }
// q staging: chunk c (of 64) of head h
__device__ __forceinline__ int qswz(int h, int c) { return c ^ (((c >> 3) ^ (h << 2)) & 7); }

struct PArgs {
  const uint16_t* q;
  const int* pos;
  int rows;
  const float2* table;
  attn::Window win;
  attn::Compressed ckv;
  const int* topk;
  int kmax, nb, win_lo;
  const float* sink;
  float scale;
  uint16_t* out;
  const int* seg_base;  // Wave 7B-1: optional [rows] linear key base per session (when set, key slot = seg_base[r] + kp)
  const int* seg_lo;    // Wave 10C: optional [rows] per-row window lower bound (packed CED replay)
};

// block b of row r into stage st: b < 2 the window (positions pos-127+64b+k from wlo on), else topk
// entries 64(b-2)+k.
// Invalid keys are zero-filled (their scores are masked; zero codes keep P*V finite).
__device__ __forceinline__ void issue_block(const PArgs& a, uint8_t* sm, int p, int b, int st, int sbase = 0,
                                            int cslot = 0, int wlo = 0) {
  const int tid = threadIdx.x;
  uint8_t* cod = sm + kOffCode + st * kCodeB;
  uint8_t* scl = sm + kOffScl + st * kSclB;
  uint8_t* val = sm + kOffValid + st * kBlk;
  if (b < 2) {
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = p - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= wlo;
      const size_t slot = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + k * 32, a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      const uint8_t* ckv_kv = a.ckv.kv + (size_t)cslot * a.ckv.kv_stride;
      const uint8_t* ckv_sc = a.ckv.sc + (size_t)cslot * a.ckv.sc_stride;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, ckv_kv + e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, ckv_sc + e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}
// row r's q (head-group hg of NG), and its RoPE table row (pos p) into table slot `slot`
template <int NG>
__device__ __forceinline__ void issue_q(const PArgs& a, uint8_t* sm, int r, int hg, int p, int slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + ((size_t)r * NG + hg) * kHeads * kHead);
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(sm + kOffQ + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + kOffTab + slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}
__device__ __forceinline__ void issue_tk(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + kOffTk + i * 16, src + i * 4, true);
}

// q fragments of warp half dg: k-step s holds dims 256dg + 64t + 4s .. +3 (pairs at MMA k 2t / 2t+8) of
// heads g (a0, a2) and g+8 (a1, a3); RoPE at pos on dims 448..511, rounded to bf16, then f16 (exact).
__device__ __forceinline__ void load_q(const uint8_t* sm, const float2* tb, int dg, uint32_t (&qa)[16][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(sm + kOffQ + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

// partial scores of keys 16kg..+15 (n-tiles j: keys 16kg + 8j + g) over dims 256dg..+255
template <bool FP8>
__device__ __forceinline__ void qk_block(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                         const uint32_t (&qa)[16][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    if constexpr (FP8) {  // 64 bytes: dims 64t..+63 of the half; ue8m0 per 32
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      uint32_t h0 = pa::ue8m0_h(e2 & 0xff), h1 = pa::ue8m0_h(e2 >> 8);
      h0 |= h0 << 16;
      h1 |= h1 << 16;
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 2], s & 3), hs = s < 8 ? h0 : h1;
        pa::mma_f16(acc[j], qa[s], pa::hmul2(pa::e4m3x2_h2(wd), hs), pa::hmul2(pa::e4m3x2_h2(wd >> 16), hs));
      }
    } else {  // 32 bytes: dims 64t..+63 of the half, low nibble first; e4m3 per 16
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xff;
        hs[q] = pa::e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        pa::mma_f16(acc[j], qa[s], pa::hmul2(pa::e2m1x2_h2(wd), hs[s >> 2]), pa::hmul2(pa::e2m1x2_h2(wd >> 8), hs[s >> 2]));
      }
    }
  }
}

// O[16 heads][dims 64w..+63] += P[16][64] V[64][...]: n-tile n, column c <-> dim 64w + 8c + n
template <bool FP8>
__device__ __forceinline__ void pv_block(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                         float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af[4];
    pa::ldsm_x4(af, ps + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {  // 8 bytes per key: dims 64w + 8g .. +7
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[ks[i] * 32 + 2 * w + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        pa::mma_f16(o[n], af, pa::hmul2(pa::e4m3x2_h2(x01), s01), pa::hmul2(pa::e4m3x2_h2(x23), s23));
      }
    } else {  // 4 bytes per key: dims 64w + 8g .. +7
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      // byte i of e: (nibble 2i of key a, nibble 2i of key b); of od: nibbles 2i+1
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        pa::mma_f16(o[n], af, pa::hmul2(pa::e2m1x2_h2(x01), s01), pa::hmul2(pa::e2m1x2_h2(x23), s23));
      }
    }
  }
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  return (uint32_t)attn::f2bf(lo) | (uint32_t)attn::f2bf(hi) << 16;
}
// o (bf16) of dims (d, d+1), the inverse RoPE on dims 448..511 applied to the bf16 values (as decode)
__device__ __forceinline__ uint32_t finish_pair(float x0, float x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
  return pack_bf16(x0, x1);
}

template <int NG>
__global__ void __launch_bounds__(kThreads, 1) attn_p_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + kOffSx);
  float* red_m = reinterpret_cast<float*>(sm + kOffRed);
  float* red_l = red_m + 4 * kHeads;
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOffP);
  const int hg = NG == 1 ? 0 : (gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NG));
  const int bx = NG == 1 ? (int)blockIdx.x : (gridDim.y > 1 ? (int)blockIdx.y : (int)(blockIdx.x / NG));
  const int G  = NG == 1 ? (int)gridDim.x  : (gridDim.y > 1 ? (int)gridDim.y  : (int)(gridDim.x / NG));
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  const int nitems = nrows * a.nb;
  if (nitems == 0) return;
  // positions of this row and the next (read a row ahead: the window loads and the q / table prefetch
  // need them before their row starts)
  int p_cur = __ldg(a.pos + bx), p_nxt = bx + G < a.rows ? __ldg(a.pos + bx + G) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int s_nxt = (a.seg_base && bx + G < a.rows) ? __ldg(a.seg_base + bx + G) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int c_nxt = (a.ckv.slot && bx + G < a.rows) ? __ldg(a.ckv.slot + bx + G) : 0;
  int w_cur = a.seg_lo ? __ldg(a.seg_lo + bx) : a.win_lo;
  int w_nxt = (a.seg_lo && bx + G < a.rows) ? __ldg(a.seg_lo + bx + G) : a.win_lo;
  issue_q<NG>(a, sm, bx, hg, p_cur, 0);
  issue_block(a, sm, p_cur, 0, 0, s_cur, c_cur, w_cur);
  pa::cp_commit();

  uint32_t qa[16][4];
  float o[8][4];
  float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;  // heads g, g+8 (every warp keeps the same copy)
  for (int it = 0; it < nitems; ++it) {
    const int ri = it / a.nb, b = it - ri * a.nb, r = bx + ri * G, st = it & 1;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOffTab + (ri & 1) * kRope * 4);
    if (b == 0 && ri > 0) {
      p_cur = p_nxt;
      p_nxt = r + G < a.rows ? __ldg(a.pos + r + G) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && r + G < a.rows) ? __ldg(a.seg_base + r + G) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && r + G < a.rows) ? __ldg(a.ckv.slot + r + G) : 0;
      w_cur = w_nxt;
      w_nxt = (a.seg_lo && r + G < a.rows) ? __ldg(a.seg_lo + r + G) : a.win_lo;
    }
    pa::cp_wait_all();
    __syncthreads();
    if (b == 0) {
      load_q(sm, tb, dg, qa);
#pragma unroll
      for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
      m0 = m1 = -1e30f;
      l0 = l1 = 0.f;
    }
    // prefetch the next block; with block 0 this row's topk (first read by block 1's prefetch), with
    // block 1 the next row's q (this row's was read at block 0)
    if (it + 1 < nitems)
      issue_block(a, sm, b + 1 < a.nb ? p_cur : p_nxt, b + 1 < a.nb ? b + 1 : 0, st ^ 1,
                  b + 1 < a.nb ? s_cur : s_nxt, b + 1 < a.nb ? c_cur : c_nxt,
                  b + 1 < a.nb ? w_cur : w_nxt);
    if (b == 0 && a.kmax > 0) issue_tk(a, sm, r);
    if (b == 1 && r + G < a.rows) issue_q<NG>(a, sm, r + G, hg, p_nxt, (ri + 1) & 1);
    pa::cp_commit();

    const uint8_t* cod = sm + kOffCode + st * kCodeB;
    const uint8_t* scl = sm + kOffScl + st * kSclB;
    const uint8_t* val = sm + kOffValid + st * kBlk;
    float s[2][4];
    if (b < 2)
      qk_block<true>(cod, scl, kg, dg, qa, s);
    else
      qk_block<false>(cod, scl, kg, dg, qa, s);
    {  // the two dim halves of a key group add their partial scores
      float* mine = sx + (w * 32 + lane) * 8;
      *reinterpret_cast<float4*>(mine) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 o0 = *reinterpret_cast<const float4*>(oth), o1 = *reinterpret_cast<const float4*>(oth + 4);
      s[0][0] = __fadd_rn(s[0][0], o0.x);
      s[0][1] = __fadd_rn(s[0][1], o0.y);
      s[0][2] = __fadd_rn(s[0][2], o0.z);
      s[0][3] = __fadd_rn(s[0][3], o0.w);
      s[1][0] = __fadd_rn(s[1][0], o1.x);
      s[1][1] = __fadd_rn(s[1][1], o1.y);
      s[1][2] = __fadd_rn(s[1][2], o1.z);
      s[1][3] = __fadd_rn(s[1][3], o1.w);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
        s[j][e] = val[key] ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
        if (e < 2)
          mx0 = fmaxf(mx0, s[j][e]);
        else
          mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    if (dg == 0 && t == 0) {
      red_m[kg * kHeads + g] = mx0;
      red_m[kg * kHeads + g + 8] = mx1;
    }
    // P = exp(s - m) rounded to bf16 into ps (dim half 0 writes), block sums of the fp32 p into red_l
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], mm0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], mm1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        if (dg == 0) {
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pa::pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
        }
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (dg == 0 && t == 0) {
        red_l[kg * kHeads + g] = sum0;
        red_l[kg * kHeads + g + 8] = sum1;
      }
    };
    if (b > 0) make_p(m0, m1);
    if (__syncthreads_or(b == 0 || mx0 > m0 + kLazy || mx1 > m1 + kLazy)) {  // rare after block 0: move the max
      float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
        bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
      }
      const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
      const float al0 = expf(__fsub_rn(m0, mn0)), al1 = expf(__fsub_rn(m1, mn1));
      l0 = __fmul_rn(l0, al0);
      l1 = __fmul_rn(l1, al1);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        o[n][0] = __fmul_rn(o[n][0], al0);
        o[n][1] = __fmul_rn(o[n][1], al0);
        o[n][2] = __fmul_rn(o[n][2], al1);
        o[n][3] = __fmul_rn(o[n][3], al1);
      }
      m0 = mn0;
      m1 = mn1;
      make_p(m0, m1);
      __syncthreads();
    }
    l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHeads + g]), red_l[2 * kHeads + g]),
                                 red_l[3 * kHeads + g]));
    l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHeads + g + 8]), red_l[2 * kHeads + g + 8]),
                                 red_l[3 * kHeads + g + 8]));
    if (b < 2)
      pv_block<true>(cod, scl, ps, w, o);
    else
      pv_block<false>(cod, scl, ps, w, o);

    if (b == a.nb - 1) {  // finish the row: sink, normalise, bf16, inverse RoPE
      const float d0 = __fadd_rn(l0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), m0)));
      const float d1 = __fadd_rn(l1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), m1)));
      const int dbase = 64 * w + 16 * t;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float dd = hh ? d1 : d0;
        uint32_t wv[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          wv[i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh], dd), __fdiv_rn(o[2 * i + 1][2 * hh], dd), dbase + 2 * i, tb);
          wv[4 + i] = finish_pair(__fdiv_rn(o[2 * i][2 * hh + 1], dd), __fdiv_rn(o[2 * i + 1][2 * hh + 1], dd),
                                  dbase + 8 + 2 * i, tb);
        }
        uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * NG + hg) * kHeads + g + 8 * hh) * kHead + dbase);
        dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
      }
    }
  }
}

// ---- 32-head (2 head-group) fused DP kernel -----------------------------------------------------
// Reuses every KV cp.async, SMEM read, and FP4/FP8 -> FP16 dequant across 32 heads (2 x 16).
// FP8 window blocks (b = 0, 1) use single-buffered 32 KB cod; FP4 compressed blocks (b = 2..9,
// 80% of blocks) use double-buffered 2 x 16 KB cod (256 B/key stride). Total SMEM = 85.6 KB.
constexpr int k32CodeB = kBlk * 512;      // 32 KB (holds 1 FP8 block or 2 double-buffered FP4 blocks)
constexpr int k32Fp4B = kBlk * 256;       // 16 KB per FP4 stage
constexpr int k32OffCode = 0;
constexpr int k32OffScl = k32OffCode + k32CodeB;
constexpr int k32OffValid = k32OffScl + 3 * kSclB;
constexpr int k32OffQ = k32OffValid + 3 * kBlk;
constexpr int k32OffTk = k32OffQ + 2 * kHeads * kHead * 2;
constexpr int k32OffSx = k32OffTk + kMaxK * 4;
constexpr int k32OffRed = k32OffSx + 8 * 32 * 8 * 4;
constexpr int k32OffP = k32OffRed + 2 * 2 * 4 * kHeads * 4;
constexpr int k32ScratchEnd = (k32OffP + 2 * kHeads * kPS * 2 > k32OffSx + 17408)
                                  ? (k32OffP + 2 * kHeads * kPS * 2)
                                  : (k32OffSx + 17408);
constexpr int k32OffTab = (k32ScratchEnd + 15) & ~15;
constexpr int k32OffQ4 = k32OffTab + 2 * (kRope / 2) * 8;
constexpr int k32Smem = k32OffQ4 + 8192 + 1024;
static_assert(k32Smem <= 101376, "32-head shared memory");
static_assert(k32Fp4B <= 2 * kHeads * kHead * 2, "stage 2 cod fits in dead k32OffQ");
static_assert(k32Fp4B <= kHeads * kHead * 2, "stage 2 cod fits in upper half of k32OffQ");
static_assert(2 * 2 * 4 * kHeads * 4 + 2 * kHeads * kPS * 2 <= 8192 + 1024, "alt red+P fits in dead k32OffQ4");

// ---- sm_121a ISA micro-optimizations (bit-exact to the software sequences they replace) ----
__device__ __forceinline__ uint32_t ue8m0_h2_splat34(uint32_t e) {
  const float f = __uint_as_float(e << 23);
  return pa::pack_h2(f, f);
}
__device__ __forceinline__ uint32_t ue8m0x2_h2_34(uint32_t e0, uint32_t e1) {
  return pa::pack_h2(__uint_as_float(e0 << 23), __uint_as_float(e1 << 23));
}
__device__ __forceinline__ uint32_t pack_bf16x2_34(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
__device__ __forceinline__ float ex2_approx_ftz34(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t e2m1_b0(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; .reg .b8 b0; mov.b32 {h0, h1}, %1; cvt.u8.u16 b0, h0; cvt.rn.f16x2.e2m1x2 %0, b0;}"
      : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e2m1_b2(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; .reg .b8 b2; mov.b32 {h0, h1}, %1; cvt.u8.u16 b2, h1; cvt.rn.f16x2.e2m1x2 %0, b2;}"
      : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_h0(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; mov.b32 {h0, h1}, %1; cvt.rn.f16x2.e4m3x2 %0, h0;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t e4m3_h1(uint32_t v) {
  uint32_t r;
  asm("{.reg .b16 h0, h1; mov.b32 {h0, h1}, %1; cvt.rn.f16x2.e4m3x2 %0, h1;}" : "=r"(r) : "r"(v));
  return r;
}
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s01) {
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), __low2half2(*reinterpret_cast<const __half2*>(&s01)));
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s01) {
  __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), __high2half2(*reinterpret_cast<const __half2*>(&s01)));
  return *reinterpret_cast<uint32_t*>(&h);
}
// (a & 0x0F0F0F0F) | (b & 0xF0F0F0F0): 1-instruction LOP3 (truth table 0xE4 = (A & C) | (B & ~C))
__device__ __forceinline__ uint32_t lop3_sel_nibble(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, 0x0F0F0F0F, 0xE4;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
template <bool FAST_SF>
__device__ __forceinline__ float div_norm34(float num, float dd, float inv_d) {
  // +Inf (or NaN): IEEE 1/dd == 0, so the quotient is 0; guard BEFORE the FMA so -Inf*0 never makes NaN.
  if (!(dd < INFINITY)) return 0.0f;
  if constexpr (FAST_SF) {
    return __fmul_rn(num, inv_d);
  } else {
    const float q = __fmul_rn(num, inv_d);
    return __fmaf_rn(inv_d, __fmaf_rn(-dd, q, num), q);
  }
}
__device__ __forceinline__ uint32_t finish_pair32(float x0, float x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
  }
  return pack_bf16x2_34(x0, x1);
}
__device__ __forceinline__ void finish_pair_f32(float& x0, float& x1, int d, const float2* tb) {
  const uint32_t pk = pack_bf16x2_34(x0, x1);
  x0 = __uint_as_float(pk << 16);
  x1 = __uint_as_float(pk & 0xffff0000u);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
    const uint32_t pk2 = pack_bf16x2_34(x0, x1);
    x0 = __uint_as_float(pk2 << 16);
    x1 = __uint_as_float(pk2 & 0xffff0000u);
  }
}

__device__ __forceinline__ void cp_wait1() {
  asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ uint8_t* sp3_cod(uint8_t* sm, int st) {
  return sm + (st == 2 ? k32OffQ : (k32OffCode + st * k32Fp4B));
}

// Lossless variant: stage 2 lives in the upper half of k32OffQ (free after hg1 Q -> qa1_sm).
__device__ __forceinline__ uint8_t* sp3_cod_lossless(uint8_t* sm, int st) {
  return sm + (st == 2 ? (k32OffQ + kHeads * kHead * 2) : (k32OffCode + st * k32Fp4B));
}

// Issue FP8 window block b (0 or 1) into arbitrary 32KB cod buffer + scl/val stage st (0 or 2).
__device__ __forceinline__ void issue_win32_to(const PArgs& a, uint8_t* sm, int p, int b, uint8_t* cod, int st, int sbase) {
  const int tid = threadIdx.x;
  uint8_t* scl = sm + k32OffScl + st * kSclB;
  uint8_t* val = sm + k32OffValid + st * kBlk;
  const int c = tid & 31;
  const int kp_base = p - (kWindow - 1) + kBlk * b;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int k = (tid >> 5) + 8 * it, kp = kp_base + k;
    const bool ok = kp >= a.win_lo;
    const size_t slot = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : 0;
    pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
  }
  if (tid < 64) {
    const int kp = kp_base + tid;
    const bool ok = kp >= a.win_lo;
    const size_t slot = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : 0;
    pa::cp16(scl + tid * 32, a.win.sc + slot * 16, ok);
    val[tid] = (uint8_t)ok;
  }
}

// De-diverged sparse block loader into 3-stage ring (cod: st=0/1 in k32OffCode, st=2 in k32OffQ; scl/val: st=0/1/2).
__device__ __forceinline__ void issue_sparse32(uint8_t* sm, const uint8_t* ckv_kv, const uint8_t* ckv_sc, int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sp3_cod(sm, st);
  uint8_t* scl = sm + k32OffScl + st * kSclB;
  uint8_t* val = sm + k32OffValid + st * kBlk;
  const int* tk = reinterpret_cast<const int*>(sm + k32OffTk) + kBlk * (b - 2);
  const int c = tid & 15;
  const int k0 = tid >> 4;
  int kps[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) kps[it] = tk[k0 + 16 * it];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int k = k0 + 16 * it, kp = kps[it];
    const bool ok = kp >= 0;
    const size_t e = ok ? (size_t)kp : 0;
    pa::cp16(cod + k * 256 + swz(k, c) * 16, ckv_kv + e * (kHead / 2) + c * 16, ok);
  }
  if (tid < 128) {
    const int ks = tid >> 1, sc_c = tid & 1;
    const int kp = tk[ks];
    const bool ok = kp >= 0;
    const size_t e = ok ? (size_t)kp : 0;
    pa::cp16(scl + ks * 32 + sc_c * 16, ckv_sc + e * 32 + sc_c * 16, ok);
    if (tid < 64) val[tid] = (uint8_t)(tk[tid] >= 0);
  }
}

// Lossless 3-stage sparse loader (stage 2 in upper half of k32OffQ; stages 0/1 in k32OffCode 16KB halves).
__device__ __forceinline__ void issue_sparse32_lossless(uint8_t* sm, const uint8_t* ckv_kv, const uint8_t* ckv_sc,
                                                        int b, int st) {
  const int tid = threadIdx.x;
  uint8_t* cod = sp3_cod_lossless(sm, st);
  uint8_t* scl = sm + k32OffScl + st * kSclB;
  uint8_t* val = sm + k32OffValid + st * kBlk;
  const int* tk = reinterpret_cast<const int*>(sm + k32OffTk) + kBlk * (b - 2);
  const int c = tid & 15;
  const int k0 = tid >> 4;
  int kps[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) kps[it] = tk[k0 + 16 * it];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int k = k0 + 16 * it, kp = kps[it];
    const bool ok = kp >= 0;
    const size_t e = ok ? (size_t)kp : 0;
    pa::cp16(cod + k * 256 + swz(k, c) * 16, ckv_kv + e * (kHead / 2) + c * 16, ok);
  }
  if (tid < 128) {
    const int ks = tid >> 1, sc_c = tid & 1;
    const int kp = tk[ks];
    const bool ok = kp >= 0;
    const size_t e = ok ? (size_t)kp : 0;
    pa::cp16(scl + ks * 32 + sc_c * 16, ckv_sc + e * 32 + sc_c * 16, ok);
    if (tid < 64) val[tid] = (uint8_t)(tk[tid] >= 0);
  }
}

__device__ __forceinline__ void issue_block32(const PArgs& a, uint8_t* sm, int p, int b, int st, int sbase = 0, int cslot = 0) {
  const int tid = threadIdx.x;
  uint8_t* scl = sm + k32OffScl + st * kSclB;
  uint8_t* val = sm + k32OffValid + st * kBlk;
  if (b < 2) {
    uint8_t* cod = sm + k32OffCode;  // full 32 KB for FP8 window block
    const int c = tid & 31;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int k = (tid >> 5) + 8 * it, kp = p - (kWindow - 1) + kBlk * b + k;
      const bool ok = kp >= a.win_lo;
      const size_t slot = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : 0;
      pa::cp16(cod + k * 512 + swz(k, c) * 16, a.win.kv + slot * kHead + c * 16, ok);
      if (c == 0) {
        pa::cp16(scl + k * 32, a.win.sc + slot * 16, ok);
        val[k] = ok;
      }
    }
  } else {
    uint8_t* cod = sm + k32OffCode + st * k32Fp4B;  // 16 KB stage for FP4 compressed block
    const int* tk = reinterpret_cast<const int*>(sm + k32OffTk) + kBlk * (b - 2);
    const int c = tid & 15;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[(tid >> 4) + 16 * it];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int k = (tid >> 4) + 16 * it, kp = kps[it];
      const bool ok = kp >= 0;
      const size_t e = ok ? (size_t)kp : 0;
      const uint8_t* ckv_kv = a.ckv.kv + (size_t)cslot * a.ckv.kv_stride;
      const uint8_t* ckv_sc = a.ckv.sc + (size_t)cslot * a.ckv.sc_stride;
      pa::cp16(cod + k * 256 + swz(k, c) * 16, ckv_kv + e * (kHead / 2) + c * 16, ok);
      if (c < 2) pa::cp16(scl + k * 32 + c * 16, ckv_sc + e * 32 + c * 16, ok);
      if (c == 0) val[k] = ok;
    }
  }
}

__device__ __forceinline__ void issue_q32(const PArgs& a, uint8_t* sm, int r, int hg_pair, int p, int slot) {
#pragma unroll
  for (int qh = 0; qh < 2; ++qh) {
    const int hg = 2 * hg_pair + qh;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + ((size_t)r * 4 + hg) * kHeads * kHead);
    uint8_t* dst = sm + k32OffQ + qh * (kHeads * kHead * 2);
    for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
      pa::cp16(dst + (i >> 6) * 1024 + qswz(i >> 6, i & 63) * 16, src + i * 16, true);
  }
  if (threadIdx.x < kRope / 4)
    pa::cp16(sm + k32OffTab + slot * kRope * 4 + threadIdx.x * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
}

__device__ __forceinline__ void issue_tk32(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + k32OffTk + i * 16, src + i * 4, true);
}

__device__ __forceinline__ void load_q_from(const uint8_t* qsm, const float2* tb, int dg, uint32_t (&qa)[16][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

__device__ __forceinline__ void store_q1_smem(const uint8_t* qsm, const float2* tb, int dg, uint32_t* qa1_sm) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c = 32 * dg + 8 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb[(d0 - (kHead - kRope)) / 2 + j];
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      uint32_t* p0 = qa1_sm + ((dg * 16 + 2 * i) * 4) * 32 + lane;
      uint32_t* p1 = p0 + 4 * 32;
      p0[hh * 32] = pa::pack_h2(x[0], x[1]);
      p0[(2 + hh) * 32] = pa::pack_h2(x[2], x[3]);
      p1[hh * 32] = pa::pack_h2(x[4], x[5]);
      p1[(2 + hh) * 32] = pa::pack_h2(x[6], x[7]);
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void qk_block32(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                           const uint32_t (&qa0)[16][4], const uint32_t* qa1_sm,
                                           float (&acc0)[2][4], float (&acc1)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t* q1_base = qa1_sm + dg * 16 * 4 * 32 + lane;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.f;
    acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    if constexpr (FP8) {
      const uint8_t* row = cod + k * 512;
      uint4 c[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 16 * dg + 4 * t + i) * 16);
      const uint32_t e2 = *reinterpret_cast<const uint16_t*>(scl + k * 32 + 8 * dg + 2 * t);
      const uint32_t h0 = ue8m0_h2_splat34(e2 & 0xff);
      const uint32_t h1 = ue8m0_h2_splat34(e2 >> 8);
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 2], s & 3), hs = s < 8 ? h0 : h1;
        const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(wd), hs);
        const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(wd >> 16), hs);
        pa::mma_f16(acc0[j], qa0[s], b0, b1);
        const uint32_t* qp = q1_base + s * 4 * 32;
        const uint32_t q1[4] = {qp[0], qp[32], qp[64], qp[96]};
        pa::mma_f16(acc1[j], q1, b0, b1);
      }
    } else {
      const uint8_t* row = cod + k * 256;
      uint4 c[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) c[i] = *reinterpret_cast<const uint4*>(row + swz(k, 8 * dg + 2 * t + i) * 16);
      const uint32_t e4 = *reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg + 4 * t);
      uint32_t hs[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t b = (e4 >> (8 * q)) & 0xff;
        hs[q] = pa::e4m3x2_h2(b | (b << 8));
      }
#pragma unroll
      for (int s = 0; s < 16; ++s) {
        const uint32_t wd = pa::word_of(c[s >> 3], (s & 7) >> 1) >> (16 * (s & 1));
        const uint32_t b0 = pa::hmul2(e2m1_b0(wd), hs[s >> 2]);
        const uint32_t b1 = pa::hmul2(e2m1_b0(wd >> 8), hs[s >> 2]);
        pa::mma_f16(acc0[j], qa0[s], b0, b1);
        const uint32_t* qp = q1_base + s * 4 * 32;
        const uint32_t q1[4] = {qp[0], qp[32], qp[64], qp[96]};
        pa::mma_f16(acc1[j], q1, b0, b1);
      }
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block32(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps0,
                                           const uint16_t* ps1, int w, float (&o0)[8][4], float (&o1)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af0[4], af1[4];
    pa::ldsm_x4(af0, ps0 + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    pa::ldsm_x4(af1, ps1 + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = pa::ue8m0_h(scl[ks[i] * 32 + 2 * w + (g >> 2)]);
      }
      const uint32_t s01 = sc[0] | sc[1] << 16, s23 = sc[2] | sc[3] << 16;
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(x23), s23);
        pa::mma_f16(o0[n], af0, b0, b1);
        pa::mma_f16(o1[n], af1, b0, b1);
      }
    } else {
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      const uint32_t e01 = (v[0] & 0x0F0F0F0Fu) | ((v[1] & 0x0F0F0F0Fu) << 4);
      const uint32_t o01 = ((v[0] >> 4) & 0x0F0F0F0Fu) | (v[1] & 0xF0F0F0F0u);
      const uint32_t e23 = (v[2] & 0x0F0F0F0Fu) | ((v[3] & 0x0F0F0F0Fu) << 4);
      const uint32_t o23 = ((v[2] >> 4) & 0x0F0F0F0Fu) | (v[3] & 0xF0F0F0F0u);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t x01 = ((n & 1) ? o01 : e01) >> (8 * (n >> 1)), x23 = ((n & 1) ? o23 : e23) >> (8 * (n >> 1));
        const uint32_t b0 = pa::hmul2(pa::e2m1x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e2m1x2_h2(x23), s23);
        pa::mma_f16(o0[n], af0, b0, b1);
        pa::mma_f16(o1[n], af1, b0, b1);
      }
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block32_34(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps0,
                                              const uint16_t* ps1, int w, float (&o0)[8][4], float (&o1)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int s = 0; s < kBlk / 16; ++s) {
    uint32_t af0[4], af1[4];
    pa::ldsm_x4(af0, ps0 + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    pa::ldsm_x4(af1, ps1 + (lane & 15) * kPS + 16 * s + (lane >> 4) * 8);
    const int k0 = 16 * s + 2 * t;
    const int ks[4] = {k0, k0 + 1, k0 + 8, k0 + 9};
    if constexpr (FP8) {
      const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
      uint2 v[4];
      uint32_t sc[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint2*>(cod + ks[i] * 512 + swz(ks[i], c) * 16 + off);
        sc[i] = scl[ks[i] * 32 + 2 * w + (g >> 2)];
      }
      const uint32_t s01 = ue8m0x2_h2_34(sc[0], sc[1]), s23 = ue8m0x2_h2_34(sc[2], sc[3]);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        const uint32_t sel = (n & 3) | ((4 + (n & 3)) << 4);
        const uint32_t x01 = __byte_perm(n < 4 ? v[0].x : v[0].y, n < 4 ? v[1].x : v[1].y, sel);
        const uint32_t x23 = __byte_perm(n < 4 ? v[2].x : v[2].y, n < 4 ? v[3].x : v[3].y, sel);
        const uint32_t b0 = pa::hmul2(pa::e4m3x2_h2(x01), s01);
        const uint32_t b1 = pa::hmul2(pa::e4m3x2_h2(x23), s23);
        pa::mma_f16(o0[n], af0, b0, b1);
        pa::mma_f16(o1[n], af1, b0, b1);
      }
    } else {
      const int c = 2 * w + (g >> 2), off = (g & 3) * 4;
      uint32_t v[4], sb[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = *reinterpret_cast<const uint32_t*>(cod + ks[i] * 256 + swz(ks[i], c) * 16 + off);
        sb[i] = scl[ks[i] * 32 + 4 * w + (g >> 1)];
      }
      const uint32_t s01 = pa::e4m3x2_h2(sb[0] | sb[1] << 8), s23 = pa::e4m3x2_h2(sb[2] | sb[3] << 8);
      uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
      uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
      uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
      uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
      uint32_t b0a = pa::hmul2(e2m1_b0(e01), s01), b1a = pa::hmul2(e2m1_b0(e23), s23);
      uint32_t b0b = pa::hmul2(e2m1_b2(e01), s01), b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o0[0], af0, b0a, b1a);
      pa::mma_f16(o1[0], af1, b0a, b1a);
      e01 >>= 8; e23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(e01), s01); b1a = pa::hmul2(e2m1_b0(e23), s23);
      pa::mma_f16(o0[4], af0, b0b, b1b);
      pa::mma_f16(o1[4], af1, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(e01), s01); b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o0[2], af0, b0a, b1a);
      pa::mma_f16(o1[2], af1, b0a, b1a);
      b0a = pa::hmul2(e2m1_b0(o01), s01); b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o0[6], af0, b0b, b1b);
      pa::mma_f16(o1[6], af1, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01); b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o0[1], af0, b0a, b1a);
      pa::mma_f16(o1[1], af1, b0a, b1a);
      o01 >>= 8; o23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(o01), s01); b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o0[5], af0, b0b, b1b);
      pa::mma_f16(o1[5], af1, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01); b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o0[3], af0, b0a, b1a);
      pa::mma_f16(o1[3], af1, b0a, b1a);
      pa::mma_f16(o0[7], af0, b0b, b1b);
      pa::mma_f16(o1[7], af1, b0b, b1b);
    }
  }
}

__device__ __forceinline__ uint32_t quant8_e2m1(const float x[8], float inv) {
  uint32_t b0, b1, b2, b3;
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b0) : "f"(x[1] * inv), "f"(x[0] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b1) : "f"(x[3] * inv), "f"(x[2] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b2) : "f"(x[5] * inv), "f"(x[4] * inv));
  asm("{.reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, %1, %2; cvt.u32.u8 %0, q;}"
      : "=r"(b3) : "f"(x[7] * inv), "f"(x[6] * inv));
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLazyLog2 = kLazy * kLog2E;

__device__ __forceinline__ uint64_t attn_pol_ev1() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st128_ev1(void* p, uint4 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}
__device__ __forceinline__ void st64_ev1(void* p, uint2 v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
               ::"l"(p), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}
__device__ __forceinline__ float fast_rcpf(float x) {
  // Guard +Inf so NR does not compute (+Inf * 0.0f) = NaN; IEEE-754 1 / +Inf = 0.0f.
  if (!(x < INFINITY)) return 0.0f;
  // Single Newton-Raphson step on rcp.approx -> IEEE-exact ~24-bit without CALL.REL.NOINC!
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r * (2.0f - x * r);
}
__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ uint32_t quant_e4m3x2(float a, float b, float inv) {
  uint32_t r;
  asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
      : "=r"(r) : "f"(b * inv), "f"(a * inv));
  return r;
}
__device__ __forceinline__ uint32_t quant4_e4m3(float a, float b, float c, float d, float inv) {
  return quant_e4m3x2(a, b, inv) | (quant_e4m3x2(c, d, inv) << 16);
}
__device__ __forceinline__ void finish_pair_f(float& x0, float& x1, int d, const float2* tb) {
  x0 = attn::bfround(x0);
  x1 = attn::bfround(x1);
  if (d >= kHead - kRope) {
    const float2 cs = tb[(d - (kHead - kRope)) >> 1];
    attn::rope_pair(x0, x1, cs.x, cs.y, true);
    const uint32_t pk2 = pack_bf16x2_34(x0, x1);
    x0 = __uint_as_float(pk2 << 16);
    x1 = __uint_as_float(pk2 & 0xffff0000u);
  }
}

template <int kOutFmt>
__global__ void __launch_bounds__(kThreads, 1) attn_p32_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + k32OffSx);
  float* red_m0 = reinterpret_cast<float*>(sm + k32OffRed);
  float* red_m1 = red_m0 + 4 * kHeads;
  float* red_l0 = red_m1 + 4 * kHeads;
  float* red_l1 = red_l0 + 4 * kHeads;
  uint16_t* ps0 = reinterpret_cast<uint16_t*>(sm + k32OffP);
  uint16_t* ps1 = ps0 + kHeads * kPS;
  const int hg_pair = (int)(blockIdx.x & 1);
  const int bx = (int)(blockIdx.x >> 1);
  const int G = (int)(gridDim.x >> 1);
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + bx);
  int p_nxt = bx + G < a.rows ? __ldg(a.pos + bx + G) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int s_nxt = (a.seg_base && bx + G < a.rows) ? __ldg(a.seg_base + bx + G) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int c_nxt = (a.ckv.slot && bx + G < a.rows) ? __ldg(a.ckv.slot + bx + G) : 0;
  issue_q32(a, sm, bx, hg_pair, p_cur, 0);
  issue_block32(a, sm, p_cur, 0, 0, s_cur, c_cur);
  if (a.kmax > 0) issue_tk32(a, sm, bx);
  pa::cp_commit();

  uint32_t qa0[16][4];
  uint32_t* qa1_sm = reinterpret_cast<uint32_t*>(sm + k32OffQ);
  float o0[8][4], o1[8][4];
  float m0[2], m1[2], l0[2], l1[2];

  auto softmax_one = [&](float (&s)[2][4], const uint8_t* val, uint16_t* ps, float* red_m, float* red_l, int b,
                         float& rm0, float& rm1, float& rl0, float& rl1, float (&oo)[8][4]) {
    {
      float* mine = sx + (w * 32 + lane) * 8;
      *reinterpret_cast<float4*>(mine) = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
      *reinterpret_cast<float4*>(mine + 4) = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 u0 = *reinterpret_cast<const float4*>(oth), u1 = *reinterpret_cast<const float4*>(oth + 4);
      s[0][0] = __fadd_rn(s[0][0], u0.x), s[0][1] = __fadd_rn(s[0][1], u0.y);
      s[0][2] = __fadd_rn(s[0][2], u0.z), s[0][3] = __fadd_rn(s[0][3], u0.w);
      s[1][0] = __fadd_rn(s[1][0], u1.x), s[1][1] = __fadd_rn(s[1][1], u1.y);
      s[1][2] = __fadd_rn(s[1][2], u1.z), s[1][3] = __fadd_rn(s[1][3], u1.w);
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int key = 16 * kg + 8 * j + 2 * t + (e & 1);
        s[j][e] = val[key] ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
        else mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    if (dg == 0 && t == 0) red_m[kg * kHeads + g] = mx0, red_m[kg * kHeads + g + 8] = mx1;
    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], mm0))), p1 = attn::bfround(expf(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], mm1))), p3 = attn::bfround(expf(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        if (dg == 0) {
          const int col = 16 * kg + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(ps + g * kPS + col) = pa::pack_h2(p0, p1);
          *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
        }
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (dg == 0 && t == 0) red_l[kg * kHeads + g] = sum0, red_l[kg * kHeads + g + 8] = sum1;
    };
    if (b > 0) make_p(rm0, rm1);
    if (__syncthreads_or(b == 0 || mx0 > rm0 + kLazy || mx1 > rm1 + kLazy)) {
      float bm0 = red_m[g], bm1 = red_m[g + 8];
#pragma unroll
      for (int q = 1; q < 4; ++q) {
        bm0 = fmaxf(bm0, red_m[q * kHeads + g]);
        bm1 = fmaxf(bm1, red_m[q * kHeads + g + 8]);
      }
      const float mn0 = fmaxf(rm0, bm0), mn1 = fmaxf(rm1, bm1);
      const float al0 = expf(__fsub_rn(rm0, mn0)), al1 = expf(__fsub_rn(rm1, mn1));
      rl0 = __fmul_rn(rl0, al0), rl1 = __fmul_rn(rl1, al1);
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        oo[n][0] = __fmul_rn(oo[n][0], al0), oo[n][1] = __fmul_rn(oo[n][1], al0);
        oo[n][2] = __fmul_rn(oo[n][2], al1), oo[n][3] = __fmul_rn(oo[n][3], al1);
      }
      rm0 = mn0, rm1 = mn1;
      make_p(rm0, rm1);
      __syncthreads();
    }
    rl0 = __fadd_rn(rl0, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g], red_l[kHeads + g]), red_l[2 * kHeads + g]),
                                   red_l[3 * kHeads + g]));
    rl1 = __fadd_rn(rl1, __fadd_rn(__fadd_rn(__fadd_rn(red_l[g + 8], red_l[kHeads + g + 8]), red_l[2 * kHeads + g + 8]),
                                   red_l[3 * kHeads + g + 8]));
  };

  for (int ri = 0; ri < nrows; ++ri) {
    const int r = bx + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + k32OffTab + (ri & 1) * kRope * 4);
    if (ri > 0) {
      p_cur = p_nxt;
      p_nxt = r + G < a.rows ? __ldg(a.pos + r + G) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && r + G < a.rows) ? __ldg(a.seg_base + r + G) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && r + G < a.rows) ? __ldg(a.ckv.slot + r + G) : 0;
    }
    for (int b = 0; b < a.nb; ++b) {
      const int st = b < 2 ? 0 : (b & 1);
      pa::cp_wait_all();
      __syncthreads();
      if (b == 0) {
        load_q_from(sm + k32OffQ, tb, dg, qa0);
        __syncthreads();  // all warps done reading sm + k32OffQ (hg0)
        if (kg == 0) store_q1_smem(sm + k32OffQ + kHeads * kHead * 2, tb, dg, qa1_sm);
        __syncthreads();  // qa1_sm ready in [k32OffQ .. k32OffQ + 16KB)
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          o0[n][0] = o0[n][1] = o0[n][2] = o0[n][3] = 0.f;
          o1[n][0] = o1[n][1] = o1[n][2] = o1[n][3] = 0.f;
        }
        m0[0] = m0[1] = m1[0] = m1[1] = -1e30f;
        l0[0] = l0[1] = l1[0] = l1[1] = 0.f;
      }
      // Double-buffer FP4 blocks (b >= 2 -> prefetch b + 1 into st ^ 1); window blocks (b = 0, 1)
      // reuse full 32 KB cod so their next block is issued right after pv_block finishes.
      if (b >= 2 && b + 1 < a.nb) {
        issue_block32(a, sm, p_cur, b + 1, st ^ 1, s_cur, c_cur);
        pa::cp_commit();
      }
      const uint8_t* cod = b < 2 ? (sm + k32OffCode) : (sm + k32OffCode + st * k32Fp4B);
      const uint8_t* scl = sm + k32OffScl + st * kSclB;
      const uint8_t* val = sm + k32OffValid + st * kBlk;
      float s0[2][4], s1[2][4];
      if (b < 2) qk_block32<true>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
      else qk_block32<false>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
      if (b + 1 == a.nb && r + G < a.rows) {
        // Done reading qa1_sm for row r; prefetch next row's Q overlapped with softmax + pv + write_hg
        __syncthreads();
        issue_q32(a, sm, r + G, hg_pair, p_nxt, (ri + 1) & 1);
        pa::cp_commit();
      }
      softmax_one(s0, val, ps0, red_m0, red_l0, b, m0[0], m1[0], l0[0], l1[0], o0);
      softmax_one(s1, val, ps1, red_m1, red_l1, b, m0[1], m1[1], l0[1], l1[1], o1);
      if (b < 2) pv_block32_34<true>(cod, scl, ps0, ps1, w, o0, o1);
      else pv_block32_34<false>(cod, scl, ps0, ps1, w, o0, o1);
      if (b < 2 && b + 1 < a.nb) {
        __syncthreads();  // pv_block done reading cod[0..32KB)
        issue_block32(a, sm, p_cur, b + 1, (b + 1) < 2 ? 0 : ((b + 1) & 1), s_cur, c_cur);
        pa::cp_commit();
      }
    }
    // Finish row r: write both head-groups
    const int dbase = 64 * w + 16 * t;
    auto write_hg = [&](int qh, float (&oo)[8][4], float rl0, float rl1, float rm0, float rm1) {
      const int hg = 2 * hg_pair + qh;
      const float d0 = __fadd_rn(rl0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), rm0)));
      const float d1 = __fadd_rn(rl1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), rm1)));
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if constexpr (kOutFmt > 0) {
          const float dd = hh ? d1 : d0;
          const float idd = (dd < INFINITY) ? __fdiv_rn(1.0f, dd) : 0.0f;
          float fx[16];
          float mx = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float x0 = div_norm34<true>(oo[2 * i][2 * hh], dd, idd);
            float x1 = div_norm34<true>(oo[2 * i + 1][2 * hh], dd, idd);
            finish_pair_f32(x0, x1, dbase + 2 * i, tb);
            fx[2 * i] = x0; fx[2 * i + 1] = x1;
            mx = fmaxf(mx, fmaxf(fabsf(x0), fabsf(x1)));
            float y0 = div_norm34<true>(oo[2 * i][2 * hh + 1], dd, idd);
            float y1 = div_norm34<true>(oo[2 * i + 1][2 * hh + 1], dd, idd);
            finish_pair_f32(y0, y1, dbase + 8 + 2 * i, tb);
            fx[8 + 2 * i] = y0; fx[8 + 2 * i + 1] = y1;
            mx = fmaxf(mx, fmaxf(fabsf(y0), fabsf(y1)));
          }
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          const size_t hrow = ((size_t)r * 4 + hg) * kHeads + g + 8 * hh;
          const uint64_t pol_o = attn_pol_ev1();
          if constexpr (kOutFmt == 2) {
            const uint32_t sb = act_scale_byte_fp4(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint32_t q0 = quant8_e2m1(fx, inv);
            const uint32_t q1 = quant8_e2m1(fx + 8, inv);
            uint8_t* oq4 = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os4 = oq4 + (size_t)a.rows * (4 * kHeads * (kHead / 2));
            st64_ev1(oq4 + hrow * (kHead / 2) + (dbase >> 1), make_uint2(q0, q1), pol_o);
            if ((t & 1) == 0) os4[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          } else {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            uint32_t q0 = quant4_e4m3(fx[0], fx[1], fx[2], fx[3], inv);
            uint32_t q1 = quant4_e4m3(fx[4], fx[5], fx[6], fx[7], inv);
            uint32_t q2 = quant4_e4m3(fx[8], fx[9], fx[10], fx[11], inv);
            uint32_t q3 = quant4_e4m3(fx[12], fx[13], fx[14], fx[15], inv);
            uint8_t* oq = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os = oq + (size_t)a.rows * (4 * kHeads * kHead);
            st128_ev1(oq + hrow * kHead + dbase, make_uint4(q0, q1, q2, q3), pol_o);
            if ((t & 1) == 0) os[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          }
        } else {
          const float dd = hh ? d1 : d0;
          const float idd = (dd < INFINITY) ? __fdiv_rn(1.0f, dd) : 0.0f;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair32(div_norm34<false>(oo[2 * i][2 * hh], dd, idd),
                                  div_norm34<false>(oo[2 * i + 1][2 * hh], dd, idd), dbase + 2 * i, tb);
            wv[4 + i] = finish_pair32(div_norm34<false>(oo[2 * i][2 * hh + 1], dd, idd),
                                      div_norm34<false>(oo[2 * i + 1][2 * hh + 1], dd, idd), dbase + 8 + 2 * i, tb);
          }
          uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * 4 + hg) * kHeads + g + 8 * hh) * kHead + dbase);
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
          dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
        }
      }
    };
    write_hg(0, o0, l0[0], l1[0], m0[0], m1[0]);
    write_hg(1, o1, l0[1], l1[1], m0[1], m1[1]);
    if (ri + 1 < nrows) {
      __syncthreads();  // done with cod and tk of row r; issue b=0 + tk of row r+G
      issue_block32(a, sm, p_nxt, 0, 0, s_nxt, c_nxt);
      if (a.kmax > 0) issue_tk32(a, sm, r + G);
      pa::cp_commit();
    }
  }
}

// ---- Wave B Track 1: lossless 32-head fused DP kernel (DSGB10_PF_ATTN32=2) ---------------------------
// 100% exact BF16 Q, pure IEEE expf, exact div_norm34 with +Inf guard. Contiguous row partition
// (r0+ri) for L2 reuse, reverse window order ([p-63..p] first), DG-split single-barrier softmax,
// 3-stage sparse ring (stage 2 in upper half of k32OffQ) and double-buffered red/ps in dead k32OffQ4.
// ---------------------------------------------------------------------------------------------------
template <int kOutFmt>
__global__ void __launch_bounds__(kThreads, 1) attn_p32_v2_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + k32OffSx);
  float* red_m0 = reinterpret_cast<float*>(sm + k32OffRed);
  uint16_t* ps0 = reinterpret_cast<uint16_t*>(sm + k32OffP);
  uint16_t* ps1 = ps0 + kHeads * kPS;
  const int hg_pair = (int)(blockIdx.x & 1);
  const int bx = (int)(blockIdx.x >> 1);
  const int G = (int)(gridDim.x >> 1);
  const int q_rows = a.rows / G, rem_rows = a.rows % G;
  const int r0 = bx * q_rows + (bx < rem_rows ? bx : rem_rows);
  const int nrows = q_rows + (bx < rem_rows ? 1 : 0);
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + r0);
  int p_nxt = 1 < nrows ? __ldg(a.pos + r0 + 1) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + r0) : 0;
  int s_nxt = (a.seg_base && 1 < nrows) ? __ldg(a.seg_base + r0 + 1) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + r0) : 0;
  int c_nxt = (a.ckv.slot && 1 < nrows) ? __ldg(a.ckv.slot + r0 + 1) : 0;
  issue_q32(a, sm, r0, hg_pair, p_cur, 0);
  // Reverse window order: b == 0 is the most recent 64 tokens [p-63..p] (block index 1 of the 128 window).
  issue_win32_to(a, sm, p_cur, 1, sm + k32OffCode, 0, s_cur);
  if (a.kmax > 0) issue_tk32(a, sm, r0);
  pa::cp_commit();

  uint32_t qa0[16][4];
  uint32_t* qa1_sm = reinterpret_cast<uint32_t*>(sm + k32OffQ);
  float o0[8][4], o1[8][4];
  float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f}, l0[2] = {0.f, 0.f}, l1[2] = {0.f, 0.f};

  // DG-split single-barrier exact softmax: dg==0 warps own hg0, dg==1 warps own hg1.
  auto softmax_split_exact = [&](float (&s0)[2][4], float (&s1)[2][4], const uint8_t* val, int b,
                                 float* rm0_buf, uint16_t* ps0_buf, bool wait_cp_before_bar) {
    float* r_m0 = rm0_buf;
    float* r_m1 = r_m0 + 4 * kHeads;
    float* r_l0 = r_m1 + 4 * kHeads;
    float* r_l1 = r_l0 + 4 * kHeads;
    uint16_t* p_s0 = ps0_buf;
    uint16_t* p_s1 = p_s0 + kHeads * kPS;
    float s[2][4];
    {
      float* mine = sx + (w * 32 + lane) * 8;
      if (dg == 0) {
        *reinterpret_cast<float4*>(mine) = make_float4(s1[0][0], s1[0][1], s1[0][2], s1[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s1[1][0], s1[1][1], s1[1][2], s1[1][3]);
      } else {
        *reinterpret_cast<float4*>(mine) = make_float4(s0[0][0], s0[0][1], s0[0][2], s0[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s0[1][0], s0[1][1], s0[1][2], s0[1][3]);
      }
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 u0 = *reinterpret_cast<const float4*>(oth);
      const float4 u1 = *reinterpret_cast<const float4*>(oth + 4);
      if (dg == 0) {
        s[0][0] = __fadd_rn(s0[0][0], u0.x); s[0][1] = __fadd_rn(s0[0][1], u0.y);
        s[0][2] = __fadd_rn(s0[0][2], u0.z); s[0][3] = __fadd_rn(s0[0][3], u0.w);
        s[1][0] = __fadd_rn(s0[1][0], u1.x); s[1][1] = __fadd_rn(s0[1][1], u1.y);
        s[1][2] = __fadd_rn(s0[1][2], u1.z); s[1][3] = __fadd_rn(s0[1][3], u1.w);
      } else {
        s[0][0] = __fadd_rn(s1[0][0], u0.x); s[0][1] = __fadd_rn(s1[0][1], u0.y);
        s[0][2] = __fadd_rn(s1[0][2], u0.z); s[0][3] = __fadd_rn(s1[0][3], u0.w);
        s[1][0] = __fadd_rn(s1[1][0], u1.x); s[1][1] = __fadd_rn(s1[1][1], u1.y);
        s[1][2] = __fadd_rn(s1[1][2], u1.z); s[1][3] = __fadd_rn(s1[1][3], u1.w);
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool ok = val[16 * kg + 8 * j + 2 * t + (e & 1)] != 0;
        s[j][e] = ok ? __fmul_rn(s[j][e], a.scale) : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
        else mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    float* my_rm = dg ? r_m1 : r_m0;
    float* my_rl = dg ? r_l1 : r_l0;
    uint16_t* my_ps = dg ? p_s1 : p_s0;
    if (t == 0) { my_rm[kg * kHeads + g] = mx0; my_rm[kg * kHeads + g + 8] = mx1; }

    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(expf(__fsub_rn(s[j][0], mm0)));
        const float p1 = attn::bfround(expf(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(expf(__fsub_rn(s[j][2], mm1)));
        const float p3 = attn::bfround(expf(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        const int col = 16 * kg + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(my_ps + g * kPS + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(my_ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (t == 0) { my_rl[kg * kHeads + g] = sum0; my_rl[kg * kHeads + g + 8] = sum1; }
    };

    const float cur_m0 = dg ? m0[1] : m0[0];
    const float cur_m1 = dg ? m1[1] : m1[0];
    if (b > 0) make_p(cur_m0, cur_m1);
    if (wait_cp_before_bar) pa::cp_wait_all();
    if (__syncthreads_or(b == 0 || mx0 > cur_m0 + kLazy || mx1 > cur_m1 + kLazy)) {
      auto rescale_o = [&](const float* rm_sm, float& rm0, float& rm1, float& rl0, float& rl1, float (&oo)[8][4]) {
        float bm0 = rm_sm[g], bm1 = rm_sm[g + 8];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
          bm0 = fmaxf(bm0, rm_sm[q * kHeads + g]);
          bm1 = fmaxf(bm1, rm_sm[q * kHeads + g + 8]);
        }
        const float mn0 = fmaxf(rm0, bm0), mn1 = fmaxf(rm1, bm1);
        const float al0 = expf(__fsub_rn(rm0, mn0)), al1 = expf(__fsub_rn(rm1, mn1));
        rl0 = __fmul_rn(rl0, al0); rl1 = __fmul_rn(rl1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          oo[n][0] = __fmul_rn(oo[n][0], al0); oo[n][1] = __fmul_rn(oo[n][1], al0);
          oo[n][2] = __fmul_rn(oo[n][2], al1); oo[n][3] = __fmul_rn(oo[n][3], al1);
        }
        rm0 = mn0; rm1 = mn1;
      };
      rescale_o(r_m0, m0[0], m1[0], l0[0], l1[0], o0);
      rescale_o(r_m1, m0[1], m1[1], l0[1], l1[1], o1);
      make_p(dg ? m0[1] : m0[0], dg ? m1[1] : m1[0]);
      __syncthreads();
    }
    l0[0] = __fadd_rn(l0[0], __fadd_rn(__fadd_rn(__fadd_rn(r_l0[g], r_l0[kHeads + g]), r_l0[2 * kHeads + g]), r_l0[3 * kHeads + g]));
    l1[0] = __fadd_rn(l1[0], __fadd_rn(__fadd_rn(__fadd_rn(r_l0[g + 8], r_l0[kHeads + g + 8]), r_l0[2 * kHeads + g + 8]), r_l0[3 * kHeads + g + 8]));
    l0[1] = __fadd_rn(l0[1], __fadd_rn(__fadd_rn(__fadd_rn(r_l1[g], r_l1[kHeads + g]), r_l1[2 * kHeads + g]), r_l1[3 * kHeads + g]));
    l1[1] = __fadd_rn(l1[1], __fadd_rn(__fadd_rn(__fadd_rn(r_l1[g + 8], r_l1[kHeads + g + 8]), r_l1[2 * kHeads + g + 8]), r_l1[3 * kHeads + g + 8]));
  };

  for (int ri = 0; ri < nrows; ++ri) {
    const int r = r0 + ri;
    const float2* tb = reinterpret_cast<const float2*>(sm + k32OffTab + (ri & 1) * kRope * 4);
    if (ri > 0) {
      p_cur = p_nxt;
      p_nxt = ri + 1 < nrows ? __ldg(a.pos + r + 1) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && ri + 1 < nrows) ? __ldg(a.seg_base + r + 1) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && ri + 1 < nrows) ? __ldg(a.ckv.slot + r + 1) : 0;
    }
    const uint8_t* ckv_kv = a.ckv.kv ? a.ckv.kv + (size_t)c_cur * a.ckv.kv_stride : nullptr;
    const uint8_t* ckv_sc = a.ckv.sc ? a.ckv.sc + (size_t)c_cur * a.ckv.sc_stride : nullptr;

    // b == 0: row's Q + most recent window block [p-63..p] + topk have landed.
    pa::cp_wait_all();
    __syncthreads();
    load_q_from(sm + k32OffQ, tb, dg, qa0);
    __syncthreads();  // all warps done reading lower half of k32OffQ (hg0 Q)
    if (kg == 0) store_q1_smem(sm + k32OffQ + kHeads * kHead * 2, tb, dg, qa1_sm);
    __syncthreads();  // qa1_sm ready in lower half; upper half of k32OffQ now free for sparse stage 2
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      o0[n][0] = o0[n][1] = o0[n][2] = o0[n][3] = 0.f;
      o1[n][0] = o1[n][1] = o1[n][2] = o1[n][3] = 0.f;
    }
    m0[0] = m0[1] = m1[0] = m1[1] = -1e30f;
    l0[0] = l0[1] = l1[0] = l1[1] = 0.f;
    {
      const uint8_t* cod = sm + k32OffCode;
      const uint8_t* scl = sm + k32OffScl;
      const uint8_t* val = sm + k32OffValid;
      float s0[2][4], s1[2][4];
      qk_block32<true>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
      softmax_split_exact(s0, s1, val, 0, red_m0, ps0, false);
      pv_block32_34<true>(cod, scl, ps0, ps1, w, o0, o1);
    }
    // b == 1: older window block [p-127..p-64] into the full 32KB k32OffCode (wb = 0).
    __syncthreads();
    issue_win32_to(a, sm, p_cur, 0, sm + k32OffCode, 0, s_cur);
    pa::cp_commit();
    pa::cp_wait_all();
    __syncthreads();
    // Overlap sparse block b=2 into stage 2 (upper half of k32OffQ) behind b=1 window compute.
    if (a.nb > 2) {
      issue_sparse32_lossless(sm, ckv_kv, ckv_sc, 2, 2);
      pa::cp_commit();
    }
    {
      const uint8_t* cod = sm + k32OffCode;
      const uint8_t* scl = sm + k32OffScl;
      const uint8_t* val = sm + k32OffValid;
      float s0[2][4], s1[2][4];
      qk_block32<true>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
      softmax_split_exact(s0, s1, val, 1, red_m0, ps0, false);
      pv_block32_34<true>(cod, scl, ps0, ps1, w, o0, o1);
    }
    // Sparse blocks b = 2..a.nb-1: 3-stage ring (st=2 in upper k32OffQ, st=0/1 in k32OffCode).
    if (a.nb > 2) {
      pa::cp_wait_all();  // b=2 landed in stage 2
      __syncthreads();    // all threads done with window k32OffCode
      if (3 < a.nb) {
        issue_sparse32_lossless(sm, ckv_kv, ckv_sc, 3, 0);
        pa::cp_commit();
      }
      float* red_alt = reinterpret_cast<float*>(sm + k32OffQ4);
      uint16_t* ps_alt0 = reinterpret_cast<uint16_t*>(sm + k32OffQ4 + 2 * 2 * 4 * kHeads * 4);
      int st = 2, st_n = 0, st_n2 = 1;
      for (int b = 2; b < a.nb; ++b) {
        const uint8_t* cod = sp3_cod_lossless(sm, st);
        const uint8_t* scl = sm + k32OffScl + st * kSclB;
        const uint8_t* val = sm + k32OffValid + st * kBlk;
        float* cur_red = (b & 1) ? red_alt : red_m0;
        uint16_t* cur_ps0 = (b & 1) ? ps_alt0 : ps0;
        uint16_t* cur_ps1 = cur_ps0 + kHeads * kPS;
        float s0[2][4], s1[2][4];
        qk_block32<false>(cod, scl, kg, dg, qa0, qa1_sm, s0, s1);
        // Fuse wait for b+1 into the softmax __syncthreads_or barrier.
        softmax_split_exact(s0, s1, val, b, cur_red, cur_ps0, (b + 1 < a.nb));
        // After softmax barrier, b-1 PV is done with st_n2; b+1 has landed.
        if (b + 2 < a.nb) {
          issue_sparse32_lossless(sm, ckv_kv, ckv_sc, b + 2, st_n2);
          pa::cp_commit();
        }
        pv_block32_34<false>(cod, scl, cur_ps0, cur_ps1, w, o0, o1);
        const int tmp = st; st = st_n; st_n = st_n2; st_n2 = tmp;
      }
    }
    // Prefetch next row's Q + recent window + topk right after last PV barrier, overlapped with write_hg.
    if (ri + 1 < nrows) {
      __syncthreads();
      issue_q32(a, sm, r + 1, hg_pair, p_nxt, (ri + 1) & 1);
      issue_win32_to(a, sm, p_nxt, 1, sm + k32OffCode, 0, s_nxt);
      if (a.kmax > 0) issue_tk32(a, sm, r + 1);
      pa::cp_commit();
    }
    const int dbase = 64 * w + 16 * t;
    auto write_hg = [&](int qh, float (&oo)[8][4], float rl0, float rl1, float rm0, float rm1) {
      const int hg = 2 * hg_pair + qh;
      const float d0 = __fadd_rn(rl0, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g), rm0)));
      const float d1 = __fadd_rn(rl1, expf(__fsub_rn(__ldg(a.sink + hg * kHeads + g + 8), rm1)));
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        if constexpr (kOutFmt > 0) {
          const float dd = hh ? d1 : d0;
          const float idd = (dd < INFINITY) ? __fdiv_rn(1.0f, dd) : 0.0f;
          float fx[16];
          float mx = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float x0 = div_norm34<false>(oo[2 * i][2 * hh], dd, idd);
            float x1 = div_norm34<false>(oo[2 * i + 1][2 * hh], dd, idd);
            finish_pair_f32(x0, x1, dbase + 2 * i, tb);
            fx[2 * i] = x0; fx[2 * i + 1] = x1;
            mx = fmaxf(mx, fmaxf(fabsf(x0), fabsf(x1)));
            float y0 = div_norm34<false>(oo[2 * i][2 * hh + 1], dd, idd);
            float y1 = div_norm34<false>(oo[2 * i + 1][2 * hh + 1], dd, idd);
            finish_pair_f32(y0, y1, dbase + 8 + 2 * i, tb);
            fx[8 + 2 * i] = y0; fx[8 + 2 * i + 1] = y1;
            mx = fmaxf(mx, fmaxf(fabsf(y0), fabsf(y1)));
          }
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          const size_t hrow = ((size_t)r * 4 + hg) * kHeads + g + 8 * hh;
          const uint64_t pol_o = attn_pol_ev1();
          if constexpr (kOutFmt == 2) {
            const uint32_t sb = act_scale_byte_fp4(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint32_t q0 = quant8_e2m1(fx, inv);
            const uint32_t q1 = quant8_e2m1(fx + 8, inv);
            uint8_t* oq4 = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os4 = oq4 + (size_t)a.rows * (4 * kHeads * (kHead / 2));
            st64_ev1(oq4 + hrow * (kHead / 2) + (dbase >> 1), make_uint2(q0, q1), pol_o);
            if ((t & 1) == 0) os4[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          } else {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            uint32_t q0 = quant4_e4m3(fx[0], fx[1], fx[2], fx[3], inv);
            uint32_t q1 = quant4_e4m3(fx[4], fx[5], fx[6], fx[7], inv);
            uint32_t q2 = quant4_e4m3(fx[8], fx[9], fx[10], fx[11], inv);
            uint32_t q3 = quant4_e4m3(fx[12], fx[13], fx[14], fx[15], inv);
            uint8_t* oq = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os = oq + (size_t)a.rows * (4 * kHeads * kHead);
            st128_ev1(oq + hrow * kHead + dbase, make_uint4(q0, q1, q2, q3), pol_o);
            if ((t & 1) == 0) os[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          }
        } else {
          const float dd = hh ? d1 : d0;
          const float idd = (dd < INFINITY) ? __fdiv_rn(1.0f, dd) : 0.0f;
          uint32_t wv[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            wv[i] = finish_pair32(div_norm34<false>(oo[2 * i][2 * hh], dd, idd),
                                  div_norm34<false>(oo[2 * i + 1][2 * hh], dd, idd), dbase + 2 * i, tb);
            wv[4 + i] = finish_pair32(div_norm34<false>(oo[2 * i][2 * hh + 1], dd, idd),
                                      div_norm34<false>(oo[2 * i + 1][2 * hh + 1], dd, idd), dbase + 8 + 2 * i, tb);
          }
          uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * 4 + hg) * kHeads + g + 8 * hh) * kHead + dbase);
          const uint64_t pol_o = attn_pol_ev1();
          st128_ev1(dst, make_uint4(wv[0], wv[1], wv[2], wv[3]), pol_o);
          st128_ev1(dst + 1, make_uint4(wv[4], wv[5], wv[6], wv[7]), pol_o);
        }
      }
    };
    write_hg(0, o0, l0[0], l1[0], m0[0], m1[0]);
    write_hg(1, o1, l0[1], l1[1], m0[1], m1[1]);
  }
}


// ---- Wave 4: 64-head single-CTA HalfRegQ sparse attention (DSGB10_PF_ATTN32=4) ----
#if defined(__CUDA_ARCH__) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ < 1300) && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define ATTN64_HAS_PTX92 1
#else
#define ATTN64_HAS_PTX92 0
#endif

constexpr int k64OffKv0   = 0;                       // 32,768 B (32 keys x 512 BF16)
constexpr int k64OffKv1   = k64OffKv0 + 32768;       // 32,768 B (32 keys x 512 BF16)
constexpr int k64OffQHi   = k64OffKv1 + 32768;       // 32,768 B (64 heads x 256 BF16, d=256..511)
constexpr int k64OffRed   = k64OffQHi + 32768;       //    512 B (64 heads x 2 float)
constexpr int k64OffP2    = k64OffRed + 512;         //  2,048 B (64 heads x 8 uint32; epilogue smOut_sc 4x256 B)
constexpr int k64OffWmask = k64OffP2 + 2048;         //     64 B (2 stages x 8 warps x uint32)
constexpr int k64OffTab   = k64OffWmask + 64;        //    256 B (32 x float2 RoPE cos/sin)
constexpr int k64Smem     = k64OffTab + 256;         // 101,184 B
static_assert(k64Smem <= 101376, "64-head HalfRegQ shared memory");

__device__ __forceinline__ void cp16_ev1(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
#if ATTN64_HAS_PTX92
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
               ::"r"(pa::smem_u32(smem_ptr)), "l"(gmem_ptr), "l"(pol) : "memory");
#else
  (void)pol;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               ::"r"(pa::smem_u32(smem_ptr)), "l"(gmem_ptr) : "memory");
#endif
}

__device__ __forceinline__ int32_t ld_i32_ev1(const int32_t* ptr, uint64_t pol) {
  int32_t v;
  asm volatile("ld.global.L2::cache_hint.s32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
  return v;
}

__device__ __forceinline__ void ldsm_x4_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(pa::smem_u32(p)) : "memory");
}

__device__ __forceinline__ bool bar_or_64(int bar_id, bool pred) {
  int res;
  asm volatile(
      "{\n\t"
      ".reg .pred p, q;\n\t"
      "setp.ne.s32 p, %1, 0;\n\t"
      "bar.red.or.pred q, %2, 64, p;\n\t"
      "selp.s32 %0, 1, 0, q;\n\t"
      "}"
      : "=r"(res)
      : "r"((int)pred), "r"(bar_id)
      : "memory");
  return res != 0;
}

__device__ __forceinline__ void ldsm_x4_trans_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(pa::smem_u32(p)) : "memory");
}

__device__ __forceinline__ void mma_bf16_4(float& d0, float& d1, float& d2, float& d3,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void deq64_mxfp8_to_bf16_smem(uint4* dst_kv, int kr, int lane, uint4 q16, uint8_t sc) {
  const int swz = kr & 7;
#if ATTN64_HAS_PTX92
  const uint8_t eff_sc = (sc == 255u) ? 127u : sc;
  const uint16_t sc16 = (uint16_t)eff_sc | ((uint16_t)eff_sc << 8);
  uint32_t b[8];
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = words[i];
    const uint16_t lo = (uint16_t)(w & 0xFFFFu);
    const uint16_t hi = (uint16_t)(w >> 16);
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;" : "=r"(b[2 * i + 0]) : "h"(lo), "h"(sc16));
    asm("cvt.rn.scaled::n2::ue8m0.bf16x2.e4m3x2 %0, %1, %2;" : "=r"(b[2 * i + 1]) : "h"(hi), "h"(sc16));
  }
  if (sc == 255u) {
    const uint32_t zero_bf2 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b[i]) : "r"(zero_bf2));
  }
  dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(b[0], b[1], b[2], b[3]);
  dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(b[4], b[5], b[6], b[7]);
#else
  const float scf = (sc == 255u) ? 0.0f : attn::ue8m0_to_f(sc);
  uint32_t b[8];
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = words[i];
    const uint16_t halves[2] = {(uint16_t)(w & 0xFFFFu), (uint16_t)(w >> 16)};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint32_t h2bits = pa::e4m3x2_h2(halves[h]);
      const __half2 h2 = *reinterpret_cast<const __half2*>(&h2bits);
      const float2 f = __half22float2(h2);
      b[2 * i + h] = pack_bf16x2_34(f.x * scf, f.y * scf);
    }
  }
  dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(b[0], b[1], b[2], b[3]);
  dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(b[4], b[5], b[6], b[7]);
#endif
}

__device__ __forceinline__ void deq64_fp4_to_bf16_smem(uint4* dst_kv, int kr, int lane, uint2 raw, uint8_t sc, bool valid) {
  const int swz = kr & 7;
  if (!valid) {
    dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
    dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }
#if ATTN64_HAS_PTX92
  const uint16_t sc_u16 = (uint16_t)sc;
  uint32_t sc_bf2_lo;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sc_bf2_lo) : "h"(sc_u16));
  const uint32_t sc_b2 = (sc_bf2_lo & 0xFFFFu) | (sc_bf2_lo << 16);
  uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
  asm(
      "{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
      "}"
      : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3)
      : "r"(raw.x));
  asm(
      "{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
      "}"
      : "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
      : "r"(raw.y));
  uint32_t m0, m1, m2, m3, m4, m5, m6, m7;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m0) : "r"(t0), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m1) : "r"(t1), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m2) : "r"(t2), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m3) : "r"(t3), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m4) : "r"(t4), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m5) : "r"(t5), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m6) : "r"(t6), "r"(sc_b2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(m7) : "r"(t7), "r"(sc_b2));
  dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(m0, m1, m2, m3);
  dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(m4, m5, m6, m7);
#else
  const __half_raw sc_hr = __nv_cvt_fp8_to_halfraw(sc, __NV_E4M3);
  const __half2 sc_h2 = __half2half2(*reinterpret_cast<const __half*>(&sc_hr));
  uint32_t out[2][4];
  const uint32_t words[2] = {raw.x, raw.y};
#pragma unroll
  for (int w = 0; w < 2; ++w) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t h2bits = pa::e2m1x2_h2((words[w] >> (8 * i)) & 0xFFu);
      const __half2 h2 = *reinterpret_cast<const __half2*>(&h2bits);
      const __half2 prod = __hmul2(h2, sc_h2);
      const float2 f = __half22float2(prod);
      out[w][i] = pack_bf16x2_34(f.x, f.y);
    }
  }
  dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(out[0][0], out[0][1], out[0][2], out[0][3]);
  dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(out[1][0], out[1][1], out[1][2], out[1][3]);
#endif
}

__device__ __forceinline__ uint16_t bf16x2_scale_e4m3x2(uint32_t pk, uint32_t inv_bf2) {
#if ATTN64_HAS_PTX92
  uint16_t out;
  asm(
      "{\n\t"
      ".reg .b32 y;\n\t"
      "mul.rn.bf16x2 y, %1, %2;\n\t"
      "cvt.rn.satfinite.e4m3x2.bf16x2 %0, y;\n\t"
      "}"
      : "=h"(out)
      : "r"(pk), "r"(inv_bf2));
  return out;
#else
  const float inv = __uint_as_float(inv_bf2 & 0xFFFF0000u);
  const float x0 = __uint_as_float(pk << 16);
  const float x1 = __uint_as_float(pk & 0xffff0000u);
  return (uint16_t)quant_e4m3x2(x0, x1, inv);
#endif
}

template <int kOutFmt, bool kHasCsa2>
__global__ void __launch_bounds__(kThreads, 1) attn_p64_halfregq_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int hg = wid >> 1, sw = wid & 1, h_base = hg * 16;
  const uint64_t ef = attn_pol_ev1();
  const float scale_log2e = a.scale * kLog2E;
  const float sink0 = __ldg(a.sink + h_base + g) * kLog2E;
  const float sink1 = __ldg(a.sink + h_base + g + 8) * kLog2E;

  uint4* smKV0 = reinterpret_cast<uint4*>(sm + k64OffKv0);
  uint4* smKV1 = reinterpret_cast<uint4*>(sm + k64OffKv1);
  uint4* smQ_hi = reinterpret_cast<uint4*>(sm + k64OffQHi);
  float* smRed = reinterpret_cast<float*>(sm + k64OffRed);
  uint32_t* smP2 = reinterpret_cast<uint32_t*>(sm + k64OffP2);
  uint32_t* sm_wmask = reinterpret_cast<uint32_t*>(sm + k64OffWmask);
  float2* smTab = reinterpret_cast<float2*>(sm + k64OffTab);

  const int bx = (int)blockIdx.x, G = (int)gridDim.x;
  const int q_rows = a.rows / G, rem_rows = a.rows % G;
  const int r0 = bx * q_rows + (bx < rem_rows ? bx : rem_rows);
  const int nrows = q_rows + (bx < rem_rows ? 1 : 0);
  if (nrows == 0) return;

  const int q_ld_row = h_base + (lane & 15), q_ld_swz = q_ld_row & 7, q_ld_c1 = lane >> 4;
  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_r1 = 16 + k_ld_r0;
  const int k_ld_swz0 = k_ld_r0 & 7;
  const int k_ld_c1 = (lane >> 3) & 1;
  const int v_ld_row0 = lane & 15, v_ld_swz = v_ld_row0 & 7, v_ld_c1 = lane >> 4;
  const int d_warp_c = sw * 32;
  float* r0p = &smRed[(h_base + g) * 2];
  float* r1p = &smRed[(h_base + g + 8) * 2];

  auto prefetch_q = [&](int row, uint4* dst_lo) {
    const uint4* q_src = reinterpret_cast<const uint4*>(a.q + (size_t)row * 64 * 512);
#pragma unroll
    for (int u = tid; u < 2048; u += kThreads) {
      const int rr = u >> 5, c = u & 31, swz = rr & 7;
      cp16_ev1(&dst_lo[rr * 32 + (c ^ swz)], q_src + rr * 64 + c, ef);
      cp16_ev1(&smQ_hi[rr * 32 + (c ^ swz)], q_src + rr * 64 + 32 + c, ef);
    }
    pa::cp_commit();
  };

  uint4* q_lo_buf = smKV0;
  prefetch_q(r0, q_lo_buf);

#pragma unroll 1
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = r0 + ri;
    const int p_cur = __ldg(a.pos + r);
    const int s_cur = a.seg_base ? __ldg(a.seg_base + r) : 0;
    const int c_cur = (kHasCsa2 && a.ckv.slot) ? __ldg(a.ckv.slot + r) : 0;
    const uint8_t* ckv_kv = (kHasCsa2 && a.ckv.kv) ? a.ckv.kv + (size_t)c_cur * a.ckv.kv_stride : nullptr;
    const uint8_t* ckv_sc = (kHasCsa2 && a.ckv.sc) ? a.ckv.sc + (size_t)c_cur * a.ckv.sc_stride : nullptr;
    const int* idx_row = (kHasCsa2 && a.topk) ? a.topk + (size_t)r * a.kmax : nullptr;

    const int win_lo_l = p_cur - (kWindow - 1);
    const int win_start = (a.win_lo > win_lo_l) ? a.win_lo : win_lo_l;
    const int win_len = (p_cur >= win_start) ? (p_cur - win_start + 1) : 0;
    const int n_swa_tiles = (win_len + 31) >> 5;
    const int n_csa_tiles = kHasCsa2 ? ((a.kmax + 31) >> 5) : 0;
    const int n_tot_tiles = n_swa_tiles + n_csa_tiles;

    int32_t lane_cidx = -1;
    if constexpr (kHasCsa2) {
      if (n_csa_tiles > 0 && lane < 4) {
        const int ki = wid * 4 + lane;
        if (ki < a.kmax) lane_cidx = ld_i32_ev1(idx_row + ki, ef);
      }
    }

    pa::cp_wait_all();
    __syncthreads();

    uint32_t q0[8], q1[8], q2[8], q3[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int dc = k * 4 + sw * 2;
      ldsm_x4_u32(q0[k], q1[k], q2[k], q3[k], &q_lo_buf[q_ld_row * 32 + ((dc + q_ld_c1) ^ q_ld_swz)]);
    }
    {
      const float2* tb_g = a.table + (size_t)p_cur * 32;
      if (tid < 32) smTab[tid] = __ldg(tb_g + tid);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256;
        const int h = idx >> 3, lc = idx & 7, c = 24 + lc, swz = h & 7;
        uint4 v = smQ_hi[h * 32 + (c ^ swz)];
        uint32_t ws[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float x0 = __uint_as_float(ws[j] << 16);
          float x1 = __uint_as_float(ws[j] & 0xffff0000u);
          const float2 cs = __ldg(tb_g + lc * 4 + j);
          attn::rope_pair(x0, x1, cs.x, cs.y, false);
          ws[j] = pack_bf16x2_34(x0, x1);
        }
        smQ_hi[h * 32 + (c ^ swz)] = make_uint4(ws[0], ws[1], ws[2], ws[3]);
      }
    }
    __syncthreads();

    float row_m0 = sink0, row_m1 = sink1;
    float row_la0 = (sw == 0) ? 1.0f : 0.0f, row_lb0 = 0.0f;
    float row_la1 = (sw == 0) ? 1.0f : 0.0f, row_lb1 = 0.0f;
    float o0[32], o1[32], o2[32], o3[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) o0[j] = o1[j] = o2[j] = o3[j] = 0.0f;

    auto load_swa_half = [&](uint4* dst_kv, int st_i, int half) {
      const int tile_hi = p_cur - (st_i << 5);
      const int tl = tile_hi - 31;
      const int tile_lo = (win_start > tl) ? win_start : tl;
      const int cnt = tile_hi - tile_lo + 1;
      const int kr0 = wid * 4 + half * 2;
      if (kr0 + 1 < cnt) {
        uint4 q16[2];
        uint8_t sc2[2];
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int kp = tile_lo + kr0 + rr;
          const size_t slot = a.seg_base ? (size_t)(s_cur + kp) : (size_t)((kp - a.win.base) & a.win.mask);
          q16[rr] = __ldg(reinterpret_cast<const uint4*>(a.win.kv + slot * kHead) + lane);
          sc2[rr] = __ldg(a.win.sc + slot * 16 + (lane >> 1));
        }
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) deq64_mxfp8_to_bf16_smem(dst_kv, kr0 + rr, lane, q16[rr], sc2[rr]);
      } else {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
          const int kr = kr0 + rr;
          if (kr < cnt) {
            const int kp = tile_lo + kr;
            const size_t slot = a.seg_base ? (size_t)(s_cur + kp) : (size_t)((kp - a.win.base) & a.win.mask);
            const uint4 q16 = __ldg(reinterpret_cast<const uint4*>(a.win.kv + slot * kHead) + lane);
            const uint8_t sc = __ldg(a.win.sc + slot * 16 + (lane >> 1));
            deq64_mxfp8_to_bf16_smem(dst_kv, kr, lane, q16, sc);
          } else {
            const int swz = kr & 7;
            dst_kv[kr * 64 + ((lane * 2 + 0) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
            dst_kv[kr * 64 + ((lane * 2 + 1) ^ swz)] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    uint2 raw0 = make_uint2(0u, 0u), raw1 = make_uint2(0u, 0u), raw2 = make_uint2(0u, 0u), raw3 = make_uint2(0u, 0u);
    uint8_t sc0 = 0u, sc1 = 0u, sc2 = 0u, sc3 = 0u;
    uint32_t wmask_cur = 0u;

    auto pf_csa_from_lane = [&](int next_t0_after) {
      uint32_t nm = 0u;
      const int32_t rr0 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 0);
      const int32_t rr1 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 1);
      const int32_t rr2 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 2);
      const int32_t rr3 = __shfl_sync(0xFFFFFFFFu, lane_cidx, 3);
      if (rr0 >= 0) {
        raw0 = __ldg(reinterpret_cast<const uint2*>(ckv_kv + (size_t)rr0 * 256) + lane);
        sc0 = __ldg(ckv_sc + (size_t)rr0 * 32 + lane);
        nm |= 1u;
      }
      if (rr1 >= 0) {
        raw1 = __ldg(reinterpret_cast<const uint2*>(ckv_kv + (size_t)rr1 * 256) + lane);
        sc1 = __ldg(ckv_sc + (size_t)rr1 * 32 + lane);
        nm |= 2u;
      }
      if (rr2 >= 0) {
        raw2 = __ldg(reinterpret_cast<const uint2*>(ckv_kv + (size_t)rr2 * 256) + lane);
        sc2 = __ldg(ckv_sc + (size_t)rr2 * 32 + lane);
        nm |= 4u;
      }
      if (rr3 >= 0) {
        raw3 = __ldg(reinterpret_cast<const uint2*>(ckv_kv + (size_t)rr3 * 256) + lane);
        sc3 = __ldg(ckv_sc + (size_t)rr3 * 32 + lane);
        nm |= 8u;
      }
      wmask_cur = nm;
      lane_cidx = -1;
      if (next_t0_after < a.kmax && lane < 4) {
        const int ki = next_t0_after + wid * 4 + lane;
        if (ki < a.kmax) lane_cidx = ld_i32_ev1(idx_row + ki, ef);
      }
    };

    if (n_swa_tiles > 0) {
      load_swa_half(smKV0, 0, 0);
      load_swa_half(smKV0, 0, 1);
    } else if constexpr (kHasCsa2) {
      if (n_csa_tiles > 0) {
        pf_csa_from_lane(32);
        if (lane == 0) sm_wmask[wid] = wmask_cur;
        deq64_fp4_to_bf16_smem(smKV0, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
        deq64_fp4_to_bf16_smem(smKV0, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
        deq64_fp4_to_bf16_smem(smKV0, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
        deq64_fp4_to_bf16_smem(smKV0, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
      }
    }
    if (n_tot_tiles > 0) __syncthreads();

#pragma unroll 1
    for (int ti = 0; ti < n_tot_tiles; ++ti) {
      const int cur_st = ti & 1;
      const int nxt_st = cur_st ^ 1;
      uint4* smKV_cur = cur_st ? smKV1 : smKV0;
      uint4* smKV_nxt = nxt_st ? smKV1 : smKV0;

      const bool is_swa = (ti < n_swa_tiles);
      int tile_cnt;
      uint32_t m16;
      if (is_swa) {
        const int tile_hi = p_cur - (ti << 5);
        const int tl = tile_hi - 31;
        const int tile_lo = (win_start > tl) ? win_start : tl;
        tile_cnt = tile_hi - tile_lo + 1;
        m16 = 0xFFFFu;
      } else {
        const int rem_k = a.kmax - ((ti - n_swa_tiles) << 5);
        tile_cnt = (rem_k < 32) ? rem_k : 32;
        const uint32_t* wm_cur_ptr = sm_wmask + cur_st * 8;
        m16 = (wm_cur_ptr[sw * 4 + 0] & 0xFu) | ((wm_cur_ptr[sw * 4 + 1] & 0xFu) << 4) |
              ((wm_cur_ptr[sw * 4 + 2] & 0xFu) << 8) | ((wm_cur_ptr[sw * 4 + 3] & 0xFu) << 12);
      }

      const bool has_next = (ti + 1 < n_tot_tiles);
      const bool next_is_swa = (ti + 1 < n_swa_tiles);

      if constexpr (kHasCsa2) {
        if (has_next && !next_is_swa) {
          const int next_csa_t0 = (ti + 1 - n_swa_tiles) << 5;
          pf_csa_from_lane(next_csa_t0 + 32);
          if (lane == 0) sm_wmask[nxt_st * 8 + wid] = wmask_cur;
        }
      }

      float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
      float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
      float sc_0 = 0.0f, sc_1 = 0.0f, sc_2 = 0.0f, sc_3 = 0.0f;
      float sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
      {
        uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
        ldsm_x4_u32(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((sw * 2 + k_ld_c1) ^ k_ld_swz0)]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int dck = k * 4 + sw * 2;
          ldsm_x4_u32(b4, b5, b6, b7, &smKV_cur[k_ld_r1 * 64 + ((dck + k_ld_c1) ^ k_ld_swz0)]);
          mma_bf16_4(sa0, sa1, sa2, sa3, q0[k], q1[k], q2[k], q3[k], b0, b1);
          mma_bf16_4(sb0, sb1, sb2, sb3, q0[k], q1[k], q2[k], q3[k], b2, b3);
          ldsm_x4_u32(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
          mma_bf16_4(sc_0, sc_1, sc_2, sc_3, q0[k], q1[k], q2[k], q3[k], b4, b5);
          mma_bf16_4(sd0, sd1, sd2, sd3, q0[k], q1[k], q2[k], q3[k], b6, b7);
        }
        uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
        ldsm_x4_u32(a0, a1, a2, a3, &smQ_hi[q_ld_row * 32 + ((sw * 2 + q_ld_c1) ^ q_ld_swz)]);
#pragma unroll
        for (int k = 0; k < 7; ++k) {
          const int dc_hi = k * 4 + sw * 2;
          const int dck = 32 + dc_hi;
          ldsm_x4_u32(b4, b5, b6, b7, &smKV_cur[k_ld_r1 * 64 + ((dck + k_ld_c1) ^ k_ld_swz0)]);
          if ((k & 1) == 0) {
            mma_bf16_4(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0, b1);
            mma_bf16_4(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b2, b3);
            ldsm_x4_u32(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
            ldsm_x4_u32(a4, a5, a6, a7, &smQ_hi[q_ld_row * 32 + ((dc_hi + 4 + q_ld_c1) ^ q_ld_swz)]);
            mma_bf16_4(sc_0, sc_1, sc_2, sc_3, a0, a1, a2, a3, b4, b5);
            mma_bf16_4(sd0, sd1, sd2, sd3, a0, a1, a2, a3, b6, b7);
          } else {
            mma_bf16_4(sa0, sa1, sa2, sa3, a4, a5, a6, a7, b0, b1);
            mma_bf16_4(sb0, sb1, sb2, sb3, a4, a5, a6, a7, b2, b3);
            ldsm_x4_u32(b0, b1, b2, b3, &smKV_cur[k_ld_r0 * 64 + ((dck + 4 + k_ld_c1) ^ k_ld_swz0)]);
            ldsm_x4_u32(a0, a1, a2, a3, &smQ_hi[q_ld_row * 32 + ((dc_hi + 4 + q_ld_c1) ^ q_ld_swz)]);
            mma_bf16_4(sc_0, sc_1, sc_2, sc_3, a4, a5, a6, a7, b4, b5);
            mma_bf16_4(sd0, sd1, sd2, sd3, a4, a5, a6, a7, b6, b7);
          }
        }
        ldsm_x4_u32(b4, b5, b6, b7, &smKV_cur[k_ld_r1 * 64 + ((60 + sw * 2 + k_ld_c1) ^ k_ld_swz0)]);
        mma_bf16_4(sa0, sa1, sa2, sa3, a4, a5, a6, a7, b0, b1);
        mma_bf16_4(sb0, sb1, sb2, sb3, a4, a5, a6, a7, b2, b3);
        mma_bf16_4(sc_0, sc_1, sc_2, sc_3, a4, a5, a6, a7, b4, b5);
        mma_bf16_4(sd0, sd1, sd2, sd3, a4, a5, a6, a7, b6, b7);
      }

      float4* hg_ex = reinterpret_cast<float4*>(smKV_nxt) + hg * 512;
      float4* ex_my = hg_ex + sw * 64;
      float4* ex_peer = hg_ex + (1 - sw) * 64;
      if (sw == 0) {
        ex_my[lane] = make_float4(sc_0, sc_1, sc_2, sc_3);
        ex_my[32 + lane] = make_float4(sd0, sd1, sd2, sd3);
      } else {
        ex_my[lane] = make_float4(sa0, sa1, sa2, sa3);
        ex_my[32 + lane] = make_float4(sb0, sb1, sb2, sb3);
      }
      pa::bar_sync(1 + hg, 64);
      const float4 p0 = ex_peer[lane], p1 = ex_peer[32 + lane];
      if (sw == 0) {
        sa0 = __fadd_rn(sa0, p0.x); sa1 = __fadd_rn(sa1, p0.y); sa2 = __fadd_rn(sa2, p0.z); sa3 = __fadd_rn(sa3, p0.w);
        sb0 = __fadd_rn(sb0, p1.x); sb1 = __fadd_rn(sb1, p1.y); sb2 = __fadd_rn(sb2, p1.z); sb3 = __fadd_rn(sb3, p1.w);
      } else {
        sa0 = __fadd_rn(p0.x, sc_0); sa1 = __fadd_rn(p0.y, sc_1); sa2 = __fadd_rn(p0.z, sc_2); sa3 = __fadd_rn(p0.w, sc_3);
        sb0 = __fadd_rn(p1.x, sd0); sb1 = __fadd_rn(p1.y, sd1); sb2 = __fadd_rn(p1.z, sd2); sb3 = __fadd_rn(p1.w, sd3);
      }

      const int kc_a0 = sw * 16 + t * 2, kc_a1 = kc_a0 + 1;
      const int kc_b0 = sw * 16 + 8 + t * 2, kc_b1 = kc_b0 + 1;
      const bool va0 = (kc_a0 < tile_cnt) && (((m16 >> (t * 2 + 0)) & 1u) != 0u);
      const bool va1 = (kc_a1 < tile_cnt) && (((m16 >> (t * 2 + 1)) & 1u) != 0u);
      const bool vb0 = (kc_b0 < tile_cnt) && (((m16 >> (8 + t * 2 + 0)) & 1u) != 0u);
      const bool vb1 = (kc_b1 < tile_cnt) && (((m16 >> (8 + t * 2 + 1)) & 1u) != 0u);

      const float la00 = va0 ? (sa0 * scale_log2e) : -INFINITY;
      const float la01 = va1 ? (sa1 * scale_log2e) : -INFINITY;
      const float la10 = va0 ? (sa2 * scale_log2e) : -INFINITY;
      const float la11 = va1 ? (sa3 * scale_log2e) : -INFINITY;
      const float lb00 = vb0 ? (sb0 * scale_log2e) : -INFINITY;
      const float lb01 = vb1 ? (sb1 * scale_log2e) : -INFINITY;
      const float lb10 = vb0 ? (sb2 * scale_log2e) : -INFINITY;
      const float lb11 = vb1 ? (sb3 * scale_log2e) : -INFINITY;

      float m0_w = fmaxf(fmaxf(la00, la01), fmaxf(lb00, lb01));
      m0_w = fmaxf(m0_w, __shfl_xor_sync(0xFFFFFFFFu, m0_w, 1));
      m0_w = fmaxf(m0_w, __shfl_xor_sync(0xFFFFFFFFu, m0_w, 2));
      float m1_w = fmaxf(fmaxf(la10, la11), fmaxf(lb10, lb11));
      m1_w = fmaxf(m1_w, __shfl_xor_sync(0xFFFFFFFFu, m1_w, 1));
      m1_w = fmaxf(m1_w, __shfl_xor_sync(0xFFFFFFFFu, m1_w, 2));
      if (t == 0) { r0p[sw] = m0_w; r1p[sw] = m1_w; }
      const bool need_rs = (ti == 0) || (m0_w > row_m0 + kLazyLog2) || (m1_w > row_m1 + kLazyLog2);
      uint32_t mp0 = 0u, mp1 = 0u, mp2 = 0u, mp3 = 0u;
      if (ti > 0) {
        const float pa0f = va0 ? fast_exp2f(la00 - row_m0) : 0.0f;
        const float pa1f = va1 ? fast_exp2f(la01 - row_m0) : 0.0f;
        const float pa2f = va0 ? fast_exp2f(la10 - row_m1) : 0.0f;
        const float pa3f = va1 ? fast_exp2f(la11 - row_m1) : 0.0f;
        const float pb0f = vb0 ? fast_exp2f(lb00 - row_m0) : 0.0f;
        const float pb1f = vb1 ? fast_exp2f(lb01 - row_m0) : 0.0f;
        const float pb2f = vb0 ? fast_exp2f(lb10 - row_m1) : 0.0f;
        const float pb3f = vb1 ? fast_exp2f(lb11 - row_m1) : 0.0f;
        mp0 = pack_bf16x2_34(pa0f, pa1f);
        mp1 = pack_bf16x2_34(pa2f, pa3f);
        mp2 = pack_bf16x2_34(pb0f, pb1f);
        mp3 = pack_bf16x2_34(pb2f, pb3f);
        if (sw == 0) {
          smP2[(h_base + g) * 8 + 0 + t] = mp0;
          smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
          smP2[(h_base + g) * 8 + 4 + t] = mp2;
          smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
        }
      }
      if (bar_or_64(1 + hg, need_rs)) {
        const float m_new0 = fmaxf(row_m0, fmaxf(r0p[0], r0p[1]));
        const float m_new1 = fmaxf(row_m1, fmaxf(r1p[0], r1p[1]));
        const float al0 = (row_m0 == -INFINITY || m_new0 == -INFINITY) ? 0.0f : fast_exp2f(row_m0 - m_new0);
        const float al1 = (row_m1 == -INFINITY || m_new1 == -INFINITY) ? 0.0f : fast_exp2f(row_m1 - m_new1);
        const bool rs0 = (ti > 0) && __any_sync(0xFFFFFFFFu, m_new0 != row_m0);
        const bool rs1 = (ti > 0) && __any_sync(0xFFFFFFFFu, m_new1 != row_m1);
        row_m0 = m_new0;
        row_m1 = m_new1;
        row_la0 *= al0;
        row_lb0 *= al0;
        row_la1 *= al1;
        row_lb1 *= al1;
        const float pa0f = va0 ? fast_exp2f(la00 - m_new0) : 0.0f;
        const float pa1f = va1 ? fast_exp2f(la01 - m_new0) : 0.0f;
        const float pa2f = va0 ? fast_exp2f(la10 - m_new1) : 0.0f;
        const float pa3f = va1 ? fast_exp2f(la11 - m_new1) : 0.0f;
        const float pb0f = vb0 ? fast_exp2f(lb00 - m_new0) : 0.0f;
        const float pb1f = vb1 ? fast_exp2f(lb01 - m_new0) : 0.0f;
        const float pb2f = vb0 ? fast_exp2f(lb10 - m_new1) : 0.0f;
        const float pb3f = vb1 ? fast_exp2f(lb11 - m_new1) : 0.0f;
        mp0 = pack_bf16x2_34(pa0f, pa1f);
        mp1 = pack_bf16x2_34(pa2f, pa3f);
        mp2 = pack_bf16x2_34(pb0f, pb1f);
        mp3 = pack_bf16x2_34(pb2f, pb3f);
        if (sw == 0) {
          smP2[(h_base + g) * 8 + 0 + t] = mp0;
          smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
          smP2[(h_base + g) * 8 + 4 + t] = mp2;
          smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
        }
        if (rs0) {
#pragma unroll
          for (int j = 0; j < 32; ++j) { o0[j] *= al0; o1[j] *= al0; }
        }
        if (rs1) {
#pragma unroll
          for (int j = 0; j < 32; ++j) { o2[j] *= al1; o3[j] *= al1; }
        }
        pa::bar_sync(1 + hg, 64);
      }
      float lsa0 = __uint_as_float(mp0 << 16) + __uint_as_float(mp0 & 0xffff0000u);
      lsa0 += __shfl_xor_sync(0xFFFFFFFFu, lsa0, 1);
      lsa0 += __shfl_xor_sync(0xFFFFFFFFu, lsa0, 2);
      float lsb0 = __uint_as_float(mp2 << 16) + __uint_as_float(mp2 & 0xffff0000u);
      lsb0 += __shfl_xor_sync(0xFFFFFFFFu, lsb0, 1);
      lsb0 += __shfl_xor_sync(0xFFFFFFFFu, lsb0, 2);
      float lsa1 = __uint_as_float(mp1 << 16) + __uint_as_float(mp1 & 0xffff0000u);
      lsa1 += __shfl_xor_sync(0xFFFFFFFFu, lsa1, 1);
      lsa1 += __shfl_xor_sync(0xFFFFFFFFu, lsa1, 2);
      float lsb1 = __uint_as_float(mp3 << 16) + __uint_as_float(mp3 & 0xffff0000u);
      lsb1 += __shfl_xor_sync(0xFFFFFFFFu, lsb1, 1);
      lsb1 += __shfl_xor_sync(0xFFFFFFFFu, lsb1, 2);
      row_la0 += lsa0;
      row_lb0 += lsb0;
      row_la1 += lsa1;
      row_lb1 += lsb1;

      uint32_t pa0, pa1, pa2, pa3;
      if (sw == 0) {
        pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3;
      } else {
        ldsm_x4_u32(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
        __syncwarp();
        smP2[(h_base + g) * 8 + 0 + t] = mp0;
        smP2[(h_base + g + 8) * 8 + 0 + t] = mp1;
        smP2[(h_base + g) * 8 + 4 + t] = mp2;
        smP2[(h_base + g + 8) * 8 + 4 + t] = mp3;
      }

      {
        uint32_t bl0, bl1, br0, br1;
        ldsm_x4_trans_u32(bl0, bl1, br0, br1, &smKV_cur[v_ld_row0 * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
#pragma unroll
        for (int j2 = 0; j2 < 15; ++j2) {
          uint32_t nbl0, nbl1, nbr0, nbr1;
          ldsm_x4_trans_u32(nbl0, nbl1, nbr0, nbr1,
                            &smKV_cur[v_ld_row0 * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
          mma_bf16_4(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
          mma_bf16_4(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
          if constexpr (kHasCsa2) {
            if (has_next && !next_is_swa) {
              if (j2 == 3)
                deq64_fp4_to_bf16_smem(smKV_nxt, wid * 4 + 0, lane, raw0, sc0, (wmask_cur & 1u) != 0u);
              if (j2 == 11)
                deq64_fp4_to_bf16_smem(smKV_nxt, wid * 4 + 1, lane, raw1, sc1, (wmask_cur & 2u) != 0u);
            }
          }
          if (j2 == 7 && has_next && next_is_swa) load_swa_half(smKV_nxt, ti + 1, 0);
          bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
        }
        mma_bf16_4(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
        mma_bf16_4(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
      }
      pa::bar_sync(1 + hg, 64);

      if (sw == 1) {
        pa0 = mp0; pa1 = mp1; pa2 = mp2; pa3 = mp3;
      } else {
        ldsm_x4_u32(pa0, pa1, pa2, pa3, &smP2[(h_base + (lane & 15)) * 8 + (lane >> 4) * 4]);
      }

      {
        uint32_t bl0, bl1, br0, br1;
        ldsm_x4_trans_u32(bl0, bl1, br0, br1,
                          &smKV_cur[(16 + v_ld_row0) * 64 + ((d_warp_c + v_ld_c1) ^ v_ld_swz)]);
#pragma unroll
        for (int j2 = 0; j2 < 15; ++j2) {
          uint32_t nbl0, nbl1, nbr0, nbr1;
          ldsm_x4_trans_u32(nbl0, nbl1, nbr0, nbr1,
                            &smKV_cur[(16 + v_ld_row0) * 64 + ((d_warp_c + (j2 + 1) * 2 + v_ld_c1) ^ v_ld_swz)]);
          mma_bf16_4(o0[j2 * 2 + 0], o1[j2 * 2 + 0], o2[j2 * 2 + 0], o3[j2 * 2 + 0], pa0, pa1, pa2, pa3, bl0, bl1);
          mma_bf16_4(o0[j2 * 2 + 1], o1[j2 * 2 + 1], o2[j2 * 2 + 1], o3[j2 * 2 + 1], pa0, pa1, pa2, pa3, br0, br1);
          if constexpr (kHasCsa2) {
            if (has_next && !next_is_swa) {
              if (j2 == 3)
                deq64_fp4_to_bf16_smem(smKV_nxt, wid * 4 + 2, lane, raw2, sc2, (wmask_cur & 4u) != 0u);
              if (j2 == 11)
                deq64_fp4_to_bf16_smem(smKV_nxt, wid * 4 + 3, lane, raw3, sc3, (wmask_cur & 8u) != 0u);
            }
          }
          if (j2 == 7 && has_next && next_is_swa) load_swa_half(smKV_nxt, ti + 1, 1);
          bl0 = nbl0; bl1 = nbl1; br0 = nbr0; br1 = nbr1;
        }
        mma_bf16_4(o0[30], o1[30], o2[30], o3[30], pa0, pa1, pa2, pa3, bl0, bl1);
        mma_bf16_4(o0[31], o1[31], o2[31], o3[31], pa0, pa1, pa2, pa3, br0, br1);
      }

      if (has_next) __syncthreads();
    }

    const int last_cur_st = (n_tot_tiles > 0) ? ((n_tot_tiles - 1) & 1) : 0;
    uint4* smKV_last = last_cur_st ? smKV1 : smKV0;
    uint4* smOut_buf = last_cur_st ? smKV0 : smKV1;
    __syncthreads();
    if (ri + 1 < nrows) {
      prefetch_q(r + 1, smKV_last);
      q_lo_buf = smKV_last;
    }

    if (t == 0) {
      r0p[sw] = row_la0 + row_lb0;
      r1p[sw] = row_la1 + row_lb1;
    }
    pa::bar_sync(1 + hg, 64);
    const float den0 = r0p[0] + r0p[1];
    const float den1 = r1p[0] + r1p[1];
    const bool fin0 = (den0 < INFINITY), fin1 = (den1 < INFINITY);
    const float inv0 = fin0 ? (1.0f / fmaxf(den0, 1e-20f)) : 0.0f;
    const float inv1 = fin1 ? (1.0f / fmaxf(den1, 1e-20f)) : 0.0f;

    auto get_pk = [&](int j, uint32_t& pk0, uint32_t& pk1) {
      const float x0 = fin0 ? (o0[j] * inv0) : 0.0f, x1 = fin0 ? (o1[j] * inv0) : 0.0f;
      const float y0 = fin1 ? (o2[j] * inv1) : 0.0f, y1 = fin1 ? (o3[j] * inv1) : 0.0f;
      uint32_t pka = pack_bf16x2_34(x0, x1);
      uint32_t pkb = pack_bf16x2_34(y0, y1);
      if (sw == 1 && j >= 24) {
        float rx0 = __uint_as_float(pka << 16), rx1 = __uint_as_float(pka & 0xffff0000u);
        float ry0 = __uint_as_float(pkb << 16), ry1 = __uint_as_float(pkb & 0xffff0000u);
        const float2 cs = smTab[(j - 24) * 4 + t];
        attn::rope_pair(rx0, rx1, cs.x, cs.y, true);
        attn::rope_pair(ry0, ry1, cs.x, cs.y, true);
        pka = pack_bf16x2_34(rx0, rx1);
        pkb = pack_bf16x2_34(ry0, ry1);
      }
      pk0 = pka;
      pk1 = pkb;
    };

    if constexpr (kOutFmt == 0) {
      uint32_t* w_buf = reinterpret_cast<uint32_t*>(smOut_buf) + wid * 1024;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
        for (int bh = hf * 4; bh < hf * 4 + 4; ++bh) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int j = bh * 4 + k;
            uint32_t pk0, pk1;
            get_pk(j, pk0, pk1);
            w_buf[g * 64 + ((bh - hf * 4) * 4 + k) * 4 + t] = pk0;
            w_buf[(g + 8) * 64 + ((bh - hf * 4) * 4 + k) * 4 + t] = pk1;
          }
        }
        __syncwarp();
#pragma unroll
        for (int u = lane; u < 256; u += 32) {
          const int h_loc = u >> 4;
          const int c_u4 = u & 15;
          const uint4 v = reinterpret_cast<const uint4*>(w_buf)[u];
          st128_ev1(a.out + (((size_t)r * 64 + h_base + h_loc) * 512 + sw * 256 + hf * 128 + c_u4 * 8), v, ef);
        }
        if (hf == 0) __syncwarp();
      }
    } else if constexpr (kOutFmt == 1) {
      uint32_t* w_u32 = reinterpret_cast<uint32_t*>(smOut_buf) + wid * 1024;
      uint64_t sc_pack0 = 0ull, sc_pack1 = 0ull;
#pragma unroll
      for (int bh = 0; bh < 8; ++bh) {
        uint32_t pk0[4], pk1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = bh * 4 + k;
          get_pk(j, pk0[k], pk1[k]);
          amax0 = fmaxf(amax0, fmaxf(fabsf(__uint_as_float(pk0[k] << 16)), fabsf(__uint_as_float(pk0[k] & 0xffff0000u))));
          amax1 = fmaxf(amax1, fmaxf(fabsf(__uint_as_float(pk1[k] << 16)), fabsf(__uint_as_float(pk1[k] & 0xffff0000u))));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
        const uint32_t s0 = act_scale_byte(amax0);
        const uint32_t s1 = act_scale_byte(amax1);
        const uint32_t inv_bf2_0 = ((254u - s0) << 7) | ((254u - s0) << 23);
        const uint32_t inv_bf2_1 = ((254u - s1) << 7) | ((254u - s1) << 23);
        if (t == 0) {
          sc_pack0 |= (uint64_t)(s0 & 0xFFu) << (bh * 8);
          sc_pack1 |= (uint64_t)(s1 & 0xFFu) << (bh * 8);
        }
        const int row = g + (t & 1) * 8;
        const int swz_mask = ((row & 7) << 2) ^ ((row & 8) >> 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t p0 = (uint32_t)bf16x2_scale_e4m3x2(pk0[k], inv_bf2_0);
          const uint32_t p1 = (uint32_t)bf16x2_scale_e4m3x2(pk1[k], inv_bf2_1);
          const uint32_t mine = (t & 1) ? p1 : p0;
          const uint32_t peer = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? p0 : p1, 1);
          const uint32_t val32 = (t & 1) ? (peer | (mine << 16)) : (mine | (peer << 16));
          const int u32_col = bh * 8 + k * 2 + (t >> 1);
          w_u32[row * 64 + (u32_col ^ swz_mask)] = val32;
        }
      }
      __syncwarp();
      uint8_t* oq = reinterpret_cast<uint8_t*>(a.out);
      uint8_t* os = oq + (size_t)a.rows * 64 * 512;
      const uint4* w_u4 = reinterpret_cast<const uint4*>(w_u32);
      uint4* dst_fp8 = reinterpret_cast<uint4*>(oq + ((size_t)r * 64 + h_base) * 512 + sw * 256);
#pragma unroll
      for (int u = lane; u < 256; u += 32) {
        const int h_loc = u >> 4;
        const int c = u & 15;
        uint4 v = w_u4[h_loc * 16 + (c ^ (h_loc & 7))];
        if (h_loc >= 8) v = make_uint4(v.z, v.w, v.x, v.y);
        st128_ev1(dst_fp8 + h_loc * 32 + c, v, ef);
      }
      if (t == 0) {
        const uint2 sv0 = make_uint2((uint32_t)sc_pack0, (uint32_t)(sc_pack0 >> 32));
        const uint2 sv1 = make_uint2((uint32_t)sc_pack1, (uint32_t)(sc_pack1 >> 32));
        st64_ev1(os + ((size_t)r * 64 + h_base + g) * 16 + sw * 8, sv0, ef);
        st64_ev1(os + ((size_t)r * 64 + h_base + g + 8) * 16 + sw * 8, sv1, ef);
      }
    } else {
      uint8_t* smOut_fp4 = reinterpret_cast<uint8_t*>(smOut_buf);
      uint8_t* smOut_sc_hg = reinterpret_cast<uint8_t*>(&smP2[h_base * 8]);
#pragma unroll
      for (int bh = 0; bh < 8; ++bh) {
        uint32_t pk0[4], pk1[4];
        float amax0 = 0.0f, amax1 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = bh * 4 + k;
          get_pk(j, pk0[k], pk1[k]);
          amax0 = fmaxf(amax0, fmaxf(fabsf(__uint_as_float(pk0[k] << 16)), fabsf(__uint_as_float(pk0[k] & 0xffff0000u))));
          amax1 = fmaxf(amax1, fmaxf(fabsf(__uint_as_float(pk1[k] << 16)), fabsf(__uint_as_float(pk1[k] & 0xffff0000u))));
        }
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFu, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFu, amax1, 2));
        const uint32_t s0 = act_scale_byte_fp4(amax0);
        const uint32_t s1 = act_scale_byte_fp4(amax1);
        const float inv0_q = __uint_as_float((254u - s0) << 23);
        const float inv1_q = __uint_as_float((254u - s1) << 23);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c0 = (bh * 4 + k) * 8 + t * 2;
          const float fx0 = __uint_as_float(pk0[k] << 16), fx1 = __uint_as_float(pk0[k] & 0xffff0000u);
          const float fy0 = __uint_as_float(pk1[k] << 16), fy1 = __uint_as_float(pk1[k] & 0xffff0000u);
          smOut_fp4[(h_base + g) * 256 + ((sw * 256 + c0) >> 1)] = (uint8_t)e2m1x2_pack(fx0 * inv0_q, fx1 * inv0_q);
          smOut_fp4[(h_base + g + 8) * 256 + ((sw * 256 + c0) >> 1)] = (uint8_t)e2m1x2_pack(fy0 * inv1_q, fy1 * inv1_q);
        }
        if (t == 0) {
          smOut_sc_hg[g * 16 + sw * 8 + bh] = (uint8_t)s0;
          smOut_sc_hg[(g + 8) * 16 + sw * 8 + bh] = (uint8_t)s1;
        }
      }
      pa::bar_sync(1 + hg, 64);
      const int hg_tid = sw * 32 + lane;
      uint8_t* oq4 = reinterpret_cast<uint8_t*>(a.out);
      uint8_t* os4 = oq4 + (size_t)a.rows * 64 * 256;
      uint4* dst_fp4 = reinterpret_cast<uint4*>(oq4 + ((size_t)r * 64 + h_base) * 256);
      const uint4* src_fp4 = reinterpret_cast<const uint4*>(smOut_fp4 + h_base * 256);
#pragma unroll
      for (int u = hg_tid; u < 256; u += 64) st128_ev1(dst_fp4 + u, src_fp4[u], ef);
      if (hg_tid < 16)
        st128_ev1(reinterpret_cast<uint4*>(os4 + ((size_t)r * 64 + h_base) * 16) + hg_tid,
                  reinterpret_cast<const uint4*>(smOut_sc_hg)[hg_tid], ef);
    }
  }
}

// ---- Blackwell native NVFP4 488-TFLOPS sparse QK + FP8 window QK (DSGB10_PF_ATTN32=3) ----
__device__ __forceinline__ void mma_nvf4(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
  asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

// Wave 4A: Fused single-pass FP8 + NVFP4 collaborative Q quant (reads k32OffQ & runs RoPE ONCE!).
// Immediately frees k32OffQ (32 KB) at b=0 so b=1 (32 KB FP8 window) overlaps behind b=0 compute!
__device__ __forceinline__ void load_q_fused_collab(uint8_t* sm, const float2* tb, int kg, int dg, bool need_nvf4,
                                                    uint32_t (&qa0)[8][4], uint8_t (&qsc0)[8],
                                                    uint32_t (&qa1)[8][4], uint8_t (&qsc1)[8]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  uint32_t* qa_sm = reinterpret_cast<uint32_t*>(sm + k32OffSx);
  uint8_t* qsc_sm = sm + k32OffSx + 16384;
  uint32_t* q4_sm = reinterpret_cast<uint32_t*>(sm + k32OffQ4);
  uint32_t* q4sc_sm = q4_sm + 2048;
  const int s4 = kg;
#pragma unroll
  for (int hg = 0; hg < 2; ++hg) {
    const uint8_t* qsm = sm + k32OffQ + hg * (kHeads * kHead * 2);
    uint32_t q4v[4];
    uint32_t q4sc_lane = 0;
    const int idx0 = ((dg * 2 + hg) * 8 + 2 * kg);
    const int idx1 = idx0 + 1;
    uint32_t* dst0 = qa_sm + idx0 * 128;
    uint32_t* dst1 = qa_sm + idx1 * 128;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int h = g + 8 * hh;
      const int c_lo = 32 * dg + 8 * s4 + t;
      const int c_hi = c_lo + 4;
      const uint4 vlo = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c_lo) * 16);
      const uint4 vhi = *reinterpret_cast<const uint4*>(qsm + h * 1024 + qswz(h, c_hi) * 16);
      float xl[8] = {__uint_as_float(vlo.x << 16), __uint_as_float(vlo.x & 0xffff0000u),
                     __uint_as_float(vlo.y << 16), __uint_as_float(vlo.y & 0xffff0000u),
                     __uint_as_float(vlo.z << 16), __uint_as_float(vlo.z & 0xffff0000u),
                     __uint_as_float(vlo.w << 16), __uint_as_float(vlo.w & 0xffff0000u)};
      float xh[8] = {__uint_as_float(vhi.x << 16), __uint_as_float(vhi.x & 0xffff0000u),
                     __uint_as_float(vhi.y << 16), __uint_as_float(vhi.y & 0xffff0000u),
                     __uint_as_float(vhi.z << 16), __uint_as_float(vhi.z & 0xffff0000u),
                     __uint_as_float(vhi.w << 16), __uint_as_float(vhi.w & 0xffff0000u)};
      if (dg == 1 && s4 == 3) {
        const int d_lo = 8 * t;
        const int d_hi = 32 + 8 * t;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs0 = tb[d_lo / 2 + j];
          attn::rope_pair(xl[2 * j], xl[2 * j + 1], cs0.x, cs0.y, false);
          const float2 cs1 = tb[d_hi / 2 + j];
          attn::rope_pair(xh[2 * j], xh[2 * j + 1], cs1.x, cs1.y, false);
        }
      }
      float mxl = fmaxf(fmaxf(fmaxf(fabsf(xl[0]), fabsf(xl[1])), fmaxf(fabsf(xl[2]), fabsf(xl[3]))),
                        fmaxf(fmaxf(fabsf(xl[4]), fabsf(xl[5])), fmaxf(fabsf(xl[6]), fabsf(xl[7]))));
      float mxh = fmaxf(fmaxf(fmaxf(fabsf(xh[0]), fabsf(xh[1])), fmaxf(fabsf(xh[2]), fabsf(xh[3]))),
                        fmaxf(fmaxf(fabsf(xh[4]), fabsf(xh[5])), fmaxf(fabsf(xh[6]), fabsf(xh[7]))));
      mxl = fmaxf(mxl, __shfl_xor_sync(0xffffffffu, mxl, 1));
      mxh = fmaxf(mxh, __shfl_xor_sync(0xffffffffu, mxh, 1));
      // FP8 quant (32-dim scale groups: reduce across t^2)
      const float mxf0 = fmaxf(mxl, __shfl_xor_sync(0xffffffffu, mxl, 2));
      const float mxf1 = fmaxf(mxh, __shfl_xor_sync(0xffffffffu, mxh, 2));
      const uint32_t sb0 = act_scale_byte(mxf0), sb1 = act_scale_byte(mxf1);
      const float invf0 = __uint_as_float((254u - sb0) << 23);
      const float invf1 = __uint_as_float((254u - sb1) << 23);
      const int fslot = ((t >> 1) * 2 + hh) * 32 + g * 4 + (t & 1) * 2;
      dst0[fslot]     = quant4_e4m3(xl[0], xl[1], xl[2], xl[3], invf0);
      dst0[fslot + 1] = quant4_e4m3(xl[4], xl[5], xl[6], xl[7], invf0);
      dst1[fslot]     = quant4_e4m3(xh[0], xh[1], xh[2], xh[3], invf1);
      dst1[fslot + 1] = quant4_e4m3(xh[4], xh[5], xh[6], xh[7], invf1);
      if ((t & 1) == hh) {
        qsc_sm[idx0 * 32 + lane] = (uint8_t)sb0;
        qsc_sm[idx1 * 32 + lane] = (uint8_t)sb1;
      }
      // NVFP4 quant (16-dim scale groups already in mxl/mxh!)
      if (need_nvf4) {
        uint32_t sc16 = 0;
        asm("{.reg .b16 q; cvt.rn.satfinite.e4m3x2.f32 q, %1, %2; cvt.u32.u16 %0, q;}"
            : "=r"(sc16) : "f"(mxh * (1.f / 6.f)), "f"(mxl * (1.f / 6.f)));
        const uint32_t h2 = pa::e4m3x2_h2(sc16);
        const float2 sf = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        const float invl = sf.x > 0.f ? fast_rcpf(sf.x) : 0.f;
        const float invh = sf.y > 0.f ? fast_rcpf(sf.y) : 0.f;
        q4v[hh] = quant8_e2m1(xl, invl);
        q4v[2 + hh] = quant8_e2m1(xh, invh);
        const uint32_t sc_lo = sc16 & 0xffu, sc_hi = (sc16 >> 8) & 0xffu;
        const uint32_t b0 = __shfl_sync(0xffffffffu, sc_lo, g * 4 + 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, sc_lo, g * 4 + 2);
        const uint32_t b2 = __shfl_sync(0xffffffffu, sc_hi, g * 4 + 0);
        const uint32_t b3 = __shfl_sync(0xffffffffu, sc_hi, g * 4 + 2);
        if ((t & 1) == hh) q4sc_lane = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
    }
    if (need_nvf4) {
      const int idx4 = ((dg * 2 + hg) * 4 + s4);
      uint32_t* d4 = q4_sm + idx4 * 128 + lane;
      d4[0] = q4v[0]; d4[32] = q4v[1]; d4[64] = q4v[2]; d4[96] = q4v[3];
      if (t < 2) q4sc_sm[idx4 * 16 + g * 2 + t] = q4sc_lane;
    }
  }
  __syncthreads();
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int i0 = ((dg * 2 + 0) * 8 + s);
    const uint32_t* p0 = qa_sm + i0 * 128 + lane;
    qa0[s][0] = p0[0]; qa0[s][1] = p0[32]; qa0[s][2] = p0[64]; qa0[s][3] = p0[96];
    qsc0[s] = qsc_sm[i0 * 32 + lane];
    const int i1 = ((dg * 2 + 1) * 8 + s);
    const uint32_t* p1 = qa_sm + i1 * 128 + lane;
    qa1[s][0] = p1[0]; qa1[s][1] = p1[32]; qa1[s][2] = p1[64]; qa1[s][3] = p1[96];
    qsc1[s] = qsc_sm[i1 * 32 + lane];
  }
  __syncthreads();  // done reading k32OffSx AND k32OffQ!
}

__device__ __forceinline__ void load_q4_from_smem(const uint8_t* sm, int dg,
                                                  uint32_t (&q4_0)[4][4], uint32_t (&q4sc0)[4],
                                                  uint32_t (&q4_1)[4][4], uint32_t (&q4sc1)[4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint32_t* q4_sm = reinterpret_cast<const uint32_t*>(sm + k32OffQ4);
  const uint32_t* q4sc_sm = q4_sm + 2048;
#pragma unroll
  for (int si = 0; si < 4; ++si) {
    const int i0 = ((dg * 2 + 0) * 4 + si);
    const uint32_t* p0 = q4_sm + i0 * 128 + lane;
    q4_0[si][0] = p0[0]; q4_0[si][1] = p0[32]; q4_0[si][2] = p0[64]; q4_0[si][3] = p0[96];
    q4sc0[si] = q4sc_sm[i0 * 16 + g * 2 + (t & 1)];
    const int i1 = ((dg * 2 + 1) * 4 + si);
    const uint32_t* p1 = q4_sm + i1 * 128 + lane;
    q4_1[si][0] = p1[0]; q4_1[si][1] = p1[32]; q4_1[si][2] = p1[64]; q4_1[si][3] = p1[96];
    q4sc1[si] = q4sc_sm[i1 * 16 + g * 2 + (t & 1)];
  }
}

__device__ __forceinline__ void qk_block32_win_fp8(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                                   const uint32_t (&qa0)[8][4], const uint8_t (&qsc0)[8],
                                                   const uint32_t (&qa1)[8][4], const uint8_t (&qsc1)[8],
                                                   float (&acc0)[2][4], float (&acc1)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.f;
    acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 512;
    const uint8_t* srow = scl + k * 32 + 8 * dg;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + swz(k, 16 * dg + 2 * s) * 16 + 4 * t);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + swz(k, 16 * dg + 2 * s + 1) * 16 + 4 * t);
      const uint32_t sfb = srow[s];
      mma_e4m3_e4m3(acc0[j], qa0[s][0], qa0[s][1], qa0[s][2], qa0[s][3], b0, b1, qsc0[s], sfb);
      mma_e4m3_e4m3(acc1[j], qa1[s][0], qa1[s][1], qa1[s][2], qa1[s][3], b0, b1, qsc1[s], sfb);
    }
  }
}

__device__ __forceinline__ void qk_block32_nvf4(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                                const uint32_t (&q4_0)[4][4], const uint32_t (&q4sc0)[4],
                                                const uint32_t (&q4_1)[4][4], const uint32_t (&q4sc1)[4],
                                                float (&acc0)[2][4], float (&acc1)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    acc0[j][0] = acc0[j][1] = acc0[j][2] = acc0[j][3] = 0.f;
    acc1[j][0] = acc1[j][1] = acc1[j][2] = acc1[j][3] = 0.f;
    const int k = 16 * kg + 8 * j + g;
    const uint8_t* row = cod + k * 256;
    const uint32_t* srow = reinterpret_cast<const uint32_t*>(scl + k * 32 + 16 * dg);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const uint32_t b0 = *reinterpret_cast<const uint32_t*>(row + swz(k, 8 * dg + 2 * s) * 16 + 4 * t);
      const uint32_t b1 = *reinterpret_cast<const uint32_t*>(row + swz(k, 8 * dg + 2 * s + 1) * 16 + 4 * t);
      const uint32_t sfb = srow[s];
      mma_nvf4(acc0[j], q4_0[s][0], q4_0[s][1], q4_0[s][2], q4_0[s][3], b0, b1, q4sc0[s], sfb);
      mma_nvf4(acc1[j], q4_1[s][0], q4_1[s][1], q4_1[s][2], q4_1[s][3], b0, b1, q4sc1[s], sfb);
    }
  }
}

template <int kOutFmt>
__global__ void __launch_bounds__(kThreads, 1) attn_p32_nvf4_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 1, dg = w & 1, g = lane >> 2, t = lane & 3;
  float* sx = reinterpret_cast<float*>(sm + k32OffSx);
  float* red_m0 = reinterpret_cast<float*>(sm + k32OffRed);
  uint16_t* ps0 = reinterpret_cast<uint16_t*>(sm + k32OffP);
  uint16_t* ps1 = ps0 + kHeads * kPS;
  const int hg_pair = (int)(blockIdx.x & 1);
  const int bx = (int)(blockIdx.x >> 1);
  const int G = (int)(gridDim.x >> 1);
  const int q_rows = a.rows / G, rem_rows = a.rows % G;
  const int r0 = bx * q_rows + (bx < rem_rows ? bx : rem_rows);
  const int nrows = q_rows + (bx < rem_rows ? 1 : 0);
  if (nrows == 0) return;
  const float scale2 = a.scale * kLog2E;

  int p_cur = __ldg(a.pos + r0);
  int p_nxt = 1 < nrows ? __ldg(a.pos + r0 + 1) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + r0) : 0;
  int s_nxt = (a.seg_base && 1 < nrows) ? __ldg(a.seg_base + r0 + 1) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + r0) : 0;
  int c_nxt = (a.ckv.slot && 1 < nrows) ? __ldg(a.ckv.slot + r0 + 1) : 0;
  issue_q32(a, sm, r0, hg_pair, p_cur, 0);
  issue_win32_to(a, sm, p_cur, 0, sm + k32OffCode, 0, s_cur);
  if (a.kmax > 0) issue_tk32(a, sm, r0);
  pa::cp_commit();

  float o0[8][4], o1[8][4];
  float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f}, l0[2] = {0.f, 0.f}, l1[2] = {0.f, 0.f};

  // Wave 4A: dg-split fused softmax with double-buffered red/ps + optional cp_wait_all fused into __syncthreads_or!
  auto softmax_split = [&](float (&s0)[2][4], float (&s1)[2][4], const uint8_t* val, int b,
                           float* rm0_buf, uint16_t* ps0_buf, bool wait_cp_before_bar) {
    float* r_m0 = rm0_buf;
    float* r_m1 = r_m0 + 4 * kHeads;
    float* r_l0 = r_m1 + 4 * kHeads;
    float* r_l1 = r_l0 + 4 * kHeads;
    uint16_t* p_s0 = ps0_buf;
    uint16_t* p_s1 = p_s0 + kHeads * kPS;
    float s[2][4];
    {
      float* mine = sx + (w * 32 + lane) * 8;
      if (dg == 0) {
        *reinterpret_cast<float4*>(mine) = make_float4(s1[0][0], s1[0][1], s1[0][2], s1[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s1[1][0], s1[1][1], s1[1][2], s1[1][3]);
      } else {
        *reinterpret_cast<float4*>(mine) = make_float4(s0[0][0], s0[0][1], s0[0][2], s0[0][3]);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(s0[1][0], s0[1][1], s0[1][2], s0[1][3]);
      }
      pa::bar_sync(1 + kg, 64);
      const float* oth = sx + ((w ^ 1) * 32 + lane) * 8;
      const float4 u0 = *reinterpret_cast<const float4*>(oth);
      const float4 u1 = *reinterpret_cast<const float4*>(oth + 4);
      if (dg == 0) {
        s[0][0] = __fadd_rn(s0[0][0], u0.x); s[0][1] = __fadd_rn(s0[0][1], u0.y);
        s[0][2] = __fadd_rn(s0[0][2], u0.z); s[0][3] = __fadd_rn(s0[0][3], u0.w);
        s[1][0] = __fadd_rn(s0[1][0], u1.x); s[1][1] = __fadd_rn(s0[1][1], u1.y);
        s[1][2] = __fadd_rn(s0[1][2], u1.z); s[1][3] = __fadd_rn(s0[1][3], u1.w);
      } else {
        s[0][0] = __fadd_rn(s1[0][0], u0.x); s[0][1] = __fadd_rn(s1[0][1], u0.y);
        s[0][2] = __fadd_rn(s1[0][2], u0.z); s[0][3] = __fadd_rn(s1[0][3], u0.w);
        s[1][0] = __fadd_rn(s1[1][0], u1.x); s[1][1] = __fadd_rn(s1[1][1], u1.y);
        s[1][2] = __fadd_rn(s1[1][2], u1.z); s[1][3] = __fadd_rn(s1[1][3], u1.w);
      }
    }
    float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const bool ok = val[16 * kg + 8 * j + 2 * t + (e & 1)] != 0;
        s[j][e] = ok ? __fmul_rn(s[j][e], scale2) : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[j][e]);
        else mx1 = fmaxf(mx1, s[j][e]);
      }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
      mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
    }
    float* my_rm = dg ? r_m1 : r_m0;
    float* my_rl = dg ? r_l1 : r_l0;
    uint16_t* my_ps = dg ? p_s1 : p_s0;
    if (t == 0) { my_rm[kg * kHeads + g] = mx0; my_rm[kg * kHeads + g + 8] = mx1; }

    auto make_p = [&](float mm0, float mm1) {
      float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float p0 = attn::bfround(fast_exp2f(__fsub_rn(s[j][0], mm0)));
        const float p1 = attn::bfround(fast_exp2f(__fsub_rn(s[j][1], mm0)));
        const float p2 = attn::bfround(fast_exp2f(__fsub_rn(s[j][2], mm1)));
        const float p3 = attn::bfround(fast_exp2f(__fsub_rn(s[j][3], mm1)));
        sum0 = __fadd_rn(__fadd_rn(sum0, p0), p1);
        sum1 = __fadd_rn(__fadd_rn(sum1, p2), p3);
        const int col = 16 * kg + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(my_ps + g * kPS + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(my_ps + (g + 8) * kPS + col) = pa::pack_h2(p2, p3);
      }
#pragma unroll
      for (int x = 1; x < 4; x <<= 1) {
        sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
        sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
      }
      if (t == 0) { my_rl[kg * kHeads + g] = sum0; my_rl[kg * kHeads + g + 8] = sum1; }
    };

    const float cur_m0 = dg ? m0[1] : m0[0];
    const float cur_m1 = dg ? m1[1] : m1[0];
    if (b > 0) make_p(cur_m0, cur_m1);
    if (wait_cp_before_bar) pa::cp_wait_all();
    if (__syncthreads_or(b == 0 || mx0 > cur_m0 + kLazyLog2 || mx1 > cur_m1 + kLazyLog2)) {
      auto rescale_o = [&](const float* rm_sm, float& rm0, float& rm1, float& rl0, float& rl1, float (&oo)[8][4]) {
        float bm0 = rm_sm[g], bm1 = rm_sm[g + 8];
#pragma unroll
        for (int q = 1; q < 4; ++q) {
          bm0 = fmaxf(bm0, rm_sm[q * kHeads + g]);
          bm1 = fmaxf(bm1, rm_sm[q * kHeads + g + 8]);
        }
        const float mn0 = fmaxf(rm0, bm0), mn1 = fmaxf(rm1, bm1);
        const float al0 = fast_exp2f(__fsub_rn(rm0, mn0)), al1 = fast_exp2f(__fsub_rn(rm1, mn1));
        rl0 = __fmul_rn(rl0, al0); rl1 = __fmul_rn(rl1, al1);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
          oo[n][0] = __fmul_rn(oo[n][0], al0); oo[n][1] = __fmul_rn(oo[n][1], al0);
          oo[n][2] = __fmul_rn(oo[n][2], al1); oo[n][3] = __fmul_rn(oo[n][3], al1);
        }
        rm0 = mn0; rm1 = mn1;
      };
      rescale_o(r_m0, m0[0], m1[0], l0[0], l1[0], o0);
      rescale_o(r_m1, m0[1], m1[1], l0[1], l1[1], o1);
      make_p(dg ? m0[1] : m0[0], dg ? m1[1] : m1[0]);
      __syncthreads();
    }
    l0[0] = __fadd_rn(l0[0], __fadd_rn(__fadd_rn(__fadd_rn(r_l0[g], r_l0[kHeads + g]), r_l0[2 * kHeads + g]), r_l0[3 * kHeads + g]));
    l1[0] = __fadd_rn(l1[0], __fadd_rn(__fadd_rn(__fadd_rn(r_l0[g + 8], r_l0[kHeads + g + 8]), r_l0[2 * kHeads + g + 8]), r_l0[3 * kHeads + g + 8]));
    l0[1] = __fadd_rn(l0[1], __fadd_rn(__fadd_rn(__fadd_rn(r_l1[g], r_l1[kHeads + g]), r_l1[2 * kHeads + g]), r_l1[3 * kHeads + g]));
    l1[1] = __fadd_rn(l1[1], __fadd_rn(__fadd_rn(__fadd_rn(r_l1[g + 8], r_l1[kHeads + g + 8]), r_l1[2 * kHeads + g + 8]), r_l1[3 * kHeads + g + 8]));
  };

  for (int ri = 0; ri < nrows; ++ri) {
    const int r = r0 + ri;
    const float2* tb = reinterpret_cast<const float2*>(sm + k32OffTab + (ri & 1) * kRope * 4);
    if (ri > 0) {
      p_cur = p_nxt;
      p_nxt = ri + 1 < nrows ? __ldg(a.pos + r + 1) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && ri + 1 < nrows) ? __ldg(a.seg_base + r + 1) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && ri + 1 < nrows) ? __ldg(a.ckv.slot + r + 1) : 0;
    }
    const uint8_t* ckv_kv = a.ckv.kv + (size_t)c_cur * a.ckv.kv_stride;
    const uint8_t* ckv_sc = a.ckv.sc + (size_t)c_cur * a.ckv.sc_stride;
    bool q_issued = false;
    // Phase 1: exact FP8 window blocks (b = 0 in k32OffCode/st=0, b = 1 overlapped in dead k32OffQ/st=2!)
    {
      uint32_t qa0[8][4], qa1[8][4];
      uint8_t qsc0[8], qsc1[8];
      pa::cp_wait_all();
      __syncthreads();
      load_q_fused_collab(sm, tb, kg, dg, a.nb > 2, qa0, qsc0, qa1, qsc1);
      // k32OffQ is now 100% free! Overlap b=1 (32KB FP8 window) with b=0 compute!
      if (1 < a.nb) {
        issue_win32_to(a, sm, p_cur, 1, sm + k32OffQ, 2, s_cur);
        pa::cp_commit();
      }
#pragma unroll
      for (int n = 0; n < 8; ++n) {
        o0[n][0] = o0[n][1] = o0[n][2] = o0[n][3] = 0.f;
        o1[n][0] = o1[n][1] = o1[n][2] = o1[n][3] = 0.f;
      }
      m0[0] = m0[1] = m1[0] = m1[1] = -1e30f;
      l0[0] = l0[1] = l1[0] = l1[1] = 0.f;
      {
        const uint8_t* cod = sm + k32OffCode;
        const uint8_t* scl = sm + k32OffScl;
        const uint8_t* val = sm + k32OffValid;
        float s0[2][4], s1[2][4];
        qk_block32_win_fp8(cod, scl, kg, dg, qa0, qsc0, qa1, qsc1, s0, s1);
        softmax_split(s0, s1, val, 0, red_m0, ps0, false);
        pv_block32<true>(cod, scl, ps0, ps1, w, o0, o1);
      }
      if (1 < a.nb) {
        pa::cp_wait_all();
        __syncthreads();  // b=1 landed in k32OffQ/st=2, and b=0 done with k32OffCode/st=0,1!
        if (a.nb > 2) {
          issue_sparse32(sm, ckv_kv, ckv_sc, 2, 0);
          pa::cp_commit();
          if (3 < a.nb) {
            issue_sparse32(sm, ckv_kv, ckv_sc, 3, 1);
            pa::cp_commit();
          }
        }
        const uint8_t* cod = sm + k32OffQ;
        const uint8_t* scl = sm + k32OffScl + 2 * kSclB;
        const uint8_t* val = sm + k32OffValid + 2 * kBlk;
        float s0[2][4], s1[2][4];
        qk_block32_win_fp8(cod, scl, kg, dg, qa0, qsc0, qa1, qsc1, s0, s1);
        softmax_split(s0, s1, val, 1, red_m0, ps0, false);
        pv_block32<true>(cod, scl, ps0, ps1, w, o0, o1);
      }
    }
    // Phase 2: 1-barrier-per-block 3-stage pipelined NVFP4 QK + exact FP16 PV (b = 2..a.nb-1)
    // Uses dead k32OffQ4 for alt red+P buffers so b+1 QK/softmax starts WITHOUT waiting for b PV!
    if (a.nb > 2) {
      uint32_t q4_0[4][4], q4_1[4][4];
      uint32_t q4sc0[4], q4sc1[4];
      load_q4_from_smem(sm, dg, q4_0, q4sc0, q4_1, q4sc1);
      if (3 < a.nb) cp_wait1();
      else pa::cp_wait_all();
      __syncthreads();  // b=2 landed, b=1 done with k32OffQ/st=2 & ps[0], all threads done with k32OffQ4!
      float* red_alt = reinterpret_cast<float*>(sm + k32OffQ4);
      uint16_t* ps_alt0 = reinterpret_cast<uint16_t*>(sm + k32OffQ4 + 2 * 2 * 4 * kHeads * 4);
      int st = 0, st_n = 1, st_n2 = 2;
      for (int b = 2; b < a.nb; ++b) {
        const uint8_t* cod = sp3_cod(sm, st);
        const uint8_t* scl = sm + k32OffScl + st * kSclB;
        const uint8_t* val = sm + k32OffValid + st * kBlk;
        float* cur_red = (b & 1) ? red_alt : red_m0;
        uint16_t* cur_ps0 = (b & 1) ? ps_alt0 : ps0;
        uint16_t* cur_ps1 = cur_ps0 + kHeads * kPS;
        float s0[2][4], s1[2][4];
        qk_block32_nvf4(cod, scl, kg, dg, q4_0, q4sc0, q4_1, q4sc1, s0, s1);
        // Fuse cp_wait_all for b+1 into softmax_split __syncthreads_or!
        softmax_split(s0, s1, val, b, cur_red, cur_ps0, (b + 1 < a.nb));
        // After softmax_split __syncthreads_or: b-1 PV is 100% done with st_n2, and b+1 has landed!
        if (b + 2 < a.nb) {
          issue_sparse32(sm, ckv_kv, ckv_sc, b + 2, st_n2);
          pa::cp_commit();
        } else if (ri + 1 < nrows && !q_issued && st_n2 == 2 && (b + 1 >= a.nb || st_n != 2)) {
          issue_q32(a, sm, r + 1, hg_pair, p_nxt, (ri + 1) & 1);
          pa::cp_commit();
          q_issued = true;
        }
        pv_block32<false>(cod, scl, cur_ps0, cur_ps1, w, o0, o1);
        const int tmp = st; st = st_n; st_n = st_n2; st_n2 = tmp;
      }
    }
    const int dbase = 64 * w + 16 * t;
    auto write_hg = [&](int qh, float (&oo)[8][4], float rl0, float rl1, float rm0, float rm1) {
      const int hg = 2 * hg_pair + qh;
      const float d0 = __fadd_rn(rl0, fast_exp2f(__fsub_rn(__fmul_rn(__ldg(a.sink + hg * kHeads + g), kLog2E), rm0)));
      const float d1 = __fadd_rn(rl1, fast_exp2f(__fsub_rn(__fmul_rn(__ldg(a.sink + hg * kHeads + g + 8), kLog2E), rm1)));
      const float inv_d0 = fast_rcpf(d0), inv_d1 = fast_rcpf(d1);
#pragma unroll
      for (int hh = 0; hh < 2; ++hh) {
        const float idd = hh ? inv_d1 : inv_d0;
        if constexpr (kOutFmt > 0) {
          float fx[16];
          float mx = 0.f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            float x0 = __fmul_rn(oo[2 * i][2 * hh], idd), x1 = __fmul_rn(oo[2 * i + 1][2 * hh], idd);
            finish_pair_f(x0, x1, dbase + 2 * i, tb);
            fx[2 * i] = x0; fx[2 * i + 1] = x1;
            mx = fmaxf(mx, fmaxf(fabsf(x0), fabsf(x1)));
            float y0 = __fmul_rn(oo[2 * i][2 * hh + 1], idd), y1 = __fmul_rn(oo[2 * i + 1][2 * hh + 1], idd);
            finish_pair_f(y0, y1, dbase + 8 + 2 * i, tb);
            fx[8 + 2 * i] = y0; fx[8 + 2 * i + 1] = y1;
            mx = fmaxf(mx, fmaxf(fabsf(y0), fabsf(y1)));
          }
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          const size_t hrow = ((size_t)r * 4 + hg) * kHeads + g + 8 * hh;
          const uint64_t pol_o = attn_pol_ev1();
          if constexpr (kOutFmt == 2) {
            const uint32_t sb = act_scale_byte_fp4(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            const uint32_t q0 = quant8_e2m1(fx, inv);
            const uint32_t q1 = quant8_e2m1(fx + 8, inv);
            uint8_t* oq4 = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os4 = oq4 + (size_t)a.rows * (4 * kHeads * (kHead / 2));
            st64_ev1(oq4 + hrow * (kHead / 2) + (dbase >> 1), make_uint2(q0, q1), pol_o);
            if ((t & 1) == 0) os4[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          } else {
            const uint32_t sb = act_scale_byte(mx);
            const float inv = __uint_as_float((254u - sb) << 23);
            uint32_t q0 = quant4_e4m3(fx[0], fx[1], fx[2], fx[3], inv);
            uint32_t q1 = quant4_e4m3(fx[4], fx[5], fx[6], fx[7], inv);
            uint32_t q2 = quant4_e4m3(fx[8], fx[9], fx[10], fx[11], inv);
            uint32_t q3 = quant4_e4m3(fx[12], fx[13], fx[14], fx[15], inv);
            uint8_t* oq = reinterpret_cast<uint8_t*>(a.out);
            uint8_t* os = oq + (size_t)a.rows * (4 * kHeads * kHead);
            st128_ev1(oq + hrow * kHead + dbase, make_uint4(q0, q1, q2, q3), pol_o);
            if ((t & 1) == 0) os[hrow * (kHead / 32) + (dbase >> 5)] = (uint8_t)sb;
          }
        } else {
          const uint64_t pol_o = attn_pol_ev1();
          uint4* dst = reinterpret_cast<uint4*>(a.out + (((size_t)r * 4 + hg) * kHeads + g + 8 * hh) * kHead + dbase);
          uint32_t w0 = finish_pair(__fmul_rn(oo[0][2 * hh], idd), __fmul_rn(oo[1][2 * hh], idd), dbase + 0, tb);
          uint32_t w1 = finish_pair(__fmul_rn(oo[2][2 * hh], idd), __fmul_rn(oo[3][2 * hh], idd), dbase + 2, tb);
          uint32_t w2 = finish_pair(__fmul_rn(oo[4][2 * hh], idd), __fmul_rn(oo[5][2 * hh], idd), dbase + 4, tb);
          uint32_t w3 = finish_pair(__fmul_rn(oo[6][2 * hh], idd), __fmul_rn(oo[7][2 * hh], idd), dbase + 6, tb);
          st128_ev1(dst, make_uint4(w0, w1, w2, w3), pol_o);
          w0 = finish_pair(__fmul_rn(oo[0][2 * hh + 1], idd), __fmul_rn(oo[1][2 * hh + 1], idd), dbase + 8, tb);
          w1 = finish_pair(__fmul_rn(oo[2][2 * hh + 1], idd), __fmul_rn(oo[3][2 * hh + 1], idd), dbase + 10, tb);
          w2 = finish_pair(__fmul_rn(oo[4][2 * hh + 1], idd), __fmul_rn(oo[5][2 * hh + 1], idd), dbase + 12, tb);
          w3 = finish_pair(__fmul_rn(oo[6][2 * hh + 1], idd), __fmul_rn(oo[7][2 * hh + 1], idd), dbase + 14, tb);
          st128_ev1(dst + 1, make_uint4(w0, w1, w2, w3), pol_o);
        }
      }
    };
    // Overlap next row's window+topk cp.async with write_hg (write_hg only reads regs + a.sink + tb!).
    if (ri + 1 < nrows) {
      __syncthreads();
      if (!q_issued) issue_q32(a, sm, r + 1, hg_pair, p_nxt, (ri + 1) & 1);
      issue_win32_to(a, sm, p_nxt, 0, sm + k32OffCode, 0, s_nxt);
      if (a.kmax > 0) issue_tk32(a, sm, r + 1);
      pa::cp_commit();
    }
    write_hg(0, o0, l0[0], l1[0], m0[0], m1[0]);
    write_hg(1, o1, l0[1], l1[1], m0[1], m1[1]);
  }
}


// ===================================================================================================
// V3.4: 2-CTA/SM bank-conflict-free sparse attention kernel (attn_p_v34_kernel), env-gated via
// DSGB10_PF_ATTN_V3 (>= 2) / DSGB10_PF_ATTN_V32=3, default OFF. Adapted for pico-w4's PArgs:
// seg_base / seg_lo / ckv.slot / kv_stride / sc_stride, with the +Inf -> NaN div_norm34 guard.
// ===================================================================================================
constexpr int kWinBlk3 = 32;
constexpr int kCodeB3 = 16384;          // 32*512 (FP8) or 64*256 (FP4)
constexpr int kSclB3 = kBlk * 32;       // 2,048 B
constexpr int kPS3 = kBlk + 8;          // 72 halves
constexpr int kTabStride33 = 288;       // 32*8B + 16B gap + 16B align
constexpr int kOff33Code  = 0;          // 32,768 B
constexpr int kOff33Scl   = kOff33Code  + 2 * kCodeB3;
constexpr int kOff33Valid = kOff33Scl   + 2 * kSclB3;
constexpr int kOff33Tk    = kOff33Valid + 2 * kBlk;
constexpr int kOff33Tab   = kOff33Tk    + kMaxK * 4;
constexpr int kOff33P     = kOff33Tab   + 2 * kTabStride33;
constexpr int kOff33Sx    = kOff33P     + kHeads * kPS3 * 2;
constexpr int kSmem33     = kOff33Sx    + 2 * 8 * 32 * 16;
static_assert(kSmem33 == 50112 && kSmem33 <= 50176 && 2 * kSmem33 <= 101376, "2 CTAs/SM on GB10");

__device__ __forceinline__ int swz4(int k, int c) { return c ^ (((k << 2) ^ (k & 6)) & 7); }
__device__ __forceinline__ int scl_off4(int k, int b_off) { return k * 32 + (b_off ^ (((k >> 2) & 1) << 4)); }
__device__ __forceinline__ void bar_kg(int kg) {
  if (kg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
  else asm volatile("bar.sync 2, 128;" ::: "memory");
}
__device__ __forceinline__ int qswz33(int h, int c) { return c ^ (((c >> 3) ^ ((h & 1) << 1)) & 7); }
__device__ __forceinline__ float2 tb_at33(const float2* tb, int idx) { return tb[idx + ((idx >> 4) << 1)]; }

__device__ __forceinline__ void mma2_f16(float (&d0)[4], float (&d1)[4], const uint32_t (&a)[4],
                                         uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%8,%9,%10,%11}, {%12,%13}, {%0,%1,%2,%3};\n"
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%4,%5,%6,%7}, {%8,%9,%10,%11}, {%14,%15}, {%4,%5,%6,%7};\n"
      : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
        "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b00), "r"(b01), "r"(b10), "r"(b11));
}

__device__ __forceinline__ void issue_q33(const PArgs& a, uint8_t* sm, int r, int p, int cod_st, int tab_slot) {
  const uint8_t* src = reinterpret_cast<const uint8_t*>(a.q + (size_t)r * kHeads * kHead);
  uint8_t* qdst = sm + kOff33Code + cod_st * kCodeB3;
  for (int i = threadIdx.x; i < kHeads * 64; i += kThreads)
    pa::cp16(qdst + (i >> 6) * 1024 + qswz33(i >> 6, i & 63) * 16, src + i * 16, true);
  if (threadIdx.x < kRope / 4) {
    const int dst_c = threadIdx.x + (threadIdx.x >= 8 ? 1 : 0);
    pa::cp16(sm + kOff33Tab + tab_slot * kTabStride33 + dst_c * 16,
             reinterpret_cast<const uint8_t*>(a.table + (size_t)p * 32) + threadIdx.x * 16, true);
  }
}

__device__ __forceinline__ void load_q33(const uint8_t* qsrc, const float2* tb, int dg, uint32_t (&qa)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
    const int h = g + 8 * hh;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 16 * dg + 4 * t + i, d0 = 8 * c;
      const uint4 v = *reinterpret_cast<const uint4*>(qsrc + h * 1024 + qswz33(h, c) * 16);
      float x[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t wd = pa::word_of(v, j);
        x[2 * j] = __uint_as_float(wd << 16);
        x[2 * j + 1] = __uint_as_float(wd & 0xffff0000u);
      }
      if (d0 >= kHead - kRope) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 cs = tb_at33(tb, (d0 - (kHead - kRope)) / 2 + j);
          attn::rope_pair(x[2 * j], x[2 * j + 1], cs.x, cs.y, false);
          x[2 * j] = attn::bfround(x[2 * j]);
          x[2 * j + 1] = attn::bfround(x[2 * j + 1]);
        }
      }
      qa[2 * i][hh] = pa::pack_h2(x[0], x[1]);
      qa[2 * i][2 + hh] = pa::pack_h2(x[2], x[3]);
      qa[2 * i + 1][hh] = pa::pack_h2(x[4], x[5]);
      qa[2 * i + 1][2 + hh] = pa::pack_h2(x[6], x[7]);
    }
  }
}

__device__ __forceinline__ void issue_tk33(const PArgs& a, uint8_t* sm, int r) {
  const int* src = a.topk + (size_t)r * a.kmax;
  for (int i = threadIdx.x; i < a.kmax / 4; i += kThreads) pa::cp16(sm + kOff33Tk + i * 16, src + i * 4, true);
}

// ===================================================================================================
// V3.4: Zero-bank-conflict + hoisted swizzle/issue/epilogue + fast ue8m0 + paired QK/PV8 (attn_p_v34_kernel)
// - FAST_SF=false (ATTN_V32=3): 100% 0-bit exact to V3.2 (exact 2-acc QK order, exact expf, exact
//   IEEE-754 2-FMA refined division via 2x __fdiv_rn(1.f, d), exact bfround->rope_pair order!).
// - FAST_SF=true  (ATTN_V32=4): Hardware MUFU.EX2 softmax (scale*log2e) + kLazy=8 on window blocks
//   + single FMUL normalization (exact bfround->rope_pair order, FP64-accurate!).
// - Precomputes thread-constant QK FP4 swz4/scl_off4 offsets once outside the row loop (+0x800/+0x1000/+0x1800
//   and +0x100/+0x200/+0x300 immediates -> zero swz4/scl_off4 ALU across all 8 FP4 blocks x 2 kh!).
// - Paired mma2_f16 on V3.2's exact 2 accumulators in QK FP4/FP8 & PV FP8 (0 extra FADDs, 0 reassociation);
//   2-deep (b0a,b1a)<->(b0b,b1b) pipeline + early LDSM.x4 prefetch (0 st>=12!) in PV FP4.
// - Fixes ALL real SMEM bank conflicts (qswz33, padded tb, warp-packed val16, 32-bit broadcast scl/val).
// - Hoists swz/swz4/scl_off4 invariants across it=0..3 & single if(c<2) in issue_block34.
// - Fast 2/3-insn bit-exact ue8m0x2_h2 (replaces 25-insn software ue8m0_h in QK/PV FP8).
// - Hoists if(w==7) epilogue with single-insn cvt.rn.bf16x2.f32 and skips b==0 rescale & wasted make_p.
// - kSmem33 = 50,112 B <= 50,176 B, <= 128 regs, STACK:0 -> 2 CTAs/SM (16 warps/SM) on GB10!
// ===================================================================================================
template <bool FAST_SF>
__device__ __forceinline__ void issue_block34(const PArgs& a, uint8_t* sm, int p, int b, int st,
                                             int sbase = 0, int cslot = 0, int wlo = 0) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint8_t* cod = sm + kOff33Code + st * kCodeB3;
  uint8_t* scl = sm + kOff33Scl + st * kSclB3;
  uint8_t* val = sm + kOff33Valid + st * kBlk;
  if (b < 4) {
    const int c = lane;
    const int wb = FAST_SF ? (3 - b) : b;
    uint8_t* cod_base = cod + w * 512 + swz(w, c) * 16;
    const int kp0 = p - (kWindow - 1) + kWinBlk3 * wb + w;
    size_t sl[4];
    uint32_t ok_mask = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kp = kp0 + 8 * it;
      const bool ok = (kp >= wlo);
      if (ok) ok_mask |= (1u << it);
      sl[it] = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : (size_t)0;
      pa::cp16(cod_base + 4096 * it, a.win.kv + sl[it] * kHead + c * 16, ok);
    }
    if (c == 0) {
      uint8_t* scl_base = scl + scl_off4(w, 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_mask >> it) & 1u) != 0;
        pa::cp16(scl_base + 256 * it, a.win.sc + (size_t)sl[it] * 16, ok);
        val[w + 8 * it] = (uint8_t)ok;
      }
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOff33Tk) + kBlk * (b - 4);
    const int c = tid & 15, k0 = tid >> 4;
    uint8_t* cod_base = cod + k0 * 256 + swz4(k0, c) * 16;
    const uint8_t* ckv_kv = a.ckv.kv + (size_t)cslot * a.ckv.kv_stride;
    const uint8_t* ckv_sc = a.ckv.sc + (size_t)cslot * a.ckv.sc_stride;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[k0 + 16 * it];
    uint32_t ok_bits = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const bool ok = (kps[it] >= 0);
      const uint32_t e = ok ? (uint32_t)kps[it] : 0u;
      kps[it] = (int)e;
      if (ok) ok_bits |= (1u << it);
      pa::cp16(cod_base + 4096 * it, ckv_kv + (size_t)e * (kHead / 2) + c * 16, ok);
    }
    if (c < 2) {
      uint8_t* scl_base = scl + scl_off4(k0, c * 16);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_bits >> it) & 1u) != 0;
        pa::cp16(scl_base + 512 * it, ckv_sc + (size_t)(uint32_t)kps[it] * 32 + c * 16, ok);
      }
    }
    const uint32_t ok_hi = __shfl_xor_sync(0xffffffffu, ok_bits, 16);
    if (lane == 0) {
      uint16_t* val16 = reinterpret_cast<uint16_t*>(val);
#pragma unroll
      for (int it = 0; it < 4; ++it)
        val16[w + 8 * it] = (uint16_t)(((ok_bits >> it) & 1u) | (((ok_hi >> it) & 1u) << 8));
    }
  }
}

__device__ __forceinline__ void qk_fp8_v34(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const int k0 = 16 * kg + g;
  // swz(k0+8, c) == swz(k0, c) -> k1 is +4096 B; scl_off4(k0+8, 4*dg) == scl_off4(k0, 4*dg) + 256 B!
  const uint8_t* s_ptr = scl + scl_off4(k0, 4 * dg);
  const uint32_t scw0 = *reinterpret_cast<const uint32_t*>(s_ptr);
  const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(s_ptr + 256);
  const uint32_t sh = t * 8;
  const uint32_t hs0 = ue8m0_h2_splat34((scw0 >> sh) & 0xFFu);
  const uint32_t hs1 = ue8m0_h2_splat34((scw1 >> sh) & 0xFFu);
  const uint8_t* p0a = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 0) * 16;
  const uint8_t* p0b = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 1) * 16;
  uint4 c0 = *reinterpret_cast<const uint4*>(p0a);
  uint4 c1 = *reinterpret_cast<const uint4*>(p0a + 4096);
  const uint32_t w0a[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1a[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (q == 3) {
      c0 = *reinterpret_cast<const uint4*>(p0b);
      c1 = *reinterpret_cast<const uint4*>(p0b + 4096);
    }
    mma2_f16(acc[0], acc[1], qa[q],
             pa::hmul2(e4m3_h0(w0a[q]), hs0), pa::hmul2(e4m3_h1(w0a[q]), hs0),
             pa::hmul2(e4m3_h0(w1a[q]), hs1), pa::hmul2(e4m3_h1(w1a[q]), hs1));
  }
  const uint32_t w0b[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1b[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    mma2_f16(acc[0], acc[1], qa[4 + q],
             pa::hmul2(e4m3_h0(w0b[q]), hs0), pa::hmul2(e4m3_h1(w0b[q]), hs0),
             pa::hmul2(e4m3_h0(w1b[q]), hs1), pa::hmul2(e4m3_h1(w1b[q]), hs1));
  }
}

template <int KH>
__device__ __forceinline__ void qk_fp4_v34(const uint8_t* cod_k00, const uint8_t* scl_k00, uint32_t scl_sh,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  // Pure immediate offsets from precomputed thread-constant k00 = 32*kg + g!
  const uint4 c0 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096);
  const uint4 c1 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096 + 2048);
  const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512);
  const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512 + 256);
  const uint32_t hs0 = pa::e4m3x2_h2(sc0 >> scl_sh);
  const uint32_t hs1 = pa::e4m3x2_h2(sc1 >> scl_sh);
  const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t v0 = w0[q], v0s = v0 >> 8;
    const uint32_t v1 = w1[q], v1s = v1 >> 8;
    if (q < 2) {
      mma2_f16(acc[0], acc[1], qa[2 * q + 0],
               hmul2_lo(e2m1_b0(v0), hs0), hmul2_lo(e2m1_b0(v0s), hs0),
               hmul2_lo(e2m1_b0(v1), hs1), hmul2_lo(e2m1_b0(v1s), hs1));
      mma2_f16(acc[0], acc[1], qa[2 * q + 1],
               hmul2_lo(e2m1_b2(v0), hs0), hmul2_lo(e2m1_b2(v0s), hs0),
               hmul2_lo(e2m1_b2(v1), hs1), hmul2_lo(e2m1_b2(v1s), hs1));
    } else {
      mma2_f16(acc[0], acc[1], qa[2 * q + 0],
               hmul2_hi(e2m1_b0(v0), hs0), hmul2_hi(e2m1_b0(v0s), hs0),
               hmul2_hi(e2m1_b0(v1), hs1), hmul2_hi(e2m1_b0(v1s), hs1));
      mma2_f16(acc[0], acc[1], qa[2 * q + 1],
               hmul2_hi(e2m1_b2(v0), hs0), hmul2_hi(e2m1_b2(v0s), hs0),
               hmul2_hi(e2m1_b2(v1), hs1), hmul2_hi(e2m1_b2(v1s), hs1));
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block34(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                           float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kPS3 + (lane >> 4) * 8;
  if constexpr (FP8) {
    const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
    const int sc_w = 4 * (w >> 1), sc_sh = ((w & 1) * 2 + (g >> 2)) * 8;
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 512 + swz(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 512 + swz(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp8 = [&](int s, uint2 (&v)[4], uint32_t (&sw)[4]) {
      const int co = s * 8192, so = s * 512;
      v[0]  = *reinterpret_cast<const uint2*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint2*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint2*>(p_even + co + 4096);
      v[3]  = *reinterpret_cast<const uint2*>(p_odd  + co + 4096);
      sw[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sw[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sw[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sw[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4];
    uint2 v[4];
    uint32_t sw[4];
    pa::ldsm_x4(af, ps_base);
    load_fp8(0, v, sw);
#pragma unroll
    for (int s = 0; s < kWinBlk3 / 16; ++s) {
      const uint32_t s01 = ue8m0x2_h2_34((sw[0] >> sc_sh) & 0xFFu, (sw[1] >> sc_sh) & 0xFFu);
      const uint32_t s23 = ue8m0x2_h2_34((sw[2] >> sc_sh) & 0xFFu, (sw[3] >> sc_sh) & 0xFFu);
      uint32_t af_nxt[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int n0 = 2 * p, n1 = 2 * p + 1;
        const uint32_t sel0 = (n0 & 3) | ((4 + (n0 & 3)) << 4);
        const uint32_t sel1 = (n1 & 3) | ((4 + (n1 & 3)) << 4);
        const uint32_t b00 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[0].x : v[0].y, n0 < 4 ? v[1].x : v[1].y, sel0)), s01);
        const uint32_t b01 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[2].x : v[2].y, n0 < 4 ? v[3].x : v[3].y, sel0)), s23);
        const uint32_t b10 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[0].x : v[0].y, n1 < 4 ? v[1].x : v[1].y, sel1)), s01);
        const uint32_t b11 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[2].x : v[2].y, n1 < 4 ? v[3].x : v[3].y, sel1)), s23);
        if (p == 3 && s + 1 < kWinBlk3 / 16) {
          load_fp8(s + 1, v, sw);
          pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
        }
        mma2_f16(o[n0], o[n1], af, b00, b01, b10, b11);
      }
      if (s + 1 < kWinBlk3 / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  } else {
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_w = 4 * w;
    const uint32_t sc_sel = (uint32_t)(g >> 1) | ((uint32_t)(4 + (g >> 1)) << 4);
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 256 + swz4(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 256 + swz4(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
      const int co = s * 4096, so = s * 512;
      v[0]  = *reinterpret_cast<const uint32_t*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint32_t*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint32_t*>(p_even + co + 2048);
      v[3]  = *reinterpret_cast<const uint32_t*>(p_odd  + co + 2048);
      sb[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sb[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sb[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sb[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4];
    uint32_t v[4], sb[4];
    pa::ldsm_x4(af, ps_base);
    load_fp4(0, v, sb);
#pragma unroll
    for (int s = 0; s < kBlk / 16; ++s) {
      const uint32_t s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
      const uint32_t s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
      uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
      uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
      uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
      uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
      if (s + 1 < kBlk / 16) load_fp4(s + 1, v, sb);

      uint32_t b0a = pa::hmul2(e2m1_b0(e01), s01), b1a = pa::hmul2(e2m1_b0(e23), s23);
      uint32_t b0b = pa::hmul2(e2m1_b2(e01), s01), b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o[0], af, b0a, b1a);
      e01 >>= 8; e23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(e01), s01); b1a = pa::hmul2(e2m1_b0(e23), s23);
      pa::mma_f16(o[4], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(e01), s01); b1b = pa::hmul2(e2m1_b2(e23), s23);
      pa::mma_f16(o[2], af, b0a, b1a);
      b0a = pa::hmul2(e2m1_b0(o01), s01); b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o[6], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01); b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o[1], af, b0a, b1a);
      o01 >>= 8; o23 >>= 8;
      b0a = pa::hmul2(e2m1_b0(o01), s01); b1a = pa::hmul2(e2m1_b0(o23), s23);
      pa::mma_f16(o[5], af, b0b, b1b);
      b0b = pa::hmul2(e2m1_b2(o01), s01); b1b = pa::hmul2(e2m1_b2(o23), s23);
      pa::mma_f16(o[3], af, b0a, b1a);
      uint32_t af_nxt[4];
      if (s + 1 < kBlk / 16) pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
      pa::mma_f16(o[7], af, b0b, b1b);
      if (s + 1 < kBlk / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  }
}

template <bool FAST_SF>
__global__ void __launch_bounds__(kThreads, 2) attn_p_v34_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_eff = FAST_SF ? (a.scale * kLog2E) : a.scale;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff33Sx);  // [2 kg][8 slot][32 lane]
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff33P);
  auto red_m_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (dgi >> 1) * kHeads;
  };
  auto red_l_ptr = [&](int kgi, int dgi) -> float* {
    const int sl = (dgi & 1) ? 5 : 2;
    return reinterpret_cast<float*>(sx4 + (kgi * 8 + sl) * 32) + (2 + (dgi >> 1)) * kHeads;
  };
  auto exp_fn = [](float x) -> float {
    if constexpr (FAST_SF) return ex2_approx_ftz34(x);
    else return expf(x);
  };
  const int bx = (int)blockIdx.x;
  const int G = gridDim.x;
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + bx);
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int w_cur = a.seg_lo ? __ldg(a.seg_lo + bx) : a.win_lo;
  issue_q33(a, sm, bx, p_cur, 0, 0);
  issue_block34<FAST_SF>(a, sm, p_cur, 0, 1, s_cur, c_cur, w_cur);
  if (a.kmax > 0) issue_tk33(a, sm, bx);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q33(sm + kOff33Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff33Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = bx + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff33Tab + (ri & 1) * kTabStride33);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block34<FAST_SF>(a, sm, p_cur, b + 1, cur_st ^ 1, s_cur, c_cur, w_cur);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q33(a, sm, r + G, __ldg(a.pos + r + G), cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk33(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff33Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff33Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff33Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      const bool is_owner = is_win ? (dg < 2) : true;
      const int my_kbase = is_win ? (16 * kg + 8 * dg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = __fadd_rn(__fadd_rn(self[0], o0.x), __fadd_rn(o1.x, o2.x));
        dst[1] = __fadd_rn(__fadd_rn(self[1], o0.y), __fadd_rn(o1.y, o2.y));
        dst[2] = __fadd_rn(__fadd_rn(self[2], o0.z), __fadd_rn(o1.z, o2.z));
        dst[3] = __fadd_rn(__fadd_rn(self[3], o0.w), __fadd_rn(o1.w, o2.w));
      };

      if (is_win) {
        float s[2][4];
        qk_fp8_v34(cod, scl, kg, dg, qa, s);
        if (dg == 0) {
          sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else if (dg == 1) {
          sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        } else if (dg == 2) {
          sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else {
          sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_kg(kg);
        if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
        else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
      } else {
        const int qk4_k00 = 32 * kg + g;
        const uint8_t* cod_k00 = cod + qk4_k00 * 256 + swz4(qk4_k00, 4 * dg + t) * 16;
        const uint8_t* scl_k00 = scl + scl_off4(qk4_k00, 8 * dg + (t & 2) * 2);
        const uint32_t qk4_scl_sh = (uint32_t)((t & 1) << 4);
        {
          float s[2][4];
          qk_fp4_v34<0>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        {
          float s[2][4];
          qk_fp4_v34<1>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      const float lazy = FAST_SF ? (kLazy * kLog2E) : (is_win ? 0.0f : kLazy);
      float mx0 = -INFINITY, mx1 = -INFINITY;
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        const float p0 = attn::bfround(exp_fn(__fsub_rn(s_my[0], mm0)));
        const float p1 = attn::bfround(exp_fn(__fsub_rn(s_my[1], mm0)));
        const float p2 = attn::bfround(exp_fn(__fsub_rn(s_my[2], mm1)));
        const float p3 = attn::bfround(exp_fn(__fsub_rn(s_my[3], mm1)));
        float sum0 = __fadd_rn(p0, p1), sum1 = __fadd_rn(p2, p3);
        const int col = my_kbase + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          float* rl = red_l_ptr(kg, dg);
          rl[g] = sum0;
          rl[g + 8] = sum1;
        }
      };

      bool need_move = false;
      if (is_owner) {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(val + my_kbase + (t & 2) * 2);
        const uint32_t vsh = (t & 1) << 4;
        const bool ok0 = ((vw >> vsh) & 0xFFu) != 0;
        const bool ok1 = ((vw >> (vsh + 8)) & 0xFFu) != 0;
        s_my[0] = ok0 ? __fmul_rn(s_my[0], scale_eff) : -INFINITY;
        s_my[1] = ok1 ? __fmul_rn(s_my[1], scale_eff) : -INFINITY;
        s_my[2] = ok0 ? __fmul_rn(s_my[2], scale_eff) : -INFINITY;
        s_my[3] = ok1 ? __fmul_rn(s_my[3], scale_eff) : -INFINITY;
        mx0 = fmaxf(s_my[0], s_my[1]);
        mx1 = fmaxf(s_my[2], s_my[3]);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          float* rm = red_m_ptr(kg, dg);
          rm[g] = mx0;
          rm[g + 8] = mx1;
        }
        need_move = (mx0 > m0 + lazy || mx1 > m1 + lazy);
        if (b > 0 && !__any_sync(0xffffffffu, need_move)) make_p(m0, m1);
      }

      if (__syncthreads_or(b == 0 || need_move)) {
        float bm0 = fmaxf(fmaxf(red_m_ptr(0, 0)[g], red_m_ptr(0, 1)[g]),
                          fmaxf(red_m_ptr(1, 0)[g], red_m_ptr(1, 1)[g]));
        float bm1 = fmaxf(fmaxf(red_m_ptr(0, 0)[g + 8], red_m_ptr(0, 1)[g + 8]),
                          fmaxf(red_m_ptr(1, 0)[g + 8], red_m_ptr(1, 1)[g + 8]));
        if (!is_win) {
          bm0 = fmaxf(bm0, fmaxf(fmaxf(red_m_ptr(0, 2)[g], red_m_ptr(0, 3)[g]),
                                 fmaxf(red_m_ptr(1, 2)[g], red_m_ptr(1, 3)[g])));
          bm1 = fmaxf(bm1, fmaxf(fmaxf(red_m_ptr(0, 2)[g + 8], red_m_ptr(0, 3)[g + 8]),
                                 fmaxf(red_m_ptr(1, 2)[g + 8], red_m_ptr(1, 3)[g + 8])));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        if (b > 0) {
          const float al0 = exp_fn(__fsub_rn(m0, mn0)), al1 = exp_fn(__fsub_rn(m1, mn1));
          l0 = __fmul_rn(l0, al0);
          l1 = __fmul_rn(l1, al1);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            o[n][0] = __fmul_rn(o[n][0], al0);
            o[n][1] = __fmul_rn(o[n][1], al0);
            o[n][2] = __fmul_rn(o[n][2], al1);
            o[n][3] = __fmul_rn(o[n][3], al1);
          }
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        const float s0 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                   __fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]));
        const float s1 = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                   __fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]));
        l0 = __fadd_rn(l0, s0);
        l1 = __fadd_rn(l1, s1);
        pv_block34<true>(cod, scl, ps, w, o);
      } else {
        const float s0a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g], red_l_ptr(0, 1)[g]),
                                    __fadd_rn(red_l_ptr(0, 2)[g], red_l_ptr(0, 3)[g]));
        const float s0b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g], red_l_ptr(1, 1)[g]),
                                    __fadd_rn(red_l_ptr(1, 2)[g], red_l_ptr(1, 3)[g]));
        const float s1a = __fadd_rn(__fadd_rn(red_l_ptr(0, 0)[g + 8], red_l_ptr(0, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(0, 2)[g + 8], red_l_ptr(0, 3)[g + 8]));
        const float s1b = __fadd_rn(__fadd_rn(red_l_ptr(1, 0)[g + 8], red_l_ptr(1, 1)[g + 8]),
                                    __fadd_rn(red_l_ptr(1, 2)[g + 8], red_l_ptr(1, 3)[g + 8]));
        l0 = __fadd_rn(l0, __fadd_rn(s0a, s0b));
        l1 = __fadd_rn(l1, __fadd_rn(s1a, s1b));
        pv_block34<false>(cod, scl, ps, w, o);
      }

      if (b == a.nb - 1) {
        const float sk0 = FAST_SF ? __fmul_rn(__ldg(a.sink + g), kLog2E) : __ldg(a.sink + g);
        const float sk1 = FAST_SF ? __fmul_rn(__ldg(a.sink + g + 8), kLog2E) : __ldg(a.sink + g + 8);
        const float d0 = __fadd_rn(l0, exp_fn(__fsub_rn(sk0, m0)));
        const float d1 = __fadd_rn(l1, exp_fn(__fsub_rn(sk1, m1)));
        const float inv_d0 = __fdiv_rn(1.0f, d0);
        const float inv_d1 = __fdiv_rn(1.0f, d1);
        const int dbase = 64 * w + 16 * t;
        if (w < 7) {
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float dd = hh ? d1 : d0;
            const float id = hh ? inv_d1 : inv_d0;
            uint32_t wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              wv[i] = pack_bf16x2_34(div_norm34<FAST_SF>(o[2 * i][2 * hh], dd, id),
                                     div_norm34<FAST_SF>(o[2 * i + 1][2 * hh], dd, id));
              wv[4 + i] = pack_bf16x2_34(div_norm34<FAST_SF>(o[2 * i][2 * hh + 1], dd, id),
                                         div_norm34<FAST_SF>(o[2 * i + 1][2 * hh + 1], dd, id));
            }
            uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kHeads + g + 8 * hh) * kHead + dbase);
            dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
          }
        } else {
          // w == 7: dims 448..511 (inverse RoPE applied AFTER bfround, exact V3.2 / decode order!)
          const int tb_base = 8 * t;
#pragma unroll
          for (int hh = 0; hh < 2; ++hh) {
            const float dd = hh ? d1 : d0;
            const float id = hh ? inv_d1 : inv_d0;
            uint32_t wv[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const float2 c0 = tb_at33(tb, tb_base + i);
              float x0 = attn::bfround(div_norm34<FAST_SF>(o[2 * i][2 * hh], dd, id));
              float x1 = attn::bfround(div_norm34<FAST_SF>(o[2 * i + 1][2 * hh], dd, id));
              attn::rope_pair(x0, x1, c0.x, c0.y, true);
              wv[i] = pack_bf16x2_34(x0, x1);
              const float2 c1 = tb_at33(tb, tb_base + 4 + i);
              float y0 = attn::bfround(div_norm34<FAST_SF>(o[2 * i][2 * hh + 1], dd, id));
              float y1 = attn::bfround(div_norm34<FAST_SF>(o[2 * i + 1][2 * hh + 1], dd, id));
              attn::rope_pair(y0, y1, c1.x, c1.y, true);
              wv[4 + i] = pack_bf16x2_34(y0, y1);
            }
            uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kHeads + g + 8 * hh) * kHead + dbase);
            dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            dst[1] = make_uint4(wv[4], wv[5], wv[6], wv[7]);
          }
        }
      } else {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = __ldg(a.pos + r + G);
      s_cur = a.seg_base ? __ldg(a.seg_base + r + G) : 0;
      c_cur = a.ckv.slot ? __ldg(a.ckv.slot + r + G) : 0;
      w_cur = a.seg_lo ? __ldg(a.seg_lo + r + G) : a.win_lo;
      issue_block34<FAST_SF>(a, sm, p_cur, 0, cur_st, s_cur, c_cur, w_cur);
      pa::cp_commit();
      load_q33(sm + kOff33Code + (cur_st ^ 1) * kCodeB3,
               reinterpret_cast<const float2*>(sm + kOff33Tab + ((ri + 1) & 1) * kTabStride33), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}

// ===================================================================================================
// V3.5: Lossless reverse-window + vectorized LDS.128 red_m/red_l + cross-s PV + lean 120-reg epilogue
// Ported from tu95 to pico-w4's PArgs (seg_base / seg_lo / ckv.slot + kv_stride/sc_stride),
// with the +Inf -> NaN div_norm34 guard. FAST_EXP=false: pure IEEE expf + exact div_norm (lossless).
// FAST_EXP=true: ex2.approx.ftz (A/B test). Env-gated via DSGB10_PF_ATTN_V32=5/6.
// ===================================================================================================
__device__ __forceinline__ void mma_nv35(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t ue8m0x2_prmt_h2_35(uint32_t w0, uint32_t w1, uint32_t prmt_sel) {
  // prmt_sel extracts target byte into byte 3 (bits 31..24) and zeros bytes 0..2; >>1 places it in bits 30..23!
  const uint32_t f0 = __byte_perm(w0, 0u, prmt_sel) >> 1;
  const uint32_t f1 = __byte_perm(w1, 0u, prmt_sel) >> 1;
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "r"(f0), "r"(f1));
  return r;
}

__device__ __forceinline__ void bfround_pair35(float& a, float& b) {
  const uint32_t pk = pack_bf16x2_34(a, b);
  a = __uint_as_float(pk << 16);
  b = __uint_as_float(pk & 0xffff0000u);
}

__device__ __forceinline__ void issue_block35(const PArgs& a, uint8_t* sm, int p, int b, int st,
                                             int sbase = 0, int cslot = 0, int wlo = 0) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  uint8_t* cod = sm + kOff33Code + st * kCodeB3;
  uint8_t* scl = sm + kOff33Scl + st * kSclB3;
  uint8_t* val = sm + kOff33Valid + st * kBlk;
  if (b < 4) {
    const int c = lane;
    const int wb = 3 - b;
    uint8_t* cod_base = cod + w * 512 + swz(w, c) * 16;
    const int kp0 = p - (kWindow - 1) + kWinBlk3 * wb + w;
    size_t sl[4];
    uint32_t ok_mask = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kp = kp0 + 8 * it;
      const bool ok = (kp >= wlo);
      if (ok) ok_mask |= (1u << it);
      sl[it] = ok ? (a.seg_base ? (size_t)(sbase + kp) : (size_t)((kp - a.win.base) & a.win.mask)) : (size_t)0;
      pa::cp16(cod_base + 4096 * it, a.win.kv + sl[it] * kHead + c * 16, ok);
    }
    if (c == 0) {
      uint8_t* scl_base = scl + scl_off4(w, 0);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_mask >> it) & 1u) != 0;
        pa::cp16(scl_base + 256 * it, a.win.sc + sl[it] * 16, ok);
      }
#pragma unroll
      for (int it = 0; it < 4; ++it) val[w + 8 * it] = (uint8_t)((ok_mask >> it) & 1u);
    }
  } else {
    const int* tk = reinterpret_cast<const int*>(sm + kOff33Tk) + kBlk * (b - 4);
    const int c = tid & 15, k0 = tid >> 4;
    uint8_t* cod_base = cod + k0 * 256 + swz4(k0, c) * 16;
    const uint8_t* ckv_kv = a.ckv.kv + (size_t)cslot * a.ckv.kv_stride;
    const uint8_t* ckv_sc = a.ckv.sc + (size_t)cslot * a.ckv.sc_stride;
    int kps[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) kps[it] = tk[k0 + 16 * it];
    uint32_t ok_bits = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const bool ok = (kps[it] >= 0);
      const uint32_t e = ok ? (uint32_t)kps[it] : 0u;
      kps[it] = (int)e;
      if (ok) ok_bits |= (1u << it);
      pa::cp16(cod_base + 4096 * it, ckv_kv + (size_t)e * (kHead / 2) + c * 16, ok);
    }
    if (c < 2) {
      uint8_t* scl_base = scl + scl_off4(k0, c * 16);
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const bool ok = ((ok_bits >> it) & 1u) != 0;
        pa::cp16(scl_base + 512 * it, ckv_sc + (size_t)(uint32_t)kps[it] * 32 + c * 16, ok);
      }
    }
    const uint32_t ok_hi = __shfl_xor_sync(0xffffffffu, ok_bits, 16);
    if (lane == 0) {
      uint16_t* val16 = reinterpret_cast<uint16_t*>(val);
#pragma unroll
      for (int it = 0; it < 4; ++it)
        val16[w + 8 * it] = (uint16_t)(((ok_bits >> it) & 1u) | (((ok_hi >> it) & 1u) << 8));
    }
  }
}

__device__ __forceinline__ void qk_fp8_v35(const uint8_t* cod, const uint8_t* scl, int kg, int dg,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const int k0 = 16 * kg + g;
  const uint8_t* s_ptr = scl + scl_off4(k0, 4 * dg);
  const uint32_t scw0 = *reinterpret_cast<const uint32_t*>(s_ptr);
  const uint32_t scw1 = *reinterpret_cast<const uint32_t*>(s_ptr + 256);
  const uint32_t prmt_sel = 0x0444u | ((uint32_t)t << 12);
  const uint32_t hs0 = ue8m0x2_prmt_h2_35(scw0, scw0, prmt_sel);
  const uint32_t hs1 = ue8m0x2_prmt_h2_35(scw1, scw1, prmt_sel);
  const uint8_t* p0a = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 0) * 16;
  const uint8_t* p0b = cod + k0 * 512 + swz(k0, 8 * dg + 2 * t + 1) * 16;
  uint4 c0 = *reinterpret_cast<const uint4*>(p0a);
  uint4 c1 = *reinterpret_cast<const uint4*>(p0a + 4096);
  const uint32_t w0a[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1a[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    if (q == 2) {
      c0 = *reinterpret_cast<const uint4*>(p0b);
      c1 = *reinterpret_cast<const uint4*>(p0b + 4096);
    }
    mma_nv35(acc[0], qa[q], pa::hmul2(e4m3_h0(w0a[q]), hs0), pa::hmul2(e4m3_h1(w0a[q]), hs0));
    mma_nv35(acc[1], qa[q], pa::hmul2(e4m3_h0(w1a[q]), hs1), pa::hmul2(e4m3_h1(w1a[q]), hs1));
  }
  const uint32_t w0b[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1b[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    mma_nv35(acc[0], qa[4 + q], pa::hmul2(e4m3_h0(w0b[q]), hs0), pa::hmul2(e4m3_h1(w0b[q]), hs0));
    mma_nv35(acc[1], qa[4 + q], pa::hmul2(e4m3_h0(w1b[q]), hs1), pa::hmul2(e4m3_h1(w1b[q]), hs1));
  }
}

template <int KH>
__device__ __forceinline__ void qk_fp4_v35(const uint8_t* cod_k00, const uint8_t* scl_k00, uint32_t scl_sh,
                                           const uint32_t (&qa)[8][4], float (&acc)[2][4]) {
  acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
  acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;
  const uint4 c0 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096);
  const uint4 c1 = *reinterpret_cast<const uint4*>(cod_k00 + KH * 4096 + 2048);
  const uint32_t sc0 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512);
  const uint32_t sc1 = *reinterpret_cast<const uint32_t*>(scl_k00 + KH * 512 + 256);
  const uint32_t hs0 = pa::e4m3x2_h2(sc0 >> scl_sh);
  const uint32_t hs1 = pa::e4m3x2_h2(sc1 >> scl_sh);
  const uint32_t w0[4] = {c0.x, c0.y, c0.z, c0.w};
  const uint32_t w1[4] = {c1.x, c1.y, c1.z, c1.w};
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const uint32_t v0 = w0[q], v0s = v0 >> 8;
    const uint32_t v1 = w1[q], v1s = v1 >> 8;
    if (q < 2) {
      mma_nv35(acc[0], qa[2 * q + 0], hmul2_lo(e2m1_b0(v0), hs0), hmul2_lo(e2m1_b0(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 0], hmul2_lo(e2m1_b0(v1), hs1), hmul2_lo(e2m1_b0(v1s), hs1));
      mma_nv35(acc[0], qa[2 * q + 1], hmul2_lo(e2m1_b2(v0), hs0), hmul2_lo(e2m1_b2(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 1], hmul2_lo(e2m1_b2(v1), hs1), hmul2_lo(e2m1_b2(v1s), hs1));
    } else {
      mma_nv35(acc[0], qa[2 * q + 0], hmul2_hi(e2m1_b0(v0), hs0), hmul2_hi(e2m1_b0(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 0], hmul2_hi(e2m1_b0(v1), hs1), hmul2_hi(e2m1_b0(v1s), hs1));
      mma_nv35(acc[0], qa[2 * q + 1], hmul2_hi(e2m1_b2(v0), hs0), hmul2_hi(e2m1_b2(v0s), hs0));
      mma_nv35(acc[1], qa[2 * q + 1], hmul2_hi(e2m1_b2(v1), hs1), hmul2_hi(e2m1_b2(v1s), hs1));
    }
  }
}

template <bool FP8>
__device__ __forceinline__ void pv_block35(const uint8_t* cod, const uint8_t* scl, const uint16_t* ps, int w,
                                           float (&o)[8][4]) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const uint16_t* ps_base = ps + (lane & 15) * kPS3 + (lane >> 4) * 8;
  if constexpr (FP8) {
    const int c = 4 * w + (g >> 1), off = (g & 1) * 8;
    const int sc_w = 4 * (w >> 1);
    const uint32_t sc_prmt = 0x0444u | ((uint32_t)((w & 1) * 2 + (g >> 2)) << 12);
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 512 + swz(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 512 + swz(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp8 = [&](int s, uint2 (&v)[4], uint32_t (&sw)[4]) {
      const int co = s * 8192, so = s * 512;
      v[0]  = *reinterpret_cast<const uint2*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint2*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint2*>(p_even + co + 4096);
      v[3]  = *reinterpret_cast<const uint2*>(p_odd  + co + 4096);
      sw[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sw[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sw[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sw[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4], af_nxt[4];
    uint2 v[4], vn[4];
    uint32_t sw[4], swn[4];
    pa::ldsm_x4(af, ps_base);
    load_fp8(0, v, sw);
    uint32_t s01 = ue8m0x2_prmt_h2_35(sw[0], sw[1], sc_prmt);
    uint32_t s23 = ue8m0x2_prmt_h2_35(sw[2], sw[3], sc_prmt);
#pragma unroll
    for (int s = 0; s < kWinBlk3 / 16; ++s) {
      if (s + 1 < kWinBlk3 / 16) load_fp8(s + 1, vn, swn);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int n0 = 2 * p, n1 = 2 * p + 1;
        const uint32_t sel0 = (n0 & 3) | ((4 + (n0 & 3)) << 4);
        const uint32_t sel1 = (n1 & 3) | ((4 + (n1 & 3)) << 4);
        const uint32_t b00 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[0].x : v[0].y, n0 < 4 ? v[1].x : v[1].y, sel0)), s01);
        const uint32_t b01 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n0 < 4 ? v[2].x : v[2].y, n0 < 4 ? v[3].x : v[3].y, sel0)), s23);
        const uint32_t b10 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[0].x : v[0].y, n1 < 4 ? v[1].x : v[1].y, sel1)), s01);
        const uint32_t b11 = pa::hmul2(pa::e4m3x2_h2(__byte_perm(n1 < 4 ? v[2].x : v[2].y, n1 < 4 ? v[3].x : v[3].y, sel1)), s23);
        if (p == 2 && s + 1 < kWinBlk3 / 16) pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
        if (p == 3 && s + 1 < kWinBlk3 / 16) {
          s01 = ue8m0x2_prmt_h2_35(swn[0], swn[1], sc_prmt);
          s23 = ue8m0x2_prmt_h2_35(swn[2], swn[3], sc_prmt);
          v[0] = vn[0]; v[1] = vn[1]; v[2] = vn[2]; v[3] = vn[3];
        }
        mma2_f16(o[n0], o[n1], af, b00, b01, b10, b11);
      }
      if (s + 1 < kWinBlk3 / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  } else {
    const int c = 2 * w + (g >> 2), off = (g & 3) * 4, sc_w = 4 * w;
    const uint32_t sc_sel = (uint32_t)(g >> 1) | ((uint32_t)(4 + (g >> 1)) << 4);
    const int k_even = 2 * t, k_odd = 2 * t + 1;
    const uint8_t* p_even = cod + k_even * 256 + swz4(k_even, c) * 16 + off;
    const uint8_t* p_odd  = cod + k_odd  * 256 + swz4(k_odd,  c) * 16 + off;
    const uint8_t* s_base = scl + scl_off4(k_even, sc_w);
    auto load_fp4 = [&](int s, uint32_t (&v)[4], uint32_t (&sb)[4]) {
      const int co = s * 4096, so = s * 512;
      v[0]  = *reinterpret_cast<const uint32_t*>(p_even + co);
      v[1]  = *reinterpret_cast<const uint32_t*>(p_odd  + co);
      v[2]  = *reinterpret_cast<const uint32_t*>(p_even + co + 2048);
      v[3]  = *reinterpret_cast<const uint32_t*>(p_odd  + co + 2048);
      sb[0] = *reinterpret_cast<const uint32_t*>(s_base + so);
      sb[1] = *reinterpret_cast<const uint32_t*>(s_base + so + 32);
      sb[2] = *reinterpret_cast<const uint32_t*>(s_base + so + 256);
      sb[3] = *reinterpret_cast<const uint32_t*>(s_base + so + 288);
    };
    uint32_t af[4], af_nxt[4];
    uint32_t v[4], sb[4];
    pa::ldsm_x4(af, ps_base);
    load_fp4(0, v, sb);
    uint32_t s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
    uint32_t s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
    uint32_t e01 = lop3_sel_nibble(v[0], v[1] << 4);
    uint32_t o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
    uint32_t e23 = lop3_sel_nibble(v[2], v[3] << 4);
    uint32_t o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
#pragma unroll
    for (int s = 0; s < kBlk / 16; ++s) {
      if (s + 1 < kBlk / 16) load_fp4(s + 1, v, sb);
      mma2_f16(o[0], o[4], af,
               pa::hmul2(e2m1_b0(e01), s01), pa::hmul2(e2m1_b0(e23), s23),
               pa::hmul2(e2m1_b2(e01), s01), pa::hmul2(e2m1_b2(e23), s23));
      e01 >>= 8; e23 >>= 8;
      mma2_f16(o[2], o[6], af,
               pa::hmul2(e2m1_b0(e01), s01), pa::hmul2(e2m1_b0(e23), s23),
               pa::hmul2(e2m1_b2(e01), s01), pa::hmul2(e2m1_b2(e23), s23));
      if (s + 1 < kBlk / 16) {
        e01 = lop3_sel_nibble(v[0], v[1] << 4);
        e23 = lop3_sel_nibble(v[2], v[3] << 4);
      }
      mma2_f16(o[1], o[5], af,
               pa::hmul2(e2m1_b0(o01), s01), pa::hmul2(e2m1_b0(o23), s23),
               pa::hmul2(e2m1_b2(o01), s01), pa::hmul2(e2m1_b2(o23), s23));
      o01 >>= 8; o23 >>= 8;
      const uint32_t b30 = pa::hmul2(e2m1_b0(o01), s01), b31 = pa::hmul2(e2m1_b0(o23), s23);
      const uint32_t b70 = pa::hmul2(e2m1_b2(o01), s01), b71 = pa::hmul2(e2m1_b2(o23), s23);
      if (s + 1 < kBlk / 16) {
        o01 = lop3_sel_nibble(v[0] >> 4, v[1]);
        o23 = lop3_sel_nibble(v[2] >> 4, v[3]);
        s01 = pa::e4m3x2_h2(__byte_perm(sb[0], sb[1], sc_sel));
        s23 = pa::e4m3x2_h2(__byte_perm(sb[2], sb[3], sc_sel));
        pa::ldsm_x4(af_nxt, ps_base + 16 * (s + 1));
      }
      mma2_f16(o[3], o[7], af, b30, b31, b70, b71);
      if (s + 1 < kBlk / 16) {
        af[0] = af_nxt[0]; af[1] = af_nxt[1]; af[2] = af_nxt[2]; af[3] = af_nxt[3];
      }
    }
  }
}

template <bool FAST_EXP>
__global__ void __launch_bounds__(kThreads, 2) attn_p_v35_kernel(PArgs a) {
  extern __shared__ __align__(16) uint8_t sm[];
  constexpr float kLog2E = 1.44269504088896340736f;
  const float scale_eff = FAST_EXP ? (a.scale * kLog2E) : a.scale;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, kg = w >> 2, dg = w & 3, g = lane >> 2, t = lane & 3;
  float4* sx4 = reinterpret_cast<float4*>(sm + kOff33Sx);  // [2 kg][8 slot][32 lane]
  uint16_t* ps = reinterpret_cast<uint16_t*>(sm + kOff33P);
  // Vectorized bank-conflict-free red_m/red_l inside unused sx4 slot (rslot = is_win ? 6 : 2):
  //   float4[8] at +0   = red_m[0..7][dg=0..3]   (128 B)
  //   float4[8] at +128 = red_m[8..15][dg=0..3]  (128 B)
  //   float4[8] at +256 = red_l[0..7][dg=0..3]   (128 B)
  //   float4[8] at +384 = red_l[8..15][dg=0..3]  (128 B)
  auto red_base = [&](int kgi, int rslot) -> float4* { return sx4 + (kgi * 8 + rslot) * 32; };
  auto exp_fn = [](float x) -> float {
    if constexpr (FAST_EXP) return ex2_approx_ftz34(x);
    else return expf(x);
  };
  const int bx = (int)blockIdx.x;
  const int G = gridDim.x;
  const int nrows = a.rows > bx ? (a.rows - 1 - bx) / G + 1 : 0;
  if (nrows == 0) return;

  int p_cur = __ldg(a.pos + bx);
  int p_nxt = bx + G < a.rows ? __ldg(a.pos + bx + G) : 0;
  int s_cur = a.seg_base ? __ldg(a.seg_base + bx) : 0;
  int s_nxt = (a.seg_base && bx + G < a.rows) ? __ldg(a.seg_base + bx + G) : 0;
  int c_cur = a.ckv.slot ? __ldg(a.ckv.slot + bx) : 0;
  int c_nxt = (a.ckv.slot && bx + G < a.rows) ? __ldg(a.ckv.slot + bx + G) : 0;
  int w_cur = a.seg_lo ? __ldg(a.seg_lo + bx) : a.win_lo;
  int w_nxt = (a.seg_lo && bx + G < a.rows) ? __ldg(a.seg_lo + bx + G) : a.win_lo;
  issue_q33(a, sm, bx, p_cur, 0, 0);
  issue_block35(a, sm, p_cur, 0, 1, s_cur, c_cur, w_cur);
  if (a.kmax > 0) issue_tk33(a, sm, bx);
  pa::cp_commit();
  pa::cp_wait_all();
  __syncthreads();

  uint32_t qa[8][4];
  load_q33(sm + kOff33Code + 0 * kCodeB3, reinterpret_cast<const float2*>(sm + kOff33Tab), dg, qa);
  __syncthreads();

  int cur_st = 1;
  float o[8][4];
  for (int ri = 0; ri < nrows; ++ri) {
    const int r = bx + ri * G;
    const float2* tb = reinterpret_cast<const float2*>(sm + kOff33Tab + (ri & 1) * kTabStride33);
#pragma unroll
    for (int n = 0; n < 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.f, l1 = 0.f;

    for (int b = 0; b < a.nb; ++b) {
      if (b + 1 < a.nb) {
        issue_block35(a, sm, p_cur, b + 1, cur_st ^ 1, s_cur, c_cur, w_cur);
        pa::cp_commit();
      } else if (ri + 1 < nrows) {
        issue_q33(a, sm, r + G, p_nxt, cur_st ^ 1, (ri + 1) & 1);
        if (a.kmax > 0) issue_tk33(a, sm, r + G);
        pa::cp_commit();
      }

      const uint8_t* cod = sm + kOff33Code + cur_st * kCodeB3;
      const uint8_t* scl = sm + kOff33Scl + cur_st * kSclB3;
      const uint8_t* val = sm + kOff33Valid + cur_st * kBlk;
      const bool is_win = (b < 4);
      const bool is_owner = is_win ? (dg < 2) : true;
      const int rslot = is_win ? 6 : 2;
      const int my_kbase = is_win ? (16 * kg + 8 * dg) : (32 * kg + 8 * dg);
      float s_my[4];

      auto reduce3 = [&](float (&dst)[4], const float (&self)[4], int s0, int s1, int s2) {
        const float4 o0 = sx4[(kg * 8 + s0) * 32 + lane];
        const float4 o1 = sx4[(kg * 8 + s1) * 32 + lane];
        const float4 o2 = sx4[(kg * 8 + s2) * 32 + lane];
        dst[0] = __fadd_rn(__fadd_rn(self[0], o0.x), __fadd_rn(o1.x, o2.x));
        dst[1] = __fadd_rn(__fadd_rn(self[1], o0.y), __fadd_rn(o1.y, o2.y));
        dst[2] = __fadd_rn(__fadd_rn(self[2], o0.z), __fadd_rn(o1.z, o2.z));
        dst[3] = __fadd_rn(__fadd_rn(self[3], o0.w), __fadd_rn(o1.w, o2.w));
      };

      if (is_win) {
        float s[2][4];
        qk_fp8_v35(cod, scl, kg, dg, qa, s);
        if (dg == 0) {
          sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else if (dg == 1) {
          sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
        } else if (dg == 2) {
          sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        } else {
          sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
        }
        bar_kg(kg);
        if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
        else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
      } else {
        const int qk4_k00 = 32 * kg + g;
        const uint8_t* cod_k00 = cod + qk4_k00 * 256 + swz4(qk4_k00, 4 * dg + t) * 16;
        const uint8_t* scl_k00 = scl + scl_off4(qk4_k00, 8 * dg + (t & 2) * 2);
        const uint32_t qk4_scl_sh = (uint32_t)((t & 1) << 4);
        {
          float s[2][4];
          qk_fp4_v35<0>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 2) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 5) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          }
          bar_kg(kg);
          if (dg == 0) reduce3(s_my, s[0], 0, 1, 2);
          else if (dg == 1) reduce3(s_my, s[1], 3, 4, 5);
        }
        {
          float s[2][4];
          qk_fp4_v35<1>(cod_k00, scl_k00, qk4_scl_sh, qa, s);
          if (dg == 0) {
            sx4[(kg * 8 + 0) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 1) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 1) {
            sx4[(kg * 8 + 3) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
            sx4[(kg * 8 + 4) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else if (dg == 2) {
            sx4[(kg * 8 + 6) * 32 + lane] = make_float4(s[1][0], s[1][1], s[1][2], s[1][3]);
          } else {
            sx4[(kg * 8 + 7) * 32 + lane] = make_float4(s[0][0], s[0][1], s[0][2], s[0][3]);
          }
          bar_kg(kg);
          if (dg == 2) reduce3(s_my, s[0], 0, 3, 7);
          else if (dg == 3) reduce3(s_my, s[1], 1, 4, 6);
        }
      }

      const float lazy = is_win ? 0.0f : (FAST_EXP ? (kLazy * kLog2E) : kLazy);
      float* my_red = reinterpret_cast<float*>(red_base(kg, rslot));
      auto make_p = [&](float mm0, float mm1) {
        if (!is_owner) return;
        float p0 = exp_fn(__fsub_rn(s_my[0], mm0));
        float p1 = exp_fn(__fsub_rn(s_my[1], mm0));
        float p2 = exp_fn(__fsub_rn(s_my[2], mm1));
        float p3 = exp_fn(__fsub_rn(s_my[3], mm1));
        bfround_pair35(p0, p1);
        bfround_pair35(p2, p3);
        float sum0 = __fadd_rn(p0, p1), sum1 = __fadd_rn(p2, p3);
        const int col = my_kbase + 2 * t;
        *reinterpret_cast<uint32_t*>(ps + g * kPS3 + col) = pa::pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(ps + (g + 8) * kPS3 + col) = pa::pack_h2(p2, p3);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          sum0 = __fadd_rn(sum0, __shfl_xor_sync(0xffffffffu, sum0, x));
          sum1 = __fadd_rn(sum1, __shfl_xor_sync(0xffffffffu, sum1, x));
        }
        if (t == 0) {
          my_red[64 + 4 * g + dg] = sum0;
          my_red[96 + 4 * g + dg] = sum1;
        }
      };

      bool need_move = false;
      if (is_owner) {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(val + my_kbase + (t & 2) * 2);
        const uint32_t vsh = (t & 1) << 4;
        const bool ok0 = ((vw >> vsh) & 0xFFu) != 0;
        const bool ok1 = ((vw >> (vsh + 8)) & 0xFFu) != 0;
        s_my[0] = ok0 ? __fmul_rn(s_my[0], scale_eff) : -INFINITY;
        s_my[1] = ok1 ? __fmul_rn(s_my[1], scale_eff) : -INFINITY;
        s_my[2] = ok0 ? __fmul_rn(s_my[2], scale_eff) : -INFINITY;
        s_my[3] = ok1 ? __fmul_rn(s_my[3], scale_eff) : -INFINITY;
        float mx0 = fmaxf(s_my[0], s_my[1]);
        float mx1 = fmaxf(s_my[2], s_my[3]);
        need_move = (mx0 > m0 + lazy || mx1 > m1 + lazy);
        const bool warp_move = __any_sync(0xffffffffu, need_move);
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
          mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, x));
          mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, x));
        }
        if (t == 0) {
          my_red[0 + 4 * g + dg] = mx0;
          my_red[32 + 4 * g + dg] = mx1;
        }
        if (b > 0 && !warp_move) make_p(m0, m1);
      }

      if (__syncthreads_or(b == 0 || need_move)) {
        const float4* rm0 = red_base(0, rslot);
        const float4* rm1 = red_base(1, rslot);
        float bm0, bm1;
        if (is_win) {
          const float2 a0 = *reinterpret_cast<const float2*>(rm0 + g);
          const float2 b0 = *reinterpret_cast<const float2*>(rm1 + g);
          const float2 a1 = *reinterpret_cast<const float2*>(rm0 + 8 + g);
          const float2 b1 = *reinterpret_cast<const float2*>(rm1 + 8 + g);
          bm0 = fmaxf(fmaxf(a0.x, a0.y), fmaxf(b0.x, b0.y));
          bm1 = fmaxf(fmaxf(a1.x, a1.y), fmaxf(b1.x, b1.y));
        } else {
          const float4 a0 = rm0[g], b0 = rm1[g];
          const float4 a1 = rm0[8 + g], b1 = rm1[8 + g];
          bm0 = fmaxf(fmaxf(fmaxf(a0.x, a0.y), fmaxf(b0.x, b0.y)),
                      fmaxf(fmaxf(a0.z, a0.w), fmaxf(b0.z, b0.w)));
          bm1 = fmaxf(fmaxf(fmaxf(a1.x, a1.y), fmaxf(b1.x, b1.y)),
                      fmaxf(fmaxf(a1.z, a1.w), fmaxf(b1.z, b1.w)));
        }
        const float mn0 = fmaxf(m0, bm0), mn1 = fmaxf(m1, bm1);
        if (b > 0) {
          const float al0 = exp_fn(__fsub_rn(m0, mn0)), al1 = exp_fn(__fsub_rn(m1, mn1));
          l0 = __fmul_rn(l0, al0);
          l1 = __fmul_rn(l1, al1);
#pragma unroll
          for (int n = 0; n < 8; ++n) {
            o[n][0] = __fmul_rn(o[n][0], al0);
            o[n][1] = __fmul_rn(o[n][1], al0);
            o[n][2] = __fmul_rn(o[n][2], al1);
            o[n][3] = __fmul_rn(o[n][3], al1);
          }
        }
        m0 = mn0;
        m1 = mn1;
        make_p(m0, m1);
        __syncthreads();
      }
      if (is_win) {
        const float4* rl0 = red_base(0, 6) + 16;
        const float4* rl1 = red_base(1, 6) + 16;
        const float2 a0 = *reinterpret_cast<const float2*>(rl0 + g);
        const float2 b0 = *reinterpret_cast<const float2*>(rl1 + g);
        const float2 a1 = *reinterpret_cast<const float2*>(rl0 + 8 + g);
        const float2 b1 = *reinterpret_cast<const float2*>(rl1 + 8 + g);
        l0 = __fadd_rn(l0, __fadd_rn(__fadd_rn(a0.x, a0.y), __fadd_rn(b0.x, b0.y)));
        l1 = __fadd_rn(l1, __fadd_rn(__fadd_rn(a1.x, a1.y), __fadd_rn(b1.x, b1.y)));
        pv_block35<true>(cod, scl, ps, w, o);
      } else {
        const float4* rl0 = red_base(0, 2) + 16;
        const float4* rl1 = red_base(1, 2) + 16;
        const float4 a0 = rl0[g], b0 = rl1[g];
        const float4 a1 = rl0[8 + g], b1 = rl1[8 + g];
        const float s0a = __fadd_rn(__fadd_rn(a0.x, a0.y), __fadd_rn(a0.z, a0.w));
        const float s0b = __fadd_rn(__fadd_rn(b0.x, b0.y), __fadd_rn(b0.z, b0.w));
        const float s1a = __fadd_rn(__fadd_rn(a1.x, a1.y), __fadd_rn(a1.z, a1.w));
        const float s1b = __fadd_rn(__fadd_rn(b1.x, b1.y), __fadd_rn(b1.z, b1.w));
        l0 = __fadd_rn(l0, __fadd_rn(s0a, s0b));
        l1 = __fadd_rn(l1, __fadd_rn(s1a, s1b));
        pv_block35<false>(cod, scl, ps, w, o);
      }

      if (b + 1 < a.nb) {
        pa::cp_wait_all();
        __syncthreads();
        cur_st ^= 1;
      }
    }

    // Epilogue OUTSIDE b-loop: qa[8][4] (32 regs) dead -> cuts peak regs 128 -> ~120!
    {
      const float sk0 = FAST_EXP ? __fmul_rn(__ldg(a.sink + g), kLog2E) : __ldg(a.sink + g);
      const float sk1 = FAST_EXP ? __fmul_rn(__ldg(a.sink + g + 8), kLog2E) : __ldg(a.sink + g + 8);
      const float d0 = __fadd_rn(l0, exp_fn(__fsub_rn(sk0, m0)));
      const float d1 = __fadd_rn(l1, exp_fn(__fsub_rn(sk1, m1)));
      const float inv_d0 = __fdiv_rn(1.0f, d0);
      const float inv_d1 = __fdiv_rn(1.0f, d1);
      const int dbase = 64 * w + 16 * t;
      if (w < 7) {
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          const float id = hh ? inv_d1 : inv_d0;
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kHeads + g + 8 * hh) * kHead + dbase);
          uint32_t w0 = pack_bf16x2_34(div_norm34<false>(o[0][2 * hh], dd, id),
                                       div_norm34<false>(o[1][2 * hh], dd, id));
          uint32_t w1 = pack_bf16x2_34(div_norm34<false>(o[2][2 * hh], dd, id),
                                       div_norm34<false>(o[3][2 * hh], dd, id));
          uint32_t w2 = pack_bf16x2_34(div_norm34<false>(o[4][2 * hh], dd, id),
                                       div_norm34<false>(o[5][2 * hh], dd, id));
          uint32_t w3 = pack_bf16x2_34(div_norm34<false>(o[6][2 * hh], dd, id),
                                       div_norm34<false>(o[7][2 * hh], dd, id));
          dst[0] = make_uint4(w0, w1, w2, w3);
          w0 = pack_bf16x2_34(div_norm34<false>(o[0][2 * hh + 1], dd, id),
                              div_norm34<false>(o[1][2 * hh + 1], dd, id));
          w1 = pack_bf16x2_34(div_norm34<false>(o[2][2 * hh + 1], dd, id),
                              div_norm34<false>(o[3][2 * hh + 1], dd, id));
          w2 = pack_bf16x2_34(div_norm34<false>(o[4][2 * hh + 1], dd, id),
                              div_norm34<false>(o[5][2 * hh + 1], dd, id));
          w3 = pack_bf16x2_34(div_norm34<false>(o[6][2 * hh + 1], dd, id),
                              div_norm34<false>(o[7][2 * hh + 1], dd, id));
          dst[1] = make_uint4(w0, w1, w2, w3);
        }
      } else {
        const int tb_base = 8 * t;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float dd = hh ? d1 : d0;
          const float id = hh ? inv_d1 : inv_d0;
          uint4* dst = reinterpret_cast<uint4*>(a.out + ((size_t)r * kHeads + g + 8 * hh) * kHead + dbase);
          uint32_t wv[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 c0 = tb_at33(tb, tb_base + i);
            float x0 = div_norm34<false>(o[2 * i][2 * hh], dd, id);
            float x1 = div_norm34<false>(o[2 * i + 1][2 * hh], dd, id);
            bfround_pair35(x0, x1);
            attn::rope_pair(x0, x1, c0.x, c0.y, true);
            wv[i] = pack_bf16x2_34(x0, x1);
          }
          dst[0] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float2 c1 = tb_at33(tb, tb_base + 4 + i);
            float y0 = div_norm34<false>(o[2 * i][2 * hh + 1], dd, id);
            float y1 = div_norm34<false>(o[2 * i + 1][2 * hh + 1], dd, id);
            bfround_pair35(y0, y1);
            attn::rope_pair(y0, y1, c1.x, c1.y, true);
            wv[i] = pack_bf16x2_34(y0, y1);
          }
          dst[1] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        }
      }
    }

    if (ri + 1 < nrows) {
      pa::cp_wait_all();
      __syncthreads();
      p_cur = p_nxt;
      p_nxt = (r + 2 * G < a.rows) ? __ldg(a.pos + r + 2 * G) : 0;
      s_cur = s_nxt;
      s_nxt = (a.seg_base && r + 2 * G < a.rows) ? __ldg(a.seg_base + r + 2 * G) : 0;
      c_cur = c_nxt;
      c_nxt = (a.ckv.slot && r + 2 * G < a.rows) ? __ldg(a.ckv.slot + r + 2 * G) : 0;
      w_cur = w_nxt;
      w_nxt = (a.seg_lo && r + 2 * G < a.rows) ? __ldg(a.seg_lo + r + 2 * G) : a.win_lo;
      issue_block35(a, sm, p_cur, 0, cur_st, s_cur, c_cur, w_cur);
      pa::cp_commit();
      load_q33(sm + kOff33Code + (cur_st ^ 1) * kCodeB3,
               reinterpret_cast<const float2*>(sm + kOff33Tab + ((ri + 1) & 1) * kTabStride33), dg, qa);
      pa::cp_wait_all();
      __syncthreads();
    }
  }
}


}  // namespace

void sparse_attn_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                   attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out, cudaStream_t s,
                   int win_lo, const int* seg_base, const int* seg_lo) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v34_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_v35_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem33));
    return n;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  a.seg_base = seg_base;
  a.seg_lo = seg_lo;
  static const int attn_v3_ver = [] {
    const char* e32 = std::getenv("DSGB10_PF_ATTN_V32");
    if (e32 && *e32) {
      const int v = std::atoi(e32);
      if (v == 3) return 3;  // attn_p_v34_kernel<false> (lossless)
      if (v == 4) return 4;  // attn_p_v34_kernel<true>
      if (v == 5) return 5;  // attn_p_v35_kernel<false> (lossless IEEE expf)
      if (v == 6) return 6;  // attn_p_v35_kernel<true>
    }
    const char* e3 = std::getenv("DSGB10_PF_ATTN_V3");
    if (e3 && *e3) {
      const int v = std::atoi(e3);
      if (v >= 2) return v == 4 ? 4 : 3;
    }
    return 0;
  }();
  if (attn_v3_ver >= 3) {
    a.nb = 4 + kmax / kBlk;
    if (attn_v3_ver == 6)
      attn_p_v35_kernel<true><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
    else if (attn_v3_ver == 5)
      attn_p_v35_kernel<false><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
    else if (attn_v3_ver == 4)
      attn_p_v34_kernel<true><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
    else
      attn_p_v34_kernel<false><<<std::min(rows, 2 * nsm), kThreads, kSmem33, s>>>(a);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  attn_p_kernel<1><<<std::min(rows, nsm), kThreads, kSmem, s>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

void sparse_attn_dp_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                      attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out,
                      cudaStream_t s, int win_lo, const int* seg_base) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    return n;
  }();
  static const int sched = [] {
    const char* e = std::getenv("DSGB10_PF_DP_SCHED");
    return e ? std::atoi(e) : 0;
  }();
  if (kmax % kBlk || kmax > kMaxK || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_dp_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  a.seg_base = seg_base;
  if (sched == 1 && rows > 1) {
    attn_p_kernel<4><<<dim3(4, rows), kThreads, kSmem, s>>>(a);
  } else {
    const int rg = std::min(rows, std::max(1, nsm / 4));
    attn_p_kernel<4><<<rg * 4, kThreads, kSmem, s>>>(a);
  }
  CUDA_CHECK(cudaGetLastError());
}

void sparse_attn_dp32_p(const uint16_t* q_pre, const int* pos, int rows, const float2* table, attn::Window win,
                        attn::Compressed ckv, const int* topk, int kmax, const float* sink, uint16_t* out,
                        cudaStream_t s, int win_lo, int out_fmt, const int* seg_base) {
  static const int nsm = [] {
    int d, n;
    CUDA_CHECK(cudaGetDevice(&d));
    CUDA_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_nvf4_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_nvf4_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_nvf4_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_v2_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_v2_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p32_v2_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, k32Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<0, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, k64Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<0, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<1, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, k64Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<1, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<2, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, k64Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<0, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, k64Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<0, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<1, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, k64Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<1, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<2, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, k64Smem));
    CUDA_CHECK(cudaFuncSetAttribute(attn_p64_halfregq_kernel<2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    return n;
  }();
  const char* e_mode = std::getenv("DSGB10_PF_ATTN32");
  const int mode = e_mode ? std::atoi(e_mode) : 1;
  if (kmax % kBlk || kmax > kMaxK || kmax < 0 || (kmax > 0 && !topk) || win_lo < 0) die("sparse_attn_dp32_p: kmax %d", kmax);
  if (rows <= 0) return;
  PArgs a{};
  a.q = q_pre;
  a.pos = pos;
  a.rows = rows;
  a.table = table;
  a.win = win;
  a.ckv = ckv;
  a.topk = topk;
  a.kmax = kmax;
  a.nb = 2 + kmax / kBlk;
  a.win_lo = win_lo;
  a.sink = sink;
  a.scale = (float)std::pow(512.0, -0.5);
  a.out = out;
  a.seg_base = seg_base;
  const int rg = std::min(rows, std::max(1, nsm / 2));
  // mode == 4: unconditional 64-head HalfRegQ (also used by small-R unit tests).
  // mode == 5: auto HalfRegQ — use 64-head HalfRegQ once rows >= nsm/2 (>=50% SM fill, 2x less KV BW),
  //            and fall back to 32-head attn_p32_v2 for tiny M (< nsm/2) for 2x SM occupancy & exact v1.0.1 parity.
  const bool use_halfregq = (mode == 4) || (mode == 5 && rows >= std::max(1, nsm / 2));
  if (use_halfregq) {
    const int grid = std::min(rows, nsm);
    if (kmax == 0) {
      if (out_fmt == 2)
        attn_p64_halfregq_kernel<2, false><<<grid, kThreads, k64Smem, s>>>(a);
      else if (out_fmt == 1)
        attn_p64_halfregq_kernel<1, false><<<grid, kThreads, k64Smem, s>>>(a);
      else
        attn_p64_halfregq_kernel<0, false><<<grid, kThreads, k64Smem, s>>>(a);
    } else {
      if (out_fmt == 2)
        attn_p64_halfregq_kernel<2, true><<<grid, kThreads, k64Smem, s>>>(a);
      else if (out_fmt == 1)
        attn_p64_halfregq_kernel<1, true><<<grid, kThreads, k64Smem, s>>>(a);
      else
        attn_p64_halfregq_kernel<0, true><<<grid, kThreads, k64Smem, s>>>(a);
    }
  } else if (mode == 2 || mode == 5) {
    if (out_fmt == 2)
      attn_p32_v2_kernel<2><<<rg * 2, kThreads, k32Smem, s>>>(a);
    else if (out_fmt == 1)
      attn_p32_v2_kernel<1><<<rg * 2, kThreads, k32Smem, s>>>(a);
    else
      attn_p32_v2_kernel<0><<<rg * 2, kThreads, k32Smem, s>>>(a);
  } else if (mode >= 3) {
    if (out_fmt == 2)
      attn_p32_nvf4_kernel<2><<<rg * 2, kThreads, k32Smem, s>>>(a);
    else if (out_fmt == 1)
      attn_p32_nvf4_kernel<1><<<rg * 2, kThreads, k32Smem, s>>>(a);
    else
      attn_p32_nvf4_kernel<0><<<rg * 2, kThreads, k32Smem, s>>>(a);
  } else {
    if (out_fmt == 2)
      attn_p32_kernel<2><<<rg * 2, kThreads, k32Smem, s>>>(a);
    else if (out_fmt == 1)
      attn_p32_kernel<1><<<rg * 2, kThreads, k32Smem, s>>>(a);
    else
      attn_p32_kernel<0><<<rg * 2, kThreads, k32Smem, s>>>(a);
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace dsk
