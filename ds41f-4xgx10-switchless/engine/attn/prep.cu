// q_norm and the window KV write (kv_norm -> RoPE -> fp8 -> ring), and the fused decode prep.
#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "attn/compressor.cuh"
#include "attn/gemv_row.cuh"
#include "attn/launch.h"
#include <cstdlib>
#include "common/check.h"

namespace attn {
namespace {

// RMSNorm as model.py: fp32 sum of squares, mean = sum * fp32(1/n), rsqrt, y = bf16(w * (x * r)).
// Lane l holds elements l + 32j of v and w (w: the weights as floats).
template <int N>
__device__ __forceinline__ void rmsnorm_warp(float (&v)[N / 32], const float (&w)[N / 32]) {
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < N / 32; ++j) ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
  ss = warp_sum(ss);
  float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / N), kNormEps));
#pragma unroll
  for (int j = 0; j < N / 32; ++j) v[j] = bfround(__fmul_rn(w[j], __fmul_rn(v[j], r)));
}

// one warp per row; lane l owns elements l + 32*j (strided, so loads coalesce)
__global__ void q_norm_kernel(const uint16_t* qa, const uint16_t* w, uint16_t* qr, int rows) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int N = kQLora;
  float v[N / 32], wf[N / 32];
  const uint16_t* x = qa + (size_t)row * N;
#pragma unroll
  for (int j = 0; j < N / 32; ++j) {
    v[j] = bf2f(x[lane + 32 * j]);
    wf[j] = bf2f(w[lane + 32 * j]);
  }
  rmsnorm_warp<N>(v, wf);
  uint16_t* y = qr + (size_t)row * N;
#pragma unroll
  for (int j = 0; j < N / 32; ++j) y[lane + 32 * j] = f2bf(v[j]);
}

// Fused q_norm + act_quant: one warp per row, lane l owns l + 32*j (so across 32 lanes each j is one
// contiguous 32-element act_quant block). Bit-exact with q_norm_kernel + dsk::k_act_quant.
__global__ void q_norm_act_quant_kernel(const uint16_t* __restrict__ qa, const uint16_t* __restrict__ w,
                                        uint8_t* __restrict__ qq, uint8_t* __restrict__ qs, int rows) {
  const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr int N = kQLora;
  float v[N / 32];
  const uint16_t* x = qa + (size_t)row * N;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < N / 32; ++j) {
    v[j] = bf2f(x[lane + 32 * j]);
    ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
  }
  ss = warp_sum(ss);
  const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / N), kNormEps));
  uint8_t* qrow = qq + (size_t)row * N;
  uint8_t* srow = qs + (size_t)row * (N / 32);
#pragma unroll
  for (int j = 0; j < N / 32; ++j) {
    const float wf = bf2f(__ldg(w + lane + 32 * j));
    const float nv = bfround(__fmul_rn(wf, __fmul_rn(v[j], r)));
    float am = fabsf(nv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = fmaxf(am, 1e-4f) * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(sc);
    const uint32_t e = ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
    const float inv = __uint_as_float((254u - e) << 23);
    const float qv = fminf(fmaxf(nv * inv, -448.0f), 448.0f);
    qrow[lane + 32 * j] = f_to_e4m3(qv);
    if (lane == 0) srow[j] = (uint8_t)e;
  }
}

// One row's window KV by one warp; lane l owns elements [16l, 16l+16): half an fp8 block, and lanes 28..31
// the RoPE dims. nw: the lane's 16 kv_norm weights.
__device__ __forceinline__ void kv_write_warp(const uint16_t* src_row, const float (&nw)[16], int p,
                                              const float2* table, const Window& win, uint16_t* kv_out_row,
                                              int lane) {
  float v[16];
  const uint4* src = reinterpret_cast<const uint4*>(src_row + lane * 16);
  uint4 a = src[0], b = src[1];
  const uint32_t wds[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = __uint_as_float(wds[j] << 16);
    v[2 * j + 1] = __uint_as_float(wds[j] & 0xffff0000u);
  }
  // kv_norm
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
  ss = warp_sum(ss);
  float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / kHead), kNormEps));
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = bfround(__fmul_rn(nw[j], __fmul_rn(v[j], r)));
  // RoPE on dims 448..511
  if (lane >= 28) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float2 cs = table[(size_t)p * 32 + (lane - 28) * 8 + j];
      rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
      v[2 * j] = bfround(v[2 * j]);
      v[2 * j + 1] = bfround(v[2 * j + 1]);
    }
  }
  // fp8 per 32: lanes 2b, 2b+1 share block b
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  float sc = fp8_block_scale(am);
  int slot = (p - win.base) & win.mask;
  uint32_t q[4] = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 16; ++j) q[j / 4] |= (uint32_t)fp8_code(v[j], sc) << (8 * (j & 3));
  *reinterpret_cast<uint4*>(win.kv + (size_t)slot * kHead + lane * 16) = make_uint4(q[0], q[1], q[2], q[3]);
  if ((lane & 1) == 0) win.sc[slot * 16 + lane / 2] = f_to_ue8m0(sc);
  if (kv_out_row) {
    uint32_t o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float d0 = __fmul_rn(e4m3_to_f((uint8_t)(q[(2 * j) / 4] >> (8 * ((2 * j) & 3)))), sc);
      float d1 = __fmul_rn(e4m3_to_f((uint8_t)(q[(2 * j + 1) / 4] >> (8 * ((2 * j + 1) & 3)))), sc);
      o[j] = (uint32_t)f2bf(d0) | ((uint32_t)f2bf(d1) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(kv_out_row + lane * 16);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

// one warp per row
__global__ void kv_write_kernel(const uint16_t* kv_pre, const uint16_t* norm_w, const int* pos, const float2* table,
                                Window win, uint16_t* kv_out, int rows, const int* nrows) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows || (nrows && row >= *nrows)) return;
  float nw[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) nw[j] = bf2f(norm_w[lane * 16 + j]);
  kv_write_warp(kv_pre + (size_t)row * kHead, nw, pos[row], table, win_at(win, row),
                kv_out ? kv_out + (size_t)row * kHead : nullptr, lane);
}

// DSpark's window writes: set blockIdx.x, warp r: row r < *count at position pos[r] (pos null: *pos0 + r;
// negative: none), into its slot's window (norm weights load before the PDL wait)
__global__ void kv_write_sets_kernel(KvSets a, const int* count, const int* pos0, const int* pos, const float2* table) {
  pdl_trigger();
  const KvSet& k = a.s[blockIdx.x];
  int r = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float nw[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) nw[j] = bf2f(k.norm_w[lane * 16 + j]);
  pdl_wait();
  if (r >= *count) return;
  const int p = pos ? pos[r] : *pos0 + r;
  if (p < 0) return;
  kv_write_warp(k.kv_pre + (size_t)r * kHead, nw, p, table, win_at(k.win, r), nullptr, lane);
}

__global__ void kv_write_packed_kernel(const uint16_t* kv_pre, const uint16_t* norm_w, const int* pos,
                                       const float2* table, uint8_t* lin_kv, uint8_t* lin_sc, Window ring, int rows,
                                       const int* seg_len, const int* seg_base) {
  int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (row >= rows) return;
  float nw[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) nw[j] = bf2f(norm_w[lane * 16 + j]);
  float v[16];
  const uint4* src = reinterpret_cast<const uint4*>(kv_pre + (size_t)row * kHead + lane * 16);
  uint4 a = src[0], b = src[1];
  const uint32_t wds[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    v[2 * j] = __uint_as_float(wds[j] << 16);
    v[2 * j + 1] = __uint_as_float(wds[j] & 0xffff0000u);
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
  ss = warp_sum(ss);
  float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / kHead), kNormEps));
#pragma unroll
  for (int j = 0; j < 16; ++j) v[j] = bfround(__fmul_rn(nw[j], __fmul_rn(v[j], r)));
  const int p = pos[row];
  if (lane >= 28) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float2 cs = table[(size_t)p * 32 + (lane - 28) * 8 + j];
      rope_pair(v[2 * j], v[2 * j + 1], cs.x, cs.y, false);
      v[2 * j] = bfround(v[2 * j]);
      v[2 * j + 1] = bfround(v[2 * j + 1]);
    }
  }
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  float sc = fp8_block_scale(am);
  uint32_t q[4] = {0, 0, 0, 0};
#pragma unroll
  for (int j = 0; j < 16; ++j) q[j / 4] |= (uint32_t)fp8_code(v[j], sc) << (8 * (j & 3));
  const uint4 qv = make_uint4(q[0], q[1], q[2], q[3]);
  const uint8_t scb = f_to_ue8m0(sc);
  // 1. Linear packed buffer at slot = seg_base ? (seg_base[row] + p) : row
  const int lslot = seg_base ? (seg_base[row] + p) : row;
  *reinterpret_cast<uint4*>(lin_kv + (size_t)lslot * kHead + lane * 16) = qv;
  if ((lane & 1) == 0) lin_sc[(size_t)lslot * 16 + lane / 2] = scb;
  // 2. Persistent session ring at slot = (p - rw.base) & rw.mask (only tail <= kRing positions to avoid wrap race)
  if (!seg_len || (seg_len[row] - p) <= kRing) {
    const Window rw = win_at(ring, row);
    const int rslot = (p - rw.base) & rw.mask;
    *reinterpret_cast<uint4*>(rw.kv + (size_t)rslot * kHead + lane * 16) = qv;
    if ((lane & 1) == 0) rw.sc[(size_t)rslot * 16 + lane / 2] = scb;
  }
}

__global__ void kv_copy_ring_prefix_kernel(Window ring, const int* lin_off, const int* pos0, const int* pre_cnt,
                                           const int* unit, int N, uint8_t* lin_kv, uint8_t* lin_sc) {
  const int k = blockIdx.y;
  if (k >= N) return;
  const int j = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int cnt = pre_cnt[k];
  if (j >= cnt) return;
  const int p = pos0[k] - cnt + j;
  const int u = ring.kv_stride ? unit[k] : 0;
  const int rslot = (p - ring.base) & ring.mask;
  const int lslot = lin_off[k] + j;
  const uint8_t* skv = ring.kv + (size_t)u * ring.kv_stride + (size_t)rslot * kHead;
  const uint8_t* ssc = ring.sc + (size_t)u * ring.sc_stride + (size_t)rslot * 16;
  *reinterpret_cast<uint4*>(lin_kv + (size_t)lslot * kHead + lane * 16) =
      *reinterpret_cast<const uint4*>(skv + lane * 16);
  if (lane == 0)
    *reinterpret_cast<uint4*>(lin_sc + (size_t)lslot * 16) = *reinterpret_cast<const uint4*>(ssc);
}

__global__ void kv_write_sets_n_kernel(KvSets a, int rows, const int* pos, const float2* table) {
  pdl_trigger();
  const KvSet& k = a.s[blockIdx.x];
  const int r = blockIdx.y * 32 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  float nw[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) nw[j] = bf2f(k.norm_w[lane * 16 + j]);
  pdl_wait();
  if (r >= rows) return;
  const int p = pos[r];
  if (p < 0) return;
  kv_write_warp(k.kv_pre + (size_t)r * kHead, nw, p, table, win_at(k.win, r), nullptr, lane);
}

// ---- the fused decode path ----------------------------------------------------------------------
// The rest of a decode step's preparation in one launch, by CTA: [0, rows): q_norm with act_quant (warp 0)
// and kv_write (warp 1) of row b; [rows, 2 rows): compressor emit and carry of row b - rows (kv-source
// layers); then 8 CTAs of 4 warps for the indexer's 32 head weights (index layers). Norm and projection
// weights load before the PDL wait. k16: 9..16 rows, the head weights in two groups (rows 0..7, then the rest).
template <bool k16>
__global__ void __launch_bounds__(128) decode_prep_kernel(DecodePrep a, int rows) {
  pdl_trigger();
  int b = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (b < rows) {
    if (warp == 0) {
      constexpr int N = kQLora / 32;
      float w[N], v[N];
#pragma unroll
      for (int j = 0; j < N; ++j) w[j] = bf2f(a.q_norm[lane + 32 * j]);
      pdl_wait();
      const uint16_t* x = a.qa + (size_t)b * kQLora;
#pragma unroll
      for (int j = 0; j < N; ++j) v[j] = bf2f(x[lane + 32 * j]);
      rmsnorm_warp<kQLora>(v, w);
      float am[N];  // act_quant: block j is element j of every lane; all blocks' warp_max at once
#pragma unroll
      for (int j = 0; j < N; ++j) am[j] = fabsf(v[j]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int j = 0; j < N; ++j) am[j] = fmaxf(am[j], __shfl_xor_sync(0xffffffffu, am[j], o));
#pragma unroll
      for (int j = 0; j < N; ++j) {
        if (a.qr) a.qr[(size_t)b * kQLora + lane + 32 * j] = f2bf(v[j]);
        float s = fp8_block_scale(am[j]);
        a.qq[(size_t)b * kQLora + 32 * j + lane] = fp8_code(v[j], s);
        if (lane == 0) a.qs[(size_t)b * N + j] = f_to_ue8m0(s);
      }
    } else if (warp == 1) {
      float nw[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) nw[j] = bf2f(a.kv_norm[lane * 16 + j]);
      pdl_wait();
      kv_write_warp(a.kv_pre + (size_t)b * kHead, nw, a.pos[b], a.table, win_at(a.win, b), nullptr, lane);
    } else {
      pdl_wait();
    }
    return;
  }
  b -= rows;
  if (a.ckv_proj) {
    if (b < rows) {  // the index key projection's weights head for L2 during the wait
      for (int i = threadIdx.x; i < kIdxDim * kHead * 2 / 128; i += blockDim.x)
        prefetch_l2(reinterpret_cast<const uint8_t*>(a.cw.wk) + 128 * i);
      pdl_wait();
      const CompressorCarry carry = carry_at(a.carry, b);
      emit_row(b, b > 0 && same_session(a.carry.slot, b - 1, b), a.ckv_proj, a.cscore, a.pos, a.cw, carry, a.table,
               ckv_at(a.ckv, b), ik_at(a.ik, b), nullptr, 0);
      if (a.cw.ratio > 1) carry_row(b, a.ckv_proj, a.cscore, a.pos, carry);
      return;
    }
    b -= rows;
  }
  int o = 4 * b + warp;  // head weight o = bf16(x . wproj[o]), as gemv_bf16
  uint4 wv[kRowWords];
  gemv_row_load(a.wproj + (size_t)o * kDim, lane, wv);
  pdl_wait();
  float acc[8];
  gemv_row_dot(wv, a.x, k16 ? kDecodeGroup : rows, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if (r < rows) a.wp[r * kIdxHeads + o] = bfround(acc[r]);
  }
  if (k16) {
    gemv_row_dot(wv, a.x + (size_t)kDecodeGroup * kDim, rows - kDecodeGroup, lane, acc);
    if (lane == 0) {
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (r < rows - kDecodeGroup) a.wp[(kDecodeGroup + r) * kIdxHeads + o] = bfround(acc[r]);
    }
  }
}

// Vectorized 0-bit exact q_norm + act_quant (DSGB10_PF_MISC_V2=1):
// 8 warps/CTA (256 threads), 20 KiB SMEM -> 4 CTAs/SM = 32 warps/SM.
// Reads qa via 5x LDG.E.EF.128 (evict_first, qa never re-read), computes bit-exact
// j=0..39 strided ss via SMEM, hoists w into registers once per warp via 5x LDG.E.128.CONSTANT,
// uses 2-shuffle block amax (4 lanes = 32 elems), writes qq via 5x coalesced STG.E.64 (256B/warp,
// normal cache policy so wqb hits L2) and qs via 1x 10-lane coalesced STG.E.32 (40B/row).
__device__ __forceinline__ uint4 prep_ld16_ef(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 prep_ld16_nc(const void* p) {
  uint4 v;
  asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

bool prep_misc_v2_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_PF_MISC_V2");
    return e && *e && std::atoi(e) != 0;
  }();
  return on;
}

__global__ void __launch_bounds__(256, 4)
q_norm_act_quant_v2_kernel(const uint16_t* __restrict__ qa, const uint16_t* __restrict__ w,
                           uint8_t* __restrict__ qq, uint8_t* __restrict__ qs, int rows) {
  constexpr int N = kQLora;  // 1280 = 5 * 256
  static_assert(N == 1280, "kQLora");
  __shared__ uint16_t sm_x[8][N];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint4 wbuf[5];
#pragma unroll
  for (int k = 0; k < 5; ++k) wbuf[k] = prep_ld16_nc(w + 256 * k + 8 * lane);

  const int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + warp; row < rows; row += stride) {
    const uint16_t* x = qa + (size_t)row * N;
    uint4* smw = reinterpret_cast<uint4*>(sm_x[warp]);
#pragma unroll
    for (int k = 0; k < 5; ++k) {
      smw[32 * k + lane] = prep_ld16_ef(x + 256 * k + 8 * lane);
    }
    __syncwarp();

    // Bit-exact RMSNorm ss: lane l sums elements l + 32*j for j = 0..39 in exact order.
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < N / 32; ++j) {
      const float vj = bf2f(sm_x[warp][lane + 32 * j]);
      ss = __fadd_rn(ss, __fmul_rn(vj, vj));
    }
    ss = warp_sum(ss);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / N), kNormEps));

    uint8_t* qrow = qq + (size_t)row * N;
    uint8_t* srow = qs + (size_t)row * (N / 32);
    uint32_t my_s = 0;

#pragma unroll
    for (int k = 0; k < 5; ++k) {
      const uint4 xv = smw[32 * k + lane];
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
      const uint32_t ww[4] = {wbuf[k].x, wbuf[k].y, wbuf[k].z, wbuf[k].w};
      float nv[8];
      float am = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float x0 = __uint_as_float(xw[e] << 16);
        const float x1 = __uint_as_float(xw[e] & 0xffff0000u);
        const float w0 = __uint_as_float(ww[e] << 16);
        const float w1 = __uint_as_float(ww[e] & 0xffff0000u);
        nv[2 * e] = bfround(__fmul_rn(w0, __fmul_rn(x0, r)));
        nv[2 * e + 1] = bfround(__fmul_rn(w1, __fmul_rn(x1, r)));
        am = fmaxf(am, fabsf(nv[2 * e]));
        am = fmaxf(am, fabsf(nv[2 * e + 1]));
      }
      // 4 consecutive lanes (4b..4b+3) own 32 consecutive elements = 1 exact act_quant block.
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
      const float sc = fmaxf(am, 1e-4f) * (1.0f / 448.0f);
      const uint32_t b = __float_as_uint(sc);
      const uint32_t eb = ((b >> 23) & 0xFFu) + ((b & 0x7FFFFFu) != 0u);
      const float inv = __uint_as_float((254u - eb) << 23);
      uint32_t q0 = 0, q1 = 0;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float qv0 = fminf(fmaxf(nv[e] * inv, -448.0f), 448.0f);
        const float qv1 = fminf(fmaxf(nv[4 + e] * inv, -448.0f), 448.0f);
        q0 |= (uint32_t)f_to_e4m3(qv0) << (8 * e);
        q1 |= (uint32_t)f_to_e4m3(qv1) << (8 * e);
      }
      *reinterpret_cast<uint2*>(qrow + 256 * k + 8 * lane) = make_uint2(q0, q1);
      const uint32_t eb8 = eb & 0xFFu;
      const uint32_t s1 = __shfl_down_sync(0xffffffffu, eb8, 4);
      const uint32_t s2 = __shfl_down_sync(0xffffffffu, eb8, 8);
      const uint32_t s3 = __shfl_down_sync(0xffffffffu, eb8, 12);
      const uint32_t spack = eb8 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      const uint32_t lo4 = __shfl_sync(0xffffffffu, spack, 0);
      const uint32_t hi4 = __shfl_sync(0xffffffffu, spack, 16);
      if (lane == 2 * k) my_s = lo4;
      if (lane == 2 * k + 1) my_s = hi4;
    }
    if (lane < 10) reinterpret_cast<uint32_t*>(srow)[lane] = my_s;
    __syncwarp();
  }
}

// Vectorized 0-bit exact prefill kv_write (DSGB10_PF_MISC_V2=1):
// Fast path for non-batched prefill (!win.slot && !kv_out && !nrows).
// 8 warps/CTA, 8 KiB SMEM -> 4 CTAs/SM = 32 warps/SM.
// Hoists norm_w once per warp via 2x LDG.E.128.CONSTANT, reads kv_pre with 2x contiguous 512B
// LDG.E.EF.128 (eliminating 2x sector split + evicting dead kv_pre from L2), packs win.sc into
// 1x 4-lane coalesced STG.E.32 (16B/row), writes win.kv with normal STG.E.128 (hot in L2).
__global__ void __launch_bounds__(256, 4)
kv_write_v2_kernel(const uint16_t* __restrict__ kv_pre, const uint16_t* __restrict__ norm_w,
                   const int* __restrict__ pos, const float2* __restrict__ table, Window win, int rows) {
  __shared__ uint4 sm_kv[8][64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  float nw[16];
  {
    const uint4 wa = prep_ld16_nc(norm_w + lane * 16);
    const uint4 wb = prep_ld16_nc(norm_w + lane * 16 + 8);
    const uint32_t ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      nw[2 * j] = __uint_as_float(ww[j] << 16);
      nw[2 * j + 1] = __uint_as_float(ww[j] & 0xffff0000u);
    }
  }

  const int stride = gridDim.x * 8;
  for (int row = blockIdx.x * 8 + warp; row < rows; row += stride) {
    const uint16_t* src_row = kv_pre + (size_t)row * kHead;
    // 2 contiguous 512B loads (1024B/row) via LDG.E.EF.128 -> zero sector split.
    sm_kv[warp][lane] = prep_ld16_ef(src_row + lane * 8);
    sm_kv[warp][32 + lane] = prep_ld16_ef(src_row + 256 + lane * 8);
    __syncwarp();

    const uint4 a = sm_kv[warp][2 * lane];
    const uint4 b = sm_kv[warp][2 * lane + 1];
    const uint32_t wds[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float v[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      v[2 * j] = __uint_as_float(wds[j] << 16);
      v[2 * j + 1] = __uint_as_float(wds[j] & 0xffff0000u);
    }
    // Bit-exact kv_norm
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) ss = __fadd_rn(ss, __fmul_rn(v[j], v[j]));
    ss = warp_sum(ss);
    const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.0f / kHead), kNormEps));
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = bfround(__fmul_rn(nw[j], __fmul_rn(v[j], r)));

    const int p = pos[row];
    // Bit-exact RoPE on dims 448..511 (lanes 28..31)
    if (lane >= 28) {
      const float4* t4 = reinterpret_cast<const float4*>(table + (size_t)p * 32 + (lane - 28) * 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 cs = __ldg(t4 + j);
        rope_pair(v[4 * j], v[4 * j + 1], cs.x, cs.y, false);
        v[4 * j] = bfround(v[4 * j]);
        v[4 * j + 1] = bfround(v[4 * j + 1]);
        rope_pair(v[4 * j + 2], v[4 * j + 3], cs.z, cs.w, false);
        v[4 * j + 2] = bfround(v[4 * j + 2]);
        v[4 * j + 3] = bfround(v[4 * j + 3]);
      }
    }
    // Bit-exact fp8 per 32 (lanes 2b, 2b+1 share block b)
    float am = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) am = fmaxf(am, fabsf(v[j]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    const float sc = fp8_block_scale(am);
    const int slot = (p - win.base) & win.mask;
    uint32_t q[4] = {0, 0, 0, 0};
#pragma unroll
    for (int j = 0; j < 16; ++j) q[j / 4] |= (uint32_t)fp8_code(v[j], sc) << (8 * (j & 3));
    *reinterpret_cast<uint4*>(win.kv + (size_t)slot * kHead + lane * 16) = make_uint4(q[0], q[1], q[2], q[3]);
    const uint32_t sb = f_to_ue8m0(sc);
    const uint32_t s0 = __shfl_sync(0xffffffffu, sb, (lane & 3) * 8);
    const uint32_t s1 = __shfl_sync(0xffffffffu, sb, (lane & 3) * 8 + 2);
    const uint32_t s2 = __shfl_sync(0xffffffffu, sb, (lane & 3) * 8 + 4);
    const uint32_t s3 = __shfl_sync(0xffffffffu, sb, (lane & 3) * 8 + 6);
    if (lane < 4) {
      reinterpret_cast<uint32_t*>(win.sc + (size_t)slot * 16)[lane] =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
    __syncwarp();
  }
}

}  // namespace

void q_norm(const uint16_t* qa, const uint16_t* w, uint16_t* qr, int rows, cudaStream_t s) {
  q_norm_kernel<<<(rows + 3) / 4, 128, 0, s>>>(qa, w, qr, rows);
  CUDA_CHECK(cudaGetLastError());
}

void q_norm_act_quant(const uint16_t* qa, const uint16_t* w, uint8_t* qq, uint8_t* qs, int rows, cudaStream_t s) {
  if (rows <= 0) return;
  if (prep_misc_v2_on() && rows >= 64 && (((uintptr_t)qa & 15) == 0) && (((uintptr_t)w & 15) == 0) &&
      (((uintptr_t)qq & 7) == 0) && (((uintptr_t)qs & 3) == 0)) {
    const int blocks = (rows + 7) / 8;
    const int grid = blocks < 192 ? blocks : 192;
    q_norm_act_quant_v2_kernel<<<grid, 256, 0, s>>>(qa, w, qq, qs, rows);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  q_norm_act_quant_kernel<<<(rows + 3) / 4, 128, 0, s>>>(qa, w, qq, qs, rows);
  CUDA_CHECK(cudaGetLastError());
}

void kv_write(const uint16_t* kv_pre, const uint16_t* norm_w, const int* pos, const float2* table, Window win,
              uint16_t* kv_out, int rows, cudaStream_t s, const int* nrows) {
  check_slots(win, "kv_write");
  if (prep_misc_v2_on() && rows >= 256 && !win.slot && !kv_out && !nrows && (((uintptr_t)kv_pre & 15) == 0) &&
      (((uintptr_t)norm_w & 15) == 0) && (((uintptr_t)win.kv & 15) == 0) && (((uintptr_t)win.sc & 3) == 0) &&
      (((uintptr_t)table & 15) == 0)) {
    const int blocks = (rows + 7) / 8;
    const int grid = blocks < 192 ? blocks : 192;
    kv_write_v2_kernel<<<grid, 256, 0, s>>>(kv_pre, norm_w, pos, table, win, rows);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  kv_write_kernel<<<(rows + 3) / 4, 128, 0, s>>>(kv_pre, norm_w, pos, table, win, kv_out, rows, nrows);
  CUDA_CHECK(cudaGetLastError());
}

void kv_write_sets(const KvSets& sets, int max_rows, const int* count, const int* pos0, const float2* table, bool pdl,
                   cudaStream_t s, const int* pos) {
  if (sets.n < 1 || sets.n > kMaxKvSets || max_rows < 1 || max_rows > 32 || !(pos0 || pos))
    die("kv_write_sets: %d x %d", sets.n, max_rows);
  for (int i = 0; i < sets.n; ++i) check_slots(sets.s[i].win, "kv_write_sets");
  launch(kv_write_sets_kernel, dim3(sets.n), dim3(32 * max_rows), 0, s, pdl, sets, count, pos0, pos, table);
}

void kv_write_sets_n(const KvSets& sets, int rows, const int* pos, const float2* table, bool pdl, cudaStream_t s) {
  if (sets.n < 1 || sets.n > kMaxKvSets || rows < 1 || !pos) die("kv_write_sets_n: %d x %d", sets.n, rows);
  for (int i = 0; i < sets.n; ++i) check_slots(sets.s[i].win, "kv_write_sets_n");
  const int warps = rows < 32 ? rows : 32;
  const int tiles = (rows + 31) / 32;
  launch(kv_write_sets_n_kernel, dim3(sets.n, tiles), dim3(32 * warps), 0, s, pdl, sets, rows, pos, table);
}

void kv_write_packed(const uint16_t* kv_pre, const uint16_t* norm_w, const int* pos, const float2* table,
                     uint8_t* lin_kv, uint8_t* lin_sc, Window ring, int rows, cudaStream_t s, const int* seg_len,
                     const int* seg_base) {
  if (rows <= 0) return;
  check_slots(ring, "kv_write_packed");
  kv_write_packed_kernel<<<(rows + 3) / 4, 128, 0, s>>>(kv_pre, norm_w, pos, table, lin_kv, lin_sc, ring, rows,
                                                        seg_len, seg_base);
  CUDA_CHECK(cudaGetLastError());
}

void kv_copy_ring_prefix(Window ring, const int* lin_off, const int* pos0, const int* pre_cnt, const int* unit,
                         int N, uint8_t* lin_kv, uint8_t* lin_sc, cudaStream_t s) {
  if (N <= 0) return;
  check_slots(ring, "kv_copy_ring_prefix");
  kv_copy_ring_prefix_kernel<<<dim3((kWindow - 1 + 3) / 4, N), 128, 0, s>>>(ring, lin_off, pos0, pre_cnt, unit, N,
                                                                            lin_kv, lin_sc);
  CUDA_CHECK(cudaGetLastError());
}

void decode_prep(const DecodePrep& a, int rows, bool pdl, cudaStream_t s) {
  if (rows < 1 || rows > kMaxDecodeRows) die("decode_prep: %d rows", rows);
  // At most kDecodeGroup rows a session (attn.h DecodePrep: 16 would race on the carry). Without a table, the rows
  // are one session; with one, its builder checks.
  if (rows > kDecodeGroup && !(a.win.slot || a.carry.slot || a.ckv.slot || a.ik.slot))
    die("decode_prep: %d rows of one session, at most %d", rows, kDecodeGroup);
  check_slots(a.win, "decode_prep");
  check_slots(a.carry, "decode_prep");
  check_slots(a.ckv, "decode_prep");
  check_slots(a.ik, "decode_prep");
  int grid = rows + (a.ckv_proj ? rows : 0) + (a.wproj ? kIdxHeads / 4 : 0);
  launch(rows > kDecodeGroup ? decode_prep_kernel<true> : decode_prep_kernel<false>, dim3(grid), dim3(128), 0, s, pdl,
         a, rows);
}

}  // namespace attn
