#include "model/ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>

#include "common/check.h"
#include "model/config.h"

namespace model::ops {
namespace {

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }

__device__ __forceinline__ uint64_t ld_acquire_sys(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

// Block-wide sum of one float (blockDim.x a multiple of 32, <= 1024); every thread gets the result.
__device__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x / 32, nw = blockDim.x / 32;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float s = 0.f;
  for (int i = 0; i < nw; ++i) s += red[i];
  return s;
}

__global__ void k_embed(const bf16* table, const int* tokens, bf16* x, float* pre_mix) {
  const int r = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)tokens[r] * kDim);
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHcDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) {
    const uint4 v = src[i];
#pragma unroll
    for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + i] = v;
  }
  if (threadIdx.x < kHc) pre_mix[r * kHc + threadIdx.x] = threadIdx.x == 0 ? 1.f : 0.f;
}

__global__ void k_inject_rows(const bf16* rows, bf16* x) {
  const int r = blockIdx.x;
  const uint4* src = reinterpret_cast<const uint4*>(rows + (size_t)r * kDim);
  uint4* dst = reinterpret_cast<uint4*>(x + (size_t)r * kHcDim);
  for (int i = threadIdx.x; i < kDim / 8; i += blockDim.x) {
    const uint4 v = src[i];
#pragma unroll
    for (int c = 0; c < kHc; ++c) dst[c * (kDim / 8) + i] = v;
  }
}

__global__ void k_unpack_attn(const uint8_t* gath, int R, int ncomp, size_t per_rank, bf16* qa, bf16* kv, float* ckv,
                              float* csc) {
  const int p = blockIdx.x;
  for (int r = 0; r < kRanks; ++r) {
    const uint8_t* b = gath + per_rank * r;
    const bf16* bqa = reinterpret_cast<const bf16*>(b) + (size_t)p * kQaPart;
    const bf16* bkv = reinterpret_cast<const bf16*>(b + (size_t)R * kQaPart * 2) + (size_t)p * kKvPart;
    for (int j = threadIdx.x; j < kQaPart; j += blockDim.x) qa[(size_t)p * kQLora + kQaPart * r + j] = bqa[j];
    for (int j = threadIdx.x; j < kKvPart; j += blockDim.x) kv[(size_t)p * kHead + kKvPart * r + j] = bkv[j];
    if (ncomp > 0) {
      const float* bck = reinterpret_cast<const float*>(b + (size_t)R * (kQaPart + kKvPart) * 2) + (size_t)p * kCompPart;
      for (int j = threadIdx.x; j < kCompPart; j += blockDim.x) ckv[(size_t)p * kHead + kCompPart * r + j] = bck[j];
    }
    if (ncomp > 1) {
      const float* bcs =
          reinterpret_cast<const float*>(b + (size_t)R * (kQaPart + kKvPart) * 2 + (size_t)R * kCompPart * 4) +
          (size_t)p * kCompPart;
      for (int j = threadIdx.x; j < kCompPart; j += blockDim.x) csc[(size_t)p * kHead + kCompPart * r + j] = bcs[j];
    }
  }
}

__global__ void k_unpack_gate(const float* gath, int R, float* logits) {
  const int p = blockIdx.x;
  for (int i = threadIdx.x; i < kExperts; i += blockDim.x) {
    const int r = i / kGatePart, j = i % kGatePart;
    logits[(size_t)p * kExperts + i] = gath[((size_t)r * R + p) * kGatePart + j];
  }
}

__global__ void k_f32_to_bf16(const float* in, bf16* out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = __float2bfloat16_rn(in[i]);
}

__global__ void k_round_bf16(float* x, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    x[i] = __bfloat162float(__float2bfloat16_rn(x[i]));
}

__global__ void k_iota(int* pos, int p0, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) pos[i] = p0 + i;
}

__global__ void k_mul_bf16(const bf16* a, const bf16* b, float* out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    out[i] = __fmul_rn(bf(a[i]), bf(b[i]));
}

// One block per row: 24 records of 264 bytes (8-byte aligned) -> 256 values + 8 scales each.
__global__ void k_engram_pack(const uint8_t* rows, const uint32_t* off, uint8_t* xq, uint8_t* xs) {
  const int p = blockIdx.x;
  for (int i = threadIdx.x; i < kEngramCols * 33; i += blockDim.x) {
    const int c = i / 33, w = i % 33;
    const uint2 v = reinterpret_cast<const uint2*>(rows + off[p * kEngramCols + c])[w];
    if (w < 32)
      reinterpret_cast<uint2*>(xq + (size_t)p * kEngramK + c * 256)[w] = v;
    else
      reinterpret_cast<uint2*>(xs + (size_t)p * (kEngramK / 32) + c * 8)[0] = v;
  }
}

// Deduplicated pack: block u packs row unique_src[u] of the gathered buffer into output row u.
__global__ void k_engram_pack_dedup(const uint8_t* rows, const uint32_t* off, const int32_t* unique_src,
                                    uint8_t* xq, uint8_t* xs) {
  const int u = blockIdx.x;
  const int src_r = __ldg(unique_src + u);
  for (int i = threadIdx.x; i < kEngramCols * 33; i += blockDim.x) {
    const int c = i / 33, w = i % 33;
    const uint2 v = reinterpret_cast<const uint2*>(rows + off[(size_t)src_r * kEngramCols + c])[w];
    if (w < 32)
      reinterpret_cast<uint2*>(xq + (size_t)u * kEngramK + c * 256)[w] = v;
    else
      reinterpret_cast<uint2*>(xs + (size_t)u * (kEngramK / 32) + c * 8)[0] = v;
  }
}

// grid (R, 5): y < 4 -> copy y's partial dot and key sum of squares; y == 4 -> the value slice.
__global__ void k_engram_partial(const bf16* x, const bf16* kv, const float* w, int rank, uint8_t* out,
                                 const int32_t* row_to_unique) {
  __shared__ float red[32];
  const int p = blockIdx.x, c = blockIdx.y;
  const int kv_row = row_to_unique ? __ldg(row_to_unique + p) : p;
  const bf16* kvp = kv + (size_t)kv_row * kEngramN;
  uint8_t* o = out + (size_t)p * kEngramPartBytes;
  if (c == 4) {
    bf16* v = reinterpret_cast<bf16*>(o + 32);
    for (int j = threadIdx.x; j < kEngramSeg; j += blockDim.x) v[j] = kvp[4 * kEngramSeg + j];
    return;
  }
  const bf16* h = x + ((size_t)p * kHc + c) * kDim + kEngramSeg * rank;
  const float* wc = w + (size_t)c * kDim + kEngramSeg * rank;
  float dot = 0.f, sq = 0.f;
  for (int j = threadIdx.x; j < kEngramSeg; j += blockDim.x) {
    const float k = bf(kvp[c * kEngramSeg + j]);
    dot = fmaf(__fmul_rn(bf(h[j]), wc[j]), k, dot);
    sq = fmaf(k, k, sq);
  }
  dot = block_sum(dot, red);
  sq = block_sum(sq, red);
  if (threadIdx.x == 0) {
    reinterpret_cast<float*>(o)[c] = dot;
    reinterpret_cast<float*>(o)[4 + c] = sq;
  }
}

// grid (R, 4): one copy of one row.
__global__ void k_engram_combine(const bf16* x, const uint8_t* gath, int R, bf16* y) {
  __shared__ float red[32];
  const int p = blockIdx.x, c = blockIdx.y;
  const bf16* h = x + ((size_t)p * kHc + c) * kDim;
  float hs = 0.f;
  for (int j = threadIdx.x; j < kDim; j += blockDim.x) {
    const float v = bf(h[j]);
    hs = fmaf(v, v, hs);
  }
  hs = block_sum(hs, red);
  float dot = 0.f, ks = 0.f;
  for (int r = 0; r < kRanks; ++r) {  // rank order: identical on every rank
    const float* f = reinterpret_cast<const float*>(gath + ((size_t)r * R + p) * kEngramPartBytes);
    dot = r ? __fadd_rn(dot, f[c]) : f[c];
    ks = r ? __fadd_rn(ks, f[4 + c]) : f[4 + c];
  }
  const float rstd = __fmul_rn(rsqrtf(__fadd_rn(__fdiv_rn(hs, (float)kDim), kNormEps)),
                               rsqrtf(__fadd_rn(__fdiv_rn(ks, (float)kDim), kNormEps)));
  const float d = __fmul_rn(__fmul_rn(dot, rstd), 0.013975424859373685f);  // dim ** -0.5
  const float g = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));
  bf16* yo = y + ((size_t)p * kHc + c) * kDim;
  __syncthreads();  // every h read above happened before y (which may alias x) is written
  for (int j = threadIdx.x; j < kDim; j += blockDim.x) {
    const int r = j / kEngramSeg;
    const bf16* v = reinterpret_cast<const bf16*>(gath + ((size_t)r * R + p) * kEngramPartBytes + 32);
    yo[j] = __float2bfloat16_rn(__fadd_rn(bf(h[j]), __fmul_rn(g, bf(v[j % kEngramSeg]))));
  }
}

__device__ __forceinline__ int ops_wide_bucket_rows(int i) {
  if (i < 4) return 20 + 4 * i;
  if (i < 8) return 40 + 8 * (i - 4);
  if (i < 16) return 80 + 16 * (i - 8);
  return 224 + 32 * (i - 16);
}
__device__ __forceinline__ int ops_body_rows(int R) {
  if (R <= kDecodeRows) return kDecodeRows;
  int i = 0;
  while (i < 37 && ops_wide_bucket_rows(i) < R) ++i;
  const int B = ops_wide_bucket_rows(i);
  return B < kMaxRows ? B : kMaxRows;
}

__device__ __forceinline__ uint4 ops_ld16_ef(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

__device__ __forceinline__ void ops_st16_ef(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

bool ops_misc_v2_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_PF_MISC_V2");
    return e && *e && std::atoi(e) != 0;
  }();
  return on;
}

// Vectorized 0-bit exact engram_partial (DSGB10_PF_MISC_V2=1):
// 1 CTA per row (grid R instead of (R, 5)), 5.3 KiB SMEM -> high occupancy.
// Uses LDG.E.EF.128 on single-use kv (never evicting x or out from L2), single-instruction
// 128-bit value copy (c==4) into L2, and fused 2-value warp/block sum in exact j=tid+256*i order.
__global__ void __launch_bounds__(256, 4)
k_engram_partial_v2(const bf16* __restrict__ x, const bf16* __restrict__ kv, const float* __restrict__ w,
                    int rank, uint8_t* __restrict__ out, const int32_t* __restrict__ row_to_unique) {
  static_assert(kEngramSeg == 1280 && kEngramSeg % 8 == 0 && kEngramPartBytes % 16 == 0, "engram_partial_v2");
  __shared__ uint16_t sm_k[kEngramSeg];
  __shared__ uint16_t sm_h[kEngramSeg];
  __shared__ float red[16];  // 8 warps * 2 values (dot, sq)
  const int p = blockIdx.x, tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int kv_row = row_to_unique ? __ldg(row_to_unique + p) : p;
  const bf16* kvp = kv + (size_t)kv_row * kEngramN;
  uint8_t* o = out + (size_t)p * kEngramPartBytes;

  // Value slice copy (c == 4): 160 uint4 = 2560 B in one instruction.
  if (tid < kEngramSeg / 8) {
    const uint4* p = reinterpret_cast<const uint4*>(kvp + 4 * kEngramSeg) + tid;
    const uint4 v = row_to_unique ? __ldg(p) : ops_ld16_ef(p);
    reinterpret_cast<uint4*>(o + 32)[tid] = v;
  }

  float dots[kHc], sqs[kHc];
#pragma unroll
  for (int c = 0; c < kHc; ++c) {
    const bf16* h = x + ((size_t)p * kHc + c) * kDim + kEngramSeg * rank;
    const float* wc = w + (size_t)c * kDim + kEngramSeg * rank;
    if (tid < kEngramSeg / 8) {
      const uint4* pk = reinterpret_cast<const uint4*>(kvp + c * kEngramSeg) + tid;
      reinterpret_cast<uint4*>(sm_k)[tid] = row_to_unique ? __ldg(pk) : ops_ld16_ef(pk);
      reinterpret_cast<uint4*>(sm_h)[tid] = reinterpret_cast<const uint4*>(h)[tid];
    }
    __syncthreads();
    float dot = 0.f, sq = 0.f;
#pragma unroll
    for (int j = tid; j < kEngramSeg; j += 256) {
      const float k = __uint_as_float((uint32_t)sm_k[j] << 16);
      const float hv = __uint_as_float((uint32_t)sm_h[j] << 16);
      dot = fmaf(__fmul_rn(hv, __ldg(wc + j)), k, dot);
      sq = fmaf(k, k, sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      dot += __shfl_xor_sync(0xffffffffu, dot, off);
      sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __syncthreads();
    if (lane == 0) {
      red[warp] = dot;
      red[8 + warp] = sq;
    }
    __syncthreads();
    if (tid == 0) {
      float ds = 0.f, ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ds += red[i];
        ss += red[8 + i];
      }
      dots[c] = ds;
      sqs[c] = ss;
    }
    if (c + 1 < kHc) __syncthreads();
  }
  if (tid == 0) {
    float4* fo = reinterpret_cast<float4*>(o);
    fo[0] = make_float4(dots[0], dots[1], dots[2], dots[3]);
    fo[1] = make_float4(sqs[0], sqs[1], sqs[2], sqs[3]);
  }
}

// Vectorized 0-bit exact engram_combine (DSGB10_PF_MISC_V2=1):
// 1 CTA per row (grid R instead of (R, 4)), 20.1 KiB SMEM -> 4 CTAs/SM = 32 warps/SM.
// Loads all 4 ranks' value slices v ONCE into sm_v[5120] via LDG.E.EF.128 (eliminating 3x
// redundant 42 MB DRAM re-reads = -126 MB/call!), loops c=0..3 loading h ONCE into sm_h[5120]
// via LDG.E.EF.128, computes bit-exact hs/rstd/d/g, and writes yo via STG.E.EF.128.
__global__ void __launch_bounds__(256, 4)
k_engram_combine_v2(const bf16* x, const uint8_t* __restrict__ gath, int R, bf16* y) {
  static_assert(kDim == 5120 && kEngramSeg == 1280 && kEngramPartBytes % 16 == 0, "engram_combine_v2");
  __shared__ uint16_t sm_v[kDim];
  __shared__ uint16_t sm_h[kDim];
  __shared__ float red[32];
  const int p = blockIdx.x, tid = threadIdx.x;

  // Load all 4 ranks' value slices ONCE into sm_v (4 * 160 uint4 = 10 KiB).
#pragma unroll
  for (int r = 0; r < kRanks; ++r) {
    const uint4* vsrc = reinterpret_cast<const uint4*>(gath + ((size_t)r * R + p) * kEngramPartBytes + 32);
    uint4* vdst = reinterpret_cast<uint4*>(sm_v + r * kEngramSeg);
    if (tid < kEngramSeg / 8) vdst[tid] = ops_ld16_ef(vsrc + tid);
  }

  float dot_all[kHc], ks_all[kHc];
#pragma unroll
  for (int c = 0; c < kHc; ++c) {
    dot_all[c] = 0.f;
    ks_all[c] = 0.f;
  }
#pragma unroll
  for (int r = 0; r < kRanks; ++r) {  // rank order: identical on every rank
    const float* f = reinterpret_cast<const float*>(gath + ((size_t)r * R + p) * kEngramPartBytes);
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
      const float fc = __ldg(f + c);
      const float fk = __ldg(f + 4 + c);
      dot_all[c] = r ? __fadd_rn(dot_all[c], fc) : fc;
      ks_all[c] = r ? __fadd_rn(ks_all[c], fk) : fk;
    }
  }

  const uint4* sv4 = reinterpret_cast<const uint4*>(sm_v);
  const uint4* sh4 = reinterpret_cast<const uint4*>(sm_h);

#pragma unroll
  for (int c = 0; c < kHc; ++c) {
    const uint4* hsrc = reinterpret_cast<const uint4*>(x + ((size_t)p * kHc + c) * kDim);
    uint4* hdst = reinterpret_cast<uint4*>(sm_h);
    for (int i = tid; i < kDim / 8; i += 256) hdst[i] = ops_ld16_ef(hsrc + i);
    __syncthreads();  // also guarantees sm_v ready on c==0 and all h reads done before y (may alias x) write

    float hs = 0.f;
#pragma unroll
    for (int j = tid; j < kDim; j += 256) {
      const float v = __uint_as_float((uint32_t)sm_h[j] << 16);
      hs = fmaf(v, v, hs);
    }
    hs = block_sum(hs, red);

    const float rstd = __fmul_rn(rsqrtf(__fadd_rn(__fdiv_rn(hs, (float)kDim), kNormEps)),
                                 rsqrtf(__fadd_rn(__fdiv_rn(ks_all[c], (float)kDim), kNormEps)));
    const float d = __fmul_rn(__fmul_rn(dot_all[c], rstd), 0.013975424859373685f);  // dim ** -0.5
    const float g = 1.f / (1.f + expf(-copysignf(sqrtf(fmaxf(fabsf(d), 1e-6f)), d)));

    uint4* ydst = reinterpret_cast<uint4*>(y + ((size_t)p * kHc + c) * kDim);
    for (int i = tid; i < kDim / 8; i += 256) {
      const uint4 hv = sh4[i];
      const uint4 vv = sv4[i];
      const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
      const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
      uint32_t ow[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float h0 = __uint_as_float(hw[k] << 16);
        const float h1 = __uint_as_float(hw[k] & 0xffff0000u);
        const float v0 = __uint_as_float(vw[k] << 16);
        const float v1 = __uint_as_float(vw[k] & 0xffff0000u);
        const uint16_t o0 = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(h0, __fmul_rn(g, v0))));
        const uint16_t o1 = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(h1, __fmul_rn(g, v1))));
        ow[k] = (uint32_t)o0 | ((uint32_t)o1 << 16);
      }
      ops_st16_ef(ydst + i, make_uint4(ow[0], ow[1], ow[2], ow[3]));
    }
    if (c + 1 < kHc) __syncthreads();
  }
}

__global__ void k_step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* d) {
  static_assert(sizeof(StepIn) % 4 == 0 && offsetof(StepIn, tokens) == 0, "StepIn");
  __shared__ uint32_t s_slot;
  if (threadIdx.x == 0) s_slot = *counter % kInSlots;
  __syncthreads();
  const StepIn* src = ring + s_slot;
  const int R_raw = *reinterpret_cast<const volatile int32_t*>(&src->rows);
  const int R = R_raw < 1 ? 1 : (R_raw > kMaxRows ? kMaxRows : R_raw);
  const int B = ops_body_rows(R);
  const int ns_raw = *reinterpret_cast<const volatile int32_t*>(&src->nsess);
  const int ns = ns_raw < 1 ? 1 : (ns_raw > kMaxSess ? kMaxSess : ns_raw);
  // Compact active-B copy of row arrays (tokens, pos, slot, sess)
  for (int r = threadIdx.x; r < B; r += blockDim.x) {
    int32_t tok = reinterpret_cast<const volatile int32_t*>(src->tokens)[r];
    if (r < R && tok < 0) tok = fb[-1 - tok];
    d->tokens[r] = tok;
    d->pos[r] = reinterpret_cast<const volatile int32_t*>(src->pos)[r];
    d->slot[r] = reinterpret_cast<const volatile int32_t*>(src->slot)[r];
    d->sess[r] = reinterpret_cast<const volatile int32_t*>(src->sess)[r];
  }
  // Fixed header [e_wait, samp) + active sessions samp[0..ns)
  constexpr int w_beg = (int)(offsetof(StepIn, e_wait) / 4);
  constexpr int w_samp = (int)(offsetof(StepIn, samp) / 4);
  const int w_end = w_samp + ns * (int)(sizeof(StepSamp) / 4);
  const volatile uint32_t* sp = reinterpret_cast<const volatile uint32_t*>(src);
  uint32_t* dp = reinterpret_cast<uint32_t*>(d);
  for (int i = w_beg + threadIdx.x; i < w_end; i += blockDim.x) dp[i] = sp[i];
  // Bug #14 barrier: all 4 warps must finish reading ring[s_slot] before thread 0 increments *counter.
  __syncthreads();
  if (threadIdx.x == 0) {
    d->sbatch = 0;
    *counter += 1;
  }
}

__global__ void k_wait_seq(const uint64_t* flag, const uint64_t* seq) {
  const uint64_t want = *seq;
  while (ld_acquire_sys(flag) < want) __nanosleep(100);
}

}  // namespace

void step_in(const StepIn* ring, uint32_t* counter, const int32_t* fb, StepIn* dev, cudaStream_t s) {
  k_step_in<<<1, 128, 0, s>>>(ring, counter, fb, dev);
  CUDA_CHECK(cudaGetLastError());
}

void embed(const bf16* table, const int* tokens, int R, bf16* x, float* pre_mix, cudaStream_t s) {
  k_embed<<<R, 256, 0, s>>>(table, tokens, x, pre_mix);
  CUDA_CHECK(cudaGetLastError());
}

void inject_rows(const bf16* rows, int R, bf16* x, cudaStream_t s) {
  if (R <= 0) return;
  k_inject_rows<<<R, 256, 0, s>>>(rows, x);
  CUDA_CHECK(cudaGetLastError());
}

size_t attn_pack_bytes(int R, int ncomp) { return (size_t)R * ((kQaPart + kKvPart) * 2 + (size_t)ncomp * kCompPart * 4); }

void unpack_attn(const uint8_t* gath, int R, int ncomp, bf16* qa, bf16* kv, float* ckv, float* csc, cudaStream_t s) {
  k_unpack_attn<<<R, 128, 0, s>>>(gath, R, ncomp, attn_pack_bytes(R, ncomp), qa, kv, ckv, csc);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_gate(const float* gath, int R, float* logits, cudaStream_t s) {
  k_unpack_gate<<<R, 128, 0, s>>>(gath, R, logits);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* in, bf16* out, int n, cudaStream_t s) {
  k_f32_to_bf16<<<(n + 1023) / 1024, 256, 0, s>>>(in, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void round_bf16(float* x, size_t n, cudaStream_t s) {
  k_round_bf16<<<(unsigned)std::min<size_t>((n + 1023) / 1024, 4096), 256, 0, s>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void iota(int* pos, int p0, int n, cudaStream_t s) {
  k_iota<<<(n + 255) / 256, 256, 0, s>>>(pos, p0, n);
  CUDA_CHECK(cudaGetLastError());
}

void mul_bf16(const bf16* a, const bf16* b, float* out, int n, cudaStream_t s) {
  k_mul_bf16<<<(n + 1023) / 1024, 256, 0, s>>>(a, b, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void engram_pack(const uint8_t* rows, const uint32_t* off, int R, uint8_t* xq, uint8_t* xs, cudaStream_t s) {
  if (R <= 0) return;
  k_engram_pack<<<R, 256, 0, s>>>(rows, off, xq, xs);
  CUDA_CHECK(cudaGetLastError());
}

void engram_pack_dedup(const uint8_t* rows, const uint32_t* off, const int32_t* unique_src, int U, uint8_t* xq,
                       uint8_t* xs, cudaStream_t s) {
  if (U > 0 && !unique_src) die("engram_pack_dedup: null unique_src");
  if (U <= 0) return;
  k_engram_pack_dedup<<<U, 256, 0, s>>>(rows, off, unique_src, xq, xs);
  CUDA_CHECK(cudaGetLastError());
}

void engram_partial(const bf16* x, const bf16* kv, const float* w, int rank, int R, uint8_t* out, cudaStream_t s,
                    const int32_t* row_to_unique) {
  if (R <= 0) return;
  if (ops_misc_v2_on() && R >= 32 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)kv & 15) == 0) &&
      (((uintptr_t)out & 15) == 0)) {
    k_engram_partial_v2<<<R, 256, 0, s>>>(x, kv, w, rank, out, row_to_unique);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  k_engram_partial<<<dim3(R, 5), 256, 0, s>>>(x, kv, w, rank, out, row_to_unique);
  CUDA_CHECK(cudaGetLastError());
}

void engram_combine(const bf16* x, const uint8_t* gath, int R, bf16* y, cudaStream_t s) {
  if (R <= 0) return;
  if (ops_misc_v2_on() && R >= 32 && (((uintptr_t)x & 15) == 0) && (((uintptr_t)gath & 15) == 0) &&
      (((uintptr_t)y & 15) == 0)) {
    k_engram_combine_v2<<<R, 256, 0, s>>>(x, gath, R, y);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  k_engram_combine<<<dim3(R, kHc), 256, 0, s>>>(x, gath, R, y);
  CUDA_CHECK(cudaGetLastError());
}

void wait_seq(const uint64_t* flag, const uint64_t* seq, cudaStream_t s) {
  k_wait_seq<<<1, 1, 0, s>>>(flag, seq);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::ops
