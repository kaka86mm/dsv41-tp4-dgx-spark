// Prefill GEMMs (M5): chunks of M = 128..8192 rows at per-rank TP=4 shapes, on tensor cores, reading
// the decode weight layouts unchanged (L1 tile_fp8, L2 = bf16 rows through tile_fp8, L3 tile_fp4):
//  - gemm_fp8_p: FP8 x FP8 block-scaled GEMM (mma.sync kind::mxf8f6f4.block_scale m16n8k32), a
//    multistage cp.async pipeline into XOR-swizzled shared memory, ldmatrix fragments; epilogues:
//    bf16 out, or SwiGLU (gate <= 10, up within +-10, silu in fp32) + bf16 + act_quant;
//  - gemm16_p: bf16 activations x bf16 weights (gate, fp32 logits) or x FP8 weights widened exactly
//    to bf16 in registers (wo_a, block-diagonal), m16n8k16 bf16 MMA, fp32 accumulation;
//  - moe_prefill: the routed experts as a grouped GEMM. Rows are bucketed by expert (count, scan,
//    scatter), 64-row tiles of one expert, experts by descending count. Up: gathered e4m3 rows x
//    MXFP4 w1/w3 streamed from global, SwiGLU, routing weight, bf16, act_quant fused. Down: x w2,
//    each expert's output rounded to bf16. A combine sums each row's experts in ascending id order
//    in fp32 and adds the shared expert (dense FP8 GEMMs) last, as the reference does. The routed
//    scales from their 1-bit code when the weights carry it (dsk.h, ScaleCode), as in the decode.
#include <algorithm>
#include <type_traits>

#include "comm/ring_dev.cuh"
#include "common/check.h"
#include "kernels/common.cuh"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

#include <sys/stat.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace dsk {

namespace {

constexpr int kDimP = 5120, kInterP = 576;
constexpr int kKB1P = kDimP / 32, kKB2P = kInterP / 32;  // 160, 18 scale blocks per row
constexpr int kP1P = kDimP / 64, kP2P = kInterP / 64;    // 80, 9 steps of 64
constexpr size_t kW13P = (size_t)kInterP * kDimP / 2, kS13P = (size_t)kInterP * kKB1P;
constexpr size_t kW2P = (size_t)kDimP * kInterP / 2, kS2P = (size_t)kDimP * kKB2P;
constexpr int kTileRows = 64;  // rows (token, expert pairs) per grouped-GEMM tile
constexpr int kTileRows128 = 128;  // pure-FP8 UP_V2 tile rows (DSGB10_PF_UP_V2 > 0)
// the experts' scale code (scale_code): 16-row tiles a matrix, words of a tile's code block
constexpr int kT13P = kInterP / 16, kT2P = kDimP / 16, kB13P = code_block_words(kP1P), kB2P = code_block_words(kP2P);

// Runtime test override hook (dsk_prefill_pure_fp8_override); -1: read the env-var default once.
int g_test_swz = -1, g_test_tile = -1, g_test_woa = -1, g_test_up_v2 = -1, g_test_down_v2 = -1;
int g_test_wide_opt = -1;
int g_test_down_hq_ef = -1;
int g_test_up_p43a = -1, g_test_t128_ord = -1;
int g_up_pipe_min_m_ovr = -1;

__device__ __forceinline__ uint32_t smem_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ uint32_t e2m1x4_expand_hi(uint32_t v32) {
  uint32_t p = __byte_perm(v32, 0, 0x3322);  // bytes: b2 b2 b3 b3 (zero shift!)
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}

__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// 16 / 8 bytes global -> shared, zero-filled when !pred (the source is then not read).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 8 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

// Fetch the 128-byte line holding p into L2 (no registers held).
__device__ __forceinline__ void prefetch_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// L2 eviction priority per access (MoE): 0 normal (the default), 1 evict_first for weights that
// stream once, 2 evict_last for data that later CTAs of the same launch read again.
__device__ __forceinline__ uint64_t l2_policy(int pri) {
  uint64_t p;
  if (pri == 1)
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (pri == 2)
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  else
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  return p;
}
// With H the access carries the policy; without, it is the plain instruction (no cache-hint operand).
template <bool H>
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred, uint64_t pol) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
  if constexpr (H) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 16 : 0), "l"(pol)
                 : "memory");
    return;
  }
#endif
  (void)pol;
  cp_async16(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async8(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 8 : 0), "l"(pol)
                 : "memory");
  else
    cp_async8(dst, src, pred);
}
template <bool H>
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(pred ? 4 : 0), "l"(pol)
                 : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(pred ? 4 : 0) : "memory");
}
template <bool H>
__device__ __forceinline__ void cp_async4_p(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  if (!pred) { *reinterpret_cast<uint32_t*>(__cvta_shared_to_generic(dst)) = 0; return; }
  if constexpr (H)
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "l"(pol) : "memory");
  else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
// L1-cached global loads carrying optional L2 cache policy (for weights/scales shared by M-warps on the same SM).
template <bool H>
__device__ __forceinline__ uint4 ldg128_l1(const void* p, uint64_t pol) {
  uint4 r;
  if constexpr (H)
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32_l1(const void* p, uint64_t pol) {
  uint32_t r;
  if constexpr (H)
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
// L1-cached 64-bit global load with optional L2 cache policy (1x8 warp pairs sharing 128B w1/w3 lines in L1).
template <bool H>
__device__ __forceinline__ uint2 ldg64_l1(const void* p, uint64_t pol) {
  uint2 r;
  if constexpr (H)
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
  else
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
// L1-cached 32-bit select (a when flags & mask, else b) with optional L2 cache policy.
__device__ __forceinline__ uint32_t ldg32_l1_sel(uint32_t flags, uint32_t mask, const void* a, const void* b,
                                                 uint64_t pol) {
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
__device__ __forceinline__ uint16_t ldg16_ef(const void* p, uint64_t pol) {
  uint16_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(r) : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint4 ldg128(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream128(p);
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "l"(p), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ uint32_t ldg32(const void* p, uint64_t pol) {
  if constexpr (!H) return ldg_stream32(p);
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
  return r;
}
// ldg32 of a when flags & mask, else of b (common.cuh's ldg_stream32_sel), with the policy.
template <bool H>
__device__ __forceinline__ uint32_t ldg32_sel(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t pol) {
  if constexpr (!H) return ldg_stream32_sel(flags, mask, a, b);
  uint32_t r;
  asm volatile(
      "{\n .reg .pred q;\n .reg .b32 m;\n and.b32 m, %1, %2;\n setp.ne.b32 q, m, 0;\n mov.u32 %0, 0;\n"
      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\n"
      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\n}"
      : "=r"(r)
      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));
  return r;
}
template <bool H>
__device__ __forceinline__ void stg128(void* p, uint4 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
                 "r"(v.w), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint4*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg64(void* p, uint2 v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;" ::"l"(p), "r"(v.x), "r"(v.y), "l"(pol)
                 : "memory");
  else
    *reinterpret_cast<uint2*>(p) = v;
}
template <bool H>
__device__ __forceinline__ void stg_f8(float* p, const float (&s)[8], uint64_t pol) {
  stg128<H>(p, make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3])),
            pol);
  stg128<H>(p + 4,
            make_uint4(__float_as_uint(s[4]), __float_as_uint(s[5]), __float_as_uint(s[6]), __float_as_uint(s[7])), pol);
}

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}

// 8 e4m3 bytes (k = 0..7) times 2^(s-127) -> 4 bf16x2 words (k pairs 01, 23, 45, 67), exact for s <= 134.
__device__ __forceinline__ void widen8(uint2 u, uint32_t s, uint32_t (&o)[4]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = __byte_perm(v[j], 0, 0x4140), hi = __byte_perm(v[j], 0, 0x4342);
    lo = ((lo << 8) & 0x80008000u) | ((lo << 4) & 0x07F007F0u);
    hi = ((hi << 8) & 0x80008000u) | ((hi << 4) & 0x07F007F0u);
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

__device__ __forceinline__ __nv_bfloat162 widen_scale(uint32_t s) {
  return __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
}
__device__ __forceinline__ void widen8_f(uint2 u, __nv_bfloat162 f, uint32_t (&o)[4]) {
  const uint32_t v[2] = {u.x, u.y};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    uint32_t lo = __byte_perm(v[j], 0, 0x4140), hi = __byte_perm(v[j], 0, 0x4342);
    lo = ((lo << 8) & 0x80008000u) | ((lo << 4) & 0x07F007F0u);
    hi = ((hi << 8) & 0x80008000u) | ((hi << 4) & 0x07F007F0u);
    __nv_bfloat162 a = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
    __nv_bfloat162 b = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
    o[2 * j] = *reinterpret_cast<uint32_t*>(&a);
    o[2 * j + 1] = *reinterpret_cast<uint32_t*>(&b);
  }
}

// The reference's SwiGLU on bf16 gate/up values: up clamped to +-10, gate to <= 10, silu in fp32.
__device__ __forceinline__ float swiglu(float gt, float up) {
  up = fminf(fmaxf(up, -10.f), 10.f);
  gt = fminf(gt, 10.f);
  return gt / (1.0f + expf(-gt)) * up;
}

// act_quant of 8 consecutive values per lane, 4 lanes per 32-block (lanes 4j..4j+3, all 32 lanes of
// the warp present): the e4m3 bytes, and the block's ue8m0 byte in e.
__device__ __forceinline__ uint2 quant8(const float (&v)[8], uint32_t& e) {
  float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                  fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
  m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
  e = act_scale_byte(m);
  const float inv = __uint_as_float((254u - e) << 23);
  return make_uint2(e4m3x4_hw(v[0], v[1], v[2], v[3], inv), e4m3x4_hw(v[4], v[5], v[6], v[7], inv));
}

__device__ __forceinline__ void bf16x8(const uint4& u, float (&v)[8]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) v[2 * j] = bf16_lo(w[j]), v[2 * j + 1] = bf16_hi(w[j]);
}

template <class K>
void set_smem(K kernel, size_t bytes) {
  if (bytes > 48 * 1024) CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes));
}

// =============================================================================================
// FP8 x FP8 GEMM. CTA tile BM x BN, K in stages of 64 (one L1 block). Shared memory per stage: A
// [BM][64] and B [BN][64], 16-byte chunk c of row r stored at chunk c ^ ((r >> 1) & 3), which keeps
// both the cp.async writes and the ldmatrix reads free of bank conflicts.
enum { kEpiBf16 = 0, kEpiSwiglu = 1, kEpiActQuant = 2, kEpiActQuantFp4 = 3 };

struct GemmArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][K], ue8m0 [M][K/32]
  int M, K;
  int nseg;
  Fp8Seg seg[kMaxSegs];     // SwiGLU: seg[0] = w1, seg[1] = w3
  int tile0[kMaxSegs + 1];  // first n-tile of each segment
  uint8_t *hq, *hs;         // SwiGLU out: e4m3 [M][n_inter], ue8m0 [M][n_inter / 32]
  int n_inter;
  int ldx = 0;              // row stride of xq (0 -> K); >K for block-diagonal wo_a
  int group_rows = 0;       // block-diagonal output rows per group (0 -> single group)
  bool swap_xy = false;     // true: m-tiles along x, n-tiles along y (keeps W + A in L2 when N > M)
  // L2-aware 2D CTA swizzle & output L2 eviction policy (k_gemm_fp8_opt / k128)
  int ntiles = 0;
  int mtiles = 0;
  int swz_mode = 0;    // 0: N-along-x, 1: X-stationary horiz strips (snake n), 2: W-stationary vert strips (snake m)
  int swz_grp = 1;     // strip size in tiles (>= 1)
  uint8_t pri_c = 0;   // bf16 Y store L2 policy: 0 normal, 1 evict_first
};

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm_fp8(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && ACH * NTH == BM * 4 && BCH * NTH == BN * 4, "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;
  // Wave 13 L2 swizzle:
  // - When group_rows > 0: sweep (grp outer, m_tile middle, nt_in_g inner) so all N-tiles of a group
  //   share the exact same 1 MB M-slice of xq_grp simultaneously in L2 while keeping W_grp (4 MB) L2-hot!
  // - Otherwise: swap_xy sweeps M-tiles first for large W (N > M).
  int m0, nt;
  if (a.group_rows > 0 && a.group_rows >= BN) {
    const int n_per_g = a.group_rows / BN;
    const int mtiles = (M + BM - 1) / BM;
    const int id = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x;
    const int g_tiles = mtiles * n_per_g;
    const int g_id = id / g_tiles;
    const int rem = id - g_id * g_tiles;
    const int m_t = rem / n_per_g;
    const int n_t = rem - m_t * n_per_g;
    m0 = m_t * BM;
    nt = g_id * n_per_g + n_t;
  } else {
    m0 = (a.swap_xy ? blockIdx.x : blockIdx.y) * BM;
    nt = a.swap_xy ? blockIdx.y : blockIdx.x;
  }
  int si = 0;
  if (EPI == kEpiBf16)
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  // weight row of tile row r (SwiGLU: rows [0, BN/2) of w1, then the same rows of w3)
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    }
    sg = &a.seg[si];
    return n_base + r;
  };

  const int ldx = a.ldx ? a.ldx : K;
  const int grp = (a.group_rows > 0) ? (n_base / a.group_rows) : 0;
  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = a.xq + (size_t)(aok[j] ? row : 0) * ldx + (size_t)grp * K + 16 * c;
    adst[j] = r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH, r = i >> 2, c = i & 3;
    const Fp8Seg* sg;
    const int n = wrow(r, sg);
    bsrc[j] = sg->W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
    bdst[j] = SA + r * 64 + 16 * (c ^ ((r >> 1) & 3));
  }
  // scale bytes of both 32-blocks of a stage in one 16-bit load (KB is even), a stage ahead
  const uint16_t* sfa_p[MI];
  const int lds = ldx / 32;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * lds + (size_t)grp * KB);
  }
  // Every 4 consecutive n8 sub-tiles (32 rows) share one B scale row (WN in {16, 32, 64}, BN/2 multiple of 32).
  static_assert(WN % 16 == 0 && (EPI != kEpiSwiglu || (BN / 2) % 32 == 0), "sfb grouping");
  constexpr int NSFB = (NI + 3) / 4;
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int s = 0; s < NSFB; ++s) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + s * 32, sg);
    sfb_p[s] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int s = 0; s < NSFB; ++s) sfb_n[s] = __ldg(sfb_p[s] + kt);
  };
  const uint32_t s_base = smem_addr(smem);
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 64, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * 512, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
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
        ldsm4(sa0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), af[mi][0], af[mi][1], af[mi][2], af[mi][3]);
      }
#pragma unroll
      for (int nj = 0; nj < NI / 2; ++nj) {
        const int r = wn * WN + nj * 16 + (lane & 7) + 8 * (lane >> 4), c = 2 * kb + ((lane >> 3) & 1);
        ldsm4(sb0 + r * 64 + 16 * (c ^ ((r >> 1) & 3)), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0],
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
  __syncthreads();

  // bf16 C tile through shared memory: coalesced stores, and the SwiGLU pairs gate with up
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(sg.y + (size_t)row * (sg.ld ? sg.ld : sg.N) + n_base + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  } else if constexpr (EPI == kEpiActQuant) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  } else if constexpr (EPI == kEpiActQuantFp4) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant_fp4 epilogue passes");
    const int sub = lane & 3;
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * sub;
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                         fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t ex = act_scale_byte_fp4(amax);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t b0 = e2m1x2_pack(v[0] * inv, v[1] * inv);
      const uint32_t b1 = e2m1x2_pack(v[2] * inv, v[3] * inv);
      const uint32_t b2 = e2m1x2_pack(v[4] * inv, v[5] * inv);
      const uint32_t b3 = e2m1x2_pack(v[6] * inv, v[7] * inv);
      if (row < M) {
        *reinterpret_cast<uint32_t*>(a.hq + (size_t)row * (a.n_inter / 2) + (n_base / 2) + 16 * jb + 4 * sub) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (sub == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)ex;
      }
    }
  } else {
    constexpr int NB = BN / 64;  // 32-wide blocks of h per row; 8 blocks per warp and pass
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI>
void launch_gemm_fp8(const GemmArgs& a_in, int ntiles, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, smem), attr = true;
  GemmArgs a = a_in;
  const int mtiles = (a.M + BM - 1) / BM;
  // When weight matrix exceeds half of L2 (e.g. DP wq_b 42 MB, wo_b 42 MB) and N > M, sweep M-tiles
  // first so each N-tile's weights are read from DRAM once across all M rows instead of M/BM times.
  const size_t w_bytes = (size_t)ntiles * BN * a.K;
  a.swap_xy = (EPI == kEpiBf16 || EPI == kEpiActQuant || EPI == kEpiActQuantFp4) && (w_bytes > (12ull << 20)) && (ntiles * BN > a.M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  launch_pdl(k_gemm_fp8<BM, BN, WM, WN, STAGES, EPI>, grid, dim3(NTH), smem, st, true, a);
}

// ring-buffered SMEM pointers (no % STAGES), collapsed cp.async/ldsm offsets, and software-pipelined
// ldsm4/load_sf overlapped with QMMAs.
// Note: cp_async16 stays without L2::cache_hint (ptxas 13.0 on sm_121a misallocates desc[UR1] on
// cp.async.L2::cache_hint -> illegal instruction, as in prefill_mhc.cu); stg128<true> allocates even UR.
template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 2>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm_fp8_opt(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int NSFB = WN >= 32 ? WN / 32 : 1;
  constexpr int SA = BM * 64, SB = BN * 64, STG = SA + SB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && MI >= 2 && MI % 2 == 0 && STAGES >= 3, "opt tile shape");
  static_assert(ACH * NTH == BM * 4 && BCH * NTH == BN * 4 && (NTH % 32) == 0, "opt cp.async shape");
  static_assert((WN % 32 == 0) || (WN == 16 && BN == 32), "sfb 32-row alignment");
  static_assert(EPI != kEpiSwiglu || (BCH % 2 == 0 && (BCH / 2) * (NTH / 4) == BN / 2 && (NTH / 4) <= BN / 2),
                "swiglu bch");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64, KB = K / 32;

  int mt, nt;
  if (a.swz_mode == 1) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.ntiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int m_start = strip * G;
    const int gm = min(G, a.mtiles - m_start);
    const int n_idx = rem / gm;
    const int m_off = rem - n_idx * gm;
    mt = m_start + m_off;
    nt = (strip & 1) ? (a.ntiles - 1 - n_idx) : n_idx;
  } else if (a.swz_mode == 2) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int n_start = strip * G;
    const int gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn;
    const int n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else {
    nt = blockIdx.x;
    mt = blockIdx.y;
  }
  const int m0 = mt * BM;
  int si = 0;
  if constexpr (EPI == kEpiBf16) {
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  }
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if constexpr (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    } else {
      sg = &a.seg[si];
      return n_base + r;
    }
  };

  const int ldx = a.ldx ? a.ldx : K;
  const int grp = (a.group_rows > 0) ? (n_base / a.group_rows) : 0;
  const int lds = ldx / 32;
  // Collapsed cp.async SMEM base offset: ((r0 + j*(NTH/4)) >> 1) & 3 == (r0 >> 1) & 3 for NTH % 32 == 0.
  const int r0 = tid >> 2, c0 = tid & 3;
  const uint32_t ab_off = (uint32_t)(r0 * 64 + 16 * (c0 ^ ((r0 >> 1) & 3)));

  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0 + r0 + j * (NTH >> 2);
    const bool ok = row < M;
    if (ok) aok_mask |= (1u << j);
    asrc[j] = a.xq + (size_t)(ok ? row : 0) * ldx + (size_t)grp * K + 16 * c0;
  }

  // Collapsed B pointers: 1 base ptr + uniform stride for Bf16, 2 base ptrs (w1, w3) for SwiGLU.
  const size_t b_stride = (size_t)(NTH >> 5) * KT * 512;
  const size_t b_tile_off = (size_t)((n_base + r0) >> 3) * KT * 512 + ((n_base + r0) & 7) * 64 + 16 * c0;
  const uint8_t* bsrc0 = (EPI == kEpiSwiglu ? a.seg[0].W : a.seg[si].W) + b_tile_off;
  const uint8_t* bsrc1 = (EPI == kEpiSwiglu ? a.seg[1].W : a.seg[si].W) + b_tile_off;

  // Deduplicated scale pointers: sfa per 16 rows (MI), sfb per 32 rows (NSFB, uniform across warp).
  const uint16_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint16_t*>(a.xs + (size_t)row * lds + (size_t)grp * KB);
  }
  const uint16_t* sfb_p[NSFB];
#pragma unroll
  for (int sb = 0; sb < NSFB; ++sb) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + sb * 32, sg);
    sfb_p[sb] = reinterpret_cast<const uint16_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt);
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_n[sb] = __ldg(sfb_p[sb] + kt);
  };

  // Precomputed ldsm4 relative offsets (constant across K-loop; kb=1 toggles bit 5 via ^ 32u).
  const int ra0 = wm * WM + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int ca0 = lane >> 4;
  const uint32_t la_off0 = (uint32_t)(ra0 * 64 + 16 * (ca0 ^ ((ra0 >> 1) & 3)));
  const uint32_t la_off1 = la_off0 ^ 32u;
  const int rb0 = wn * WN + (lane & 7) + 8 * (lane >> 4);
  const int cb0 = (lane >> 3) & 1;
  const uint32_t lb_off0 = (uint32_t)(SA + rb0 * 64 + 16 * (cb0 ^ ((rb0 >> 1) & 3)));
  const uint32_t lb_off1 = lb_off0 ^ 32u;

  const uint32_t s_base = smem_addr(smem);
  const uint32_t s_end = s_base + STAGES * STG;
  auto load_stage = [&](int kt, uint32_t s0) {
    const size_t ak_off = (size_t)kt * 64;
    const size_t bk_off = (size_t)kt * 512;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      cp_async16(s0 + ab_off + (uint32_t)(j * NTH * 16), asrc[j] + ak_off, (aok_mask >> j) & 1u);
    if constexpr (EPI == kEpiSwiglu) {
      constexpr int BH = BCH / 2;
      const uint8_t* p0 = bsrc0 + bk_off;
      const uint8_t* p1 = bsrc1 + bk_off;
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(s0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(s0 + ab_off + SA + (uint32_t)((BH + j) * NTH * 16), p1 + (size_t)j * b_stride, true);
    } else {
      const uint8_t* p0 = bsrc0 + bk_off;
#pragma unroll
      for (int j = 0; j < BCH; ++j)
        cp_async16(s0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }
  load_sf(0);

  uint32_t s_rd = s_base;
  uint32_t s_wr = s_base + (uint32_t)((STAGES - 1) * STG);
  for (int kt = 0; kt < KT; ++kt) {
    uint32_t sfa_c[MI], sfb_c[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_c[sb] = sfb_n[sb];

    cp_async_wait<STAGES - 2>();
    __syncthreads();

    // Launch kb=0 ldsm4 immediately so LDSM latency overlaps with load_stage cp.async issue.
    const uint32_t pa0 = s_rd + la_off0, pb0 = s_rd + lb_off0;
    const uint32_t pa1 = s_rd + la_off1, pb1 = s_rd + lb_off1;
    uint32_t af[2][4], bfr[NI][2];
    ldsm4(pa0, af[0][0], af[0][1], af[0][2], af[0][3]);
#pragma unroll
    for (int nj = 0; nj < NI / 2; ++nj)
      ldsm4(pb0 + (uint32_t)(nj * 1024), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);

    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, s_wr);
      cp_async_commit();
    }

    // kb = 0: double-buffer af[2][4]; on last mi prefetch kb=1 af[0], bfr pairs, and kt+1 scales.
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int cur = mi & 1, nxt = cur ^ 1;
      if (mi + 1 < MI) {
        ldsm4(pa0 + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
      } else {
        ldsm4(pa1, af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        if (kt + 1 < KT) load_sf(kt + 1);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        mma_e4m3_e4m3_b<0>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[ni][0], bfr[ni][1],
                           sfa_c[mi], sfb_c[ni >> 2]);
        if (mi == MI - 1 && (ni & 1) == 1) {
          const int nj = ni >> 1;
          ldsm4(pb1 + (uint32_t)(nj * 1024), bfr[2 * nj][0], bfr[2 * nj][1], bfr[2 * nj + 1][0], bfr[2 * nj + 1][1]);
        }
      }
    }

    // kb = 1: af[0] and bfr[0..NI-1] already prefetched above.
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
      const int cur = mi & 1, nxt = cur ^ 1;
      if (mi + 1 < MI) {
        ldsm4(pa1 + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni)
        mma_e4m3_e4m3_b<1>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[ni][0], bfr[ni][1],
                           sfa_c[mi], sfb_c[ni >> 2]);
    }

    s_rd += STG;
    if (s_rd == s_end) s_rd = s_base;
    s_wr += STG;
    if (s_wr == s_end) s_wr = s_base;
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    const int ld = sg.ld ? sg.ld : sg.N;
    const uint64_t pol_c = l2_policy(a.pri_c);
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        stg128<true>(sg.y + (size_t)row * ld + n_base + 8 * c8,
                     *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), pol_c);
    }
  } else if constexpr (EPI == kEpiActQuant) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  } else if constexpr (EPI == kEpiActQuantFp4) {
    constexpr int NB = BN / 32;
    static_assert((BM * NB) % (NTH / 4) == 0, "act_quant_fp4 epilogue passes");
    const int sub = lane & 3;
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * sub;
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                         fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      const uint32_t ex = act_scale_byte_fp4(amax);
      const float inv = __uint_as_float((254u - ex) << 23);
      const uint32_t b0 = e2m1x2_pack(v[0] * inv, v[1] * inv);
      const uint32_t b1 = e2m1x2_pack(v[2] * inv, v[3] * inv);
      const uint32_t b2 = e2m1x2_pack(v[4] * inv, v[5] * inv);
      const uint32_t b3 = e2m1x2_pack(v[6] * inv, v[7] * inv);
      if (row < M) {
        *reinterpret_cast<uint32_t*>(a.hq + (size_t)row * (a.n_inter / 2) + (n_base / 2) + 16 * jb + 4 * sub) =
            b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (sub == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)ex;
      }
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

void configure_fp8_swz(GemmArgs& a, int BM, int BN, int ntiles, int epi, int swz_cfg) {
  const int mtiles = (a.M + BM - 1) / BM;
  a.ntiles = ntiles;
  a.mtiles = mtiles;
  a.swz_mode = 0;
  a.swz_grp = 1;
  a.pri_c = 0;
  if (swz_cfg <= 0 || swz_cfg == 6) return;

  const size_t n_total = (epi == kEpiSwiglu) ? (size_t)2 * a.n_inter : (size_t)ntiles * BN;
  const size_t x_bytes = (size_t)a.M * (a.ldx ? a.ldx : a.K);
  const size_t w_bytes = n_total * a.K;
  const size_t y_bytes = (epi == kEpiBf16) ? (size_t)a.M * n_total * 2 : 0;
  const bool use_y_hint = (swz_cfg == 1 || swz_cfg == 3 || swz_cfg == 4 || swz_cfg == 5 || swz_cfg == 7);

  if (use_y_hint && y_bytes >= (16ull << 20)) a.pri_c = 1;  // evict_first on large bf16 Y (>= 16 MiB)
  if (swz_cfg == 7) return;                                 // Y-hint only (no swizzle)
  if (mtiles <= 1 || ntiles <= 1) return;

  size_t b_l2 = 12ull << 20;  // 12 MiB stationary budget (50% of GB10 24 MiB L2)
  if (swz_cfg == 3) b_l2 = 8ull << 20;
  else if (swz_cfg == 5) b_l2 = 6ull << 20;

  const bool force_w = (swz_cfg == 4 || swz_cfg == 5);
  if (!force_w && x_bytes <= w_bytes) {
    const size_t tile_x = (size_t)BM * a.K;
    const int gm_max = std::max(1, (int)(b_l2 / std::max<size_t>(tile_x, 1)));
    const int nstrips = (mtiles + gm_max - 1) / gm_max;
    const int gm = (mtiles + nstrips - 1) / nstrips;
    a.swz_mode = 1;
    a.swz_grp = gm;
  } else {
    const size_t tile_w = (size_t)BN * a.K;
    const int gn_max = std::max(1, (int)(b_l2 / std::max<size_t>(tile_w, 1)));
    const int nstrips = (ntiles + gn_max - 1) / gn_max;
    const int gn = (ntiles + nstrips - 1) / nstrips;
    a.swz_mode = 2;
    a.swz_grp = gn;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 2>
void launch_gemm_fp8_opt(GemmArgs a, int ntiles, int swz_cfg, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 64, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) {
    set_smem(k_gemm_fp8_opt<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, smem);
    if constexpr (MIN_CTA >= 3 || (size_t)STAGES * (BM + BN) * 64 > 64 * 1024) {
      CUDA_CHECK(cudaFuncSetAttribute(k_gemm_fp8_opt<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>,
                                      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    }
    attr = true;
  }
  configure_fp8_swz(a, BM, BN, ntiles, EPI, swz_cfg);
  const dim3 grid = a.swz_mode ? dim3(ntiles * a.mtiles) : dim3(ntiles, a.mtiles);
  launch_pdl(k_gemm_fp8_opt<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}

// Half-barrier deep-pipeline K_STAGE=128 FP8 GEMM (DSGB10_PF_FP8_TILE=11 / 14):
// - BM=128, BN=128, K_STAGE=128 (2x K=64 sub-tiles), STAGES=3 -> 98,304 B (96 KiB, 1 CTA/SM, <=255 regs, STACK:0)
// - Cuts BAR.SYNC count in HALF (64 QMMAs/BAR vs 32) -> directly crushes 17.35% stalled_barrier!
// - 2x wider K burst in flight (256 K-elements ahead) -> directly crushes 23.83% stalled_long_scoreboard!
// - 1x LDG.E.U32 loads all 4 k32 scales (kb=0..3) at once via hardware byte_id<0..3> (half scale loads!)
// - Double-buffered af[2][4] AND bfr[2][NI][2] -> ldsm4 100% hidden behind QMMAs (crushes 15.25% stalled_wait!)
// - Plain cp_async16 (0 odd desc[UR]), exact K-order accumulation -> 100% 0-bit exact!
template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 1>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm_fp8_k128(GemmArgs a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int NSFB = WN >= 32 ? WN / 32 : 1;
  constexpr int SA = BM * 64, SB = BN * 64, SUB = SA + SB, STG = 2 * SUB;
  constexpr int ACH = BM * 4 / NTH, BCH = BN * 4 / NTH;
  static_assert(NI % 2 == 0 && MI >= 2 && MI % 2 == 0 && STAGES >= 3, "k128 tile shape");
  static_assert(ACH * NTH == BM * 4 && BCH * NTH == BN * 4 && (NTH % 32) == 0, "k128 cp.async shape");
  static_assert(WN % 32 == 0, "k128 sfb 32-row alignment");
  static_assert(EPI != kEpiSwiglu || (BCH % 2 == 0 && (BCH / 2) * (NTH / 4) == BN / 2 && (NTH / 4) <= BN / 2),
                "k128 swiglu bch");
  static_assert(STAGES * STG <= 101376, "fits GB10 99 KiB dynamic SMEM");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT64 = K / 64, KT128 = K / 128, KB = K / 32;

  int mt, nt;
  if (a.swz_mode == 1) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.ntiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int m_start = strip * G;
    const int gm = min(G, a.mtiles - m_start);
    const int n_idx = rem / gm;
    const int m_off = rem - n_idx * gm;
    mt = m_start + m_off;
    nt = (strip & 1) ? (a.ntiles - 1 - n_idx) : n_idx;
  } else if (a.swz_mode == 2) {
    const int bid = blockIdx.x;
    const int G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas;
    const int rem = bid - strip * strip_ctas;
    const int n_start = strip * G;
    const int gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn;
    const int n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else {
    nt = blockIdx.x;
    mt = blockIdx.y;
  }
  const int m0 = mt * BM;
  int si = 0;
  if constexpr (EPI == kEpiBf16) {
    while (si + 1 < a.nseg && nt >= a.tile0[si + 1]) ++si;
  }
  const int n_base = EPI == kEpiSwiglu ? nt * (BN / 2) : (nt - a.tile0[si]) * BN;
  auto wrow = [&](int r, const Fp8Seg*& sg) {
    if constexpr (EPI == kEpiSwiglu) {
      sg = &a.seg[r >= BN / 2];
      return n_base + (r >= BN / 2 ? r - BN / 2 : r);
    } else {
      sg = &a.seg[si];
      return n_base + r;
    }
  };

  const int r0 = tid >> 2, c0 = tid & 3;
  const uint32_t ab_off = (uint32_t)(r0 * 64 + 16 * (c0 ^ ((r0 >> 1) & 3)));

  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0 + r0 + j * (NTH >> 2);
    const bool ok = row < M;
    if (ok) aok_mask |= (1u << j);
    asrc[j] = a.xq + (size_t)(ok ? row : 0) * K + 16 * c0;
  }

  const size_t b_stride = (size_t)(NTH >> 5) * KT64 * 512;
  const size_t b_tile_off = (size_t)((n_base + r0) >> 3) * KT64 * 512 + ((n_base + r0) & 7) * 64 + 16 * c0;
  const uint8_t* bsrc0 = (EPI == kEpiSwiglu ? a.seg[0].W : a.seg[si].W) + b_tile_off;
  const uint8_t* bsrc1 = (EPI == kEpiSwiglu ? a.seg[1].W : a.seg[si].W) + b_tile_off;

  // 4-byte aligned uint32_t scale pointers (loads all 4 k32 scales for K_STAGE=128 in 1 LDG.E.U32!)
  const uint32_t* sfa_p[MI];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int row = min(m0 + wm * WM + mi * 16 + g + 8 * (lane & 1), M - 1);
    sfa_p[mi] = reinterpret_cast<const uint32_t*>(a.xs + (size_t)row * KB);
  }
  const uint32_t* sfb_p[NSFB];
#pragma unroll
  for (int sb = 0; sb < NSFB; ++sb) {
    const Fp8Seg* sg;
    const int n = wrow(wn * WN + sb * 32, sg);
    sfb_p[sb] = reinterpret_cast<const uint32_t*>(sg->S + (size_t)(n >> 5) * KB);
  }
  uint32_t sfa_n[MI], sfb_n[NSFB];
  auto load_sf = [&](int kt128) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_n[mi] = __ldg(sfa_p[mi] + kt128);
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_n[sb] = __ldg(sfb_p[sb] + kt128);
  };

  const int ra0 = wm * WM + (lane & 7) + 8 * ((lane >> 3) & 1);
  const int ca0 = lane >> 4;
  const uint32_t la_off0 = (uint32_t)(ra0 * 64 + 16 * (ca0 ^ ((ra0 >> 1) & 3)));
  const uint32_t la_off1 = la_off0 ^ 32u;
  const int rb0 = wn * WN + (lane & 7) + 8 * (lane >> 4);
  const int cb0 = (lane >> 3) & 1;
  const uint32_t lb_off0 = (uint32_t)(SA + rb0 * 64 + 16 * (cb0 ^ ((rb0 >> 1) & 3)));
  const uint32_t lb_off1 = lb_off0 ^ 32u;

  const uint32_t s_base = smem_addr(smem);
  const uint32_t s_end = s_base + STAGES * STG;
  auto load_sub = [&](int kt64, uint32_t sub0) {
    const size_t ak_off = (size_t)kt64 * 64;
    const size_t bk_off = (size_t)kt64 * 512;
#pragma unroll
    for (int j = 0; j < ACH; ++j)
      cp_async16(sub0 + ab_off + (uint32_t)(j * NTH * 16), asrc[j] + ak_off, (aok_mask >> j) & 1u);
    if constexpr (EPI == kEpiSwiglu) {
      constexpr int BH = BCH / 2;
      const uint8_t* p0 = bsrc0 + bk_off;
      const uint8_t* p1 = bsrc1 + bk_off;
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(sub0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
#pragma unroll
      for (int j = 0; j < BH; ++j)
        cp_async16(sub0 + ab_off + SA + (uint32_t)((BH + j) * NTH * 16), p1 + (size_t)j * b_stride, true);
    } else {
      const uint8_t* p0 = bsrc0 + bk_off;
#pragma unroll
      for (int j = 0; j < BCH; ++j)
        cp_async16(sub0 + ab_off + SA + (uint32_t)(j * NTH * 16), p0 + (size_t)j * b_stride, true);
    }
  };
  auto load_stage = [&](int kt128, uint32_t s0) {
    load_sub(2 * kt128, s0);
    load_sub(2 * kt128 + 1, s0 + SUB);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT128) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }
  load_sf(0);

  uint32_t s_rd = s_base;
  uint32_t s_wr = s_base + (uint32_t)((STAGES - 1) * STG);
  for (int kt = 0; kt < KT128; ++kt) {
    uint32_t sfa_c[MI], sfb_c[NSFB];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) sfa_c[mi] = sfa_n[mi];
#pragma unroll
    for (int sb = 0; sb < NSFB; ++sb) sfb_c[sb] = sfb_n[sb];

    cp_async_wait<STAGES - 2>();
    __syncthreads();

    const uint32_t pa[4] = {s_rd + la_off0, s_rd + la_off1, s_rd + SUB + la_off0, s_rd + SUB + la_off1};
    const uint32_t pb[4] = {s_rd + lb_off0, s_rd + lb_off1, s_rd + SUB + lb_off0, s_rd + SUB + lb_off1};
    uint32_t af[2][4], bfr[2][NI][2];

    // Launch kb=0 ldsm4 immediately so LDSM latency overlaps with K=128 cp.async stage issue!
    ldsm4(pa[0], af[0][0], af[0][1], af[0][2], af[0][3]);
#pragma unroll
    for (int nj = 0; nj < NI / 2; ++nj)
      ldsm4(pb[0] + (uint32_t)(nj * 1024), bfr[0][2 * nj][0], bfr[0][2 * nj][1], bfr[0][2 * nj + 1][0],
            bfr[0][2 * nj + 1][1]);

    {
      const int nk = kt + STAGES - 1;
      if (nk < KT128) load_stage(nk, s_wr);
      cp_async_commit();
    }

    auto run_kb = [&](auto kb_ic) {
      constexpr int KB_I = kb_ic.value;
      constexpr int BC = KB_I & 1;
      constexpr int BN_I = BC ^ 1;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int cur = mi & 1, nxt = cur ^ 1;
        if (mi == 0 && KB_I + 1 < 4) {
#pragma unroll
          for (int nj = 0; nj < NI / 2; ++nj)
            ldsm4(pb[KB_I + 1] + (uint32_t)(nj * 1024), bfr[BN_I][2 * nj][0], bfr[BN_I][2 * nj][1],
                  bfr[BN_I][2 * nj + 1][0], bfr[BN_I][2 * nj + 1][1]);
        }
        if (mi + 1 < MI) {
          ldsm4(pa[KB_I] + (uint32_t)((mi + 1) * 1024), af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        } else if (KB_I + 1 < 4) {
          ldsm4(pa[KB_I + 1], af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3]);
        }
        if constexpr (KB_I == 2) {
          if (mi == 0 && kt + 1 < KT128) load_sf(kt + 1);
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
          mma_e4m3_e4m3_b<KB_I>(acc[mi][ni], af[cur][0], af[cur][1], af[cur][2], af[cur][3], bfr[BC][ni][0],
                                bfr[BC][ni][1], sfa_c[mi], sfb_c[ni >> 2]);
      }
    };

    run_kb(std::integral_constant<int, 0>{});
    run_kb(std::integral_constant<int, 1>{});
    run_kb(std::integral_constant<int, 2>{});
    run_kb(std::integral_constant<int, 3>{});

    s_rd += STG;
    if (s_rd == s_end) s_rd = s_base;
    s_wr += STG;
    if (s_wr == s_end) s_wr = s_base;
  }
  cp_async_wait<0>();
  __syncthreads();

  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if constexpr (EPI == kEpiBf16) {
    const Fp8Seg& sg = a.seg[si];
    const int ld = sg.ld ? sg.ld : sg.N;
    const uint64_t pol_c = l2_policy(a.pri_c);
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        stg128<true>(sg.y + (size_t)row * ld + n_base + 8 * c8,
                     *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]), pol_c);
    }
  } else {
    constexpr int NB = BN / 64;
    static_assert((BM * NB) % (NTH / 4) == 0, "k128 epilogue passes");
    for (int u0 = 0; u0 < BM * NB; u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / NB, jb = u % NB, row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float gt[8], up[8], h[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), gt);
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + BN / 2 + c]), up);
#pragma unroll
      for (int i = 0; i < 8; ++i) h[i] = __bfloat162float(__float2bfloat16_rn(swiglu(gt[i], up[i])));
      uint32_t e;
      const uint2 qv = quant8(h, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.hq + (size_t)row * a.n_inter + n_base + c) = qv;
        if ((lane & 3) == 0) a.hs[(size_t)row * (a.n_inter / 32) + n_base / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, int EPI, int MIN_CTA = 1>
void launch_gemm_fp8_k128(GemmArgs a, int ntiles, int swz_cfg, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  const size_t smem = std::max<size_t>((size_t)STAGES * (BM + BN) * 128, (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) {
    set_smem(k_gemm_fp8_k128<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, smem);
    CUDA_CHECK(cudaFuncSetAttribute(k_gemm_fp8_k128<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    attr = true;
  }
  configure_fp8_swz(a, BM, BN, ntiles, EPI, swz_cfg);
  const dim3 grid = a.swz_mode ? dim3(ntiles * a.mtiles) : dim3(ntiles, a.mtiles);
  launch_pdl(k_gemm_fp8_k128<BM, BN, WM, WN, STAGES, EPI, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}



// =============================================================================================
// bf16 GEMM: A bf16 [M][lda] (block-diagonal: the CTA's rows' group selects a K-wide slice), B bf16
// (L2 layout) or FP8 widened to bf16 (L1 layout, [N/32][K/32] scales). Stages of 64 k. Each lane
// owns k = 8t..8t+7 of every 32 (lds.128 of A, of bf16 B, lds.64 of FP8 B); the k order inside the
// two MMAs that cover them is permuted alike for A and B.
struct G16Args {
  const __nv_bfloat16* x;
  int lda, M, K;  // K: per group
  const uint8_t *W, *S;
  int N, group_rows;
  float* yf;          // fp32 out [M][N], or
  __nv_bfloat16* yb;  // bf16 out [M][N] and/or
  uint8_t *q, *qs;    // act_quant(bf16 out)
  // gemm_bf16_rows_p: row-major bf16 weights, rows n < N0 of W (row stride ldw elements) into yf [M][N0],
  // the rest from W1 into yf1 [M][N - N0]; rnd rounds the fp32 outputs to bf16 values
  int ldw = 0, N0 = 0;
  const uint8_t* W1 = nullptr;
  float* yf1 = nullptr;
  bool rnd = false;
  bool swap_xy = false;
  int split_q = 0, split_off = 0, split_h = 0, M_total = 0;
  int ntiles = 0, mtiles = 0, swz_mode = 0, swz_grp = 0;
};

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__device__ __forceinline__ void k_gemm16_body(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  const int m0 = (a.swap_xy ? blockIdx.x : blockIdx.y) * BM;
  const int n0 = (a.swap_xy ? blockIdx.y : blockIdx.x) * BN;
  const int xoff = (n0 / a.group_rows) * K;

  const uint8_t* asrc[ACH];
  uint32_t adst[ACH];
  bool aok[ACH];
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int i = tid + j * NTH, r = i >> 3, c = i & 7, row = m0 + r;
    aok[j] = row < M;
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(aok[j] ? row : 0) * a.lda + xoff + 8 * c);
    adst[j] = r * 128 + 16 * (c ^ ((r & 1) << 2));
  }
  const uint8_t* bsrc[BCH];
  uint32_t bdst[BCH];
#pragma unroll
  for (int j = 0; j < BCH; ++j) {
    const int i = tid + j * NTH;
    if constexpr (WIDEN) {
      const int r = i >> 2, c = i & 3, n = n0 + r;
      bsrc[j] = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * c;
      bdst[j] = SA + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1);
    } else {
      const int r = i >> 3, c = i & 7, n = n0 + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0 < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }
  const uint8_t* sfb_p[NI];
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sfb_p[ni] = WIDEN ? a.S + (size_t)((n0 + wn * WN + ni * 8) >> 5) * (K / 32) : nullptr;
  uint32_t sb_n[NI];  // both scale bytes of the next stage (K / 32 is even)
#pragma unroll
  for (int ni = 0; ni < NI; ++ni) sb_n[ni] = WIDEN ? __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni])) : 0;
  const uint32_t s_base = smem_addr(smem);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_stage = [&](int kt, int buf) {
    const uint32_t s0 = s_base + buf * STG;
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst[j], asrc[j] + kt * 128, aok[j]);
#pragma unroll
    for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, nk % STAGES);
      cp_async_commit();
    }
    uint32_t sb[2][NI];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) sb[0][ni] = sb_n[ni] & 0xFF, sb[1][ni] = sb_n[ni] >> 8;
      if (kt + 1 < KT)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) sb_n[ni] = __ldg(reinterpret_cast<const uint16_t*>(sfb_p[ni]) + kt + 1);
    }
    const uint8_t* sa0 = smem + (kt % STAGES) * STG;
    const uint8_t* sb0 = sa0 + SA;
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[MI][NI][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      uint4 xa[MI], xb[MI];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r = wm * WM + mi * 16 + g;
        const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
        xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
        xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = wn * WN + ni * 8 + g;
        uint32_t w[4];
        if constexpr (WIDEN) {
          const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
          widen8(u, sb[q][ni], w);
        } else {
          const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
          w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          float* d = PART ? part[mi][ni] : acc[mi][ni];
          mma_bf16(d, xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
          mma_bf16(d, xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
  }
  cp_async_wait<0>();

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32) k_gemm16(G16Args a) {
  k_gemm16_body<BM, BN, WM, WN, STAGES, WIDEN>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, 1) k_gemm16_1cta(G16Args a) {
  k_gemm16_body<BM, BN, WM, WN, STAGES, WIDEN>(a);
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN>
void launch_gemm16(const G16Args& a_in, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a_in.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  constexpr bool use_1cta = (BM == 128 && BN == 32 && !WIDEN);
  if constexpr (use_1cta) {
    if (!attr) set_smem(k_gemm16_1cta<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;
  } else {
    if (!attr) set_smem(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, smem), attr = true;
  }
  G16Args a = a_in;
  const int mtiles = (a.M + BM - 1) / BM, ntiles = a.N / BN;
  // For block-diagonal wo_a (group_rows < N) or large W > L2, sweeping M-tiles inner keeps each
  // group's A slice + W slice resident in L2 (21 MB < 24 MB L2) instead of thrashing across groups.
  const size_t w_bytes = (size_t)a.N * a.K * (WIDEN ? 1 : 2);
  a.swap_xy = (w_bytes > (12ull << 20)) && (a.N > a.M);
  const dim3 grid = a.swap_xy ? dim3(mtiles, ntiles) : dim3(ntiles, mtiles);
  if constexpr (use_1cta)
    launch_pdl(k_gemm16_1cta<BM, BN, WM, WN, STAGES, WIDEN>, grid, dim3(NTH), smem, st, true, a);
  else
    launch_pdl(k_gemm16<BM, BN, WM, WN, STAGES, WIDEN>, grid, dim3(NTH), smem, st, true, a);
}

__device__ __forceinline__ void g16_tile_coords(const G16Args& a, int& mt, int& nt) {
  if (a.swz_mode == 1) {
    // Group-first serpentine N within each group: finishes group 0 (4 MiB W) before group 1
    const int bid = blockIdx.x, G = a.swz_grp;
    const int grp_ctas = G * a.mtiles;
    const int grp = bid / grp_ctas, rem = bid - grp * grp_ctas;
    mt = rem / G;
    const int c = rem - mt * G;
    nt = grp * G + ((mt & 1) ? (G - 1 - c) : c);
  } else if (a.swz_mode == 2) {
    // Group-first 2D horizontal strip (GM=4 M-tiles x ng N-tiles) with serpentine N across strips
    const int bid = blockIdx.x, ng = a.swz_grp;
    const int grp_ctas = ng * a.mtiles;
    const int grp = bid / grp_ctas, grem = bid - grp * grp_ctas;
    constexpr int GM = 4;
    const int strip_ctas = GM * ng;
    const int strip = grem / strip_ctas, srem = grem - strip * strip_ctas;
    const int m_start = strip * GM, gm = min(GM, a.mtiles - m_start);
    const int n_idx = srem / gm, m_off = srem - n_idx * gm;
    mt = m_start + m_off;
    nt = grp * ng + ((strip & 1) ? (ng - 1 - n_idx) : n_idx);
  } else if (a.swz_mode == 3) {
    // W-stationary vertical strips of G N-tiles (G=4 inside each group) with serpentine M across strips
    const int bid = blockIdx.x, G = a.swz_grp;
    const int strip_ctas = G * a.mtiles;
    const int strip = bid / strip_ctas, rem = bid - strip * strip_ctas;
    const int n_start = strip * G, gn = min(G, a.ntiles - n_start);
    const int m_idx = rem / gn, n_off = rem - m_idx * gn;
    nt = n_start + n_off;
    mt = (strip & 1) ? (a.mtiles - 1 - m_idx) : m_idx;
  } else if (a.swz_mode == 4) {
    // Group-first A-stationary horizontal strip (GM=8 M-tiles x ng N-tiles), nt inner, serpentine N across strips
    const int bid = blockIdx.x, ng = a.swz_grp;
    const int grp_ctas = ng * a.mtiles;
    const int grp = bid / grp_ctas, grem = bid - grp * grp_ctas;
    constexpr int GM = 8;
    const int strip_ctas = GM * ng;
    const int strip = grem / strip_ctas, srem = grem - strip * strip_ctas;
    const int m_start = strip * GM;
    const int m_off = srem / ng, n_idx = srem - m_off * ng;
    mt = m_start + m_off;
    nt = grp * ng + ((strip & 1) ? (ng - 1 - n_idx) : n_idx);
  } else {
    nt = blockIdx.x;
    mt = blockIdx.y;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN, int MIN_CTA = 1>
__global__ void __launch_bounds__(BM / WM * (BN / WN) * 32, MIN_CTA) k_gemm16_pf(G16Args a) {
  constexpr int NWM = BM / WM, NWN = BN / WN, NTH = NWM * NWN * 32;
  constexpr int MI = WM / 16, NI = WN / 8;
  constexpr int NSB = (NI + 3) / 4;  // 1 ue8m0 scale covers 32 N-rows = 4 consecutive ni values
  constexpr int RB = WIDEN ? 64 : 128;  // B bytes per row and stage
  constexpr bool PART = !WIDEN;
  constexpr int SA = BM * 128, SB = BN * RB, STG = SA + SB;
  constexpr int ACH = BM * 8 / NTH, BCH = BN * (RB / 16) / NTH;
  static_assert(ACH * NTH == BM * 8 && BCH * NTH == BN * (RB / 16), "tile shape");
  static_assert(!WIDEN || (BN % 32 == 0 && (WN % 32 == 0 || WN == 16)), "scale block alignment");
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp % NWM, wn = warp / NWM;
  const int M = a.M, K = a.K, KT = K / 64;
  int m0_s, n0_s;
  {
    int mt, nt;
    g16_tile_coords(a, mt, nt);
    m0_s = mt * BM;
    n0_s = nt * BN;
  }
  const int xoff = (n0_s / a.group_rows) * K;

  // NTH/8 is a multiple of 4 (even) -> (r & 1) is invariant across j, so adst[j] = adst0 + j * (NTH * 16).
  const int ar0 = tid >> 3, ac0 = tid & 7;
  const uint32_t adst0 = ar0 * 128 + 16 * (ac0 ^ ((ar0 & 1) << 2));
  const uint8_t* asrc[ACH];
  uint32_t aok_mask = 0;
#pragma unroll
  for (int j = 0; j < ACH; ++j) {
    const int row = m0_s + ar0 + j * (NTH >> 3);
    const int srow = a.split_q > 0 ? ((row / a.split_h) * a.split_q + a.split_off + (row % a.split_h)) : row;
    const bool ok = row < M && (a.split_q == 0 || srow < a.M_total);
    if (ok) aok_mask |= (1u << j);
    asrc[j] = reinterpret_cast<const uint8_t*>(a.x + (size_t)(ok ? srow : 0) * a.lda + xoff + 8 * ac0);
  }

  // For WIDEN, NTH/4 is a multiple of 8 -> ((r>>1)&1) and (n&7) are invariant across j (1 ptr + 1 dst reg!).
  const uint8_t* bsrc_w = nullptr;
  uint32_t bdst_w0 = 0;
  const size_t b_jstep = WIDEN ? (size_t)(NTH >> 5) * KT * 512 : 0;
  const uint8_t* bsrc[WIDEN ? 1 : BCH];
  uint32_t bdst[WIDEN ? 1 : BCH];
  if constexpr (WIDEN) {
    const int br0 = tid >> 2, bc0 = tid & 3, n = n0_s + br0;
    bsrc_w = a.W + (size_t)(n >> 3) * KT * 512 + (n & 7) * 64 + 16 * bc0;
    bdst_w0 = SA + br0 * 64 + 32 * ((bc0 >> 1) ^ ((br0 >> 1) & 1)) + 16 * (bc0 & 1);
  } else {
#pragma unroll
    for (int j = 0; j < BCH; ++j) {
      const int i = tid + j * NTH;
      const int r = i >> 3, c = i & 7, n = n0_s + r;
      if (a.ldw)  // row-major: the stage's 128 bytes of row n are contiguous
        bsrc[j] = (n0_s < a.N0 ? a.W + (size_t)n * a.ldw * 2 : a.W1 + (size_t)(n - a.N0) * a.ldw * 2) + 16 * c;
      else
        bsrc[j] = a.W + (size_t)(n >> 3) * (2 * KT) * 512 + (n & 7) * 64 + (c >> 2) * 512 + 16 * (c & 3);
      bdst[j] = SA + r * 128 + 16 * (c ^ ((r & 1) << 2));
    }
  }

  const uint16_t* sfb_p[NSB];
  uint32_t sb_n[NSB];  // both scale bytes of the next stage (K / 32 is even), deduplicated 4x (1 per 32 N-rows)
  if constexpr (WIDEN) {
#pragma unroll
    for (int ns = 0; ns < NSB; ++ns) {
      sfb_p[ns] = reinterpret_cast<const uint16_t*>(a.S + (size_t)((n0_s + wn * WN + ns * 32) >> 5) * (K / 32));
      sb_n[ns] = __ldg(sfb_p[ns]);
    }
  }
  const uint32_t s_base = smem_addr(smem);
  constexpr uint32_t kRingBytes = (uint32_t)(STAGES * STG);
  const size_t bstep = WIDEN ? 512 : a.ldw ? 128 : 1024;  // B bytes per stage along a row's source
  auto load_stage = [&](int kt, uint32_t s0) {
#pragma unroll
    for (int j = 0; j < ACH; ++j) cp_async16(s0 + adst0 + j * (NTH * 16), asrc[j] + kt * 128, (aok_mask >> j) & 1u);
    if constexpr (WIDEN) {
#pragma unroll
      for (int j = 0; j < BCH; ++j)
        cp_async16(s0 + bdst_w0 + j * (NTH * 16), bsrc_w + (size_t)j * b_jstep + (size_t)kt * 512, true);
    } else {
#pragma unroll
      for (int j = 0; j < BCH; ++j) cp_async16(s0 + bdst[j], bsrc[j] + (size_t)kt * bstep, true);
    }
  };

  float acc[MI][NI][4];
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.f;

  pdl_launch_dependents();
  pdl_wait();
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s_base + (uint32_t)(s * STG));
    cp_async_commit();
  }
  uint32_t rd_off = 0, wr_off = (uint32_t)((STAGES - 1) * STG);
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    const uint8_t* sa0 = smem + rd_off;
    const uint8_t* sb0 = sa0 + SA;
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_stage(nk, s_base + wr_off);
      cp_async_commit();
    }
    uint32_t sb_cur[NSB];
    if constexpr (WIDEN) {
#pragma unroll
      for (int ns = 0; ns < NSB; ++ns) sb_cur[ns] = sb_n[ns];
      if (kt + 1 < KT)
#pragma unroll
        for (int ns = 0; ns < NSB; ++ns) sb_n[ns] = __ldg(sfb_p[ns] + kt + 1);
    }
    // fp32 outputs (the gate's logits): a stage's 4 MMAs per output sum into a fresh accumulator
    // that is then added with an fp32 add. One chain of tensor-core accumulations over K = 5120
    // loses ~1e-5 relative (torch: ~2e-7); per-stage partials keep it at fp32 rounding level.
    // bf16 outputs (wo_a) do not need it.
    float part[PART ? MI : 1][PART ? NI : 1][4];
    if constexpr (PART) {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) part[mi][ni][0] = part[mi][ni][1] = part[mi][ni][2] = part[mi][ni][3] = 0.f;
    }
    // Pick whichever fragment-holding order uses fewer registers (4*NI+8 vs 8*MI+4) — 0-bit identical.
    constexpr bool B_OUTER = (4 * NI + 8 < 8 * MI + 4);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      __nv_bfloat162 fb[NSB];
      if constexpr (WIDEN) {
#pragma unroll
        for (int ns = 0; ns < NSB; ++ns) fb[ns] = widen_scale(q == 0 ? (sb_cur[ns] & 0xFFu) : (sb_cur[ns] >> 8));
      }
      if constexpr (B_OUTER) {
        uint32_t w[NI][4];
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int r = wn * WN + ni * 8 + g;
          if constexpr (WIDEN) {
            const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
            widen8_f(u, fb[ni >> 2], w[ni]);
          } else {
            const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
            w[ni][0] = v.x, w[ni][1] = v.y, w[ni][2] = v.z, w[ni][3] = v.w;
          }
        }
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + g;
          const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
          const uint4 xa = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
          const uint4 xb = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
#pragma unroll
          for (int ni = 0; ni < NI; ++ni) {
            if constexpr (PART) {
              mma_bf16(part[mi][ni], xa.x, xb.x, xa.y, xb.y, w[ni][0], w[ni][1]);
              mma_bf16(part[mi][ni], xa.z, xb.z, xa.w, xb.w, w[ni][2], w[ni][3]);
            } else {
              mma_bf16(acc[mi][ni], xa.x, xb.x, xa.y, xb.y, w[ni][0], w[ni][1]);
              mma_bf16(acc[mi][ni], xa.z, xb.z, xa.w, xb.w, w[ni][2], w[ni][3]);
            }
          }
        }
      } else {
        uint4 xa[MI], xb[MI];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
          const int r = wm * WM + mi * 16 + g;
          const int off = 16 * ((4 * q + t) ^ ((r & 1) << 2));
          xa[mi] = *reinterpret_cast<const uint4*>(sa0 + r * 128 + off);
          xb[mi] = *reinterpret_cast<const uint4*>(sa0 + (r + 8) * 128 + off);
        }
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          const int r = wn * WN + ni * 8 + g;
          uint32_t w[4];
          if constexpr (WIDEN) {
            const uint2 u = *reinterpret_cast<const uint2*>(sb0 + r * 64 + 32 * (q ^ ((r >> 1) & 1)) + 8 * t);
            widen8_f(u, fb[ni >> 2], w);
          } else {
            const uint4 v = *reinterpret_cast<const uint4*>(sb0 + r * 128 + 16 * ((4 * q + t) ^ ((r & 1) << 2)));
            w[0] = v.x, w[1] = v.y, w[2] = v.z, w[3] = v.w;
          }
#pragma unroll
          for (int mi = 0; mi < MI; ++mi) {
            if constexpr (PART) {
              mma_bf16(part[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
              mma_bf16(part[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
            } else {
              mma_bf16(acc[mi][ni], xa[mi].x, xb[mi].x, xa[mi].y, xb[mi].y, w[0], w[1]);
              mma_bf16(acc[mi][ni], xa[mi].z, xb[mi].z, xa[mi].w, xb[mi].w, w[2], w[3]);
            }
          }
        }
      }
    }
    if constexpr (PART)
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[mi][ni][j] += part[mi][ni][j];
    rd_off += (uint32_t)STG;
    if (rd_off == kRingBytes) rd_off = 0;
    wr_off += (uint32_t)STG;
    if (wr_off == kRingBytes) wr_off = 0;
  }
  cp_async_wait<0>();
  int mt_e, nt_e;
  g16_tile_coords(a, mt_e, nt_e);
  const int m0 = mt_e * BM, n0 = nt_e * BN;

  if (a.yf) {
    float* yf = a.yf;
    int ldy = a.N, cb = 0;
    if (a.ldw) {
      ldy = n0 < a.N0 ? a.N0 : a.N - a.N0;
      if (n0 >= a.N0) yf = a.yf1, cb = a.N0;
    }
    auto out = [&](float v) { return a.rnd ? __bfloat162float(__float2bfloat16_rn(v)) : v; };
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const int r = m0 + wm * WM + mi * 16 + g, c = n0 + wn * WN + ni * 8 + 2 * t - cb;
        if (r < M)
          *reinterpret_cast<float2*>(yf + (size_t)r * ldy + c) = make_float2(out(acc[mi][ni][0]), out(acc[mi][ni][1]));
        if (r + 8 < M)
          *reinterpret_cast<float2*>(yf + (size_t)(r + 8) * ldy + c) =
              make_float2(out(acc[mi][ni][2]), out(acc[mi][ni][3]));
      }
    return;
  }
  __syncthreads();
  constexpr int LDC = BN + 8;
  __nv_bfloat16* sC = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int r = wm * WM + mi * 16 + g, c = wn * WN + ni * 8 + 2 * t;
      *reinterpret_cast<uint32_t*>(&sC[r * LDC + c]) = pack_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
      *reinterpret_cast<uint32_t*>(&sC[(r + 8) * LDC + c]) = pack_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
    }
  __syncthreads();
  if (a.yb)
    for (int i = tid; i < BM * (BN / 8); i += NTH) {
      const int r = i / (BN / 8), c8 = i % (BN / 8), row = m0 + r;
      if (row < M)
        *reinterpret_cast<uint4*>(a.yb + (size_t)row * a.N + n0 + 8 * c8) =
            *reinterpret_cast<const uint4*>(&sC[r * LDC + 8 * c8]);
    }
  if constexpr (BN >= 32) if (a.q) {  // act_quant per 32 of the bf16 values, 8 values per lane (launch_gemm16:
                                      // none below 32 columns)
    static_assert((BM * (BN / 32)) % (NTH / 4) == 0, "epilogue passes");
    for (int u0 = 0; u0 < BM * (BN / 32); u0 += NTH / 4) {
      const int u = u0 + tid / 4, r = u / (BN / 32), jb = u % (BN / 32), row = m0 + r, c = 32 * jb + 8 * (lane & 3);
      float v[8];
      bf16x8(*reinterpret_cast<const uint4*>(&sC[r * LDC + c]), v);
      uint32_t e;
      const uint2 qv = quant8(v, e);
      if (row < M) {
        *reinterpret_cast<uint2*>(a.q + (size_t)row * a.N + n0 + c) = qv;
        if ((lane & 3) == 0) a.qs[(size_t)row * (a.N / 32) + n0 / 32 + jb] = (uint8_t)e;
      }
    }
  }
}

static int woa_swz_env() {
  static int v = -1;
  if (v < 0) {
    const char* e = std::getenv("DSGB10_PF_WOA_SWZ");
    v = (e && *e) ? std::atoi(e) : 0;
  }
  return v;
}

static void configure_woa_swz_pf(G16Args& a, int BM, int BN, bool widen) {
  const int ntiles = a.N / BN, mtiles = (a.M + BM - 1) / BM;
  const int req_swz = a.swz_mode;
  a.ntiles = ntiles;
  a.mtiles = mtiles;
  a.swz_mode = 0;
  a.swz_grp = 1;
  if (!widen) {
    if (req_swz == 4 && a.group_rows % BN == 0 && mtiles > 1 && ntiles > 1) {
      a.swz_mode = 4;
      a.swz_grp = a.group_rows / BN;
    }
    return;
  }
  const int swz = woa_swz_env();
  if ((swz >= 1 && swz <= 4) && a.group_rows % BN == 0 && mtiles > 1 && ntiles > 1) {
    const int gg = a.group_rows / BN;
    a.swz_mode = swz;
    a.swz_grp = (swz == 3 && gg >= 4 && gg % 4 == 0) ? 4 : gg;
  }
}

template <int BM, int BN, int WM, int WN, int STAGES, bool WIDEN, int MIN_CTA = 1>
void launch_gemm16_pf(G16Args a, cudaStream_t st) {
  constexpr int NTH = BM / WM * (BN / WN) * 32;
  if (BN < 32 && a.q) die("launch_gemm16: act_quant needs 32 columns a tile (BN=%d)", BN);
  const size_t smem =
      std::max<size_t>((size_t)STAGES * (BM * 128 + BN * (WIDEN ? 64 : 128)), (size_t)BM * (BN + 8) * 2);
  static bool attr = false;
  if (!attr) set_smem(k_gemm16_pf<BM, BN, WM, WN, STAGES, WIDEN, MIN_CTA>, smem), attr = true;
  configure_woa_swz_pf(a, BM, BN, WIDEN);
  const dim3 grid = a.swz_mode ? dim3(a.ntiles * a.mtiles) : dim3(a.ntiles, a.mtiles);
  launch_pdl(k_gemm16_pf<BM, BN, WM, WN, STAGES, WIDEN, MIN_CTA>, grid, dim3(NTH), smem, st, true, a);
}

// Four bf16 partials summed in fp32 in order, rounded once (comm's sum8_bf16 and reduce16).
__global__ void k_sum4_bf16(const uint4* __restrict__ part, size_t slot16, size_t n16, uint4* __restrict__ out) {
  pdl_launch_dependents();
  pdl_wait();
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16; i += (size_t)gridDim.x * blockDim.x) {
    float s[8], f[8];
    bf16x8(part[i], s);
#pragma unroll
    for (int k = 1; k < 4; ++k) {
      bf16x8(part[k * slot16 + i], f);
#pragma unroll
      for (int j = 0; j < 8; ++j) s[j] += f[j];
    }
    out[i] = make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]), pack_bf16x2(s[4], s[5]),
                        pack_bf16x2(s[6], s[7]));
  }
}

// =============================================================================================
// Routed experts.
struct MoePArgs {
  const uint8_t *xq, *xs;  // e4m3 [M][5120], ue8m0 [M][160]
  const int* idx;          // [M][6] expert ids
  const float* wts;        // [M][6] routing weights
  int M, E;
  MoeWeights w;
  int *cnt, *off, *cursor, *ntiles;
  int4* tiles;     // per 64-row tile: expert, first bucket position, rows, the expert's picks (k_moe_bucket)
  int* perm_tok;   // [P] token of each bucketed pair
  float* perm_w;   // [P] its routing weight
  int* pos_of;     // [M][6] bucket position of each pick
  uint8_t *hq, *hs;           // [P][576], [P][18]: the re-quantised SwiGLU output
  __nv_bfloat16* dout;        // [P][5120]: each pick's expert output, bf16
  const __nv_bfloat16* shout; // [M][5120]: the shared expert's output, bf16
  float* y;                   // [M][5120]
  int* done;                  // [40][ceil(M / 64)] picks finished per (column block, row group): fused combine
  int cb0, ncb;               // down and combine: column blocks [cb0, cb0 + ncb) of 128
  int l2;  // L2 priorities, bits: 1 up's weights evict_first for experts with one tile, 2 down's
           // likewise (and the combine's single-use traffic evict_first), 4 x (up), h and the fused
           // down's outputs evict_last;
           // 8 alone: the hinted instructions with evict_normal everywhere; 0: no hints at all
  int gcb;  // k_moe_down_g: column blocks per CTA
  int upf;  // k_moe_up_p: weights prefetched into L2 this many chunks past the registers' (0: none)
  int ag_slices, ag_q, ag_qs;  // Wave 4A: slice-major yq4/ys4 remapping when ag_slices > 1
};

__device__ __forceinline__ int map_ag_tok(int tok, const MoePArgs& a) {
  if (a.ag_slices <= 1) return tok;
  const int r = tok / a.ag_q;
  const int lr = tok - r * a.ag_q;
  const int sl = lr / a.ag_qs;
  return (sl * 4 + r) * a.ag_qs + (lr - sl * a.ag_qs);
}

constexpr int kColBlocks = kDimP / 128, kGroupRows = 64;

// Where the i-th of nt tiles in descending order runs when k > 0: the order takes one tile from the
// front (the experts with most picks, whose later tiles find the weights in L2 and compute) and then k
// from the back (one-tile experts, which stream their weights), so that DRAM and the tensor cores work
// side by side.
__device__ __forceinline__ int tile_pos(int i, int nt, int k) {
  if (k <= 0) return i;
  const int f = (nt + k) / (k + 1);  // front tiles
  if (i < f) return i * (k + 1);
  const int j = nt - 1 - i;
  return j / k * (k + 1) + 1 + j % k;
}

// One CTA of 1024 threads, E <= 1024: the picks per expert (shared-memory atomics, one per group
// of lanes with the same expert), offsets by expert id, cursors reset, and the tile list: experts by
// descending count, ties by id (the longest-running tiles first), then reordered by tile_pos(ord).
__global__ void __launch_bounds__(1024) k_moe_bucket(const int* __restrict__ idx, int P, int E, int* __restrict__ cnt,
                                                     int* __restrict__ off, int* __restrict__ cursor,
                                                     int* __restrict__ ntiles, int4* __restrict__ tiles,
                                                     int* __restrict__ done, int ndone, int ord, int tile_rows,
                                                     int* __restrict__ ntiles128, int4* __restrict__ tiles128,
                                                     int* __restrict__ ntiles256, int4* __restrict__ tiles256,
                                                     int ord128, int* __restrict__ up_nwork,
                                                     uint32_t* __restrict__ up_ticket, int4* __restrict__ up_work,
                                                     int up_p43a) {
  __shared__ int sc[1024], snt[1024], wsum[32], stot, stot128;
  const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
  sc[e] = 0;
  pdl_launch_dependents();
  pdl_wait();
  for (int i = e; i < ndone; i += 1024) done[i] = 0;
  __syncthreads();
  const int ngroups = ndone / kColBlocks;
  for (int i = e; i < P; i += 1024) {
    const int x = idx[i];
    if ((unsigned)x < (unsigned)E) {
      const unsigned peers = __match_any_sync(__activemask(), x);
      if (lane == __ffs(peers) - 1) atomicAdd(&sc[x], __popc(peers));
    } else if (ngroups > 0) {
      const int grp = (i / kTopK) / kGroupRows;
      for (int cb = 0; cb < kColBlocks; ++cb) atomicAdd(&done[cb * ngroups + grp], 1);
    }
  }
  __syncthreads();
  const int c = sc[e];
  // block-wide exclusive scan of v (the same pattern twice)
  auto scan = [&](int v) {
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += u;
    }
    if (lane == 31) wsum[warp] = incl;
    __syncthreads();
    if (warp == 0) {
      int w = wsum[lane], wi = w;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, wi, o);
        if (lane >= o) wi += u;
      }
      wsum[lane] = wi - w;
    }
    __syncthreads();
    const int ex = incl - v + wsum[warp];
    __syncthreads();
    return ex;
  };
  const int ex = scan(c);
  if (e < E) {
    cnt[e] = c, off[e] = ex, cursor[e] = 0;
    if (e == E - 1) off[E] = ex + c;
  }
  int rank = e;
  if (e < E) {
    rank = 0;
    for (int j = 0; j < E; ++j) {
      const int cj = sc[j];
      rank += cj > c || (cj == c && j < e);
    }
  }
  const int nt = (c + tile_rows - 1) / tile_rows;
  snt[rank] = nt;
  __syncthreads();
  const int mine = snt[e];  // tiles of the expert ranked e
  const int start = scan(mine);
  snt[e] = start;
  if (e == 1023) *ntiles = stot = start + mine;
  __syncthreads();
  if (e < E)
    for (int j = 0; j < nt; ++j)
      tiles[tile_pos(snt[rank] + j, stot, ord)] = make_int4(e, ex + j * tile_rows, min(tile_rows, c - j * tile_rows), c);
  if (tiles128) {
    __syncthreads();
    const int nt128 = (c + 127) >> 7;
    snt[rank] = nt128;
    __syncthreads();
    const int m128 = snt[e];
    const int st128 = scan(m128);
    snt[e] = st128;
    if (e == 1023) *ntiles128 = stot128 = st128 + m128;
    __syncthreads();
    if (e < E)
      for (int j = 0; j < nt128; ++j)
        tiles128[tile_pos(snt[rank] + j, stot128, ord128)] =
            make_int4(e, ex + j * 128, min(128, c - j * 128), c);
  }
  if (tiles256) {
    __syncthreads();
    const int nt256 = (c + 255) >> 8;
    snt[rank] = nt256;
    __syncthreads();
    const int m256 = snt[e];
    const int st256 = scan(m256);
    snt[e] = st256;
    if (e == 1023) *ntiles256 = st256 + m256;
    __syncthreads();
    if (e < E)
      for (int j = 0; j < nt256; ++j)
        tiles256[snt[rank] + j] = make_int4(e, ex + j * 256, min(256, c - j * 256), c);
  }
  if (up_work) {
    __syncthreads();
    if (up_p43a != 0) {
      const int cnt_p = (e < E) ? ((c > 96) ? ((c + 95) / 96) : ((c > 0 ? 1 : 0) << 16)) : 0;
      const int begin_p = scan(cnt_p);
      if (e == 1023) {
        stot = begin_p + cnt_p;
        *up_nwork = 3 * ((stot & 65535) + (stot >> 16));
        *up_ticket = 0u;
      }
      __syncthreads();
      if (e < E && c > 0) {
        const int hot = stot & 65535, cold = stot >> 16;
        if (hot + cold > 0) {
          const int share = (16 * hot + (hot + cold) / 2) / (hot + cold);
          const int hot_run = (share == 0 && hot) ? 1 : (share == 16 && cold) ? 15 : share;
          const bool multi = c > 96;
          const int run = multi ? hot_run : (16 - hot_run);
          const int other = multi ? cold : hot;
          int idx_p = multi ? (begin_p & 65535) : (begin_p >> 16);
          const int nmt = (c + 95) / 96;
          int wave = idx_p / run;
          for (int first = 0; first < nmt;) {
            const int before = (wave + (multi ? 0 : 1)) * (16 - run);
            int pos = 3 * (idx_p + (before < other ? before : other));
            const int room = (wave + 1) * run - idx_p;
            const int end = (first + room < nmt) ? (first + room) : nmt;
            for (int nt = 0; nt < 3; ++nt)
              for (int j = first; j < end; ++j)
                up_work[pos++] =
                    make_int4(e, ex + 96 * j, min(96, c - 96 * j), (c << 3) | (j == 0 ? 4 : 0) | nt);
            idx_p += end - first;
            first = end;
            ++wave;
          }
        }
      }
    } else {
      const int nmt = (e < E) ? ((c + 95) / 96) : 0;
      snt[rank] = nmt;
      __syncthreads();
      const int m96 = snt[e];
      const int st96 = scan(m96);
      snt[e] = st96;
      if (e == 1023) {
        *up_nwork = 3 * (st96 + m96);
        *up_ticket = 0u;
      }
      __syncthreads();
      if (e < E && c > 0) {
        int pos = 3 * snt[rank];
        for (int nt = 0; nt < 3; ++nt)
          for (int j = 0; j < nmt; ++j)
            up_work[pos++] = make_int4(e, ex + 96 * j, min(96, c - 96 * j), (c << 3) | (j == 0 ? 4 : 0) | nt);
      }
    }
  }
}

__global__ void k_moe_scatter(const int* __restrict__ idx, const float* __restrict__ wts, int n, int E,
                              const int* __restrict__ off, int* __restrict__ cursor, int* __restrict__ perm_tok,
                              float* __restrict__ perm_w, int* __restrict__ pos_of) {
  pdl_launch_dependents();
  pdl_wait();
  const int i = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31;
  if (i >= n) return;
  // one atomic per group of lanes with the same expert; a pick's place inside its bucket does not
  // change any result
  const int e = idx[i];
  if ((unsigned)e >= (unsigned)E) {
    pos_of[i] = -1;
    return;
  }
  const unsigned peers = __match_any_sync(__activemask(), e);
  const int leader = __ffs(peers) - 1;
  int pos = 0;
  if (lane == leader) pos = atomicAdd(&cursor[e], __popc(peers));
  pos = off[e] + __shfl_sync(peers, pos, leader) + __popc(peers & ((1u << lane) - 1));
  perm_tok[pos] = i / kTopK;
  perm_w[pos] = wts[i];
  pos_of[i] = pos;
}

// Each row's six bucket positions in ascending expert id (the order the combine sums them in).
__global__ void k_moe_sortpos(const int* __restrict__ idx, const int* __restrict__ pos_of, int M,
                              int* __restrict__ pos_srt) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = idx[m * kTopK + k], pos[k] = pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) pos_srt[m * kTopK + k] = pos[k];
}

// Up: CTA = (64 intermediate rows q, one 64-row tile of an expert), 4 warps; warp w streams w1 and w3
// rows q*64 + 16w .. +15 (L3 layout: each lane loads its own 16 bytes per 64 k) straight from global
// into registers, KU steps ahead, while the tile's gathered activation rows pass through shared
// memory in chunks of 64*KU k (double-buffered cp.async). Activation fragments follow L3's k order.
// CS: w1's and w3's scales from their 1-bit code (a.w.c1, c3): a step's word is its code word or, flagged
// raw, the raw one (the decode's k_moe_up), into the same MMAs in the same order. The tiles' flags are read
// first, in by the time the weights' loads go out (they wait for the tile's token ids).
template <int KU, bool H, bool CS = false, int TR = kTileRows>
__global__ void __launch_bounds__(128) k_moe_up_p(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC, MT = TR / 16;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  static_assert(TR % 16 == 0 && TR <= kTileRows && (TR * (KC / 16)) % 128 == 0, "TR tile geometry");
  __shared__ __align__(16) uint8_t sA[2][TR * KC];
  __shared__ __align__(16) uint8_t sS[2][TR * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[TR][64 + 8];
  __shared__ int stok[TR];
  __shared__ float srw[TR];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];  // (read beside the count: entries past it are stale, never used)
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;  // this warp's n16 group of w1 / w3
  const int mt = (rows + 15) / 16;              // m16 tiles with rows
  // CS: the tiles' code blocks (cbo: their word offset) and raw flags: sfl[warp][3 mat + j], steps 32j .. 32j + 31
  // of w1 (mat 0) or w3, read beside the token ids (in shared memory: in registers they spill)
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  // weights evict_first unless another tile of the expert reads them again
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < TR) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  const int a_iters = mt * (16 * (KC / 16) / 128);  // skip dead m16 cp_async iterations on partial tiles
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < TR * (KC / 16) / 128; ++j) {
      if (j >= a_iters) break;
      const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
      cp_async16<H>(sA0 + buf * TR * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                 a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
    }
    if (tid < mt * 16)
      cp_async8<H>(sS0 + buf * TR * (KC / 32) + tid * (KC / 32),
                   a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  // the L2 prefetch of a chunk: lanes 0-15 the 16 lines of this warp's w1 rows, 16-31 of w3's, lanes 0
  // and 1 the line of s1's and s3's
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  // CS: steps p0 .. p0 + KU - 1's raw flags of w1 (mat 0) or w3
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u,
                               pol_w);
        s[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u,
                               pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[MT][4][4];  // [m16 tile][w1 lo, w1 hi, w3 lo, w3 hi][c]
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        sw[u][mat] = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * u + blk;  // 32-k block within the chunk
        uint32_t af[MT][4], sfa[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt) break;  // m16 tiles without rows are skipped (uniform per CTA)
          const int r = mi * 16 + g;
          const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
        }
#pragma unroll
        for (int mat = 0; mat < 2; ++mat)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][mat].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = sw[u][mat];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

  // SwiGLU (gate and up of the same columns sit in this thread), routing weight, bf16 -> sH
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    if (mi < mt)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  // Vectorized 4-lane-per-32-block epilogue (hardware e4m3x4_hw + 8-byte L2::evict_last stores).
  // Loop to TR * 2 (multiple of 32) so quant8's __shfl_xor_sync stays 100% warp-converged.
  for (int u = tid >> 2; u < mt * 32; u += 32) {
    const int r = u >> 1, jb = u & 1, c = 32 * jb + 8 * (lane & 3);
    const int sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sH[sr][c]), v);
    uint32_t ex;
    const uint2 qv = quant8(v, ex);
    if (r < rows) {
      stg64<H>(a.hq + (size_t)(base + r) * kInterP + q * 64 + c, qv, pol_x);
      if ((lane & 3) == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}

// 512-thread WN=4, WK=4, KU=4 wide16 (exact k_moe_up_v2 layout that hits 255 GB/s!):
// 1 CTA/SM (48 CTAs), 18 tasks/expert (jb=0..17, 32 cols of w1 + 32 cols of w3).
// TR is the bucketing width (64 with the big-tile fallback, 16 with tr=16 so every tile fits).
template <bool H, bool CS, int TR = kTileRows>
__global__ void __launch_bounds__(512, 1) k_moe_up_wide16_512(MoePArgs a) {
  constexpr int WK = 4, WN = 4, KU = 4, kSteps = kP1P / WK;  // 20
  __shared__ int stok[16];
  __shared__ float srw[16];
  __shared__ float red[WK][16][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;
  const int p0 = kSteps * wi_k, p1 = p0 + kSteps;
  const bool odd = (lane & 1) != 0;
  pdl_wait();
  const int nt = *a.ntiles;
  const int total = nt * (kInterP / 32);  // 18 tasks/expert

#pragma unroll 1
  for (int task = (int)blockIdx.x; task < total; task += (int)gridDim.x) {
    const int tile = task / (kInterP / 32), jb = task % (kInterP / 32);
    const int4 te = a.tiles[tile];
    if (te.z > 16) continue;
    const int e = te.x, base = te.y, rows = te.z;
    const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR);

    if (tid < 16) {
      stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
      srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
    }
    __syncthreads();

    const bool live = g < rows, live2 = (g + 8) < rows, slive = odd ? live2 : live;
    const uint8_t* arow1 = a.xq + (size_t)(live ? stok[g] : 0) * kDimP + 8 * t;
    const uint8_t* arow2 = a.xq + (size_t)(live2 ? stok[g + 8] : 0) * kDimP + 8 * t;
    const uint8_t* srowm = a.xs + (size_t)(slive ? stok[g + 8 * (lane & 1)] : 0) * kKB1P;

    const int nq = 2 * jb + (wi_n & 1);
    const bool is_w3 = wi_n >= 2;
    const uint8_t* wp = (is_w3 ? a.w.w3 : a.w.w1) + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
    const uint8_t* sp = (is_w3 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
    const ScaleCode& scode = is_w3 ? a.w.c3 : a.w.c1;

    uint32_t my_cw = 0u, my_raw = 0u, fl = 0u, b4 = CS ? scode.base4 : 0u;
    if constexpr (CS) {
      const uint32_t* cwp = scode.code + ((size_t)e * kT13P + nq) * kB13P;
      if (lane < kSteps) my_cw = ldg32<H>(cwp + p0 + lane, pol_w);
      else if (lane < kSteps + 3) my_cw = __ldg(cwp + kP1P + (lane - kSteps));
    }

    uint4 ba[KU], bb[KU];
    auto load_w = [&](uint4 (&b)[KU], int p) {
#pragma unroll
      for (int q = 0; q < KU; ++q) b[q] = ldg128<H>(wp + (size_t)(p + q) * 512, pol_w);
    };
    load_w(ba, p0);
    load_w(bb, p0 + KU);

    if constexpr (CS) {
      const int f0 = p0 >> 5;
      const uint32_t fw0 = __shfl_sync(~0u, my_cw, kSteps + f0);
      const uint32_t fw1 = __shfl_sync(~0u, my_cw, kSteps + min(f0 + 1, 2));
      fl = __funnelshift_r(fw0, fw1, p0 & 31) & ((1u << kSteps) - 1u);
      if (__builtin_expect(fl != 0u, 0)) {
        uint32_t fm = fl;
        const int rgrp = lane >> 3, rword = lane & 7;
        if (rgrp > 0) fm &= fm - 1u;
        if (rgrp > 1) fm &= fm - 1u;
        if (rgrp > 2) fm &= fm - 1u;
        if (fm) {
          const uint8_t* sr_base = (is_w3 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * (kP1P * 32);
          my_raw = ldg32<H>(sr_base + (size_t)(p0 + __ffs(fm) - 1) * 32 + rword * 4, pol_w);
        }
      }
    }

    float c[2][4] = {};
    auto comp_w = [&](const uint4 (&b)[KU], int p) {
#pragma unroll
      for (int q = 0; q < KU; ++q) {
        uint32_t sw;
        if constexpr (CS) {
          const int sidx = p + q - p0;
          if (__builtin_expect((fl >> sidx) & 1u, 0)) {
            const int r = __popc(fl & ((1u << sidx) - 1u));
            sw = r < 4 ? __shfl_sync(~0u, my_raw, r * 8 + g) : ldg32<H>(sp + (size_t)(p + q) * 32, pol_w);
          } else {
            sw = ((__shfl_sync(~0u, my_cw, sidx) >> g) & 0x01010101u) + b4;
          }
        } else {
          sw = ldg32<H>(sp + (size_t)(p + q) * 32, pol_w);
        }
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int kb = 2 * (p + q) + blk;
          const uint2 lo = live ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb * 32)) : make_uint2(0, 0);
          const uint2 hi = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32)) : make_uint2(0, 0);
          const uint32_t sfa = slive ? __ldg(srowm + kb) : 0u;
          const uint32_t af0 = lo.x, af1 = hi.x, af2 = lo.y, af3 = hi.y;
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&b[q].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            if (h == 0) {
              if (blk == 0) mma_e4m3_e2m1_b<0>(c[0], af0, af1, af2, af3, b0, b1, sfa, sw);
              else mma_e4m3_e2m1_b<1>(c[0], af0, af1, af2, af3, b0, b1, sfa, sw);
            } else {
              if (blk == 0) mma_e4m3_e2m1_b<2>(c[1], af0, af1, af2, af3, b0, b1, sfa, sw);
              else mma_e4m3_e2m1_b<3>(c[1], af0, af1, af2, af3, b0, b1, sfa, sw);
            }
          }
        }
      }
    };

    for (int p = p0; p < p1; p += 2 * KU) {
      comp_w(ba, p);
      if (p + KU >= p1) break;
      if (p + 2 * KU < p1) load_w(ba, p + 2 * KU);
      comp_w(bb, p + KU);
      if (p + 3 * KU < p1) load_w(bb, p + 3 * KU);
    }

    const int rcol0 = 16 * wi_n + 2 * t;
    if (live) {
      red[wi_k][g][rcol0] = c[0][0]; red[wi_k][g][rcol0 + 1] = c[0][1];
      red[wi_k][g][rcol0 + 8] = c[1][0]; red[wi_k][g][rcol0 + 9] = c[1][1];
    }
    if (live2) {
      red[wi_k][g + 8][rcol0] = c[0][2]; red[wi_k][g + 8][rcol0 + 1] = c[0][3];
      red[wi_k][g + 8][rcol0 + 8] = c[1][2]; red[wi_k][g + 8][rcol0 + 9] = c[1][3];
    }
    __syncthreads();
    if (warp < rows) {
      const int r = warp;
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < WK; ++k) gs += red[k][r][lane], us += red[k][r][32 + lane];
      const float gt = __bfloat162float(__float2bfloat16_rn(gs));
      const float up = __bfloat162float(__float2bfloat16_rn(us));
      const float h = __bfloat162float(__float2bfloat16_rn(srw[r] * swiglu(gt, up)));
      const uint32_t ex = act_scale_byte(warp_max(fabsf(h)));
      a.hq[(size_t)(base + r) * kInterP + 32 * jb + lane] = (uint8_t)quant_e4m3(h, ex);
      if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + jb] = (uint8_t)ex;
    }
    __syncthreads();
  }
}

// 256-thread WN=4, WK=2, KU=4 wide16 variant (2 CTAs/SM: grid 96, block 256, __launch_bounds__(256, 2)):
// 8 warps = 4 n16 groups x 2 K-halves. Each K-half (40 steps) is processed as two 20-step sub-chunks
// accumulated independently into red[4][16][64] and folded in the same order as k_moe_up_wide16_512, so
// outputs are 0-ULP bit-identical to the 512-thread kernel while two CTAs/SM hide barriers and DRAM fills.
template <bool H, bool CS, int TR = kTileRows>
__global__ void __launch_bounds__(256, 2) k_moe_up_wide16_256(MoePArgs a) {
  constexpr int WK = 2, WN = 4, KU = 4, kSteps = kP1P / WK;  // 40
  constexpr int kSub = kP1P / 4;  // 20-step reduction chunks, like 512T's WK=4 slices
  static_assert(kSteps == 2 * kSub, "256T geometry");
  __shared__ int stok[2][16];
  __shared__ float srw[2][16];
  __shared__ float red[4][16][64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % WN, wi_k = warp / WN;  // wi_k in 0..1
  const int p0 = kSteps * wi_k;
  const bool odd = (lane & 1) != 0;
  pdl_wait();
  const int nt = *a.ntiles;
  const int total = nt * (kInterP / 32);  // 18 tasks/expert
  int buf = 0;

#pragma unroll 1
  for (int task = (int)blockIdx.x; task < total; task += (int)gridDim.x) {
    const int tile = task / (kInterP / 32), jb = task % (kInterP / 32);
    const int4 te = a.tiles[tile];
    if (te.z > 16) continue;
    const int e = te.x, base = te.y, rows = te.z;
    const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR);

    if (tid < 16) {
      stok[buf][tid] = tid < rows ? a.perm_tok[base + tid] : 0;
      srw[buf][tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
    }

    const int nq = 2 * jb + (wi_n & 1);
    const bool is_w3 = wi_n >= 2;
    const uint8_t* wp = (is_w3 ? a.w.w3 : a.w.w1) + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
    const uint8_t* sp = (is_w3 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
    const ScaleCode& scode = is_w3 ? a.w.c3 : a.w.c1;
    const uint32_t b4 = CS ? scode.base4 : 0u;
    const uint32_t* cwp = nullptr;
    if constexpr (CS) cwp = scode.code + ((size_t)e * kT13P + nq) * kB13P;
    const uint8_t* sr_base = (is_w3 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * (kP1P * 32);
    uint32_t my_fl = 0u;
    if constexpr (CS) {
      if (lane < 3) my_fl = __ldg(cwp + kP1P + lane);
    }
    __syncthreads();  // stok/srw ready; previous task's epilogue finished reading red and its buffer

    const bool live = g < rows, live2 = (g + 8) < rows, slive = odd ? live2 : live;
    const uint8_t* arow1 = a.xq + (size_t)(live ? stok[buf][g] : 0) * kDimP + 8 * t;
    const uint8_t* arow2 = a.xq + (size_t)(live2 ? stok[buf][g + 8] : 0) * kDimP + 8 * t;
    const uint8_t* srowm = a.xs + (size_t)(slive ? stok[buf][g + 8 * (lane & 1)] : 0) * kKB1P;

    const int rcol0 = 16 * wi_n + 2 * t;
#pragma unroll 1
    for (int sub = 0; sub < 2; ++sub) {
      const int ps0 = p0 + sub * kSub, ps1 = ps0 + kSub;
      const int rs = 2 * wi_k + sub;
      uint32_t my_cw = 0u, my_raw = 0u, fl = 0u;
      if constexpr (CS) {
        if (lane < kSub) my_cw = ldg32<H>(cwp + ps0 + lane, pol_w);
        const int f0 = ps0 >> 5;
        const uint32_t fw0 = __shfl_sync(~0u, my_fl, f0);
        const uint32_t fw1 = __shfl_sync(~0u, my_fl, f0 + 1);
        fl = __funnelshift_r(fw0, fw1, ps0 & 31) & ((1u << kSub) - 1u);
        if (__builtin_expect(fl != 0u, 0)) {
          uint32_t fm = fl;
          const int rgrp = lane >> 3, rword = lane & 7;
          if (rgrp > 0) fm &= fm - 1u;
          if (rgrp > 1) fm &= fm - 1u;
          if (rgrp > 2) fm &= fm - 1u;
          if (fm) my_raw = ldg32<H>(sr_base + (size_t)(ps0 + __ffs(fm) - 1) * 32 + rword * 4, pol_w);
        }
      }
      uint4 ba[KU], bb[KU];
      auto load_w = [&](uint4 (&b)[KU], int p) {
#pragma unroll
        for (int q = 0; q < KU; ++q) b[q] = ldg128<H>(wp + (size_t)(p + q) * 512, pol_w);
      };
      load_w(ba, ps0);
      load_w(bb, ps0 + KU);
      float c[2][4] = {};
      auto comp_w = [&](auto has_hi_tag, const uint4 (&b)[KU], int p) {
        constexpr bool HAS_HI = decltype(has_hi_tag)::value;
#pragma unroll
        for (int q = 0; q < KU; ++q) {
          uint32_t sw;
          if constexpr (CS) {
            const int sidx = p + q - ps0;
            if (__builtin_expect((fl >> sidx) & 1u, 0)) {
              const int r = __popc(fl & ((1u << sidx) - 1u));
              sw = r < 4 ? __shfl_sync(~0u, my_raw, r * 8 + g) : ldg32<H>(sp + (size_t)(p + q) * 32, pol_w);
            } else {
              sw = ((__shfl_sync(~0u, my_cw, sidx) >> g) & 0x01010101u) + b4;
            }
          } else {
            sw = ldg32<H>(sp + (size_t)(p + q) * 32, pol_w);
          }
#pragma unroll
          for (int blk = 0; blk < 2; ++blk) {
            const int kb = 2 * (p + q) + blk;
            const uint2 lo = live ? __ldg(reinterpret_cast<const uint2*>(arow1 + kb * 32)) : make_uint2(0, 0);
            uint2 hi = make_uint2(0, 0);
            if constexpr (HAS_HI) hi = live2 ? __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32)) : make_uint2(0, 0);
            const uint32_t sfa = slive ? __ldg(srowm + kb) : 0u;
            const uint32_t af0 = lo.x, af1 = hi.x, af2 = lo.y, af3 = hi.y;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (&b[q].x)[2 * h + blk];
              const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
              if (h == 0) {
                if (blk == 0) mma_e4m3_e2m1_b<0>(c[0], af0, af1, af2, af3, b0, b1, sfa, sw);
                else mma_e4m3_e2m1_b<1>(c[0], af0, af1, af2, af3, b0, b1, sfa, sw);
              } else {
                if (blk == 0) mma_e4m3_e2m1_b<2>(c[1], af0, af1, af2, af3, b0, b1, sfa, sw);
                else mma_e4m3_e2m1_b<3>(c[1], af0, af1, af2, af3, b0, b1, sfa, sw);
              }
            }
          }
        }
      };
      auto run_steps = [&](auto has_hi_tag) {
        for (int p = ps0; p < ps1; p += 2 * KU) {
          comp_w(has_hi_tag, ba, p);
          if (p + KU >= ps1) break;
          if (p + 2 * KU < ps1) load_w(ba, p + 2 * KU);
          comp_w(has_hi_tag, bb, p + KU);
          if (p + 3 * KU < ps1) load_w(bb, p + 3 * KU);
        }
        if (live) {
          red[rs][g][rcol0] = c[0][0]; red[rs][g][rcol0 + 1] = c[0][1];
          red[rs][g][rcol0 + 8] = c[1][0]; red[rs][g][rcol0 + 9] = c[1][1];
        }
        if constexpr (decltype(has_hi_tag)::value) {
          if (live2) {
            red[rs][g + 8][rcol0] = c[0][2]; red[rs][g + 8][rcol0 + 1] = c[0][3];
            red[rs][g + 8][rcol0 + 8] = c[1][2]; red[rs][g + 8][rcol0 + 9] = c[1][3];
          }
        }
      };
      if (rows <= 8) run_steps(std::false_type{});
      else run_steps(std::true_type{});
    }

    __syncthreads();
    for (int r = warp; r < rows; r += 8) {
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) gs += red[k][r][lane], us += red[k][r][32 + lane];
      const float gt = __bfloat162float(__float2bfloat16_rn(gs));
      const float up = __bfloat162float(__float2bfloat16_rn(us));
      const float h = __bfloat162float(__float2bfloat16_rn(srw[buf][r] * swiglu(gt, up)));
      const uint32_t ex = act_scale_byte(warp_max(fabsf(h)));
      a.hq[(size_t)(base + r) * kInterP + 32 * jb + lane] = (uint8_t)quant_e4m3(h, ex);
      if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + jb] = (uint8_t)ex;
    }
    buf ^= 1;
  }
}


// Persistent fallback for any tile with rows > 16 when M <= 64 (e.g. copies-16 hot experts).
// Exits in <1.5 us when a.tiles[0].z <= 16 (tiles[0] always has the max rows from k_moe_bucket).
template <int KU, bool H, bool CS>
__global__ void __launch_bounds__(128) k_moe_up_p_big(MoePArgs a) {
  constexpr int KC = 64 * KU, NCH = kDimP / KC;
  __shared__ union {
    struct {
      __align__(16) uint8_t sA[2][kTileRows * KC];
      __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
    } k;
    __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  } smu;
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nt = *a.ntiles;
  if (nt <= 0 || a.tiles[0].z <= 16) return;
  const int total = nt * (kInterP / 64);

#pragma unroll 1
  for (int task = (int)blockIdx.x; task < total; task += (int)gridDim.x) {
    const int tile = task / (kInterP / 64), q = task % (kInterP / 64);
    const int4 te = a.tiles[tile];
    if (te.z <= 16) continue;
    const int e = te.x, base = te.y, rows = te.z;
    const int nq = q * 4 + warp;
    const int mt = (rows + 15) / 16;
    const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
    uint32_t fword = 0;
    if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
    const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows), pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
    if (tid < kTileRows) {
      stok[tid] = tid < rows ? a.perm_tok[base + tid] : 0;
      srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
    }
    if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
    __syncthreads();

    const uint32_t sA0 = smem_addr(&smu.k.sA[0][0]), sS0 = smem_addr(&smu.k.sS[0][0]);
    auto load_a = [&](int buf, int c) {
#pragma unroll
      for (int j = 0; j < kTileRows * (KC / 16) / 128; ++j) {
        const int i = tid + 128 * j, r = i / (KC / 16), c16 = i % (KC / 16);
        cp_async16<H>(sA0 + buf * kTileRows * KC + r * KC + 32 * ((c16 >> 1) ^ (r & 3)) + 16 * (c16 & 1),
                      a.xq + (size_t)stok[r] * kDimP + c * KC + 16 * c16, r < rows, pol_x);
      }
      if (tid < kTileRows)
        cp_async8<H>(sS0 + buf * kTileRows * (KC / 32) + tid * (KC / 32),
                     a.xs + (size_t)stok[tid] * kKB1P + c * (KC / 32), tid < rows, pol_x);
      cp_async_commit();
    };
    const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
    const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
    const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
    const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
    uint4 wa[KU][2], wb[KU][2];
    uint32_t sa[KU][2], sb[KU][2];
    auto chunk_flags = [&](int p0, int mat) -> uint32_t {
      return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
    };
    auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
      for (int u = 0; u < KU; ++u) {
        w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
        w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS) {
          s[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u, pol_w);
          s[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u, pol_w);
        } else {
          s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
          s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
        }
      }
    };
    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
      const uint8_t* A = &smu.k.sA[buf][0];
      const uint8_t* S = &smu.k.sS[buf][0];
      uint32_t sw[KU][2];
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int mat = 0; mat < 2; ++mat) {
          sw[u][mat] = s[u][mat];
          if constexpr (CS)
            if (!(chunk_flags(p0, mat) >> u & 1u))
              sw[u][mat] = ((s[u][mat] >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
        }
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int unit = 2 * u + blk;
          uint32_t af[4][4], sfa[4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const int r = mi * 16 + g;
            const uint2 lo = *reinterpret_cast<const uint2*>(A + r * KC + 32 * (unit ^ (r & 3)) + 8 * t);
            const uint2 hi = *reinterpret_cast<const uint2*>(A + (r + 8) * KC + 32 * (unit ^ (r & 3)) + 8 * t);
            af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
            sfa[mi] = S[(mi * 16 + g + 8 * (lane & 1)) * (KC / 32) + unit];
          }
#pragma unroll
          for (int mat = 0; mat < 2; ++mat)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (&w[u][mat].x)[2 * h + blk];
              const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
              const uint32_t sfb = (sw[u][mat] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
              for (int mi = 0; mi < 4; ++mi)
                if (mi < mt)
                  mma_e4m3_e2m1(acc[mi][2 * mat + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
            }
        }
    };
    load_a(0, 0);
    load_w(wa, sa, 0);
    for (int c = 0; c < NCH; c += 2) {
      load_a(1, c + 1);
      load_w(wb, sb, (c + 1) * KU);
      cp_async_wait<1>();
      __syncthreads();
      compute(wa, sa, 0, c * KU);
      __syncthreads();
      if (c + 2 < NCH) {
        load_a(0, c + 2);
        load_w(wa, sa, (c + 2) * KU);
        cp_async_wait<1>();
      } else {
        cp_async_wait<0>();
      }
      __syncthreads();
      compute(wb, sb, 1, (c + 1) * KU);
      __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
          const float rw = srw[r];
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&smu.sH[r][col]) = pack_bf16x2(v[0], v[1]);
        }
    __syncthreads();
    for (int u = warp; u < rows * 2; u += 4) {
      const int r = u >> 1, jb = u & 1;
      const float v = bf2f(smu.sH[r][32 * jb + lane]);
      const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
      a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
      if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
    __syncthreads();
  }
}


// Bit-reversed (r & 3) -> {0,2,1,3}: eliminates ALL LDGSTS.128 quarter-warp bank conflicts on KC=128
// while keeping LDS.64 half-warps 100% bank-conflict-free (0 conflicts on both writes and reads).
__device__ __forceinline__ uint32_t row_swz4(int r) {
  return (uint32_t)(((r & 1) << 1) | ((r >> 1) & 1));
}

// Expand 8 packed e2m1 nibbles (4 bytes in v) into aligned uint2 {b0, b1}, each byte holding
// one 4-bit e2m1 value in bits 5:2. Bit-identical to e2m1x4_expand + e2m1x4_expand_hi in 6 SASS ops (-40% ALU).
__device__ __forceinline__ uint2 e2m1x8_expand(uint32_t v) {
  const uint32_t lo = (v << 2) & 0x3C3C3C3Cu;
  const uint32_t hi = (v >> 2) & 0x3C3C3C3Cu;
  return make_uint2(__byte_perm(lo, hi, 0x5140), __byte_perm(lo, hi, 0x7362));
}

// Block-scaled FP8xFP4 MMA with compile-time hardware scale selectors (BA/BB: byte 0..3; TA: 0..1; TB: 0..3).
template <uint16_t BA, uint16_t TA, uint16_t BB, uint16_t TB>
__device__ __forceinline__ void mma_e4m3_e2m1_sel(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint2 b, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y),
        "r"(sfa), "h"(BA), "h"(TA), "r"(sfb), "h"(BB), "h"(TB));
}


// V2 high-occupancy 128-row weight-sharing MoE up (DSGB10_PF_UP_V2=1):
// - 256 threads = 2 M-warps (64 rows each, MI=4) x 4 N-warps (64 cols/CTA), 2 CTAs/SM = 16 warps/SM
// - 3-stage cp.async pipeline of KC=64: sA[3][128*64] (24 KiB) + sW[3][2*4*512] (12 KiB)
//   + sS[2][128*4] (1 KiB) + sxq[128] (512 B) + sxs[128] (512 B) + sfl (96 B) = 39,008 B <= 48 KiB
// - Hardware QMMA.SF scale selectors (BA=blk, TA=0..1, BB=2h+blk, TB=0..1): 2x fewer sS LDS, 2x fewer scale LDGs,
//   zero sfa/sfb shifts & masks, 6-op e2m1x8_expand, mi-outer zero-WARPSYNC inner loop,
//   hoisted CS flag word, ring-buffer slot counter (zero % 3), STACK:0, 100% bit-exact to k_moe_up_p.
constexpr int kUpV2Stages = 3;
constexpr int kUpV2Smem =
    kUpV2Stages * 128 * 64 + kUpV2Stages * 2 * 4 * 512 + 2 * 128 * 4 + 128 * 4 + 128 * 4 + 4 * 6 * 4;
static_assert(kUpV2Smem == 39008 && kUpV2Smem <= 49152 && 2 * kUpV2Smem <= 101376, "2 CTAs/SM on GB10");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v2(MoePArgs a) {
  constexpr int STG = kUpV2Stages;
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;                                               // 24,576 B: [3][128*64]
  uint8_t* sW = sA + STG * 128 * 64;                              // 12,288 B: [3][2][4][512]
  uint8_t* sS = sW + STG * 2 * 4 * 512;                           //  1,024 B: [2][128*4]
  uint32_t* sxq = reinterpret_cast<uint32_t*>(sS + 2 * 128 * 4);  //    512 B: [128] tok * kDimP
  uint32_t* sxs = sxq + 128;                                      //    512 B: [128] tok * kKB1P
  uint32_t* sfl = sxs + 128;                                      //     96 B: [4][6]
  uint16_t* sS16 = reinterpret_cast<uint16_t*>(sS);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  if (CS && wm == 0 && lane < 6)
    sfl[wn * 6 + lane] = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  if (tid < 128) {
    const int tok = map_ag_tok((tid < rows) ? a.perm_tok[te.y + tid] : 0, a);
    sxq[tid] = (uint32_t)((size_t)tok * kDimP);
    sxs[tid] = (uint32_t)((size_t)tok * kKB1P);
  }
  __syncthreads();

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const uint32_t sA0 = smem_addr(sA), sW0 = smem_addr(sW), sS0 = smem_addr(sS);
  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4);

  auto load_stage = [&](int p, int slot) {
    const int r0 = tid >> 2, c4 = tid & 3;
    const uint32_t sa_dst = sA0 + slot * 8192 + r0 * 64 + 32 * ((c4 >> 1) ^ ((r0 >> 1) & 1)) + 16 * (c4 & 1);
    const uint32_t k_off = (uint32_t)(p * 64 + 16 * c4);
    cp_async16<false>(sa_dst, a.xq + sxq[r0] + k_off, r0 < rows, 0ULL);
    cp_async16<false>(sa_dst + 4096, a.xq + sxq[r0 + 64] + k_off, (r0 + 64) < rows, 0ULL);
    const uint8_t* wsrc = (wm ? a.w.w3 : a.w.w1) + w_off;
    cp_async16<false>(sW0 + slot * 4096 + (wm * 4 + wn) * 512 + lane * 16, wsrc + (size_t)p * 512, true, 0ULL);
    if ((p & 1) == 0 && tid < 128) {
      cp_async4_p<false>(sS0 + (((p >> 1) & 1) * 512) + tid * 4, a.xs + sxs[tid] + p * 2, tid < rows, 0ULL);
    }
    cp_async_commit();
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2(wsrc + (size_t)(p + a.upf) * 512);
  };
  auto load_sc = [&](uint32_t& dst, int p, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p;
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? sfl[wn * 6 + 3 * (t & 1) + 0] : 0u;
  uint32_t sc_cur = 0;
  load_stage(0, 0);
  load_stage(1, 1);
  load_sc(sc_cur, 0, fl_cur);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  int rd_slot = 0;

  for (int p = 0; p < kP1P; ++p) {
    if (p + 1 < kP1P) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (p + 2 < kP1P) {
      const int wr_slot = (rd_slot == 0) ? 2 : (rd_slot - 1);
      load_stage(p + 2, wr_slot);
    }

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (p + 1 < kP1P) {
      if constexpr (CS) {
        fl_cur >>= 1;
        if (((p + 1) & 31) == 0) fl_cur = sfl[wn * 6 + 3 * (t & 1) + ((p + 1) >> 5)];
      }
      load_sc(sc_cur, p + 1, fl_cur);
    }

    const uint8_t* W_slot = sW + rd_slot * 4096 + wn * 512 + lane * 16;
    const uint4 w1v = *reinterpret_cast<const uint4*>(W_slot);
    const uint4 w3v = *reinterpret_cast<const uint4*>(W_slot + 2048);
    const uint16_t* S_slot = sS16 + (((p >> 1) & 1) * 256) + (p & 1);
    const int ss_row0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
    const uint32_t sfa01 = S_slot[ss_row0 * 2];
    const uint32_t sfa23 = S_slot[(ss_row0 + 64) * 2];
    const uint8_t* A_slot = sA + rd_slot * 8192 + (wm * 16 + g) * 64;

    auto do_blk = [&](auto blk_ic) {
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)BLK;
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      const uint2 bw0 = e2m1x8_expand(BLK ? w1v.y : w1v.x);
      const uint2 bw1 = e2m1x8_expand(BLK ? w1v.w : w1v.z);
      const uint2 bw2 = e2m1x8_expand(BLK ? w3v.y : w3v.x);
      const uint2 bw3 = e2m1x8_expand(BLK ? w3v.w : w3v.z);

      const uint8_t* Ap = A_slot + 32 * (BLK ^ ((g >> 1) & 1)) + 8 * t;
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 2048);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 2048 + 512);
        const uint32_t sfa = (MI < 2) ? sfa01 : sfa23;
        mma_e4m3_e2m1_sel<BA, TA, BB0, 0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, 0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, 1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, 1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
    };
    do_blk(std::integral_constant<int, 0>{});
    do_blk(std::integral_constant<int, 1>{});
    rd_slot = (rd_slot == 2) ? 0 : (rd_slot + 1);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  const int mt = (wm == 0) ? ((total_m16 + 1) >> 1) : (total_m16 >> 1);
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r_base = (2 * mi + wm) * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  // Vectorized 4-lane-per-32-block epilogue (hardware e4m3x4_hw + 8-byte stores), bit-exact with quant_e4m3.
  // Must span all total_m16 * 16 rows (not per-wm half-count mt!), uniformly across all 8 warps.
  for (int u = tid >> 2; u < total_m16 * 32; u += 64) {
    const int r = u >> 1, jb = u & 1, c = 32 * jb + 8 * (lane & 3);
    const int sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sH[sr * LDH + c]), v);
    uint32_t ex;
    const uint2 qv = quant8(v, ex);
    if (r < rows) {
      stg64<H>(a.hq + (size_t)(base + r) * kInterP + q * 64 + c, qv, pol_x);
      if ((lane & 3) == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}

// V3 half-barrier KC=128 3-stage MoE up (DSGB10_PF_UP_V2=2):
// - 256 threads = 2 M-warps (MI=4) x 4 N-warps (64 cols/CTA), 2 CTAs/SM = 16 warps/SM
// - 3-stage cp.async pipeline of KC=128: sA[3][128*128] = 49,152 B (48 KiB -> 2 CTAs/SM!)
// - ONLY 40 __syncthreads() barriers (HALF of V2!), 2x deeper cp.async latency hiding (384 K)
// - w1/w3 streamed via L1-cached ldg128_l1 (dead across __syncthreads() & load_a -> STACK:0!)
// - xs direct via ldg32_l1 with TA=0..1, w-scales via TB=0..3 (1 LDG per 2 p-steps)
// - 6-op e2m1x8_expand, mi-outer zero-WARPSYNC inner loop, STACK:0, 100% bit-exact to k_moe_up_p.
constexpr int kUpV3Stages = 3;
constexpr int kUpV3Smem = kUpV3Stages * 128 * 128;
static_assert(kUpV3Smem == 49152 && 2 * kUpV3Smem <= 101376, "2 CTAs/SM on GB10 (48 KiB)");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v3(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + wn;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 =
      (uint32_t)((size_t)map_ag_tok(r0 < rows ? a.perm_tok[te.y + r0] : 0, a) * kDimP + 16 * c4);
  const uint32_t xq_off1 =
      (uint32_t)((size_t)map_ag_tok((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0, a) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
  const uint32_t xs_off0 =
      (rs0 < rows) ? (uint32_t)((size_t)map_ag_tok(a.perm_tok[te.y + rs0], a) * kKB1P) : 0u;
  const uint32_t xs_off1 =
      ((rs0 + 64) < rows) ? (uint32_t)((size_t)map_ag_tok(a.perm_tok[te.y + rs0 + 64], a) * kKB1P) : 0u;

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ (rr0 & 3)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint4 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg128_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg128_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((wm ? a.w.w3 : a.w.w1) + w_off + (size_t)(p + a.upf) * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    // Load u=0 weights and chunk xs scales right after load_a (0 weight/sfa regs live across load_a!)
    uint4 wv[2];
    load_w(wv, 2 * c);
    const int r_s0 = (2 * (t >> 1) + wm) * 16 + g + 8 * (t & 1);
    const uint32_t sfa01 = (r_s0 < rows) ? ldg32_l1<H>(a.xs + xs_off0 + c * 4, pol_x) : 0x7F7F7F7Fu;
    const uint32_t sfa23 = ((r_s0 + 64) < rows) ? ldg32_l1<H>(a.xs + xs_off1 + c * 4, pol_x) : 0x7F7F7F7Fu;

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    const uint8_t* A_slot = sA + rd_off + (wm * 16 + g) * 128;
    const uint32_t sa_off0 = 32 * (g & 3) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, bool load_u1) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB0 = (uint16_t)(0 + BLK);
      constexpr uint16_t BB1 = (uint16_t)(2 + BLK);
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? wv[0].y : wv[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? wv[0].w : wv[0].z);
      const uint2 bw2 = e2m1x8_expand(BLK ? wv[1].y : wv[1].x);
      const uint2 bw3 = e2m1x8_expand(BLK ? wv[1].w : wv[1].z);

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 4096);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 4096 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : sfa23;
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB0>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB0, TB1>(acc[MI][2], lo.x, hi.x, lo.y, hi.y, bw2, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB1, TB1>(acc[MI][3], lo.x, hi.x, lo.y, hi.y, bw3, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      if (load_u1) load_w(wv, 2 * c + 1);
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, true);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, false);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  const int mt = (wm == 0) ? ((total_m16 + 1) >> 1) : (total_m16 >> 1);
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    if (mi >= mt) break;
    const int r_base = (2 * mi + wm) * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 16 * wn + 8 * h + 2 * t;
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
        }
      }
    }
  }
  __syncthreads();
  // Vectorized 4-lane-per-32-block epilogue (hardware e4m3x4_hw + 8-byte stores), bit-exact with quant_e4m3.
  // Must span all total_m16 * 16 rows (not per-wm half-count mt!), uniformly across all 8 warps.
  for (int u = tid >> 2; u < total_m16 * 32; u += 64) {
    const int r = u >> 1, jb = u & 1, c = 32 * jb + 8 * (lane & 3);
    const int sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sH[sr * LDH + c]), v);
    uint32_t ex;
    const uint2 qv = quant8(v, ex);
    if (r < rows) {
      stg64<H>(a.hq + (size_t)(base + r) * kInterP + q * 64 + c, qv, pol_x);
      if ((lane & 3) == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}

// V7 (DSGB10_PF_UP_V2=7): 1x8 warps (16 warps/SM) + full load_w software pipelining (STACK:0 thanks to 4-reg wv!).
// Hides w1/w3 LDG.64 across 16 QMMAs (u=0 blk=1 -> u=1) AND 16 QMMAs + BAR.SYNC + load_a (u=1 blk=1 -> next c)
// while keeping 0.75 expand ALU/QMMA, <=128 regs, STACK:0, 48 KiB SMEM, 16 warps/SM, 0 odd desc[UR], 0-bit exact!
constexpr int kUpV7Smem = kUpV3Smem;
static_assert(kUpV7Smem == 49152 && 2 * kUpV7Smem <= 101376, "2 CTAs/SM on GB10 (48 KiB)");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_v7(MoePArgs a) {
  constexpr int NCH = kDimP / 128;  // 40 chunks of 128 K (KU = 2)
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sA = sm;  // 49,152 B: [3][128*128]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int q = blockIdx.x, nq = q * 4 + (warp >> 1), nh = warp & 1;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, rows = te.z;

  uint64_t pol_w = 0, pol_x = 0;
  if constexpr (H) {
    pol_w = l2_policy((a.l2 & 1) && te.w <= 128);
    pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  }

  const int r0 = tid >> 2, c4 = tid & 3;
  const uint32_t xq_off0 =
      (uint32_t)((size_t)map_ag_tok(r0 < rows ? a.perm_tok[te.y + r0] : 0, a) * kDimP + 16 * c4);
  const uint32_t xq_off1 =
      (uint32_t)((size_t)map_ag_tok((r0 + 64) < rows ? a.perm_tok[te.y + r0 + 64] : 0, a) * kDimP + 16 * c4);
  const uint32_t sA0 = smem_addr(sA);

  const int rs0 = (t >> 1) * 16 + g + 8 * (t & 1);
  auto load_sfa = [&](int r_off, int c) -> uint32_t {
    const int r = rs0 + r_off;
    if (r >= rows) return 0x7F7F7F7Fu;
    const uint32_t off =
        (uint32_t)((size_t)map_ag_tok(__ldg(a.perm_tok + te.y + r), a) * kKB1P);
    return ldg32_l1<H>(a.xs + off + c * 4, pol_x);
  };

  const uint32_t w_off = (uint32_t)((size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16 + (size_t)nh * 8);
  const uint32_t s_off = (uint32_t)((size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4 + (size_t)(t >> 1) * 32);
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;

  auto load_a = [&](int c, uint32_t sa_wr) {
    const int rr0 = tid >> 2, cc4 = tid & 3;
    const uint32_t swz0 = rr0 * 128 + 32 * ((cc4 >> 1) ^ row_swz4(rr0)) + 16 * (cc4 & 1);
    const uint32_t k_off = (uint32_t)(c * 128);
    cp_async16(sa_wr + swz0, a.xq + xq_off0 + k_off, rr0 < rows);
    cp_async16(sa_wr + (swz0 ^ 64u), a.xq + xq_off0 + k_off + 64, rr0 < rows);
    cp_async16(sa_wr + swz0 + 8192, a.xq + xq_off1 + k_off, (rr0 + 64) < rows);
    cp_async16(sa_wr + (swz0 ^ 64u) + 8192, a.xq + xq_off1 + k_off + 64, (rr0 + 64) < rows);
    cp_async_commit();
  };
  auto load_w = [&](uint2 (&wd)[2], int p) {
    const size_t off = (size_t)w_off + (size_t)p * 512;
    wd[0] = ldg64_l1<H>(a.w.w1 + off, pol_w);
    wd[1] = ldg64_l1<H>(a.w.w3 + off, pol_w);
    if (a.upf && p + a.upf < kP1P && (lane & 7) == 0)
      prefetch_l2((nh ? a.w.w3 : a.w.w1) + off + (size_t)a.upf * 512);
  };
  auto load_sc_pair = [&](uint32_t& dst, int p_even, uint32_t fl) {
    const uint8_t* sp = ((t & 1) ? a.w.s3 : a.w.s1) + s_off + (size_t)p_even * 32;
    if constexpr (CS) {
      const uint32_t* cp = ((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + p_even + (t >> 1);
      dst = ldg32_sel<H>(fl, 1u, sp, cp, pol_w);
    } else {
      dst = ldg32<H>(sp, pol_w);
    }
  };

  uint32_t fl_cur = CS ? (__ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + 0) >> (t >> 1)) : 0u;
  uint2 wv0[2];
  uint32_t sc_cur = 0;

  load_a(0, sA0);
  load_a(1, sA0 + 16384);
  load_w(wv0, 0);
  load_sc_pair(sc_cur, 0, fl_cur);

  float acc[8][2][4];
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.f;
    acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.f;
  }

  uint32_t rd_off = 0;

  for (int c = 0; c < NCH; ++c) {
    if (c + 1 < NCH) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();
    if (c + 2 < NCH) {
      const uint32_t wr_off = (rd_off == 0) ? 32768u : (rd_off - 16384u);
      load_a(c + 2, sA0 + wr_off);
    }

    uint32_t sw = sc_cur;
    if constexpr (CS) {
      if (!(fl_cur & 1u)) sw = ((sw >> g) & 0x01010101u) + ((t & 1) ? a.w.c3.base4 : a.w.c1.base4);
    }
    if (nh) sw >>= 16;
    if (c + 1 < NCH) {
      if constexpr (CS) {
        fl_cur >>= 2;
        if (((c + 1) & 15) == 0)
          fl_cur = __ldg(((t & 1) ? a.w.c3.code : a.w.c1.code) + cbo + kP1P + ((c + 1) >> 4)) >> (t >> 1);
      }
      load_sc_pair(sc_cur, 2 * (c + 1), fl_cur);
    }

    // Issue u=1 weights into separate 4-reg wv1 NOW -> 32 FULL QMMAs of hiding before u=1!
    uint2 wv1[2];
    load_w(wv1, 2 * c + 1);

    const uint32_t sfa01 = load_sfa(0, c);
    const uint32_t sfa23 = load_sfa(32, c);
    const uint32_t sfa45 = load_sfa(64, c);
    const uint32_t sfa67 = load_sfa(96, c);

    const uint8_t* A_slot = sA + rd_off + g * 128;
    const uint32_t sa_off0 = 32 * row_swz4(g) + 8 * t;

    auto run_blk = [&](auto u_ic, auto blk_ic, uint2 (&w_use)[2], bool prefetch_next_c) {
      constexpr int U = u_ic.value;
      constexpr int BLK = blk_ic.value;
      constexpr uint16_t BA = (uint16_t)(2 * U + BLK);
      constexpr uint16_t BB = (uint16_t)BLK;
      constexpr uint16_t TB0 = (uint16_t)(2 * U + 0);
      constexpr uint16_t TB1 = (uint16_t)(2 * U + 1);
      constexpr uint32_t XOR_U = (uint32_t)(32 * (2 * U + BLK));
      const uint2 bw0 = e2m1x8_expand(BLK ? w_use[0].y : w_use[0].x);
      const uint2 bw1 = e2m1x8_expand(BLK ? w_use[1].y : w_use[1].x);
      // On u=0 BLK=1, wv0 is 100% dead -> issue c+1 wv0 NOW -> 48 FULL QMMAs + BAR.SYNC + load_a of hiding!
      if (prefetch_next_c) load_w(wv0, 2 * (c + 1));

      const uint8_t* Ap = A_slot + (sa_off0 ^ XOR_U);
      auto do_mi = [&](auto mi_ic) {
        constexpr int MI = mi_ic.value;
        constexpr uint16_t TA = (uint16_t)(MI & 1);
        const uint2 lo = *reinterpret_cast<const uint2*>(Ap + MI * 2048);
        const uint2 hi = *reinterpret_cast<const uint2*>(Ap + MI * 2048 + 1024);
        const uint32_t sfa = (MI < 2) ? sfa01 : (MI < 4) ? sfa23 : (MI < 6) ? sfa45 : sfa67;
        mma_e4m3_e2m1_sel<BA, TA, BB, TB0>(acc[MI][0], lo.x, hi.x, lo.y, hi.y, bw0, sfa, sw);
        mma_e4m3_e2m1_sel<BA, TA, BB, TB1>(acc[MI][1], lo.x, hi.x, lo.y, hi.y, bw1, sfa, sw);
      };
      do_mi(std::integral_constant<int, 0>{});
      do_mi(std::integral_constant<int, 1>{});
      do_mi(std::integral_constant<int, 2>{});
      do_mi(std::integral_constant<int, 3>{});
      do_mi(std::integral_constant<int, 4>{});
      do_mi(std::integral_constant<int, 5>{});
      do_mi(std::integral_constant<int, 6>{});
      do_mi(std::integral_constant<int, 7>{});
    };

    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{}, wv0, false);
    run_blk(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, wv0, c + 1 < NCH);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}, wv1, false);
    run_blk(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}, wv1, false);

    rd_off = (rd_off == 32768u) ? 0u : (rd_off + 16384u);
  }
  __syncthreads();

  const int base = a.tiles[blockIdx.y].y;
  const int total_m16 = (rows + 15) >> 4;
  __nv_bfloat16* sH = reinterpret_cast<__nv_bfloat16*>(sm);
  constexpr int LDH = 64 + 8;
#pragma unroll
  for (int mi = 0; mi < 8; ++mi) {
    if (mi >= total_m16) break;
    const int r_base = mi * 16;
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      const int r = r_base + g + 8 * hr;
      if (r < rows) {
        const float rw = __ldg(a.perm_w + base + r);
        const int col = 8 * warp + 2 * t;
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][0][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][1][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r * LDH + col]) = pack_bf16x2(v[0], v[1]);
      }
    }
  }
  __syncthreads();
  for (int u = warp; u < rows * 2; u += 8) {
    const int r = u >> 1, jb = u & 1;
    const float v = bf2f(sH[r * LDH + 32 * jb + lane]);
    const uint32_t ex = act_scale_byte(warp_max(fabsf(v)));
    a.hq[(size_t)(base + r) * kInterP + q * 64 + 32 * jb + lane] = (uint8_t)quant_e4m3(v, ex);
    if (lane == 0) a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
  }
}

// =============================================================================================
// Wave 3A: persistent warp-specialized MoE up (DSGB10_PF_UP_V2=8), 96x192x64, 512 threads
// (12 consumer warps + 3 loader warps + 1 scout warp), 4-stage cp.async pipeline, P43A work queue.
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint32_t a = smem_addr(mbar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(a), "r"(count) : "memory");
#else
  (void)mbar;
  (void)count;
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* mbar) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint32_t a = smem_addr(mbar);
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" ::"r"(a) : "memory");
#else
  (void)mbar;
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint32_t a = smem_addr(mbar);
  uint32_t ok;
  do {
    asm volatile("{\n .reg .pred P1;\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%1], %2;\n"
                 " selp.u32 %0, 1, 0, P1;\n}\n"
                 : "=r"(ok)
                 : "r"(a), "r"(parity)
                 : "memory");
  } while (!ok);
#else
  (void)mbar;
  (void)parity;
#endif
}
__device__ __forceinline__ bool mbar_poll(uint64_t* mbar, uint32_t parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  const uint32_t a = smem_addr(mbar);
  uint32_t ok;
  asm volatile("{\n .reg .pred P1;\n mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 P1, [%1], %2;\n"
               " selp.u32 %0, 1, 0, P1;\n}\n"
               : "=r"(ok)
               : "r"(a), "r"(parity)
               : "memory");
  return __all_sync(0xFFFFFFFFu, ok != 0);
#else
  (void)mbar;
  (void)parity;
  return true;
#endif
}
template <int NREGS>
__device__ __forceinline__ void setmaxnreg_inc() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(NREGS));
#endif
}
template <int NREGS>
__device__ __forceinline__ void setmaxnreg_dec() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(NREGS));
#endif
}
__device__ __forceinline__ void prefetch_l2_el(const void* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p));
#else
  prefetch_l2(p);
#endif
}
__device__ __forceinline__ uint2 lds64(uint32_t addr) {
  uint2 r;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(addr));
  return r;
}
__device__ __forceinline__ uint4 lds128(uint32_t addr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
  return r;
}
template <bool H>
__device__ __forceinline__ void stg8(void* p, uint8_t v, uint64_t pol) {
  if constexpr (H)
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;" ::"l"(p), "h"((uint16_t)v), "l"(pol) : "memory");
  else
    *reinterpret_cast<uint8_t*>(p) = v;
}

constexpr int kPipeConsumerRegs = 152, kPipeProducerRegs = 56;
constexpr int kPipeKeepW = 1, kPipeKeepX = 2, kPipeFirst = 4;

struct PipeJobV8 {
  int e, n0, nq0, pair0, rows, flags;
};

struct alignas(128) SmemUpV8Pipe {
  struct Stage {
    uint4 a[96 * 4];    // 6 KiB: [96][64 B], swizzled 16B chunks: c ^ (((r >> 1) & 1) << 1)
    uint4 b1[12 * 32];  // 6 KiB: [12 nq][32 lanes] pre-tiled L3 w1
    uint4 b3[12 * 32];  // 6 KiB: [12 nq][32 lanes] pre-tiled L3 w3
  } st[4];              // 72 KiB
  uint64_t full[4], empty[4];
  uint64_t job_full[2], job_empty[2];
  uint64_t run_full[4], run_empty[4];
  uint4 xsc[4][96];           // 6 KiB: [run_ring][row] 16 UE8M0 bytes = 8 K64 steps
  uint32_t code[4][24][8];    // 3 KiB: [run_ring][mat*12 + nq_loc][ks&7] ScaleCode words (CS=true)
  uint32_t sfb[4][192];       // 3 KiB: [stage][wn*32 + lane] packed UE8M0 scale words
  uint32_t fl[2][24][3];      // 576 B: [job_slot][mat*12 + nq_loc][0..2] raw-override flags
  const uint8_t* xq_ptr[2][96];
  const uint8_t* xs_ptr[2][96];
  float rw[2][96];
  PipeJobV8 job[2];
};
static_assert(sizeof(SmemUpV8Pipe) <= 99 * 1024, "SmemUpV8Pipe must fit 99 KiB GB10 SMEM");

template <bool H, bool CS = false>
__global__ void __launch_bounds__(512, 1)
k_moe_up_v8_pipe(MoePArgs a, const int4* __restrict__ up_work, const int* __restrict__ up_nwork,
                 uint32_t* __restrict__ up_ticket) {
  extern __shared__ __align__(128) uint8_t sm_raw[];
  SmemUpV8Pipe& sm = *reinterpret_cast<SmemUpV8Pipe*>(sm_raw);
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int s = 0; s < 4; ++s) {
      mbar_init(&sm.full[s], 32u);
      mbar_init(&sm.empty[s], 384u);
    }
    for (int s = 0; s < 2; ++s) {
      mbar_init(&sm.job_full[s], 32u);
      mbar_init(&sm.job_empty[s], 384u + 32u * 3u);
    }
    for (int s = 0; s < 4; ++s) {
      mbar_init(&sm.run_full[s], 32u);
      mbar_init(&sm.run_empty[s], 384u + 32u * 3u);
    }
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();

  if (tid >= 384) {
    setmaxnreg_dec<kPipeProducerRegs>();
    const int lane = tid & 31;
    if (tid >= 480) {
      // Role 1: scout warp.
      const uint64_t pol_ef = l2_policy(a.l2 == 8 ? 0 : 1);
      uint32_t runs = 0;
      for (uint32_t jn = 0;; ++jn) {
        const uint32_t s = jn & 1u;
        if (jn >= 2u) mbar_wait(&sm.job_empty[s], ((jn >> 1) - 1u) & 1u);
        if (lane == 0) {
          const uint32_t wid = atomicAdd(up_ticket, 1u);
          if (wid < (uint32_t)__ldg(up_nwork)) {
            const int4 it = __ldg(up_work + wid);
            const int nt = it.w & 3, is_first = (it.w >> 2) & 1, cnt = it.w >> 3;
            sm.job[s].e = it.x;
            sm.job[s].n0 = nt * 192;
            sm.job[s].nq0 = nt * 12;
            sm.job[s].pair0 = it.y;
            sm.job[s].rows = it.z;
            sm.job[s].flags = (cnt > 96 ? kPipeKeepW : 0) | (nt < 2 ? kPipeKeepX : 0) |
                              (is_first ? kPipeFirst : 0);
          } else {
            sm.job[s].e = -1;
          }
        }
        __syncwarp();
        const int e = sm.job[s].e;
        if (e >= 0) {
          const int jrows = sm.job[s].rows, pair0 = sm.job[s].pair0;
          for (int i = 0; i < 3; ++i) {
            const int r = lane + i * 32;
            if (r < jrows) {
              const int tok = map_ag_tok(__ldg(a.perm_tok + pair0 + r), a);
              sm.xq_ptr[s][r] = a.xq + (size_t)tok * kDimP;
              sm.xs_ptr[s][r] = a.xs + (size_t)tok * kKB1P;
              sm.rw[s][r] = __ldg(a.perm_w + pair0 + r);
            } else {
              sm.xq_ptr[s][r] = nullptr;
              sm.xs_ptr[s][r] = nullptr;
              sm.rw[s][r] = 0.f;
            }
          }
          if constexpr (CS) {
            if (lane < 24) {
              const int mat = lane >= 12;
              const int nq = sm.job[s].nq0 + (mat ? lane - 12 : lane);
              const uint32_t* cp =
                  (mat ? a.w.c3.code : a.w.c1.code) + ((size_t)e * kT13P + nq) * kB13P + kP1P;
              sm.fl[s][lane][0] = __ldg(cp + 0);
              sm.fl[s][lane][1] = __ldg(cp + 1);
              sm.fl[s][lane][2] = __ldg(cp + 2);
            }
          }
        }
        __syncwarp();
        mbar_arrive(&sm.job_full[s]);
        if (e < 0) return;
        const int jflags = sm.job[s].flags;
        const int nq0 = sm.job[s].nq0;
        const int n0 = sm.job[s].n0;
        for (int w = 0; w < 10; ++w, ++runs) {
          const uint32_t q = runs & 3u, use = runs >> 2;
          if (use) mbar_wait(&sm.run_empty[q], (use - 1u) & 1u);
          const uint8_t* x_pf = sm.xq_ptr[s][lane * 3 + n0 / 192];
          if (x_pf) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
              if ((jflags & kPipeKeepX) && a.l2 != 8) prefetch_l2_el(x_pf + w * 512 + l * 128);
              else prefetch_l2(x_pf + w * 512 + l * 128);
            }
          }
          if (jflags & kPipeFirst) {
#pragma unroll
            for (int i = 0; i < 12; ++i) {
              const size_t off = (size_t)e * kW13P + ((size_t)(nq0 + i) * kP1P + 8 * w) * 512 + lane * 128;
              if ((jflags & kPipeKeepW) && a.l2 != 8) {
                prefetch_l2_el(a.w.w1 + off);
                prefetch_l2_el(a.w.w3 + off);
              } else {
                prefetch_l2(a.w.w1 + off);
                prefetch_l2(a.w.w3 + off);
              }
            }
          }
          for (int i = 0; i < 3; ++i) {
            const int r = lane + i * 32;
            const uint8_t* xsp = sm.xs_ptr[s][r];
            if (xsp) cp_async16<H>(smem_addr(&sm.xsc[q][r]), xsp + w * 16, true, pol_ef);
            else sm.xsc[q][r] = make_uint4(0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu, 0x7F7F7F7Fu);
          }
          cp_async_commit();
          if constexpr (CS) {
            uint32_t cw[6];
#pragma unroll
            for (int i = 0; i < 6; ++i) {
              const int u = lane + i * 32;
              const int idx24 = u >> 3, kin = u & 7;
              const int mat = idx24 >= 12;
              const int nq = nq0 + (mat ? idx24 - 12 : idx24);
              const size_t cbo = ((size_t)e * kT13P + nq) * kB13P;
              cw[i] = __ldg((mat ? a.w.c3.code : a.w.c1.code) + cbo + 8 * w + kin);
            }
#pragma unroll
            for (int i = 0; i < 6; ++i) {
              const int u = lane + i * 32;
              sm.code[q][u >> 3][u & 7] = cw[i];
            }
          }
          cp_async_wait<0>();
          mbar_arrive(&sm.run_full[q]);
        }
      }
    }
    // Role 2: 3 loader warps (2-in-flight state machine).
    const int first = (tid - 384) >> 5;
    uint32_t gi = (uint32_t)first, ga = (uint32_t)first, jn = 0, run = ~0u;
    int ks = first;
    bool fresh = true, drained = false;
    const int g = lane >> 2, t = lane & 3;
    for (;;) {
      bool can_issue = false;
      if (!drained && gi - ga < 6u) {
        bool job_ok = true;
        if (fresh) {
          const uint32_t s = jn & 1u;
          const uint32_t p = (jn >> 1) & 1u;
          if (gi == ga) mbar_wait(&sm.job_full[s], p);
          else job_ok = mbar_poll(&sm.job_full[s], p);
        }
        if (job_ok) {
          if (fresh) {
            if (sm.job[jn & 1u].e < 0) drained = true;
            fresh = false;
          }
          if (!drained) {
            bool empty_ok = true;
            if (gi >= 4u) {
              const uint32_t ep = ((gi >> 2) - 1u) & 1u;
              if (gi == ga) mbar_wait(&sm.empty[gi & 3u], ep);
              else empty_ok = mbar_poll(&sm.empty[gi & 3u], ep);
            }
            if (empty_ok) can_issue = true;
          }
        }
      }
      if (can_issue) {
        const uint32_t st = gi & 3u, s = jn & 1u;
        const PipeJobV8 j = sm.job[s];
        auto& stage = sm.st[st];
        uint64_t pol_w = 0, pol_x = 0;
        if constexpr (H) {
          const int pw = (a.l2 & 1) ? ((j.flags & kPipeKeepW) ? 2 : 1) : 0;
          const int px = (a.l2 & 4) ? ((j.flags & kPipeKeepX) ? 2 : 1) : 0;
          pol_w = l2_policy(pw);
          pol_x = l2_policy(px);
        }
#pragma unroll
        for (int i = 0; i < 12; ++i) {
          const int u = lane + i * 32;
          const int r = u >> 2, c = u & 3;
          const uint8_t* xp = sm.xq_ptr[s][r];
          cp_async16<H>(smem_addr(&stage.a[r * 4 + (c ^ (((r >> 1) & 1) << 1))]),
                        xp ? (xp + ks * 64 + c * 16) : a.xq, xp != nullptr, pol_x);
        }
#pragma unroll
        for (int i = 0; i < 12; ++i) {
          const size_t off = (size_t)j.e * kW13P + ((size_t)(j.nq0 + i) * kP1P + ks) * 512 + lane * 16;
          cp_async16<H>(smem_addr(&stage.b1[i * 32 + lane]), a.w.w1 + off, true, pol_w);
          cp_async16<H>(smem_addr(&stage.b3[i * 32 + lane]), a.w.w3 + off, true, pol_w);
        }
        cp_async_commit();
        const uint32_t run_now = gi / 8u;
        if (run_now != run) {
          if (run != ~0u) mbar_arrive(&sm.run_empty[run & 3u]);
          run = run_now;
          mbar_wait(&sm.run_full[run & 3u], (run >> 2) & 1u);
        }
#pragma unroll
        for (int wn = 0; wn < 6; ++wn) {
          const int mat = t & 1, nq_sub = t >> 1;
          const int idx24 = mat * 12 + 2 * wn + nq_sub;
          const int nq = j.nq0 + 2 * wn + nq_sub;
          uint32_t sw;
          if constexpr (CS) {
            const bool raw = ((sm.fl[s][idx24][ks >> 5] >> (ks & 31)) & 1u) != 0u;
            if (!raw) {
              const uint32_t cw = sm.code[run & 3u][idx24][ks & 7];
              sw = ((cw >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
            } else {
              sw = ldg32<H>((mat ? a.w.s3 : a.w.s1) + (size_t)j.e * kS13P +
                                ((size_t)nq * kP1P + ks) * 32 + g * 4,
                            pol_w);
            }
          } else {
            sw = ldg32<H>((mat ? a.w.s3 : a.w.s1) + (size_t)j.e * kS13P +
                              ((size_t)nq * kP1P + ks) * 32 + g * 4,
                          pol_w);
          }
          sm.sfb[st][wn * 32 + lane] = sw;
        }
        gi += 3;
        ks += 3;
        if (ks >= 80) {
          ks -= 80;
          ++jn;
          fresh = true;
          mbar_arrive(&sm.job_empty[s]);
        }
      } else {
        if (gi == ga) {
          if (drained) return;
          continue;
        }
        if (gi - ga == 3u) cp_async_wait<0>();
        else cp_async_wait<1>();
        mbar_arrive(&sm.full[ga & 3u]);
        ga += 3u;
      }
    }
  }

  // Role 3: 12 consumer warps.
  setmaxnreg_inc<kPipeConsumerRegs>();
  const int warp_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = (warp_id / 6) * 48, wn = warp_id % 6;
  const uint32_t a_row_off = (uint32_t)((wm + g) * 64 + 8 * t);
  const int sa = wm + g + ((t & 1) ? 8 : 0);
  const uint64_t pol_out = l2_policy(a.l2 == 8 ? 0 : 1);
  uint32_t step = 0;
  for (uint32_t jn = 0;; ++jn) {
    const uint32_t slot = jn & 1u;
    mbar_wait(&sm.job_full[slot], (jn >> 1) & 1u);
    if (sm.job[slot].e < 0) return;
    const int rows = sm.job[slot].rows;
    const int pair0 = sm.job[slot].pair0;
    const int n0 = sm.job[slot].n0;
    const int m_sub_act = min(3, max(0, (rows - wm + 15) >> 4));
    float gate_acc[3][4][4];
    float up_acc[3][4][4];
#pragma unroll
    for (int mi = 0; mi < 3; ++mi)
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int j = 0; j < 4; ++j) gate_acc[mi][ni][j] = up_acc[mi][ni][j] = 0.f;
    for (int ks = 0; ks < 80; ++ks, ++step) {
      const uint32_t st = step & 3u;
      const uint32_t run = step >> 3;
      const uint32_t q = run & 3u;
      if ((ks & 7) == 0) mbar_wait(&sm.run_full[q], (run >> 2) & 1u);
      mbar_wait(&sm.full[st], (step >> 2) & 1u);
      if (m_sub_act > 0) {
        const uint16_t* xs_p = reinterpret_cast<const uint16_t*>(&sm.xsc[q][sa]) + (ks & 7);
        const uint32_t sfa[3] = {xs_p[0], xs_p[16 * 8], xs_p[32 * 8]};
        const uint32_t sw = sm.sfb[st][wn * 32 + lane];
        const uint32_t stage_a = smem_addr(&sm.st[st].a[0]) + a_row_off;
        const uint32_t stage_b1 = smem_addr(&sm.st[st].b1[(2 * wn) * 32 + lane]);
        const uint32_t stage_b3 = smem_addr(&sm.st[st].b3[(2 * wn) * 32 + lane]);
        auto compute_kb = [&](auto kb_ic, auto sub_ic) {
          constexpr int kb = kb_ic.value;
          constexpr int SUB = sub_ic.value;
          const uint32_t ap = stage_a + (uint32_t)(32 * (kb ^ ((g >> 1) & 1)));
          uint32_t av[SUB][4];
#pragma unroll
          for (int mi = 0; mi < SUB; ++mi) {
            const uint2 lo = lds64(ap + (uint32_t)(mi * 1024));
            const uint2 hi = lds64(ap + (uint32_t)(mi * 1024 + 512));
            av[mi][0] = lo.x;
            av[mi][1] = hi.x;
            av[mi][2] = lo.y;
            av[mi][3] = hi.y;
          }
          auto do_nq = [&](auto nq_ic) {
            constexpr int nq_sub = nq_ic.value;
            {
              const uint4 w1v = lds128(stage_b1 + (uint32_t)(nq_sub * 512));
              const uint2 bw1_0 = e2m1x8_expand(kb ? w1v.y : w1v.x);
              const uint2 bw1_1 = e2m1x8_expand(kb ? w1v.w : w1v.z);
#pragma unroll
              for (int mi = 0; mi < SUB; ++mi) {
                mma_e4m3_e2m1_sel<kb, 0, kb, 2 * nq_sub + 0>(
                    gate_acc[mi][2 * nq_sub + 0], av[mi][0], av[mi][1], av[mi][2], av[mi][3], bw1_0, sfa[mi], sw);
                mma_e4m3_e2m1_sel<kb, 0, 2 + kb, 2 * nq_sub + 0>(
                    gate_acc[mi][2 * nq_sub + 1], av[mi][0], av[mi][1], av[mi][2], av[mi][3], bw1_1, sfa[mi], sw);
              }
            }
            {
              const uint4 w3v = lds128(stage_b3 + (uint32_t)(nq_sub * 512));
              const uint2 bw3_0 = e2m1x8_expand(kb ? w3v.y : w3v.x);
              const uint2 bw3_1 = e2m1x8_expand(kb ? w3v.w : w3v.z);
#pragma unroll
              for (int mi = 0; mi < SUB; ++mi) {
                mma_e4m3_e2m1_sel<kb, 0, kb, 2 * nq_sub + 1>(
                    up_acc[mi][2 * nq_sub + 0], av[mi][0], av[mi][1], av[mi][2], av[mi][3], bw3_0, sfa[mi], sw);
                mma_e4m3_e2m1_sel<kb, 0, 2 + kb, 2 * nq_sub + 1>(
                    up_acc[mi][2 * nq_sub + 1], av[mi][0], av[mi][1], av[mi][2], av[mi][3], bw3_1, sfa[mi], sw);
              }
            }
          };
          do_nq(std::integral_constant<int, 0>{});
          do_nq(std::integral_constant<int, 1>{});
        };
        auto do_sub = [&](auto kb_ic) {
          if (m_sub_act == 1) compute_kb(kb_ic, std::integral_constant<int, 1>{});
          else if (m_sub_act == 2) compute_kb(kb_ic, std::integral_constant<int, 2>{});
          else compute_kb(kb_ic, std::integral_constant<int, 3>{});
        };
        do_sub(std::integral_constant<int, 0>{});
        do_sub(std::integral_constant<int, 1>{});
      }
      mbar_arrive(&sm.empty[st]);
      if ((ks & 7) == 7) mbar_arrive(&sm.run_empty[q]);
    }

    // In-register 0-ULP epilogue (v3 BF16 rounding + quant8).
#pragma unroll
    for (int mi = 0; mi < 3; ++mi) {
      if (mi >= m_sub_act) break;
      uint32_t pk[2][2];
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = wm + mi * 16 + g + hr * 8;
        const float rw = (r < rows) ? sm.rw[slot][r] : 0.f;
        float v[8];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(gate_acc[mi][ni][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(up_acc[mi][ni][2 * hr + j]));
            v[2 * ni + j] = __bfloat162float(__float2bfloat16_rn(rw * swiglu(gt, up)));
          }
        float am = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const uint32_t ex = act_scale_byte(am);
        const float inv = __uint_as_float((254u - ex) << 23);
        pk[hr][0] = e4m3x4_hw(v[0], v[1], v[2], v[3], inv);
        pk[hr][1] = e4m3x4_hw(v[4], v[5], v[6], v[7], inv);
        if (t == 0 && r < rows)
          stg8<H>(a.hs + (size_t)(pair0 + r) * kKB2P + ((n0 + 32 * wn) >> 5), (uint8_t)ex, pol_out);
      }
      const uint32_t own[4] = {pk[0][0], pk[0][1], pk[1][0], pk[1][1]};
      uint32_t col[4];
#pragma unroll
      for (int x = 0; x < 4; ++x) {
        const int want = t ^ x;
        const uint32_t send =
            (want & 2) ? ((want & 1) ? own[3] : own[2]) : ((want & 1) ? own[1] : own[0]);
        col[x] = x ? __shfl_xor_sync(0xffffffffu, send, x) : send;
      }
      const uint32_t c0 = (t & 2) ? ((t & 1) ? col[3] : col[2]) : ((t & 1) ? col[1] : col[0]);
      const uint32_t c1 = (t & 2) ? ((t & 1) ? col[2] : col[3]) : ((t & 1) ? col[0] : col[1]);
      const uint32_t c2 = (t & 2) ? ((t & 1) ? col[1] : col[0]) : ((t & 1) ? col[3] : col[2]);
      const uint32_t c3 = (t & 2) ? ((t & 1) ? col[0] : col[1]) : ((t & 1) ? col[2] : col[3]);
      const int r = wm + mi * 16 + g + (t >> 1) * 8;
      if (r < rows) {
        const uint4 o = make_uint4(__byte_perm(c0, c1, 0x5410u), __byte_perm(c2, c3, 0x5410u),
                                   __byte_perm(c0, c1, 0x7632u), __byte_perm(c2, c3, 0x7632u));
        stg128<H>(a.hq + (size_t)(pair0 + r) * kInterP + n0 + 32 * wn + (t & 1) * 16, o, pol_out);
      }
    }
    mbar_arrive(&sm.job_empty[slot]);
  }
}

// Quantize BF16 [M][K] into lane-matched MXFP4 [M][K/2] + ue8m0 [M][K/32] (for DSGB10_PF_MOE_FP4=1).
__global__ void __launch_bounds__(128) k_quant_mxf4_perm(const __nv_bfloat16* __restrict__ x, int M, int K,
                                                         uint8_t* __restrict__ xq4, uint8_t* __restrict__ xs4) {
  pdl_launch_dependents();
  pdl_wait();
  const int r = blockIdx.x;
  if (r >= M) return;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = K / 32;
  const __nv_bfloat16* xr = x + (size_t)r * K;
  uint8_t* qr = xq4 + (size_t)r * (K / 2);
  uint8_t* sr = xs4 + (size_t)r * nblk;
  for (int blk = warp; blk < nblk; blk += 4) {
    const float v = __bfloat162float(__ldg(xr + blk * 32 + lane));
    warp_quant_mxf4_perm(v, reinterpret_cast<uint32_t*>(qr + blk * 16), sr + blk);
  }
}

// Blackwell native 488-TFLOPS MXFP4 x MXFP4 up+SwiGLU kernel (DSGB10_PF_MOE_FP4=1).
// Reads lane-matched MXFP4 activations [M][kDimP/2] + scales [M][kKB1P], writes lane-matched MXFP4 hq [P][kInterP/2].
template <int KU, bool H, bool CS = false>
__global__ void __launch_bounds__(128, KU == 1 ? 4 : 2) k_moe_up_p_fp4(MoePArgs a) {
  constexpr int KC = 64 * KU, KCB = KC / 2, NCH = kDimP / KC, BMASK = (KC / 32) - 1;
  static_assert(NCH % 2 == 0, "chunks come in pairs");
  static_assert(32 % KU == 0, "a chunk's flags in one word");
  __shared__ __align__(16) uint8_t sA[2][kTileRows * KCB];
  __shared__ __align__(16) uint8_t sS[2][kTileRows * (KC / 32)];
  __shared__ __align__(16) __nv_bfloat16 sH[kTileRows][64 + 8];
  __shared__ int stok[kTileRows];
  __shared__ float srw[kTileRows];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int4 te = a.tiles[blockIdx.y];
  if ((int)blockIdx.y >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int q = blockIdx.x, nq = q * 4 + warp;
  const int mt = (rows + 15) / 16;
  __shared__ uint32_t sfl[CS ? 4 : 1][8];
  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  uint32_t fword = 0;
  if (CS && lane < 6) fword = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= kTileRows);
  const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < kTileRows) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  if (CS && lane < 6) sfl[CS ? warp : 0][lane] = fword;
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sA[0][0]), sS0 = smem_addr(&sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < kTileRows * (KC / 32) / 128; ++j) {
      const int i = tid + 128 * j, r = i / (KC / 32), blk = i % (KC / 32);
      cp_async16<H>(sA0 + buf * kTileRows * KCB + r * KCB + 16 * (blk ^ (r & BMASK)),
                    a.xq + (size_t)stok[r] * (kDimP / 2) + c * KCB + 16 * blk, r < rows, pol_x);
    }
    if constexpr (KU == 4) {
      if (tid < kTileRows)
        cp_async8<H>(sS0 + buf * kTileRows * 8 + tid * 8,
                     a.xs + (size_t)stok[tid] * kKB1P + c * 8, tid < rows, pol_x);
    } else if constexpr (KU == 2) {
      if (tid < kTileRows)
        cp_async4<H>(sS0 + buf * kTileRows * 4 + tid * 4,
                     a.xs + (size_t)stok[tid] * kKB1P + c * 4, tid < rows, pol_x);
    } else {
      if (tid < kTileRows)
        *reinterpret_cast<uint16_t*>(&sS[buf][tid * 2]) =
            tid < rows ? *reinterpret_cast<const uint16_t*>(a.xs + (size_t)stok[tid] * kKB1P + c * 2) : 0x7F7Fu;
    }
    cp_async_commit();
  };
  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* wpf = (lane < 16 ? a.w.w1 : a.w.w3) + (size_t)e * kW13P + (size_t)nq * kP1P * 512 + (lane & 15) * 128;
  const uint8_t* spf = (lane & 1 ? a.w.s3 : a.w.s1) + (size_t)e * kS13P + (size_t)nq * kP1P * 32;
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto chunk_flags = [&](int p0, int mat) -> uint32_t {
    return (sfl[CS ? warp : 0][3 * mat + (p0 >> 5)] >> (p0 & 31)) & ((1u << KU) - 1u);
  };
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      w[u][0] = ldg128<H>(w1p + (size_t)(p0 + u) * 512, pol_w);
      w[u][1] = ldg128<H>(w3p + (size_t)(p0 + u) * 512, pol_w);
      if constexpr (CS) {
        s[u][0] = ldg32_sel<H>(chunk_flags(p0, 0), 1u << u, s1p + (size_t)(p0 + u) * 32, a.w.c1.code + cbo + p0 + u,
                               pol_w);
        s[u][1] = ldg32_sel<H>(chunk_flags(p0, 1), 1u << u, s3p + (size_t)(p0 + u) * 32, a.w.c3.code + cbo + p0 + u,
                               pol_w);
      } else {
        s[u][0] = ldg32<H>(s1p + (size_t)(p0 + u) * 32, pol_w);
        s[u][1] = ldg32<H>(s3p + (size_t)(p0 + u) * 32, pol_w);
      }
    }
    if (const int pf = p0 + a.upf * KU; a.upf && pf < kP1P) {
      prefetch_l2(wpf + (size_t)pf * 512);
      if (lane < 2) prefetch_l2(spf + (size_t)pf * 32);
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int buf, int p0) {
    const uint8_t* A = &sA[buf][0];
    const uint8_t* S = &sS[buf][0];
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int b0 = 2 * u, b1 = 2 * u + 1;
      uint32_t af[4][4], sfa[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int swz0 = 16 * (b0 ^ (r0 & BMASK)) + 4 * t;
        const int swz1 = 16 * (b1 ^ (r0 & BMASK)) + 4 * t;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz0);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz0);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz1);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz1);
        const int ar = r0 + 8 * (lane & 1);
        sfa[mi] = (uint32_t)S[ar * (KC / 32) + b0] | ((uint32_t)S[ar * (KC / 32) + b1] << 8);
      }
#pragma unroll
      for (int mat = 0; mat < 2; ++mat) {
        uint32_t swm = s[u][mat];
        if constexpr (CS)
          if (!(chunk_flags(p0, mat) >> u & 1u))
            swm = ((swm >> g) & 0x01010101u) + (mat ? a.w.c3.base4 : a.w.c1.base4);
        const uint32_t sfb0 = swm & 0xFFFFu, sfb1 = swm >> 16;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
          if (mi < mt) {
            mma_mxf4_k64(acc[mi][2 * mat + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[u][mat].x, w[u][mat].y, sfa[mi], sfb0);
            mma_mxf4_k64(acc[mi][2 * mat + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[u][mat].z, w[u][mat].w, sfa[mi], sfb1);
          }
      }
    }
  };

  load_a(0, 0);
  load_w(wa, sa, 0);
  for (int c = 0; c < NCH; c += 2) {
    load_a(1, c + 1);
    load_w(wb, sb, (c + 1) * KU);
    cp_async_wait<1>();
    __syncthreads();
    compute(wa, sa, 0, c * KU);
    __syncthreads();
    if (c + 2 < NCH) {
      load_a(0, c + 2);
      load_w(wa, sa, (c + 2) * KU);
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    compute(wb, sb, 1, (c + 1) * KU);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int hr = 0; hr < 2; ++hr) {
        const int r = mi * 16 + g + 8 * hr, col = 16 * warp + 8 * h + 2 * t;
        const float rw = srw[r];
        float v[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
          const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
          v[j] = rw * swiglu(gt, up);
        }
        *reinterpret_cast<uint32_t*>(&sH[r][col]) = pack_bf16x2(v[0], v[1]);
      }
  __syncthreads();
  // Wave 1F: 4-lane vectorized MXFP4 epilogue with 16-byte L2::evict_last stores (bit-exact with warp_quant_mxf4_perm)
  const int l4 = lane & 3;
  for (int u = tid >> 2; u < kTileRows * 2; u += 32) {
    const int r = u >> 1, jb = u & 1, sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sH[sr][32 * jb + 8 * l4]), v);
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const uint32_t ex = act_scale_byte_fp4(mx);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t q4 = e2m1x2_pack(v[0] * inv, v[1] * inv)
                      | (e2m1x2_pack(v[2] * inv, v[3] * inv) << 8)
                      | (e2m1x2_pack(v[4] * inv, v[5] * inv) << 16)
                      | (e2m1x2_pack(v[6] * inv, v[7] * inv) << 24);
    const uint32_t w1 = __shfl_xor_sync(0xffffffffu, q4, 1);
    const uint32_t w2 = __shfl_xor_sync(0xffffffffu, q4, 2);
    const uint32_t w3 = __shfl_xor_sync(0xffffffffu, q4, 3);
    if (r < rows && l4 == 0) {
      stg128<H>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 32 + 16 * jb, make_uint4(q4, w1, w2, w3), pol_x);
      a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}


// Wave 3A: 128-row weight-shared SMEM MXFP4xMXFP4 up+SwiGLU kernel (256 threads = 2 row-halves x 4 n16-groups,
// 2 CTAs/SM = 16 warps/SM, <=128 reg, STACK:0, 0 odd-UR LDGSTS, bit-exact with k_moe_up_p_fp4).
// Reads w1+w3 ONCE per 128 rows into bank-conflict-free SMEM shared across both 64-row halves, eliminating
// multi-tile DRAM re-reads and doubling warp occupancy vs 240-reg k_moe_up_p_fp4.
template <bool H, bool CS = false>
__global__ void __launch_bounds__(256, 2) k_moe_up_128r_fp4(MoePArgs a) {
  constexpr int TR = 128, KC = 128, KCB = 64, NCH = kDimP / KC, BMASK = 3;
  union Smem {
    struct {
      uint8_t sA[2][TR * KCB];        // 16,384 B
      uint8_t sS[2][TR * 4];          //  1,024 B
      uint32_t sW[2][2][2][4][4][32]; // 16,384 B ([buf][u][mat][nw][word0..3][lane], 0 bank conflict)
      uint32_t sWS[2][2][2][4][8];    //  1,024 B ([buf][u][mat][nw][g])
    } main;
    __nv_bfloat16 sH[TR][64 + 8];     // 18,432 B (reuses main SMEM in epilogue)
  };
  __shared__ __align__(16) Smem sm;
  __shared__ int stok[TR];
  __shared__ float srw[TR];
  __shared__ uint32_t sfl[CS ? 4 : 1][8];

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int rh = warp >> 2, nw = warp & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int t_idx = (int)blockIdx.y;
  if (t_idx >= *a.ntiles) return;
  const int4 te = a.tiles[t_idx];
  const int e = te.x, base = te.y, rows = te.z;
  const int q = (int)blockIdx.x, nq = q * 4 + nw;
  const int my_rows = max(0, min(64, rows - rh * 64));
  const int mt = (my_rows + 15) >> 4;

  const uint32_t cbo = CS ? ((uint32_t)e * kT13P + nq) * kB13P : 0u;
  if (CS && rh == 0 && lane < 6)
    sfl[CS ? nw : 0][lane] = __ldg((lane < 3 ? a.w.c1.code : a.w.c3.code) + cbo + kP1P + lane % 3);
  const uint64_t pol_w = l2_policy((a.l2 & 1) && te.w <= TR);
  const uint64_t pol_x = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < TR) {
    stok[tid] = tid < rows ? map_ag_tok(a.perm_tok[base + tid], a) : 0;
    srw[tid] = tid < rows ? a.perm_w[base + tid] : 0.f;
  }
  __syncthreads();

  const uint32_t sA0 = smem_addr(&sm.main.sA[0][0]);
  const uint32_t sS0 = smem_addr(&sm.main.sS[0][0]);
  auto load_a = [&](int buf, int c) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + 256 * j, r = i >> 2, blk = i & 3;
      cp_async16<false>(sA0 + buf * TR * KCB + r * KCB + 16 * (blk ^ (r & BMASK)),
                        a.xq + (size_t)stok[r] * (kDimP / 2) + c * KCB + 16 * blk, r < rows, 0ULL);
    }
    if (tid < TR)
      cp_async4<false>(sS0 + buf * TR * 4 + tid * 4, a.xs + (size_t)stok[tid] * kKB1P + c * 4, tid < rows, 0ULL);
    cp_async_commit();
  };

  const uint8_t* w1p = a.w.w1 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* w3p = a.w.w3 + (size_t)e * kW13P + ((size_t)nq * kP1P * 32 + lane) * 16;
  const uint8_t* s1p = a.w.s1 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  const uint8_t* s3p = a.w.s3 + (size_t)e * kS13P + ((size_t)nq * kP1P * 8 + g) * 4;
  auto step_flag = [&](int p, int mat) -> bool {
    return (sfl[CS ? nw : 0][3 * mat + (p >> 5)] >> (p & 31)) & 1u;
  };
  uint4 reg_w1, reg_w3;
  uint32_t reg_s1, reg_s3;
  auto issue_w = [&](int c) {
    const int p = c * 2 + rh;
    reg_w1 = ldg128<H>(w1p + (size_t)p * 512, pol_w);
    reg_w3 = ldg128<H>(w3p + (size_t)p * 512, pol_w);
    if constexpr (CS) {
      reg_s1 = step_flag(p, 0) ? ldg32<H>(s1p + (size_t)p * 32, pol_w) : ldg32<H>(a.w.c1.code + cbo + p, pol_w);
      reg_s3 = step_flag(p, 1) ? ldg32<H>(s3p + (size_t)p * 32, pol_w) : ldg32<H>(a.w.c3.code + cbo + p, pol_w);
    } else {
      reg_s1 = ldg32<H>(s1p + (size_t)p * 32, pol_w);
      reg_s3 = ldg32<H>(s3p + (size_t)p * 32, pol_w);
    }
  };
  auto store_w = [&](int buf, int c) {
    const int p = c * 2 + rh;
    sm.main.sW[buf][rh][0][nw][0][lane] = reg_w1.x;
    sm.main.sW[buf][rh][0][nw][1][lane] = reg_w1.y;
    sm.main.sW[buf][rh][0][nw][2][lane] = reg_w1.z;
    sm.main.sW[buf][rh][0][nw][3][lane] = reg_w1.w;
    sm.main.sW[buf][rh][1][nw][0][lane] = reg_w3.x;
    sm.main.sW[buf][rh][1][nw][1][lane] = reg_w3.y;
    sm.main.sW[buf][rh][1][nw][2][lane] = reg_w3.z;
    sm.main.sW[buf][rh][1][nw][3][lane] = reg_w3.w;
    if (t == 0) {
      uint32_t sw1 = reg_s1, sw3 = reg_s3;
      if constexpr (CS) {
        if (!step_flag(p, 0)) sw1 = ((sw1 >> g) & 0x01010101u) + a.w.c1.base4;
        if (!step_flag(p, 1)) sw3 = ((sw3 >> g) & 0x01010101u) + a.w.c3.base4;
      }
      sm.main.sWS[buf][rh][0][nw][g] = sw1;
      sm.main.sWS[buf][rh][1][nw][g] = sw3;
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

  load_a(0, 0);
  issue_w(0);
  store_w(0, 0);
  cp_async_wait<0>();
  __syncthreads();

  for (int c = 0; c < NCH; ++c) {
    const int buf = c & 1;
    if (c + 1 < NCH) {
      load_a(buf ^ 1, c + 1);
      issue_w(c + 1);
    }
    const uint8_t* A = &sm.main.sA[buf][rh * 64 * KCB];
    const uint8_t* S = &sm.main.sS[buf][rh * 64 * 4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int b0 = 2 * u, b1 = 2 * u + 1;
      const uint32_t w1x = sm.main.sW[buf][u][0][nw][0][lane];
      const uint32_t w1y = sm.main.sW[buf][u][0][nw][1][lane];
      const uint32_t w1z = sm.main.sW[buf][u][0][nw][2][lane];
      const uint32_t w1w = sm.main.sW[buf][u][0][nw][3][lane];
      const uint32_t sw1 = sm.main.sWS[buf][u][0][nw][g];
      const uint32_t w3x = sm.main.sW[buf][u][1][nw][0][lane];
      const uint32_t w3y = sm.main.sW[buf][u][1][nw][1][lane];
      const uint32_t w3z = sm.main.sW[buf][u][1][nw][2][lane];
      const uint32_t w3w = sm.main.sW[buf][u][1][nw][3][lane];
      const uint32_t sw3 = sm.main.sWS[buf][u][1][nw][g];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const int swz0 = 16 * (b0 ^ (r0 & BMASK)) + 4 * t;
        const int swz1 = 16 * (b1 ^ (r0 & BMASK)) + 4 * t;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz0);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz0);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(A + r0 * KCB + swz1);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(A + r1 * KCB + swz1);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = (uint32_t)S[ar * 4 + b0] | ((uint32_t)S[ar * 4 + b1] << 8);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w1x, w1y, sfa, sw1 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w1z, w1w, sfa, sw1 >> 16);
        mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w3x, w3y, sfa, sw3 & 0xFFFFu);
        mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w3z, w3w, sfa, sw3 >> 16);
      }
    }
    if (c + 1 < NCH) {
      store_w(buf ^ 1, c + 1);
      cp_async_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
  // Bit-exact SwiGLU + 4-lane vectorized MXFP4 epilogue (identical to k_moe_up_p_fp4)
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    if (mi < mt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const int r = rh * 64 + mi * 16 + g + 8 * hr, col = 16 * nw + 8 * h + 2 * t;
          const float rw = srw[r];
          float v[2];
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float gt = __bfloat162float(__float2bfloat16_rn(acc[mi][h][2 * hr + j]));
            const float up = __bfloat162float(__float2bfloat16_rn(acc[mi][2 + h][2 * hr + j]));
            v[j] = rw * swiglu(gt, up);
          }
          *reinterpret_cast<uint32_t*>(&sm.sH[r][col]) = pack_bf16x2(v[0], v[1]);
        }
  __syncthreads();
  const int l4 = lane & 3;
  for (int u = tid >> 2; u < TR * 2; u += 64) {
    const int r = u >> 1, jb = u & 1, sr = r < rows ? r : 0;
    float v[8];
    bf16x8(*reinterpret_cast<const uint4*>(&sm.sH[sr][32 * jb + 8 * l4]), v);
    float mx = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, fabsf(v[i]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const uint32_t ex = act_scale_byte_fp4(mx);
    const float inv = __uint_as_float((254u - ex) << 23);
    const uint32_t q4 = e2m1x2_pack(v[0] * inv, v[1] * inv)
                      | (e2m1x2_pack(v[2] * inv, v[3] * inv) << 8)
                      | (e2m1x2_pack(v[4] * inv, v[5] * inv) << 16)
                      | (e2m1x2_pack(v[6] * inv, v[7] * inv) << 24);
    const uint32_t w1 = __shfl_xor_sync(0xffffffffu, q4, 1);
    const uint32_t w2 = __shfl_xor_sync(0xffffffffu, q4, 2);
    const uint32_t w3 = __shfl_xor_sync(0xffffffffu, q4, 3);
    if (r < rows && l4 == 0) {
      stg128<H>(a.hq + (size_t)(base + r) * (kInterP / 2) + q * 32 + 16 * jb, make_uint4(q4, w1, w2, w3), pol_x);
      a.hs[(size_t)(base + r) * kKB2P + q * 2 + jb] = (uint8_t)ex;
    }
  }
}

// The fused combine for one (column block, row group) whose picks are all done: per row, the outputs
// summed in ascending expert id in fp32, then the shared expert; 16 threads per row, 8 columns each.
// The dout lines are dead afterwards and leave L2 without a write-back.
template <bool H>
__device__ void combine_group(const MoePArgs& a, int cb, int grp) {
  const int sub = threadIdx.x & 15, c0 = cb * 128 + 8 * sub;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  const int m_end = min(a.M, (grp + 1) * kGroupRows);
  for (int m0 = grp * kGroupRows; m0 < m_end; m0 += 8) {
    const int m = m0 + (threadIdx.x >> 4);
    const bool ok = m < m_end;
    int ex[kTopK], pos[kTopK];
    if (ok) {
#pragma unroll
      for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
      for (int i = 1; i < kTopK; ++i)
#pragma unroll
        for (int j = i; j > 0; --j)
          if (ex[j] < ex[j - 1]) {
            const int te = ex[j], tp = pos[j];
            ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
          }
      float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        if (pos[k] < 0) continue;
        const uint4 v = __ldcg(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + c0));
        const uint32_t* vv = &v.x;
#pragma unroll
        for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      }
      const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + c0, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
      stg_f8<H>(a.y + (size_t)m * kDimP + c0, s, pol_s);
    }
    __syncwarp();
    if (ok && (sub & 7) == 0)
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        if (pos[k] >= 0)
          asm volatile("discard.global.L2 [%0], 128;" ::"l"(a.dout + (size_t)pos[k] * kDimP + c0) : "memory");
  }
}

// Down: CTA = (128 output columns, one 64-row tile of an expert), 4 warps of 2 n16 groups each; the
// tile's h rows (all of K = 576) sit in shared memory, w2 streams from global into registers.
// FUSED: column-block-major order (one column block of all picks' outputs, P x 256 B, stays in L2),
// and each CTA counts its rows into their (column block, 64-row group); the CTA that completes a
// group runs its combine. Otherwise k_moe_combine runs afterwards over outputs that went to DRAM.
// CS: w2's scales from their 1-bit code (a.w.c2), as in k_moe_up_p; the flags read before the h rows.
template <bool FUSED, bool H, bool CS = false, int TR = kTileRows>
__device__ __forceinline__ void k_moe_down_p_body(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP, MT = TR / 16;  // 9 steps in 3 batches
  static_assert(TR % 16 == 0 && TR <= kTileRows, "TR tile geometry");
  __shared__ __align__(16) uint8_t sA[TR * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[TR * kKB2P];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int ng = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x);  // output columns ng*128 .. +127
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;  // m16 tiles with rows
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= TR), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;
  const uint32_t* cp[2] = {};  // CS: this warp's two tiles' code blocks and raw flags (bit p: step p)
  uint32_t fl[2] = {};
  if constexpr (CS)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cp[i] + kP2P);
    }
  const uint32_t sA0 = smem_addr(sA);
  const int r_lim = mt * 16;  // skip dead m16 activation rows on partial tiles (bit-identical)
  for (int i = tid; i < r_lim * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
               a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < r_lim * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (CS)
          s[u][i] = ldg32_sel<H>(fl[i] >> p0, 1u << u, sp[i] + (size_t)(p0 + u) * 32, cp[i] + p0 + u, pol_w);
        else
          s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[MT][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
  auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    uint32_t sw[KU][2];  // the scale words (CS: rebuilt from the code)
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[u][i] = s[u][i];
        if constexpr (CS)
          if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        uint32_t af[MT][4], sfa[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = sw[u][i];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  // L2 prefetch final w2/s2 batch (2*KU..3*KU-1) ahead of wait+compute so small-mt tiles don't stall on batch 2
  if (lane < 24) {
    const int pi = lane >> 3, li = lane & 7;  // 3 steps x 8 cache lines (1024B = 2 tiles of 512B)
    prefetch_l2(a.w.w2 + (size_t)e * kW2P + (size_t)(nq0 + (li >> 2)) * kP2P * 512 + (size_t)(2 * KU + pi) * 512 +
                (li & 3) * 128);
  }
  if (lane < 2) prefetch_l2(a.w.s2 + (size_t)e * kS2P + (size_t)(nq0 + lane) * kP2P * 32 + (size_t)(2 * KU) * 32);
  cp_async_wait<0>();
  __syncthreads();
  compute(wa, sa, 0);
  load_w(wa, sa, 2 * KU);
  compute(wb, sb, KU);
  compute(wa, sa, 2 * KU);
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  constexpr int LDO = 128 + 8;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi)
    if (mi < mt)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
      *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
    }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __shared__ int sgrp[TR], nsgrp;
    if (tid == 0) nsgrp = 0;
    __syncthreads();  // every thread's stores precede the releases below
    const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
    if (tid < rows) {
      const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
      const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      __threadfence();
      if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
    __syncthreads();
    for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
  }
}


template <bool FUSED, bool H, bool CS = false, int TR = kTileRows>
__global__ void __launch_bounds__(128) k_moe_down_p(MoePArgs a) {
  k_moe_down_p_body<FUSED, H, CS, TR>(a);
}

template <bool FUSED, bool H, bool CS = false>
__global__ void __launch_bounds__(128, 4) k_moe_down_p16(MoePArgs a) {
  k_moe_down_p_body<FUSED, H, CS, 16>(a);
}

// Wide-decode MoE Down with compact 16-row SMEM sA/sO union (9.5 KiB vs 39.4 KiB in k_moe_down_p):
//  - Eliminates 68.5% long_scoreboard __ldg stalls by using 2-cycle SMEM LDS for hq/hs!
//  - Only copies `rows` rows via cp.async (vs 64 rows in k_moe_down_p -> up to 16x less copy work)!
//  - Warp-coalesced 1-bit scale code (2 loads vs 18) + acc[4][4] (16 regs vs 64):
//    REG <= 128, SMEM = 9.5 KiB -> 4 CTAs/SM = 16 warps/SM (2x occupancy vs k_moe_down_p)!
//  - Runs on dim3(maxt, ncb) (exact ng-coherent L2 locality for dout & combine_group)!
//  - 100% BIT-FOR-BIT IDENTICAL to k_moe_down_p!
template <bool FUSED, bool H, bool CS>
__global__ void __launch_bounds__(128, 4) k_moe_down_wide16_sA(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP, LDO = 128 + 8;
  __shared__ union {
    __align__(16) uint8_t sA[16 * LDA];         // 9,216 B
    __align__(16) __nv_bfloat16 sO[16 * LDO];   // 4,352 B
  } smu;
  __shared__ uint8_t sS[16 * kKB2P];            // 288 B
  __shared__ int s_comb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? (int)blockIdx.x : (int)blockIdx.y;
  const int ng = a.cb0 + (FUSED ? (int)blockIdx.y : (int)blockIdx.x);
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles || te.z > 16) return;
  const int e = te.x, base = te.y, rows = te.z;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const int nq0 = ng * 8 + 2 * warp;

  // Issue cp.async ONLY for rows (not 64 rows!), and zero unused rows <= 16 if needed
  const uint32_t sA0 = smem_addr(smu.sA);
  const int n16 = rows * (LDA / 16);
  for (int i = tid; i < n16; i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + r) * kInterP + 16 * c16, true, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < 16 * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }

  const uint8_t* wp[2];
  const uint8_t* sp[2];
  uint32_t fl[2] = {0u, 0u}, x[2] = {0u, 0u}, y[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
    if constexpr (CS) {
      const uint32_t* cpi = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cpi + kP2P);
      x[i] = ldg32<H>(cpi + min(lane, kP2P - 1), pol_w);
      if (__builtin_expect(fl[i] != 0u, 0)) {
        uint32_t f = fl[i];
        const int r = lane >> 3;
        if (r > 0) f &= f - 1u;
        if (r > 1) f &= f - 1u;
        if (r > 2) f &= f - 1u;
        if (f) {
          const uint8_t* sr_base = a.w.s2 + (size_t)e * kS2P + (size_t)(nq0 + i) * (kP2P * 32);
          y[i] = ldg32<H>(sr_base + (size_t)(__ffs(f) - 1) * 32 + (lane & 7) * 4, pol_w);
        }
      }
    }
  }

  uint4 wa[KU][2], wb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
  };

  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

  const bool live = g < rows, live2 = (g + 8) < rows;
  auto comp_w = [&](const uint4 (&w)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u) {
      const int p = p0 + u;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if constexpr (CS) {
          if (__builtin_expect((fl[i] >> p) & 1u, 0)) {
            const int r = __popc(fl[i] & ((1u << p) - 1u));
            sw[i] = r < 4 ? __shfl_sync(~0u, y[i], r * 8 + g) : ldg32<H>(sp[i] + (size_t)p * 32, pol_w);
          } else {
            sw[i] = ((__shfl_sync(~0u, x[i], p) >> g) & 0x01010101u) + a.w.c2.base4;
          }
        } else {
          sw[i] = ldg32<H>(sp[i] + (size_t)p * 32, pol_w);
        }
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        const int off = 32 * (unit ^ ((g >> 1) & 1)) + 8 * t;
        const uint2 lo = live ? *reinterpret_cast<const uint2*>(smu.sA + g * LDA + off) : make_uint2(0, 0);
        const uint2 hi = live2 ? *reinterpret_cast<const uint2*>(smu.sA + (g + 8) * LDA + off) : make_uint2(0, 0);
        const uint32_t sfa = sS[(g + 8 * (lane & 1)) * kKB2P + unit];
        const uint32_t af0 = lo.x, af1 = hi.x, af2 = lo.y, af3 = hi.y;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfb = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
            mma_e4m3_e2m1(acc[2 * i + h], af0, af1, af2, af3, b0, b1, sfa, sfb);
          }
      }
    }
  };

  load_w(wa, 0);
  load_w(wb, KU);
  cp_async_wait<0>();
  __syncthreads();
  comp_w(wa, 0);
  load_w(wa, 2 * KU);
  comp_w(wb, KU);
  comp_w(wa, 2 * KU);
  __syncthreads();

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = 32 * warp + 8 * j + 2 * t;
    if (live) *reinterpret_cast<uint32_t*>(&smu.sO[g * LDO + c]) = pack_bf16x2(acc[j][0], acc[j][1]);
    if (live2) *reinterpret_cast<uint32_t*>(&smu.sO[(g + 8) * LDO + c]) = pack_bf16x2(acc[j][2], acc[j][3]);
  }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&smu.sO[r * LDO + 8 * c8]), pol_o);
  }
  if constexpr (FUSED) {
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_comb = (atomicAdd(&a.done[ng], rows) + rows == a.M * kTopK) ? 1 : 0;
    }
    __syncthreads();
    if (s_comb) {
      __threadfence();
      combine_group<H>(a, ng, 0);
    }
  }
}


// k_moe_down_p16_v2: k_moe_down_p16's winning 4-CTA/SM SMEM sA + stg128 + combine_group + L2 discard
// architecture with four hardware wastes fixed:
//  1) warp-coalesced 1-bit ScaleCode loader (2 loads + up to 4 raw fallback words instead of 18
//     uncoalesced ldg32_sel loads per warp),
//  2) copy only rows via cp.async/sS and guard lo/hi/sfa/sO upper half on live2 (rows <= 8 fast path),
//  3) skip the s2 raw-scale L2 prefetch when CS reads c2.code from registers,
//  4) one CTA-wide __threadfence + warp-aggregated done counter updates (one atomic per row group
//     per CTA) in the fused epilogue.
// TR=16 geometry: 100% bit-for-bit identical to k_moe_down_p16<true, H, CS>.
template <bool H, bool CS>
__global__ void __launch_bounds__(128, 4) k_moe_down_p16_v2(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP, LDO = 128 + 8;
  __shared__ __align__(16) uint8_t sA[16 * LDA];  // also the bf16 output staging
  __shared__ uint8_t sS[16 * kKB2P];
  __shared__ int sgrp[16], nsgrp;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = (int)blockIdx.x;
  const int ng = a.cb0 + (int)blockIdx.y;  // output columns ng*128 .. +127
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int e = te.x, base = te.y, rows = te.z;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= 16);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(a.l2 & 4 ? 2 : 0);
  const int nq0 = ng * 8 + 2 * warp;

  const uint32_t sA0 = smem_addr(sA);
  const int n16 = rows * (LDA / 16);
  for (int i = tid; i < n16; i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + r) * kInterP + 16 * c16, true, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < rows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = a.hs[(size_t)(base + r) * kKB2P + i % kKB2P];
  }
  const uint8_t* wp[2];
  const uint8_t* sp[2];
  uint32_t fl[2] = {0u, 0u}, x[2] = {0u, 0u}, y[2] = {0u, 0u};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
    sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
    if constexpr (CS) {
      const uint32_t* cpi = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
      fl[i] = __ldg(cpi + kP2P);
      x[i] = ldg32<H>(cpi + min(lane, kP2P - 1), pol_w);
      if (__builtin_expect(fl[i] != 0u, 0)) {
        uint32_t f = fl[i];
        const int rgrp = lane >> 3, rword = lane & 7;
        if (rgrp > 0) f &= f - 1u;
        if (rgrp > 1) f &= f - 1u;
        if (rgrp > 2) f &= f - 1u;
        if (f) {
          const uint8_t* sr_base = a.w.s2 + (size_t)e * kS2P + (size_t)(nq0 + i) * (kP2P * 32);
          y[i] = ldg32<H>(sr_base + (size_t)(__ffs(f) - 1) * 32 + (size_t)rword * 4, pol_w);
        }
      }
    }
  }
  uint4 wa[KU][2], wb[KU][2];
  uint32_t sa[KU][2], sb[KU][2];
  auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
        if constexpr (!CS) s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
      }
  };
  float acc[4][4];  // [group 0 lo/hi, group 1 lo/hi][c]
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  const bool live = g < rows, live2 = (g + 8) < rows;
  const bool slive = (lane & 1) ? live2 : live;
  auto compute = [&](auto has_hi_tag, const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
    constexpr bool HAS_HI = decltype(has_hi_tag)::value;
    uint32_t sw[KU][2];
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if constexpr (CS) {
          const int p = p0 + u;
          if (__builtin_expect((fl[i] >> p) & 1u, 0)) {
            const int r = __popc(fl[i] & ((1u << p) - 1u));
            sw[u][i] = r < 4 ? __shfl_sync(~0u, y[i], r * 8 + g) : ldg32<H>(sp[i] + (size_t)p * 32, pol_w);
          } else {
            sw[u][i] = ((__shfl_sync(~0u, x[i], p) >> g) & 0x01010101u) + a.w.c2.base4;
          }
        } else {
          sw[u][i] = s[u][i];
        }
      }
#pragma unroll
    for (int u = 0; u < KU; ++u)
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * (p0 + u) + blk;
        const int off = 32 * (unit ^ ((g >> 1) & 1)) + 8 * t;
        const uint2 lo = live ? *reinterpret_cast<const uint2*>(sA + g * LDA + off) : make_uint2(0, 0);
        uint2 hi = make_uint2(0, 0);
        if constexpr (HAS_HI) hi = live2 ? *reinterpret_cast<const uint2*>(sA + (g + 8) * LDA + off) : make_uint2(0, 0);
        const uint32_t sfa = slive ? sS[(g + 8 * (lane & 1)) * kKB2P + unit] : 127u;
        const uint32_t af0 = lo.x, af1 = hi.x, af2 = lo.y, af3 = hi.y;
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[u][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            if (h == 0) {
              if (blk == 0) mma_e4m3_e2m1_b<0>(acc[2 * i + h], af0, af1, af2, af3, b0, b1, sfa, sw[u][i]);
              else mma_e4m3_e2m1_b<1>(acc[2 * i + h], af0, af1, af2, af3, b0, b1, sfa, sw[u][i]);
            } else {
              if (blk == 0) mma_e4m3_e2m1_b<2>(acc[2 * i + h], af0, af1, af2, af3, b0, b1, sfa, sw[u][i]);
              else mma_e4m3_e2m1_b<3>(acc[2 * i + h], af0, af1, af2, af3, b0, b1, sfa, sw[u][i]);
            }
          }
      }
  };
  load_w(wa, sa, 0);
  load_w(wb, sb, KU);
  // L2 prefetch final w2 batch (and raw s2 only when scales are not read from c2.code)
  if (lane < 24) {
    const int pi = lane >> 3, li = lane & 7;  // 3 steps x 8 cache lines (1024B = 2 tiles of 512B)
    prefetch_l2(a.w.w2 + (size_t)e * kW2P + (size_t)(nq0 + (li >> 2)) * kP2P * 512 + (size_t)(2 * KU + pi) * 512 +
                (li & 3) * 128);
  }
  if constexpr (!CS)
    if (lane < 2) prefetch_l2(a.w.s2 + (size_t)e * kS2P + (size_t)(nq0 + lane) * kP2P * 32 + (size_t)(2 * KU) * 32);
  cp_async_wait<0>();
  __syncthreads();
  if (rows <= 8) {
    compute(std::false_type{}, wa, sa, 0);
    load_w(wa, sa, 2 * KU);
    compute(std::false_type{}, wb, sb, KU);
    compute(std::false_type{}, wa, sa, 2 * KU);
  } else {
    compute(std::true_type{}, wa, sa, 0);
    load_w(wa, sa, 2 * KU);
    compute(std::true_type{}, wb, sb, KU);
    compute(std::true_type{}, wa, sa, 2 * KU);
  }
  __syncthreads();

  // bf16 outputs through shared memory (over sA), then 16-byte stores of whole 256-byte row pieces
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
  if (rows <= 8) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = 32 * warp + 8 * j + 2 * t;
      if (live) *reinterpret_cast<uint32_t*>(&sO[g * LDO + c]) = pack_bf16x2(acc[j][0], acc[j][1]);
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = 32 * warp + 8 * j + 2 * t;
      *reinterpret_cast<uint32_t*>(&sO[g * LDO + c]) = pack_bf16x2(acc[j][0], acc[j][1]);
      if (live2) *reinterpret_cast<uint32_t*>(&sO[(g + 8) * LDO + c]) = pack_bf16x2(acc[j][2], acc[j][3]);
    }
  }
  __syncthreads();
  for (int i = tid; i < rows * 16; i += 128) {
    const int r = i >> 4, c8 = i & 15;
    stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
              *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
  }
  // Release: every thread fences its own dout stores before the CTA barrier, so all are globally visible
  // before warp 0 publishes the done increments (CTA-scoped __syncthreads alone does not order them).
  __threadfence();
  if (tid == 0) nsgrp = 0;
  __syncthreads();
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  if (tid < rows) {  // rows <= 16: all within warp 0
    const int m = a.perm_tok[base + tid], grp = m / kGroupRows;
    const unsigned mask = __activemask();
    const unsigned peers = __match_any_sync(mask, grp);
    if (tid == __ffs(peers) - 1) {
      const int cnt = __popc(peers);
      const int target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
      if (atomicAdd(&a.done[ng * ngroups + grp], cnt) + cnt == target) {
        __threadfence();
        sgrp[atomicAdd(&nsgrp, 1)] = grp;
      }
    }
  }
  __syncthreads();
  for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
}

// Persistent fallback for any tile with rows > 16 when M <= 64. Exits in <1.5 us if tiles[0].z <= 16.
template <bool FUSED, bool H, bool CS>
__global__ void __launch_bounds__(128) k_moe_down_p_big(MoePArgs a) {
  constexpr int KU = 3, LDA = kInterP;
  __shared__ __align__(16) uint8_t sA[kTileRows * LDA];
  __shared__ uint8_t sS[kTileRows * kKB2P];
  __shared__ int s_comb;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int nt = *a.ntiles;
  if (nt <= 0 || a.tiles[0].z <= 16) return;
  const int total = nt * a.ncb;
  const int target = a.M * kTopK;

#pragma unroll 1
  for (int task = (int)blockIdx.x; task < total; task += (int)gridDim.x) {
    const int tile = FUSED ? (task % nt) : (task / a.ncb);
    const int ng = a.cb0 + (FUSED ? (task / nt) : (task % a.ncb));
    const int4 te = a.tiles[tile];
    if (te.z <= 16) continue;
    const int e = te.x, base = te.y, rows = te.z;
    const int mt = (rows + 15) / 16;
    const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows), pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
    const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
    const int nq0 = ng * 8 + 2 * warp;
    const uint32_t* cp[2] = {};
    uint32_t fl[2] = {};
    if constexpr (CS)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        cp[i] = a.w.c2.code + ((size_t)e * kT2P + nq0 + i) * kB2P;
        fl[i] = __ldg(cp[i] + kP2P);
      }
    const uint32_t sA0 = smem_addr(sA);
    for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
      const int r = i / (LDA / 16), c16 = i % (LDA / 16);
      cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                    a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
    }
    cp_async_commit();
    for (int i = tid; i < kTileRows * kKB2P; i += 128) {
      const int r = i / kKB2P;
      sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
    }
    const uint8_t* wp[2];
    const uint8_t* sp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      wp[i] = a.w.w2 + (size_t)e * kW2P + ((size_t)(nq0 + i) * kP2P * 32 + lane) * 16;
      sp[i] = a.w.s2 + (size_t)e * kS2P + ((size_t)(nq0 + i) * kP2P * 8 + g) * 4;
    }
    uint4 wa[KU][2], wb[KU][2];
    uint32_t sa[KU][2], sb[KU][2];
    auto load_w = [&](uint4 (&w)[KU][2], uint32_t (&s)[KU][2], int p0) {
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          w[u][i] = ldg128<H>(wp[i] + (size_t)(p0 + u) * 512, pol_w);
          if constexpr (CS)
            s[u][i] = ldg32_sel<H>(fl[i] >> p0, 1u << u, sp[i] + (size_t)(p0 + u) * 32, cp[i] + p0 + u, pol_w);
          else
            s[u][i] = ldg32<H>(sp[i] + (size_t)(p0 + u) * 32, pol_w);
        }
    };
    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
    auto compute = [&](const uint4 (&w)[KU][2], const uint32_t (&s)[KU][2], int p0) {
      uint32_t sw[KU][2];
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          sw[u][i] = s[u][i];
          if constexpr (CS)
            if (!(fl[i] >> (p0 + u) & 1u)) sw[u][i] = ((s[u][i] >> g) & 0x01010101u) + a.w.c2.base4;
        }
#pragma unroll
      for (int u = 0; u < KU; ++u)
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int unit = 2 * (p0 + u) + blk;
          uint32_t af[4][4], sfa[4];
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            if (mi >= mt) break;
            const int r = mi * 16 + g;
            const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
            const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
            const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
            af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
            sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
          }
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const uint32_t word = (&w[u][i].x)[2 * h + blk];
              const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
              const uint32_t sfb = (sw[u][i] >> (8 * (2 * h + blk))) & 0xFFu;
#pragma unroll
              for (int mi = 0; mi < 4; ++mi)
                if (mi < mt)
                  mma_e4m3_e2m1(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfb);
            }
        }
    };
    load_w(wa, sa, 0);
    load_w(wb, sb, KU);
    cp_async_wait<0>();
    __syncthreads();
    compute(wa, sa, 0);
    load_w(wa, sa, 2 * KU);
    compute(wb, sb, KU);
    compute(wa, sa, 2 * KU);
    __syncthreads();

    constexpr int LDO = 128 + 8;
    __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sA);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = mi * 16 + g, c = 32 * warp + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
    __syncthreads();
    for (int i = tid; i < rows * 16; i += 128) {
      const int r = i >> 4, c8 = i & 15;
      stg128<H>(a.dout + (size_t)(base + r) * kDimP + ng * 128 + 8 * c8,
                *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
    }
    if constexpr (FUSED) {
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        s_comb = (atomicAdd(&a.done[ng], rows) + rows == target) ? 1 : 0;
      }
      __syncthreads();
      if (s_comb) {
        __threadfence();
        combine_group<H>(a, ng, 0);
      }
    }
    __syncthreads();
  }
}


// Down, a CTA per (tile, a.gcb column blocks of 128): the tile's h rows go to shared memory once, w2
// streams from global into registers D steps of 64 k ahead with no break between column blocks, and
// each block's bf16 outputs leave through shared memory, 32 rows at a time, while the next block's
// first weights are in flight (46.7 KB of shared memory: 2 CTAs per SM, as k_moe_down_p). FUSED as in
// k_moe_down_p: the grid runs column group by column group, and the CTA that completes a (column
// block, 64-row group) runs its combine. Every output is k_moe_down_p's sum, in its order.
constexpr int kDownGSmem = kTileRows * kInterP + kTileRows * kKB2P + 32 * (128 + 8) * 2;

template <int D, bool FUSED, bool H>
__global__ void __launch_bounds__(128) k_moe_down_g(MoePArgs a) {
  constexpr int LDA = kInterP, LDO = 128 + 8, NS = kP2P;  // 9 steps of 64 k per column block
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                                                          // [64][576] h
  uint8_t* sS = dsm + kTileRows * LDA;                                                        // [64][18]
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P);  // [32][LDO]
  __shared__ int sgrp[kTileRows], nsgrp;  // FUSED: the row groups a block completed
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = FUSED ? blockIdx.x : blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + (FUSED ? blockIdx.y : blockIdx.x) * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  const uint64_t pol_o = l2_policy(FUSED ? (a.l2 & 4 ? 2 : 0) : (a.l2 & 2 ? 1 : 0));
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // FUSED: this thread's row (tid < rows), its 64-row group and the picks that complete the group
  const int ngroups = (a.M + kGroupRows - 1) / kGroupRows;
  int grp = 0, target = 0;
  if (FUSED && tid < rows) {
    grp = a.perm_tok[base + tid] / kGroupRows;
    target = kTopK * (min(a.M, (grp + 1) * kGroupRows) - grp * kGroupRows);
  }
  // this warp's first n16 group of the CTA's first column block; group i of block b is 8 b + i past it
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];  // [m16 tile][group 0 lo, hi, group 1 lo, hi][c]
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;  // rows r and r + 8 share the swizzle
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = s[j][i];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
      // the slot's next step: D past this one, in this block or the next
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int ng = cb1 + b;
    // bf16 outputs through shared memory, 32 rows at a time, then 16-byte stores of whole 256-byte
    // row pieces
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if (32 * hf >= rows) break;
      __syncthreads();  // sO is free, and the previous block's combines have read nsgrp
#pragma unroll
      for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
          *reinterpret_cast<uint32_t*>(&sO[r * LDO + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
          *reinterpret_cast<uint32_t*>(&sO[(r + 8) * LDO + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
        }
      __syncthreads();
      const int n = min(32, rows - 32 * hf);
      for (int i = tid; i < n * 16; i += 128) {
        const int r = i >> 4, c8 = i & 15;
        stg128<H>(a.dout + (size_t)(base + 32 * hf + r) * kDimP + ng * 128 + 8 * c8,
                  *reinterpret_cast<const uint4*>(&sO[r * LDO + 8 * c8]), pol_o);
      }
    }
    if constexpr (FUSED) {
      if (tid == 0) nsgrp = 0;
      __syncthreads();  // every thread's stores precede the releases below
      if (tid < rows) {
        __threadfence();
        if (atomicAdd(&a.done[ng * ngroups + grp], 1) == target - 1) {
          __threadfence();
          sgrp[atomicAdd(&nsgrp, 1)] = grp;
        }
      }
      __syncthreads();
      for (int i = 0; i < nsgrp; ++i) combine_group<H>(a, ng, sgrp[i]);
    }
  }
}

template <bool H>
__global__ void __launch_bounds__(128) k_moe_combine(MoePArgs a) {
  pdl_launch_dependents();
  pdl_wait();
  const int m = blockIdx.x;
  const uint64_t pol_s = l2_policy(a.l2 & 2 ? 1 : 0);
  int ex[kTopK], pos[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) ex[k] = a.idx[m * kTopK + k], pos[k] = a.pos_of[m * kTopK + k];
#pragma unroll
  for (int i = 1; i < kTopK; ++i)
#pragma unroll
    for (int j = i; j > 0; --j)
      if (ex[j] < ex[j - 1]) {
        const int te = ex[j], tp = pos[j];
        ex[j] = ex[j - 1], pos[j] = pos[j - 1], ex[j - 1] = te, pos[j - 1] = tp;
      }
  for (int c = a.cb0 * 16 + threadIdx.x; c < (a.cb0 + a.ncb) * 16; c += 128) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      if (pos[k] < 0) continue;
      const uint4 v = ldg128<H>(a.dout + (size_t)pos[k] * kDimP + 8 * c, pol_s);
      const uint32_t* vv = &v.x;
#pragma unroll
      for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    }
    const uint4 v = ldg128<H>(a.shout + (size_t)m * kDimP + 8 * c, pol_s);
    const uint32_t* vv = &v.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) s[2 * j] += bf16_lo(vv[j]), s[2 * j + 1] += bf16_hi(vv[j]);
    stg_f8<H>(a.y + (size_t)m * kDimP + 8 * c, s, pol_s);
  }
}

// The combine fused into the reduce-scatter of its output (moe_combine_rs). A quarter (rank k's rows
// [k rq, (k + 1) rq) of the column group) is one stream of rq * cols fp32, posted in pieces of up to
// cap / 4 bytes as comm's bulk reduce-scatter posts them, with its pipeline: piece i + 1 summed into
// its send buffer while i travels, then i reduced and i + 2 summed in. A send buffer's 16 bytes are
// four columns of a row: its six outputs in ascending expert id, then the shared expert, in fp32 from
// 0 as k_moe_combine adds them (zeros past M). This rank's quarter of the four contributions is summed
// in rank order (comm's sum4_f32) and rounded to bf16.
struct CombRsArgs {
  const __nv_bfloat16 *dout, *shout, *sh_sub;
  const int* pos_srt;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

template <bool kBf16Wire>
__global__ void __launch_bounds__(256) k_moe_combine_rs(comm::DevChannel ch, CombRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto sums4 = [&](int m, int col) {
    float s[4] = {0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint2 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        v[k] = pos[k] >= 0 ? __ldcs(reinterpret_cast<const uint2*>(a.dout + (size_t)pos[k] * kDimP + col))
                           : make_uint2(0, 0);
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
      if (a.shout) {
        const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
      }
    }
    return make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]), __float_as_uint(s[3]));
  };
  auto sums8_bf16 = [&](int m, int col) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (m < a.M) {
      int pos[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k) pos[k] = __ldg(a.pos_srt + m * kTopK + k);
      uint4 v[kTopK];
#pragma unroll
      for (int k = 0; k < kTopK; ++k)
        v[k] = pos[k] >= 0 ? __ldcs(reinterpret_cast<const uint4*>(a.dout + (size_t)pos[k] * kDimP + col))
                           : make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int k = 0; k < kTopK; ++k) {
        s[0] += bf16_lo(v[k].x), s[1] += bf16_hi(v[k].x), s[2] += bf16_lo(v[k].y), s[3] += bf16_hi(v[k].y);
        s[4] += bf16_lo(v[k].z), s[5] += bf16_hi(v[k].z), s[6] += bf16_lo(v[k].w), s[7] += bf16_hi(v[k].w);
      }
      if (a.shout) {
        const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
        s[0] += bf16_lo(sv.x), s[1] += bf16_hi(sv.x), s[2] += bf16_lo(sv.y), s[3] += bf16_hi(sv.y);
        s[4] += bf16_lo(sv.z), s[5] += bf16_hi(sv.z), s[6] += bf16_lo(sv.w), s[7] += bf16_hi(sv.w);
      }
    }
    return make_uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]),
                      pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7]));
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
#pragma unroll 1
      for (int k = 0; k < 4; k++)
        sb[(size_t)k * pl + j] = kBf16Wire ? sums8_bf16(k * a.rq + r, col) : sums4(k * a.rq + r, col);
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const size_t e = (i * piece + (size_t)j * 16) / kElemB;
      const int r = (int)(e / a.cols), col = a.c0 + (int)(e % a.cols);
      if constexpr (!kBf16Wire) {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          v.x += bf16_lo(sv.x), v.y += bf16_hi(sv.x), v.z += bf16_lo(sv.y), v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      } else {
        float f[8];
        comm::sum8_bf16(ch, s, qoff + (size_t)j * 16, f);
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                       pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}


__device__ __forceinline__ void red_add_v2_f32(float* p, float v0, float v1) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v0), "f"(v1) : "memory");
}
struct L2DownArgs {
  const uint8_t *hq, *hs;
  const int4* tiles;
  const int *ntiles, *perm_tok;
  MoeWeights w;
  float* y_grp;  // [M][group_cols] fp32/fp16/bf16 pinned in persisting L2
  int M, cb0, ncb, gcb, group_cols;
  int sub_tiles = 1;
  int n16_0 = 0, n16_cnt = 0;  // 16-col tile units (supports gcols=320, 256, 512, 1024)
  const int *cnt = nullptr, *off = nullptr;  // Wave-7 persistent-expert scheduling
  int persist_per = 0;
};


__device__ __forceinline__ void red_add_v2_bf16(__nv_bfloat16* p, uint32_t bf16x2) {
  asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" ::"l"(p), "r"(bf16x2) : "memory");
}

// V2 high-occupancy 256-col L2-resident MoE down:
// - 256 threads = 8 N-warps x 32 cols = 256 cols/CTA (all 8 warps share 64 rows, MI=4 -> zero math_pipe_throttle!)
// - sA[9][64][64] (36,864 B) with k_gemm_fp8 XOR swizzle -> zero-bank-conflict ldmatrix.x4 (1 instr vs 2x LDS.64)
// - sS[64][20] (1,280 B, 2-byte aligned pairs) + sTok[64] (256 B) -> total 38,400 B -> 2 CTAs/SM = 16 warps/SM!
// - D=2 double-buffered w2 loads (gstep parity) -> <=128 regs, 0 spills, 2x occupancy!
// - Templated on FP16_Y: false = exact FP32 y_grp, true = native FP16x2 L2 atomic (halves y_grp L2 footprint!)
constexpr int kDownL2V2Smem = 9 * 64 * 64 + 64 * 20 + 64 * 4;  // 38,400 B
static_assert(kDownL2V2Smem == 38400 && 2 * kDownL2V2Smem <= 101376, "2 CTAs/SM on GB10");

__device__ __forceinline__ void red_add_v2_f16(__half* p, float v0, float v1) {
  const __half2 h = __floats2half2_rn(v0, v1);
  const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
  asm volatile("red.global.add.noftz.f16x2 [%0], %1;" ::"l"(p), "r"(u) : "memory");
}

template <bool CS, int YMODE>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v2(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 36,864 B: [9][64][64]
  uint8_t* sS = sA + 9 * 64 * 64;                      // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:    [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int n16_0 = (a.n16_cnt > 0) ? a.n16_0 : (a.cb0 * 8);
  const int n16_cnt = (a.n16_cnt > 0) ? a.n16_cnt : (a.gcb * 8);
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int n16_base = (a.sub_tiles > 1) ? n16_0 : (n16_0 + (int)blockIdx.x * n16_cnt);
  const int nb2 = (n16_cnt > 2 * warp) ? ((n16_cnt - 2 * warp + 15) >> 4) : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) / 16;

  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint32_t sA0 = smem_addr(sA);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = tid + j * 256;
    const int r = i / 36, c16 = i % 36;
    const int p = c16 >> 2, c = c16 & 3;
    cp_async16<false>(sA0 + p * 4096 + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1),
                      a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, 0ULL);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 256) {
    const int r = i / kKB2P, k = i % kKB2P;
    sS[r * 20 + k] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + k] : 127;
  }
  if (tid < kTileRows) sTok[tid] = tid < rows ? a.perm_tok[base + tid] : -1;

  // Each of the 8 warps owns 2 adjacent n16 groups (= 32 cols); advancing b by 1 jumps 16 n16 groups (= 256 cols)
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(n16_base + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(n16_base + 2 * warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? a.w.c2.code + ((size_t)e * kT2P + n16_base + 2 * warp) * kB2P : nullptr;

  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  uint32_t fl[2] = {0, 0}, fl_next[2] = {0, 0};
  auto load_flags = [&](int b, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      dst[0] = ldg32<true>(c0 + (size_t)(16 * b + 0) * kB2P + kP2P, pol_w);
      dst[1] = ldg32<true>(c0 + (size_t)(16 * b + 1) * kB2P + kP2P, pol_w);
    }
  };
  auto load_step = [&](uint4 (&wd)[2], uint32_t (&sd)[2], int b, int p, const uint32_t (&f)[2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(16 * b + i) * kP2P + p;
      wd[i] = ldg128<true>(w0 + st * 512, pol_w);
      if constexpr (CS) {
        const uint32_t* cp = c0 + (size_t)(16 * b + i) * kB2P + p;
        sd[i] = ldg32_sel<true>(f[i], 1u << p, s0 + st * 32, cp, pol_w);
      } else {
        sd[i] = ldg32<true>(s0 + st * 32, pol_w);
      }
    }
  };

  if (nb2 > 0) {
    load_flags(0, fl);
    load_step(w_cur, s_cur, 0, 0, fl);
    load_step(w_nxt, s_nxt, 0, 1, fl);
  }
  cp_async_wait<0>();
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);
  const int total_steps = nb2 * NS;

  float acc[4][4][4];
  for (int b = 0; b < nb2; ++b) {
    if constexpr (CS) {
      if (b + 1 < nb2) load_flags(b + 1, fl_next);
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int gstep = b * NS + p;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s_cur[i];
        if constexpr (CS)
          if (!(fl[i] >> p & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const uint8_t* slab = sA + p * 4096;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                           : (blk == 0 ? w_cur[i].z : w_cur[i].w);
            b0[2 * i + h] = e2m1x4_expand(word);
            b1[2 * i + h] = e2m1x4_expand_hi(word);
            sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
          }
        const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + r_ld_base;
          const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
          const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
          const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            mma_e4m3_e2m1(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sfb[jj]);
        }
      }
      w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
      s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
      const int ng = gstep + 2;
      if (ng < total_steps) {
        const int nb_step = (p + 2 >= NS) ? (b + 1) : b;
        const int np_step = (p + 2 >= NS) ? (p + 2 - NS) : (p + 2);
        load_step(w_nxt, s_nxt, nb_step, np_step, nb_step == b ? fl : fl_next);
      }
    }
    if constexpr (CS) {
      fl[0] = fl_next[0];
      fl[1] = fl_next[1];
    }

    const int col2 = (n16_base - n16_0) * 16 + 256 * b + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
      if constexpr (YMODE == 2) {
        __nv_bfloat16* yg_bf = reinterpret_cast<__nv_bfloat16*>(a.y_grp);
        if (m0 >= 0) {
          __nv_bfloat16* row0 = yg_bf + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_bf16(row0 + 8 * jj, p01);
          }
        }
        if (m1 >= 0) {
          __nv_bfloat16* row1 = yg_bf + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_bf16(row1 + 8 * jj, p23);
          }
        }
      } else if constexpr (YMODE == 1) {
        __half* yg_h = reinterpret_cast<__half*>(a.y_grp);
        if (m0 >= 0) {
          __half* row0 = yg_h + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f16(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          __half* row1 = yg_h + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f16(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      } else {
        if (m0 >= 0) {
          float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      }
    }
  }
}

// V4 (DSGB10_PF_DOWN_V2=2): 3-group plain cp.async, 0 bank conflicts, cycle-1 unserialized prologue,
// L1-cached scales, coalesced u16 hs, early p+2 prefetch, 38,400 B SMEM, 2 CTAs/SM, 0-ULP FP32 / BF16 parity.
constexpr int kDownL2V4Smem = kDownL2V2Smem;  // 38,400 B
static_assert(kDownL2V4Smem == 38400 && 2 * kDownL2V4Smem <= 101376, "2 CTAs/SM on GB10");

template <bool CS, int YMODE>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v4(L2DownArgs a) {
  constexpr int NS = kP2P;  // 9 steps of 64 k
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 36,864 B: [9][64][64]
  uint8_t* sS = sA + 9 * 64 * 64;                      // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:    [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) >> 4;
  const int n16_0 = (a.n16_cnt > 0) ? a.n16_0 : (a.cb0 * 8);
  const int n16_cnt = (a.n16_cnt > 0) ? a.n16_cnt : (a.gcb * 8);
  const int n16_base = (a.sub_tiles > 1) ? n16_0 : (n16_0 + (int)blockIdx.x * n16_cnt);
  const int nb2 = (n16_cnt > 2 * warp) ? ((n16_cnt - 2 * warp + 15) >> 4) : 0;

  // Exact DOWN_V2=1 L2 policy: evict_first for 1-tile experts, normal for multi-tile (NEVER evict_last!)
  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);

  // 3-group plain cp.async: 256 threads x 16B = 4096B = 1 full [64][64] slab (0 div/mod, 0 bank conflicts!)
  const int r_ld = tid >> 2, c_ld = tid & 3;
  const bool hq_ok = (r_ld < rows);
  const uint8_t* hq_p = a.hq + (size_t)(base + (hq_ok ? r_ld : 0)) * kInterP + 16 * c_ld;
  const uint32_t sA_wr = smem_addr(sA) + (uint32_t)(r_ld * 64 + 32 * ((c_ld >> 1) ^ ((r_ld >> 1) & 1)) + 16 * (c_ld & 1));
  // Group 0: slabs 0, 1 (8 KB) -> start p=0 after 4.5x smaller wait while slabs 2..8 stream in background!
  cp_async16(sA_wr + 0 * 4096u, hq_p + 0 * 64, hq_ok);
  cp_async16(sA_wr + 1 * 4096u, hq_p + 1 * 64, hq_ok);
  cp_async_commit();
  // Group 1: slabs 2, 3, 4, 5 (16 KB)
  cp_async16(sA_wr + 2 * 4096u, hq_p + 2 * 64, hq_ok);
  cp_async16(sA_wr + 3 * 4096u, hq_p + 3 * 64, hq_ok);
  cp_async16(sA_wr + 4 * 4096u, hq_p + 4 * 64, hq_ok);
  cp_async16(sA_wr + 5 * 4096u, hq_p + 5 * 64, hq_ok);
  cp_async_commit();
  // Group 2: slabs 6, 7, 8 (12 KB)
  cp_async16(sA_wr + 6 * 4096u, hq_p + 6 * 64, hq_ok);
  cp_async16(sA_wr + 7 * 4096u, hq_p + 7 * 64, hq_ok);
  cp_async16(sA_wr + 8 * 4096u, hq_p + 8 * 64, hq_ok);
  cp_async_commit();

  auto load_flags = [&](int n16w, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      const uint32_t* c0 = a.w.c2.code + ((size_t)e * kT2P + n16w) * kB2P;
      dst[0] = ldg32_l1<true>(c0 + kP2P, pol_w);
      dst[1] = ldg32_l1<true>(c0 + kB2P + kP2P, pol_w);
    }
  };
  auto load_w = [&](int n16w, uint4 (&wd)[2], int p) {
    const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16w * kP2P * 32 + lane) * 16;
    wd[0] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    wd[1] = ldg128<true>(w0 + (size_t)(kP2P + p) * 512, pol_w);
  };
  auto load_s = [&](int n16w, uint32_t (&sd)[2], int p, const uint32_t (&f)[2]) {
    const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16w * kP2P * 8 + g) * 4;
    if constexpr (CS) {
      const uint32_t* c0 = a.w.c2.code + ((size_t)e * kT2P + n16w) * kB2P;
      sd[0] = ldg32_l1_sel(f[0], 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
      sd[1] = ldg32_l1_sel(f[1], 1u << p, s0 + (size_t)(kP2P + p) * 32, c0 + kB2P + p, pol_w);
    } else {
      sd[0] = ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
      sd[1] = ldg32_l1<true>(s0 + (size_t)(kP2P + p) * 32, pol_w);
    }
  };

  const int n16_w0 = n16_base + 2 * warp;
  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  uint32_t fl[2] = {0, 0};
  if (nb2 > 0) {
    load_flags(n16_w0, fl);
    load_w(n16_w0, w_cur, 0);
    load_w(n16_w0, w_nxt, 1);
    load_s(n16_w0, s_cur, 0, fl);
    load_s(n16_w0, s_nxt, 1, fl);
  }

  // Coalesced u16 hs load (replaces 5x scalar LDG.U8 loop!) + sTok load
  {
    const uint64_t pol_ef = l2_policy(1);  // scoped: only needed by the hs/sTok loads below
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      const int i = tid + j * 256;
      if (i < 64 * 9) {
        const int r = i / 9, k2 = i % 9;
        const uint16_t v = (r < rows) ? ldg16_ef(a.hs + (size_t)(base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
        *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
      }
    }
    if (tid < kTileRows) sTok[tid] = (tid < rows) ? (int)ldg32<true>(a.perm_tok + base + tid, pol_ef) : -1;
  }

  cp_async_wait<2>();  // Only wait for slabs 0, 1 (8 KB)!
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);

#pragma unroll 1
  for (int b = 0; b < nb2; ++b) {
    const int b_n16w = n16_w0 + 16 * b;
    if (b > 0) {
      load_flags(b_n16w, fl);
      load_w(b_n16w, w_cur, 0);
      load_w(b_n16w, w_nxt, 1);
      load_s(b_n16w, s_cur, 0, fl);
      load_s(b_n16w, s_nxt, 1, fl);
    }
    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      if (b == 0) {
        if (p == 2) {
          cp_async_wait<1>();  // Slabs 2..5 ready
          __syncthreads();
        } else if (p == 6) {
          cp_async_wait<0>();  // Slabs 6..8 ready
          __syncthreads();
        }
      }
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s_cur[i];
        if constexpr (CS)
          if (!((fl[i] >> p) & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const uint8_t* slab = sA + p * 4096;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        uint32_t b0[4], b1[4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                           : (blk == 0 ? w_cur[i].z : w_cur[i].w);
            b0[2 * i + h] = e2m1x4_expand(word);
            b1[2 * i + h] = e2m1x4_expand_hi(word);
          }
        // Early in-place p+2 prefetch right after blk==1 unpack (hidden under blk==1 QMMAs!)
        if (blk == 1) {
          w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
          s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
          if (p + 2 < NS) {
            load_w(b_n16w, w_nxt, p + 2);
            load_s(b_n16w, s_nxt, p + 2, fl);
          }
        }
        const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + r_ld_base;
          const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
          const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
          const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            if ((jj & 1) == 0) {
              if (blk == 0)
                mma_e4m3_e2m1_b<0>(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sw[jj >> 1]);
              else
                mma_e4m3_e2m1_b<1>(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sw[jj >> 1]);
            } else {
              if (blk == 0)
                mma_e4m3_e2m1_b<2>(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sw[jj >> 1]);
              else
                mma_e4m3_e2m1_b<3>(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sw[jj >> 1]);
            }
          }
        }
      }
    }

    const int col2 = (n16_base - n16_0) * 16 + 256 * b + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
      if constexpr (YMODE == 2) {
        __nv_bfloat16* yg_bf = reinterpret_cast<__nv_bfloat16*>(a.y_grp);
        if (m0 >= 0) {
          __nv_bfloat16* row0 = yg_bf + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_bf16(row0 + 8 * jj, p01);
          }
        }
        if (m1 >= 0) {
          __nv_bfloat16* row1 = yg_bf + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_bf16(row1 + 8 * jj, p23);
          }
        }
      } else if constexpr (YMODE == 1) {
        __half* yg_h = reinterpret_cast<__half*>(a.y_grp);
        if (m0 >= 0) {
          __half* row0 = yg_h + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f16(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          __half* row1 = yg_h + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f16(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      } else {
        if (m0 >= 0) {
          float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      }
    }
  }
}

// V5 (DSGB10_PF_DOWN_V2=3): 4160 B slab stride, 1 LDGDEPBAR + 1 BAR.SYNC, 0 bank conflicts, 38,976 B SMEM, 2 CTAs/SM.
constexpr int kDownL2V5Slab = 4160;  // 4096 + 64: shifts odd slabs by 16 SMEM banks -> 0 LDGSTS & 0 LDS conflicts!
constexpr int kDownL2V5Smem = 9 * kDownL2V5Slab + 64 * 20 + 64 * 4;  // 38,976 B
static_assert(kDownL2V5Smem == 38976 && 2 * kDownL2V5Smem <= 101376, "2 CTAs/SM on GB10");

template <bool CS, int YMODE, bool HQ_EF = false>
__global__ void __launch_bounds__(256, 2) k_moe_down_l2_v5(L2DownArgs a) {
  constexpr int NS = kP2P;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;                                   // 37,440 B: [9][4160]
  uint8_t* sS = sA + 9 * kDownL2V5Slab;                // 1,280 B:  [64][20]
  int* sTok = reinterpret_cast<int*>(sS + 64 * 20);    // 256 B:    [64]

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int sub = (a.sub_tiles > 1) ? (int)blockIdx.x : 0;
  const int e = te.x;
  const int base = te.y + sub * kTileRows;
  const int rows = (a.sub_tiles > 1) ? min(kTileRows, max(0, te.z - sub * kTileRows)) : te.z;
  if (rows <= 0) return;
  const int mt = (rows + 15) >> 4;
  const int n16_0 = (a.n16_cnt > 0) ? a.n16_0 : (a.cb0 * 8);
  const int n16_cnt = (a.n16_cnt > 0) ? a.n16_cnt : (a.gcb * 8);
  const int n16_base = (a.sub_tiles > 1) ? n16_0 : (n16_0 + (int)blockIdx.x * n16_cnt);
  const int nb2 = (n16_cnt > 2 * warp) ? ((n16_cnt - 2 * warp + 15) >> 4) : 0;

  // Exact DOWN_V2=1 L2 policy: evict_first for 1-tile experts, normal for multi-tile (NEVER evict_last!)
  const uint64_t pol_w = l2_policy(te.w <= kTileRows ? 1 : 0);
  const uint64_t pol_ef = l2_policy(1);

  // Exact DOWN_V2=1 linear 512B/warp coalesced cp.async (288 128B-lines, 1 group, 0 LDGSTS bank conflicts via 4160B stride!)
  const uint32_t sA0 = smem_addr(sA);
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const int i = tid + j * 256;
    const int r = i / 36, c16 = i % 36;
    const int p = c16 >> 2, c = c16 & 3;
    cp_async16<HQ_EF>(sA0 + p * kDownL2V5Slab + r * 64 + 32 * ((c >> 1) ^ ((r >> 1) & 1)) + 16 * (c & 1),
                      a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_ef);
  }
  cp_async_commit();

  auto load_flags = [&](int n16w, uint32_t (&dst)[2]) {
    if constexpr (CS) {
      const uint32_t* c0 = a.w.c2.code + ((size_t)e * kT2P + n16w) * kB2P;
      dst[0] = ldg32_l1<true>(c0 + kP2P, pol_w);
      dst[1] = ldg32_l1<true>(c0 + kB2P + kP2P, pol_w);
    }
  };
  auto load_w = [&](int n16w, uint4 (&wd)[2], int p) {
    const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)n16w * kP2P * 32 + lane) * 16;
    wd[0] = ldg128<true>(w0 + (size_t)p * 512, pol_w);
    wd[1] = ldg128<true>(w0 + (size_t)(kP2P + p) * 512, pol_w);
  };
  auto load_s = [&](int n16w, uint32_t (&sd)[2], int p, const uint32_t (&f)[2]) {
    const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)n16w * kP2P * 8 + g) * 4;
    if constexpr (CS) {
      const uint32_t* c0 = a.w.c2.code + ((size_t)e * kT2P + n16w) * kB2P;
      sd[0] = ldg32_l1_sel(f[0], 1u << p, s0 + (size_t)p * 32, c0 + p, pol_w);
      sd[1] = ldg32_l1_sel(f[1], 1u << p, s0 + (size_t)(kP2P + p) * 32, c0 + kB2P + p, pol_w);
    } else {
      sd[0] = ldg32_l1<true>(s0 + (size_t)p * 32, pol_w);
      sd[1] = ldg32_l1<true>(s0 + (size_t)(kP2P + p) * 32, pol_w);
    }
  };

  const int n16_w0 = n16_base + 2 * warp;
  uint4 w_cur[2], w_nxt[2];
  uint32_t s_cur[2], s_nxt[2];
  uint32_t fl[2] = {0, 0};
  if (nb2 > 0) {
    load_flags(n16_w0, fl);
    load_w(n16_w0, w_cur, 0);
    load_w(n16_w0, w_nxt, 1);
    load_s(n16_w0, s_cur, 0, fl);
    load_s(n16_w0, s_nxt, 1, fl);
  }

#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int i = tid + j * 256;
    if (i < 64 * 9) {
      const int r = i / 9, k2 = i % 9;
      const uint16_t v = (r < rows) ? ldg16_ef(a.hs + (size_t)(base + r) * kKB2P + 2 * k2, pol_ef) : 0x7F7Fu;
      *reinterpret_cast<uint16_t*>(&sS[r * 20 + 2 * k2]) = v;
    }
  }
  if (tid < kTileRows) sTok[tid] = (tid < rows) ? (int)ldg32<true>(a.perm_tok + base + tid, pol_ef) : -1;

  cp_async_wait<0>();
  __syncthreads();

  const int r_ld_base = g;
  const int s_row_base = g + 8 * (lane & 1);

#pragma unroll 1
  for (int b = 0; b < nb2; ++b) {
    const int b_n16w = n16_w0 + 16 * b;
    if (b > 0) {
      load_flags(b_n16w, fl);
      load_w(b_n16w, w_cur, 0);
      load_w(b_n16w, w_nxt, 1);
      load_s(b_n16w, s_cur, 0, fl);
      load_s(b_n16w, s_nxt, 1, fl);
    }
    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) acc[mi][jj][0] = acc[mi][jj][1] = acc[mi][jj][2] = acc[mi][jj][3] = 0.f;

#pragma unroll
    for (int p = 0; p < NS; ++p) {
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s_cur[i];
        if constexpr (CS)
          if (!((fl[i] >> p) & 1u)) sw[i] = ((s_cur[i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const uint8_t* slab = sA + p * kDownL2V5Slab;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        uint32_t b0[4], b1[4], sfb[4];
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (h == 0) ? (blk == 0 ? w_cur[i].x : w_cur[i].y)
                                           : (blk == 0 ? w_cur[i].z : w_cur[i].w);
            b0[2 * i + h] = e2m1x4_expand(word);
            b1[2 * i + h] = e2m1x4_expand_hi(word);
            sfb[2 * i + h] = (sw[i] >> (8 * (2 * h + blk))) & 0xFFu;
          }
        if (blk == 1) {
          w_cur[0] = w_nxt[0]; w_cur[1] = w_nxt[1];
          s_cur[0] = s_nxt[0]; s_cur[1] = s_nxt[1];
          if (p + 2 < NS) {
            load_w(b_n16w, w_nxt, p + 2);
            load_s(b_n16w, s_nxt, p + 2, fl);
          }
          if (p == NS - 2 && b + 1 < nb2 && (lane & 7) == 0) {
            const int nxt_n16w = n16_w0 + 16 * (b + 1);
            const uint8_t* wn0 = a.w.w2 + (size_t)e * kW2P + ((size_t)nxt_n16w * kP2P * 32 + lane) * 16;
            prefetch_l2(wn0);
            prefetch_l2(wn0 + 512);
            prefetch_l2(wn0 + (size_t)kP2P * 512);
            prefetch_l2(wn0 + (size_t)(kP2P + 1) * 512);
          }
        }
        const int off_swz = 32 * (blk ^ ((r_ld_base >> 1) & 1)) + 8 * t;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + r_ld_base;
          const uint2 lo = *reinterpret_cast<const uint2*>(slab + r * 64 + off_swz);
          const uint2 hi = *reinterpret_cast<const uint2*>(slab + (r + 8) * 64 + off_swz);
          const uint32_t sfa = sS[(mi * 16 + s_row_base) * 20 + 2 * p + blk];
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
            mma_e4m3_e2m1(acc[mi][jj], lo.x, hi.x, lo.y, hi.y, b0[jj], b1[jj], sfa, sfb[jj]);
        }
      }
    }

    const int col2 = (n16_base - n16_0) * 16 + 256 * b + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int m0 = sTok[mi * 16 + g], m1 = sTok[mi * 16 + g + 8];
      if constexpr (YMODE == 2) {
        __nv_bfloat16* yg_bf = reinterpret_cast<__nv_bfloat16*>(a.y_grp);
        if (m0 >= 0) {
          __nv_bfloat16* row0 = yg_bf + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_bf16(row0 + 8 * jj, p01);
          }
        }
        if (m1 >= 0) {
          __nv_bfloat16* row1 = yg_bf + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_bf16(row1 + 8 * jj, p23);
          }
        }
      } else if constexpr (YMODE == 1) {
        __half* yg_h = reinterpret_cast<__half*>(a.y_grp);
        if (m0 >= 0) {
          __half* row0 = yg_h + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f16(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          __half* row1 = yg_h + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f16(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      } else {
        if (m0 >= 0) {
          float* row0 = a.y_grp + (size_t)m0 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p01 = pack_bf16x2(acc[mi][jj][0], acc[mi][jj][1]);
            red_add_v2_f32(row0 + 8 * jj, bf16_lo(p01), bf16_hi(p01));
          }
        }
        if (m1 >= 0) {
          float* row1 = a.y_grp + (size_t)m1 * a.group_cols + col2;
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const uint32_t p23 = pack_bf16x2(acc[mi][jj][2], acc[mi][jj][3]);
            red_add_v2_f32(row1 + 8 * jj, bf16_lo(p23), bf16_hi(p23));
          }
        }
      }
    }
  }
}

// Fire-and-forget coalesced L2 atomic adds (sm_90+/sm_121a PTX).
__device__ __forceinline__ void red_add_f32x2(float* p, float v0, float v1) {
  asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(p), "f"(v0), "f"(v1) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2_raw(__nv_bfloat16* p, uint32_t pk) {
  asm volatile("red.global.add.noftz.bf16x2 [%0], %1;" ::"l"(p), "r"(pk) : "memory");
}
__device__ __forceinline__ void red_add_bf16x2(__nv_bfloat16* p, float v0, float v1) {
  red_add_bf16x2_raw(p, pack_bf16x2(v0, v1));
}

// Direct L2-resident atomic-strip down kernel: accumulates routed expert outputs straight into
// y_strip [M][cols] (fp32 or bf16, zeroed before launch) with zero b.dout DRAM traffic.
constexpr int kDownAtSmem = kTileRows * kInterP + kTileRows * kKB2P + kTileRows * 4;

template <int D, bool H, bool CS, bool kBf16Strip>
__global__ void __launch_bounds__(128) k_moe_down_g_at(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols) {
  constexpr int LDA = kInterP, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * (LDA / 16); i += 128) {
    const int r = i / (LDA / 16), c16 = i % (LDA / 16);
    cp_async16<H>(sA0 + r * LDA + 32 * ((c16 >> 1) ^ ((r >> 1) & 1)) + 16 * (c16 & 1),
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP + 16 * c16, r < rows, pol_h);
  }
  cp_async_commit();
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P;
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + i % kKB2P] : 127;
  }
  // Preload 1-bit scale code flags into SMEM (eliminates STACK:80 local spill!)
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS)
        s[j][i] = ldg32_sel<H>(sfl[CS ? warp : 0][b][i], 1u << p, s0 + st * 32, c0 + (size_t)(8 * b + i) * kB2P + p, pol_w);
      else
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!(sfl[CS ? warp : 0][b][i] >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        const int unit = 2 * p + blk;
        uint32_t af[4][4], sfa[4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          if (mi >= mt) break;
          const int r = mi * 16 + g;
          const int off = 32 * (unit ^ ((r >> 1) & 1)) + 8 * t;
          const uint2 lo = *reinterpret_cast<const uint2*>(sA + r * LDA + off);
          const uint2 hi = *reinterpret_cast<const uint2*>(sA + (r + 8) * LDA + off);
          af[mi][0] = lo.x, af[mi][1] = hi.x, af[mi][2] = lo.y, af[mi][3] = hi.y;
          sfa[mi] = sS[(mi * 16 + g + 8 * (lane & 1)) * kKB2P + unit];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const uint32_t word = (&w[j][i].x)[2 * h + blk];
            const uint32_t b0 = e2m1x4_expand(word & 0xFFFFu), b1 = e2m1x4_expand(word >> 16);
            const uint32_t sfbw = sw[i];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
              if (mi < mt) {
                if (h == 0) {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<0>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<1>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                } else {
                  if (blk == 0)
                    mma_e4m3_e2m1_b<2>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                  else
                    mma_e4m3_e2m1_b<3>(acc[mi][2 * i + h], af[mi][0], af[mi][1], af[mi][2], af[mi][3], b0, b1, sfa[mi], sfbw);
                }
              }
          }
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * warp + 2 * t;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (mi >= mt) break;
      const int r0 = mi * 16 + g, r1 = r0 + 8;
      if (r0 < rows) {
        const size_t idx0 = (size_t)sTok[r0] * strip_cols + c_off;
        if constexpr (kBf16Strip) {
          __nv_bfloat16* p0 = static_cast<__nv_bfloat16*>(y_strip_v) + idx0;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_bf16x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        } else {
          float* p0 = static_cast<float*>(y_strip_v) + idx0;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
      }
      if (r1 < rows) {
        const size_t idx1 = (size_t)sTok[r1] * strip_cols + c_off;
        if constexpr (kBf16Strip) {
          __nv_bfloat16* p1 = static_cast<__nv_bfloat16*>(y_strip_v) + idx1;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_bf16x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        } else {
          float* p1 = static_cast<float*>(y_strip_v) + idx1;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}

// Blackwell native 488-TFLOPS MXFP4 x MXFP4 atomic-strip down kernel (DSGB10_PF_MOE_FP4=1).
// Stride 304 = 288 + 16 B (76 banks = 12 mod 32) gives 0 shared-memory bank conflicts and halves SMEM (20.9 KB).
constexpr int kInterP4 = kInterP / 2;
constexpr int kDownAtFp4Ld = kInterP4 + 16;  // 304 bytes
constexpr int kDownAtFp4Ldo = 128 + 8;
constexpr int kDownAtFp4Smem = kTileRows * kDownAtFp4Ld + kTileRows * kKB2P + kTileRows * 4 + 32 * kDownAtFp4Ldo * 2;

template <int D, bool H, bool CS, bool kBf16Strip>
__global__ void __launch_bounds__(128) k_moe_down_g_at_fp4(MoePArgs a, void* __restrict__ y_strip_v, int strip_cols) {
  constexpr int LDA = kDownAtFp4Ld, NS = kP2P;
  static_assert(NS % D == 0, "the ring holds whole steps of a column block");
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  const int4 te = a.tiles[tile];
  if (tile >= *a.ntiles) return;
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) / 16;
  const uint64_t pol_w = l2_policy((a.l2 & 2) && te.w <= kTileRows);
  const uint64_t pol_h = l2_policy(a.l2 & 4 ? 2 : 0);
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P, blk = i % kKB2P;
    cp_async16<H>(sA0 + r * LDA + 16 * blk,
                  a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP4 + 16 * blk, r < rows, pol_h);
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + blk] : 127;
  }
  cp_async_commit();
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg128<H>(w0 + st * 512, pol_w);
      if constexpr (CS)
        s[j][i] = ldg32_sel<H>(sfl[CS ? warp : 0][b][i], 1u << p, s0 + st * 32, c0 + (size_t)(8 * b + i) * kB2P + p, pol_w);
      else
        s[j][i] = ldg32<H>(s0 + st * 32, pol_w);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  for (int b = 0; b < nb; ++b) {
    [[maybe_unused]] const uint32_t fl0 = CS ? sfl[CS ? warp : 0][b][0] : 0u;
    [[maybe_unused]] const uint32_t fl1 = CS ? sfl[CS ? warp : 0][b][1] : 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      constexpr int kD = D;
      const int j = p % kD;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!((i ? fl1 : fl0) >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const int b0 = 2 * p, b1 = 2 * p + 1;
      uint32_t af[4][4], sfa[4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        af[mi][0] = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b0 + 4 * t);
        af[mi][1] = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b0 + 4 * t);
        af[mi][2] = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * b1 + 4 * t);
        af[mi][3] = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * b1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        sfa[mi] = (uint32_t)sS[ar * kKB2P + b0] | ((uint32_t)sS[ar * kKB2P + b1] << 8);
      }
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint32_t sfb0 = sw[i] & 0xFFFFu, sfb1 = sw[i] >> 16;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi)
          if (mi < mt) {
            mma_mxf4_k64(acc[mi][2 * i + 0], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[j][i].x, w[j][i].y, sfa[mi], sfb0);
            mma_mxf4_k64(acc[mi][2 * i + 1], af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                         w[j][i].z, w[j][i].w, sfa[mi], sfb1);
          }
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    if constexpr (kBf16Strip) {
      __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P + kTileRows * 4);
      const int c_base = (cb1 - a.cb0 + b) * 128;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        if (32 * hf >= rows) break;
        __syncthreads();
#pragma unroll
        for (int mi = 2 * hf; mi < 2 * hf + 2; ++mi)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int r = mi * 16 - 32 * hf + g, c = 32 * warp + 8 * j + 2 * t;
            *reinterpret_cast<uint32_t*>(&sO[r * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
            *reinterpret_cast<uint32_t*>(&sO[(r + 8) * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
          }
        __syncthreads();
        const int n = min(32, rows - 32 * hf);
        for (int r = warp; r < n; r += 4) {
          __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(y_strip_v) + (size_t)sTok[32 * hf + r] * strip_cols + c_base;
          const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sO[r * kDownAtFp4Ldo]);
          red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
          red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
        }
      }
    } else {
      const int c_off = (cb1 - a.cb0 + b) * 128 + 32 * warp + 2 * t;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        if (r0 < rows) {
          float* p0 = static_cast<float*>(y_strip_v) + (size_t)sTok[r0] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p0 + 8 * j, acc[mi][j][0], acc[mi][j][1]);
        }
        if (r1 < rows) {
          float* p1 = static_cast<float*>(y_strip_v) + (size_t)sTok[r1] * strip_cols + c_off;
#pragma unroll
          for (int j = 0; j < 4; ++j) red_add_f32x2(p1 + 8 * j, acc[mi][j][2], acc[mi][j][3]);
        }
      }
    }
  }
}


// Wave 2A: 4-CTA/SM zero-bank-conflict BF16-strip MXFP4 down kernel (24,192 B SMEM, REG<=128, STACK:0).
// LDA=288 with 1-bit XOR swizzle (blk ^ ((r >> 2) & 1)) eliminates bank conflicts at 4 CTAs/SM;
// streaming w2/s2/c2 (evict_first) + adaptive hq L2 policy (normal when nb==1 so hq+2*strip fit in 24MB L2,
// evict_first when nb>=2 so y_strip owns L2) eliminates L2 thrashing.
constexpr int kDownAtFp4Ld4Cta = kInterP4;  // 288 B
constexpr int kDownAtFp4Smem4Cta =
    kTileRows * kDownAtFp4Ld4Cta + kTileRows * kKB2P + kTileRows * 4 + 16 * kDownAtFp4Ldo * 2;  // 24,192 B

template <bool CS, bool H_EV1>
__global__ void __launch_bounds__(128, 4)
k_moe_down_g_at_fp4_bf16(MoePArgs a, __nv_bfloat16* __restrict__ y_strip, int strip_cols) {
  constexpr int D = 2, LDA = kDownAtFp4Ld4Cta, NS = kP2P;
  extern __shared__ __align__(16) uint8_t dsm[];
  uint8_t* sA = dsm;
  uint8_t* sS = dsm + kTileRows * LDA;
  int* sTok = reinterpret_cast<int*>(dsm + kTileRows * LDA + kTileRows * kKB2P);
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(dsm + kTileRows * LDA + kTileRows * kKB2P + kTileRows * 4);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int tile = blockIdx.y;
  if (tile >= *a.ntiles) return;
  const int4 te = a.tiles[tile];
  const int cb1 = a.cb0 + blockIdx.x * a.gcb, nb = min(a.gcb, a.cb0 + a.ncb - cb1);
  const int e = te.x, base = te.y, rows = te.z;
  const int mt = (rows + 15) >> 4;
  if (tid < rows) sTok[tid] = a.perm_tok[base + tid];
  const uint32_t sA0 = smem_addr(sA);
  for (int i = tid; i < kTileRows * kKB2P; i += 128) {
    const int r = i / kKB2P, blk = i % kKB2P;
    const int swz_blk = blk ^ ((r >> 2) & 1);
    cp_async16<false>(sA0 + r * LDA + 16 * swz_blk,
                      a.hq + (size_t)(base + (r < rows ? r : 0)) * kInterP4 + 16 * blk, r < rows, 0ULL);
    sS[i] = r < rows ? a.hs[(size_t)(base + r) * kKB2P + blk] : 127;
  }
  cp_async_commit();
  __shared__ uint32_t sfl[CS ? 4 : 1][10][2];
  const uint32_t* c0 = nullptr;
  if constexpr (CS) {
    c0 = a.w.c2.code + ((size_t)e * kT2P + cb1 * 8 + 2 * warp) * kB2P;
    if (lane < nb) {
      sfl[CS ? warp : 0][lane][0] = __ldg(c0 + (size_t)(8 * lane + 0) * kB2P + kP2P);
      sfl[CS ? warp : 0][lane][1] = __ldg(c0 + (size_t)(8 * lane + 1) * kB2P + kP2P);
    }
    __syncwarp();
  }
  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 32 + lane) * 16;
  const uint8_t* s0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb1 * 8 + 2 * warp) * kP2P * 8 + g) * 4;
  uint4 w[D][2];
  uint32_t s[D][2];
  auto load = [&](int j, int b, int p) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const size_t st = (size_t)(8 * b + i) * kP2P + p;
      w[j][i] = ldg_stream128(w0 + st * 512);
      if constexpr (CS)
        s[j][i] = ldg32_sel<false>(sfl[CS ? warp : 0][b][i], 1u << p, s0 + st * 32,
                                   c0 + (size_t)(8 * b + i) * kB2P + p, 0ULL);
      else
        s[j][i] = ldg_stream32(s0 + st * 32);
    }
  };
#pragma unroll
  for (int j = 0; j < D; ++j) load(j, 0, j);
  cp_async_wait<0>();
  __syncthreads();
  float acc[4][4][4];
  const int swz_bit = (g >> 2) & 1;
  auto do_block = [&]<int ODD>(int b) {
    [[maybe_unused]] const uint32_t fl0 = CS ? sfl[CS ? warp : 0][b][0] : 0u;
    [[maybe_unused]] const uint32_t fl1 = CS ? sfl[CS ? warp : 0][b][1] : 0u;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;
#pragma unroll
    for (int p = 0; p < NS; ++p) {
      const int j = (p + ODD) & 1;
      uint32_t sw[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        sw[i] = s[j][i];
        if constexpr (CS)
          if (!((i ? fl1 : fl0) >> p & 1u)) sw[i] = ((s[j][i] >> g) & 0x01010101u) + a.w.c2.base4;
      }
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const int sb0 = b0 ^ swz_bit, sb1 = b1 ^ swz_bit;
      const uint32_t sfb00 = sw[0] & 0xFFFFu, sfb01 = sw[0] >> 16;
      const uint32_t sfb10 = sw[1] & 0xFFFFu, sfb11 = sw[1] >> 16;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * sb0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * sb0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(sA + r0 * LDA + 16 * sb1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(sA + r1 * LDA + 16 * sb1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = (uint32_t)sS[ar * kKB2P + b0] | ((uint32_t)sS[ar * kKB2P + b1] << 8);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, w[j][0].x, w[j][0].y, sfa, sfb00);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, w[j][0].z, w[j][0].w, sfa, sfb01);
        mma_mxf4_k64(acc[mi][2], af0, af1, af2, af3, w[j][1].x, w[j][1].y, sfa, sfb10);
        mma_mxf4_k64(acc[mi][3], af0, af1, af2, af3, w[j][1].z, w[j][1].w, sfa, sfb11);
      }
      if (b + (p + D) / NS < nb) load(j, b + (p + D) / NS, (p + D) % NS);
    }
    const int c_base = (cb1 - a.cb0 + b) * 128;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      if (16 * mi >= rows) break;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 32 * warp + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[g * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(g + 8) * kDownAtFp4Ldo + c]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
      __syncthreads();
      const int n = min(16, rows - 16 * mi);
      for (int r = warp; r < n; r += 4) {
        __nv_bfloat16* dst = y_strip + (size_t)sTok[16 * mi + r] * strip_cols + c_base;
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(&sO[r * kDownAtFp4Ldo]);
        red_add_bf16x2_raw(dst + 2 * lane, src32[lane]);
        red_add_bf16x2_raw(dst + 64 + 2 * lane, src32[32 + lane]);
      }
    }
  };
  for (int b = 0; b < nb; ++b) {
    if (b & 1) do_block.template operator()<1>(b);
    else do_block.template operator()<0>(b);
  }
}

__device__ __forceinline__ void red_add_bf16x8(__nv_bfloat16* p, uint4 v) {
  asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// Wave 3A: Register-stationary w2 + 128-bit v4.bf16x2 L2 atomic down kernel (256 threads = 8 warps, 2 CTAs/SM,
// 24,192 B SMEM, <=114 reg, STACK:0, 0 odd-UR LDGSTS, bit-exact with k_moe_down_g_at_fp4_bf16).
// Pins one 128-col x 576-K block of w2 (36,864 B = 36 regs/thread) in registers ONCE per up to 256 rows with
// L2::evict_first so w2 is read 1.0x from DRAM and hq + y_strip remain L2-resident across all strips.
constexpr int kDownRegSmem = 2 * 32 * kInterP4 + 2 * 32 * kKB2P + 2 * 32 * 4 + 16 * kDownAtFp4Ldo * 2;  // 24,192 B

template <bool CS>
__global__ void __launch_bounds__(256, 2)
k_moe_down_reg_fp4_bf16(MoePArgs a, __nv_bfloat16* __restrict__ y_strip, int strip_cols) {
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  pdl_launch_dependents();
  pdl_wait();
  const int t_idx = (int)blockIdx.y;
  if (t_idx >= *a.ntiles) return;
  const int4 tk = a.tiles[t_idx];
  const int e = tk.x, base = tk.y, c = tk.z;
  const int b = (int)blockIdx.x;
  const int cb = a.cb0 + b;
  const uint64_t pol_ef = l2_policy(1);

  constexpr int offA1 = 32 * kInterP4;
  constexpr int offS0 = 2 * 32 * kInterP4;
  constexpr int offS1 = offS0 + 32 * kKB2P;
  constexpr int offT0 = offS1 + 32 * kKB2P;
  constexpr int offT1 = offT0 + 32 * 4;
  constexpr int offO  = offT1 + 32 * 4;
  __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(sm + offO);

  auto stage_rows = [&](int buf, int rstart) {
    const int nr = min(32, c - rstart);
    const uint32_t dstA = smem_addr(sm + (buf ? offA1 : 0));
    uint8_t* dstS = sm + (buf ? offS1 : offS0);
    int* dstT = reinterpret_cast<int*>(sm + (buf ? offT1 : offT0));
    for (int i = tid; i < 32 * kKB2P; i += 256) {
      const int r = i / kKB2P, blk = i % kKB2P;
      const int swz_blk = blk ^ ((r >> 2) & 1);
      cp_async16<false>(dstA + r * kInterP4 + 16 * swz_blk,
                        a.hq + (size_t)(base + rstart + (r < nr ? r : 0)) * kInterP4 + 16 * blk, r < nr, 0ULL);
      dstS[i] = r < nr ? a.hs[(size_t)(base + rstart + r) * kKB2P + blk] : 127;
    }
    if (tid < nr) dstT[tid] = a.perm_tok[base + rstart + tid];
    cp_async_commit();
  };
  stage_rows(0, 0);

  const uint8_t* w0 = a.w.w2 + (size_t)e * kW2P + ((size_t)(cb * 8 + warp) * kP2P * 32 + lane) * 16;
  const uint8_t* sc0 = a.w.s2 + (size_t)e * kS2P + ((size_t)(cb * 8 + warp) * kP2P * 8 + g) * 4;
  const uint32_t* c0 = CS ? (a.w.c2.code + ((size_t)e * kT2P + cb * 8 + warp) * kB2P) : nullptr;
  const uint32_t fl = CS ? ldg32<true>(c0 + kP2P, pol_ef) : 0u;

  uint4 wreg[kP2P];
  uint32_t sw[kP2P];
#pragma unroll
  for (int p = 0; p < kP2P; ++p) {
    wreg[p] = ldg128<true>(w0 + (size_t)p * 512, pol_ef);
    if constexpr (CS) {
      if ((fl >> p) & 1u)
        sw[p] = ldg32<true>(sc0 + (size_t)p * 32, pol_ef);
      else
        sw[p] = ((ldg32<true>(c0 + p, pol_ef) >> g) & 0x01010101u) + a.w.c2.base4;
    } else {
      sw[p] = ldg32<true>(sc0 + (size_t)p * 32, pol_ef);
    }
  }

  const int swz_bit = (g >> 2) & 1;
  const int c_base = b * 128;
  int buf = 0;
  for (int rstart = 0; rstart < c; rstart += 32) {
    const int nr = min(32, c - rstart);
    const bool has_next = (rstart + 32 < c);
    if (has_next) stage_rows(buf ^ 1, rstart + 32);
    if (has_next) cp_async_wait<1>();
    else cp_async_wait<0>();
    __syncthreads();

    const uint8_t* curA = sm + (buf ? offA1 : 0);
    const uint8_t* curS = sm + (buf ? offS1 : offS0);
    const int* curTok = reinterpret_cast<const int*>(sm + (buf ? offT1 : offT0));
    const int mt = (nr + 15) >> 4;

    float acc[2][2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.f;

#pragma unroll
    for (int p = 0; p < kP2P; ++p) {
      const int b0 = 2 * p, b1 = 2 * p + 1;
      const int sb0 = b0 ^ swz_bit, sb1 = b1 ^ swz_bit;
      const uint32_t sfb0 = sw[p] & 0xFFFFu, sfb1 = sw[p] >> 16;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        if (mi >= mt) break;
        const int r0 = mi * 16 + g, r1 = r0 + 8;
        const uint32_t af0 = *reinterpret_cast<const uint32_t*>(curA + r0 * kInterP4 + 16 * sb0 + 4 * t);
        const uint32_t af1 = *reinterpret_cast<const uint32_t*>(curA + r1 * kInterP4 + 16 * sb0 + 4 * t);
        const uint32_t af2 = *reinterpret_cast<const uint32_t*>(curA + r0 * kInterP4 + 16 * sb1 + 4 * t);
        const uint32_t af3 = *reinterpret_cast<const uint32_t*>(curA + r1 * kInterP4 + 16 * sb1 + 4 * t);
        const int ar = r0 + 8 * (lane & 1);
        const uint32_t sfa = (uint32_t)curS[ar * kKB2P + b0] | ((uint32_t)curS[ar * kKB2P + b1] << 8);
        mma_mxf4_k64(acc[mi][0], af0, af1, af2, af3, wreg[p].x, wreg[p].y, sfa, sfb0);
        mma_mxf4_k64(acc[mi][1], af0, af1, af2, af3, wreg[p].z, wreg[p].w, sfa, sfb1);
      }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      if (16 * mi >= nr) break;
      if (mi > 0) __syncthreads();
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = 16 * warp + 8 * j + 2 * t;
        *reinterpret_cast<uint32_t*>(&sO[g * kDownAtFp4Ldo + col]) = pack_bf16x2(acc[mi][j][0], acc[mi][j][1]);
        *reinterpret_cast<uint32_t*>(&sO[(g + 8) * kDownAtFp4Ldo + col]) = pack_bf16x2(acc[mi][j][2], acc[mi][j][3]);
      }
      __syncthreads();
      const int n = min(16, nr - 16 * mi);
      const int r = tid >> 4, c8 = (tid & 15) * 8;
      if (r < n) {
        __nv_bfloat16* dst = y_strip + (size_t)curTok[16 * mi + r] * strip_cols + c_base + c8;
        red_add_bf16x8(dst, *reinterpret_cast<const uint4*>(&sO[r * kDownAtFp4Ldo + c8]));
      }
    }
    if (has_next) __syncthreads();
    buf ^= 1;
  }
}

struct StripRsArgs {
  const void* y_strip;
  const __nv_bfloat16 *shout, *sh_sub;
  int M, rq, c0, cols;
  __nv_bfloat16* out;
  size_t ld_out;
};

template <bool kBf16Strip, bool kBf16Wire, bool kZero>
__global__ void __launch_bounds__(256) k_moe_strip_rs(comm::DevChannel ch, StripRsArgs a, uint32_t piece) {
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB;
  const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;  // 32-bit div: no 64-bit ABI stack
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)comm::send_buf(ch, s);
    if constexpr (kBf16Strip && kBf16Wire) {
      if (!a.shout) {
        // Pure contiguous streaming copy: quarter k of y_strip [M][cols] is contiguous in memory!
        const size_t q_u4 = (size_t)a.rq * (a.cols / 8);
        const size_t p_u4 = i * (piece / 16);
        const size_t max_u4 = (size_t)a.M * (a.cols / 8);
        uint4* ys = reinterpret_cast<uint4*>(const_cast<void*>(a.y_strip));
        const int lane = threadIdx.x & 31;
        const bool aligned128 = ((reinterpret_cast<uintptr_t>(ys) & 127u) == 0);
        for (int k = 0; k < 4; ++k) {
          const size_t base = (size_t)k * q_u4 + p_u4;
          uint4* dst = sb + (size_t)k * pl;
          for (uint32_t j = t0; j < pl; j += stride) {
            const size_t idx = base + j;
            if (idx < max_u4) {
              if constexpr (kZero) {
                dst[j] = ys[idx];
                ys[idx] = make_uint4(0, 0, 0, 0);
              } else {
                dst[j] = __ldcs(ys + idx);
              }
            } else {
              dst[j] = make_uint4(0, 0, 0, 0);
            }
            if constexpr (!kZero) {
              // Drop dead dirty y_strip cache lines from L2 immediately (0 DRAM writeback traffic!).
              // piece is 128B-aligned (multiple of 8 uint4s), cols is 128-bf16 (256B)-aligned, so every
              // 8-lane sub-warp covers one exact 128B line with uniform (j < pl) and (idx < max_u4).
              __syncwarp(0xFFu << (lane & ~7));
              if (aligned128 && (lane & 7) == 0 && idx + 7 < max_u4)
                asm volatile("discard.global.L2 [%0], 128;" ::"l"(ys + idx) : "memory");
            }
          }
        }
        return;
      }
    }
    for (int k = 0; k < 4; ++k) {
      uint4* dst = sb + (size_t)k * pl;
      for (uint32_t j = t0; j < pl; j += stride) {
        const uint32_t e = (uint32_t)((i * piece + (size_t)j * 16) / kElemB);
        const uint32_t cols32 = (uint32_t)a.cols;
        const uint32_t r32 = e / cols32;
        const int r = (int)r32, lc = (int)(e - r32 * cols32), col = a.c0 + lc;
        const int m = k * a.rq + r;
        uint4 outv = make_uint4(0, 0, 0, 0);
        if (m < a.M) {
          if constexpr (kBf16Strip && kBf16Wire) {
            uint4* yp = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(const_cast<void*>(a.y_strip)) +
                                                 (size_t)m * a.cols + lc);
            outv = kZero ? *yp : __ldcs(yp);
            if constexpr (kZero) *yp = make_uint4(0, 0, 0, 0);
            const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
            outv = make_uint4(pack_bf16x2(bf16_lo(outv.x) + bf16_lo(sv.x), bf16_hi(outv.x) + bf16_hi(sv.x)),
                              pack_bf16x2(bf16_lo(outv.y) + bf16_lo(sv.y), bf16_hi(outv.y) + bf16_hi(sv.y)),
                              pack_bf16x2(bf16_lo(outv.z) + bf16_lo(sv.z), bf16_hi(outv.z) + bf16_hi(sv.z)),
                              pack_bf16x2(bf16_lo(outv.w) + bf16_lo(sv.w), bf16_hi(outv.w) + bf16_hi(sv.w)));
          } else if constexpr (kBf16Strip && !kBf16Wire) {
            uint2* yp = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(const_cast<void*>(a.y_strip)) +
                                                 (size_t)m * a.cols + lc);
            const uint2 v = kZero ? *yp : __ldcs(yp);
            if constexpr (kZero) *yp = make_uint2(0, 0);
            float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x), f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
            if (a.shout) {
              const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
              f0 += bf16_lo(sv.x), f1 += bf16_hi(sv.x), f2 += bf16_lo(sv.y), f3 += bf16_hi(sv.y);
            }
            outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
          } else if constexpr (!kBf16Strip && !kBf16Wire) {
            uint4* yp = reinterpret_cast<uint4*>(static_cast<float*>(const_cast<void*>(a.y_strip)) +
                                                 (size_t)m * a.cols + lc);
            outv = kZero ? *yp : __ldcs(yp);
            if constexpr (kZero) *yp = make_uint4(0, 0, 0, 0);
            if (a.shout) {
              const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
              float f0 = __uint_as_float(outv.x) + bf16_lo(sv.x);
              float f1 = __uint_as_float(outv.y) + bf16_hi(sv.x);
              float f2 = __uint_as_float(outv.z) + bf16_lo(sv.y);
              float f3 = __uint_as_float(outv.w) + bf16_hi(sv.y);
              outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
            }
          } else {
            uint4* yp0 = reinterpret_cast<uint4*>(static_cast<float*>(const_cast<void*>(a.y_strip)) +
                                                  (size_t)m * a.cols + lc);
            const uint4 v0 = kZero ? yp0[0] : __ldcs(yp0);
            const uint4 v1 = kZero ? yp0[1] : __ldcs(yp0 + 1);
            if constexpr (kZero) { yp0[0] = make_uint4(0, 0, 0, 0); yp0[1] = make_uint4(0, 0, 0, 0); }
            float f[8] = {__uint_as_float(v0.x), __uint_as_float(v0.y), __uint_as_float(v0.z), __uint_as_float(v0.w),
                          __uint_as_float(v1.x), __uint_as_float(v1.y), __uint_as_float(v1.z), __uint_as_float(v1.w)};
            if (a.shout) {
              const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
              f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
              f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
            }
            outv = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]),
                              pack_bf16x2(f[4], f[5]), pack_bf16x2(f[6], f[7]));
          }
        }
        dst[j] = outv;
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      const uint32_t e = (uint32_t)((i * piece + (size_t)j * 16) / kElemB);
      const uint32_t cols32 = (uint32_t)a.cols;
      const uint32_t r32 = e / cols32;
      const int r = (int)r32, col = a.c0 + (int)(e - r32 * cols32);
      if constexpr (!kBf16Wire) {
        float4 v = comm::sum4_f32(ch, s, qoff + (size_t)j * 16);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          v.x += bf16_lo(sv.x), v.y += bf16_hi(sv.x), v.z += bf16_lo(sv.y), v.w += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
      } else {
        const int p = comm::slot(s);
        const size_t o = qoff + (size_t)j * 16;
        const uint4 v0 = comm::ld_cv16(ch.src[p][0] + o);
        const uint4 v1 = comm::ld_cv16(ch.src[p][1] + o);
        const uint4 v2 = comm::ld_cv16(ch.src[p][2] + o);
        const uint4 v3 = comm::ld_cv16(ch.src[p][3] + o);
        float f0 = __uint_as_float(v0.x << 16), f1 = __uint_as_float(v0.x & 0xffff0000u);
        float f2 = __uint_as_float(v0.y << 16), f3 = __uint_as_float(v0.y & 0xffff0000u);
        float f4 = __uint_as_float(v0.z << 16), f5 = __uint_as_float(v0.z & 0xffff0000u);
        float f6 = __uint_as_float(v0.w << 16), f7 = __uint_as_float(v0.w & 0xffff0000u);
        f0 += __uint_as_float(v1.x << 16); f1 += __uint_as_float(v1.x & 0xffff0000u);
        f2 += __uint_as_float(v1.y << 16); f3 += __uint_as_float(v1.y & 0xffff0000u);
        f4 += __uint_as_float(v1.z << 16); f5 += __uint_as_float(v1.z & 0xffff0000u);
        f6 += __uint_as_float(v1.w << 16); f7 += __uint_as_float(v1.w & 0xffff0000u);
        f0 += __uint_as_float(v2.x << 16); f1 += __uint_as_float(v2.x & 0xffff0000u);
        f2 += __uint_as_float(v2.y << 16); f3 += __uint_as_float(v2.y & 0xffff0000u);
        f4 += __uint_as_float(v2.z << 16); f5 += __uint_as_float(v2.z & 0xffff0000u);
        f6 += __uint_as_float(v2.w << 16); f7 += __uint_as_float(v2.w & 0xffff0000u);
        f0 += __uint_as_float(v3.x << 16); f1 += __uint_as_float(v3.x & 0xffff0000u);
        f2 += __uint_as_float(v3.y << 16); f3 += __uint_as_float(v3.y & 0xffff0000u);
        f4 += __uint_as_float(v3.z << 16); f5 += __uint_as_float(v3.z & 0xffff0000u);
        f6 += __uint_as_float(v3.w << 16); f7 += __uint_as_float(v3.w & 0xffff0000u);
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f0 += bf16_lo(sv.x), f1 += bf16_hi(sv.x), f2 += bf16_lo(sv.y), f3 += bf16_hi(sv.y);
          f4 += bf16_lo(sv.z), f5 += bf16_hi(sv.z), f6 += bf16_lo(sv.w), f7 += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f0, f1), pack_bf16x2(f2, f3),
                       pack_bf16x2(f4, f5), pack_bf16x2(f6, f7));
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}


// Wave-5 PACK_V2: high-BW warp-per-2-rows pack + 2x ILP hoisted 4-rank RS reduce (DSGB10_PF_PACK_V2=7),
// bit-exact with k_moe_strip_rs for kBf16Strip/kBf16Wire/shout/sh_sub/zero_on_consume. Each warp handles 64
// consecutive 16-byte send units (two 512B bursts, i.e. two 256-col rows), with power-of-two shift/mask
// replacing integer div/mod and STG.EF stores for the single-use send buffer.
template <bool kBf16Strip, bool kBf16Wire, bool kZero, bool POW2>
__global__ void __launch_bounds__(256) k_moe_strip_rs_v2(comm::DevChannel ch, StripRsArgs a, uint32_t piece) {
  const uint64_t pol_ef = l2_policy(1);
  const uint64_t s0 = comm::next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const int lane = threadIdx.x & 31;
  const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  constexpr size_t kElemB = kBf16Wire ? 2 : 4;
  constexpr int kGroup = kBf16Wire ? 8 : 4;  // elements in one 16-byte wire unit
  const int colsG = a.cols / kGroup;
  const int cshift = __ffs(colsG) - 1;
  const int cmask = colsG - 1;
  const size_t qbytes = (size_t)a.rq * a.cols * kElemB;
  const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;  // 32-bit div: no 64-bit ABI stack
  const size_t pl_full = piece / 16;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s));
    const size_t base_u = i * pl_full;
    if constexpr (kBf16Strip && kBf16Wire) {
      if (!a.shout) {
        // Pure contiguous streaming copy: quarter k of y_strip [M][cols] is contiguous in memory.
        const size_t q_u4 = (size_t)a.rq * (a.cols / 8);
        const size_t max_u4 = (size_t)a.M * (a.cols / 8);
        uint4* ys = reinterpret_cast<uint4*>(const_cast<void*>(a.y_strip));
        const bool aligned128 = ((reinterpret_cast<uintptr_t>(ys) & 127u) == 0);
        for (int k = 0; k < 4; ++k) {
          uint4* dstk = sb + (size_t)k * pl;
          const size_t base = (size_t)k * q_u4 + base_u;
          for (uint32_t jb = (uint32_t)warp_g * 64; jb < pl; jb += (uint32_t)nwarps * 64) {
            for (int u = 0; u < 2; ++u) {
              const uint32_t j = jb + u * 32 + lane;
              const bool jok = j < pl;
              const size_t idx = base + j;
              uint4 outv = make_uint4(0, 0, 0, 0);
              if (jok) {
                if (idx < max_u4) {
                  outv = kZero ? ys[idx] : __ldcs(ys + idx);
                  if constexpr (kZero) ys[idx] = make_uint4(0, 0, 0, 0);
                }
                stg128<true>(dstk + j, outv, pol_ef);
              }
              if constexpr (!kZero) {
                // All 8 lanes of the sub-warp have issued their store (and thus resolved their __ldcs
                // load) before lane 0 discards the dead 128B y_strip line.
                __syncwarp(0xFFu << (lane & ~7));
                if (aligned128 && jok && (lane & 7) == 0 && idx + 7 < max_u4)
                  asm volatile("discard.global.L2 [%0], 128;" ::"l"(ys + idx) : "memory");
              }
            }
          }
        }
        return;
      }
    }
    for (int k = 0; k < 4; ++k) {
      uint4* dstk = sb + (size_t)k * pl;
      for (uint32_t jb = (uint32_t)warp_g * 64; jb < pl; jb += (uint32_t)nwarps * 64) {
        for (int u = 0; u < 2; ++u) {
          const uint32_t j = jb + u * 32 + lane;
          if (j >= pl) continue;
          const size_t uu = base_u + j;
          int r, cg;
          if constexpr (POW2) {
            r = (int)(uu >> cshift);
            cg = (int)(uu & cmask);
          } else {
            const uint32_t u32 = (uint32_t)uu;
            const uint32_t cg32 = (uint32_t)colsG;
            r = (int)(u32 / cg32);
            cg = (int)(u32 - (uint32_t)r * cg32);
          }
          const int m = k * a.rq + r;
          const int col = a.c0 + cg * kGroup;
          uint4 outv = make_uint4(0, 0, 0, 0);
          if (m < a.M) {
            if constexpr (kBf16Strip && kBf16Wire) {
              uint4* yp = reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(const_cast<void*>(a.y_strip)) +
                                                   (size_t)m * a.cols + cg * 8);
              outv = kZero ? *yp : __ldcs(yp);
              if constexpr (kZero) *yp = make_uint4(0, 0, 0, 0);
              const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
              outv = make_uint4(pack_bf16x2(bf16_lo(outv.x) + bf16_lo(sv.x), bf16_hi(outv.x) + bf16_hi(sv.x)),
                                pack_bf16x2(bf16_lo(outv.y) + bf16_lo(sv.y), bf16_hi(outv.y) + bf16_hi(sv.y)),
                                pack_bf16x2(bf16_lo(outv.z) + bf16_lo(sv.z), bf16_hi(outv.z) + bf16_hi(sv.z)),
                                pack_bf16x2(bf16_lo(outv.w) + bf16_lo(sv.w), bf16_hi(outv.w) + bf16_hi(sv.w)));
            } else if constexpr (kBf16Strip && !kBf16Wire) {
              uint2* yp = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(const_cast<void*>(a.y_strip)) +
                                                   (size_t)m * a.cols + cg * 4);
              const uint2 v = kZero ? *yp : __ldcs(yp);
              if constexpr (kZero) *yp = make_uint2(0, 0);
              float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x), f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
              if (a.shout) {
                const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
                f0 += bf16_lo(sv.x), f1 += bf16_hi(sv.x), f2 += bf16_lo(sv.y), f3 += bf16_hi(sv.y);
              }
              outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
            } else if constexpr (!kBf16Strip && !kBf16Wire) {
              uint4* yp = reinterpret_cast<uint4*>(static_cast<float*>(const_cast<void*>(a.y_strip)) +
                                                   (size_t)m * a.cols + cg * 4);
              outv = kZero ? *yp : __ldcs(yp);
              if constexpr (kZero) *yp = make_uint4(0, 0, 0, 0);
              if (a.shout) {
                const uint2 sv = __ldcs(reinterpret_cast<const uint2*>(a.shout + (size_t)m * kDimP + col));
                float f0 = __uint_as_float(outv.x) + bf16_lo(sv.x);
                float f1 = __uint_as_float(outv.y) + bf16_hi(sv.x);
                float f2 = __uint_as_float(outv.z) + bf16_lo(sv.y);
                float f3 = __uint_as_float(outv.w) + bf16_hi(sv.y);
                outv = make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
              }
            } else {
              uint4* yp0 = reinterpret_cast<uint4*>(static_cast<float*>(const_cast<void*>(a.y_strip)) +
                                                    (size_t)m * a.cols + cg * 8);
              const uint4 v0 = kZero ? yp0[0] : __ldcs(yp0);
              const uint4 v1 = kZero ? yp0[1] : __ldcs(yp0 + 1);
              if constexpr (kZero) {
                yp0[0] = make_uint4(0, 0, 0, 0);
                yp0[1] = make_uint4(0, 0, 0, 0);
              }
              float f[8] = {__uint_as_float(v0.x), __uint_as_float(v0.y), __uint_as_float(v0.z), __uint_as_float(v0.w),
                            __uint_as_float(v1.x), __uint_as_float(v1.y), __uint_as_float(v1.z), __uint_as_float(v1.w)};
              if (a.shout) {
                const uint4 sv = __ldcs(reinterpret_cast<const uint4*>(a.shout + (size_t)m * kDimP + col));
                f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
                f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
              }
              outv = make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                                pack_bf16x2(f[6], f[7]));
            }
          }
          stg128<true>(dstk + j, outv, pol_ef);
        }
      }
    }
  };
  copy(0, s0);
  comm::post_grid(ch, s0, 4 * len(0), comm::kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    if (i + 1 < npieces) comm::post_grid(ch, s + 1, 4 * len(i + 1), comm::kOpReduceScatter);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    const uint8_t* p0 = comm::src(ch, s, 0) + qoff;
    const uint8_t* p1 = comm::src(ch, s, 1) + qoff;
    const uint8_t* p2 = comm::src(ch, s, 2) + qoff;
    const uint8_t* p3 = comm::src(ch, s, 3) + qoff;
    const size_t base_u = i * pl_full;
    auto emit = [&](uint32_t j, uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
      const size_t uu = base_u + j;
      int r, cg;
      if constexpr (POW2) {
        r = (int)(uu >> cshift);
        cg = (int)(uu & cmask);
      } else {
        const uint32_t u32 = (uint32_t)uu;
        const uint32_t cg32 = (uint32_t)colsG;
        r = (int)(u32 / cg32);
        cg = (int)(u32 - (uint32_t)r * cg32);
      }
      const int col = a.c0 + cg * kGroup;
      if constexpr (!kBf16Wire) {
        float f0 = __uint_as_float(v0.x), f1 = __uint_as_float(v0.y), f2 = __uint_as_float(v0.z),
              f3 = __uint_as_float(v0.w);
        f0 += __uint_as_float(v1.x), f1 += __uint_as_float(v1.y), f2 += __uint_as_float(v1.z),
            f3 += __uint_as_float(v1.w);
        f0 += __uint_as_float(v2.x), f1 += __uint_as_float(v2.y), f2 += __uint_as_float(v2.z),
            f3 += __uint_as_float(v2.w);
        f0 += __uint_as_float(v3.x), f1 += __uint_as_float(v3.y), f2 += __uint_as_float(v3.z),
            f3 += __uint_as_float(v3.w);
        if (a.sh_sub) {
          const uint2 sv = *reinterpret_cast<const uint2*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f0 += bf16_lo(sv.x), f1 += bf16_hi(sv.x), f2 += bf16_lo(sv.y), f3 += bf16_hi(sv.y);
        }
        *reinterpret_cast<uint2*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint2(pack_bf16x2(f0, f1), pack_bf16x2(f2, f3));
      } else {
        float f[8];
        comm::bf16x8_to_f32(v0, f);
        {
          float t[8];
          comm::bf16x8_to_f32(v1, t);
#pragma unroll
          for (int q = 0; q < 8; ++q) f[q] += t[q];
        }
        {
          float t[8];
          comm::bf16x8_to_f32(v2, t);
#pragma unroll
          for (int q = 0; q < 8; ++q) f[q] += t[q];
        }
        {
          float t[8];
          comm::bf16x8_to_f32(v3, t);
#pragma unroll
          for (int q = 0; q < 8; ++q) f[q] += t[q];
        }
        if (a.sh_sub) {
          const uint4 sv = *reinterpret_cast<const uint4*>(a.sh_sub + (size_t)r * a.ld_out + col);
          f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
          f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
        }
        *reinterpret_cast<uint4*>(a.out + (size_t)r * a.ld_out + col) =
            make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                       pack_bf16x2(f[6], f[7]));
      }
    };
    uint32_t j = t0;
    for (; j + stride < pl; j += 2 * stride) {
      const size_t j1 = j + stride;
      const size_t o0 = (size_t)j * 16, o1 = j1 * 16;
      const uint4 a0 = comm::ld_cv16(p0 + o0), a1 = comm::ld_cv16(p1 + o0), a2 = comm::ld_cv16(p2 + o0),
                  a3 = comm::ld_cv16(p3 + o0);
      const uint4 b0 = comm::ld_cv16(p0 + o1), b1 = comm::ld_cv16(p1 + o1), b2 = comm::ld_cv16(p2 + o1),
                  b3 = comm::ld_cv16(p3 + o1);
      emit(j, a0, a1, a2, a3);
      emit((uint32_t)j1, b0, b1, b2, b3);
    }
    for (; j < pl; j += stride) {
      const size_t o0 = (size_t)j * 16;
      emit(j, comm::ld_cv16(p0 + o0), comm::ld_cv16(p1 + o0), comm::ld_cv16(p2 + o0), comm::ld_cv16(p3 + o0));
    }
    if (i + 2 < npieces) {
      if (i > 0) comm::wait_posted(ch, s + 1);
      copy(i + 2, s + 2);
    }
  }
  comm::finish_grid(ch, s0 + npieces - 1);
}

// Wave 2: decoupled single-strip copy/post and RS reduce. copy_post streams the bf16 L2-hot strip into
// its RDMA contribution buffers (zeroing them when !DISCARD, else discarding the dead L2 lines) and
// publishes all pieces after one grid fence (no ch.arrive race across pieces).
template <bool DISCARD>
__global__ void __launch_bounds__(256) k_moe_strip_copy_post(comm::DevChannel ch, void* y_strip, int M, int rq,
                                                             int cols, int strip_idx, uint64_t* s_base_dev,
                                                             uint32_t piece) {
  const size_t qbytes = (size_t)rq * cols * 2;
  const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;
  const uint64_t s0 = (strip_idx == 0) ? comm::next_seq(ch) : (*s_base_dev + (uint64_t)strip_idx * npieces);
  if (strip_idx == 0 && blockIdx.x == 0 && threadIdx.x == 0) *s_base_dev = s0;
  const size_t pl_full = piece / 16;
  const size_t q_u4 = (size_t)rq * (cols / 8);
  const size_t max_u4 = (size_t)M * (cols / 8);
  uint4* ys = reinterpret_cast<uint4*>(y_strip);
  const int lane = threadIdx.x & 31;
  const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int nwarps = (gridDim.x * blockDim.x) >> 5;
  const uint64_t pol_ef = l2_policy(1);
  for (uint32_t i = 0; i < npieces; ++i) {
    const uint32_t len_i = (uint32_t)(qbytes - (size_t)i * piece < piece ? qbytes - (size_t)i * piece : piece);
    const uint32_t pl = len_i / 16;
    uint4* sb = reinterpret_cast<uint4*>(comm::send_buf(ch, s0 + i));
    const size_t base_u = (size_t)i * pl_full;
    for (int k = 0; k < 4; ++k) {
      uint4* dstk = sb + (size_t)k * pl;
      const size_t base = (size_t)k * q_u4 + base_u;
      for (uint32_t jb = (uint32_t)warp_g * 64; jb < pl; jb += (uint32_t)nwarps * 64) {
        for (int u = 0; u < 2; ++u) {
          const uint32_t j = jb + u * 32 + lane;
          const bool jok = j < pl;
          const size_t idx = base + j;
          uint4 outv = make_uint4(0, 0, 0, 0);
          if (jok) {
            if (idx < max_u4) {
              outv = DISCARD ? __ldcs(ys + idx) : ys[idx];
              if constexpr (!DISCARD) ys[idx] = make_uint4(0, 0, 0, 0);
            }
            stg128<true>(dstk + j, outv, pol_ef);
          }
          if constexpr (DISCARD) {
            __syncwarp(0xFFu << (lane & ~7));
            if (jok && (lane & 7) == 0 && idx + 7 < max_u4)
              asm volatile("discard.global.L2 [%0], 128;" ::"l"(ys + idx) : "memory");
          }
        }
      }
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned total = gridDim.x;
    bool last = (total == 1);
    if (!last) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      last = atomicAdd(ch.arrive, 1u) == total - 1;
      if (last) {
        *ch.arrive = 0;
        asm volatile("fence.acq_rel.sys;" ::: "memory");
      }
    } else {
      asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
    if (last) {
      for (uint32_t i = 0; i < npieces; ++i) {
        const uint32_t len_i =
            (uint32_t)(qbytes - (size_t)i * piece < piece ? qbytes - (size_t)i * piece : piece);
        comm::Flag* f = ch.post[comm::slot(s0 + i)];
        comm::st_relaxed_sys_u64(reinterpret_cast<uint64_t*>(&f->nbytes),
                                 (uint64_t)(4u * len_i) | ((uint64_t)comm::kOpReduceScatter << 32));
        comm::st_release_sys(&f->seq, s0 + i);
      }
    }
  }
}

template <bool POW2, bool IS_LAST>
__global__ void __launch_bounds__(256) k_moe_strip_rs_reduce(comm::DevChannel ch, const __nv_bfloat16* sh_sub,
                                                             int rq, int c0, int cols, __nv_bfloat16* out,
                                                             size_t ld_out, int strip_idx,
                                                             const uint64_t* s_base_dev, uint32_t piece) {
  const size_t qbytes = (size_t)rq * cols * 2;
  const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;
  const uint64_t s0 = *s_base_dev + (uint64_t)strip_idx * npieces;
  const int colsG = cols / 8, cshift = __ffs(colsG) - 1, cmask = colsG - 1;
  const size_t pl_full = piece / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t i = 0; i < npieces; ++i) {
    const uint64_t s = s0 + i;
    comm::wait_all(ch, s);
    const uint32_t len_i = (uint32_t)(qbytes - (size_t)i * piece < piece ? qbytes - (size_t)i * piece : piece);
    const uint32_t pl = len_i / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    const uint8_t* p0 = comm::src(ch, s, 0) + qoff;
    const uint8_t* p1 = comm::src(ch, s, 1) + qoff;
    const uint8_t* p2 = comm::src(ch, s, 2) + qoff;
    const uint8_t* p3 = comm::src(ch, s, 3) + qoff;
    const size_t base_u = (size_t)i * pl_full;
    auto emit = [&](uint32_t j, uint4 v0, uint4 v1, uint4 v2, uint4 v3) {
      const size_t uu = base_u + j;
      int r, cg;
      if constexpr (POW2) {
        r = (int)(uu >> cshift);
        cg = (int)(uu & cmask);
      } else {
        const uint32_t u32 = (uint32_t)uu;
        const uint32_t cg32 = (uint32_t)colsG;
        r = (int)(u32 / cg32);
        cg = (int)(u32 - (uint32_t)r * cg32);
      }
      const int col = c0 + cg * 8;
      float f[8];
      comm::bf16x8_to_f32(v0, f);
      {
        float t[8];
        comm::bf16x8_to_f32(v1, t);
#pragma unroll
        for (int q = 0; q < 8; ++q) f[q] += t[q];
      }
      {
        float t[8];
        comm::bf16x8_to_f32(v2, t);
#pragma unroll
        for (int q = 0; q < 8; ++q) f[q] += t[q];
      }
      {
        float t[8];
        comm::bf16x8_to_f32(v3, t);
#pragma unroll
        for (int q = 0; q < 8; ++q) f[q] += t[q];
      }
      if (sh_sub) {
        const uint4 sv = *reinterpret_cast<const uint4*>(sh_sub + (size_t)r * ld_out + col);
        f[0] += bf16_lo(sv.x), f[1] += bf16_hi(sv.x), f[2] += bf16_lo(sv.y), f[3] += bf16_hi(sv.y);
        f[4] += bf16_lo(sv.z), f[5] += bf16_hi(sv.z), f[6] += bf16_lo(sv.w), f[7] += bf16_hi(sv.w);
      }
      *reinterpret_cast<uint4*>(out + (size_t)r * ld_out + col) =
          make_uint4(pack_bf16x2(f[0], f[1]), pack_bf16x2(f[2], f[3]), pack_bf16x2(f[4], f[5]),
                     pack_bf16x2(f[6], f[7]));
    };
    uint32_t j = t0;
    for (; j + stride < pl; j += 2 * stride) {
      const size_t j1 = j + stride;
      const size_t o0 = (size_t)j * 16, o1 = j1 * 16;
      const uint4 a0 = comm::ld_cv16(p0 + o0), a1 = comm::ld_cv16(p1 + o0), a2 = comm::ld_cv16(p2 + o0),
                  a3 = comm::ld_cv16(p3 + o0);
      const uint4 b0 = comm::ld_cv16(p0 + o1), b1 = comm::ld_cv16(p1 + o1), b2 = comm::ld_cv16(p2 + o1),
                  b3 = comm::ld_cv16(p3 + o1);
      emit(j, a0, a1, a2, a3);
      emit((uint32_t)j1, b0, b1, b2, b3);
    }
    for (; j < pl; j += stride) {
      const size_t o0 = (size_t)j * 16;
      emit(j, comm::ld_cv16(p0 + o0), comm::ld_cv16(p1 + o0), comm::ld_cv16(p2 + o0), comm::ld_cv16(p3 + o0));
    }
  }
  if constexpr (IS_LAST) comm::finish_grid(ch, s0 + npieces - 1);
}

size_t align256(size_t b) { return (b + 255) & ~(size_t)255; }

// Workspace carve-up (shared by moe_prefill and its size query).
struct MoePWs {
  int *cnt, *off, *cursor, *ntiles, *ntiles128, *ntiles256, *done;
  int4 *tiles, *tiles128, *tiles256;
  int *perm_tok, *pos_of, *pos_srt;
  float* perm_w;
  uint8_t *hq, *hs, *shq, *shs;
  __nv_bfloat16 *dout, *shout;
  int* up_nwork;
  uint32_t* up_ticket;
  int4* up_work;
  size_t dout_bytes;
  size_t bytes;
};

static bool pf_lean_mem_on() {
  static const bool on = [] {
    const char* e = std::getenv("DSGB10_PF_LEAN_MEM");
    return e && *e && std::atoi(e) != 0;
  }();
  return on;
}
static int pf_moe_at_env() {
  static const int v = [] {
    const char* e = std::getenv("DSGB10_PF_MOE_AT");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  return v;
}

MoePWs carve(void* base, int M, int E) {
  const size_t P = (size_t)M * kTopK, maxt = E + P / 16 + 1;
  const size_t maxt128 = E + P / 128 + 1, maxt256 = E + P / 256 + 1;
  uint8_t* p = static_cast<uint8_t*>(base);
  size_t o = 0;
  auto take = [&](size_t b) {
    uint8_t* r = p ? p + o : nullptr;
    o += align256(b);
    return r;
  };
  MoePWs w;
  w.cnt = reinterpret_cast<int*>(take(E * 4));
  w.off = reinterpret_cast<int*>(take((E + 1) * 4));
  w.cursor = reinterpret_cast<int*>(take(E * 4));
  w.ntiles = reinterpret_cast<int*>(take(4));
  w.ntiles128 = reinterpret_cast<int*>(take(4));
  w.ntiles256 = reinterpret_cast<int*>(take(4));
  w.done = reinterpret_cast<int*>(take((size_t)kColBlocks * ((M + kGroupRows - 1) / kGroupRows) * 4));
  w.tiles = reinterpret_cast<int4*>(take(maxt * 16));
  w.tiles128 = reinterpret_cast<int4*>(take(maxt128 * 16));
  w.tiles256 = reinterpret_cast<int4*>(take(maxt256 * 16));
  w.perm_tok = reinterpret_cast<int*>(take(P * 4));
  w.pos_of = reinterpret_cast<int*>(take(P * 4));
  w.pos_srt = reinterpret_cast<int*>(take(P * 4));
  w.perm_w = reinterpret_cast<float*>(take(P * 4));
  w.hq = take(P * kInterP);
  w.hs = take(P * kKB2P);
  w.shq = take((size_t)M * kInterP);
  w.shs = take((size_t)M * kKB2P);
  // LEAN_MEM: large non-fused prefill chunks (M > 2730, PF_MOE_AT > 0) write straight into ping-pong
  // L2 strips and never touch dout. Omit dout for those M (saving 960 MiB/rank at M=16384), while keeping
  // full dout for small/fused M <= 2730 (CUDA Graph wide decode + short prompts + CED replay; <= 205 MiB,
  // which fits inside the 220 MiB M=16384 non-dout workspace with zero extra VRAM and zero runtime malloc!).
  const bool lean_dout = pf_lean_mem_on() && pf_moe_at_env() > 0 && !moe_prefill_fuses(M);
  w.dout_bytes = lean_dout ? 0 : P * kDimP * 2;
  w.dout = lean_dout ? nullptr : reinterpret_cast<__nv_bfloat16*>(take(w.dout_bytes));
  w.shout = reinterpret_cast<__nv_bfloat16*>(take((size_t)M * kDimP * 2));
  const size_t max_upw = 3u * ((size_t)E + P / 96u + 1u);
  w.up_nwork = reinterpret_cast<int*>(take(4));
  w.up_ticket = reinterpret_cast<uint32_t*>(take(4));
  w.up_work = reinterpret_cast<int4*>(take(max_upw * 16));
  w.bytes = o;
  return w;
}

PrefillTuning g_tune;
// k_moe_down_g's column blocks per CTA by default, for the separate and the fused combine (0: k_moe_down_p)
constexpr int kDownGroup = 0, kDownGroupF = 0;
constexpr int kTileOrder = 0;   // tile_pos's k by default (0: descending count)
constexpr int kUpPrefetch = 1;  // Wave 3B: L2 prefetch 1 chunk ahead wins across ALL M=160..4096 (-3.0 to -5.7 ms/step)

// k_moe_down_g by column groups of G blocks, with g_tune.dring (3 or 9) weight steps in flight
void launch_down_g(MoePArgs a, int G, int maxt, bool fused, bool h, cudaStream_t st) {
  using K = void (*)(MoePArgs);
  static const K ks[2][2][2] = {{{k_moe_down_g<3, false, false>, k_moe_down_g<3, false, true>},
                                 {k_moe_down_g<3, true, false>, k_moe_down_g<3, true, true>}},
                                {{k_moe_down_g<9, false, false>, k_moe_down_g<9, false, true>},
                                 {k_moe_down_g<9, true, false>, k_moe_down_g<9, true, true>}}};
  a.gcb = G;
  const int ncg = (a.ncb + G - 1) / G;
  launch_pdl(ks[g_tune.dring == 9][fused][h], fused ? dim3(maxt, ncg) : dim3(ncg, maxt), dim3(128), kDownGSmem, st,
             true, a);
}

int pf_swz_cfg() {
  if (g_test_swz >= 0) return g_test_swz;
  static const int v = []() { const char* e = std::getenv("DSGB10_PF_FP8_SWZ"); return (e && *e) ? std::atoi(e) : 0; }();
  return v;
}
int pf_tile_cfg() {
  if (g_test_tile >= 0) return g_test_tile;
  static const int v = []() { const char* e = std::getenv("DSGB10_PF_FP8_TILE"); return (e && *e) ? std::atoi(e) : 0; }();
  return v;
}
int pf_woa_var() {
  if (g_test_woa >= 0) return g_test_woa;
  static const int v = []() { const char* e = std::getenv("DSGB10_PF_WOA_VAR"); return (e && *e) ? std::atoi(e) : 0; }();
  return v;
}
int moe_up_v2_mode() {
  if (g_test_up_v2 >= 0) return g_test_up_v2;
  static const int v = []() { const char* e = std::getenv("DSGB10_PF_UP_V2"); return (e && *e) ? std::atoi(e) : 0; }();
  return v;
}
int moe_down_v2_mode() {
  if (g_test_down_v2 >= 0) return g_test_down_v2;
  static const int v = []() { const char* e = std::getenv("DSGB10_PF_DOWN_V2"); return (e && *e) ? std::atoi(e) : 0; }();
  return v;
}
int moe_down_hq_ef_on() {
  if (g_test_down_hq_ef >= 0) return g_test_down_hq_ef != 0;
  static const int v = []() {
    const char* e = std::getenv("DSGB10_PF_DOWN_HQ_EF");
    return (e && *e) ? (std::atoi(e) != 0) : 1;
  }();
  return v != 0;
}
int moe_wide_opt_mode() {
  if (g_test_wide_opt >= 0) return g_test_wide_opt;
  static const int v = []() { const char* e = std::getenv("DSGB10_WIDE_OPT"); return (e && *e) ? std::atoi(e) : 0; }();
  return v;
}
int t128_ord() {
  if (g_test_t128_ord >= 0) return g_test_t128_ord;
  static const int v = []() {
    const char* e = std::getenv("DSGB10_PF_T128_ORD");
    return (e && *e) ? std::max(0, std::atoi(e)) : 0;
  }();
  return v;
}
int up_p43a_on() {
  if (g_test_up_p43a >= 0) return g_test_up_p43a != 0;
  static const int v = []() {
    const char* e = std::getenv("DSGB10_PF_UP_P43A");
    return (e && *e) ? (std::atoi(e) != 0) : 1;
  }();
  return v != 0;
}
int up_pipe_min_m() {
  if (g_up_pipe_min_m_ovr > 0) return std::max(1024, g_up_pipe_min_m_ovr);
  static const int v = []() {
    const char* e = std::getenv("DSGB10_PF_UP_PIPE_MIN_M");
    return std::max(1024, (e && *e) ? std::atoi(e) : 1024);
  }();
  return v;
}

void gemm_fp8_any(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, int epi,
                  uint8_t* hq, uint8_t* hs, int n_inter, cudaStream_t st) {
  if (M < 1 || K % 64 || nseg < 1 || nseg > kMaxSegs) die("gemm_fp8_p: M=%d K=%d nseg=%d", M, K, nseg);
  GemmArgs a{};
  a.xq = xq, a.xs = xs, a.M = M, a.K = K, a.nseg = nseg, a.hq = hq, a.hs = hs, a.n_inter = n_inter;
  bool all128 = true;
  for (int i = 0; i < nseg; ++i) {
    a.seg[i] = segs[i];
    if (segs[i].N % 64) die("gemm_fp8_p: segment %d N=%d not a multiple of 64", i, segs[i].N);
    all128 &= segs[i].N % 128 == 0;
  }
  // Tiles (measured at M = 2048 / 4096, docs in README): 128x128 with 4 warps of 64x64 and 3 stages
  // (48 KB, two CTAs per SM) beats 8-warp and 128x256 / 256x128 tiles by 5-25 %.
  // Env-var gated pure-FP8 prefill optimizations (0-bit exact, default OFF):
  //   DSGB10_PF_FP8_SWZ:  0=off, 1=adaptive 2D swz (12MiB)+Y evict_first, 2=no hints, 3=8MiB+Y hint,
  //                       4/5=W-stationary + Y hint, 6=opt K-loop only, 7=Y evict_first only
  //   DSGB10_PF_FP8_TILE: 0=default, 1..14 wave-efficiency adaptive tiles (9=64x64/64x128/128x128)
  const int swz_cfg = pf_swz_cfg();
  const int tile_cfg = pf_tile_cfg();
  auto wave_eff = [](int ctas, int slots) -> float {
    if (ctas <= 0) return 1.f;
    const int waves = (ctas + slots - 1) / slots;
    return (float)ctas / (float)(waves * slots);
  };
  const int v = g_tune.fp8;
  const bool use_opt = (swz_cfg > 0 || tile_cfg > 0) && v == 0 && (epi == kEpiBf16 || epi == kEpiSwiglu);
  if (epi == kEpiSwiglu) {
    if (n_inter % 64) die("gemm_fp8_swiglu_p: N=%d", n_inter);
    if (use_opt) {
      if (g_tune.small || M <= g_tune.sh_m) {
        launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
        return;
      }
      static const bool sm_tile = !std::getenv("DSGB10_PF_SMALL_TILE") || std::atoi(std::getenv("DSGB10_PF_SMALL_TILE")) != 0;
      if (sm_tile && M <= 192 && (n_inter % 32 == 0)) {
        return launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      }
      const int nt128 = n_inter / 64;
      const int ctas128 = nt128 * ((M + 127) / 128);
      if (tile_cfg >= 6 && tile_cfg <= 14) {
        const float eff128 = wave_eff(ctas128, 96);
        const int ctas64x128 = nt128 * ((M + 63) / 64);
        const float eff64x128 = wave_eff(ctas64x128, 96);
        const int nt64 = n_inter / 32;
        const int ctas64x64 = nt64 * ((M + 63) / 64);
        const float eff64x64 = wave_eff(ctas64x64, 144);
        const bool starved = ctas128 < 48 && M < 1024;
        const float m_util128 = (float)M / (float)(((M + 127) / 128) * 128);
        const float m_util64 = (float)M / (float)(((M + 63) / 64) * 64);
        const float eff128_m = (M < 512) ? (eff128 * m_util128) : eff128;
        const float eff64x128_m = (M < 512) ? (eff64x128 * m_util64) : eff64x128;
        const float eff64x64_m = (M < 512) ? (eff64x64 * m_util64) : eff64x64;
        if ((M >= 17 && starved) || (M >= 64 && eff128_m < 0.78f)) {
          if (tile_cfg >= 7 && eff64x64_m > (starved ? eff128_m + 0.04f : eff64x128_m + 0.12f))
            return launch_gemm_fp8_opt<64, 64, 32, 32, 4, kEpiSwiglu, 3>(a, nt64, swz_cfg, st);
          if (eff64x128_m > eff128_m + 0.08f) {
            if (tile_cfg >= 8) return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
            return launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
          }
        }
        if (tile_cfg == 13) return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
        if ((tile_cfg == 12 || tile_cfg == 14) && (n_inter % 128 == 0)) {
          const int nt256 = n_inter / 128;
          if (nt256 * ((M + 127) / 128) >= 96)
            return launch_gemm_fp8_opt<128, 256, 64, 64, 4, kEpiSwiglu, 1>(a, nt256, swz_cfg, st);
        }
        if ((tile_cfg == 11 || tile_cfg == 14) && (K % 128 == 0))
          return launch_gemm_fp8_k128<128, 128, 64, 32, 3, kEpiSwiglu, 1>(a, nt128, swz_cfg, st);
        if (tile_cfg == 10) return launch_gemm_fp8_opt<128, 128, 64, 32, 4, kEpiSwiglu, 1>(a, nt128, swz_cfg, st);
        if (tile_cfg == 8 && K >= 4096)
          return launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
        return launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiSwiglu, 2>(a, nt128, swz_cfg, st);
      }
      const bool small_grid = (M >= 128 && ctas128 < 256);
      if (small_grid && (tile_cfg == 1 || tile_cfg == 3))
        launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiSwiglu>(a, nt128, swz_cfg, st);
      else if (small_grid && tile_cfg == 5)
        launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiSwiglu>(a, nt128, swz_cfg, st);
      else if (small_grid && tile_cfg == 4)
        launch_gemm_fp8_opt<128, 64, 64, 32, 4, kEpiSwiglu>(a, n_inter / 32, swz_cfg, st);
      else if (tile_cfg == 2 || tile_cfg == 3)
        launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiSwiglu>(a, nt128, swz_cfg, st);
      else
        launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiSwiglu>(a, nt128, swz_cfg, st);
      return;
    }
    const int sh_lim = g_tune.sh_m > 0 ? std::max(g_tune.sh_m, 384) : 0;  // Wave 3B: 32x64 beats 128x128 through M=384
    if (g_tune.small || M <= sh_lim) {  // 32 columns of w1 and w3 a tile: one act_quant group
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiSwiglu>(a, n_inter / 32, st);
      return;
    }
    if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiSwiglu>(a, n_inter / 64, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiSwiglu>(a, n_inter / 64, st);
    return;
  }
  if (g_tune.small) {  // small-M tiles: narrower N tiles for more CTAs; each output's K chain unchanged
    const int sb = g_tune.small == 1 ? 64 : 32;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) {
      if (segs[i].N % sb) die("gemm_fp8_p: small tiles: segment %d N=%d not a multiple of %d", i, segs[i].N, sb);
      a.tile0[i + 1] = a.tile0[i] + segs[i].N / sb;
    }
    if (sb == 64) launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    else launch_gemm_fp8<32, 32, 32, 16, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (use_opt) {
    int nt128 = 0, nt64 = 0;
    for (int i = 0; i < nseg; ++i) nt64 += segs[i].N / 64;
    if (all128)
      for (int i = 0; i < nseg; ++i) nt128 += segs[i].N / 128;
    if (tile_cfg >= 6 && tile_cfg <= 14) {
      static const bool sm_tile = !std::getenv("DSGB10_PF_SMALL_TILE") || std::atoi(std::getenv("DSGB10_PF_SMALL_TILE")) != 0;
      if (sm_tile && M <= 32 && nt64 <= 128) {
        a.tile0[0] = 0;
        for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
        return launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, nt64, st);
      }
      if (!all128) {
        a.tile0[0] = 0;
        for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
        // Wave 1: narrow N (e.g. wq_a+wkv N=448 -> nt64=7) would launch alone 7-14 CTAs on 48 SMs with
        // 128x64; 32x64 fills all SMs and is bit-identical (same K chain per output).
        if (sm_tile && M <= 256 && nt64 <= 12)
          return launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, nt64, st);
        const int ctas128x64 = nt64 * ((M + 127) / 128);
        const int ctas64x64 = nt64 * ((M + 63) / 64);
        if (tile_cfg >= 7 && M >= 64 && wave_eff(ctas128x64, 96) < 0.78f &&
            wave_eff(ctas64x64, 144) > wave_eff(ctas128x64, 96) + 0.10f)
          return launch_gemm_fp8_opt<64, 64, 32, 32, 4, kEpiBf16, 3>(a, nt64, swz_cfg, st);
        return launch_gemm_fp8_opt<128, 64, 64, 32, 4, kEpiBf16, 2>(a, nt64, swz_cfg, st);
      }
      const int ctas128 = nt128 * ((M + 127) / 128);
      const float eff128 = wave_eff(ctas128, 96);
      const int ctas64x128 = nt128 * ((M + 63) / 64);
      const float eff64x128 = wave_eff(ctas64x128, 96);
      const int ctas64x64 = nt64 * ((M + 63) / 64);
      const float eff64x64 = wave_eff(ctas64x64, 144);
      const bool starved = ctas128 < 48 && M < 1024;
      const float m_util128 = (float)M / (float)(((M + 127) / 128) * 128);
      const float m_util64 = (float)M / (float)(((M + 63) / 64) * 64);
      const float eff128_m = (M < 512) ? (eff128 * m_util128) : eff128;
      const float eff64x128_m = (M < 512) ? (eff64x128 * m_util64) : eff64x128;
      const float eff64x64_m = (M < 512) ? (eff64x64 * m_util64) : eff64x64;
      if ((M >= 17 && starved) || (M >= 64 && eff128_m < 0.78f)) {
        if (tile_cfg >= 7 && eff64x64_m > (starved ? eff128_m + 0.04f : eff64x128_m + 0.12f)) {
          a.tile0[0] = 0;
          for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
          return launch_gemm_fp8_opt<64, 64, 32, 32, 4, kEpiBf16, 3>(a, nt64, swz_cfg, st);
        }
        if (eff64x128_m > eff128_m + 0.08f) {
          a.tile0[0] = 0;
          for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 128;
          if (tile_cfg >= 8) return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiBf16, 2>(a, nt128, swz_cfg, st);
          return launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiBf16, 2>(a, nt128, swz_cfg, st);
        }
      }
      if (tile_cfg == 13) {
        a.tile0[0] = 0;
        for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 128;
        return launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiBf16, 2>(a, nt128, swz_cfg, st);
      }
      if (tile_cfg == 12 || tile_cfg == 14) {
        bool all256 = true;
        int nt256 = 0;
        for (int i = 0; i < nseg; ++i) {
          all256 &= (segs[i].N % 256 == 0);
          nt256 += segs[i].N / 256;
        }
        if (all256 && nt256 * ((M + 127) / 128) >= 96) {
          a.tile0[0] = 0;
          for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 256;
          return launch_gemm_fp8_opt<128, 256, 64, 64, 4, kEpiBf16, 1>(a, nt256, swz_cfg, st);
        }
      }
      a.tile0[0] = 0;
      for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 128;
      if ((tile_cfg == 11 || tile_cfg == 14) && (K % 128 == 0))
        return launch_gemm_fp8_k128<128, 128, 64, 32, 3, kEpiBf16, 1>(a, nt128, swz_cfg, st);
      if (tile_cfg == 10) return launch_gemm_fp8_opt<128, 128, 64, 32, 4, kEpiBf16, 1>(a, nt128, swz_cfg, st);
      if (tile_cfg == 8 && K >= 4096)
        return launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiBf16, 2>(a, nt128, swz_cfg, st);
      return launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiBf16, 2>(a, nt128, swz_cfg, st);
    }
    const bool small_grid = all128 && M >= 128 && (nt128 * ((M + 127) / 128) < 256);
    const int bn = (!all128 || (small_grid && tile_cfg == 4)) ? 64 : 128;
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
    const int nt = a.tile0[nseg];
    if (bn == 64)
      launch_gemm_fp8_opt<128, 64, 64, 32, 4, kEpiBf16>(a, nt, swz_cfg, st);
    else if (small_grid && (tile_cfg == 1 || tile_cfg == 3))
      launch_gemm_fp8_opt<64, 128, 32, 64, 4, kEpiBf16>(a, nt, swz_cfg, st);
    else if (small_grid && tile_cfg == 5)
      launch_gemm_fp8_opt<64, 128, 32, 32, 4, kEpiBf16>(a, nt, swz_cfg, st);
    else if (tile_cfg == 2 || tile_cfg == 3)
      launch_gemm_fp8_opt<128, 128, 64, 32, 3, kEpiBf16>(a, nt, swz_cfg, st);
    else
      launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiBf16>(a, nt, swz_cfg, st);
    return;
  }
  int bn = v == 2 || v == 5 ? 256 : 128;
  for (int i = 0; i < nseg; ++i)
    if (segs[i].N % bn) bn = all128 ? 128 : 64;
  a.tile0[0] = 0;
  for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / bn;
  const int nt = a.tile0[nseg];
  if (M <= 128 && v == 0 && bn == 128 && nt < 96) {
    a.tile0[0] = 0;
    for (int i = 0; i < nseg; ++i) a.tile0[i + 1] = a.tile0[i] + segs[i].N / 64;
    launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, a.tile0[nseg], st);
    return;
  }
  if (bn == 64) {
    // Wave 3B: narrow N (e.g. wqa+wkv N=448 -> nt=7) starves 48 SMs with BM=128 up to M=768; BM=32 saturates all 48 SMs (bit-identical)
    if (v == 0 && M <= 768 && ((M + 127) / 128) * nt < 48)
      launch_gemm_fp8<32, 64, 32, 32, 4, kEpiBf16>(a, nt, st);
    else
      launch_gemm_fp8<128, 64, 64, 32, 4, kEpiBf16>(a, nt, st);
  }
  else if (bn == 256 && v == 5) launch_gemm_fp8<128, 256, 64, 64, 4, kEpiBf16>(a, nt, st);
  else if (bn == 256) launch_gemm_fp8<128, 256, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 1) launch_gemm_fp8<128, 128, 64, 32, 3, kEpiBf16>(a, nt, st);
  else if (v == 3) launch_gemm_fp8<256, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
  else if (v == 4) launch_gemm_fp8<128, 128, 64, 32, 4, kEpiBf16>(a, nt, st);
  else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiBf16>(a, nt, st);
}

}  // namespace

void gemm_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const Fp8Seg* segs, int nseg, int K, cudaStream_t st) {
  gemm_fp8_any(xq, xs, M, segs, nseg, K, kEpiBf16, nullptr, nullptr, 0, st);
}

void sum4_bf16_p(const __nv_bfloat16* part, size_t slot, size_t n, __nv_bfloat16* out, cudaStream_t st) {
  if (n % 8 || slot % 8) die("sum4_bf16_p: n=%zu slot=%zu", n, slot);
  if (!n) return;
  const size_t n16 = n / 8;
  const int blocks = (int)std::min<size_t>((n16 + 255) / 256, 48 * 8);
  launch_pdl(k_sum4_bf16, dim3(blocks), dim3(256), 0, st, true, reinterpret_cast<const uint4*>(part), slot / 8, n16,
             reinterpret_cast<uint4*>(out));
}

void gemm_fp8_swiglu_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* w1, const uint8_t* s1,
                       const uint8_t* w3, const uint8_t* s3, int N, int K, uint8_t* hq, uint8_t* hs, cudaStream_t st) {
  const Fp8Seg segs[2] = {{w1, s1, nullptr, N}, {w3, s3, nullptr, N}};
  gemm_fp8_any(xq, xs, M, segs, 2, K, kEpiSwiglu, hq, hs, N, st);
}

void gemm_bf16_p(const __nv_bfloat16* x, int M, const uint8_t* W, int N, int K, float* y, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 32) die("gemm_bf16_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, nullptr, N, N, y, nullptr, nullptr, nullptr};
  // small-M tiles (router gate N=384 / DSpark gate N=128: avoid 3..21 CTA SM starvation on 48-SM GB10; bit-identical K-order)
  if (g_tune.small == 1 && N % 32 == 0) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
  if (g_tune.small == 2 && N % 16 == 0) return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
  if (g_tune.gate_m > 0 && (N == 384 || N == 128)) {
    // Short-M router/gate 16x16 tiles saturate all 48 SMs on GB10 (bit-identical K/64 order; inspired by https://github.com/blaesus/dsgx10).
    if (((N == 384 && M <= 64) || (N == 128 && M <= 128)) && N % 16 == 0)
      return launch_gemm16<16, 16, 16, 16, 4, false>(a, st);
    if (M <= std::max(g_tune.gate_m, 384)) return launch_gemm16<32, 32, 32, 16, 4, false>(a, st);
    if (M <= 1024 && N % 64 == 0) return launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
  }
  if (N % 128 == 0) launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else if (N % 64 == 0) launch_gemm16<128, 64, 64, 32, 3, false>(a, st);
  else launch_gemm16<128, 32, 32, 32, 3, false>(a, st);
}

void gemm_bf16_rows_p(const __nv_bfloat16* x, int M, int K, const uint16_t* W0, const uint16_t* W1, int N0, int N,
                      float* y0, float* y1, bool round_bf16, cudaStream_t st) {
  if (M < 1 || K % 64 || N0 % 64 || N % 64 || N0 > N || (N > N0 && !W1))
    die("gemm_bf16_rows_p: M=%d N0=%d N=%d K=%d", M, N0, N, K);
  G16Args a{x, K, M, K, reinterpret_cast<const uint8_t*>(W0), nullptr, N, N, y0, nullptr, nullptr, nullptr};
  a.ldw = K, a.N0 = N0, a.W1 = reinterpret_cast<const uint8_t*>(W1), a.yf1 = y1, a.rnd = round_bf16;
  // 128x128 tiles while they make two waves, else 64x64 (both divide every segment)
  if (N0 % 128 == 0 && N % 128 == 0 && N / 128 * ((M + 127) / 128) >= 96)
    launch_gemm16<128, 128, 64, 32, 3, false>(a, st);
  else
    launch_gemm16<64, 64, 32, 32, 4, false>(a, st);
}

void gemm_woa_fp8_p(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W, const uint8_t* S, int N, int K,
                    int group_rows, uint8_t* q, uint8_t* qs, cudaStream_t st, bool fp4_out) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_fp8_p: M=%d N=%d K=%d", M, N, K);
  GemmArgs a{};
  a.xq = xq; a.xs = xs; a.M = M; a.K = K; a.nseg = 1;
  a.seg[0] = Fp8Seg{W, S, nullptr, N, N};
  a.tile0[0] = 0; a.tile0[1] = N / 128;
  a.hq = q; a.hs = qs; a.n_inter = N;
  a.ldx = K * (N / group_rows);
  a.group_rows = group_rows;
  const int swz_cfg = pf_swz_cfg();
  if (M <= 256) {
    a.tile0[1] = N / 64;
    if (swz_cfg > 0 && M >= 128) {
      if (fp4_out) launch_gemm_fp8_opt<64, 64, 32, 32, 3, kEpiActQuantFp4>(a, N / 64, swz_cfg, st);
      else launch_gemm_fp8_opt<64, 64, 32, 32, 3, kEpiActQuant>(a, N / 64, swz_cfg, st);
    } else if (fp4_out) {
      launch_gemm_fp8<64, 64, 32, 32, 3, kEpiActQuantFp4>(a, N / 64, st);
    } else {
      launch_gemm_fp8<64, 64, 32, 32, 3, kEpiActQuant>(a, N / 64, st);
    }
  } else if (fp4_out) {
    if (swz_cfg > 0) launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiActQuantFp4>(a, N / 128, swz_cfg, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiActQuantFp4>(a, N / 128, st);
  } else {
    if (swz_cfg > 0) launch_gemm_fp8_opt<128, 128, 64, 64, 3, kEpiActQuant>(a, N / 128, swz_cfg, st);
    else launch_gemm_fp8<128, 128, 64, 64, 3, kEpiActQuant>(a, N / 128, st);
  }
}

void gemm_woa_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, int group_rows,
                __nv_bfloat16* y, uint8_t* q, uint8_t* qs, cudaStream_t st) {
  if (M < 1 || K % 64 || N % 128 || group_rows % 128) die("gemm_woa_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K * (N / group_rows), M, K, W, S, N, group_rows, nullptr, y, q, qs};
  // 128x256 tiles while they make two waves or more; smaller tiles for short chunks
  const int mtiles = (M + 127) / 128;
  const bool t256 = N % 256 == 0 && group_rows % 256 == 0;
  if (g_tune.small == 1) return launch_gemm16<32, 64, 32, 32, 4, true>(a, st);
  if (g_tune.small == 2) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  if (g_tune.w16 == 1 && t256) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (g_tune.w16 == 2) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else if (g_tune.w16 == 3) launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
  else if (pf_woa_var() == 11) launch_gemm16_pf<64, 128, 64, 16, 3, true, 2>(a, st);
  else if (t256 && N / 256 * mtiles >= 96) launch_gemm16<128, 256, 64, 64, 3, true>(a, st);
  else if (N / 128 * mtiles >= 96) launch_gemm16<128, 128, 64, 32, 3, true>(a, st);
  else launch_gemm16<64, 64, 32, 32, 4, true>(a, st);
}

void gemm_fp8w_f32_p(const __nv_bfloat16* x, int M, const uint8_t* W, const uint8_t* S, int N, int K, float* y,
                     cudaStream_t st) {
  if (M < 1 || K % 64 || N % 64) die("gemm_fp8w_f32_p: M=%d N=%d K=%d", M, N, K);
  G16Args a{x, K, M, K, W, S, N, N, y, nullptr, nullptr, nullptr};
  if (N == 384 && M <= 256) return launch_gemm16<32, 32, 32, 16, 4, true>(a, st);
  launch_gemm16<128, 64, 64, 32, 3, true>(a, st);
}

void prefill_tuning(const PrefillTuning& t) { g_tune = t; }

namespace {
std::string g_pf_file, g_pf_text = "\x01";
long g_pf_stamp = -2;
int g_pf_rank = -1;
void pf_apply(const std::string& text) {
  if (text == g_pf_text) return;
  g_pf_text = text;
  int hc = 0, gate = 0, sh = 0, down = 0;
  size_t i = 0;
  while (i < text.size()) {
    size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    std::string tok = text.substr(i, j - i);
    i = j + 1;
    while (!tok.empty() && (tok.back() == '\n' || tok.back() == ' ' || tok.back() == '\r')) tok.pop_back();
    if (tok.empty()) continue;
    const size_t eq = tok.find('=');
    const std::string name = tok.substr(0, eq);
    const int v = eq == std::string::npos ? -1 : std::atoi(tok.c_str() + eq + 1);
    if (name == "hc") hc = v >= 0 ? v : 344;
    else if (name == "gate") gate = v >= 0 ? v : 256;
    else if (name == "sh") sh = v >= 0 ? v : 256;
    else if (name == "small") gate = sh = v >= 0 ? v : 256;
    else if (name == "down") down = v >= 0 ? v : 4096;
    else die("DSGB10_PF_TUNE: unknown item '%s' (hc, gate, sh, small, down)", tok.c_str());
  }
  if (hc > 512) die("DSGB10_PF_TUNE: hc=%d (at most 512 rows a rank)", hc);
  g_tune.gate_m = gate, g_tune.sh_m = sh, g_tune.down_m = down;
  hc_boundary_split(hc, 0);
  std::fprintf(stderr, "pf: rank %d: prefill tuning hc %d gate %d sh %d down %d\n", g_pf_rank, hc, gate, sh, down);
}
}  // namespace

void prefill_tune_env(int rank) {
  g_pf_rank = rank;
  const char* e = std::getenv("DSGB10_PF_TUNE");
  if (!e || !*e) return;
  if (*e == '@') {
    g_pf_file = e + 1;
    if (g_pf_file.rfind("~/", 0) == 0 && std::getenv("HOME")) g_pf_file = std::string(std::getenv("HOME")) + g_pf_file.substr(1);
    hc_boundary_split(344, 0), hc_boundary_split(0, 0);  // the split kernel's scratch, once, before the session store is sized
    prefill_tune_poll();
  } else {
    pf_apply(e);
  }
}

void prefill_tune_poll() {
  if (g_pf_file.empty()) return;
  struct stat sb;
  long stamp = -1;
  if (stat(g_pf_file.c_str(), &sb) == 0) stamp = (long)sb.st_mtim.tv_sec * 1000000L + sb.st_mtim.tv_nsec / 1000 + sb.st_size;
  if (stamp == g_pf_stamp) return;
  g_pf_stamp = stamp;
  std::string text;
  if (stamp >= 0)
    if (FILE* f = std::fopen(g_pf_file.c_str(), "r")) {
      char buf[256];
      const size_t n = std::fread(buf, 1, sizeof buf - 1, f);
      std::fclose(f);
      text.assign(buf, n);
      const size_t nl = text.find('\n');
      if (nl != std::string::npos) text.resize(nl);
    }
  pf_apply(text);
}

size_t moe_prefill_workspace_bytes(int M, int E) {
  size_t b = carve(nullptr, M, E).bytes;
  if (pf_lean_mem_on() && pf_moe_at_env() > 0 && !moe_prefill_fuses(M)) {
    constexpr int kMaxFuseM = (12u << 20) / (kTopK * (256 + kInterP));  // 2520
    const size_t fb = carve(nullptr, std::min(M, kMaxFuseM), E).bytes;
    if (fb > b) b = fb;
  }
  return b;
}
__nv_bfloat16* moe_prefill_shout(void* ws, int M, int E) { return carve(ws, M, E).shout; }

bool moe_prefill_fuses(int M) {
  const size_t P = (size_t)M * kTopK;
  return g_tune.down == 0 ? P * (256 + kInterP) <= (12u << 20) : g_tune.down == 2;
}

void moe_combine_rs(const comm::DevChannel& ch, void* ws, int M, int E, int rq, int col0, int cols,
                    __nv_bfloat16* out, size_t ld_out, cudaStream_t st, int blocks, const __nv_bfloat16* sh_sub,
                    bool bf16_wire) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_combine_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  if (!b.dout)
    die("moe_prefill: non-L2 down requires full dout (unset DSGB10_PF_LEAN_MEM or set DSGB10_PF_MOE_AT>0)");
  CombRsArgs a{b.dout, sh_sub ? nullptr : b.shout, sh_sub, b.pos_srt, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~63u;
  if (bf16_wire)
    k_moe_combine_rs<true><<<blocks, 256, 0, st>>>(ch, a, piece);
  else
    k_moe_combine_rs<false><<<blocks, 256, 0, st>>>(ch, a, piece);
  CUDA_CHECK(cudaGetLastError());
}

void quant_mxf4_perm_p(const __nv_bfloat16* x, int M, int K, uint8_t* xq4, uint8_t* xs4, cudaStream_t st) {
  if (M < 1 || K % 32) die("quant_mxf4_perm_p: M=%d K=%d", M, K);
  launch_pdl(k_quant_mxf4_perm, dim3(M), dim3(128), 0, st, true, x, M, K, xq4, xs4);
}

static void ensure_down_l2_v45_attrs() {
  static const bool once = [] {
    auto reg4 = [](auto k, int smem) {
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    };
    reg4(k_moe_down_l2_v4<false, 0>, kDownL2V4Smem);
    reg4(k_moe_down_l2_v4<true, 0>, kDownL2V4Smem);
    reg4(k_moe_down_l2_v4<false, 2>, kDownL2V4Smem);
    reg4(k_moe_down_l2_v4<true, 2>, kDownL2V4Smem);
    reg4(k_moe_down_l2_v5<false, 0, false>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<true, 0, false>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<false, 2, false>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<true, 2, false>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<false, 0, true>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<true, 0, true>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<false, 2, true>, kDownL2V5Smem);
    reg4(k_moe_down_l2_v5<true, 2, true>, kDownL2V5Smem);
    return true;
  }();
  (void)once;
}

void moe_prefill_down_at(void* ws, int M, int E, const MoeWeights& w, void* y_strip, bool bf16_strip, int col0,
                         int cols, cudaStream_t st, bool fp4_act) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || cols > 1280)
    die("moe_prefill_down_at: columns %d +%d", col0, cols);
  const MoePWs b = carve(ws, M, E);
  const int P = M * kTopK, maxt = E + P / kTileRows + 1;
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  const int cb0 = col0 / 128, ncb = cols / 128;
  MoePArgs a{nullptr, nullptr, nullptr, nullptr, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok,
             b.perm_w, b.pos_of, b.hq, b.hs, b.dout, b.shout, nullptr, b.done, cb0, ncb, l2, ncb, 0, 0, 0, 0};
  const bool h = l2 != 0, cs2 = w.c2.code != nullptr;
  using K = void (*)(MoePArgs, void*, int);
  if (fp4_act) {
    if (bf16_strip) {
      static const bool use_reg = !std::getenv("DSGB10_PF_DOWN_REG") || std::atoi(std::getenv("DSGB10_PF_DOWN_REG")) != 0;
      if (use_reg && M >= 1024) {
        const int maxt256 = E + P / 256 + 1;
        a.ntiles = b.ntiles256;
        a.tiles = b.tiles256;
        launch_pdl(cs2 ? k_moe_down_reg_fp4_bf16<true> : k_moe_down_reg_fp4_bf16<false>, dim3(ncb, maxt256), dim3(256),
                   kDownRegSmem, st, true, a, static_cast<__nv_bfloat16*>(y_strip), cols);
        return;
      }
      using KB = void (*)(MoePArgs, __nv_bfloat16*, int);
      static const KB ks4b[2][2] = {
          {k_moe_down_g_at_fp4_bf16<false, false>, k_moe_down_g_at_fp4_bf16<false, true>},
          {k_moe_down_g_at_fp4_bf16<true, false>, k_moe_down_g_at_fp4_bf16<true, true>},
      };
      // When ncb == 1 (128 cols = 2.1 MB/strip, PF_MOE_AT=40), hq (14.2 MB) + 2*y_strip (4.2 MB) fit in 24 MB L2 -> H_EV1=false.
      // When ncb >= 2 (>= 256 cols), streaming hq (H_EV1=true) dedicates L2 to y_strip.
      const bool h_ev1 = (ncb >= 2);
      launch_pdl(ks4b[cs2][h_ev1], dim3(1, maxt), dim3(128), kDownAtFp4Smem4Cta, st, true, a,
                 static_cast<__nv_bfloat16*>(y_strip), cols);
      return;
    }
    static const K ks4[2][2][2] = {
        {{k_moe_down_g_at_fp4<3, false, false, false>, k_moe_down_g_at_fp4<3, false, true, false>},
         {k_moe_down_g_at_fp4<3, true, false, false>, k_moe_down_g_at_fp4<3, true, true, false>}},
        {{k_moe_down_g_at_fp4<9, false, false, false>, k_moe_down_g_at_fp4<9, false, true, false>},
         {k_moe_down_g_at_fp4<9, true, false, false>, k_moe_down_g_at_fp4<9, true, true, false>}},
    };
    launch_pdl(ks4[g_tune.dring == 9][h][cs2], dim3(1, maxt), dim3(128), kDownAtFp4Smem, st, true, a, y_strip, cols);
    return;
  }
  const int down_v2 = moe_down_v2_mode();
  if (down_v2 > 0 && cols >= 256 && cols % 32 == 0 && col0 % 32 == 0 && M >= 1024) {
    const int up_v2 = moe_up_v2_mode();
    const bool t128 = (up_v2 > 0);
    const int gx = t128 ? 2 : 1;
    const int maxt_v2 = t128 ? (E + P / kTileRows128 + 1) : (E + P / kTileRows + 1);
    L2DownArgs a2{b.hq, b.hs, t128 ? b.tiles128 : b.tiles, t128 ? b.ntiles128 : b.ntiles, b.perm_tok, w,
                  reinterpret_cast<float*>(y_strip), M, cb0, ncb, ncb, cols, gx, col0 / 16, cols / 16};
    // With 128-row UP tiles, blockIdx.x=2 splits the tile's 128 rows into two 64-row sub-tiles (the kernel's
    // fixed 4x m16 accumulators cover 64 rows), keeping full-column coverage for every blockIdx.x.
    if (t128) a2.sub_tiles = 2;
    if (down_v2 == 2 || down_v2 == 3) {
      ensure_down_l2_v45_attrs();
      if (down_v2 == 2) {
        if (bf16_strip)
          launch_pdl(cs2 ? k_moe_down_l2_v4<true, 2> : k_moe_down_l2_v4<false, 2>, dim3(gx, maxt_v2), dim3(256),
                     kDownL2V4Smem, st, true, a2);
        else
          launch_pdl(cs2 ? k_moe_down_l2_v4<true, 0> : k_moe_down_l2_v4<false, 0>, dim3(gx, maxt_v2), dim3(256),
                     kDownL2V4Smem, st, true, a2);
      } else {
        const bool hq_ef = moe_down_hq_ef_on();
        if (bf16_strip) {
          if (hq_ef)
            launch_pdl(cs2 ? k_moe_down_l2_v5<true, 2, true> : k_moe_down_l2_v5<false, 2, true>, dim3(gx, maxt_v2),
                       dim3(256), kDownL2V5Smem, st, true, a2);
          else
            launch_pdl(cs2 ? k_moe_down_l2_v5<true, 2, false> : k_moe_down_l2_v5<false, 2, false>, dim3(gx, maxt_v2),
                       dim3(256), kDownL2V5Smem, st, true, a2);
        } else {
          if (hq_ef)
            launch_pdl(cs2 ? k_moe_down_l2_v5<true, 0, true> : k_moe_down_l2_v5<false, 0, true>, dim3(gx, maxt_v2),
                       dim3(256), kDownL2V5Smem, st, true, a2);
          else
            launch_pdl(cs2 ? k_moe_down_l2_v5<true, 0, false> : k_moe_down_l2_v5<false, 0, false>, dim3(gx, maxt_v2),
                       dim3(256), kDownL2V5Smem, st, true, a2);
        }
      }
      return;
    }
    if (bf16_strip)
      launch_pdl(cs2 ? k_moe_down_l2_v2<true, 2> : k_moe_down_l2_v2<false, 2>, dim3(gx, maxt_v2), dim3(256),
                 kDownL2V2Smem, st, true, a2);
    else
      launch_pdl(cs2 ? k_moe_down_l2_v2<true, 0> : k_moe_down_l2_v2<false, 0>, dim3(gx, maxt_v2), dim3(256),
                 kDownL2V2Smem, st, true, a2);
    return;
  }
  static const K ks[2][2][2][2] = {
      {{{k_moe_down_g_at<3, false, false, false>, k_moe_down_g_at<3, false, false, true>},
        {k_moe_down_g_at<3, false, true, false>, k_moe_down_g_at<3, false, true, true>}},
       {{k_moe_down_g_at<3, true, false, false>, k_moe_down_g_at<3, true, false, true>},
        {k_moe_down_g_at<3, true, true, false>, k_moe_down_g_at<3, true, true, true>}}},
      {{{k_moe_down_g_at<9, false, false, false>, k_moe_down_g_at<9, false, false, true>},
        {k_moe_down_g_at<9, false, true, false>, k_moe_down_g_at<9, false, true, true>}},
       {{k_moe_down_g_at<9, true, false, false>, k_moe_down_g_at<9, true, false, true>},
        {k_moe_down_g_at<9, true, true, false>, k_moe_down_g_at<9, true, true, true>}}},
  };
  launch_pdl(ks[g_tune.dring == 9][h][cs2][bf16_strip], dim3(1, maxt), dim3(128), kDownAtSmem, st, true, a, y_strip,
             cols);
}

void moe_strip_rs(const comm::DevChannel& ch, void* ws, const void* y_strip, bool bf16_strip, bool add_ws_shout,
                  const __nv_bfloat16* sh_sub, int M, int E, int rq, int col0, int cols, __nv_bfloat16* out,
                  size_t ld_out, bool bf16_wire, cudaStream_t st, int blocks) {
  if (col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M || ld_out % 8)
    die("moe_strip_rs: columns %d +%d, rq %d, M %d", col0, cols, rq, M);
  const MoePWs b = carve(ws, M, E);
  StripRsArgs a{y_strip, add_ws_shout ? b.shout : nullptr, sh_sub, M, rq, col0, cols, out, ld_out};
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const uint32_t piece = (ch.cap / 4) & ~127u;
  if ((size_t)rq * cols * (bf16_wire ? 2 : 4) + piece - 1 > UINT32_MAX)
    die("moe_strip_rs: qbytes overflow 32-bit div");
  static const bool zero_on_consume = [] {
    const char* e = std::getenv("DSGB10_PF_ZERO_ON_CONSUME");
    return e && std::atoi(e) != 0;
  }();
  static const int pack_v2 = [] {
    const char* e = std::getenv("DSGB10_PF_PACK_V2");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  if (pack_v2 != 0) {
    const int colsG = cols / (bf16_wire ? 8 : 4);
    const bool pow2 = (colsG & (colsG - 1)) == 0;
    if (zero_on_consume) {
      if (bf16_strip) {
        if (bf16_wire) {
          if (pow2) k_moe_strip_rs_v2<true, true, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<true, true, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        } else {
          if (pow2) k_moe_strip_rs_v2<true, false, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<true, false, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        }
      } else {
        if (bf16_wire) {
          if (pow2) k_moe_strip_rs_v2<false, true, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<false, true, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        } else {
          if (pow2) k_moe_strip_rs_v2<false, false, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<false, false, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        }
      }
    } else {
      if (bf16_strip) {
        if (bf16_wire) {
          if (pow2) k_moe_strip_rs_v2<true, true, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<true, true, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        } else {
          if (pow2) k_moe_strip_rs_v2<true, false, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<true, false, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        }
      } else {
        if (bf16_wire) {
          if (pow2) k_moe_strip_rs_v2<false, true, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<false, true, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        } else {
          if (pow2) k_moe_strip_rs_v2<false, false, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
          else k_moe_strip_rs_v2<false, false, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
        }
      }
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (zero_on_consume) {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, true><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, true><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  } else {
    if (bf16_strip) {
      if (bf16_wire) k_moe_strip_rs<true, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<true, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
    } else {
      if (bf16_wire) k_moe_strip_rs<false, true, false><<<blocks, 256, 0, st>>>(ch, a, piece);
      else k_moe_strip_rs<false, false, false><<<blocks, 256, 0, st>>>(ch, a, piece);
    }
  }
  CUDA_CHECK(cudaGetLastError());
}

void moe_strip_copy_post(const comm::DevChannel& ch, void* y_strip, int M, int rq, int cols,
                         int strip_idx, uint64_t* s_base_dev, bool discard_l2, cudaStream_t st,
                         int blocks) {
  if (M < 1 || !y_strip || cols % 128 || cols < 128 || cols > kDimP || rq < 1 || 4 * rq < M || strip_idx < 0 ||
      !s_base_dev || (((uintptr_t)y_strip) & 127u))
    die("moe_strip_copy_post: columns %d, rq %d, M %d, strip %d", cols, rq, M, strip_idx);
  const uint32_t piece = (ch.cap / 4) & ~127u;
  const size_t qbytes = (size_t)rq * cols * 2;
  if (piece == 0 || qbytes + piece - 1 > UINT32_MAX)
    die("moe_strip_copy_post: piece %u qbytes %zu", piece, qbytes);
  const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;
  if (npieces < 1 || npieces > 2) die("moe_strip_copy_post: npieces %u", npieces);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  if (discard_l2)
    k_moe_strip_copy_post<true><<<blocks, 256, 0, st>>>(ch, y_strip, M, rq, cols, strip_idx, s_base_dev, piece);
  else
    k_moe_strip_copy_post<false><<<blocks, 256, 0, st>>>(ch, y_strip, M, rq, cols, strip_idx, s_base_dev, piece);
  CUDA_CHECK(cudaGetLastError());
}

void moe_strip_rs_reduce(const comm::DevChannel& ch, const __nv_bfloat16* sh_sub, int M, int rq,
                         int col0, int cols, __nv_bfloat16* out, size_t ld_out,
                         int strip_idx, uint64_t* s_base_dev, bool is_last, cudaStream_t st,
                         int blocks) {
  if (M < 1 || col0 % 128 || cols % 128 || cols < 128 || col0 + cols > kDimP || rq < 1 || 4 * rq < M ||
      ld_out % 8 || strip_idx < 0 || !s_base_dev || !out)
    die("moe_strip_rs_reduce: columns %d +%d, rq %d, M %d, strip %d", col0, cols, rq, M, strip_idx);
  const uint32_t piece = (ch.cap / 4) & ~127u;
  const size_t qbytes = (size_t)rq * cols * 2;
  if (piece == 0 || qbytes + piece - 1 > UINT32_MAX)
    die("moe_strip_rs_reduce: piece %u qbytes %zu", piece, qbytes);
  const uint32_t npieces = ((uint32_t)qbytes + piece - 1u) / piece;
  if (npieces < 1 || npieces > 2) die("moe_strip_rs_reduce: npieces %u", npieces);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  const int colsG = cols / 8;
  const bool pow2 = (colsG & (colsG - 1)) == 0;
  if (is_last) {
    if (pow2)
      k_moe_strip_rs_reduce<true, true><<<blocks, 256, 0, st>>>(ch, sh_sub, rq, col0, cols, out, ld_out,
                                                                 strip_idx, s_base_dev, piece);
    else
      k_moe_strip_rs_reduce<false, true><<<blocks, 256, 0, st>>>(ch, sh_sub, rq, col0, cols, out, ld_out,
                                                                  strip_idx, s_base_dev, piece);
  } else {
    if (pow2)
      k_moe_strip_rs_reduce<true, false><<<blocks, 256, 0, st>>>(ch, sh_sub, rq, col0, cols, out, ld_out,
                                                                  strip_idx, s_base_dev, piece);
    else
      k_moe_strip_rs_reduce<false, false><<<blocks, 256, 0, st>>>(ch, sh_sub, rq, col0, cols, out, ld_out,
                                                                   strip_idx, s_base_dev, piece);
  }
  CUDA_CHECK(cudaGetLastError());
}

static void ensure_up_v7_attrs() {
  static const bool once = [] {
    auto reg = [](auto k) {
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kUpV7Smem));
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    };
    reg(k_moe_up_v7<false, false>);
    reg(k_moe_up_v7<false, true>);
    reg(k_moe_up_v7<true, false>);
    reg(k_moe_up_v7<true, true>);
    return true;
  }();
  (void)once;
}

static void ensure_up_v3_attrs() {
  static const bool once = [] {
    auto reg = [](auto k) {
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, kUpV3Smem));
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    };
    reg(k_moe_up_v3<false, false>);
    reg(k_moe_up_v3<false, true>);
    reg(k_moe_up_v3<true, false>);
    reg(k_moe_up_v3<true, true>);
    return true;
  }();
  (void)once;
}

static void ensure_up_v8_attrs() {
  static const bool once = [] {
    auto reg = [](auto k) {
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SmemUpV8Pipe)));
      CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    };
    reg(k_moe_up_v8_pipe<false, false>);
    reg(k_moe_up_v8_pipe<false, true>);
    reg(k_moe_up_v8_pipe<true, false>);
    reg(k_moe_up_v8_pipe<true, true>);
    return true;
  }();
  (void)once;
}

void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q) {
  if (M < 1 || E < kTopK || E > 1024) die("moe_prefill: M=%d E=%d", M, E);
  const MoePWs b = carve(ws, M, E);
  // Fused combine while one column block of all picks' outputs plus the h rows it re-reads per column
  // block (P x (256 + 576) B) fit L2 comfortably: up to M ~ 2.5k (saves ~0.7 ms at M = 2048); beyond,
  // the re-read h rows thrash L2 and a separate combine over outputs in DRAM is faster.
  const bool fused = moe_prefill_fuses(M);
  if ((cfg.phases & (8 | 16)) && !b.dout)
    die("moe_prefill: non-L2 down requires full dout (unset DSGB10_PF_LEAN_MEM or set DSGB10_PF_MOE_AT>0)");
  const int up_v2 = moe_up_v2_mode();
  const int up_min_m = up_pipe_min_m();
  static const int num_sms = [] {
    int dev = 0, sms = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    return sms;
  }();
  const int G = g_tune.dgrp >= 0 ? g_tune.dgrp : fused ? kDownGroupF : g_tune.down_m > 0 && M >= g_tune.down_m ? 10 : kDownGroup;
  const int ag_s = (ag_slices > 1 && ag_q > 0 && (ag_q % ag_slices == 0)) ? ag_slices : 1;
  const int ag_qs = ag_s > 1 ? (ag_q / ag_s) : 0;
  const int wopt = moe_wide_opt_mode();
  // DSGB10_WIDE_OPT bit 3 + bit 0: decouple wide16 up from the 64-row bucket for R = 17..384 (tile_rows=16):
  // every tile has <= 16 rows, so k_moe_up_wide16_512 covers all of them and k_moe_up_p_big is not needed.
  const bool wopt_up16_tr16 =
      (wopt & 8) && (wopt & 1) && cfg.tile_rows == 16 && M <= 512 && fused && cfg.decode_wide && !cfg.fp4_act &&
      ag_s == 1 && G == 0;
  const bool wopt_up =
      !wopt_up16_tr16 && (wopt & 1) && M <= ((wopt & 4) ? 160 : 64) && fused && cfg.decode_wide && !cfg.fp4_act &&
      ag_s == 1;
  const bool wopt_dn =
      !wopt_up16_tr16 && (wopt & 2) && M >= 22 && M <= 30 && fused && cfg.decode_wide && !cfg.fp4_act;
  const bool force_tr64 = (wopt_up || wopt_dn);
  const int tr = !force_tr64 && (cfg.tile_rows == 16 || cfg.tile_rows == 32) && !cfg.fp4_act && G == 0 ? cfg.tile_rows : kTileRows;
  const int P = M * kTopK, maxt = E + P / tr + 1;
  // L2 priorities (MoePArgs::l2): 7 = weights evict_first unless the expert has several tiles, the
  // combine's single-use traffic evict_first, re-read activations evict_last. At M = 8192 that is
  // 19.2 ms against 21.5 without hints (weights of multi-tile experts stay for their next tile).
  const int l2 = g_tune.l2 >= 0 ? g_tune.l2 : 7;
  if (cfg.col0 % 128 || cfg.cols % 128 || cfg.col0 + cfg.cols > kDimP) die("moe_prefill: columns %d +%d", cfg.col0, cfg.cols);
  const int cb0 = cfg.col0 / 128, ncb = cfg.cols ? cfg.cols / 128 : kColBlocks - cb0;
  MoePArgs a{xq, xs, idx, wts, M, E, w, b.cnt, b.off, b.cursor, b.ntiles, b.tiles, b.perm_tok, b.perm_w,
             b.pos_of, b.hq, b.hs, b.dout, b.shout, y, b.done, cb0, ncb, l2, 0,
             g_tune.upf >= 0 ? g_tune.upf : kUpPrefetch, ag_s, ag_q, ag_qs};
  const int ndone = kColBlocks * ((M + kGroupRows - 1) / kGroupRows);
  // The shared expert (compute-bound) can run on a side stream while the routed experts stream
  // their weights; the combine joins both.
  static thread_local cudaEvent_t ev[2] = {nullptr, nullptr};
  const bool fork = cfg.side && (cfg.phases & 2);
  if (fork && !ev[0])
    for (auto& e : ev) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  if (fork) {
    CUDA_CHECK(cudaEventRecord(ev[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(cfg.side, ev[0], 0));
  }
  if (cfg.phases & 2) {
    const cudaStream_t s2 = fork ? cfg.side : st;
    if (cfg.sh_xq4 && w.sh_w1_4 && w.sh_w3_4 && w.sh_w2_4) {
      gemm_mxf4_swiglu_p(cfg.sh_xq4, cfg.sh_xs4, M, w.sh_w1_4, w.sh_s1_4, w.sh_w3_4, w.sh_s3_4, kInterP, kDimP, b.shq,
                         b.shs, s2);
      gemm_mxf4_k64_p(b.shq, b.shs, M, w.sh_w2_4, w.sh_s2_4, kDimP, kInterP, b.shout, s2);
    } else {
      gemm_fp8_swiglu_p(xq, xs, M, w.sh_w1, w.sh_s1, w.sh_w3, w.sh_s3, kInterP, kDimP, b.shq, b.shs, s2);
      const Fp8Seg sh2{w.sh_w2, w.sh_s2, b.shout, kDimP};
      gemm_fp8_p(b.shq, b.shs, M, &sh2, 1, kInterP, s2);
    }
    if (fork) CUDA_CHECK(cudaEventRecord(ev[1], cfg.side));
  }
  if (cfg.phases & 1) {
    const bool build_w3_tiles = cfg.fp4_act && M >= 1024;
    const bool build_up128_tiles = !cfg.fp4_act && up_v2 > 0 && M >= 1024;
    const bool build128 = build_w3_tiles || build_up128_tiles;
    const bool build_up_v8 = !cfg.fp4_act && up_v2 == 8 && M >= up_min_m;
    launch_pdl(k_moe_bucket, dim3(1), dim3(1024), 0, st, true, idx, P, E, b.cnt, b.off, b.cursor, b.ntiles, b.tiles,
               b.done, ndone, g_tune.tord >= 0 ? g_tune.tord : g_tune.down_m > 0 && M >= g_tune.down_m ? 1 : kTileOrder, tr,
               build128 ? b.ntiles128 : nullptr, build128 ? b.tiles128 : nullptr,
               build_w3_tiles ? b.ntiles256 : nullptr, build_w3_tiles ? b.tiles256 : nullptr, t128_ord(),
               build_up_v8 ? b.up_nwork : nullptr, build_up_v8 ? b.up_ticket : nullptr,
               build_up_v8 ? b.up_work : nullptr, up_p43a_on());
    launch_pdl(k_moe_scatter, dim3((P + 255) / 256), dim3(256), 0, st, true, idx, wts, P, E, (const int*)b.off,
               b.cursor, b.perm_tok, b.perm_w, b.pos_of);
    if (!fused)
      launch_pdl(k_moe_sortpos, dim3((M + 255) / 256), dim3(256), 0, st, true, idx, (const int*)b.pos_of, M, b.pos_srt);
  }
  const bool h = l2 != 0;
  // the routed scales from their code when the weights carry it (k_moe_down_g, a tuning, reads them raw)
  const bool cs13 = w.c1.code && w.c3.code, cs2 = w.c2.code != nullptr;
  static const int pf_up_ku = std::getenv("DSGB10_PF_UP_KU") ? std::atoi(std::getenv("DSGB10_PF_UP_KU")) : 4;
  if (cfg.phases & 4) {
    if (cfg.fp4_act) {
      static const bool use_up128 = !std::getenv("DSGB10_PF_UP_128R") || std::atoi(std::getenv("DSGB10_PF_UP_128R")) != 0;
      if (use_up128 && pf_up_ku != 2 && M >= 1024) {
        const int maxt128 = E + P / 128 + 1;
        MoePArgs a128 = a;
        a128.ntiles = b.ntiles128;
        a128.tiles = b.tiles128;
        launch_pdl(cs13 ? (h ? k_moe_up_128r_fp4<true, true> : k_moe_up_128r_fp4<false, true>)
                        : (h ? k_moe_up_128r_fp4<true, false> : k_moe_up_128r_fp4<false, false>),
                   dim3(kInterP / 64, maxt128), dim3(256), 0, st, true, a128);
      } else if (pf_up_ku == 2)
        launch_pdl(cs13 ? (h ? k_moe_up_p_fp4<2, true, true> : k_moe_up_p_fp4<2, false, true>)
                        : (h ? k_moe_up_p_fp4<2, true> : k_moe_up_p_fp4<2, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs13 ? (h ? k_moe_up_p_fp4<4, true, true> : k_moe_up_p_fp4<4, false, true>)
                        : (h ? k_moe_up_p_fp4<4, true> : k_moe_up_p_fp4<4, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else if (up_v2 > 0 && M >= 1024) {
      const int maxt128 = E + P / kTileRows128 + 1;
      MoePArgs a128 = a;
      a128.ntiles = b.ntiles128;
      a128.tiles = b.tiles128;
      if (up_v2 == 8 && M >= up_min_m && (((uintptr_t)xs & 15u) == 0u)) {
        ensure_up_v8_attrs();
        if (!(cfg.phases & 1)) CUDA_CHECK(cudaMemsetAsync(b.up_ticket, 0, sizeof(uint32_t), st));
        if (h) {
          if (cs13)
            k_moe_up_v8_pipe<true, true><<<dim3(num_sms), dim3(512), sizeof(SmemUpV8Pipe), st>>>(
                a, b.up_work, b.up_nwork, b.up_ticket);
          else
            k_moe_up_v8_pipe<true, false><<<dim3(num_sms), dim3(512), sizeof(SmemUpV8Pipe), st>>>(
                a, b.up_work, b.up_nwork, b.up_ticket);
        } else {
          if (cs13)
            k_moe_up_v8_pipe<false, true><<<dim3(num_sms), dim3(512), sizeof(SmemUpV8Pipe), st>>>(
                a, b.up_work, b.up_nwork, b.up_ticket);
          else
            k_moe_up_v8_pipe<false, false><<<dim3(num_sms), dim3(512), sizeof(SmemUpV8Pipe), st>>>(
                a, b.up_work, b.up_nwork, b.up_ticket);
        }
        CUDA_CHECK(cudaGetLastError());
      } else if (up_v2 == 2 || up_v2 == 8) {
        ensure_up_v3_attrs();
        auto k = cs13 ? (h ? k_moe_up_v3<true, true> : k_moe_up_v3<false, true>)
                      : (h ? k_moe_up_v3<true, false> : k_moe_up_v3<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV3Smem, st, true, a128);
      } else if (up_v2 == 7) {
        ensure_up_v7_attrs();
        auto k = cs13 ? (h ? k_moe_up_v7<true, true> : k_moe_up_v7<false, true>)
                      : (h ? k_moe_up_v7<true, false> : k_moe_up_v7<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV7Smem, st, true, a128);
      } else {
        auto k = cs13 ? (h ? k_moe_up_v2<true, true> : k_moe_up_v2<false, true>)
                      : (h ? k_moe_up_v2<true, false> : k_moe_up_v2<false, false>);
        launch_pdl(k, dim3(kInterP / 64, maxt128), dim3(256), kUpV2Smem, st, true, a128);
      }
    } else if (tr == 16) {
      if (wopt_up16_tr16) {
        if (wopt & 32) {
          launch_pdl(cs13 ? (h ? k_moe_up_wide16_256<true, true, 16> : k_moe_up_wide16_256<false, true, 16>)
                          : (h ? k_moe_up_wide16_256<true, false, 16> : k_moe_up_wide16_256<false, false, 16>),
                     dim3(96), dim3(256), 0, st, true, a);
        } else {
          launch_pdl(cs13 ? (h ? k_moe_up_wide16_512<true, true, 16> : k_moe_up_wide16_512<false, true, 16>)
                          : (h ? k_moe_up_wide16_512<true, false, 16> : k_moe_up_wide16_512<false, false, 16>),
                     dim3(48), dim3(512), 0, st, true, a);
        }
      } else {
        launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, 16> : k_moe_up_p<4, false, true, 16>)
                        : (h ? k_moe_up_p<4, true, false, 16> : k_moe_up_p<4, false, false, 16>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      }
    } else if (tr == 32) {
      launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true, 32> : k_moe_up_p<4, false, true, 32>)
                      : (h ? k_moe_up_p<4, true, false, 32> : k_moe_up_p<4, false, false, 32>),
                 dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
    } else {
      const int wopt = moe_wide_opt_mode();
      // DSGB10_WIDE_OPT bit 0: wide16 up for small fused decode chunks (requires 64-row bucketing).
      if (tr == kTileRows && M <= ((wopt & 4) ? 160 : 64) && fused && cfg.decode_wide && !cfg.fp4_act &&
          ag_s == 1 && (wopt & 1)) {
        launch_pdl(cs13 ? (h ? k_moe_up_wide16_512<true, true> : k_moe_up_wide16_512<false, true>)
                        : (h ? k_moe_up_wide16_512<true, false> : k_moe_up_wide16_512<false, false>),
                   dim3(48), dim3(512), 0, st, true, a);
        if (M > 16)
          launch_pdl(cs13 ? (h ? k_moe_up_p_big<4, true, true> : k_moe_up_p_big<4, false, true>)
                          : (h ? k_moe_up_p_big<4, true, false> : k_moe_up_p_big<4, false, false>),
                     dim3(96), dim3(128), 0, st, false, a);
      } else {
        launch_pdl(cs13 ? (h ? k_moe_up_p<4, true, true> : k_moe_up_p<4, false, true>)
                        : (h ? k_moe_up_p<4, true> : k_moe_up_p<4, false>),
                   dim3(kInterP / 64, maxt), dim3(128), 0, st, true, a);
      }
    }
  }
  if (fork) CUDA_CHECK(cudaStreamWaitEvent(st, ev[1], 0));
  if (cfg.phases & 8) {  // with the combine fused, after the shared expert (above)
    if (G > 0)
      launch_down_g(a, G, maxt, fused, h, st);
    else if (fused) {
      if (tr == 16) {
        if ((wopt & 16) && cfg.decode_wide && !cfg.fp4_act && G == 0)
          launch_pdl(cs2 ? (h ? k_moe_down_p16_v2<true, true> : k_moe_down_p16_v2<false, true>)
                         : (h ? k_moe_down_p16_v2<true, false> : k_moe_down_p16_v2<false, false>),
                     dim3(maxt, ncb), dim3(128), 0, st, true, a);
        else
          launch_pdl(cs2 ? (h ? k_moe_down_p16<true, true, true> : k_moe_down_p16<true, false, true>)
                         : (h ? k_moe_down_p16<true, true, false> : k_moe_down_p16<true, false, false>),
                     dim3(maxt, ncb), dim3(128), 0, st, true, a);
      } else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true, 32> : k_moe_down_p<true, false, true, 32>)
                       : (h ? k_moe_down_p<true, true, false, 32> : k_moe_down_p<true, false, false, 32>),
                   dim3(maxt, ncb), dim3(128), 0, st, true, a);
      else {
        const int wopt = moe_wide_opt_mode();
        // DSGB10_WIDE_OPT bit 1: wide16 down for small fused decode chunks (requires 64-row bucketing).
        if (tr == kTileRows && M >= 22 && M <= 30 && fused && cfg.decode_wide && !cfg.fp4_act && (wopt & 2)) {
          launch_pdl(cs2 ? (h ? k_moe_down_wide16_sA<true, true, true> : k_moe_down_wide16_sA<true, false, true>)
                         : (h ? k_moe_down_wide16_sA<true, true, false> : k_moe_down_wide16_sA<true, false, false>),
                     dim3(maxt, ncb), dim3(128), 0, st, true, a);
          launch_pdl(cs2 ? (h ? k_moe_down_p_big<true, true, true> : k_moe_down_p_big<true, false, true>)
                         : (h ? k_moe_down_p_big<true, true, false> : k_moe_down_p_big<true, false, false>),
                     dim3(96), dim3(128), 0, st, false, a);
        } else {
          launch_pdl(cs2 ? (h ? k_moe_down_p<true, true, true> : k_moe_down_p<true, false, true>)
                         : (h ? k_moe_down_p<true, true> : k_moe_down_p<true, false>),
                     dim3(maxt, ncb), dim3(128), 0, st, true, a);
        }
      }
    } else {
      if (!a.dout)
        die("moe_prefill: non-L2 down requires full dout (unset DSGB10_PF_LEAN_MEM or set DSGB10_PF_MOE_AT>0)");
      if (tr == 16)
        launch_pdl(cs2 ? (h ? k_moe_down_p16<false, true, true> : k_moe_down_p16<false, false, true>)
                       : (h ? k_moe_down_p16<false, true, false> : k_moe_down_p16<false, false, false>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
      else if (tr == 32)
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true, 32> : k_moe_down_p<false, false, true, 32>)
                       : (h ? k_moe_down_p<false, true, false, 32> : k_moe_down_p<false, false, false, 32>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
      else
        launch_pdl(cs2 ? (h ? k_moe_down_p<false, true, true> : k_moe_down_p<false, false, true>)
                       : (h ? k_moe_down_p<false, true> : k_moe_down_p<false, false>),
                   dim3(ncb, maxt), dim3(128), 0, st, true, a);
    }
  }
  if (!fused && (cfg.phases & 16))
    launch_pdl(h ? k_moe_combine<true> : k_moe_combine<false>, dim3(M), dim3(128), 0, st, true, a);
}


void moe_prefill(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                 const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg) {
  moe_prefill_sliced(xq, xs, M, idx, wts, E, w, ws, y, st, cfg, 1, 0);
}

// Test-only runtime override of the env-gated pure-FP8 kernel selection (-1: use env/default).
void prefill_pure_fp8_override(int swz, int tile, int woa, int up, int down) {
  g_test_swz = swz, g_test_tile = tile, g_test_woa = woa, g_test_up_v2 = up, g_test_down_v2 = down;
}
void prefill_wide_opt_override(int mode) { g_test_wide_opt = mode; }
void prefill_down_hq_ef_override(int v) { g_test_down_hq_ef = v; }
void prefill_up_p43a_override(int p43a, int t128_ord) { g_test_up_p43a = p43a, g_test_t128_ord = t128_ord; }
void prefill_up_pipe_min_m_override(int min_m) { g_up_pipe_min_m_ovr = min_m; }
}  // namespace dsk
