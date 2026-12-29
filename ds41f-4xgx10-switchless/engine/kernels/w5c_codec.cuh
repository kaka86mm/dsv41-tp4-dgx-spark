// Bit-exact lossless FP8 (e4m3) dense weight codec: FP8H-P2144 split-plane KT=64 (sm_121a PTX).
// (Format & branchless PDEP16/PRMT decode adapted from Apache-2.0 aldrise-dsv41-spark v2_fp8h.cuh.)
//
// Encodes tile_fp8-laid-out weights W [N/8][K/64][8 rows][64 bytes] (T = (N/8)*(K/64) tiles of 512 B;
// lane l in 0..31 owns 16 contiguous e4m3 bytes = uint4).
//
// Single-buffer X layout (all sections 256B-aligned):
//   [0 .. 256)          Fp8xHeader (magic, lut7, n_tiles, base_off, grp_off, tail_off, total_bytes)
//   [base_off ..)       uint32_t base_u32[T * 96]  (384 B/tile, ZERO pointer chase!)
//                         words  0..63 (256 B): 4-bit sign+mantissa nibbles (uint2/lane)
//                         words 64..95 (128 B): p0 (lo16) | p1 (hi16) base planes (uint32_t/lane)
//   [grp_off ..)        uint2 grp_u2[(T + 3) / 4]  (2 B/tile: .x = tail base u32, .y = 4x u8 lens)
//   [tail_off ..)       uint32_t tail_u32[total_tail_u32 + 16] (packed b1/b2/esc + 64B zero guard)
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dsk {

constexpr uint32_t kFp8xMagic = 0x34343132u;  // "2144"
constexpr size_t kFp8xHeaderBytes = 256u;
constexpr size_t kFp8xBaseU32 = 96u;          // 384 B = 12 x 32B sectors (256B SM + 128B p01)
constexpr size_t kFp8xBaseBytes = 384u;
constexpr size_t kFp8xTailMaxU32 = 96u;       // worst-case 100%-escape: 64B + 64B + 256B = 384B
constexpr size_t kFp8xTailGuardU32 = 16u;     // 64B zero guard for branchless __funnelshift_r

struct Fp8xHeader {
  uint32_t magic;
  uint32_t lut7;
  uint64_t n_tiles;
  uint64_t base_off;
  uint64_t grp_off;
  uint64_t tail_off;
  uint64_t total_bytes;
};

__host__ __device__ constexpr size_t fp8x_align256(size_t n) { return (n + 255u) & ~(size_t)255u; }
__host__ __device__ constexpr size_t fp8x_base_off() { return kFp8xHeaderBytes; }
__host__ __device__ constexpr size_t fp8x_grp_off(size_t T) { return fp8x_align256(fp8x_base_off() + T * kFp8xBaseBytes); }
__host__ __device__ constexpr size_t fp8x_tail_off(size_t T) {
  return fp8x_align256(fp8x_grp_off(T) + ((T + 3u) >> 2) * sizeof(uint2));
}

__host__ __device__ inline uint32_t fp8x_pack_sm8(uint32_t b0, uint32_t b4) {
  const uint32_t sm0 = ((b0 & 0x80808080u) >> 4) | (b0 & 0x07070707u);
  const uint32_t sm4 = ((b4 & 0x80808080u) >> 4) | (b4 & 0x07070707u);
  return sm0 | (sm4 << 4);
}

__host__ __device__ inline void fp8x_unpack_sm8(uint32_t sm_w, uint32_t& b0_sm, uint32_t& b4_sm) {
  b0_sm = ((sm_w & 0x08080808u) << 4) | (sm_w & 0x07070707u);
  const uint32_t hi = sm_w >> 4;
  b4_sm = ((hi & 0x08080808u) << 4) | (hi & 0x07070707u);
}

__host__ __device__ inline void fp8x_make_lut_words(uint32_t lut7, uint32_t& lut_lo, uint32_t& lut_hi) {
  lut_lo = (((lut7 >> 0) & 0xFu) << 3) | (((lut7 >> 4) & 0xFu) << 11) | (((lut7 >> 8) & 0xFu) << 19) |
           (((lut7 >> 12) & 0xFu) << 27);
  lut_hi = (((lut7 >> 16) & 0xFu) << 3) | (((lut7 >> 20) & 0xFu) << 11) | (((lut7 >> 24) & 0xFu) << 19);
}

__host__ __device__ inline int fp8x_lut7_rank(uint32_t lut7, uint32_t e) {
  if (e == ((lut7 >> 0) & 0xFu)) return 0;
  if (e == ((lut7 >> 4) & 0xFu)) return 1;
  if (e == ((lut7 >> 8) & 0xFu)) return 2;
  if (e == ((lut7 >> 12) & 0xFu)) return 3;
  if (e == ((lut7 >> 16) & 0xFu)) return 4;
  if (e == ((lut7 >> 20) & 0xFu)) return 5;
  if (e == ((lut7 >> 24) & 0xFu)) return 6;
  return 7;
}

#ifdef __CUDACC__
// 16-bit branchless parallel-prefix PDEP (4 stages, 0 branches, 0 SMEM)
__device__ __forceinline__ uint32_t fp8x_pdep16_hd(uint32_t x, uint32_t m) {
  m &= 0xFFFFu;
  const uint32_t m0 = m;
  uint32_t mk = (~m << 1) & 0xFFFFu;
  uint32_t mv0, mv1, mv2, mv3;

  uint32_t mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
  mv0 = mp & m; m = (m ^ mv0) | (mv0 >> 1); mk &= ~mp;

  mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
  mv1 = mp & m; m = (m ^ mv1) | (mv1 >> 2); mk &= ~mp;

  mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
  mv2 = mp & m; m = (m ^ mv2) | (mv2 >> 4); mk &= ~mp;

  mp = mk ^ (mk << 1); mp ^= mp << 2; mp ^= mp << 4; mp ^= mp << 8; mp &= 0xFFFFu;
  mv3 = mp & m;

  x = (x & ~mv3) | ((x << 8) & mv3);
  x = (x & ~mv2) | ((x << 4) & mv2);
  x = (x & ~mv1) | ((x << 2) & mv1);
  x = (x & ~mv0) | ((x << 1) & mv0);
  return x & m0;
}

// Zero-carry 4-bit scatter + single PRMT (__byte_perm) 8-entry LUT lookup
__device__ __forceinline__ uint32_t fp8x_expand_lut8_x4(uint32_t lut_lo, uint32_t lut_hi, uint32_t m0, uint32_t m1,
                                                        uint32_t m2) {
  const uint32_t w0 = (((m0 & 0xFu) * 0x01020408u) & 0x08080808u) >> 3;
  const uint32_t w1 = (((m1 & 0xFu) * 0x01020408u) & 0x08080808u) >> 2;
  const uint32_t w2 = (((m2 & 0xFu) * 0x01020408u) & 0x08080808u) >> 1;
  const uint32_t w = w0 | w1 | w2;
  const uint32_t s = (w & 0x00070007u) | ((w & 0x07000700u) >> 4);
  const uint32_t sel = (s & 0xFFu) | ((s >> 8) & 0xFF00u);
  return __byte_perm(lut_lo, lut_hi, sel);
}

__device__ __forceinline__ uint32_t fp8x_read_bits32(const uint32_t* base, int bit_off) {
  const int wi = bit_off >> 5;
  return __funnelshift_r(__ldg(base + wi), __ldg(base + wi + 1), (uint32_t)(bit_off & 31));
}

__device__ __forceinline__ uint32_t fp8x_read_nib4(const uint32_t* base, int bit_off) {
  return fp8x_read_bits32(base, bit_off) & 0xFu;
}

__device__ __forceinline__ void fp8x_smem_put_bits(uint32_t* st, int bit_pos, uint32_t val, int nbits) {
  if (nbits <= 0) return;
  if (nbits < 32) val &= (1u << nbits) - 1u;
  const int wi = bit_pos >> 5;
  const int sh = bit_pos & 31;
  atomicOr(&st[wi], val << sh);
  if (sh > 0 && sh + nbits > 32) atomicOr(&st[wi + 1], val >> (32 - sh));
}

__device__ __forceinline__ void fp8x_warp_scan_exc2(int n1, int n2, int lane, int& o1, int& t1, int& o2, int& t2) {
  uint32_t s = (uint32_t)n1 | ((uint32_t)n2 << 16);
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t u = __shfl_up_sync(0xffffffffu, s, o);
    if (lane >= o) s += u;
  }
  const uint32_t tot = __shfl_sync(0xffffffffu, s, 31);
  t1 = (int)(tot & 0xFFFFu);
  t2 = (int)(tot >> 16);
  o1 = (int)(s & 0xFFFFu) - n1;
  o2 = (int)(s >> 16) - n2;
}

__device__ __forceinline__ int fp8x_warp_scan_exc(int v, int lane, int& total) {
  int s = v;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int u = __shfl_up_sync(0xffffffffu, s, o);
    if (lane >= o) s += u;
  }
  total = __shfl_sync(0xffffffffu, s, 31);
  return s - v;
}

__device__ __forceinline__ uint2 fp8x_ldg_v2_ef(const void* p, uint64_t pol) {
  uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
               : "=r"(r.x), "=r"(r.y)
               : "l"(p), "l"(pol));
#endif
  return r;
}

__device__ __forceinline__ uint32_t fp8x_ldg_u32_ef(const void* p, uint64_t pol) {
  uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
               : "=r"(r)
               : "l"(p), "l"(pol));
#else
  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));
#endif
  return r;
}

__device__ __forceinline__ void fp8x_cp_async8(void* smem, const void* gmem) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem)
               : "memory");
}

__device__ __forceinline__ void fp8x_prefetch_l1(const void* p) {
  asm volatile("prefetch.global.L1 [%0];" ::"l"(p));
}

struct Fp8xView {
  const uint32_t* base_u32;
  const uint2* grp_u2;
  const uint32_t* tail_u32;
  uint32_t lut_lo;
  uint32_t lut_hi;
};

__device__ __forceinline__ Fp8xView fp8x_view(const uint8_t* X) {
  const Fp8xHeader* h = reinterpret_cast<const Fp8xHeader*>(X);
  const uint32_t lut7 = __ldg(&h->lut7);
  const uint64_t base_off = __ldg(&h->base_off);
  const uint64_t grp_off = __ldg(&h->grp_off);
  const uint64_t tail_off = __ldg(&h->tail_off);
  Fp8xView v;
  v.base_u32 = reinterpret_cast<const uint32_t*>(X + base_off);
  v.grp_u2 = reinterpret_cast<const uint2*>(X + grp_off);
  v.tail_u32 = reinterpret_cast<const uint32_t*>(X + tail_off);
  fp8x_make_lut_words(lut7, v.lut_lo, v.lut_hi);
  return v;
}

__device__ __forceinline__ uint32_t fp8x_tail_word_off(uint2 gd, uint32_t tile_sub) {
  const uint32_t lens = gd.y;
  return gd.x + (tile_sub > 0u ? (lens & 0xFFu) : 0u) + (tile_sub > 1u ? ((lens >> 8) & 0xFFu) : 0u) +
         (tile_sub > 2u ? ((lens >> 16) & 0xFFu) : 0u);
}

__device__ __forceinline__ void fp8x_prefetch_tail(const Fp8xView& v, uint2 gd, uint32_t tile_sub, int lane) {
  const uint32_t nw = (gd.y >> (tile_sub << 3)) & 0xFFu;
  if (nw > 0u) {
    const uint32_t* tp = v.tail_u32 + fp8x_tail_word_off(gd, tile_sub);
    if (lane == 0) fp8x_prefetch_l1(tp);
    else if (lane == 1 && nw > 16u) fp8x_prefetch_l1(tp + 16);
  }
}

struct Fp8xRaw {
  uint2 sm;
  uint32_t p01;
  uint2 gd;
  uint32_t tile_sub;
};

__device__ __forceinline__ Fp8xRaw fp8x_load_raw(const Fp8xView& v, size_t tile, int lane, uint64_t pol) {
  const uint32_t* bp = v.base_u32 + tile * kFp8xBaseU32;
  Fp8xRaw r;
  r.sm = fp8x_ldg_v2_ef(bp + lane * 2, pol);
  r.p01 = fp8x_ldg_u32_ef(bp + 64 + lane, pol);
  r.gd = __ldg(v.grp_u2 + (tile >> 2));
  r.tile_sub = (uint32_t)(tile & 3u);
  return r;
}

// Branchless warp decode of 1 8x64 FP8H-P2144 tile -> exact lane uint4 (0 bit errors!).
__device__ __forceinline__ uint4 fp8x_decode_fields(uint2 sm_v, uint32_t p01, uint2 gd, uint32_t tile_sub,
                                                    const Fp8xView& v, int lane) {
  const uint32_t p0 = p01 & 0xFFFFu;
  const uint32_t p1 = p01 >> 16;
  const uint32_t m2 = p1 & p0;
  const uint32_t* tp = v.tail_u32 + fp8x_tail_word_off(gd, tile_sub);

  int o1, t1, o2, t2, tot_e;
  fp8x_warp_scan_exc2(__popc(p1), __popc(m2), lane, o1, t1, o2, t2);
  const uint32_t b1 = fp8x_pdep16_hd(fp8x_read_bits32(tp, o1), p1);
  const uint32_t b2 = fp8x_pdep16_hd(fp8x_read_bits32(tp, t1 + o2), m2);
  uint32_t esc_mask = m2 & b1 & b2;
  const int off_e = fp8x_warp_scan_exc(__popc(esc_mask), lane, tot_e);

  const uint32_t idx0 = (m2 & b2) | (~m2 & ((p1 & b1) | (~p1 & p0)));
  const uint32_t idx1 = (m2 & b1) | (~m2 & p1);
  const uint32_t idx2 = m2;

  uint32_t b0s0, b4s0, b0s1, b4s1;
  fp8x_unpack_sm8(sm_v.x, b0s0, b4s0);
  fp8x_unpack_sm8(sm_v.y, b0s1, b4s1);
  uint32_t w0 = b0s0 | fp8x_expand_lut8_x4(v.lut_lo, v.lut_hi, idx0, idx1, idx2);
  uint32_t w1 = b4s0 | fp8x_expand_lut8_x4(v.lut_lo, v.lut_hi, idx0 >> 4, idx1 >> 4, idx2 >> 4);
  uint32_t w2 = b0s1 | fp8x_expand_lut8_x4(v.lut_lo, v.lut_hi, idx0 >> 8, idx1 >> 8, idx2 >> 8);
  uint32_t w3 = b4s1 | fp8x_expand_lut8_x4(v.lut_lo, v.lut_hi, idx0 >> 12, idx1 >> 12, idx2 >> 12);

  if (esc_mask) {
    int epos = t1 + t2 + off_e * 4;
    while (esc_mask) {
      const int k = __ffs(esc_mask) - 1;
      esc_mask &= esc_mask - 1u;
      const uint32_t re = fp8x_read_nib4(tp, epos) << ((k & 3) * 8 + 3);
      epos += 4;
      if (k & 4) {
        if (k & 8) w3 |= re;
        else w1 |= re;
      } else {
        if (k & 8) w2 |= re;
        else w0 |= re;
      }
    }
  }
  return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ uint4 fp8x_decode(const Fp8xRaw& r, const Fp8xView& v, int lane) {
  return fp8x_decode_fields(r.sm, r.p01, r.gd, r.tile_sub, v, lane);
}
#endif

}  // namespace dsk
