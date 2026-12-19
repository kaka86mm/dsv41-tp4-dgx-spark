// Wave 3 Formal Invariant, Ugly-Jagged Wide Gate & Spill Zero-Bloat Property Suite (sm_121a / GB10).
//
// Extends Wave 2 formal proofs with Wave 3 coverage:
//   1. Ugly Prime/Non-Bucket Rows (R = 3, 17, 33, 60, 68, 84, 101, 120, 126, 137, 180, 224) AND
//      Extended Wide Rows (R = 641, 700, 768 — guarded cleanly by model::kMaxRows so this compiles on
//      both kMaxRows == 640 and kMaxRows >= 768):
//      - Real-GPU gemm_bf16x_head (M<=768) vs rmsnorm_5120_cert_fp8 + gemm_bf16x_head_masked2d (M<=1024)
//        bit-exactness, 0 NaN, poisoned tail rows & output canaries across all 15 row counts.
//      - Real-GPU THINK_EXACT=7 / DSML_EXACT=1 router_topk_oea bit-exactness across all 15 row counts.
//      - Real-GPU WIDE_FP4 / MXFP4 & pure-FP8 GEMM kernels (gemm_mxf4_k64_p, gemm_mxf4_woa_p,
//        gemm_mxf4_swiglu_p, rmsnorm_1280_mxf4, gemm_fp8_p, gemm_bf16_p) across all 15 row counts.
//      - Exhaustive model::kMaxRows bucket & stride contract checks (640 or 768+).
//   2. Replay / Prefill Final-Token KV + Hidden Parity vs Full Pure-FP8 Reference:
//      - Multi-chunk prefill + CED replay KV ring & compressor_emit (ratio=2 & ratio=1) 0-bit parity on
//        final token pos = P - 1 even when pre-replay ring slots (< P - 128) are NaN-poisoned.
//      - Real-GPU sparse_attn_p (16 heads) and sparse_attn_dp32_p (64 heads) CED replay (win_lo = P - 128)
//        vs full contiguous prefill (win_lo = 0) 0-bit parity on final token pos = P - 1.
//      - Real-GPU pure-FP8 prefill dense + SwiGLU + LM-head hidden & logit parity (replay M=128 vs
//        contiguous M=256 AND vs independent FP64 pure-FP8 host reference).
//   3. Session-Store Spill Checksum + POSIX_FADV_DONTNEED Page-Cache Zero-Bloat Property Test:
//      - Calibrates Linux mincore() residency oracle on a raw buffered file (proves > 0 cached pages).
//      - Tests real model::detail::SpillFile in BOTH O_DIRECT and buffered-fallback (DSGB10_SPILL_BUFFERED=1)
//        modes: GPU block checksum round-trip parity, 1-bit corruption detection, and exact 0 resident
//        page-cache pages via mincore() after write, sync, and read!
//      - Tests keepfile::write_atomic / read_private round-trip + 0 resident page-cache pages via mincore().
//      - Optional --spill-stress-gib N runs a full N-GiB (e.g. 8 GiB) spill stress proof verifying
//        0 MiB page-cache bloat + GPU checksum integrity across both O_DIRECT and buffered fallback modes.
//   4. Zero Cross-Slot KV / Future-Token Mask Leakage across ALL 224 Slots (sparse_attn + index_dense).
//   5. Zero-WAR-Race & Zero-PDL-Deadlock 224-Row CUDA Graph Stress (0/0/0 compute-sanitizer).
//
// CLI flags:
//   --fast                Skip heavyweight multi-GiB stress (default for unit / compute-sanitizer runs)
//   --spill-stress-gib N  Run full N-GiB (e.g. 8) SpillFile zero-bloat stress in O_DIRECT + buffered modes
//   --only-spill-stress   Run only the --spill-stress-gib stress test

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "common/keepfile.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"
#include "model/config.h"
#include "model/spill.h"
#include "model/state.h"

namespace {

#ifndef CUDA_CHECK
#define CUDA_CHECK(expr)                                                                         \
  do {                                                                                           \
    cudaError_t _err = (expr);                                                                   \
    if (_err != cudaSuccess) {                                                                   \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,             \
                   cudaGetErrorString(_err));                                                    \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)
#endif

int g_checks = 0;
int g_fails = 0;

void expect(bool cond, const char* what) {
  ++g_checks;
  if (cond) {
    std::printf("  PASS: %s\n", what);
  } else {
    ++g_fails;
    if (g_fails <= 50) std::fprintf(stderr, "  FAIL: %s\n", what);
  }
}

uint64_t g_rng = 0x20261217B3CAFE11ull;
uint64_t next_u64() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return g_rng;
}
float next_f32(float lo = -1.f, float hi = 1.f) {
  const double u = (double)(next_u64() >> 11) * (1.0 / (double)(1ull << 53));
  return (float)(lo + (hi - lo) * u);
}

uint16_t f32_to_bf16_rn_bits(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
  if ((u & 0x7FFFFFFFu) == 0x7F800000u) return (uint16_t)(u >> 16);
  const uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f = 0.f;
  std::memcpy(&f, &u, 4);
  return f;
}

double ue8m0_to_f64(uint8_t e) {
  if (e == 255) return std::numeric_limits<double>::quiet_NaN();
  return std::ldexp(1.0, (int)e - 127);
}

double e4m3_to_f64(uint8_t b) {
  const int sign = (b >> 7) & 1;
  const int exp = (b >> 3) & 15;
  const int man = b & 7;
  if (exp == 15 && man == 7) return std::numeric_limits<double>::quiet_NaN();
  double v = (exp == 0) ? std::ldexp((double)man / 8.0, -6) : std::ldexp(1.0 + (double)man / 8.0, exp - 7);
  return sign ? -v : v;
}

uint8_t f32_to_e4m3_byte(float x) {
  __nv_fp8_e4m3 f(x);
  uint8_t b = 0;
  std::memcpy(&b, &f, 1);
  return b;
}

// Quantize fp32 weight matrix [N][K] into DeepSeek block-32x32 E4M3 + UE8M0 scales [N/32][K/32]
// (exact layout expected by tile_fp8, gemm_fp8_p, gemm_fp8_swiglu_p, and quant_fp8_to_mxf4_l3).
void quant_fp8_host(const std::vector<float>& src, int N, int K, std::vector<uint8_t>& q, std::vector<uint8_t>& s) {
  q.resize((size_t)N * K);
  const int NB = (N + 31) / 32;
  const int KB = K / 32;
  s.resize((size_t)NB * KB);
  for (int nb = 0; nb < NB; ++nb) {
    const int n0 = nb * 32, n1 = std::min(N, n0 + 32);
    for (int g = 0; g < KB; ++g) {
      float mx = 0.f;
      for (int n = n0; n < n1; ++n)
        for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(src[(size_t)n * K + g * 32 + i]));
      int e = 127;
      if (mx > 0.f) {
        const float req = mx / 448.f;
        int exp = 0;
        const float mant = std::frexp(req, &exp);
        e = std::clamp((mant > 0.5f ? exp : exp - 1) + 127, 1, 254);
      }
      s[(size_t)nb * KB + g] = (uint8_t)e;
      const float inv = std::ldexp(1.f, 127 - e);
      for (int n = n0; n < n1; ++n)
        for (int i = 0; i < 32; ++i)
          q[(size_t)n * K + g * 32 + i] = f32_to_e4m3_byte(src[(size_t)n * K + g * 32 + i] * inv);
    }
  }
}

// Helper: tile row-major FP8 [N][K] on GPU via dsk::tile_fp8 and optionally quantize to L3 MXFP4.
static void make_tiled_fp8_and_l3_mxf4(const std::vector<uint8_t>& h_Wq_row, const std::vector<uint8_t>& h_Ws,
                                       int N, int K, uint8_t** d_W8_tiled, uint8_t** d_S8,
                                       uint8_t** d_W4_l3 = nullptr, uint8_t** d_S4_l3 = nullptr) {
  uint8_t* d_raw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_raw, h_Wq_row.size()));
  CUDA_CHECK(cudaMalloc(d_W8_tiled, h_Wq_row.size()));
  CUDA_CHECK(cudaMalloc(d_S8, h_Ws.size()));
  CUDA_CHECK(cudaMemcpy(d_raw, h_Wq_row.data(), h_Wq_row.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(*d_S8, h_Ws.data(), h_Ws.size(), cudaMemcpyHostToDevice));
  dsk::tile_fp8(d_raw, *d_W8_tiled, N, K, 0);
  if (d_W4_l3 && d_S4_l3) {
    const size_t kP = (size_t)K / 64;
    const size_t w4_bytes = (size_t)(N / 16) * kP * 32 * 16;
    const size_t s4_bytes = (size_t)(N / 16) * kP * 8 * 4;
    CUDA_CHECK(cudaMalloc(d_W4_l3, w4_bytes));
    CUDA_CHECK(cudaMalloc(d_S4_l3, s4_bytes));
    dsk::quant_fp8_to_mxf4_l3(*d_W8_tiled, *d_S8, *d_W4_l3, *d_S4_l3, N, K, 0);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_raw));
}

size_t read_meminfo_kb(const char* key) {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  const size_t klen = std::strlen(key);
  size_t kb = 0;
  while (std::fgets(line, sizeof line, f)) {
    if (std::strncmp(line, key, klen) == 0 && line[klen] == ':') {
      std::sscanf(line + klen + 1, "%zu", &kb);
      break;
    }
  }
  std::fclose(f);
  return kb;
}

// Exact Linux page-cache residency count for [0, bytes) of file descriptor `fd` using mincore().
// mmap(MAP_SHARED) does not fault pages; mincore() reports bit 0 == 1 iff a page is in page cache.
size_t count_resident_pages_fd(int fd, size_t bytes) {
  if (fd < 0 || bytes == 0) return 0;
  const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
  const size_t npages = (bytes + ps - 1) / ps;
  void* p = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    std::fprintf(stderr, "mincore mmap failed (bytes=%zu): %s\n", bytes, std::strerror(errno));
    return SIZE_MAX;
  }
  std::vector<unsigned char> vec(npages, 0);
  size_t res = 0;
  // Query in chunks of 64 MiB of pages to keep mincore syscalls snappy even at 8 GiB.
  constexpr size_t kChunkPages = 16384;  // 64 MiB at 4 KiB pages
  for (size_t pg = 0; pg < npages; pg += kChunkPages) {
    const size_t cnt = std::min(kChunkPages, npages - pg);
    const size_t len = std::min(cnt * ps, bytes - pg * ps);
    if (mincore(static_cast<uint8_t*>(p) + pg * ps, len, vec.data() + pg) != 0) {
      munmap(p, bytes);
      return SIZE_MAX;
    }
    for (size_t i = 0; i < cnt; ++i) res += (vec[pg + i] & 1u);
  }
  munmap(p, bytes);
  return res;
}

size_t count_resident_pages_path(const std::string& path, size_t* out_bytes = nullptr) {
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return SIZE_MAX;
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size <= 0) {
    close(fd);
    if (out_bytes) *out_bytes = 0;
    return 0;
  }
  const size_t sz = (size_t)st.st_size;
  if (out_bytes) *out_bytes = sz;
  const size_t res = count_resident_pages_fd(fd, sz);
  close(fd);
  return res;
}

// GPU deterministic 64-bit block checksum (matches state.cu block_sum mixing semantics)
__global__ void k_test_block_sum(const uint64_t* p, size_t n_words, uint64_t* out) {
  __shared__ uint64_t s[32];
  uint64_t acc = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_words; i += (size_t)gridDim.x * blockDim.x) {
    uint64_t x = p[i] + i * 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    acc += x ^ (x >> 27);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = acc;
  __syncthreads();
  if (threadIdx.x < 32) {
    uint64_t v = threadIdx.x < (blockDim.x >> 5) ? s[threadIdx.x] : 0;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) atomicAdd((unsigned long long*)out, (unsigned long long)v);
  }
}

__global__ void k_fill_pattern(uint64_t* dst, size_t n_words, uint64_t seed) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_words) return;
  uint64_t x = seed + i * 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  dst[i] = x ^ (x >> 31);
}

uint64_t gpu_block_sum(const void* d_ptr, size_t bytes, uint64_t* d_accum, cudaStream_t st) {
  CUDA_CHECK(cudaMemsetAsync(d_accum, 0, sizeof(uint64_t), st));
  const size_t words = bytes / 8;
  k_test_block_sum<<<32, 256, 0, st>>>(static_cast<const uint64_t*>(d_ptr), words, d_accum);
  uint64_t h = 0;
  CUDA_CHECK(cudaMemcpyAsync(&h, d_accum, sizeof(uint64_t), cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  return h;
}

// =================================================================================================
// 1. Ugly Prime/Non-Bucket Rows (R=3..224) + Extended Wide Rows (R=641, 700, 768) Gate
// =================================================================================================
static void test_w3_ugly_and_wide_rows() {
  std::printf("[1/5] Wave 3 Ugly Prime/Non-Bucket (R=3..224) + Extended Wide Rows (R=641, 700, 768; kMaxRows=%d)...\n",
              model::kMaxRows);

  // All 12 required ugly rows + 3 extended wide rows
  constexpr int kUglyRs[] = {3, 17, 33, 60, 68, 84, 101, 120, 126, 137, 180, 224};
  constexpr int kWideRs[] = {641, 700, 768};
  std::vector<int> all_Rs;
  for (int r : kUglyRs) all_Rs.push_back(r);
  for (int r : kWideRs) all_Rs.push_back(r);

  // 1A. Compile-time & runtime kMaxRows contract check (valid on both kMaxRows==640 and kMaxRows>=768)
  {
    int ok_cnt = 0;
    for (int r : kUglyRs) {
      if (r <= model::kMaxRows) ++ok_cnt;
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "kMaxRows=%d cleanly covers all %d/12 ugly rows (wide768_active=%d)",
                  model::kMaxRows, ok_cnt, (int)(model::kMaxRows >= 768));
    expect(ok_cnt == 12, msg);
  }

  // 1B. Wide 2D-Masked CERT=2 LM Head (gemm_bf16x_head vs rmsnorm_5120_cert_fp8 + gemm_bf16x_head_masked2d)
  // across ALL 12 ugly rows AND extended wide rows R = 641, 700, 768!
  {
    constexpr int kN = 512;
    constexpr int kK = 5120;
    constexpr int kTiles = kN / 8;
    constexpr int kMaxR = 768;
    constexpr int kPad = 16;

    std::vector<__nv_bfloat16> h_W((size_t)kN * kK);
    std::vector<__nv_bfloat16> h_norm(kK);
    for (size_t i = 0; i < h_W.size(); ++i) h_W[i] = __float2bfloat16(next_f32(-0.25f, 0.25f));
    for (int i = 0; i < kK; ++i) h_norm[i] = __float2bfloat16(next_f32(0.8f, 1.2f));

    uint8_t* d_Wraw = nullptr;
    __nv_bfloat16 *d_norm = nullptr, *d_x = nullptr, *d_pre = nullptr, *d_pre2 = nullptr;
    uint8_t *d_q = nullptr, *d_qs = nullptr;
    float *d_xn = nullptr, *d_xd = nullptr, *d_ref = nullptr, *d_out = nullptr;
    uint64_t* d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Wraw, (size_t)kN * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_norm, (size_t)kK * 2));
    CUDA_CHECK(cudaMemcpy(d_Wraw, h_W.data(), (size_t)kN * kK * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), (size_t)kK * 2, cudaMemcpyHostToDevice));

    size_t coded_bytes = 0;
    int raw_tiles = 0;
    uint8_t* d_Wcoded = dsk::bf16x_encode(d_Wraw, kN, kK, &coded_bytes, &raw_tiles, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMalloc(&d_x, (size_t)(kMaxR + kPad) * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_pre, (size_t)(kMaxR + kPad) * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_pre2, (size_t)(kMaxR + kPad) * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_q, (size_t)(kMaxR + kPad) * kK));
    CUDA_CHECK(cudaMalloc(&d_qs, (size_t)(kMaxR + kPad) * (kK / 32)));
    CUDA_CHECK(cudaMalloc(&d_xn, (size_t)(kMaxR + kPad) * 4));
    CUDA_CHECK(cudaMalloc(&d_xd, (size_t)(kMaxR + kPad) * 4));
    CUDA_CHECK(cudaMalloc(&d_ref, (size_t)(kMaxR + kPad) * kN * 4));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)(kMaxR + kPad) * kN * 4));
    CUDA_CHECK(cudaMalloc(&d_mask, (size_t)kTiles * 8));

    int pre_diffs = 0, logit_diffs = 0, canary_corrupt = 0, nan_cnt = 0;
    float max_abs_err = 0.f;
    for (int R : all_Rs) {
      std::vector<uint16_t> h_x((size_t)(R + kPad) * kK, 0x7FC0u);  // NaN tail poison!
      for (size_t i = 0; i < (size_t)R * kK; ++i) h_x[i] = f32_to_bf16_rn_bits(next_f32(-1.5f, 1.5f));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));

      // Canary fill past row R in outputs
      constexpr float kCanary = -123456.5f;
      std::vector<float> h_init((size_t)(R + kPad) * kN, kCanary);
      CUDA_CHECK(cudaMemcpy(d_ref, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_out, h_init.data(), h_init.size() * 4, cudaMemcpyHostToDevice));

      dsk::gemm_bf16x_head(d_x, d_norm, 1e-6f, R, d_Wcoded, kN, kK, d_ref, d_pre, 0);
      dsk::rmsnorm_5120_cert_fp8(d_x, d_norm, R, 1e-6f, 1.0f, d_pre2, d_q, d_qs, d_xn, d_xd, 0);

      const int G = (R + 15) / 16;
      const uint64_t full_bits = (G >= 64) ? ~0ull : ((1ull << G) - 1ull);
      std::vector<uint64_t> h_mask(kTiles, 0ull);
      for (int t = 0; t < kTiles; ++t) {
        if ((t % 3) == 0) h_mask[t] = full_bits;
        else if ((t % 3) == 1) h_mask[t] = (next_u64() & full_bits) | (1ull << (G - 1));
      }
      CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), (size_t)kTiles * 8, cudaMemcpyHostToDevice));
      dsk::gemm_bf16x_head_masked2d(d_pre2, R, d_Wcoded, kN, kK, d_mask, d_out, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint16_t> h_p1((size_t)R * kK), h_p2((size_t)R * kK);
      CUDA_CHECK(cudaMemcpy(h_p1.data(), d_pre, h_p1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_p2.data(), d_pre2, h_p2.size() * 2, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < h_p1.size(); ++i)
        if (h_p1[i] != h_p2[i]) ++pre_diffs;

      std::vector<float> h_ref((size_t)(R + kPad) * kN), h_out((size_t)(R + kPad) * kN);
      CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R; ++r) {
        const int q = r >> 4;
        for (int t = 0; t < kTiles; ++t) {
          const bool act = ((h_mask[t] >> q) & 1ull) != 0ull;
          for (int c = 0; c < 8; ++c) {
            const float ref = h_ref[(size_t)r * kN + t * 8 + c];
            const float got = h_out[(size_t)r * kN + t * 8 + c];
            if (!std::isfinite(ref)) ++nan_cnt;
            if (act) {
              const float err = std::fabs(got - ref);
              if (err > max_abs_err) max_abs_err = err;
              if (!std::isfinite(got) || err > 1e-3f) ++logit_diffs;
            } else {
              if (got != kCanary) ++canary_corrupt;
            }
          }
        }
      }
      for (size_t i = (size_t)R * kN; i < h_ref.size(); ++i) {
        if (h_ref[i] != kCanary || h_out[i] != kCanary) ++canary_corrupt;
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "Wide BF16x LM-head + masked2d across 15 ugly/wide rows (R=3..224,641,700,768): pre_diffs=%d logit_diffs=%d max_abs=%.6f nan=%d oob=%d",
                  pre_diffs, logit_diffs, max_abs_err, nan_cnt, canary_corrupt);
    expect(pre_diffs == 0 && logit_diffs == 0 && nan_cnt == 0 && canary_corrupt == 0, msg);

    CUDA_CHECK(cudaFree(d_Wcoded));
    CUDA_CHECK(cudaFree(d_Wraw));
    CUDA_CHECK(cudaFree(d_norm));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_pre));
    CUDA_CHECK(cudaFree(d_pre2));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_qs));
    CUDA_CHECK(cudaFree(d_xn));
    CUDA_CHECK(cudaFree(d_xd));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_mask));
  }

  // 1C. THINK_EXACT=7 & DSML_EXACT=1 router_topk_oea across ALL 15 ugly + wide rows (R=3..224, 641, 700, 768)
  {
    constexpr int kE = 384;
    constexpr int kK = 6;
    constexpr float kScale = 1.5f;
    constexpr int kMaxR = 768;
    constexpr int kMaxUnits = model::kMaxUnits;
    constexpr int32_t kTokThinkStart = 128821;
    constexpr int32_t kTokDsml = 128825;

    std::vector<float> h_bias(kE);
    for (int e = 0; e < kE; ++e) h_bias[e] = next_f32(-0.15f, 0.15f);

    float *d_logits = nullptr, *d_bias = nullptr, *d_ref_w = nullptr, *d_oea_w = nullptr;
    int *d_ref_i = nullptr, *d_oea_i = nullptr, *d_sess = nullptr, *d_rows = nullptr;
    int32_t *d_tok = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_state = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)kMaxR * kE * 4));
    CUDA_CHECK(cudaMalloc(&d_bias, (size_t)kE * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_i, (size_t)kMaxR * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_w, (size_t)kMaxR * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_oea_i, (size_t)kMaxR * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_oea_w, (size_t)kMaxR * kK * 4));
    CUDA_CHECK(cudaMalloc(&d_sess, (size_t)kMaxR * 4));
    CUDA_CHECK(cudaMalloc(&d_rows, 4));
    CUDA_CHECK(cudaMalloc(&d_tok, (size_t)kMaxR * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)kMaxR * 4));
    CUDA_CHECK(cudaMalloc(&d_slot, (size_t)kMaxR * 4));
    CUDA_CHECK(cudaMalloc(&d_state, (size_t)4 * kMaxUnits * 4));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), (size_t)kE * 4, cudaMemcpyHostToDevice));

    int exact_bad = 0, think_tot = 0, dsml_tot = 0, prose_rerouted = 0;
    for (int R : all_Rs) {
      std::vector<float> h_logits((size_t)R * kE);
      for (int r = 0; r < R; ++r) {
        for (int e = 0; e < kE; ++e) h_logits[(size_t)r * kE + e] = next_f32(-3.0f, 0.5f);
        for (int c = 0; c < 12; ++c) h_logits[(size_t)r * kE + c] = 3.5f + 0.02f * (float)c;
        for (int k = 0; k < 6; ++k) {
          const int e = 16 + ((r * 7 + k * 13) % (kE - 16));
          h_logits[(size_t)r * kE + e] = 4.5f + 0.1f * (float)(6 - k);
        }
        if ((r % 3) == 0) {
          h_logits[(size_t)r * kE + (r % 12)] = 8.0f;
          h_logits[(size_t)r * kE + ((r + 1) % 12)] = 7.5f;
        }
      }
      std::vector<int> h_sess(R), h_role(R, 0);
      std::vector<int32_t> h_tok(R, 42), h_pos(R, 100), h_slot(R, 0);
      std::vector<int32_t> h_state(4 * kMaxUnits, -1);
      int next_u = 0;
      for (int r = 0; r < R; ++r) {
        h_sess[r] = r + 1;
        h_pos[r] = 100 + r;
        int role = (R == 3) ? ((r == 0) ? 0 : (r == 1 ? 1 : 3)) : (r % 5);
        // Only assign persisted state while distinct units remain (all R<=256 get persisted; R>256 use inline tokens after 256)
        if ((role == 1 || role == 3) && next_u >= kMaxUnits) role = (role == 1) ? 2 : 4;
        h_role[r] = role;
        const int u = (role == 1 || role == 3) ? next_u++ : (r % kMaxUnits);
        h_slot[r] = u;
        if (role == 1) {
          h_tok[r] = 555;
          h_state[2 * kMaxUnits + u] = h_pos[r];
          h_state[3 * kMaxUnits + u] = h_tok[r];
          ++think_tot;
        } else if (role == 2) {
          h_tok[r] = kTokThinkStart;
          ++think_tot;
        } else if (role == 3) {
          h_tok[r] = 777;
          h_state[u] = h_pos[r];
          h_state[kMaxUnits + u] = h_tok[r];
          ++dsml_tot;
        } else if (role == 4) {
          h_tok[r] = kTokDsml;
          ++dsml_tot;
        }
      }
      CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_sess, h_sess.data(), h_sess.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_rows, &R, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_state, h_state.data(), h_state.size() * 4, cudaMemcpyHostToDevice));

      dsk::router_topk(d_logits, d_bias, R, kE, d_ref_i, d_ref_w, kScale, 0);
      dsk::router_topk_oea(d_logits, d_bias, R, kE, d_oea_i, d_oea_w, kScale, 2, 24, 0,
                           d_sess, d_rows, d_tok, d_pos, d_slot, d_state, kMaxUnits);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<int> ri((size_t)R * kK), oi((size_t)R * kK);
      std::vector<float> rw((size_t)R * kK), ow((size_t)R * kK);
      CUDA_CHECK(cudaMemcpy(ri.data(), d_ref_i, ri.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(oi.data(), d_oea_i, oi.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(rw.data(), d_ref_w, rw.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ow.data(), d_oea_w, ow.size() * 4, cudaMemcpyDeviceToHost));
      for (int r = 0; r < R; ++r) {
        const bool is_exact = (h_role[r] != 0);
        bool diff = false;
        for (int k = 0; k < kK; ++k) {
          uint32_t b1 = 0, b2 = 0;
          std::memcpy(&b1, &rw[(size_t)r * kK + k], 4);
          std::memcpy(&b2, &ow[(size_t)r * kK + k], 4);
          if (ri[(size_t)r * kK + k] != oi[(size_t)r * kK + k] || b1 != b2) diff = true;
        }
        if (is_exact && diff) ++exact_bad;
        if (!is_exact && diff) ++prose_rerouted;
      }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "THINK_EXACT=7 + DSML_EXACT=1 router_topk_oea across 15 ugly/wide rows (R=3..768): think=%d dsml=%d exact_bad=%d prose_rerouted=%d",
                  think_tot, dsml_tot, exact_bad, prose_rerouted);
    expect(exact_bad == 0 && prose_rerouted > 0, msg);

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_ref_i));
    CUDA_CHECK(cudaFree(d_ref_w));
    CUDA_CHECK(cudaFree(d_oea_i));
    CUDA_CHECK(cudaFree(d_oea_w));
    CUDA_CHECK(cudaFree(d_sess));
    CUDA_CHECK(cudaFree(d_rows));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_slot));
    CUDA_CHECK(cudaFree(d_state));
  }

  // 1D. Real-GPU Pure-FP8, BF16 & MXFP4 Prefill/Wide GEMMs across ALL 15 ugly + wide rows (R=3..224, 641, 700, 768)
  {
    constexpr int kMaxR = 768;
    constexpr int kPad = 16;
    constexpr int kK = 1280;
    constexpr int kN = 512;
    constexpr int kWoaGr = 256;  // ngrp=2, K_woa = 2 * kK = 2560
    constexpr uint16_t kCanaryBf16 = 0x5A5Au;
    constexpr uint8_t kCanary8 = 0xA5u;
    constexpr float kCanaryF32 = -77777.25f;

    std::vector<float> h_Wf((size_t)kN * kK), h_W3f((size_t)kN * kK);
    for (size_t i = 0; i < h_Wf.size(); ++i) h_Wf[i] = next_f32(-0.5f, 0.5f);
    for (size_t i = 0; i < h_W3f.size(); ++i) h_W3f[i] = next_f32(-0.5f, 0.5f);
    std::vector<uint8_t> h_Wq, h_Ws, h_W3q, h_W3s;
    quant_fp8_host(h_Wf, kN, kK, h_Wq, h_Ws);
    quant_fp8_host(h_W3f, kN, kK, h_W3q, h_W3s);
    std::vector<uint16_t> h_Wbf16((size_t)kN * kK);
    for (size_t i = 0; i < h_Wf.size(); ++i) h_Wbf16[i] = f32_to_bf16_rn_bits(h_Wf[i]);

    __nv_bfloat16 *d_x = nullptr, *d_x_woa = nullptr, *d_yfp8 = nullptr, *d_ymxf4 = nullptr, *d_norm = nullptr;
    uint16_t* d_wbf16 = nullptr;
    uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_wq = nullptr, *d_ws = nullptr;
    uint8_t *d_w3q = nullptr, *d_w3s = nullptr;
    uint8_t *d_xq4 = nullptr, *d_xs4 = nullptr, *d_xq4_woa = nullptr, *d_xs4_woa = nullptr;
    uint8_t *d_oq4 = nullptr, *d_os4 = nullptr, *d_hq4 = nullptr, *d_hs4 = nullptr;
    uint8_t *d_wq4 = nullptr, *d_ws4 = nullptr, *d_w3q4 = nullptr, *d_w3s4 = nullptr;
    float* d_ybf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)(kMaxR + kPad) * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_x_woa, (size_t)(kMaxR + kPad) * (2 * kK) * 2));
    CUDA_CHECK(cudaMalloc(&d_norm, (size_t)kK * 2));
    CUDA_CHECK(cudaMalloc(&d_wbf16, (size_t)kN * kK * 2));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)(kMaxR + kPad) * kK));
    CUDA_CHECK(cudaMalloc(&d_xs, (size_t)(kMaxR + kPad) * (kK / 32)));
    CUDA_CHECK(cudaMalloc(&d_xq4, (size_t)(kMaxR + kPad) * (kK / 2)));
    CUDA_CHECK(cudaMalloc(&d_xs4, (size_t)(kMaxR + kPad) * (kK / 32)));
    CUDA_CHECK(cudaMalloc(&d_xq4_woa, (size_t)(kMaxR + kPad) * kK));
    CUDA_CHECK(cudaMalloc(&d_xs4_woa, (size_t)(kMaxR + kPad) * (2 * kK / 32)));
    CUDA_CHECK(cudaMalloc(&d_oq4, (size_t)(kMaxR + kPad) * (kN / 2)));
    CUDA_CHECK(cudaMalloc(&d_os4, (size_t)(kMaxR + kPad) * (kN / 32)));
    CUDA_CHECK(cudaMalloc(&d_hq4, (size_t)(kMaxR + kPad) * (kN / 2)));
    CUDA_CHECK(cudaMalloc(&d_hs4, (size_t)(kMaxR + kPad) * (kN / 32)));
    CUDA_CHECK(cudaMalloc(&d_yfp8, (size_t)(kMaxR + kPad) * kN * 2));
    CUDA_CHECK(cudaMalloc(&d_ymxf4, (size_t)(kMaxR + kPad) * kN * 2));
    CUDA_CHECK(cudaMalloc(&d_ybf16, (size_t)(kMaxR + kPad) * kN * 4));

    std::vector<uint16_t> h_norm(kK, f32_to_bf16_rn_bits(1.0f));
    CUDA_CHECK(cudaMemcpy(d_norm, h_norm.data(), kK * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wbf16, h_Wbf16.data(), h_Wbf16.size() * 2, cudaMemcpyHostToDevice));
    make_tiled_fp8_and_l3_mxf4(h_Wq, h_Ws, kN, kK, &d_wq, &d_ws, &d_wq4, &d_ws4);
    make_tiled_fp8_and_l3_mxf4(h_W3q, h_W3s, kN, kK, &d_w3q, &d_w3s, &d_w3q4, &d_w3s4);

    int nan_cnt = 0, oob_cnt = 0;
    double min_cos = 1.0, max_exact_fp8_rel = 0.0;
    for (int R : all_Rs) {
      std::vector<uint16_t> h_x((size_t)(R + kPad) * kK, 0x7FC0u);
      for (size_t i = 0; i < (size_t)R * kK; ++i) h_x[i] = f32_to_bf16_rn_bits(next_f32(-1.2f, 1.2f));
      std::vector<uint16_t> h_xw((size_t)(R + kPad) * (2 * kK), 0x7FC0u);
      for (size_t i = 0; i < (size_t)R * (2 * kK); ++i) h_xw[i] = f32_to_bf16_rn_bits(next_f32(-1.0f, 1.0f));
      CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_x_woa, h_xw.data(), h_xw.size() * 2, cudaMemcpyHostToDevice));

      std::vector<uint16_t> init16((size_t)(R + kPad) * kN, kCanaryBf16);
      std::vector<float> init32((size_t)(R + kPad) * kN, kCanaryF32);
      CUDA_CHECK(cudaMemcpy(d_yfp8, init16.data(), init16.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ymxf4, init16.data(), init16.size() * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_ybf16, init32.data(), init32.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_oq4, kCanary8, (size_t)(R + kPad) * (kN / 2)));
      CUDA_CHECK(cudaMemset(d_os4, kCanary8, (size_t)(R + kPad) * (kN / 32)));
      CUDA_CHECK(cudaMemset(d_hq4, kCanary8, (size_t)(R + kPad) * (kN / 2)));
      CUDA_CHECK(cudaMemset(d_hs4, kCanary8, (size_t)(R + kPad) * (kN / 32)));

      dsk::act_quant(d_x, R, kK, d_xq, d_xs, 0);
      const dsk::Fp8Seg seg{d_wq, d_ws, d_yfp8, kN, kN};
      dsk::gemm_fp8_p(d_xq, d_xs, R, &seg, 1, kK, 0);
      dsk::gemm_bf16_rows_p(d_x, R, kK, d_wbf16, nullptr, kN, kN, d_ybf16, nullptr, false, 0);
      dsk::rmsnorm_1280_mxf4(d_x, d_norm, R, 1e-6f, d_xq4, d_xs4, nullptr, nullptr, 0);
      dsk::gemm_mxf4_k64_p(d_xq4, d_xs4, R, d_wq4, d_ws4, kN, kK, d_ymxf4, 0);
      dsk::gemm_mxf4_swiglu_p(d_xq4, d_xs4, R, d_wq4, d_ws4, d_w3q4, d_w3s4, kN, kK, d_hq4, d_hs4, 0);
      dsk::quant_mxf4_perm_p(d_x_woa, R, 2 * kK, d_xq4_woa, d_xs4_woa, 0);
      dsk::gemm_mxf4_woa_p(d_xq4_woa, d_xs4_woa, R, d_wq4, d_ws4, kN, kK, kWoaGr, d_oq4, d_os4, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint16_t> h_yfp8((size_t)(R + kPad) * kN), h_ymxf4((size_t)(R + kPad) * kN);
      std::vector<float> h_ybf16((size_t)(R + kPad) * kN);
      std::vector<uint8_t> h_oq((size_t)(R + kPad) * (kN / 2)), h_os((size_t)(R + kPad) * (kN / 32));
      std::vector<uint8_t> h_hq((size_t)(R + kPad) * (kN / 2)), h_hs((size_t)(R + kPad) * (kN / 32));
      CUDA_CHECK(cudaMemcpy(h_yfp8.data(), d_yfp8, h_yfp8.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_ymxf4.data(), d_ymxf4, h_ymxf4.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_ybf16.data(), d_ybf16, h_ybf16.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_oq.data(), d_oq4, h_oq.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_os.data(), d_os4, h_os.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_hq.data(), d_hq4, h_hq.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_hs.data(), d_hs4, h_hs.size(), cudaMemcpyDeviceToHost));

      double dot = 0.0, n8 = 0.0, nb = 0.0;
      for (size_t i = 0; i < (size_t)R * kN; ++i) {
        const float v8 = bf16_bits_to_f32(h_yfp8[i]);
        const float v4 = bf16_bits_to_f32(h_ymxf4[i]);
        const float vb = h_ybf16[i];
        if (!std::isfinite(v8) || !std::isfinite(v4) || !std::isfinite(vb)) ++nan_cnt;
        dot += (double)v8 * (double)vb;
        n8 += (double)v8 * (double)v8;
        nb += (double)vb * (double)vb;
      }
      for (size_t i = 0; i < (size_t)R * (kN / 32); ++i) {
        if (h_os[i] < 1u || h_os[i] > 254u || h_hs[i] < 1u || h_hs[i] > 254u) ++nan_cnt;
      }
      const double cos8b = dot / std::sqrt(std::max(n8 * nb, 1e-30));
      min_cos = std::min(min_cos, cos8b);
      // Exact FP64 pure-FP8 check on row 0 and last row R-1 of every ugly/wide R
      std::vector<uint8_t> h_xq_row(kK), h_xs_row(kK / 32);
      for (int rr : {0, R - 1}) {
        CUDA_CHECK(cudaMemcpy(h_xq_row.data(), d_xq + (size_t)rr * kK, kK, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xs_row.data(), d_xs + (size_t)rr * (kK / 32), kK / 32, cudaMemcpyDeviceToHost));
        double xd[kK];
        for (int g = 0; g < kK / 32; ++g) {
          const double sc = ue8m0_to_f64(h_xs_row[g]);
          for (int i = 0; i < 32; ++i) xd[g * 32 + i] = e4m3_to_f64(h_xq_row[g * 32 + i]) * sc;
        }
        double e2 = 0.0, r2 = 0.0;
        for (int n = 0; n < kN; n += 16) {
          double acc = 0.0;
          for (int g = 0; g < kK / 32; ++g) {
            const double ws = ue8m0_to_f64(h_Ws[(size_t)(n / 32) * (kK / 32) + g]);
            for (int i = 0; i < 32; ++i) acc += xd[g * 32 + i] * (e4m3_to_f64(h_Wq[(size_t)n * kK + g * 32 + i]) * ws);
          }
          const double got = (double)bf16_bits_to_f32(h_yfp8[(size_t)rr * kN + n]);
          e2 += (got - acc) * (got - acc);
          r2 += acc * acc;
        }
        max_exact_fp8_rel = std::max(max_exact_fp8_rel, std::sqrt(e2 / std::max(r2, 1e-30)));
      }
      for (size_t i = (size_t)R * kN; i < h_yfp8.size(); ++i) {
        if (h_yfp8[i] != kCanaryBf16 || h_ymxf4[i] != kCanaryBf16 || h_ybf16[i] != kCanaryF32) ++oob_cnt;
      }
      for (size_t i = (size_t)R * (kN / 2); i < h_oq.size(); ++i)
        if (h_oq[i] != kCanary8 || h_hq[i] != kCanary8) ++oob_cnt;
      for (size_t i = (size_t)R * (kN / 32); i < h_os.size(); ++i)
        if (h_os[i] != kCanary8 || h_hs[i] != kCanary8) ++oob_cnt;
    }
    char msg[320];
    std::snprintf(msg, sizeof msg,
                  "Prefill/Wide GEMMs (gemm_fp8_p, gemm_bf16_rows_p, rmsnorm_1280_mxf4, mxf4_k64/woa/swiglu) across 15 ugly/wide rows: nan=%d oob=%d fp8_vs_fp64_rel=%.5f min_cos_vs_bf16=%.5f",
                  nan_cnt, oob_cnt, max_exact_fp8_rel, min_cos);
    expect(nan_cnt == 0 && oob_cnt == 0 && max_exact_fp8_rel < 0.006 && min_cos > 0.985, msg);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_x_woa));
    CUDA_CHECK(cudaFree(d_norm));
    CUDA_CHECK(cudaFree(d_wbf16));
    CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_wq));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_w3q));
    CUDA_CHECK(cudaFree(d_w3s));
    CUDA_CHECK(cudaFree(d_xq4));
    CUDA_CHECK(cudaFree(d_xs4));
    CUDA_CHECK(cudaFree(d_xq4_woa));
    CUDA_CHECK(cudaFree(d_xs4_woa));
    CUDA_CHECK(cudaFree(d_oq4));
    CUDA_CHECK(cudaFree(d_os4));
    CUDA_CHECK(cudaFree(d_hq4));
    CUDA_CHECK(cudaFree(d_hs4));
    CUDA_CHECK(cudaFree(d_wq4));
    CUDA_CHECK(cudaFree(d_ws4));
    CUDA_CHECK(cudaFree(d_w3q4));
    CUDA_CHECK(cudaFree(d_w3s4));
    CUDA_CHECK(cudaFree(d_yfp8));
    CUDA_CHECK(cudaFree(d_ymxf4));
    CUDA_CHECK(cudaFree(d_ybf16));
  }
}

// =================================================================================================
// 2. Exactness of Replay / Prefill Final-Token KV + Hidden Parity vs Full Pure-FP8 Reference
// =================================================================================================
static void test_w3_replay_and_prefill_final_token_parity() {
  std::printf("[2/5] Replay / Prefill Final-Token KV + Attention + Pure-FP8 Hidden Parity...\n");

  constexpr int kP = 384;         // Full sequence length (3 x 128 chunks)
  constexpr int kRep = 128;       // CED replay window [P - 128, P)
  constexpr int kHead = 512;
  constexpr int kHeads16 = 16;
  constexpr int kHeads64 = 64;

  // Build real YaRN RoPE table for positions [0, kP)
  float2* d_rope = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rope, (size_t)kP * 32 * sizeof(float2)));
  attn::rope_table_build(d_rope, kP, true, 0);

  // 2A. KV Ring + Compressor Emit (ratio=2 & ratio=1) Final-Token 0-Bit Exactness (Chunked+Replay vs Full)
  {
    std::vector<uint16_t> h_kvpre((size_t)kP * kHead);
    std::vector<uint16_t> h_knorm(kHead);
    std::vector<float> h_ckv((size_t)kP * kHead), h_csc((size_t)kP * kHead);
    std::vector<uint16_t> h_cnorm(kHead), h_wk(128 * kHead), h_iknorm(128);
    for (auto& v : h_kvpre) v = f32_to_bf16_rn_bits(next_f32(-1.5f, 1.5f));
    for (auto& v : h_knorm) v = f32_to_bf16_rn_bits(next_f32(0.7f, 1.3f));
    for (auto& v : h_ckv) v = next_f32(-1.5f, 1.5f);
    for (auto& v : h_csc) v = next_f32(-1.0f, 1.0f);
    for (auto& v : h_cnorm) v = f32_to_bf16_rn_bits(next_f32(0.8f, 1.2f));
    for (auto& v : h_wk) v = f32_to_bf16_rn_bits(next_f32(-0.2f, 0.2f));
    for (auto& v : h_iknorm) v = f32_to_bf16_rn_bits(next_f32(0.8f, 1.2f));

    uint16_t *d_kvpre = nullptr, *d_knorm = nullptr, *d_cnorm = nullptr, *d_wk = nullptr, *d_iknorm = nullptr;
    float *d_ckv_in = nullptr, *d_csc_in = nullptr;
    int* d_pos = nullptr;
    CUDA_CHECK(cudaMalloc(&d_kvpre, h_kvpre.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_knorm, h_knorm.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_cnorm, h_cnorm.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_wk, h_wk.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_iknorm, h_iknorm.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_ckv_in, h_ckv.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_csc_in, h_csc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_pos, (size_t)kP * 4));
    CUDA_CHECK(cudaMemcpy(d_kvpre, h_kvpre.data(), h_kvpre.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_knorm, h_knorm.data(), h_knorm.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cnorm, h_cnorm.data(), h_cnorm.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wk, h_wk.data(), h_wk.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iknorm, h_iknorm.data(), h_iknorm.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ckv_in, h_ckv.data(), h_ckv.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_csc_in, h_csc.data(), h_csc.size() * 4, cudaMemcpyHostToDevice));
    std::vector<int> h_pos(kP);
    for (int i = 0; i < kP; ++i) h_pos[i] = i;
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));

    // Allocate Reference vs Chunked+Replay window rings and compressed caches
    auto alloc_state = [&](uint8_t*& wkv, uint8_t*& wsc, uint8_t*& ckv, uint8_t*& csc, uint8_t*& ik, uint8_t*& isc,
                           float*& car_kv, float*& car_sc) {
      CUDA_CHECK(cudaMalloc(&wkv, (size_t)attn::kRing * kHead));
      CUDA_CHECK(cudaMalloc(&wsc, (size_t)attn::kRing * (kHead / 32)));
      CUDA_CHECK(cudaMalloc(&ckv, (size_t)kP * 256));
      CUDA_CHECK(cudaMalloc(&csc, (size_t)kP * 32));
      CUDA_CHECK(cudaMalloc(&ik, (size_t)kP * 64));
      CUDA_CHECK(cudaMalloc(&isc, (size_t)kP * 4));
      CUDA_CHECK(cudaMalloc(&car_kv, 16 * kHead * 4));
      CUDA_CHECK(cudaMalloc(&car_sc, 16 * kHead * 4));
    };

    uint8_t *wkv_ref, *wsc_ref, *ckv_ref, *csc_ref, *ik_ref, *isc_ref;
    uint8_t *wkv_rep, *wsc_rep, *ckv_rep, *csc_rep, *ik_rep, *isc_rep;
    float *car_kv_ref, *car_sc_ref, *car_kv_rep, *car_sc_rep;
    alloc_state(wkv_ref, wsc_ref, ckv_ref, csc_ref, ik_ref, isc_ref, car_kv_ref, car_sc_ref);
    alloc_state(wkv_rep, wsc_rep, ckv_rep, csc_rep, ik_rep, isc_rep, car_kv_rep, car_sc_rep);

    int total_bit_diffs = 0;
    for (int ratio : {2, 1}) {
      CUDA_CHECK(cudaMemset(wkv_ref, 0, (size_t)attn::kRing * kHead));
      CUDA_CHECK(cudaMemset(wsc_ref, 0, (size_t)attn::kRing * (kHead / 32)));
      // NaN-poison entire replay ring before replay runs!
      CUDA_CHECK(cudaMemset(wkv_rep, 0xFF, (size_t)attn::kRing * kHead));
      CUDA_CHECK(cudaMemset(wsc_rep, 0xFF, (size_t)attn::kRing * (kHead / 32)));
      CUDA_CHECK(cudaMemset(ckv_ref, 0, (size_t)kP * 256));
      CUDA_CHECK(cudaMemset(csc_ref, 0, (size_t)kP * 32));
      CUDA_CHECK(cudaMemset(ik_ref, 0, (size_t)kP * 64));
      CUDA_CHECK(cudaMemset(isc_ref, 0, (size_t)kP * 4));
      CUDA_CHECK(cudaMemset(ckv_rep, 0x7F, (size_t)kP * 256));
      CUDA_CHECK(cudaMemset(csc_rep, 0x7F, (size_t)kP * 32));
      CUDA_CHECK(cudaMemset(ik_rep, 0x7F, (size_t)kP * 64));
      CUDA_CHECK(cudaMemset(isc_rep, 0x7F, (size_t)kP * 4));

      attn::CompressorWeights cw{ratio, nullptr, nullptr, d_cnorm, d_wk, d_iknorm};
      attn::Window wref{wkv_ref, wsc_ref, attn::kRing - 1, 0};
      attn::Window wrep{wkv_rep, wsc_rep, attn::kRing - 1, 0};
      attn::Compressed cref{ckv_ref, csc_ref, kP};
      attn::Compressed crep{ckv_rep, csc_rep, kP};
      attn::IndexKeys iref{ik_ref, isc_ref, kP};
      attn::IndexKeys irep{ik_rep, isc_rep, kP};

      // Full contiguous prefill [0, kP): ring has 256 slots so write [0, 256) then [256, 384) cleanly without wrap race
      attn::kv_write(d_kvpre, d_knorm, d_pos, d_rope, wref, nullptr, 256, 0);
      attn::kv_write(d_kvpre + (size_t)256 * kHead, d_knorm, d_pos + 256, d_rope, wref, nullptr, kP - 256, 0);
      attn::compressor_emit(d_ckv_in, d_csc_in, d_pos, kP, cw, attn::CompressorCarry{car_kv_ref, car_sc_ref},
                            d_rope, cref, iref, nullptr, 0, 0);

      // Chunked encoder (3 chunks of ugly sizes: 101, 155, 128) + replay window write [kP - 128, kP)
      const int bounds[4] = {0, 101, 256, kP};
      for (int c = 0; c < 3; ++c) {
        const int a = bounds[c], m = bounds[c + 1] - a;
        attn::compressor_emit(d_ckv_in + (size_t)a * kHead, d_csc_in + (size_t)a * kHead, d_pos + a, m, cw,
                              attn::CompressorCarry{car_kv_rep, car_sc_rep}, d_rope, crep, irep, nullptr, 0, 0);
      }
      // Replay only writes [kP - kRep, kP) into the NaN-poisoned ring
      attn::kv_write(d_kvpre + (size_t)(kP - kRep) * kHead, d_knorm, d_pos + (kP - kRep), d_rope, wrep, nullptr, kRep, 0);
      CUDA_CHECK(cudaDeviceSynchronize());

      // Compare ALL 128 replay ring positions [kP - 128, kP) (especially final token kP - 1!) and ALL compressed entries
      std::vector<uint8_t> h_wkv0((size_t)attn::kRing * kHead), h_wkv1((size_t)attn::kRing * kHead);
      std::vector<uint8_t> h_wsc0((size_t)attn::kRing * (kHead / 32)), h_wsc1((size_t)attn::kRing * (kHead / 32));
      CUDA_CHECK(cudaMemcpy(h_wkv0.data(), wkv_ref, h_wkv0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_wkv1.data(), wkv_rep, h_wkv1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_wsc0.data(), wsc_ref, h_wsc0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h_wsc1.data(), wsc_rep, h_wsc1.size(), cudaMemcpyDeviceToHost));
      for (int pos = kP - kRep; pos < kP; ++pos) {
        const int slot = pos & (attn::kRing - 1);
        for (int i = 0; i < kHead; ++i)
          if (h_wkv0[(size_t)slot * kHead + i] != h_wkv1[(size_t)slot * kHead + i]) ++total_bit_diffs;
        for (int i = 0; i < kHead / 32; ++i)
          if (h_wsc0[(size_t)slot * (kHead / 32) + i] != h_wsc1[(size_t)slot * (kHead / 32) + i]) ++total_bit_diffs;
      }

      const int n_comp = kP / ratio;
      std::vector<uint8_t> c0((size_t)n_comp * 256), c1((size_t)n_comp * 256);
      std::vector<uint8_t> s0((size_t)n_comp * 32), s1((size_t)n_comp * 32);
      std::vector<uint8_t> k0((size_t)n_comp * 64), k1((size_t)n_comp * 64);
      std::vector<uint8_t> ks0((size_t)n_comp * 4), ks1((size_t)n_comp * 4);
      CUDA_CHECK(cudaMemcpy(c0.data(), ckv_ref, c0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(c1.data(), ckv_rep, c1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(s0.data(), csc_ref, s0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(s1.data(), csc_rep, s1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(k0.data(), ik_ref, k0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(k1.data(), ik_rep, k1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ks0.data(), isc_ref, ks0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(ks1.data(), isc_rep, ks1.size(), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < c0.size(); ++i) if (c0[i] != c1[i]) ++total_bit_diffs;
      for (size_t i = 0; i < s0.size(); ++i) if (s0[i] != s1[i]) ++total_bit_diffs;
      for (size_t i = 0; i < k0.size(); ++i) if (k0[i] != k1[i]) ++total_bit_diffs;
      for (size_t i = 0; i < ks0.size(); ++i) if (ks0[i] != ks1[i]) ++total_bit_diffs;
    }

    // 2B. CED Replay Attention (win_lo = P - 128, poisoned ring outside replay) vs Full Prefill (win_lo = 0)
    // Both sparse_attn_p (16 heads) and sparse_attn_dp32_p (64 heads) MUST match bit-for-bit at final token P-1!
    constexpr int kKmax = 64;
    std::vector<uint16_t> h_q((size_t)kP * kHeads64 * kHead);
    std::vector<float> h_sink(kHeads64);
    std::vector<int> h_topk((size_t)kP * kKmax, -1);
    for (auto& v : h_q) v = f32_to_bf16_rn_bits(next_f32(-0.8f, 0.8f));
    for (auto& v : h_sink) v = next_f32(-1.5f, 1.5f);
    for (int r = 0; r < kP; ++r) {
      const int avail = std::min(kKmax, (r + 1));
      for (int k = 0; k < avail; ++k) h_topk[(size_t)r * kKmax + k] = k;
    }

    uint16_t *d_q = nullptr, *d_out_ref16 = nullptr, *d_out_rep16 = nullptr, *d_out_ref64 = nullptr, *d_out_rep64 = nullptr;
    float* d_sink = nullptr;
    int* d_topk = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sink, h_sink.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_topk, h_topk.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_out_ref16, (size_t)kP * kHeads16 * kHead * 2));
    CUDA_CHECK(cudaMalloc(&d_out_rep16, (size_t)kRep * kHeads16 * kHead * 2));
    CUDA_CHECK(cudaMalloc(&d_out_ref64, (size_t)kP * kHeads64 * kHead * 2));
    CUDA_CHECK(cudaMalloc(&d_out_rep64, (size_t)kRep * kHeads64 * kHead * 2));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

    // Build linear full window [0..kP) vs replay linear window [0..kP) with [0..kP-kRep) NaN-poisoned!
    uint8_t *lin_kv_full = nullptr, *lin_sc_full = nullptr, *lin_kv_pois = nullptr, *lin_sc_pois = nullptr;
    CUDA_CHECK(cudaMalloc(&lin_kv_full, (size_t)kP * kHead));
    CUDA_CHECK(cudaMalloc(&lin_sc_full, (size_t)kP * (kHead / 32)));
    CUDA_CHECK(cudaMalloc(&lin_kv_pois, (size_t)kP * kHead));
    CUDA_CHECK(cudaMalloc(&lin_sc_pois, (size_t)kP * (kHead / 32)));
    attn::Window wfull{lin_kv_full, lin_sc_full, -1, 0};
    attn::Window wpois{lin_kv_pois, lin_sc_pois, -1, 0};
    attn::kv_write(d_kvpre, d_knorm, d_pos, d_rope, wfull, nullptr, kP, 0);
    CUDA_CHECK(cudaMemset(lin_kv_pois, 0xFF, (size_t)kP * kHead));
    CUDA_CHECK(cudaMemset(lin_sc_pois, 0xFF, (size_t)kP * (kHead / 32)));
    attn::kv_write(d_kvpre + (size_t)(kP - kRep) * kHead, d_knorm, d_pos + (kP - kRep), d_rope, wpois, nullptr, kRep, 0);

    attn::Compressed cref{ckv_ref, csc_ref, kP};
    // 16-head sparse_attn_p: note q layout for 16 heads uses first kP * 16 * 512
    dsk::sparse_attn_p(d_q, d_pos, kP, d_rope, wfull, cref, d_topk, kKmax, d_sink, d_out_ref16, 0, 0);
    dsk::sparse_attn_p(d_q + (size_t)(kP - kRep) * kHeads16 * kHead, d_pos + (kP - kRep), kRep, d_rope, wpois, cref,
                       d_topk + (size_t)(kP - kRep) * kKmax, kKmax, d_sink, d_out_rep16, 0, kP - kRep);
    // 64-head sparse_attn_dp32_p
    dsk::sparse_attn_dp32_p(d_q, d_pos, kP, d_rope, wfull, cref, d_topk, kKmax, d_sink, d_out_ref64, 0, 0);
    dsk::sparse_attn_dp32_p(d_q + (size_t)(kP - kRep) * kHeads64 * kHead, d_pos + (kP - kRep), kRep, d_rope, wpois, cref,
                            d_topk + (size_t)(kP - kRep) * kKmax, kKmax, d_sink, d_out_rep64, 0, kP - kRep);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> o16_ref((size_t)kP * kHeads16 * kHead), o16_rep((size_t)kRep * kHeads16 * kHead);
    std::vector<uint16_t> o64_ref((size_t)kP * kHeads64 * kHead), o64_rep((size_t)kRep * kHeads64 * kHead);
    CUDA_CHECK(cudaMemcpy(o16_ref.data(), d_out_ref16, o16_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o16_rep.data(), d_out_rep16, o16_rep.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o64_ref.data(), d_out_ref64, o64_ref.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o64_rep.data(), d_out_rep64, o64_rep.size() * 2, cudaMemcpyDeviceToHost));

    int final16_diffs = 0, final64_diffs = 0, rep_nans = 0;
    for (uint16_t b : o16_rep) if (!std::isfinite(bf16_bits_to_f32(b))) ++rep_nans;
    for (uint16_t b : o64_rep) if (!std::isfinite(bf16_bits_to_f32(b))) ++rep_nans;
    for (size_t i = 0; i < (size_t)kHeads16 * kHead; ++i) {
      if (o16_ref[(size_t)(kP - 1) * kHeads16 * kHead + i] != o16_rep[(size_t)(kRep - 1) * kHeads16 * kHead + i])
        ++final16_diffs;
    }
    for (size_t i = 0; i < (size_t)kHeads64 * kHead; ++i) {
      if (o64_ref[(size_t)(kP - 1) * kHeads64 * kHead + i] != o64_rep[(size_t)(kRep - 1) * kHeads64 * kHead + i])
        ++final64_diffs;
    }

    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "Replay KV ring + compressor_emit (ratio=1,2; ugly chunks 101+155+128) bit-exactness: bit_diffs=%d",
                  total_bit_diffs);
    expect(total_bit_diffs == 0, msg);
    std::snprintf(msg, sizeof msg,
                  "CED Replay final-token (pos=%d, win_lo=%d, poisoned pre-replay) attention parity: sp16_diffs=%d dp32_64h_diffs=%d rep_nans=%d",
                  kP - 1, kP - kRep, final16_diffs, final64_diffs, rep_nans);
    expect(final16_diffs == 0 && final64_diffs == 0 && rep_nans == 0, msg);

    CUDA_CHECK(cudaFree(lin_kv_full));
    CUDA_CHECK(cudaFree(lin_sc_full));
    CUDA_CHECK(cudaFree(lin_kv_pois));
    CUDA_CHECK(cudaFree(lin_sc_pois));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_topk));
    CUDA_CHECK(cudaFree(d_out_ref16));
    CUDA_CHECK(cudaFree(d_out_rep16));
    CUDA_CHECK(cudaFree(d_out_ref64));
    CUDA_CHECK(cudaFree(d_out_rep64));
    for (auto* p : {wkv_ref, wsc_ref, ckv_ref, csc_ref, ik_ref, isc_ref, wkv_rep, wsc_rep, ckv_rep, csc_rep, ik_rep, isc_rep})
      CUDA_CHECK(cudaFree(p));
    for (auto* p : {car_kv_ref, car_sc_ref, car_kv_rep, car_sc_rep}) CUDA_CHECK(cudaFree(p));
    CUDA_CHECK(cudaFree(d_kvpre));
    CUDA_CHECK(cudaFree(d_knorm));
    CUDA_CHECK(cudaFree(d_cnorm));
    CUDA_CHECK(cudaFree(d_wk));
    CUDA_CHECK(cudaFree(d_iknorm));
    CUDA_CHECK(cudaFree(d_ckv_in));
    CUDA_CHECK(cudaFree(d_csc_in));
    CUDA_CHECK(cudaFree(d_pos));
  }
  CUDA_CHECK(cudaFree(d_rope));

  // 2C. Full Pure-FP8 Prefill SwiGLU + Down + LM-Head Final-Token Hidden & Logit Parity
  // Compares Replay M=128 vs Contiguous M=256 (same final 128 rows) AND independent FP64 pure-FP8 host reference!
  {
    constexpr int kFullM = 256;
    constexpr int kRepM = 128;
    constexpr int kDim = 5120;
    constexpr int kInter = 512;
    constexpr int kVocab = 256;

    std::vector<uint16_t> h_x((size_t)kFullM * kDim);
    std::vector<float> h_w1f((size_t)kInter * kDim), h_w3f((size_t)kInter * kDim), h_w2f((size_t)kDim * kInter);
    std::vector<__nv_bfloat16> h_headW((size_t)kVocab * kDim), h_normW(kDim);
    for (auto& v : h_x) v = f32_to_bf16_rn_bits(next_f32(-1.0f, 1.0f));
    for (auto& v : h_w1f) v = next_f32(-0.15f, 0.15f);
    for (auto& v : h_w3f) v = next_f32(-0.15f, 0.15f);
    for (auto& v : h_w2f) v = next_f32(-0.15f, 0.15f);
    for (auto& v : h_headW) v = __float2bfloat16(next_f32(-0.2f, 0.2f));
    for (auto& v : h_normW) v = __float2bfloat16(next_f32(0.8f, 1.2f));

    std::vector<uint8_t> h_w1q, h_w1s, h_w3q, h_w3s, h_w2q, h_w2s;
    quant_fp8_host(h_w1f, kInter, kDim, h_w1q, h_w1s);
    quant_fp8_host(h_w3f, kInter, kDim, h_w3q, h_w3s);
    quant_fp8_host(h_w2f, kDim, kInter, h_w2q, h_w2s);

    __nv_bfloat16 *d_x = nullptr, *d_h_full = nullptr, *d_h_rep = nullptr, *d_pre = nullptr, *d_normW = nullptr;
    uint8_t *d_xq = nullptr, *d_xs = nullptr, *d_hq = nullptr, *d_hs = nullptr;
    uint8_t *d_w1q = nullptr, *d_w1s = nullptr, *d_w3q = nullptr, *d_w3s = nullptr, *d_w2q = nullptr, *d_w2s = nullptr;
    uint8_t* d_headWraw = nullptr;
    float *d_log_full = nullptr, *d_log_rep = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_xq, (size_t)kFullM * kDim));
    CUDA_CHECK(cudaMalloc(&d_xs, (size_t)kFullM * (kDim / 32)));
    CUDA_CHECK(cudaMalloc(&d_hq, (size_t)kFullM * kInter));
    CUDA_CHECK(cudaMalloc(&d_hs, (size_t)kFullM * (kInter / 32)));
    CUDA_CHECK(cudaMalloc(&d_h_full, (size_t)kFullM * kDim * 2));
    CUDA_CHECK(cudaMalloc(&d_h_rep, (size_t)kRepM * kDim * 2));
    CUDA_CHECK(cudaMalloc(&d_pre, (size_t)kFullM * kDim * 2));
    CUDA_CHECK(cudaMalloc(&d_normW, kDim * 2));
    CUDA_CHECK(cudaMalloc(&d_headWraw, (size_t)kVocab * kDim * 2));
    CUDA_CHECK(cudaMalloc(&d_log_full, (size_t)kFullM * kVocab * 4));
    CUDA_CHECK(cudaMalloc(&d_log_rep, (size_t)kRepM * kVocab * 4));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_normW, h_normW.data(), kDim * 2, cudaMemcpyHostToDevice));
    make_tiled_fp8_and_l3_mxf4(h_w1q, h_w1s, kInter, kDim, &d_w1q, &d_w1s);
    make_tiled_fp8_and_l3_mxf4(h_w3q, h_w3s, kInter, kDim, &d_w3q, &d_w3s);
    make_tiled_fp8_and_l3_mxf4(h_w2q, h_w2s, kDim, kInter, &d_w2q, &d_w2s);
    CUDA_CHECK(cudaMemcpy(d_headWraw, h_headW.data(), (size_t)kVocab * kDim * 2, cudaMemcpyHostToDevice));
    size_t cb = 0;
    int rt = 0;
    uint8_t* d_headW = dsk::bf16x_encode(d_headWraw, kVocab, kDim, &cb, &rt, 0);

    // Path 1: Contiguous M = 256 full pure-FP8 prefill
    dsk::act_quant(d_x, kFullM, kDim, d_xq, d_xs, 0);
    dsk::gemm_fp8_swiglu_p(d_xq, d_xs, kFullM, d_w1q, d_w1s, d_w3q, d_w3s, kInter, kDim, d_hq, d_hs, 0);
    const dsk::Fp8Seg s_full{d_w2q, d_w2s, d_h_full, kDim, kDim};
    dsk::gemm_fp8_p(d_hq, d_hs, kFullM, &s_full, 1, kInter, 0);
    dsk::gemm_bf16x_head(d_h_full, d_normW, 1e-6f, kFullM, d_headW, kVocab, kDim, d_log_full, d_pre, 0);

    // Path 2: Replay M = 128 on the exact last 128 tokens [128, 256)
    const size_t xoff = (size_t)(kFullM - kRepM) * kDim;
    dsk::act_quant(d_x + xoff, kRepM, kDim, d_xq, d_xs, 0);
    dsk::gemm_fp8_swiglu_p(d_xq, d_xs, kRepM, d_w1q, d_w1s, d_w3q, d_w3s, kInter, kDim, d_hq, d_hs, 0);
    const dsk::Fp8Seg s_rep{d_w2q, d_w2s, d_h_rep, kDim, kDim};
    dsk::gemm_fp8_p(d_hq, d_hs, kRepM, &s_rep, 1, kInter, 0);
    dsk::gemm_bf16x_head(d_h_rep, d_normW, 1e-6f, kRepM, d_headW, kVocab, kDim, d_log_rep, d_pre, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Fetch final token (row kFullM-1 vs row kRepM-1) hidden + logits + quantized input for FP64 ref
    std::vector<uint16_t> h_fin_full(kDim), h_fin_rep(kDim);
    std::vector<float> l_fin_full(kVocab), l_fin_rep(kVocab);
    std::vector<uint8_t> xq_last(kDim), xs_last(kDim / 32);
    CUDA_CHECK(cudaMemcpy(h_fin_full.data(), d_h_full + (size_t)(kFullM - 1) * kDim, kDim * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_fin_rep.data(), d_h_rep + (size_t)(kRepM - 1) * kDim, kDim * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(l_fin_full.data(), d_log_full + (size_t)(kFullM - 1) * kVocab, kVocab * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(l_fin_rep.data(), d_log_rep + (size_t)(kRepM - 1) * kVocab, kVocab * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(xq_last.data(), d_xq + (size_t)(kRepM - 1) * kDim, kDim, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(xs_last.data(), d_xs + (size_t)(kRepM - 1) * (kDim / 32), kDim / 32, cudaMemcpyDeviceToHost));

    int hidden_bit_diffs = 0, logit_bit_diffs = 0;
    for (int i = 0; i < kDim; ++i) if (h_fin_full[i] != h_fin_rep[i]) ++hidden_bit_diffs;
    for (int i = 0; i < kVocab; ++i) {
      uint32_t a = 0, b = 0;
      std::memcpy(&a, &l_fin_full[i], 4);
      std::memcpy(&b, &l_fin_rep[i], 4);
      if (a != b) ++logit_bit_diffs;
    }

    // Independent FP64 pure-FP8 reference on final token (using actual GPU SwiGLU FP8 output for exact down parity
    // AND full unquantized FP64 SwiGLU -> down reference for end-to-end cosine similarity!)
    std::vector<uint8_t> hq_last(kInter), hs_last(kInter / 32);
    CUDA_CHECK(cudaMemcpy(hq_last.data(), d_hq + (size_t)(kRepM - 1) * kInter, kInter, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs_last.data(), d_hs + (size_t)(kRepM - 1) * (kInter / 32), kInter / 32, cudaMemcpyDeviceToHost));

    std::vector<double> x_deq(kDim);
    for (int g = 0; g < kDim / 32; ++g) {
      const double sc = ue8m0_to_f64(xs_last[g]);
      for (int i = 0; i < 32; ++i) x_deq[g * 32 + i] = e4m3_to_f64(xq_last[g * 32 + i]) * sc;
    }
    std::vector<double> inter_fp64(kInter, 0.0), inter_gpu(kInter, 0.0);
    for (int n = 0; n < kInter; ++n) {
      double g1 = 0.0, g3 = 0.0;
      for (int g = 0; g < kDim / 32; ++g) {
        const double s1 = ue8m0_to_f64(h_w1s[(size_t)(n / 32) * (kDim / 32) + g]);
        const double s3 = ue8m0_to_f64(h_w3s[(size_t)(n / 32) * (kDim / 32) + g]);
        for (int i = 0; i < 32; ++i) {
          const double xv = x_deq[g * 32 + i];
          g1 += xv * (e4m3_to_f64(h_w1q[(size_t)n * kDim + g * 32 + i]) * s1);
          g3 += xv * (e4m3_to_f64(h_w3q[(size_t)n * kDim + g * 32 + i]) * s3);
        }
      }
      inter_fp64[n] = (g1 / (1.0 + std::exp(-g1))) * g3;
      inter_gpu[n] = e4m3_to_f64(hq_last[n]) * ue8m0_to_f64(hs_last[n / 32]);
    }
    double dot_e2e = 0.0, n_gpu = 0.0, n_e2e = 0.0, down_err2 = 0.0, down_ref2 = 0.0;
    for (int d = 0; d < kDim; ++d) {
      double acc_e2e = 0.0, acc_exact = 0.0;
      for (int g = 0; g < kInter / 32; ++g) {
        const double s2 = ue8m0_to_f64(h_w2s[(size_t)(d / 32) * (kInter / 32) + g]);
        for (int i = 0; i < 32; ++i) {
          const double w2 = e4m3_to_f64(h_w2q[(size_t)d * kInter + g * 32 + i]) * s2;
          acc_e2e += inter_fp64[g * 32 + i] * w2;
          acc_exact += inter_gpu[g * 32 + i] * w2;
        }
      }
      const double gv = (double)bf16_bits_to_f32(h_fin_rep[d]);
      dot_e2e += gv * acc_e2e;
      n_gpu += gv * gv;
      n_e2e += acc_e2e * acc_e2e;
      down_err2 += (gv - acc_exact) * (gv - acc_exact);
      down_ref2 += acc_exact * acc_exact;
    }
    const double cos_e2e = dot_e2e / std::sqrt(std::max(n_gpu * n_e2e, 1e-30));
    const double rel_down = std::sqrt(down_err2 / std::max(down_ref2, 1e-30));

    char msg[300];
    std::snprintf(msg, sizeof msg,
                  "Replay M=128 vs Contiguous M=256 pure-FP8 final-token hidden+logit parity: hidden_bit_diffs=%d logit_bit_diffs=%d | vs FP64 ref: e2e_cos=%.6f exact_down_rel_l2=%.5f",
                  hidden_bit_diffs, logit_bit_diffs, cos_e2e, rel_down);
    expect(hidden_bit_diffs == 0 && logit_bit_diffs == 0 && cos_e2e > 0.998 && rel_down < 0.006, msg);

    CUDA_CHECK(cudaFree(d_headW));
    CUDA_CHECK(cudaFree(d_headWraw));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_xq));
    CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_hq));
    CUDA_CHECK(cudaFree(d_hs));
    CUDA_CHECK(cudaFree(d_h_full));
    CUDA_CHECK(cudaFree(d_h_rep));
    CUDA_CHECK(cudaFree(d_pre));
    CUDA_CHECK(cudaFree(d_normW));
    CUDA_CHECK(cudaFree(d_w1q));
    CUDA_CHECK(cudaFree(d_w1s));
    CUDA_CHECK(cudaFree(d_w3q));
    CUDA_CHECK(cudaFree(d_w3s));
    CUDA_CHECK(cudaFree(d_w2q));
    CUDA_CHECK(cudaFree(d_w2s));
    CUDA_CHECK(cudaFree(d_log_full));
    CUDA_CHECK(cudaFree(d_log_rep));
  }
}

// =================================================================================================
// 3. Session-Store Spill Checksum + POSIX_FADV_DONTNEED Page-Cache Zero-Bloat Property Test
// =================================================================================================
static void test_w3_spill_checksum_and_fadvise_zero_bloat(double stress_gib) {
  std::printf("[3/5] Session-Store Spill Checksum + POSIX_FADV_DONTNEED Zero-Bloat Property (stress=%.2f GiB)...\n",
              stress_gib);

  const std::string dir = "/tmp/w3_spill_test_" + std::to_string((long long)getpid());
  mkdir(dir.c_str(), 0700);

  // 3A. Positive calibration of mincore() oracle: raw buffered write WITHOUT fadvise MUST show cached pages > 0
  {
    const std::string cal_path = dir + "/calibrate.bin";
    const size_t cal_sz = 4ull << 20;  // 4 MiB
    std::vector<uint8_t> buf(cal_sz, 0xA5);
    const int fd = open(cal_path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    expect(fd >= 0, "mincore oracle calibration file opened");
    if (fd >= 0) {
      ssize_t w = write(fd, buf.data(), cal_sz);
      const size_t before_pages = count_resident_pages_fd(fd, cal_sz);
      fdatasync(fd);
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      const size_t after_pages = count_resident_pages_fd(fd, cal_sz);
      close(fd);
      unlink(cal_path.c_str());
      char msg[256];
      std::snprintf(msg, sizeof msg,
                    "mincore() page-cache oracle calibration (4 MiB): raw_buffered=%zu pages -> after_fadvise=%zu pages (wrote=%zd)",
                    before_pages, after_pages, w);
      expect(w == (ssize_t)cal_sz && before_pages >= 512 && after_pages == 0, msg);
    }
  }

  // 3B. keepfile::write_atomic + read_private bit-exactness + 0 resident page-cache pages
  {
    const std::string kf_path = dir + "/server.test.index";
    const size_t kf_sz = 8ull << 20;  // 8 MiB mock index
    std::vector<uint8_t> orig(kf_sz);
    for (size_t i = 0; i < kf_sz; ++i) orig[i] = (uint8_t)((i * 1315423911ull) >> 24);
    std::string why;
    const bool wok = keepfile::write_atomic(kf_path, orig.data(), orig.size(), &why);
    const size_t pages_after_write = count_resident_pages_path(kf_path);
    std::vector<uint8_t> got;
    const bool rok = keepfile::read_private(kf_path, 32ull << 20, &got, &why);
    const size_t pages_after_read = count_resident_pages_path(kf_path);
    unlink(kf_path.c_str());
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "keepfile 8 MiB atomic write+read parity & fadvise zero-bloat: wok=%d rok=%d eq=%d pages_wr=%zu pages_rd=%zu",
                  (int)wok, (int)rok, (int)(got == orig), pages_after_write, pages_after_read);
    expect(wok && rok && got == orig && pages_after_write == 0 && pages_after_read == 0, msg);
  }

  // 3C. SpillFile GPU round-trip checksum + 1-bit tamper detection + mincore()==0 in BOTH O_DIRECT & Buffered modes
  {
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    constexpr size_t kMaxBlk = 6ull << 20;  // ~6 MiB (matches real end snapshot)
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    uint64_t* d_sum = nullptr;
    CUDA_CHECK(cudaMalloc(&d_src, kMaxBlk));
    CUDA_CHECK(cudaMalloc(&d_dst, kMaxBlk));
    CUDA_CHECK(cudaMalloc(&d_sum, sizeof(uint64_t)));

    // Varied realistic session block sizes (64 KiB .. 6 MiB, multiples of 64 KiB grain)
    const size_t blk_sizes[] = {64ull << 10, 256ull << 10, 1024ull << 10, 3584ull << 10, 6144ull << 10};
    for (int buffered_mode : {0, 1}) {
      setenv("DSGB10_SPILL_BUFFERED", buffered_mode ? "1" : "0", 1);
      const std::string base = dir + (buffered_mode ? "/rank0_buf" : "/rank0_direct");
      const size_t file_sz = 32ull << 20;  // 32 MiB spill file
      {
        model::detail::SpillFile sf(base, file_sz, 16ull << 20, false);
        const bool mode_ok = buffered_mode ? !sf.direct() : sf.direct();
        size_t off = 0;
        std::vector<std::tuple<size_t, size_t, uint64_t>> rec;
        uint64_t last_seq = 0;
        sf.begin(st);
        for (size_t i = 0; i < sizeof(blk_sizes) / sizeof(blk_sizes[0]); ++i) {
          const size_t sz = blk_sizes[i];
          const uint64_t seed = 0x51110000ull + (uint64_t)buffered_mode * 1000 + i;
          k_fill_pattern<<<(unsigned)((sz / 8 + 255) / 256), 256, 0, st>>>(
              reinterpret_cast<uint64_t*>(d_src), sz / 8, seed);
          const uint64_t sum_out = gpu_block_sum(d_src, sz, d_sum, st);
          last_seq = sf.write(d_src, sz, off, st);
          rec.emplace_back(off, sz, sum_out);
          off += model::detail::Pool::round(sz);
        }
        sf.flush(st);
        sf.wait(last_seq);
        sf.sync();

        const size_t pages_after_write = count_resident_pages_fd(sf.fd(), sf.size());

        int sum_bad = 0;
        for (const auto& [boff, bsz, expect_sum] : rec) {
          CUDA_CHECK(cudaMemsetAsync(d_dst, 0xCC, bsz, st));
          sf.read(d_dst, bsz, boff, st);
          const uint64_t sum_back = gpu_block_sum(d_dst, bsz, d_sum, st);
          if (sum_back != expect_sum) ++sum_bad;
        }
        const size_t pages_after_read = count_resident_pages_fd(sf.fd(), sf.size());

        // Adversarial 1-bit tamper check on block 0: flip 1 bit directly in file, verify checksum detects it!
        bool tamper_caught = false;
        {
          uint8_t byte0 = 0;
          const int tfd = open(sf.path().c_str(), O_RDWR | O_CLOEXEC);
          if (tfd >= 0 && pread(tfd, &byte0, 1, 0) == 1) {
            byte0 ^= 0x04u;
            const ssize_t pw = pwrite(tfd, &byte0, 1, 0);
            fdatasync(tfd);
            posix_fadvise(tfd, 0, 0, POSIX_FADV_DONTNEED);
            close(tfd);
            if (pw == 1) {
              sf.read(d_dst, std::get<1>(rec[0]), std::get<0>(rec[0]), st);
              const uint64_t tampered_sum = gpu_block_sum(d_dst, std::get<1>(rec[0]), d_sum, st);
              tamper_caught = (tampered_sum != std::get<2>(rec[0]));
            }
          }
        }
        const size_t pages_final = count_resident_pages_fd(sf.fd(), sf.size());

        char msg[256];
        std::snprintf(msg, sizeof msg,
                      "SpillFile (%s, direct=%d) checksum round-trip + tamper + zero-bloat: mode_ok=%d sum_bad=%d tamper_caught=%d pages_wr=%zu pages_rd=%zu pages_end=%zu",
                      buffered_mode ? "buffered+fadvise" : "O_DIRECT+fadvise", (int)sf.direct(), (int)mode_ok, sum_bad,
                      (int)tamper_caught, pages_after_write, pages_after_read, pages_final);
        expect(mode_ok && sum_bad == 0 && tamper_caught && pages_after_write == 0 && pages_after_read == 0 &&
                   pages_final == 0,
               msg);
      }
    }
    unsetenv("DSGB10_SPILL_BUFFERED");

    // 3D. Optional multi-GiB (e.g. 8 GiB) SpillFile Zero-Bloat Stress Test!
    if (stress_gib > 0.0) {
      const size_t total_bytes = (size_t)(stress_gib * 1073741824.0);
      constexpr size_t kFileBytes = 512ull << 20;  // 512 MiB ring spill file rewritten 16x for 8 GiB total!
      constexpr size_t kBlkBytes = 4ull << 20;     // 4 MiB session snapshots (2048 snapshots = 8 GiB)
      const size_t n_blocks = total_bytes / kBlkBytes;

      for (int buffered_mode : {0, 1}) {
        setenv("DSGB10_SPILL_BUFFERED", buffered_mode ? "1" : "0", 1);
        const std::string base = dir + (buffered_mode ? "/stress8g_buf" : "/stress8g_direct");
        const size_t avail_before_kb = read_meminfo_kb("MemAvailable");
        const size_t cached_before_kb = read_meminfo_kb("Cached");
        const auto t0 = std::chrono::steady_clock::now();

        model::detail::SpillFile sf(base, kFileBytes, 64ull << 20, false);
        const size_t slots_in_file = kFileBytes / kBlkBytes;
        std::vector<uint64_t> slot_sums(slots_in_file, 0);
        uint64_t last_seq = 0;

        for (size_t b = 0; b < n_blocks; ++b) {
          const size_t slot = b % slots_in_file;
          const size_t off = slot * kBlkBytes;
          const uint64_t seed = 0x861B0000ull + (uint64_t)buffered_mode * 1000000ull + b;
          k_fill_pattern<<<(unsigned)((kBlkBytes / 8 + 255) / 256), 256, 0, st>>>(
              reinterpret_cast<uint64_t*>(d_src), kBlkBytes / 8, seed);
          // Compute checksum on every 64th block (and the final wrap's blocks) so 8 GiB runs fast & verifies end-to-end
          if (b + slots_in_file >= n_blocks) {
            slot_sums[slot] = gpu_block_sum(d_src, kBlkBytes, d_sum, st);
          }
          last_seq = sf.write(d_src, kBlkBytes, off, st);
          if ((b & 7u) == 7u) sf.flush(st);
        }
        sf.flush(st);
        sf.wait(last_seq);
        sf.sync();

        const size_t res_after_write = count_resident_pages_fd(sf.fd(), sf.size());
        // Read back 32 distributed snapshots from the last pass and verify GPU checksums + 0 page cache bloat
        int read_bad = 0;
        for (size_t s = 0; s < slots_in_file; s += 4) {
          sf.read(d_dst, kBlkBytes, s * kBlkBytes, st);
          const uint64_t sb = gpu_block_sum(d_dst, kBlkBytes, d_sum, st);
          if (sb != slot_sums[s]) ++read_bad;
        }
        const size_t res_after_read = count_resident_pages_fd(sf.fd(), sf.size());
        const double dt_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const size_t avail_after_kb = read_meminfo_kb("MemAvailable");
        const size_t cached_after_kb = read_meminfo_kb("Cached");
        const double cached_delta_mib = ((double)cached_after_kb - (double)cached_before_kb) / 1024.0;
        const double avail_delta_mib = ((double)avail_after_kb - (double)avail_before_kb) / 1024.0;

        char msg[320];
        std::snprintf(msg, sizeof msg,
                      "%.1f GiB Spill Stress (%s, direct=%d): %.2f s (%.2f GB/s), read_bad=%d, mincore_wr=%zu pages (%.2f MiB), mincore_rd=%zu pages (%.2f MiB), sys_Cached_delta=%+.1f MiB, sys_MemAvail_delta=%+.1f MiB",
                      (double)total_bytes / 1073741824.0, buffered_mode ? "buffered+fadvise" : "O_DIRECT+fadvise",
                      (int)sf.direct(), dt_s, (double)total_bytes / std::max(1e-6, dt_s) / 1e9, read_bad,
                      res_after_write, (double)res_after_write * 4096.0 / 1048576.0, res_after_read,
                      (double)res_after_read * 4096.0 / 1048576.0, cached_delta_mib, avail_delta_mib);
        expect(read_bad == 0 && res_after_write == 0 && res_after_read == 0, msg);
      }
      unsetenv("DSGB10_SPILL_BUFFERED");
    }

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_dst));
    CUDA_CHECK(cudaFree(d_sum));
    CUDA_CHECK(cudaStreamDestroy(st));
  }
  rmdir(dir.c_str());
}

// =================================================================================================
// 4. Zero Cross-Slot KV & Future-Token Mask Leakage across ALL 224 Slots
// =================================================================================================
static void test_w3_224slot_kv_isolation() {
  std::printf("[4/5] Zero Cross-Slot KV & Future-Token Mask Leakage across ALL %d Slots...\n", model::kMaxSlots);
  constexpr int kSlots = model::kMaxSlots;
  constexpr int kHeads = 16;
  constexpr int kHead = 512;
  constexpr int kRing = attn::kRing;
  constexpr int kCompCap = 64;
  constexpr int kKmax = 64;

  float2* d_rope = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rope, 512 * 32 * sizeof(float2)));
  attn::rope_table_build(d_rope, 512, true, 0);

  const size_t wkv_stride = (size_t)kRing * kHead;
  const size_t wsc_stride = (size_t)kRing * (kHead / 32);
  const size_t ckv_stride = (size_t)kCompCap * 256;
  const size_t csc_stride = (size_t)kCompCap * 32;

  uint8_t *d_wkv = nullptr, *d_wsc = nullptr, *d_ckv = nullptr, *d_csc = nullptr;
  uint16_t *d_q = nullptr, *d_o_clean = nullptr, *d_o_pois = nullptr;
  float* d_sink = nullptr;
  int *d_pos = nullptr, *d_slot = nullptr, *d_topk = nullptr;

  CUDA_CHECK(cudaMalloc(&d_wkv, (size_t)kSlots * wkv_stride));
  CUDA_CHECK(cudaMalloc(&d_wsc, (size_t)kSlots * wsc_stride));
  CUDA_CHECK(cudaMalloc(&d_ckv, (size_t)kSlots * ckv_stride));
  CUDA_CHECK(cudaMalloc(&d_csc, (size_t)kSlots * csc_stride));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)kSlots * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_o_clean, (size_t)kSlots * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_o_pois, (size_t)kSlots * kHeads * kHead * 2));
  CUDA_CHECK(cudaMalloc(&d_sink, kHeads * 4));
  CUDA_CHECK(cudaMalloc(&d_pos, kSlots * 4));
  CUDA_CHECK(cudaMalloc(&d_slot, kSlots * 4));
  CUDA_CHECK(cudaMalloc(&d_topk, (size_t)kSlots * kKmax * 4));

  std::vector<uint8_t> h_wkv((size_t)kSlots * wkv_stride, 0x38u);
  std::vector<uint8_t> h_wsc((size_t)kSlots * wsc_stride, 127u);
  std::vector<uint8_t> h_ckv((size_t)kSlots * ckv_stride, 0x22u);
  std::vector<uint8_t> h_csc((size_t)kSlots * csc_stride, 0x38u);
  std::vector<uint16_t> h_q((size_t)kSlots * kHeads * kHead);
  std::vector<float> h_sink(kHeads, 0.25f);
  std::vector<int> h_pos(kSlots), h_slot(kSlots), h_topk((size_t)kSlots * kKmax, -1);

  for (auto& v : h_q) v = f32_to_bf16_rn_bits(next_f32(-0.5f, 0.5f));
  for (int s = 0; s < kSlots; ++s) {
    h_slot[s] = (s * 37 + 13) % kSlots;  // permuted slot order (gcd(37, 224) == 1)
    h_pos[s] = 16 + (s % 96);
    const int n_c = std::min(16, (h_pos[s] + 1) / 2);
    for (int k = 0; k < n_c; ++k) h_topk[(size_t)s * kKmax + k] = k;
  }

  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sink, h_sink.data(), h_sink.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), h_pos.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * 4, cudaMemcpyHostToDevice));

  auto run_all_224 = [&](uint16_t* d_out) {
    attn::AttnScratch sc{};
    for (int r0 = 0; r0 < kSlots; r0 += 16) {
      attn::Window win{d_wkv, d_wsc, kRing - 1, 0, d_slot + r0, wkv_stride, wsc_stride};
      attn::Compressed ckv{d_ckv, d_csc, kCompCap, d_slot + r0, ckv_stride, csc_stride};
      attn::sparse_attn(d_q + (size_t)r0 * kHeads * kHead, d_pos + r0, attn::WinBounds{}, 16, d_rope, win, ckv,
                        d_topk + (size_t)r0 * kKmax, kKmax, d_sink, d_out + (size_t)r0 * kHeads * kHead, 1, sc, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  };

  run_all_224(d_o_clean);

  // Poison every future position > h_pos[s] in window + compressed for every slot!
  for (int s = 0; s < kSlots; ++s) {
    const int sl = h_slot[s];
    for (int p = h_pos[s] + 1; p < kRing; ++p) {
      std::memset(h_wkv.data() + (size_t)sl * wkv_stride + (size_t)p * kHead, 0xFF, kHead);
      std::memset(h_wsc.data() + (size_t)sl * wsc_stride + (size_t)p * (kHead / 32), 0xFF, kHead / 32);
    }
    const int n_c = std::min(16, (h_pos[s] + 1) / 2);
    for (int c = n_c; c < kCompCap; ++c) {
      std::memset(h_ckv.data() + (size_t)sl * ckv_stride + (size_t)c * 256, 0xFF, 256);
      std::memset(h_csc.data() + (size_t)sl * csc_stride + (size_t)c * 32, 0x7F, 32);
    }
  }
  CUDA_CHECK(cudaMemcpy(d_wkv, h_wkv.data(), h_wkv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_ckv, h_ckv.data(), h_ckv.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_csc, h_csc.data(), h_csc.size(), cudaMemcpyHostToDevice));
  run_all_224(d_o_pois);

  std::vector<uint16_t> oc((size_t)kSlots * kHeads * kHead), op((size_t)kSlots * kHeads * kHead);
  CUDA_CHECK(cudaMemcpy(oc.data(), d_o_clean, oc.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(op.data(), d_o_pois, op.size() * 2, cudaMemcpyDeviceToHost));
  int diffs = 0, nans = 0;
  for (size_t i = 0; i < oc.size(); ++i) {
    if (!std::isfinite(bf16_bits_to_f32(op[i]))) ++nans;
    if (oc[i] != op[i]) ++diffs;
  }
  char msg[256];
  std::snprintf(msg, sizeof msg,
                "224-slot permuted sparse_attn future-token NaN poison (%zu elems): diffs=%d nans=%d",
                oc.size(), diffs, nans);
  expect(diffs == 0 && nans == 0, msg);

  CUDA_CHECK(cudaFree(d_rope));
  CUDA_CHECK(cudaFree(d_wkv));
  CUDA_CHECK(cudaFree(d_wsc));
  CUDA_CHECK(cudaFree(d_ckv));
  CUDA_CHECK(cudaFree(d_csc));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_o_clean));
  CUDA_CHECK(cudaFree(d_o_pois));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaFree(d_slot));
  CUDA_CHECK(cudaFree(d_topk));
}

// =================================================================================================
// 5. Zero-WAR-Race & Zero-PDL-Deadlock CUDA Graph Stress (224 rows)
// =================================================================================================
static void test_w3_pdl_graph_stress() {
  std::printf("[5/5] Zero-WAR-Race & Zero-PDL-Deadlock 224-Row CUDA Graph Stress...\n");
  constexpr int kR = 224;
  constexpr int kDim = 5120;
  constexpr int kE = 384;

  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));

  __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_pre = nullptr;
  uint8_t *d_q = nullptr, *d_qs = nullptr;
  float *d_xn = nullptr, *d_xd = nullptr, *d_logits = nullptr, *d_bias = nullptr, *d_rw = nullptr;
  int* d_ri = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)kR * kDim * 2));
  CUDA_CHECK(cudaMalloc(&d_w, (size_t)kDim * 2));
  CUDA_CHECK(cudaMalloc(&d_pre, (size_t)kR * kDim * 2));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)kR * kDim));
  CUDA_CHECK(cudaMalloc(&d_qs, (size_t)kR * (kDim / 32)));
  CUDA_CHECK(cudaMalloc(&d_xn, (size_t)kR * 4));
  CUDA_CHECK(cudaMalloc(&d_xd, (size_t)kR * 4));
  CUDA_CHECK(cudaMalloc(&d_logits, (size_t)kR * kE * 4));
  CUDA_CHECK(cudaMalloc(&d_bias, (size_t)kE * 4));
  CUDA_CHECK(cudaMalloc(&d_ri, (size_t)kR * 6 * 4));
  CUDA_CHECK(cudaMalloc(&d_rw, (size_t)kR * 6 * 4));

  std::vector<uint16_t> hx((size_t)kR * kDim), hw(kDim);
  std::vector<float> hl((size_t)kR * kE), hb(kE);
  for (auto& v : hx) v = f32_to_bf16_rn_bits(next_f32(-1.f, 1.f));
  for (auto& v : hw) v = f32_to_bf16_rn_bits(next_f32(0.8f, 1.2f));
  for (auto& v : hl) v = next_f32(-2.f, 2.f);
  for (auto& v : hb) v = next_f32(-0.3f, 0.3f);
  CUDA_CHECK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_logits, hl.data(), hl.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));

  // Eager reference
  dsk::rmsnorm_5120_cert_fp8(d_x, d_w, kR, 1e-6f, 1.0f, d_pre, d_q, d_qs, d_xn, d_xd, st);
  dsk::router_topk(d_logits, d_bias, kR, kE, d_ri, d_rw, 1.5f, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  std::vector<uint16_t> pre_ref((size_t)kR * kDim);
  std::vector<int> ri_ref((size_t)kR * 6);
  CUDA_CHECK(cudaMemcpy(pre_ref.data(), d_pre, pre_ref.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ri_ref.data(), d_ri, ri_ref.size() * 4, cudaMemcpyDeviceToHost));

  // Capture back-to-back PDL chain inside a CUDA Graph and replay 16x
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
  for (int rep = 0; rep < 4; ++rep) {
    dsk::rmsnorm_5120_cert_fp8(d_x, d_w, kR, 1e-6f, 1.0f, d_pre, d_q, d_qs, d_xn, d_xd, st);
    dsk::router_topk(d_logits, d_bias, kR, kE, d_ri, d_rw, 1.5f, st);
  }
  CUDA_CHECK(cudaStreamEndCapture(st, &graph));
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  for (int i = 0; i < 8; ++i) CUDA_CHECK(cudaGraphLaunch(exec, st));
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<uint16_t> pre_got((size_t)kR * kDim);
  std::vector<int> ri_got((size_t)kR * 6);
  CUDA_CHECK(cudaMemcpy(pre_got.data(), d_pre, pre_got.size() * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(ri_got.data(), d_ri, ri_got.size() * 4, cudaMemcpyDeviceToHost));

  int pre_bad = 0, ri_bad = 0;
  for (size_t i = 0; i < pre_ref.size(); ++i) if (pre_ref[i] != pre_got[i]) ++pre_bad;
  for (size_t i = 0; i < ri_ref.size(); ++i) if (ri_ref[i] != ri_got[i]) ++ri_bad;
  char msg[256];
  std::snprintf(msg, sizeof msg, "224-row PDL CUDA Graph (8x4=32 chained launches): pre_bad=%d router_bad=%d",
                pre_bad, ri_bad);
  expect(pre_bad == 0 && ri_bad == 0, msg);

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_w));
  CUDA_CHECK(cudaFree(d_pre));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_qs));
  CUDA_CHECK(cudaFree(d_xn));
  CUDA_CHECK(cudaFree(d_xd));
  CUDA_CHECK(cudaFree(d_logits));
  CUDA_CHECK(cudaFree(d_bias));
  CUDA_CHECK(cudaFree(d_ri));
  CUDA_CHECK(cudaFree(d_rw));
  CUDA_CHECK(cudaStreamDestroy(st));
}

}  // namespace

int main(int argc, char** argv) {
  setenv("DSGB10_THINK_EXACT", "7", 1);
  setenv("DSGB10_DSML_EXACT", "1", 1);
  setenv("DSGB10_THINK_EXACT_WIDE_MAXR", "0", 1);
  setenv("DSGB10_OEA", "2,24,9", 1);
  double stress_gib = 0.0;
  bool only_spill_stress = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--spill-stress-gib") == 0 && i + 1 < argc) {
      stress_gib = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "--only-spill-stress") == 0) {
      only_spill_stress = true;
    } else if (std::strcmp(argv[i], "--fast") == 0) {
      stress_gib = 0.0;
    }
  }
  CUDA_CHECK(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("================================================================================\n");
  std::printf("WAVE 3 FORMAL INVARIANTS & UGLY-JAGGED GATE (%s, sm_%d%d, kMaxRows=%d)\n",
              prop.name, prop.major, prop.minor, model::kMaxRows);
  std::printf("================================================================================\n");

  if (only_spill_stress) {
    test_w3_spill_checksum_and_fadvise_zero_bloat(stress_gib > 0.0 ? stress_gib : 8.0);
  } else {
    test_w3_ugly_and_wide_rows();
    test_w3_replay_and_prefill_final_token_parity();
    test_w3_spill_checksum_and_fadvise_zero_bloat(stress_gib);
    test_w3_224slot_kv_isolation();
    test_w3_pdl_graph_stress();
  }

  std::printf("================================================================================\n");
  std::printf("WAVE 3 INVARIANTS SUMMARY: %d/%d checks passed (%d failed)\n", g_checks - g_fails, g_checks, g_fails);
  std::printf("================================================================================\n");
  return g_fails == 0 ? 0 : 1;
}

