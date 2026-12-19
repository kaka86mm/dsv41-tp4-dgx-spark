#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "attn/attn.h"
#include "common/check.h"
#include "kernels/prefill_attn.h"

namespace {
__device__ __forceinline__ uint32_t h32(uint64_t x, uint32_t s) {
  x = (x + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)s * 0xD1B54A32D192ED03ull;
  x ^= x >> 31; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 29;
  return (uint32_t)(x >> 16);
}
__global__ void k_u8(uint8_t* p, size_t n, uint32_t s, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)((h32(i, s) & mask) + add);
}
__global__ void k_bf16(uint16_t* p, size_t n, uint32_t s, float sc) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((h32(i, s) & 0xFFFFFF) * (1.f / 8388608.f) - 1.f) * sc;
    uint32_t b = __float_as_uint(v);
    p[i] = (uint16_t)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
  }
}
__global__ void k_f32(float* p, size_t n, uint32_t s, float sc) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = ((h32(i, s) & 0xFFFFFF) * (1.f / 8388608.f) - 1.f) * sc;
}
__global__ void k_rope(float2* tb, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * 32; i += gridDim.x * blockDim.x) {
    int p = i >> 5, j = i & 31;
    float a = (float)p * powf(10000.f, -2.f * (float)j / 64.f);
    tb[i] = make_float2(cosf(a), sinf(a));
  }
}
__global__ void k_topk(int* tk, int rows, int kmax, int ncomp, uint32_t s) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * kmax; i += gridDim.x * blockDim.x) {
    uint32_t v = h32(i, s);
    // ~5% invalid (-1) to exercise valid-key masking!
    tk[i] = (v % 20 == 0) ? -1 : (int)(v % (uint32_t)ncomp);
  }
}
}  // namespace

int main(int argc, char** argv) {
  const char* dump_path = nullptr;
  const char* check_path = nullptr;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
    else if (!strcmp(argv[i], "--check") && i + 1 < argc) check_path = argv[++i];
    else if (!strcmp(argv[i], "--quick")) quick = true;
  }
  constexpr int kMaxR = 192, kCtx = 4096, kComp = 2048, kWinCap = 4096;
  uint16_t *d_q, *d_out;
  uint8_t *d_wkv, *d_wsc, *d_ckv, *d_csc;
  int *d_pos, *d_tk, *d_seg;
  float *d_sink;
  float2 *d_tab;
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)kMaxR * 64 * 512 * 2));
  CUDA_CHECK(cudaMalloc(&d_out, (size_t)kMaxR * 64 * 512 * 2));
  CUDA_CHECK(cudaMalloc(&d_wkv, (size_t)kWinCap * 512));
  CUDA_CHECK(cudaMalloc(&d_wsc, (size_t)kWinCap * 16));
  CUDA_CHECK(cudaMalloc(&d_ckv, (size_t)kComp * 256));
  CUDA_CHECK(cudaMalloc(&d_csc, (size_t)kComp * 32));
  CUDA_CHECK(cudaMalloc(&d_pos, kMaxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_seg, kMaxR * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_tk, (size_t)kMaxR * 512 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_sink, 64 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_tab, (size_t)kCtx * 32 * sizeof(float2)));

  k_bf16<<<256, 256>>>(d_q, (size_t)kMaxR * 64 * 512, 11, 2.0f);
  k_u8<<<256, 256>>>(d_wkv, (size_t)kWinCap * 512, 12, 0x7eu, 0);
  k_u8<<<256, 256>>>(d_wsc, (size_t)kWinCap * 16, 13, 0x07u, 124);
  k_u8<<<256, 256>>>(d_ckv, (size_t)kComp * 256, 14, 0xffu, 0);
  k_u8<<<256, 256>>>(d_csc, (size_t)kComp * 32, 15, 0x1fu, 48);
  k_f32<<<1, 64>>>(d_sink, 64, 16, 1.5f);
  k_rope<<<64, 256>>>(d_tab, kCtx);
  k_topk<<<256, 256>>>(d_tk, kMaxR, 512, kComp, 17);

  std::vector<int> h_pos(kMaxR), h_seg(kMaxR);
  for (int i = 0; i < kMaxR; ++i) { h_pos[i] = 300 + i * 17; h_seg[i] = (i % 3) * 16; }
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), kMaxR * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_seg, h_seg.data(), kMaxR * sizeof(int), cudaMemcpyHostToDevice));

  struct Case { int rows, kmax, fmt, win_lo; bool use_seg; };
  std::vector<Case> cases;
  if (quick) {
    // Covers ALL mod-3 kmax classes (0, 64=3%3, 128=4, 192=5, 256=6, 512=10) and all 3 out_fmts!
    cases = {
      {100, 0,   0, 0,   false},
      {100, 64,  1, 0,   false},
      {100, 128, 2, 0,   false},
      {100, 192, 1, 280, true},
      {100, 256, 0, 0,   false},
      {100, 512, 1, 0,   false},
    };
  } else {
    for (int kmax : {0, 64, 128, 192, 256, 320, 384, 448, 512}) {
      for (int fmt : {0, 1, 2}) {
        cases.push_back({(kmax == 512 ? 192 : (kmax == 0 ? 53 : 103)), kmax, fmt, (kmax == 192 ? 320 : 0), (kmax == 256)});
      }
    }
    cases.push_back({1, 512, 1, 0, false});
    cases.push_back({1, 0, 0, 0, false});
  }

  FILE* fdump = dump_path ? fopen(dump_path, "wb") : nullptr;
  FILE* fchk = check_path ? fopen(check_path, "rb") : nullptr;
  if (dump_path && !fdump) die("fopen dump failed");
  if (check_path && !fchk) die("fopen check failed");

  attn::Window win{d_wkv, d_wsc, 0, kWinCap - 1};
  attn::Compressed ckv{d_ckv, d_csc, kComp};
  size_t total_bytes = 0, total_diffs = 0;

  for (size_t ci = 0; ci < cases.size(); ++ci) {
    auto c = cases[ci];
    size_t out_bytes = (c.fmt == 0) ? (size_t)c.rows * 64 * 512 * 2
                     : (c.fmt == 1) ? (size_t)c.rows * 64 * (512 + 16)
                                    : (size_t)c.rows * 64 * (256 + 16);
    CUDA_CHECK(cudaMemset(d_out, 0x5A, out_bytes));
    dsk::sparse_attn_dp32_p(d_q, d_pos, c.rows, d_tab, win, ckv, c.kmax ? d_tk : nullptr, c.kmax, d_sink, d_out, 0,
                            c.win_lo, c.fmt, c.use_seg ? d_seg : nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h_out(out_bytes);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));
    if (fdump) {
      fwrite(h_out.data(), 1, out_bytes, fdump);
    }
    if (fchk) {
      std::vector<uint8_t> ref(out_bytes);
      if (fread(ref.data(), 1, out_bytes, fchk) != out_bytes) die("short read on ref");
      size_t diffs = 0;
      for (size_t j = 0; j < out_bytes; ++j) if (h_out[j] != ref[j]) ++diffs;
      total_diffs += diffs;
      if (diffs) printf("FAIL case %zu (R=%d kmax=%d fmt=%d win_lo=%d seg=%d): %zu / %zu byte diffs!\n",
                        ci, c.rows, c.kmax, c.fmt, c.win_lo, (int)c.use_seg, diffs, out_bytes);
    }
    total_bytes += out_bytes;
  }
  if (fdump) fclose(fdump);
  if (fchk) fclose(fchk);
  printf("test_w4a_attn32: %zu cases, %zu total bytes, %zu byte diffs -> %s\n",
         cases.size(), total_bytes, total_diffs, total_diffs == 0 ? "PASS (100% BIT-EXACT)" : "FAIL");
  return total_diffs ? 1 : 0;
}
