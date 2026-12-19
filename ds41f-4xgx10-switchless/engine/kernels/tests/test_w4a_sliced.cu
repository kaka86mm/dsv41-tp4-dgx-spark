#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "kernels/dsk.h"

namespace dsk {
void moe_prefill_sliced(const uint8_t* xq, const uint8_t* xs, int M, const int* idx, const float* wts, int E,
                        const MoeWeights& w, void* ws, float* y, cudaStream_t st, MoePCfg cfg, int ag_slices,
                        int ag_q);
}

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void k_fill_det(uint8_t* xq, uint8_t* xs, int M4, int kDim) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t nq = (size_t)M4 * (kDim / 2);
  if (i < nq) xq[i] = (uint8_t)((i * 1315423911ULL >> 8) & 0xFFu);
  const size_t ns = (size_t)M4 * (kDim / 32);
  if (i < ns) xs[i] = (uint8_t)(124 + (i % 7));
}

__global__ void k_fill_routes_det(int* ridx, float* rwts, int M, int E) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M) return;
  uint32_t h = (uint32_t)r * 2654435761u + 17u;
  for (int k = 0; k < 6; ++k) {
    h = h * 1664525u + 1013904223u;
    ridx[r * 6 + k] = (int)((h >> 16) % (uint32_t)E);
    rwts[r * 6 + k] = 0.1f + 0.05f * (float)k;
  }
}

__global__ void k_to_slice_major(const uint8_t* src_q, const uint8_t* src_s,
                                 uint8_t* dst_q, uint8_t* dst_s,
                                 int Q, int S, int kDim) {
  const int qs = Q / S;
  const int M4 = 4 * Q;
  const int tok = blockIdx.x;
  if (tok >= M4) return;
  const int r = tok / Q, lr = tok - r * Q, sl = lr / qs;
  const int phys = (sl * 4 + r) * qs + (lr - sl * qs);
  for (int i = threadIdx.x; i < kDim / 2; i += blockDim.x)
    dst_q[(size_t)phys * (kDim / 2) + i] = src_q[(size_t)tok * (kDim / 2) + i];
  for (int i = threadIdx.x; i < kDim / 32; i += blockDim.x)
    dst_s[(size_t)phys * (kDim / 32) + i] = src_s[(size_t)tok * (kDim / 32) + i];
}

static void check_case(int M, int S, int E, const dsk::MoeWeights& mw, void* ws, size_t ws_bytes, cudaStream_t st) {
  constexpr int kDim = 5120;
  const int Q = ((M + 3) / 4 + 7) & ~7;
  const int M4 = 4 * Q;
  uint8_t *yq_lin, *ys_lin, *yq_sl, *ys_sl;
  int* ridx; float *rwts, *ymoe;
  CUDA_CHECK(cudaMalloc(&yq_lin, (size_t)M4 * (kDim / 2)));
  CUDA_CHECK(cudaMalloc(&ys_lin, (size_t)M4 * (kDim / 32)));
  CUDA_CHECK(cudaMalloc(&yq_sl, (size_t)M4 * (kDim / 2)));
  CUDA_CHECK(cudaMalloc(&ys_sl, (size_t)M4 * (kDim / 32)));
  CUDA_CHECK(cudaMalloc(&ridx, (size_t)M * 6 * 4));
  CUDA_CHECK(cudaMalloc(&rwts, (size_t)M * 6 * 4));
  CUDA_CHECK(cudaMalloc(&ymoe, (size_t)M * kDim * 4));

  const size_t nq = (size_t)M4 * (kDim / 2);
  k_fill_det<<<(nq + 255) / 256, 256, 0, st>>>(yq_lin, ys_lin, M4, kDim);
  k_fill_routes_det<<<(M + 255) / 256, 256, 0, st>>>(ridx, rwts, M, E);
  k_to_slice_major<<<M4, 256, 0, st>>>(yq_lin, ys_lin, yq_sl, ys_sl, Q, S, kDim);

  // Run phase 1 (bucketing) ONCE so perm_tok / tiles are identical between S=1 and S>1!
  CUDA_CHECK(cudaMemsetAsync(ws, 0, ws_bytes, st));
  dsk::MoePCfg mc1; mc1.phases = 1; mc1.fp4_act = true;
  dsk::moe_prefill_sliced(yq_lin, ys_lin, M, ridx, rwts, E, mw, ws, ymoe, st, mc1, 1, 0);

  // Reference: phase 4 (routed up) on contiguous S=1 -> snapshot entire ws (includes hq, hs!)
  dsk::MoePCfg mc4; mc4.phases = 4; mc4.fp4_act = true;
  dsk::moe_prefill_sliced(yq_lin, ys_lin, M, ridx, rwts, E, mw, ws, ymoe, st, mc4, 1, 0);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const size_t cur_ws = dsk::moe_prefill_workspace_bytes(M, E);
  std::vector<uint8_t> h_ref(cur_ws), h_got(cur_ws);
  CUDA_CHECK(cudaMemcpy(h_ref.data(), ws, cur_ws, cudaMemcpyDeviceToHost));

  // Sliced: phase 4 (routed up) on slice-major S=2 or 4 -> snapshot entire ws!
  dsk::moe_prefill_sliced(yq_sl, ys_sl, M, ridx, rwts, E, mw, ws, ymoe, st, mc4, S, Q);
  CUDA_CHECK(cudaStreamSynchronize(st));
  CUDA_CHECK(cudaMemcpy(h_got.data(), ws, cur_ws, cudaMemcpyDeviceToHost));

  size_t diffs = 0;
  for (size_t i = 0; i < cur_ws; ++i) if (h_ref[i] != h_got[i]) ++diffs;
  printf("M=%4d Q=%4d S=%d: ws(hq+hs) byte diffs = %zu / %zu %s\n", M, Q, S, diffs, cur_ws, diffs == 0 ? "PASS" : "FAIL");
  if (diffs) exit(1);

  cudaFree(yq_lin); cudaFree(ys_lin); cudaFree(yq_sl); cudaFree(ys_sl);
  cudaFree(ridx); cudaFree(rwts); cudaFree(ymoe);
}

int main() {
  cudaStream_t st; CUDA_CHECK(cudaStreamCreate(&st));
  constexpr int E = 64, kDim = 5120, kInterP = 576;
  dsk::MoeWeights mw{};
  const size_t w1b = (size_t)E * kInterP * (kDim / 2), s1b = (size_t)E * kInterP * (kDim / 32);
  const size_t w2b = (size_t)E * kDim * (kInterP / 2), s2b = (size_t)E * kDim * (kInterP / 32);
  CUDA_CHECK(cudaMalloc(&mw.w1, w1b)); CUDA_CHECK(cudaMalloc(&mw.s1, s1b));
  CUDA_CHECK(cudaMalloc(&mw.w3, w1b)); CUDA_CHECK(cudaMalloc(&mw.s3, s1b));
  CUDA_CHECK(cudaMalloc(&mw.w2, w2b)); CUDA_CHECK(cudaMalloc(&mw.s2, s2b));
  CUDA_CHECK(cudaMemset((void*)mw.w1, 0x23, w1b)); CUDA_CHECK(cudaMemset((void*)mw.s1, 127, s1b));
  CUDA_CHECK(cudaMemset((void*)mw.w3, 0x41, w1b)); CUDA_CHECK(cudaMemset((void*)mw.s3, 127, s1b));
  CUDA_CHECK(cudaMemset((void*)mw.w2, 0x15, w2b)); CUDA_CHECK(cudaMemset((void*)mw.s2, 127, s2b));
  const size_t ws_bytes = dsk::moe_prefill_workspace_bytes(8192, E);
  void* ws = nullptr; CUDA_CHECK(cudaMalloc(&ws, ws_bytes));

  check_case(8192, 2, E, mw, ws, ws_bytes, st);
  check_case(8192, 4, E, mw, ws, ws_bytes, st);
  check_case(5289, 2, E, mw, ws, ws_bytes, st);  // 4K/5K tail chunk (Q=1328, rank 3 n=1305 < Q!)
  check_case(2048, 2, E, mw, ws, ws_bytes, st);
  check_case(2048, 4, E, mw, ws, ws_bytes, st);
  printf("ALL SLICED AG-F PARITY TESTS PASSED (0 DIFFS)\n");

  cudaFree(ws); cudaFree((void*)mw.w1); cudaFree((void*)mw.s1); cudaFree((void*)mw.w3); cudaFree((void*)mw.s3);
  cudaFree((void*)mw.w2); cudaFree((void*)mw.s2); cudaStreamDestroy(st);
  return 0;
}

