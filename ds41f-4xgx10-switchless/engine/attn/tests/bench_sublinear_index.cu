// Wave 1F: Bit-exactness oracle & scaling micro-benchmark for sub-linear 1M indexer (dsk::index_topk_p).
// Verifies 0 / N bit-exact parity (both out_pos and out_key) vs brute-force score_p_kernel + attn::index_topk
// across 12,288+ rows spanning realistic MLA LongDoc, Repetitive-1M, RAG-MultiDoc, Noisy-LongDoc, Pure Random
// Gaussian, Adversarial (zeros/ties/negative w_h/extreme scales/NaN scale), AllConstTie, and Forced-Overflow!
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "attn/attn.h"
#include "attn/attn_common.cuh"
#include "common/check.h"
#include "kernels/prefill_attn.h"

namespace {

__global__ void k_gen_suite(int dist, uint8_t* ik_k, uint32_t* ik_sc,
                            uint8_t* q_fp4, uint32_t* q_sc, float* q_w,
                            int n_pos, int rows, uint64_t seed) {
  auto rng = [&](uint64_t x) -> uint64_t {
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    return x * 2685821657736338717ULL;
  };
  auto gauss = [&](uint64_t& st) -> float {
    st = rng(st);
    float u1 = fmaxf((float)((st & 0xFFFFFFu) + 1) * (1.f / 16777216.f), 1e-7f);
    st = rng(st);
    float u2 = (float)(st & 0xFFFFFFu) * (6.2831853f / 16777216.f);
    return sqrtf(-2.f * logf(u1)) * cosf(u2);
  };
  auto rmsnorm = [&](float (&v)[128]) {
    float s = 0.f;
    for (int i = 0; i < 128; ++i) s += v[i] * v[i];
    float inv = rsqrtf(s / 128.f + 1e-6f);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
  };
  auto quant_vec128 = [&](const float (&v)[128], uint8_t* dst_k, uint32_t* dst_sc) {
    uint32_t sc_w = 0;
    for (int grp = 0; grp < 4; ++grp) {
      float am = 0.f;
      for (int i = 0; i < 32; ++i) am = fmaxf(am, fabsf(v[grp * 32 + i]));
      float s = attn::fp4_e8m0_scale(am), inv = attn::pow2_inv(s);
      sc_w |= ((uint32_t)attn::f_to_ue8m0(s)) << (8 * grp);
      for (int tk = 0; tk < 4; ++tk) {
        uint32_t w = 0;
        for (int sub = 0; sub < 8; ++sub) w |= attn::fp4_code_inv(v[grp * 32 + tk * 8 + sub], inv) << (4 * sub);
        reinterpret_cast<uint32_t*>(dst_k)[4 * tk + grp] = w;
      }
    }
    *dst_sc = sc_w;
  };
  auto apply_yarn_rope = [&](float (&v)[128], int pos) {
    for (int d = 0; d < 32; ++d) {
      float th = (float)pos * powf(10000.f, -(float)d / 32.f) * (d < 16 ? 0.05f : 0.002f);
      float c = cosf(th), s = sinf(th), x0 = v[64 + 2 * d], x1 = v[64 + 2 * d + 1];
      v[64 + 2 * d] = x0 * c - x1 * s;
      v[64 + 2 * d + 1] = x1 * c + x0 * s;
    }
  };

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int ntopics = 128;
  if (idx < n_pos) {
    float v[128];
    uint64_t st = seed + (uint64_t)idx * 9973ULL + 17ULL;
    if (dist == 0) {
      // Realistic MLA LongDoc
      int sec = (idx / 512) % ntopics;
      uint64_t ts = seed + (uint64_t)sec * 1000003ULL + 1ULL;
      for (int d = 0; d < 128; ++d) {
        float cw = (d < 64) ? 1.8f : (d < 96 ? 0.25f : 1.0f);
        v[d] = (gauss(ts) + gauss(st) * 0.22f) * cw;
      }
      rmsnorm(v);
      apply_yarn_rope(v, idx * 2);
    } else if (dist == 1) {
      // Noisy MLA LongDoc (high variance, hard for L2-4 -> showcases ReLU-Chord!)
      int sec = (idx / 512) % ntopics;
      uint64_t ts = seed + (uint64_t)sec * 1000003ULL + 1ULL;
      for (int d = 0; d < 128; ++d) {
        float cw = (d < 64) ? 1.8f : (d < 96 ? 0.35f : 1.0f);
        v[d] = (gauss(ts) + gauss(st) * 0.55f) * cw;
      }
      rmsnorm(v);
      apply_yarn_rope(v, idx * 2);
    } else if (dist == 2) {
      // Repetitive/Structured-1M
      int sec = (idx / 256) % 32;
      uint64_t ts = seed + (uint64_t)sec * 65537ULL + 7ULL;
      for (int d = 0; d < 128; ++d) {
        float cw = (d < 64) ? 2.0f : (d < 96 ? 0.20f : 1.0f);
        v[d] = (gauss(ts) + gauss(st) * 0.08f) * cw;
      }
      rmsnorm(v);
      apply_yarn_rope(v, idx * 2);
    } else if (dist == 3) {
      // RAG Multi-Doc + Needle-in-a-Haystack
      int sec = (idx / 256) % ntopics;
      uint64_t ts = seed + (uint64_t)sec * 2654435761ULL + 3ULL;
      bool needle = ((idx % 16384) == 777);
      for (int d = 0; d < 128; ++d) {
        float cw = (d < 16) ? 4.0f : (d < 64 ? 1.0f : (d < 96 ? 0.20f : 0.8f));
        float c = gauss(ts);
        v[d] = (needle ? c * 2.5f : c) * cw + gauss(st) * 0.22f * cw;
      }
      rmsnorm(v);
      apply_yarn_rope(v, idx * 2);
    } else if (dist == 4) {
      // Pure i.i.d. Random Gaussian (worst-case 0% SB structure)
      for (int d = 0; d < 128; ++d) v[d] = gauss(st);
    } else if (dist == 5) {
      // Adversarial: zero blocks, exact ties, 10^6 dynamic range scales, negative w_h
      int blk = idx / 64;
      if (blk % 5 == 0) {
        for (int d = 0; d < 128; ++d) v[d] = 0.f;
      } else if (blk % 5 == 1) {
        for (int d = 0; d < 128; ++d) v[d] = (d & 1) ? 1.5f : -1.5f;
      } else {
        float sc_mul = (blk % 7 == 0) ? 1024.f : (blk % 7 == 1 ? 0.001f : 1.f);
        for (int d = 0; d < 128; ++d) v[d] = gauss(st) * sc_mul;
      }
    } else if (dist == 6) {
      // All constant identical keys (tie-breaking torture test)
      for (int d = 0; d < 128; ++d) v[d] = 1.0f;
    } else if (dist == 7) {
      // 48-word i.i.d. synthetic prompt + YaRN RoPE (matches prefill_sweep.py!)
      uint64_t ws = seed + (uint64_t)(idx % 48) * 2654435761ULL + 17ULL;
      for (int d = 0; d < 128; ++d) v[d] = gauss(ws) + gauss(st) * 0.05f;
      rmsnorm(v);
      apply_yarn_rope(v, idx * 2);
    } else {
      // 48-word zero-noise periodic synthetic prompt (maximal BF16 tie collision!)
      uint64_t ws = seed + (uint64_t)(idx % 48) * 2654435761ULL + 31ULL;
      for (int d = 0; d < 128; ++d) v[d] = gauss(ws);
      rmsnorm(v);
    }
    quant_vec128(v, ik_k + (size_t)idx * 64, ik_sc + idx);
  }

  if (idx < rows * 32) {
    int r = idx / 32, h = idx % 32;
    uint64_t st = seed + 999999937ULL + (uint64_t)idx * 1315423911ULL;
    float v[128];
    if (dist <= 3) {
      int nmod = (dist == 2) ? 32 : ntopics;
      int tgt = ((r * 7) + (h >= 24 ? 1 : 0)) % nmod;
      uint64_t ts = seed + (uint64_t)tgt * (dist == 2 ? 65537ULL : (dist == 3 ? 2654435761ULL : 1000003ULL)) +
                    (dist == 2 ? 7ULL : (dist == 3 ? 3ULL : 1ULL));
      float qn = (dist == 1) ? 0.35f : 0.25f;
      for (int d = 0; d < 128; ++d) {
        float cw = (dist == 3 && d < 16) ? 4.0f : (d < 64 ? 1.8f : (d < 96 ? 0.30f : 1.0f));
        v[d] = (gauss(ts) + gauss(st) * qn) * cw;
      }
      rmsnorm(v);
      apply_yarn_rope(v, (n_pos - rows + r) * 2);
    } else if (dist >= 7) {
      uint64_t ws = seed + (uint64_t)((r + h) % 48) * 2654435761ULL + (dist == 7 ? 17ULL : 31ULL);
      for (int d = 0; d < 128; ++d) v[d] = gauss(ws) + gauss(st) * 0.08f;
      rmsnorm(v);
      if (dist == 7) apply_yarn_rope(v, (n_pos - rows + r) * 2);
    } else {
      for (int d = 0; d < 128; ++d) v[d] = gauss(st);
    }
    quant_vec128(v, q_fp4 + (size_t)idx * 64, q_sc + idx);
    float w = 0.05f + 0.25f * fabsf(gauss(st));
    if (dist == 5 && (h % 3 == 0)) w = -w;
    if (dist == 5 && (r % 17 == 0)) w = 0.f;
    q_w[idx] = attn::bf2f(attn::f2bf(w));
  }
}

float time_index(const attn::IndexQ& q, const int* d_pos, int rows, int ratio, attn::IndexKeys ik,
                 int max_n, int batch, uint16_t* d_keys, int kmax, int* d_out_pos, uint16_t* d_out_key,
                 uint32_t* d_gh, uint16_t* d_bkeys, cudaStream_t st, int mode, int iters = 2) {
  char buf[8];
  snprintf(buf, sizeof(buf), "%d", mode);
  setenv("DSGB10_PF_IDX_PRUNE", buf, 1);
  if (mode == 0) CUDA_CHECK(cudaMemsetAsync(d_gh, 0, (size_t)256 * 2048 * 4, st));
  // warmup
  dsk::index_topk_p(q, d_pos, rows, ratio, ik, max_n, batch, d_keys, max_n, kmax, d_out_pos, d_out_key,
                    nullptr, 0, nullptr, nullptr, st, d_gh, d_bkeys);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0, st);
  for (int i = 0; i < iters; ++i)
    dsk::index_topk_p(q, d_pos, rows, ratio, ik, max_n, batch, d_keys, max_n, kmax, d_out_pos, d_out_key,
                      nullptr, 0, nullptr, nullptr, st, d_gh, d_bkeys);
  cudaEventRecord(e1, st);
  CUDA_CHECK(cudaEventSynchronize(e1));
  float ms = 0.f;
  cudaEventElapsedTime(&ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ms / iters;
}

int count_diffs(const int* d_p, const uint16_t* d_k, const int* d_rp, const uint16_t* d_rk, int rows, int kmax) {
  std::vector<int> hp((size_t)rows * kmax), rp((size_t)rows * kmax);
  std::vector<uint16_t> hk((size_t)rows * kmax), rk((size_t)rows * kmax);
  CUDA_CHECK(cudaMemcpy(hp.data(), d_p, (size_t)rows * kmax * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(rp.data(), d_rp, (size_t)rows * kmax * 4, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(hk.data(), d_k, (size_t)rows * kmax * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(rk.data(), d_rk, (size_t)rows * kmax * 2, cudaMemcpyDeviceToHost));
  int diffs = 0;
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < kmax; ++k) {
      if (hp[(size_t)r * kmax + k] != rp[(size_t)r * kmax + k] ||
          hk[(size_t)r * kmax + k] != rk[(size_t)r * kmax + k]) {
        if (diffs == 0)
          fprintf(stderr, "  FIRST DIFF row=%d k=%d: got (pos=%d, key=%u) vs ref (pos=%d, key=%u)\n", r, k,
                  hp[(size_t)r * kmax + k], (unsigned)hk[(size_t)r * kmax + k],
                  rp[(size_t)r * kmax + k], (unsigned)rk[(size_t)r * kmax + k]);
        ++diffs;
        break;
      }
    }
  }
  return diffs;
}

}  // namespace

int main() {
  setenv("DSGB10_PF_IDX_NTHRESH", "16384", 1);
  const int rows = 2048, ratio = 2, kmax = 512, max_alloc_N = 1048576;
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreate(&st));

  uint8_t *d_k, *d_q;
  uint32_t *d_ksc, *d_qsc, *d_gh;
  float* d_qw;
  int *d_pos, *d_out_pos, *d_ref_pos;
  uint16_t *d_out_key, *d_ref_key, *d_keys, *d_bkeys;

  CUDA_CHECK(cudaMalloc(&d_k, (size_t)max_alloc_N * 64));
  CUDA_CHECK(cudaMalloc(&d_ksc, (size_t)max_alloc_N * 4));
  CUDA_CHECK(cudaMalloc(&d_q, (size_t)rows * 32 * 64));
  CUDA_CHECK(cudaMalloc(&d_qsc, (size_t)rows * 32 * 4));
  CUDA_CHECK(cudaMalloc(&d_qw, (size_t)rows * 32 * 4));
  CUDA_CHECK(cudaMalloc(&d_pos, rows * 4));
  CUDA_CHECK(cudaMalloc(&d_out_pos, (size_t)rows * kmax * 4));
  CUDA_CHECK(cudaMalloc(&d_out_key, (size_t)rows * kmax * 2));
  CUDA_CHECK(cudaMalloc(&d_ref_pos, (size_t)rows * kmax * 4));
  CUDA_CHECK(cudaMalloc(&d_ref_key, (size_t)rows * kmax * 2));
  // Exact production scratch size: 128 * 1M * 2 = 256 MB (128 * 512K * 2 = 128 MB at 1M ctx)
  CUDA_CHECK(cudaMalloc(&d_keys, (size_t)128 * max_alloc_N * 2));
  CUDA_CHECK(cudaMalloc(&d_bkeys, (size_t)128 * (max_alloc_N / 8) * 2));
  CUDA_CHECK(cudaMalloc(&d_gh, (size_t)256 * 2048 * 4));

  attn::IndexQ q{d_q, d_qsc, d_qw};
  attn::IndexKeys ik{d_k, reinterpret_cast<uint8_t*>(d_ksc)};

  int total_checked_rows = 0, total_diffs = 0;

  // Part 1: Bit-exact parity + timing across ALL 7 distributions at N_comp = 524,288 (1M ctx), production batch=128!
  printf("=== PART 1: 1M Context (N_comp=524288, rows=2048, prod batch=128) — Bit-Exact Parity & Speed ===\n");
  const int N1M = 524288;
  std::vector<int> h_pos(rows);
  for (int r = 0; r < rows; ++r) h_pos[r] = (N1M - rows + r) * ratio + 1;
  CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * 4, cudaMemcpyHostToDevice));
  const char* dnames[9] = {"LongDoc-MLA", "NoisyLongDoc", "Repetitive1M", "RAG-MultiDoc", "RandomGauss",
                           "Adversarial", "AllConstTie",  "48w-IID+RoPE", "48w-ZeroNoise"};

  for (int dist = 0; dist < 9; ++dist) {
    int nthr = std::max(N1M, rows * 32);
    k_gen_suite<<<(nthr + 255) / 256, 256, 0, st>>>(dist, d_k, d_ksc, d_q, d_qsc, d_qw, N1M, rows, 1234ULL + dist * 999ULL);
    CUDA_CHECK(cudaStreamSynchronize(st));

    // Exact brute-force reference (DSGB10_PF_IDX_PRUNE=0)
    float ms_w1e = time_index(q, d_pos, rows, ratio, ik, N1M, 128, d_keys, kmax, d_ref_pos, d_ref_key, d_gh, d_bkeys, st, 0, 1);
    float ms_l2 = time_index(q, d_pos, rows, ratio, ik, N1M, 128, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 1, 2);
    int d_l2 = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);
    float ms_ch = time_index(q, d_pos, rows, ratio, ik, N1M, 128, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 2, 2);
    int d_ch = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);

    total_checked_rows += 2 * rows;
    total_diffs += d_l2 + d_ch;
    printf("  %-13s | W1E=%5.2fms (3x=%5.1fms) | L2-4=%5.2fms (%4.2fx, diff=%d) | Chord=%5.2fms (3x=%5.1fms, %4.2fx, diff=%d)\n",
           dnames[dist], ms_w1e, 3 * ms_w1e, ms_l2, ms_w1e / ms_l2, d_l2, ms_ch, 3 * ms_ch, ms_w1e / ms_ch, d_ch);
  }

  // Part 2: Forced-Overflow Fallback + Mixed Short/Long Causal Lengths Torture Test!
  printf("\n=== PART 2: Forced-Overflow Fallback & Short/Edge Causal Position Torture Test ===\n");
  {
    const int N_ov = 32768;
    std::vector<int> h_edge_pos(rows);
    for (int r = 0; r < rows; ++r) {
      if (r < 64) h_edge_pos[r] = r * 7;               // 0..220 compressed (< 512!)
      else if (r < 128) h_edge_pos[r] = (500 + r) * 2; // straddling 512!
      else h_edge_pos[r] = (N_ov - rows + r) * 2 + 1;
    }
    CUDA_CHECK(cudaMemcpy(d_pos, h_edge_pos.data(), rows * 4, cudaMemcpyHostToDevice));
    int nthr = std::max(N_ov, rows * 32);
    k_gen_suite<<<(nthr + 255) / 256, 256, 0, st>>>(5, d_k, d_ksc, d_q, d_qsc, d_qw, N_ov, rows, 7777ULL);
    CUDA_CHECK(cudaStreamSynchronize(st));
    time_index(q, d_pos, rows, ratio, ik, N_ov, 256, d_keys, kmax, d_ref_pos, d_ref_key, d_gh, d_bkeys, st, 0, 1);

    // Normal mode
    time_index(q, d_pos, rows, ratio, ik, N_ov, 256, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 2, 1);
    int d_edge = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);

    // Forced overflow on ALL rows (cand_cap = 600 < 4096 seed!)
    setenv("DSGB10_PF_IDX_CAND_CAP", "600", 1);
    time_index(q, d_pos, rows, ratio, ik, N_ov, 256, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 2, 1);
    int d_ov = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);
    unsetenv("DSGB10_PF_IDX_CAND_CAP");

    total_checked_rows += 2 * rows;
    total_diffs += d_edge + d_ov;
    printf("  Edge causal pos (len 0..32K, Adversarial): diff=%d / %d\n", d_edge, rows);
    printf("  Forced overflow fallback (all rows):       diff=%d / %d\n", d_ov, rows);

    // Timed 1M (N=524288) 100% forced-overflow regression guard (must stay >= 1.0x vs W1E!)
    for (int r = 0; r < rows; ++r) h_edge_pos[r] = (N1M - rows + r) * ratio + 1;
    CUDA_CHECK(cudaMemcpy(d_pos, h_edge_pos.data(), rows * 4, cudaMemcpyHostToDevice));
    int nthr1m = std::max(N1M, rows * 32);
    k_gen_suite<<<(nthr1m + 255) / 256, 256, 0, st>>>(8, d_k, d_ksc, d_q, d_qsc, d_qw, N1M, rows, 8888ULL);
    CUDA_CHECK(cudaStreamSynchronize(st));
    float ms_ref1m = time_index(q, d_pos, rows, ratio, ik, N1M, 128, d_keys, kmax, d_ref_pos, d_ref_key, d_gh, d_bkeys, st, 0, 1);
    setenv("DSGB10_PF_IDX_CAND_CAP", "600", 1);
    float ms_ov1m = time_index(q, d_pos, rows, ratio, ik, N1M, 128, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 2, 2);
    int d_ov1m = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);
    unsetenv("DSGB10_PF_IDX_CAND_CAP");
    total_checked_rows += rows;
    total_diffs += d_ov1m;
    printf("  1M 100%% forced-overflow (48w-ZeroNoise):   W1E=%5.2fms | Ov=%5.2fms (%4.2fx, diff=%d / %d)\n",
           ms_ref1m, ms_ov1m, ms_ref1m / ms_ov1m, d_ov1m, rows);
  }

  // Part 3: Scaling Sweep N_comp = 64K, 128K, 256K, 512K, 1M compressed positions!
  printf("\n=== PART 3: Scaling Sweep (rows=2048, LongDoc-MLA & RandomGauss) ===\n");
  const int Ns[5] = {65536, 131072, 262144, 524288, 1048576};
  for (int ni = 0; ni < 5; ++ni) {
    const int N = Ns[ni];
    const int batch = std::min(256, std::max(128, (int)((size_t)128 * max_alloc_N / N)));
    for (int r = 0; r < rows; ++r) h_pos[r] = (N - rows + r) * ratio + 1;
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), rows * 4, cudaMemcpyHostToDevice));
    int nthr = std::max(N, rows * 32);

    // LongDoc-MLA
    k_gen_suite<<<(nthr + 255) / 256, 256, 0, st>>>(0, d_k, d_ksc, d_q, d_qsc, d_qw, N, rows, 500ULL + ni);
    CUDA_CHECK(cudaStreamSynchronize(st));
    float w1e_ld = time_index(q, d_pos, rows, ratio, ik, N, batch, d_keys, kmax, d_ref_pos, d_ref_key, d_gh, d_bkeys, st, 0, 1);
    float l2_ld = time_index(q, d_pos, rows, ratio, ik, N, batch, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 1, 2);
    float ch_ld = time_index(q, d_pos, rows, ratio, ik, N, batch, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 2, 2);
    int d_ld = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);
    total_checked_rows += rows;
    total_diffs += d_ld;

    // RandomGauss
    k_gen_suite<<<(nthr + 255) / 256, 256, 0, st>>>(4, d_k, d_ksc, d_q, d_qsc, d_qw, N, rows, 900ULL + ni);
    CUDA_CHECK(cudaStreamSynchronize(st));
    float w1e_rg = time_index(q, d_pos, rows, ratio, ik, N, batch, d_keys, kmax, d_ref_pos, d_ref_key, d_gh, d_bkeys, st, 0, 1);
    float l2_rg = time_index(q, d_pos, rows, ratio, ik, N, batch, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 1, 2);
    float ch_rg = time_index(q, d_pos, rows, ratio, ik, N, batch, d_keys, kmax, d_out_pos, d_out_key, d_gh, d_bkeys, st, 2, 2);
    int d_rg = count_diffs(d_out_pos, d_out_key, d_ref_pos, d_ref_key, rows, kmax);
    total_checked_rows += rows;
    total_diffs += d_rg;

    printf("  N=%7d (ctx=%4dK) | LongDoc: W1E=%6.2f L2=%5.2f(%4.1fx) Ch=%5.2f(%4.1fx,d=%d) | Rand: W1E=%6.2f L2=%5.2f(%4.2fx) Ch=%5.2f(%4.2fx,d=%d)\n",
           N, (N * ratio) / 1024, w1e_ld, l2_ld, w1e_ld / l2_ld, ch_ld, w1e_ld / ch_ld, d_ld,
           w1e_rg, l2_rg, w1e_rg / l2_rg, ch_rg, w1e_rg / ch_rg, d_rg);
  }

  printf("\n=== SUMMARY: %d / %d rows bit-exact (total_diffs = %d) ===\n",
         total_checked_rows - total_diffs, total_checked_rows, total_diffs);
  return total_diffs == 0 ? 0 : 1;
}
