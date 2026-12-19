// Wave 3B Formal Adversarial Invariant & Real-GPU Parity Test Suite:
//   1. k_sample<0> bit-exact parity, dynamic active-R post_bytes (0 waste from kMaxRows=896), and mixed
//      greedy / Gumbel / top-k+top-p+n_top batch verification across all 16 ugly/prime R in [3..896].
//   2. k_step_in compact active-B copy, negative feedback resolution, and poisoned-tail canary guard.
//   3. Exhaustive R=1..896 wide-bucket / spec_body_rows / engram_seg / 24-bit xmask UB-free invariants.
//   4. gemm_bf16x_head (zero-spill balanced split M=641..896) & gemm_bf16x_head_masked2d (BG=12) bit-exactness.
//   5. Zero-stack fused.cu allreduce_bulk_hc & allreduce_bulk_hc_strip bit-exact parity up to R=896.
//   6. Wide roofline kernels (moe_prefill BM=16/32/64 + upf=1, gemm_bf16_p 32x32/64x64, gemm_fp8_p 32x64,
//      gemm_fp8_swiglu_p 32x64) 0-bit-drift parity across ugly/prime R up to 896.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "comm/ring.h"
#include "common/check.h"
#include "dspark/dspark.h"
#include "kernels/dsk.h"
#include "model/config.h"
#include "model/ops.h"
#include "model/spec_batch.h"

namespace {

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* msg) {
  if (ok) {
    ++g_pass;
    std::printf("  PASS: %s\n", msg);
  } else {
    ++g_fail;
    std::printf("  FAIL: %s\n", msg);
  }
}

uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

float rand_f(uint32_t& s, float scale = 1.f) {
  return ((int32_t)(xorshift32(s) & 0xFFFF) - 32768) * (scale / 32768.f);
}

uint16_t h_f2bf(float f) {
  __nv_bfloat16 b = __float2bfloat16_rn(f);
  uint16_t u;
  std::memcpy(&u, &b, 2);
  return u;
}

float h_bf2f(uint16_t u) {
  uint32_t w = (uint32_t)u << 16;
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}

uint32_t f2u(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}

constexpr int kUglyRs[] = {3, 17, 33, 60, 68, 84, 101, 120, 126, 137, 180, 224, 641, 700, 768, 896};

// -----------------------------------------------------------------------------
// [1/6] k_sample<0> Bit-Exact Parity, Exact Active-R post_bytes, Mixed Batches
// -----------------------------------------------------------------------------
void test_sample_parity_and_bytes(comm::Ring& ring, cudaStream_t st) {
  std::printf("[1/6] k_sample<0> parity, dynamic post_bytes, & mixed greedy/Gumbel/top-p (R=3..896)...\n");
  constexpr int V = model::kVocabPart;  // 32320
  constexpr int kMaxR = model::kMaxRows;
  float* d_logits = nullptr;
  model::ops::StepIn* d_in = nullptr;
  uint64_t* h_ctl = nullptr;
  model::ops::SampleOut* h_outs = nullptr;
  int32_t* d_fb = nullptr;
  uint32_t* d_ctr = nullptr;
  CUDA_CHECK(cudaMalloc(&d_logits, (size_t)kMaxR * V * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
  CUDA_CHECK(cudaHostAlloc(&h_ctl, 4 * sizeof(uint64_t), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&h_outs, model::ops::kOutSlots * sizeof(model::ops::SampleOut), cudaHostAllocMapped));
  CUDA_CHECK(cudaMalloc(&d_fb, kMaxR * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(uint32_t)));

  // Deterministic peaked logits per row (distinct winning token + runner-ups per row)
  std::vector<float> h_logits((size_t)kMaxR * V);
  std::vector<int> want_greedy(kMaxR);
  std::vector<float> want_max(kMaxR);
  uint32_t rng = 0x3B12345u;
  for (int r = 0; r < kMaxR; ++r) {
    float* row = h_logits.data() + (size_t)r * V;
    for (int v = 0; v < V; ++v) row[v] = -6.0f + 0.0001f * (float)((v * 17 + r * 31) & 1023);
    int w0 = (int)(xorshift32(rng) % V);
    int w1 = (w0 + 137) % V;
    int w2 = (w0 + 997) % V;
    int w3 = (w0 + 4093) % V;
    row[w0] = 8.5f + 0.01f * (r & 31);
    row[w1] = 7.2f;
    row[w2] = 6.1f;
    row[w3] = 5.0f;
    want_greedy[r] = w0;
    want_max[r] = row[w0];
  }
  CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

  const comm::DevChannel ch = ring.dev();
  int bytes_err = 0, tok_err = 0, fb_err = 0, ctl_err = 0, nan_err = 0, top_err = 0;
  uint32_t step = 0;

  for (int R : kUglyRs) {
    model::ops::StepIn hin{};
    hin.rows = R;
    hin.nsess = std::min(R, model::ops::kMaxSess);
    hin.step = step;
    hin.spec = model::ops::kSpecOff;
    hin.sbatch = 0;
    for (int r = 0; r < R; ++r) {
      hin.tokens[r] = 100 + r;
      hin.pos[r] = 50 + r;
      hin.slot[r] = r % 32;
      hin.sess[r] = r % hin.nsess;
    }
    // Mix all 3 sampling paths within the SAME batch!
    for (int k = 0; k < hin.nsess; ++k) {
      model::ops::StepSamp sp{};
      sp.seed = 0xCAFE0000ull + (uint64_t)k * 19 + R;
      if (k % 3 == 0) {
        sp.temperature = 0.f;  // greedy (!cand)
        sp.top_p = 1.f;
        sp.top_k = 0;
        sp.n_top = 0;
      } else if (k % 3 == 1) {
        sp.temperature = 0.8f;  // untruncated Gumbel (!cand)
        sp.top_p = 1.f;
        sp.top_k = 0;
        sp.n_top = 0;
      } else {
        sp.temperature = 0.7f;  // top-k + top-p + n_top (cand)
        sp.top_p = 0.9f;
        sp.top_k = 40;
        sp.n_top = 4;
      }
      hin.samp[k] = sp;
    }
    h_ctl[0] = 0x1122334455667788ull ^ (uint64_t)R;
    h_ctl[1] = 0xAABBCCDDEEFF0011ull + (uint64_t)step;
    h_ctl[2] = 0x0123456789ABCDEFull ^ ((uint64_t)R << 12);
    h_ctl[3] = 0x55AA55AA12345678ull;

    CUDA_CHECK(cudaMemcpyAsync(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice, st));
    const int max_rows = R > model::kDecodeRows ? R : model::ops::row_budget(R);
    model::ops::sample(ch, d_logits, 0, d_in, h_ctl, h_outs, d_fb, d_ctr, st, nullptr, max_rows, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st));

    // Check posted bytes on the ring doorbell slot just used (comm::kSlots = 3 -> modulo, not bitmask)
    uint64_t seq = 0;
    CUDA_CHECK(cudaMemcpy(&seq, ch.seq, sizeof(seq), cudaMemcpyDeviceToHost));
    const uint32_t posted = ch.post[seq % comm::kSlots]->nbytes;
    const uint32_t want_bytes = (uint32_t)(32 + (size_t)(R > model::kDecodeRows ? R : model::ops::row_budget(R)) * 560);
    if (posted != want_bytes) {
      std::printf("    R=%d: posted=%u want=%u\n", R, posted, want_bytes);
      ++bytes_err;
    }

    const model::ops::SampleOut& out = h_outs[step % model::ops::kOutSlots];
    if (out.seq != step + 1 || out.rows != R || out.ctl != h_ctl[0] || out.ctl_hi != h_ctl[1] ||
        out.ctl2 != h_ctl[2] || out.ctl3 != h_ctl[3]) {
      ++ctl_err;
    }
    std::vector<int32_t> h_fb(R);
    CUDA_CHECK(cudaMemcpy(h_fb.data(), d_fb, R * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int r = 0; r < R; ++r) {
      const auto& sr = out.row[r];
      if (h_fb[r] != sr.token) ++fb_err;
      if (sr.token < 0 || sr.token >= V || !std::isfinite(sr.logprob) || !std::isfinite(sr.value)) ++nan_err;
      const int mode = hin.sess[r] % 3;
      if (mode == 0) {
        if (sr.token != want_greedy[r] || sr.value != want_max[r]) ++tok_err;
      } else if (mode == 2) {
        // top-1 in top_id MUST be want_greedy[r]
        if (out.top_id[r][0] != want_greedy[r] || !std::isfinite(out.top_lp[r][0])) ++top_err;
      }
    }
    ++step;
  }

  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "k_sample<0> mixed greedy/Gumbel/top-p across 16 ugly R (3..896): bytes_err=%d tok_err=%d fb_err=%d ctl_err=%d top_err=%d nan=%d",
                bytes_err, tok_err, fb_err, ctl_err, top_err, nan_err);
  expect(bytes_err == 0 && tok_err == 0 && fb_err == 0 && ctl_err == 0 && top_err == 0 && nan_err == 0, msg);

  cudaFree(d_logits);
  cudaFree(d_in);
  cudaFreeHost(h_ctl);
  cudaFreeHost(h_outs);
  cudaFree(d_fb);
  cudaFree(d_ctr);
}

// -----------------------------------------------------------------------------
// [2/6] k_step_in Compact Active-B Copy & Feedback Resolution (R = 3..896)
// -----------------------------------------------------------------------------
void test_step_in_compact(cudaStream_t st) {
  std::printf("[2/6] k_step_in compact active-B copy, feedback resolution & poisoned tail (R=3..896)...\n");
  model::ops::StepIn* h_ring = nullptr;
  model::ops::StepIn* d_in = nullptr;
  int32_t* d_fb = nullptr;
  uint32_t* d_ctr = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_ring, model::ops::kInSlots * sizeof(model::ops::StepIn), cudaHostAllocMapped));
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
  CUDA_CHECK(cudaMalloc(&d_fb, model::kMaxRows * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(uint32_t)));

  std::vector<int32_t> h_fb(model::kMaxRows);
  for (int i = 0; i < model::kMaxRows; ++i) h_fb[i] = 70000 + i * 3;
  CUDA_CHECK(cudaMemcpy(d_fb, h_fb.data(), h_fb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

  int err = 0;
  uint32_t step = 0;
  for (int R : kUglyRs) {
    model::ops::StepIn& src = h_ring[step % model::ops::kInSlots];
    std::memset(&src, 0xCC, sizeof(src));  // poison everything outside active [0..B) & [0..nsess)
    const int B = R <= model::kDecodeRows ? model::kDecodeRows : model::ops::spec_body_rows(R);
    const int ns = std::min(R, model::ops::kMaxSess);
    src.rows = R;
    src.nsess = ns;
    src.step = step;
    src.e_wait[0] = 1000 + step;
    src.e_wait[1] = 2000 + step;
    src.sbatch = 99;  // k_step_in must zero sbatch
    for (int r = 0; r < B; ++r) {
      src.tokens[r] = (r < R && (r % 5 == 0)) ? (-1 - r) : (r < R ? 500 + r : 0);
      src.pos[r] = 10 + std::min(r, R - 1);
      src.slot[r] = std::min(r, R - 1) % 64;
      src.sess[r] = std::min(r, R - 1) % ns;
    }
    for (int k = 0; k < ns; ++k) {
      src.samp[k] = model::ops::StepSamp{12345ull + k, 0.5f, 0.95f, 32, 2};
    }

    CUDA_CHECK(cudaMemsetAsync(d_in, 0xAA, sizeof(model::ops::StepIn), st));
    model::ops::step_in(h_ring, d_ctr, d_fb, d_in, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    model::ops::StepIn got{};
    CUDA_CHECK(cudaMemcpy(&got, d_in, sizeof(got), cudaMemcpyDeviceToHost));
    if (got.rows != R || got.nsess != ns || got.step != step || got.sbatch != 0 ||
        got.e_wait[0] != src.e_wait[0] || got.e_wait[1] != src.e_wait[1])
      ++err;
    for (int r = 0; r < B; ++r) {
      const int want_tok = (r < R && (r % 5 == 0)) ? h_fb[r] : src.tokens[r];
      if (got.tokens[r] != want_tok || got.pos[r] != src.pos[r] || got.slot[r] != src.slot[r] ||
          got.sess[r] != src.sess[r])
        ++err;
    }
    for (int k = 0; k < ns; ++k) {
      if (got.samp[k].seed != src.samp[k].seed || got.samp[k].top_k != src.samp[k].top_k) ++err;
    }
    ++step;
  }
  uint32_t ctr_end = 0;
  CUDA_CHECK(cudaMemcpy(&ctr_end, d_ctr, sizeof(ctr_end), cudaMemcpyDeviceToHost));
  if (ctr_end != step) ++err;
  expect(err == 0, "k_step_in compact active-B copy + negative fb resolve + counter across 16 ugly R (3..896)");

  cudaFreeHost(h_ring);
  cudaFree(d_in);
  cudaFree(d_fb);
  cudaFree(d_ctr);
}

// -----------------------------------------------------------------------------
// [3/6] Exhaustive R=1..896 Wide Buckets, Arithmetic Match & 24-bit copy_fit
// -----------------------------------------------------------------------------
void test_wide_buckets_896() {
  std::printf("[3/6] Exhaustive R=1..896 wide buckets, dev_wide_bucket_rows parity & 24-bit copy_fit...\n");
  int err = 0;
  auto arith_bucket = [](int i) {
    if (i < 4) return 20 + 4 * i;
    if (i < 8) return 40 + 8 * (i - 4);
    if (i < 16) return 80 + 16 * (i - 8);
    return 224 + 32 * (i - 16);
  };
  for (int i = 0; i < model::ops::kNumWideBuckets; ++i) {
    if (arith_bucket(i) != model::ops::wide_bucket_rows(i)) ++err;
  }
  if (model::ops::wide_bucket_rows(model::ops::kNumWideBuckets - 1) != model::kMaxRows) ++err;
  if (dspark::kMaxHidden < model::kMaxRows) ++err;

  // Verify exact 0-pad bucket hits at key production concurrencies (c=160..224 x ND=1..3)
  const int exact_hits[] = {160, 176, 192, 224, 384, 480, 576, 640, 672, 704, 768, 896};
  for (int r : exact_hits) {
    if (model::ops::spec_body_rows(r) != r) ++err;
  }
  // Exhaustive R = 1..896 + copy_fit with DSGB10_EXACT_SOLO=136
  for (int R = 1; R <= model::kMaxRows; ++R) {
    const int B = model::ops::spec_body_rows(R);
    if (B < R || B > model::kMaxRows) ++err;
    const int n = model::ops::copy_fit(R - 1, 136);
    if (n < 0 || n > R - 1) ++err;
    if (1 + n > model::kDecodeRows) {
      const int bi = model::ops::spec_body(1 + n) - model::kDecodeRows;
      if (bi >= 24 || !((136 >> bi) & 1)) ++err;
    }
  }
  expect(err == 0, "R=1..896 bucket staircase, dev_wide_bucket_rows arithmetic, 0-pad hits (incl. 768,896), copy_fit(136)");
}

// -----------------------------------------------------------------------------
// [4/6] gemm_bf16x_head (Balanced Split) & masked2d (BG=12) Parity (M=3..896)
// -----------------------------------------------------------------------------
void test_bf16x_head_and_masked2d(cudaStream_t st) {
  std::printf("[4/6] gemm_bf16x_head (zero-spill balanced split) & masked2d (BG=12) parity (M=3..896)...\n");
  constexpr int N = 256, K = 5120;
  constexpr int kMaxM = model::kMaxRows;
  uint32_t rng = 0xB16F00Du;
  std::vector<uint16_t> h_Wraw((size_t)N * K);
  for (size_t i = 0; i < h_Wraw.size(); ++i) h_Wraw[i] = h_f2bf(rand_f(rng, 0.25f));
  uint8_t* d_Wraw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_Wraw, h_Wraw.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_Wraw, h_Wraw.data(), h_Wraw.size() * 2, cudaMemcpyHostToDevice));
  size_t coded_bytes = 0;
  int raw_tiles = 0;
  uint8_t* d_W = dsk::bf16x_encode(d_Wraw, N, K, &coded_bytes, &raw_tiles, st);
  CUDA_CHECK(cudaStreamSynchronize(st));

  std::vector<uint16_t> h_x((size_t)kMaxM * K), h_nw(K);
  for (int i = 0; i < K; ++i) h_nw[i] = h_f2bf(1.0f);
  for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = h_f2bf(rand_f(rng, 1.0f));

  __nv_bfloat16 *d_x = nullptr, *d_nw = nullptr, *d_pre = nullptr;
  float *d_y_dense = nullptr, *d_y_mask = nullptr, *d_y_full = nullptr, *d_y_split = nullptr;
  uint64_t* d_mask = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_nw, K * 2));
  CUDA_CHECK(cudaMalloc(&d_pre, h_x.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_y_dense, (size_t)kMaxM * N * 4));
  CUDA_CHECK(cudaMalloc(&d_y_mask, (size_t)kMaxM * N * 4));
  CUDA_CHECK(cudaMalloc(&d_y_full, (size_t)kMaxM * N * 4));
  CUDA_CHECK(cudaMalloc(&d_y_split, (size_t)kMaxM * N * 4));
  CUDA_CHECK(cudaMalloc(&d_mask, (N / 8) * sizeof(uint64_t)));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), K * 2, cudaMemcpyHostToDevice));

  int dense_err = 0, mask_bit_diffs = 0, unmasked_corrupt = 0, split_diffs = 0, nan_cnt = 0;
  for (int M : kUglyRs) {
    dsk::gemm_bf16x_head(d_x, d_nw, 1e-20f, M, d_W, N, K, d_y_dense, d_pre, st);
    const int G = (M + 15) / 16;
    const uint64_t full_mask = (G >= 64) ? ~0ull : ((1ull << G) - 1ull);
    // 100%-full masked2d reference (exercises 8-warp split-K across all groups)
    std::vector<uint64_t> h_full(N / 8, full_mask);
    CUDA_CHECK(cudaMemcpyAsync(d_mask, h_full.data(), h_full.size() * 8, cudaMemcpyHostToDevice, st));
    dsk::gemm_bf16x_head_masked2d(d_pre, M, d_W, N, K, d_mask, d_y_full, st);

    // Sparse / multi-pass masks: empty, 1-grp, 4-grp, 12-grp (1 BG=12 pass), 13-grp (2-pass), checkerboard, full
    std::vector<uint64_t> h_mask(N / 8, 0ull);
    for (int t = 0; t < N / 8; ++t) {
      if (t % 7 == 0) h_mask[t] = 0ull;
      else if (t % 7 == 1) h_mask[t] = 1ull;
      else if (t % 7 == 2) h_mask[t] = full_mask & 0xFull;
      else if (t % 7 == 3) h_mask[t] = full_mask & 0xFFFull;
      else if (t % 7 == 4) h_mask[t] = full_mask & 0x1FFFull;
      else if (t % 7 == 5) h_mask[t] = full_mask & 0x5555555555555555ull;
      else h_mask[t] = full_mask;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * 8, cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemsetAsync(d_y_mask, 0x5A, (size_t)M * N * 4, st));
    dsk::gemm_bf16x_head_masked2d(d_pre, M, d_W, N, K, d_mask, d_y_mask, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    std::vector<float> yd((size_t)M * N), yf((size_t)M * N), ym((size_t)M * N);
    CUDA_CHECK(cudaMemcpy(yd.data(), d_y_dense, yd.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(yf.data(), d_y_full, yf.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(ym.data(), d_y_mask, ym.size() * 4, cudaMemcpyDeviceToHost));
    for (int m = 0; m < M; ++m) {
      const int grp = m / 16;
      for (int n = 0; n < N; ++n) {
        const float vd = yd[(size_t)m * N + n];
        const float vf = yf[(size_t)m * N + n];
        const float vm = ym[(size_t)m * N + n];
        if (!std::isfinite(vd) || !std::isfinite(vf)) ++nan_cnt;
        if (fabsf(vd - vf) > 1e-3f) ++dense_err;
        const bool active = ((h_mask[n / 8] >> grp) & 1ull) != 0;
        if (active) {
          if (f2u(vf) != f2u(vm)) ++mask_bit_diffs;  // exact 0-ULP bit parity across nb=1/<=4/BG=12 passes!
        } else {
          if (f2u(vm) != 0x5A5A5A5Au) ++unmasked_corrupt;
        }
      }
    }

    // For M > 640, also prove balanced split rows match standalone single-chunk gemm_bf16x_head bit-for-bit!
    if (M > 640) {
      const int m0 = ((M + 1) / 2 + 15) & ~15;
      const int m1 = M - m0;
      dsk::gemm_bf16x_head(d_x, d_nw, 1e-20f, m0, d_W, N, K, d_y_split, d_pre, st);
      dsk::gemm_bf16x_head(d_x + (size_t)m0 * K, d_nw, 1e-20f, m1, d_W, N, K, d_y_split + (size_t)m0 * N, d_pre, st);
      CUDA_CHECK(cudaStreamSynchronize(st));
      std::vector<float> ys((size_t)M * N);
      CUDA_CHECK(cudaMemcpy(ys.data(), d_y_split, ys.size() * 4, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < yd.size(); ++i)
        if (f2u(yd[i]) != f2u(ys[i])) ++split_diffs;
    }
  }

  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "gemm_bf16x_head (M=3..896 split) & masked2d (BG=12): dense_err=%d mask_bit_diffs=%d unmasked=%d split_diffs=%d nan=%d",
                dense_err, mask_bit_diffs, unmasked_corrupt, split_diffs, nan_cnt);
  expect(dense_err == 0 && mask_bit_diffs == 0 && unmasked_corrupt == 0 && split_diffs == 0 && nan_cnt == 0, msg);

  cudaFree(d_Wraw);
  cudaFree(d_x);
  cudaFree(d_nw);
  cudaFree(d_pre);
  cudaFree(d_W);
  cudaFree(d_y_dense);
  cudaFree(d_y_mask);
  cudaFree(d_y_full);
  cudaFree(d_y_split);
  cudaFree(d_mask);
}

// -----------------------------------------------------------------------------
// [5/6] Zero-Stack allreduce_bulk_hc & allreduce_bulk_hc_strip Parity (R=3..896)
// -----------------------------------------------------------------------------
void test_zero_stack_allreduce(comm::Ring& ring, cudaStream_t st) {
  std::printf("[5/6] Zero-stack allreduce_bulk_hc & 4x strip bit-exact parity (R=3..896)...\n");
  constexpr int kMaxR = model::kMaxRows, D = model::kDim, H = model::kHc;
  uint32_t rng = 0x57AC000u;
  std::vector<float> h_pf((size_t)kMaxR * D);
  std::vector<uint16_t> h_pb((size_t)kMaxR * D), h_res((size_t)kMaxR * H * D);
  std::vector<float> h_post((size_t)kMaxR * H), h_pre((size_t)kMaxR * H), h_comb((size_t)kMaxR * H * H);
  // 100% distinct random partials, res, post, pre, comb per (r, c, d).
  // Under kLoopProxy (single-rank loopback with zero peer recv buffers), in each chunk of length `len`
  // quarter 0 (rank 0) sums (p0 + 0 + 0 + 0) = p0, while quarters 1..3 (ranks 1..3 recv) are 0.
  for (size_t i = 0; i < h_pf.size(); ++i) {
    h_pf[i] = rand_f(rng, 0.5f);
    h_pb[i] = h_f2bf(h_pf[i]);
  }
  for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = h_f2bf(rand_f(rng, 0.5f));
  for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = rand_f(rng, 0.5f);
  for (size_t i = 0; i < h_pre.size(); ++i) h_pre[i] = rand_f(rng, 0.5f);
  for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = rand_f(rng, 0.25f);

  float *d_pf = nullptr, *d_post = nullptr, *d_pre = nullptr, *d_comb = nullptr;
  __nv_bfloat16 *d_pb = nullptr, *d_res = nullptr, *d_str1 = nullptr, *d_yr1 = nullptr, *d_sub1 = nullptr;
  __nv_bfloat16 *d_str2 = nullptr, *d_yr2 = nullptr, *d_sub2 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_pf, h_pf.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_pb, h_pb.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_res, h_res.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_post, h_post.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_pre, h_pre.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_comb, h_comb.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_str1, h_res.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_yr1, h_pb.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_sub1, h_pb.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_str2, h_res.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_yr2, h_pb.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_sub2, h_pb.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_pf, h_pf.data(), h_pf.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pb, h_pb.data(), h_pb.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), h_res.size() * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_post, h_post.data(), h_post.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pre, h_pre.data(), h_pre.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * 4, cudaMemcpyHostToDevice));

  const comm::DevChannel ch = ring.dev();
  int mono_diffs = 0, strip_diffs = 0;
  const int test_Rs[] = {3, 17, 68, 137, 224, 641, 700, 768, 896};
  auto check_exact = [&](int R, bool f32, bool bf16_wire, int cols, int col0,
                         const std::vector<uint16_t>& s_got, const std::vector<uint16_t>& y_got,
                         const std::vector<uint16_t>& u_got, int& diffs) {
    const bool wire_bf16 = !f32 || bf16_wire;
    const size_t elem_bytes = wire_bf16 ? 2 : 4;
    const size_t chunk = wire_bf16 ? (ch.cap & ~63u) : (ch.cap & ~127u);
    const size_t chunk_elems = chunk / elem_bytes;
    const size_t total_elems = (size_t)R * cols;
    // Check 4 rows spanning chunk/quarter boundaries (0, R/3, 2*R/3, R-1)
    const int check_rows[4] = {0, R / 3, (2 * R) / 3, R - 1};
    for (int r : check_rows) {
      for (int dc = 0; dc < cols; ++dc) {
        const int d = col0 + dc;
        const size_t elem = (size_t)r * cols + dc;
        const size_t ci = elem / chunk_elems;
        const size_t off_in_chunk = elem - ci * chunk_elems;
        const size_t len_elems = std::min(chunk_elems, total_elems - ci * chunk_elems);
        const bool in_q0 = off_in_chunk < (len_elems / 4);
        uint16_t sv = 0;
        if (in_q0) {
          float p0 = f32 ? (bf16_wire ? h_bf2f(h_f2bf(h_pf[(size_t)r * D + d])) : h_pf[(size_t)r * D + d])
                         : h_bf2f(h_pb[(size_t)r * D + d]);
          sv = h_f2bf(((p0 + 0.f) + 0.f) + 0.f);
        }
        if (u_got[(size_t)r * D + d] != sv) ++diffs;
        const float vm = h_bf2f(sv);
        float x[4];
        for (int c = 0; c < 4; ++c) x[c] = h_bf2f(h_res[((size_t)r * 4 + c) * D + d]);
        float yv[4];
        const float* cb = h_comb.data() + r * 16;
        for (int c = 0; c < 4; ++c) {
          float a = (cb[c] * x[0] + cb[4 + c] * x[1]) + cb[8 + c] * x[2];
          a = a + cb[12 + c] * x[3];
          uint16_t yb = h_f2bf(h_post[r * 4 + c] * vm + a);
          if (s_got[((size_t)r * 4 + c) * D + d] != yb) ++diffs;
          yv[c] = h_bf2f(yb);
        }
        float q = (h_pre[r * 4 + 0] * yv[0] + h_pre[r * 4 + 1] * yv[1]) + h_pre[r * 4 + 2] * yv[2];
        q = q + h_pre[r * 4 + 3] * yv[3];
        if (y_got[(size_t)r * D + d] != h_f2bf(q)) ++diffs;
      }
    }
  };
  for (int R : test_Rs) {
    for (int mode = 0; mode < 3; ++mode) {
      const bool f32 = (mode != 0);
      const bool bf16_wire = (mode != 2);
      const void* part = f32 ? (const void*)d_pf : (const void*)d_pb;
      model::ops::allreduce_bulk_hc(ch, part, f32, bf16_wire, R, d_res, d_post, d_comb, d_pre, d_str1, d_yr1, d_sub1, st);
      for (int c = 0; c < 4; ++c) {
        model::ops::allreduce_bulk_hc_strip(ch, part, f32, bf16_wire, R, c * 1280, 1280, D, d_res, d_post, d_comb, d_pre,
                                            d_str2, d_yr2, d_sub2, 12, st);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<uint16_t> s1((size_t)R * H * D), s2((size_t)R * H * D);
      std::vector<uint16_t> y1((size_t)R * D), y2((size_t)R * D), u1((size_t)R * D), u2((size_t)R * D);
      CUDA_CHECK(cudaMemcpy(s1.data(), d_str1, s1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(s2.data(), d_str2, s2.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(y1.data(), d_yr1, y1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(y2.data(), d_yr2, y2.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(u1.data(), d_sub1, u1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(u2.data(), d_sub2, u2.size() * 2, cudaMemcpyDeviceToHost));
      check_exact(R, f32, bf16_wire, D, 0, s1, y1, u1, mono_diffs);
      for (int c = 0; c < 4; ++c) check_exact(R, f32, bf16_wire, 1280, c * 1280, s2, y2, u2, strip_diffs);
    }
  }
  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "Zero-stack allreduce_bulk_hc & 4x strip (3 modes x 9 ugly R up to 896): mono_diffs=%d strip_diffs=%d",
                mono_diffs, strip_diffs);
  expect(mono_diffs == 0 && strip_diffs == 0, msg);

  cudaFree(d_pf);
  cudaFree(d_pb);
  cudaFree(d_res);
  cudaFree(d_post);
  cudaFree(d_pre);
  cudaFree(d_comb);
  cudaFree(d_str1);
  cudaFree(d_yr1);
  cudaFree(d_sub1);
  cudaFree(d_str2);
  cudaFree(d_yr2);
  cudaFree(d_sub2);
}

// -----------------------------------------------------------------------------
// [6/6] Wide Roofline Kernels 0-Bit-Drift Parity (moe_prefill, gate, wqa, sh_w13)
// -----------------------------------------------------------------------------
void test_wide_roofline_bit_exact(cudaStream_t st) {
  std::printf("[6/6] Wide roofline kernels 0-bit-drift parity (moe_prefill, gate_bf16, wqa+wkv, sh_w13, R=17..896)...\n");
  constexpr int kMaxR = model::kMaxRows, K = 5120, I = 576;
  uint32_t rng = 0x200F11E0u;

  // 6a. gate_bf16 (N=384 & N=128): def 128x128 vs gate_m=256 (32x32<=384, 64x64<=1024)
  int gate_diffs = 0;
  {
    std::vector<uint16_t> hx((size_t)kMaxR * K), hw((size_t)384 * K);
    for (auto& v : hx) v = h_f2bf(rand_f(rng, 0.5f));
    for (auto& v : hw) v = h_f2bf(rand_f(rng, 0.25f));
    __nv_bfloat16* dx = nullptr;
    uint8_t* dw = nullptr;
    float *y0 = nullptr, *y1 = nullptr;
    CUDA_CHECK(cudaMalloc(&dx, hx.size() * 2));
    CUDA_CHECK(cudaMalloc(&dw, hw.size() * 2));
    CUDA_CHECK(cudaMalloc(&y0, (size_t)kMaxR * 384 * 4));
    CUDA_CHECK(cudaMalloc(&y1, (size_t)kMaxR * 384 * 4));
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    for (int N : {384, 128}) {
      for (int R : {17, 68, 137, 224, 320, 384, 512, 641, 700, 768, 896}) {
        dsk::PrefillTuning t0{};
        dsk::prefill_tuning(t0);
        dsk::gemm_bf16_p(dx, R, dw, N, K, y0, st);
        dsk::PrefillTuning t1{};
        t1.gate_m = 256;
        dsk::prefill_tuning(t1);
        dsk::gemm_bf16_p(dx, R, dw, N, K, y1, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<uint32_t> h0((size_t)R * N), h1((size_t)R * N);
        CUDA_CHECK(cudaMemcpy(h0.data(), y0, h0.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h1.data(), y1, h1.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h0.size(); ++i)
          if (h0[i] != h1[i]) ++gate_diffs;
      }
    }
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(y0);
    cudaFree(y1);
  }

  // 6b. wqa+wkv (N=320+128) & sh_w13 SwiGLU (N=576): 32x64 vs 128x64 / 128x128
  int fp8_diffs = 0, swiglu_diffs = 0;
  {
    uint8_t *xq, *xs, *w1, *s1, *w3, *s3, *hq0, *hs0, *hq1, *hs1;
    __nv_bfloat16 *o0, *o1, *o2, *o3;
    CUDA_CHECK(cudaMalloc(&xq, (size_t)kMaxR * K));
    CUDA_CHECK(cudaMalloc(&xs, (size_t)kMaxR * (K / 32)));
    CUDA_CHECK(cudaMalloc(&w1, (size_t)I * K));
    CUDA_CHECK(cudaMalloc(&s1, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&w3, (size_t)I * K));
    CUDA_CHECK(cudaMalloc(&s3, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&o0, (size_t)kMaxR * 320 * 2));
    CUDA_CHECK(cudaMalloc(&o1, (size_t)kMaxR * 128 * 2));
    CUDA_CHECK(cudaMalloc(&o2, (size_t)kMaxR * 320 * 2));
    CUDA_CHECK(cudaMalloc(&o3, (size_t)kMaxR * 128 * 2));
    CUDA_CHECK(cudaMalloc(&hq0, (size_t)kMaxR * I));
    CUDA_CHECK(cudaMalloc(&hs0, (size_t)kMaxR * (I / 32)));
    CUDA_CHECK(cudaMalloc(&hq1, (size_t)kMaxR * I));
    CUDA_CHECK(cudaMalloc(&hs1, (size_t)kMaxR * (I / 32)));
    std::vector<uint8_t> buf((size_t)kMaxR * K);
    for (auto& b : buf) b = (uint8_t)((xorshift32(rng) & 0x3F) | 0x10);
    CUDA_CHECK(cudaMemcpy(xq, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(xs, 126, (size_t)kMaxR * (K / 32)));
    CUDA_CHECK(cudaMemcpy(w1, buf.data(), (size_t)I * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(w3, buf.data() + 1024, (size_t)I * K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(s1, 126, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMemset(s3, 126, (size_t)(I / 32) * (K / 32)));

    for (int R : {17, 68, 137, 224, 320, 384, 512, 641, 700, 768, 896}) {
      dsk::Fp8Seg seg_a[2] = {{w1, s1, o0, 320}, {w3, s3, o1, 128}};
      dsk::Fp8Seg seg_b[2] = {{w1, s1, o2, 320}, {w3, s3, o3, 128}};
      dsk::PrefillTuning ta{};
      ta.fp8 = 1;  // forces 128x64 path
      dsk::prefill_tuning(ta);
      dsk::gemm_fp8_p(xq, xs, R, seg_a, 2, K, st);
      dsk::PrefillTuning tb{};  // Wave 3B auto 32x64 for narrow N
      dsk::prefill_tuning(tb);
      dsk::gemm_fp8_p(xq, xs, R, seg_b, 2, K, st);

      dsk::PrefillTuning ts0{};
      dsk::prefill_tuning(ts0);
      dsk::gemm_fp8_swiglu_p(xq, xs, R, w1, s1, w3, s3, I, K, hq0, hs0, st);
      dsk::PrefillTuning ts1{};
      ts1.sh_m = 256;
      dsk::prefill_tuning(ts1);
      dsk::gemm_fp8_swiglu_p(xq, xs, R, w1, s1, w3, s3, I, K, hq1, hs1, st);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<uint16_t> a0((size_t)R * 320), b0((size_t)R * 320), a1((size_t)R * 128), b1((size_t)R * 128);
      CUDA_CHECK(cudaMemcpy(a0.data(), o0, a0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b0.data(), o2, b0.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(a1.data(), o1, a1.size() * 2, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(b1.data(), o3, b1.size() * 2, cudaMemcpyDeviceToHost));
      if (a0 != b0 || a1 != b1) ++fp8_diffs;

      std::vector<uint8_t> q0((size_t)R * I), q1((size_t)R * I), sc0((size_t)R * (I / 32)), sc1((size_t)R * (I / 32));
      CUDA_CHECK(cudaMemcpy(q0.data(), hq0, q0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(q1.data(), hq1, q1.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sc0.data(), hs0, sc0.size(), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sc1.data(), hs1, sc1.size(), cudaMemcpyDeviceToHost));
      if (q0 != q1 || sc0 != sc1) ++swiglu_diffs;
    }
    cudaFree(xq); cudaFree(xs); cudaFree(w1); cudaFree(s1); cudaFree(w3); cudaFree(s3);
    cudaFree(o0); cudaFree(o1); cudaFree(o2); cudaFree(o3);
    cudaFree(hq0); cudaFree(hs0); cudaFree(hq1); cudaFree(hs1);
  }

  // 6c. moe_prefill: BM=16 vs BM=32 vs BM=64 & upf=0 vs upf=1 across partial + multi-tile ugly R (17..896)
  int moe_diffs = 0;
  {
    const int E_test = 64;  // keeps sanitizer & test fast while exercising partial & multi-64-row expert tiles
    uint8_t *xq, *xs, *w1, *s1, *w3, *s3, *w2, *s2, *shw1, *shs1, *shw3, *shs3, *shw2, *shs2, *ws;
    int* idx;
    float *wts, *y16, *y32, *y64;
    CUDA_CHECK(cudaMalloc(&xq, (size_t)kMaxR * K));
    CUDA_CHECK(cudaMalloc(&xs, (size_t)kMaxR * (K / 32)));
    CUDA_CHECK(cudaMalloc(&w1, (size_t)E_test * I * K / 2));
    CUDA_CHECK(cudaMalloc(&s1, (size_t)E_test * I * (K / 32)));
    CUDA_CHECK(cudaMalloc(&w3, (size_t)E_test * I * K / 2));
    CUDA_CHECK(cudaMalloc(&s3, (size_t)E_test * I * (K / 32)));
    CUDA_CHECK(cudaMalloc(&w2, (size_t)E_test * K * I / 2));
    CUDA_CHECK(cudaMalloc(&s2, (size_t)E_test * K * (I / 32)));
    CUDA_CHECK(cudaMalloc(&shw1, (size_t)I * K));
    CUDA_CHECK(cudaMalloc(&shs1, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&shw3, (size_t)I * K));
    CUDA_CHECK(cudaMalloc(&shs3, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMalloc(&shw2, (size_t)K * I));
    CUDA_CHECK(cudaMalloc(&shs2, (size_t)(K / 32) * (I / 32)));
    CUDA_CHECK(cudaMalloc(&ws, dsk::moe_prefill_workspace_bytes(kMaxR, E_test)));
    CUDA_CHECK(cudaMalloc(&idx, (size_t)kMaxR * 6 * 4));
    CUDA_CHECK(cudaMalloc(&wts, (size_t)kMaxR * 6 * 4));
    CUDA_CHECK(cudaMalloc(&y16, (size_t)kMaxR * K * 4));
    CUDA_CHECK(cudaMalloc(&y32, (size_t)kMaxR * K * 4));
    CUDA_CHECK(cudaMalloc(&y64, (size_t)kMaxR * K * 4));

    std::vector<uint8_t> rxq((size_t)kMaxR * K);
    for (auto& b : rxq) b = (uint8_t)((xorshift32(rng) & 0x3F) | 0x10);
    CUDA_CHECK(cudaMemcpy(xq, rxq.data(), rxq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(xs, 125, (size_t)kMaxR * (K / 32)));
    CUDA_CHECK(cudaMemset(w1, 0x23, (size_t)E_test * I * K / 2));
    CUDA_CHECK(cudaMemset(s1, 126, (size_t)E_test * I * (K / 32)));
    CUDA_CHECK(cudaMemset(w3, 0x31, (size_t)E_test * I * K / 2));
    CUDA_CHECK(cudaMemset(s3, 126, (size_t)E_test * I * (K / 32)));
    CUDA_CHECK(cudaMemset(w2, 0x12, (size_t)E_test * K * I / 2));
    CUDA_CHECK(cudaMemset(s2, 126, (size_t)E_test * K * (I / 32)));
    CUDA_CHECK(cudaMemset(shw1, 0x18, (size_t)I * K));
    CUDA_CHECK(cudaMemset(shs1, 126, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMemset(shw3, 0x22, (size_t)I * K));
    CUDA_CHECK(cudaMemset(shs3, 126, (size_t)(I / 32) * (K / 32)));
    CUDA_CHECK(cudaMemset(shw2, 0x14, (size_t)K * I));
    CUDA_CHECK(cudaMemset(shs2, 126, (size_t)(K / 32) * (I / 32)));

    // Skewed routing so experts span 1, 3, 15, 17, 33, 64, 100+ rows!
    std::vector<int> hidx(kMaxR * 6);
    std::vector<float> hwts(kMaxR * 6);
    for (int m = 0; m < kMaxR; ++m) {
      int chosen[6];
      for (int k = 0; k < 6; ++k) {
        int e = (k < 2) ? ((m + k * 3) % 8) : ((m * 11 + k * 7) % E_test);
        for (int p = 0; p < k; ++p)
          if (chosen[p] == e) { e = (e + 1) % E_test; p = -1; }
        chosen[k] = e;
        hidx[m * 6 + k] = e;
        hwts[m * 6 + k] = 0.1f + 0.03f * k;
      }
    }
    CUDA_CHECK(cudaMemcpy(idx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(wts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));

    dsk::MoeWeights mw{};
    mw.w1 = w1; mw.s1 = s1; mw.w3 = w3; mw.s3 = s3; mw.w2 = w2; mw.s2 = s2;
    mw.sh_w1 = shw1; mw.sh_s1 = shs1; mw.sh_w3 = shw3; mw.sh_s3 = shs3; mw.sh_w2 = shw2; mw.sh_s2 = shs2;

    for (int R : {17, 68, 137, 224, 641, 700, 768, 896}) {
      dsk::PrefillTuning t0{};
      t0.upf = 0;
      dsk::prefill_tuning(t0);
      dsk::MoePCfg c16{}; c16.tile_rows = 16;
      dsk::moe_prefill(xq, xs, R, idx, wts, E_test, mw, ws, y16, st, c16);

      dsk::PrefillTuning t1{};  // default upf=1
      dsk::prefill_tuning(t1);
      dsk::MoePCfg c32{}; c32.tile_rows = 32;
      dsk::moe_prefill(xq, xs, R, idx, wts, E_test, mw, ws, y32, st, c32);
      dsk::MoePCfg c64{}; c64.tile_rows = 64;
      dsk::moe_prefill(xq, xs, R, idx, wts, E_test, mw, ws, y64, st, c64);
      CUDA_CHECK(cudaStreamSynchronize(st));

      std::vector<uint32_t> h16((size_t)R * K), h32((size_t)R * K), h64((size_t)R * K);
      CUDA_CHECK(cudaMemcpy(h16.data(), y16, h16.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h32.data(), y32, h32.size() * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(h64.data(), y64, h64.size() * 4, cudaMemcpyDeviceToHost));
      if (h16 != h32 || h16 != h64) ++moe_diffs;
    }
    cudaFree(xq); cudaFree(xs); cudaFree(w1); cudaFree(s1); cudaFree(w3); cudaFree(s3); cudaFree(w2); cudaFree(s2);
    cudaFree(shw1); cudaFree(shs1); cudaFree(shw3); cudaFree(shs3); cudaFree(shw2); cudaFree(shs2);
    cudaFree(ws); cudaFree(idx); cudaFree(wts); cudaFree(y16); cudaFree(y32); cudaFree(y64);
  }

  dsk::PrefillTuning reset{};
  dsk::prefill_tuning(reset);

  char msg[256];
  std::snprintf(msg, sizeof(msg),
                "Wide roofline 0-bit-drift parity (R=17..896): gate_diffs=%d wqa_diffs=%d swiglu_diffs=%d moe_diffs=%d",
                gate_diffs, fp8_diffs, swiglu_diffs, moe_diffs);
  expect(gate_diffs == 0 && fp8_diffs == 0 && swiglu_diffs == 0 && moe_diffs == 0, msg);
}

// ============================================================================================================
// [7/7] Bug #14 Regression Gate: k_step_in Global-Memory *counter WAR Race + Poisoned-Next-Slot Torture
// ============================================================================================================
void test_bug14_step_in_counter_war_race(cudaStream_t st) {
  std::printf("[7/7] Bug #14 k_step_in *counter WAR race + poisoned-next-slot torture (512 iters, R=128..896)...\n");
  model::ops::StepIn* h_ring = nullptr;
  CUDA_CHECK(cudaHostAlloc(&h_ring, model::ops::kInSlots * sizeof(model::ops::StepIn), cudaHostAllocMapped));
  model::ops::StepIn* d_in = nullptr;
  uint32_t* d_ctr = nullptr;
  int32_t* d_fb = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_fb, model::kMaxRows * sizeof(int32_t)));
  std::vector<int32_t> h_fb(model::kMaxRows);
  for (int i = 0; i < model::kMaxRows; ++i) h_fb[i] = 40000 + i;
  CUDA_CHECK(cudaMemcpy(d_fb, h_fb.data(), h_fb.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(uint32_t)));

  // Concurrent noise stream mimicking spill D2H DMA contention during warp scheduling
  cudaStream_t st_noise = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st_noise, cudaStreamNonBlocking));
  void* d_noise = nullptr;
  void* h_noise = nullptr;
  constexpr size_t kNoiseBytes = 8u << 20;
  CUDA_CHECK(cudaMalloc(&d_noise, kNoiseBytes));
  CUDA_CHECK(cudaHostAlloc(&h_noise, kNoiseBytes, cudaHostAllocDefault));
  CUDA_CHECK(cudaMemset(d_noise, 0x5A, kNoiseBytes));

  const int rlist[] = {128, 131, 144, 208, 219, 224, 235, 256, 384, 512, 640, 754, 768, 896};
  constexpr int kIters = 512;
  int errs = 0;
  model::ops::StepIn got{};
  for (int it = 0; it < kIters; ++it) {
    const int R = rlist[it % (int)(sizeof(rlist) / sizeof(rlist[0]))];
    const int B = model::ops::spec_body_rows(R);
    const int ns = std::min(R, model::ops::kMaxSess);
    const int slot = it % model::ops::kInSlots;
    const int next_slot = (it + 1) % model::ops::kInSlots;

    // Poison next_slot with illegal feedback indices (-999999 -> instant illegal memory access if any warp reads next_slot!)
    model::ops::StepIn& bad = h_ring[next_slot];
    bad.rows = model::kMaxRows;
    bad.nsess = model::ops::kMaxSess;
    bad.step = 0xDEAD0000u + (uint32_t)it;
    bad.spec = model::ops::kSpecVerify;
    bad.sbatch = 1;
    for (int r = 0; r < model::kMaxRows; ++r) {
      bad.tokens[r] = -999999;  // fb[999998] -> immediate OOB fault on race!
      bad.pos[r] = 0x7FFF0000 + r;
      bad.slot[r] = 0x7FFF0000 + r;
      bad.sess[r] = 0x7FFF0000 + r;
    }

    // Populate active slot cleanly
    model::ops::StepIn& cur = h_ring[slot];
    cur.rows = R;
    cur.nsess = ns;
    cur.step = (uint32_t)it;
    cur.spec = model::ops::kSpecOff;
    cur.sbatch = 77;
    cur.e_wait[0] = 1000ull + (uint64_t)it * 2;
    cur.e_wait[1] = 1001ull + (uint64_t)it * 2;
    for (int r = 0; r < B; ++r) {
      cur.tokens[r] = (r < R) ? ((r % 5 == 0) ? (-1 - (r % model::kMaxRows)) : (1000 + it * 7 + r)) : 0;
      cur.pos[r] = 50 + (r < R ? r : R - 1);
      cur.slot[r] = (r < R ? r : R - 1) % 32;
      cur.sess[r] = (r < R ? r : R - 1) % ns;
    }
    for (int k = 0; k < ns; ++k) {
      cur.samp[k].seed = 12345ull + (uint64_t)it * 1024 + k;
      cur.samp[k].temperature = 0.0f;
      cur.samp[k].top_p = 1.0f;
      cur.samp[k].top_k = 0;
      cur.samp[k].n_top = 0;
    }

    CUDA_CHECK(cudaMemcpyAsync(h_noise, d_noise, kNoiseBytes, cudaMemcpyDeviceToHost, st_noise));
    model::ops::step_in(h_ring, d_ctr, d_fb, d_in, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(&got, d_in, sizeof(got), cudaMemcpyDeviceToHost));
    if (got.rows != R || got.nsess != ns || got.step != (uint32_t)it || got.sbatch != 0 ||
        got.spec != model::ops::kSpecOff || got.e_wait[0] != cur.e_wait[0] || got.e_wait[1] != cur.e_wait[1]) {
      ++errs;
      break;
    }
    for (int r = 0; r < B; ++r) {
      const int32_t exp_tok = (r < R && (r % 5 == 0)) ? h_fb[r % model::kMaxRows] : cur.tokens[r];
      if (got.tokens[r] != exp_tok || got.pos[r] != cur.pos[r] || got.slot[r] != cur.slot[r] || got.sess[r] != cur.sess[r]) {
        ++errs;
        break;
      }
    }
    if (errs) break;
  }
  CUDA_CHECK(cudaStreamSynchronize(st_noise));
  uint32_t ctr_end = 0;
  CUDA_CHECK(cudaMemcpy(&ctr_end, d_ctr, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  if (ctr_end != (uint32_t)kIters) ++errs;

  cudaStreamDestroy(st_noise);
  cudaFree(d_noise);
  cudaFreeHost(h_noise);
  cudaFreeHost(h_ring);
  cudaFree(d_in);
  cudaFree(d_ctr);
  cudaFree(d_fb);

  char msg[160];
  std::snprintf(msg, sizeof(msg), "Bug #14 k_step_in *counter WAR race torture (%d iters, poisoned next-slot): errs=%d ctr=%u",
                kIters, errs, ctr_end);
  expect(errs == 0 && ctr_end == (uint32_t)kIters, msg);
}

// ============================================================================================================
// [8/8] Bug #14B Regression Gate: masked2d (4040 CTAs, 91% dead) -> k_sample<0> (48-SM) No-PDL Deadlock Gate
// ============================================================================================================
void test_bug14b_masked2d_to_wide_sample_no_deadlock(comm::Ring& ring, cudaStream_t st) {
  std::printf("[8/8] Bug #14B masked2d (91%% dead) -> k_sample<0> (48 SMs) no-deadlock torture (R=448,736,896)...\n");
  constexpr int N = model::kVocabPart;
  constexpr int K = model::kDim;
  constexpr int kTiles = N / 8;
  constexpr int kMaxM = model::kMaxRows;
  // Build synthetic coded BF16X head (small, fast, deterministic)
  std::vector<uint16_t> h_wraw((size_t)N * K, 0);
  for (size_t i = 0; i < h_wraw.size(); i += 17) h_wraw[i] = 0x3C00u;
  uint8_t* d_wraw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_wraw, h_wraw.size() * 2));
  CUDA_CHECK(cudaMemcpy(d_wraw, h_wraw.data(), h_wraw.size() * 2, cudaMemcpyHostToDevice));
  size_t coded_bytes = 0;
  int raw_tiles = 0;
  uint8_t* d_wcoded = dsk::bf16x_encode(d_wraw, N, K, &coded_bytes, &raw_tiles, st);
  CUDA_CHECK(cudaStreamSynchronize(st));
  cudaFree(d_wraw);

  __nv_bfloat16* d_x = nullptr;
  float* d_logits = nullptr;
  uint64_t* d_mask = nullptr;
  model::ops::StepIn* d_in = nullptr;
  uint64_t* h_ctl = nullptr;
  model::ops::SampleOut* h_out = nullptr;
  int32_t* d_fb = nullptr;
  uint32_t* d_ctr = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, (size_t)kMaxM * K * 2));
  CUDA_CHECK(cudaMalloc(&d_logits, (size_t)kMaxM * N * 4));
  CUDA_CHECK(cudaMalloc(&d_mask, (size_t)kTiles * 8));
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(model::ops::StepIn)));
  CUDA_CHECK(cudaHostAlloc(&h_ctl, 4 * sizeof(uint64_t), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&h_out, model::ops::kOutSlots * sizeof(model::ops::SampleOut), cudaHostAllocMapped));
  CUDA_CHECK(cudaMalloc(&d_fb, kMaxM * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ctr, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_x, 0x3C, (size_t)kMaxM * K * 2));
  CUDA_CHECK(cudaMemset(d_logits, 0, (size_t)kMaxM * N * 4));
  CUDA_CHECK(cudaMemset(d_ctr, 0, sizeof(uint32_t)));
  for (int i = 0; i < 4; ++i) h_ctl[i] = 0;
  std::memset(h_out, 0, model::ops::kOutSlots * sizeof(model::ops::SampleOut));

  // 91% dead tiles (first 32 tiles dead so dead tiles schedule first!), 9% live tiles across all 56 row-groups
  std::vector<uint64_t> h_mask(kTiles, 0ull);
  for (int ti = 32; ti < kTiles; ++ti) {
    if (ti % 11 == 0) h_mask[ti] = (1ull << 56) - 1ull;  // all 896 rows alive on ~9% of tiles
  }
  CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * 8, cudaMemcpyHostToDevice));

  const int rlist[] = {448, 736, 896};
  const comm::DevChannel ch = ring.dev();
  int ok_iters = 0;
  constexpr int kReps = 24;
  for (int it = 0; it < kReps; ++it) {
    const int R = rlist[it % 3];
    model::ops::StepIn hin{};
    hin.rows = R;
    hin.nsess = 1;
    hin.step = (uint32_t)it;
    hin.spec = model::ops::kSpecOff;
    hin.sbatch = 0;
    hin.samp[0] = model::ops::StepSamp{42ull, 0.0f, 1.0f, 0, 0};
    for (int r = 0; r < R; ++r) { hin.tokens[r] = 100 + r; hin.pos[r] = r; hin.slot[r] = 0; hin.sess[r] = 0; }
    CUDA_CHECK(cudaMemcpyAsync(d_in, &hin, sizeof(hin), cudaMemcpyHostToDevice, st));
    dsk::gemm_bf16x_head_masked2d(d_x, R, d_wcoded, N, K, d_mask, d_logits, st);
    model::ops::sample(ch, d_logits, 0, d_in, h_ctl, h_out, d_fb, d_ctr, st, nullptr, R, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(st));
    const uint32_t got_seq = h_out[it % model::ops::kOutSlots].seq;
    if (got_seq == (uint32_t)(it + 1)) ++ok_iters;
  }

  cudaFree(d_wcoded);
  cudaFree(d_x);
  cudaFree(d_logits);
  cudaFree(d_mask);
  cudaFree(d_in);
  cudaFreeHost(h_ctl);
  cudaFreeHost(h_out);
  cudaFree(d_fb);
  cudaFree(d_ctr);

  char msg[160];
  std::snprintf(msg, sizeof(msg), "Bug #14B masked2d(91%% dead) -> k_sample<0>(48 SM) no-deadlock: %d/%d completed", ok_iters, kReps);
  expect(ok_iters == kReps, msg);
}


// ---- Test #9: Bug #14C (NaN Router Clamp + k_moe_bucket/scatter SMEM-wrap Defense + batch_start CED Invariant) ----
void test_bug14c_nan_router_and_batch_start_ced_invariant(cudaStream_t st) {
  std::printf("\n[Test 9] Bug #14C: NaN Router Clamp + k_moe_bucket/scatter Guard + batch_start CED Invariant\n");
  constexpr int E = model::kExperts;
  constexpr int K = dsk::kTopK;
  const int Ms[] = {1, 17, 56, 352};
  int bad_idx = 0, bad_moe = 0;

  float* d_gl = nullptr;
  float* d_bias = nullptr;
  int* d_idx = nullptr;
  float* d_wts = nullptr;
  int* d_sess = nullptr;
  int* d_rows = nullptr;
  CUDA_CHECK(cudaMalloc(&d_gl, (size_t)352 * E * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_bias, (size_t)E * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_idx, (size_t)352 * K * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_wts, (size_t)352 * K * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sess, (size_t)352 * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_rows, sizeof(int)));
  CUDA_CHECK(cudaMemset(d_bias, 0, (size_t)E * sizeof(float)));

  std::vector<float> h_gl(352 * E);
  std::vector<int> h_sess(352);
  for (int r = 0; r < 352; ++r) {
    h_sess[r] = r / 4;
    for (int e = 0; e < E; ++e) {
      if (r % 5 == 0) h_gl[r * E + e] = std::numeric_limits<float>::quiet_NaN();
      else if (r % 5 == 1) h_gl[r * E + e] = -std::numeric_limits<float>::infinity();
      else h_gl[r * E + e] = 0.01f * ((r * 13 + e * 7) % 100 - 50);
    }
  }
  CUDA_CHECK(cudaMemcpy(d_gl, h_gl.data(), h_gl.size() * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_sess, h_sess.data(), h_sess.size() * sizeof(int), cudaMemcpyHostToDevice));

  for (int M : Ms) {
    CUDA_CHECK(cudaMemcpy(d_rows, &M, sizeof(int), cudaMemcpyHostToDevice));
    dsk::router_topk(d_gl, d_bias, M, E, d_idx, d_wts, 2.5f, st);
    CUDA_CHECK(cudaStreamSynchronize(st));
    std::vector<int> hi(M * K);
    CUDA_CHECK(cudaMemcpy(hi.data(), d_idx, hi.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int v : hi) if (v < 0 || v >= E) ++bad_idx;
    dsk::router_topk_oea(d_gl, d_bias, M, E, d_idx, d_wts, 2.5f, 2, 24, st, d_sess, d_rows);
    CUDA_CHECK(cudaStreamSynchronize(st));
    CUDA_CHECK(cudaMemcpy(hi.data(), d_idx, hi.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int v : hi) if (v < -1 || v >= E) ++bad_idx;
  }

  // Directly poison idx with 1<<30 (old 32-bit SMEM wrap trigger), -1, 384, 1024, INT_MAX -> run k_moe_bucket + k_moe_scatter
  {
    const int M = 56, P = M * K;
    std::vector<int> poison(P);
    const int bad_vals[6] = {1 << 30, -1, E, 1024, 0x7fffffff, 7};
    for (int i = 0; i < P; ++i) poison[i] = bad_vals[i % 6];
    CUDA_CHECK(cudaMemcpy(d_idx, poison.data(), P * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_wts, 0, P * sizeof(float)));
    void* pws = nullptr;
    CUDA_CHECK(cudaMalloc(&pws, dsk::moe_prefill_workspace_bytes(M, E)));
    uint8_t* xq = nullptr; uint8_t* xs = nullptr; float* y = nullptr;
    CUDA_CHECK(cudaMalloc(&xq, (size_t)M * model::kDim));
    CUDA_CHECK(cudaMalloc(&xs, (size_t)M * (model::kDim / 32)));
    CUDA_CHECK(cudaMalloc(&y, (size_t)M * model::kDim * sizeof(float)));
    dsk::MoeWeights mw{};
    dsk::MoePCfg mc{};
    mc.phases = 1;  // k_moe_bucket + k_moe_scatter
    mc.tile_rows = 16;
    dsk::moe_prefill(xq, xs, M, d_idx, d_wts, E, mw, pws, y, st, mc);
    if (cudaStreamSynchronize(st) != cudaSuccess) ++bad_moe;
    cudaFree(pws); cudaFree(xq); cudaFree(xs); cudaFree(y);
  }

  // Host simulation of batch_start CED-promise partitioning across 100 adversarial mixes
  int ced_violations = 0;
  constexpr int kReplay = 128, bp_max_len = 1024, pcap = 8192, kPoolMax = model::kPoolBlocks * 8;
  for (int trial = 0; trial < 100; ++trial) {
    const int N = 4 + (trial % 40);
    std::vector<int> pos0(N), len(N);
    std::vector<bool> needs_ced(N, false);
    int max_len = 0, total_tok = 0, n_ced_need = 0;
    bool any_needs_ced = false;
    for (int k = 0; k < N; ++k) {
      if (k % 5 == 0) {
        pos0[k] = 3072; len[k] = 468; needs_ced[k] = true; any_needs_ced = true;
      } else if (k == 1) {
        pos0[k] = 0; len[k] = (trial & 1) ? 3540 : 12000; needs_ced[k] = false;
      } else {
        pos0[k] = 0; len[k] = 32 + (k * 19) % 400; needs_ced[k] = false;
      }
      max_len = std::max(max_len, len[k]);
      total_tok += len[k];
      if (len[k] >= kReplay) ++n_ced_need;
    }
    const bool use_packed = any_needs_ced || (N >= 2 && (total_tok >= 256 || n_ced_need > 0) && max_len <= bp_max_len);
    if (!use_packed && any_needs_ced) ++ced_violations;
    for (int k = 0; k < N; ++k) {
      const bool fits = len[k] <= pcap && (pos0[k] + len[k]) <= kPoolMax;
      const bool goes_ced = use_packed && (needs_ced[k] || (len[k] >= kReplay && fits));
      const bool goes_ex = use_packed && !goes_ced && len[k] <= bp_max_len && fits;
      const bool goes_tf = !goes_ced && !goes_ex;
      if (needs_ced[k] && !goes_ced) ++ced_violations;
      if (goes_tf && needs_ced[k]) ++ced_violations;
      if ((goes_ced || goes_ex) && !fits) ++ced_violations;
    }
  }

  cudaFree(d_gl); cudaFree(d_bias); cudaFree(d_idx); cudaFree(d_wts); cudaFree(d_sess); cudaFree(d_rows);
  char msg[180];
  std::snprintf(msg, sizeof(msg), "Bug #14C NaN router clamp + bucket/scatter OOB guard + CED partition: bad_idx=%d bad_moe=%d ced_viol=%d",
                bad_idx, bad_moe, ced_violations);
  expect(bad_idx == 0 && bad_moe == 0 && ced_violations == 0, msg);
}

}  // namespace

int main() {
  std::setbuf(stdout, nullptr);
  std::printf("=== Wave 3B Formal Adversarial Invariant & Real-GPU Parity Suite ===\n");
  cudaStream_t st = nullptr;
  CUDA_CHECK(cudaStreamCreate(&st));
  comm::Options ro{};
  ro.rank = 0;
  ro.cap = 4u << 20;
  ro.mode = comm::Options::kLoopProxy;
  comm::Ring ring(ro);

  test_sample_parity_and_bytes(ring, st);
  test_step_in_compact(st);
  test_wide_buckets_896();
  test_bf16x_head_and_masked2d(st);
  test_zero_stack_allreduce(ring, st);
  test_wide_roofline_bit_exact(st);
  test_bug14_step_in_counter_war_race(st);
  test_bug14b_masked2d_to_wide_sample_no_deadlock(ring, st);
  test_bug14c_nan_router_and_batch_start_ced_invariant(st);

  CUDA_CHECK(cudaStreamDestroy(st));
  std::printf("=== RESULT: %d/%d checks passed (%d failed) ===\n", g_pass, g_pass + g_fail, g_fail);
  return g_fail ? 1 : 0;
}

