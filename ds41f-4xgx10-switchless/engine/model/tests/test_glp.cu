// GLP spec v3 (hc_fold_pre_engram) standalone test: real GGUF load + fail-closed synthetic corruptions,
// GPU 1-copy / 4-copy projection vs FP64 CPU references, mixed-batch per-row kSampGlp masking (0 byte
// diffs on inactive rows) and 4-rank linearity.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include <cuda_runtime.h>

#include "common/check.h"
#include "model/glp.h"
#include "model/ops.h"

using bf16 = model::ops::bf16;

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
  if (!ok) {
    ++g_fail;
    std::printf("FAIL: %s\n", what);
  } else {
    std::printf("ok: %s\n", what);
  }
}

inline uint16_t f2bf_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return (uint16_t)(u >> 16);
}
inline float bf_bits_f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline int bf_ord(uint16_t x) { return (x & 0x8000u) ? (int)(0x8000u - (x & 0x7fffu)) : (int)(0x8000u + x); }
inline int bf_ulp_dist(uint16_t a, uint16_t b) {
  int d = bf_ord(a) - bf_ord(b);
  return d < 0 ? -d : d;
}
inline float det(int i, int salt) {
  uint32_t x = (uint32_t)(i * 2654435761u + salt * 2246822519u + 12345u);
  x ^= x >> 13;
  x *= 0x5bd1e995u;
  x ^= x >> 15;
  return ((int)(x & 0xffff) - 32768) / 32768.0f;
}

void copy_to_dev(void* d, const void* h, size_t bytes) {
  CUDA_CHECK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
}
void copy_to_host(void* h, const void* d, size_t bytes) {
  CUDA_CHECK(cudaMemcpy(h, d, bytes, cudaMemcpyDeviceToHost));
}

std::vector<uint16_t> ref_1copy(const std::vector<uint16_t>& sub, const std::vector<float>& dir, int R, float alpha) {
  std::vector<uint16_t> out = sub;
  const int D = model::kDim;
  for (int r = 0; r < R; ++r) {
    double dot = 0;
    for (int d = 0; d < D; ++d) dot += (double)bf_bits_f(sub[(size_t)r * D + d]) * (double)dir[d];
    for (int d = 0; d < D; ++d) {
      const double v = (double)bf_bits_f(sub[(size_t)r * D + d]) - (double)alpha * dot * (double)dir[d];
      out[(size_t)r * D + d] = f2bf_bits((float)v);
    }
  }
  return out;
}

}  // namespace

// The 4-copy reference implemented cleanly with the direction passed in.
static std::vector<uint16_t> ref_4copy_dir(const std::vector<uint16_t>& x, const std::vector<float>& dir,
                                           const std::vector<float>* pre, int R, float alpha,
                                           std::vector<uint16_t>* yraw_ref) {
  const int D = model::kDim;
  std::vector<uint16_t> out = x;
  if (yraw_ref) yraw_ref->assign((size_t)R * D, 0);
  for (int r = 0; r < R; ++r) {
    double dot = 0;
    const size_t base = (size_t)r * 4 * D;
    for (int d = 0; d < D; ++d) {
      double s = 0;
      for (int c = 0; c < 4; ++c) s += (double)bf_bits_f(x[base + (size_t)c * D + d]);
      const double h = 0.25 * s;
      dot += h * (double)dir[d];
    }
    for (int d = 0; d < D; ++d) {
      const double del = (double)alpha * dot * (double)dir[d];
      uint16_t n[4];
      for (int c = 0; c < 4; ++c) {
        const double v = (double)bf_bits_f(x[base + (size_t)c * D + d]) - del;
        n[c] = f2bf_bits((float)v);
        out[base + (size_t)c * D + d] = n[c];
      }
      if (yraw_ref) {
        const float* p = pre->data() + (size_t)r * 4;
        double a = (double)p[0] * (double)bf_bits_f(n[0]) + (double)p[1] * (double)bf_bits_f(n[1]);
        a += (double)p[2] * (double)bf_bits_f(n[2]);
        a += (double)p[3] * (double)bf_bits_f(n[3]);
        (*yraw_ref)[(size_t)r * D + d] = f2bf_bits((float)a);
      }
    }
  }
  return out;
}

namespace {
struct Gw {
  std::vector<uint8_t> b;
  void u32(uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i)));
  }
  void u64(uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i)));
  }
  void str(const std::string& s) {
    u64(s.size());
    b.insert(b.end(), s.begin(), s.end());
  }
  void kv_str(const char* k, const std::string& v) {
    str(k), u32(8), str(v);
  }
  void kv_u32(const char* k, uint32_t v) {
    str(k), u32(4), u32(v);
  }
  void kv_f32(const char* k, float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    str(k), u32(6), u32(bits);
  }
};

struct SynthSpec {
  std::string mode = "project";
  uint32_t spec_version = 3;
  std::string hook = "hc_fold_pre_engram";
  bool has_lids = true;
  std::string lids = "1";
  bool has_sha = true;
  float alpha_default = 1.f;
  std::string sha;  // empty: compute correct
  std::vector<std::pair<int, std::vector<float>>> tensors;
};

std::string write_synth(const SynthSpec& s) {
  const int D = model::kDim;
  Gw g;
  g.b.insert(g.b.end(), {'G', 'G', 'U', 'F'});
  g.u32(3);
  g.u64(s.tensors.size());
  uint64_t nkv = 5 + (s.has_lids ? 1 : 0) + (s.has_sha ? 1 : 0);
  g.u64(nkv);
  g.kv_str("glp.mode", s.mode);
  g.kv_u32("glp.spec_version", s.spec_version);
  g.kv_str("glp.hook_point", s.hook);
  g.kv_f32("glp.alpha_default", s.alpha_default);
  g.kv_f32("general.version", 1.0f);
  if (s.has_lids) g.kv_str("glp.layer_ids_zero_based", s.lids);
  std::vector<std::pair<int, const std::vector<float>*>> sorted;
  for (const auto& t : s.tensors) sorted.emplace_back(t.first, &t.second);
  std::sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return a.first < b.first; });
  std::string sha = s.sha;
  if (s.has_sha && sha.empty()) {
    model::GlpSha256 sh;
    for (const auto& t : sorted)
      sh.update(reinterpret_cast<const uint8_t*>(t.second->data()), (size_t)D * 4);
    sha = sh.hex();
  }
  if (s.has_sha) g.kv_str("glp.content_sha256", sha);
  uint64_t off = 0;
  for (const auto& t : sorted) {
    g.str("direction." + std::to_string(t.first));
    g.u32(1);
    g.u64(D);
    g.u32(0);  // F32
    g.u64(off);
    off += (uint64_t)D * 4;
  }
  while (g.b.size() % 32) g.b.push_back(0);
  for (const auto& t : sorted) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(t.second->data());
    g.b.insert(g.b.end(), p, p + (size_t)D * 4);
  }
  static int seq = 0;
  char path[256];
  const char* td = std::getenv("TMPDIR");
  std::snprintf(path, sizeof path, "%s/glp_test_%d_%d.gguf", td && *td ? td : "/tmp", (int)getpid(), seq++);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("cannot write %s", path);
  std::fwrite(g.b.data(), 1, g.b.size(), f);
  std::fclose(f);
  return path;
}

std::vector<float> unit_dir(float scale = 1.f) {
  std::vector<float> v(model::kDim, scale / std::sqrt((float)model::kDim));
  return v;
}

void test_fail_closed(const std::string& real_path) {
  std::printf("-- fail-closed synthetic GGUFs --\n");
  auto run_bad = [&](const SynthSpec& s, const char* what, float alpha_override = -1.f) {
    const std::string p = write_synth(s);
    model::GlpState gs;
    std::string err;
    const bool ok = gs.load(p, model::kDim, model::kLayers, alpha_override, &err);
    std::remove(p.c_str());
    check(!ok && !gs.loaded && gs.n_armed == 0 && gs.d_dirs == nullptr, what);
    if (ok) std::printf("  unexpectedly loaded; err='%s'\n", err.c_str());
    else std::printf("  rejected: %s\n", err.c_str());
  };
  {  // sanity: a valid synthetic passes
    SynthSpec s;
    s.tensors = {{1, unit_dir()}};
    const std::string p = write_synth(s);
    model::GlpState gs;
    std::string err;
    const bool ok = gs.load(p, model::kDim, model::kLayers, -1.f, &err);
    std::remove(p.c_str());
    check(ok && gs.loaded && gs.n_armed == 1 && gs.has_layer(1) && !gs.has_layer(0) && !gs.has_layer(2), "valid synthetic loads");
    if (!ok) std::printf("  err='%s'\n", err.c_str());
  }
  {
    SynthSpec s;
    s.mode = "add";
    s.tensors = {{1, unit_dir()}};
    run_bad(s, "reject glp.mode != project");
  }
  {
    SynthSpec s;
    s.spec_version = 2;
    s.tensors = {{1, unit_dir()}};
    run_bad(s, "reject glp.spec_version < 3");
  }
  {
    SynthSpec s;
    s.hook = "residual_stream_post_layer";
    s.tensors = {{1, unit_dir()}};
    run_bad(s, "reject wrong glp.hook_point");
  }
  {
    SynthSpec s;
    s.tensors = {{0, unit_dir()}, {1, unit_dir()}};
    s.lids = "0,1";
    run_bad(s, "reject direction.0");
  }
  {
    SynthSpec s;
    s.tensors = {{1, unit_dir()}};
    s.sha = std::string(64, '0');
    run_bad(s, "reject bad glp.content_sha256");
  }
  {
    SynthSpec s;
    s.has_sha = false;
    s.tensors = {{1, unit_dir()}};
    run_bad(s, "reject missing glp.content_sha256");
  }
  {
    SynthSpec s;
    s.alpha_default = -1.0f;
    s.tensors = {{1, unit_dir()}};
    run_bad(s, "reject negative glp.alpha_default");
  }
  {
    SynthSpec s;
    s.tensors = {{1, unit_dir()}};
    run_bad(s, "reject NaN alpha_override", std::numeric_limits<float>::quiet_NaN());
  }
  {
    SynthSpec s;
    s.tensors = {{1, std::vector<float>(model::kDim, 0.5f)}};
    run_bad(s, "reject non-unit direction norm");
  }
  {
    SynthSpec s;
    s.tensors = {{1, unit_dir()}, {2, unit_dir()}};
    s.lids = "1";
    run_bad(s, "reject glp.layer_ids_zero_based set mismatch");
  }
  (void)real_path;
}

void test_gpu_1copy(const std::vector<float>& dir) {
  std::printf("-- GPU 1-copy projection --\n");
  const int D = model::kDim, R = 6;
  std::vector<uint16_t> orig((size_t)R * D);
  for (int r = 0; r < R; ++r)
    for (int d = 0; d < D; ++d) orig[(size_t)r * D + d] = f2bf_bits(det(r * D + d, 7) * 1.5f + 0.25f * r);
  const float alpha = 1.0f;
  bf16* d_sub = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sub, orig.size() * 2));
  std::vector<uint16_t> got(orig.size());

  // prefill (in_d == nullptr): every row projected
  copy_to_dev(d_sub, orig.data(), orig.size() * 2);
  model::glp_project_1copy(d_sub, R, dir.data(), alpha, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  copy_to_host(got.data(), d_sub, got.size() * 2);
  const std::vector<uint16_t> ref = ref_1copy(orig, dir, R, alpha);
  int max_ulp = 0, bad = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const int u = bf_ulp_dist(got[i], ref[i]);
    max_ulp = std::max(max_ulp, u);
    if (u > 1) ++bad;
  }
  std::printf("  1copy prefill: max ULP %d, >1 ULP %d/%zu\n", max_ulp, bad, ref.size());
  check(bad == 0, "1copy prefill (in_d=nullptr) matches FP64 ref within 1 ULP");

  // mixed batch: rows 1,3,4 active (kSampGlp), rows 0,2,5 inactive
  model::ops::StepIn in{};
  in.rows = R;
  const int sess[R] = {0, 1, 0, 1, 2, 3};
  for (int r = 0; r < R; ++r) in.sess[r] = sess[r];
  in.samp[0].top_k = 40;                       // no GLP bit
  in.samp[1].top_k = model::ops::kSampGlp | 40;  // bit + real top-k
  in.samp[2].top_k = model::ops::kSampGlp;     // pure bit (top_k 0)
  in.samp[3].top_k = model::ops::kSampExact;   // exact, not GLP
  model::ops::StepIn* d_in = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(in)));
  copy_to_dev(d_in, &in, sizeof(in));
  copy_to_dev(d_sub, orig.data(), orig.size() * 2);
  model::glp_project_1copy(d_sub, R, dir.data(), alpha, d_in, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  copy_to_host(got.data(), d_sub, got.size() * 2);
  const std::vector<uint16_t> ref2 = ref_1copy(orig, dir, R, alpha);
  int inactive_diffs = 0, active_bad = 0, active_max_ulp = 0;
  for (int r = 0; r < R; ++r) {
    const bool active = (in.samp[in.sess[r]].top_k & model::ops::kSampGlp) != 0;
    for (int d = 0; d < D; ++d) {
      const size_t i = (size_t)r * D + d;
      if (!active) {
        if (got[i] != orig[i]) ++inactive_diffs;
      } else {
        const int u = bf_ulp_dist(got[i], ref2[i]);
        active_max_ulp = std::max(active_max_ulp, u);
        if (u > 1) ++active_bad;
      }
    }
  }
  std::printf("  1copy mixed batch: inactive byte diffs %d, active max ULP %d, >1 ULP %d\n", inactive_diffs, active_max_ulp,
              active_bad);
  check(inactive_diffs == 0, "1copy mixed batch inactive rows 0 byte diffs");
  check(active_bad == 0, "1copy mixed batch active rows match FP64 ref within 1 ULP");

  // 4-rank linearity: sum_r proj(p_r) vs proj(sum_r p_r), with exact sum-representable partials
  const int Rl = 4;
  std::vector<std::vector<uint16_t>> parts(4, std::vector<uint16_t>((size_t)Rl * D));
  std::vector<uint16_t> psum((size_t)Rl * D);
  for (int r = 0; r < 4; ++r)
    for (int q = 0; q < Rl; ++q)
      for (int d = 0; d < D; ++d) {
        const float base = ((float)((d % 7) - 3)) * 0.03125f;
        parts[r][(size_t)q * D + d] = f2bf_bits((float)(r + 1) * base);
      }
  for (int q = 0; q < Rl; ++q)
    for (int d = 0; d < D; ++d) {
      float s = 0;
      for (int r = 0; r < 4; ++r) s += bf_bits_f(parts[r][(size_t)q * D + d]);
      psum[(size_t)q * D + d] = f2bf_bits(s);
    }
  std::vector<std::vector<uint16_t>> oparts(4, std::vector<uint16_t>((size_t)Rl * D));
  for (int r = 0; r < 4; ++r) {
    bf16* dp = nullptr;
    CUDA_CHECK(cudaMalloc(&dp, parts[r].size() * 2));
    copy_to_dev(dp, parts[r].data(), parts[r].size() * 2);
    model::glp_project_1copy(dp, Rl, dir.data(), alpha, nullptr, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    copy_to_host(oparts[r].data(), dp, oparts[r].size() * 2);
    CUDA_CHECK(cudaFree(dp));
  }
  copy_to_dev(d_sub, psum.data(), psum.size() * 2);
  model::glp_project_1copy(d_sub, Rl, dir.data(), alpha, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> opsum(psum.size());
  copy_to_host(opsum.data(), d_sub, opsum.size() * 2);
  double num = 0, den = 0;
  for (size_t i = 0; i < psum.size(); ++i) {
    double s = 0;
    for (int r = 0; r < 4; ++r) s += (double)bf_bits_f(oparts[r][i]);
    const double e = s - (double)bf_bits_f(opsum[i]);
    num += e * e, den += s * s;
  }
  const double rel = std::sqrt(num / std::max(den, 1e-30));
  std::printf("  1copy 4-rank linearity relative L2 error %.6g\n", rel);
  check(rel < 0.01, "4-rank linearity sum_r proj(p_r) == proj(sum_r p_r)");

  CUDA_CHECK(cudaFree(d_sub));
  CUDA_CHECK(cudaFree(d_in));
}

void test_gpu_correct_mid(const std::vector<float>& dir) {
  std::printf("-- GPU piped mid/yraw correction --\n");
  const int D = model::kDim, R = 6;
  std::vector<uint16_t> orig_mid((size_t)R * 4 * D);
  std::vector<uint16_t> orig_sub((size_t)R * D);
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < 4; ++c)
      for (int d = 0; d < D; ++d)
        orig_mid[((size_t)r * 4 + c) * D + d] = f2bf_bits(det((r * 4 + c) * D + d, 21 + c) * 1.5f + 0.1f);
    for (int d = 0; d < D; ++d)
      orig_sub[(size_t)r * D + d] = f2bf_bits(det(r * D + d, 33) * 2.0f + 0.2f);
  }
  std::vector<float> a_post((size_t)R * 4), a_pre((size_t)R * 4);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < 4; ++c) {
      a_post[(size_t)r * 4 + c] = 0.25f * det(r * 4 + c, 55 + c);
      a_pre[(size_t)r * 4 + c] = 0.25f * det(r * 4 + c, 77 + c);
    }
  const float alpha = 1.0f;
  // mixed batch: rows 0,2,5 inactive; rows 1,3,4 active
  model::ops::StepIn in{};
  in.rows = R;
  const int sess[R] = {0, 1, 0, 1, 2, 3};
  for (int r = 0; r < R; ++r) in.sess[r] = sess[r];
  in.samp[0].top_k = 40;                         // no GLP bit
  in.samp[1].top_k = model::ops::kSampGlp | 40;  // bit + real top-k
  in.samp[2].top_k = model::ops::kSampGlp;       // pure bit (top_k 0)
  in.samp[3].top_k = model::ops::kSampExact;     // exact, not GLP
  bf16 *d_mid = nullptr, *d_yraw = nullptr, *d_sub = nullptr;
  float *d_ap = nullptr, *d_pp = nullptr;
  model::ops::StepIn* d_in = nullptr;
  CUDA_CHECK(cudaMalloc(&d_mid, orig_mid.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_yraw, (size_t)R * D * 2));
  CUDA_CHECK(cudaMalloc(&d_sub, orig_sub.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_ap, a_post.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_pp, a_pre.size() * 4));
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(in)));
  std::vector<uint16_t> ysent((size_t)R * D, 0x5a5a);
  copy_to_dev(d_mid, orig_mid.data(), orig_mid.size() * 2);
  copy_to_dev(d_yraw, ysent.data(), ysent.size() * 2);
  copy_to_dev(d_sub, orig_sub.data(), orig_sub.size() * 2);
  copy_to_dev(d_ap, a_post.data(), a_post.size() * 4);
  copy_to_dev(d_pp, a_pre.data(), a_pre.size() * 4);
  copy_to_dev(d_in, &in, sizeof(in));
  model::glp_correct_mid_after_pipe(d_mid, d_yraw, d_sub, d_ap, d_pp, R, dir.data(), alpha, d_in, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<uint16_t> got_mid(orig_mid.size()), got_yraw(ysent.size());
  copy_to_host(got_mid.data(), d_mid, got_mid.size() * 2);
  copy_to_host(got_yraw.data(), d_yraw, got_yraw.size() * 2);
  int inact_mid = 0, inact_y = 0, act_mid_bad = 0, act_y_bad = 0, act_mid_ulp = 0, act_y_ulp = 0;
  for (int r = 0; r < R; ++r) {
    const bool active = (in.samp[in.sess[r]].top_k & model::ops::kSampGlp) != 0;
    if (!active) {
      for (int c = 0; c < 4; ++c)
        for (int d = 0; d < D; ++d) {
          const size_t i = ((size_t)r * 4 + c) * D + d;
          if (got_mid[i] != orig_mid[i]) ++inact_mid;
        }
      for (int d = 0; d < D; ++d) {
        const size_t i = (size_t)r * D + d;
        if (got_yraw[i] != ysent[i]) ++inact_y;
      }
      continue;
    }
    double dot = 0;
    for (int d = 0; d < D; ++d) dot += (double)bf_bits_f(orig_sub[(size_t)r * D + d]) * (double)dir[d];
    std::vector<uint16_t> rmid((size_t)4 * D);
    for (int d = 0; d < D; ++d) {
      const double scale = (double)alpha * dot;
      for (int c = 0; c < 4; ++c) {
        const double v = (double)bf_bits_f(orig_mid[((size_t)r * 4 + c) * D + d]) -
                         (double)a_post[(size_t)r * 4 + c] * scale * (double)dir[d];
        rmid[(size_t)c * D + d] = f2bf_bits((float)v);
      }
    }
    for (int c = 0; c < 4; ++c)
      for (int d = 0; d < D; ++d) {
        const int u = bf_ulp_dist(got_mid[((size_t)r * 4 + c) * D + d], rmid[(size_t)c * D + d]);
        act_mid_ulp = std::max(act_mid_ulp, u);
        if (u > 1) ++act_mid_bad;
      }
    for (int d = 0; d < D; ++d) {
      double y = 0;
      for (int c = 0; c < 4; ++c)
        y += (double)a_pre[(size_t)r * 4 + c] *
             (double)bf_bits_f(got_mid[((size_t)r * 4 + c) * D + d]);
      const uint16_t yref = f2bf_bits((float)y);
      const int u = bf_ulp_dist(got_yraw[(size_t)r * D + d], yref);
      act_y_ulp = std::max(act_y_ulp, u);
      if (u > 1) ++act_y_bad;
    }
  }
  std::printf("  correct_mid mixed: inactive mid diffs %d, inactive yraw diffs %d; active mid max ULP %d (>1 %d), "
              "active yraw max ULP %d (>1 %d)\n",
              inact_mid, inact_y, act_mid_ulp, act_mid_bad, act_y_ulp, act_y_bad);
  check(inact_mid == 0, "correct_mid mixed inactive rows mid 0 byte diffs");
  check(inact_y == 0, "correct_mid mixed inactive rows yraw 0 byte diffs");
  check(act_mid_bad == 0, "correct_mid mixed active rows mid match FP64 ref within 1 ULP");
  check(act_y_bad == 0, "correct_mid mixed active rows yraw match FP64 ref within 1 ULP");
  CUDA_CHECK(cudaFree(d_mid));
  CUDA_CHECK(cudaFree(d_yraw));
  CUDA_CHECK(cudaFree(d_sub));
  CUDA_CHECK(cudaFree(d_ap));
  CUDA_CHECK(cudaFree(d_pp));
  CUDA_CHECK(cudaFree(d_in));
}

void test_gpu_4copy(const std::vector<float>& dir) {
  std::printf("-- GPU 4-copy projection --\n");
  const int D = model::kDim, R = 4;
  std::vector<uint16_t> orig((size_t)R * 4 * D);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < 4; ++c)
      for (int d = 0; d < D; ++d)
        orig[((size_t)r * 4 + c) * D + d] = f2bf_bits(det((r * 4 + c) * D + d, 13 + c) * 2.0f + 0.1f * c);
  std::vector<float> pre((size_t)R * 4);
  for (int r = 0; r < R; ++r)
    for (int c = 0; c < 4; ++c) pre[(size_t)r * 4 + c] = 0.25f * det(r * 4 + c, 99);
  const float alpha = 1.0f;
  bf16* d_x = nullptr;
  bf16* d_y = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, orig.size() * 2));
  CUDA_CHECK(cudaMalloc(&d_y, (size_t)R * D * 2));
  std::vector<uint16_t> got(orig.size());

  // prefill, no yraw: all rows projected, all 4 copies
  copy_to_dev(d_x, orig.data(), orig.size() * 2);
  model::glp_project_4copy(d_x, nullptr, nullptr, R, dir.data(), alpha, nullptr, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  copy_to_host(got.data(), d_x, got.size() * 2);
  auto refx = ref_4copy_dir(orig, dir, nullptr, R, alpha, nullptr);
  int bad = 0, max_ulp = 0;
  for (size_t i = 0; i < refx.size(); ++i) {
    const int u = bf_ulp_dist(got[i], refx[i]);
    max_ulp = std::max(max_ulp, u);
    if (u > 1) ++bad;
  }
  std::printf("  4copy prefill x: max ULP %d, >1 ULP %d/%zu\n", max_ulp, bad, refx.size());
  check(bad == 0, "4copy prefill (no yraw) all copies match FP64 ref within 1 ULP");

  // mixed batch with fused yraw: rows 0,2 inactive; rows 1,3 active
  model::ops::StepIn in{};
  in.rows = R;
  const int sess[R] = {0, 1, 0, 1};
  for (int r = 0; r < R; ++r) in.sess[r] = sess[r];
  in.samp[0].top_k = 17;
  in.samp[1].top_k = model::ops::kSampGlp | 17;
  model::ops::StepIn* d_in = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, sizeof(in)));
  copy_to_dev(d_in, &in, sizeof(in));
  std::vector<uint16_t> ysent((size_t)R * D, 0x5a5a);
  copy_to_dev(d_y, ysent.data(), ysent.size() * 2);
  copy_to_dev(d_x, orig.data(), orig.size() * 2);
  model::glp_project_4copy(d_x, d_y, pre.data(), R, dir.data(), alpha, d_in, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  copy_to_host(got.data(), d_x, got.size() * 2);
  std::vector<uint16_t> goty(ysent.size());
  copy_to_host(goty.data(), d_y, goty.size() * 2);
  const auto refm = ref_4copy_dir(orig, dir, &pre, R, alpha, nullptr);
  int inact_x = 0, inact_y = 0, act_x_bad = 0, act_y_bad = 0, act_max_ulp = 0, act_y_max_ulp = 0;
  for (int r = 0; r < R; ++r) {
    const bool active = (in.samp[in.sess[r]].top_k & model::ops::kSampGlp) != 0;
    for (int c = 0; c < 4; ++c)
      for (int d = 0; d < D; ++d) {
        const size_t i = ((size_t)r * 4 + c) * D + d;
        if (!active) {
          if (got[i] != orig[i]) ++inact_x;
        } else {
          const int u = bf_ulp_dist(got[i], refm[i]);
          act_max_ulp = std::max(act_max_ulp, u);
          if (u > 1) ++act_x_bad;
        }
      }
    for (int d = 0; d < D; ++d) {
      const size_t i = (size_t)r * D + d;
      if (!active) {
        if (goty[i] != ysent[i]) ++inact_y;
      } else {
        // yraw recomputed (FP64 reference) from the step's new copies and pre
        const size_t base = (size_t)r * 4 * D;
        const float* pp = pre.data() + (size_t)r * 4;
        double a = (double)pp[0] * (double)bf_bits_f(got[base + 0 * D + d]) +
                   (double)pp[1] * (double)bf_bits_f(got[base + 1 * D + d]);
        a += (double)pp[2] * (double)bf_bits_f(got[base + 2 * D + d]);
        a += (double)pp[3] * (double)bf_bits_f(got[base + 3 * D + d]);
        const uint16_t yref_b = f2bf_bits((float)a);
        const int u = bf_ulp_dist(goty[i], yref_b);
        act_y_max_ulp = std::max(act_y_max_ulp, u);
        if (u > 1) ++act_y_bad;
      }
    }
  }
  std::printf("  4copy mixed+yraw: inactive x diffs %d, inactive yraw diffs %d; active x max ULP %d (>1 %d), active yraw max ULP %d (>1 %d)\n",
              inact_x, inact_y, act_max_ulp, act_x_bad, act_y_max_ulp, act_y_bad);
  check(inact_x == 0, "4copy mixed inactive rows x 0 byte diffs");
  check(inact_y == 0, "4copy mixed inactive rows yraw 0 byte diffs");
  check(act_x_bad == 0, "4copy mixed active rows all 4 copies match FP64 ref within 1 ULP");
  check(act_y_bad == 0, "4copy mixed active rows recomputed yraw matches FP64 ref within 1 ULP");

  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_in));
}

}  // namespace

int main(int argc, char** argv) {
  CUDA_CHECK(cudaSetDevice(0));
  const std::string real_path = argc > 1 ? argv[1] : "glp.dsv41-flash-1214-GLP-40-L1-30.gguf";
  std::printf("== test_glp: %s ==\n", real_path.c_str());
  model::GlpState gs;
  std::string err;
  const bool ok = gs.load(real_path, model::kDim, model::kLayers, -1.f, &err);
  if (!ok) {
    std::printf("FAIL: load %s: %s\n", real_path.c_str(), err.c_str());
    return 1;
  }
  check(gs.loaded, "real GLP-40 loaded");
  check(gs.n_armed == 30, "real GLP-40 n_armed == 30");
  bool layers_ok = true;
  for (int L = 0; L < 40; ++L) {
    const bool want = L >= 1 && L <= 30;
    if (gs.has_layer(L) != want) layers_ok = false;
  }
  check(layers_ok, "real GLP-40 layers L1..30 armed, L0 and L31..39 unarmed");
  check(std::fabs(gs.alpha - 1.0f) < 1e-6f, "real GLP-40 alpha == 1.0");

  std::vector<float> dir(model::kDim);
  CUDA_CHECK(cudaMemcpy(dir.data(), gs.dir(1), (size_t)model::kDim * 4, cudaMemcpyDeviceToHost));

  test_fail_closed(real_path);
  test_gpu_1copy(dir);
  test_gpu_correct_mid(dir);
  test_gpu_4copy(dir);
  if (g_fail) {
    std::printf("== test_glp: %d FAILED ==\n", g_fail);
    return 1;
  }
  std::printf("== test_glp: all passed ==\n");
  return 0;
}
