// Checks the prefill attention-side kernels (prefill_attn/index/comp/mhc.cu) against engine/attn's kernels
// on synthetic long-context state, and against the reference cases of engine/attn/tests (gen_attn.py,
// gen_mhc.py) like attn_tests does.
// usage: test_pattn [case root, default ~/dsgb10-data/attntests ("" for it)] [only: attn|index|comp|mhc]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "attn/attn.h"
#include "attn/tests/testutil.h"
#include "kernels/dsk.h"
#include "kernels/prefill_attn.h"

using namespace attn_test;

namespace {

std::string g_root;

// Restores an environment variable on scope exit (avoids getenv pointers invalidated by setenv).
struct ScopedEnv {
  const char* name;
  bool had;
  std::string old;
  ScopedEnv(const char* n, const char* val) : name(n) {
    const char* o = std::getenv(n);
    had = o != nullptr;
    if (had) old = o;
    setenv(name, val, 1);
  }
  ~ScopedEnv() {
    if (had)
      setenv(name, old.c_str(), 1);
    else
      unsetenv(name);
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;
};

// ---- host formats ---------------------------------------------------------------------------------
float h_e4m3(uint8_t b) {
  int e = (b >> 3) & 15, m = b & 7;
  float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
  return (b & 0x80) ? -v : v;
}
float h_e2m1(uint32_t nib) {
  static const float t[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return (nib & 8) ? -t[nib & 7] : t[nib & 7];
}
uint16_t h_f2bf(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float h_bfround(float f) { return bf2f(h_f2bf(f)); }
float h_rope_re(float x0, float x1, float c, float s) { return std::fmaf(x0, c, -(x1 * s)); }
float h_rope_im(float x0, float x1, float c, float s) { return std::fmaf(x1, c, x0 * s); }

// ---- synthetic data -------------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hash32(uint64_t i, uint32_t seed) {
  uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t)seed * 0xD1B54A32D192ED03ull;
  x ^= x >> 31;
  x *= 0xBF58476D1CE4E5B9ull;
  x ^= x >> 29;
  return (uint32_t)(x >> 16);
}
__global__ void fill_u8(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint8_t)((hash32(i, seed) & mask) + add);
}
__global__ void fill_bf16(uint16_t* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
    uint32_t b = __float_as_uint(v);
    p[i] = (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
  }
}
__global__ void fill_f32(float* p, size_t n, uint32_t seed, float scale) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * scale;
}
uint32_t g_seed = 7;
void rnd_u8(Dev<uint8_t>& d, uint32_t mask, uint32_t add) { fill_u8<<<512, 256>>>(d.p, d.n, g_seed++, mask, add); }
void rnd_bf16(Dev<uint16_t>& d, float scale) { fill_bf16<<<512, 256>>>(d.p, d.n, g_seed++, scale); }
void rnd_f32(Dev<float>& d, float scale) { fill_f32<<<512, 256>>>(d.p, d.n, g_seed++, scale); }

// ---- attention yardstick ----------------------------------------------------------------------------
// relative L2 error per (row, head) against fp64, ours and a second result (attn's kernel or the reference)
struct Truth {
  double max_a = 0, max_b = 0, sum_a = 0, sum_b = 0;
  int n = 0;
  void add(const std::vector<double>& tr, const uint16_t* a, const uint16_t* b) {
    double nt = 0, ea = 0, eb = 0;
    for (size_t d = 0; d < tr.size(); ++d) {
      nt += tr[d] * tr[d];
      ea += (bf2f(a[d]) - tr[d]) * (bf2f(a[d]) - tr[d]);
      eb += (bf2f(b[d]) - tr[d]) * (bf2f(b[d]) - tr[d]);
    }
    ea = std::sqrt(ea / nt);
    eb = std::sqrt(eb / nt);
    max_a = std::max(max_a, ea);
    max_b = std::max(max_b, eb);
    sum_a += ea;
    sum_b += eb;
    ++n;
  }
  void report(const std::string& name, const char* other) const {
    bool ok = max_a <= std::max(1.5 * max_b, 2e-3);
    if (!ok) ++g_failures;
    std::printf("%-40s vs fp64 (rel L2 per head): ours max %.2e mean %.2e | %s max %.2e mean %.2e  %s\n", name.c_str(),
                max_a, sum_a / std::max(n, 1), other, max_b, sum_b / std::max(n, 1), ok ? "ok" : "FAIL");
  }
};
// one head of one row in fp64: q (bf16, RoPE applied), keys (dequantised), sink, then the inverse RoPE
void attn_truth(const float* q, const std::vector<std::vector<float>>& keys, double sink, const float* freqs,
                std::vector<double>& o) {
  const double scale = std::pow(512.0, -0.5);
  size_t n = keys.size();
  std::vector<double> s(n);
  double m = -1e300;
  for (size_t j = 0; j < n; ++j) {
    double acc = 0;
    for (int d = 0; d < 512; ++d) acc += (double)q[d] * keys[j][d];
    s[j] = acc * scale;
    m = std::max(m, s[j]);
  }
  double den = std::exp(sink - m);
  o.assign(512, 0.0);
  for (size_t j = 0; j < n; ++j) {
    double p = std::exp(s[j] - m);
    den += p;
    for (int d = 0; d < 512; ++d) o[d] += p * keys[j][d];
  }
  for (int d = 0; d < 512; ++d) o[d] /= den;
  for (int i = 0; i < 32; ++i) {
    double c = freqs[2 * i], sn = freqs[2 * i + 1], x0 = o[448 + 2 * i], x1 = o[449 + 2 * i];
    o[448 + 2 * i] = x0 * c + x1 * sn;
    o[449 + 2 * i] = x1 * c - x0 * sn;
  }
}
std::vector<float> win_key(const std::vector<uint8_t>& kv, const std::vector<uint8_t>& sc, int slot) {
  std::vector<float> k(512);
  for (int d = 0; d < 512; ++d) k[d] = h_e4m3(kv[(size_t)slot * 512 + d]) * std::ldexp(1.0f, sc[(size_t)slot * 16 + d / 32] - 127);
  return k;
}
std::vector<float> ckv_key(const std::vector<uint8_t>& kv, const std::vector<uint8_t>& sc, int e) {
  std::vector<float> k(512);
  for (int d = 0; d < 512; ++d) {
    uint8_t b = kv[(size_t)e * 256 + d / 2];
    k[d] = h_e2m1(d & 1 ? b >> 4 : b & 15) * h_e4m3(sc[(size_t)e * 32 + d / 16]);
  }
  return k;
}
// q of one head with RoPE at the position (table row tb), rounded to bf16 as the kernels do
std::vector<float> q_rope(const uint16_t* qh, const float* tb) {
  std::vector<float> q(512);
  for (int d = 0; d < 512; ++d) q[d] = bf2f(qh[d]);
  for (int i = 0; i < 32; ++i) {
    float x0 = q[448 + 2 * i], x1 = q[449 + 2 * i], c = tb[2 * i], s = tb[2 * i + 1];
    q[448 + 2 * i] = h_bfround(h_rope_re(x0, x1, c, s));
    q[449 + 2 * i] = h_bfround(h_rope_im(x0, x1, c, s));
  }
  return q;
}

// ---- sparse attention, synthetic -------------------------------------------------------------------------
// R rows ending at position ctx-1 of a ratio-2 layer, every row with kmax random entries of its causal range
// (rows near the start of the sequence keep fewer, padded with -1); both kernels against fp64.
void test_attn_synth(int R, int ctx, int kmax, int winscale_lo, int win_lo = 0) {
  char name[96];
  std::snprintf(name, sizeof name, "attn synth R=%d ctx=%d kmax=%d%s", R, ctx, kmax, win_lo ? " win_lo" : "");
  const int p0 = ctx - R, maxpos = ctx + 16, ncap = ctx / 2 + 1;
  Dev<float2> table((size_t)maxpos * 32);
  attn::rope_table_build(table.p, maxpos, true, 0);
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = p0 + r;
  Dev<int> pos(ph.data(), R);
  Dev<uint16_t> q((size_t)R * 16 * 512), out_a((size_t)R * 16 * 512), out_p((size_t)R * 16 * 512);
  rnd_bf16(q, 3.0f);
  const int slots = R + 127;
  Dev<uint8_t> wkv((size_t)slots * 512), wsc((size_t)slots * 16), ckv((size_t)ncap * 256), csc((size_t)ncap * 32);
  rnd_u8(wkv, 0x77, 0);
  rnd_u8(wsc, 7, winscale_lo);
  rnd_u8(ckv, 0xFF, 0);
  rnd_u8(csc, 0x1F, 0x10);
  Dev<float> sink(16);
  rnd_f32(sink, 2.0f);
  std::vector<int> th((size_t)R * std::max(kmax, 1), -1);
  std::mt19937 rng(1234 + R);
  for (int r = 0; r < R && kmax > 0; ++r) {
    int n = (ph[r] + 1) / 2, k = std::min(kmax, n);
    if (r % 97 == 5) k = std::min(k, 37);  // a few short lists
    std::vector<int> pick;
    std::uniform_int_distribution<int> u(0, n - 1);
    std::vector<uint8_t> used(n, 0);
    while ((int)pick.size() < k) {
      int x = u(rng);
      if (!used[x]) used[x] = 1, pick.push_back(x);
    }
    std::sort(pick.begin(), pick.end());
    for (int i = 0; i < k; ++i) th[(size_t)r * kmax + i] = pick[i];
  }
  Dev<int> topk(th.data(), th.size());
  attn::Window win{wkv.p, wsc.p, -1, p0 - 127};
  attn::Compressed cc{ckv.p, csc.p, ncap};
  Dev<float> po((size_t)16 * 16 * 512), pml((size_t)16 * 16 * 2);
  std::vector<int> lh(R);
  for (int r = 0; r < R; ++r) lh[r] = std::max(win_lo, ph[r] - 127);
  Dev<int> lo(lh.data(), R);
  attn::sparse_attn(q.p, pos.p, attn::WinBounds{win_lo ? lo.p : nullptr, nullptr}, R, table.p, win, cc,
                    kmax ? topk.p : nullptr, kmax, sink.p, out_a.p, 1, attn::AttnScratch{po.p, pml.p, 16}, 0);
  dsk::sparse_attn_p(q.p, pos.p, R, table.p, win, cc, kmax ? topk.p : nullptr, kmax, sink.p, out_p.p, 0, win_lo);
  CUDA_CHECK(cudaDeviceSynchronize());
  auto ha = out_a.host(), hp = out_p.host(), hq = q.host();
  report(std::string(name) + " vs attn", cmp_bf16(hp.data(), ha.data(), ha.size()), false, false);
  auto hk = wkv.host(), hs = wsc.host(), hc = ckv.host(), hcs = csc.host();
  auto ht = table.host();
  auto hsink = sink.host();
  Truth tr;
  std::vector<double> o;
  for (int r : {0, 1, 5, 63, 64, 127, 128, 200, R / 2, R - 2, R - 1}) {
    if (r < 0 || r >= R) continue;
    int p = ph[r];
    std::vector<std::vector<float>> keys;
    for (int kp = std::max(win_lo, p - 127); kp <= p; ++kp) keys.push_back(win_key(hk, hs, kp - (p0 - 127)));
    for (int i = 0; i < kmax; ++i) {
      int e = th[(size_t)r * kmax + i];
      if (e >= 0) keys.push_back(ckv_key(hc, hcs, e));
    }
    const float* tb = reinterpret_cast<const float*>(ht.data()) + (size_t)p * 64;
    for (int h = 0; h < 16; ++h) {
      size_t off = ((size_t)r * 16 + h) * 512;
      auto qr = q_rope(hq.data() + off, tb);
      attn_truth(qr.data(), keys, hsink[h], tb, o);
      tr.add(o, hp.data() + off, ha.data() + off);
    }
  }
  tr.report(name, "attn");
}

// 64-head fused DP sparse attention (sparse_attn_dp32_p) against FP64 truth and the 16-head attn kernel,
// covering out_fmt=0 (bf16) and out_fmt=1 (e4m3 + ue8m0 scales) on the same synthetic rows. With
// DSGB10_PF_ATTN32=2 this checks the lossless attn_p32_v2_kernel pipeline (both head groups + out_fmt paths).
void test_attn_dp32_synth(int R, int ctx, int kmax, int winscale_lo, int win_lo = 0) {
  char name[96];
  std::snprintf(name, sizeof name, "attn dp32 synth R=%d ctx=%d kmax=%d%s", R, ctx, kmax, win_lo ? " win_lo" : "");
  const int p0 = ctx - R, maxpos = ctx + 16, ncap = ctx / 2 + 1;
  Dev<float2> table((size_t)maxpos * 32);
  attn::rope_table_build(table.p, maxpos, true, 0);
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = p0 + r;
  Dev<int> pos(ph.data(), R);
  Dev<uint16_t> q((size_t)R * 64 * 512);
  rnd_bf16(q, 3.0f);
  const int slots = R + 127;
  Dev<uint8_t> wkv((size_t)slots * 512), wsc((size_t)slots * 16), ckv((size_t)ncap * 256), csc((size_t)ncap * 32);
  rnd_u8(wkv, 0x77, 0);
  rnd_u8(wsc, 7, winscale_lo);
  rnd_u8(ckv, 0xFF, 0);
  rnd_u8(csc, 0x1F, 0x10);
  Dev<float> sink(64);
  rnd_f32(sink, 2.0f);
  std::vector<int> th((size_t)R * std::max(kmax, 1), -1);
  std::mt19937 rng(4321 + R);
  for (int r = 0; r < R && kmax > 0; ++r) {
    int n = (ph[r] + 1) / 2, k = std::min(kmax, n);
    if (r % 97 == 5) k = std::min(k, 37);
    std::vector<int> pick;
    std::uniform_int_distribution<int> u(0, n - 1);
    std::vector<uint8_t> used(n, 0);
    while ((int)pick.size() < k) {
      int x = u(rng);
      if (!used[x]) used[x] = 1, pick.push_back(x);
    }
    std::sort(pick.begin(), pick.end());
    for (int i = 0; i < k; ++i) th[(size_t)r * kmax + i] = pick[i];
  }
  Dev<int> topk(th.data(), th.size());
  attn::Window win{wkv.p, wsc.p, -1, p0 - 127};
  attn::Compressed cc{ckv.p, csc.p, ncap};
  Dev<uint16_t> out0((size_t)R * 64 * 512);
  dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, kmax ? topk.p : nullptr, kmax, sink.p, out0.p, 0,
                          win_lo, 0, nullptr);
  const size_t oq_b = (size_t)R * 64 * 512, os_b = (size_t)R * 64 * 16;
  Dev<uint8_t> out1(oq_b + os_b);
  dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, kmax ? topk.p : nullptr, kmax, sink.p,
                          reinterpret_cast<uint16_t*>(out1.p), 0, win_lo, 1, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  // 16-head reference output for the four head-group slices.
  Dev<uint16_t> qh((size_t)R * 16 * 512), outa((size_t)R * 16 * 512);
  Dev<float> po((size_t)16 * 16 * 512), pml((size_t)16 * 16 * 2);
  std::vector<int> lh(R);
  for (int r = 0; r < R; ++r) lh[r] = std::max(win_lo, ph[r] - 127);
  Dev<int> lo(lh.data(), R);
  auto hq = q.host();
  std::vector<uint16_t> ref64((size_t)R * 64 * 512);
  for (int hs = 0; hs < 4; ++hs) {
    std::vector<uint16_t> slice((size_t)R * 16 * 512);
    for (int r = 0; r < R; ++r)
      std::memcpy(slice.data() + (size_t)r * 16 * 512, hq.data() + ((size_t)r * 64 + hs * 16) * 512, 16 * 512 * 2);
    CUDA_CHECK(cudaMemcpy(qh.p, slice.data(), slice.size() * 2, cudaMemcpyHostToDevice));
    attn::sparse_attn(qh.p, pos.p, attn::WinBounds{win_lo ? lo.p : nullptr, nullptr}, R, table.p, win, cc,
                      kmax ? topk.p : nullptr, kmax, sink.p + hs * 16, outa.p, 1, attn::AttnScratch{po.p, pml.p, 16}, 0);
    auto ho = outa.host();
    for (int r = 0; r < R; ++r)
      std::memcpy(ref64.data() + ((size_t)r * 64 + hs * 16) * 512, ho.data() + (size_t)r * 16 * 512, 16 * 512 * 2);
  }
  auto h0 = out0.host();
  report(std::string(name) + " fmt0 vs attn_p", cmp_bf16(h0.data(), ref64.data(), (int64_t)h0.size()), false, false);

  // out_fmt=0 relative L2 against FP64 truth over sampled rows and all 64 heads.
  auto hk = wkv.host(), hs = wsc.host(), hc = ckv.host(), hcs = csc.host();
  auto ht = table.host();
  auto hsink = sink.host();
  Truth tr;
  std::vector<double> o;
  for (int r : {0, 1, 63, R / 2, R - 2, R - 1}) {
    if (r < 0 || r >= R) continue;
    int p = ph[r];
    std::vector<std::vector<float>> keys;
    for (int kp = std::max(win_lo, p - 127); kp <= p; ++kp) keys.push_back(win_key(hk, hs, kp - (p0 - 127)));
    for (int i = 0; i < kmax; ++i) {
      int e = th[(size_t)r * kmax + i];
      if (e >= 0) keys.push_back(ckv_key(hc, hcs, e));
    }
    const float* tb = reinterpret_cast<const float*>(ht.data()) + (size_t)p * 64;
    for (int h = 0; h < 64; ++h) {
      size_t off = ((size_t)r * 64 + h) * 512;
      auto qr = q_rope(hq.data() + off, tb);
      attn_truth(qr.data(), keys, hsink[h], tb, o);
      tr.add(o, h0.data() + off, ref64.data() + off);
    }
  }
  tr.report(std::string(name) + " fmt0 vs fp64", "attn_p");

  // out_fmt=1: dequantize e4m3 * ue8m0 scale per 32 dims and check parity with the bf16 output.
  auto h1 = out1.host();
  double max_rel1 = 0;
  int bad1 = 0;
  for (int r = 0; r < R; r += std::max(1, R / 8)) {
    for (int h = 0; h < 64; ++h) {
      const uint8_t* oq = h1.data() + ((size_t)r * 64 + h) * 512;
      const uint8_t* os = h1.data() + oq_b + ((size_t)r * 64 + h) * 16;
      double nt = 0, e = 0;
      for (int d = 0; d < 512; ++d) {
        double ref = bf2f(h0[((size_t)r * 64 + h) * 512 + d]);
        double dec = (double)h_e4m3(oq[d]) * std::ldexp(1.0f, (int)os[d >> 5] - 127);
        nt += ref * ref;
        e += (dec - ref) * (dec - ref);
      }
      double rel = std::sqrt(e / std::max(nt, 1e-30));
      max_rel1 = std::max(max_rel1, rel);
      if (rel > 6e-2) ++bad1;
    }
  }
  if (bad1) ++g_failures;
  std::printf("%-40s fmt1 e4m3 vs fmt0 bf16: rel L2 max %.2e %s\n", name, max_rel1, bad1 ? "FAIL" : "ok");
}

// ---- Wave 4: 64-head single-CTA HalfRegQ sparse attention (DSGB10_PF_ATTN32=4) -----------------------
void test_attn_dp64_case(const char* tag, int R, int ctx, int kmax, int winscale_lo, int win_lo, bool start_seq,
                         bool do_fmt1, bool do_fmt2) {
  std::string name = std::string("attn dp64 halfregq ") + tag;
  const int p0 = start_seq ? 0 : ctx - R;
  const int maxpos = std::max(ctx, R) + 16;
  const int ncap = ctx / 2 + 1;
  Dev<float2> table((size_t)maxpos * 32);
  attn::rope_table_build(table.p, maxpos, true, 0);
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = start_seq ? r : p0 + r;
  Dev<int> pos(ph.data(), R);
  Dev<uint16_t> q((size_t)R * 64 * 512);
  rnd_bf16(q, 3.0f);
  const int slots = R + 127;
  const int win_base = p0 - 127;
  Dev<uint8_t> wkv((size_t)slots * 512), wsc((size_t)slots * 16), ckv((size_t)ncap * 256), csc((size_t)ncap * 32);
  rnd_u8(wkv, 0x77, 0);
  rnd_u8(wsc, 7, winscale_lo);
  rnd_u8(ckv, 0xFF, 0);
  rnd_u8(csc, 0x1F, 0x10);
  Dev<float> sink(64);
  rnd_f32(sink, 2.0f);
  std::vector<int> th((size_t)R * std::max(kmax, 1), -1);
  std::mt19937 rng(4321 + R + ctx + kmax);
  for (int r = 0; r < R && kmax > 0; ++r) {
    int n = (ph[r] + 1) / 2, k = std::min(kmax, n);
    if (r % 97 == 5) k = std::min(k, 37);
    std::vector<int> pick;
    std::uniform_int_distribution<int> u(0, std::max(n - 1, 0));
    std::vector<uint8_t> used(std::max(n, 1), 0);
    while ((int)pick.size() < k) {
      int x = u(rng);
      if (!used[x]) used[x] = 1, pick.push_back(x);
    }
    std::sort(pick.begin(), pick.end());
    for (int i = 0; i < k; ++i) th[(size_t)r * kmax + i] = pick[i];
  }
  Dev<int> topk(th.data(), th.size());
  attn::Window win{wkv.p, wsc.p, -1, win_base};
  attn::Compressed cc{ckv.p, csc.p, ncap};
  const size_t o0_n = (size_t)R * 64 * 512;
  const size_t oq1_n = o0_n, os1_n = (size_t)R * 64 * 16;
  const size_t oq2_n = (size_t)R * 64 * 256, os2_n = (size_t)R * 64 * 16;
  Dev<uint16_t> ours0(o0_n), ref0(o0_n);
  Dev<uint8_t> ours1(do_fmt1 ? oq1_n + os1_n : 1), ref1(do_fmt1 ? oq1_n + os1_n : 1);
  Dev<uint8_t> ours2(do_fmt2 ? oq2_n + os2_n : 1), ref2(do_fmt2 ? oq2_n + os2_n : 1);
  const int* tk = kmax ? topk.p : nullptr;

  {
    ScopedEnv env("DSGB10_PF_ATTN32", "2");
    dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tk, kmax, sink.p, ref0.p, 0, win_lo, 0, nullptr);
    if (do_fmt1)
      dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tk, kmax, sink.p,
                              reinterpret_cast<uint16_t*>(ref1.p), 0, win_lo, 1, nullptr);
    if (do_fmt2)
      dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tk, kmax, sink.p,
                              reinterpret_cast<uint16_t*>(ref2.p), 0, win_lo, 2, nullptr);
  }
  {
    ScopedEnv env("DSGB10_PF_ATTN32", "4");
    dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tk, kmax, sink.p, ours0.p, 0, win_lo, 0, nullptr);
    if (do_fmt1)
      dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tk, kmax, sink.p,
                              reinterpret_cast<uint16_t*>(ours1.p), 0, win_lo, 1, nullptr);
    if (do_fmt2)
      dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, tk, kmax, sink.p,
                              reinterpret_cast<uint16_t*>(ours2.p), 0, win_lo, 2, nullptr);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  auto h0 = ours0.host(), hr0 = ref0.host(), hq = q.host();
  auto hk = wkv.host(), hs = wsc.host(), hc = ckv.host(), hcs = csc.host();
  auto ht = table.host();
  auto hsink = sink.host();
  Truth tr;
  std::vector<double> o;
  std::vector<int> rows;
  for (int r : {0, 1, 5, 63, R / 2, R - 2, R - 1})
    if (r >= 0 && r < R && std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
  for (int r : rows) {
    const int p = ph[r];
    std::vector<std::vector<float>> keys;
    for (int kp = std::max(win_lo, p - 127); kp <= p; ++kp)
      keys.push_back(win_key(hk, hs, kp - win_base));
    for (int i = 0; i < kmax; ++i) {
      int e = th[(size_t)r * kmax + i];
      if (e >= 0) keys.push_back(ckv_key(hc, hcs, e));
    }
    const float* tb = reinterpret_cast<const float*>(ht.data()) + (size_t)p * 64;
    for (int h = 0; h < 64; ++h) {
      size_t off = ((size_t)r * 64 + h) * 512;
      auto qr = q_rope(hq.data() + off, tb);
      attn_truth(qr.data(), keys, hsink[h], tb, o);
      tr.add(o, h0.data() + off, hr0.data() + off);
    }
  }
  tr.report(name + " fmt0 vs fp64", "attn32");

  if (do_fmt1) {
    auto h1 = ours1.host(), hr1 = ref1.host();
    double max_rel1 = 0, max_diff1 = 0;
    int bad1 = 0, bad1diff = 0;
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 64; ++h) {
        const size_t off = ((size_t)r * 64 + h) * 512;
        const uint8_t* oq = h1.data() + off;
        const uint8_t* os = h1.data() + oq1_n + ((size_t)r * 64 + h) * 16;
        const uint8_t* rq = hr1.data() + off;
        const uint8_t* rs = hr1.data() + oq1_n + ((size_t)r * 64 + h) * 16;
        double nt = 0, e = 0, nr = 0, dr = 0;
        for (int d = 0; d < 512; ++d) {
          double ref = bf2f(h0[off + d]);
          double dec = (double)h_e4m3(oq[d]) * std::ldexp(1.0f, (int)os[d >> 5] - 127);
          double decr = (double)h_e4m3(rq[d]) * std::ldexp(1.0f, (int)rs[d >> 5] - 127);
          nt += ref * ref;
          e += (dec - ref) * (dec - ref);
          nr += decr * decr;
          dr += (dec - decr) * (dec - decr);
        }
        double rel = std::sqrt(e / std::max(nt, 1e-30));
        double rel_diff = std::sqrt(dr / std::max(nr, 1e-30));
        if (!std::isfinite(rel) || rel > 6e-2) ++bad1;
        if (!std::isfinite(rel_diff) || rel_diff > 6e-2) ++bad1diff;
        if (std::isfinite(rel)) max_rel1 = std::max(max_rel1, rel);
        if (std::isfinite(rel_diff)) max_diff1 = std::max(max_diff1, rel_diff);
      }
    }
    if (bad1 || bad1diff) ++g_failures;
    std::printf("%-44s fmt1 e4m3 vs fmt0 bf16: rel L2 max %.2e | vs attn32 fmt1 max %.2e %s\n", name.c_str(),
                max_rel1, max_diff1, (bad1 || bad1diff) ? "FAIL" : "ok");
  }

  if (do_fmt2) {
    auto h2 = ours2.host(), hr2 = ref2.host();
    double max_rel2 = 0, max_diff = 0;
    int bad2 = 0;
    auto deq2 = [](const uint8_t* q8, const uint8_t* s8, int d) -> double {
      uint8_t b = q8[d >> 1];
      uint32_t nib = (d & 1) ? (uint32_t)(b >> 4) : (uint32_t)(b & 0xF);
      return (double)h_e2m1(nib) * std::ldexp(1.0f, (int)s8[d >> 5] - 127);
    };
    for (int r = 0; r < R; ++r) {
      for (int h = 0; h < 64; ++h) {
        const uint8_t* oq = h2.data() + ((size_t)r * 64 + h) * 256;
        const uint8_t* os = h2.data() + oq2_n + ((size_t)r * 64 + h) * 16;
        const uint8_t* rq = hr2.data() + ((size_t)r * 64 + h) * 256;
        const uint8_t* rs = hr2.data() + oq2_n + ((size_t)r * 64 + h) * 16;
        double nt = 0, e = 0, nr = 0, dr = 0;
        for (int d = 0; d < 512; ++d) {
          double ref = bf2f(h0[((size_t)r * 64 + h) * 512 + d]);
          double dec = deq2(oq, os, d);
          double decr = deq2(rq, rs, d);
          nt += ref * ref;
          e += (dec - ref) * (dec - ref);
          nr += decr * decr;
          dr += (dec - decr) * (dec - decr);
        }
        double rel = std::sqrt(e / std::max(nt, 1e-30));
        double rel_diff = std::sqrt(dr / std::max(nr, 1e-30));
        if (!std::isfinite(rel) || !std::isfinite(rel_diff) || rel > 3e-1 || rel_diff > 1.5e-1) ++bad2;
        if (std::isfinite(rel)) max_rel2 = std::max(max_rel2, rel);
        if (std::isfinite(rel_diff)) max_diff = std::max(max_diff, rel_diff);
      }
    }
    if (bad2) ++g_failures;
    std::printf("%-44s fmt2 fp4 vs fmt0: rel max %.2e | vs attn32 fmt2 max %.2e %s\n", name.c_str(), max_rel2,
                max_diff, bad2 ? "FAIL" : "ok");
  }
}

// CED-style slot/seg_base/all-invalid row + scattered -1 topk case.
void test_attn_dp64_slots() {
  const int R = 17, ctx = 4096, kmax = 64;
  const int p0 = ctx - R;
  const int maxpos = ctx + 16, ncap = ctx / 2 + 1;
  Dev<float2> table((size_t)maxpos * 32);
  attn::rope_table_build(table.p, maxpos, true, 0);
  std::vector<int> ph(R), sb(R), cs(R);
  for (int r = 0; r < R; ++r) {
    ph[r] = p0 + r;
    sb[r] = (r >= 8) ? 2048 : 0;
    cs[r] = (r >= 8) ? 1 : 0;
  }
  const int win_lo = ph[0] + 1;  // row 0 has win_lo > pos and all -1 topk
  Dev<int> pos(ph.data(), R), seg_base(sb.data(), R), cslot(cs.data(), R);
  Dev<uint16_t> q((size_t)R * 64 * 512);
  rnd_bf16(q, 3.0f);
  const int wslots = 8192;
  Dev<uint8_t> wkv((size_t)wslots * 512), wsc((size_t)wslots * 16);
  rnd_u8(wkv, 0x77, 0);
  rnd_u8(wsc, 7, 112);
  const size_t ckv_stride = (size_t)ncap * 256, csc_stride = (size_t)ncap * 32;
  Dev<uint8_t> ckv(2 * ckv_stride), csc(2 * csc_stride);
  rnd_u8(ckv, 0xFF, 0);
  rnd_u8(csc, 0x1F, 0x10);
  Dev<float> sink(64);
  rnd_f32(sink, 2.0f);
  std::vector<int> th((size_t)R * kmax, -1);
  for (int r = 1; r < R; ++r) {
    const int max_n = (ph[r] + 1) / 2;
    for (int i = 0; i < kmax; ++i) {
      if (i == 0 || i == kmax - 1 || ((i * 5 + r * 3) % 7 == 0))
        th[(size_t)r * kmax + i] = (i * 37 + r * 11) % max_n;
    }
  }
  Dev<int> topk(th.data(), th.size());
  attn::Window win{wkv.p, wsc.p, -1, 0};
  attn::Compressed cc{ckv.p, csc.p, ncap};
  cc.slot = cslot.p;
  cc.kv_stride = ckv_stride;
  cc.sc_stride = csc_stride;
  Dev<uint16_t> ours0((size_t)R * 64 * 512), ref0((size_t)R * 64 * 512);
  {
    ScopedEnv env("DSGB10_PF_ATTN32", "2");
    dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, topk.p, kmax, sink.p, ref0.p, 0, win_lo, 0,
                            seg_base.p);
  }
  {
    ScopedEnv env("DSGB10_PF_ATTN32", "4");
    dsk::sparse_attn_dp32_p(q.p, pos.p, R, table.p, win, cc, topk.p, kmax, sink.p, ours0.p, 0, win_lo, 0,
                            seg_base.p);
  }
  CUDA_CHECK(cudaDeviceSynchronize());
  auto h0 = ours0.host(), hr0 = ref0.host(), hq = q.host();
  auto hk = wkv.host(), hs = wsc.host(), hc = ckv.host(), hcs = csc.host();
  auto ht = table.host();
  auto hsink = sink.host();
  bool row0_ok = true;
  for (int h = 0; h < 64; ++h)
    for (int d = 0; d < 512; ++d) row0_ok &= (std::fabs(bf2f(h0[(size_t)h * 512 + d])) == 0.0f);
  bool no_nan = true;
  for (uint16_t v : h0) no_nan &= (((v >> 7) & 0xFFu) != 0xFFu) || ((v & 0x7Fu) == 0u);
  if (!row0_ok || !no_nan) ++g_failures;
  std::printf("%-44s row0 all-zero=%d no-nan=%d %s\n", "attn dp64 halfregq slots/all-invalid", (int)row0_ok,
              (int)no_nan, (row0_ok && no_nan) ? "ok" : "FAIL");
  Truth tr;
  std::vector<double> o;
  std::vector<int> rows;
  for (int r : {1, 2, 7, 8, 9, R / 2, R - 2, R - 1})
    if (r >= 0 && r < R && std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
  for (int r : rows) {
    const int p = ph[r], c = cs[r], b = sb[r];
    std::vector<std::vector<float>> keys;
    for (int kp = std::max(win_lo, p - 127); kp <= p; ++kp) keys.push_back(win_key(hk, hs, b + kp));
    for (int i = 0; i < kmax; ++i) {
      int e = th[(size_t)r * kmax + i];
      if (e < 0) continue;
      std::vector<float> k(512);
      for (int d = 0; d < 512; ++d) {
        uint8_t by = hc[(size_t)c * ckv_stride + (size_t)e * 256 + d / 2];
        k[d] = h_e2m1(d & 1 ? by >> 4 : by & 15) *
               h_e4m3(hcs[(size_t)c * csc_stride + (size_t)e * 32 + d / 16]);
      }
      keys.push_back(k);
    }
    const float* tb = reinterpret_cast<const float*>(ht.data()) + (size_t)p * 64;
    for (int h = 0; h < 64; ++h) {
      size_t off = ((size_t)r * 64 + h) * 512;
      auto qr = q_rope(hq.data() + off, tb);
      attn_truth(qr.data(), keys, hsink[h], tb, o);
      tr.add(o, h0.data() + off, hr0.data() + off);
    }
  }
  tr.report("attn dp64 halfregq slots/seg_base fmt0 vs fp64", "attn32");
}

void test_attn_dp64_halfregq() {
  ScopedEnv env("DSGB10_PF_ATTN32", "4");
  test_attn_dp64_case("R=128 ctx=4096 kmax=512", 128, 4096, 512, 112, 0, false, true, true);
  test_attn_dp64_case("R=96 ctx=20000 kmax=0", 96, 20000, 0, 116, 0, false, true, true);
  test_attn_dp64_case("R=64 ctx=200 kmax=512", 64, 200, 512, 112, 0, true, true, false);
  test_attn_dp64_case("R=37 ctx=4096 kmax=128 win_lo=4070", 37, 4096, 128, 112, 4070, false, true, true);
  test_attn_dp64_slots();
  test_attn_dp64_case("R=1 ctx=1024 kmax=512", 1, 1024, 512, 112, 0, false, true, true);
  // Verify mode=5 auto HalfRegQ dispatch: small R (< nsm/2) routes to attn_p32_v2 bit-exact, large R to HalfRegQ.
  int dev_id = 0, nsm_dev = 48;
  CUDA_CHECK(cudaGetDevice(&dev_id));
  CUDA_CHECK(cudaDeviceGetAttribute(&nsm_dev, cudaDevAttrMultiProcessorCount, dev_id));
  const int auto_thresh = std::max(1, nsm_dev / 2);
  for (int R_auto : {std::max(1, std::min(5, auto_thresh - 1)), std::max(64, auto_thresh)}) {
    const int kmax = 128, ctx = 1024, p0 = ctx - R_auto;
    Dev<float2> table((size_t)(ctx + 16) * 32);
    attn::rope_table_build(table.p, ctx + 16, true, 0);
    std::vector<int> ph(R_auto);
    for (int r = 0; r < R_auto; ++r) ph[r] = p0 + r;
    Dev<int> pos(ph.data(), R_auto);
    Dev<uint16_t> q((size_t)R_auto * 64 * 512);
    rnd_bf16(q, 3.0f);
    Dev<uint8_t> wkv((size_t)(R_auto + 127) * 512), wsc((size_t)(R_auto + 127) * 16);
    Dev<uint8_t> ckv((size_t)(ctx / 2 + 1) * 256), csc((size_t)(ctx / 2 + 1) * 32);
    rnd_u8(wkv, 0x77, 0); rnd_u8(wsc, 7, 112); rnd_u8(ckv, 0xFF, 0); rnd_u8(csc, 0x1F, 0x10);
    Dev<float> sink(64); rnd_f32(sink, 2.0f);
    std::vector<int> th((size_t)R_auto * kmax);
    for (int r = 0; r < R_auto; ++r)
      for (int i = 0; i < kmax; ++i) th[(size_t)r * kmax + i] = i;
    Dev<int> topk(th.data(), th.size());
    attn::Window win{wkv.p, wsc.p, -1, p0 - 127};
    attn::Compressed cc{ckv.p, csc.p, ctx / 2 + 1};
    Dev<uint16_t> out_auto((size_t)R_auto * 64 * 512), out_exp((size_t)R_auto * 64 * 512);
    {
      ScopedEnv e5("DSGB10_PF_ATTN32", "5");
      dsk::sparse_attn_dp32_p(q.p, pos.p, R_auto, table.p, win, cc, topk.p, kmax, sink.p, out_auto.p, 0, 0, 0, nullptr);
    }
    {
      ScopedEnv e_ref("DSGB10_PF_ATTN32", R_auto < auto_thresh ? "2" : "4");
      dsk::sparse_attn_dp32_p(q.p, pos.p, R_auto, table.p, win, cc, topk.p, kmax, sink.p, out_exp.p, 0, 0, 0, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ha = out_auto.host(), he = out_exp.host();
    size_t diffs = 0;
    for (size_t i = 0; i < ha.size(); ++i) if (ha[i] != he[i]) ++diffs;
    if (diffs) ++g_failures;
    std::printf("%-44s R=%-3d diffs=%zu %s\n", "attn dp64 mode=5 auto dispatch", R_auto, diffs, diffs ? "FAIL" : "ok");
  }
}

// ---- reference cases (gen_attn.py) -------------------------------------------------------------------
struct Case {
  std::string dir, json;
  std::vector<int> layers, ratios;
  int T = 0, D = 0, index_topk = 0, cand_blocks = 0;
  bool has(const std::string& n) const { return npy_exists(dir + "/" + n + ".npy"); }
  Npy get(const std::string& n) const { return npy_load(dir + "/" + n + ".npy"); }
  int ratio(int L) const {
    for (size_t i = 0; i < layers.size(); ++i)
      if (layers[i] == L) return ratios[i];
    return 0;
  }
};
int json_int(const std::string& j, const std::string& key) {
  auto p = j.find("\"" + key + "\":");
  if (p == std::string::npos) die("manifest: no %s", key.c_str());
  return std::stoi(j.substr(p + key.size() + 3));
}
std::vector<int> json_ints(const std::string& j, const std::string& key) {
  auto p = j.find("\"" + key + "\":");
  if (p == std::string::npos) die("manifest: no %s", key.c_str());
  p = j.find('[', p) + 1;
  auto e = j.find(']', p);
  std::vector<int> v;
  std::stringstream ss(j.substr(p, e - p));
  std::string tok;
  while (std::getline(ss, tok, ',')) v.push_back(std::stoi(tok));
  return v;
}
Case load_case(const std::string& dir) {
  Case c;
  c.dir = dir;
  std::ifstream f(dir + "/manifest.json");
  if (!f) die("no manifest in %s", dir.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  c.json = ss.str();
  c.layers = json_ints(c.json, "layers");
  c.ratios = json_ints(c.json, "compress_ratios");
  c.T = json_int(c.json, "T");
  c.D = json_int(c.json, "decode");
  c.index_topk = json_int(c.json, "index_topk");
  c.cand_blocks = json_int(c.json, "cand_blocks");
  return c;
}
std::string P(int L, int call, const char* what) { return "L" + std::to_string(L) + "_c" + std::to_string(call) + "_" + what; }
std::string W(int L, const char* what) { return "L" + std::to_string(L) + "_" + what; }
int kv_source(int L) { return L < 2 ? -1 : L < 8 ? 2 : L < 14 ? 8 : L < 20 ? 14 : 20; }
int index_source(int L) { return L < 20 ? kv_source(L) : 20 + (L - 20) / 4 * 4; }

// a kv-source layer's caches after the prefill call, from the reference's projections (attn's compressor)
struct CompState {
  int ratio = 0, cap = 0;
  Dev<float2> table;
  Dev<uint16_t> wkv, wgate, norm, wk, knorm;
  Dev<float> carry_kv, carry_score;
  Dev<uint8_t> ckv_kv, ckv_sc, ik_k, ik_sc;
  void build(const Case& cs, int L, const int* pos, int rows) {
    ratio = cs.ratio(L);
    int maxpos = cs.T + cs.D;
    cap = maxpos / ratio + 1;
    table = Dev<float2>((size_t)maxpos * 32);
    attn::rope_table_build(table.p, maxpos, true, 0);
    wkv = to_dev<uint16_t>(cs.get(W(L, "w_c_wkv")));
    if (ratio > 1) wgate = to_dev<uint16_t>(cs.get(W(L, "w_c_wgate")));
    norm = to_dev<uint16_t>(cs.get(W(L, "w_c_norm")));
    wk = to_dev<uint16_t>(cs.get(W(L, "w_i_wk")));
    knorm = to_dev<uint16_t>(cs.get(W(L, "w_i_knorm")));
    carry_kv = Dev<float>(16 * 512);
    carry_score = Dev<float>(16 * 512);
    ckv_kv = Dev<uint8_t>((size_t)cap * 256);
    ckv_sc = Dev<uint8_t>((size_t)cap * 32);
    ik_k = Dev<uint8_t>((size_t)cap * 64);
    ik_sc = Dev<uint8_t>((size_t)cap * 4);
    Dev<float> kv((size_t)rows * 512), score((size_t)rows * 512);
    if (ratio > 1) {
      auto rk = cs.get(P(L, 0, "c_kv")), rs = cs.get(P(L, 0, "c_score"));
      CUDA_CHECK(cudaMemcpy(kv.p, rk.as<float>(), rk.data.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(score.p, rs.as<float>(), rs.data.size(), cudaMemcpyHostToDevice));
    } else {
      auto ref = cs.get(P(L, 0, "c_proj"));
      std::vector<float> f(ref.numel());
      for (size_t i = 0; i < f.size(); ++i) f[i] = bf2f(ref.as<uint16_t>()[i]);
      CUDA_CHECK(cudaMemcpy(kv.p, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    attn::CompressorWeights w{ratio, wkv.p, wgate.p, norm.p, wk.p, knorm.p};
    attn::compressor_emit(kv.p, score.p, pos, rows, w, {carry_kv.p, carry_score.p}, table.p,
                          {ckv_kv.p, ckv_sc.p, cap}, {ik_k.p, ik_sc.p, cap}, nullptr, 0, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
  }
};

// The prefill call (call 0) of every layer of a case: window from kv_write into a linear buffer, entries
// from the compressor, indices from the reference's itopk; the four 16-head slices of the 64 heads.
void test_attn_case(const std::string& dir) {
  Case cs = load_case(dir);
  const int rows = cs.T;
  std::vector<int> ph(rows);
  for (int i = 0; i < rows; ++i) ph[i] = i;
  Dev<int> pos(ph.data(), rows);
  std::map<int, CompState> comp;
  for (int L : cs.layers)
    if (L == kv_source(L) && cs.has(W(L, "w_c_wkv"))) comp[L].build(cs, L, pos.p, rows);
  const int kmax_c = (cs.index_topk + 63) / 64 * 64;
  for (int L : cs.layers) {
    if (!cs.has(P(L, 0, "q_pre"))) continue;
    int maxpos = cs.T + cs.D;
    Dev<float2> table((size_t)maxpos * 32);
    attn::rope_table_build(table.p, maxpos, cs.ratio(L) > 0, 0);
    auto kvw = to_dev<uint16_t>(cs.get(W(L, "w_kv_norm")));
    auto sink_h = cs.get(W(L, "attn_sink"));
    auto sink = to_dev<float>(sink_h);
    auto kvp = to_dev<uint16_t>(cs.get(P(L, 0, "kv_pre")));
    Dev<uint8_t> lin_kv((size_t)rows * 512), lin_sc((size_t)rows * 16);
    attn::Window win{lin_kv.p, lin_sc.p, -1, 0};
    attn::kv_write(kvp.p, kvw.p, pos.p, table.p, win, nullptr, rows, 0);
    attn::Compressed ckv{nullptr, nullptr, 0};
    Dev<int> topk;
    int kmax = 0;
    if (cs.ratio(L) > 0) {
      CompState& src = comp.at(kv_source(L));
      ckv = attn::Compressed{src.ckv_kv.p, src.ckv_sc.p, src.cap};
      auto it = cs.get(P(index_source(L), 0, "itopk"));
      int kr = (int)it.shape[1];
      kmax = kmax_c;
      std::vector<int> h((size_t)rows * kmax, -1);
      for (int r = 0; r < rows; ++r)
        for (int i = 0; i < kr; ++i) h[(size_t)r * kmax + i] = it.as<int>()[(size_t)r * kr + i];
      topk = Dev<int>(h.data(), h.size());
    }
    auto qpre = cs.get(P(L, 0, "q_pre"));
    auto oref = cs.get(P(L, 0, "o"));
    std::vector<uint16_t> got(oref.numel());
    for (int hs = 0; hs < 4; ++hs) {
      std::vector<uint16_t> qh((size_t)rows * 16 * 512);
      for (int r = 0; r < rows; ++r)
        std::memcpy(qh.data() + (size_t)r * 16 * 512, qpre.as<uint16_t>() + ((size_t)r * 64 + hs * 16) * 512, 16 * 512 * 2);
      Dev<uint16_t> q(qh.data(), qh.size()), out(qh.size());
      dsk::sparse_attn_p(q.p, pos.p, rows, table.p, win, ckv, topk.p, kmax, sink.p + hs * 16, out.p, 0);
      auto ho = out.host();
      for (int r = 0; r < rows; ++r)
        std::memcpy(got.data() + ((size_t)r * 64 + hs * 16) * 512, ho.data() + (size_t)r * 16 * 512, 16 * 512 * 2);
    }
    std::string nm = dir.substr(dir.find_last_of('/') + 1) + " " + P(L, 0, "attn_o");
    report(nm + " vs model.py", cmp_bf16(got.data(), oref.as<uint16_t>(), oref.numel()), false, false);
    auto qref = cs.get(P(L, 0, "q"));
    auto freqs = cs.get(W(L, "freqs"));
    auto wkv = lin_kv.host(), wsc = lin_sc.host();
    std::vector<uint8_t> hk, hsc;
    std::vector<int> ht;
    if (kmax) {
      hk = comp.at(kv_source(L)).ckv_kv.host();
      hsc = comp.at(kv_source(L)).ckv_sc.host();
      ht = topk.host();
    }
    Truth tr;
    std::vector<double> o;
    for (int r : {0, 1, 63, 127, 128, 129, 200, 299, 450, 599}) {
      if (r >= rows) continue;
      int p = ph[r];
      std::vector<std::vector<float>> keys;
      for (int kp = std::max(0, p - 127); kp <= p; ++kp) keys.push_back(win_key(wkv, wsc, kp));
      for (int i = 0; i < kmax; ++i) {
        int e = ht[(size_t)r * kmax + i];
        if (e >= 0) keys.push_back(ckv_key(hk, hsc, e));
      }
      for (int h = 0; h < 64; ++h) {
        size_t off = ((size_t)r * 64 + h) * 512;
        std::vector<float> qv(512);
        for (int d = 0; d < 512; ++d) qv[d] = bf2f(qref.as<uint16_t>()[off + d]);
        attn_truth(qv.data(), keys, sink_h.as<float>()[h], freqs.as<float>() + (size_t)p * 64, o);
        tr.add(o, got.data() + off, oref.as<uint16_t>() + off);
      }
    }
    tr.report(nm, "model.py");
    CUDA_CHECK(cudaDeviceSynchronize());
  }
}

// ---- indexer -----------------------------------------------------------------------------------------
// head weights as index_q_prep makes them: bf16 values times 2^-6
__global__ void fill_w(float* p, size_t n, uint32_t seed) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    float v = ((hash32(i, seed) & 0xFFFFFF) * (1.0f / 8388608.0f) - 1.0f) * 2.0f;
    p[i] = __uint_as_float(__float_as_uint(v) & 0xffff0000u) * 0x1p-6f;
  }
}
int rows_equal(const std::vector<int>& a, const std::vector<int>& b, int rows, int k, int* first_bad) {
  int ok = 0;
  *first_bad = -1;
  for (int r = 0; r < rows; ++r) {
    bool eq = std::equal(a.begin() + (size_t)r * k, a.begin() + (size_t)(r + 1) * k, b.begin() + (size_t)r * k);
    ok += eq;
    if (!eq && *first_bad < 0) *first_bad = r;
  }
  return ok;
}
void report_rows(const std::string& name, int ok, int rows) {
  bool pass = ok == rows;
  if (!pass) ++g_failures;
  std::printf("%-44s rows equal %d/%d %s\n", name.c_str(), ok, rows, pass ? "ok" : "FAIL");
}
// keys over each row's [0, n) against attn's: element-wise equality
void report_keys(const std::string& name, const Dev<uint16_t>& got, const Dev<uint16_t>& ref, int rows, int stride, int n) {
  auto g = got.host(), r = ref.host();
  long bad = 0;
  int first = -1;
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < n; ++j)
      if (g[(size_t)i * stride + j] != r[(size_t)i * stride + j]) {
        if (first < 0) first = i * 0 + j, std::printf("  %s: row %d pos %d: %04x vs %04x\n", name.c_str(), i, j,
                                                      g[(size_t)i * stride + j], r[(size_t)i * stride + j]);
        ++bad;
      }
  if (bad) ++g_failures;
  std::printf("%-44s %ld of %ld keys differ from attn::index_score %s\n", name.c_str(), bad, (long)rows * n,
              bad ? "FAIL" : "ok");
}

// R rows ending at ctx on random queries and keys: keys (and block maxima) bit-identical to attn's dense
// scan, the batched selection equal to attn::index_topk's
void test_index_synth(int R, int ctx, int ratio, bool pool, int batch) {
  const int n = ctx / ratio, cap = n + 64, stride = (n + 255) / 256 * 256, K = 512, KB = 2048;
  std::vector<int> ph(R);
  for (int r = 0; r < R; ++r) ph[r] = ctx - R + r;
  Dev<int> pos(ph.data(), R);
  Dev<uint8_t> qq((size_t)R * 32 * 64), kk((size_t)cap * 64), ksc((size_t)cap * 4), qsc8((size_t)R * 32 * 4);
  Dev<float> qw((size_t)R * 32);
  rnd_u8(qq, 0xFF, 0);
  rnd_u8(kk, 0xFF, 0);
  rnd_u8(ksc, 7, 120);
  rnd_u8(qsc8, 7, 122);
  fill_w<<<512, 256>>>(qw.p, qw.n, g_seed++);
  attn::IndexQ q{qq.p, reinterpret_cast<uint32_t*>(qsc8.p), qw.p};
  attn::IndexKeys ik{kk.p, ksc.p, cap};
  Dev<uint16_t> kref((size_t)R * stride), kgot((size_t)R * stride), bref((size_t)R * stride / 8),
      bgot((size_t)R * stride / 8);
  attn::index_score(q, pos.p, R, ratio, ik, attn::IndexScan{}, n, kref.p, stride, pool ? bref.p : nullptr, stride / 8, 0);
  dsk::index_score_p(q, pos.p, R, ratio, ik, n, kgot.p, stride, pool ? bgot.p : nullptr, stride / 8, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  char nm[96];
  std::snprintf(nm, sizeof nm, "index synth R=%d ctx=%d ratio=%d%s", R, ctx, ratio, pool ? " pool" : "");
  report_keys(std::string(nm) + " keys", kgot, kref, R, stride, n);
  if (pool) report_keys(std::string(nm) + " bkeys", bgot, bref, R, stride / 8, (n + 7) / 8);
  Dev<int> tref((size_t)R * K), tgot((size_t)R * K), pref((size_t)R * KB), pgot((size_t)R * KB);
  Dev<uint16_t> kyr((size_t)R * K), kyg((size_t)R * K), pkr((size_t)R * KB), pkg((size_t)R * KB);
  attn::index_topk(kref.p, stride, pos.p, R, ratio, attn::IndexScan{}, n, false, K, tref.p, kyr.p, K, 0);
  if (pool) attn::index_topk(bref.p, stride / 8, pos.p, R, ratio, attn::IndexScan{}, n, true, KB, pref.p, pkr.p, KB, 0);
  Dev<uint16_t> scratch((size_t)batch * stride), bscratch((size_t)batch * stride / 8);
  dsk::index_topk_p(q, pos.p, R, ratio, ik, n, batch, scratch.p, stride, K, tgot.p, kyg.p, pool ? bscratch.p : nullptr,
                    KB, pgot.p, pkg.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  int bad;
  report_rows(std::string(nm) + " topk", rows_equal(tgot.host(), tref.host(), R, K, &bad), R);
  if (pool) report_rows(std::string(nm) + " pool", rows_equal(pgot.host(), pref.host(), R, KB, &bad), R);
}

// Regression (P0-1): block-list scans with len >= 65536 on > kMaxDecodeRows rows must not issue a cache-streaming
// store (__stcs) to the shared-memory skeys buffer. Covers both wide block kernels: n = 8192 (<= 16384, 512-thread
// kernel) and n = 16800 (> 16384, kSelThreads kernel), with pos = 70000 -> len = 70001.
void test_indexer_blocks_wide_over64k() {
  const int R = 20, pos0 = 70000, K = 512;
  std::vector<int> ph(R, pos0);
  Dev<int> pos(ph.data(), R);
  Dev<float2> table((size_t)(pos0 + 1) * 32);
  attn::rope_table_build(table.p, pos0 + 1, true, 0);
  Dev<uint16_t> iq((size_t)R * attn::kIdxHeads * attn::kIdxDim);
  Dev<float> wp((size_t)R * attn::kIdxHeads);
  rnd_bf16(iq, 1.0f);
  fill_w<<<512, 256>>>(wp.p, wp.n, g_seed++);
  for (const int ratio : {1, 2}) {
    for (const int nblocks : {1024, 1025, 2100}) {
      const int n = nblocks * 8;
      for (int slots_mode = 0; slots_mode < 2; ++slots_mode) {
        const int nslots = slots_mode ? 2 : 1;
        Dev<uint8_t> kk((size_t)nslots * n * 64), ksc((size_t)nslots * n * 4);
        rnd_u8(kk, 0xFF, 0);
        rnd_u8(ksc, 7, 120);
        std::vector<int> hsl(R);
        for (int r = 0; r < R; ++r) hsl[r] = slots_mode ? (r % nslots) : 0;
        Dev<int> slot(hsl.data(), R);
        attn::IndexKeys ik{kk.p, ksc.p, n};
        if (slots_mode) {
          ik.slot = slot.p;
          ik.k_stride = (size_t)n * 64;
          ik.sc_stride = (size_t)n * 4;
        }
        std::vector<int> hb((size_t)R * nblocks);
        for (int r = 0; r < R; ++r)
          for (int j = 0; j < nblocks; ++j) hb[(size_t)r * nblocks + j] = j;  // entries [0, nblocks) stay in-bounds of cap=n
        Dev<int> blocks(hb.data(), hb.size());
        const int kstride = (n + 15) & ~15;
        Dev<uint16_t> keys((size_t)R * kstride);
        Dev<int> top((size_t)R * K);
        Dev<uint16_t> tkey((size_t)R * K);
        Dev<uint32_t> scratch(attn::index_dense_scratch() / sizeof(uint32_t));
        attn::IndexSel sel{K, top.p, tkey.p, K};
        for (int rep = 0; rep < 2; ++rep) {
          attn::index_dense_blocks(iq.p, wp.p, pos.p, table.p, R, ratio, ik, blocks.p, nblocks, keys.p, kstride, sel,
                                   scratch.p, false, 0);
          CUDA_CHECK(cudaDeviceSynchronize());
        }
        const std::vector<int> ht = top.host();
        int bad = 0, valid = 0, dup = 0;
        for (int r = 0; r < R; ++r) {
          std::vector<int> rv;
          rv.reserve(K);
          for (int i = 0; i < K; ++i) {
            const int v = ht[(size_t)r * K + i];
            if (v == -1) continue;
            ++valid;
            if (v < 0 || v >= n) ++bad;
            else rv.push_back(v);
          }
          std::sort(rv.begin(), rv.end());
          for (size_t i = 1; i < rv.size(); ++i)
            if (rv[i] == rv[i - 1]) ++dup;
        }
        int parity_bad = 0;
        if ((nblocks == 1024 || nblocks == 1025) && ratio == 1) {
          // Reference: one row per call takes index_dense_blocks' non-wide dense path; compare top-K sets.
          Dev<int> rtop(K);
          Dev<uint16_t> rkey(K);
          Dev<uint32_t> rscratch(attn::index_dense_scratch() / sizeof(uint32_t));
          attn::IndexSel rsel{K, rtop.p, rkey.p, K};
          for (int r = 0; r < R; ++r) {
            attn::IndexKeys rik{kk.p, ksc.p, n};
            if (slots_mode) {
              rik.slot = slot.p + r;
              rik.k_stride = (size_t)n * 64;
              rik.sc_stride = (size_t)n * 4;
            }
            attn::index_dense_blocks(iq.p + (size_t)r * attn::kIdxHeads * attn::kIdxDim, wp.p + (size_t)r * attn::kIdxHeads,
                                     pos.p + r, table.p, 1, ratio, rik, blocks.p + (size_t)r * nblocks, nblocks, keys.p,
                                     kstride, rsel, rscratch.p, false, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::vector<int> hrt = rtop.host();
            std::vector<int> got, ref;
            got.reserve(K), ref.reserve(K);
            for (int i = 0; i < K; ++i) {
              const int gv = ht[(size_t)r * K + i], rv = hrt[i];
              if (gv != -1) got.push_back(gv);
              if (rv != -1) ref.push_back(rv);
            }
            std::sort(got.begin(), got.end());
            std::sort(ref.begin(), ref.end());
            if (got != ref) ++parity_bad;
          }
        }
        const bool pass = bad == 0 && valid == R * K && dup == 0 && parity_bad == 0;
        if (!pass) ++g_failures;
        std::printf("indexer blocks wide over64k nblocks=%d ratio=%d slots=%d (n=%d, pos=%d): valid=%d bad=%d dup=%d parity_bad=%d %s\n",
                    nblocks, ratio, slots_mode, n, pos0, valid, bad, dup, parity_bad, pass ? "ok" : "FAIL");
      }
    }
  }
}

// Wave 1 Track C: persistent SB256 indexer cache across incremental chunks across partial superblock
// boundaries (0 diffs vs fresh build) plus strided m % 4 pack/unpack round-trip bit-exactness.
void test_idx_persist_sb() {
  ScopedEnv env_prune("DSGB10_PF_IDX_PRUNE", "2");
  ScopedEnv env_nth("DSGB10_PF_IDX_NTHRESH", "1024");
  ScopedEnv env_psb("DSGB10_PF_IDX_PERSIST_SB", "1");
  {
    const int R = 64, K = 512, ratio = 2, cap_sb = 64, max_cap_n = 16384;
    const int stride = 16384, batch = 64, cap = std::max(max_cap_n / ratio + 128, 8448);
    Dev<uint8_t> qq((size_t)R * 32 * 64), kk((size_t)cap * 64), ksc((size_t)cap * 4), qsc8((size_t)R * 32 * 4);
    Dev<float> qw((size_t)R * 32);
    rnd_u8(qq, 0xFF, 0);
    rnd_u8(kk, 0xFF, 0);
    rnd_u8(ksc, 7, 120);
    rnd_u8(qsc8, 7, 122);
    fill_w<<<512, 256>>>(qw.p, qw.n, g_seed++);
    attn::IndexQ q{qq.p, reinterpret_cast<uint32_t*>(qsc8.p), qw.p};
    attn::IndexKeys ik{kk.p, ksc.p, cap};
    Dev<int> pos(R);
    Dev<uint16_t> scratch((size_t)batch * stride);
    Dev<int> top_p((size_t)R * K), top_r((size_t)R * K);
    Dev<uint16_t> key_p((size_t)R * K), key_r((size_t)R * K);
    Dev<uint16_t> sbc((size_t)cap_sb * 128), sbhw((size_t)cap_sb * 128);
    Dev<float> sbrad((size_t)cap_sb * 4);
    Dev<uint8_t> sbmeta(dsk::idx_sb_meta_bytes(cap_sb));
    dsk::IdxSbCache cache;
    cache.sb_c = sbc.p, cache.sb_hw = sbhw.p, cache.sb_rad4 = sbrad.p, cache.sb_meta = sbmeta.p;
    cache.cap_sb = cap_sb;
    cache.ik_k = ik.k, cache.ik_sc = ik.sc, cache.ratio = ratio;
    cache.valid_full_sb = 0, cache.unit = 0, cache.gen = 1, cache.next_a = -1;
    const int nlims[4] = {1100, 2300, 4100, 8200};
    int prev_full = 0;
    for (int ci = 0; ci < 4; ++ci) {
      const int nlim = nlims[ci], pos_last = nlim * ratio - 1;
      std::vector<int> ph(R);
      for (int r = 0; r < R; ++r) ph[r] = pos_last - (R - 1 - r);
      CUDA_CHECK(cudaMemcpy(pos.p, ph.data(), (size_t)R * 4, cudaMemcpyHostToDevice));
      const int mn = (nlim + 255) / 256 * 256;
      cache.valid_full_sb = prev_full;
      cache.built_this_call = false;
      dsk::index_topk_p(q, pos.p, R, ratio, ik, mn, batch, scratch.p, stride, K, top_p.p, key_p.p, nullptr, 0,
                        nullptr, nullptr, 0, nullptr, nullptr, &cache);
      CUDA_CHECK(cudaDeviceSynchronize());
      const bool built = cache.built_this_call;
      const int new_full = built ? (std::min(mn, (pos_last + 1) / ratio) / 256) : 0;
      dsk::index_topk_p(q, pos.p, R, ratio, ik, mn, batch, scratch.p, stride, K, top_r.p, key_r.p, nullptr, 0,
                        nullptr, nullptr, 0, nullptr, nullptr, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      auto tp = top_p.host(), tr = top_r.host();
      auto kp = key_p.host(), kr = key_r.host();
      long badp = 0, badk = 0;
      for (size_t i = 0; i < tp.size(); ++i) badp += tp[i] != tr[i];
      for (size_t i = 0; i < kp.size(); ++i) badk += kp[i] != kr[i];
      const bool pass = built && badp == 0 && badk == 0;
      if (!pass) ++g_failures;
      std::printf("idx persist sb chunk %d n_lim=%5d built=%d valid_full=%d->%d topk_bad=%ld key_bad=%ld %s\n",
                  ci, nlim, (int)built, prev_full, new_full, badp, badk, pass ? "ok" : "FAIL");
      prev_full = new_full;
      cache.valid_full_sb = prev_full;
    }
  }
  {
    const int Q = 64, KK = 512, M4t = 4 * Q;
    const int row_q = 32 * 64, row_scb = 32 * 4, row_wb = 32 * 4, row_b = dsk::kIdxStridedRowBytes;
    Dev<uint8_t> qbig((size_t)M4t * row_q), scbig8((size_t)M4t * row_scb), wbig8((size_t)M4t * row_wb);
    rnd_u8(qbig, 0xFF, 0);
    rnd_u8(scbig8, 0xFF, 0);
    rnd_u8(wbig8, 0xFF, 0);
    std::vector<int> posh((size_t)M4t);
    for (int m = 0; m < M4t; ++m) posh[m] = 4096 + 3 * m;
    Dev<int> posbig(posh.data(), M4t);
    Dev<uint8_t> send_all((size_t)M4t * row_b), recv_all((size_t)M4t * row_b);
    Dev<uint8_t> qout_all((size_t)M4t * row_q), scout_all((size_t)M4t * row_scb), wout_all((size_t)M4t * row_wb);
    Dev<int> posout_all(M4t);
    for (int r = 0; r < 4; ++r) {
      attn::IndexQ qr{qbig.p + (size_t)r * Q * row_q,
                      reinterpret_cast<uint32_t*>(scbig8.p + (size_t)r * Q * row_scb),
                      reinterpret_cast<float*>(wbig8.p + (size_t)r * Q * row_wb)};
      dsk::idx_strided_pack_q(qr, posbig.p + (size_t)r * Q, Q, send_all.p + (size_t)r * Q * row_b, 0);
    }
    const size_t blk = (size_t)(Q / 4) * row_b;
    for (int r = 0; r < 4; ++r)
      for (int s = 0; s < 4; ++s)
        CUDA_CHECK(cudaMemcpy(recv_all.p + (size_t)r * Q * row_b + (size_t)s * blk,
                              send_all.p + (size_t)s * Q * row_b + (size_t)r * blk, blk, cudaMemcpyDeviceToDevice));
    for (int r = 0; r < 4; ++r) {
      attn::IndexQ qo{qout_all.p + (size_t)r * Q * row_q,
                      reinterpret_cast<uint32_t*>(scout_all.p + (size_t)r * Q * row_scb),
                      reinterpret_cast<float*>(wout_all.p + (size_t)r * Q * row_wb)};
      dsk::idx_strided_unpack_q(recv_all.p + (size_t)r * Q * row_b, qo, posout_all.p + (size_t)r * Q, Q, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hqbig((size_t)M4t * row_q), hsc((size_t)M4t * row_scb), hw((size_t)M4t * row_wb);
    std::vector<uint8_t> hqo((size_t)M4t * row_q), hsco((size_t)M4t * row_scb), hwo((size_t)M4t * row_wb);
    std::vector<int> hpo(M4t);
    CUDA_CHECK(cudaMemcpy(hqbig.data(), qbig.p, hqbig.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hsc.data(), scbig8.p, hsc.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hw.data(), wbig8.p, hw.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hqo.data(), qout_all.p, hqo.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hsco.data(), scout_all.p, hsco.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hwo.data(), wout_all.p, hwo.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hpo.data(), posout_all.p, hpo.size() * 4, cudaMemcpyDeviceToHost));
    long badq = 0, badsc = 0, badw = 0, badpos = 0;
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < Q; ++k) {
        const int m = r + 4 * k;
        const size_t oo = ((size_t)r * Q + k) * row_q, oi = (size_t)m * row_q;
        for (int d = 0; d < row_q; ++d) badq += hqo[oo + d] != hqbig[oi + d];
        const size_t so = ((size_t)r * Q + k) * row_scb, si = (size_t)m * row_scb;
        for (int d = 0; d < row_scb; ++d) badsc += hsco[so + d] != hsc[si + d];
        const size_t wo = ((size_t)r * Q + k) * row_wb, wi = (size_t)m * row_wb;
        for (int d = 0; d < row_wb; ++d) badw += hwo[wo + d] != hw[wi + d];
        badpos += hpo[(size_t)r * Q + k] != posh[m];
      }
    const bool pass = badq == 0 && badsc == 0 && badw == 0 && badpos == 0;
    if (!pass) ++g_failures;
    std::printf("idx strided pack/unpack Q=%d: bad q=%ld sc=%ld w=%ld pos=%ld %s\n", Q, badq, badsc, badw, badpos,
                pass ? "ok" : "FAIL");
    Dev<int> tin((size_t)M4t * KK), trecv((size_t)M4t * KK), tout((size_t)M4t * KK);
    std::vector<int> hlin((size_t)M4t * KK);
    for (int r = 0; r < 4; ++r)
      for (int k = 0; k < Q; ++k)
        for (int d = 0; d < KK; ++d) hlin[((size_t)r * Q + k) * KK + d] = (r + 4 * k) * KK + d;
    CUDA_CHECK(cudaMemcpy(tin.p, hlin.data(), hlin.size() * 4, cudaMemcpyHostToDevice));
    for (int o = 0; o < 4; ++o) {
      const size_t blk2 = (size_t)(Q / 4) * KK;
      for (int s = 0; s < 4; ++s)
        CUDA_CHECK(cudaMemcpy(trecv.p + (size_t)o * Q * KK + (size_t)s * blk2,
                              tin.p + (size_t)s * Q * KK + (size_t)o * blk2, blk2 * 4, cudaMemcpyDeviceToDevice));
      dsk::idx_strided_unpack_topk(trecv.p + (size_t)o * Q * KK, Q, KK, tout.p + (size_t)o * Q * KK, KK, 0);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto ht = tout.host();
    long badt = 0;
    for (int o = 0; o < 4; ++o)
      for (int i = 0; i < Q; ++i)
        for (int d = 0; d < KK; ++d) badt += ht[((size_t)o * Q + i) * KK + d] != (o * Q + i) * KK + d;
    const bool tpass = badt == 0;
    if (!tpass) ++g_failures;
    std::printf("idx strided unpack_topk Q=%d K=%d: bad=%ld %s\n", Q, KK, badt, tpass ? "ok" : "FAIL");
  }
}

// The prefill call of the case's index-source layers: keys against attn's, top-k against model.py's
// (and layer 20's pool against its candidate mask)
void test_index_case(const std::string& dir) {
  Case cs = load_case(dir);
  const int rows = cs.T, K = cs.index_topk, KB = cs.cand_blocks;
  std::vector<int> ph(rows);
  for (int i = 0; i < rows; ++i) ph[i] = i;
  Dev<int> pos(ph.data(), rows);
  std::map<int, CompState> comp;
  for (int L : cs.layers)
    if (L == kv_source(L) && cs.has(W(L, "w_c_wkv"))) comp[L].build(cs, L, pos.p, rows);
  const std::string cname = dir.substr(dir.find_last_of('/') + 1);
  for (int L : cs.layers) {
    if (L >= 24 || index_source(L) != L || !comp.count(kv_source(L)) || !cs.has(P(L, 0, "iq_pre"))) continue;
    CompState& src = comp.at(kv_source(L));
    const int ratio = src.ratio, maxc = (cs.T + cs.D) / ratio + 1, n = rows / ratio;
    const int stride = (maxc + 255) / 256 * 256;
    auto rwp = cs.get(P(L, 0, "iw_proj"));
    std::vector<float> wph(rwp.numel());
    for (size_t i = 0; i < wph.size(); ++i) wph[i] = bf2f(rwp.as<uint16_t>()[i]);
    Dev<float> wp(wph.data(), wph.size());
    auto iq_pre = to_dev<uint16_t>(cs.get(P(L, 0, "iq_pre")));
    Dev<uint8_t> qq((size_t)rows * 32 * 64);
    Dev<uint32_t> qsc((size_t)rows * 32);
    Dev<float> qw((size_t)rows * 32);
    attn::IndexQ q{qq.p, qsc.p, qw.p};
    attn::index_q_prep(iq_pre.p, wp.p, pos.p, src.table.p, q, nullptr, rows, 0);
    const bool pool = L == 20;
    attn::IndexKeys ik{src.ik_k.p, src.ik_sc.p, src.cap};
    Dev<uint16_t> kref((size_t)rows * stride), kgot((size_t)rows * stride), bref((size_t)rows * stride / 8),
        bgot((size_t)rows * stride / 8);
    attn::index_score(q, pos.p, rows, ratio, ik, attn::IndexScan{}, maxc, kref.p, stride, pool ? bref.p : nullptr,
                      stride / 8, 0);
    dsk::index_score_p(q, pos.p, rows, ratio, ik, maxc, kgot.p, stride, pool ? bgot.p : nullptr, stride / 8, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::string nm = cname + " " + P(L, 0, "index");
    report_keys(nm + " keys", kgot, kref, rows, stride, n);
    if (pool) report_keys(nm + " bkeys", bgot, bref, rows, stride / 8, (n + 7) / 8);
    Dev<int> top((size_t)rows * K), pl((size_t)rows * KB);
    Dev<uint16_t> topkey((size_t)rows * K), plkey((size_t)rows * KB);
    Dev<uint16_t> scratch((size_t)64 * stride), bscratch((size_t)64 * stride / 8);
    dsk::index_topk_p(q, pos.p, rows, ratio, ik, maxc, 64, scratch.p, stride, K, top.p, topkey.p,
                      pool ? bscratch.p : nullptr, KB, pl.p, plkey.p, 0);
    auto ref = cs.get(P(L, 0, "itopk"));
    auto ht = top.host();
    int kref_w = (int)ref.shape[1], ok = 0;
    for (int r = 0; r < rows; ++r) {
      bool eq = true;
      for (int i = 0; i < K; ++i) eq &= ht[(size_t)r * K + i] == (i < kref_w ? ref.as<int>()[(size_t)r * kref_w + i] : -1);
      ok += eq;
    }
    report_rows(nm + " itopk vs model.py", ok, rows);
    if (pool) {
      auto hp = pl.host();
      auto cand = cs.get(P(L, 0, "icand"));
      int w = (int)cand.shape[1], okp = 0;
      for (int r = 0; r < rows; ++r) {
        std::vector<uint8_t> m(w, 0);
        for (int i = 0; i < KB; ++i) {
          int b = hp[(size_t)r * KB + i];
          for (int p = b * 8; b >= 0 && p < b * 8 + 8 && p < w; ++p) m[p] = 1;
        }
        okp += std::memcmp(m.data(), cand.as<uint8_t>() + (size_t)r * w, w) == 0;
      }
      report_rows(nm + " icand vs model.py", okp, rows);
    }
  }
}

// ---- compressor --------------------------------------------------------------------------------------
std::vector<uint16_t> host_bf16(size_t n, uint32_t seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = h_f2bf(u(rng));
  return v;
}
// entries of width w (bytes) that differ between two caches
int entries_differ(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int n, int w, int* first) {
  int bad = 0;
  *first = -1;
  for (int e = 0; e < n; ++e)
    if (std::memcmp(a.data() + (size_t)e * w, b.data() + (size_t)e * w, w)) {
      if (*first < 0) *first = e;
      ++bad;
    }
  return bad;
}
void report_entries(const std::string& name, int bad, int n, int per_mille) {
  const bool ok = (int64_t)bad * 1000 <= (int64_t)n * per_mille;
  if (!ok) ++g_failures;
  std::printf("%-44s entries differing from attn's %d/%d (allowed %d per mille) %s\n", name.c_str(), bad, n, per_mille,
              ok ? "ok" : "FAIL");
}
struct CompCaches {
  int cap;
  Dev<uint8_t> kv, sc, ik, isc;
  Dev<float> ckv, csc;
  explicit CompCaches(int c) : cap(c), kv((size_t)c * 256), sc((size_t)c * 32), ik((size_t)c * 64), isc((size_t)c * 4),
                               ckv(16 * 512), csc(16 * 512) {}
  attn::Compressed ckvs() const { return {kv.p, sc.p, cap}; }
  attn::IndexKeys iks() const { return {ik.p, isc.p, cap}; }
  attn::CompressorCarry carry() const { return {ckv.p, csc.p}; }
};
// compressor_emit_p against attn::compressor_emit on the same projections and carry: KV entries and the
// carry bit-identical, index keys equal but for rare entries (wk's summation order)
void compare_emit(const std::string& nm, const float* kv, const float* score, const int* pos, int rows,
                  const attn::CompressorWeights& w, const float2* table, int cap, const std::vector<float>& carry_kv,
                  const std::vector<float>& carry_sc) {
  CompCaches A(cap), D(cap);
  for (CompCaches* c : {&A, &D}) {
    CUDA_CHECK(cudaMemcpy(c->ckv.p, carry_kv.data(), carry_kv.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(c->csc.p, carry_sc.data(), carry_sc.size() * 4, cudaMemcpyHostToDevice));
  }
  attn::compressor_emit(kv, score, pos, rows, w, A.carry(), table, A.ckvs(), A.iks(), nullptr, 0, 0);
  dsk::compressor_emit_p(kv, score, pos, rows, w, D.carry(), table, D.ckvs(), D.iks(), 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  int f1, f2, f3, f4;
  const int bkv = entries_differ(A.kv.host(), D.kv.host(), cap, 256, &f1) + entries_differ(A.sc.host(), D.sc.host(), cap, 32, &f2);
  report_entries(nm + " ckv entries", bkv, cap, 0);
  const int bik = entries_differ(A.ik.host(), D.ik.host(), cap, 64, &f3) + entries_differ(A.isc.host(), D.isc.host(), cap, 4, &f4);
  report_entries(nm + " index keys", bik, cap, 10);
  if (w.ratio > 1) {
    const bool ok = A.ckv.host() == D.ckv.host() && A.csc.host() == D.csc.host();
    if (!ok) ++g_failures;
    std::printf("%-44s carry %s\n", (nm + " carry").c_str(), ok ? "equal ok" : "differs FAIL");
  }
}
// rows consecutive positions from p0 on random weights: projections against attn::compressor_project, the
// entries from attn's projections against attn::compressor_emit
void test_comp_synth(int rows, int ratio, int p0) {
  const int maxpos = p0 + rows + 1, cap = maxpos / ratio + 1;
  char nm[64];
  std::snprintf(nm, sizeof nm, "comp synth rows=%d ratio=%d p0=%d", rows, ratio, p0);
  Dev<float2> table((size_t)maxpos * 32);
  attn::rope_table_build(table.p, maxpos, true, 0);
  Dev<uint16_t> x((size_t)rows * 5120), wkv(512 * 5120), wgate(512 * 5120), wk(128 * 512);
  rnd_bf16(x, 2.0f);
  rnd_bf16(wkv, 0.03f);
  rnd_bf16(wgate, 0.05f);
  rnd_bf16(wk, 0.08f);
  auto hn = host_bf16(512, 11 + rows, 0.5f, 1.5f), hk = host_bf16(128, 12 + rows, 0.5f, 1.5f);
  Dev<uint16_t> norm(hn.data(), hn.size()), knorm(hk.data(), hk.size());
  attn::CompressorWeights w{ratio, wkv.p, ratio > 1 ? wgate.p : nullptr, norm.p, wk.p, knorm.p};
  std::vector<int> ph(rows);
  for (int r = 0; r < rows; ++r) ph[r] = p0 + r;
  Dev<int> pos(ph.data(), rows);
  Dev<float> kva((size_t)rows * 512), sca((size_t)rows * 512), kvd((size_t)rows * 512), scd((size_t)rows * 512);
  attn::compressor_project(x.p, w, kva.p, sca.p, rows, 0);
  dsk::compressor_project_p(x.p, w, kvd.p, scd.p, rows, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  if (ratio > 1) {
    report(std::string(nm) + " kv proj", cmp_f32(kvd.host().data(), kva.host().data(), kva.n, 1e-5, 1e-5));
    report(std::string(nm) + " score proj", cmp_f32(scd.host().data(), sca.host().data(), sca.n, 1e-5, 1e-5));
  } else {
    report(std::string(nm) + " kv proj (bf16)", cmp_f32(kvd.host().data(), kva.host().data(), kva.n, 1e-2, 1e-4));
  }
  std::vector<float> ck(16 * 512), cs(16 * 512);
  std::mt19937 rng(5 + rows);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto& v : ck) v = nd(rng);
  for (auto& v : cs) v = nd(rng);
  compare_emit(nm, kva.p, sca.p, pos.p, rows, w, table.p, cap, ck, cs);
}
// the prefill call of a case's kv-source layers: projections against model.py's, the entries (from
// model.py's projections) against attn::compressor_emit's, which equal model.py's
void test_comp_case(const std::string& dir) {
  Case cs = load_case(dir);
  const std::string cname = dir.substr(dir.find_last_of('/') + 1);
  const int rows = cs.T;
  std::vector<int> ph(rows);
  for (int i = 0; i < rows; ++i) ph[i] = i;
  Dev<int> pos(ph.data(), rows);
  for (int L : cs.layers) {
    if (L != kv_source(L) || !cs.has(W(L, "w_c_wkv")) || !cs.has(P(L, 0, "x"))) continue;
    const int ratio = cs.ratio(L), maxpos = cs.T + cs.D, cap = maxpos / ratio + 1;
    Dev<float2> table((size_t)maxpos * 32);
    attn::rope_table_build(table.p, maxpos, true, 0);
    auto wkv = to_dev<uint16_t>(cs.get(W(L, "w_c_wkv")));
    auto wgate = ratio > 1 ? to_dev<uint16_t>(cs.get(W(L, "w_c_wgate"))) : Dev<uint16_t>();
    auto norm = to_dev<uint16_t>(cs.get(W(L, "w_c_norm")));
    auto wk = to_dev<uint16_t>(cs.get(W(L, "w_i_wk")));
    auto knorm = to_dev<uint16_t>(cs.get(W(L, "w_i_knorm")));
    attn::CompressorWeights w{ratio, wkv.p, wgate.p, norm.p, wk.p, knorm.p};
    auto x = to_dev<uint16_t>(cs.get(P(L, 0, "x")));
    Dev<float> kv((size_t)rows * 512), score((size_t)rows * 512);
    dsk::compressor_project_p(x.p, w, kv.p, score.p, rows, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::string nm = cname + " " + P(L, 0, "comp");
    if (ratio > 1) {
      auto rk = cs.get(P(L, 0, "c_kv")), rs = cs.get(P(L, 0, "c_score"));
      report(nm + " kv proj vs model.py", cmp_f32(kv.host().data(), rk.as<float>(), rk.numel(), 1e-5, 1e-4));
      report(nm + " score proj vs model.py", cmp_f32(score.host().data(), rs.as<float>(), rs.numel(), 1e-5, 1e-4));
      CUDA_CHECK(cudaMemcpy(kv.p, rk.as<float>(), rk.data.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(score.p, rs.as<float>(), rs.data.size(), cudaMemcpyHostToDevice));
    } else {
      auto ref = cs.get(P(L, 0, "c_proj"));
      auto got = kv.host();
      std::vector<uint16_t> gb(got.size());
      for (size_t i = 0; i < got.size(); ++i) gb[i] = h_f2bf(got[i]);
      report(nm + " proj vs model.py", cmp_bf16(gb.data(), ref.as<uint16_t>(), ref.numel()));
      std::vector<float> f(ref.numel());
      for (size_t i = 0; i < f.size(); ++i) f[i] = bf2f(ref.as<uint16_t>()[i]);
      CUDA_CHECK(cudaMemcpy(kv.p, f.data(), f.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    compare_emit(nm, kv.p, score.p, pos.p, rows, w, table.p, cap, std::vector<float>(16 * 512, 0.f),
                 std::vector<float>(16 * 512, 0.f));
  }
}

// ---- mHC ---------------------------------------------------------------------------------------------
void report_u8(const std::string& name, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  if (bad) ++g_failures;
  std::printf("%-44s %zu of %zu bytes differ %s\n", name.c_str(), bad, a.size(), bad ? "FAIL" : "ok");
}
// One boundary on (res, sub, post, comb, pre) against attn's kernels: y, x and act_quant bit-identical,
// the next coefficients from attn::hc_partial + hc_finish within the projection's summation order.
void check_boundary_vs_attn(const std::string& nm, int T, const Dev<uint16_t>& res, const Dev<uint16_t>& sub,
                            const Dev<float>& pre, const Dev<float>& post, const Dev<float>& comb, const Dev<float>& fn,
                            const Dev<float>& scale, const Dev<float>& base, const Dev<uint16_t>& nw) {
  Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
  dsk::hc_fn_parts(fn.p, parts.p, 0);
  Dev<uint16_t> y((size_t)T * attn::kHcDim), x((size_t)T * attn::kDim);
  Dev<uint8_t> xq((size_t)T * attn::kDim), xs((size_t)T * attn::kDim / 32);
  Dev<float> po(T * 4), qo(T * 4), co(T * 16);
  dsk::HcBoundary a;
  a.sub = sub.p, a.res = res.p, a.pre = pre.p, a.post = post.p, a.comb = comb.p, a.fn_parts = parts.p;
  a.scale = scale.p, a.base = base.p, a.norm_w = nw.p, a.y = y.p, a.x_out = x.p, a.xq = xq.p, a.xs = xs.p;
  a.pre_out = po.p, a.post_out = qo.p, a.comb_out = co.p;
  dsk::hc_boundary_p(a, T, 0);
  Dev<uint16_t> yr((size_t)T * attn::kHcDim), xr((size_t)T * attn::kDim);
  Dev<uint8_t> xqr((size_t)T * attn::kDim), xsr((size_t)T * attn::kDim / 32);
  Dev<float> chunks((size_t)attn::hc_chunks(0, attn::kHcDim) * T * 25), part(T * 25), pr(T * 4), qr(T * 4), cr(T * 16);
  attn::hc_post(sub.p, res.p, post.p, comb.p, T, yr.p, 0);
  attn::hc_pre(yr.p, pre.p, T, nw.p, xr.p, nullptr, 0);
  dsk::act_quant(reinterpret_cast<const __nv_bfloat16*>(xr.p), T, attn::kDim, xqr.p, xsr.p, 0);
  attn::hc_partial(yr.p, T, fn.p, 0, attn::kHcDim, chunks.p, part.p, 0);
  attn::hc_finish(part.p, T, scale.p, base.p, pr.p, qr.p, cr.p, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  report(nm + " y = hc_post", cmp_bf16(y.host().data(), yr.host().data(), yr.n), true);
  report(nm + " x = norm(hc_pre)", cmp_bf16(x.host().data(), xr.host().data(), xr.n), true);
  report_u8(nm + " act_quant e4m3", xq.host(), xqr.host());
  report_u8(nm + " act_quant ue8m0", xs.host(), xsr.host());
  report(nm + " pre vs attn", cmp_f32(po.host().data(), pr.host().data(), pr.n, 1e-5));
  report(nm + " post vs attn", cmp_f32(qo.host().data(), qr.host().data(), qr.n, 1e-5));
  report(nm + " comb vs attn", cmp_f32(co.host().data(), cr.host().data(), cr.n, 1e-4));
  // without y and act_quant (layer 20's projection before the replay): the same x and mixes
  Dev<uint16_t> x2((size_t)T * attn::kDim);
  Dev<float> po2(T * 4), qo2(T * 4), co2(T * 16);
  a.y = nullptr, a.xq = a.xs = nullptr, a.x_out = x2.p, a.pre_out = po2.p, a.post_out = qo2.p, a.comb_out = co2.p;
  dsk::hc_boundary_p(a, T, 0);
  CUDA_CHECK(cudaDeviceSynchronize());
  report(nm + " without y: x", cmp_bf16(x2.host().data(), x.host().data(), x.n), true);
  report(nm + " without y: pre", cmp_f32(po2.host().data(), po.host().data(), po.n, 0), true);
  report(nm + " without y: comb", cmp_f32(co2.host().data(), co.host().data(), co.n, 0), true);
}
// gen_mhc.py's case: on the reference's stream x (no hc_post) the projection, the Sinkhorn and hc_pre
// against model.py's; with its sublayer output, hc_post against model.py's and the rest against attn's
void test_mhc_case(const std::string& dir) {
  std::ifstream f(dir + "/manifest.json");
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string json = ss.str();
  const auto layers = json_ints(json, "layers");
  const int T = json_int(json, "T");
  auto get = [&](const std::string& n) { return npy_load(dir + "/" + n + ".npy"); };
  for (int L : layers)
    for (const char* which : {"attn", "ffn"}) {
      const std::string p = "L" + std::to_string(L) + "_" + which + "_", nm = "mhc " + p;
      auto x = to_dev<uint16_t>(get(p + "x"));
      auto fn = to_dev<float>(get(p + "fn"));
      auto scale = to_dev<float>(get(p + "scale")), base = to_dev<float>(get(p + "base"));
      auto rpre = get(p + "pre"), rpost = get(p + "post"), rcomb = get(p + "comb"), rraw = get(p + "raw");
      auto rrs = get(p + "rsqrt"), ryp = get(p + "y_pre"), rypo = get(p + "y_post");
      auto pre = to_dev<float>(rpre), post = to_dev<float>(rpost), comb = to_dev<float>(rcomb);
      Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
      dsk::hc_fn_parts(fn.p, parts.p, 0);
      Dev<uint16_t> xo((size_t)T * attn::kDim);
      Dev<float> po(T * 4), qo(T * 4), co(T * 16), proj(T * 25);
      dsk::HcBoundary a;
      a.res = x.p, a.pre = pre.p, a.fn_parts = parts.p, a.scale = scale.p, a.base = base.p, a.x_out = xo.p;
      a.pre_out = po.p, a.post_out = qo.p, a.comb_out = co.p, a.proj_out = proj.p;
      dsk::hc_boundary_p(a, T, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      report(nm + "hc_pre vs model.py", cmp_bf16(xo.host().data(), ryp.as<uint16_t>(), ryp.numel()), true);
      auto hp = proj.host();
      std::vector<float> raw((size_t)T * 24), rs(T);
      for (int r = 0; r < T; ++r) {
        for (int i = 0; i < 24; ++i) raw[(size_t)r * 24 + i] = hp[(size_t)r * 25 + i];
        rs[r] = 1.0f / std::sqrt(hp[(size_t)r * 25 + 24] / attn::kHcDim);
      }
      report(nm + "projection vs model.py", cmp_f32(raw.data(), rraw.as<float>(), rraw.numel(), 1e-4, 1e-4));
      report(nm + "rsqrt vs model.py", cmp_f32(rs.data(), rrs.as<float>(), rrs.numel(), 1e-5));
      report(nm + "pre vs model.py", cmp_f32(po.host().data(), rpre.as<float>(), rpre.numel(), 1e-5));
      report(nm + "post vs model.py", cmp_f32(qo.host().data(), rpost.as<float>(), rpost.numel(), 1e-5));
      report(nm + "comb vs model.py", cmp_f32(co.host().data(), rcomb.as<float>(), rcomb.numel(), 1e-4));
      // hc_post into the stream
      auto sub = to_dev<uint16_t>(get(p + "sub"));
      Dev<uint16_t> y((size_t)T * attn::kHcDim);
      a.sub = sub.p, a.post = post.p, a.comb = comb.p, a.y = y.p, a.proj_out = nullptr;
      dsk::hc_boundary_p(a, T, 0);
      CUDA_CHECK(cudaDeviceSynchronize());
      report(nm + "hc_post vs model.py", cmp_bf16(y.host().data(), rypo.as<uint16_t>(), rypo.numel()), true);
      auto hn = host_bf16(attn::kDim, 3 + L, 0.5f, 1.5f);
      Dev<uint16_t> nw(hn.data(), hn.size());
      check_boundary_vs_attn(nm + "boundary", T, x, sub, pre, post, comb, fn, scale, base, nw);
    }
}
// many rows of a random stream (per-copy scales, outlier channels) through one boundary against attn's
// kernels, with the case's real hc weights when there are some
void test_mhc_synth(int T, const std::string& mhc_dir) {
  std::vector<float> hfn(24 * attn::kHcDim), hsc = {0.3f, 0.2f, 0.4f}, hb(24);
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.f, 1.f);
  if (npy_exists(mhc_dir + "/L2_ffn_fn.npy")) {
    auto a = npy_load(mhc_dir + "/L2_ffn_fn.npy"), b = npy_load(mhc_dir + "/L2_ffn_scale.npy"),
         c = npy_load(mhc_dir + "/L2_ffn_base.npy");
    std::memcpy(hfn.data(), a.as<float>(), hfn.size() * 4);
    std::memcpy(hsc.data(), b.as<float>(), 12);
    std::memcpy(hb.data(), c.as<float>(), 96);
  } else {
    for (auto& v : hfn) v = nd(rng) * 0.01f;
    for (auto& v : hb) v = nd(rng);
  }
  Dev<float> fn(hfn.data(), hfn.size()), scale(hsc.data(), 3), base(hb.data(), 24);
  std::vector<uint16_t> hx((size_t)T * attn::kHcDim), hs((size_t)T * attn::kDim);
  const float cs[4] = {0.5f, 1.f, 2.f, 4.f};
  for (int r = 0; r < T; ++r)
    for (int c = 0; c < 4; ++c)
      for (int d = 0; d < attn::kDim; ++d)
        hx[((size_t)r * 4 + c) * attn::kDim + d] = h_f2bf(nd(rng) * cs[c] * (d % 640 == 17 ? 20.f : 1.f));
  for (auto& v : hs) v = h_f2bf(nd(rng) * 0.7f);
  Dev<uint16_t> x(hx.data(), hx.size()), sub(hs.data(), hs.size());
  // coefficients as a previous boundary makes them: a Sinkhorn of random mixes
  std::vector<float> hpart((size_t)T * 25);
  for (int r = 0; r < T; ++r) {
    for (int i = 0; i < 24; ++i) hpart[(size_t)r * 25 + i] = nd(rng) * 3.f;
    hpart[(size_t)r * 25 + 24] = (float)attn::kHcDim;
  }
  Dev<float> part(hpart.data(), hpart.size()), pre(T * 4), post(T * 4), comb(T * 16);
  attn::hc_finish(part.p, T, scale.p, base.p, pre.p, post.p, comb.p, 0);
  auto hn = host_bf16(attn::kDim, 9, 0.5f, 1.5f);
  Dev<uint16_t> nw(hn.data(), hn.size());
  check_boundary_vs_attn("mhc synth T=" + std::to_string(T), T, x, sub, pre, post, comb, fn, scale, base, nw);
}

// hc_boundary_p's rows per CTA (4, 8, 16, 32), L2 prefetch and the split kernel (up to 512 rows) against its
// default (32 rows, none), bit for
// bit: every output of four option sets, on chunks of one row to many CTAs (partial CTAs included)
void test_mhc_rows() {
  constexpr int kTmax = 2048;
  std::mt19937 rng(91);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> hfn(24 * attn::kHcDim), hsc = {0.3f, 0.2f, 0.4f}, hb(24), hpart((size_t)kTmax * 25);
  for (auto& v : hfn) v = nd(rng) * 0.01f;
  for (auto& v : hb) v = nd(rng);
  for (int r = 0; r < kTmax; ++r) {
    for (int i = 0; i < 24; ++i) hpart[(size_t)r * 25 + i] = nd(rng) * 3.f;
    hpart[(size_t)r * 25 + 24] = (float)attn::kHcDim;
  }
  Dev<float> fn(hfn.data(), hfn.size()), scale(hsc.data(), 3), base(hb.data(), 24), part(hpart.data(), hpart.size());
  Dev<uint32_t> parts(dsk::hc_fn_parts_bytes() / 4);
  dsk::hc_fn_parts(fn.p, parts.p, 0);
  Dev<uint16_t> res((size_t)kTmax * attn::kHcDim), sub((size_t)kTmax * attn::kDim);
  rnd_bf16(res, 2.0f);
  rnd_bf16(sub, 0.7f);
  Dev<float> pre(kTmax * 4), post(kTmax * 4), comb(kTmax * 16);
  attn::hc_finish(part.p, kTmax, scale.p, base.p, pre.p, post.p, comb.p, 0);
  auto hn = host_bf16(attn::kDim, 9, 0.5f, 1.5f);
  Dev<uint16_t> nw(hn.data(), hn.size()), y((size_t)kTmax * attn::kHcDim), x((size_t)kTmax * attn::kDim);
  Dev<uint8_t> xq((size_t)kTmax * attn::kDim), xs((size_t)kTmax * attn::kDim / 32);
  Dev<float> po(kTmax * 4), qo(kTmax * 4), co(kTmax * 16), proj(kTmax * 25);
  struct Out {
    void* p;
    size_t row_bytes;
  };
  const Out outs[] = {{y.p, attn::kHcDim * 2}, {x.p, attn::kDim * 2}, {xq.p, attn::kDim}, {xs.p, attn::kDim / 32},
                      {po.p, 16},              {qo.p, 16},             {co.p, 64},        {proj.p, 100}};
  // every output buffer's first T rows (bytes), poisoned before each run so that a row left unwritten shows
  auto run = [&](const dsk::HcBoundary& a, int T, int R, int pf) {
    for (const Out& o : outs) CUDA_CHECK(cudaMemset(o.p, 0xA5, o.row_bytes * kTmax));
    dsk::hc_boundary_tuning(R, pf);
    dsk::hc_boundary_p(a, T, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> h;
    for (const Out& o : outs) {
      const size_t n = o.row_bytes * T, at = h.size();
      h.resize(at + n);
      CUDA_CHECK(cudaMemcpy(h.data() + at, o.p, n, cudaMemcpyDeviceToHost));
    }
    return h;
  };
  for (int set = 0; set < 4; ++set) {
    dsk::HcBoundary a;
    a.res = res.p, a.pre = pre.p, a.x_out = x.p, a.norm_w = nw.p;
    a.fn_parts = parts.p, a.scale = scale.p, a.base = base.p, a.pre_out = po.p, a.post_out = qo.p, a.comb_out = co.p;
    const char* name = "";
    if (set == 0) {  // a boundary: hc_post, the stream, act_quant, the projection out too
      name = "post, y, act_quant";
      a.sub = sub.p, a.post = post.p, a.comb = comb.p, a.y = y.p, a.xq = xq.p, a.xs = xs.p, a.proj_out = proj.p;
    } else if (set == 1) {  // the first layer's hc_pre: no sublayer, x not normalised
      name = "pre only, no norm";
      a.norm_w = nullptr, a.proj_out = proj.p;
    } else if (set == 2) {  // CED: layer 20's projection of the rows before the replay
      name = "post, no y";
      a.sub = sub.p, a.post = post.p, a.comb = comb.p;
    } else {  // no projection: the last boundary
      name = "post, no projection";
      a.sub = sub.p, a.post = post.p, a.comb = comb.p, a.y = y.p, a.xq = xq.p, a.xs = xs.p;
      a.fn_parts = nullptr, a.scale = a.base = nullptr, a.pre_out = a.post_out = a.comb_out = nullptr;
    }
    for (int T : {1, 5, 16, 31, 32, 33, 56, 88, 128, 184, 344, 500, 512, kTmax}) {
      const std::vector<uint8_t> ref = run(a, T, 32, 0);
      std::string bad;
      for (int R : {4, 8, 16, 32})
        for (int pf : {0, 3}) {
          if (R == 32 && pf == 0) continue;
          if (run(a, T, R, pf) != ref) bad += " R" + std::to_string(R) + "/pf" + std::to_string(pf);
        }
      if (T <= 512)  // the split kernel (hc_boundary_split), rows per CTA 4, 8, 16 and by the rows
        for (int R : {4, 8, 16, 0}) {
          dsk::hc_boundary_split(512, R);
          if (run(a, T, 32, 0) != ref) bad += " split" + std::to_string(R);
          dsk::hc_boundary_split(0);
        }
      if (!bad.empty()) ++g_failures;
      std::printf("mhc rows per CTA, %-20s T=%4d: R 4..32, prefetch 0/3, split: %s\n", name, T,
                  bad.empty() ? "same bits ok" : ("DIFFER" + bad + " FAIL").c_str());
    }
  }
  dsk::hc_boundary_tuning(0, -1);
}

}  // namespace

int main(int argc, char** argv) {
  g_root = argc > 1 && argv[1][0] ? argv[1] : std::string(getenv("HOME")) + "/dsgb10-data/attntests";
  std::string only = argc > 2 ? argv[2] : "";
  auto want = [&](const char* s) { return only.empty() || only == s; };
  if (want("attn")) {
    test_attn_synth(300, 4096, 512, 112);
    test_attn_synth(1024, 65536, 512, 116);
    test_attn_synth(700, 20000, 0, 118);
    test_attn_synth(200, 200, 512, 112);  // the start of a sequence: short windows and lists
    test_attn_synth(128, 65536, 512, 114, 65536 - 128);  // CED's decoder replay: the window inside the chunk
    for (const char* c : {"l0", "l2", "l20"})
      if (npy_exists(g_root + "/" + c + "/manifest.json")) test_attn_case(g_root + "/" + c);
    test_attn_dp32_synth(128, 4096, 512, 112);
    test_attn_dp32_synth(96, 20000, 128, 116);
    test_attn_dp64_halfregq();
  }
  if (want("index")) {
    test_index_synth(300, 4096, 2, false, 64);
    test_index_synth(96, 2000, 1, true, 40);
    test_index_synth(1024, 131072, 2, false, 96);
    test_index_synth(128, 65536, 1, true, 128);
    test_indexer_blocks_wide_over64k();
    test_idx_persist_sb();
    for (const char* c : {"l2", "l20"})
      if (npy_exists(g_root + "/" + c + "/manifest.json")) test_index_case(g_root + "/" + c);
  }
  if (want("comp")) {
    test_comp_synth(300, 2, 0);
    test_comp_synth(1001, 2, 4097);  // odd start: row 0 completes the carry's group
    test_comp_synth(1024, 1, 12288);
    test_comp_synth(37, 2, 15);
    for (const char* c : {"l2", "l20"})
      if (npy_exists(g_root + "/" + c + "/manifest.json")) test_comp_case(g_root + "/" + c);
  }
  if (want("mhc")) {
    if (npy_exists(g_root + "/mhc/manifest.json")) test_mhc_case(g_root + "/mhc");
    test_mhc_synth(1000, g_root + "/mhc");
    test_mhc_synth(37, g_root + "/mhc");
  }
  if (want("mhc") || want("mhcrows")) test_mhc_rows();
  std::printf("%s (%d failing checks)\n", g_failures ? "FAILED" : "PASSED", g_failures);
  return g_failures ? 1 : 0;
}
