// GLP (GGUF Layer Projection) spec v3, hook_point hc_fold_pre_engram: a fail-closed GGUF v3 reader and
// the two fused projection kernels (the paired attention writer on one copy, and the post-FFN fold on
// four copies before Engram / the next layer's input). Applied per request: in decode a row is steered
// only when its session's StepSamp::top_k carries ops::kSampGlp (inactive rows are not touched at all,
// 0-ULP bit-identical); prefill runs the projection over the chunk when Model::set_glp(true).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "model/config.h"
#ifdef __CUDACC__
#include "model/ops.h"
#endif

namespace model {

// ---- self-contained SHA-256 (raw tensor bytes of glp.content_sha256) --------------------------------
struct GlpSha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint64_t total = 0;
  uint8_t buf[64];
  size_t fill = 0;
  static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const uint8_t* p) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
  }
  void update(const uint8_t* p, size_t n) {
    total += n;
    if (fill) {
      const size_t take = min_size(64 - fill, n);
      std::memcpy(buf + fill, p, take);
      fill += take, p += take, n -= take;
      if (fill == 64) block(buf), fill = 0;
    }
    while (n >= 64) block(p), p += 64, n -= 64;
    if (n) std::memcpy(buf, p, n), fill = n;
  }
  std::string hex() {
    const uint64_t bits = total * 8;
    const uint8_t pad[1] = {0x80};
    update(pad, 1);
    uint8_t z = 0;
    while (fill != 56) update(&z, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; ++i) len[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(len, 8);
    char out[65];
    for (int i = 0; i < 8; ++i)
      std::snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
  }
  static inline size_t min_size(size_t a, size_t b) { return a < b ? a : b; }
};
inline std::string glp_sha256_hex(const uint8_t* p, size_t n) {
  GlpSha256 s;
  s.update(p, n);
  return s.hex();
}

// ---- host parse result (also used by the standalone tests) ------------------------------------------
struct GlpHostData {
  int hidden_dim = 0, n_layers = 0, n_armed = 0;
  float alpha = 1.f;
  std::vector<int> layers;               // armed layer ids, ascending
  std::vector<std::vector<float>> dirs;  // parallel to layers: [hidden_dim] each
};

namespace glp_detail {

struct Reader {
  const uint8_t* p = nullptr;
  size_t n = 0, off = 0;
  bool ok = true;
  bool need(size_t k) {
    if (!ok || k > n - off) return ok = false;
    return true;
  }
  uint8_t u8() { if (!need(1)) return 0; return p[off++]; }
  uint16_t u16() { if (!need(2)) return 0; const uint16_t v = (uint16_t)p[off] | (uint16_t)p[off + 1] << 8; off += 2; return v; }
  uint32_t u32() { if (!need(4)) return 0; uint32_t v = 0; for (int i = 3; i >= 0; --i) v = (v << 8) | p[off + i]; off += 4; return v; }
  uint64_t u64() { if (!need(8)) return 0; uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | p[off + i]; off += 8; return v; }
  float f32() { const uint32_t b = u32(); float v; std::memcpy(&v, &b, 4); return v; }
  double f64() { const uint64_t b = u64(); double v; std::memcpy(&v, &b, 8); return v; }
  std::string str() {
    const uint64_t len = u64();
    if (!ok || len > n - off) { ok = false; return {}; }
    std::string s(reinterpret_cast<const char*>(p + off), (size_t)len);
    off += (size_t)len;
    return s;
  }
};

struct Val {
  uint32_t type = 0;
  uint64_t u = 0;
  int64_t i = 0;
  double f = 0;
  std::string s;
  bool is_arr = false;
  uint32_t arr_et = 0;
  bool arr_float = false;
  std::vector<int64_t> arr_i;
  std::vector<std::string> arr_s;
};

inline bool read_val(Reader& r, Val& v, int depth) {
  if (depth > 4) return false;
  v.type = r.u32();
  if (!r.ok) return false;
  switch (v.type) {
    case 0: v.u = r.u8(); break;
    case 1: v.i = (int8_t)r.u8(); break;
    case 2: v.u = r.u16(); break;
    case 3: v.i = (int16_t)r.u16(); break;
    case 4: v.u = r.u32(); break;
    case 5: v.i = (int32_t)r.u32(); break;
    case 6: v.f = r.f32(); break;
    case 7: v.u = r.u8() != 0; break;
    case 8: v.s = r.str(); break;
    case 10: v.u = r.u64(); break;
    case 11: v.i = (int64_t)r.u64(); break;
    case 12: v.f = r.f64(); break;
    case 9: {
      v.is_arr = true;
      const uint32_t et = r.u32();
      const uint64_t cnt = r.u64();
      if (!r.ok || cnt > (1ull << 24)) return false;
      v.arr_et = et;
      v.arr_float = (et == 6 || et == 12);
      for (uint64_t k = 0; k < cnt; ++k) {
        Val e;
        if (et == 8) {
          e.s = r.str();
          if (!r.ok) return false;
          v.arr_s.push_back(std::move(e.s));
        } else if (et == 9 || et > 12) {
          return false;  // nested arrays and unknown element types are rejected fail-closed
        } else if (et <= 7 || et == 10 || et == 11 || et == 12) {
          e.type = et;
          switch (et) {
            case 0: e.i = (int64_t)r.u8(); break;
            case 1: e.i = (int64_t)(int8_t)r.u8(); break;
            case 2: e.i = (int64_t)r.u16(); break;
            case 3: e.i = (int64_t)(int16_t)r.u16(); break;
            case 4: e.i = (int64_t)r.u32(); break;
            case 5: e.i = (int64_t)(int32_t)r.u32(); break;
            case 6: e.f = r.f32(); e.i = 0; break;
            case 7: e.i = r.u8() != 0; break;
            case 10: e.i = (int64_t)r.u64(); break;
            case 11: e.i = (int64_t)r.u64(); break;
            case 12: e.f = r.f64(); e.i = 0; break;
          }
          if (!r.ok) return false;
          v.arr_i.push_back(e.i);
        } else {
          return false;
        }
      }
      break;
    }
    default: return false;
  }
  return r.ok;
}

inline bool as_int(const Val& v, int64_t& out) {
  switch (v.type) {
    case 0: case 2: case 4: case 7: case 10: out = (int64_t)v.u; return true;
    case 1: case 3: case 5: case 11: out = v.i; return true;
    case 6: case 12: out = (int64_t)v.f; return true;
    default: return false;
  }
}

struct Tensor {
  std::string name;
  uint32_t type = 0;
  std::vector<uint64_t> dims;
  uint64_t off = 0;
};

}  // namespace glp_detail

// Parse a GLP GGUF v3 file on the host, applying every fail-closed check. No CUDA here.
inline bool glp_parse_gguf(const std::string& path, int hidden_dim, int n_layers, float alpha_override,
                           GlpHostData* out, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = m;
    if (out) *out = GlpHostData{};
    return false;
  };
  if (!out) return false;
  *out = GlpHostData{};
  if (hidden_dim <= 0 || n_layers < 1 || n_layers > kLayers)
    return fail("glp: invalid hidden_dim / n_layers");
  if (std::isnan(alpha_override) || std::isinf(alpha_override))
    return fail("glp: bad alpha override");
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) return fail("glp: cannot stat " + path);
  if (!S_ISREG(st.st_mode)) return fail("glp: not a regular file: " + path);
  constexpr uint64_t kMaxGlpFileBytes = 64ull << 20;
  if (st.st_size < 32) return fail("glp: file too short");
  if ((uint64_t)st.st_size > kMaxGlpFileBytes) return fail("glp: file too large");
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail("glp: cannot open " + path);
  f.seekg(0, std::ios::end);
  const std::streamoff sz = f.tellg();
  if (sz < 32) return fail("glp: file too short");
  if ((uint64_t)sz > kMaxGlpFileBytes) return fail("glp: file too large");
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> bytes((size_t)sz);
  if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) return fail("glp: read failed");

  glp_detail::Reader r{bytes.data(), bytes.size(), 0, true};
  if (!r.need(4) || std::memcmp(bytes.data(), "GGUF", 4) != 0) return fail("glp: not a GGUF file");
  r.off = 4;
  const uint32_t version = r.u32();
  if (!r.ok || version != 3) return fail("glp: GGUF version is not 3");
  const uint64_t n_tensors = r.u64();
  const uint64_t n_kv = r.u64();
  if (!r.ok || n_tensors > (1ull << 20) || n_kv > (1ull << 20)) return fail("glp: bad GGUF counts");

  struct Meta { glp_detail::Val v; bool has = false; };
  std::map<std::string, Meta> kv;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key = r.str();
    if (!r.ok) return fail("glp: truncated metadata key");
    glp_detail::Val v;
    if (!read_val(r, v, 0)) return fail("glp: bad metadata value for " + key);
    if (kv.find(key) != kv.end()) return fail("glp: duplicate metadata key " + key);
    Meta m;
    m.v = std::move(v), m.has = true;
    kv.emplace(std::move(key), std::move(m));
  }
  std::vector<glp_detail::Tensor> tensors;
  tensors.reserve((size_t)n_tensors);
  for (uint64_t i = 0; i < n_tensors; ++i) {
    glp_detail::Tensor t;
    t.name = r.str();
    if (!r.ok) return fail("glp: truncated tensor name");
    const uint32_t nd = r.u32();
    if (!r.ok || nd > 8) return fail("glp: bad tensor dims for " + t.name);
    t.dims.resize(nd);
    for (uint32_t d = 0; d < nd; ++d) t.dims[d] = r.u64();
    t.type = r.u32();
    t.off = r.u64();
    if (!r.ok) return fail("glp: truncated tensor descriptor " + t.name);
    tensors.push_back(std::move(t));
  }
  const size_t desc_end = r.off;

  // 1. glp.mode present and equals "project"
  auto it_mode = kv.find("glp.mode");
  if (it_mode == kv.end() || it_mode->second.v.type != 8 || it_mode->second.v.s != "project")
    return fail("glp: glp.mode must be present and \"project\"");
  // 2. glp.spec_version present and >= 3
  auto it_sv = kv.find("glp.spec_version");
  int64_t spec_version = 0;
  if (it_sv == kv.end() || !glp_detail::as_int(it_sv->second.v, spec_version) || spec_version < 3)
    return fail("glp: glp.spec_version must be present and >= 3");
  // 3. glp.hook_point present and equals "hc_fold_pre_engram"
  auto it_hook = kv.find("glp.hook_point");
  if (it_hook == kv.end() || it_hook->second.v.type != 8 || it_hook->second.v.s != "hc_fold_pre_engram")
    return fail("glp: glp.hook_point must be \"hc_fold_pre_engram\"");

  // 4. refuse direction.0; 5. parse direction.<L> names, 1 <= L < n_layers
  std::map<int, const glp_detail::Tensor*> dir_t;
  for (const auto& t : tensors) {
    if (t.name.rfind("direction.", 0) != 0) continue;
    if (t.name == "direction.0") return fail("glp: direction.0 is invalid for hc_fold_pre_engram");
    const std::string rest = t.name.substr(10);
    if (rest.empty()) return fail("glp: malformed tensor name " + t.name);
    size_t pos = 0;
    long L = 0;
    bool okL = true;
    for (char c : rest) {
      if (c < '0' || c > '9') { okL = false; break; }
      L = L * 10 + (c - '0');
      if (++pos > 4) { okL = false; break; }
    }
    if (!okL || L < 1 || L >= n_layers) return fail("glp: invalid direction tensor " + t.name);
    if (dir_t.count((int)L)) return fail("glp: duplicate direction tensor " + t.name);
    dir_t[(int)L] = &t;
  }
  if (dir_t.empty()) return fail("glp: no direction.<L> tensors");
  // glp.layer_ids_zero_based present: exact set equality with loaded layer IDs
  auto it_lids = kv.find("glp.layer_ids_zero_based");
  if (it_lids != kv.end()) {
    std::set<int> declared;
    const glp_detail::Val& v = it_lids->second.v;
    if (v.type == 8) {
      const std::string& s = v.s;
      size_t p = 0;
      while (p <= s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        size_t a = p, b = q;
        while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t')) --b;
        if (a == b) return fail("glp: empty entry in glp.layer_ids_zero_based");
        long long L = 0;
        for (size_t k = a; k < b; ++k) {
          if (s[k] < '0' || s[k] > '9') return fail("glp: bad glp.layer_ids_zero_based");
          L = L * 10 + (s[k] - '0');
          if (L >= n_layers) return fail("glp: layer id out of range in glp.layer_ids_zero_based");
        }
        if (!declared.insert((int)L).second) return fail("glp: duplicate layer id in glp.layer_ids_zero_based");
        if (q == s.size()) break;
        p = q + 1;
      }
    } else if (v.type == 9 && v.is_arr && !v.arr_i.empty()) {
      if (v.arr_float) return fail("glp: glp.layer_ids_zero_based must not be a float array");
      for (int64_t L : v.arr_i) {
        if (L < 0 || L >= n_layers) return fail("glp: layer id out of range in glp.layer_ids_zero_based");
        if (!declared.insert((int)L).second) return fail("glp: duplicate layer id in glp.layer_ids_zero_based");
      }
    } else {
      return fail("glp: glp.layer_ids_zero_based has a bad type");
    }
    std::set<int> actual;
    for (const auto& kvp : dir_t) actual.insert(kvp.first);
    if (declared != actual) return fail("glp: glp.layer_ids_zero_based does not match direction tensors");
  }

  // alignment from general.alignment (default 32)
  uint64_t align = 32;
  auto it_al = kv.find("general.alignment");
  if (it_al != kv.end()) {
    int64_t a = 0;
    if (!glp_detail::as_int(it_al->second.v, a) || a <= 0 || a > (1 << 20))
      return fail("glp: bad general.alignment");
    align = (uint64_t)a;
  }
  const uint64_t data_start = (desc_end + align - 1) / align * align;
  if (data_start > bytes.size()) return fail("glp: data section past the file");

  // 7. every direction tensor F32, 1-D, dims[0] == hidden_dim, finite, L2 norm in [0.999, 1.001]
  const size_t nbytes = (size_t)hidden_dim * 4;
  const uint8_t* base = bytes.data() + data_start;
  const size_t avail = bytes.size() - (size_t)data_start;
  GlpHostData res;
  res.hidden_dim = hidden_dim, res.n_layers = n_layers;
  res.layers.reserve(dir_t.size());
  res.dirs.reserve(dir_t.size());
  for (const auto& kvp : dir_t) {
    const int L = kvp.first;
    const glp_detail::Tensor& t = *kvp.second;
    if (t.type != 0) return fail("glp: direction tensor is not F32: " + t.name);
    if (t.dims.size() != 1 || t.dims[0] != (uint64_t)hidden_dim)
      return fail("glp: direction tensor is not 1-D width " + std::to_string(hidden_dim) + ": " + t.name);
    if (t.off > avail || nbytes > avail - (size_t)t.off)
      return fail("glp: direction tensor outside the file: " + t.name);
    double ss = 0.0;
    for (int d = 0; d < hidden_dim; ++d) {
      float v;
      std::memcpy(&v, base + t.off + (size_t)d * 4, 4);
      if (!std::isfinite(v)) return fail("glp: non-finite direction element in " + t.name);
      ss += (double)v * (double)v;
    }
    const double norm = std::sqrt(ss);
    if (!(norm >= 0.999 && norm <= 1.001))
      return fail("glp: direction tensor norm outside [0.999, 1.001]: " + t.name);
    res.layers.push_back(L);
    res.n_armed += 1;
  }
  // 6. glp.content_sha256: SHA-256 over raw tensor bytes in ascending layer-id order, lowercase hex
  auto it_sha = kv.find("glp.content_sha256");
  if (it_sha == kv.end()) return fail("glp: missing required glp.content_sha256");
  if (it_sha->second.v.type != 8) return fail("glp: glp.content_sha256 must be a string");
  GlpSha256 sh;
  for (int L : res.layers) {
    const glp_detail::Tensor& t = *dir_t[L];
    sh.update(base + t.off, nbytes);
  }
  const std::string got = sh.hex();
  if (got != it_sha->second.v.s) return fail("glp: glp.content_sha256 mismatch (got " + got + ")");
  // alpha
  float alpha_default = 1.f;
  auto it_ad = kv.find("glp.alpha_default");
  if (it_ad != kv.end()) {
    const glp_detail::Val& v = it_ad->second.v;
    double av = 0;
    if (v.type == 6 || v.type == 12) {
      av = v.f;
    } else {
      int64_t iv = 0;
      if (!glp_detail::as_int(v, iv)) return fail("glp: bad glp.alpha_default");
      av = (double)iv;
    }
    alpha_default = (float)av;
    if (!std::isfinite(alpha_default) || alpha_default < 0.f) return fail("glp: bad glp.alpha_default");
  }
  res.alpha = alpha_override >= 0.f ? alpha_override : alpha_default;
  if (!std::isfinite(res.alpha) || res.alpha < 0.f) return fail("glp: bad alpha");
  // copy direction values after all checks (fail-closed: nothing partial is returned)
  for (int L : res.layers) {
    const glp_detail::Tensor& t = *dir_t[L];
    std::vector<float> d((size_t)hidden_dim);
    std::memcpy(d.data(), base + t.off, nbytes);
    res.dirs.push_back(std::move(d));
  }
  *out = std::move(res);
  return true;
}

// ---- the model's GLP state ---------------------------------------------------------------------------
struct GlpState {
  bool loaded = false;
  bool has[kLayers] = {};
  int n_armed = 0;
  float alpha = 1.f;
  int dim_ = 0;
  uint64_t fingerprint = 0;  // FNV-1a of alpha, n_armed, layer ids and all loaded direction bytes
  float* d_dirs = nullptr;  // [kLayers][dim_], zero-filled for unarmed layers
  GlpState() = default;
  ~GlpState();
  GlpState(const GlpState&) = delete;
  GlpState& operator=(const GlpState&) = delete;
  void clear();
  bool load(const std::string& path, int hidden_dim, int n_layers, float alpha_override,
            std::string* err = nullptr);
  bool has_layer(int L) const { return loaded && L >= 0 && L < kLayers && has[L]; }
  const float* dir(int L) const { return d_dirs ? d_dirs + (size_t)L * dim_ : nullptr; }
};

// Per Model::Impl GLP state (Impl's definition lives in impl.h, which this integration does not edit).
GlpState& glp_of(const void* owner);
bool& glp_on_of(const void* owner);
void glp_release(const void* owner);

#ifdef __CUDACC__
void glp_project_1copy(ops::bf16* sub, int R, const float* dir, float alpha, const ops::StepIn* in_d,
                       cudaStream_t st);
void glp_project_4copy(ops::bf16* x, ops::bf16* yraw, const float* pre, int R, const float* dir, float alpha,
                       const ops::StepIn* in_d, cudaStream_t st);
void glp_correct_mid_after_pipe(ops::bf16* mid, ops::bf16* yraw, const ops::bf16* sub, const float* a_post,
                                const float* a_pre, int R, const float* dir, float alpha,
                                const ops::StepIn* in_d, cudaStream_t st);
#endif

}  // namespace model
