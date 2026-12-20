#include "model/loop.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "common/check.h"

namespace model {
namespace loop {
namespace {

constexpr int kDim = 5120;
constexpr int kHc = 4;
constexpr int kEntryDim = 2 * kDim;  // 10240
constexpr float kEntryEps = 1e-6f;

template <typename T>
T* dalloc(size_t n) {
  T* p = nullptr;
  CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
  return p;
}

template <typename T>
void dfree(T*& p) {
  if (p) {
    cudaFree(p);
    p = nullptr;
  }
}

// ---- Minimal Safetensors reader (F32/BF16, zero external deps) ------------------------------------

struct StTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  size_t off0 = 0;
  size_t off1 = 0;
};

struct SafeTensors {
  std::string path;
  size_t data_base = 0;
  std::map<std::string, StTensor> tensors;

  bool open(const std::string& p) {
    path = p;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (64ull << 20)) return false;
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), hlen);
    if (!f) return false;
    data_base = 8 + hlen;
    // Parse top-level JSON object: {"name": {"dtype": "...", "shape": [...], "data_offsets": [a, b]}, ...}
    size_t pos = 0;
    auto skip_ws = [&] {
      while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
    };
    auto parse_str = [&]() -> std::string {
      skip_ws();
      if (pos >= hdr.size() || hdr[pos] != '"') return {};
      ++pos;
      std::string out;
      while (pos < hdr.size() && hdr[pos] != '"') {
        if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos;
        out.push_back(hdr[pos++]);
      }
      if (pos < hdr.size()) ++pos;
      return out;
    };
    auto parse_int = [&]() -> int64_t {
      skip_ws();
      int64_t sgn = 1, v = 0;
      if (pos < hdr.size() && hdr[pos] == '-') { sgn = -1; ++pos; }
      while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
        v = v * 10 + (hdr[pos++] - '0');
      }
      return sgn * v;
    };
    auto skip_val = [&](auto&& self) -> void {
      skip_ws();
      if (pos >= hdr.size()) return;
      if (hdr[pos] == '"') {
        (void)parse_str();
      } else if (hdr[pos] == '{') {
        ++pos;
        while (pos < hdr.size()) {
          skip_ws();
          if (hdr[pos] == '}') { ++pos; break; }
          (void)parse_str();
          skip_ws();
          if (pos < hdr.size() && hdr[pos] == ':') ++pos;
          self(self);
          skip_ws();
          if (pos < hdr.size() && hdr[pos] == ',') ++pos;
        }
      } else if (hdr[pos] == '[') {
        ++pos;
        while (pos < hdr.size()) {
          skip_ws();
          if (hdr[pos] == ']') { ++pos; break; }
          self(self);
          skip_ws();
          if (pos < hdr.size() && hdr[pos] == ',') ++pos;
        }
      } else {
        while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') ++pos;
      }
    };
    skip_ws();
    if (pos >= hdr.size() || hdr[pos] != '{') return false;
    ++pos;
    while (pos < hdr.size()) {
      skip_ws();
      if (hdr[pos] == '}') break;
      std::string key = parse_str();
      skip_ws();
      if (pos < hdr.size() && hdr[pos] == ':') ++pos;
      if (key == "__metadata__") {
        skip_val(skip_val);
      } else {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') return false;
        ++pos;
        StTensor t;
        while (pos < hdr.size()) {
          skip_ws();
          if (hdr[pos] == '}') { ++pos; break; }
          std::string fk = parse_str();
          skip_ws();
          if (pos < hdr.size() && hdr[pos] == ':') ++pos;
          if (fk == "dtype") {
            t.dtype = parse_str();
          } else if (fk == "shape") {
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == '[') ++pos;
            while (pos < hdr.size()) {
              skip_ws();
              if (hdr[pos] == ']') { ++pos; break; }
              t.shape.push_back(parse_int());
              skip_ws();
              if (pos < hdr.size() && hdr[pos] == ',') ++pos;
            }
          } else if (fk == "data_offsets") {
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == '[') ++pos;
            t.off0 = (size_t)parse_int();
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ',') ++pos;
            t.off1 = (size_t)parse_int();
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ']') ++pos;
          } else {
            skip_val(skip_val);
          }
          skip_ws();
          if (pos < hdr.size() && hdr[pos] == ',') ++pos;
        }
        tensors[key] = std::move(t);
      }
      skip_ws();
      if (pos < hdr.size() && hdr[pos] == ',') ++pos;
    }
    return true;
  }

  bool read_f32(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) const {
    auto it = tensors.find(name);
    if (it == tensors.end()) return false;
    const StTensor& t = it->second;
    if (shape) *shape = t.shape;
    size_t n = 1;
    for (int64_t d : t.shape) n *= (size_t)d;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg((std::streamoff)(data_base + t.off0));
    out.resize(n);
    if (t.dtype == "F32") {
      f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(n * 4));
    } else if (t.dtype == "BF16") {
      std::vector<uint16_t> tmp(n);
      f.read(reinterpret_cast<char*>(tmp.data()), (std::streamsize)(n * 2));
      for (size_t i = 0; i < n; ++i) {
        uint32_t u = (uint32_t)tmp[i] << 16;
        std::memcpy(&out[i], &u, 4);
      }
    } else {
      die("loop: unsupported safetensors dtype %s for %s", t.dtype.c_str(), name.c_str());
    }
    return (bool)f;
  }
};

// Minimal JSON field reader for loop.json
static std::string read_file_str(const std::string& path) {
  std::ifstream f(path);
  if (!f) return {};
  return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static bool json_find_number(const std::string& s, const std::string& key, double* out) {
  const std::string needle = "\"" + key + "\"";
  size_t p = s.find(needle);
  if (p == std::string::npos) return false;
  p = s.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
  char* end = nullptr;
  *out = std::strtod(s.c_str() + p, &end);
  return end != s.c_str() + p;
}

static bool json_find_bool(const std::string& s, const std::string& key, bool* out) {
  const std::string needle = "\"" + key + "\"";
  size_t p = s.find(needle);
  if (p == std::string::npos) return false;
  p = s.find(':', p + needle.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
  if (s.compare(p, 4, "true") == 0) { *out = true; return true; }
  if (s.compare(p, 5, "false") == 0) { *out = false; return true; }
  return false;
}

static bool all_zero(const std::vector<float>& v) {
  for (float x : v)
    if (x != 0.0f) return false;
  return true;
}

static std::vector<float> transpose_2d(const std::vector<float>& src, int rows, int cols) {
  std::vector<float> dst((size_t)rows * cols);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
  return dst;
}

// Upload LoraPair with optional row-slice on A or col-slice on B, pre-transposing A -> [r, in_slice]
// and pre-scaling B -> [r, out_slice] * scale.
static void upload_lora_pair(LoraPair& dst, const SafeTensors& st, const std::string& key_prefix,
                             int rank_id, int tp_size, int shard_mode,  // 0=replicated, 1=col(B), 2=row(A)
                             float scale, bool zero_mode) {
  std::vector<float> a, b;
  std::vector<int64_t> sa, sb;
  if (!st.read_f32(key_prefix + ".lora_a", a, &sa) || !st.read_f32(key_prefix + ".lora_b", b, &sb))
    die("loop: missing %s.lora_{a,b} in %s", key_prefix.c_str(), st.path.c_str());
  if (sa.size() != 2 || sb.size() != 2 || sa[1] != sb[0])
    die("loop: bad lora shapes for %s", key_prefix.c_str());
  const int in_full = (int)sa[0], r = (int)sa[1], out_full = (int)sb[1];

  std::vector<float> a_use, b_use;
  int in_loc = in_full, out_loc = out_full;
  if (shard_mode == 1) {  // ColumnParallel: slice B[:, rank*P : (rank+1)*P]
    if (out_full % tp_size != 0) die("loop: %s out_dim %d not divisible by tp %d", key_prefix.c_str(), out_full, tp_size);
    out_loc = out_full / tp_size;
    a_use = std::move(a);
    b_use.resize((size_t)r * out_loc);
    const int off = rank_id * out_loc;
    for (int j = 0; j < r; ++j)
      for (int c = 0; c < out_loc; ++c) b_use[(size_t)j * out_loc + c] = b[(size_t)j * out_full + off + c];
  } else if (shard_mode == 2) {  // RowParallel: slice A[rank*P : (rank+1)*P, :]
    if (in_full % tp_size != 0) die("loop: %s in_dim %d not divisible by tp %d", key_prefix.c_str(), in_full, tp_size);
    in_loc = in_full / tp_size;
    a_use.resize((size_t)in_loc * r);
    const int off = rank_id * in_loc;
    for (int i = 0; i < in_loc; ++i)
      for (int j = 0; j < r; ++j) a_use[(size_t)i * r + j] = a[(size_t)(off + i) * r + j];
    b_use = std::move(b);
  } else {
    a_use = std::move(a);
    b_use = std::move(b);
  }

  if (zero_mode) {
    std::fill(b_use.begin(), b_use.end(), 0.0f);
  } else {
    for (float& v : b_use) v *= scale;
  }
  const std::vector<float> a_t = transpose_2d(a_use, in_loc, r);
  dst.in_dim = in_loc;
  dst.out_dim = out_loc;
  dst.rank = r;
  dst.is_zero = zero_mode || all_zero(b_use);
  dst.a_t = dalloc<float>(a_t.size());
  dst.b = dalloc<float>(b_use.size());
  CUDA_CHECK(cudaMemcpy(dst.a_t, a_t.data(), a_t.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dst.b, b_use.data(), b_use.size() * 4, cudaMemcpyHostToDevice));
}

static void upload_grouped_woa(GroupedLoraPair& dst, const SafeTensors& st, const std::string& pfx,
                               int rank_id, int tp_size, float scale, bool zero_mode) {
  constexpr int kTotalGroups = 8;
  if (kTotalGroups % tp_size != 0) die("loop: 8 wo_a groups not divisible by tp %d", tp_size);
  const int gloc = kTotalGroups / tp_size;
  const int g0 = rank_id * gloc;
  std::vector<float> all_at, all_b;
  int in_d = 0, out_d = 0, r = 0;
  for (int lg = 0; lg < gloc; ++lg) {
    const std::string kp = pfx + ".g" + std::to_string(g0 + lg);
    std::vector<float> a, b;
    std::vector<int64_t> sa, sb;
    if (!st.read_f32(kp + ".lora_a", a, &sa) || !st.read_f32(kp + ".lora_b", b, &sb))
      die("loop: missing %s.lora_{a,b}", kp.c_str());
    in_d = (int)sa[0];
    r = (int)sa[1];
    out_d = (int)sb[1];
    if (zero_mode) std::fill(b.begin(), b.end(), 0.0f);
    else for (float& v : b) v *= scale;
    const std::vector<float> a_t = transpose_2d(a, in_d, r);
    all_at.insert(all_at.end(), a_t.begin(), a_t.end());
    all_b.insert(all_b.end(), b.begin(), b.end());
  }
  dst.groups = gloc;
  dst.in_dim = in_d;
  dst.out_dim = out_d;
  dst.rank = r;
  dst.is_zero = zero_mode || all_zero(all_b);
  dst.a_t = dalloc<float>(all_at.size());
  dst.b = dalloc<float>(all_b.size());
  CUDA_CHECK(cudaMemcpy(dst.a_t, all_at.data(), all_at.size() * 4, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dst.b, all_b.data(), all_b.size() * 4, cudaMemcpyHostToDevice));
}

static void load_layer_lora(LayerLoRA& ll, const SafeTensors& st, int L, int rank_id, int tp_size,
                            float scale, bool zero_mode) {
  const std::string p = "blocks." + std::to_string(L) + ".";
  upload_lora_pair(ll.wq_a, st, p + "attn.linears.wq_a", rank_id, tp_size, 0, scale, zero_mode);
  upload_lora_pair(ll.wkv, st, p + "attn.linears.wkv", rank_id, tp_size, 0, scale, zero_mode);
  upload_lora_pair(ll.wq_b, st, p + "attn.linears.wq_b", rank_id, tp_size, 1, scale, zero_mode);
  upload_grouped_woa(ll.wo_a, st, p + "attn.linears.wo_a", rank_id, tp_size, scale, zero_mode);
  upload_lora_pair(ll.wo_b, st, p + "attn.linears.wo_b", rank_id, tp_size, 2, scale, zero_mode);
  upload_lora_pair(ll.sh_w1, st, p + "ffn.shared_experts.w1", rank_id, tp_size, 1, scale, zero_mode);
  upload_lora_pair(ll.sh_w3, st, p + "ffn.shared_experts.w3", rank_id, tp_size, 1, scale, zero_mode);
  upload_lora_pair(ll.sh_w2, st, p + "ffn.shared_experts.w2", rank_id, tp_size, 2, scale, zero_mode);
  ll.is_zero = ll.wq_a.is_zero && ll.wkv.is_zero && ll.wq_b.is_zero && ll.wo_a.is_zero && ll.wo_b.is_zero &&
               ll.sh_w1.is_zero && ll.sh_w3.is_zero && ll.sh_w2.is_zero;
}

static void free_pair(LoraPair& p) { dfree(p.a_t); dfree(p.b); p.is_zero = true; }
static void free_gpair(GroupedLoraPair& p) { dfree(p.a_t); dfree(p.b); p.is_zero = true; }
static void free_layer(LayerLoRA& l) {
  free_pair(l.wq_a); free_pair(l.wq_b); free_pair(l.wkv); free_pair(l.wo_b);
  free_pair(l.sh_w1); free_pair(l.sh_w3); free_pair(l.sh_w2); free_gpair(l.wo_a);
  l.is_zero = true;
}

// ---- Exact FP32 CUDA Kernels ----------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float sm[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if (lane == 0) sm[warp] = v;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  float s = threadIdx.x < nwarps ? sm[threadIdx.x] : 0.f;
  if (warp == 0) {
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) sm[0] = s;
  }
  __syncthreads();
  return sm[0];
}

// Grid: (4 * R), Block: 256. Computes ns = sf / rms(sf), na = af / rms(af), scale_s = rms(af) / rms(ns).
__global__ void k_entry_norm_pair(const bf16* __restrict__ anchor, const bf16* __restrict__ s,
                                  float* __restrict__ pair, float* __restrict__ scale_s,
                                  float* __restrict__ rms_a_out) {
  const int idx = blockIdx.x;
  const bf16* ar = anchor + (size_t)idx * kDim;
  const bf16* sr = s + (size_t)idx * kDim;
  float sa2 = 0.f, ss2 = 0.f;
  for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float af = __bfloat162float(ar[d]);
    const float sf = __bfloat162float(sr[d]);
    sa2 += af * af;
    ss2 += sf * sf;
  }
  const float rms_a = sqrtf(block_reduce_sum(sa2) / (float)kDim + kEntryEps);
  const float rms_s = sqrtf(block_reduce_sum(ss2) / (float)kDim + kEntryEps);
  const float inv_a = 1.f / rms_a, inv_s = 1.f / rms_s;
  float* pr = pair + (size_t)idx * kEntryDim;
  float sns2 = 0.f;
  for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float ns = __bfloat162float(sr[d]) * inv_s;
    const float na = __bfloat162float(ar[d]) * inv_a;
    pr[d] = ns;
    pr[kDim + d] = na;
    sns2 += ns * ns;
  }
  const float rms_ns = sqrtf(block_reduce_sum(sns2) / (float)kDim + kEntryEps);
  if (threadIdx.x == 0) {
    scale_s[idx] = rms_a / rms_ns;
    rms_a_out[idx] = rms_a;
  }
}

// Grid: (N, M), Block: 256. Computes C[m, n] = dot(A[m, :], B_T[n, :]) in fp32 (K = kEntryDim = 10240).
__global__ void k_entry_proj_a(const float* __restrict__ pair, const float* __restrict__ a_t,
                               float* __restrict__ mid, int N) {
  const int n = blockIdx.x, m = blockIdx.y;
  const float* px = pair + (size_t)m * kEntryDim;
  const float* pa = a_t + (size_t)n * kEntryDim;
  float acc = 0.f;
  for (int k = threadIdx.x * 4; k < kEntryDim; k += blockDim.x * 4) {
    const float4 xv = *reinterpret_cast<const float4*>(px + k);
    const float4 av = *reinterpret_cast<const float4*>(pa + k);
    acc = fmaf(xv.x, av.x, acc);
    acc = fmaf(xv.y, av.y, acc);
    acc = fmaf(xv.z, av.z, acc);
    acc = fmaf(xv.w, av.w, acc);
  }
  const float sum = block_reduce_sum(acc);
  if (threadIdx.x == 0) mid[(size_t)m * N + n] = sum;
}

// Grid: ((kDim + 127) / 128, M), Block: 128. Computes delta[m, d] = sum_r mid[m, r] * B[r, d].
__global__ void k_entry_proj_b(const float* __restrict__ mid, const float* __restrict__ b,
                               float* __restrict__ delta, int rank) {
  extern __shared__ float smid[];
  const int m = blockIdx.y;
  const int d = blockIdx.x * blockDim.x + threadIdx.x;
  for (int r = threadIdx.x; r < rank; r += blockDim.x) smid[r] = mid[(size_t)m * rank + r];
  __syncthreads();
  if (d >= kDim) return;
  float acc = 0.f;
  for (int r = 0; r < rank; ++r) acc = fmaf(smid[r], b[(size_t)r * kDim + d], acc);
  delta[(size_t)m * kDim + d] = acc;
}

// Grid: (4 * R), Block: 256. Combines anchor, ns, delta with gs/gm -> bf16 out.
__global__ void k_entry_combine(bf16* __restrict__ out, const bf16* __restrict__ anchor,
                                const float* __restrict__ pair, const float* __restrict__ delta,
                                const float* __restrict__ scale_s, const float* __restrict__ rms_a_out,
                                const float* __restrict__ gs, const float* __restrict__ gm,
                                bool delta_rms_match) {
  const int idx = blockIdx.x;
  const int h = idx & 3;
  const bf16* ar = anchor + (size_t)idx * kDim;
  const float* nsr = pair + (size_t)idx * kEntryDim;
  const float* dr = delta + (size_t)idx * kDim;
  const float* gsr = gs + (size_t)h * kDim;
  const float* gmr = gm + (size_t)h * kDim;
  bf16* outr = out + (size_t)idx * kDim;
  const float sc_s = scale_s[idx];

  float del_scale = 1.f;
  if (delta_rms_match) {
    float sd2 = 0.f;
    for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
      const float v = dr[d];
      sd2 += v * v;
    }
    const float rms_d = sqrtf(block_reduce_sum(sd2) / (float)kDim + kEntryEps);
    del_scale = rms_a_out[idx] / rms_d;
  }

  for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float af = __bfloat162float(ar[d]);
    const float s_hat = nsr[d] * sc_s;
    const float gm_v = gmr[d];
    const float gm_term = delta_rms_match ? (tanhf(gm_v) * (dr[d] * del_scale)) : (gm_v * dr[d]);
    const float y = af + tanhf(gsr[d]) * (s_hat - af) + gm_term;
    outr[d] = __float2bfloat16(y);
  }
}

// Grid: (4 * R), Block: 256. Exact LoopCD-Hidden.
__global__ void k_loop_cd(bf16* __restrict__ out, const bf16* __restrict__ final_x,
                          const bf16* __restrict__ ref_x, float omega) {
  const int idx = blockIdx.x;
  const bf16* fr = final_x + (size_t)idx * kDim;
  const bf16* rr = ref_x + (size_t)idx * kDim;
  bf16* orow = out + (size_t)idx * kDim;
  float sm2 = 0.f, sp2 = 0.f;
  for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float mf = __bfloat162float(fr[d]);
    const float rf = __bfloat162float(rr[d]);
    const float pu = mf + omega * (mf - rf);
    sm2 += mf * mf;
    sp2 += pu * pu;
  }
  const float rms_m = sqrtf(block_reduce_sum(sm2) / (float)kDim + kEntryEps);
  const float rms_p = sqrtf(block_reduce_sum(sp2) / (float)kDim + kEntryEps);
  const float sc = rms_m / rms_p;
  for (int d = threadIdx.x; d < kDim; d += blockDim.x) {
    const float mf = __bfloat162float(fr[d]);
    const float rf = __bfloat162float(rr[d]);
    const float pu = mf + omega * (mf - rf);
    orow[d] = __float2bfloat16(pu * sc);
  }
}

// Grid: (rank, R), Block: 256. mid[r, j] = sum_k float(x[r, k]) * A_T[j, k].
__global__ void k_lora_proj_a(const bf16* __restrict__ x, const float* __restrict__ a_t,
                              float* __restrict__ mid, int in_dim, int rank) {
  const int j = blockIdx.x, r = blockIdx.y;
  const bf16* xr = x + (size_t)r * in_dim;
  const float* aj = a_t + (size_t)j * in_dim;
  float acc = 0.f;
  for (int k = threadIdx.x; k < in_dim; k += blockDim.x) {
    acc = fmaf(__bfloat162float(xr[k]), aj[k], acc);
  }
  const float sum = block_reduce_sum(acc);
  if (threadIdx.x == 0) mid[(size_t)r * rank + j] = sum;
}

// Grid: ((out_dim + 255) / 256, R), Block: 256. y[r, o] += bf16(sum_j mid[r, j] * B[j, o]).
__global__ void k_lora_add_b_bf16(bf16* __restrict__ y, const float* __restrict__ mid,
                                  const float* __restrict__ b, int out_dim, int rank) {
  __shared__ float sm[64];
  const int r = blockIdx.y;
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (threadIdx.x < rank) sm[threadIdx.x] = mid[(size_t)r * rank + threadIdx.x];
  __syncthreads();
  if (o >= out_dim) return;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j < rank) acc = fmaf(sm[j], b[(size_t)j * out_dim + o], acc);
  }
  for (int j = 16; j < rank; ++j) acc = fmaf(sm[j], b[(size_t)j * out_dim + o], acc);
  const float delta_bf = __bfloat162float(__float2bfloat16(acc));
  const size_t pos = (size_t)r * out_dim + o;
  y[pos] = __float2bfloat16(__bfloat162float(y[pos]) + delta_bf);
}

// Grouped wo_a LoRA: o [R, G, 4096] -> mid [R, G, rank] -> z [R, G, 1024].
__global__ void k_grouped_woa_proj_a(const bf16* __restrict__ o, const float* __restrict__ a_t,
                                     float* __restrict__ mid, int groups, int in_dim, int rank) {
  const int j = blockIdx.x, g = blockIdx.y, r = blockIdx.z;
  const bf16* ox = o + ((size_t)r * groups + g) * in_dim;
  const float* ag = a_t + ((size_t)g * rank + j) * in_dim;
  float acc = 0.f;
  for (int k = threadIdx.x; k < in_dim; k += blockDim.x) acc = fmaf(__bfloat162float(ox[k]), ag[k], acc);
  const float sum = block_reduce_sum(acc);
  if (threadIdx.x == 0) mid[((size_t)r * groups + g) * rank + j] = sum;
}

__global__ void k_grouped_woa_add_b(bf16* __restrict__ z, const float* __restrict__ mid,
                                    const float* __restrict__ b, int groups, int out_dim, int rank) {
  __shared__ float sm[64];
  const int g = blockIdx.y, r = blockIdx.z;
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (threadIdx.x < rank) sm[threadIdx.x] = mid[((size_t)r * groups + g) * rank + threadIdx.x];
  __syncthreads();
  if (o >= out_dim) return;
  const float* bg = b + (size_t)g * rank * out_dim;
  float acc = 0.f;
  for (int j = 0; j < rank; ++j) acc = fmaf(sm[j], bg[(size_t)j * out_dim + o], acc);
  const float delta_bf = __bfloat162float(__float2bfloat16(acc));
  const size_t pos = ((size_t)r * groups + g) * out_dim + o;
  z[pos] = __float2bfloat16(__bfloat162float(z[pos]) + delta_bf);
}

__global__ void k_swiglu_clamp_bf16(const bf16* __restrict__ g1, const bf16* __restrict__ g3,
                                    bf16* __restrict__ act, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gt = fminf(__bfloat162float(g1[i]), 10.f);
  const float up = fminf(fmaxf(__bfloat162float(g3[i]), -10.f), 10.f);
  const float silu = gt / (1.f + expf(-gt));
  act[i] = __float2bfloat16(silu * up);
}

}  // namespace

// ---- Public API -----------------------------------------------------------------------------------

bool load(State& st, const char* dir, int rank, int tp_size) {
  if (!dir || !*dir) return false;
  free_state(st);
  const std::string root(dir);
  const std::string lj = read_file_str(root + "/loop.json");
  if (lj.empty()) die("loop: cannot read %s/loop.json", dir);

  double dv = 0;
  bool bv = false;
  if (json_find_number(lj, "passes", &dv)) st.trained_passes = (int)dv;
  if (json_find_number(lj, "entry_rank", &dv)) st.entry_rank = (int)dv;
  if (json_find_number(lj, "lora_rank", &dv)) st.lora_rank = (int)dv;
  if (json_find_number(lj, "lora_scale", &dv)) st.lora_scale = (float)dv;
  if (json_find_bool(lj, "delta_rms_match", &bv)) st.delta_rms_match = bv;

  st.zero_mode = getenv("DSGB10_LOOP_ZERO") && atoi(getenv("DSGB10_LOOP_ZERO")) != 0;
  st.anchor_only = getenv("DSGB10_LOOP_ANCHOR_ONLY") && atoi(getenv("DSGB10_LOOP_ANCHOR_ONLY")) != 0;
  st.cd_omega = getenv("DSGB10_LOOP_CD_OMEGA") ? (float)atof(getenv("DSGB10_LOOP_CD_OMEGA")) : 0.0f;

  if (st.trained_passes < 2 || st.trained_passes > kMaxTrainedPasses)
    die("loop: unsupported passes=%d", st.trained_passes);
  if (st.lora_rank < 1 || st.lora_rank > 64) die("loop: unsupported lora_rank=%d (must be in 1..64)", st.lora_rank);

  SafeTensors ent_st, core_st, coda_st;
  if (!ent_st.open(root + "/entry.safetensors")) die("loop: cannot open %s/entry.safetensors", dir);
  if (!core_st.open(root + "/core/adapter.safetensors")) die("loop: cannot open %s/core/adapter.safetensors", dir);
  if (!coda_st.open(root + "/coda/adapter.safetensors")) die("loop: cannot open %s/coda/adapter.safetensors", dir);

  for (int q = 1; q < st.trained_passes; ++q) {
    const std::string p = "entry.p" + std::to_string(q) + ".";
    std::vector<float> gs, gm, a, b;
    std::vector<int64_t> sa, sb;
    if (!ent_st.read_f32(p + "gs", gs) || !ent_st.read_f32(p + "gm", gm) ||
        !ent_st.read_f32(p + "a", a, &sa) || !ent_st.read_f32(p + "b", b, &sb))
      die("loop: missing entry tensors for p%d", q);
    if (st.zero_mode) {
      std::fill(gs.begin(), gs.end(), 0.0f);
      std::fill(gm.begin(), gm.end(), 0.0f);
    } else if (st.anchor_only) {
      std::fill(gs.begin(), gs.end(), 0.0f);
      for (int i = 0; i < kDim * st.entry_rank; ++i) a[i] = 0.0f;  // zero state-reading half A[:D]
      if (st.delta_rms_match) std::fill(gm.begin(), gm.end(), 0.0f);
    }
    EntryW& ew = st.entries[q];
    ew.is_zero = all_zero(gs) && all_zero(gm);
    const std::vector<float> a_t = transpose_2d(a, kEntryDim, st.entry_rank);
    ew.gs = dalloc<float>(gs.size());
    ew.gm = dalloc<float>(gm.size());
    ew.a_t = dalloc<float>(a_t.size());
    ew.b = dalloc<float>(b.size());
    CUDA_CHECK(cudaMemcpy(ew.gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ew.gm, gm.data(), gm.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ew.a_t, a_t.data(), a_t.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ew.b, b.data(), b.size() * 4, cudaMemcpyHostToDevice));
  }

  for (int i = 0; i < kCoreLayers; ++i)
    load_layer_lora(st.core[i], core_st, kCoreStart + i, rank, tp_size, st.lora_scale, st.zero_mode);
  for (int i = 0; i < kCodaLayers; ++i)
    load_layer_lora(st.coda[i], coda_st, kCodaStart + i, rank, tp_size, st.lora_scale, st.zero_mode);

  // Allocate fixed entry chunk buffers
  st.entry_pair = dalloc<float>((size_t)kHc * kEntryChunkRows * kEntryDim);
  st.entry_mid = dalloc<float>((size_t)kHc * kEntryChunkRows * st.entry_rank);
  st.entry_delta = dalloc<float>((size_t)kHc * kEntryChunkRows * kDim);
  st.entry_scale = dalloc<float>((size_t)kHc * kEntryChunkRows);
  st.entry_rmsa = dalloc<float>((size_t)kHc * kEntryChunkRows);

  st.loaded = true;
  if (rank == 0) {
    std::fprintf(stderr,
                 "loop: loaded %s (core %d..%d, coda %d..%d, passes=%d, entry_r=%d, lora_r=%d, scale=%.2f, "
                 "zero=%d, anchor_only=%d, cd_omega=%.3f)\n",
                 dir, st.core_start, st.core_end - 1, kCodaStart, kCodaEnd - 1, st.trained_passes,
                 st.entry_rank, st.lora_rank, st.lora_scale, (int)st.zero_mode, (int)st.anchor_only, st.cd_omega);
  }
  return true;
}

void ensure_scratch(State& st, int max_rows) {
  if (max_rows <= st.scratch_cap) return;
  dfree(st.anchor_x); dfree(st.s_prev); dfree(st.anchor_pm);
  dfree(st.lora_mid); dfree(st.lora_mid_g); dfree(st.z_woa);
  dfree(st.sh_g1); dfree(st.sh_g3); dfree(st.sh_act); dfree(st.sh_q); dfree(st.sh_s);
  const int cap = max_rows;
  st.anchor_x = dalloc<bf16>((size_t)cap * kHc * kDim);
  st.s_prev = dalloc<bf16>((size_t)cap * kHc * kDim);
  st.anchor_pm = dalloc<float>((size_t)cap * kHc);
  st.lora_mid = dalloc<float>((size_t)cap * 2 * st.lora_rank);
  st.lora_mid_g = dalloc<float>((size_t)cap * st.lora_rank);
  st.z_woa = dalloc<bf16>((size_t)cap * 2048);
  st.sh_g1 = dalloc<bf16>((size_t)cap * 576);
  st.sh_g3 = dalloc<bf16>((size_t)cap * 576);
  st.sh_act = dalloc<bf16>((size_t)cap * 576);
  st.sh_q = dalloc<uint8_t>((size_t)cap * 576);
  st.sh_s = dalloc<uint8_t>((size_t)cap * 18);
  st.scratch_cap = cap;
}

void free_state(State& st) {
  for (int q = 0; q < kMaxTrainedPasses; ++q) {
    dfree(st.entries[q].gs); dfree(st.entries[q].gm); dfree(st.entries[q].a_t); dfree(st.entries[q].b);
    st.entries[q].is_zero = true;
  }
  for (int i = 0; i < kCoreLayers; ++i) free_layer(st.core[i]);
  for (int i = 0; i < kCodaLayers; ++i) free_layer(st.coda[i]);
  dfree(st.anchor_x); dfree(st.s_prev); dfree(st.anchor_pm);
  dfree(st.entry_pair); dfree(st.entry_mid); dfree(st.entry_delta);
  dfree(st.entry_scale); dfree(st.entry_rmsa);
  dfree(st.lora_mid); dfree(st.lora_mid_g); dfree(st.z_woa);
  dfree(st.sh_g1); dfree(st.sh_g3); dfree(st.sh_act); dfree(st.sh_q); dfree(st.sh_s);
  st.scratch_cap = 0;
  st.loaded = false;
}

void entry_apply(bf16* out, const bf16* anchor, const bf16* s, const EntryW& e, State& st, int R,
                 cudaStream_t stream) {
  if (R <= 0) return;
  if (e.is_zero) {
    if (out != anchor)
      CUDA_CHECK(cudaMemcpyAsync(out, anchor, (size_t)R * kHc * kDim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  for (int r0 = 0; r0 < R; r0 += kEntryChunkRows) {
    const int m = (R - r0 < kEntryChunkRows) ? (R - r0) : kEntryChunkRows;
    const int n4 = m * kHc;
    const size_t off = (size_t)r0 * kHc * kDim;
    k_entry_norm_pair<<<n4, 256, 0, stream>>>(anchor + off, s + off, st.entry_pair, st.entry_scale, st.entry_rmsa);
    k_entry_proj_a<<<dim3(st.entry_rank, n4), 256, 0, stream>>>(st.entry_pair, e.a_t, st.entry_mid, st.entry_rank);
    k_entry_proj_b<<<dim3((kDim + 127) / 128, n4), 128, (size_t)st.entry_rank * sizeof(float), stream>>>(
        st.entry_mid, e.b, st.entry_delta, st.entry_rank);
    k_entry_combine<<<n4, 256, 0, stream>>>(out + off, anchor + off, st.entry_pair, st.entry_delta,
                                            st.entry_scale, st.entry_rmsa, e.gs, e.gm, st.delta_rms_match);
  }
  CUDA_CHECK(cudaGetLastError());
}

void loop_cd(bf16* out, const bf16* final_x, const bf16* ref_x, float omega, int R, cudaStream_t stream) {
  if (R <= 0 || omega == 0.0f) {
    if (out != final_x && R > 0)
      CUDA_CHECK(cudaMemcpyAsync(out, final_x, (size_t)R * kHc * kDim * sizeof(bf16), cudaMemcpyDeviceToDevice, stream));
    return;
  }
  k_loop_cd<<<R * kHc, 256, 0, stream>>>(out, final_x, ref_x, omega);
  CUDA_CHECK(cudaGetLastError());
}

void lora_proj_a(const bf16* x, const LoraPair& lp, float* mid, int R, cudaStream_t stream) {
  if (R <= 0 || lp.is_zero) return;
  k_lora_proj_a<<<dim3(lp.rank, R), 256, 0, stream>>>(x, lp.a_t, mid, lp.in_dim, lp.rank);
  CUDA_CHECK(cudaGetLastError());
}

void lora_add_b_bf16(bf16* y, const float* mid, const LoraPair& lp, int R, cudaStream_t stream) {
  if (R <= 0 || lp.is_zero) return;
  k_lora_add_b_bf16<<<dim3((lp.out_dim + 255) / 256, R), 256, 0, stream>>>(y, mid, lp.b, lp.out_dim, lp.rank);
  CUDA_CHECK(cudaGetLastError());
}

void lora_add_bf16(bf16* y, const bf16* x, const LoraPair& lp, float* mid, int R, cudaStream_t stream) {
  if (R <= 0 || lp.is_zero) return;
  lora_proj_a(x, lp, mid, R, stream);
  lora_add_b_bf16(y, mid, lp, R, stream);
}

void grouped_woa_lora_add(bf16* z, const bf16* o, const GroupedLoraPair& lp, float* mid, int R,
                          cudaStream_t stream) {
  if (R <= 0 || lp.is_zero) return;
  k_grouped_woa_proj_a<<<dim3(lp.rank, lp.groups, R), 256, 0, stream>>>(o, lp.a_t, mid, lp.groups, lp.in_dim, lp.rank);
  k_grouped_woa_add_b<<<dim3((lp.out_dim + 255) / 256, lp.groups, R), 256, 0, stream>>>(
      z, mid, lp.b, lp.groups, lp.out_dim, lp.rank);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_clamp_bf16(const bf16* g1, const bf16* g3, bf16* act, int n, cudaStream_t stream) {
  if (n <= 0) return;
  k_swiglu_clamp_bf16<<<(n + 255) / 256, 256, 0, stream>>>(g1, g3, act, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace loop
}  // namespace model
