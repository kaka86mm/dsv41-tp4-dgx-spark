// Dynamic cuBLASLt VEC32_UE8M0 MXFP8 GEMM (no compile-time cublasLt header or link dependency).
// Runtime dlopen/dlsym of libcublasLt.so.13; exact row-major fallback for tiny/non-aligned shapes,
// missing library, failures, or graph capture. See kernels/cublaslt_fp8.h.
#include "kernels/cublaslt_fp8.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "common/check.h"

namespace dsk {
namespace {

// ---- exact CUDA 13 C ABI constants / structs (verified against GB10 CUDA 13 headers) --------------
using cublasStatus_t = int;
using cublasLtHandle_t = void*;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulPreference_t = void*;
constexpr cublasStatus_t kCublasSuccess = 0;
constexpr int kCublasCompute32F = 68;
constexpr int kCudaR32F = 0;
constexpr int kCudaR16BF = 14;
constexpr int kCudaR8FE4M3 = 28;
constexpr int kCublasOpN = 0;
constexpr int kCublasOpT = 1;
constexpr int kDescTransA = 3;
constexpr int kDescTransB = 4;
constexpr int kDescAScalePtr = 17;
constexpr int kDescBScalePtr = 18;
constexpr int kDescAScaleMode = 31;
constexpr int kDescBScaleMode = 32;
constexpr int kScaleVec32Ue8m0 = 2;
constexpr int kPrefMaxWorkspace = 1;
constexpr int kAlgoSplitKNum = 2;
struct alignas(8) CublasLtAlgo {
  uint64_t data[8];
};
static_assert(sizeof(CublasLtAlgo) == 64);
struct alignas(8) CublasLtHeurResult {
  CublasLtAlgo algo;     // offset 0, size 64
  size_t workspaceSize;  // offset 64, size 8
  cublasStatus_t state;  // offset 72, size 4
  float wavesCount;      // offset 76, size 4
  int reserved[4];       // offset 80, size 16
};
static_assert(sizeof(CublasLtHeurResult) == 96);
static_assert(offsetof(CublasLtHeurResult, workspaceSize) == 64);
static_assert(offsetof(CublasLtHeurResult, state) == 72);

// ---- device kernels ------------------------------------------------------------------------------
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
  uint32_t h2;
  const uint32_t v = (uint32_t)b;
  asm("{.reg .b16 lo; cvt.u16.u32 lo, %1; cvt.rn.f16x2.e4m3x2 %0, lo;}" : "=r"(h2) : "r"(v));
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"((uint16_t)(h2 & 0xFFFFu)));
  return f;
}

// natural [N][K] -> tiled [N/8][K/64][8][64] is k_tile_fp8 (gemv_fp8.cu); this is its exact inverse.
__global__ void k_untile_fp8_l1_to_rm(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int P = K / 64;
  const size_t n16 = (size_t)N * (size_t)K / 16u;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n16;
       i += (size_t)gridDim.x * (size_t)blockDim.x) {
    const size_t row = i / (size_t)(K / 16), c = i % (size_t)(K / 16);
    const size_t p = c / 4, q = c % 4;
    const size_t d = ((row / 8) * (size_t)P + p) * 512u + (row % 8) * 64u + q * 16u;
    reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[d / 16u];
  }
}

template <bool BLK32>
__global__ void k_swizzle_scales(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int rows, int k_blks,
                                 int k_tiles, int r_pad) {
  const size_t total = (size_t)r_pad * (size_t)k_tiles;
  const int nb = (rows + 31) / 32;
  for (size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x; idx < total;
       idx += (size_t)gridDim.x * (size_t)blockDim.x) {
    const int r = (int)(idx / (size_t)k_tiles);
    const int kt = (int)(idx % (size_t)k_tiles);
    const int src_row = BLK32 ? (r >> 5) : r;
    const bool rok = (r < rows) && (!BLK32 || src_row < nb);
    uint32_t packed = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int kb = kt * 4 + t;
      uint8_t b = 0x7Fu;
      if (rok && kb < k_blks) b = src[(size_t)src_row * (size_t)k_blks + kb];
      packed |= (uint32_t)b << (8 * t);
    }
    const int r_tile = r >> 7, inner_r = r & 127, sub = inner_r >> 5, row32 = inner_r & 31;
    const size_t off = ((size_t)r_tile * (size_t)k_tiles + (size_t)kt) * 512u + (size_t)row32 * 16u +
                       (size_t)sub * 4u;
    *reinterpret_cast<uint32_t*>(dst + off) = packed;
  }
}

// Local copy of the block-scaled MMA wrapper (see kernels/common.cuh); exact PTX and lane mapping.
__device__ __forceinline__ void mma_e4m3_e4m3_rm(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
        "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

// Fast row-major MXFP8 small-M / fallback kernel: zero-spill m16n8k32 block-scaled MMA.
// Grid (ceil(N/32), ceil(M/16)), block 128 (4 warps = 4 N8 tiles = 32 cols; 16 rows per CTA).
// Handles any M >= 1, N >= 8 && (N & 7) == 0, K >= 32 && (K & 31) == 0.
__global__ void __launch_bounds__(128, 4)
    k_gemm_fp8_rm_smallm(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                         const uint8_t* __restrict__ W_rm, const uint8_t* __restrict__ S_blk32, int M, int N, int K,
                         __nv_bfloat16* __restrict__ y) {
  __shared__ __align__(16) uint8_t sA[16][128 + 16];  // 2,304 B (padded stride 144 B avoids 8-way bank conflicts)
  __shared__ uint8_t sSa[16][4];                 // 64 B
  const int tid = threadIdx.x;
  const int m0 = (int)blockIdx.y * 16;
  const int n0 = (int)blockIdx.x * 32;
  const int k_blks = K >> 5;
  const int r = tid >> 3, c16 = tid & 7;
  const int sr = tid >> 2, skb = tid & 3;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int col_base = n0 + 8 * warp;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int k = 0; k < K; k += 128) {
    const bool aok = (m0 + r < M) && (k + 16 * c16 < K);
    *reinterpret_cast<uint4*>(&sA[r][16 * c16]) =
        aok ? __ldg(reinterpret_cast<const uint4*>(xq + (size_t)(m0 + r) * K + k + 16 * c16))
            : make_uint4(0u, 0u, 0u, 0u);
    if (tid < 64) {
      const int kb_idx = (k >> 5) + skb;
      sSa[sr][skb] = (m0 + sr < M && kb_idx < k_blks)
                         ? __ldg(xs + (size_t)(m0 + sr) * k_blks + kb_idx)
                         : 0x7Fu;
    }
    __syncthreads();
    if (col_base < N) {
      const int col = col_base + g;
      const uint8_t* wr = W_rm + (size_t)col * (size_t)K + k;
      const uint8_t* wsr = S_blk32 + (size_t)(col >> 5) * (size_t)k_blks + (k >> 5);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int kk = k + 32 * u;
        if (kk >= K) break;
        const uint32_t b0 = __ldg(reinterpret_cast<const uint32_t*>(wr + 32 * u + 4 * t));
        const uint32_t b1 = __ldg(reinterpret_cast<const uint32_t*>(wr + 32 * u + 16 + 4 * t));
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[g][32 * u + 4 * t]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[g + 8][32 * u + 4 * t]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[g][32 * u + 16 + 4 * t]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[g + 8][32 * u + 16 + 4 * t]);
        const uint32_t sfa = (uint32_t)sSa[g + 8 * (lane & 1)][u];
        const uint32_t sfb = (uint32_t)__ldg(wsr + u);
        mma_e4m3_e4m3_rm(acc, a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    __syncthreads();
  }
  if (col_base < N) {
    if (m0 + g < M) {
      __nv_bfloat16* yrow = y + (size_t)(m0 + g) * (size_t)N + col_base + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(yrow) = __floats2bfloat162_rn(acc[0], acc[1]);
    }
    if (m0 + g + 8 < M) {
      __nv_bfloat16* yrow = y + (size_t)(m0 + g + 8) * (size_t)N + col_base + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(yrow) = __floats2bfloat162_rn(acc[2], acc[3]);
    }
  }
}

// Exact row-major fallback: warp-per-(m, n) FP32 dot product over K/32 blocks of 32, exact power-of-2
// scales, warp reduction, one RN bf16 store. Handles any M >= 1, N >= 1, K % 32 == 0.
__global__ void k_gemm_fp8_rm_fallback(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                                       const uint8_t* __restrict__ W_rm, const uint8_t* __restrict__ S_blk32, int M,
                                       int N, int K, __nv_bfloat16* __restrict__ y) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int warps = blockDim.x >> 5;
  const long long pairs = (long long)M * (long long)N;
  const int kb_n = K >> 5;
  for (long long p = (long long)blockIdx.x * warps + warp; p < pairs; p += (long long)gridDim.x * warps) {
    const int m = (int)(p / N), n = (int)(p % N);
    const uint8_t* xr = xq + (size_t)m * (size_t)K;
    const uint8_t* wr = W_rm + (size_t)n * (size_t)K;
    const uint8_t* xsr = xs + (size_t)m * (size_t)kb_n;
    const uint8_t* wsr = S_blk32 + (size_t)(n >> 5) * (size_t)kb_n;
    float acc = 0.f;
    for (int kb = 0; kb < kb_n; ++kb) {
      const int idx = kb * 32 + lane;
      float prod = e4m3_to_f32(xr[idx]) * e4m3_to_f32(wr[idx]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) prod = __fadd_rn(prod, __shfl_xor_sync(0xffffffffu, prod, o));
      if (lane == 0) {
        const uint8_t xs_b = xsr[kb], ws_b = wsr[kb];
        if (xs_b == 0xFFu || ws_b == 0xFFu) {
          acc = NAN;
        } else {
          const float sc = ldexpf(1.0f, (int)xs_b + (int)ws_b - 254);
          acc = __fadd_rn(acc, __fmul_rn(prod, sc));
        }
      }
    }
    if (lane == 0) y[(size_t)m * (size_t)N + (size_t)n] = __float2bfloat16_rn(acc);
  }
}

void launch_fallback(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W_rm, const uint8_t* S_blk32, int N,
                     int K, __nv_bfloat16* y, cudaStream_t st) {
  if ((N & 7) == 0 && (K & 31) == 0 && N >= 8 && K >= 32 && ((reinterpret_cast<uintptr_t>(xq) & 15u) == 0)) {
    const int gx = (N + 31) / 32;
    const int gy = (M + 15) / 16;
    if (gx <= 65535 && gy <= 65535) {
      k_gemm_fp8_rm_smallm<<<dim3(gx, gy), dim3(128), 0, st>>>(xq, xs, W_rm, S_blk32, M, N, K, y);
      CUDA_CHECK(cudaGetLastError());
      return;
    }
  }
  const long long pairs = (long long)M * (long long)N;
  long long blocks = (pairs + 7) / 8;
  if (blocks > 65535) blocks = 65535;
  if (blocks < 1) blocks = 1;
  k_gemm_fp8_rm_fallback<<<(int)blocks, 256, 0, st>>>(xq, xs, W_rm, S_blk32, M, N, K, y);
  CUDA_CHECK(cudaGetLastError());
}

// ---- dynamic cublasLt API ------------------------------------------------------------------------
using cublasLtCreate_t = cublasStatus_t (*)(cublasLtHandle_t*);
using cublasLtDestroy_t = cublasStatus_t (*)(cublasLtHandle_t);
using cublasLtGetVersion_t = size_t (*)(void);
using cublasLtMatmulDescCreate_t = cublasStatus_t (*)(cublasLtMatmulDesc_t*, int, int);
using cublasLtMatmulDescDestroy_t = cublasStatus_t (*)(cublasLtMatmulDesc_t);
using cublasLtMatmulDescSetAttribute_t = cublasStatus_t (*)(cublasLtMatmulDesc_t, int, const void*, size_t);
using cublasLtMatrixLayoutCreate_t = cublasStatus_t (*)(cublasLtMatrixLayout_t*, int, uint64_t, uint64_t, int64_t);
using cublasLtMatrixLayoutDestroy_t = cublasStatus_t (*)(cublasLtMatrixLayout_t);
using cublasLtMatmulPreferenceCreate_t = cublasStatus_t (*)(cublasLtMatmulPreference_t*);
using cublasLtMatmulPreferenceDestroy_t = cublasStatus_t (*)(cublasLtMatmulPreference_t);
using cublasLtMatmulPreferenceSetAttribute_t = cublasStatus_t (*)(cublasLtMatmulPreference_t, int, const void*, size_t);
using cublasLtMatmulAlgoGetHeuristic_t = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t,
                                                            cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                            cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                                            cublasLtMatmulPreference_t, int, CublasLtHeurResult*, int*);
using cublasLtMatmulAlgoConfigGetAttribute_t = cublasStatus_t (*)(const CublasLtAlgo*, int, void*, size_t, size_t*);
using cublasLtMatmul_t = cublasStatus_t (*)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*,
                                            cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*,
                                            const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                                            const CublasLtAlgo*, void*, size_t, cudaStream_t);

struct LtApi {
  void* lib = nullptr;
  bool ok = false;
  cublasLtHandle_t handle = nullptr;
  cublasLtCreate_t p_create = nullptr;
  cublasLtDestroy_t p_destroy = nullptr;
  cublasLtGetVersion_t p_get_version = nullptr;
  cublasLtMatmulDescCreate_t p_desc_create = nullptr;
  cublasLtMatmulDescDestroy_t p_desc_destroy = nullptr;
  cublasLtMatmulDescSetAttribute_t p_desc_set = nullptr;
  cublasLtMatrixLayoutCreate_t p_lay_create = nullptr;
  cublasLtMatrixLayoutDestroy_t p_lay_destroy = nullptr;
  cublasLtMatmulPreferenceCreate_t p_pref_create = nullptr;
  cublasLtMatmulPreferenceDestroy_t p_pref_destroy = nullptr;
  cublasLtMatmulPreferenceSetAttribute_t p_pref_set = nullptr;
  cublasLtMatmulAlgoGetHeuristic_t p_heur = nullptr;
  cublasLtMatmulAlgoConfigGetAttribute_t p_algo_cfg = nullptr;
  cublasLtMatmul_t p_matmul = nullptr;
};

constexpr size_t kWorkspaceBytes = 16ull << 20;
LtApi g_api;
std::once_flag g_api_once;
std::mutex g_mu;

bool cublaslt_enabled_env() {
  const char* e = std::getenv("DSGB10_PF_CUBLASLT");
  return e && *e && std::atoi(e) != 0;
}

int resolve_row_split() {
  if (const char* e = std::getenv("DSGB10_PF_CUBLASLT_ROWSPLIT"); e && *e) {
    const int v = std::atoi(e);
    if (v <= 0) return 0;
    return std::max(256, v);
  }
  if (g_api.ok && g_api.p_get_version && g_api.p_get_version() >= 131000) return 4096;
  return 2048;
}

void init_api() {
  std::call_once(g_api_once, [] {
    const char* pinned = std::getenv("DSGB10_CUBLASLT_PATH");
    void* lib = nullptr;
    if (pinned && *pinned) {
      lib = dlopen(pinned, RTLD_LAZY | RTLD_LOCAL);
    } else {
      static const char* kPaths[] = {
          "/usr/local/cuda-13.5/targets/sbsa-linux/lib/libcublasLt.so.13",
          "/usr/local/cuda-13.5/lib64/libcublasLt.so.13",
          "libcublasLt.so.13",
          "/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcublasLt.so.13",
          "/usr/local/cuda/lib64/libcublasLt.so.13",
          "libcublasLt.so",
      };
      for (const char* p : kPaths) {
        lib = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
        if (lib) break;
      }
    }
    if (!lib) {
      dlerror();
      return;
    }
    LtApi a;
    a.lib = lib;
#define DSK_LOAD_LT(field, sym)                                                                        \
  do {                                                                                                 \
    a.field = reinterpret_cast<decltype(a.field)>(dlsym(lib, sym));                                    \
    if (!a.field) {                                                                                    \
      dlclose(lib);                                                                                    \
      return;                                                                                          \
    }                                                                                                  \
  } while (0)
    DSK_LOAD_LT(p_create, "cublasLtCreate");
    DSK_LOAD_LT(p_destroy, "cublasLtDestroy");
    DSK_LOAD_LT(p_get_version, "cublasLtGetVersion");
    DSK_LOAD_LT(p_desc_create, "cublasLtMatmulDescCreate");
    DSK_LOAD_LT(p_desc_destroy, "cublasLtMatmulDescDestroy");
    DSK_LOAD_LT(p_desc_set, "cublasLtMatmulDescSetAttribute");
    DSK_LOAD_LT(p_lay_create, "cublasLtMatrixLayoutCreate");
    DSK_LOAD_LT(p_lay_destroy, "cublasLtMatrixLayoutDestroy");
    DSK_LOAD_LT(p_pref_create, "cublasLtMatmulPreferenceCreate");
    DSK_LOAD_LT(p_pref_destroy, "cublasLtMatmulPreferenceDestroy");
    DSK_LOAD_LT(p_pref_set, "cublasLtMatmulPreferenceSetAttribute");
    DSK_LOAD_LT(p_heur, "cublasLtMatmulAlgoGetHeuristic");
    DSK_LOAD_LT(p_algo_cfg, "cublasLtMatmulAlgoConfigGetAttribute");
    DSK_LOAD_LT(p_matmul, "cublasLtMatmul");
#undef DSK_LOAD_LT
    if (a.p_get_version() < 130000) {
      dlclose(lib);
      return;
    }
    cudaFree(nullptr);
    cudaGetLastError();
    if (a.p_create(&a.handle) != kCublasSuccess || !a.handle) {
      dlclose(lib);
      return;
    }
    a.ok = true;
    g_api = a;
  });
}

bool stream_capturing(cudaStream_t st) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  cudaError_t ce = cudaStreamIsCapturing(st, &cap);
  if (ce != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return cap != cudaStreamCaptureStatusNone;
}

struct ShapeEntry {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr;
  cublasLtMatrixLayout_t layB = nullptr;
  cublasLtMatrixLayout_t layC = nullptr;
  CublasLtAlgo algo{};
  size_t workspace = 0;
  bool has_algo = false;
  bool broken = false;
  bool pinned = false;
};

void destroy_shape_entry(const LtApi& api, ShapeEntry& e) {
  if (e.layC) {
    api.p_lay_destroy(e.layC);
    e.layC = nullptr;
  }
  if (e.layB) {
    api.p_lay_destroy(e.layB);
    e.layB = nullptr;
  }
  if (e.layA) {
    api.p_lay_destroy(e.layA);
    e.layA = nullptr;
  }
  if (e.desc) {
    api.p_desc_destroy(e.desc);
    e.desc = nullptr;
  }
  e.has_algo = false;
  e.workspace = 0;
}

struct StreamCtx {
  cudaStream_t stream = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 0;
  uint8_t* sfa_stage = nullptr;
  size_t sfa_stage_bytes = 0;
  std::map<std::tuple<int, int, int>, ShapeEntry> shapes;
};

std::unordered_map<cudaStream_t, StreamCtx*> g_ctxs;

StreamCtx* get_ctx(cudaStream_t st) {
  auto it = g_ctxs.find(st);
  if (it != g_ctxs.end()) return it->second;
  StreamCtx* c = new StreamCtx();
  c->stream = st;
  g_ctxs.emplace(st, c);
  return c;
}

bool ensure_alloc(cudaStream_t st, void** ptr, size_t* cap, size_t need) {
  if (need == 0 || *cap >= need) return true;
  void* p = nullptr;
  cudaError_t e = cudaMalloc(&p, need);
  if (e != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (*ptr) {
    if (cudaStreamSynchronize(st) != cudaSuccess) {
      cudaGetLastError();
      cudaFree(p);
      return false;
    }
    cudaFree(*ptr);
  }
  *ptr = p;
  *cap = need;
  return true;
}

bool ensure_workspace(StreamCtx* c) {
  return ensure_alloc(c->stream, &c->workspace, &c->workspace_bytes, kWorkspaceBytes);
}

bool ensure_staging(StreamCtx* c, int max_M, int K) {
  const size_t need = cublaslt_scale_swz_bytes(max_M, K);
  return ensure_alloc(c->stream, reinterpret_cast<void**>(&c->sfa_stage), &c->sfa_stage_bytes, need);
}

bool set_scale_ptrs(const LtApi& api, ShapeEntry& e, const void* as, const void* bs) {
  void* a = const_cast<void*>(as);
  void* b = const_cast<void*>(bs);
  if (api.p_desc_set(e.desc, kDescAScalePtr, &a, sizeof(a)) != kCublasSuccess) return false;
  if (api.p_desc_set(e.desc, kDescBScalePtr, &b, sizeof(b)) != kCublasSuccess) return false;
  return true;
}

bool ensure_shape_layouts(const LtApi& api, ShapeEntry& e, int M, int N, int K, const void* as, const void* bs) {
  if (e.desc && e.layA && e.layB && e.layC) {
    if (!set_scale_ptrs(api, e, as, bs)) {
      destroy_shape_entry(api, e);
      return false;
    }
    return true;
  }
  if (api.p_desc_create(&e.desc, kCublasCompute32F, kCudaR32F) != kCublasSuccess) {
    destroy_shape_entry(api, e);
    return false;
  }
  int transA = kCublasOpT, transB = kCublasOpN, mode = kScaleVec32Ue8m0;
  if (api.p_desc_set(e.desc, kDescTransA, &transA, sizeof(transA)) != kCublasSuccess ||
      api.p_desc_set(e.desc, kDescTransB, &transB, sizeof(transB)) != kCublasSuccess ||
      api.p_desc_set(e.desc, kDescAScaleMode, &mode, sizeof(mode)) != kCublasSuccess ||
      api.p_desc_set(e.desc, kDescBScaleMode, &mode, sizeof(mode)) != kCublasSuccess || !set_scale_ptrs(api, e, as, bs) ||
      api.p_lay_create(&e.layA, kCudaR8FE4M3, (uint64_t)K, (uint64_t)N, (int64_t)K) != kCublasSuccess ||
      api.p_lay_create(&e.layB, kCudaR8FE4M3, (uint64_t)K, (uint64_t)M, (int64_t)K) != kCublasSuccess ||
      api.p_lay_create(&e.layC, kCudaR16BF, (uint64_t)N, (uint64_t)M, (int64_t)N) != kCublasSuccess) {
    destroy_shape_entry(api, e);
    return false;
  }
  return true;
}

struct AlgoCand {
  CublasLtAlgo algo;
  size_t workspace;
};

bool query_candidates(const LtApi& api, ShapeEntry& e, std::vector<AlgoCand>& out) {
  out.clear();
  cublasLtMatmulPreference_t pref = nullptr;
  if (api.p_pref_create(&pref) != kCublasSuccess) return false;
  size_t max_ws = kWorkspaceBytes;
  if (api.p_pref_set(pref, kPrefMaxWorkspace, &max_ws, sizeof(max_ws)) != kCublasSuccess) {
    api.p_pref_destroy(pref);
    return false;
  }
  CublasLtHeurResult res[16];
  int nres = 0;
  cublasStatus_t stt =
      api.p_heur(api.handle, e.desc, e.layA, e.layB, e.layC, e.layC, pref, 16, res, &nres);
  api.p_pref_destroy(pref);
  if (stt != kCublasSuccess || nres <= 0) return false;
  for (int i = 0; i < nres && (int)out.size() < 8; ++i) {
    if (res[i].state != kCublasSuccess) continue;
    int splitk = -1;
    size_t sw = 0;
    if (api.p_algo_cfg(&res[i].algo, kAlgoSplitKNum, &splitk, sizeof(splitk), &sw) != kCublasSuccess) continue;
    if (splitk != 1) continue;
    if (res[i].workspaceSize > kWorkspaceBytes) continue;
    out.push_back(AlgoCand{res[i].algo, res[i].workspaceSize});
  }
  return !out.empty();
}

ShapeEntry* get_shape_entry(StreamCtx* ctx, int M, int N, int K, const void* as, const void* bs) {
  const auto key = std::make_tuple(M, N, K);
  auto it = ctx->shapes.find(key);
  if (it == ctx->shapes.end()) {
    if (ctx->shapes.size() >= 256) {
      if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
      }
      for (auto sit = ctx->shapes.begin(); sit != ctx->shapes.end();) {
        if (sit->second.pinned) {
          ++sit;
          continue;
        }
        destroy_shape_entry(g_api, sit->second);
        sit = ctx->shapes.erase(sit);
      }
    }
    it = ctx->shapes.emplace(key, ShapeEntry{}).first;
  }
  ShapeEntry& e = it->second;
  if (e.broken) return nullptr;
  if (!ensure_shape_layouts(g_api, e, M, N, K, as, bs)) {
    destroy_shape_entry(g_api, e);
    e.broken = true;
    return nullptr;
  }
  if (e.has_algo) return &e;
  std::vector<AlgoCand> cands;
  if (!query_candidates(g_api, e, cands)) {
    destroy_shape_entry(g_api, e);
    e.broken = true;
    return nullptr;
  }
  e.algo = cands[0].algo;
  e.workspace = cands[0].workspace;
  e.has_algo = true;
  return &e;
}

struct TuneBufs {
  uint8_t* xq = nullptr;
  uint8_t* sfa = nullptr;
  uint8_t* w = nullptr;
  uint8_t* swz = nullptr;
  __nv_bfloat16* y = nullptr;
};

void prewarm_shape(StreamCtx* ctx, int M, int N, int K, const void* as, const void* bs, bool tune, TuneBufs* tb,
                   cudaEvent_t ev0, cudaEvent_t ev1) {
  const auto key = std::make_tuple(M, N, K);
  auto it = ctx->shapes.find(key);
  if (it != ctx->shapes.end() && (it->second.has_algo || it->second.broken)) return;
  if (it == ctx->shapes.end()) it = ctx->shapes.emplace(key, ShapeEntry{}).first;
  ShapeEntry& e = it->second;
  if (!ensure_shape_layouts(g_api, e, M, N, K, as, bs)) {
    destroy_shape_entry(g_api, e);
    e.broken = true;
    return;
  }
  std::vector<AlgoCand> cands;
  if (!query_candidates(g_api, e, cands)) {
    destroy_shape_entry(g_api, e);
    e.broken = true;
    return;
  }
  int best = 0;
  if (tune && cands.size() > 1 && tb && tb->xq && tb->w && tb->y && ev0 && ev1) {
    float best_ms = 1e30f;
    int bi = -1;
    for (int i = 0; i < (int)cands.size(); ++i) {
      if (!set_scale_ptrs(g_api, e, as, bs)) continue;
      float alpha = 1.0f, beta = 0.0f;
      if (g_api.p_matmul(g_api.handle, e.desc, &alpha, tb->w, e.layA, tb->xq, e.layB, &beta, tb->y, e.layC,
                         tb->y, e.layC, &cands[i].algo, ctx->workspace, cands[i].workspace, ctx->stream) !=
          kCublasSuccess) {
        cudaGetLastError();
        continue;
      }
      if (cudaEventRecord(ev0, ctx->stream) != cudaSuccess) {
        cudaGetLastError();
        continue;
      }
      bool ok = true;
      for (int r = 0; r < 3; ++r) {
        if (g_api.p_matmul(g_api.handle, e.desc, &alpha, tb->w, e.layA, tb->xq, e.layB, &beta, tb->y, e.layC,
                           tb->y, e.layC, &cands[i].algo, ctx->workspace, cands[i].workspace, ctx->stream) !=
            kCublasSuccess) {
          ok = false;
          cudaGetLastError();
          break;
        }
      }
      if (!ok) continue;
      if (cudaEventRecord(ev1, ctx->stream) != cudaSuccess) {
        cudaGetLastError();
        continue;
      }
      if (cudaEventSynchronize(ev1) != cudaSuccess) {
        cudaGetLastError();
        continue;
      }
      float ms = 0.f;
      if (cudaEventElapsedTime(&ms, ev0, ev1) != cudaSuccess) {
        cudaGetLastError();
        continue;
      }
      ms /= 3.0f;
      if (ms < best_ms) {
        best_ms = ms;
        bi = i;
      }
    }
    if (bi < 0) {
      destroy_shape_entry(g_api, e);
      e.broken = true;
      return;
    }
    best = bi;
  } else if (tb && tb->xq && tb->w && tb->y) {
    // Execute one warm p_matmul at boot to trigger cuBLASLt CUBIN lazy-load now rather than stalling the
    // first real M=4096 prefill request by ~80 ms. Pick the first candidate that succeeds; never pin a
    // failing algo.
    best = -1;
    if (set_scale_ptrs(g_api, e, as, bs)) {
      float alpha = 1.0f, beta = 0.0f;
      for (int i = 0; i < (int)cands.size(); ++i) {
        if (g_api.p_matmul(g_api.handle, e.desc, &alpha, tb->w, e.layA, tb->xq, e.layB, &beta, tb->y, e.layC,
                           tb->y, e.layC, &cands[i].algo, ctx->workspace, cands[i].workspace, ctx->stream) ==
            kCublasSuccess) {
          best = i;
          break;
        }
        cudaGetLastError();
      }
    }
    if (best < 0) {
      destroy_shape_entry(g_api, e);
      e.broken = true;
      return;
    }
  }
  e.algo = cands[best].algo;
  e.workspace = cands[best].workspace;
  e.has_algo = true;
  e.pinned = true;
}

}  // namespace

bool cublaslt_fp8_available() {
  init_api();
  return g_api.ok && cublaslt_enabled_env();
}

size_t cublaslt_fp8_version() {
  init_api();
  if (!g_api.ok) return 0;
  return g_api.p_get_version ? g_api.p_get_version() : 0;
}

void untile_fp8_l1_to_rm(const uint8_t* src_l1, uint8_t* dst_rm, int N, int K, cudaStream_t st) {
  if (N <= 0 || K <= 0 || (N & 7) != 0 || (K & 63) != 0) die("untile_fp8_l1_to_rm: N=%d K=%d", N, K);
  k_untile_fp8_l1_to_rm<<<1024, 256, 0, st>>>(src_l1, dst_rm, N, K);
  CUDA_CHECK(cudaGetLastError());
}

size_t cublaslt_scale_swz_bytes(int rows, int K) {
  if (rows <= 0 || K <= 0 || (K & 31) != 0) return 0;
  const size_t k_blks = (size_t)(K >> 5);
  const size_t r_pad = ((size_t)rows + 127u) / 128u * 128u;
  const size_t k_tiles = (k_blks + 3u) / 4u;
  return r_pad * k_tiles * 4u;
}

void cublaslt_swizzle_sfb_blk32(const uint8_t* src_blk32, uint8_t* dst_swz, int N, int K, cudaStream_t st) {
  if (N <= 0 || K <= 0 || (K & 31) != 0) die("cublaslt_swizzle_sfb_blk32: N=%d K=%d", N, K);
  const int k_blks = K >> 5;
  const int r_pad = ((N + 127) / 128) * 128;
  const int k_tiles = (k_blks + 3) / 4;
  const size_t total = (size_t)r_pad * (size_t)k_tiles;
  unsigned blocks = (unsigned)std::min<size_t>((total + 255u) / 256u, 65535u);
  if (blocks == 0) blocks = 1;
  k_swizzle_scales<true><<<blocks, 256, 0, st>>>(src_blk32, dst_swz, N, k_blks, k_tiles, r_pad);
  CUDA_CHECK(cudaGetLastError());
}

void cublaslt_swizzle_sfa_rows(const uint8_t* src_rows, uint8_t* dst_swz, int M, int K, cudaStream_t st) {
  if (M <= 0 || K <= 0 || (K & 31) != 0) die("cublaslt_swizzle_sfa_rows: M=%d K=%d", M, K);
  const int k_blks = K >> 5;
  const int r_pad = ((M + 127) / 128) * 128;
  const int k_tiles = (k_blks + 3) / 4;
  const size_t total = (size_t)r_pad * (size_t)k_tiles;
  unsigned blocks = (unsigned)std::min<size_t>((total + 255u) / 256u, 65535u);
  if (blocks == 0) blocks = 1;
  k_swizzle_scales<false><<<blocks, 256, 0, st>>>(src_rows, dst_swz, M, k_blks, k_tiles, r_pad);
  CUDA_CHECK(cudaGetLastError());
}

void gemm_fp8_rm_cublaslt(const uint8_t* xq, const uint8_t* xs, int M, const uint8_t* W_rm, const uint8_t* S_swz,
                          const uint8_t* S_blk32, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
  if (M < 1 || N < 1 || K < 1 || (K & 31) != 0) die("gemm_fp8_rm_cublaslt: M=%d N=%d K=%d", M, N, K);
  bool use_fb = M < 16 || (N & 127) != 0 || (K & 127) != 0 || !S_swz || stream_capturing(st) ||
                !cublaslt_fp8_available();
  if (use_fb) {
    launch_fallback(xq, xs, M, W_rm, S_blk32, N, K, y, st);
    return;
  }
  int row_split = resolve_row_split();

  int max_slice = M;
  if (row_split > 0 && max_slice > row_split) max_slice = row_split;

  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_api.ok) {
    launch_fallback(xq, xs, M, W_rm, S_blk32, N, K, y, st);
    return;
  }
  StreamCtx* ctx = get_ctx(st);
  if (!ensure_workspace(ctx) || !ensure_staging(ctx, max_slice, K)) {
    launch_fallback(xq, xs, M, W_rm, S_blk32, N, K, y, st);
    return;
  }
  int m0 = 0;
  bool remaining_fb = false;
  while (m0 < M) {
    int mc = M - m0;
    if (row_split > 0 && mc > row_split) mc = row_split;
    const uint8_t* xq_s = xq + (size_t)m0 * (size_t)K;
    const uint8_t* xs_s = xs + (size_t)m0 * (size_t)(K >> 5);
    __nv_bfloat16* y_s = y + (size_t)m0 * (size_t)N;
    if (remaining_fb || mc < 16) {
      launch_fallback(xq_s, xs_s, mc, W_rm, S_blk32, N, K, y_s, st);
      m0 += mc;
      continue;
    }
    ShapeEntry* e = get_shape_entry(ctx, mc, N, K, S_swz, ctx->sfa_stage);
    if (!e) {
      remaining_fb = true;
      launch_fallback(xq_s, xs_s, mc, W_rm, S_blk32, N, K, y_s, st);
      m0 += mc;
      continue;
    }
    cublaslt_swizzle_sfa_rows(xs_s, ctx->sfa_stage, mc, K, st);
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t stt = g_api.p_matmul(g_api.handle, e->desc, &alpha, W_rm, e->layA, xq_s, e->layB, &beta, y_s,
                                        e->layC, y_s, e->layC, &e->algo, ctx->workspace, e->workspace, st);
    if (stt != kCublasSuccess) {
      destroy_shape_entry(g_api, *e);
      e->broken = true;
      cudaGetLastError();
      remaining_fb = true;
      launch_fallback(xq_s, xs_s, mc, W_rm, S_blk32, N, K, y_s, st);
    }
    m0 += mc;
  }
}

void cublaslt_fp8_prewarm(int max_M, int max_K, cudaStream_t st) {
  if (!cublaslt_fp8_available()) return;
  if (max_M < 16 || max_K < 1) return;
  if (stream_capturing(st)) return;
  max_K = ((max_K + 127) / 128) * 128;
  std::lock_guard<std::mutex> lk(g_mu);
  if (!g_api.ok) return;
  StreamCtx* ctx = get_ctx(st);
  if (!ensure_workspace(ctx)) return;
  if (!ensure_staging(ctx, max_M, max_K) || !ctx->sfa_stage) return;

  const char* te = std::getenv("DSGB10_PF_CUBLASLT_TUNE");
  bool tune = te && *te && std::atoi(te) != 0;
  static const int kShapes[6][2] = {{1280, 5120},  {512, 5120},  {32768, 1280},
                                    {5120, 8192},  {5120, 2304}, {6400, 6144}};
  const int row_split = resolve_row_split();
  int m_list[3];
  int n_m = 0;
  auto add_m = [&](int m) {
    if (m < 16 || m > max_M || n_m >= 3) return;
    for (int i = 0; i < n_m; ++i)
      if (m_list[i] == m) return;
    m_list[n_m++] = m;
  };
  if (row_split == 0 || row_split >= 4096) {
    add_m(1024);
    add_m(2048);
    add_m(row_split ? std::min(max_M, row_split) : max_M);
  } else {
    add_m(std::min(max_M, 1024));
    add_m(std::min(max_M, row_split));
  }

  size_t max_xq = 0, max_sfa = 0, max_w = 0, max_swz = 0, max_y = 0;
  bool any = false;
  for (int si = 0; si < 6; ++si) {
    const int N = kShapes[si][0], K = kShapes[si][1];
    if (K > max_K) continue;
    for (int mi = 0; mi < n_m; ++mi) {
      const int M = m_list[mi];
      any = true;
      max_xq = std::max(max_xq, (size_t)M * (size_t)K);
      max_sfa = std::max(max_sfa, cublaslt_scale_swz_bytes(M, K));
      max_w = std::max(max_w, (size_t)N * (size_t)K);
      max_swz = std::max(max_swz, cublaslt_scale_swz_bytes(N, K));
      max_y = std::max(max_y, (size_t)M * (size_t)N * 2u);
    }
  }

  TuneBufs tb;
  bool tb_ok = any;
  if (tb_ok) {
    if (max_xq && cudaMalloc(&tb.xq, max_xq) != cudaSuccess) tb_ok = false;
    if (tb_ok && max_sfa && cudaMalloc(&tb.sfa, max_sfa) != cudaSuccess) tb_ok = false;
    if (tb_ok && max_w && cudaMalloc(&tb.w, max_w) != cudaSuccess) tb_ok = false;
    if (tb_ok && max_swz && cudaMalloc(&tb.swz, max_swz) != cudaSuccess) tb_ok = false;
    if (tb_ok && max_y && cudaMalloc(&tb.y, max_y) != cudaSuccess) tb_ok = false;
    if (!tb_ok) {
      cudaGetLastError();
      if (tb.xq) cudaFree(tb.xq);
      if (tb.sfa) cudaFree(tb.sfa);
      if (tb.w) cudaFree(tb.w);
      if (tb.swz) cudaFree(tb.swz);
      if (tb.y) cudaFree(tb.y);
      tb = TuneBufs{};
    }
  }
  if (tb_ok) {
    if (cudaMemsetAsync(tb.xq, 0x38, max_xq, st) != cudaSuccess ||
        cudaMemsetAsync(tb.sfa, 0x7F, max_sfa, st) != cudaSuccess ||
        cudaMemsetAsync(tb.w, 0x38, max_w, st) != cudaSuccess ||
        cudaMemsetAsync(tb.swz, 0x7F, max_swz, st) != cudaSuccess ||
        cudaMemsetAsync(tb.y, 0x00, max_y, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
      cudaGetLastError();
      tb_ok = false;
    }
  }
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  if (tune && tb_ok) {
    if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
      cudaGetLastError();
      tb_ok = false;
      if (ev0) cudaEventDestroy(ev0);
      if (ev1) cudaEventDestroy(ev1);
      ev0 = ev1 = nullptr;
    }
  }

  const void* as = tb_ok ? (const void*)tb.swz : (const void*)ctx->sfa_stage;
  const void* bs = tb_ok ? (const void*)tb.sfa : (const void*)ctx->sfa_stage;
  for (int si = 0; si < 6; ++si) {
    const int N = kShapes[si][0], K = kShapes[si][1];
    if (K > max_K) continue;
    for (int mi = 0; mi < n_m; ++mi) {
      const int M = m_list[mi];
      prewarm_shape(ctx, M, N, K, as, bs, tune && tb_ok, tb_ok ? &tb : nullptr, ev0, ev1);
    }
  }

  if (tune) {
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
  }
  if (tb.xq || tb.sfa || tb.w || tb.swz || tb.y) {
    cudaStreamSynchronize(st);
    cudaGetLastError();
    if (tb.xq) cudaFree(tb.xq);
    if (tb.sfa) cudaFree(tb.sfa);
    if (tb.w) cudaFree(tb.w);
    if (tb.swz) cudaFree(tb.swz);
    if (tb.y) cudaFree(tb.y);
  }
}

}  // namespace dsk
