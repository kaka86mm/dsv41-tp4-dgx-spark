#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace dsk {

// Returns true if libcublasLt.so.13 is loaded and initialized (and DSGB10_PF_CUBLASLT != 0).
bool cublaslt_fp8_available();
// Returns cublasLtGetVersion() (0 if unavailable).
size_t cublaslt_fp8_version();

// Exact inverse of dsk::tile_fp8 (L1 8x64 tile layout -> row-major [N, K] uint8).
// N % 8 == 0, K % 64 == 0.
void untile_fp8_l1_to_rm(const uint8_t* src_l1, uint8_t* dst_rm, int N, int K, cudaStream_t st);

// Byte size of 128x4 swizzled UE8M0 scale buffer for matrix of [rows, K] (K % 32 == 0).
size_t cublaslt_scale_swz_bytes(int rows, int K);

// Swizzle block-32x32 weight scale [N/32, K/32] -> cuBLASLt 128x4 scale tiles (replicates each [nb, kb] across 32 rows).
void cublaslt_swizzle_sfb_blk32(const uint8_t* src_blk32, uint8_t* dst_swz, int N, int K, cudaStream_t st);

// Swizzle row-major activation scale [M, K/32] -> cuBLASLt 128x4 scale tiles (pads rows to 128 and k_blks to 4 with 0x7F).
void cublaslt_swizzle_sfa_rows(const uint8_t* src_rows, uint8_t* dst_swz, int M, int K, cudaStream_t st);

// Pre-allocate internal stream workspace (16 MiB) + activation swizzle staging for up to max_M x max_K,
// and optionally warm heuristic cache for a list of (M, N, K) shapes. Safe to call at prefill_alloc().
void cublaslt_fp8_prewarm(int max_M, int max_K, cudaStream_t st);

// Row-major MXFP8 GEMM: Y[M, N] (bf16) = (XQ * XS)[M, K] * (W_rm * S_blk32)^T.
// - W_rm is row-major [N, K] e4m3 (from untile_fp8_l1_to_rm).
// - S_swz is pre-swizzled 128x4 weight scales (from cublaslt_swizzle_sfb_blk32).
// - S_blk32 is original [N/32, K/32] block scales (used ONLY by exact row-major fallback kernel when M is tiny or cuBLASLt declines).
// - Supports optional row-splitting via DSGB10_PF_CUBLASLT_ROWSPLIT (default 2048; 0 disables splitting) to keep L2 hot on GB10!
// - Enforces non-split-K (SPLITK_NUM == 1) when selecting heuristics for deterministic 0-ULP accumulation.
// - Must handle ANY M >= 1 (even odd M like 1, 7, 17, 127, 3791, 4096) without crashing!
void gemm_fp8_rm_cublaslt(const uint8_t* xq, const uint8_t* xs, int M,
                          const uint8_t* W_rm, const uint8_t* S_swz, const uint8_t* S_blk32,
                          int N, int K, __nv_bfloat16* y, cudaStream_t st);

}  // namespace dsk
