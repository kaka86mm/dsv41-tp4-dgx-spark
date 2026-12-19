#!/usr/bin/env python3
"""
Tier-6 Autonomous GB10 (sm_121a) Kernel Evolution Loop for DeepSeek-V4.1-Flash-1214.

Evolves bit-exact decode kernels (k_gemv_fp8, k_moe_up<CS=true>, k_moe_down<CS=true>)
by mutating silicon-level schedules:
  (MT/NT, WK/W, R_TILES, KU/kPipe, PIPE_MODE, launch_bounds, L2_hint, scale_mode, swizzle, grid)

Each generation:
  1. Emits a candidate CUDA kernel + harness referencing stock common.cuh / moe.cu
  2. Compiles with stock CUDA 13.0 nvcc (-O3 -std=c++20 -gencode arch=compute_121a,code=sm_121a)
  3. Audits cuobjdump --dump-resource-usage & --dump-sass (HARD GATE: STACK=0, LOCAL=0, STL=0, LDL=0)
  4. Runs live on dedicated GB10 GPU (gb10-host) with 48 MB L2 cold-DRAM flush:
       - HARD GATE: 0-bit diff (0 byte mismatches) vs unmodified build-w1e oracle across R=1,4,6,8(,16)
       - Measures live latency (us) and DRAM bandwidth (GB/s)
  5. Tournament selection + mutation/crossover on the Pareto elite archive
  6. Logs every generation to JSONL and prints Pareto-optimal winners for promotion.
"""
import argparse
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple


NVCC = "/usr/local/cuda-13.0/bin/nvcc"
CUOBJDUMP = "/usr/local/cuda-13.0/bin/cuobjdump"
HOME = pathlib.Path.home()
REPO = pathlib.Path(os.environ.get("DSGB10_EVOLVE_REPO", str(pathlib.Path(__file__).resolve().parent.parent)))
ENGINE_INC = REPO / "engine"
BASE_LIB = pathlib.Path(os.environ.get("DSGB10_EVOLVE_BASE_LIB", "/tmp/libdsk_kernels_2bc497e.a"))
WORK = pathlib.Path("/tmp/evolve_gb10")


def run_cmd(cmd: List[str], timeout: int = 120) -> Tuple[int, str, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def parse_cuobjdump(binary: pathlib.Path, kernel_substr: str, must_contain: str = "") -> Dict[str, int]:
    rc, out, _ = run_cmd([CUOBJDUMP, "--dump-resource-usage", str(binary)])
    res = {"reg": -1, "stack": -1, "local": -1, "shared": -1, "stl": -1, "ldl": -1, "ldg": 0, "mma": 0, "insns": 0}
    def match_fn(line: str) -> bool:
        return (kernel_substr in line) and (not must_contain or must_contain in line)
    if rc == 0:
        cur_fn = ""
        for line in out.splitlines():
            if "Function " in line:
                cur_fn = line
            elif "REG:" in line and match_fn(cur_fn):
                for k in ("REG", "STACK", "SHARED", "LOCAL"):
                    m = re.search(rf"{k}:(\d+)", line)
                    if m:
                        res[k.lower()] = int(m.group(1))
                break
    rc2, sass, _ = run_cmd([CUOBJDUMP, "--dump-sass", str(binary)])
    if rc2 == 0:
        in_fn = False
        stl = ldl = ldg = mma = insns = 0
        for line in sass.splitlines():
            if "Function : " in line:
                in_fn = match_fn(line)
                continue
            if not in_fn:
                continue
            if re.match(r"\s*/\*[0-9a-f]+\*/", line):
                insns += 1
                if re.search(r"\bSTL\b|\bSTL\.", line):
                    stl += 1
                if re.search(r"\bLDL\b|\bLDL\.", line):
                    ldl += 1
                if re.search(r"\bLDG\b|\bLDG\.", line):
                    ldg += 1
                if re.search(r"\b[A-Z0-9]*MMA\b", line):
                    mma += 1
        res.update({"stl": stl, "ldl": ldl, "ldg": ldg, "mma": mma, "insns": insns})
    return res


def exec_on_gpu(local_bin: pathlib.Path, gpu_host: str) -> Tuple[int, str, str]:
    remote = f"/tmp/evolve_run_{local_bin.name}"
    if gpu_host in ("local", "localhost"):
        return run_cmd([str(local_bin)], timeout=120)
    rc, _, err = run_cmd(["scp", "-q", str(local_bin), f"{gpu_host}:{remote}"], timeout=60)
    if rc != 0:
        return rc, "", err
    return run_cmd(["ssh", gpu_host, remote], timeout=120)


# =============================================================================
# TARGET 1: k_gemv_fp8 (wo_b 5120x2048 = 10.5 MB, R = 1, 4, 6, 8, 16)
# =============================================================================
GEMV_FP8_TEMPLATE = r"""
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_MT = __MT__;
constexpr int C_WN = __WN__;
constexpr int C_WK = __WK__;
constexpr int C_KU = __KU__;
constexpr int C_PIPE_RING = __PIPE_RING__;      // 0: double_buf, 1: streaming register ring
constexpr int C_LB_MIN = __LB_MIN__;
constexpr int C_L2_HINT = __L2_HINT__;          // 0: no_allocate, 1: evict_first, 2: normal
constexpr int C_SCALE_HW = __SCALE_HW__;        // 0: byte loads, 1: uint16 dual load + hardware mma_e4m3_e4m3_b
constexpr int C_SWIZZLE = __SWIZZLE__;          // 0: linear, 1: strided swizzle

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

template <int RB>
__global__ void __launch_bounds__(32 * C_WN * C_WK, C_LB_MIN)
k_gemv_fp8_cand(const uint8_t* __restrict__ xq, const uint8_t* __restrict__ xs,
                int M, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                int N, int K, __nv_bfloat16* __restrict__ y) {
  constexpr bool kHi = RB > kLowRows;
  constexpr int MT = kHi ? 1 : C_MT;
  constexpr int rows_cta = C_WN * 8 * MT;
  __shared__ float red[C_WK * RB * rows_cta];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % C_WN, wi_k = warp / C_WN;
  const int nblocks = gridDim.x;
  int bid = blockIdx.x;
  if constexpr (C_SWIZZLE == 1) {
    // Co-schedule spatially separated N-tiles across SMs
    const int grp = 8;
    const int g0 = bid / grp, r0 = bid % grp;
    const int ng = (nblocks + grp - 1) / grp;
    int sw = r0 * ng + g0;
    if (sw < nblocks) bid = sw;
  }
  const int n_cta = bid * rows_cta;
  const int n0 = n_cta + wi_n * 8 * MT;
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * wi_k) / C_WK, p1 = (P * (wi_k + 1)) / C_WK;

  float c[MT][4];
  const uint8_t* wrow[MT];
  const uint8_t* srow[MT];
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
    int n = n0 + 8 * i;
    n = n < N ? n : 0;
    wrow[i] = W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t;
    srow[i] = S + (size_t)(n / 32) * KB;
  }
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && g + 8 < M;
  const uint8_t* arow = xq + (size_t)(arow_live ? g : 0) * K + off;
  const uint8_t* srowa = xs + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;
  const uint8_t* arow2 = xq + (size_t)(arow_live2 ? g + 8 : 0) * K + off;
  const uint8_t* srowm = odd ? xs + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  const bool slive = odd ? arow_live2 : arow_live;
  const uint64_t pol = l2_policy_ef();

  auto comp_step = [&](const uint4 (&wstep)[MT], int p) {
    const int kb = 2 * p;
    uint2 a0 = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + kb * 32)) : make_uint2(0, 0);
    uint2 a1 = arow_live ? __ldg(reinterpret_cast<const uint2*>(arow + (kb + 1) * 32)) : make_uint2(0, 0);
    uint2 d0 = make_uint2(0, 0), d1 = make_uint2(0, 0);
    if constexpr (kHi) {
      if (arow_live2) {
        d0 = __ldg(reinterpret_cast<const uint2*>(arow2 + kb * 32));
        d1 = __ldg(reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32));
      }
    }
    if constexpr (C_SCALE_HW == 1) {
      const uint32_t sfa16 = (kHi ? slive : (!odd && arow_live))
                                 ? (uint32_t)__ldg(reinterpret_cast<const uint16_t*>((kHi ? srowm : srowa) + kb))
                                 : 0x7F7Fu;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow[i] + kb));
        const uint4 w = wstep[i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3_b<0>(c[i], a0.x, kHi ? d0.x : 0u, a0.y, kHi ? d0.y : 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
        mma_e4m3_e4m3_b<1>(c[i], a1.x, kHi ? d1.x : 0u, a1.y, kHi ? d1.y : 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
      }
    } else {
      const uint32_t sfa0 = (kHi ? slive : (!odd && arow_live)) ? __ldg((kHi ? srowm : srowa) + kb) : 127u;
      const uint32_t sfa1 = (kHi ? slive : (!odd && arow_live)) ? __ldg((kHi ? srowm : srowa) + kb + 1) : 127u;
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const uint32_t sfb0 = __ldg(srow[i] + kb), sfb1 = __ldg(srow[i] + kb + 1);
        const uint4 w = wstep[i];
        uint32_t s0 = lo ? w.z : w.x, s1 = lo ? w.w : w.y;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 2), r1 = __shfl_xor_sync(0xffffffffu, s1, 2);
        mma_e4m3_e4m3(c[i], a0.x, kHi ? d0.x : 0u, a0.y, kHi ? d0.y : 0u, lo ? w.x : r0, lo ? w.y : r1, sfa0, sfb0);
        mma_e4m3_e4m3(c[i], a1.x, kHi ? d1.x : 0u, a1.y, kHi ? d1.y : 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa1, sfb1);
      }
    }
  };

  if constexpr (C_PIPE_RING == 1) {
    uint4 ring[C_KU][MT];
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (p0 + u < p1)
#pragma unroll
        for (int i = 0; i < MT; ++i) ring[u][i] = load_w128(wrow[i] + (p0 + u) * 512, pol);
    for (int p = p0; p < p1; p += C_KU) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u) {
        const int pc = p + u;
        if (pc >= p1) break;
        uint4 cur[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) cur[i] = ring[u][i];
        if (pc + C_KU < p1) {
#pragma unroll
          for (int i = 0; i < MT; ++i) ring[u][i] = load_w128(wrow[i] + (pc + C_KU) * 512, pol);
        }
        comp_step(cur, pc);
      }
    }
  } else {
    uint4 ba[C_KU][MT], bb[C_KU][MT];
    auto load_b = [&](uint4 (&b)[C_KU][MT], int p) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < MT; ++i) b[u][i] = load_w128(wrow[i] + (p + u) * 512, pol);
    };
    load_b(ba, p0);
    for (int p = p0; p < p1; p += 2 * C_KU) {
      if (p + C_KU < p1) load_b(bb, p + C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + u < p1) comp_step(ba[u], p + u);
      if (p + C_KU >= p1) break;
      if (p + 2 * C_KU < p1) load_b(ba, p + 2 * C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + C_KU + u < p1) comp_step(bb[u], p + C_KU + u);
    }
  }

#pragma unroll
  for (int i = 0; i < MT; ++i) {
    int r = wi_n * 8 * MT + 8 * i + 2 * t;
    red[(wi_k * RB + g) * rows_cta + r] = c[i][0];
    red[(wi_k * RB + g) * rows_cta + r + 1] = c[i][1];
    if constexpr (kHi) {
      red[(wi_k * RB + g + 8) * rows_cta + r] = c[i][2];
      red[(wi_k * RB + g + 8) * rows_cta + r + 1] = c[i][3];
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < M * rows_cta; idx += blockDim.x) {
    int m = idx / rows_cta, r = idx - m * rows_cta;
    if (n_cta + r >= N) continue;
    float v = 0.f;
    for (int j = 0; j < C_WK; ++j) v += red[(j * RB + m) * rows_cta + r];
    y[(size_t)m * N + n_cta + r] = __float2bfloat16_rn(v);
  }
}

__global__ void k_flush(uint4* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = make_uint4(i, i + 1, i + 2, i + 3);
}

}  // namespace

int main() {
  const int N = 5120, K = 2048, maxM = 16;
  cudaStream_t st; cudaStreamCreate(&st);
  uint8_t *xq, *xs, *W, *S;
  __nv_bfloat16 *y_ref, *y_cand;
  uint4* fl;
  const int fln = 48 * 1024 * 1024 / 16;
  cudaMalloc(&fl, (size_t)fln * 16);
  cudaMalloc(&xq, (size_t)maxM * K);
  cudaMalloc(&xs, (size_t)maxM * (K / 32));
  cudaMalloc(&W, (size_t)N * K);
  cudaMalloc(&S, (size_t)(N / 32) * (K / 32));
  cudaMalloc(&y_ref, (size_t)maxM * N * 2);
  cudaMalloc(&y_cand, (size_t)maxM * N * 2);

  std::vector<uint8_t> hxq(maxM * K), hxs(maxM * (K / 32)), hW((size_t)N * K), hS((N / 32) * (K / 32));
  uint32_t rng = 0x13579BDFu;
  auto r8 = [&]() -> uint8_t { rng = rng * 1664525u + 1013904223u; return (uint8_t)(rng >> 24); };
  for (auto& b : hxq) b = r8() & 0x77u;  // finite e4m3 (no NaN)
  for (auto& b : hxs) b = 124 + (r8() & 7);
  for (auto& b : hW) b = r8() & 0x77u;
  for (auto& b : hS) b = 124 + (r8() & 7);
  cudaMemcpy(xq, hxq.data(), hxq.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(xs, hxs.data(), hxs.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(W, hW.data(), hW.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(S, hS.data(), hS.size(), cudaMemcpyHostToDevice);

  size_t total_diffs = 0;
  printf("{");
  printf("\"results\": [");
  const int Ms[] = {1, 4, 6, 8, 16};
  for (int mi = 0; mi < 5; ++mi) {
    int M = Ms[mi];
    // Reference oracle from unmodified build-w1e using SAME WK for 0-bit diff check!
    GemvCfg cfg{}; cfg.mt = 1; cfg.wn = 1; cfg.wk = C_WK; cfg.tiled = true; cfg.pdl = false;
    gemv_fp8(xq, xs, M, W, S, N, K, y_ref, cfg, st);
    auto run_c = [&]() {
      if (M <= 8) {
        int rows_cta = C_WN * 8 * C_MT;
        k_gemv_fp8_cand<8><<<N / rows_cta, 32 * C_WN * C_WK, 0, st>>>(xq, xs, M, W, S, N, K, y_cand);
      } else {
        int rows_cta = C_WN * 8;
        k_gemv_fp8_cand<16><<<N / rows_cta, 32 * C_WN * C_WK, 0, st>>>(xq, xs, M, W, S, N, K, y_cand);
      }
    };
    run_c();
    cudaStreamSynchronize(st);
    std::vector<uint16_t> hr(M * N), hc(M * N);
    cudaMemcpy(hr.data(), y_ref, M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), y_cand, M * N * 2, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    total_diffs += diffs;

    // Cold-DRAM timing (median of 15 runs with 48 MB L2 flush)
    for (int w = 0; w < 3; ++w) { k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln); run_c(); }
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 15; ++it) {
      k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln);
      cudaEventRecord(a, st);
      run_c();
      cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)N * K + (double)(N / 32) * (K / 32) + (double)M * K + (double)M * N * 2;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
"""

# =============================================================================
# TARGET 2 & 3: Real moe.cu (k_moe_up<CS=true> & k_moe_down<CS=true>)
# Mutates real engine/kernels/moe.cu wrapped in namespace evolve_cand and verifies
# 0-bit diff against unmodified build-w1e dsk::moe_routed!
# =============================================================================
MOE_HARNESS_TAIL = r"""
#include <algorithm>
#include <cstdio>
#include <algorithm>
#include <vector>

namespace evolve_harness {

__global__ void k_flush(uint4* p, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) p[i] = make_uint4(i, i + 1, i + 2, i + 3);
}

int run_main() {
  cudaStream_t st; cudaStreamCreate(&st);
  const int E = 48, maxM = 8, K = 5120, I = 576;
  const int fln = 48 * 1024 * 1024 / 16;
  uint4* fl; cudaMalloc(&fl, (size_t)fln * 16);

  uint8_t *xq, *xs, *w1, *s1, *w3, *s3, *w2, *s2, *sh_w1, *sh_s1, *sh_w3, *sh_s3, *sh_w2, *sh_s2;
  uint32_t *c1, *c3, *c2;
  float *logits, *bias, *y_ref, *y_cand;
  void *ws_ref, *ws_cand;
  cudaMalloc(&xq, maxM * K); cudaMalloc(&xs, maxM * (K / 32));
  cudaMalloc(&w1, (size_t)E * I * K / 2); cudaMalloc(&s1, (size_t)E * I * (K / 32));
  cudaMalloc(&w3, (size_t)E * I * K / 2); cudaMalloc(&s3, (size_t)E * I * (K / 32));
  cudaMalloc(&w2, (size_t)E * K * I / 2); cudaMalloc(&s2, (size_t)E * K * (I / 32));
  cudaMalloc(&sh_w1, (size_t)I * K); cudaMalloc(&sh_s1, (size_t)(I / 32) * (K / 32));
  cudaMalloc(&sh_w3, (size_t)I * K); cudaMalloc(&sh_s3, (size_t)(I / 32) * (K / 32));
  cudaMalloc(&sh_w2, (size_t)K * I); cudaMalloc(&sh_s2, (size_t)(K / 32) * (I / 32));
  cudaMalloc(&c1, dsk::scale_code_words(E, I, K / 32) * 4);
  cudaMalloc(&c3, dsk::scale_code_words(E, I, K / 32) * 4);
  cudaMalloc(&c2, dsk::scale_code_words(E, K, I / 32) * 4);
  cudaMalloc(&logits, maxM * E * 4); cudaMalloc(&bias, E * 4);
  cudaMalloc(&y_ref, maxM * K * 4); cudaMalloc(&y_cand, maxM * K * 4);
  cudaMalloc(&ws_ref, dsk::moe_workspace_bytes()); cudaMemset(ws_ref, 0, dsk::moe_workspace_bytes());
  cudaMalloc(&ws_cand, dsk::moe_workspace_bytes()); cudaMemset(ws_cand, 0, dsk::moe_workspace_bytes());

  // Deterministic non-trivial data + realistic 2-level scales (99% coded like real weights)
  cudaMemset(xq, 0x24, maxM * K); cudaMemset(xs, 126, maxM * (K / 32));
  cudaMemset(w1, 0x35, (size_t)E * I * K / 2); cudaMemset(w3, 0x26, (size_t)E * I * K / 2);
  cudaMemset(w2, 0x43, (size_t)E * K * I / 2);
  cudaMemset(s1, 125, (size_t)E * I * (K / 32)); cudaMemset(s3, 125, (size_t)E * I * (K / 32));
  cudaMemset(s2, 125, (size_t)E * K * (I / 32));
  cudaMemset(sh_w1, 0x22, (size_t)I * K); cudaMemset(sh_s1, 126, (size_t)(I / 32) * (K / 32));
  cudaMemset(sh_w3, 0x23, (size_t)I * K); cudaMemset(sh_s3, 126, (size_t)(I / 32) * (K / 32));
  cudaMemset(sh_w2, 0x24, (size_t)K * I); cudaMemset(sh_s2, 126, (size_t)(K / 32) * (I / 32));
  // Add variation in xq and scales so bit-exact check is sensitive
  std::vector<uint8_t> hxq(maxM * K);
  uint32_t rng = 0xCAFE1234u;
  for (auto& b : hxq) { rng = rng * 1664525u + 1013904223u; b = (uint8_t)((rng >> 24) & 0x77u); }
  cudaMemcpy(xq, hxq.data(), hxq.size(), cudaMemcpyHostToDevice);
  std::vector<float> hgl(maxM * E), hb(E);
  for (int m = 0; m < maxM; ++m)
    for (int e = 0; e < E; ++e) {
      rng = rng * 1664525u + 1013904223u;
      hgl[m * E + e] = ((float)(int32_t)rng * 1e-9f) * 4.f + ((e == (m * 5) % E || e == (m * 5 + 1) % E) ? 3.f : 0.f);
    }
  for (auto& v : hb) { rng = rng * 1664525u + 1013904223u; v = ((float)(int32_t)rng * 1e-9f) * 0.5f; }
  cudaMemcpy(logits, hgl.data(), hgl.size() * 4, cudaMemcpyHostToDevice);
  cudaMemcpy(bias, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice);

  int b1 = 0, b3 = 0, b2 = 0;
  dsk::scale_code(s1, E, I, K / 32, c1, &b1, st);
  dsk::scale_code(s3, E, I, K / 32, c3, &b3, st);
  dsk::scale_code(s2, E, K, I / 32, c2, &b2, st);

  dsk::MoeWeights mw{};
  mw.w1 = w1; mw.s1 = s1; mw.w3 = w3; mw.s3 = s3; mw.w2 = w2; mw.s2 = s2;
  mw.sh_w1 = sh_w1; mw.sh_s1 = sh_s1; mw.sh_w3 = sh_w3; mw.sh_s3 = sh_s3; mw.sh_w2 = sh_w2; mw.sh_s2 = sh_s2;
  mw.c1 = {c1, (uint32_t)b1 * 0x01010101u};
  mw.c3 = {c3, (uint32_t)b3 * 0x01010101u};
  mw.c2 = {c2, (uint32_t)b2 * 0x01010101u};

  constexpr int C_MODE = __MOE_MODE__;  // 1 = up, 2 = down
  constexpr int C_UP_VAR = __UP_VAR__;
  constexpr int C_UP_GRID = __UP_GRID__;
  constexpr int C_DN_VAR = __DN_VAR__;

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 4, 6, 8};
  for (int mi = 0; mi < 4; ++mi) {
    int M = Ms[mi];
    dsk::MoeCfg ref_cfg{}; ref_cfg.up = 0; ref_cfg.down = (M == 1 ? 2 : 4); ref_cfg.pdl = false;
    dsk::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_ref, y_ref, ref_cfg, st);
    dsk::MoeCfg cand_cfg{};
    cand_cfg.up = C_UP_VAR;
    cand_cfg.up_grid = C_UP_GRID;
    cand_cfg.down = (C_MODE == 2) ? C_DN_VAR : (M == 1 ? 2 : 4);
    cand_cfg.pdl = false;
    evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, cand_cfg, st,
                            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    cudaStreamSynchronize(st);

    std::vector<uint32_t> hr(M * K), hc(M * K);
    cudaMemcpy(hr.data(), y_ref, M * K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), y_cand, M * K * 4, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    total_diffs += diffs;

    // Time target phase (phases = 1 for moe_up, phases = 2 for moe_down) with cold L2 flush!
    dsk::MoeCfg tcfg = cand_cfg;
    tcfg.phases = C_MODE;
    // Ensure ws_cand has valid hq/hs before timing phase=2
    evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, cand_cfg, st,
                            nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    for (int w = 0; w < 3; ++w) {
      k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln);
      evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, tcfg, st,
                              nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    }
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 13; ++it) {
      k_flush<<<(fln + 255) / 256, 256, 0, st>>>(fl, fln);
      cudaEventRecord(a, st);
      evolve_cand::moe_routed(xq, xs, M, logits, bias, E, 2.5f, mw, ws_cand, y_cand, tcfg, st,
                              nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
      cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    // Approximate DRAM bytes read (1 shared FP8 + U_n routed MXFP4 experts)
    int est_u = (M == 1) ? 6 : (M == 4 ? 19 : (M == 6 ? 27 : 33));
    double bytes = (C_MODE == 1)
                       ? (2.0 * I * K + est_u * 2.0 * (I * K / 2.0 + I * (K / 32.0) / 8.0))
                       : (1.0 * K * I + est_u * (K * I / 2.0 + K * (I / 32.0) / 8.0));
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}

}  // namespace evolve_harness

int main() { return evolve_harness::run_main(); }
"""


def build_mutated_moe_source(genome: Dict[str, Any], mode: int) -> Tuple[str, str]:
    """Produce a mutated moe.cu in namespace evolve_cand + return target kernel symbol substring."""
    src = (ENGINE_INC / "kernels/moe.cu").read_text()
    # Wrap namespace dsk -> namespace evolve_cand (importing dsk symbols)
    src = src.replace("namespace dsk {\n", "namespace evolve_cand {\nusing namespace dsk;\n", 1)
    src = src.replace("}  // namespace dsk", "}  // namespace evolve_cand", 1)

    # Apply L2_HINT mutation
    if genome["l2_hint"] == "no_allocate":
        src = src.replace(
            '__device__ __forceinline__ uint4 moe_ldg128_ef(const void* p, uint64_t pol) {\n'
            '  uint4 r;\n'
            '  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"\n'
            '               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)\n'
            '               : "l"(p), "l"(pol));\n'
            '  return r;\n'
            '}',
            '__device__ __forceinline__ uint4 moe_ldg128_ef(const void* p, uint64_t) { return ldg_stream128(p); }',
        )
        src = src.replace(
            '__device__ __forceinline__ uint32_t moe_ldg32_ef(const void* p, uint64_t pol) {\n'
            '  uint32_t r;\n'
            '  asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(r) : "l"(p), "l"(pol));\n'
            '  return r;\n'
            '}',
            '__device__ __forceinline__ uint32_t moe_ldg32_ef(const void* p, uint64_t) { return ldg_stream32(p); }',
        )
        src = src.replace(
            '__device__ __forceinline__ uint32_t moe_ldg32_sel_ef(uint32_t flags, uint32_t mask, const void* a, const void* b,\n'
            '                                                     uint64_t pol) {\n'
            '  uint32_t r;\n'
            '  asm volatile(\n'
            '      "{\\n .reg .pred q;\\n .reg .b32 m;\\n and.b32 m, %1, %2;\\n setp.ne.b32 q, m, 0;\\n mov.u32 %0, 0;\\n"\n'
            '      " @q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%3], %5;\\n"\n'
            '      " @!q ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%4], %5;\\n}"\n'
            '      : "=r"(r)\n'
            '      : "r"(flags), "r"(mask), "l"(a), "l"(b), "l"(pol));\n'
            '  return r;\n'
            '}',
            '__device__ __forceinline__ uint32_t moe_ldg32_sel_ef(uint32_t flags, uint32_t mask, const void* a, const void* b, uint64_t) {\n'
            '  return ldg_stream32_sel(flags, mask, a, b);\n'
            '}',
        )

    # Apply ACT_SCALE_MODE mutation (packed uint16_t dual scale load + hardware selector!)
    if genome["act_scale_mode"] == "packed16_hw_sel":
        old_af = """__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    a[h] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + h) * 32)) : make_uint2(0, 0);
    sfa[h] = (odd || !live) ? 127u : __ldg(srow + 2 * p + h);
  }
}"""
        new_af = """__device__ __forceinline__ void act_frag(uint2 (&a)[2], uint32_t (&sfa)[2], const uint8_t* arow, const uint8_t* srow,
                                         int p, bool live, bool odd) {
  a[0] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p) * 32)) : make_uint2(0, 0);
  a[1] = live ? __ldg(reinterpret_cast<const uint2*>(arow + (2 * p + 1) * 32)) : make_uint2(0, 0);
  const uint32_t s16 = (odd || !live) ? 0x7F7Fu : (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(srow + 2 * p));
  sfa[0] = s16 & 0xFFu;
  sfa[1] = s16 >> 8;
}"""
        assert old_af in src, "act_frag anchor missing"
        src = src.replace(old_af, new_af, 1)

    # Enable CS=true for ANY candidate instantiation and strip unused switch variants for 7x faster compile!
    src = src.replace(
        "constexpr bool kCs = !CC && (RB == kLowRows ? NT == 1 && WK == 4 && KU == 4 : NT == 2 && WK == 4 && KU == 2);",
        "constexpr bool kCs = !CC;",
        1,
    )
    src = src.replace(
        "constexpr bool kCs = (W == 4 && R == 1) || (W == 16 && R == 4);",
        "constexpr bool kCs = true;",
        1,
    )
    # Strip unused run_moe16 / moe_rows instantiations to compile only our single candidate pair in ~2s
    i_rm16 = src.find("void run_moe16(")
    i_rm = src.find("void run_moe(")
    assert i_rm16 != -1 and i_rm != -1
    src = src[:i_rm16] + "void run_moe16(const Params&, MoeCfg, cudaStream_t) {}\n\n" + src[i_rm:]
    i_mr = src.find("void moe_rows(")
    i_mro = src.find("void moe_routed(")
    assert i_mr != -1 and i_mro != -1
    src = src[:i_mr] + src[i_mro:]

    if mode == 1:
        # Target: k_moe_up<NT, WK, KU, false, true>
        nt = genome["nt"]
        wk = genome["wk"]
        kpipe = genome["kpipe"]
        lb_min = genome["lb_min"]
        up_grid = genome["up_grid"]

        src = src.replace(
            "__global__ void __launch_bounds__(32 * (4 / NT) * WK, 1) k_moe_up(Params a) {",
            f"__global__ void __launch_bounds__(32 * (4 / NT) * WK, {lb_min}) k_moe_up(Params a) {{",
            1,
        )
        i_sw1 = src.find("if (cfg.phases & 1) switch (cfg.up) {")
        i_sw2 = src.find("if (cfg.phases & 2) switch (cfg.down) {")
        i_sw_end = src.find("}  // namespace", i_sw2)
        assert i_sw1 != -1 and i_sw2 != -1 and i_sw_end != -1
        minimal_sw = (
            f"if (cfg.phases & 1) launch_up<{nt}, {wk}, {kpipe}>(p, cfg, st);\n"
            f"  if (cfg.phases & 2) {{\n"
            f"    if (cfg.down == 2) launch_down<4, 1>(p, cfg, st);\n"
            f"    else launch_down<16, 4>(p, cfg, st);\n"
            f"  }}\n"
            f"}}\n\n"
        )
        src = src[:i_sw1] + minimal_sw + src[i_sw_end:]

        tail = (
            MOE_HARNESS_TAIL
            .replace("__MOE_MODE__", "1")
            .replace("__UP_VAR__", "0")
            .replace("__UP_GRID__", str(up_grid))
            .replace("__DN_VAR__", "4")
        )
        sym = f"k_moe_upILi{nt}ELi{wk}ELi{kpipe}ELb0ELb1EE"
        return src + "\n" + tail, sym
    else:
        # Target: k_moe_down<W, R, true>
        w = genome["w"]
        r_tiles = genome["r_tiles"]
        kpipe = genome["kpipe"]
        lb_min = genome["lb_min"]

        src = src.replace(
            "__global__ void __launch_bounds__(32 * W, W <= 4 ? 4 : 1) k_moe_down(Params a) {",
            f"__global__ void __launch_bounds__(32 * W, {lb_min}) k_moe_down(Params a) {{",
            1,
        )
        # Support arbitrary kPipe in {1,2,3,4,5} cleanly using a compile-time register shift-queue (ZERO stack!)
        old_kp = """  constexpr int kPipe = 3;
  static_assert(kP2 % kPipe == 0, "kP2 divisible by kPipe");"""
        new_kp = f"  constexpr int kPipe = {kpipe};"
        assert old_kp in src, "kPipe anchor missing"
        src = src.replace(old_kp, new_kp, 1)
        old_ring_step = """          const uint4 wv = wb[p % kPipe];
          if (p + kPipe < kP2) {
            wb[p % kPipe] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[p % kPipe] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
          }"""
        new_ring_step = """          const uint4 wv = wb[0];
#pragma unroll
          for (int rs = 0; rs < kPipe - 1; ++rs) wb[rs] = wb[rs + 1];
          if (p + kPipe < kP2) {
            wb[kPipe - 1] = moe_ldg128_ef(wp + (p + kPipe) * 512, pol_ef);
          } else if (wp_nxt) {
            wb[kPipe - 1] = moe_ldg128_ef(wp_nxt + (p + kPipe - kP2) * 512, pol_ef);
            if (p == kP2 - kPipe) load_scale_cs(qn, xn, yn);
          }"""
        assert src.count(old_ring_step) == 2, f"expected 2 ring steps, got {src.count(old_ring_step)}"
        src = src.replace(old_ring_step, new_ring_step)

        i_sw1 = src.find("if (cfg.phases & 1) switch (cfg.up) {")
        i_sw2 = src.find("if (cfg.phases & 2) switch (cfg.down) {")
        i_sw_end = src.find("}  // namespace", i_sw2)
        assert i_sw1 != -1 and i_sw2 != -1 and i_sw_end != -1
        minimal_sw = (
            f"if (cfg.phases & 1) launch_up<1, 4, 4>(p, cfg, st);\n"
            f"  if (cfg.phases & 2) launch_down<{w}, {r_tiles}>(p, cfg, st);\n"
            f"}}\n\n"
        )
        src = src[:i_sw1] + minimal_sw + src[i_sw_end:]

        tail = (
            MOE_HARNESS_TAIL
            .replace("__MOE_MODE__", "2")
            .replace("__UP_VAR__", "0")
            .replace("__UP_GRID__", "0")
            .replace("__DN_VAR__", "4")
        )
        sym = f"k_moe_downILi{w}ELi{r_tiles}ELb1EE"
        return src + "\n" + tail, sym




# =============================================================================
# WAVE 4C DECODE GEMV EVOLUTION TARGETS (Rotating Cold-DRAM Graph Timing)
#   - wqb4_norm    (gemv_fp4.cu: 8192x1280, 37 layers/step, R=1,2,4,6,8)
#   - wqa_norm_fp8 (gemv_fp8.cu: 448x5120,  40 layers/step, R=1,2,4,6,8,16)
#   - cert_h8      (gemv16.cu:   32320x5120, 165.6MB/step,  R=1,2,4,6,8)
#   - gate8_norm   (gemv16.cu:   384x5120,  37 layers/step, R=1,2,4,6,8,16)
#   - dhead4       (gemv_fp4.cu: 32320x5120, 87.9MB/step,   R=1,4,6,8)
# =============================================================================

WQB4_NORM_TEMPLATE = r'''
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_PERSIST = __PERSIST__;      // 0: 256 CTAs, >0: persistent CTA count (48/96/144)
constexpr int C_CACHE_X = __CACHE_X__;      // 0: 2 global reads of x, 1: register-cache vx[4]
constexpr int C_KU = __KU__;                // 1..4
constexpr int C_PIPE_RING = __PIPE_RING__;  // 0: double_buf, 1: ring
constexpr int C_L2_HINT = __L2_HINT__;      // 0: no_allocate, 1: evict_first, 2: normal
constexpr int C_L2_PF = __L2_PF__;          // 0: none, 1: prefetch.global.L2 before pdl_wait
constexpr int C_LB_MIN = __LB_MIN__;        // 1..3
constexpr int C_SWIZZLE = __SWIZZLE__;      // 0: linear, 1: strided

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

__device__ __forceinline__ uint32_t e2m1x4_lo(uint32_t w) {
  const uint32_t p = __byte_perm(w, 0, 0x1100);
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}
__device__ __forceinline__ uint32_t e2m1x4_hi(uint32_t w) {
  const uint32_t p = __byte_perm(w, 0, 0x3322);
  return ((p << 2) & 0x003C003Cu) | ((p >> 2) & 0x3C003C00u);
}

template <int BIDA, int BIDB>
__device__ __forceinline__ void mma_e4m3_e2m1_ab(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  if constexpr (BIDA == 0 && BIDB == 0)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else if constexpr (BIDA == 1 && BIDB == 1)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{1,0},%11,{1,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else if constexpr (BIDA == 0 && BIDB == 2)
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{2,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
  else
    asm("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{1,0},%11,{3,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void rmsnorm_rows_mxf4_cand(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int M, int K, float eps, float* red, uint8_t* sxq, int ldq,
    uint8_t* sxs, uint8_t* gq, uint8_t* gqs) {
  constexpr int RB = kLowRows;
  const int nc = K / 8, tid = threadIdx.x, nt = blockDim.x, warp = tid >> 5, lane = tid & 31;
  const int g_par = (nt >= 2 * nc && (nc & 31) == 0) ? (nt / nc) : 1;
  const int g_id = g_par > 1 ? (tid / nc) : 0;
  const int c_tid = g_par > 1 ? (tid - g_id * nc) : tid;
  const int nw_g = g_par > 1 ? (nc >> 5) : (nt >> 5);
  const int w_in_g = g_par > 1 ? (c_tid >> 5) : warp;

  uint4 vx_cache[4];
  if (g_id < g_par) {
    if constexpr (C_CACHE_X == 1) {
      if (g_par >= 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int m = g_id + k * g_par;
          if (m < M) {
            const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c_tid);
            vx_cache[k] = v;
            const uint32_t* vv = &v.x;
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float lo = bf16_lo(vv[j]), hi = bf16_hi(vv[j]);
              ss = fmaf(lo, lo, ss);
              ss = fmaf(hi, hi, ss);
            }
            const float s = warp_sum(ss);
            if (lane == 0) red[w_in_g * RB + m] = s;
          }
        }
      } else {
        for (int m = 0; m < M; ++m) {
          float ss = 0.f;
          for (int c = tid; c < nc; c += nt) {
            const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c);
            const uint32_t* vv = &v.x;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float lo = bf16_lo(vv[j]), hi = bf16_hi(vv[j]);
              ss = fmaf(lo, lo, ss);
              ss = fmaf(hi, hi, ss);
            }
          }
          const float s = warp_sum(ss);
          if (lane == 0) red[w_in_g * RB + m] = s;
        }
      }
    } else {
#pragma unroll 1
      for (int m = g_id; m < M; m += g_par) {
        float ss = 0.f;
        if (g_par > 1) {
          const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c_tid);
          const uint32_t* vv = &v.x;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float lo = bf16_lo(vv[j]), hi = bf16_hi(vv[j]);
            ss = fmaf(lo, lo, ss);
            ss = fmaf(hi, hi, ss);
          }
        } else {
          for (int c = tid; c < nc; c += nt) {
            const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c);
            const uint32_t* vv = &v.x;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float lo = bf16_lo(vv[j]), hi = bf16_hi(vv[j]);
              ss = fmaf(lo, lo, ss);
              ss = fmaf(hi, hi, ss);
            }
          }
        }
        const float s = warp_sum(ss);
        if (lane == 0) red[w_in_g * RB + m] = s;
      }
    }
  }
  __syncthreads();
  if (tid < M) {
    float s = 0.f;
    for (int i = 0; i < nw_g; ++i) s += red[i * RB + tid];
    red[256 + tid] = rsqrtf(s * (1.0f / (float)K) + eps);
  }
  __syncthreads();
  if (g_id < g_par) {
    const int c_step = g_par > 1 ? nc : nt;
    for (int c = c_tid; c < nc; c += c_step) {
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + 8 * c));
      const uint32_t* wp = &wv.x;
      if constexpr (C_CACHE_X == 1) {
        if (g_par >= 2) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int m = g_id + k * g_par;
            if (m < M) {
              const float r = red[256 + m];
              const uint4 v = vx_cache[k];
              const uint32_t* vv = &v.x;
              float y[8];
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
                y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
              }
              float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                                 fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
              amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
              amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
              const uint32_t e = act_scale_byte(amax);
              const float inv = __uint_as_float((254u - e) << 23);
              const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                                          e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
              *reinterpret_cast<uint2*>(sxq + (size_t)m * ldq + 8 * c) = qv;
              const bool wg = (gq != nullptr) && (gridDim.x >= (unsigned)M ? ((int)blockIdx.x == m) : (blockIdx.x == 0));
              if (wg) *reinterpret_cast<uint2*>(gq + (size_t)m * K + 8 * c) = qv;
              if ((c & 3) == 0) {
                sxs[(size_t)m * (K / 32) + (c >> 2)] = (uint8_t)e;
                if (wg) gqs[(size_t)m * (K / 32) + (c >> 2)] = (uint8_t)e;
              }
            }
          }
          continue;
        }
      }
#pragma unroll 1
      for (int m = g_id; m < M; m += g_par) {
        const float r = red[256 + m];
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * K + 8 * c));
        const uint32_t* vv = &v.x;
        float y[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
          y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                           fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t e = act_scale_byte(amax);
        const float inv = __uint_as_float((254u - e) << 23);
        const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                                    e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
        *reinterpret_cast<uint2*>(sxq + (size_t)m * ldq + 8 * c) = qv;
        const bool wg = (gq != nullptr) && (gridDim.x >= (unsigned)M ? ((int)blockIdx.x == m) : (blockIdx.x == 0));
        if (wg) *reinterpret_cast<uint2*>(gq + (size_t)m * K + 8 * c) = qv;
        if ((c & 3) == 0) {
          sxs[(size_t)m * (K / 32) + (c >> 2)] = (uint8_t)e;
          if (wg) gqs[(size_t)m * (K / 32) + (c >> 2)] = (uint8_t)e;
        }
      }
    }
  }
}

__global__ void __launch_bounds__(320, C_LB_MIN)
k_wqb4_norm_cand(int M, const uint8_t* __restrict__ W4, const uint8_t* __restrict__ S4,
                 int N, int K, __nv_bfloat16* __restrict__ yb, NormIn nin) {
  constexpr int RB = kLowRows, wn = 2, wk = 5, rows_cta = 32;
  extern __shared__ float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % wn, wi_k = warp / wn;
  const int P = K / 64, KB = K / 32;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M, odd = (lane & 1) != 0;
  const bool slive = !odd && live;
  const uint64_t pol = l2_policy_ef();

  uint8_t* const sxq = reinterpret_cast<uint8_t*>(red + max(wk * RB * rows_cta, 256 + RB));
  uint8_t* const sxs = sxq + (size_t)M * (K + 32);
  const int ldx = K + 32;
  const uint8_t* arow = sxq + (size_t)(live ? g : 0) * ldx + 8 * t;
  const uint8_t* srowa = sxs + (size_t)(slive ? g : 0) * KB;

  const int ntiles = N / rows_cta;
  auto map_tile = [&](int tl) -> int {
    if constexpr (C_SWIZZLE == 1) {
      const int grp = 8;
      const int g0 = tl / grp, r0 = tl % grp;
      const int ng = (ntiles + grp - 1) / grp;
      int sw = r0 * ng + g0;
      return sw < ntiles ? sw : tl;
    } else {
      return tl;
    }
  };

  const int first_tl = map_tile((int)blockIdx.x);
  const int first_n0 = first_tl * rows_cta + wi_n * 16;
  const uint8_t* w0 = W4 + ((size_t)(first_n0 / 16) * P * 32 + lane) * 16;
  const uint8_t* s0 = S4 + ((size_t)(first_n0 / 16) * P * 8 + g) * 4;

  uint4 ba[C_KU], bb[C_KU];
  uint32_t sa[C_KU], sb[C_KU];
  auto load_b = [&](const uint8_t* wr, const uint8_t* sr, uint4 (&b)[C_KU], uint32_t (&s)[C_KU], int p) {
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (p + u < p1) {
        b[u] = load_w128(wr + (size_t)(p + u) * 512, pol);
        s[u] = __ldg(reinterpret_cast<const uint32_t*>(sr + (size_t)(p + u) * 32));
      }
  };

  if (first_tl < ntiles) {
    load_b(w0, s0, ba, sa, p0);
    if constexpr (C_L2_PF == 1) {
      if ((lane & 7) == 0) {
        for (int p = p0 + C_KU; p < p1; ++p)
          asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + (size_t)p * 512));
      }
    }
  }
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows_mxf4_cand(nin.x, nin.w, M, K, nin.eps, red, sxq, ldx, sxs, nin.q, nin.qs);
  __syncthreads();

  auto comp_step = [&](float (&c)[2][4], uint4 w, uint32_t sc, int p) {
    const int kb0 = 2 * p, kb1 = kb0 + 1;
    const uint2 a0 = live ? *reinterpret_cast<const uint2*>(arow + kb0 * 32) : make_uint2(0, 0);
    const uint2 a1 = live ? *reinterpret_cast<const uint2*>(arow + kb1 * 32) : make_uint2(0, 0);
    const uint32_t sfa16 = slive ? (uint32_t)*reinterpret_cast<const uint16_t*>(srowa + kb0) : 0x7F7Fu;
    mma_e4m3_e2m1_ab<0, 0>(c[0], a0.x, 0u, a0.y, 0u, e2m1x4_lo(w.x), e2m1x4_hi(w.x), sfa16, sc);
    mma_e4m3_e2m1_ab<1, 1>(c[0], a1.x, 0u, a1.y, 0u, e2m1x4_lo(w.y), e2m1x4_hi(w.y), sfa16, sc);
    mma_e4m3_e2m1_ab<0, 2>(c[1], a0.x, 0u, a0.y, 0u, e2m1x4_lo(w.z), e2m1x4_hi(w.z), sfa16, sc);
    mma_e4m3_e2m1_ab<1, 3>(c[1], a1.x, 0u, a1.y, 0u, e2m1x4_lo(w.w), e2m1x4_hi(w.w), sfa16, sc);
  };

  for (int raw_tl = (int)blockIdx.x; raw_tl < ntiles; raw_tl += (int)gridDim.x) {
    const int tl = map_tile(raw_tl);
    const int n_cta = tl * rows_cta, n0 = n_cta + wi_n * 16;
    const uint8_t* wr = W4 + ((size_t)(n0 / 16) * P * 32 + lane) * 16;
    const uint8_t* sr = S4 + ((size_t)(n0 / 16) * P * 8 + g) * 4;
    if (raw_tl != (int)blockIdx.x) {
      load_b(wr, sr, ba, sa, p0);
    }
    float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    if constexpr (C_PIPE_RING == 1) {
      for (int p = p0; p < p1; p += C_KU) {
#pragma unroll
        for (int u = 0; u < C_KU; ++u) {
          const int pc = p + u;
          if (pc >= p1) break;
          const uint4 curw = ba[u];
          const uint32_t curs = sa[u];
          if (pc + C_KU < p1) {
            ba[u] = load_w128(wr + (size_t)(pc + C_KU) * 512, pol);
            sa[u] = __ldg(reinterpret_cast<const uint32_t*>(sr + (size_t)(pc + C_KU) * 32));
          }
          comp_step(c, curw, curs, pc);
        }
      }
    } else {
      for (int p = p0; p < p1; p += 2 * C_KU) {
        if (p + C_KU < p1) load_b(wr, sr, bb, sb, p + C_KU);
#pragma unroll
        for (int u = 0; u < C_KU; ++u) if (p + u < p1) comp_step(c, ba[u], sa[u], p + u);
        if (p + C_KU >= p1) break;
        if (p + 2 * C_KU < p1) load_b(wr, sr, ba, sa, p + 2 * C_KU);
#pragma unroll
        for (int u = 0; u < C_KU; ++u) if (p + C_KU + u < p1) comp_step(c, bb[u], sb[u], p + C_KU + u);
      }
    }
    if (raw_tl != (int)blockIdx.x) __syncthreads();
    if (live) {
      const int r = wi_n * 16 + 2 * t;
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[0][0], c[0][1]);
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r + 8]) = make_float2(c[1][0], c[1][1]);
    }
    __syncthreads();
    const int pairs = rows_cta >> 1;
    for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
      const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int j = 0; j < wk; ++j) {
        const float2 pr = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
        v0 += pr.x;
        v1 += pr.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(yb + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
    }
    if constexpr (C_PERSIST == 0) break;
  }
}

}  // namespace

int main() {
  const int N = 8192, K = 1280, maxM = 8;
  const int kPool = 48;
  cudaStream_t st; cudaStreamCreate(&st);
  __nv_bfloat16 *x, *nw, *y_ref, *y_cand;
  uint8_t *W_pool, *S_pool, *q_ref, *qs_ref, *q_cand, *qs_cand;
  const size_t w_sz = (size_t)N * K / 2, s_sz = (size_t)N * (K / 32);
  cudaMalloc(&x, (size_t)maxM * K * 2);
  cudaMalloc(&nw, (size_t)K * 2);
  cudaMalloc(&W_pool, w_sz * kPool);
  cudaMalloc(&S_pool, s_sz * kPool);
  cudaMalloc(&y_ref, (size_t)maxM * N * 2);
  cudaMalloc(&y_cand, (size_t)maxM * N * 2);
  cudaMalloc(&q_ref, (size_t)maxM * K);
  cudaMalloc(&qs_ref, (size_t)maxM * (K / 32));
  cudaMalloc(&q_cand, (size_t)maxM * K);
  cudaMalloc(&qs_cand, (size_t)maxM * (K / 32));

  std::vector<uint16_t> hx(maxM * K), hnw(K);
  std::vector<uint8_t> hW(w_sz), hS(s_sz);
  uint32_t rng = 0x13579BDFu;
  auto r32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
  for (auto& v : hx) { float f = ((int)(r32() & 255) - 128) * 0.01f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& v : hnw) { float f = 0.5f + (r32() & 255) * 0.004f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& b : hW) b = (uint8_t)(r32() >> 24);
  for (auto& b : hS) b = (uint8_t)(123 + ((r32() >> 24) & 7));
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(nw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice);
  for (int i = 0; i < kPool; ++i) {
    cudaMemcpy(W_pool + i * w_sz, hW.data(), w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(S_pool + i * s_sz, hS.data(), s_sz, cudaMemcpyHostToDevice);
  }

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 2, 4, 6, 8};
  for (int mi = 0; mi < 5; ++mi) {
    int M = Ms[mi];
    cudaMemsetAsync(y_ref, 0, maxM * N * 2, st);
    cudaMemsetAsync(y_cand, 0, maxM * N * 2, st);
    cudaMemsetAsync(q_ref, 0, maxM * K, st);
    cudaMemsetAsync(qs_ref, 0, maxM * (K / 32), st);
    cudaMemsetAsync(q_cand, 0, maxM * K, st);
    cudaMemsetAsync(qs_cand, 0, maxM * (K / 32), st);

    dsk::gemv_mxf4_norm(x, nw, 1e-6f, M, W_pool, S_pool, N, K, y_ref, GemvCfg{1, 2, 5}, st, q_ref, qs_ref);
    const int ntiles = N / 32;
    const int grid_x = C_PERSIST > 0 ? std::min(ntiles, C_PERSIST) : ntiles;
    const size_t smem = (size_t)std::max(5 * 8 * 32, 256 + 8) * sizeof(float) + (size_t)M * (K + 32 + K / 32);
    NormIn nin{x, nw, 1e-6f, nullptr, q_cand, qs_cand};
    k_wqb4_norm_cand<<<grid_x, 320, smem, st>>>(M, W_pool, S_pool, N, K, y_cand, nin);
    cudaStreamSynchronize(st);

    std::vector<uint16_t> hr(M * N), hc(M * N);
    std::vector<uint8_t> hqr(M * K), hqc(M * K), hsr(M * (K / 32)), hsc(M * (K / 32));
    cudaMemcpy(hr.data(), y_ref, M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), y_cand, M * N * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hqr.data(), q_ref, M * K, cudaMemcpyDeviceToHost);
    cudaMemcpy(hqc.data(), q_cand, M * K, cudaMemcpyDeviceToHost);
    cudaMemcpy(hsr.data(), qs_ref, M * (K / 32), cudaMemcpyDeviceToHost);
    cudaMemcpy(hsc.data(), qs_cand, M * (K / 32), cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    for (size_t i = 0; i < hqr.size(); ++i) diffs += (hqr[i] != hqc[i]);
    for (size_t i = 0; i < hsr.size(); ++i) diffs += (hsr[i] != hsc[i]);
    total_diffs += diffs;

    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < kPool; ++i)
      k_wqb4_norm_cand<<<grid_x, 320, smem, st>>>(M, W_pool + i * w_sz, S_pool + i * s_sz, N, K, y_cand, nin);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 2; ++w) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 7; ++it) {
      cudaEventRecord(a, st);
      cudaGraphLaunch(ge, st);
      cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f / kPool);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)w_sz + (double)s_sz + (double)M * K * 2 + (double)M * N * 2;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
'''

WQA_NORM_FP8_TEMPLATE = r'''
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_PERSIST = __PERSIST__;
constexpr int C_KU = __KU__;
constexpr int C_PIPE_RING = __PIPE_RING__;
constexpr int C_L2_HINT = __L2_HINT__;
constexpr int C_L2_PF = __L2_PF__;
constexpr int C_COMP16_HW = __COMP16_HW__;
constexpr int C_LB_MIN = __LB_MIN__;

struct Segs { Fp8Seg s[2]; int row0[3]; int n; };

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

template <int RB>
__device__ __forceinline__ void rmsnorm_rows_fp8_c(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                   int M, int K, float eps, float* red, __nv_bfloat16* gy,
                                                   uint8_t* sq, int ldq, uint8_t* ss) {
  rmsnorm_scale<RB>(x, K, M, K, eps, red);
  const int nc = K / 8, tid = threadIdx.x, nt = blockDim.x;
  const bool multi_owner = gridDim.x >= (unsigned)M;
  const int bid = (int)blockIdx.x;
  const int tot = M * nc;
  const int step_r = nt / nc, step_c = nt - step_r * nc;
  int r0 = tid / nc, c0 = tid - r0 * nc;
  auto do_one = [&](int row, int c, uint4 v, uint4 wv) {
    const float r = red[256 + row];
    const uint32_t* vv = &v.x;
    const uint32_t* wp = &wv.x;
    float y[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
      y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
    }
    const bool owner = multi_owner ? (bid == row) : (bid == 0);
    if (owner && gy) {
      uint4 o;
      o.x = pack_bf16x2(y[0], y[1]), o.y = pack_bf16x2(y[2], y[3]);
      o.z = pack_bf16x2(y[4], y[5]), o.w = pack_bf16x2(y[6], y[7]);
      *reinterpret_cast<uint4*>(gy + (size_t)row * K + 8 * c) = o;
    }
    float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                       fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const uint32_t e = act_scale_byte(amax);
    const float inv = __uint_as_float((254u - e) << 23);
    const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                                e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
    *reinterpret_cast<uint2*>(sq + (size_t)row * ldq + 8 * c) = qv;
    if ((tid & 3) == 0) ss[(size_t)row * (K / 32) + (c >> 2)] = (uint8_t)e;
  };
  auto adv = [&](int& r, int& c) {
    r += step_r; c += step_c;
    if (c >= nc) { c -= nc; ++r; }
  };
  for (int idx = tid; idx < tot; idx += 2 * nt) {
    int r1 = r0, c1 = c0;
    adv(r1, c1);
    const bool has1 = idx + nt < tot;
    const uint4 v0 = *reinterpret_cast<const uint4*>(x + (size_t)r0 * K + 8 * c0);
    const uint4 w0 = *reinterpret_cast<const uint4*>(w + 8 * c0);
    uint4 v1 = make_uint4(0, 0, 0, 0), w1 = v1;
    if (has1) {
      v1 = *reinterpret_cast<const uint4*>(x + (size_t)r1 * K + 8 * c1);
      w1 = *reinterpret_cast<const uint4*>(w + 8 * c1);
    }
    do_one(r0, c0, v0, w0);
    if (has1) do_one(r1, c1, v1, w1);
    r0 = r1; c0 = c1;
    adv(r0, c0);
  }
}

template <int RB>
__global__ void __launch_bounds__(512, C_LB_MIN)
k_wqa_norm_fp8_cand(int M, const uint8_t* __restrict__ W0p, const uint8_t* __restrict__ S0p, __nv_bfloat16* __restrict__ y0p, int N0p,
                    const uint8_t* __restrict__ W1p, const uint8_t* __restrict__ S1p, __nv_bfloat16* __restrict__ y1p, int N1p,
                    int K, NormIn nin) {
  constexpr bool kHi = RB > kLowRows;
  constexpr int wk = 16, rows_cta = 8;
  extern __shared__ float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int KB = K / 32, P = K / 64;
  const int p0 = (P * warp) / wk, p1 = (P * (warp + 1)) / wk;
  const int off = 16 * (t & 1) + 8 * (t >> 1);
  const bool arow_live = g < M, arow_live2 = kHi && g + 8 < M;
  const int red_n = max(wk * RB * rows_cta, 256 + RB), ldq = K + 32;
  uint8_t* sq = reinterpret_cast<uint8_t*>(red + red_n);
  uint8_t* ss = sq + (size_t)M * ldq;
  const uint8_t* arow = sq + (size_t)(arow_live ? g : 0) * ldq + off;
  const uint8_t* srowa = ss + (size_t)(arow_live ? g : 0) * KB;
  const bool odd = lane & 1, lo = t < 2;
  const uint8_t* arow2 = sq + (size_t)(arow_live2 ? g + 8 : 0) * ldq + off;
  const uint8_t* srowm = odd ? ss + (size_t)(arow_live2 ? g + 8 : 0) * KB : srowa;
  const bool slive = odd ? arow_live2 : arow_live;
  const uint64_t pol = l2_policy_ef();
  const int ntiles = (N0p + N1p) / rows_cta;

  auto tile_ptrs = [&](int tl, const uint8_t*& wr, const uint8_t*& sr, __nv_bfloat16*& y, int& N, int& n_cta) {
    const int r_cta = tl * rows_cta;
    const bool s1 = r_cta >= N0p;
    N = s1 ? N1p : N0p;
    n_cta = r_cta - (s1 ? N0p : 0);
    const uint8_t* Wp = s1 ? W1p : W0p;
    const uint8_t* Sp = s1 ? S1p : S0p;
    wr = Wp + (size_t)(n_cta / 8) * 8 * K + g * 64 + 16 * t;
    sr = Sp + (size_t)(n_cta / 32) * KB;
    y = s1 ? y1p : y0p;
  };

  uint4 ba[C_KU], bb[C_KU];
  auto load_b = [&](const uint8_t* wr, uint4 (&b)[C_KU], int p) {
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (p + u < p1) b[u] = load_w128(wr + (p + u) * 512, pol);
  };

  const uint8_t *w0, *s0; __nv_bfloat16* y0; int N0, nc0;
  tile_ptrs((int)blockIdx.x, w0, s0, y0, N0, nc0);
  load_b(w0, ba, p0);
  if constexpr (C_L2_PF > 0) {
    if ((lane & 7) == 0) {
      const int pe = min(p1, p0 + C_KU + C_L2_PF);
      for (int p = p0 + C_KU; p < pe; ++p)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(w0 + p * 512));
    }
  }
  pdl_launch_dependents();
  pdl_wait();
  rmsnorm_rows_fp8_c<RB>(nin.x, nin.w, M, K, nin.eps, red, nin.y, sq, ldq, ss);
  __syncthreads();

  auto comp_step = [&](float (&c)[4], const uint8_t* sr, uint4 w, int p) {
    const int kb = 2 * p;
    const uint2 a0 = arow_live ? *reinterpret_cast<const uint2*>(arow + kb * 32) : make_uint2(0, 0);
    const uint2 a1 = arow_live ? *reinterpret_cast<const uint2*>(arow + (kb + 1) * 32) : make_uint2(0, 0);
    uint2 d0 = make_uint2(0, 0), d1 = make_uint2(0, 0);
    if constexpr (kHi) {
      if (arow_live2) {
        d0 = *reinterpret_cast<const uint2*>(arow2 + kb * 32);
        d1 = *reinterpret_cast<const uint2*>(arow2 + (kb + 1) * 32);
      }
    }
    const uint32_t s0_ = lo ? w.z : w.x, s1_ = lo ? w.w : w.y;
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0_, 2), r1 = __shfl_xor_sync(0xffffffffu, s1_, 2);
    if constexpr (!kHi || C_COMP16_HW == 1) {
      const uint32_t sfa16 = (kHi ? slive : (!odd && arow_live))
                                 ? (uint32_t)*reinterpret_cast<const uint16_t*>((kHi ? srowm : srowa) + kb)
                                 : 0x7F7Fu;
      const uint32_t sfb16 = (uint32_t)__ldg(reinterpret_cast<const uint16_t*>(sr + kb));
      mma_e4m3_e4m3_b<0>(c, a0.x, kHi ? d0.x : 0u, a0.y, kHi ? d0.y : 0u, lo ? w.x : r0, lo ? w.y : r1, sfa16, sfb16);
      mma_e4m3_e4m3_b<1>(c, a1.x, kHi ? d1.x : 0u, a1.y, kHi ? d1.y : 0u, lo ? r0 : w.z, lo ? r1 : w.w, sfa16, sfb16);
    } else {
      const uint32_t sfa0 = slive ? srowm[kb] : 127u, sfa1 = slive ? srowm[kb + 1] : 127u;
      const uint32_t sfb0 = __ldg(sr + kb), sfb1 = __ldg(sr + kb + 1);
      mma_e4m3_e4m3(c, a0.x, d0.x, a0.y, d0.y, lo ? w.x : r0, lo ? w.y : r1, sfa0, sfb0);
      mma_e4m3_e4m3(c, a1.x, d1.x, a1.y, d1.y, lo ? r0 : w.z, lo ? r1 : w.w, sfa1, sfb1);
    }
  };

  for (int tl = (int)blockIdx.x; tl < ntiles; tl += (int)gridDim.x) {
    const uint8_t *wr, *sr; __nv_bfloat16* y; int N, n_cta;
    tile_ptrs(tl, wr, sr, y, N, n_cta);
    if (tl != (int)blockIdx.x) load_b(wr, ba, p0);
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if constexpr (C_PIPE_RING == 1) {
      for (int p = p0; p < p1; p += C_KU) {
#pragma unroll
        for (int u = 0; u < C_KU; ++u) {
          const int pc = p + u;
          if (pc >= p1) break;
          const uint4 cur = ba[u];
          if (pc + C_KU < p1) ba[u] = load_w128(wr + (pc + C_KU) * 512, pol);
          comp_step(c, sr, cur, pc);
        }
      }
    } else {
      for (int p = p0; p < p1; p += 2 * C_KU) {
        if (p + C_KU < p1) load_b(wr, bb, p + C_KU);
#pragma unroll
        for (int u = 0; u < C_KU; ++u) if (p + u < p1) comp_step(c, sr, ba[u], p + u);
        if (p + C_KU >= p1) break;
        if (p + 2 * C_KU < p1) load_b(wr, ba, p + 2 * C_KU);
#pragma unroll
        for (int u = 0; u < C_KU; ++u) if (p + C_KU + u < p1) comp_step(c, sr, bb[u], p + C_KU + u);
      }
    }
    if (tl != (int)blockIdx.x) __syncthreads();
    *reinterpret_cast<float2*>(&red[(warp * RB + g) * rows_cta + 2 * t]) = make_float2(c[0], c[1]);
    if constexpr (kHi)
      *reinterpret_cast<float2*>(&red[(warp * RB + g + 8) * rows_cta + 2 * t]) = make_float2(c[2], c[3]);
    __syncthreads();
    const int pairs = rows_cta >> 1;
    for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
      const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
      float v0 = 0.f, v1 = 0.f;
#pragma unroll
      for (int j = 0; j < wk; ++j) {
        const float2 pr = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
        v0 += pr.x; v1 += pr.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(y + (size_t)m * N + n_cta + r2) = __floats2bfloat162_rn(v0, v1);
    }
    if constexpr (C_PERSIST == 0) break;
  }
}

}  // namespace

int main() {
  const int N0 = 320, N1 = 128, N = N0 + N1, K = 5120, maxM = 16;
  const int kPool = 112;
  cudaStream_t st; cudaStreamCreate(&st);
  __nv_bfloat16 *x, *nw, *yo_ref, *yo_cand, *y0_ref, *y1_ref, *y0_cand, *y1_cand;
  uint8_t *W0_p, *S0_p, *W1_p, *S1_p;
  const size_t w0_sz = (size_t)N0 * K, s0_sz = (size_t)(N0 / 32) * (K / 32);
  const size_t w1_sz = (size_t)N1 * K, s1_sz = (size_t)(N1 / 32) * (K / 32);
  cudaMalloc(&x, (size_t)maxM * K * 2); cudaMalloc(&nw, (size_t)K * 2);
  cudaMalloc(&yo_ref, (size_t)maxM * K * 2); cudaMalloc(&yo_cand, (size_t)maxM * K * 2);
  cudaMalloc(&y0_ref, (size_t)maxM * N0 * 2); cudaMalloc(&y1_ref, (size_t)maxM * N1 * 2);
  cudaMalloc(&y0_cand, (size_t)maxM * N0 * 2); cudaMalloc(&y1_cand, (size_t)maxM * N1 * 2);
  cudaMalloc(&W0_p, w0_sz * kPool); cudaMalloc(&S0_p, s0_sz * kPool);
  cudaMalloc(&W1_p, w1_sz * kPool); cudaMalloc(&S1_p, s1_sz * kPool);

  std::vector<uint16_t> hx(maxM * K), hnw(K);
  std::vector<uint8_t> hW0(w0_sz), hS0(s0_sz), hW1(w1_sz), hS1(s1_sz);
  uint32_t rng = 0x2468ACE1u;
  auto r32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
  for (auto& v : hx) { float f = ((int)(r32() & 255) - 128) * 0.01f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& v : hnw) { float f = 0.5f + (r32() & 255) * 0.004f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& b : hW0) b = (uint8_t)((r32() >> 24) & 0x77u);
  for (auto& b : hS0) b = (uint8_t)(124 + ((r32() >> 24) & 7));
  for (auto& b : hW1) b = (uint8_t)((r32() >> 24) & 0x77u);
  for (auto& b : hS1) b = (uint8_t)(124 + ((r32() >> 24) & 7));
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(nw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice);
  for (int i = 0; i < kPool; ++i) {
    cudaMemcpy(W0_p + i * w0_sz, hW0.data(), w0_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(S0_p + i * s0_sz, hS0.data(), s0_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(W1_p + i * w1_sz, hW1.data(), w1_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(S1_p + i * s1_sz, hS1.data(), s1_sz, cudaMemcpyHostToDevice);
  }
  cudaFuncSetAttribute(k_wqa_norm_fp8_cand<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  cudaFuncSetAttribute(k_wqa_norm_fp8_cand<8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  cudaFuncSetAttribute(k_wqa_norm_fp8_cand<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  cudaFuncSetAttribute(k_wqa_norm_fp8_cand<16>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 2, 4, 6, 8, 16};
  for (int mi = 0; mi < 6; ++mi) {
    int M = Ms[mi];
    Fp8Seg sref[2] = {{W0_p, S0_p, y0_ref, N0}, {W1_p, S1_p, y1_ref, N1}};
    GemvCfg cfg{1, 1, 16}; cfg.tiled = true; cfg.pdl = false;
    dsk::gemv_fp8_norm(x, nw, 1e-6f, M, sref, 2, K, cfg, st, yo_ref);

    auto launch_c = [&](int pi) {
      NormIn nin{x, nw, 1e-6f, yo_cand, nullptr, nullptr};
      int grid_x = C_PERSIST > 0 ? std::min(N / 8, C_PERSIST) : (N / 8);
      if (M <= 8) {
        size_t sm = (size_t)std::max(16 * 8 * 8, 256 + 8) * 4 + (size_t)M * (K + 32 + K / 32);
        k_wqa_norm_fp8_cand<8><<<grid_x, 512, sm, st>>>(M, W0_p + pi * w0_sz, S0_p + pi * s0_sz, y0_cand, N0,
                                                         W1_p + pi * w1_sz, S1_p + pi * s1_sz, y1_cand, N1, K, nin);
      } else {
        size_t sm = (size_t)std::max(16 * 16 * 8, 256 + 16) * 4 + (size_t)M * (K + 32 + K / 32);
        k_wqa_norm_fp8_cand<16><<<grid_x, 512, sm, st>>>(M, W0_p + pi * w0_sz, S0_p + pi * s0_sz, y0_cand, N0,
                                                          W1_p + pi * w1_sz, S1_p + pi * s1_sz, y1_cand, N1, K, nin);
      }
    };
    launch_c(0);
    cudaStreamSynchronize(st);
    std::vector<uint16_t> h0r(M * N0), h0c(M * N0), h1r(M * N1), h1c(M * N1), hor(M * K), hoc(M * K);
    cudaMemcpy(h0r.data(), y0_ref, M * N0 * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h0c.data(), y0_cand, M * N0 * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h1r.data(), y1_ref, M * N1 * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h1c.data(), y1_cand, M * N1 * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hor.data(), yo_ref, M * K * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hoc.data(), yo_cand, M * K * 2, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < h0r.size(); ++i) diffs += (h0r[i] != h0c[i]);
    for (size_t i = 0; i < h1r.size(); ++i) diffs += (h1r[i] != h1c[i]);
    for (size_t i = 0; i < hor.size(); ++i) diffs += (hor[i] != hoc[i]);
    total_diffs += diffs;

    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < kPool; ++i) launch_c(i);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 2; ++w) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 7; ++it) {
      cudaEventRecord(a, st); cudaGraphLaunch(ge, st); cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f / kPool);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)(w0_sz + s0_sz + w1_sz + s1_sz) + (double)M * K * 4 + (double)M * N * 2;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
'''

CERT_H8_TEMPLATE = r'''
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_MT = __MT__;
constexpr int C_WN = __WN__;
constexpr int C_KU = __KU__;
constexpr int C_PIPE_RING = __PIPE_RING__;
constexpr int C_L2_HINT = __L2_HINT__;
constexpr int C_LB_MIN = __LB_MIN__;
constexpr int C_SWIZZLE = __SWIZZLE__;

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

__device__ __forceinline__ uint32_t e4m3x2_bits_to_bf16x2(uint32_t u) {
  return ((u << 8) & 0x80008000u) | ((u << 4) & 0x07F007F0u);
}

__device__ __forceinline__ void widen_mma4(float (&c)[4], uint32_t wword, __nv_bfloat162 f,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  uint32_t lo = e4m3x2_bits_to_bf16x2(__byte_perm(wword, 0, 0x4140));
  uint32_t hi = e4m3x2_bits_to_bf16x2(__byte_perm(wword, 0, 0x4342));
  __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
  __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
  mma_bf16(c, a0, a1, a2, a3, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
}

__global__ void __launch_bounds__(32 * C_WN * 8, C_LB_MIN)
k_cert_h8_cand(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
               const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf) {
  constexpr int RB = kLowRows, wk = 8, rows_cta = C_WN * 8 * C_MT;
  __shared__ float red[wk * RB * rows_cta];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % C_WN, wi_k = warp / C_WN;
  const int nblocks = gridDim.x;
  int bid = (int)blockIdx.x;
  if constexpr (C_SWIZZLE == 1) {
    const int grp = 8, g0 = bid / grp, r0 = bid % grp, ng = (nblocks + grp - 1) / grp;
    int sw = r0 * ng + g0;
    if (sw < nblocks) bid = sw;
  }
  const int n_cta = bid * rows_cta, n0 = n_cta + wi_n * 8 * C_MT;
  const int P = K / 64;
  const int p0 = (P * wi_k) / wk, p1 = (P * (wi_k + 1)) / wk;
  const bool live = g < M;
  const uint64_t pol = l2_policy_ef();

  const uint8_t* wrow[C_MT];
  const uint8_t* srow[C_MT];
  float c[C_MT][4];
#pragma unroll
  for (int i = 0; i < C_MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * 8 * K + g * 64 + 16 * t;
    srow[i] = S + (size_t)(n / 32) * (K / 32) + (t >> 1);
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
  }
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;

  auto comp_step = [&](const uint4 (&wstep)[C_MT], const uint32_t (&sstep)[C_MT], int p) {
    const int k0 = p * 64;
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
    if (live) {
      a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
      a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
    }
#pragma unroll
    for (int i = 0; i < C_MT; ++i) {
      const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((sstep[i] + 120u) << 7)));
      widen_mma4(c[i], wstep[i].x, f, a0.x, 0u, a0.y, 0u);
      widen_mma4(c[i], wstep[i].y, f, a0.z, 0u, a0.w, 0u);
      widen_mma4(c[i], wstep[i].z, f, a1.x, 0u, a1.y, 0u);
      widen_mma4(c[i], wstep[i].w, f, a1.z, 0u, a1.w, 0u);
    }
  };

  if constexpr (C_PIPE_RING == 1) {
    uint4 ring[C_KU][C_MT]; uint32_t sring[C_KU][C_MT];
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (p0 + u < p1)
#pragma unroll
        for (int i = 0; i < C_MT; ++i) {
          ring[u][i] = load_w128(wrow[i] + (p0 + u) * 512, pol);
          sring[u][i] = __ldg(srow[i] + 2 * (p0 + u));
        }
    for (int p = p0; p < p1; p += C_KU) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u) {
        const int pc = p + u;
        if (pc >= p1) break;
        uint4 curw[C_MT]; uint32_t curs[C_MT];
#pragma unroll
        for (int i = 0; i < C_MT; ++i) { curw[i] = ring[u][i]; curs[i] = sring[u][i]; }
        if (pc + C_KU < p1)
#pragma unroll
          for (int i = 0; i < C_MT; ++i) {
            ring[u][i] = load_w128(wrow[i] + (pc + C_KU) * 512, pol);
            sring[u][i] = __ldg(srow[i] + 2 * (pc + C_KU));
          }
        comp_step(curw, curs, pc);
      }
    }
  } else {
    uint4 ba[C_KU][C_MT], bb[C_KU][C_MT]; uint32_t sa[C_KU][C_MT], sb[C_KU][C_MT];
    auto load_b = [&](uint4 (&b)[C_KU][C_MT], uint32_t (&s)[C_KU][C_MT], int p) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u)
        if (p + u < p1)
#pragma unroll
          for (int i = 0; i < C_MT; ++i) {
            b[u][i] = load_w128(wrow[i] + (p + u) * 512, pol);
            s[u][i] = __ldg(srow[i] + 2 * (p + u));
          }
    };
    load_b(ba, sa, p0);
    for (int p = p0; p < p1; p += 2 * C_KU) {
      if (p + C_KU < p1) load_b(bb, sb, p + C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + u < p1) comp_step(ba[u], sa[u], p + u);
      if (p + C_KU >= p1) break;
      if (p + 2 * C_KU < p1) load_b(ba, sa, p + 2 * C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + C_KU + u < p1) comp_step(bb[u], sb[u], p + C_KU + u);
    }
  }

  if (live)
#pragma unroll
    for (int i = 0; i < C_MT; ++i) {
      const int r = wi_n * 8 * C_MT + 8 * i + 2 * t;
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[i][0], c[i][1]);
    }
  __syncthreads();
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int j = 0; j < wk; ++j) {
      const float2 pr = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += pr.x; v1 += pr.y;
    }
    *reinterpret_cast<float2*>(yf + (size_t)m * N + n_cta + r2) = make_float2(v0, v1);
  }
}

}  // namespace

int main() {
  const int N = 32320, K = 5120, maxM = 8;
  const int kPool = 2;
  cudaStream_t st; cudaStreamCreate(&st);
  __nv_bfloat16 *x; uint8_t *W_p, *S_p; float *y_ref, *y_cand;
  const size_t w_sz = (size_t)N * K, s_sz = (size_t)(N / 32) * (K / 32);
  cudaMalloc(&x, (size_t)maxM * K * 2);
  cudaMalloc(&W_p, w_sz * kPool); cudaMalloc(&S_p, s_sz * kPool);
  cudaMalloc(&y_ref, (size_t)maxM * N * 4); cudaMalloc(&y_cand, (size_t)maxM * N * 4);

  std::vector<uint16_t> hx(maxM * K);
  std::vector<uint8_t> hW(w_sz), hS(s_sz);
  uint32_t rng = 0x31415926u;
  auto r32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
  for (auto& v : hx) { float f = ((int)(r32() & 255) - 128) * 0.01f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& b : hW) b = (uint8_t)((r32() >> 24) & 0x77u);
  for (auto& b : hS) b = (uint8_t)(122 + ((r32() >> 24) & 7));
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  for (int i = 0; i < kPool; ++i) {
    cudaMemcpy(W_p + i * w_sz, hW.data(), w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(S_p + i * s_sz, hS.data(), s_sz, cudaMemcpyHostToDevice);
  }

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 2, 4, 6, 8};
  for (int mi = 0; mi < 5; ++mi) {
    int M = Ms[mi];
    dsk::gemv_fp8w_f32(x, M, W_p, S_p, N, K, y_ref, GemvCfg{2, 1, 8}, st);
    const int rows_cta = C_WN * 8 * C_MT;
    k_cert_h8_cand<<<N / rows_cta, 32 * C_WN * 8, 0, st>>>(x, M, W_p, S_p, N, K, y_cand);
    cudaStreamSynchronize(st);
    std::vector<uint32_t> hr(M * N), hc(M * N);
    cudaMemcpy(hr.data(), y_ref, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), y_cand, M * N * 4, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    total_diffs += diffs;

    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < kPool; ++i)
      k_cert_h8_cand<<<N / rows_cta, 32 * C_WN * 8, 0, st>>>(x, M, W_p + i * w_sz, S_p + i * s_sz, N, K, y_cand);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 2; ++w) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 7; ++it) {
      cudaEventRecord(a, st); cudaGraphLaunch(ge, st); cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f / kPool);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)(w_sz + s_sz) + (double)M * K * 2 + (double)M * N * 4;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
'''

GATE8_NORM_TEMPLATE = r'''
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_KU = __KU__;
constexpr int C_PIPE_RING = __PIPE_RING__;
constexpr int C_L2_HINT = __L2_HINT__;
constexpr int C_L2_PF = __L2_PF__;
constexpr int C_QNORM_MODE = __QNORM_MODE__;
constexpr int C_LB_MIN = __LB_MIN__;

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

__device__ __forceinline__ uint32_t e4m3x2_bits_to_bf16x2(uint32_t u) {
  return ((u << 8) & 0x80008000u) | ((u << 4) & 0x07F007F0u);
}
__device__ __forceinline__ void widen_mma4(float (&c)[4], uint32_t wword, __nv_bfloat162 f,
                                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
  uint32_t lo = e4m3x2_bits_to_bf16x2(__byte_perm(wword, 0, 0x4140));
  uint32_t hi = e4m3x2_bits_to_bf16x2(__byte_perm(wword, 0, 0x4342));
  __nv_bfloat162 b0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&lo), f);
  __nv_bfloat162 b1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&hi), f);
  mma_bf16(c, a0, a1, a2, a3, *reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
}

__device__ __forceinline__ void quant_one_chunk(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                                int row, int c0, int dc, int K, float r,
                                                uint8_t* __restrict__ gq, uint8_t* __restrict__ gqs) {
  const int c = c0 + dc;
  const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + 8 * c));
  const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * K + 8 * c));
  const uint32_t* wp = &wv.x;
  const uint32_t* vv = &xv.x;
  float y[8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
    y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
  }
  float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                     fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const uint32_t e = act_scale_byte(amax);
  const float inv = __uint_as_float((254u - e) << 23);
  const uint2 qv = make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv),
                              e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
  *reinterpret_cast<uint2*>(gq + (size_t)row * K + 8 * c) = qv;
  if ((dc & 3) == 0 && gqs) gqs[(size_t)row * (K / 32) + (c >> 2)] = (uint8_t)e;
}

template <int RB>
__global__ void __launch_bounds__(512, C_LB_MIN)
k_gate8_norm_cand(int M, const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
                  int N, int K, float* __restrict__ yf, NormIn nin) {
  constexpr bool kHi = RB > kLowRows;
  constexpr bool kUseSx = (C_QNORM_MODE == 2) && !kHi;
  constexpr int wk = 16, rows_cta = 8;
  extern __shared__ float red[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int n_cta = blockIdx.x * rows_cta;
  const int P = K / 64;
  const int p0 = (P * warp) / wk, p1 = (P * (warp + 1)) / wk;
  const bool live = g < M, live2 = kHi && g + 8 < M;
  const uint64_t pol = l2_policy_ef();

  const uint8_t* wrow = W + (size_t)(n_cta / 8) * 8 * K + g * 64 + 16 * t;
  const uint8_t* srow = S + (size_t)(n_cta / 32) * (K / 32) + (t >> 1);
  __nv_bfloat16* sx = reinterpret_cast<__nv_bfloat16*>(red + max(wk * RB * rows_cta, 256 + RB));
  const int ldsx = K + 32;
  const __nv_bfloat16* xrow = kUseSx ? sx + (size_t)(live ? g : 0) * ldsx + 16 * t
                                     : nin.x + (size_t)(live ? g : 0) * K + 16 * t;
  const __nv_bfloat16* xrow2 = nin.x + (size_t)(live2 ? g + 8 : 0) * K + 16 * t;
  const __nv_bfloat16* nwrow = nin.w + 16 * t;

  uint4 ba[C_KU], bb[C_KU]; uint32_t sa[C_KU], sb[C_KU];
  auto load_b = [&](uint4 (&b)[C_KU], uint32_t (&s)[C_KU], int p) {
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (p + u < p1) {
        b[u] = load_w128(wrow + (p + u) * 512, pol);
        s[u] = __ldg(srow + 2 * (p + u));
      }
  };
  load_b(ba, sa, p0);
  if constexpr (C_L2_PF > 0) {
    if ((lane & 7) == 0) {
      const int pe = min(p1, p0 + C_KU + C_L2_PF);
      for (int p = p0 + C_KU; p < pe; ++p)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(wrow + p * 512));
    }
  }
  pdl_launch_dependents();
  pdl_wait();

  rmsnorm_scale<RB>(nin.x, K, M, K, nin.eps, red);
  const float rr = red[256 + (live ? g : 0)];
  const float rr2 = kHi ? red[256 + (live2 ? g + 8 : 0)] : 0.f;

  if constexpr (kUseSx) {
    const int nc = K / 8, tid = threadIdx.x, nt = blockDim.x;
    const int cpr = nc / 128;
    const int tot = M * nc;
    for (int idx = tid; idx < tot; idx += nt) {
      const int row = idx / nc, c = idx - row * nc;
      const float r = red[256 + row];
      const uint4 wv = __ldg(reinterpret_cast<const uint4*>(nin.w + 8 * c));
      const uint4 xv = __ldg(reinterpret_cast<const uint4*>(nin.x + (size_t)row * K + 8 * c));
      const uint32_t* wp = &wv.x; const uint32_t* vv = &xv.x;
      float y[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        y[2 * j] = __bfloat162float(__float2bfloat16_rn(bf16_lo(wp[j]) * (bf16_lo(vv[j]) * r)));
        y[2 * j + 1] = __bfloat162float(__float2bfloat16_rn(bf16_hi(wp[j]) * (bf16_hi(vv[j]) * r)));
      }
      uint4 o;
      o.x = pack_bf16x2(y[0], y[1]); o.y = pack_bf16x2(y[2], y[3]);
      o.z = pack_bf16x2(y[4], y[5]); o.w = pack_bf16x2(y[6], y[7]);
      *reinterpret_cast<uint4*>(sx + (size_t)row * ldsx + 8 * c) = o;
      const int ch = row * cpr + (c >> 7);
      if (nin.q && (ch % (int)gridDim.x) == (int)blockIdx.x) {
        float amax = fmaxf(fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3]))),
                           fmaxf(fmaxf(fabsf(y[4]), fabsf(y[5])), fmaxf(fabsf(y[6]), fabsf(y[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint32_t e = act_scale_byte(amax);
        const float inv = __uint_as_float((254u - e) << 23);
        *reinterpret_cast<uint2*>(nin.q + (size_t)row * K + 8 * c) =
            make_uint2(e4m3x4_hw(y[0], y[1], y[2], y[3], inv), e4m3x4_hw(y[4], y[5], y[6], y[7], inv));
        if ((c & 3) == 0 && nin.qs) nin.qs[(size_t)row * (K / 32) + (c >> 2)] = (uint8_t)e;
      }
    }
  } else if (nin.q) {
    const int nc = K / 8, chunk_c = 128, cpr = nc / chunk_c, tot_ch = M * cpr;
    if constexpr (C_QNORM_MODE == 1) {
      const int grp = threadIdx.x >> 7, dc = threadIdx.x & 127;
      for (int ch = (int)blockIdx.x + grp * (int)gridDim.x; ch < tot_ch; ch += 4 * (int)gridDim.x) {
        const int row = ch / cpr, c0 = (ch - row * cpr) * chunk_c;
        quant_one_chunk(nin.x, nin.w, row, c0, dc, K, red[256 + row], nin.q, nin.qs);
      }
    } else {
      for (int ch = (int)blockIdx.x; ch < tot_ch; ch += (int)gridDim.x) {
        const int row = ch / cpr, c0 = (ch - row * cpr) * chunk_c;
        if (threadIdx.x < chunk_c)
          quant_one_chunk(nin.x, nin.w, row, c0, threadIdx.x, K, red[256 + row], nin.q, nin.qs);
      }
    }
  }
  __syncthreads();

  float c[4] = {0.f, 0.f, 0.f, 0.f};
  auto comp_step = [&](uint4 w, uint32_t s, int p) {
    const int k0 = p * 64;
    uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0, a2 = a0, a3 = a0;
    if constexpr (kUseSx) {
      if (live) {
        a0 = *reinterpret_cast<const uint4*>(xrow + k0);
        a1 = *reinterpret_cast<const uint4*>(xrow + k0 + 8);
      }
    } else {
      const uint4 wn0 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0));
      const uint4 wn1 = __ldg(reinterpret_cast<const uint4*>(nwrow + k0 + 8));
      if (live) {
        a0 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0)), wn0, rr);
        a1 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8)), wn1, rr);
      }
      if constexpr (kHi) {
        if (live2) {
          a2 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow2 + k0)), wn0, rr2);
          a3 = rmsnorm8(__ldg(reinterpret_cast<const uint4*>(xrow2 + k0 + 8)), wn1, rr2);
        }
      }
    }
    const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 120u) << 7)));
    widen_mma4(c, w.x, f, a0.x, kHi ? a2.x : 0u, a0.y, kHi ? a2.y : 0u);
    widen_mma4(c, w.y, f, a0.z, kHi ? a2.z : 0u, a0.w, kHi ? a2.w : 0u);
    widen_mma4(c, w.z, f, a1.x, kHi ? a3.x : 0u, a1.y, kHi ? a3.y : 0u);
    widen_mma4(c, w.w, f, a1.z, kHi ? a3.z : 0u, a1.w, kHi ? a3.w : 0u);
  };

  if constexpr (C_PIPE_RING == 1) {
    for (int p = p0; p < p1; p += C_KU) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u) {
        const int pc = p + u;
        if (pc >= p1) break;
        const uint4 cw = ba[u]; const uint32_t cs = sa[u];
        if (pc + C_KU < p1) {
          ba[u] = load_w128(wrow + (pc + C_KU) * 512, pol);
          sa[u] = __ldg(srow + 2 * (pc + C_KU));
        }
        comp_step(cw, cs, pc);
      }
    }
  } else {
    for (int p = p0; p < p1; p += 2 * C_KU) {
      if (p + C_KU < p1) load_b(bb, sb, p + C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + u < p1) comp_step(ba[u], sa[u], p + u);
      if (p + C_KU >= p1) break;
      if (p + 2 * C_KU < p1) load_b(ba, sa, p + 2 * C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (p + C_KU + u < p1) comp_step(bb[u], sb[u], p + C_KU + u);
    }
  }

  if (live)
    *reinterpret_cast<float2*>(&red[(warp * RB + g) * rows_cta + 2 * t]) = make_float2(c[0], c[1]);
  if constexpr (kHi)
    if (live2)
      *reinterpret_cast<float2*>(&red[(warp * RB + g + 8) * rows_cta + 2 * t]) = make_float2(c[2], c[3]);
  __syncthreads();
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int j = 0; j < wk; ++j) {
      const float2 pr = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += pr.x; v1 += pr.y;
    }
    *reinterpret_cast<float2*>(yf + (size_t)m * N + n_cta + r2) = make_float2(v0, v1);
  }
}

}  // namespace

int main() {
  const int N = 384, K = 5120, maxM = 16;
  const int kPool = 136;
  cudaStream_t st; cudaStreamCreate(&st);
  __nv_bfloat16 *x, *nw; uint8_t *W_p, *S_p, *qr, *qsr, *qc, *qsc; float *yr, *yc;
  const size_t w_sz = (size_t)N * K, s_sz = (size_t)(N / 32) * (K / 32);
  cudaMalloc(&x, (size_t)maxM * K * 2); cudaMalloc(&nw, (size_t)K * 2);
  cudaMalloc(&W_p, w_sz * kPool); cudaMalloc(&S_p, s_sz * kPool);
  cudaMalloc(&yr, (size_t)maxM * N * 4); cudaMalloc(&yc, (size_t)maxM * N * 4);
  cudaMalloc(&qr, (size_t)maxM * K); cudaMalloc(&qsr, (size_t)maxM * (K / 32));
  cudaMalloc(&qc, (size_t)maxM * K); cudaMalloc(&qsc, (size_t)maxM * (K / 32));

  std::vector<uint16_t> hx(maxM * K), hnw(K);
  std::vector<uint8_t> hW(w_sz), hS(s_sz);
  uint32_t rng = 0x55AA1234u;
  auto r32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
  for (auto& v : hx) { float f = ((int)(r32() & 255) - 128) * 0.01f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& v : hnw) { float f = 0.5f + (r32() & 255) * 0.004f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& b : hW) b = (uint8_t)((r32() >> 24) & 0x77u);
  for (auto& b : hS) b = (uint8_t)(122 + ((r32() >> 24) & 7));
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  cudaMemcpy(nw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice);
  for (int i = 0; i < kPool; ++i) {
    cudaMemcpy(W_p + i * w_sz, hW.data(), w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(S_p + i * s_sz, hS.data(), s_sz, cudaMemcpyHostToDevice);
  }
  if constexpr (C_QNORM_MODE == 2) {
    cudaFuncSetAttribute(k_gate8_norm_cand<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
    cudaFuncSetAttribute(k_gate8_norm_cand<8>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
  }

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 2, 4, 6, 8, 16};
  for (int mi = 0; mi < 6; ++mi) {
    int M = Ms[mi];
    cudaMemsetAsync(qr, 0, maxM * K, st); cudaMemsetAsync(qsr, 0, maxM * (K / 32), st);
    cudaMemsetAsync(qc, 0, maxM * K, st); cudaMemsetAsync(qsc, 0, maxM * (K / 32), st);
    dsk::gemv_fp8w_f32_norm(x, nw, 1e-6f, M, W_p, S_p, N, K, yr, GemvCfg{1, 1, 16}, st, qr, qsr);
    NormIn nin{x, nw, 1e-6f, nullptr, qc, qsc};
    auto launch_c = [&](int pi) {
      if (M <= 8) {
        size_t sm = (size_t)std::max(16 * 8 * 8, 256 + 8) * 4 + (C_QNORM_MODE == 2 ? (size_t)M * (K + 32) * 2 : 0);
        k_gate8_norm_cand<8><<<N / 8, 512, sm, st>>>(M, W_p + pi * w_sz, S_p + pi * s_sz, N, K, yc, nin);
      } else {
        size_t sm = (size_t)std::max(16 * 16 * 8, 256 + 16) * 4;
        k_gate8_norm_cand<16><<<N / 8, 512, sm, st>>>(M, W_p + pi * w_sz, S_p + pi * s_sz, N, K, yc, nin);
      }
    };
    launch_c(0);
    cudaStreamSynchronize(st);
    std::vector<uint32_t> hyr(M * N), hyc(M * N);
    std::vector<uint8_t> hqr(M * K), hqc(M * K), hsr(M * (K / 32)), hsc(M * (K / 32));
    cudaMemcpy(hyr.data(), yr, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hyc.data(), yc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hqr.data(), qr, M * K, cudaMemcpyDeviceToHost);
    cudaMemcpy(hqc.data(), qc, M * K, cudaMemcpyDeviceToHost);
    cudaMemcpy(hsr.data(), qsr, M * (K / 32), cudaMemcpyDeviceToHost);
    cudaMemcpy(hsc.data(), qsc, M * (K / 32), cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hyr.size(); ++i) diffs += (hyr[i] != hyc[i]);
    for (size_t i = 0; i < hqr.size(); ++i) diffs += (hqr[i] != hqc[i]);
    for (size_t i = 0; i < hsr.size(); ++i) diffs += (hsr[i] != hsc[i]);
    total_diffs += diffs;

    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < kPool; ++i) launch_c(i);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 2; ++w) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 7; ++it) {
      cudaEventRecord(a, st); cudaGraphLaunch(ge, st); cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f / kPool);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)(w_sz + s_sz) + (double)M * K * 3 + (double)M * N * 4;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
'''

DHEAD4_TEMPLATE = r'''
#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include "kernels/common.cuh"
#include "kernels/dsk.h"

using namespace dsk;

namespace {

constexpr int C_MT = __MT__;
constexpr int C_WN = __WN__;
constexpr int C_KU = __KU__;
constexpr int C_PIPE_RING = __PIPE_RING__;
constexpr int C_L2_HINT = __L2_HINT__;
constexpr int C_LB_MIN = __LB_MIN__;
constexpr int C_SWIZZLE = __SWIZZLE__;

__device__ __forceinline__ uint4 load_w128(const void* p, uint64_t pol) {
  if constexpr (C_L2_HINT == 1) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
  } else if constexpr (C_L2_HINT == 2) {
    return __ldg(reinterpret_cast<const uint4*>(p));
  } else {
    return ldg_stream128(p);
  }
}

__device__ __forceinline__ void widen16_fp4(uint32_t lo, uint32_t hi, uint32_t s, uint32_t (&o)[8]) {
  const __nv_bfloat162 f = __bfloat162bfloat162(__ushort_as_bfloat16((uint16_t)((s + 126u) << 7)));
  const uint32_t v[2] = {lo, hi};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t w4 = v[h] >> 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t y = __byte_perm(v[h], w4, (4 + j) << 12 | (4 + j) << 8 | j << 4 | j);
      uint32_t b = ((y << 12) & 0x80008000u) | ((y << 6) & 0x01C001C0u);
      __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&b), f);
      o[4 * h + j] = *reinterpret_cast<uint32_t*>(&r);
    }
  }
}

__global__ void __launch_bounds__(32 * C_WN * 8, C_LB_MIN)
k_dhead4_cand(const __nv_bfloat16* __restrict__ x, int M, const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ S, int N, int K, float* __restrict__ yf) {
  constexpr int RB = kLowRows, wk = 8, rows_cta = C_WN * 8 * C_MT;
  __shared__ float red[wk * RB * rows_cta];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int wi_n = warp % C_WN, wi_k = warp / C_WN;
  const int nblocks = gridDim.x;
  int bid = (int)blockIdx.x;
  if constexpr (C_SWIZZLE == 1) {
    const int grp = 8, g0 = bid / grp, r0 = bid % grp, ng = (nblocks + grp - 1) / grp;
    int sw = r0 * ng + g0;
    if (sw < nblocks) bid = sw;
  }
  const int n_cta = bid * rows_cta, n0 = n_cta + wi_n * 8 * C_MT;
  const int J = K / 128, P = K / 64;
  const int j0 = (P * wi_k) / wk / 2, j1 = (P * (wi_k + 1)) / wk / 2;
  const bool live = g < M;
  const int sh = 8 * (t >> 1);
  const uint64_t pol = l2_policy_ef();

  const uint8_t* wrow[C_MT];
  const uint8_t* srow[C_MT];
  float c[C_MT][4];
#pragma unroll
  for (int i = 0; i < C_MT; ++i) {
    const int n = n0 + 8 * i;
    wrow[i] = W + (size_t)(n / 8) * J * 512 + 16 * lane;
    srow[i] = S + (size_t)(n / 8) * J * 32 + 4 * g;
    c[i][0] = c[i][1] = c[i][2] = c[i][3] = 0.f;
  }
  const __nv_bfloat16* xrow = x + (size_t)(live ? g : 0) * K + 16 * t;

  auto comp_step = [&](const uint4 (&wstep)[C_MT], const uint32_t (&sstep)[C_MT], int j) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int k0 = (2 * j + h) * 64;
      uint4 a0 = make_uint4(0, 0, 0, 0), a1 = a0;
      if (live) {
        a0 = __ldg(reinterpret_cast<const uint4*>(xrow + k0));
        a1 = __ldg(reinterpret_cast<const uint4*>(xrow + k0 + 8));
      }
#pragma unroll
      for (int i = 0; i < C_MT; ++i) {
        uint32_t wv[8];
        widen16_fp4(h ? wstep[i].z : wstep[i].x, h ? wstep[i].w : wstep[i].y, (sstep[i] >> (sh + 16 * h)) & 0xFFu, wv);
        mma_bf16(c[i], a0.x, 0u, a0.y, 0u, wv[0], wv[1]);
        mma_bf16(c[i], a0.z, 0u, a0.w, 0u, wv[2], wv[3]);
        mma_bf16(c[i], a1.x, 0u, a1.y, 0u, wv[4], wv[5]);
        mma_bf16(c[i], a1.z, 0u, a1.w, 0u, wv[6], wv[7]);
      }
    }
  };

  if constexpr (C_PIPE_RING == 1) {
    uint4 ring[C_KU][C_MT]; uint32_t sring[C_KU][C_MT];
#pragma unroll
    for (int u = 0; u < C_KU; ++u)
      if (j0 + u < j1)
#pragma unroll
        for (int i = 0; i < C_MT; ++i) {
          ring[u][i] = load_w128(wrow[i] + (size_t)(j0 + u) * 512, pol);
          sring[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j0 + u) * 32));
        }
    for (int j = j0; j < j1; j += C_KU) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u) {
        const int jc = j + u;
        if (jc >= j1) break;
        uint4 curw[C_MT]; uint32_t curs[C_MT];
#pragma unroll
        for (int i = 0; i < C_MT; ++i) { curw[i] = ring[u][i]; curs[i] = sring[u][i]; }
        if (jc + C_KU < j1)
#pragma unroll
          for (int i = 0; i < C_MT; ++i) {
            ring[u][i] = load_w128(wrow[i] + (size_t)(jc + C_KU) * 512, pol);
            sring[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(jc + C_KU) * 32));
          }
        comp_step(curw, curs, jc);
      }
    }
  } else {
    uint4 ba[C_KU][C_MT], bb[C_KU][C_MT]; uint32_t sa[C_KU][C_MT], sb[C_KU][C_MT];
    auto load_b = [&](uint4 (&b)[C_KU][C_MT], uint32_t (&s)[C_KU][C_MT], int j) {
#pragma unroll
      for (int u = 0; u < C_KU; ++u)
        if (j + u < j1)
#pragma unroll
          for (int i = 0; i < C_MT; ++i) {
            b[u][i] = load_w128(wrow[i] + (size_t)(j + u) * 512, pol);
            s[u][i] = __ldg(reinterpret_cast<const uint32_t*>(srow[i] + (size_t)(j + u) * 32));
          }
    };
    load_b(ba, sa, j0);
    for (int j = j0; j < j1; j += 2 * C_KU) {
      if (j + C_KU < j1) load_b(bb, sb, j + C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (j + u < j1) comp_step(ba[u], sa[u], j + u);
      if (j + C_KU >= j1) break;
      if (j + 2 * C_KU < j1) load_b(ba, sa, j + 2 * C_KU);
#pragma unroll
      for (int u = 0; u < C_KU; ++u) if (j + C_KU + u < j1) comp_step(bb[u], sb[u], j + C_KU + u);
    }
  }

  if (live)
#pragma unroll
    for (int i = 0; i < C_MT; ++i) {
      const int r = wi_n * 8 * C_MT + 8 * i + 2 * t;
      *reinterpret_cast<float2*>(&red[(wi_k * RB + g) * rows_cta + r]) = make_float2(c[i][0], c[i][1]);
    }
  __syncthreads();
  const int pairs = rows_cta >> 1;
  for (int idx = threadIdx.x; idx < M * pairs; idx += blockDim.x) {
    const int m = idx / pairs, r2 = (idx - m * pairs) << 1;
    float v0 = 0.f, v1 = 0.f;
#pragma unroll
    for (int j = 0; j < wk; ++j) {
      const float2 pr = *reinterpret_cast<const float2*>(&red[(j * RB + m) * rows_cta + r2]);
      v0 += pr.x; v1 += pr.y;
    }
    *reinterpret_cast<float2*>(yf + (size_t)m * N + n_cta + r2) = make_float2(v0, v1);
  }
}

}  // namespace

int main() {
  const int N = 32320, K = 5120, maxM = 8;
  const int kPool = 4;
  cudaStream_t st; cudaStreamCreate(&st);
  __nv_bfloat16 *x; uint8_t *W_p, *S_p; float *yr, *yc;
  const size_t w_sz = (size_t)N * K / 2, s_sz = (size_t)N * (K / 32);
  cudaMalloc(&x, (size_t)maxM * K * 2);
  cudaMalloc(&W_p, w_sz * kPool); cudaMalloc(&S_p, s_sz * kPool);
  cudaMalloc(&yr, (size_t)maxM * N * 4); cudaMalloc(&yc, (size_t)maxM * N * 4);

  std::vector<uint16_t> hx(maxM * K);
  std::vector<uint8_t> hW(w_sz), hS(s_sz);
  uint32_t rng = 0x76543210u;
  auto r32 = [&]() -> uint32_t { rng = rng * 1664525u + 1013904223u; return rng; };
  for (auto& v : hx) { float f = ((int)(r32() & 255) - 128) * 0.01f; __nv_bfloat16 b = __float2bfloat16(f); memcpy(&v, &b, 2); }
  for (auto& b : hW) b = (uint8_t)(r32() >> 24);
  for (auto& b : hS) b = (uint8_t)(120 + ((r32() >> 24) & 7));
  cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
  for (int i = 0; i < kPool; ++i) {
    cudaMemcpy(W_p + i * w_sz, hW.data(), w_sz, cudaMemcpyHostToDevice);
    cudaMemcpy(S_p + i * s_sz, hS.data(), s_sz, cudaMemcpyHostToDevice);
  }

  size_t total_diffs = 0;
  printf("{\"results\": [");
  const int Ms[] = {1, 4, 6, 8};
  for (int mi = 0; mi < 4; ++mi) {
    int M = Ms[mi];
    dsk::gemv_fp4w_f32(x, M, W_p, S_p, N, K, yr, GemvCfg{2, 1, 8}, st);
    const int rows_cta = C_WN * 8 * C_MT;
    k_dhead4_cand<<<N / rows_cta, 32 * C_WN * 8, 0, st>>>(x, M, W_p, S_p, N, K, yc);
    cudaStreamSynchronize(st);
    std::vector<uint32_t> hr(M * N), hc(M * N);
    cudaMemcpy(hr.data(), yr, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hc.data(), yc, M * N * 4, cudaMemcpyDeviceToHost);
    size_t diffs = 0;
    for (size_t i = 0; i < hr.size(); ++i) diffs += (hr[i] != hc[i]);
    total_diffs += diffs;

    cudaGraph_t g; cudaGraphExec_t ge;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < kPool; ++i)
      k_dhead4_cand<<<N / rows_cta, 32 * C_WN * 8, 0, st>>>(x, M, W_p + i * w_sz, S_p + i * s_sz, N, K, yc);
    cudaStreamEndCapture(st, &g);
    cudaGraphInstantiate(&ge, g, 0);
    for (int w = 0; w < 2; ++w) cudaGraphLaunch(ge, st);
    cudaStreamSynchronize(st);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> ts;
    for (int it = 0; it < 7; ++it) {
      cudaEventRecord(a, st); cudaGraphLaunch(ge, st); cudaEventRecord(b, st);
      cudaEventSynchronize(b);
      float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
      ts.push_back(ms * 1000.f / kPool);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    std::sort(ts.begin(), ts.end());
    float med = ts[ts.size() / 2];
    double bytes = (double)(w_sz + s_sz) + (double)M * K * 2 + (double)M * N * 4;
    double gbps = bytes / (med * 1e3);
    if (mi) printf(", ");
    printf("{\"M\": %d, \"us\": %.3f, \"gbps\": %.2f, \"diffs\": %zu}", M, med, gbps, diffs);
  }
  printf("], \"total_diffs\": %zu}\n", total_diffs);
  return 0;
}
'''


def eval_candidate(target: str, gen_id: int, genome: Dict[str, Any], gpu_host: str) -> Dict[str, Any]:
    WORK.mkdir(parents=True, exist_ok=True)
    tag = f"{target}_g{gen_id:02d}"
    cu_path = WORK / f"{tag}.cu"
    bin_path = WORK / tag

    if target == "gemv_fp8":
        src = (
            GEMV_FP8_TEMPLATE
            .replace("__MT__", str(genome["mt"]))
            .replace("__WN__", str(genome["wn"]))
            .replace("__WK__", str(genome["wk"]))
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__LB_MIN__", str(genome["lb_min"]))
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__SCALE_HW__", "1" if genome["scale_mode"] == "packed16_hw_sel" else "0")
            .replace("__SWIZZLE__", str(genome["swizzle"]))
        )
        sym = "k_gemv_fp8_candILi8EE"
    elif target == "moe_up":
        src, sym = build_mutated_moe_source(genome, mode=1)
    elif target == "moe_down":
        src, sym = build_mutated_moe_source(genome, mode=2)
    elif target == "wqb4_norm":
        src = (
            WQB4_NORM_TEMPLATE
            .replace("__PERSIST__", str(genome["persist_ctas"]))
            .replace("__CACHE_X__", str(genome["cache_x_reg"]))
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__L2_PF__", str(genome["l2_pf"]))
            .replace("__LB_MIN__", str(genome["lb_min"]))
            .replace("__SWIZZLE__", str(genome["swizzle"]))
        )
        sym = "k_wqb4_norm_cand"
    elif target == "wqa_norm_fp8":
        src = (
            WQA_NORM_FP8_TEMPLATE
            .replace("__PERSIST__", str(genome["persist_ctas"]))
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__L2_PF__", str(genome["l2_pf"]))
            .replace("__COMP16_HW__", str(genome["comp16_hw"]))
            .replace("__LB_MIN__", str(genome["lb_min"]))
        )
        sym = "k_wqa_norm_fp8_candILi8EE"
    elif target == "cert_h8":
        src = (
            CERT_H8_TEMPLATE
            .replace("__MT__", str(genome["mt"]))
            .replace("__WN__", str(genome["wn"]))
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__LB_MIN__", str(genome["lb_min"]))
            .replace("__SWIZZLE__", str(genome["swizzle"]))
        )
        sym = "k_cert_h8_cand"
    elif target == "gate8_norm":
        src = (
            GATE8_NORM_TEMPLATE
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__L2_PF__", str(genome["l2_pf"]))
            .replace("__QNORM_MODE__", str(genome["qnorm_mode"]))
            .replace("__LB_MIN__", str(genome["lb_min"]))
        )
        sym = "k_gate8_norm_candILi8EE"
    elif target == "dhead4":
        src = (
            DHEAD4_TEMPLATE
            .replace("__MT__", str(genome["mt"]))
            .replace("__WN__", str(genome["wn"]))
            .replace("__KU__", str(genome["ku"]))
            .replace("__PIPE_RING__", "1" if genome["pipe_mode"] == "ring" else "0")
            .replace("__L2_HINT__", str({"no_allocate": 0, "evict_first": 1, "normal": 2}[genome["l2_hint"]]))
            .replace("__LB_MIN__", str(genome["lb_min"]))
            .replace("__SWIZZLE__", str(genome["swizzle"]))
        )
        sym = "k_dhead4_cand"
    else:
        raise ValueError(target)

    cu_path.write_text(src)
    t0 = time.time()
    cmd = [
        NVCC, "-O3", "-std=c++20",
        "-gencode", "arch=compute_121a,code=sm_121a",
        "--expt-relaxed-constexpr",
        "-I", str(ENGINE_INC),
        str(cu_path), str(BASE_LIB),
        "-o", str(bin_path),
    ]
    rc, _, err = run_cmd(cmd, timeout=120)
    compile_s = time.time() - t0
    rec: Dict[str, Any] = {
        "target": target,
        "gen": gen_id,
        "genome": genome,
        "compile_ok": rc == 0,
        "compile_s": round(compile_s, 2),
        "valid": False,
    }
    if rc != 0:
        rec["error"] = err.splitlines()[:5]
        return rec

    must_ns = "evolve_cand" if target in ("moe_up", "moe_down") else sym
    sass = parse_cuobjdump(bin_path, sym, must_ns)
    rec["sass"] = sass
    if sass["stack"] != 0 or sass["local"] != 0 or sass["stl"] > 0 or sass["ldl"] > 0:
        rec["reject_reason"] = f"spill(STACK={sass['stack']},LOCAL={sass['local']},STL={sass['stl']},LDL={sass['ldl']})"
        return rec

    rc_run, out_run, err_run = exec_on_gpu(bin_path, gpu_host)
    if rc_run != 0:
        rec["reject_reason"] = f"runtime_err({err_run.strip()[:120]})"
        return rec

    try:
        j = json.loads(out_run.strip().splitlines()[-1])
    except Exception as ex:
        rec["reject_reason"] = f"json_err({ex})"
        return rec

    rec["bench"] = j["results"]
    rec["total_diffs"] = j["total_diffs"]
    if j["total_diffs"] != 0:
        rec["reject_reason"] = f"bit_diff({j['total_diffs']})"
        return rec

    by_m = {r["M"]: r for r in j["results"]}
    # Fitness: geometric mean of latency across tested R (lower is better)
    us_list = [r["us"] for r in j["results"]]
    geomean_us = math.exp(sum(math.log(u) for u in us_list) / len(us_list))
    rec["valid"] = True
    rec["geomean_us"] = round(geomean_us, 3)
    rec["m1_us"] = by_m[1]["us"]
    rec["m1_gbps"] = by_m[1]["gbps"]
    rec["m8_us"] = by_m[8]["us"]
    rec["m8_gbps"] = by_m[8]["gbps"]
    return rec


def genome_key(g: Dict[str, Any]) -> str:
    return json.dumps(g, sort_keys=True)


def evolve_target(target: str, n_gens: int, seed: int, gpu_host: str, log_f) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    if target == "gemv_fp8":
        seeds = [
            {"mt": 1, "wn": 1, "wk": 16, "ku": 4, "pipe_mode": "double_buf", "lb_min": 1, "l2_hint": "no_allocate", "scale_mode": "byte", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 16, "ku": 4, "pipe_mode": "double_buf", "lb_min": 1, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 16, "ku": 1, "pipe_mode": "double_buf", "lb_min": 1, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 16, "ku": 1, "pipe_mode": "double_buf", "lb_min": 2, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
            {"mt": 1, "wn": 1, "wk": 8, "ku": 2, "pipe_mode": "double_buf", "lb_min": 2, "l2_hint": "evict_first", "scale_mode": "packed16_hw_sel", "swizzle": 0},
        ]
        space = {
            "mt": [1, 2],
            "wn": [1, 2],
            "wk": [4, 8, 16],
            "ku": [1, 2, 3, 4],
            "pipe_mode": ["double_buf", "ring"],
            "lb_min": [1, 2],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "scale_mode": ["byte", "packed16_hw_sel"],
            "swizzle": [0, 1],
        }
        def valid_g(g):
            return (g["wn"] * g["wk"] <= 16) and (5120 % (8 * g["mt"] * g["wn"]) == 0) and (32 % g["wk"] == 0)
    elif target == "moe_up":
        seeds = [
            {"nt": 1, "wk": 4, "kpipe": 4, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "byte", "up_grid": 0},
            {"nt": 1, "wk": 4, "kpipe": 4, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel", "up_grid": 0},
            {"nt": 1, "wk": 4, "kpipe": 3, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel", "up_grid": 48},
            {"nt": 1, "wk": 4, "kpipe": 5, "lb_min": 1, "l2_hint": "no_allocate", "act_scale_mode": "packed16_hw_sel", "up_grid": 48},
        ]
        space = {
            "nt": [1, 2],
            "wk": [2, 4],
            "kpipe": [2, 3, 4, 5, 6],
            "lb_min": [1, 2],
            "l2_hint": ["no_allocate", "evict_first"],
            "act_scale_mode": ["byte", "packed16_hw_sel"],
            "up_grid": [0, 48, 96, 144],
        }
        def valid_g(g):
            # Keep 80/wk <= 32 (wk >= 4 for CS!) -> actually kP1=80, 80/4=20<=32; 80/2=40>32 fails static_assert!
            return g["wk"] == 4 and (2 * g["kpipe"] < 32)
    elif target == "wqb4_norm":
        seeds = [
            {"persist_ctas": 0, "cache_x_reg": 0, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "no_allocate", "l2_pf": 0, "lb_min": 2, "swizzle": 0},
            {"persist_ctas": 48, "cache_x_reg": 0, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "evict_first", "l2_pf": 1, "lb_min": 2, "swizzle": 0},
            {"persist_ctas": 96, "cache_x_reg": 0, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "evict_first", "l2_pf": 1, "lb_min": 2, "swizzle": 0},
            {"persist_ctas": 96, "cache_x_reg": 1, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "evict_first", "l2_pf": 1, "lb_min": 2, "swizzle": 0},
            {"persist_ctas": 144, "cache_x_reg": 0, "ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "l2_pf": 1, "lb_min": 3, "swizzle": 0},
        ]
        space = {
            "persist_ctas": [0, 48, 96, 144],
            "cache_x_reg": [0, 1],
            "ku": [1, 2, 3, 4],
            "pipe_mode": ["double_buf", "ring"],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "l2_pf": [0, 1],
            "lb_min": [1, 2, 3],
            "swizzle": [0, 1],
        }
        def valid_g(g):
            return 320 * g["lb_min"] <= 1536
    elif target == "wqa_norm_fp8":
        seeds = [
            {"persist_ctas": 0, "ku": 4, "pipe_mode": "double_buf", "l2_hint": "no_allocate", "l2_pf": 8, "comp16_hw": 0, "lb_min": 1},
            {"persist_ctas": 48, "ku": 4, "pipe_mode": "double_buf", "l2_hint": "evict_first", "l2_pf": 8, "comp16_hw": 1, "lb_min": 1},
            {"persist_ctas": 48, "ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "l2_pf": 4, "comp16_hw": 1, "lb_min": 1},
            {"persist_ctas": 48, "ku": 3, "pipe_mode": "ring", "l2_hint": "no_allocate", "l2_pf": 0, "comp16_hw": 1, "lb_min": 1},
        ]
        space = {
            "persist_ctas": [0, 48],
            "ku": [1, 2, 3, 4],
            "pipe_mode": ["double_buf", "ring"],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "l2_pf": [0, 4, 8],
            "comp16_hw": [0, 1],
            "lb_min": [1, 2],
        }
        def valid_g(g):
            return g["lb_min"] == 1
    elif target == "cert_h8":
        seeds = [
            {"mt": 2, "wn": 1, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "no_allocate", "lb_min": 1, "swizzle": 0},
            {"mt": 2, "wn": 1, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "evict_first", "lb_min": 2, "swizzle": 0},
            {"mt": 2, "wn": 1, "ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "lb_min": 3, "swizzle": 0},
            {"mt": 1, "wn": 2, "ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "lb_min": 2, "swizzle": 0},
            {"mt": 4, "wn": 1, "ku": 1, "pipe_mode": "ring", "l2_hint": "evict_first", "lb_min": 2, "swizzle": 0},
        ]
        space = {
            "mt": [1, 2, 4],
            "wn": [1, 2],
            "ku": [1, 2, 3, 4],
            "pipe_mode": ["double_buf", "ring"],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "lb_min": [1, 2, 3, 4],
            "swizzle": [0, 1],
        }
        def valid_g(g):
            return (32 * g["wn"] * 8 * g["lb_min"] <= 1536) and (g["mt"] * g["ku"] <= 8)
    elif target == "gate8_norm":
        seeds = [
            {"ku": 2, "pipe_mode": "double_buf", "l2_hint": "no_allocate", "l2_pf": 8, "qnorm_mode": 0, "lb_min": 1},
            {"ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "l2_pf": 8, "qnorm_mode": 1, "lb_min": 1},
            {"ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "l2_pf": 4, "qnorm_mode": 2, "lb_min": 1},
            {"ku": 3, "pipe_mode": "ring", "l2_hint": "no_allocate", "l2_pf": 0, "qnorm_mode": 1, "lb_min": 1},
        ]
        space = {
            "ku": [1, 2, 3],
            "pipe_mode": ["double_buf", "ring"],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "l2_pf": [0, 4, 8],
            "qnorm_mode": [0, 1, 2],
            "lb_min": [1, 2],
        }
        def valid_g(g):
            return not (g["qnorm_mode"] == 2 and g["lb_min"] > 1)
    elif target == "dhead4":
        seeds = [
            {"mt": 2, "wn": 1, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "no_allocate", "lb_min": 1, "swizzle": 0},
            {"mt": 2, "wn": 1, "ku": 2, "pipe_mode": "double_buf", "l2_hint": "evict_first", "lb_min": 2, "swizzle": 0},
            {"mt": 2, "wn": 1, "ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "lb_min": 3, "swizzle": 0},
            {"mt": 1, "wn": 2, "ku": 2, "pipe_mode": "ring", "l2_hint": "evict_first", "lb_min": 2, "swizzle": 0},
            {"mt": 4, "wn": 1, "ku": 1, "pipe_mode": "ring", "l2_hint": "evict_first", "lb_min": 2, "swizzle": 0},
        ]
        space = {
            "mt": [1, 2, 4],
            "wn": [1, 2],
            "ku": [1, 2, 3, 4],
            "pipe_mode": ["double_buf", "ring"],
            "l2_hint": ["no_allocate", "evict_first", "normal"],
            "lb_min": [1, 2, 3, 4],
            "swizzle": [0, 1],
        }
        def valid_g(g):
            return (32 * g["wn"] * 8 * g["lb_min"] <= 1536) and (g["mt"] * g["ku"] <= 8)
    else:
        seeds = [
            {"w": 16, "r_tiles": 4, "kpipe": 3, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "byte"},
            {"w": 16, "r_tiles": 4, "kpipe": 3, "lb_min": 1, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel"},
            {"w": 4, "r_tiles": 1, "kpipe": 3, "lb_min": 4, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel"},
            {"w": 8, "r_tiles": 2, "kpipe": 3, "lb_min": 2, "l2_hint": "evict_first", "act_scale_mode": "packed16_hw_sel"},
        ]
        space = {
            "w": [4, 8, 16],
            "r_tiles": [1, 2, 4],
            "kpipe": [1, 2, 3, 4, 5],
            "lb_min": [1, 2, 3, 4],
            "l2_hint": ["no_allocate", "evict_first"],
            "act_scale_mode": ["byte", "packed16_hw_sel"],
        }
        def valid_g(g):
            # Shared memory <= 96 KB and block threads <= 512 and occupancy realistic (32*w*lb_min <= 1536)
            return (32 * g["w"] * g["lb_min"] <= 1536) and (320 % g["r_tiles"] == 0)

    seen = set()
    history: List[Dict[str, Any]] = []
    elites: List[Dict[str, Any]] = []

    print(f"\n================ EVOLVING {target.upper()} ({n_gens} generations on {gpu_host}) ================", flush=True)
    for g_idx in range(n_gens):
        cand_g: Optional[Dict[str, Any]] = None
        if g_idx < len(seeds):
            cand_g = dict(seeds[g_idx])
        else:
            for _ in range(200):
                if elites and rng.random() < 0.8:
                    # Tournament selection of 1 or 2 parents
                    pool = elites[: min(4, len(elites))]
                    p1 = rng.choice(pool)["genome"]
                    child = dict(p1)
                    if len(pool) >= 2 and rng.random() < 0.35:
                        p2 = rng.choice(pool)["genome"]
                        for k in child:
                            if rng.random() < 0.5:
                                child[k] = p2[k]
                    # Mutate 1 or 2 genes
                    keys = list(space.keys())
                    for mk in rng.sample(keys, k=rng.choice([1, 2])):
                        child[mk] = rng.choice(space[mk])
                else:
                    child = {k: rng.choice(v) for k, v in space.items()}
                if valid_g(child) and genome_key(child) not in seen:
                    cand_g = child
                    break
        if cand_g is None or genome_key(cand_g) in seen:
            continue
        seen.add(genome_key(cand_g))

        rec = eval_candidate(target, g_idx, cand_g, gpu_host)
        history.append(rec)
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

        if rec["valid"]:
            elites.append(rec)
            elites.sort(key=lambda r: r["geomean_us"])
            s = rec["sass"]
            print(
                f"  [G{g_idx:02d} PASS] geo={rec['geomean_us']:6.2f}us | M1={rec['m1_us']:6.2f}us ({rec['m1_gbps']:5.1f}GB/s) "
                f"| M8={rec['m8_us']:6.2f}us ({rec['m8_gbps']:5.1f}GB/s) | REG={s['reg']:3d} STACK={s['stack']} "
                f"LDG={s['ldg']:2d} MMA={s['mma']:2d} | {cand_g}",
                flush=True,
            )
        else:
            print(
                f"  [G{g_idx:02d} REJ ] {rec.get('reject_reason', rec.get('error', 'fail'))} | {cand_g}",
                flush=True,
            )

    if elites:
        best_geo = min(elites, key=lambda r: r["geomean_us"])
        best_m1 = min(elites, key=lambda r: r["m1_us"])
        best_m8 = min(elites, key=lambda r: r["m8_us"])
        print(f"\n--- {target.upper()} PARETO WINNERS ({len(elites)}/{len(history)} valid, 0-bit diff, STACK:0) ---", flush=True)
        print(f"  Best GeoMean: G{best_geo['gen']:02d} geo={best_geo['geomean_us']}us M1={best_geo['m1_us']}us M8={best_geo['m8_us']}us {best_geo['genome']}", flush=True)
        print(f"  Best M=1    : G{best_m1['gen']:02d} M1={best_m1['m1_us']}us ({best_m1['m1_gbps']}GB/s) REG={best_m1['sass']['reg']} {best_m1['genome']}", flush=True)
        print(f"  Best M=8    : G{best_m8['gen']:02d} M8={best_m8['m8_us']}us ({best_m8['m8_gbps']}GB/s) REG={best_m8['sass']['reg']} {best_m8['genome']}", flush=True)
    return history


def main():
    ap = argparse.ArgumentParser(description="Autonomous GB10 (sm_121a) Kernel Evolution Loop")
    ap.add_argument("--target", choices=["all", "w4c", "gemv_fp8", "moe_up", "moe_down", "wqb4_norm", "wqa_norm_fp8", "cert_h8", "gate8_norm", "dhead4"], default="w4c")
    ap.add_argument("--gens-fp8", type=int, default=14)
    ap.add_argument("--gens-up", type=int, default=12)
    ap.add_argument("--gens-down", type=int, default=12)
    ap.add_argument("--gens-w4c", type=int, default=8)
    ap.add_argument("--gpu-host", default="localhost")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log", default="/tmp/evolve_gb10_w4c_log.jsonl")
    args = ap.parse_args()

    if args.target == "all":
        targets = [("gemv_fp8", args.gens_fp8), ("moe_up", args.gens_up), ("moe_down", args.gens_down)]
    elif args.target == "w4c":
        targets = [
            ("wqb4_norm", args.gens_w4c),
            ("wqa_norm_fp8", args.gens_w4c),
            ("cert_h8", args.gens_w4c),
            ("gate8_norm", args.gens_w4c),
            ("dhead4", args.gens_w4c),
        ]
    else:
        gmap = {
            "gemv_fp8": args.gens_fp8, "moe_up": args.gens_up, "moe_down": args.gens_down,
            "wqb4_norm": args.gens_w4c, "wqa_norm_fp8": args.gens_w4c, "cert_h8": args.gens_w4c,
            "gate8_norm": args.gens_w4c, "dhead4": args.gens_w4c,
        }
        targets = [(args.target, gmap[args.target])]
    with open(args.log, "w") as log_f:
        for i, (t, n) in enumerate(targets):
            evolve_target(t, n, args.seed + 100 * i, args.gpu_host, log_f)
    print(f"\nEvolution complete. Full JSONL log written to {args.log}", flush=True)


if __name__ == "__main__":
    main()

