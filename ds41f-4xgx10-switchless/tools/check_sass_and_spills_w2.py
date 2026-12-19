#!/usr/bin/env python3
"""
Wave 2 CUDA sm_121a SASS, Register-Spill & TMA-Fence Gatekeeper (CUDA 13.0)
===========================================================================
Audits any CUDA executable (e.g. `dsgb10_rank`), relocatable `.cu.o` file, or
build directory containing `.cu.o` objects using:
  1. `cuobjdump --dump-resource-usage` -> exact REG, LOCAL, STACK, SHARED (SMEM)
     for every device kernel in every fatbin (ptxas metadata).
  2. `cuobjdump --dump-sass` -> full sm_121a SASS inspection enforcing:
       - 0 odd-UR `LDGSTS` hazards (ptxas 13.0 sm_121a `desc[UR<odd>]` /
         `[UR<odd>.64]` illegal instruction bug).
       - `FENCE.VIEW.ASYNC.S` presence (and proper post-`SYNCS.EXCH` placement)
         in every kernel combining async bulk shared copies (`UTMACP` / `UBLKCP`
         / `UTMALDG` / `UTMASTG`) with `MBARRIER.ARRIVE` / `SYNCS.ARRIVE`.
  3. `cuobjdump --dump-ptx` -> embedded PTX verification ensuring
     `fence.proxy.async.shared::cta` (or `fence.proxy.async`) appears in every
     `.entry` containing non-prefetch `cp.async.bulk` + `mbarrier.arrive`.

Gate Policies (default):
  - HARD FAIL if ANY kernel has `LOCAL > 0`.
  - HARD FAIL if ANY `LDGSTS` instruction uses an odd 64-bit uniform register
    descriptor/address pair (`desc[UR1]`, `[UR7.64]`, ...).
  - HARD FAIL if ANY kernel uses `UTMACP`/`UBLKCP`/`UTMALDG`/`UTMASTG` (or PTX
    `cp.async.bulk`) + `MBARRIER.ARRIVE`/`SYNCS.ARRIVE` (or PTX `mbarrier.arrive`)
    without a valid `FENCE.VIEW.ASYNC.S` / `fence.proxy.async.shared::cta`.
  - HARD FAIL if ANY hot kernel has `STACK > 0` (unless `--allow-hot-stack` or
    `--report-only` is passed).
  - Optional `--strict-all-stack` fails on ANY kernel with `STACK > 0`.
  - Optional `--json <out.json>` writes a machine-readable scorecard and
    `--compare <baseline.json>` prints exact Wave-over-Wave spill deltas.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

DEFAULT_HOT_PATTERNS = [
    "k_gemv_fp8",
    "k_gemv_fp4w",
    "k_gemv_mxf4",
    "k_gemm16",
    "k_gemm_mxf4",
    "k_gemm_fp4w",
    "k_moe_up",
    "k_moe_down",
    "k_router_topk",
    "k_oea_pass",
    "k_rmsnorm",
    "k_sample",
    "score_p_kernel",
    "k_ub_chord",
    "k_score_seed",
    "k_score_pruned",
    "k_select_cand",
    "index_dense_kernel",
    "sparse_attn",
    "markov_wide_kernel",
    # Wave 4 Branch D collectives hot kernels (collectives.cu)
    "allreduce_kernel",
    "reduce_scatter_kernel",
    "allreduce_bulk_kernel",
    "allreduce_bulk_f32_bf16",
    "reduce_scatter_bulk_kernel",
    "allgather_kernel",
    "allgather_bulk_kernel",
    "allgather_multi_kernel",
    "alltoall_rows_kernel",
    "argmax_kernel",
]

RE_ARCH = re.compile(r"^\s*arch\s*=\s*(\S+)")
RE_IDENT = re.compile(r"^\s*identifier\s*=\s*(.+?)\s*$")
RE_RES_FUNC = re.compile(r"^\s*Function\s+([^\s:]+):?\s*$")
RE_METRIC = re.compile(r"\b(REG|STACK|SHARED|LOCAL):(\d+)\b")

RE_SASS_FUNC = re.compile(r"^\s*Function\s*:\s*(\S+)")
RE_LDGSTS_LINE = re.compile(r"\bLDGSTS\b")
# 64-bit uniform descriptor or 64-bit uniform address pair on LDGSTS MUST be even-numbered (UR0, UR2, ...).
RE_LDGSTS_UR_PAIR = re.compile(r"(?:desc\[UR(\d+)\]|\[UR(\d+)\.64\])")
RE_ANY_UR = re.compile(r"\bUR(\d+)\b")

# Wave 2 sm_121a TMA / cp.async.bulk + mbarrier + async proxy fence SASS patterns
# Note: UBLKPF is L2-only prefetch (no shared memory / mbarrier target) and tracked separately.
RE_SASS_BULK_SHARED = re.compile(r"\b(?:UTMACP|UTMALDG|UTMASTG|UBLKCP)(?:\.\S+)?\b")
RE_SASS_BULK_PREFETCH = re.compile(r"\b(?:UBLKPF|UTMAPF)(?:\.\S+)?\b")
RE_SASS_MBAR_ARRIVE = re.compile(r"\b(?:MBARRIER\.ARRIVE|SYNCS\.ARRIVE)(?:\.\S+)?\b")
RE_SASS_MBAR_INIT = re.compile(r"\b(?:MBARRIER\.INIT|SYNCS\.EXCH)(?:\.\S+)?\b")
RE_SASS_FENCE_ASYNC_S = re.compile(r"\bFENCE\.VIEW\.ASYNC\.S\b")

# PTX patterns (from cuobjdump --dump-ptx)
RE_PTX_ENTRY = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_$.]+)\s*\(")
RE_PTX_FUNC_END = re.compile(r"^\s*\}\s*$")
RE_PTX_BULK_SHARED = re.compile(r"\bcp\.async\.bulk(?!\.prefetch)\b")
RE_PTX_BULK_PREFETCH = re.compile(r"\bcp\.async\.bulk\.prefetch\b")
RE_PTX_MBAR_ARRIVE = re.compile(r"\bmbarrier\.arrive\b")
RE_PTX_FENCE_ASYNC = re.compile(r"\bfence\.proxy\.async(?:\.shared::cta)?\b")


@dataclass
class KernelRes:
    target: str
    arch: str
    identifier: str
    mangled: str
    demangled: str
    short_name: str
    reg: int
    local: int
    stack: int
    smem: int
    hot: bool
    hot_match: str


@dataclass
class LdgstsHazard:
    target: str
    function: str
    short_name: str
    ur_reg: str
    line: str


@dataclass
class TmaFenceHazard:
    target: str
    layer: str  # "SASS" or "PTX"
    function: str
    short_name: str
    reason: str
    bulk_count: int
    arrive_count: int
    fence_count: int
    sample_op: str


@dataclass
class OccupancyRegRule:
    rule_id: str
    pattern: re.Pattern[str]
    max_regs: int
    max_stack: int
    rationale: str


@dataclass
class OccupancyHazard:
    target: str
    rule_id: str
    short_name: str
    reg: int
    max_regs: int
    stack: int
    max_stack: int
    rationale: str


# Wave 3 sm_121a register-ceiling guards for k_gemm16 / k_moe_down_p (prevents Wave 2 register-cliff regressions).
# Ordered from most specific to most general; first matching rule applies to each kernel.
OCCUPANCY_REG_RULES: list[OccupancyRegRule] = [
    OccupancyRegRule(
        "k_gemm16_128x128_widen_2cta",
        re.compile(r"\bk_gemm16<128,\s*128,\s*64,\s*32,\s*3,\s*true>"),
        128,
        0,
        "256-thd FP8->BF16 GEMM must stay <=128 regs for 2 CTAs/SM (Wave 2 champ: 124)",
    ),
    OccupancyRegRule(
        "k_gemm16_64x64_widen_4cta",
        re.compile(r"\bk_gemm16<64,\s*64,\s*32,\s*32,\s*4,\s*true>"),
        128,
        0,
        "128-thd FP8->BF16 GEMM must stay <=128 regs for 4 CTAs/SM (Wave 2 champ: 108)",
    ),
    OccupancyRegRule(
        "k_gemm16_small_tiles",
        re.compile(r"\bk_gemm16<(?:16,\s*16|32,\s*32|32,\s*64),"),
        128,
        0,
        "Small-tile k_gemm16 must stay <=128 regs (Wave 2 champ: 76..114)",
    ),
    OccupancyRegRule(
        "k_gemm16_128thd_3cta",
        re.compile(
            r"\b(?:k_gemm16<64,\s*64,\s*32,\s*32,\s*4,\s*false>|"
            r"k_gemm16<128,\s*64,\s*64,\s*32,\s*3,\s*(?:true|false)>|"
            r"k_gemm16_1cta<128,\s*32,\s*32,\s*32,\s*3,\s*false>)"
        ),
        168,
        0,
        "128-thd k_gemm16/1cta must stay <=168 regs and 0 stack (Wave 2 champ: 145..168)",
    ),
    OccupancyRegRule(
        "k_gemm16_128x128_bf16",
        re.compile(r"\bk_gemm16<128,\s*128,\s*64,\s*32,\s*3,\s*false>"),
        200,
        0,
        "256-thd BF16 k_gemm16<128,128> must stay <=200 regs and 0 stack (Wave 2 champ: 170)",
    ),
    OccupancyRegRule(
        "k_gemm16_128x256_widen",
        re.compile(r"\bk_gemm16<128,\s*256,\s*64,\s*64,\s*3,\s*true>"),
        255,
        0,
        "256-thd wide k_gemm16<128,256> must stay <=255 regs and 0 stack (Wave 2 champ: 234)",
    ),
    OccupancyRegRule(
        "k_moe_down_p16_4cta",
        re.compile(r"\bk_moe_down_p16<"),
        128,
        0,
        "128-thd TR=16 k_moe_down_p16 must stay <=128 regs for 4 CTAs/SM (Wave 2 champ: 112..124)",
    ),
    OccupancyRegRule(
        "k_moe_down_p32_4cta",
        re.compile(r"\bk_moe_down_p<[^<>]+,\s*32>"),
        128,
        0,
        "128-thd TR=32 k_moe_down_p must stay <=128 regs for 4 CTAs/SM (Wave 2 champ: 114..128)",
    ),
    OccupancyRegRule(
        "k_moe_down_p64_2cta",
        re.compile(r"\bk_moe_down_p<[^<>]+,\s*64>"),
        192,
        0,
        "128-thd TR=64 k_moe_down_p must stay <=192 regs and 0 stack (Wave 2 champ: 170..180)",
    ),
    OccupancyRegRule(
        "k_gemm16_or_moe_down_p_fallback",
        re.compile(r"\b(?:k_gemm16(?:_1cta)?|k_moe_down_p(?:16)?)\b"),
        255,
        0,
        "Any k_gemm16/k_moe_down_p variant must stay <=255 regs and 0 stack",
    ),
    # Wave 4 Branch D collectives occupancy ceilings (collectives.cu)
    OccupancyRegRule(
        "comm_1024thd_collectives",
        re.compile(
            r"\b(?:allreduce_kernel|reduce_scatter_kernel|allreduce_bulk_kernel|"
            r"allreduce_bulk_f32_bf16(?:_wire)?_kernel|reduce_scatter_bulk_kernel|"
            r"allgather_kernel|allgather_bulk_kernel|allgather_multi_kernel)\b"
        ),
        64,
        0,
        "1024-thd collective kernels must stay <=64 regs and 0 stack to fit 64K SM RF cleanly",
    ),
    OccupancyRegRule(
        "comm_256thd_collectives",
        re.compile(r"\b(?:alltoall_rows_kernel|argmax_kernel)\b"),
        64,
        0,
        "256-thd alltoall_rows/argmax_kernel must stay <=64 regs and 0 stack (Wave 4: 48/26 regs)",
    ),
]


def check_occupancy_ceilings(kernels: list[KernelRes]) -> tuple[int, list[OccupancyHazard]]:
    """Enforce sm_121a register ceilings on k_gemm16 and k_moe_down_p variants."""
    checked = 0
    hazards: list[OccupancyHazard] = []
    for k in kernels:
        name = k.short_name or k.demangled
        for rule in OCCUPANCY_REG_RULES:
            if rule.pattern.search(name):
                checked += 1
                if k.reg > rule.max_regs or k.stack > rule.max_stack:
                    hazards.append(
                        OccupancyHazard(
                            target=k.target,
                            rule_id=rule.rule_id,
                            short_name=k.short_name,
                            reg=k.reg,
                            max_regs=rule.max_regs,
                            stack=k.stack,
                            max_stack=rule.max_stack,
                            rationale=rule.rationale,
                        )
                    )
                break
    return checked, hazards


@dataclass
class TmaStats:
    sass_bulk_shared_ops: int = 0
    sass_bulk_prefetch_ops: int = 0
    sass_mbar_arrive_ops: int = 0
    sass_fence_async_s_ops: int = 0
    sass_kernels_with_bulk_and_mbar: int = 0
    ptx_bulk_shared_ops: int = 0
    ptx_bulk_prefetch_ops: int = 0
    ptx_mbar_arrive_ops: int = 0
    ptx_fence_async_ops: int = 0
    ptx_entries_with_bulk_and_mbar: int = 0


def find_tool(explicit: str, name: str, fallbacks: list[str]) -> str:
    if explicit:
        return explicit
    found = shutil.which(name)
    if found:
        return found
    for fb in fallbacks:
        if os.path.isfile(fb) and os.access(fb, os.X_OK):
            return fb
    return ""


def demangle_batch(names: list[str], cppfilt: str) -> dict[str, str]:
    uniq = sorted(set(names))
    if not uniq:
        return {}
    if not cppfilt:
        return {n: n for n in uniq}
    try:
        proc = subprocess.run(
            [cppfilt],
            input="\n".join(uniq) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        out_lines = proc.stdout.splitlines()
        if len(out_lines) == len(uniq):
            return dict(zip(uniq, out_lines))
    except Exception:
        pass
    return {n: n for n in uniq}


def shorten_demangled(demangled: str) -> str:
    s = demangled.strip()
    s = re.sub(r"\(anonymous namespace\)::", "", s)
    s = re.sub(r"_GLOBAL__N__[0-9a-fA-F_]+::", "", s)
    depth = 0
    cut = len(s)
    for i, ch in enumerate(s):
        if ch == "<":
            depth += 1
        elif ch == ">" and depth > 0:
            depth -= 1
        elif ch == "(" and depth == 0:
            cut = i
            break
    head = s[:cut].strip()
    if " " in head:
        parts = []
        cur = []
        d = 0
        for ch in head:
            if ch == "<":
                d += 1
            elif ch == ">" and d > 0:
                d -= 1
            if ch.isspace() and d == 0:
                if cur:
                    parts.append("".join(cur))
                    cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur))
        if parts:
            head = parts[-1]
    head = re.sub(r"\(anonymous namespace\)::", "", head)
    head = re.sub(r"_GLOBAL__N__[0-9a-fA-F_]+::", "", head)
    return head


def match_hot_pattern(mangled: str, short_name: str, patterns: list[str]) -> str:
    base = short_name.split("<", 1)[0].split("::")[-1]
    for pat in patterns:
        if pat.endswith("*"):
            prefix = pat[:-1]
            if base.startswith(prefix) or prefix in short_name or prefix in mangled:
                return pat
        else:
            if base == pat or base.startswith(pat + "_") or pat in base or pat in mangled:
                return pat
    return ""


def parse_resource_usage(
    text: str, target_label: str, cppfilt: str, hot_patterns: list[str]
) -> list[KernelRes]:
    raw_entries: list[tuple[str, str, str, int, int, int, int]] = []
    cur_arch = "unknown"
    cur_ident = target_label
    cur_fn = ""

    for line in text.splitlines():
        m_arch = RE_ARCH.match(line)
        if m_arch:
            cur_arch = m_arch.group(1)
            continue
        m_id = RE_IDENT.match(line)
        if m_id:
            cur_ident = m_id.group(1).strip()
            continue
        m_fn = RE_RES_FUNC.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        if cur_fn and "REG:" in line:
            metrics = {k: int(v) for k, v in RE_METRIC.findall(line)}
            if "REG" in metrics:
                raw_entries.append(
                    (
                        cur_arch,
                        cur_ident,
                        cur_fn,
                        metrics.get("REG", 0),
                        metrics.get("LOCAL", 0),
                        metrics.get("STACK", 0),
                        metrics.get("SHARED", 0),
                    )
                )
                cur_fn = ""

    dem_map = demangle_batch([e[2] for e in raw_entries], cppfilt)
    out: list[KernelRes] = []
    for arch, ident, mangled, reg, local, stack, smem in raw_entries:
        dem = dem_map.get(mangled, mangled)
        short = shorten_demangled(dem)
        hpat = match_hot_pattern(mangled, short, hot_patterns)
        out.append(
            KernelRes(
                target=target_label,
                arch=arch,
                identifier=ident,
                mangled=mangled,
                demangled=dem,
                short_name=short,
                reg=reg,
                local=local,
                stack=stack,
                smem=smem,
                hot=bool(hpat),
                hot_match=hpat,
            )
        )
    return out


def parse_sass_stream(
    lines: Iterable[str], target_label: str, cppfilt: str
) -> tuple[int, dict[str, int], list[LdgstsHazard], TmaStats, list[TmaFenceHazard]]:
    """
    Stream SASS lines; return:
      (total_ldgsts, ur_histogram, odd_ur_hazards, tma_stats, sass_tma_fence_hazards).
    """
    cur_fn = "<unknown>"
    total_ldgsts = 0
    ur_hist: dict[str, int] = {}
    raw_hazards: list[tuple[str, str, str]] = []
    stats = TmaStats()
    raw_tma_hazards: list[tuple[str, str, int, int, int, str]] = []

    # Per-function TMA/mbarrier state
    fn_idx = 0
    fn_bulk_pos: list[int] = []
    fn_arrive_pos: list[int] = []
    fn_init_pos: list[int] = []
    fn_fence_pos: list[int] = []
    fn_sample_bulk = ""

    def finalize_fn(fn_name: str) -> None:
        if not fn_bulk_pos or not fn_arrive_pos:
            return
        stats.sass_kernels_with_bulk_and_mbar += 1
        if not fn_fence_pos:
            raw_tma_hazards.append(
                (
                    fn_name,
                    "Missing FENCE.VIEW.ASYNC.S in kernel with async bulk shared copy + mbarrier arrive",
                    len(fn_bulk_pos),
                    len(fn_arrive_pos),
                    0,
                    fn_sample_bulk,
                )
            )
            return
        # On sm_121a (ptxas 13.0), mbarrier.init emits a FENCE.VIEW.ASYNC.S *before* SYNCS.EXCH.64.
        # An explicit fence.proxy.async.shared::cta after mbarrier.init must emit a FENCE.VIEW.ASYNC.S
        # *after* SYNCS.EXCH.64 (before arrive / bulk copy). Catch missing post-init fence!
        if fn_init_pos:
            first_init = fn_init_pos[0]
            first_use = min(fn_bulk_pos[0], fn_arrive_pos[0])
            has_post_init_fence = any(p > first_init for p in fn_fence_pos)
            has_between_fence = any(first_init < p < first_use for p in fn_fence_pos)
            if not has_post_init_fence:
                raw_tma_hazards.append(
                    (
                        fn_name,
                        "FENCE.VIEW.ASYNC.S appears only BEFORE SYNCS.EXCH (mbarrier.init); missing post-init fence.proxy.async.shared::cta",
                        len(fn_bulk_pos),
                        len(fn_arrive_pos),
                        len(fn_fence_pos),
                        fn_sample_bulk,
                    )
                )
            elif not has_between_fence and first_init < first_use:
                raw_tma_hazards.append(
                    (
                        fn_name,
                        "FENCE.VIEW.ASYNC.S does not precede first async bulk copy / mbarrier arrive after SYNCS.EXCH",
                        len(fn_bulk_pos),
                        len(fn_arrive_pos),
                        len(fn_fence_pos),
                        fn_sample_bulk,
                    )
                )

    for line in lines:
        m_fn = RE_SASS_FUNC.match(line)
        if m_fn:
            finalize_fn(cur_fn)
            cur_fn = m_fn.group(1)
            fn_idx = 0
            fn_bulk_pos = []
            fn_arrive_pos = []
            fn_init_pos = []
            fn_fence_pos = []
            fn_sample_bulk = ""
            continue

        fn_idx += 1

        # 1. Odd-UR LDGSTS check
        if "LDGSTS" in line and RE_LDGSTS_LINE.search(line):
            total_ldgsts += 1
            pair_hits = RE_LDGSTS_UR_PAIR.findall(line)
            flagged = False
            for d_ur, a_ur in pair_hits:
                num_s = d_ur or a_ur
                num = int(num_s)
                tag = f"desc[UR{num}]" if d_ur else f"[UR{num}.64]"
                ur_hist[tag] = ur_hist.get(tag, 0) + 1
                if num % 2 == 1:
                    raw_hazards.append((cur_fn, tag, line.strip()))
                    flagged = True
            if not flagged:
                for num_s in RE_ANY_UR.findall(line):
                    num = int(num_s)
                    if num % 2 == 1:
                        tag = f"UR{num}"
                        ur_hist[tag] = ur_hist.get(tag, 0) + 1
                        raw_hazards.append((cur_fn, tag, line.strip()))

        # 2. Async bulk / TMA + mbarrier + FENCE.VIEW.ASYNC.S tracking
        if ("UTMA" in line or "UBLK" in line) and RE_SASS_BULK_SHARED.search(line):
            stats.sass_bulk_shared_ops += 1
            fn_bulk_pos.append(fn_idx)
            if not fn_sample_bulk:
                fn_sample_bulk = line.strip()
        elif ("UTMA" in line or "UBLK" in line) and RE_SASS_BULK_PREFETCH.search(line):
            stats.sass_bulk_prefetch_ops += 1

        if ("ARRIVE" in line) and RE_SASS_MBAR_ARRIVE.search(line):
            stats.sass_mbar_arrive_ops += 1
            fn_arrive_pos.append(fn_idx)
        elif ("EXCH" in line or "MBARRIER.INIT" in line) and RE_SASS_MBAR_INIT.search(line):
            fn_init_pos.append(fn_idx)

        if "FENCE.VIEW.ASYNC.S" in line and RE_SASS_FENCE_ASYNC_S.search(line):
            stats.sass_fence_async_s_ops += 1
            fn_fence_pos.append(fn_idx)

    finalize_fn(cur_fn)

    all_mangled = [h[0] for h in raw_hazards] + [h[0] for h in raw_tma_hazards]
    dem_map = demangle_batch(all_mangled, cppfilt)

    ldgsts_hazards = [
        LdgstsHazard(
            target=target_label,
            function=fn,
            short_name=shorten_demangled(dem_map.get(fn, fn)),
            ur_reg=ur,
            line=ln,
        )
        for fn, ur, ln in raw_hazards
    ]
    tma_hazards = [
        TmaFenceHazard(
            target=target_label,
            layer="SASS",
            function=fn,
            short_name=shorten_demangled(dem_map.get(fn, fn)),
            reason=reason,
            bulk_count=bc,
            arrive_count=ac,
            fence_count=fc,
            sample_op=sop,
        )
        for fn, reason, bc, ac, fc, sop in raw_tma_hazards
    ]
    return total_ldgsts, ur_hist, ldgsts_hazards, stats, tma_hazards


def parse_ptx_stream(
    lines: Iterable[str], target_label: str, cppfilt: str
) -> tuple[TmaStats, list[TmaFenceHazard]]:
    """
    Stream PTX lines from `cuobjdump --dump-ptx`; verify every `.entry` using
    non-prefetch `cp.async.bulk` + `mbarrier.arrive` also contains
    `fence.proxy.async.shared::cta` (or `fence.proxy.async`).
    """
    stats = TmaStats()
    raw_hazards: list[tuple[str, str, int, int, int, str]] = []

    cur_entry = ""
    in_body = False
    brace_depth = 0
    bulk_cnt = 0
    arrive_cnt = 0
    fence_cnt = 0
    sample_op = ""

    def finalize_entry() -> None:
        nonlocal cur_entry, bulk_cnt, arrive_cnt, fence_cnt, sample_op
        if cur_entry and bulk_cnt > 0 and arrive_cnt > 0:
            stats.ptx_entries_with_bulk_and_mbar += 1
            if fence_cnt == 0:
                raw_hazards.append(
                    (
                        cur_entry,
                        "Missing fence.proxy.async.shared::cta in PTX entry with cp.async.bulk + mbarrier.arrive",
                        bulk_cnt,
                        arrive_cnt,
                        fence_cnt,
                        sample_op,
                    )
                )
        cur_entry = ""
        bulk_cnt = 0
        arrive_cnt = 0
        fence_cnt = 0
        sample_op = ""

    for line in lines:
        m_e = RE_PTX_ENTRY.match(line)
        if m_e:
            finalize_entry()
            cur_entry = m_e.group(1)
            in_body = False
            brace_depth = 0
            continue
        if not cur_entry:
            continue
        if "{" in line:
            brace_depth += line.count("{")
            in_body = True
        if "}" in line:
            brace_depth -= line.count("}")

        if "cp.async.bulk" in line:
            if RE_PTX_BULK_PREFETCH.search(line):
                stats.ptx_bulk_prefetch_ops += 1
            elif RE_PTX_BULK_SHARED.search(line):
                stats.ptx_bulk_shared_ops += 1
                bulk_cnt += 1
                if not sample_op:
                    sample_op = line.strip()
        if "mbarrier.arrive" in line and RE_PTX_MBAR_ARRIVE.search(line):
            stats.ptx_mbar_arrive_ops += 1
            arrive_cnt += 1
        if "fence.proxy.async" in line and RE_PTX_FENCE_ASYNC.search(line):
            stats.ptx_fence_async_ops += 1
            fence_cnt += 1

        if in_body and brace_depth <= 0:
            finalize_entry()
            in_body = False

    finalize_entry()

    dem_map = demangle_batch([h[0] for h in raw_hazards], cppfilt)
    hazards = [
        TmaFenceHazard(
            target=target_label,
            layer="PTX",
            function=fn,
            short_name=shorten_demangled(dem_map.get(fn, fn)),
            reason=reason,
            bulk_count=bc,
            arrive_count=ac,
            fence_count=fc,
            sample_op=sop,
        )
        for fn, reason, bc, ac, fc, sop in raw_hazards
    ]
    return stats, hazards


def merge_tma_stats(dst: TmaStats, src: TmaStats) -> None:
    dst.sass_bulk_shared_ops += src.sass_bulk_shared_ops
    dst.sass_bulk_prefetch_ops += src.sass_bulk_prefetch_ops
    dst.sass_mbar_arrive_ops += src.sass_mbar_arrive_ops
    dst.sass_fence_async_s_ops += src.sass_fence_async_s_ops
    dst.sass_kernels_with_bulk_and_mbar += src.sass_kernels_with_bulk_and_mbar
    dst.ptx_bulk_shared_ops += src.ptx_bulk_shared_ops
    dst.ptx_bulk_prefetch_ops += src.ptx_bulk_prefetch_ops
    dst.ptx_mbar_arrive_ops += src.ptx_mbar_arrive_ops
    dst.ptx_fence_async_ops += src.ptx_fence_async_ops
    dst.ptx_entries_with_bulk_and_mbar += src.ptx_entries_with_bulk_and_mbar


def discover_targets(raw_targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for t in raw_targets:
        p = Path(t)
        if not p.exists():
            raise FileNotFoundError(f"Target not found: {p}")
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            cu_objs = sorted(p.rglob("*.cu.o"))
            if cu_objs:
                files.extend(cu_objs)
            else:
                for cand in sorted(p.rglob("*")):
                    if cand.is_file() and (cand.suffix in (".o", ".a", ".so") or os.access(cand, os.X_OK)):
                        files.append(cand)
    return files


def audit_target(
    path: Path,
    cuobjdump: str,
    cppfilt: str,
    hot_patterns: list[str],
    check_sass: bool,
    check_ptx: bool,
) -> tuple[list[KernelRes], int, dict[str, int], list[LdgstsHazard], TmaStats, list[TmaFenceHazard]]:
    res_proc = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(path)],
        text=True,
        capture_output=True,
    )
    kernels = parse_resource_usage(res_proc.stdout, str(path), cppfilt, hot_patterns)
    if not kernels:
        return [], 0, {}, [], TmaStats(), []

    total_ldgsts = 0
    ur_hist: dict[str, int] = {}
    ldgsts_hazards: list[LdgstsHazard] = []
    tma_stats = TmaStats()
    tma_hazards: list[TmaFenceHazard] = []

    if check_sass:
        proc = subprocess.Popen(
            [cuobjdump, "--dump-sass", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        assert proc.stdout is not None
        total_ldgsts, ur_hist, ldgsts_hazards, s_tma, s_haz = parse_sass_stream(proc.stdout, str(path), cppfilt)
        _, stderr_txt = proc.communicate()
        merge_tma_stats(tma_stats, s_tma)
        tma_hazards.extend(s_haz)
        if proc.returncode != 0 and not total_ldgsts and stderr_txt.strip():
            print(
                f"WARNING: cuobjdump --dump-sass on {path} exited {proc.returncode}: {stderr_txt.strip()}",
                file=sys.stderr,
            )

    if check_ptx:
        proc = subprocess.Popen(
            [cuobjdump, "--dump-ptx", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        assert proc.stdout is not None
        p_tma, p_haz = parse_ptx_stream(proc.stdout, str(path), cppfilt)
        proc.communicate()
        merge_tma_stats(tma_stats, p_tma)
        tma_hazards.extend(p_haz)

    return kernels, total_ldgsts, ur_hist, ldgsts_hazards, tma_stats, tma_hazards


def run_self_test() -> int:
    """Verify resource parser, odd-UR LDGSTS detector, and Wave 2 SASS/PTX TMA fence gatekeeper."""
    sample_res = """
Fatbin elf code:
================
arch = sm_121a
identifier = /tmp/test_moe.cu

Resource usage:
 Common:
  GLOBAL:0
 Function k_moe_up_bad:
  REG:128 STACK:256 SHARED:20480 LOCAL:16 CONSTANT[0]:1360
 Function k_rmsnorm_5120:
  REG:38 STACK:0 SHARED:1064 LOCAL:0 CONSTANT[0]:944
 Function k_cold_helper:
  REG:40 STACK:64 SHARED:0 LOCAL:0 CONSTANT[0]:912
"""
    ks = parse_resource_usage(sample_res, "selftest.o", "", DEFAULT_HOT_PATTERNS)
    assert len(ks) == 3, f"expected 3 kernels, got {len(ks)}"
    assert ks[0].hot and ks[0].local == 16 and ks[0].stack == 256 and ks[0].smem == 20480
    assert shorten_demangled("void model::ops::(anonymous namespace)::k_sample<640>(int)") == "model::ops::k_sample<640>"
    assert ks[1].hot and ks[1].local == 0 and ks[1].stack == 0
    assert (not ks[2].hot) and ks[2].stack == 64

    sample_sass = [
        "\t\tFunction : k_good_copy",
        "/*0100*/ LDGSTS.E.BYPASS.128 [R5], desc[UR16][R6.64] ;",
        "/*0110*/ LDGSTS.E [R3], desc[UR8][R6.64] ;",
        "\t\tFunction : k_bad_odd_ur",
        "/*0200*/ LDGSTS.E.BYPASS.128 [R9], desc[UR1][R4.64] ;",
        "/*0210*/ @!P2 LDGSTS.E.BYPASS.128 [R11], [UR7.64] ;",
        "/*0220*/ LDGSTS.E.BYPASS.128 [R13], desc[URZ][R4.64] ;",
        "\t\tFunction : k_good_tma_sm121a",
        "/*0130*/ FENCE.VIEW.ASYNC.S ;",
        "/*0140*/ SYNCS.EXCH.64 URZ, [UR7], UR4 ;",
        "/*0150*/ MEMBAR.ALL.CTA ;",
        "/*0160*/ FENCE.VIEW.ASYNC.S ;",
        "/*0180*/ SYNCS.ARRIVE.TRANS64 RZ, [UR7], R0 ;",
        "/*01a0*/ UBLKCP.S.G [UR6], [UR4], UR8 ;",
        "\t\tFunction : k_good_utmacp",
        "/*0100*/ FENCE.VIEW.ASYNC.S ;",
        "/*0110*/ MBARRIER.ARRIVE [UR4] ;",
        "/*0120*/ UTMACP [UR6], [UR8] ;",
        "\t\tFunction : k_bad_missing_fence",
        "/*0100*/ MBARRIER.ARRIVE [UR4] ;",
        "/*0110*/ UTMACP [UR6], [UR8] ;",
        "\t\tFunction : k_bad_pre_init_fence_only",
        "/*0130*/ FENCE.VIEW.ASYNC.S ;",
        "/*0140*/ SYNCS.EXCH.64 URZ, [UR7], UR4 ;",
        "/*0160*/ SYNCS.ARRIVE.TRANS64 RZ, [UR7], R0 ;",
        "/*0180*/ UBLKCP.S.G [UR6], [UR4], UR8 ;",
        "\t\tFunction : k_good_prefetch_only",
        "/*0030*/ UBLKPF.L2 [UR4], UR6 ;",
    ]
    tot, _hist, haz, tstats, thaz = parse_sass_stream(sample_sass, "selftest.o", "")
    assert tot == 5, f"expected 5 LDGSTS, got {tot}"
    assert len(haz) == 2, f"expected 2 odd-UR hazards, got {len(haz)}: {haz}"
    assert haz[0].ur_reg == "desc[UR1]" and haz[1].ur_reg == "[UR7.64]"
    assert tstats.sass_bulk_shared_ops == 4, f"expected 4 bulk shared ops, got {tstats.sass_bulk_shared_ops}"
    assert tstats.sass_bulk_prefetch_ops == 1, f"expected 1 bulk prefetch op, got {tstats.sass_bulk_prefetch_ops}"
    assert tstats.sass_kernels_with_bulk_and_mbar == 4
    assert len(thaz) == 2, f"expected 2 SASS TMA-fence hazards, got {len(thaz)}: {thaz}"
    assert thaz[0].function == "k_bad_missing_fence"
    assert thaz[1].function == "k_bad_pre_init_fence_only"

    sample_ptx = [
        ".visible .entry k_ptx_good(",
        "  .param .u64 p0",
        ")",
        "{",
        "  mbarrier.init.shared::cta.b64 [%r3], %r4;",
        "  fence.proxy.async.shared::cta;",
        "  mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r3], %r8;",
        "  cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r7], [%rd1], %r8, [%r3];",
        "  ret;",
        "}",
        ".visible .entry k_ptx_bad(",
        "  .param .u64 p0",
        ")",
        "{",
        "  mbarrier.init.shared::cta.b64 [%r3], %r4;",
        "  mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r3], %r8;",
        "  cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r7], [%rd1], %r8, [%r3];",
        "  ret;",
        "}",
        ".visible .entry k_ptx_prefetch_only(",
        "  .param .u64 p0",
        ")",
        "{",
        "  cp.async.bulk.prefetch.L2.global [%rd1], %r1;",
        "  ret;",
        "}",
    ]
    pstats, phaz = parse_ptx_stream(sample_ptx, "selftest.o", "")
    assert pstats.ptx_bulk_shared_ops == 2
    assert pstats.ptx_bulk_prefetch_ops == 1
    assert pstats.ptx_entries_with_bulk_and_mbar == 2
    assert len(phaz) == 1 and phaz[0].function == "k_ptx_bad", f"unexpected PTX hazards: {phaz}"

    occ_samples = [
        KernelRes("t.o", "sm_121a", "prefill.cu", "m1", "dsk::k_gemm16<128, 128, 64, 32, 3, true>(G16Args)",
                  "dsk::k_gemm16<128, 128, 64, 32, 3, true>", 124, 0, 0, 1024, True, "k_gemm16"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m2", "dsk::k_gemm16<128, 128, 64, 32, 3, true>(G16Args)",
                  "dsk::k_gemm16<128, 128, 64, 32, 3, true>", 130, 0, 0, 1024, True, "k_gemm16"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m3", "dsk::k_moe_down_p<false, true, true, 32>(MoePArgs)",
                  "dsk::k_moe_down_p<false, true, true, 32>", 128, 0, 0, 20096, True, "k_moe_down"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m4", "dsk::k_moe_down_p<false, true, true, 32>(MoePArgs)",
                  "dsk::k_moe_down_p<false, true, true, 32>", 136, 0, 0, 20096, True, "k_moe_down"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m5", "dsk::k_moe_down_p16<true, true, true>(MoePArgs)",
                  "dsk::k_moe_down_p16<true, true, true>", 124, 0, 0, 10624, True, "k_moe_down"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m6", "dsk::k_moe_down_p16<true, true, true>(MoePArgs)",
                  "dsk::k_moe_down_p16<true, true, true>", 132, 0, 0, 10624, True, "k_moe_down"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m7", "dsk::k_moe_down_p<true, false, true, 64>(MoePArgs)",
                  "dsk::k_moe_down_p<true, false, true, 64>", 180, 0, 0, 39424, True, "k_moe_down"),
        KernelRes("t.o", "sm_121a", "prefill.cu", "m8", "dsk::k_moe_down_p<true, false, true, 64>(MoePArgs)",
                  "dsk::k_moe_down_p<true, false, true, 64>", 200, 0, 0, 39424, True, "k_moe_down"),
    ]
    occ_n, occ_haz = check_occupancy_ceilings(occ_samples)
    assert occ_n == 8, f"expected 8 occupancy-guarded kernels, got {occ_n}"
    assert len(occ_haz) == 4, f"expected 4 occupancy violations, got {len(occ_haz)}: {occ_haz}"
    assert [h.rule_id for h in occ_haz] == [
        "k_gemm16_128x128_widen_2cta",
        "k_moe_down_p32_4cta",
        "k_moe_down_p16_4cta",
        "k_moe_down_p64_2cta",
    ]

    print(
        "SELF-TEST PASS: resource parser, hot-kernel matcher, LOCAL/STACK flags, "
        "odd-UR LDGSTS detector, SASS/PTX TMA async-proxy fence verifier, and "
        "k_gemm16/k_moe_down_p occupancy register-ceiling guard all verified."
    )
    return 0


def print_table(title: str, rows: list[KernelRes]) -> None:
    print(f"\n=== {title} ({len(rows)} kernels) ===")
    if not rows:
        print("  (none)")
        return
    hdr = f"  {'KERNEL':<58} {'HOT':<4} {'REG':>4} {'LOCAL':>6} {'STACK':>6} {'SMEM':>7}  {'SOURCE'}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for k in rows:
        src = Path(k.identifier).name if k.identifier else Path(k.target).name
        name = k.short_name if len(k.short_name) <= 58 else (k.short_name[:55] + "...")
        hot_s = "HOT" if k.hot else "-"
        print(f"  {name:<58} {hot_s:<4} {k.reg:>4} {k.local:>6} {k.stack:>6} {k.smem:>7}  {src}")


def print_comparison(baseline_path: Path, cur_kernels: list[KernelRes]) -> None:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_by_name = {k["short_name"]: k for k in base.get("kernels", [])}
    cur_by_name = {k.short_name: k for k in cur_kernels}
    print(f"\n=== COMPARISON vs BASELINE ({baseline_path}) ===")
    b_sum = base.get("summary", {})
    c_hot_stack = sum(1 for k in cur_kernels if k.hot and k.stack > 0)
    c_all_stack = sum(1 for k in cur_kernels if k.stack > 0)
    c_tot_stack = sum(k.stack for k in cur_kernels)
    print(
        f"  Hot STACK>0 kernels: {b_sum.get('hot_stack_nonzero', '?')} -> {c_hot_stack} | "
        f"All STACK>0 kernels: {b_sum.get('all_stack_nonzero', '?')} -> {c_all_stack} | "
        f"Total STACK bytes: {b_sum.get('total_stack_bytes', '?')} -> {c_tot_stack}"
    )
    diffs = []
    for name in sorted(set(base_by_name) | set(cur_by_name)):
        bk = base_by_name.get(name)
        ck = cur_by_name.get(name)
        bs = bk["stack"] if bk else 0
        cs = ck.stack if ck else 0
        bl = bk["local"] if bk else 0
        cl = ck.local if ck else 0
        if bs != cs or bl != cl:
            diffs.append((name, bl, cl, bs, cs))
    for name, bl, cl, bs, cs in diffs[:40]:
        print(f"  {name:<58} LOCAL: {bl:>4}->{cl:<4}  STACK: {bs:>5}->{cs:<5} ({cs - bs:+d})")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Wave 2 sm_121a SASS/PTX gatekeeper: REG/LOCAL/STACK/SMEM, odd-UR LDGSTS, and TMA async-proxy fences."
    )
    ap.add_argument("targets", nargs="*", help="ELF binary (e.g. dsgb10_rank), .cu.o file, or build directory")
    ap.add_argument("--cuobjdump", default="", help="Path to cuobjdump binary")
    ap.add_argument(
        "--hot-patterns",
        default="",
        help="Comma-separated hot kernel name prefixes/patterns (default: Wave 2 hot kernel list)",
    )
    ap.add_argument("--all", action="store_true", help="Print full table for every kernel")
    ap.add_argument("--no-sass", action="store_true", help="Skip cuobjdump --dump-sass audit")
    ap.add_argument("--no-ptx", action="store_true", help="Skip cuobjdump --dump-ptx TMA-fence audit")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel cuobjdump worker count")
    ap.add_argument("--strict-all-stack", action="store_true", help="Fail if ANY kernel (hot or cold) has STACK > 0")
    ap.add_argument("--allow-hot-stack", action="store_true", help="Report hot STACK > 0 without failing exit code")
    ap.add_argument("--no-occupancy-gate", action="store_true", help="Report k_gemm16/k_moe_down_p reg-ceiling violations without failing")
    ap.add_argument("--report-only", action="store_true", help="Always exit 0 after printing scorecard")
    ap.add_argument("--json", default="", help="Write full JSON scorecard to path")
    ap.add_argument("--compare", default="", help="Compare against a baseline JSON scorecard")
    ap.add_argument("--self-test", action="store_true", help="Run built-in parser/hazard self-test")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.targets:
        ap.error("Provide at least one binary, .cu.o file, or directory (or --self-test).")

    cuobjdump = find_tool(
        args.cuobjdump,
        "cuobjdump",
        ["/usr/local/cuda-13.0/bin/cuobjdump", "/usr/local/cuda/bin/cuobjdump"],
    )
    if not cuobjdump:
        print("ERROR: cuobjdump not found in PATH or /usr/local/cuda-13.0/bin", file=sys.stderr)
        return 2
    cppfilt = find_tool("", "c++filt", ["/usr/bin/c++filt"])

    hot_patterns = (
        [p.strip() for p in args.hot_patterns.split(",") if p.strip()]
        if args.hot_patterns
        else list(DEFAULT_HOT_PATTERNS)
    )

    try:
        files = discover_targets(args.targets)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not files:
        print("ERROR: No binary or .cu.o files found in targets.", file=sys.stderr)
        return 2

    all_kernels: list[KernelRes] = []
    total_ldgsts = 0
    total_ur_hist: dict[str, int] = {}
    all_ldgsts_hazards: list[LdgstsHazard] = []
    total_tma = TmaStats()
    all_tma_hazards: list[TmaFenceHazard] = []

    workers = max(1, min(args.jobs, len(files)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(audit_target, f, cuobjdump, cppfilt, hot_patterns, not args.no_sass, not args.no_ptx)
            for f in files
        ]
        for fut in futs:
            ks, n_ldg, uh, hz, ts, thz = fut.result()
            all_kernels.extend(ks)
            total_ldgsts += n_ldg
            for k, v in uh.items():
                total_ur_hist[k] = total_ur_hist.get(k, 0) + v
            all_ldgsts_hazards.extend(hz)
            merge_tma_stats(total_tma, ts)
            all_tma_hazards.extend(thz)

    if not all_kernels:
        print("ERROR: cuobjdump found 0 CUDA kernels across provided targets.", file=sys.stderr)
        return 2

    local_bad = sorted([k for k in all_kernels if k.local > 0], key=lambda x: (-x.local, x.short_name))
    hot_kernels = sorted([k for k in all_kernels if k.hot], key=lambda x: (-x.stack, -x.reg, x.short_name))
    hot_local_bad = [k for k in hot_kernels if k.local > 0]
    hot_stack_bad = [k for k in hot_kernels if k.stack > 0]
    all_stack_bad = sorted([k for k in all_kernels if k.stack > 0], key=lambda x: (-x.stack, -x.reg, x.short_name))
    occ_checked, occ_hazards = check_occupancy_ceilings(all_kernels)

    summary = {
        "targets_scanned": len(files),
        "total_kernels": len(all_kernels),
        "hot_kernels": len(hot_kernels),
        "local_nonzero": len(local_bad),
        "hot_local_nonzero": len(hot_local_bad),
        "total_local_bytes": sum(k.local for k in all_kernels),
        "hot_stack_nonzero": len(hot_stack_bad),
        "hot_stack_bytes": sum(k.stack for k in hot_kernels),
        "all_stack_nonzero": len(all_stack_bad),
        "total_stack_bytes": sum(k.stack for k in all_kernels),
        "max_reg": max(k.reg for k in all_kernels),
        "max_smem": max(k.smem for k in all_kernels),
        "sass_checked": not args.no_sass,
        "ptx_checked": not args.no_ptx,
        "total_ldgsts_instructions": total_ldgsts,
        "ldgsts_ur_histogram": dict(sorted(total_ur_hist.items())),
        "odd_ur_ldgsts_hazards": len(all_ldgsts_hazards),
        "tma_stats": asdict(total_tma),
        "tma_fence_hazards": len(all_tma_hazards),
        "occupancy_guarded_kernels": occ_checked,
        "occupancy_reg_hazards": len(occ_hazards),
    }

    print("================================================================================")
    print("WAVE 2 CUDA sm_121a SASS, REGISTER-SPILL & TMA-FENCE SCORECARD")
    print("================================================================================")
    print(f"  Targets scanned          : {summary['targets_scanned']} ({', '.join(args.targets)})")
    print(f"  Total CUDA kernels       : {summary['total_kernels']} (hot tracked: {summary['hot_kernels']})")
    print(
        f"  LOCAL > 0 kernels        : {summary['local_nonzero']} "
        f"(hot: {summary['hot_local_nonzero']}, total {summary['total_local_bytes']} B) [GATE: == 0]"
    )
    print(f"  Hot STACK > 0 kernels    : {summary['hot_stack_nonzero']} (total {summary['hot_stack_bytes']} B) [GATE: == 0]")
    print(f"  All STACK > 0 kernels    : {summary['all_stack_nonzero']} (total {summary['total_stack_bytes']} B)")
    print(f"  Peak REG / Peak SMEM     : {summary['max_reg']} regs / {summary['max_smem']} B")
    if not args.no_sass:
        print(f"  Total LDGSTS audited     : {summary['total_ldgsts_instructions']}")
        print(f"  Odd-UR LDGSTS hazards    : {summary['odd_ur_ldgsts_hazards']} [GATE: == 0]")
        if total_ur_hist:
            hist_str = ", ".join(f"{k}:{v}" for k, v in sorted(total_ur_hist.items()))
            print(f"  LDGSTS UR distribution   : {hist_str}")
        print(
            f"  SASS TMA/Bulk ops        : shared_bulk={total_tma.sass_bulk_shared_ops}, "
            f"l2_prefetch={total_tma.sass_bulk_prefetch_ops}, "
            f"mbar_arrive={total_tma.sass_mbar_arrive_ops}, "
            f"fence_async_s={total_tma.sass_fence_async_s_ops}, "
            f"bulk+mbar_kernels={total_tma.sass_kernels_with_bulk_and_mbar}"
        )
    if not args.no_ptx:
        print(
            f"  PTX cp.async.bulk ops    : shared_bulk={total_tma.ptx_bulk_shared_ops}, "
            f"l2_prefetch={total_tma.ptx_bulk_prefetch_ops}, "
            f"mbar_arrive={total_tma.ptx_mbar_arrive_ops}, "
            f"fence_proxy={total_tma.ptx_fence_async_ops}, "
            f"bulk+mbar_entries={total_tma.ptx_entries_with_bulk_and_mbar}"
        )
    print(f"  TMA async-fence hazards  : {summary['tma_fence_hazards']} [GATE: == 0]")
    print(
        f"  Occupancy reg ceilings   : {summary['occupancy_guarded_kernels']} guarded kernels (k_gemm16/k_moe_down_p + comm), "
        f"{summary['occupancy_reg_hazards']} violations [GATE: == 0]"
    )

    if local_bad:
        print_table("VIOLATION: LOCAL > 0 KERNELS", local_bad)
    print_table("HOT KERNELS WITH STACK > 0", hot_stack_bad)
    non_hot_stack = [k for k in all_stack_bad if not k.hot]
    if non_hot_stack:
        print_table("OTHER (NON-HOT) KERNELS WITH STACK > 0", non_hot_stack)
    if args.all:
        print_table("ALL KERNELS", sorted(all_kernels, key=lambda x: (-x.local, -x.stack, -x.reg, x.short_name)))

    if all_ldgsts_hazards:
        print(f"\n=== VIOLATION: ODD-UR LDGSTS HAZARDS ({len(all_ldgsts_hazards)}) ===")
        for h in all_ldgsts_hazards[:50]:
            print(f"  {h.short_name} [{h.ur_reg}]: {h.line}")

    if occ_hazards:
        print(f"\n=== VIOLATION: OCCUPANCY REGISTER-CEILING REGRESSIONS ({len(occ_hazards)}) ===")
        for h in occ_hazards[:50]:
            print(
                f"  [{h.rule_id}] {h.short_name}: REG={h.reg} (ceiling {h.max_regs}), "
                f"STACK={h.stack} (ceiling {h.max_stack}) | {h.rationale}"
            )

    if all_tma_hazards:
        print(f"\n=== VIOLATION: TMA / ASYNC-BULK FENCE HAZARDS ({len(all_tma_hazards)}) ===")
        for h in all_tma_hazards[:50]:
            print(
                f"  [{h.layer}] {h.short_name} (bulk={h.bulk_count}, arrive={h.arrive_count}, fence={h.fence_count}): "
                f"{h.reason} | op: {h.sample_op}"
            )

    if args.compare:
        print_comparison(Path(args.compare), all_kernels)

    gate_fail_reasons: list[str] = []
    if local_bad:
        gate_fail_reasons.append(f"{len(local_bad)} kernels with LOCAL > 0")
    if all_ldgsts_hazards:
        gate_fail_reasons.append(f"{len(all_ldgsts_hazards)} odd-UR LDGSTS hazards")
    if all_tma_hazards:
        gate_fail_reasons.append(f"{len(all_tma_hazards)} TMA/async-bulk missing-fence hazards")
    if hot_stack_bad and not args.allow_hot_stack:
        gate_fail_reasons.append(f"{len(hot_stack_bad)} hot kernels with STACK > 0")
    if occ_hazards and not args.no_occupancy_gate:
        gate_fail_reasons.append(f"{len(occ_hazards)} k_gemm16/k_moe_down_p occupancy reg-ceiling regressions")
    if args.strict_all_stack and all_stack_bad:
        gate_fail_reasons.append(f"{len(all_stack_bad)} total kernels with STACK > 0 (--strict-all-stack)")

    passed = len(gate_fail_reasons) == 0
    print("\n================================================================================")
    if passed:
        if hot_stack_bad and args.allow_hot_stack:
            print(
                f"GATE VERDICT: PASS (0 LOCAL spills, 0 odd-UR LDGSTS, 0 TMA-fence hazards; "
                f"{len(hot_stack_bad)} hot STACK > 0 allowed by --allow-hot-stack)"
            )
        else:
            print(
                "GATE VERDICT: PASS (0 LOCAL spills, 0 hot STACK spills, 0 odd-UR LDGSTS, "
                "0 TMA-fence hazards, 0 occupancy regressions)"
            )
    else:
        print("GATE VERDICT: FAIL -> " + "; ".join(gate_fail_reasons))
    print("================================================================================")

    if args.json:
        out_p = Path(args.json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pass": passed,
            "fail_reasons": gate_fail_reasons,
            "hot_patterns": hot_patterns,
            "summary": summary,
            "odd_ur_hazards": [asdict(h) for h in all_ldgsts_hazards],
            "tma_fence_hazards": [asdict(h) for h in all_tma_hazards],
            "occupancy_hazards": [asdict(h) for h in occ_hazards],
            "kernels": [asdict(k) for k in all_kernels],
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON scorecard written to {out_p}")

    return 0 if (passed or args.report_only) else 1


if __name__ == "__main__":
    sys.exit(main())
