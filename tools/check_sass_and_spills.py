#!/usr/bin/env python3
"""
Permanent CUDA Binary SASS & Register-Spill Gatekeeper (sm_121a / CUDA 13.0)
=============================================================================
Audits any CUDA executable (e.g. `dsgb10_rank`), relocatable `.cu.o` file, or
build directory containing `.cu.o` objects using:
  1. `cuobjdump --dump-resource-usage` -> exact REG, LOCAL, STACK, SHARED (SMEM)
     for every device kernel in every fatbin.
  2. `cuobjdump --dump-sass` -> full SASS inspection enforcing 0 odd-UR `LDGSTS`
     hazards (ptxas 13.0 sm_121a `desc[UR<odd>]` / `[UR<odd>.64]` illegal
     instruction bug).

Gate Policies (default):
  - HARD FAIL if ANY kernel has `LOCAL > 0`.
  - HARD FAIL if ANY `LDGSTS` instruction uses an odd 64-bit uniform register
    descriptor/address pair (`desc[UR1]`, `desc[UR3]`, `[UR5.64]`, ...).
  - HARD FAIL if ANY hot kernel (`k_gemv_fp8`, `k_moe_up`, `k_moe_down`,
    `k_router_topk`, `k_rmsnorm_*`, `k_sample`, `score_p_kernel`,
    `markov_wide_kernel`) has `STACK > 0` (unless `--allow-hot-stack` or
    `--report-only` is passed).
  - Optional `--strict-all-stack` fails on ANY kernel with `STACK > 0`.
  - Optional `--json <out.json>` writes a machine-readable scorecard and
    `--compare <baseline.json>` prints exact Wave-over-Wave spill deltas.
"""

from __future__ import annotations

import argparse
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
    "k_moe_up",
    "k_moe_down",
    "k_router_topk",
    "k_rmsnorm",
    "k_sample",
    "score_p_kernel",
    "markov_wide_kernel",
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
    # Strip anonymous namespace boilerplate FIRST so its '(' does not truncate the kernel name!
    s = demangled.strip()
    s = re.sub(r"\(anonymous namespace\)::", "", s)
    s = re.sub(r"_GLOBAL__N__[0-9a-fA-F_]+::", "", s)
    # Drop parameter list from the first '(' not inside '<...>'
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
    # Strip return type prefix if present (e.g. "void ns::foo<1>")
    if " " in head:
        # Take last whitespace-separated token outside template brackets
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
    # Remove anonymous namespace boilerplate
    head = re.sub(r"\(anonymous namespace\)::", "", head)
    head = re.sub(r"_GLOBAL__N__[0-9a-fA-F_]+::", "", head)
    return head


def match_hot_pattern(mangled: str, short_name: str, patterns: list[str]) -> str:
    # Match against clean function base name (strip namespace & template args) as well as full short/mangled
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


def parse_sass_ldgsts(
    lines: Iterable[str], target_label: str, cppfilt: str
) -> tuple[int, dict[str, int], list[LdgstsHazard]]:
    """Stream SASS lines; return (total_ldgsts, ur_histogram, odd_ur_hazards)."""
    cur_fn = "<unknown>"
    total_ldgsts = 0
    ur_hist: dict[str, int] = {}
    raw_hazards: list[tuple[str, str, str]] = []

    for line in lines:
        m_fn = RE_SASS_FUNC.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            continue
        if "LDGSTS" not in line or not RE_LDGSTS_LINE.search(line):
            continue
        total_ldgsts += 1
        # Check descriptor / 64-bit uniform register pairs first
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
        # Also catch any other odd UR on LDGSTS (defensive check)
        if not flagged:
            for num_s in RE_ANY_UR.findall(line):
                num = int(num_s)
                if num % 2 == 1:
                    tag = f"UR{num}"
                    ur_hist[tag] = ur_hist.get(tag, 0) + 1
                    raw_hazards.append((cur_fn, tag, line.strip()))

    dem_map = demangle_batch([h[0] for h in raw_hazards], cppfilt)
    hazards = [
        LdgstsHazard(
            target=target_label,
            function=fn,
            short_name=shorten_demangled(dem_map.get(fn, fn)),
            ur_reg=ur,
            line=ln,
        )
        for fn, ur, ln in raw_hazards
    ]
    return total_ldgsts, ur_hist, hazards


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
                # Fallback: any .o or .a or executable ELF in dir
                for cand in sorted(p.rglob("*")):
                    if cand.is_file() and (cand.suffix in (".o", ".a", ".so") or os.access(cand, os.X_OK)):
                        files.append(cand)
    return files


def audit_target(
    path: Path, cuobjdump: str, cppfilt: str, hot_patterns: list[str], check_sass: bool
) -> tuple[list[KernelRes], int, dict[str, int], list[LdgstsHazard]]:
    res_proc = subprocess.run(
        [cuobjdump, "--dump-resource-usage", str(path)],
        text=True,
        capture_output=True,
    )
    # Non-CUDA .o files produce empty stdout or "does not contain any device code"
    kernels = parse_resource_usage(res_proc.stdout, str(path), cppfilt, hot_patterns)
    if not kernels:
        return [], 0, {}, []

    total_ldgsts = 0
    ur_hist: dict[str, int] = {}
    hazards: list[LdgstsHazard] = []
    if check_sass:
        # Stream cuobjdump --dump-sass so 45MB+ binaries never blow up RAM
        proc = subprocess.Popen(
            [cuobjdump, "--dump-sass", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
        )
        assert proc.stdout is not None
        total_ldgsts, ur_hist, hazards = parse_sass_ldgsts(proc.stdout, str(path), cppfilt)
        _, stderr_txt = proc.communicate()
        if proc.returncode != 0 and not total_ldgsts and stderr_txt.strip():
            print(f"WARNING: cuobjdump --dump-sass on {path} exited {proc.returncode}: {stderr_txt.strip()}", file=sys.stderr)
    return kernels, total_ldgsts, ur_hist, hazards


def run_self_test() -> int:
    """Verify parser and odd-UR LDGSTS + LOCAL + hot-STACK detectors on synthetic inputs."""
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
    ]
    tot, hist, haz = parse_sass_ldgsts(sample_sass, "selftest.o", "")
    assert tot == 5, f"expected 5 LDGSTS, got {tot}"
    assert len(haz) == 2, f"expected 2 odd-UR hazards, got {len(haz)}: {haz}"
    assert haz[0].ur_reg == "desc[UR1]" and haz[1].ur_reg == "[UR7.64]"
    print("SELF-TEST PASS: resource parser, hot-kernel matcher, LOCAL/STACK flags, and odd-UR LDGSTS detector verified.")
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
        description="Audit CUDA binaries / .cu.o dirs for REG, LOCAL, STACK, SMEM and odd-UR LDGSTS hazards."
    )
    ap.add_argument("targets", nargs="*", help="ELF binary (e.g. dsgb10_rank), .cu.o file, or build directory")
    ap.add_argument("--cuobjdump", default="", help="Path to cuobjdump binary")
    ap.add_argument(
        "--hot-patterns",
        default="",
        help="Comma-separated hot kernel name prefixes/patterns (default: Wave 1F hot kernel list)",
    )
    ap.add_argument("--all", action="store_true", help="Print full table for every kernel")
    ap.add_argument("--no-sass", action="store_true", help="Skip cuobjdump --dump-sass LDGSTS check")
    ap.add_argument("--strict-all-stack", action="store_true", help="Fail if ANY kernel (hot or cold) has STACK > 0")
    ap.add_argument("--allow-hot-stack", action="store_true", help="Report hot STACK > 0 without failing exit code")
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
    all_hazards: list[LdgstsHazard] = []

    for f in files:
        ks, n_ldg, uh, hz = audit_target(f, cuobjdump, cppfilt, hot_patterns, not args.no_sass)
        all_kernels.extend(ks)
        total_ldgsts += n_ldg
        for k, v in uh.items():
            total_ur_hist[k] = total_ur_hist.get(k, 0) + v
        all_hazards.extend(hz)

    if not all_kernels:
        print("ERROR: cuobjdump found 0 CUDA kernels across provided targets.", file=sys.stderr)
        return 2

    local_bad = sorted([k for k in all_kernels if k.local > 0], key=lambda x: (-x.local, x.short_name))
    hot_kernels = sorted([k for k in all_kernels if k.hot], key=lambda x: (-x.stack, -x.reg, x.short_name))
    hot_stack_bad = [k for k in hot_kernels if k.stack > 0]
    all_stack_bad = sorted([k for k in all_kernels if k.stack > 0], key=lambda x: (-x.stack, -x.reg, x.short_name))

    summary = {
        "targets_scanned": len(files),
        "total_kernels": len(all_kernels),
        "hot_kernels": len(hot_kernels),
        "local_nonzero": len(local_bad),
        "total_local_bytes": sum(k.local for k in all_kernels),
        "hot_stack_nonzero": len(hot_stack_bad),
        "hot_stack_bytes": sum(k.stack for k in hot_kernels),
        "all_stack_nonzero": len(all_stack_bad),
        "total_stack_bytes": sum(k.stack for k in all_kernels),
        "max_reg": max(k.reg for k in all_kernels),
        "max_smem": max(k.smem for k in all_kernels),
        "sass_checked": not args.no_sass,
        "total_ldgsts_instructions": total_ldgsts,
        "ldgsts_ur_histogram": dict(sorted(total_ur_hist.items())),
        "odd_ur_ldgsts_hazards": len(all_hazards),
    }

    print("================================================================================")
    print("CUDA SASS & REGISTER-SPILL SCORECARD")
    print("================================================================================")
    print(f"  Targets scanned          : {summary['targets_scanned']} ({', '.join(args.targets)})")
    print(f"  Total CUDA kernels       : {summary['total_kernels']} (hot tracked: {summary['hot_kernels']})")
    print(f"  LOCAL > 0 kernels        : {summary['local_nonzero']} (total {summary['total_local_bytes']} B) [GATE: == 0]")
    print(f"  Hot STACK > 0 kernels    : {summary['hot_stack_nonzero']} (total {summary['hot_stack_bytes']} B) [GATE: == 0]")
    print(f"  All STACK > 0 kernels    : {summary['all_stack_nonzero']} (total {summary['total_stack_bytes']} B)")
    print(f"  Peak REG / Peak SMEM     : {summary['max_reg']} regs / {summary['max_smem']} B")
    if not args.no_sass:
        print(f"  Total LDGSTS audited     : {summary['total_ldgsts_instructions']}")
        print(f"  Odd-UR LDGSTS hazards    : {summary['odd_ur_ldgsts_hazards']} [GATE: == 0]")
        if total_ur_hist:
            hist_str = ", ".join(f"{k}:{v}" for k, v in sorted(total_ur_hist.items()))
            print(f"  LDGSTS UR distribution   : {hist_str}")

    if local_bad:
        print_table("VIOLATION: LOCAL > 0 KERNELS", local_bad)
    print_table("HOT KERNELS SCORECARD", hot_kernels)
    non_hot_stack = [k for k in all_stack_bad if not k.hot]
    if non_hot_stack:
        print_table("OTHER (NON-HOT) KERNELS WITH STACK > 0", non_hot_stack)
    if args.all:
        print_table("ALL KERNELS", sorted(all_kernels, key=lambda x: (-x.local, -x.stack, -x.reg, x.short_name)))

    if all_hazards:
        print(f"\n=== VIOLATION: ODD-UR LDGSTS HAZARDS ({len(all_hazards)}) ===")
        for h in all_hazards[:50]:
            print(f"  {h.short_name} [{h.ur_reg}]: {h.line}")

    if args.compare:
        print_comparison(Path(args.compare), all_kernels)

    gate_fail_reasons: list[str] = []
    if local_bad:
        gate_fail_reasons.append(f"{len(local_bad)} kernels with LOCAL > 0")
    if all_hazards:
        gate_fail_reasons.append(f"{len(all_hazards)} odd-UR LDGSTS hazards")
    if hot_stack_bad and not args.allow_hot_stack:
        gate_fail_reasons.append(f"{len(hot_stack_bad)} hot kernels with STACK > 0")
    if args.strict_all_stack and all_stack_bad:
        gate_fail_reasons.append(f"{len(all_stack_bad)} total kernels with STACK > 0 (--strict-all-stack)")

    passed = len(gate_fail_reasons) == 0
    print("\n================================================================================")
    if passed:
        if hot_stack_bad and args.allow_hot_stack:
            print(f"GATE VERDICT: PASS (0 LOCAL spills, 0 odd-UR LDGSTS hazards; {len(hot_stack_bad)} hot STACK > 0 allowed by --allow-hot-stack)")
        else:
            print("GATE VERDICT: PASS (0 LOCAL spills, 0 hot STACK spills, 0 odd-UR LDGSTS hazards)")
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
            "odd_ur_hazards": [asdict(h) for h in all_hazards],
            "kernels": [asdict(k) for k in all_kernels],
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"JSON scorecard written to {out_p}")

    return 0 if (passed or args.report_only) else 1


if __name__ == "__main__":
    sys.exit(main())
