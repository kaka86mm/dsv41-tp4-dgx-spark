#!/usr/bin/env python3
"""Cold prefill & warm prefix-cached TTFT sweep (4K -> 1M tokens) for OpenAI-compatible endpoints.

Standardized default ladder:
  4K, 8K, 16K, 32K, 64K, 128K, 256K, 512K, 1M
  - Standard (--depths default): 4096,8192,16384,32768,65536,131072,262144,524288,1048576
  - Chunk-aligned (--aligned):   3950,7900,15700,31500,63000,126000,252000,504000,1010000
    (lands tokenized prompt right below exact 4K/8K/16K..1M chunk boundaries on DeepSeek tokenizer)

Backward-compatible with all prior --depths / --warm-depth / --out CLI invocations and JSON schema
("model", "cold", "warm"), while additionally recording "warm_points" for 4K, 8K, and --warm-depth.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_DEPTHS = "4096,8192,16384,32768,65536,131072,262144,524288,1048576"

ALIGNED_DEPTH_MAP: dict[int, int] = {
    4096: 3950,
    8192: 7900,
    16384: 15700,
    32768: 31500,
    65536: 63000,
    131072: 126000,
    262144: 252000,
    524288: 504000,
    1048576: 1010000,
}

DEPTH_LABELS: dict[int, str] = {
    3950: "4K",
    4096: "4K",
    7900: "8K",
    8192: "8K",
    15700: "16K",
    16384: "16K",
    31500: "32K",
    32768: "32K",
    63000: "64K",
    65536: "64K",
    126000: "128K",
    131072: "128K",
    252000: "256K",
    262144: "256K",
    504000: "512K",
    524288: "512K",
    1010000: "1M",
    1024000: "1M",
    1048576: "1M",
}


def depth_label(d: int) -> str:
    if d in DEPTH_LABELS:
        return DEPTH_LABELS[d]
    if d >= 1000000:
        return f"{d / 1048576.0:.2f}M"
    if d >= 1024:
        return f"{round(d / 1024)}K"
    return str(d)


def build_unique_text(target_tokens: int, seed: int) -> str:
    """Build deterministic high-entropy text (prevents prefix hits across depths and defeats copy-collapse)."""
    rng = random.Random(seed)
    words = [
        "kernel", "matrix", "tensor", "router", "expert", "prefill", "decode", "memory",
        "fabric", "socket", "stream", "buffer", "cache", "vector", "scalar", "stride",
        "layout", "offset", "packet", "signal", "metric", "sample", "window", "cursor",
        "branch", "shader", "thread", "blocks", "shared", "global", "atomic", "reduce",
        "normed", "scaled", "packed", "sparse", "routed", "merged", "prefix", "suffix",
        "beacon", "cipher", "delta", "epoch", "frame", "graph", "index", "layer",
    ]
    # ~1.35 tokens per word+space; overshoot slightly or tune cleanly via --aligned
    n_words = max(100, int(target_tokens * 0.76))
    parts = [f"SESSION_NONCE_{seed}_{target_tokens}: "]
    for i in range(n_words):
        parts.append(words[rng.randrange(len(words))])
        if (i + 1) % 24 == 0:
            parts.append(f" #{seed}-{i}.\n")
        else:
            parts.append(" ")
    parts.append("\nReply with the single word OK.")
    return "".join(parts)


def run_one(url: str, api_key: str, model: str, text: str, max_tokens: int = 16, timeout: float = 600.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    hdrs = {"Content-Type": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    t0 = time.perf_counter()
    t_first = None
    usage: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            val = line[5:].strip()
            if not val or val == "[DONE]":
                continue
            evt = json.loads(val)
            if evt.get("usage"):
                usage = evt["usage"]
            ch = evt.get("choices") or []
            if ch and t_first is None:
                delta = ch[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    t_first = time.perf_counter()
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    pt = int(usage.get("prompt_tokens", 0) or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    tps = pt / ttft_s if ttft_s > 0 else 0.0
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft_s, 4),
        "prefill_tok_s": round(tps, 1),
        "wall_s": round(t_end - t0, 4),
    }


def resolve_depths(raw: str, aligned: bool) -> list[int]:
    depths = [int(x) for x in raw.split(",") if x.strip()]
    if aligned:
        depths = [ALIGNED_DEPTH_MAP.get(d, d) for d in depths]
    return depths


def resolve_warm_depths(raw_warm_depths: str, warm_depth: int, depths: list[int], aligned: bool) -> tuple[int, list[int]]:
    eff_warm_depth = ALIGNED_DEPTH_MAP.get(warm_depth, warm_depth) if aligned else warm_depth
    if eff_warm_depth not in depths and warm_depth in depths:
        eff_warm_depth = warm_depth

    if raw_warm_depths.strip().lower() in ("", "auto"):
        candidates = [4096, 8192, warm_depth]
    elif raw_warm_depths.strip().lower() in ("none", "off", "0"):
        candidates = [warm_depth] if warm_depth > 0 else []
    else:
        candidates = [int(x) for x in raw_warm_depths.split(",") if x.strip()]
        if warm_depth > 0 and warm_depth not in candidates and eff_warm_depth not in candidates:
            candidates.append(warm_depth)

    resolved: list[int] = []
    for c in candidates:
        ec = ALIGNED_DEPTH_MAP.get(c, c) if aligned else c
        if ec in depths and ec not in resolved:
            resolved.append(ec)
        elif c in depths and c not in resolved:
            resolved.append(c)
    return eff_warm_depth, resolved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--depths", default=DEFAULT_DEPTHS)
    ap.add_argument(
        "--aligned",
        action="store_true",
        help="Map standard power-of-2 depths (4096..1048576) to chunk-aligned targets (3950,7900,15700..1010000).",
    )
    ap.add_argument("--warm-depth", type=int, default=131072)
    ap.add_argument(
        "--warm-depths",
        default="auto",
        help="Comma-separated depths for warm prefix-cached probes ('auto' = 4K, 8K, and --warm-depth when present).",
    )
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    depths = resolve_depths(args.depths, args.aligned)
    eff_warm_depth, warm_targets = resolve_warm_depths(args.warm_depths, args.warm_depth, depths, args.aligned)
    base_seed = int(time.time()) % 100000
    rows: list[dict[str, Any]] = []
    warm_points: list[dict[str, Any]] = []
    warm_primary: dict[str, Any] | None = None

    for idx, d in enumerate(depths):
        txt = build_unique_text(d, base_seed + idx * 17)
        req_timeout = max(args.timeout, 900.0 if d >= 500000 else args.timeout)
        r = run_one(args.url, args.api_key, args.model, txt, max_tokens=args.max_tokens, timeout=req_timeout)
        r["target_depth"] = d
        r["depth_label"] = depth_label(d)
        rows.append(r)
        print(
            f"cold {r['depth_label']:>4s} ({d:7d}) -> actual={r['prompt_tokens']:7d} tok (cached={r['cached_tokens']:6d}) | "
            f"TTFT={r['ttft_s']:6.2f}s | {r['prefill_tok_s']:8.1f} tok/s",
            flush=True,
        )
        # Run warm probe immediately after cold while prefix is hot in VRAM/session store (especially for 4K/8K)
        if d in warm_targets:
            warm_probe = txt[:-30] + "\nExtra suffix check: confirm receipt with OK."
            w = run_one(args.url, args.api_key, args.model, warm_probe, max_tokens=args.max_tokens, timeout=req_timeout)
            w["target_depth"] = d
            w["depth_label"] = depth_label(d)
            warm_points.append(w)
            print(
                f"WARM {w['depth_label']:>4s} ({d:7d}) -> actual={w['prompt_tokens']:7d} tok (cached={w['cached_tokens']:6d}) | "
                f"TTFT={w['ttft_s']*1000:.1f} ms",
                flush=True,
            )
            if d == eff_warm_depth:
                warm_primary = w

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": args.model,
        "aligned": bool(args.aligned),
        "cold": rows,
        "warm": warm_primary,
        "warm_points": warm_points,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

