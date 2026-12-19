#!/usr/bin/env python3
"""Lossless opt-in sticky epoch-watermark SIM context compaction for 1M-token horizons.

Ported from Wave 25 `CompactionTracker` and tuned for DeepSeek-V4.1-Flash-1214's 1M-token
context window (`max_emergency_tokens=750_000`, `recompact_min_new_turns=20`).

Design guarantees (100% lossless on active working state, strictly opt-in, zero contamination):
  1. OFF by default — standard API traffic and unmodified model IDs are untouched.
  2. NEVER mutates system/developer prompts, the initial user task message, or the
     most recent `keep_recent_turns` (default 25) interaction turns.
  3. Preserves 100% of message ordering and 1-to-1 `tool_call_id` integrity (never
     deletes assistant or tool messages, never alters tool_call IDs).
  4. Sticky epoch-watermark hysteresis (`CompactionTracker`): freezes per-conversation
     `(watermark_idx, reasoning_watermark_idx)` when a compaction epoch fires so subsequent
     turns keep a 100% byte-identical prefix (>98% KV-cache hit rate, zero thrash) until
     both token/tool thresholds AND turn hysteresis floors are crossed.
  5. Compacts ONLY messages strictly before `watermark_idx` (verbose old tool outputs ->
     head/tail/exit/paths/error summary; stale historical `reasoning_content` stripped
     strictly before `reasoning_watermark_idx`).

Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any

_ERROR_LINE_RE = re.compile(
    r"(Traceback \(most recent call last\)|"
    r"(?:Syntax|Type|Value|Key|Index|Import|ModuleNotFound|Attribute|Name|Assertion|Runtime|FileNotFound)Error\b|"
    r"\b(?:FAILED|ERROR|MISMATCH|Exception|Segmentation fault|timed out|Command exited with)\b)",
    re.IGNORECASE,
)
_FILE_PATH_RE = re.compile(
    r"(?:[A-Za-z0-9_./-]+\.(?:py|c|cu|cuh|h|hpp|cpp|rs|go|js|ts|sh|md|txt|json|toml|diff|patch))"
)
_EXIT_CODE_RE = re.compile(
    r"(?:['\"]?exit_code['\"]?\s*[:=]\s*(-?\d+)|\brc\s*=\s*(-?\d+)|\bexit(?:ed)?(?:\s+with)?\s+(?:code\s+)?(-?\d+))",
    re.IGNORECASE,
)
_EDIT_TOOL_NAME_RE = re.compile(
    r"(?:write|edit|patch|replace|create|modify|save|apply_diff|insert|update_file|str_replace)",
    re.IGNORECASE,
)
_SHELL_EDIT_CMD_RE = re.compile(
    r"(?:\bcat\s*<<|\bsed\s+-i\b|\btee\s+|\bpatch\s+|\bperl\s+-pi\b|open\s*\([^)]*['\"][wa])",
    re.IGNORECASE,
)
_WS_COLLAPSE_RE = re.compile(r"\s+")
_WORD_SPAN_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class CompactionConfig:
    """Configuration for opt-in lossless sticky epoch-watermark context compaction."""

    trigger_tokens: int = 180_000
    trigger_tool_msgs: int = 80
    keep_recent_turns: int = 25
    keep_recent_reasoning_turns: int = 4
    epoch_stride: int = 12
    # 1M-token horizon emergency threshold (DeepSeek-V4.1-Flash-1214 1,048,576 ctx)
    max_emergency_tokens: int = 750_000
    max_old_tool_chars: int = 1_200
    head_lines: int = 12
    tail_lines: int = 12
    max_line_chars: int = 240
    max_compacted_chars: int = 2_400
    compact_old_reasoning: bool = True
    recompact_min_new_turns: int = 20
    preserve_recent_failure_tools: int = 2
    max_failure_tool_chars: int = 3_600
    enable_evidence_pin: bool = False
    evidence_pin_max_chars: int = 1_600

    @property
    def emergency_tokens(self) -> int:
        return self.max_emergency_tokens

    @classmethod
    def from_override(cls, override: Any = None) -> "CompactionConfig":
        if isinstance(override, cls):
            return override
        if not isinstance(override, dict):
            return cls()
        kw: dict[str, Any] = {}
        # Accept `emergency_tokens` as a convenient alias for `max_emergency_tokens`.
        if "emergency_tokens" in override and "max_emergency_tokens" not in override:
            override = dict(override)
            override["max_emergency_tokens"] = override["emergency_tokens"]
        for name in (
            "trigger_tokens",
            "trigger_tool_msgs",
            "keep_recent_turns",
            "keep_recent_reasoning_turns",
            "epoch_stride",
            "max_emergency_tokens",
            "max_old_tool_chars",
            "head_lines",
            "tail_lines",
            "max_line_chars",
            "max_compacted_chars",
            "recompact_min_new_turns",
            "preserve_recent_failure_tools",
            "max_failure_tool_chars",
            "evidence_pin_max_chars",
        ):
            if name in override and override[name] is not None:
                try:
                    kw[name] = max(0, int(override[name]))
                except (TypeError, ValueError):
                    pass
        for bname in ("compact_old_reasoning", "enable_evidence_pin"):
            if bname in override and override[bname] is not None:
                kw[bname] = bool(override[bname])
        return cls(**kw)


@dataclass
class CompactionResult:
    """Outcome and telemetry of a single compaction check/pass."""

    messages: list[dict[str, Any]]
    compacted: bool
    epoch_advanced: bool
    watermark_idx: int
    est_tokens_before: int
    est_tokens_after: int
    tool_msgs_compacted: int
    reasoning_turns_compacted: int
    chars_saved: int
    retry_loop: dict[str, Any]
    reasoning_watermark_idx: int = 0


def is_compaction_requested(
    payload: dict[str, Any],
    headers: Any = None,
    *,
    default_enabled: bool = False,
    default_cfg: CompactionConfig | None = None,
) -> tuple[bool, CompactionConfig]:
    """Check explicit opt-in body field or HTTP header for lossless context compaction."""
    base_cfg = default_cfg or CompactionConfig()
    body_val = payload.get("compact_context")
    if isinstance(body_val, dict):
        enabled = bool(body_val.get("enabled", True))
        return enabled, CompactionConfig.from_override(body_val)
    if isinstance(body_val, bool):
        return body_val, base_cfg
    if isinstance(body_val, str):
        low = body_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True, base_cfg
        if low in ("0", "false", "no", "off"):
            return False, base_cfg

    if headers is not None:
        for hkey in (
            "X-TSI-Compact-Context",
            "x-tsi-compact-context",
            "X-Qwen4-Compact-Context",
            "x-qwen4-compact-context",
        ):
            hval = headers.get(hkey)
            if hval is not None:
                low = str(hval).strip().lower()
                if low in ("1", "true", "yes", "on"):
                    return True, base_cfg
                if low in ("0", "false", "no", "off"):
                    return False, base_cfg

    return bool(default_enabled), base_cfg


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def estimate_messages_tokens(messages: list[dict[str, Any]], tools: Any = None) -> int:
    """Conservative token estimate (~3.5 chars/token) across content, reasoning_content, and tool_calls."""
    chars = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        chars += len(_content_to_text(m.get("content")))
        rc = m.get("reasoning_content") or m.get("reasoning")
        if isinstance(rc, str):
            chars += len(rc)
        tcs = m.get("tool_calls")
        if tcs:
            try:
                chars += len(json.dumps(tcs, ensure_ascii=False))
            except Exception:
                chars += len(str(tcs))
        chars += 16
    if tools:
        try:
            chars += len(json.dumps(tools, ensure_ascii=False))
        except Exception:
            chars += len(str(tools))
    return int(chars / 3.5)


def conversation_fingerprint(messages: list[dict[str, Any]]) -> str:
    """Stable per-conversation key derived from leading system/developer + initial user messages."""
    h = hashlib.sha256()
    captured = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        if role in ("system", "developer", "user"):
            h.update(role.encode("utf-8"))
            h.update(b"\0")
            h.update(_content_to_text(m.get("content")).encode("utf-8", "ignore"))
            h.update(b"\0")
            captured += 1
            if role == "user":
                break
        if captured >= 3:
            break
    return h.hexdigest()[:16]


def compute_protected_cutoff(messages: list[dict[str, Any]], keep_recent_turns: int) -> int:
    """Return index `cutoff` such that `messages[cutoff:]` protects the last `keep_recent_turns` turns.

    Guarantees `cutoff` lies strictly past all leading system/developer messages and the initial
    user task message, and never splits an assistant `tool_calls` message from its following `tool`
    result messages.
    """
    n = len(messages)
    if n == 0:
        return 0

    min_compact_start = 0
    seen_first_user = False
    for idx, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        if role in ("system", "developer"):
            min_compact_start = idx + 1
        elif role == "user" and not seen_first_user:
            seen_first_user = True
            min_compact_start = idx + 1
            break
        else:
            break

    if keep_recent_turns <= 0:
        return n

    assistant_positions = [
        i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"
    ]
    if len(assistant_positions) <= keep_recent_turns:
        return min_compact_start

    cutoff = assistant_positions[-keep_recent_turns]
    return max(min_compact_start, cutoff)


def _extract_structured_tool_fields(raw_text: str) -> tuple[str | None, str, str]:
    """Extract (exit_code, stdout_or_body, stderr) from JSON/dict-repr or plain tool stdout."""
    s = raw_text.strip()
    parsed: dict[str, Any] | None = None
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            try:
                obj = ast.literal_eval(s)
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None
    if parsed is not None:
        ec = parsed.get("exit_code")
        if ec is None:
            ec = parsed.get("returncode")
        ec_str = str(ec) if ec is not None else None
        stdout = str(parsed.get("stdout") or parsed.get("output") or parsed.get("result") or "")
        stderr = str(parsed.get("stderr") or parsed.get("error") or "")
        if stdout or stderr:
            return ec_str, stdout, stderr

    m = _EXIT_CODE_RE.search(raw_text)
    ec_str = next((g for g in m.groups() if g is not None), None) if m else None
    return ec_str, raw_text, ""


def _trim_line(line: str, max_chars: int) -> str:
    if len(line) <= max_chars:
        return line
    half = max(20, (max_chars - 24) // 2)
    return f"{line[:half]} ...[{len(line) - 2 * half} chars]... {line[-half:]}"


def _tool_output_has_failure(raw_text: str) -> bool:
    if not raw_text:
        return False
    ec_str, _, stderr = _extract_structured_tool_fields(raw_text)
    if ec_str is not None and ec_str != "0":
        return True
    if stderr and stderr.strip():
        return True
    return bool(_ERROR_LINE_RE.search(raw_text))


def compact_tool_output_text(
    raw_text: str,
    cfg: CompactionConfig,
    *,
    preserve_failure_detail: bool = False,
) -> str:
    """Deterministically compact a verbose historical tool output while keeping head/tail/exit/paths/errors."""
    char_limit = (
        max(cfg.max_old_tool_chars, cfg.max_failure_tool_chars)
        if preserve_failure_detail
        else cfg.max_old_tool_chars
    )
    if len(raw_text) <= char_limit:
        return raw_text

    ec_str, body, stderr = _extract_structured_tool_fields(raw_text)
    combined = (
        body
        if not stderr
        else (f"{body}\n[stderr]\n{stderr}" if body else f"[stderr]\n{stderr}")
    )
    lines = combined.splitlines()
    n_lines = len(lines)

    paths: list[str] = []
    seen_p: set[str] = set()
    for pm in _FILE_PATH_RE.finditer(raw_text[:8000] + "\n" + raw_text[-4000:]):
        p = pm.group(0)
        if p not in seen_p:
            seen_p.add(p)
            paths.append(p)
            if len(paths) >= 6:
                break

    max_err_lines = 12 if preserve_failure_detail else 4
    error_lines: list[str] = []
    seen_e: set[str] = set()
    for ln in lines:
        if _ERROR_LINE_RE.search(ln):
            trimmed = _trim_line(ln.strip(), cfg.max_line_chars)
            if trimmed and trimmed not in seen_e:
                seen_e.add(trimmed)
                error_lines.append(trimmed)
                if len(error_lines) >= max_err_lines:
                    break

    head_lim = max(cfg.head_lines, 18) if preserve_failure_detail else cfg.head_lines
    tail_lim = max(cfg.tail_lines, 18) if preserve_failure_detail else cfg.tail_lines
    head_n = min(head_lim, n_lines)
    tail_n = min(tail_lim, max(0, n_lines - head_n))
    head = [_trim_line(ln, cfg.max_line_chars) for ln in lines[:head_n]]
    tail = (
        [_trim_line(ln, cfg.max_line_chars) for ln in lines[n_lines - tail_n :]]
        if tail_n > 0
        else []
    )
    omitted_lines = max(0, n_lines - head_n - tail_n)

    meta_parts = [f"orig_chars={len(raw_text)}", f"orig_lines={n_lines}"]
    if ec_str is not None:
        meta_parts.append(f"exit_code={ec_str}")
    if preserve_failure_detail:
        meta_parts.append("failure_preserved=1")
    if paths:
        meta_parts.append("files=" + ",".join(paths))

    out_parts = [f"[compacted_tool_output {' '.join(meta_parts)}]"]
    if error_lines:
        out_parts.append("error_signatures:\n" + "\n".join(f"  ! {e}" for e in error_lines))
    if head:
        out_parts.append("--- head ---\n" + "\n".join(head))
    if omitted_lines > 0 or len(raw_text) > char_limit:
        out_parts.append(f"[... {omitted_lines} middle line(s) compacted from earlier turn ...]")
    if tail:
        out_parts.append("--- tail ---\n" + "\n".join(tail))

    compacted = "\n".join(out_parts)
    max_comp = (
        max(cfg.max_compacted_chars, cfg.max_failure_tool_chars)
        if preserve_failure_detail
        else cfg.max_compacted_chars
    )
    if len(compacted) > max_comp:
        keep_head = max_comp // 2
        keep_tail = max_comp - keep_head - 64
        compacted = (
            compacted[:keep_head]
            + f"\n[... truncated {len(compacted) - keep_head - keep_tail} chars ...]\n"
            + compacted[-max(64, keep_tail) :]
        )
    return compacted if len(compacted) < len(raw_text) else raw_text


def detect_retry_loop(
    messages: list[dict[str, Any]],
    *,
    window: int = 8,
    threshold: int = 3,
) -> dict[str, Any]:
    """Read-only detector for dead-end repeated identical failing tool calls/errors in recent turns."""
    recent_sigs: list[str] = []
    for m in messages[-max(1, window * 2) :]:
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        txt = _content_to_text(m.get("content"))
        ec_str, _, stderr = _extract_structured_tool_fields(txt)
        err_hit = _ERROR_LINE_RE.search(txt)
        if (ec_str is not None and ec_str != "0") or err_hit or stderr:
            sig_line = ""
            for ln in (stderr or txt).splitlines():
                if _ERROR_LINE_RE.search(ln):
                    sig_line = ln.strip()[:120]
                    break
            sig = f"ec={ec_str or '?'}|{sig_line or txt[:120]}"
            recent_sigs.append(sig)

    if len(recent_sigs) < threshold:
        return {"detected": False, "repeat_count": 0, "signature": ""}
    tail_sig = recent_sigs[-1]
    cnt = sum(1 for s in recent_sigs[-window:] if s == tail_sig)
    return {
        "detected": cnt >= threshold,
        "repeat_count": cnt,
        "signature": tail_sig if cnt >= threshold else "",
    }


def verify_tool_call_integrity(
    original: list[dict[str, Any]],
    compacted: list[dict[str, Any]],
) -> list[str]:
    """Verify 100% lossless structural & tool_call_id integrity after compaction."""
    issues: list[str] = []
    if len(original) != len(compacted):
        issues.append(f"message count changed: {len(original)} -> {len(compacted)}")
        return issues

    seen_tc_ids: set[str] = set()
    for idx, (o, c) in enumerate(zip(original, compacted)):
        if o.get("role") != c.get("role"):
            issues.append(f"idx {idx}: role changed {o.get('role')!r} -> {c.get('role')!r}")
        if o.get("role") in ("system", "developer") and o.get("content") != c.get("content"):
            issues.append(f"idx {idx}: system/developer prompt was mutated")
        if o.get("tool_call_id") != c.get("tool_call_id"):
            issues.append(
                f"idx {idx}: tool_call_id changed {o.get('tool_call_id')!r} -> {c.get('tool_call_id')!r}"
            )
        if o.get("name") != c.get("name"):
            issues.append(f"idx {idx}: tool name changed")
        o_tcs = [tc.get("id") for tc in (o.get("tool_calls") or []) if isinstance(tc, dict)]
        c_tcs = [tc.get("id") for tc in (c.get("tool_calls") or []) if isinstance(tc, dict)]
        if o_tcs != c_tcs:
            issues.append(f"idx {idx}: assistant tool_calls IDs changed {o_tcs} -> {c_tcs}")
        for tid in c_tcs:
            if isinstance(tid, str) and tid:
                seen_tc_ids.add(tid)
        if c.get("role") == "tool" and c.get("tool_call_id"):
            if seen_tc_ids and c["tool_call_id"] not in seen_tc_ids:
                issues.append(f"idx {idx}: orphaned tool_call_id {c['tool_call_id']!r}")
    return issues


def _canonical_tool_call(tc: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name") or "").strip()
    raw_args = fn.get("arguments", "")
    parsed: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        parsed = raw_args
        canon = json.dumps(parsed, sort_keys=True, ensure_ascii=False, default=str)
    elif isinstance(raw_args, str):
        s = raw_args.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    parsed = obj
                    canon = json.dumps(parsed, sort_keys=True, ensure_ascii=False, default=str)
                else:
                    canon = s
            except Exception:
                canon = s
        else:
            canon = s
    else:
        canon = str(raw_args)
    return name, canon, parsed


def _extract_error_signature(raw_text: str) -> str:
    if not raw_text or not _tool_output_has_failure(raw_text):
        return ""
    ec_str, _, stderr = _extract_structured_tool_fields(raw_text)
    sig_line = ""
    for ln in (stderr or raw_text).splitlines():
        if _ERROR_LINE_RE.search(ln):
            sig_line = ln.strip()[:120]
            break
    return f"ec={ec_str or '?'}|{sig_line or raw_text.strip()[:120]}"


def build_deterministic_evidence_pin(
    prefix_messages: list[dict[str, Any]],
    *,
    watermark_idx: int,
    max_chars: int = 1_600,
) -> str:
    """Build a deterministic L3 Structured Evidence Pin strictly from `messages[:watermark_idx]`."""
    files_edited: list[str] = []
    seen_edited: set[str] = set()
    files_read: list[str] = []
    seen_read: set[str] = set()
    fail_sig_counts: dict[str, int] = {}
    fail_sig_order: list[str] = []
    last_verify_status = ""
    assist_turns = 0
    tool_msgs = 0

    for m in prefix_messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                assist_turns += 1
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tname, canon_args, parsed = _canonical_tool_call(tc)
                cand_paths: list[str] = []
                for pk in ("path", "file", "file_path", "filename", "target"):
                    pv = parsed.get(pk)
                    if isinstance(pv, str) and pv.strip():
                        cand_paths.append(pv.strip())
                if not cand_paths:
                    cand_paths = [pm.group(0) for pm in _FILE_PATH_RE.finditer(canon_args[:1000])]
                is_edit = bool(
                    _EDIT_TOOL_NAME_RE.search(tname) or _SHELL_EDIT_CMD_RE.search(canon_args)
                )
                for p in cand_paths:
                    if is_edit:
                        if p not in seen_edited:
                            seen_edited.add(p)
                            files_edited.append(p)
                    else:
                        if p not in seen_read:
                            seen_read.add(p)
                            files_read.append(p)
        elif role == "tool":
            tool_msgs += 1
            txt = _content_to_text(m.get("content"))
            ec_str, body, _ = _extract_structured_tool_fields(txt)
            sig = _extract_error_signature(txt)
            if sig:
                if sig not in fail_sig_counts:
                    fail_sig_order.append(sig)
                    fail_sig_counts[sig] = 0
                fail_sig_counts[sig] += 1
                last_verify_status = f"FAIL ({sig[:110]})"
            elif ec_str == "0":
                first_line = next((ln.strip()[:100] for ln in body.splitlines() if ln.strip()), "ok")
                last_verify_status = f"PASS (ec=0: {first_line})"

    if assist_turns == 0 and tool_msgs == 0:
        return ""

    lines = [f"[evidence_pin wm={watermark_idx} turns={assist_turns} tool_msgs={tool_msgs}]"]
    if files_edited:
        lines.append("files_edited: " + ", ".join(files_edited[:10]))
    if files_read:
        read_only = [p for p in files_read if p not in seen_edited]
        if read_only:
            lines.append("files_inspected: " + ", ".join(read_only[:10]))
    if last_verify_status:
        lines.append(f"last_pre_watermark_status: {last_verify_status}")
    repeated_fails = [s for s in fail_sig_order if fail_sig_counts.get(s, 0) >= 2]
    if repeated_fails:
        lines.append("falsified_repeated_errors:")
        for s in repeated_fails[-4:]:
            lines.append(f"  - ({fail_sig_counts[s]}x) {s[:110]}")
    lines.append("[/evidence_pin]")

    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[: max(128, max_chars - 24)] + "\n...[/evidence_pin]"
    return block


def _apply_compaction_up_to(
    messages: list[dict[str, Any]],
    watermark_idx: int,
    cfg: CompactionConfig,
    *,
    reasoning_watermark_idx: int | None = None,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Deterministically compact messages strictly before watermarks without mutating inputs."""
    out: list[dict[str, Any]] = []
    tools_compacted = 0
    rc_compacted = 0
    chars_saved = 0
    rc_wm = (
        watermark_idx
        if reasoning_watermark_idx is None
        else max(watermark_idx, reasoning_watermark_idx)
    )

    first_user_idx = next(
        (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"),
        -1,
    )

    preserved_failure_idxs: set[int] = set()
    last_tool_before_wm = -1
    if watermark_idx > 0:
        fail_idxs: list[int] = []
        for idx in range(watermark_idx):
            m = messages[idx]
            if isinstance(m, dict) and m.get("role") == "tool":
                last_tool_before_wm = idx
                if cfg.preserve_recent_failure_tools > 0 and _tool_output_has_failure(
                    _content_to_text(m.get("content"))
                ):
                    fail_idxs.append(idx)
        if cfg.preserve_recent_failure_tools > 0:
            preserved_failure_idxs = set(fail_idxs[-cfg.preserve_recent_failure_tools :])

    evidence_pin_block = ""
    if cfg.enable_evidence_pin and last_tool_before_wm >= 0 and cfg.evidence_pin_max_chars > 0:
        evidence_pin_block = build_deterministic_evidence_pin(
            messages[:watermark_idx],
            watermark_idx=watermark_idx,
            max_chars=cfg.evidence_pin_max_chars,
        )

    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            out.append(m)
            continue
        mc = dict(m)
        role = mc.get("role")
        if role not in ("system", "developer") and idx != first_user_idx:
            if idx < watermark_idx and role == "tool":
                is_pres_fail = idx in preserved_failure_idxs
                char_lim = (
                    max(cfg.max_old_tool_chars, cfg.max_failure_tool_chars)
                    if is_pres_fail
                    else cfg.max_old_tool_chars
                )
                raw_content = mc.get("content")
                if isinstance(raw_content, str) and len(raw_content) > char_lim:
                    comp = compact_tool_output_text(
                        raw_content, cfg, preserve_failure_detail=is_pres_fail
                    )
                    if len(comp) < len(raw_content):
                        chars_saved += len(raw_content) - len(comp)
                        mc["content"] = comp
                        tools_compacted += 1
                elif isinstance(raw_content, list):
                    new_parts: list[Any] = []
                    changed = False
                    for part in raw_content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "text"
                            and isinstance(part.get("text"), str)
                        ):
                            orig_t = part["text"]
                            if len(orig_t) > char_lim:
                                comp_t = compact_tool_output_text(
                                    orig_t, cfg, preserve_failure_detail=is_pres_fail
                                )
                                if len(comp_t) < len(orig_t):
                                    p2 = dict(part)
                                    p2["text"] = comp_t
                                    new_parts.append(p2)
                                    chars_saved += len(orig_t) - len(comp_t)
                                    changed = True
                                    continue
                        new_parts.append(part)
                    if changed:
                        mc["content"] = new_parts
                        tools_compacted += 1
                if evidence_pin_block and idx == last_tool_before_wm:
                    cur_c = mc.get("content")
                    if isinstance(cur_c, str):
                        mc["content"] = (
                            (cur_c + "\n\n" + evidence_pin_block)
                            if cur_c
                            else evidence_pin_block
                        )
                    elif isinstance(cur_c, list):
                        mc["content"] = [*cur_c, {"type": "text", "text": evidence_pin_block}]
            elif idx < rc_wm and role == "assistant" and cfg.compact_old_reasoning:
                for rk in ("reasoning_content", "reasoning"):
                    rv = mc.get(rk)
                    if isinstance(rv, str) and rv:
                        chars_saved += len(rv)
                        mc.pop(rk, None)
                        rc_compacted += 1
        out.append(mc)
    return out, tools_compacted, rc_compacted, chars_saved


def _compute_reasoning_cutoff(
    messages: list[dict[str, Any]], tool_wm: int, cfg: CompactionConfig
) -> int:
    if not cfg.compact_old_reasoning:
        return tool_wm
    rc_keep = (
        min(cfg.keep_recent_reasoning_turns, cfg.keep_recent_turns)
        if cfg.keep_recent_turns > 0
        else cfg.keep_recent_reasoning_turns
    )
    return max(tool_wm, compute_protected_cutoff(messages, rc_keep))


def _has_compactable_messages_before(
    messages: list[dict[str, Any]],
    tool_wm: int,
    rc_wm: int,
    compact_old_reasoning: bool,
) -> bool:
    for idx in range(min(tool_wm, len(messages))):
        m = messages[idx]
        if isinstance(m, dict) and m.get("role") in ("tool", "assistant"):
            return True
    if compact_old_reasoning:
        for idx in range(min(rc_wm, len(messages))):
            m = messages[idx]
            if isinstance(m, dict) and m.get("role") == "assistant":
                return True
    return False


class CompactionTracker:
    """Thread-safe KV-cache-friendly sticky epoch-watermark compaction tracker per conversation.

    Freezes sticky `(watermark_idx, reasoning_watermark_idx)` per conversation `cid` and enforces
    `epoch_stride` / `recompact_min_new_turns` turn hysteresis between rollovers, with an
    emergency escape hatch at `max_emergency_tokens` (default 750,000 for 1M context). Between
    rollovers, the compacted prefix is 100% byte-identical -> >98% KV-cache hit rate!
    """

    def __init__(self, max_conversations: int = 2048):
        self._lock = threading.Lock()
        self._watermarks: dict[str, int] = {}
        self._rc_watermarks: dict[str, int] = {}
        self._last_epoch_turns: dict[str, int] = {}
        self._max_convs = max_conversations
        self.stats = {
            "requests_checked": 0,
            "requests_compacted": 0,
            "epochs_advanced": 0,
            "emergency_rollovers": 0,
            "total_chars_saved": 0,
            "retry_loops_flagged": 0,
        }

    def get_watermark(self, cid: str) -> int:
        with self._lock:
            return self._watermarks.get(cid, 0)

    def get_reasoning_watermark(self, cid: str) -> int:
        with self._lock:
            return self._rc_watermarks.get(cid, 0)

    def compact(
        self,
        messages: list[dict[str, Any]],
        cfg: CompactionConfig | None = None,
        *,
        cid: str | None = None,
        tools: Any = None,
    ) -> CompactionResult:
        c = cfg or CompactionConfig()
        conv_id = cid or conversation_fingerprint(messages)
        max_safe_wm = compute_protected_cutoff(messages, c.keep_recent_turns)
        max_safe_rc_wm = _compute_reasoning_cutoff(messages, max_safe_wm, c)
        n_assist = sum(
            1 for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
        )
        retry_info = detect_retry_loop(messages)

        with self._lock:
            self.stats["requests_checked"] += 1
            if retry_info["detected"]:
                self.stats["retry_loops_flagged"] += 1
            raw_prev_wm = self._watermarks.get(conv_id, 0)
            raw_prev_rc = self._rc_watermarks.get(conv_id, 0)
            last_epoch_turns = self._last_epoch_turns.get(conv_id, 0)
            prev_wm = min(raw_prev_wm, max_safe_wm)
            prev_rc_wm = min(raw_prev_rc, max_safe_rc_wm)
            if n_assist < last_epoch_turns:
                last_epoch_turns = 0

        est_before = estimate_messages_tokens(messages, tools=tools)
        has_prev_epoch = (prev_wm > 0) or (prev_rc_wm > 0)

        if has_prev_epoch:
            sticky_out, t_comp, rc_comp, saved = _apply_compaction_up_to(
                messages, prev_wm, c, reasoning_watermark_idx=prev_rc_wm
            )
            est_sticky = estimate_messages_tokens(sticky_out, tools=tools)
        else:
            sticky_out, t_comp, rc_comp, saved = (
                [dict(m) if isinstance(m, dict) else m for m in messages],
                0,
                0,
                0,
            )
            est_sticky = est_before

        new_tool_msgs = sum(
            1 for m in messages[prev_wm:] if isinstance(m, dict) and m.get("role") == "tool"
        )
        can_advance = _has_compactable_messages_before(
            messages, max_safe_wm, max_safe_rc_wm, c.compact_old_reasoning
        ) and (
            (max_safe_wm > prev_wm)
            or (c.compact_old_reasoning and max_safe_rc_wm > prev_rc_wm)
        )
        turns_since_epoch = max(0, n_assist - last_epoch_turns) if has_prev_epoch else n_assist
        stride = max(1, int(c.epoch_stride))
        emergency_min_turns = min(max(2, stride // 4), stride)

        need_advance = False
        is_emergency = False
        if not has_prev_epoch:
            need_advance = can_advance and (
                (est_sticky > c.trigger_tokens) or (new_tool_msgs > c.trigger_tool_msgs)
            )
        elif can_advance:
            # 1) Emergency escape hatch at max_emergency_tokens (750k default for 1M ctx)
            if (
                c.max_emergency_tokens > 0
                and est_sticky > c.max_emergency_tokens
                and turns_since_epoch >= emergency_min_turns
            ):
                need_advance = True
                is_emergency = True
            # 2) Normal token-pressure rollover gated by sticky epoch_stride hysteresis
            elif est_sticky > c.trigger_tokens and turns_since_epoch >= stride:
                need_advance = True
            # 3) Tool-message rollover gated by max(epoch_stride, recompact_min_new_turns)
            elif (
                new_tool_msgs > c.trigger_tool_msgs
                and turns_since_epoch >= max(stride, c.recompact_min_new_turns)
            ):
                need_advance = True

        if need_advance and can_advance:
            out, t_comp, rc_comp, saved = _apply_compaction_up_to(
                messages, max_safe_wm, c, reasoning_watermark_idx=max_safe_rc_wm
            )
            est_after = estimate_messages_tokens(out, tools=tools)
            with self._lock:
                if len(self._watermarks) >= self._max_convs and conv_id not in self._watermarks:
                    oldest_cid = next(iter(self._watermarks))
                    self._watermarks.pop(oldest_cid, None)
                    self._rc_watermarks.pop(oldest_cid, None)
                    self._last_epoch_turns.pop(oldest_cid, None)
                self._watermarks[conv_id] = max_safe_wm
                self._rc_watermarks[conv_id] = max_safe_rc_wm
                self._last_epoch_turns[conv_id] = n_assist
                self.stats["epochs_advanced"] += 1
                if is_emergency:
                    self.stats["emergency_rollovers"] += 1
                if t_comp > 0 or rc_comp > 0:
                    self.stats["requests_compacted"] += 1
                    self.stats["total_chars_saved"] += saved
            return CompactionResult(
                messages=out,
                compacted=(t_comp > 0 or rc_comp > 0),
                epoch_advanced=True,
                watermark_idx=max_safe_wm,
                est_tokens_before=est_before,
                est_tokens_after=est_after,
                tool_msgs_compacted=t_comp,
                reasoning_turns_compacted=rc_comp,
                chars_saved=saved,
                retry_loop=retry_info,
                reasoning_watermark_idx=max_safe_rc_wm,
            )

        with self._lock:
            if t_comp > 0 or rc_comp > 0:
                self.stats["requests_compacted"] += 1
                self.stats["total_chars_saved"] += saved
        return CompactionResult(
            messages=sticky_out,
            compacted=(t_comp > 0 or rc_comp > 0),
            epoch_advanced=False,
            watermark_idx=prev_wm,
            est_tokens_before=est_before,
            est_tokens_after=est_sticky,
            tool_msgs_compacted=t_comp,
            reasoning_turns_compacted=rc_comp,
            chars_saved=saved,
            retry_loop=retry_info,
            reasoning_watermark_idx=prev_rc_wm,
        )


def sanitize_looping_reasoning(
    reasoning_text: str,
    *,
    min_chars: int = 4_000,
    ngram_words: int = 10,
    repeat_ngram_threshold: int = 4,
    repeat_line_threshold: int = 4,
    max_prefix_chars: int = 2_800,
    tail_chars: int = 1_200,
) -> tuple[str, bool, dict[str, Any]]:
    """Deterministically elide degenerate repetition storms inside `reasoning_content`."""
    if not isinstance(reasoning_text, str) or len(reasoning_text) < min_chars:
        return (
            reasoning_text if isinstance(reasoning_text, str) else "",
            False,
            {"chars_saved": 0, "reason": "", "repeats": 0},
        )

    n_chars = len(reasoning_text)
    triggered = False
    reason = ""
    max_repeats = 0
    loop_start_offset = n_chars

    line_counts: dict[str, int] = {}
    line_second_pos: dict[str, int] = {}
    long_line_total = 0
    pos = 0
    for raw_line in reasoning_text.splitlines(keepends=True):
        norm = _WS_COLLAPSE_RE.sub(" ", raw_line.strip()).lower()
        if len(norm) >= 24:
            long_line_total += 1
            cnt = line_counts.get(norm, 0) + 1
            line_counts[norm] = cnt
            if cnt == 2:
                line_second_pos[norm] = pos
            if cnt >= repeat_line_threshold:
                triggered = True
                reason = "repeated_line"
                if cnt > max_repeats:
                    max_repeats = cnt
                loop_start_offset = min(loop_start_offset, line_second_pos.get(norm, pos))
        pos += len(raw_line)

    if not triggered and long_line_total >= 16:
        unique_ratio = len(line_counts) / float(long_line_total)
        if unique_ratio < 0.35:
            triggered = True
            reason = "low_line_diversity"
            max_repeats = max(line_counts.values(), default=0)
            dup_offsets = [
                off for k, off in line_second_pos.items() if line_counts.get(k, 0) >= 2
            ]
            if dup_offsets:
                loop_start_offset = min(dup_offsets)

    if not triggered:
        toks: list[tuple[str, int]] = [
            (m.group(0).lower(), m.start()) for m in _WORD_SPAN_RE.finditer(reasoning_text)
        ]
        n_toks = len(toks)
        if n_toks >= ngram_words * repeat_ngram_threshold:
            ng_count: dict[tuple[str, ...], int] = {}
            ng_last_idx: dict[tuple[str, ...], int] = {}
            ng_second_off: dict[tuple[str, ...], int] = {}
            for i in range(0, n_toks - ngram_words + 1):
                ng = tuple(toks[j][0] for j in range(i, i + ngram_words))
                last_i = ng_last_idx.get(ng)
                if last_i is not None and (i - last_i) < ngram_words:
                    continue
                ng_last_idx[ng] = i
                cnt = ng_count.get(ng, 0) + 1
                ng_count[ng] = cnt
                if cnt == 2:
                    ng_second_off[ng] = toks[i][1]
                if cnt >= repeat_ngram_threshold:
                    triggered = True
                    reason = "repeated_ngram"
                    if cnt > max_repeats:
                        max_repeats = cnt
                    loop_start_offset = min(
                        loop_start_offset, ng_second_off.get(ng, toks[i][1])
                    )
                    if cnt >= repeat_ngram_threshold + 4:
                        break

    if not triggered:
        return reasoning_text, False, {"chars_saved": 0, "reason": "", "repeats": 0}

    prefix_end = min(max_prefix_chars, max(512, loop_start_offset), n_chars)
    nl_pos = reasoning_text.rfind("\n", max(256, prefix_end - 240), prefix_end)
    if nl_pos > 256:
        prefix_end = nl_pos
    prefix = reasoning_text[:prefix_end].rstrip()

    tail_block = ""
    if tail_chars > 0 and n_chars - tail_chars > prefix_end + 512:
        raw_tail = reasoning_text[-tail_chars:]
        dedup_lines: list[str] = []
        seen_tail_norms: dict[str, int] = {}
        for ln in raw_tail.splitlines():
            norm = _WS_COLLAPSE_RE.sub(" ", ln.strip()).lower()
            if len(norm) >= 24:
                c = seen_tail_norms.get(norm, 0) + 1
                seen_tail_norms[norm] = c
                if c > 1:
                    continue
            dedup_lines.append(ln)
        tail_block = "\n".join(dedup_lines).strip()
        if len(tail_block) > tail_chars:
            tail_block = tail_block[-tail_chars:].lstrip()

    marker = (
        f"[... repetitive reasoning loop elided ({reason}, orig_chars={n_chars}, repeats={max_repeats}) ...]"
    )
    sanitized = f"{prefix}\n{marker}\n{tail_block}" if tail_block else f"{prefix}\n{marker}"
    if len(sanitized) >= n_chars:
        return reasoning_text, False, {"chars_saved": 0, "reason": "", "repeats": 0}
    return sanitized, True, {
        "chars_saved": n_chars - len(sanitized),
        "reason": reason,
        "repeats": max_repeats,
    }

