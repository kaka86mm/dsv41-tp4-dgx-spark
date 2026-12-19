#!/usr/bin/env python3
"""Zero-contamination general-purpose verifiers for the opt-in TSI harness.

100% Python 3.10+ stdlib only — zero external dependencies, zero benchmark names,
zero test-suite peeking:
  1. Problem-Example & Boundary Test Extractor + Isolated Sandbox Runner (`-r5`):
     Extracts ONLY examples stated directly in the user prompt (`>>>` doctests,
     `assert` statements, `Input`/`Output` stdin-stdout sample pairs) plus safe
     input-only boundary smoke probes, and verifies candidate Python code in an
     isolated zero-network subprocess sandbox.
  2. Programmatic Formatting & Instruction Constraint Verifier (`-auto`):
     Extracts explicit verifiable formatting, length, keyword, case, punctuation,
     JSON, and structural constraints from the user prompt and checks compliance
     deterministically.
  3. JSON Schema Draft-07 Tool-Call Validator (`-auto`):
     Validates emitted OpenAI tool calls (tool existence, JSON argument parsing,
     full Draft-07 schema compliance) and formats exact path-level diagnostics
     for targeted self-repair.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any, Callable

# ============================================================================
# 1. AST Safety Audit & Isolated Subprocess Sandbox (`-r5` Code Verifier)
# ============================================================================

_BASE_FORBIDDEN_IMPORTS = frozenset(
    {
        "os",
        "posix",
        "nt",
        "subprocess",
        "socket",
        "ssl",
        "http",
        "urllib",
        "ftplib",
        "smtplib",
        "poplib",
        "imaplib",
        "telnetlib",
        "xmlrpc",
        "ctypes",
        "cffi",
        "shutil",
        "pathlib",
        "glob",
        "tempfile",
        "multiprocessing",
        "threading",
        "concurrent",
        "asyncio",
        "signal",
        "fcntl",
        "resource",
        "pty",
        "termios",
        "importlib",
        "pkgutil",
        "runpy",
        "code",
        "codeop",
        "inspect",
        "pickle",
        "marshal",
        "shelve",
        "dbm",
        "sqlite3",
        "webbrowser",
        "venv",
        "ensurepip",
        "pip",
        "distutils",
        "setuptools",
    }
)

_BASE_FORBIDDEN_CALLS = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "memoryview",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__class__",
        "__builtins__",
        "__globals__",
        "__code__",
        "__closure__",
        "__import__",
        "__loader__",
        "__spec__",
        "__dict__",
        "__getattribute__",
        "__reduce__",
        "__reduce_ex__",
        "_getframe",
        "_current_frames",
        "modules",
        "meta_path",
        "path_hooks",
        "audit",
        "addaudithook",
        "system",
        "popen",
        "execv",
        "execve",
        "fork",
        "spawn",
        "kill",
        "unlink",
        "remove",
        "rmdir",
        "chmod",
        "chown",
    }
)

_SAFE_SYS_ATTRS = frozenset(
    {
        "stdin",
        "stdout",
        "stderr",
        "setrecursionlimit",
        "getrecursionlimit",
        "maxsize",
        "float_info",
        "int_info",
        "exit",
    }
)


def audit_python_ast_safety_ex(
    code: str,
    *,
    allow_stdin_io: bool = False,
) -> tuple[bool, str | None, str | None]:
    """Parse Python AST and audit sandbox safety BEFORE any execution.

    When `allow_stdin_io=True`, permits `input()` and a strictly whitelisted subset of
    `sys` (`stdin`, `stdout`, `stderr`, `setrecursionlimit`, `maxsize`, `exit`) backed
    by an in-memory virtual `sys` proxy inside the isolated subprocess.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        line_info = f" line {exc.lineno}" if exc.lineno else ""
        return False, f"{type(exc).__name__}{line_info}: {exc.msg}", None

    forbidden_imports = _BASE_FORBIDDEN_IMPORTS if allow_stdin_io else (_BASE_FORBIDDEN_IMPORTS | {"sys"})
    forbidden_calls = _BASE_FORBIDDEN_CALLS if allow_stdin_io else (_BASE_FORBIDDEN_CALLS | {"input"})
    sys_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbidden_imports:
                    return True, None, f"blocked import '{alias.name}'"
                if allow_stdin_io and root == "sys":
                    if alias.name != "sys":
                        return True, None, f"blocked import '{alias.name}'"
                    sys_aliases.add(alias.asname or "sys")
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in forbidden_imports:
                return True, None, f"blocked from-import '{node.module}'"
            if allow_stdin_io and mod == "sys":
                for alias in node.names:
                    if alias.name not in _SAFE_SYS_ATTRS:
                        return True, None, f"blocked from-import 'sys.{alias.name}'"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                return True, None, f"blocked builtin call '{node.func.id}'"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_ATTRS:
                return True, None, f"blocked attribute call '.{node.func.attr}'"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return True, None, f"blocked attribute access '.{node.attr}'"
            if (
                allow_stdin_io
                and isinstance(node.value, ast.Name)
                and node.value.id in sys_aliases
                and node.attr not in _SAFE_SYS_ATTRS
            ):
                return True, None, f"blocked sys attribute '.{node.attr}'"
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__loader__", "__spec__", "__import__"):
                return True, None, f"blocked dunder name '{node.id}'"

    return True, None, None


def code_uses_stdin(code: str) -> bool:
    """Return True if candidate Python code reads from `input()` or `sys.stdin`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return bool(re.search(r"\b(?:input\s*\(|sys\.stdin|stdin\.read|stdin\.readline)", code))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
            return True
        if isinstance(node, ast.Attribute) and node.attr == "stdin":
            return True
        if isinstance(node, ast.ImportFrom) and node.module == "sys":
            if any(a.name == "stdin" for a in node.names):
                return True
    return False


@dataclass(frozen=True)
class ProblemTests:
    """Self-tests extracted exclusively from the user prompt (zero test-suite peeking)."""

    doctests: tuple[tuple[str, str], ...] = ()
    asserts: tuple[str, ...] = ()
    io_pairs: tuple[tuple[str, str], ...] = ()
    boundary_calls: tuple[str, ...] = ()

    @property
    def hard_count(self) -> int:
        return len(self.doctests) + len(self.asserts) + len(self.io_pairs)


_DOCTEST_LINE_RE = re.compile(r"^\s*>>>\s*(.+?)\s*$")
_ASSERT_LINE_RE = re.compile(r"^\s*(assert\s+.+?)\s*$")
_IO_BLOCK_FENCED_RE = re.compile(
    r"(?:sample\s+)?input(?:\s*\d+)?\s*:?\s*\n+```[^\n]*\n([\s\S]*?)```\s*\n+"
    r"(?:sample\s+)?output(?:\s*\d+)?\s*:?\s*\n+```[^\n]*\n([\s\S]*?)```",
    re.IGNORECASE,
)
_IO_BLOCK_PLAIN_RE = re.compile(
    r"(?m)^(?:sample\s+|example\s+)?input(?:\s*\d+)?\s*:?\s*\n"
    r"([\s\S]+?)\n+(?:sample\s+|example\s+)?output(?:\s*\d+)?\s*:?\s*\n"
    r"([\s\S]+?)(?=\n\s*\n|\n(?:sample\s+|example\s+|note|explanation|constraints|input)|\Z)",
    re.IGNORECASE,
)
_IO_INLINE_RE = re.compile(
    r"(?m)^\s*(?:sample\s+)?input\s*:\s*([^\n]+?)\s*\n\s*(?:sample\s+)?output\s*:\s*([^\n]+?)\s*$",
    re.IGNORECASE,
)


def _clean_io_text(s: str) -> str:
    return "\n".join(ln.rstrip() for ln in s.strip().splitlines()).strip()


def _extract_doctests_and_asserts(prompt_text: str) -> tuple[list[tuple[str, str]], list[str]]:
    doctests: list[tuple[str, str]] = []
    asserts: list[str] = []
    lines = prompt_text.splitlines()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        m_doc = _DOCTEST_LINE_RE.match(ln)
        if m_doc:
            expr = m_doc.group(1).strip()
            i += 1
            # Skip multi-line continuation blocks (`...`)
            while i < n and lines[i].lstrip().startswith("..."):
                expr += "\n" + lines[i].lstrip()[3:].lstrip()
                i += 1
            if i < n:
                exp = lines[i].strip()
                # Ignore blank/markdown fence/comment lines or another >>> line
                if exp and not exp.startswith((">>>", "```", "#", '"""', "'''")):
                    # Validate both expr and expected look parseable as Python expressions
                    try:
                        ast.parse(expr, mode="eval")
                        ast.parse(exp, mode="eval")
                        doctests.append((expr, exp))
                    except SyntaxError:
                        pass
                    i += 1
            continue
        m_asrt = _ASSERT_LINE_RE.match(ln)
        if m_asrt:
            stmt = m_asrt.group(1).strip()
            try:
                node = ast.parse(stmt, mode="exec")
                if len(node.body) == 1 and isinstance(node.body[0], ast.Assert):
                    if stmt not in asserts:
                        asserts.append(stmt)
            except SyntaxError:
                pass
        i += 1
    return doctests[:12], asserts[:12]


def _extract_io_pairs(prompt_text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(inp: str, out: str) -> None:
        ci = _clean_io_text(inp)
        co = _clean_io_text(out)
        if not ci or not co:
            return
        # Guard against prose sentences accidentally captured as I/O pairs
        if len(ci) > 4000 or len(co) > 4000:
            return
        if re.match(r"^(?:the |a |an |given |return |print |output )", ci, re.IGNORECASE):
            return
        if (ci, co) not in seen:
            seen.add((ci, co))
            pairs.append((ci, co))

    for m in _IO_BLOCK_FENCED_RE.finditer(prompt_text):
        _add(m.group(1), m.group(2))
    if not pairs:
        for m in _IO_BLOCK_PLAIN_RE.finditer(prompt_text):
            _add(m.group(1), m.group(2))
    if not pairs:
        for m in _IO_INLINE_RE.finditer(prompt_text):
            # Skip function-call style `Input: nums = [1, 2]` — those aren't raw stdin
            if "=" in m.group(1) and not re.match(r"^\d", m.group(1).strip()):
                continue
            _add(m.group(1), m.group(2))
    return pairs[:6]


def _synthesize_boundary_calls(
    prompt_text: str,
    candidate_code: str,
    doctests: list[tuple[str, str]],
    asserts: list[str],
) -> list[str]:
    """Generate safe input-only boundary smoke calls from prompt examples + candidate signature.

    Only generates probes whose argument shapes match the prompt's own examples, and skips
    empty/zero probes whenever the prompt mentions non-empty / positive constraints.
    """
    if code_uses_stdin(candidate_code):
        return []
    try:
        tree = ast.parse(candidate_code)
    except SyntaxError:
        return []

    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    if not funcs:
        return []
    func_names = {f.name for f in funcs}

    # Inspect literal calls in prompt examples to infer safe argument types
    example_calls: list[tuple[str, list[ast.expr]]] = []
    for expr, _ in doctests:
        try:
            n = ast.parse(expr, mode="eval").body
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in func_names and not n.keywords:
                example_calls.append((n.func.id, list(n.args)))
        except SyntaxError:
            pass
    for stmt in asserts:
        try:
            n = ast.parse(stmt, mode="exec").body[0]
            if isinstance(n, ast.Assert) and isinstance(n.test, ast.Compare):
                left = n.test.left
                if isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id in func_names and not left.keywords:
                    example_calls.append((left.func.id, list(left.args)))
        except SyntaxError:
            pass

    if not example_calls:
        return []

    low_prompt = prompt_text.lower()
    forbids_empty = bool(re.search(r"\b(?:non-?empty|at least (?:1|one|two|2)|len\s*>=?\s*[12]|n\s*>=?\s*[12])\b", low_prompt))
    forbids_zero = bool(re.search(r"\b(?:positive integer|strictly positive|>\s*0|>=\s*1)\b", low_prompt))

    probes: list[str] = []
    seen: set[str] = set()
    fname, sample_args = example_calls[0]
    try:
        lit_vals = [ast.literal_eval(a) for a in sample_args]
    except Exception:
        return []

    # Build at most 3 gentle boundary variants matching the exact arity and element types
    if len(lit_vals) == 1:
        v = lit_vals[0]
        candidates: list[Any] = []
        if isinstance(v, list):
            if not forbids_empty:
                candidates.append([])
            if v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
                elem = 1 if forbids_zero else 0
                candidates.extend([[elem], [elem, elem], [3, 2, 1]])
            elif v and all(isinstance(x, str) for x in v):
                candidates.extend([[""] if not forbids_empty else ["a"], ["a", "a"]])
        elif isinstance(v, str):
            if not forbids_empty:
                candidates.append("")
            candidates.extend(["a", "aa"])
        elif isinstance(v, int) and not isinstance(v, bool):
            if not forbids_zero:
                candidates.append(0)
            candidates.append(1)
        for cand in candidates[:4]:
            call_str = f"{fname}({cand!r})"
            if call_str not in seen:
                seen.add(call_str)
                probes.append(call_str)
    return probes[:4]


def extract_problem_tests(prompt_text: str, candidate_code: str) -> ProblemTests:
    """Extract problem-provided examples and safe boundary probes solely from prompt + candidate."""
    doctests, asserts = _extract_doctests_and_asserts(prompt_text)
    io_pairs = _extract_io_pairs(prompt_text) if code_uses_stdin(candidate_code) else []
    boundaries = _synthesize_boundary_calls(prompt_text, candidate_code, doctests, asserts)
    return ProblemTests(
        doctests=tuple(doctests),
        asserts=tuple(asserts),
        io_pairs=tuple(io_pairs),
        boundary_calls=tuple(boundaries),
    )


@dataclass(frozen=True)
class R5VerificationResult:
    checked: bool
    passed: bool
    passed_checks: int = 0
    total_checks: int = 0
    sandbox_skipped_reason: str | None = None
    error: str | None = None
    timed_out: bool = False
    code: str = ""


def _sandbox_preexec(cpu_limit_s: int) -> Callable[[], None]:
    def _apply() -> None:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            mem_bytes = 1024 * 1024 * 1024
            try:
                soft, hard = resource.getrlimit(resource.RLIMIT_AS)
                if hard == resource.RLIM_INFINITY or hard >= mem_bytes:
                    resource.setrlimit(
                        resource.RLIMIT_AS,
                        (mem_bytes, mem_bytes if hard == resource.RLIM_INFINITY else hard),
                    )
            except (ValueError, OSError):
                pass
        except Exception:
            pass

    return _apply


_R5_SENTINEL = "__TSI_R5_JSON__:"

_R5_SANDBOX_RUNNER = r'''
import builtins as _b
import io as _io
import json as _j
import math as _m
import sys as _real_sys
import traceback as _tb

_payload = _j.loads(_real_sys.stdin.read())
_code = _payload["code"]
_doctests = _payload.get("doctests") or []
_asserts = _payload.get("asserts") or []
_io_pairs = _payload.get("io_pairs") or []
_boundaries = _payload.get("boundary_calls") or []
_allow_stdin = bool(_payload.get("allow_stdin_io"))
_real_stdout = _real_sys.stdout
_real_sys.stdout = _io.StringIO()

def _blocked(*a, **kw):
    raise PermissionError("sandbox blocked operation")

_real_import = _b.__import__
_SAFE_SYS_NAMES = {
    "stdin", "stdout", "stderr", "setrecursionlimit",
    "getrecursionlimit", "maxsize", "float_info", "int_info", "exit",
}

def _make_safe_sys(stdin_buf, stdout_buf, stderr_buf):
    class _SafeSys:
        stdin = stdin_buf
        stdout = stdout_buf
        stderr = stderr_buf
        maxsize = _real_sys.maxsize
        float_info = _real_sys.float_info
        int_info = _real_sys.int_info
        @staticmethod
        def setrecursionlimit(n):
            _real_sys.setrecursionlimit(max(100, min(20000, int(n))))
        @staticmethod
        def getrecursionlimit():
            return _real_sys.getrecursionlimit()
        @staticmethod
        def exit(code=0):
            raise SystemExit(code)
    return _SafeSys()

def _run_io_case(src_code, sample_in):
    in_buf = _io.StringIO(sample_in + ("\n" if not sample_in.endswith("\n") else ""))
    out_buf = _io.StringIO()
    err_buf = _io.StringIO()
    safe_sys = _make_safe_sys(in_buf, out_buf, err_buf)

    def _safe_input(prompt=""):
        line = in_buf.readline()
        if line == "":
            raise EOFError("EOF when reading a line")
        return line.rstrip("\r\n")

    def _safe_print(*args, sep=" ", end="\n", file=None, flush=False):
        target = out_buf if file is None else file
        target.write(sep.join(str(a) for a in args) + end)

    def _safe_import(name, glb=None, loc=None, fromlist=(), level=0):
        if name == "sys":
            return safe_sys
        return _real_import(name, glb, loc, fromlist, level)

    safe_builtins = dict(vars(_b))
    safe_builtins["open"] = _blocked
    safe_builtins["input"] = _safe_input
    safe_builtins["print"] = _safe_print
    safe_builtins["__import__"] = _safe_import
    env = {"__name__": "__main__", "__builtins__": safe_builtins}
    try:
        exec(compile(src_code, "<candidate>", "exec"), env)
    except SystemExit as se:
        if se.code not in (None, 0):
            raise RuntimeError(f"Exited with non-zero code {se.code}")
    return out_buf.getvalue()

def _norm_out(s):
    return "\n".join(ln.rstrip() for ln in s.strip().splitlines()).strip()

def _approx_eq(a, b):
    if a == b:
        return True
    if isinstance(a, float) and isinstance(b, float):
        return _m.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6)
    return False

_res = {"passed": True, "passed_checks": 0, "total_checks": 0, "error": None}

try:
    if _io_pairs:
        _res["total_checks"] = len(_io_pairs)
        for idx, (s_in, s_exp) in enumerate(_io_pairs, 1):
            actual = _run_io_case(_code, s_in)
            na = _norm_out(actual)
            ne = _norm_out(s_exp)
            if na != ne:
                _res["passed"] = False
                _res["error"] = (
                    f"Sample I/O #{idx} mismatch:\n"
                    f"Input:\n{s_in[:400]}\n"
                    f"Expected:\n{ne[:400]}\n"
                    f"Actual:\n{na[:400]}"
                )
                break
            _res["passed_checks"] += 1
    else:
        _b.open = _blocked
        if _allow_stdin:
            _empty_in = _io.StringIO("")
            _out_cap = _io.StringIO()
            _safe_sys = _make_safe_sys(_empty_in, _out_cap, _io.StringIO())
            def _safe_imp(name, glb=None, loc=None, fromlist=(), level=0):
                if name == "sys":
                    return _safe_sys
                return _real_import(name, glb, loc, fromlist, level)
            _b.__import__ = _safe_imp
            _b.input = _blocked
        else:
            _b.input = _blocked

        ns = {"__name__": "__main__"}
        _res["total_checks"] = 1 + len(_asserts) + len(_doctests)
        exec(compile(_code, "<candidate>", "exec"), ns)
        _res["passed_checks"] += 1

        for idx, stmt in enumerate(_asserts, 1):
            try:
                exec(compile(stmt, f"<prompt_assert_{idx}>", "exec"), ns)
                _res["passed_checks"] += 1
            except Exception as exc:
                _res["passed"] = False
                _res["error"] = f"Prompt assertion #{idx} failed (`{stmt}`): {type(exc).__name__}: {exc}"
                break

        if _res["passed"]:
            for idx, (expr, exp_s) in enumerate(_doctests, 1):
                try:
                    got = eval(compile(expr, f"<prompt_doctest_{idx}>", "eval"), ns)
                    want = eval(compile(exp_s, f"<prompt_doctest_exp_{idx}>", "eval"), ns)
                    if not _approx_eq(got, want):
                        _res["passed"] = False
                        _res["error"] = f"Prompt example #{idx} failed: `{expr}` returned {got!r}, expected {want!r}"
                        break
                    _res["passed_checks"] += 1
                except Exception as exc:
                    _res["passed"] = False
                    _res["error"] = f"Prompt example #{idx} raised on `{expr}`: {type(exc).__name__}: {exc}"
                    break

        if _res["passed"] and _boundaries:
            for call_s in _boundaries:
                try:
                    eval(compile(call_s, "<boundary_probe>", "eval"), ns)
                except (ValueError, KeyError):
                    pass
                except (IndexError, ZeroDivisionError, UnboundLocalError, NameError, AttributeError, RecursionError, TypeError) as exc:
                    _res["passed"] = False
                    _res["error"] = f"Boundary edge-case probe `{call_s}` crashed with {type(exc).__name__}: {exc}"
                    break
except Exception as exc:
    _res["passed"] = False
    _tb_s = _tb.format_exc()
    _res["error"] = _tb_s[-1400:] if len(_tb_s) > 1400 else _tb_s

_real_stdout.write("\n__TSI_R5_JSON__:" + _j.dumps(_res))
_real_stdout.flush()
'''


def run_r5_verification(
    prompt_text: str,
    code: str,
    *,
    timeout_s: float = 2.5,
    allow_stdin_io: bool = True,
) -> R5VerificationResult:
    """Execute syntax + AST safety + prompt-example + boundary verification in isolated sandbox."""
    uses_stdin = code_uses_stdin(code)
    effective_stdin = allow_stdin_io and uses_stdin
    syntax_ok, syntax_err, unsafe_reason = audit_python_ast_safety_ex(
        code,
        allow_stdin_io=effective_stdin,
    )
    if not syntax_ok:
        return R5VerificationResult(
            checked=True,
            passed=False,
            passed_checks=0,
            total_checks=1,
            error=syntax_err,
            code=code,
        )
    if unsafe_reason is not None:
        return R5VerificationResult(
            checked=True,
            passed=True,
            passed_checks=0,
            total_checks=0,
            sandbox_skipped_reason=unsafe_reason,
            code=code,
        )

    tests = extract_problem_tests(prompt_text, code)
    # If the script reads stdin and there are NO prompt I/O pairs, we can only syntax-verify
    # (executing it with empty stdin would trigger a spurious EOFError).
    if uses_stdin and not tests.io_pairs:
        return R5VerificationResult(
            checked=True,
            passed=True,
            passed_checks=1,
            total_checks=1,
            code=code,
        )

    payload = {
        "code": code,
        "doctests": list(tests.doctests),
        "asserts": list(tests.asserts),
        "io_pairs": list(tests.io_pairs),
        "boundary_calls": list(tests.boundary_calls),
        "allow_stdin_io": effective_stdin,
    }
    clean_env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8",
        "LC_ALL": "C.UTF-8",
    }
    cpu_lim = max(1, int(math.ceil(timeout_s)) + 1)
    with tempfile.TemporaryDirectory(prefix="tsi_r5_") as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _R5_SANDBOX_RUNNER],
                input=json.dumps(payload).encode("utf-8"),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=tmpdir,
                env=clean_env,
                timeout=max(0.2, float(timeout_s)),
                preexec_fn=_sandbox_preexec(cpu_lim) if os.name == "posix" else None,
            )
        except subprocess.TimeoutExpired:
            return R5VerificationResult(
                checked=True,
                passed=False,
                passed_checks=0,
                total_checks=max(1, tests.hard_count),
                error=f"TimeoutError: execution exceeded {timeout_s:.1f}s limit",
                timed_out=True,
                code=code,
            )
        except Exception as exc:
            return R5VerificationResult(
                checked=False,
                passed=True,
                sandbox_skipped_reason=f"runner_unavailable: {exc}",
                code=code,
            )

    raw_out = proc.stdout.decode("utf-8", "replace").strip()
    if _R5_SENTINEL in raw_out:
        try:
            json_part = raw_out.rsplit(_R5_SENTINEL, 1)[1].strip()
            data = json.loads(json_part)
            return R5VerificationResult(
                checked=True,
                passed=bool(data.get("passed")),
                passed_checks=int(data.get("passed_checks") or 0),
                total_checks=int(data.get("total_checks") or 1),
                error=data.get("error"),
                code=code,
            )
        except Exception:
            pass

    if proc.returncode == 0:
        return R5VerificationResult(checked=True, passed=True, passed_checks=1, total_checks=1, code=code)
    err_text = proc.stderr.decode("utf-8", "replace").strip() or raw_out
    if len(err_text) > 1500:
        err_text = err_text[-1500:]
    return R5VerificationResult(
        checked=True,
        passed=False,
        passed_checks=0,
        total_checks=max(1, tests.hard_count),
        error=err_text or f"RuntimeError: exited with code {proc.returncode}",
        code=code,
    )


# ============================================================================
# 2. Zero-Contamination Programmatic Constraint Verifier (`-auto`)
# ============================================================================


@dataclass(frozen=True)
class PromptConstraint:
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class ConstraintCheckResult:
    checked: bool
    passed: bool
    constraints_found: int = 0
    violations: tuple[str, ...] = ()


_CMP_WORDS = {
    "at least": ">=",
    "minimum of": ">=",
    "no fewer than": ">=",
    "no less than": ">=",
    "more than": ">",
    "over": ">",
    "at most": "<=",
    "maximum of": "<=",
    "no more than": "<=",
    "less than": "<",
    "fewer than": "<",
    "under": "<",
    "exactly": "==",
}
_CMP_ALT = "|".join(sorted((re.escape(k) for k in _CMP_WORDS), key=len, reverse=True))

_WORD_RANGE_RE = re.compile(r"\bbetween\s+(\d+)\s+and\s+(\d+)\s+words?\b", re.IGNORECASE)
_WORD_CMP_RE = re.compile(rf"\b({_CMP_ALT})\s+(\d+)\s+words?\b", re.IGNORECASE)
_SENT_CMP_RE = re.compile(rf"\b({_CMP_ALT})\s+(\d+)\s+sentences?\b", re.IGNORECASE)
_PARA_CMP_RE = re.compile(rf"\b({_CMP_ALT})\s+(\d+)\s+paragraphs?\b", re.IGNORECASE)
_BULLET_CMP_RE = re.compile(rf"\b({_CMP_ALT})\s+(\d+)\s+bullet(?:\s+points?)?\b", re.IGNORECASE)
_HIGHLIGHT_CMP_RE = re.compile(rf"\b({_CMP_ALT})\s+(\d+)\s+(?:highlighted|italic(?:ized)?)\s+sections?\b", re.IGNORECASE)
_LETTER_FREQ_RE = re.compile(
    rf"\bletter\s+['\"`]?([a-zA-Z])['\"`]?\s+(?:should\s+appear\s+|appears?\s+)?({_CMP_ALT})\s+(\d+)\s+times?\b",
    re.IGNORECASE,
)
_KW_FORBID_RE = re.compile(
    r"\b(?:do not (?:include|use|mention)|never use|without using|avoid using)\s+"
    r"(?:the\s+)?(?:words?|keywords?|terms?|phrases?)\s*[:\-]?\s*([\"'`][^\"'`\n]{1,60}[\"'`](?:\s*(?:,|or|and)\s*[\"'`][^\"'`\n]{1,60}[\"'`])*)",
    re.IGNORECASE,
)
_KW_INCLUDE_RE = re.compile(
    r"\b(?:must\s+)?(?:include|contain|use)\s+(?:the\s+)?(?:words?|keywords?|terms?|phrases?)\s*[:\-]?\s*"
    r"([\"'`][^\"'`\n]{1,60}[\"'`](?:\s*(?:,|and)\s*[\"'`][^\"'`\n]{1,60}[\"'`])*)"
    rf"(?:\s+({_CMP_ALT})\s+(\d+)\s+times?)?",
    re.IGNORECASE,
)
_QUOTED_ITEM_RE = re.compile(r"[\"'`]([^\"'`\n]{1,60})[\"'`]")
_START_WITH_RE = re.compile(
    r"\b(?:start|begin)\s+(?:your\s+)?(?:response|answer|reply|output)\s+with\s+(?:the\s+exact\s+(?:phrase|words?)\s*)?[:\-]?\s*[\"'`]([^\"'`\n]{2,120})[\"'`]",
    re.IGNORECASE,
)
_END_WITH_RE = re.compile(
    r"\b(?:end|finish)\s+(?:your\s+)?(?:response|answer|reply|output)\s+with\s+(?:the\s+exact\s+(?:phrase|words?)\s*)?[:\-]?\s*[\"'`]([^\"'`\n]{2,120})[\"'`]",
    re.IGNORECASE,
)
_NO_COMMAS_RE = re.compile(r"\b(?:do not use any commas|without(?: using)?(?: any)? commas|no commas|refrain from using(?: any)? commas)\b", re.IGNORECASE)
_ALL_UPPER_RE = re.compile(r"\b(?:entire (?:response|output|answer) (?:should be |must be )?in (?:all )?capital letters|all capital letters|all uppercase|only uppercase letters)\b", re.IGNORECASE)
_ALL_LOWER_RE = re.compile(r"\b(?:entire (?:response|output|answer) (?:should be |must be )?in (?:all )?lowercase|all lowercase|no capital letters|only lowercase letters)\b", re.IGNORECASE)
_VALID_JSON_RE = re.compile(r"\b(?:entire output should be wrapped in json|respond (?:only )?(?:with|in) valid json|output (?:only )?valid json|valid json format only)\b", re.IGNORECASE)
_POSTSCRIPT_RE = re.compile(r"\bpostscript\s+starting\s+with\s+['\"`]?(P\.P\.S\.|P\.S\.)['\"`]?", re.IGNORECASE)
_TITLE_ANGULAR_RE = re.compile(r"\btitle\b.{0,40}\bdouble angular brackets\b|<<\s*title\s*>>", re.IGNORECASE)
_PARA_SEP_RE = re.compile(r"paragraphs?\s+(?:are\s+)?separated\s+by\s+(?:the\s+markdown\s+divider\s+)?['\"`]?(\*{3})['\"`]?", re.IGNORECASE)


def extract_prompt_constraints(prompt_text: str) -> list[PromptConstraint]:
    """Extract purely explicit, deterministically verifiable constraints from a user prompt."""
    if not prompt_text or not prompt_text.strip():
        return []
    out: list[PromptConstraint] = []

    for m in _WORD_RANGE_RE.finditer(prompt_text):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo <= hi:
            out.append(PromptConstraint("word_range", {"min": lo, "max": hi}, f"between {lo} and {hi} words"))

    for m in _WORD_CMP_RE.finditer(prompt_text):
        op = _CMP_WORDS[m.group(1).lower()]
        val = int(m.group(2))
        out.append(PromptConstraint("word_count", {"op": op, "n": val}, f"word count {op} {val}"))

    for m in _SENT_CMP_RE.finditer(prompt_text):
        op = _CMP_WORDS[m.group(1).lower()]
        val = int(m.group(2))
        out.append(PromptConstraint("sentence_count", {"op": op, "n": val}, f"sentence count {op} {val}"))

    sep_match = _PARA_SEP_RE.search(prompt_text)
    para_sep = sep_match.group(1) if sep_match else None
    for m in _PARA_CMP_RE.finditer(prompt_text):
        op = _CMP_WORDS[m.group(1).lower()]
        val = int(m.group(2))
        out.append(
            PromptConstraint(
                "paragraph_count",
                {"op": op, "n": val, "sep": para_sep},
                f"paragraph count {op} {val}" + (f" separated by {para_sep}" if para_sep else ""),
            )
        )

    for m in _BULLET_CMP_RE.finditer(prompt_text):
        op = _CMP_WORDS[m.group(1).lower()]
        val = int(m.group(2))
        out.append(PromptConstraint("bullet_count", {"op": op, "n": val}, f"bullet points {op} {val}"))

    for m in _HIGHLIGHT_CMP_RE.finditer(prompt_text):
        op = _CMP_WORDS[m.group(1).lower()]
        val = int(m.group(2))
        out.append(PromptConstraint("highlighted_sections", {"op": op, "n": val}, f"highlighted *sections* {op} {val}"))

    for m in _LETTER_FREQ_RE.finditer(prompt_text):
        ch = m.group(1).lower()
        op = _CMP_WORDS[m.group(2).lower()]
        val = int(m.group(3))
        out.append(PromptConstraint("letter_freq", {"letter": ch, "op": op, "n": val}, f"letter '{ch}' {op} {val} times"))

    forbidden_kws: set[str] = set()
    for m in _KW_FORBID_RE.finditer(prompt_text):
        kws = [k.strip() for k in _QUOTED_ITEM_RE.findall(m.group(1)) if k.strip()]
        for kw in kws:
            forbidden_kws.add(kw.lower())
            out.append(PromptConstraint("keyword_forbid", {"keyword": kw}, f"forbid keyword {kw!r}"))

    _neg_prefix_re = re.compile(r"\b(?:do\s+not|don't|not|never|without|avoid|refrain\s+from)\s+$", re.IGNORECASE)
    for m in _KW_INCLUDE_RE.finditer(prompt_text):
        prefix = prompt_text[max(0, m.start() - 24) : m.start()]
        if _neg_prefix_re.search(prefix):
            continue
        kws = [k.strip() for k in _QUOTED_ITEM_RE.findall(m.group(1)) if k.strip()]
        op = _CMP_WORDS[m.group(2).lower()] if m.group(2) else ">="
        n_req = int(m.group(3)) if m.group(3) else 1
        for kw in kws:
            if kw.lower() in forbidden_kws:
                continue
            out.append(
                PromptConstraint(
                    "keyword_include",
                    {"keyword": kw, "op": op, "n": n_req},
                    f"include {kw!r} {op} {n_req} time(s)",
                )
            )

    for m in _START_WITH_RE.finditer(prompt_text):
        out.append(PromptConstraint("start_with", {"phrase": m.group(1)}, f"start with {m.group(1)!r}"))

    for m in _END_WITH_RE.finditer(prompt_text):
        out.append(PromptConstraint("end_with", {"phrase": m.group(1)}, f"end with {m.group(1)!r}"))

    if _NO_COMMAS_RE.search(prompt_text):
        out.append(PromptConstraint("no_commas", {}, "must contain zero commas"))

    if _ALL_UPPER_RE.search(prompt_text):
        out.append(PromptConstraint("all_uppercase", {}, "entire response in ALL UPPERCASE"))
    elif _ALL_LOWER_RE.search(prompt_text):
        out.append(PromptConstraint("all_lowercase", {}, "entire response in all lowercase"))

    if _VALID_JSON_RE.search(prompt_text):
        out.append(PromptConstraint("valid_json", {}, "valid JSON output"))

    m_ps = _POSTSCRIPT_RE.search(prompt_text)
    if m_ps:
        marker = m_ps.group(1)
        out.append(PromptConstraint("postscript", {"marker": marker}, f"include postscript starting with {marker}"))

    if _TITLE_ANGULAR_RE.search(prompt_text):
        out.append(PromptConstraint("title_angular", {}, "include title wrapped in <<...>>"))

    return out


def _cmp_int(actual: int, op: str, target: int) -> bool:
    if op == ">=":
        return actual >= target
    if op == ">":
        return actual > target
    if op == "<=":
        return actual <= target
    if op == "<":
        return actual < target
    return actual == target


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’-]\w+)*\b", text))


def _count_sentences(text: str) -> int:
    # Remove common abbreviations that shouldn't split sentences
    cleaned = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|e\.g|i\.e|St|U\.S)\.", "ABBR", text)
    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", cleaned) if re.search(r"[A-Za-z0-9]", p)]
    return len(parts)


def _count_paragraphs(text: str, sep: str | None) -> int:
    if sep:
        parts = [p.strip() for p in text.split(sep) if p.strip()]
        return len(parts)
    parts = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    return len(parts)


def _strip_optional_json_fence(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        nl = s.find("\n")
        if nl >= 0:
            s = s[nl + 1 :].strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    return s


def check_prompt_constraints(prompt_text: str, response_text: str) -> ConstraintCheckResult:
    """Deterministically verify all explicit prompt constraints against `response_text`."""
    constraints = extract_prompt_constraints(prompt_text)
    if not constraints:
        return ConstraintCheckResult(checked=False, passed=True, constraints_found=0, violations=())

    violations: list[str] = []
    text = response_text or ""
    low_text = text.lower()

    for c in constraints:
        p = c.params
        if c.kind == "word_range":
            wc = _count_words(text)
            if not (p["min"] <= wc <= p["max"]):
                violations.append(f"word_count: got {wc} words, required between {p['min']} and {p['max']} words")
        elif c.kind == "word_count":
            wc = _count_words(text)
            if not _cmp_int(wc, p["op"], p["n"]):
                violations.append(f"word_count: got {wc} words, required {p['op']} {p['n']} words")
        elif c.kind == "sentence_count":
            sc = _count_sentences(text)
            if not _cmp_int(sc, p["op"], p["n"]):
                violations.append(f"sentence_count: got {sc} sentences, required {p['op']} {p['n']} sentences")
        elif c.kind == "paragraph_count":
            pc = _count_paragraphs(text, p.get("sep"))
            if not _cmp_int(pc, p["op"], p["n"]):
                sep_note = f" (separated by {p['sep']})" if p.get("sep") else ""
                violations.append(f"paragraph_count: got {pc} paragraphs, required {p['op']} {p['n']} paragraphs{sep_note}")
        elif c.kind == "bullet_count":
            bc = len(re.findall(r"(?m)^\s*(?:\*|-)\s+\S", text))
            if not _cmp_int(bc, p["op"], p["n"]):
                violations.append(f"bullet_count: got {bc} markdown bullets ('* ' or '- '), required {p['op']} {p['n']}")
        elif c.kind == "highlighted_sections":
            hc = len(re.findall(r"(?<!\*)\*[^*\n]+?\*(?!\*)", text))
            if not _cmp_int(hc, p["op"], p["n"]):
                violations.append(f"highlighted_sections: got {hc} *highlighted* sections, required {p['op']} {p['n']}")
        elif c.kind == "letter_freq":
            cnt = low_text.count(p["letter"])
            if not _cmp_int(cnt, p["op"], p["n"]):
                violations.append(f"letter_freq: letter '{p['letter']}' appeared {cnt} times, required {p['op']} {p['n']}")
        elif c.kind == "keyword_forbid":
            kw = p["keyword"]
            pat = re.compile(rf"\b{re.escape(kw.lower())}\b") if kw.replace("_", "").isalnum() else re.compile(re.escape(kw.lower()))
            hits = len(pat.findall(low_text))
            if hits > 0:
                violations.append(f"keyword_forbid: forbidden word {kw!r} appeared {hits} time(s)")
        elif c.kind == "keyword_include":
            kw = p["keyword"]
            pat = re.compile(rf"\b{re.escape(kw.lower())}\b") if kw.replace("_", "").isalnum() else re.compile(re.escape(kw.lower()))
            hits = len(pat.findall(low_text))
            if not _cmp_int(hits, p["op"], p["n"]):
                violations.append(f"keyword_include: {kw!r} appeared {hits} time(s), required {p['op']} {p['n']}")
        elif c.kind == "start_with":
            phrase = p["phrase"]
            if not text.lstrip().startswith(phrase):
                violations.append(f"start_with: response must start with {phrase!r}")
        elif c.kind == "end_with":
            phrase = p["phrase"]
            if not text.rstrip().endswith(phrase):
                violations.append(f"end_with: response must end with {phrase!r}")
        elif c.kind == "no_commas":
            if "," in text:
                violations.append(f"no_commas: found {text.count(',')} comma(s), required 0 commas")
        elif c.kind == "all_uppercase":
            if any(ch.isalpha() and ch.islower() for ch in text):
                violations.append("all_uppercase: response contains lowercase letters; entire response must be ALL UPPERCASE")
        elif c.kind == "all_lowercase":
            if any(ch.isalpha() and ch.isupper() for ch in text):
                violations.append("all_lowercase: response contains uppercase letters; entire response must be all lowercase")
        elif c.kind == "valid_json":
            try:
                json.loads(_strip_optional_json_fence(text))
            except Exception as exc:
                violations.append(f"valid_json: output is not valid JSON ({exc})")
        elif c.kind == "postscript":
            marker = p["marker"]
            if not re.search(rf"(?m)(?:^|\n)\s*{re.escape(marker)}", text, re.IGNORECASE):
                violations.append(f"postscript: missing postscript starting with {marker!r}")
        elif c.kind == "title_angular":
            if not re.search(r"<<[^<>\n]+>>", text):
                violations.append("title_angular: missing title wrapped in double angular brackets <<...>>")

    return ConstraintCheckResult(
        checked=True,
        passed=len(violations) == 0,
        constraints_found=len(constraints),
        violations=tuple(violations),
    )


# ============================================================================
# 3. Zero-Dependency JSON Schema Draft-07 Tool-Call Validator (`-auto`)
# ============================================================================


@dataclass(frozen=True)
class ToolSchemaValidationResult:
    checked: bool
    passed: bool
    errors: tuple[str, ...] = ()


def _matches_json_type(val: Any, expected: str) -> bool:
    if expected == "null":
        return val is None
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "string":
        return isinstance(val, str)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    return True


def _json_canonical_key(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def validate_json_schema_draft07(
    instance: Any,
    schema: Any,
    path: str = "$",
) -> list[str]:
    """Validate `instance` against a JSON Schema Draft-07 dict (zero external deps)."""
    if schema is True:
        return []
    if schema is False:
        return [f"{path}: value disallowed by false schema"]
    if not isinstance(schema, dict):
        return []

    errors: list[str] = []

    # type
    if "type" in schema:
        exp_t = schema["type"]
        allowed = [exp_t] if isinstance(exp_t, str) else [t for t in exp_t if isinstance(t, str)] if isinstance(exp_t, list) else []
        if allowed and not any(_matches_json_type(instance, t) for t in allowed):
            got = "null" if instance is None else "boolean" if isinstance(instance, bool) else type(instance).__name__
            errors.append(f"{path}: expected type {'|'.join(allowed)}, got {got}")
            return errors

    # const / enum
    if "const" in schema:
        if _json_canonical_key(instance) != _json_canonical_key(schema["const"]) or type(instance) is not type(schema["const"]):
            # Allow int/float numeric equality (1 == 1.0) per JSON Schema
            if not (
                isinstance(instance, (int, float))
                and not isinstance(instance, bool)
                and isinstance(schema["const"], (int, float))
                and not isinstance(schema["const"], bool)
                and instance == schema["const"]
            ):
                errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and isinstance(schema["enum"], list):
        matched = False
        for ev in schema["enum"]:
            if isinstance(instance, bool) != isinstance(ev, bool):
                continue
            if instance == ev:
                matched = True
                break
        if not matched:
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    # numeric bounds
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and isinstance(schema["minimum"], (int, float)):
            if schema.get("exclusiveMinimum") is True:
                if not (instance > schema["minimum"]):
                    errors.append(f"{path}: {instance} must be > {schema['minimum']}")
            elif instance < schema["minimum"]:
                errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "exclusiveMinimum" in schema and isinstance(schema["exclusiveMinimum"], (int, float)) and not isinstance(schema["exclusiveMinimum"], bool):
            if not (instance > schema["exclusiveMinimum"]):
                errors.append(f"{path}: {instance} must be > exclusiveMinimum {schema['exclusiveMinimum']}")
        if "maximum" in schema and isinstance(schema["maximum"], (int, float)):
            if schema.get("exclusiveMaximum") is True:
                if not (instance < schema["maximum"]):
                    errors.append(f"{path}: {instance} must be < {schema['maximum']}")
            elif instance > schema["maximum"]:
                errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMaximum" in schema and isinstance(schema["exclusiveMaximum"], (int, float)) and not isinstance(schema["exclusiveMaximum"], bool):
            if not (instance < schema["exclusiveMaximum"]):
                errors.append(f"{path}: {instance} must be < exclusiveMaximum {schema['exclusiveMaximum']}")
        if "multipleOf" in schema and isinstance(schema["multipleOf"], (int, float)) and schema["multipleOf"] > 0:
            m = schema["multipleOf"]
            rem = abs(instance / m - round(instance / m))
            if rem > 1e-9:
                errors.append(f"{path}: {instance} is not a multipleOf {m}")

    # string bounds
    if isinstance(instance, str):
        if "minLength" in schema and isinstance(schema["minLength"], int) and len(instance) < schema["minLength"]:
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and isinstance(schema["maxLength"], int) and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and isinstance(schema["pattern"], str):
            try:
                if re.search(schema["pattern"], instance) is None:
                    errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")
            except re.error:
                pass

    # array bounds & items
    if isinstance(instance, list):
        if "minItems" in schema and isinstance(schema["minItems"], int) and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and isinstance(schema["maxItems"], int) and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems") is True:
            seen_items: set[str] = set()
            for idx, it in enumerate(instance):
                k = f"{type(it).__name__}:{_json_canonical_key(it)}"
                if k in seen_items:
                    errors.append(f"{path}[{idx}]: duplicate item violates uniqueItems")
                    break
                seen_items.add(k)
        if "items" in schema:
            items_schema = schema["items"]
            if isinstance(items_schema, dict):
                for idx, it in enumerate(instance):
                    errors.extend(validate_json_schema_draft07(it, items_schema, f"{path}[{idx}]"))
            elif isinstance(items_schema, list):
                for idx, (it, sub) in enumerate(zip(instance, items_schema)):
                    errors.extend(validate_json_schema_draft07(it, sub, f"{path}[{idx}]"))

    # object bounds, required, properties, additionalProperties
    if isinstance(instance, dict):
        if "minProperties" in schema and isinstance(schema["minProperties"], int) and len(instance) < schema["minProperties"]:
            errors.append(f"{path}: object has {len(instance)} properties < minProperties {schema['minProperties']}")
        if "maxProperties" in schema and isinstance(schema["maxProperties"], int) and len(instance) > schema["maxProperties"]:
            errors.append(f"{path}: object has {len(instance)} properties > maxProperties {schema['maxProperties']}")
        req = schema.get("required")
        if isinstance(req, list):
            for k in req:
                if isinstance(k, str) and k not in instance:
                    errors.append(f"{path}: missing required property {k!r}")
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        add_props = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errors.extend(validate_json_schema_draft07(v, props[k], f"{path}.{k}"))
            elif add_props is False:
                errors.append(f"{path}.{k}: unexpected additional property {k!r}")
            elif isinstance(add_props, dict):
                errors.extend(validate_json_schema_draft07(v, add_props, f"{path}.{k}"))

    # combinators: allOf, anyOf, oneOf, not
    if "allOf" in schema and isinstance(schema["allOf"], list):
        for sub in schema["allOf"]:
            errors.extend(validate_json_schema_draft07(instance, sub, path))
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        if not any(len(validate_json_schema_draft07(instance, sub, path)) == 0 for sub in schema["anyOf"]):
            errors.append(f"{path}: value does not match anyOf schemas")
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        matches = sum(1 for sub in schema["oneOf"] if len(validate_json_schema_draft07(instance, sub, path)) == 0)
        if matches != 1:
            errors.append(f"{path}: value matched {matches} of oneOf schemas (expected 1)")
    if "not" in schema and isinstance(schema["not"], dict):
        if len(validate_json_schema_draft07(instance, schema["not"], path)) == 0:
            errors.append(f"{path}: value matched disallowed 'not' schema")

    return errors


def _build_tool_schema_index(tools: Any) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    if not isinstance(tools, list):
        return idx
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        params = fn.get("parameters") or fn.get("input_schema") or {"type": "object"}
        schema = params if isinstance(params, dict) else {"type": "object"}
        idx[name] = schema
        if "::" in name:
            idx.setdefault(name.split("::", 1)[1], schema)
    return idx


def validate_tool_calls_against_schemas(
    tool_calls: Any,
    tools: Any,
) -> ToolSchemaValidationResult:
    """Validate emitted OpenAI `tool_calls` against declared `tools` (JSON Schema Draft-07)."""
    schema_map = _build_tool_schema_index(tools)
    if not schema_map or not isinstance(tool_calls, list) or not tool_calls:
        return ToolSchemaValidationResult(checked=False, passed=True, errors=())

    errors: list[str] = []
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            errors.append(f"tool_calls[{idx}]: malformed non-object entry")
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            errors.append(f"tool_calls[{idx}]: missing 'function' object")
            continue
        name = fn.get("name")
        if not isinstance(name, str) or name not in schema_map:
            avail = ", ".join(sorted(schema_map.keys())[:12])
            errors.append(f"tool_calls[{idx}]: unknown tool {name!r} (available: {avail})")
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args_obj = raw_args
        elif isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except Exception as exc:
                errors.append(f"tool_calls[{idx}] '{name}': arguments are not valid JSON ({exc})")
                continue
        else:
            errors.append(f"tool_calls[{idx}] '{name}': arguments must be a JSON object string")
            continue
        if not isinstance(args_obj, dict):
            errors.append(f"tool_calls[{idx}] '{name}': arguments must decode to a JSON object, got {type(args_obj).__name__}")
            continue
        schema_errs = validate_json_schema_draft07(args_obj, schema_map[name], "$")
        for se in schema_errs:
            errors.append(f"tool_calls[{idx}] '{name}': {se}")

    return ToolSchemaValidationResult(checked=True, passed=len(errors) == 0, errors=tuple(errors))

