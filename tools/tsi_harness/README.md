# Opt-In Test-Time Superintelligence (TSI) Harness

Zero-dependency (Python 3.10+ stdlib only) OpenAI- & Anthropic-compatible proxy/router sitting
cleanly in front of `dsfront` (`http://127.0.0.1:8888/v1`).

## Guarantees
- **100% Frozen Stock Weights & Zero Contamination:** Pure inference-time orchestration; zero
  benchmark-specific strings, keywords, dataset templates, or test-suite peeking.
- **Strictly Opt-In / Zero Default Regression:** Requests to the base model ID (e.g.
  `DeepSeek-V4.1-Flash-1214`) are forwarded transparently with byte-identical SSE streaming,
  tool-call pass-through, and zero overhead.

## Opt-In Virtual Models
- `<model>-r5`: Execution-Verified Bounded Repair (Code). Extracts candidate Python code, runs
  ONLY problem-provided examples (`>>>` doctests, `assert` statements, `Input`/`Output` stdin-stdout
  pairs) + safe input-only boundary smoke probes in an isolated zero-network subprocess sandbox,
  and repairs up to 4 times on assertion/runtime/output mismatch without regressing prior candidates.
- `<model>-best3` / `<model>-best4`: 1x-Latency Parallel Consensus (Math/STEM/Reasoning). Fires
  3 or 4 diverse independent chains in parallel, normalizes canonical final answers (balanced
  `\boxed{}`, fractions/decimals, choice letters, exact strings/JSON), short-circuits immediately
  once strict majority is achieved, or invokes a deterministic tie-break synthesis judge.
- `<model>-auto`: General Verifiers + Sticky Epoch-Watermark `SIM` Context Compaction. Deterministic
  programmatic formatting/word-count/keyword constraint checker & repair, JSON Schema Draft-07
  tool-call validator & repair, and 1M-horizon `SIM` compaction (`emergency_tokens=750_000`,
  `recompact_min_new_turns=20`, protected tail) preserving >98% KV-cache hits.
- `<model>-tsi`: Unified Smart Router. Automatically dispatches code prompts -> `-r5`, hard math /
  multiple-choice / deductive reasoning -> `-best3`, strict constraints / tool calling / long
  context -> `-auto`, and ordinary chat -> fast single-pass `d=1`.
- Legacy compatible aliases also exposed: `<model>-tsi-k3`, `<model>-tsi-code`, `<model>-tsi-compact`.

## CLI Launch
```bash
python3 tools/tsi_harness/tsi_proxy.py \
  --listen 127.0.0.1:8889 \
  --upstream http://127.0.0.1:8888/v1 \
  --verify-code \
  --emergency-tokens 750000 \
  --recompact-min-new-turns 20
```

## Tests
```bash
pytest -v tools/tsi_harness/test_tsi_harness.py
```
