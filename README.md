# `dsv41-tp4-dgx-spark` — DeepSeek-V4.1-Flash-1214 on 4× NVIDIA DGX Spark (GB10)

<p align="center">
  <strong>English</strong> · <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-dgx-spark?style=flat-square&label=release&labelColor=0f172a&color=10b981"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214-0f172a?style=flat-square&labelColor=0f172a&color=a78bfa"/>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&labelColor=0f172a"/>
  <img alt="Prefill" src="https://img.shields.io/badge/cold%20prefill%2084K-16,390%20tok%2Fs%20(100%25%20Pure--FP8)-2563eb?style=flat-square&labelColor=0f172a"/>
  <img alt="Decode Lossless" src="https://img.shields.io/badge/lossless%20decode-92.4%20C1%20%7C%20441.7%20C16%20%7C%20930.0%20C64-16a34a?style=flat-square&labelColor=0f172a"/>
  <img alt="Decode Speed" src="https://img.shields.io/badge/speed%20decode-113.5%20C1%20%7C%20449.2%20C16%20%7C%201,119.3%20C64-f59e0b?style=flat-square&labelColor=0f172a"/>
  <img alt="APIs" src="https://img.shields.io/badge/APIs-OpenAI%20%7C%20Responses%20%7C%20Anthropic%20%7C%20GLP--40-0891b2?style=flat-square&labelColor=0f172a"/>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&labelColor=0f172a"/>
</p>

<p align="center">
  Unified, production-hardened <b>4× NVIDIA DGX Spark (GB10, <code>sm_121a</code>)</b> inference stack for official <b>DeepSeek-V4.1-Flash-1214</b> over a <b>switchless dual-200GbE ConnectX-7 RoCEv2 hardware-hairpinned ring</b>.<br/>
  Combines <a href="https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark">Pico v2 (<code>spark-max</code> Wave 4 + CX-7 ASIC Hairpin)</a> with surgical lossless Pure-FP8 kernels, multi-QP cut-through RDMA, and <code>io_uring</code> partial-unspill KV tiering from <a href="https://github.com/tu95/tu95-dgx-ds4.1"><code>tu95-dgx-ds4.1</code></a>, plus dual-model <b>GLP-40</b> steering, hardened 4-protocol Rust frontend (<code>dsfront</code>), atomic <code>lossless</code>/<code>speed</code> switching, and full 3-layer security &amp; numerical hardening.
</p>

---

## Highlights

- **One CUDA 13.5 Full-LTO Binary, Two Verified Production Modes (`ops/pico-prod/pico-ctl.sh switch {lossless|speed}`)**:
  - **`lossless` (Default — 100% Target Pure-FP8 + BF16 TP/L2 Reduction + GLP-40)**:
    - **84K Cold Prefill + Needle**: **`16,390 tok/s`** (`84,057` tokens in `5.13 s`, `cached=0`, exact Needle-in-a-Haystack pass) via lossless `attn_p32_v2_kernel<kOutFmt=1>` + `attn_p_v35` + `k_moe_down_l2_v5` + scoped Persisting-L2 pinning (`DSGB10_PF_L2_PIN=1`).
    - **Decode (`T=0.0, bg=0`)**: **`92.4 tok/s`** C1 Base (`96.6` engine), **`93.5 tok/s`** C1 GLP-40 (`0%` steering penalty), **`413–441.7 tok/s`** C16 (`81.96 ms/step`), and **`930.0 tok/s`** C64 (`126.07 ms/step`, flat `116–126 ms` across `R=128..176`, zero serial resume stalls).
  - **`speed` (High-Concurrency Wave 4 MXFP4 + `FUSED_MOE_R8=1` + `OEA=2,24,9`)**:
    - **Decode (`T=0.0, bg=0`)**: **`104.1–113.5 tok/s`** C1 (`R=1: 14.58 ms`), **`449.2 tok/s`** C16 (`66.3–73.1 ms/step`), and **`1,119.3 tok/s`** C64 (`117.8 ms/step`).
- **Dual-Model Runtime GLP-40 Steering (`glp_spec_v3`, Zero Base Overhead)**:
  - Loads a 30-layer GLP v3 GGUF projector (`hc_fold_pre_engram`) with mandatory **SHA-256 fail-closed verification** and 4-rank parity checks at startup (`engine/model/glp.{h,cu}`).
  - Single-pass 640-thread vectorized PDL CUDA kernels masked per request by `kFlagGlp` / `kSampGlp`; base model (`deepseek-v4.1-flash`) and steered model (`deepseek-v4.1-flash-weightless`) are switched dynamically by model name on all 4 APIs with **strict `SessionTable` prefix-cache & KV isolation** and homogeneous batch-prefill separation.
- **Hardened 4-Protocol Rust Frontend (`dsfront`, `172/172` Unit Tests PASS)**:
  - Full OpenAI `/v1/chat/completions`, legacy `/v1/completions`, **OpenAI `/v1/responses`** (including Codex built-ins, `apply_patch` incremental custom tool streaming, bounded per-App GLP-isolated `previous_response_id` history, `store: false`, `GET`/`DELETE`), and **Anthropic `/v1/messages`** (adaptive thinking, `signature_delta`, `output_config`, incremental `input_json_delta`, error `tool_result` + image blocks, SSE ping, image-aware `/count_tokens`).
  - Hardened DSML `StreamParser` (`V41_1214` linear-time grounding spans, incomplete-call recovery, verbatim `namespace::` tool names), bind-before-load graceful drain, 60 s SSE write timeouts, and full **Vision/Video SSRF (IPv4/IPv6 + pinned-IP HTTP client) & decompression-bomb defense**.
- **224 Slots + `1M` Context + `io_uring` SSD Tiering (`6.68 GB/s` Cross-Restart Unspill)**:
  - High-QD `io_uring` KV spill + on-demand **partial unspill** (`DSGB10_PARTIAL_UNSPILL=1`) with fail-closed checksum & non-destructive rollback.
  - Verified live cross-restart `--keep-gib` reload: `115` kept sessions restored in `19.2 ms`, `62.7 MiB` unspilled from NVMe in `9.8 ms` (`6.68 GB/s`), `99.9%` prompt cache hit (`19,839 / 19,859` tokens), Turn-2 TTFT `0.22 s`.
- **ConnectX-7 Hardware ASIC Hairpin (`DSGB10_RING_DIRECT=3`) + Multi-QP Cut-Through RDMA Ring**:
  - `rqp=2`, `kSlots=4`, `ro=1(hw=1)`, `nslice_ax=16`, `nslice_rs=4`, `rslack=2`, `cut=8192`, `rsbal=1` — **0 dropped packets / 0 software-forwarded packets** in hardware `tc flower` ASIC hairpin, managed by hardened `cx7-hairpin.service` + `cx7-tx-tag.service` with automatic preflight healing in `service.sh`.

---

## Real Benchmarks (4× NVIDIA DGX Spark GB10, CUDA 13.5 Full-LTO)

All numbers below were measured live on 4× NVIDIA DGX Spark (`sm_121a`, 128 GiB LPDDR5X/node, 224 slots + 1×1M slot, GLP-40 armed, `T=0.0`, `thinking=false`, `bg=0->0` unless noted).

### 1. `lossless` Mode (Default — 100% Target Pure-FP8 + BF16 Reduction + GLP-40)

| Benchmark | Measured Result | Step / Latency Details |
|---|---:|---|
| **84K Cold Prefill + Needle** | **`16,390 tok/s`** | `84,057` tok in `5.13 s` (`cached=0`), decode `83.8 tok/s`, Needle `PASS` |
| **C1 Base (`deepseek-v4.1-flash`)** | **`92.4 tok/s`** (`85.9–92.4`) | Engine `96.6 tok/s`; `R=1..6`: `18.3 / 21.6 / 24.4 / 27.6 / 30.1 / 33.7 ms` |
| **C1 GLP-40 (`deepseek-v4.1-flash-weightless`)** | **`93.5 tok/s`** (`87.3–93.5`) | Engine `98.0 tok/s` — **0% GLP overhead** |
| **C16 Aggregate (`T=0.0`)** | **`413.2 – 441.7 tok/s`** | `81.96 – 82.68 ms/step` median; 16-req single `batch_prefill_packed` `173–198 ms` |
| **C64 Aggregate (`T=0.0`, warm shared-prefix)** | **`930.0 tok/s`** | `126.07 ms/step` median; flat `R=128: 125.3`, `R=144: 126.8`, `R=160: 122.4`, `R=176: 116.4 ms` |
| **20K Restart `--keep-gib` SSD Unspill** | **`6.68 GB/s`** | `62.7 MiB` in `9.8 ms` (`io_uring`), `99.9%` cached, Turn-2 `0.22 s`, Needle `PASS` |

*(Note: Under stochastic `T=0.6` sampling in `verify_layer3.py`, `cert_head_wide` switches to dense BF16 LM-head at `s_gum_cnt >= 12` and draft acceptance drops, yielding ~`357 tok/s` C16 and ~`676–750 tok/s` C64 depending on live background load.)*

### 2. `speed` Mode (Wave 4 MXFP4 + `FUSED_MOE_R8=1` + `OEA=2,24,9` + `PF_ATTN32=3`)

| Benchmark | Measured Result | Step / Latency Details |
|---|---:|---|
| **C1 Base (`T=0.0`)** | **`104.1 – 113.5 tok/s`** | `R=1: 14.58 ms`, `R=2: 17.80 ms` |
| **C16 Aggregate (`T=0.0`)** | **`449.2 tok/s`** | `66.3 – 73.1 ms/step` median (engine peak `612 tok/s`) |
| **C64 Aggregate (`T=0.0`)** | **`1,093.4 – 1,119.3 tok/s`** | `117.8 ms/step` median |

### 3. Honest Empirical Findings & Negatives Kept OFF

Every major kernel/flag choice was verified by isolated GPU unit tests (0-ULP) and live 4-node A/B:
- **`DSGB10_WIDE_DENSE_RG_MAXR=64` (NOT `128`) in `lossless`**: Extending chunked 64-row GEMVs to `R=128` doubled LPDDR5X weight reads across all 7 dense projections per layer, penalizing `R=128` by **`+12 to +20 ms/step`** and cutting C16 by `-25 tok/s`. Restoring `64` + `DSGB10_WIDE_MOE_BM=auto` + `DSGB10_WIDE_OPT=5` + `DSGB10_DRAFT_OEA=0` lifted C64 from `862 → 930.0 tok/s` and flattened `R=128..176` to `116–126 ms`.
- **`DSGB10_FUSED_MOE_R8=1` in `speed` only (`=0` in `lossless`)**: Pipelined persistent `k_moe_fused_r8` (`KU=2`, double-buffered `ob`) wins strongly on MXFP4 (`speed` C1 `104–113.5 tok/s`), whereas Pure-FP8 (`lossless`) remains faster with `k_moe_up_v2` + SMEM-compressed `k_moe_down_v2_54`.
- **`DSGB10_PF_PACK_V2=0`**: Ported for completeness, kept OFF in production where `MOE_AT=20` + `PF_L2_PIN=1` + `PF_DOWN_V2=3` already hits `16.4K tok/s` lossless cold prefill.

---

## 3-Layer Adversarial Hardening Summary

Before releasing `v1.0.0`, every layer underwent a full adversarial review, fix, GPU/Rust test pass, and live 4-node verification:

1. **Layer 1 — Frontend API & Multimodal Security (`dsfront`)**:
   - Fixed 10 P0s + 14 P1s across OpenAI Chat/Completions, Responses API, Anthropic Messages API, `encoding.rs` DSML streaming, bounded engine channels, graceful shutdown drain, `TCP_NODELAY`, SSE send timeouts, and pinned-IP IPv4/IPv6 SSRF + decompression-bomb defenses (`172/172` `cargo test --lib` + `11/11` live `verify_api_hardening.py`).
2. **Layer 2 — Server Scheduler, KV State, SSD Spill, `io_uring`, Engram, GLP & Ops**:
   - Fixed `choose()`/`unspill()` blocking `on_disk` sessions (restoring real `--keep-gib` SSD persistence), `ring_ok` false-positive serial resumes after `kEnd`/`kLive` prefix forks (`+1.44 s` C64 recovery), `coalesce_ready` premature burst break at `min_n=2` (`+156 ms` recovery), cross-slot migration persistence, `DSGB10_STORE_RAM_GIB` 4-rank parity, `oom_score_adj=0` across all 4 ranks, `O_DIRECT` tail-block `-EINVAL`, `io_uring` `EBUSY` livelock & `fdatasync`/`fadvise` ordering, `aarch64` PAC + CUDA 13.5 Full-LTO `libgcc_s` `backtrace()` `SIGSEGV`, and `cx7_tx_tag` async event resilience.
3. **Layer 3 — RDMA Ring, Model Pipeline, CUDA Graphs & `sm_121a` CUDA Kernels**:
   - Fixed Vision `-1` token sentinel leaking into `PLD=12` (sticky GPU OOB), `cert_head_wide` `fmaxf` silently dropping `NaN` upper bounds, `sample.cu` `INT_MAX` OOB & small-`T` `M * invT` float32 overflow (shifted `logZ_s`), `indexer.cu` multi-session CTA starvation for 9–15 row sessions, `prefill_mhc.cu` stream-0 `cudaMemset` race vs `cudaStreamNonBlocking`, `norm_router.cu` Speed OEA missing `atom.acq_rel.gpu`, `k_allreduce_hc_wide` Warp 0/31 WAW race, MXFP4 `ex==254` (`0*Inf=NaN`) clamp, `: "memory"` clobbers on all `cp.async`/`ldmatrix` inline PTX under Full-LTO, `Flag::seq` RoCEv2 tail-byte ordering, and non-blocking TCP bootstrap timeouts + `SIGPIPE` suppression.
   - All GPU unit tests verified on `sm_121a`: `test_pure_fp8_port` (0-ULP), `test_decode_moe_port`, `test_pattn`, `test_glp`, `spec_batch_test` (`66.5M/0`), and `spill_test` (direct+buffered × uring+sync 4/4 combos).

---

## Repository Layout

| Path | Role |
|---|---|
| `ops/pico-prod/` | **Primary unified production stack** (`pico-ctl.sh`, `serve-prod.sh`, `verify_*.py`): targets `DeepSeek-V4.1-Flash-1214` (CUDA 13.5 Full-LTO, `224` slots, port `8000`, atomic `lossless`/`speed` switching, optional GLP-40). Set `DSGB10_ENCODING=1017` if serving an older `1017` checkpoint. |
| `ds41f-4xgx10-switchless/engine/` | Hardened C++/CUDA `sm_121a` TP4 engine (`dsgb10_rank`) and GPU unit tests. |
| `ds41f-4xgx10-switchless/frontend/` | Hardened 4-protocol Rust frontend (`dsfront`, `172/172` unit tests). |
| `networking/` | ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag.c`, `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, `cx7-hairpin.service`, `cx7-tx-tag.service`). |
| `cfmlp_1214_w1g.bin` | Calibrated `1214` speculative draft confidence MLP table (`5.5 KB`, auto-detected and synced to all 4 ranks by `pico-ctl.sh`). |
| `build.sh`, `start.sh`, `prepare-weights.sh`, `.env.example` | Preserved upstream Bonelli scripts (`1017` / port `8888` / `126` slots); use `prepare-weights.sh` for checkpoint conversion, and `ops/pico-prod/` for serving the unified `1214` stack. |

---

## Quick Start (4× NVIDIA DGX Spark)

### 1. Prerequisites
- 4× NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB unified RAM each), CUDA 13.5+ (`nvcc` + `cuda-compat-13-5`), Rust (`cargo`), passwordless SSH from rank 0 to ranks 1–3.
- 4× 200GbE QSFP112 cables wired in a closed switchless dual-domain ConnectX-7 ring (`libibverbs-dev`, `libmlx5-dev`, `iproute2`).
- Official `DeepSeek-V4.1-Flash-1214` weights converted to `rank{0..3}.dsw` + packed Engram shards (see [docs/UPSTREAM_BONELLI_README.md](docs/UPSTREAM_BONELLI_README.md) and `prepare-weights.sh`). Copy `fleet.conf.example` to `$HOME/dsgb10/fleet.conf` and edit your 4 nodes' SSH targets and ring IPs.
- Optional: GLP v3 steering projector (`glp.dsv41-flash-1214-GLP-40-L1-30.gguf`, not bundled; must be present at identical paths on all 4 ranks if enabled, or set `GLP_FILE=none` to run single-model without GLP).

### 2. Build Engine (CUDA 13.5 Full-LTO), `dsfront`, and CX-7 Hairpin Tagger

```bash
# 1. Build CUDA engine with FULL LTO (recommended)
cd ds41f-4xgx10-switchless/engine
cmake -S . -B build-cu135-full -DCMAKE_BUILD_TYPE=Release -DDSGB10_LTO=FULL
cmake --build build-cu135-full --target dsgb10_rank -j16

# 2. Build Rust multi-protocol frontend
cd ../frontend
cargo build --release

# 3. Build ConnectX-7 hardware hairpin tagger
cd ../../networking
gcc -O2 -Wall -Wextra -o cx7_tx_tag cx7_tx_tag.c -libverbs -lmlx5
```

### 3. Enable ConnectX-7 Hardware ASIC Hairpin (All 4 Nodes)

Install the hairpin kit into `/opt/dsgb10-hairpin/` on all 4 nodes so both the `tc flower` ASIC rules (`cx7-hairpin.service`) and the RDMA-TX `0x88b5` tagger daemon (`cx7-tx-tag.service`) persist across reboots and support automatic preflight healing in `service.sh`:

```bash
# On rank 0: auto-discover ring MACs/IPs from fleet.conf
bash networking/generate-hairpin-conf.sh "$HOME/dsgb10/fleet.conf" networking/hairpin.conf

# On EACH of the 4 nodes (copy networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag,cx7-hairpin.service,cx7-tx-tag.service} first):
sudo install -d -m 755 /opt/dsgb10-hairpin
sudo install -m 755 networking/setup-nic-hairpin.sh networking/cx7_tx_tag /opt/dsgb10-hairpin/
sudo install -m 644 networking/hairpin.conf /opt/dsgb10-hairpin/
sudo install -m 644 networking/cx7-hairpin.service networking/cx7-tx-tag.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cx7-hairpin.service cx7-tx-tag.service
sudo /opt/dsgb10-hairpin/setup-nic-hairpin.sh verify
```

> **Without hardware hairpin**: If you want to test on a standard 2-hop relay ring (or a switched RoCEv2 fabric) before enabling CX-7 ASIC hairpin, launch with `DSGB10_RING_DIRECT=0` (or `DSGB10_RING_DIRECT=2` on a switch). For a non-persistent one-shot hairpin setup without systemd, run `sudo /opt/dsgb10-hairpin/setup-nic-hairpin.sh up`.

### 4. Launch & Switch Modes (`ops/pico-prod/`)

`serve-prod.sh` automatically detects `ds41f-4xgx10-switchless/engine/build-cu135-full/server/dsgb10_rank`, `ds41f-4xgx10-switchless/frontend/target/release/dsfront`, and the bundled `cfmlp_1214_w1g.bin` (you can still place staged binaries under `ops/pico-prod/bin/` or override `DSGB10_BIN`, `DSGB10_FRONT_BIN`, `CF_MLP_FILE`, `CKPT`, `FLEET`, `GLP_FILE`, `DSGB10_ENCODING`). `pico-ctl.sh` automatically syncs `cfmlp_1214_w1g.bin` to `$HOME/dsgb10/cfmlp_1214_w1g.bin` on all 4 ranks before starting.

```bash
# Start in default 100% Pure-FP8 lossless mode (+ GLP-40 if GLP_FILE exists on all 4 ranks)
./ops/pico-prod/pico-ctl.sh start
./ops/pico-prod/pico-ctl.sh status

# Atomically switch to Wave 4 MXFP4 speed mode (and back to lossless anytime)
./ops/pico-prod/pico-ctl.sh switch speed
./ops/pico-prod/pico-ctl.sh switch lossless

# Example overrides: single-model (no GLP), no CX-7 hairpin, or older 1017 checkpoint
GLP_FILE=none DSGB10_RING_DIRECT=0 ./ops/pico-prod/pico-ctl.sh start
```

> **Security notice**: `serve-prod.sh` defaults to loopback-only (`DSGB10_ADDR=127.0.0.1`) with `DSGB10_KEY_FILE=none` (intended for local access or behind an authenticated reverse proxy / LiteLLM gateway). **If you bind a LAN or public address (`DSGB10_ADDR=0.0.0.0` or a node IP), always create a `chmod 600` bearer key file and export `DSGB10_KEY_FILE=/path/to/api.key`.**

### 5. Run Verification & Unit Tests

All live verification scripts auto-detect `/v1/models` and cleanly skip GLP-only checks when running with `GLP_FILE=none`:

```bash
# Live 4-node end-to-end verification
python3 ops/pico-prod/verify_api_hardening.py      # OpenAI, Responses, Anthropic, Vision SSRF checks
python3 ops/pico-prod/verify_layer3.py lossless    # GLP batch prefill (if armed), Engram isolation, 84K needle, C1/C16/C64

# Rust frontend unit tests (172 tests, runs on any host without GPUs)
(cd ds41f-4xgx10-switchless/frontend && cargo test --lib)

# GPU kernel & runtime unit tests (on a GB10 sm_121a node)
cd ds41f-4xgx10-switchless/engine
cmake --build build-cu135-full --target test_pure_fp8_port test_decode_moe_port test_pattn test_glp spec_batch_test spill_test -j16
./build-cu135-full/kernels/test_pure_fp8_port && ./build-cu135-full/kernels/test_decode_moe_port && ./build-cu135-full/kernels/test_pattn
./build-cu135-full/model/test_glp && ./build-cu135-full/model/spec_batch_test && ./build-cu135-full/model/spill_test
```

---

## Credits & License

Licensed under the **MIT License** ([LICENSE](LICENSE)), preserving all upstream attributions in [NOTICE](NOTICE) and [CREDITS.md](CREDITS.md):
- **Andy Shu (`blaesus/dsgx10`)** — Original from-scratch C++/CUDA/Rust engine & switchless RoCEv2 ring (MIT)
- **Patrick Moorhead (`Picom-code/pico-dgx-ds4`)** — Pico v2 1M context, batching, copy drafts, `CERT`, `CF_MLP`, vision (MIT)
- **Michael De Blok / Bonelli Systems (`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`)** — `spark-max` Wave 1–12 kernels, CX-7 ASIC hairpin kit, DSpark distillation (MIT; upstream README archived at [docs/UPSTREAM_BONELLI_README.md](docs/UPSTREAM_BONELLI_README.md))
- **`tu95/tu95-dgx-ds4.1`** — Lossless Pure-FP8 prefill/decode kernels, Consensus PLD, multi-QP cut-through ring, `io_uring` partial-unspill SSD tier (MIT)
- **DeepSeek AI** — `DeepSeek-V4.1-Flash-1214` architecture, reference encoding, and DSpark drafter (MIT)

No model weights or GLP `.gguf` files are included in this repository.
