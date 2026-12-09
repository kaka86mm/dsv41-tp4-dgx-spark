# DeepSeek-V4.1-Flash-1017 on 4× NVIDIA DGX Spark (Pico v2 `spark-max`)

<p align="center">
  <img src="assets/deepseek-4x-spark-retina-card.png" alt="DeepSeek-V4.1-Flash-1017 on 4x NVIDIA DGX Spark (Pico v2 spark-max Wave 12 Final) — 90.02/100 OpenLLMs IQ v1, 96.67% AIME, 90.40% GPQA, 99.39% HE, 1,677 tok/s Peak (126 Slots), 1M Context (0.289s Cached, 0 Swap), Bit-Exact CERT=2" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1017-0f172a?style=flat-square&labelColor=000000" alt="Model">
  <img src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10)-76b900?style=flat-square&labelColor=000000" alt="Hardware">
  <img src="https://img.shields.io/badge/IQ%20Index%20v1-90.02%2F100%20max%20%7C%2088.11%20low-7c3aed?style=flat-square&labelColor=000000" alt="OpenLLMs IQ">
  <img src="https://img.shields.io/badge/prefill-16.4K%20cold%20%7C%202.93M%20cached%20(1M%20ctx)-2563eb?style=flat-square&labelColor=000000" alt="Prefill">
  <img src="https://img.shields.io/badge/decode-198.5%201u%20%7C%201,522%20@%2096u%20SLO%20(1,653%20peak)%20%7C%201,207%20@%2080u%20ON-16a34a?style=flat-square&labelColor=000000" alt="Decode">
  <img src="https://img.shields.io/badge/AIME%2025%2B26-96.67%25%20(58%2F60)%20%7C%20GPQA%2090.4%25-0891b2?style=flat-square&labelColor=000000" alt="AIME & GPQA">
  <img src="https://img.shields.io/badge/integrity-0%20leaks%20%7C%200%20empty%20%7C%200%20cut%20%7C%20KL%200.0269-10b981?style=flat-square&labelColor=000000" alt="Integrity">
  <img src="https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square&labelColor=000000" alt="License">
</p>

Complete, reproducible **4× NVIDIA DGX Spark** recipe and standalone **Pico v2 (`spark-max` Wave 12 Final)** fork for **`deepseek-ai/DeepSeek-V4.1-Flash-1017`** (official or Keys-abliterated `wo_b` L10–35 overlay) over a **switchless 200G ConnectX-7 RoCEv2 ring**:

- **90.02 / 100 (`max`) & 88.11 / 100 (`low`) OpenLLMs Intelligence Index v1 (`1,108` items, Seed `20261202`, `T=1.0, p=1.0`, `0/0/0/0/0` integrity):** First local 4× DGX Spark build to break `90.0` (`+12.77` pts vs Wave 11 `low` `75.34`, `+1.53` pts & **2.05× faster** vs 100% Exact-FP8 W12B `88.49`) — hitting **`96.67%` AIME 2025+2026 (`58/60`)**, **`90.40%` GPQA Diamond**, **`80.00%` APPS-Competition**, **`99.39%` HumanEval-164**, **`98.15%` IFEval (`low`, `97.0%` strict)**, and **`82.42%` BFCL v3 (`low`)** with **`0` DSML leaks, `0` empty replies, `0` truncations, and `0` errors** across `5.03M` tokens!
- **Float32 Gumbel-Max `+INF` Bug Fix + Bit-Exact `DSGB10_CERT=2` Certified LM-Head (`7630149`, `75f8a37`):** Eliminated the upstream `((float)(0xFFFFFF) + 0.5f) * 2^-24 == 1.0f` `+INF` token corruption bug (`0` CJK leaks at model-card `T=1.0, top_p=1.0`), cut matched-prefix decode KL `-74.7%` (`0.1061 -> 0.02689 nats`, `PPL 1.1162`), and added Cauchy-Schwarz **bit-exact Gumbel-max LM-head pruning (`DSGB10_CERT=2`)** — pruning **96.3%–99.6%** of BF16X LM-head CTAs at `T=1.0, p=1.0` with **`0 / 35,384` rank-row mismatches** (`13.3×` safety margin) and 100% bit-identical CRC32 outputs.
- **High-Throughput Lossless Serving (`c=1` to `126` Concurrent Users + `1M` Context):**
  - **`c=1` 5-Workload Suite (`OFF` / `low` / `max`, 3 runs/workload, `0` leaks):** Prose **`93.2` / `96.2` / `98.7` tok/s** (`132.1` / `161.0` / `158.6 ms` TTFT), Code **`149.9` / `170.4` / `146.6` tok/s** (`134.9` / `167.9` / `167.6 ms` TTFT), Chat **`108.3` / `118.0` / `117.1` tok/s** (`189.9` / `200.6` / `203.6 ms` TTFT), JSON **`164.8` / `165.0` / `166.4` tok/s** (`191.0` / `197.2` / `199.7 ms` TTFT, `9/9` valid), Agentic **`190.7` / `198.5` / `162.0` tok/s** (`269.2` / `301.1` / `274.7 ms` TTFT, `9/9` valid tools).
  - **Concurrency & 1M Context (`standard_bench`):** Thinking OFF holds Goodput SLO (`TTFT p95 < 2s` & `> 15 tok/s/stream`) through **`96u` at `1,521.7 tok/s`** (`17.7/u`, `1.30 s` p95 TTFT; `126u` peaks at **`1,653.0 tok/s`** [`14.86/u`, `1.66 s` p95] in the full sweep and **`1,676.8 tok/s`** [`15.0/u`] isolated); Thinking ON passes SLO through **`80u` at `1,207.4 tok/s`** (`16.2/u`, `1.38 s` p95 TTFT; `126u` peaks at **`1,410.2 tok/s`**, or **`1,443.1 tok/s`** with opt-in `DSGB10_DRAFT_WIDE_ND=64:4,80:3`); cold prefill reaches **`16,297` OFF / `16,386` ON tok/s**, and **1M context (`846,432` tokens)** hits **`14,744 tok/s` cold (`57.4 s`), `0.289 s` cached TTFT (`2.93M eff tok/s`, `100%` hit), `130.1 tok/s` decode, and `0.0 MiB` swap** with **100% RULER MN (`16/16`) & QA (`4/4`)**.
- **Opt-In `R5-A@300` Recurrent-Depth Looping (`d=2`, `6e9bfdd`) & Nighttime Dreaming (`pico-dream` Tiers 1+2+3, `ac4b05a`):** Default `DeepSeek-V4.1-Flash-1017` runs untouched `d=1` (`0%` overhead); opt-in `DeepSeek-V4.1-Flash-1017-loop` / `loop_depth: 2` executes two latent core passes (`L24..35` with isolated per-pass SWA KV rings + 8-site stem LoRA). `dreaming/pico_dream.py` defaults to zero-downtime Tier 2 consolidation (episodic memory + context distillation + prefix-cache warming) with opt-in gated Tier 3 LoRA maintenance & automated canary rollback.
- **KV-Cached Thinking Reserve, Hardened DSML Parser & Formal Property Tests (`7630149`, `75f8a37`):** Seamless `--thinking-reserve 8192` wrap-up eliminates empty replies; hardened `StreamParser` recovers stuttered/malformed DSML blocks (`53/53` Rust tests PASS including 160-trial chunk-invariance UTF-8 fuzzing); CUDA `wave12_invariants_test` formally checks `2^20` Gumbel draws (`mean=0.5767, var=1.6405`), `10,000` adversarial `CERT=2` trials (`0` mismatches), and `spec_batch_test` (`39.9M` checks, `0` failed).
- **Hardware ConnectX-7 ASIC Hairpin (`DSGB10_RING_DIRECT=3`):** Eliminates CPU relays on a switchless 4-Spark ring (`2.30 µs` 2-hop RDMA latency, `13.0 GB/s` per domain, **0 drops / 0 software packets**).

Live benchmark dashboard: **https://openllms.bonellisystems.com/** ([markdown mirror](https://openllms.bonellisystems.com/dashboard.md))  
Full benchmark report & raw telemetry: [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md) · [results/decode_workloads.json](results/decode_workloads.json) · [results/full-bench.json](results/full-bench.json) · [results/kl_comparison.json](results/kl_comparison.json).  
Upstream Pico v2 documentation: [docs/UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) · [ds41f-4xgx10-switchless/README.md](ds41f-4xgx10-switchless/README.md).

---

## Headline Performance Progression

| Workload | Pico v2 Base (`922dddb1`) | Wave 8 (`4364327`) | Wave 10 (`f1a4526`) | Wave 11 Speed (`079651a`) | **Wave 12 Final IQ-First (`4cec002` / `a3c9df0`)** |
|---|---:|---:|---:|---:|---:|
| **OpenLLMs IQ Index v1 (`1,108` items)** | — | — | — | `75.34` `low` (`35` leaks) | **`90.02 / 100` `max` · `88.11 / 100` `low` (`0/0/0/0/0` integrity)** |
| **AIME 25+26 / GPQA / APPS / HE (`max`)** | — | — | — | `66.7%` / `74.8%` / `26.7%` / `97.6%` (`low`) | **`96.67%` (`58/60`) / `90.40%` / `80.00%` / `99.39%`** |
| **Decode Fidelity (KL / PPL vs Lossless)** | `0.0000` / `1.118` | `0.1766` / `1.618` | `0.1061` / `1.564` | `0.1061` / `1.564` | **`0.02689 nats` (`-74.7%`) / `1.1162` PPL · `CERT=2` bit-exact** |
| **Active Slots / Swap @ 1M Context** | `16` / — | `60` / `0 MiB` | `96` / `0 MiB` | `126` / `0.0 MiB` | **`126` (`141/144` u; or `82` w/ `2×1M`) / `0.0 MiB` swap** |
| **Peak Cold Prefill / 1M Cached TTFT** | 10,293 / — | 16.6K / `0.280 s` | 16.4K / `0.277 s` | 17.5K / `0.275 s` | **`16,386` ON (`16,297` OFF) / `0.289 s` (`2.93M eff`, `130.1` dec)** |
| **1-User `c=1` (`Agentic` / `Code` / `JSON` / `Chat`)** | 84–147 | 258 / 485 COPY | 249–267 / 521 COPY | 244–282 / 521 COPY | **`198.5` / `170.4` / `165.0` / `118.0` (`low`) · `190.7` / `149.9` / `164.8` / `108.3` (`OFF`)** |
| **Goodput OFF (`<2s` TTFT & `>15/u` SLO)** | — *(16-slot cap)* | 1,449.2 @ 56u | 1,743.9 @ 96u | 1,860.2 @ 126u | **`1,521.7` @ 96u PASS (`17.7/u`, `1.30 s` p95) · `1,653.0` peak @ 126u (`1,676.8` iso)** |
| **Goodput ON (`<2s` TTFT & `>15/u` SLO)** | — *(16-slot cap)* | 1,156.0 @ 60u | 1,451.8 @ 96u | 1,474.4 @ 104u | **`1,207.4` @ 80u PASS (`16.2/u`, `1.38 s` p95) · `1,410.2` peak @ 126u (`1,443.1` WideND)** |
| **API / Tools / CJK=0 / Property Tests** | ~108/131 | ~108/131 | 107/150 | 150/150 API | **`20/20` API+CJK=0 · `7/7` W12 Gate · `53/53` Rust · `39.9M` spec · `10K` CERT=2** |

*(Wave 11 prioritized raw `T=0` speed with `RELAX_P=0.005`, `MOE_PRUNE`, and MXFP4 wide decode; Wave 12 removes all lossy pruning/relaxation, restores Exact-FP8 wide decode + BF16 wide gate, fixes the float32 Gumbel `+INF` bug, and adds bit-exact `CERT=2` + adaptive `WIDE_MOE_BM=auto` + MLE spec tuning — lifting OpenLLMs IQ by **+12.77 pts (`low`) / +14.68 pts (`max`)** while keeping **2.05×** the throughput of pure Exact-FP8.)*

---

## Hardware Requirements & Ring Wiring

- **4× NVIDIA DGX Spark** (GB10 `sm_121a`, 128 GiB unified LPDDR5X each, CUDA 13.0+, Ubuntu / DGX OS).
- **4× 200G QSFP112 DAC/AOC cables** wired in a closed switchless ring across both ConnectX-7 domains (`rocep1s0f0`/`f1` and `roceP2p1s0f0`/`f1`) — **no switch required**:
  - `rank 0 f0 ↔ rank 1 f1`, `rank 1 f0 ↔ rank 2 f1`, `rank 2 f0 ↔ rank 3 f1`, `rank 3 f0 ↔ rank 0 f1` (on both Domain 0 and Domain 1).
- Passwordless SSH (`BatchMode=yes`) from rank 0 to ranks 1–3, plus `libibverbs-dev` / `libmlx5-dev` / `iproute2` / `ethtool` for hardware ConnectX-7 hairpin.
- ~200 GiB free NVMe on rank 0 (checkpoint + converted shards) and ~110 GiB free NVMe on ranks 1–3 (72 GiB `rank{r}.dsw` + 3 GiB Engram + 32 GiB spill reserve).

---

## Quick Start

Run every step from **rank 0** (`spark1`) unless noted otherwise.

### 1. Clone & Configure

```bash
git clone https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark.git
cd DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark

cp .env.example .env
cp fleet.conf.example fleet.conf
```

Edit `fleet.conf` with your 4 hostnames, SSH targets (`RANK1_SSH`..`RANK3_SSH`), and ring IPs (`10.20.x.y`).  
Edit `.env` to pick your profile (`PROFILE=max-speed` or `PROFILE=lossless`) and checkpoint variant (`MODEL_VARIANT=official` or `abliterated`).

### 2. Build Engine, Front End & Hairpin Tagger

```bash
./build.sh                  # Adds --with-vision if you want image/video support
```

Builds `dsgb10_rank`, `dsw_convert`, `engram_pack`, `ring_test` (CUDA 13 `sm_121a`), `dsfront` (Rust OpenAI server), and `networking/cx7_tx_tag` (`mlx5dv` RDMA-TX tagger).

### 3. Download, Convert & Distribute Weights

```bash
# Official DeepSeek-V4.1-Flash-1017:
./prepare-weights.sh --official

# Or official + Keys abliterated wo_b L10-35 overlay (drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated):
./prepare-weights.sh --abliterated
```

This downloads the checkpoint, builds `rank0.dsw`–`rank3.dsw` (~72 GiB each), packs Engram shards (`engram-l1/l14`), installs `cfmlp_wave12.bin` + `cfmlp_cml.bin`, generates `$HOME/api-key` if absent, and distributes rank shards to ranks 1–3 over the 200G ring.

### 4. Enable ConnectX-7 Hardware ASIC Hairpin (Recommended, Lossless)

Auto-discover all 16 ConnectX-7 MACs & ring IPs from `fleet.conf`, copy the hairpin bundle to all 4 Sparks, and bring hardware hairpin up (see [docs/HAIRPIN.md](docs/HAIRPIN.md) for systemd persistence and `ring_test` verification):

```bash
bash networking/generate-hairpin-conf.sh ./fleet.conf

# Copy networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag} to ~/dsgb10/ on all 4 Sparks, then on each Spark:
sudo bash ~/dsgb10/setup-nic-hairpin.sh up
sudo bash ~/dsgb10/setup-nic-hairpin.sh status   # verify skip_sw in_hw rules + hairpin_queue_size=8192
```

*(Prefer CPU-relay ring without sudo NIC changes? Simply set `USE_HAIRPIN=0` in `.env`.)*

### 5. Start & Verify

```bash
./start.sh
./status.sh
./smoke.sh
```

OpenAI-compatible endpoint: **`http://<RANK0_IP>:8888/v1`** (Bearer token in `$HOME/api-key`, served model ID `DeepSeek-V4.1-Flash-1017` plus opt-in `DeepSeek-V4.1-Flash-1017-loop` when `LOOP_ADAPTER_DIR` is present, `1,048,576` max context, **126 concurrent slots** or `SLOTS=82 BIG_SLOTS=2` dual-1M profile).

Day-to-day controls:
- `./status.sh` — service health, `/v1/models`, 4-node unified RAM, ConnectX-7 hardware counters.
- `./stop.sh` (or `./stop.sh --forget` to clear kept KV sessions).
- `PROFILE=lossless ./start.sh` — switch to strictly exact FP16/BF16 mode without editing `.env`.
- Optional wide-ON latency tuning: `PICO_EXTRA="--setenv DSGB10_DRAFT_WIDE_ND=64:4,80:3" ./start.sh` (lifts `126u ON` to `1,443.1 tok/s` and trims `ITL p95` by `14–28 ms`).

---

## Full Wave 12 Benchmark, `c=1` Workloads & IQ Summary

All numbers below were measured on a 4× NVIDIA DGX Spark cluster running locked **Wave 12 Final** (`PROFILE=max-speed`, commit `4cec002` / `a3c9df0`). Raw telemetry lives in [results/BENCHMARK_REPORT.md](results/BENCHMARK_REPORT.md), [results/decode_workloads.json](results/decode_workloads.json), and [results/full-bench.json](results/full-bench.json).

### 1. Run Configuration

| Field | Value |
|---|---|
| **Engine & Branch** | Pico v2 (`dsgb10_rank` + `dsfront`), `spark-max` Wave 12 Final (`4cec002` / `a3c9df0`, 38 commits on `Picom-code/pico-dgx-ds4@922dddb1`) |
| **Model & Weight Quant** | `DeepSeek-V4.1-Flash-1017` (Keys abliterated `wo_b` L10–35): **MXFP4 L3** decode dense for `c<=16` (`DEC_FP4=15, SKIP=2`, `L=0,1,39` exact FP8) + **FP8-L1** `c<=16` router gate (`DEC_GATE=1`), **100% Exact-FP8** wide decode (`WIDE_FP4=0`) + **BF16** wide router gate, **MXFP4 E2M1** routed MoE (`DSGB10_WIDE_MOE_BM=auto`: `R<=192:16`, `R<=320:32`, else `64`), **BF16** embed/head (`gemm_bf16x_head` `M<=640`, bit-exact **`DSGB10_CERT=2`** Cauchy-Schwarz Gumbel-max pruning), **MXFP4** drafter (`DRAFT_FP4=79` + `dspark-ablit-v2` + `cfmlp_wave12.bin`) |
| **KV Cache Quantization** | **FP8 E4M3** sliding window (128 slots/layer) + **MXFP4** compressed KV + **FP4** indexer keys |
| **Wave 12 Key Flags** | `--slots 126 --big-slots 1` (`1× 1M + 125× 64K = 141 <= 144` units), `--top-p 1.0`, `--thinking-reserve 8192 --thinking-reserve-min 2048`, `DSGB10_CERT=2`, `DSGB10_WIDE_MOE_BM=auto`, `DSGB10_WIDE=640`, `DSGB10_GCOUPLE=0.8`, `DSGB10_GCOUPLE_CF=0.835,-0.044`, `DSGB10_CF_TAIL=0.355,0.473`, `--spec-row-ms 15.39,18.55,21.76,24.63,27.67,30.54,33.44,36.33`, `DSGB10_COPY_ENTER=16`, `DSGB10_OEA=2,24,9`, `DSGB10_THINK_EXACT=3`, `DSGB10_THINK_OEA=2,24`, `DSGB10_DSML_EXACT=1`, **ZERO `RELAX_P`**, **ZERO `MOE_PRUNE`**, **ZERO `MOE_PRUNE_WIDE`**, `DSGB10_RING_DIRECT=3`, `DSGB10_RING_RSBAL=1` |
| **Opt-In Wave 12 Features** | `R5-A@300` Recurrent-Depth Looping (`d=2` via `-loop` alias / `loop_depth: 2`, `0%` `d=1` overhead), `pico-dream` Nighttime Dreaming (`dreaming/pico_dream.py`, Tiers 1+2+3, default Tier 2 zero-downtime), `DSGB10_DRAFT_WIDE_ND=64:4,80:3` |

### 2. `c=1` 5-Workload Decode Speed & TTFT (`OFF` / `low` / `max`)

Measured across 3 runs per workload per effort mode (`45` total runs, `20/20` OpenAI API/Tools/CJK=0 gate PASS; raw data in [results/decode_workloads.json](results/decode_workloads.json)):

| Workload | `OFF` Median tok/s | `OFF` Median TTFT | `low` Median tok/s | `low` Median TTFT | `max` Median tok/s | `max` Median TTFT | Avg Comp Tok (`OFF` / `low` / `max`) | Integrity |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Prose** | **93.2** | `132.1 ms` | **96.2** | `161.0 ms` | **98.7** | `158.6 ms` | `512` / `1,097` / `3,483` | `0` leaks |
| **Code** | **149.9** | `134.9 ms` | **170.4** | `167.9 ms` | **146.6** | `167.6 ms` | `512` / `4,120` / `7,519` | `0` leaks |
| **Chat** | **108.3** | `189.9 ms` | **118.0** | `200.6 ms` | **117.1** | `203.6 ms` | `512` / `3,630` / `7,057` | `0` leaks |
| **JSON** | **164.8** | `191.0 ms` | **165.0** | `197.2 ms` | **166.4** | `199.7 ms` | `1,316` / `1,582` / `1,923` | `9/9` valid JSON, `0` leaks |
| **Agentic** *(~6.9K prompt)* | **190.7** | `269.2 ms` | **198.5** | `301.1 ms` | **162.0** | `274.7 ms` | `201` / `199` / `142` | `9/9` valid tools, `0` leaks |

### 3. OpenLLMs Intelligence Index v1 (`1,108` Items, Seed `20261202`, `T=1.0, p=1.0`)

Measured with `inspect_ai 0.3.294` + `inspect_evals 0.30.0` at `C=32` concurrent workers (full scorecards live at https://openllms.bonellisystems.com/):

| Pillar (n) | Wave 11 (`low`) | Wave 12B Exact-FP8 (`low` / `max`) | **Wave 12 Final `low` (`8K` cap)** | **Wave 12 Final `max` (`20K` cap)** |
|---|---:|---:|---:|---:|
| **Composite Index (0–100)** | `75.34` | `87.38` / `88.49` | **`88.11`** *(54.9m @ 514.5 t/s)* | **`90.02`** *(144.5m @ 538.2 t/s — 2.05× faster)* |
| **HumanEval-164 Rush** (`164`) | `97.56%` | `98.78%` / `99.39%` | **`98.78%`** *(244s, 353.8 t/s)* | **`99.39%`** *(617s, 373.3 t/s)* |
| **APPS-Competition** (`30`) | `26.67%` | `70.00%` / `76.67%` | **`76.67%`** (`23/30`) | **`80.00%`** (`24/30`) |
| **AIME 2025 + 2026** (`60`) | `66.67%` | `86.67%` / `91.67%` | **`83.34%`** (`76.7%` / `90.0%`) | **`96.67%`** (`58/60`: `29/30` + `29/30`) |
| **GPQA Diamond** (`198`) | `74.75%` | `88.89%` / `89.90%` | **`89.39%`** (`177/198`) | **`90.40%`** (`179/198`) |
| **MMLU-Pro** (`200`) | `86.50%` | `90.50%` / `85.50%` | **`88.00%`** (`176/200`) | **`87.00%`** (`174/200`) |
| **BFCL v3 Agentic Tools** (`256`) | `82.81%` | `80.08%` / `78.52%` | **`82.42%`** (`211/256`) | **`78.91%`** (`202/256`) |
| **IFEval** (`200`) | `92.61%` | `96.71%` / `97.74%` | **`98.15%`** (`97.0%` strict) | **`97.74%`** (`96.5%` strict) |
| **Integrity (Leaks / Empty / Cut / Kills / Err)** | `35` leaks | `0 / 0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0 / 0`** (`2.05M` tok) | **`0 / 0 / 0 / 0 / 0`** (`5.03M` tok) |

### 4. Concurrency, Goodput & `0K → 1M` Context Scaling (`standard_bench`)

#### Concurrency & Goodput — Thinking OFF (`max_tokens=512`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 138.38 (138.38) | 131.87 | 0.258 | 172.9 / 172.9 | 0.02 / 34.03 | **PASS** |
| 2 | 93.70 (93.11) | 176.56 | 0.345 | 223.3 / 286.8 | 0.02 / 39.29 | **PASS** |
| 4 | 71.01 (66.90) | 254.24 | 0.497 | 400.5 / 401.3 | 0.02 / 50.66 | **PASS** |
| 8 | 54.17 (50.26) | 392.84 | 0.767 | 241.4 / 242.9 | 0.02 / 72.30 | **PASS** |
| 16 | 42.09 (39.84) | 620.77 | 1.212 | 348.9 / 352.6 | 0.01 / 90.25 | **PASS** |
| 32 | 32.33 (30.01) | 929.88 | 1.816 | 564.6 / 572.4 | 0.01 / 120.93 | **PASS** |
| 48 | 26.51 (24.61) | 1,143.02 | 2.232 | 700.0 / 711.8 | 0.01 / 142.44 | **PASS** |
| 64 | 22.96 (21.21) | 1,309.51 | 2.558 | 895.5 / 908.1 | 0.01 / 168.65 | **PASS** |
| 80 | 20.05 (18.49) | 1,424.53 | 2.782 | 1,073.5 / 1,092.4 | 0.01 / 193.56 | **PASS** |
| **96** | **17.70 (16.50)** | **1,521.71** | **2.972** | **1,285.9 / 1,302.0** | **0.01 / 213.31** | **MAX GOODPUT (PASS)** |
| 126 | 14.86 (13.68) | **1,652.96** *(1,676.8 / 15.0 iso)* | 3.228 | 1,640.8 / 1,662.3 | 0.01 / 244.97 | FAIL (`<15/u` in sweep) |

#### Concurrency & Goodput — Thinking ON (`max_tokens=1024`, `t=0.0`)

| Streams | Per-Stream Mean (Min) tok/s | Aggregate tok/s | Req/s | TTFT p50 / p95 (ms) | Event ITL p50 / p95 (ms) | Goodput SLO (`TTFT<2s` & `>15 tok/s`) |
|---:|---:|---:|---:|---|---|---:|
| 1 | 113.68 (113.68) | 111.37 | 0.109 | 178.2 / 178.2 | 0.03 / 27.44 | **PASS** |
| 2 | 74.68 (74.64) | 145.49 | 0.142 | 268.7 / 345.5 | 0.02 / 39.53 | **PASS** |
| 4 | 53.40 (52.75) | 205.57 | 0.201 | 528.7 / 529.5 | 0.02 / 57.75 | **PASS** |
| 8 | 40.14 (38.05) | 301.10 | 0.294 | 300.0 / 302.2 | 0.03 / 68.47 | **PASS** |
| 16 | 33.19 (31.74) | 501.53 | 0.490 | 434.2 / 437.4 | 0.02 / 85.93 | **PASS** |
| 32 | 25.22 (24.08) | 759.18 | 0.741 | 645.8 / 654.3 | 0.02 / 111.71 | **PASS** |
| 48 | 20.66 (20.00) | 943.57 | 0.921 | 899.4 / 908.6 | 0.01 / 133.91 | **PASS** |
| 64 | 18.01 (17.26) | 1,084.49 | 1.059 | 1,117.6 / 1,131.7 | 0.01 / 154.32 | **PASS** |
| **80** | **16.20 (15.40)** | **1,207.41** | **1.179** | **1,361.5 / 1,376.5** | **0.01 / 172.48** | **MAX GOODPUT (PASS)** |
| 96 | 14.49 (13.61) | 1,279.67 | 1.250 | 1,594.2 / 1,617.3 | 0.01 / 192.03 | FAIL (`<15/u`) |
| 126 | 11.89 (11.41) | **1,410.23** *(1,443.1 opt-in `WideND`)* | 1.377 | 1,796.6 / 2,246.8 | 0.01 / 219.86 | FAIL (`<15/u`, `>2s`) |

#### Prefill (Cold vs Prefix-Cached) & Decode at Depth (`0K → 1M`, Thinking OFF)

| Context | Prompt Tokens | Cold Prefill (tok/s) | Cold TTFT (s) | Cache Hit | Cached TTFT (s) | Cached Eff. Prefill (tok/s) | Decode at Depth (tok/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0K | 36 | 264.1 | 0.136 | — | — | — | 110.8 |
| 16K | 13,793 | 13,180.9 | 1.046 | 97% | **0.217** | 63,510 | **140.1** |
| 32K | 27,654 | 14,344.9 | 1.928 | 96% | **0.256** | 108,163 | **138.1** |
| 64K | 55,476 | 14,860.3 *(16,385.7 ON)* | 3.733 | 100% | **0.197** | 281,985 | **125.0** |
| 128K | 110,799 | **16,297.1** | 6.799 | 100% | **0.204** | 544,395 | **137.7** |
| 256K | 221,612 | **16,147.1** | 13.725 | 100% | **0.223** | 993,336 | **120.9** |
| 512K | 443,621 | **15,860.5** | 27.970 | 100% | **0.225** | 1,972,733 | **118.0** |
| **1M** | **846,432** | **14,743.7** | **57.410** | **100%** | **0.289** | **2,930,007** | **130.1** |

### 5. Fidelity, Hardware Limits, Quality & Formal Property Tests

| Check / Gate | Wave 12 Final Result |
|---|---|
| **Memory & Swap @ `1M` Context (`846,432` tok)** | **`116.12 GiB` peak GPU VRAM/rank · `0.0 MiB` swap delta · `0` OOM / `0` spill** |
| **Matched-Prefix Decode KL & Perplexity** | **KL `0.02689 nats`** (`-74.7%` vs Wave 11 `0.10606`) · **PPL `1.1162`** (exact match to lossless `1.1184`) |
| **Bit-Exact `DSGB10_CERT=2` Verification** | **`0 / 35,384` rank-row mismatches** live (`8,846` rows across 4 ranks, **96.3%–99.6%** CTA pruning, `13.3×` margin) + 100% bit-identical CRC32 across `3,200` `T=1.0, p=1.0` tokens |
| **RULER Long-Context Recall (`16K–128K`)** | **`16/16 (100%)` Multi-Needle · `4/4 (100%)` Multi-Hop QA · `12/12 (100%)` near-AGG** |
| **Structured JSON, Tools, Spot & Long-Out** | **`12/12` JSON & `8/8` Tools (`100%`) · `20/20` API/CJK=0 · `12/12` Spot (`6/6` OFF + `6/6` ON) · `4K/8K` Long-Out PASS** (`152.5` OFF `rep16=0.0` / `152.4` ON `8,216 tok`, `rep16=0.0064`) |
| **Formal CUDA & Rust Property Tests** | **`wave12_invariants_test` PASS** (`2^20` Gumbel draws finite + CPU/GPU/`dspark` parity `mean=0.5767, var=1.6405`; `10,000` adversarial `CERT=2` trials `0` miss; `28,023` empty-rank NaN-free checks) · **`spec_batch_test` PASS** (`39,931,808` checks, `0` failed) · **`dsfront cargo test` `53/53` PASS** (`160`-trial UTF-8 DSML chunk-invariance fuzz) · **`tools/wave12_gate.py` `7/7` PASS** |

---

## Optional: 4-Spark DSpark Self-Distillation, Looping & Nighttime Dreaming

- **Opt-In Recurrent-Depth Looping (`R5-A@300`, `d=2`):** Set `LOOP_ADAPTER_DIR` in `.env` to serve `DeepSeek-V4.1-Flash-1017-loop` alongside the untouched `d=1` default, or send `"loop_depth": 2` per request.
- **Nighttime Dreaming (`dreaming/pico_dream.py`):** Run `python3 dreaming/pico_dream.py --help` for zero-downtime Tier 2 episodic consolidation + prefix-cache warming (default) or opt-in gated Tier 3 LoRA maintenance with canary rollback.
- **Self-Distill DSpark Drafter (`training/`):** Full 4-Spark parallel FP8-STE distillation and `cfmlp` recalibration pipeline. See [training/README.md](training/README.md).
- **Re-run the 5-Section Benchmark (`bench/`):**
  ```bash
  FLEET=./fleet.conf python3 bench/full_bench.py --out results/my-bench.json --sections all
  ```

---

## Repository Map

| Path | Purpose |
|---|---|
| `.env.example`, `fleet.conf.example` | Cluster, profile (`max-speed` / `lossless`), and 4-Spark ring topology templates |
| `build.sh`, `prepare-weights.sh` | Compile engine/frontend/tagger; download, convert (`--official` / `--abliterated`), and distribute shards |
| `start.sh`, `stop.sh`, `status.sh`, `smoke.sh` | Cluster lifecycle, health/memory/hairpin status, and live smoke checks |
| `vision-enc.sh`, `vision.Dockerfile` | Optional multimodal image & video encoder sidecar (`dsgx10-vision:v2`) |
| `cfmlp_wave12.bin`, `cfmlp_wave3.bin` | MLE-calibrated Wave 12 speculative confidence MLP gate (plus Wave 3 archive) |
| `dreaming/` | `pico-dream` Nighttime Dreaming Tiers 1+2+3 (zero-downtime Tier 2 default + canary-gated Tier 3) |
| `networking/` | ConnectX-7 hardware ASIC hairpin kit (`cx7_tx_tag.c`, `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, `cx7-hairpin.service`) |
| `training/` | 4-Spark parallel FP8-STE DSpark drafter self-distillation & CF_MLP recalibration scripts |
| `bench/`, `results/` | 5-section benchmark harness, `c=1` 5-workload suite (`results/decode_workloads.json`), and verified Wave 12 results |
| `docs/` | [PATCHES.md](docs/PATCHES.md) (`spark-max` commits), [HAIRPIN.md](docs/HAIRPIN.md), [TUNING.md](docs/TUNING.md), [UPSTREAM_PICO_README.md](docs/UPSTREAM_PICO_README.md) |
| `ds41f-4xgx10-switchless/` | Full Pico v2 C++/CUDA/Rust engine with all 38 `spark-max` commits (Waves 1–12) + `wave12_invariants_test.cu` + `tools/wave12_gate.py` |

---

## Troubleshooting

- **Rank 0 has less free RAM than ranks 1–3 (smaller session store):** Commit `262fccd` automatically evicts Linux page cache from `~/dsgb10` (`engram-src`), `~/.cache/huggingface`, and `ckpt-ablit` at startup. If you store large extra training dumps on rank 0, remove them or `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` before `./start.sh` so all 4 ranks allocate the full `12.00 GiB` RAM session store.
- **Hairpin `status` shows 0 hardware packets or `ring_test` fails:** Verify `sudo bash setup-nic-hairpin.sh status` shows `in_hw`, `skip_sw`, `hairpin_queue_size=8192`, and `cx7_tx_tag` running on **all 4 Sparks**, and test with Pico stopped:
  ```bash
  cd ds41f-4xgx10-switchless
  DSGB10_RING_DIRECT=3 DSGB10_RING_RSBAL=1 FLEET=../fleet.conf engine/comm/run4.sh engine/build/comm/ring_test
  ```
- **Need bit-exact zero-KL reproducibility:** Run `PROFILE=lossless ./start.sh` (see [docs/TUNING.md](docs/TUNING.md)).

---

## Credits

See [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE) for full upstream attribution (`Picom-code/pico-dgx-ds4`, DeepSeek AI, NVIDIA CUDA/mlx5dv, and the Keys abliteration overlay).
