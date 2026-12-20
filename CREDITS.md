# Credits & Lineage

This repository combines and builds directly on several open-source projects and community breakthroughs for **DeepSeek-V4.1-Flash** on **NVIDIA DGX Spark (GB10)**. Please credit the upstream authors when reusing this fork, scripts, patches, or benchmark numbers.

## Core Inference Engine Lineage

### Andy Shu (`blaesus`) — `dsgx10` (Original Engine)
- Repository: https://github.com/blaesus/dsgx10 (MIT)
- Built the from-scratch C++/CUDA/Rust inference engine (`dsgb10_rank` + `dsfront`), switchless 4× ConnectX-7 RoCEv2 ring runtime, GB10 `sm_121a` MXFP4/FP8 kernels, Engram NVMe tables, and DSpark speculative decoding engine.

### Patrick Moorhead (`@Picom-code`) — `pico-dgx-ds4` (Pico v2)
- Repository: https://github.com/Picom-code/pico-dgx-ds4 (MIT)
- Forked `blaesus/dsgx10` and engineered Pico v2: 1M context window, 16-user multi-stream batching, copy drafts, `DSGB10_OEA`, `DSGB10_CF_MLP`, `DSGB10_CERT`, `DSGB10_END_EARLY`, Gumbel-coupled drafts, L2 prefetch planning, and multimodal image/video encoder integration.
- This repository is forked directly from `Picom-code/pico-dgx-ds4` at commit `922dddb1` with full upstream git history preserved.

## Model & Checkpoint Authors

### DeepSeek AI — `DeepSeek-V4.1-Flash-1017`
- Model: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT)
- Model weights, architecture, top-512 sparse attention, Engram tables, 3-block DSpark MTP speculative drafter, and reference encoding (`encoding-1017`).

### drowzeys ("Keys") — Abliterated `wo_b` L10–35 Overlay
- Model overlay: https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated
- GitHub: https://github.com/drowzeys/
- Created the `wo_b_l10_35_1017.safetensors` overlay supported by `./prepare-weights.sh --abliterated` and pioneered DSpark concurrency/abliteration tooling across the DGX Spark community.

## DGX Spark Recipe & Community Inspiration

### MiaAI-Lab
- Repository: https://github.com/MiaAI-Lab/DeepSeek-v4-Flash-DSpark-2x-DGX-Spark (MIT)
- Inspired this repository's clean operator recipe layout, reproducible scripts, and transparent benchmark reporting, plus `sparkDash` tooling for DGX Spark.
- Thanks also to the broader DGX Spark DeepSeek-V4 community contributors credited in MiaAI-Lab's lineage: **Tony D (`tonyd2wild`)**, **Rafael Caricio**, **Fraser Price**, **@u1tra_instinct**, and **Anemll**.

## Hardware & Systems Tooling

### NVIDIA
- NVIDIA DGX Spark (GB10 `sm_121a` Blackwell unified-memory workstation), CUDA 13 native NVFP4/FP8 MMA instructions, ConnectX-7 `mlx5dv` RDMA-TX flow steering & `tc flower skip_sw` hardware ASIC hairpin offloads, and `nvcr.io/nvidia/pytorch:26.07-py3`.

## `spark-max` Contributions (This Repository)

### Michael De Blok (`@michaeldeblok`) / Bonelli Systems (`bonellisystems`)
- **11 `spark-max` engine commits (`7734aab`..`2d77627`):**
  - Rank-0 page-cache eviction restoring the full `12.00 GiB`/rank RAM session store (`262fccd`)
  - DP=4 row-sharded prefill attention, L2 GEMM swizzle, and prefill profiler (`dcf7804`)
  - Overlapped DP shared expert, L2-resident BF16/FP32 atomic MoE strip combine, BF16 reduce-scatter (`904ba7b`)
  - Zero-spill 32-head fused DP sparse attention (`8a290d5`)
  - `CERT` + `RELAX_P` coexistence and low-temp `RELAX_MAXT` (`968bfc2`)
  - `DSGB10_RING_DIRECT=3` direct opposite-rank RDMA for hardware-hairpinned rings (`5791985`)
  - `RELAX_TGAP`, 1-part mHC boundary, and dynamic decode MoE tail pruning (`309c79f`)
  - Blackwell 488-TFLOPS NVFP4 sparse prefill QK (`ATTN32=3`) & wide core-only MoE pruning (`5e69b38`)
  - Fused MXFP8 attention output + 244-TFLOPS FP8 `wo_a` (`WOA_FP8=1`), singleton-aware solo MoE pruning, and `kMaxP=24` OEA (`ebbf1bc`)
  - Device-side 2,048-token trigram + 32-token bigram anti-repetition guard (`DSGB10_RELAX_NOREP=2048`) in `k_sample` (`2d77627`)
- **ConnectX-7 Hardware ASIC Hairpin Kit (`networking/`):** `cx7_tx_tag.c` RDMA-TX `0x88b5` tagger, auto-discovering `generate-hairpin-conf.sh`, `setup-nic-hairpin.sh`, and `cx7-hairpin.service`.
- **4-Spark DSpark Self-Distillation & Gate Recalibration (`training/`, `cfmlp_wave3.bin`):** Parallel FP8-STE input-bridge drafter distillation pipeline and Wave-3 confidence MLP (`Val BCE 0.592 → 0.371`).
- **5-Section 0K–1M Benchmark Suite (`bench/`, `results/`):** End-to-end speed/goodput, 0K–1M prefill/decode, Thinking ON/OFF, RULER 16K–256K, exact GPU LM-head KL/perplexity, JSON/tool adherence, and 8K+ degeneration verification.

## Unified TP=4 Hardened Fork (`kaka86mm/dsv41-tp4-dgx-spark`)

### `tu95/tu95-dgx-ds4.1` (MIT)
- Repository: https://github.com/tu95/tu95-dgx-ds4.1 (MIT)
- Source of surgical lossless Pure-FP8 prefill kernels (`attn_p32_kernel`, `attn_p_v34`/`v35`, `k_moe_up_v7`, `k_moe_down_l2_v4/v5`, `PF_LEAN_MEM`, `PF_MISC_V2`, `PF_QNORM_FUSE`, `PF_AG_COMP`), decode MoE optimizations (`k_moe_up_v2`/`up16`, `k_moe_down_v2_54`, `k_moe_fused_r16`, `WIDE_OPT`, `WIDE_DENSE_RG`), Consensus PLD, multi-QP cut-through RoCEv2 ring (`rqp=2`, `kSlots=4`, `nslice_ax/rs`), and high-QD `io_uring` SSD KV spill + partial unspill.

### `kaka86mm` — Unified `lossless`/`speed` Serving, GLP-40 & 3-Layer Hardening
- Unified `bonellisystems` Pico v2 (`spark-max` Wave 4 + CX-7 HW Hairpin) with `tu95` lossless Pure-FP8 prefill/decode kernels, multi-QP RDMA ring, and `io_uring` partial-unspill KV tiering under a single CUDA 13.5 Full-LTO binary with atomic `pico-ctl.sh switch {lossless|speed}`.
- Integrated GLP v3 (`hc_fold_pre_engram`) 30-layer residual-stream steering (`glp.cu`/`glp.h`) with mandatory SHA-256 fail-closed verification, per-request `kFlagGlp`/`kSampGlp` masking, and dual-model prefix-cache-isolated routing in `dsfront`.
- Hardened the Rust `dsfront` frontend across OpenAI Chat/Completions, OpenAI Responses API, Anthropic Messages API, and Vision/Video SSRF & bomb defenses (`172/172` unit tests).
- Completed 3-layer adversarial security, correctness, and performance hardening across scheduler/KV/SSD spill, `io_uring`/Engram, CX-7 hairpin systemd persistence, RDMA bootstrap/ordering, sampling/cert-head numerics, 1M indexer, and sm_121a MXFP4/FP8 CUDA kernels.

## Licenses

- All upstream `dsgx10` / `pico-dgx-ds4` code and all `spark-max` engine additions, recipe scripts, networking tools, training scripts, and docs in this repository are **MIT licensed** ([LICENSE](LICENSE)).
- Third-party material inherited from `dsgx10` is detailed in [NOTICE](NOTICE).
- Model weights, Docker base images, and CUDA toolkits remain governed by their respective upstream licenses.
