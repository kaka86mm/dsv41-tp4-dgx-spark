# `dsv41-tp4-dgx-spark` — 4× NVIDIA DGX Spark (GB10) 全栈无损/极速双模推理引擎

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214-0f172a?style=flat-square&labelColor=0f172a&color=a78bfa"/>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&labelColor=0f172a"/>
  <img alt="Prefill" src="https://img.shields.io/badge/84K%20%E5%86%B7%E9%A2%84%E5%A1%AB-16,390%20tok%2Fs%20(100%25%20Pure--FP8)-2563eb?style=flat-square&labelColor=0f172a"/>
  <img alt="Decode Lossless" src="https://img.shields.io/badge/lossless%20%E8%A7%A3%E7%A0%81-92.4%20C1%20%7C%20441.7%20C16%20%7C%20930.0%20C64-16a34a?style=flat-square&labelColor=0f172a"/>
  <img alt="Decode Speed" src="https://img.shields.io/badge/speed%20%E8%A7%A3%E7%A0%81-113.5%20C1%20%7C%20449.2%20C16%20%7C%201,119.3%20C64-f59e0b?style=flat-square&labelColor=0f172a"/>
  <img alt="APIs" src="https://img.shields.io/badge/APIs-OpenAI%20%7C%20Responses%20%7C%20Anthropic%20%7C%20GLP--40-0891b2?style=flat-square&labelColor=0f172a"/>
  <img alt="License" src="https://img.shields.io/badge/license-MIT-38bdf8?style=flat-square&labelColor=0f172a"/>
</p>

<p align="center">
  面向 <b>4× NVIDIA DGX Spark（GB10, <code>sm_121a</code>）</b> 无交换机双 200GbE ConnectX-7 RoCEv2 硬件 Hairpin 环形集群的 <b>DeepSeek-V4.1-Flash-1214</b> 生产级整合推理栈。<br/>
  深度融合 <a href="https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark">Pico v2（<code>spark-max</code> Wave 4 + CX-7 ASIC Hairpin）</a> 与 <a href="https://github.com/tu95/tu95-dgx-ds4.1"><code>tu95-dgx-ds4.1</code></a> 的全套无损 Pure-FP8 算子、多 QP Cut-Through RDMA 与 <code>io_uring</code> 部分回载 SSD KV 分层，原生集成 <b>GLP-40 双模型实时切换</b>、四协议加固 Rust 前端（<code>dsfront</code>）、<code>lossless</code>/<code>speed</code> 一键切换与三层全栈安全/数值加固。
</p>

---

## 核心特性

- **单份 CUDA 13.5 Full-LTO 二进制，双生产模式一键原子切换（`ops/pico-prod/pico-ctl.sh switch {lossless|speed}`）**
  - **`lossless`（默认生产模式 — 100% Target Pure-FP8 + BF16 TP/L2 归约 + GLP-40）**：
    - **84K 冷预填 + 大海捞针**：**`16,390 tok/s`**（`84,057` tokens / `5.13 s`，`cached=0`，Needle 精确命中），由无损 `attn_p32_v2_kernel<kOutFmt=1>` + `attn_p_v35` + `k_moe_down_l2_v5` + 逐层 Persisting-L2 钉扎（`DSGB10_PF_L2_PIN=1`）驱动。
    - **解码吞吐（`T=0.0, bg=0`）**：C1 Base **`92.4 tok/s`**（引擎 `96.6`）、C1 GLP-40 **`93.5 tok/s`**（GLP 零损耗）、C16 **`413–441.7 tok/s`**（`81.96 ms/step`）、C64 **`930.0 tok/s`**（`126.07 ms/step`，`R=128..176` 全段压平至 `116–126 ms`，共享前缀零串行 resume 抖动）。
  - **`speed`（极限并发模式 — Wave 4 运行时 MXFP4 + `FUSED_MOE_R8=1` + `OEA=2,24,9`）**：
    - **解码吞吐（`T=0.0, bg=0`）**：C1 **`104.1–113.5 tok/s`**（`R=1: 14.58 ms`）、C16 **`449.2 tok/s`**（`66.3–73.1 ms/step`）、C64 **`1,119.3 tok/s`**（`117.8 ms/step`）。
- **双模型运行时 GLP-40 破甲控制（`glp_spec_v3`，Base 路径零开销）**：
  - 启动时 4 机一致加载 30 层 GLP v3 GGUF 投影矩阵（`hc_fold_pre_engram`），强制 **SHA-256 fail-closed 校验**（`engine/model/glp.{h,cu}`）。
  - 单遍 640 线程向量化 PDL CUDA 核，按请求级 `kFlagGlp` / `kSampGlp` 掩码生效；通过模型名（`deepseek-v4.1-flash` vs `deepseek-v4.1-flash-weightless`）在四个 API 端点实时切换，前端 `SessionTable` 与后端 `batch_prefill` 严格按 GLP 标志隔离，绝不串缓存。
- **生产加固四协议 Rust 前端（`dsfront`，`172/172` 单测全过）**：
  - 完整对齐 OpenAI `/v1/chat/completions`、`/v1/completions`、**OpenAI `/v1/responses`**（支持 Codex 内置工具、`apply_patch` 增量流式自定义工具、按 App 隔离有界 `previous_response_id` 历史、`store: false`、`GET`/`DELETE`）与 **Anthropic `/v1/messages`**（自适应 thinking、`signature_delta`、`output_config`、增量 `input_json_delta`、错误 `tool_result` 与图片块、SSE ping、计图 `/count_tokens`）。
  - 线性时间 `V41_1214` DSML 流式解析器（截断恢复、原样保留 `namespace::` 工具名）、先绑定端口再加载与优雅排空、60s SSE 写超时、完整 **Vision/Video IPv4/IPv6 固定 IP SSRF 防护与解压缩炸弹防护**。
- **224 槽位 + `1M` 上下文 + `io_uring` SSD 分层（跨重启 `6.68 GB/s` 续热）**：
  - 高队列深度 `io_uring` SSD 落盘与按需 **部分回载（`DSGB10_PARTIAL_UNSPILL=1`）**，校验和 fail-closed + 非破坏回滚。
  - 现网实测跨重启 `--keep-gib` 闭环：`115` 个持久化会话 `19.2 ms` 重载，`62.7 MiB` 状态 `9.8 ms` 从 NVMe 回载（`6.68 GB/s`），20K 提示词 `99.9%` 命中（`19,839/19,859`），二轮延迟 `0.22 s`。
- **ConnectX-7 硬件 ASIC Hairpin（`DSGB10_RING_DIRECT=3`）+ 多 QP Cut-Through RDMA 环**：
  - `rqp=2`、`kSlots=4`、`ro=1(hw=1)`、`nslice_ax=16`、`nslice_rs=4`、`rslack=2`、`cut=8192`、`rsbal=1` — 硬件 `tc flower` ASIC 转发 **0 丢包 / 0 软件回落包**，配套持久化 `cx7-hairpin.service` + `cx7-tx-tag.service` 与 `service.sh` 启动前自动自愈。

---

## 实测性能总表（4× NVIDIA DGX Spark GB10，CUDA 13.5 Full-LTO）

以下均为 4 机现网实测（`sm_121a`，单机 128 GiB 统一内存，224 槽 + 1×1M 槽，GLP-40 常驻就绪，`T=0.0`，`thinking=false`，`bg=0->0`）：

### 1. `lossless` 模式（默认 — 100% Target Pure-FP8 + BF16 归约 + GLP-40）

| 指标 | 实测成绩 | 步时与细节 |
|---|---:|---|
| **84K 冷预填 + 大海捞针** | **`16,390 tok/s`** | `84,057` tok / `5.13 s`（`cached=0`），解码 `83.8 tok/s`，Needle 精确命中 |
| **C1 Base（`deepseek-v4.1-flash`）** | **`92.4 tok/s`**（`85.9–92.4`） | 引擎 `96.6 tok/s`；`R=1..6`：`18.3 / 21.6 / 24.4 / 27.6 / 30.1 / 33.7 ms` |
| **C1 GLP-40（`deepseek-v4.1-flash-weightless`）** | **`93.5 tok/s`**（`87.3–93.5`） | 引擎 `98.0 tok/s` — **GLP 零性能损耗** |
| **C16 聚合（`T=0.0`）** | **`413.2 – 441.7 tok/s`** | 中位 `81.96 – 82.68 ms/step`；16 路单次 `batch_prefill_packed` `173–198 ms` |
| **C64 聚合（`T=0.0`，共享前缀）** | **`930.0 tok/s`** | 中位 `126.07 ms/step`；`R=128: 125.3`, `R=144: 126.8`, `R=160: 122.4`, `R=176: 116.4 ms` |
| **20K 跨重启 SSD 续热（`--keep-gib`）** | **`6.68 GB/s`** | `62.7 MiB` / `9.8 ms`（`io_uring`），`99.9%` 缓存命中，二轮 `0.22 s`，Needle 命中 |

### 2. `speed` 模式（Wave 4 MXFP4 + `FUSED_MOE_R8=1` + `OEA=2,24,9` + `PF_ATTN32=3`）

| 指标 | 实测成绩 | 步时与细节 |
|---|---:|---|
| **C1 Base（`T=0.0`）** | **`104.1 – 113.5 tok/s`** | `R=1: 14.58 ms`，`R=2: 17.80 ms` |
| **C16 聚合（`T=0.0`）** | **`449.2 tok/s`** | 中位 `66.3 – 73.1 ms/step`（引擎峰值 `612 tok/s`） |
| **C64 聚合（`T=0.0`）** | **`1,093.4 – 1,119.3 tok/s`** | 中位 `117.8 ms/step` |

### 3. 诚实的负样本与踩坑记录（均已 A/B 实证并保持关闭）

- **`DSGB10_WIDE_DENSE_RG_MAXR=64`（`lossless` 禁用 `128`）**：强行把 64 行分块 GEMV 扩到 `R=128` 会让每层 7 个稠密矩阵双倍读 LPDDR5X，导致 `R=128` 慢 `+12~20 ms/step`、C16 掉 `25 tok/s`；改回 `64` 并配合 `WIDE_MOE_BM=auto` + `WIDE_OPT=5` + `DRAFT_OEA=0` 后，C64 从 `862` 飙回 **`930.0 tok/s`** 且全段无尖峰。
- **`DSGB10_FUSED_MOE_R8=1` 仅在 `speed` 开启**：持久化 `k_moe_fused_r8` 在 MXFP4 下优势明显（驱动 `speed` C1 破 `113.5 tok/s`），但 Pure-FP8 下 `up_v2 + down_v2_54` 仍更快。
- **`aarch64` PAC + CUDA 13.5 Full-LTO 崩溃坑**：`main.cpp` 中调用 glibc `backtrace()` 会在 `libgcc_s.so.1` `_Unwind_Backtrace` 内触发 `SIGSEGV`，已替换为纯异步信号安全实现（`alarm(3)` + `SA_RESETHAND | SA_ONSTACK`）。

---

## 三层全栈对抗审查与加固摘要

1. **第一层（API 与应用层 `dsfront`）**：修复 10 个 P0 + 14 个 P1，覆盖 OpenAI / Responses / Anthropic 协议细节、DSML 解析器、`V41_1214` 重建、有界队列、SSE 写超时、固定 IP SSRF 与图片/视频解压缩炸弹防护（`172/172` Rust 单测 + `11/11` 现网脚本全过）。
2. **第二层（调度器 / KV 状态 / SSD Spill / `io_uring` / Engram / Hairpin / 运维）**：修复 `choose()`/`unspill()` 导致 `--keep-gib` 失效、`ring_ok` 在 `kEnd`/`kLive` 奇数长热前缀复用后误触发 64 路串行 resume（挽回 `+1.44 s`）、`coalesce_ready` 过早跳出拆批（挽回 `+156 ms`）、跨槽迁移丢状态、4 机 RAM 池校验、`oom_score_adj=0`、`O_DIRECT` 尾块 `-EINVAL`、`io_uring` `EBUSY` 活锁、GLP 强制哈希及 CX-7 `cx7_tx_tag` 异步事件容错。
3. **第三层（RDMA 环 / 推理流水线 / CUDA Graph / `sm_121a` 核函数）**：修复多模态 `-1` 哨兵流入 `PLD=12` 导致 GPU 越界、`cert_head_wide` `fmaxf` 吞 `NaN` 上界、`sample.cu` `INT_MAX` 越界与极小温度 `M * invT` 溢出、`indexer.cu` 多会话 9–15 行 CTA 饥饿、`prefill_mhc.cu` stream-0 竞态、`norm_router.cu` OEA 缺 `atom.acq_rel.gpu`、`k_allreduce_hc_wide` Warp 0/31 竞态、MXFP4 `ex==254`（`0*Inf=NaN`）、Full-LTO 下全部内联 `cp.async`/`ldmatrix` 补 `: "memory"` clobber、`Flag::seq` RoCEv2 末字节序及 TCP bootstrap 超时/防 `SIGPIPE`。全部 GPU 单测（`test_pure_fp8_port` 0-ULP、`test_decode_moe_port`、`test_pattn`、`test_glp`、`spec_batch_test` `66.5M/0`、`spill_test` 4/4）实机通过。

---

## 快速部署（4× NVIDIA DGX Spark）

```bash
# 1. 编译 CUDA 13.5 Full-LTO 引擎
cd ds41f-4xgx10-switchless/engine
cmake -S . -B build-cu135-full -DCMAKE_BUILD_TYPE=Release -DDSGB10_LTO=FULL
cmake --build build-cu135-full --target dsgb10_rank -j16

# 2. 编译 Rust 前端
cd ../frontend && cargo build --release

# 3. 编译 ConnectX-7 硬件 Hairpin 标记器
cd ../../networking && gcc -O2 -Wall -Wextra -o cx7_tx_tag cx7_tx_tag.c -libverbs -lmlx5

# 4. 配置 4 机硬件 ASIC Hairpin（每节点）
sudo ./networking/generate-hairpin-conf.sh
sudo ./networking/setup-nic-hairpin.sh up-net
sudo ./networking/setup-nic-hairpin.sh verify

# 5. 将 dsgb10_rank / dsfront 放入 ops/pico-prod/bin/ 后启停与切模
./ops/pico-prod/pico-ctl.sh start              # 默认 lossless（100% Pure-FP8 + GLP-40）
./ops/pico-prod/pico-ctl.sh switch speed       # 一键切换至 speed 极速模式
./ops/pico-prod/pico-ctl.sh switch lossless    # 一键切回 lossless 模式

# 6. 现网验收
python3 ops/pico-prod/verify_api_hardening.py
python3 ops/pico-prod/verify_layer3.py lossless
```

---

## 致谢与协议

本项目遵循 **MIT 协议**（[LICENSE](LICENSE)），完整上游致谢见 [NOTICE](NOTICE) 与 [CREDITS.md](CREDITS.md)：
- **Andy Shu（`blaesus/dsgx10`）**、**Patrick Moorhead（`Picom-code/pico-dgx-ds4`）**、**Michael De Blok / Bonelli Systems（`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`）**、**`tu95/tu95-dgx-ds4.1`**、**DeepSeek AI**。
- 本仓库不包含任何模型权重或 GLP `.gguf` 文件。
