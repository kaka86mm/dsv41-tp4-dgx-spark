# `dsv41-tp4-dgx-spark` — 4× NVIDIA DGX Spark (GB10) 全栈无损/极速双模推理引擎

<p align="center">
  <a href="README.md"><strong>English</strong></a> · <strong>简体中文</strong>
</p>

<p align="center">
  <img alt="Release" src="https://img.shields.io/github/v/release/kaka86mm/dsv41-tp4-dgx-spark?style=flat-square&label=release&labelColor=0f172a&color=10b981"/>
  <img alt="Model" src="https://img.shields.io/badge/model-DeepSeek--V4.1--Flash--1214-0f172a?style=flat-square&labelColor=0f172a&color=a78bfa"/>
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-4x%20NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76b900?style=flat-square&labelColor=0f172a"/>
  <img alt="Prefill" src="https://img.shields.io/badge/%E6%97%A0%E6%8D%9F%E5%86%B7%E9%A2%84%E5%A1%AB-up%20to%2018.2K%20tok%2Fs%20(Pure--FP8)-2563eb?style=flat-square&labelColor=0f172a"/>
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
    - **Wave 1–5 无损冷预填**：最高可达 **`18.2K tok/s`**，由 `ATTN32=5` 自动 HalfRegQ、warp-specialized `96×192×64` `k_moe_up_v8_pipe`（`PF_UP_V2=8`）+ `P43A`、解耦单条带 `AT=10` dnRS + HQ `evict_first`、CUDA 13.5 cuBLASLt + 4 环批量 Engram、常驻 SB256 indexer、mHC `v5<NP>`，以及无损 `DSGB10_FP8X=1`（省 `14.8–15.7%`，0 位错误）与 `DSGB10_GATE_BF16X=1`（省 `22.7%`，0 位错误）驱动。（v1.0.0 基线：84K 冷预填 **`16,390 tok/s`**，Needle 精确命中。）
    - **解码吞吐（`T=0.0, bg=0`）**：C1 Base **`92.4 tok/s`**（引擎 `96.6`）、C1 GLP-40 **`93.5 tok/s`**（GLP 零损耗）、C16 **`413–441.7 tok/s`**（`81.96 ms/step`）、C64 **`930.0 tok/s`**（`126.07 ms/step`，`R=128..176` 全段压平至 `116–126 ms`，共享前缀零串行 resume 抖动）。
  - **`speed`（极限并发模式 — Wave 4 运行时 MXFP4 + `FUSED_MOE_R8=1` + `OEA=2,24,9`）**：
    - **解码吞吐（`T=0.0, bg=0`）**：C1 **`104.1–113.5 tok/s`**（`R=1: 14.58 ms`）、C16 **`449.2 tok/s`**（`66.3–73.1 ms/step`）、C64 **`1,119.3 tok/s`**（`117.8 ms/step`）。
- **双模型运行时 GLP-40 破甲控制（`glp_spec_v3`，Base 路径零开销）**：
  - 启动时 4 机一致加载 30 层 GLP v3 GGUF 投影矩阵（`hc_fold_pre_engram`），强制 **SHA-256 fail-closed 校验**（`engine/model/glp.{h,cu}`）。
  - 单遍 640 线程向量化 PDL CUDA 核，按请求级 `kFlagGlp` / `kSampGlp` 掩码生效；通过模型名（`deepseek-v4.1-flash` vs `deepseek-v4.1-flash-weightless`）在四个 API 端点实时切换，前端 `SessionTable` 与后端 `batch_prefill` 严格按 GLP 标志隔离，绝不串缓存。
- **生产加固四协议 Rust 前端（`dsfront`，`240/240` 单测全过：`238 lib + 2 bin`）**：
  - 完整对齐 OpenAI `/v1/chat/completions`、`/v1/completions`、**OpenAI `/v1/responses`**（支持 Codex 内置工具、`apply_patch` 增量流式自定义工具、按 App 隔离有界 `previous_response_id` 历史、`store: false`、`GET`/`DELETE`）与 **Anthropic `/v1/messages`**（自适应 thinking、`signature_delta`、`output_config`、增量 `input_json_delta`、错误 `tool_result` 与图片块、SSE ping、计图 `/count_tokens`）。
  - 懒稀疏视觉传输（`FLAG_IMAGES_SPARSE=256` / `kNeedImages=5` 全量回退重传、`ImageMetaCache` 上限 `4096`、严格单字段非空流式 SHA-256 键、`submit_epoch` + `release_evicted`、全量 `need_extra` 失配驱逐与 `too_many_rows` 错误守卫）配合 `vision_encoder.py` 2 GiB SHA-256 LRU 缓存与分块 TCP 流式回传（`VISION_CACHE_MIB=2048`，`12/12` 单测）、默认 `--max-cache-tokens 67108864` 与锁外 `shrink_to_fit()`、非字符串 DSML tool-call 增量流式透传（`JsonRawStream`）、OpenAI SSE 空 `delta: {}` 数据保活（`DSGB10_SSE_DATA_KEEPALIVE_S=15`，pinned `next_stream` + 外层复用 `Sleep`）、视觉 sidecar 自动探测（`DSGB10_VISION_ADDR=auto` + `--max-body-mb 64`）、线性时间 `V41_1214` 解析器、先绑定端口再加载与优雅排空、60s SSE 写超时、完整 **Vision/Video IPv4/IPv6 固定 IP SSRF 防护与解压缩炸弹防护**。
- **`9×1M + 16×128K` 动态升槽（`25` 槽 / `88` 单元）、P/D 混推与 `io_uring` SSD 分层**：
  - 恢复 `kUnitMul=8`（`128K` 小槽），启用 `DSGB10_SMALL_SLOT_HEADROOM=4096` 懒准入与 `128K -> 1M` 无缝无损动态升槽（防活锁优先调度、`kTurn`/`kPaused` 越界处理、`try_batch_start` 逐候选大槽核算、`unspill(resume)` 透传），以及基于现网 26.4h 实测拟合的无损宽解码参数（`DSGB10_WIDE_S=4`、`DSGB10_WIDE_PIPE_MIN=24`、`DSGB10_WIDE_COST=18.0,3.35,41.5,1.72,64,0.65,0.025`）。
  - 全强度 P/D 混推：`max_steps` 确定性投机解码爆发（`DSGB10_PF_YIELD_CHUNK=16384`、`STEPS=2`）、Tier 2B prefill 中途热短请求准入（`try_admit_short_warm`，仅选空闲槽绝不驱逐 `rot_`、`ADMIT_MAX_TOK=4096`）、图后 `clear_imgs` 立即恢复让步、任意连续后缀零拷贝视觉切片、中途取消前缀保留（`DSGB10_CANCEL_KEEP_MIN_TOK=16384` + RAII `ReaperGuard`）及热更新 `DSGB10_PD_POLICY_FILE`。
  - 重启快照锚点（`DSGB10_SNAP_ANCHORS=1`，保留 `8K/16K/32K` 窗口锚点）、S3-FIFO/CLOCK 双模 Engram `RowCache`（含 `/proc/meminfo` RAM 上限钳制与 `MADV_DONTNEED` 回收）+ 高队列深度 `io_uring` SSD 部分回载（跨重启 `6.68 GB/s`，`99.9%` 命中，二轮 `0.22 s`）。
- **零丢包混合 ConnectX-7 硬件 ASIC Hairpin（`DSGB10_RING_DIRECT=3`, `DIRECT_MAX=262144`）+ 多 QP Cut-Through RDMA 环**：
  - 水位门控 relay-first `proxy_loop`、单调乱序 CQE 位图、严格 RT-throttle `SCHED_FIFO` 守卫，配合 `rqp=2`、`kSlots=4`、`ro=2(hw=1)`、`nslice_ax=16`、`nslice_rs=4`、`rslack=2`、`cut=8192`、`rsbal=1` — 16 端口 **`out_of_buffer=0`**，配套 `cx7-hairpin.service` + `cx7-tx-tag.service` 与启动前自愈。

---

## 实测性能总表（4× NVIDIA DGX Spark GB10，CUDA 13.5 Full-LTO）

以下为 v1.0.0 基线 4 机现网实测（`sm_121a`，单机 128 GiB 统一内存，224 槽 + 1×1M 槽，GLP-40 常驻就绪，`T=0.0`，`thinking=false`，`bg=0->0`）。在 **`v1.1.0–v1.2.1`** 中，默认拓扑调整为 **`25` 槽（`9×1M + 16×128K`，`88` 单元）** 并启用懒准入 + 动态升槽，Wave 1–5 无损冷预填最高达 **`18.2K tok/s`**，`v1.2.0` 新增稀疏视觉 + 2 GiB SHA-256 LRU 缓存、无损宽解码调优（`WIDE_S=4`、`WIDE_PIPE_MIN=24`、`WIDE_COST=18.0,3.35,41.5,1.72,64,0.65,0.025`）、Tier 2B `try_admit_short_warm` + 图后恢复让步、`DSGB10_SNAP_ANCHORS=1` 与 `--max-cache-tokens 67108864`，`v1.2.1` 回迁对抗审查加固（仅空闲槽热准入、图后立即让步、连续后缀零拷贝视觉切片、编码器分块 TCP 回传、严格单字段内联缓存键、`submit_epoch`/`release_evicted` 与全量 `need_extra` 驱逐），`dsfront` 单测增至 **`240/240`**（`238 lib + 2 bin`；`vision_encoder` **`12/12`**）。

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

## 仓库目录结构

| 路径 | 用途 |
|---|---|
| `ops/pico-prod/` | **主生产启停与验收套件**（`pico-ctl.sh`、`serve-prod.sh`、`verify_*.py`）：默认适配 `DeepSeek-V4.1-Flash-1214`（CUDA 13.5 Full-LTO、`25` 槽位 = `9×1M + 16×128K` 动态升槽、端口 `8000`、`lossless`/`speed` 原子切换、可选 GLP-40、视觉 sidecar 自动探测）。若部署旧版 `1017` 权重，设置 `DSGB10_ENCODING=1017`。 |
| `ds41f-4xgx10-switchless/engine/` | 加固版 C++/CUDA `sm_121a` TP4 推理引擎（`dsgb10_rank`）与 GPU 单测。 |
| `ds41f-4xgx10-switchless/frontend/` | 加固版四协议 Rust 前端（`dsfront`，`236/236` 单测）。 |
| `networking/` | ConnectX-7 硬件 ASIC Hairpin 套件（`cx7_tx_tag.c`、`generate-hairpin-conf.sh`、`setup-nic-hairpin.sh`、`cx7-hairpin.service`、`cx7-tx-tag.service`）。 |
| `cfmlp_1214_w1g.bin` | 面向 `1214` 校准的单流投机置信度 MLP 表（`5.5 KB`，`pico-ctl.sh` 启动前自动同步至 4 机）。 |
| `build.sh`、`start.sh`、`prepare-weights.sh`、`.env.example` | 保留的上游 Bonelli 根目录脚本（面向旧版 `1017` / 端口 `8888` / `126` 槽）；权重转换可使用 `prepare-weights.sh`，日常服务请统一使用 `ops/pico-prod/`。 |

---

## 快速部署（4× NVIDIA DGX Spark）

### 1. 编译引擎、前端与 CX-7 标记器

```bash
# 1. 编译 CUDA 13.5 Full-LTO 引擎
cd ds41f-4xgx10-switchless/engine
cmake -S . -B build-cu135-full -DCMAKE_BUILD_TYPE=Release -DDSGB10_LTO=FULL
cmake --build build-cu135-full --target dsgb10_rank -j16

# 2. 编译 Rust 前端
cd ../frontend && cargo build --release

# 3. 编译 ConnectX-7 硬件 Hairpin 标记器
cd ../../networking && gcc -O2 -Wall -Wextra -o cx7_tx_tag cx7_tx_tag.c -libverbs -lmlx5
```

### 2. 配置 4 机 ConnectX-7 硬件 ASIC Hairpin

先将 `fleet.conf.example` 复制到 `$HOME/dsgb10/fleet.conf` 并填入 4 机 SSH 与环网 IP，随后将 Hairpin 套件安装至每台节点的 `/opt/dsgb10-hairpin/` 并启用双 systemd 服务（支持重启持久化及 `service.sh` 启动前自动自愈）：

```bash
# 在 rank 0 自动发现 4 机网卡 MAC / IP 并生成 hairpin.conf
bash networking/generate-hairpin-conf.sh "$HOME/dsgb10/fleet.conf" networking/hairpin.conf

# 在全部 4 台节点分别执行（先将 networking/{setup-nic-hairpin.sh,hairpin.conf,cx7_tx_tag,cx7-hairpin.service,cx7-tx-tag.service} 分发至各节点）：
sudo install -d -m 755 /opt/dsgb10-hairpin
sudo install -m 755 networking/setup-nic-hairpin.sh networking/cx7_tx_tag /opt/dsgb10-hairpin/
sudo install -m 644 networking/hairpin.conf /opt/dsgb10-hairpin/
sudo install -m 644 networking/cx7-hairpin.service networking/cx7-tx-tag.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now cx7-hairpin.service cx7-tx-tag.service
sudo /opt/dsgb10-hairpin/setup-nic-hairpin.sh verify
```

> **不启用硬件 Hairpin 的降级模式**：若需先在普通两跳中继环（或带交换机的 RoCEv2 网络）上运行，启动时传入 `DSGB10_RING_DIRECT=0`（交换机集群用 `DSGB10_RING_DIRECT=2`）。若需无 systemd 的单次测试，可执行 `sudo /opt/dsgb10-hairpin/setup-nic-hairpin.sh up`。

### 3. 启动与模式切换（`ops/pico-prod/`）

`serve-prod.sh` 会自动探测 `build-cu135-full/server/dsgb10_rank`、`frontend/target/release/dsfront` 及随仓库附带的 `cfmlp_1214_w1g.bin`（也支持放置到 `ops/pico-prod/bin/` 或通过 `DSGB10_BIN` / `DSGB10_FRONT_BIN` / `CF_MLP_FILE` / `CKPT` / `GLP_FILE` / `DSGB10_ENCODING` 覆盖）；`pico-ctl.sh` 启动前会自动将 `cfmlp_1214_w1g.bin` 同步至 4 机 `$HOME/dsgb10/cfmlp_1214_w1g.bin`（若启用 GLP-40，需确保 4 机同路径均有该 `.gguf` 文件，或设 `GLP_FILE=none` 单模型运行）。

```bash
./ops/pico-prod/pico-ctl.sh start              # 默认 lossless（100% Pure-FP8 + GLP-40）
./ops/pico-prod/pico-ctl.sh status
./ops/pico-prod/pico-ctl.sh switch speed       # 一键切换至 speed 极速模式
./ops/pico-prod/pico-ctl.sh switch lossless    # 一键切回 lossless 模式

# 示例：关闭 GLP 且不启用 CX-7 硬件 Hairpin
GLP_FILE=none DSGB10_RING_DIRECT=0 ./ops/pico-prod/pico-ctl.sh start
```

> **安全提示**：`serve-prod.sh` 默认仅监听本地回环（`DSGB10_ADDR=127.0.0.1`）且不启用鉴权（`DSGB10_KEY_FILE=none`，适合本机或经带鉴权的 LiteLLM/反向代理接入）。**若需对外网或局域网暴露端口（如 `DSGB10_ADDR=0.0.0.0`），请务必创建 `chmod 600` 密钥文件并设置 `DSGB10_KEY_FILE=/path/to/api.key`。**

### 4. 现网验收与单元测试

验收脚本会自动查询 `/v1/models`，在 `GLP_FILE=none` 模式下自动跳过 GLP 专项检查：

```bash
# 现网 4 机端到端验收
python3 ops/pico-prod/verify_api_hardening.py
python3 ops/pico-prod/verify_layer3.py lossless

# Rust 前端单元测试（236 项：234 lib + 2 bin，无 GPU 主机亦可运行）
(cd ds41f-4xgx10-switchless/frontend && cargo test)

# 视觉编码器 LRU 缓存与行数限制单测（11 项，需 PyTorch）
python3 -m unittest ds41f-4xgx10-switchless/tools/vision/test_encoder_limits.py

# GPU 算子与运行时单元测试（GB10 sm_121a 节点执行）
cd ds41f-4xgx10-switchless/engine
cmake --build build-cu135-full --target test_pure_fp8_port test_decode_moe_port test_pattn test_glp spec_batch_test spill_test -j16
./build-cu135-full/kernels/test_pure_fp8_port && ./build-cu135-full/kernels/test_decode_moe_port && ./build-cu135-full/kernels/test_pattn
./build-cu135-full/model/test_glp && ./build-cu135-full/model/spec_batch_test && ./build-cu135-full/model/spill_test
```

---

## 致谢与协议

本项目遵循 **MIT 协议**（[LICENSE](LICENSE)），完整上游致谢见 [NOTICE](NOTICE) 与 [CREDITS.md](CREDITS.md)：
- **Andy Shu（`blaesus/dsgx10`）**、**Patrick Moorhead（`Picom-code/pico-dgx-ds4`）**、**Michael De Blok / Bonelli Systems（`bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark`）**、**`tu95/tu95-dgx-ds4.1`**、**DeepSeek AI**。
- 本仓库不包含任何模型权重或 GLP `.gguf` 文件。
