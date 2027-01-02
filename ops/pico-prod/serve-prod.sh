#!/usr/bin/env bash
set -euo pipefail

PROD_DIR="${PROD_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO_ROOT="${REPO_ROOT:-$(cd "$PROD_DIR/../.." && pwd)}"
ENGINE_DIR="${ENGINE_DIR:-$REPO_ROOT/ds41f-4xgx10-switchless/engine}"
FRONT_DIR="${FRONT_DIR:-$REPO_ROOT/ds41f-4xgx10-switchless/frontend}"
_CONF_MODE="$(tr -d '[:space:]' < "$PROD_DIR/mode.conf" 2>/dev/null || true)"
MODE="${DSGB10_MODE:-${_CONF_MODE:-lossless}}"
export CKPT="${CKPT:-$HOME/models/DeepSeek-V4.1-Flash-1214}"
MODEL_NAME="${MODEL_NAME:-deepseek-v4.1-flash}"
GLP_MODEL_NAME="${GLP_MODEL_NAME:-deepseek-v4.1-flash-weightless}"
GLP_FILE="${GLP_FILE:-$HOME/dsgb10/glp/glp.dsv41-flash-1214-GLP-40-L1-30.gguf}"
DSGB10_ENCODING="${DSGB10_ENCODING:-1214}"
MAX_TOKENS="${MAX_TOKENS:-262144}"
DEFAULT_MAX_TOKENS="${DEFAULT_MAX_TOKENS:-16384}"
SLOTS="${SLOTS:-25}"
BIG_SLOTS="${BIG_SLOTS:-9}"
DISK_GIB="${DISK_GIB:-128}"
DSGB10_RING_DIRECT="${DSGB10_RING_DIRECT:-3}"

export FLEET="${FLEET:-$HOME/dsgb10/fleet.conf}"
export DSGB10_HOME="${DSGB10_HOME:-$HOME/dsgb10/pico-prod-service}"
# Security note: defaults to loopback (127.0.0.1) with auth disabled.
# If binding a LAN/public interface via DSGB10_ADDR, set DSGB10_KEY_FILE to a mode-600 API key file.
export DSGB10_KEY_FILE="${DSGB10_KEY_FILE:-none}"
export DSGB10_ADDR="${DSGB10_ADDR:-127.0.0.1}"
export DSGB10_PORT="${DSGB10_PORT:-8000}"
export DSGB10_PROD=1
if [ -z "${DSGB10_BIN:-}" ]; then
  if [ -x "$PROD_DIR/bin/dsgb10_rank" ]; then
    DSGB10_BIN="$PROD_DIR/bin/dsgb10_rank"
  elif [ -x "$ENGINE_DIR/build-cu135-full/server/dsgb10_rank" ]; then
    DSGB10_BIN="$ENGINE_DIR/build-cu135-full/server/dsgb10_rank"
  else
    DSGB10_BIN="$ENGINE_DIR/build/server/dsgb10_rank"
  fi
fi
export DSGB10_BIN
if [ -z "${DSGB10_FRONT_BIN:-}" ]; then
  if [ -x "$PROD_DIR/bin/dsfront" ]; then
    DSGB10_FRONT_BIN="$PROD_DIR/bin/dsfront"
  else
    DSGB10_FRONT_BIN="$FRONT_DIR/target/release/dsfront"
  fi
fi
export DSGB10_FRONT_BIN
export MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-100}"
export DSGB10_KEEP_GIB="${DSGB10_KEEP_GIB:-4}"
export DSGB10_STORE_RAM_GIB="${DSGB10_STORE_RAM_GIB:-5}"
export DSGB10_SESSION_MARGIN_GIB="${DSGB10_SESSION_MARGIN_GIB:-6.5}"
export DSGB10_STORE_MIN_AVAIL_GIB="${DSGB10_STORE_MIN_AVAIL_GIB:-6.0}"
export DSGB10_CANCEL_KEEP_MIN_TOK="${DSGB10_CANCEL_KEEP_MIN_TOK:-16384}"
export DSGB10_SSE_DATA_KEEPALIVE_S="${DSGB10_SSE_DATA_KEEPALIVE_S:-15}"

if [ -d "$HOME/cuda135/compat" ]; then
  export LD_LIBRARY_PATH="$HOME/cuda135/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

GLP_ENGINE_ARG=""
GLP_FRONT_ARG=""
if [ -n "$GLP_FILE" ] && [ "$GLP_FILE" != "none" ] && [ -f "$GLP_FILE" ]; then
  GLP_ENGINE_ARG="--glp-file ${GLP_FILE}"
  GLP_FRONT_ARG="--glp-model-name ${GLP_MODEL_NAME}"
fi

# Optional vision encoder sidecar (docs/vision.md): auto-detect 127.0.0.1:18950, set HOST:PORT, or "none" to disable.
VISION_ADDR="${DSGB10_VISION_ADDR:-auto}"
VISION_FRONT_ARG=""
if [ "$VISION_ADDR" = "auto" ]; then
  if command -v ss >/dev/null 2>&1 && ss -tln 2>/dev/null | grep -qE '(127\.0\.0\.1|0\.0\.0\.0|\*):18950([[:space:]]|$)'; then
    VISION_FRONT_ARG="--vision-addr 127.0.0.1:18950"
  fi
elif [ -n "$VISION_ADDR" ] && [ "$VISION_ADDR" != "none" ]; then
  VISION_FRONT_ARG="--vision-addr ${VISION_ADDR}"
fi

if [ -z "${CF_MLP_FILE:-}" ]; then
  if [ -f "$HOME/dsgb10/cfmlp_1214_w1g.bin" ]; then
    CF_MLP_FILE="$HOME/dsgb10/cfmlp_1214_w1g.bin"
  elif [ -f "$REPO_ROOT/cfmlp_1214_w1g.bin" ]; then
    CF_MLP_FILE="$REPO_ROOT/cfmlp_1214_w1g.bin"
  elif [ -f "$REPO_ROOT/cfmlp_wave12.bin" ]; then
    CF_MLP_FILE="$REPO_ROOT/cfmlp_wave12.bin"
  else
    CF_MLP_FILE="none"
  fi
fi
CF_MLP_ARGS=""
if [ -n "$CF_MLP_FILE" ] && [ "$CF_MLP_FILE" != "none" ] && [ -f "$CF_MLP_FILE" ]; then
  CF_MLP_ARGS="--setenv DSGB10_CF_MLP=${CF_MLP_FILE} --setenv DSGB10_CF_ALPHA=1.0 --setenv DSGB10_CF_MLP_BATCH=1 --setenv DSGB10_GCOUPLE_CF=0.835,-0.044 --setenv DSGB10_GCOUPLE_CFB=1.0,0.0 --setenv DSGB10_CF_TAIL=0.355,0.473"
fi

PD_POLICY_ARG=""
if [ -n "${DSGB10_PD_POLICY_FILE:-}" ]; then
  PD_POLICY_ARG="--setenv DSGB10_PD_POLICY_FILE=${DSGB10_PD_POLICY_FILE}"
fi

# DSGB10_DRAFT_WIDE_OPT=0: Target 1 validated WIDE_OPT=29 on target decode_wide=true, while DSpark (E=128)
# stays on DRAFT_WIDE_OPT=0 (k_moe_up_p<16>+down_p16).
COMMON_ENGINE_ARGS="--max-ctx 1048576 --slots ${SLOTS} --big-slots ${BIG_SLOTS} --disk-gib ${DISK_GIB} --keep-days 14 --prefill-rows 16384 --ring-cap 8388608 ${GLP_ENGINE_ARG} \
  --setenv DSGB10_BUDGET=1 --setenv DSGB10_END_EARLY=1 \
  --setenv DSGB10_SPILL_URING=1 --setenv DSGB10_PARTIAL_UNSPILL=1 --setenv DSGB10_SPILL_STAGING_MIB=1024 \
  --setenv DSGB10_SNAP_COW=1 --setenv DSGB10_IDLE_PRESAVE=1 \
  --setenv DSGB10_RING_CUT=8192 --setenv DSGB10_RING_RQP=2 --setenv DSGB10_RING_RO=2 --setenv DSGB10_RING_NSLICE_AX=16 --setenv DSGB10_RING_NSLICE_RS=4 --setenv DSGB10_RING_RSLACK=2 --setenv DSGB10_RING_PIPE=1 --setenv DSGB10_RING_DIRECT=${DSGB10_RING_DIRECT} --setenv DSGB10_RING_DIRECT_MAX=${DSGB10_RING_DIRECT_MAX:-262144} --setenv DSGB10_RING_RSBAL=1 \
  --setenv DSGB10_SPEC_FUSE_AG=1 --setenv DSGB10_SPEC_FUSE_HC=1 \
  --setenv DSGB10_DRAFT_SC=1 --setenv DSGB10_PLD=12 \
  --setenv DSGB10_DRAFT_MAX=7 --setenv DSGB10_DRAFT_MAXB=7 \
  --setenv DSGB10_DRAFT_WIDE_ND=64:4,224:3 --setenv DSGB10_DRAFT_WIDE_OPT=0 --setenv DSGB10_DRAFT_AR_BULK=16 --setenv DSGB10_DRAFT_WIDE_SH_SIDE=1 \
  --draft-head4 --draft-markov8 --setenv DSGB10_HEAD4_C1=1 \
  ${CF_MLP_ARGS} \
  --setenv DSGB10_CERT=2 --setenv DSGB10_WIDE_CERT=1 --setenv DSGB10_BATCH_CERT=4 --setenv DSGB10_CERT_2T_128=2 \
  --setenv DSGB10_ATTN_SPLITS_AUTO=1 --setenv DSGB10_ENGRAM_QD=512 --setenv DSGB10_ENGRAM_HOT_MIB=${DSGB10_ENGRAM_HOT_MIB:-2048} --setenv DSGB10_GEMV_FP8_P2=3 --setenv DSGB10_FUSE_MIX_AR=1 --setenv DSGB10_SPEC_DEPTH_MS=4.0 \
  --setenv DSGB10_WIDE=896 --setenv DSGB10_WIDE_THRESH=0.08 \
  --setenv DSGB10_WIDE_SH=1 --setenv DSGB10_WIDE_AR=2 --setenv DSGB10_WIDE_BF16RS=1 --setenv DSGB10_WIDE_S=${DSGB10_WIDE_S:-4} \
  --setenv DSGB10_WIDE_PIPE=4 --setenv DSGB10_WIDE_ATTN_PIPE=0 --setenv DSGB10_WIDE_PIPE_BLOCKS=12 --setenv DSGB10_WIDE_WOA_FP8=1 --setenv DSGB10_WIDE_PIPE_MIN=${DSGB10_WIDE_PIPE_MIN:-24} --setenv DSGB10_WIDE_ATTN_PIPE_MIN=64 \
  --setenv DSGB10_SNAP_ANCHORS=${DSGB10_SNAP_ANCHORS:-1} \
  --setenv DSGB10_BATCH_PREFILL=4096,2 --setenv DSGB10_BATCH_PREFILL_MAXLEN=4096 --setenv DSGB10_BATCH_PREFILL_WAIT_MS=6,4,20 --setenv DSGB10_BATCH_PREFILL_MINTOK=128 \
  --setenv DSGB10_PF_YIELD_CHUNK=${DSGB10_PF_YIELD_CHUNK:-16384} --setenv DSGB10_PF_YIELD_STEPS=${DSGB10_PF_YIELD_STEPS:-2} --setenv DSGB10_PF_YIELD_ADMIT_MAX_TOK=${DSGB10_PF_YIELD_ADMIT_MAX_TOK:-4096} --setenv DSGB10_CANCEL_KEEP_MIN_TOK=${DSGB10_CANCEL_KEEP_MIN_TOK:-16384} --setenv DSGB10_SMALL_SLOT_HEADROOM=${DSGB10_SMALL_SLOT_HEADROOM:-4096} ${PD_POLICY_ARG} \
  --setenv DSGB10_PF_TUNE=hc,small,down --setenv DSGB10_PF_DP=1 --setenv DSGB10_PF_DP_MIN_M=0 --setenv DSGB10_PF_SH=1 --setenv DSGB10_PF_WOA_FP8=1 \
  --setenv DSGB10_PF_LEAN_MEM=1 --setenv DSGB10_PF_MISC_V2=1 --setenv DSGB10_PF_QNORM_FUSE=1 --setenv DSGB10_PF_AG_COMP=1 --setenv DSGB10_PF_AG_KVQ=1 --setenv DSGB10_PF_BATCH_CED_A2A=1 \
  --setenv DSGB10_PF_ENGRAM_EARLY_NEXT=1 --setenv DSGB10_PF_SWA_BOUNDARY_AG=1 --setenv DSGB10_PF_SKIP_H4B=1 --setenv DSGB10_PF_ENGRAM_A2A=1 --setenv DSGB10_PF_ENGRAM_DEDUP=1 --setenv DSGB10_PF_CUBLASLT=1 --setenv DSGB10_ENGRAM_RINGS=4 --setenv DSGB10_PF_IDX_PERSIST_SB=1 --setenv DSGB10_PF_IDX_NTHRESH=131072 \
  --setenv DSGB10_PF_ATTN_V32=5 \
  --setenv DSGB10_PF_MHC_PARTS=1 \
  --setenv DSGB10_PF_MOE_AT_BF16=1 --setenv DSGB10_PF_MOE_BF16RS=1 \
  --setenv DSGB10_PF_RSB=16,8,8 --setenv DSGB10_PF_IDX_PRUNE=2 --setenv DSGB10_PF_AG_SPLIT=1 --setenv DSGB10_PF_AG_SLICES=2 \
  --setenv DSGB10_ENGRAM_PREFETCH=1 --setenv DSGB10_THINK_EXACT=7 --setenv DSGB10_DSML_EXACT=1 --setenv DSGB10_THINK_EXACT_WIDE_MAXR=0 \
  --setenv DSGB10_REUSE_EXACT=1 --setenv DSGB10_HEADG=2 --setenv DSGB10_HEAD_GEMM=1 \
  --setenv DSGB10_GSAMPLE=1 --setenv DSGB10_GCOUPLE=0.8 --setenv DSGB10_GATE_SEP=1 \
  --setenv DSGB10_COPY=1 --setenv DSGB10_COPY_SELF=1 --setenv DSGB10_COPY_SAM=1 --setenv DSGB10_COPY_ROWS=64 --setenv DSGB10_COPY_SHARED=160 --setenv DSGB10_COPY_N0=31 --setenv DSGB10_COPY_RESET=1 --setenv DSGB10_COPY_MODE=1 --setenv DSGB10_COPY_MATCH=6 --setenv DSGB10_COPY_ENTER=10 --setenv DSGB10_COPY_SW=1 --setenv DSGB10_COPY_DELTA=1 --setenv DSGB10_COPY_SHARED_MATCH=5 --setenv DSGB10_COPY_SHARED_MODE=0 --setenv DSGB10_COPY_SHARED_N0=16 \
  --setenv DSGB10_EXACT_SOLO=136 --setenv DSGB10_NORM_EXACT=1 --setenv DSGB10_WIDE_EXACT=95 --setenv DSGB10_WIDE_EXACT_MT=2"

case "$MODE" in
  lossless)
    # Pure-FP8 Weights/Activations + BF16 TP/L2 Reduction (100% lossless; Wave A/B + Decode Wave 1/2 + DSpark auto16/skip-dup + FUSED_MOE_R8=8 + PF_HC_V2=6 + PF_PACK_V2=7 + CX-7 HW Hairpin + CUDA 13.5 Full-LTO + GLP-40)
    # DSGB10_WIDE_COST calibrated to 26.4h measured live lossless step times (R=16: 71.6ms, R=20: 73.8ms, R=24: 82.4ms, R=32: 99.8ms, R=48: 126.6ms, R=64: 146.9ms); 7-arg format supplies cs=0.025.
    export DSGB10_ENGINE_ARGS="${COMMON_ENGINE_ARGS} \
      --setenv DSGB10_DEC_FP4=0 --setenv DSGB10_DEC_GATE=0 --setenv DSGB10_WIDE_FP4=0 --setenv DSGB10_DRAFT_FP4=127 \
      --setenv DSGB10_MOE_UP_OPT=1 --setenv DSGB10_MOE_UP16_OPT=1 --setenv DSGB10_MOE_DN_OPT=1 --setenv DSGB10_MOE_DN_M=8 \
      --setenv DSGB10_FUSED_MOE=9 --setenv DSGB10_FUSED_MOE_OPT=1 --setenv DSGB10_FUSED_MOE_R8=8 --setenv DSGB10_DRAFT1_RG=1 --setenv DSGB10_DRAFT_OEA=0 \
      --setenv DSGB10_WIDE_MOE_BM=auto16 --setenv DSGB10_WIDE_OPT=29 --setenv DSGB10_WIDE_DENSE_RG=87 --setenv DSGB10_WIDE_DENSE_RG_HI=117 --setenv DSGB10_WIDE_DENSE_RG_MAXR=64 \
      --setenv DSGB10_DRAFT1=3 --setenv DSGB10_DRAFT_DYN=4 \
      --spec-gate ratio --spec-row-ms 18.40,21.25,24.15,26.80,29.70,32.90,36.80,40.50 \
      --setenv DSGB10_WIDE_COST=${DSGB10_WIDE_COST:-18.0,3.35,41.5,1.72,64,0.65,0.025} --setenv DSGB10_AR_BULK=6,12 \
      --setenv DSGB10_L2PF=pace=225/d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60/c3:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,rcap=64,w1=45+0.9,w2=20+0.4,w3=30,w3i=55,w4=35+0.75 \
      --setenv DSGB10_PF_ATTN32=5 --setenv DSGB10_PF_DENSE_FP4=0 --setenv DSGB10_PF_MOE_FP4=0 \
      --setenv DSGB10_PF_MOE_AT=10 --setenv DSGB10_PF_DECOUPLED_RS=1 --setenv DSGB10_PF_DOWN_HQ_EF=1 --setenv DSGB10_PF_ZERO_ON_CONSUME=1 --setenv DSGB10_PF_PACK_V2=7 --setenv DSGB10_PF_HC_V2=6 --setenv DSGB10_PF_L2_PIN=1 \
      --setenv DSGB10_PF_FP8_SWZ=1 --setenv DSGB10_PF_FP8_TILE=9 --setenv DSGB10_PF_WOA_VAR=11 --setenv DSGB10_PF_UP_V2=8 --setenv DSGB10_PF_UP_P43A=1 --setenv DSGB10_PF_DOWN_V2=3 \
      --setenv DSGB10_FP8X=${DSGB10_FP8X:-1} --setenv DSGB10_FP8X_FAST_WK=${DSGB10_FP8X_FAST_WK:-0} --setenv DSGB10_GATE_BF16X=${DSGB10_GATE_BF16X:-1}"
    ;;
  balanced)
    # Balanced Pure-MXFP4 Mode: Runtime MXFP4 (dec+wide+prefill dense/MoE, L0/L1/L39 FP8) + Lossless DP32 Attention + NO target OEA re-routing
    export DSGB10_ENGINE_ARGS="${COMMON_ENGINE_ARGS} \
      --setenv DSGB10_DEC_FP4=15 --setenv DSGB10_DEC_FP4_SKIP=2 --setenv DSGB10_DEC_GATE=1 --setenv DSGB10_WIDE_FP4=14 --setenv DSGB10_DRAFT_FP4=127 \
      --setenv DSGB10_MOE_UP_OPT=1 --setenv DSGB10_MOE_UP16_OPT=1 --setenv DSGB10_MOE_DN_OPT=1 --setenv DSGB10_MOE_DN_M=8 \
      --setenv DSGB10_FUSED_MOE=9 --setenv DSGB10_FUSED_MOE_OPT=1 --setenv DSGB10_FUSED_MOE_R8=1 --setenv DSGB10_DRAFT1_RG=0 --setenv DSGB10_DRAFT_OEA=0 \
      --setenv DSGB10_WIDE_MOE_BM=auto16 --setenv DSGB10_WIDE_OPT=29 --setenv DSGB10_WIDE_DENSE_RG=0 --setenv DSGB10_WIDE_DENSE_RG_HI=0 \
      --setenv DSGB10_DRAFT1=6 --setenv DSGB10_DRAFT_DYN=2 \
      --spec-gate ratio --spec-row-ms 14.75,17.85,21.20,23.95,27.05,29.75,32.65,35.60 \
      --setenv DSGB10_WIDE_COST=16.0,2.50,44.0,0.48,224,0.28,0.028 --setenv DSGB10_AR_BULK=6,12 \
      --setenv DSGB10_L2PF=pace=225/d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35/c3:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,rcap=64,w1=35+0.7,w2=15+0.3,w3=25,w3i=45,w4=30+0.6 \
      --setenv DSGB10_PF_ATTN32=5 --setenv DSGB10_PF_DENSE_FP4=12 --setenv DSGB10_PF_MOE_FP4=1 \
      --setenv DSGB10_PF_MOE_AT=10 --setenv DSGB10_PF_DECOUPLED_RS=1 --setenv DSGB10_PF_ZERO_ON_CONSUME=1 --setenv DSGB10_PF_PACK_V2=7 --setenv DSGB10_PF_HC_V2=6 --setenv DSGB10_PF_L2_PIN=1 \
      --setenv DSGB10_PF_FP8_SWZ=1 --setenv DSGB10_PF_FP8_TILE=9 --setenv DSGB10_PF_WOA_VAR=11 --setenv DSGB10_PF_UP_V2=0 --setenv DSGB10_PF_DOWN_V2=0 \
      --setenv DSGB10_FP8X=0 --setenv DSGB10_GATE_BF16X=0"
    ;;
  speed)
    # Full Speed Mode: Runtime MXFP4 (dec+wide15+sh4 MoE) + DRAFT_FP4=127 + auto16/WIDE_OPT=29 + FUSED_MOE_R8=1 + OEA=2,24,9 + PF_ATTN32=3 + AT=10/DECOUPLED_RS=1 + PF_HC_V2=6 + PF_PACK_V2=7 + L2_PIN=1 + GLP-40
    export DSGB10_ENGINE_ARGS="${COMMON_ENGINE_ARGS} \
      --setenv DSGB10_DEC_FP4=15 --setenv DSGB10_DEC_FP4_SKIP=2 --setenv DSGB10_DEC_GATE=1 --setenv DSGB10_WIDE_FP4=15 --setenv DSGB10_DRAFT_FP4=127 \
      --setenv DSGB10_MOE_UP_OPT=1 --setenv DSGB10_MOE_UP16_OPT=1 --setenv DSGB10_MOE_DN_OPT=1 --setenv DSGB10_MOE_DN_M=8 \
      --setenv DSGB10_FUSED_MOE=9 --setenv DSGB10_FUSED_MOE_OPT=1 --setenv DSGB10_FUSED_MOE_R8=1 --setenv DSGB10_DRAFT1_RG=0 --setenv DSGB10_DRAFT_OEA=2,8,20 \
      --setenv DSGB10_WIDE_MOE_BM=auto16 --setenv DSGB10_WIDE_OPT=29 --setenv DSGB10_WIDE_DENSE_RG=0 --setenv DSGB10_WIDE_DENSE_RG_HI=0 \
      --setenv DSGB10_DRAFT1=6 --setenv DSGB10_DRAFT_DYN=2 \
      --spec-gate ratio --spec-row-ms 14.75,17.85,21.20,23.95,27.05,29.75,32.65,35.60 \
      --setenv DSGB10_WIDE_COST=16.0,2.50,44.0,0.48,224,0.28,0.028 --setenv DSGB10_AR_BULK=6,12 \
      --setenv DSGB10_L2PF=pace=225/d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35/c3:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wqb,u2=woa,u3=wob,u4=sh2,rcap=64,w1=35+0.7,w2=15+0.3,w3=25,w3i=45,w4=30+0.6 \
      --setenv DSGB10_PF_ATTN32=3 --setenv DSGB10_PF_DENSE_FP4=12 --setenv DSGB10_PF_MOE_FP4=1 \
      --setenv DSGB10_PF_MOE_AT=10 --setenv DSGB10_PF_DECOUPLED_RS=1 --setenv DSGB10_PF_ZERO_ON_CONSUME=1 --setenv DSGB10_PF_PACK_V2=7 --setenv DSGB10_PF_HC_V2=6 --setenv DSGB10_PF_L2_PIN=1 \
      --setenv DSGB10_PF_FP8_SWZ=1 --setenv DSGB10_PF_FP8_TILE=9 --setenv DSGB10_PF_WOA_VAR=11 --setenv DSGB10_PF_UP_V2=0 --setenv DSGB10_PF_DOWN_V2=0 \
      --setenv DSGB10_OEA=2,24,9 \
      --setenv DSGB10_FP8X=0 --setenv DSGB10_GATE_BF16X=0"
    ;;
  *)
    echo "ERROR: unknown mode '$MODE' (expected lossless, balanced, or speed)" >&2
    exit 2
    ;;
esac

export DSGB10_ENGINE_ARGS="${DSGB10_ENGINE_ARGS}${EXTRA_ENGINE_ARGS:+ ${EXTRA_ENGINE_ARGS}}"

export DSGB10_FRONT_ARGS="--tokenizer ${CKPT}/tokenizer.json --encoding ${DSGB10_ENCODING} --max-tokens ${MAX_TOKENS} --default-max-tokens ${DEFAULT_MAX_TOKENS} --model-name ${MODEL_NAME} ${GLP_FRONT_ARG} ${VISION_FRONT_ARG} --max-body-mb 64 --table-days 14 --prediction --thinking --max-cache-tokens ${DSGB10_MAX_CACHE_TOKENS:-67108864}"

if [ $# -gt 0 ]; then
  exec "${ENGINE_DIR}/server/service.sh" "$@"
else
  exec "${ENGINE_DIR}/server/service.sh" status
fi
