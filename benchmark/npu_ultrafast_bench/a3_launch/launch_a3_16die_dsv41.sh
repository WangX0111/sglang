#!/usr/bin/env bash
# =============================================================================
# Launch DeepSeek-V4.1-Flash Resident Decode Shell on Atlas 800T A3 (16 Dies)
# =============================================================================
# Usage:
#   MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017-w4a8 \
#   PORT=30000 \
#   SGLANG_ADMIN_API_KEY=<optional-key-for-/start_profile> \
#   bash benchmark/npu_ultrafast_bench/a3_launch/launch_a3_16die_dsv41.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env_a3_16die.sh"

: "${MODEL_PATH:?ERROR: Please export MODEL_PATH=/path/to/deepseek_v4_1_flash_weights before launching.}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30000}"
ATTENTION_BACKEND="${ATTENTION_BACKEND:-dsv4}"
QUANTIZATION="${QUANTIZATION:-modelslim}"
# Ascend Ops is the validated MoE A2A backend for this 16-Die NPU recipe
# (DeepEP is not present in the image). Default prefill alltoallv / decode low_latency.
MOE_A2A_BACKEND="${MOE_A2A_BACKEND:-ascend_ops}"
MOE_ASCEND_OPS_CONFIG="${MOE_ASCEND_OPS_CONFIG:-{\"prefill\": \"alltoallv\", \"decode\": \"low_latency\"}}"
# Attention DP=8 (attention TP=2) with dp-lm-head; --enable-dp-lm-head requires
# attn_dp_size > 1, so --attn-dp-size must be passed explicitly.
ATTN_DP_SIZE="${ATTN_DP_SIZE:-8}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
PAGE_SIZE="${PAGE_SIZE:-128}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-bfloat16}"
WATCHDOG_TIMEOUT="${WATCHDOG_TIMEOUT:-9000}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"
LOAD_BALANCE_METHOD="${LOAD_BALANCE_METHOD:-round_robin}"
# Validated 1017-w4a8 checkpoint carries architectures=[DeepseekV41ForCausalLM]
# and quantization_config.quant_method="ascend"; override to the SGLang DSV4
# class with quantization_config cleared so --quantization modelslim applies.
JSON_MODEL_OVERRIDE_ARGS="${JSON_MODEL_OVERRIDE_ARGS:-{\"architectures\": [\"DeepseekV4ForCausalLM\"], \"quantization_config\": null\}}"
# Decode graph buckets: draft verify filters buckets by row alignment, so the
# full validated list is required (single [1] yields an empty draft bucket list).
CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1 2 4 8 10 12}"
# Container image that was validated on 16-Die A3: the previously referenced
# cann9.2.0-a3-B069.psot3 tag was not available on the node; B069.post4 is the
# same quay.io/ascend/sglang line and ships sgl-kernel-npu 2026.11.0.post4.
SGLANG_IMAGE="${SGLANG_IMAGE:-quay.io/ascend/sglang:cann9.2.0-a3-B069.post4}"

# DSpark speculative decoding options (aligned with 1017-w4a8 NPU decode test)
# Enables Dim3 real draft accept_length telemetry on A3 hardware.
ENABLE_DSPARK_SPEC="${ENABLE_DSPARK_SPEC:-1}"
SPECULATIVE_ALGORITHM="${SPECULATIVE_ALGORITHM:-DSPARK}"
SPECULATIVE_DRAFT_MODEL_PATH="${SPECULATIVE_DRAFT_MODEL_PATH:-${MODEL_PATH}}"
SPECULATIVE_DRAFT_MODEL_QUANTIZATION="${SPECULATIVE_DRAFT_MODEL_QUANTIZATION:-modelslim}"
# DSpark requires speculative_num_draft_tokens == block_size + 1.
SPECULATIVE_NUM_DRAFT_TOKENS="${SPECULATIVE_NUM_DRAFT_TOKENS:-4}"
SPECULATIVE_DSPARK_BLOCK_SIZE="${SPECULATIVE_DSPARK_BLOCK_SIZE:-3}"

read -r -a CUDA_GRAPH_BS_DECODE_LIST <<< "${CUDA_GRAPH_BS_DECODE//,/ }"

# Phase 0 Guardrails:
#  - --disable-radix-cache (prevents KV snapshot drift)
#  - --cuda-graph-bs-decode list (draft + target decode graph buckets)
#  - NO --enable-torch-compile and SGLANG_NPU_ENABLE_STATIC_KERNEL=0
CMD=(
  python3 -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --host "${HOST}"
  --port "${PORT}"
  --device npu
  --tp-size "${TP_SIZE}"
  --attn-dp-size "${ATTN_DP_SIZE}"
  --attention-backend "${ATTENTION_BACKEND}"
  --quantization "${QUANTIZATION}"
  --moe-a2a-backend "${MOE_A2A_BACKEND}"
  --moe-ascend-ops-config "${MOE_ASCEND_OPS_CONFIG}"
  --language-model-only
  --json-model-override-args "${JSON_MODEL_OVERRIDE_ARGS}"
  --page-size "${PAGE_SIZE}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --enable-dp-lm-head
  --load-balance-method "${LOAD_BALANCE_METHOD}"
  --disable-radix-cache
  --cuda-graph-bs-decode "${CUDA_GRAPH_BS_DECODE_LIST[@]}"
  --max-running-requests "${MAX_RUNNING_REQUESTS}"
  --watchdog-timeout "${WATCHDOG_TIMEOUT}"
  --trust-remote-code
)

# /start_profile and /stop_profile are admin endpoints requiring an admin key.
# Read it from the environment instead of hardcoding any secret in this script.
if [ -n "${SGLANG_ADMIN_API_KEY:-}" ]; then
  CMD+=(--admin-api-key "${SGLANG_ADMIN_API_KEY}")
fi

if [ "${ENABLE_DSPARK_SPEC}" = "1" ]; then
  CMD+=(
    --speculative-algorithm "${SPECULATIVE_ALGORITHM}"
    --speculative-draft-model-path "${SPECULATIVE_DRAFT_MODEL_PATH}"
    --speculative-draft-model-quantization "${SPECULATIVE_DRAFT_MODEL_QUANTIZATION}"
    --speculative-num-draft-tokens "${SPECULATIVE_NUM_DRAFT_TOKENS}"
    --speculative-dspark-block-size "${SPECULATIVE_DSPARK_BLOCK_SIZE}"
  )
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] IMAGE=${SGLANG_IMAGE} (container: leave ASCEND_RT_VISIBLE_DEVICES unset for 16 Dies)"
  echo "[DRY_RUN] ${CMD[*]}"
  exit 0
fi

echo "[launch_a3_16die_dsv41] Starting SGLang NPU server on ${HOST}:${PORT} (TP=${TP_SIZE}, attn_dp=${ATTN_DP_SIZE}, backend=${ATTENTION_BACKEND}, moe_a2a=${MOE_A2A_BACKEND}, image=${SGLANG_IMAGE})"
exec "${CMD[@]}"
