#!/usr/bin/env bash
# =============================================================================
# Launch DeepSeek-V4.1-Flash Resident Decode Shell on Atlas 800T A3 (16 Dies)
# =============================================================================
# Usage:
#   MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-W8A8 \
#   PORT=30000 \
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
MOE_A2A_BACKEND="${MOE_A2A_BACKEND:-deepep}"
DEEPEP_MODE="${DEEPEP_MODE:-low_latency}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.82}"
PAGE_SIZE="${PAGE_SIZE:-128}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-bfloat16}"

# Phase 0 Guardrails:
#  - --disable-radix-cache (prevents KV snapshot drift)
#  - --cuda-graph-bs-decode 1 (minimal bucket for fast release/recapture)
#  - NO --enable-torch-compile and SGLANG_NPU_ENABLE_STATIC_KERNEL=0
CMD=(
  python3 -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --host "${HOST}"
  --port "${PORT}"
  --device npu
  --tp-size "${TP_SIZE}"
  --attention-backend "${ATTENTION_BACKEND}"
  --quantization "${QUANTIZATION}"
  --moe-a2a-backend "${MOE_A2A_BACKEND}"
  --deepep-mode "${DEEPEP_MODE}"
  --page-size "${PAGE_SIZE}"
  --kv-cache-dtype "${KV_CACHE_DTYPE}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --enable-dp-lm-head
  --disable-radix-cache
  --cuda-graph-bs-decode "${CUDA_GRAPH_BS_DECODE}"
  --trust-remote-code
)

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] ${CMD[*]}"
  exit 0
fi

echo "[launch_a3_16die_dsv41] Starting SGLang NPU server on ${HOST}:${PORT} (TP=${TP_SIZE}, backend=${ATTENTION_BACKEND})"
exec "${CMD[@]}"
