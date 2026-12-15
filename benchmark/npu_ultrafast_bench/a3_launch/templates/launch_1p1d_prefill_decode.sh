#!/usr/bin/env bash
# =============================================================================
# Reserved 2-Node Atlas 800T A3 1P1D Launcher (--disaggregation-transfer-backend ascend)
# =============================================================================
# Usage:
#   ROLE=prefill MODEL_PATH=/path/to/dsv41 PREFILL_NODE_IP=10.0.0.1 \
#     ASCEND_MF_TRANSFER_PROTOCOL=sdma \
#     bash benchmark/npu_ultrafast_bench/a3_launch/templates/launch_1p1d_prefill_decode.sh
#
#   ROLE=decode  MODEL_PATH=/path/to/dsv41 PREFILL_NODE_IP=10.0.0.1 \
#     ASCEND_MF_TRANSFER_PROTOCOL=device_rdma \
#     bash benchmark/npu_ultrafast_bench/a3_launch/templates/launch_1p1d_prefill_decode.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../env_a3_16die.sh"

ROLE="${ROLE:?ERROR: Set ROLE=prefill or ROLE=decode}"
: "${MODEL_PATH:?ERROR: Export MODEL_PATH=/path/to/deepseek_v4_1_flash_weights}"
PREFILL_NODE_IP="${PREFILL_NODE_IP:-127.0.0.1}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-18998}"

# MemFabric Hybrid KV transfer configuration
export ASCEND_MF_STORE_URL="${ASCEND_MF_STORE_URL:-tcp://${PREFILL_NODE_IP}:24680}"
export ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
if [ "${ASCEND_MF_TRANSFER_PROTOCOL}" != "sdma" ] && [ "${ASCEND_MF_TRANSFER_PROTOCOL}" != "device_rdma" ]; then
  echo "ERROR: ASCEND_MF_TRANSFER_PROTOCOL must be 'sdma' or 'device_rdma', got '${ASCEND_MF_TRANSFER_PROTOCOL}'" >&2
  exit 1
fi

COMMON_ARGS=(
  python3 -m sglang.launch_server
  --model-path "${MODEL_PATH}"
  --device npu
  --tp-size "${TP_SIZE}"
  --attention-backend dsv4
  --quantization modelslim
  --page-size 128
  --kv-cache-dtype bfloat16
  --enable-dp-lm-head
  --disaggregation-transfer-backend ascend
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}"
  --trust-remote-code
)

if [ "${ROLE}" = "prefill" ]; then
  CMD=(
    "${COMMON_ARGS[@]}"
    --host 0.0.0.0
    --port "${PREFILL_PORT:-30001}"
    --disaggregation-mode prefill
    --moe-a2a-backend deepep
    --deepep-mode normal
    --mem-fraction-static 0.68
    --disable-decode-cuda-graph
    --disable-prefill-cuda-graph
  )
elif [ "${ROLE}" = "decode" ]; then
  CMD=(
    "${COMMON_ARGS[@]}"
    --host 0.0.0.0
    --port "${DECODE_PORT:-30002}"
    --disaggregation-mode decode
    --moe-a2a-backend deepep
    --deepep-mode low_latency
    --mem-fraction-static 0.71
    --disable-radix-cache
    --cuda-graph-bs-decode "${CUDA_GRAPH_BS_DECODE}"
  )
else
  echo "ERROR: Unsupported ROLE='${ROLE}' (expected 'prefill' or 'decode')" >&2
  exit 1
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] ASCEND_MF_STORE_URL=${ASCEND_MF_STORE_URL} ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL}"
  echo "[DRY_RUN] ${CMD[*]}"
  exit 0
fi

exec "${CMD[@]}"
