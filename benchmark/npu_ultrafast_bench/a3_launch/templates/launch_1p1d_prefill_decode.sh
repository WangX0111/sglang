#!/usr/bin/env bash
# =============================================================================
# Reserved 2-Node Atlas 800T A3 1P1D Launcher (--disaggregation-transfer-backend ascend)
# Reads authoritative config directly from 1p1d_a3_ascend_disagg.yaml via
# render_1p1d_launch.py to guarantee zero YAML-vs-script drift.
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
ASCEND_MF_TRANSFER_PROTOCOL="${ASCEND_MF_TRANSFER_PROTOCOL:-sdma}"
YAML_CONFIG="${YAML_CONFIG:-${SCRIPT_DIR}/1p1d_a3_ascend_disagg.yaml}"

if [ "${ASCEND_MF_TRANSFER_PROTOCOL}" != "sdma" ] && [ "${ASCEND_MF_TRANSFER_PROTOCOL}" != "device_rdma" ]; then
  echo "ERROR: ASCEND_MF_TRANSFER_PROTOCOL must be 'sdma' or 'device_rdma', got '${ASCEND_MF_TRANSFER_PROTOCOL}'" >&2
  exit 1
fi

PORT_ARGS=()
if [ "${ROLE}" = "prefill" ] && [ -n "${PREFILL_PORT:-}" ]; then
  PORT_ARGS=(--port "${PREFILL_PORT}")
elif [ "${ROLE}" = "decode" ] && [ -n "${DECODE_PORT:-}" ]; then
  PORT_ARGS=(--port "${DECODE_PORT}")
fi

DRAFT_ARGS=()
if [ -n "${SPECULATIVE_DRAFT_MODEL_PATH:-}" ]; then
  DRAFT_ARGS=(--draft-model-path "${SPECULATIVE_DRAFT_MODEL_PATH}")
fi

# Parse authoritative 1p1d_a3_ascend_disagg.yaml -> exports + CMD array
# Guarantees --disaggregation-mode prefill|decode, --disaggregation-transfer-backend ascend,
# prefill DEEPEP_HCCL_BUFFSIZE=2600 vs decode DEEPEP_HCCL_BUFFSIZE=1200,
# --attn-dp-size, --enable-prefill-cp, DSpark flags, and all timeout/affinity envs stay in lockstep.
RENDERED_SNIPPET="$(
  python3 "${SCRIPT_DIR}/render_1p1d_launch.py" \
    --yaml "${YAML_CONFIG}" \
    --role "${ROLE}" \
    --model-path "${MODEL_PATH}" \
    --prefill-node-ip "${PREFILL_NODE_IP}" \
    --transfer-protocol "${ASCEND_MF_TRANSFER_PROTOCOL}" \
    --bootstrap-port "${BOOTSTRAP_PORT}" \
    "${PORT_ARGS[@]}" \
    "${DRAFT_ARGS[@]}" \
    --format shell
)"
eval "${RENDERED_SNIPPET}"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] ROLE=${ROLE} ASCEND_MF_STORE_URL=${ASCEND_MF_STORE_URL} ASCEND_MF_TRANSFER_PROTOCOL=${ASCEND_MF_TRANSFER_PROTOCOL} DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE}"
  echo "[DRY_RUN] ${CMD[*]}"
  exit 0
fi

exec "${CMD[@]}"
