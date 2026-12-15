#!/usr/bin/env bash
# =============================================================================
# Atlas 800T A3 (Single-Node 8 Cards = 16 Dies) Environment Template
# Target Model: DeepSeek-V4.1-Flash (Phase 0 Ultrafast-Bench Resident Shell)
# =============================================================================

set -euo pipefail

# --- 1. Ascend CANN & ATB Toolkits ---
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
if [ -f "/usr/local/Ascend/nnal/atb/set_env.sh" ]; then
  # shellcheck disable=SC1091
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi

# --- 2. Atlas 800T A3 Single-Node 8 Cards = 16 Dies Topology ---
export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:-0-15}"
export TP_SIZE="${TP_SIZE:-16}"
export LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-16}"

# --- 3. Phase 0 Anti-Jitter & Determinism Guards ---
# Strictly disable torch.compile (npugraph_ex) & static kernel compile in Phase 0
export SGLANG_NPU_ENABLE_STATIC_KERNEL="0"
export ENABLE_TORCH_COMPILE="0"
export DISABLE_RADIX_CACHE="1"
export CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1}"

# Pin persistent Triton-Ascend compile cache directory
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${HOME}/.cache/npu_ultrafast_bench_triton}"
mkdir -p "${TRITON_CACHE_DIR}"

# --- 4. DeepSeek-V4.1-Flash A3 Runtime & Memory Flags (aligned with SGLang 5cd87a12) ---
export PYTHONUNBUFFERED="1"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-200}"
export DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-1200}"

# Lock single NPU weight layout & MLAPO contract per resident session
export WEIGHT_LAYOUT_CONTRACT="${WEIGHT_LAYOUT_CONTRACT:-FRACTAL_NZ}"
export SGLANG_NPU_USE_MLAPO="${SGLANG_NPU_USE_MLAPO:-1}"
export SGLANG_USE_FIA_NZ="${SGLANG_USE_FIA_NZ:-1}"
export ENABLE_MOE_NZ="${ENABLE_MOE_NZ:-1}"
export SGLANG_NPU_USE_MULTI_STREAM="${SGLANG_NPU_USE_MULTI_STREAM:-1}"
export USE_NPU_MOE_GATING_TOP_K="${USE_NPU_MOE_GATING_TOP_K:-1}"

# TileLang MHC kernels are CUDA/ROCm only; explicitly disable on Ascend NPU
export SGLANG_OPT_USE_TILELANG_MHC_PRE="False"
export SGLANG_OPT_USE_TILELANG_MHC_POST="False"

echo "[env_a3_16die] Configured Atlas 800T A3 (16 Dies): ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES}, TP_SIZE=${TP_SIZE}, TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"
