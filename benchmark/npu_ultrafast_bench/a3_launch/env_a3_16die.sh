#!/usr/bin/env bash
# =============================================================================
# Atlas 800T A3 (Single-Node 8 Cards = 16 Dies) Environment Template
# Target Model: DeepSeek-V4.1-Flash (Phase 0 Ultrafast-Bench Resident Shell)
# Defaults aligned with the validated 1017-w4a8 single-node 16-Die run.
# =============================================================================

set -euo pipefail

# --- 1. Ascend CANN & ATB Toolkits ---
# Wrap with set +u / set -u because CANN 9.2 set_env.sh references unbound ZSH_VERSION / $1
if [ -f "/usr/local/Ascend/ascend-toolkit/set_env.sh" ]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  set -u
elif [ -f "/usr/local/Ascend/cann/set_env.sh" ]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/cann/set_env.sh
  set -u
fi
if [ -f "/usr/local/Ascend/nnal/atb/set_env.sh" ]; then
  set +u
  # shellcheck disable=SC1091
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
fi

# --- 2. Atlas 800T A3 Single-Node 8 Cards = 16 Dies Topology ---
# Inside the container leave ASCEND_RT_VISIBLE_DEVICES unset (or 0-15): setting
# it to 0,1,...,7 exposes only 8 torch_npu devices; 16 Dies require all 16.
export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:-0-15}"
export TP_SIZE="${TP_SIZE:-16}"
export LOCAL_WORLD_SIZE="${LOCAL_WORLD_SIZE:-16}"

# --- 3. Phase 0 Anti-Jitter & Determinism Guards ---
# Strictly disable torch.compile (npugraph_ex) & static kernel compile in Phase 0
export SGLANG_NPU_ENABLE_STATIC_KERNEL="0"
export ENABLE_TORCH_COMPILE="0"
export DISABLE_RADIX_CACHE="1"
# Decode graph buckets: draft verify requires buckets divisible by its row width;
# a single [1] bucket is filtered out by the draft runner. This list was
# validated on 1017-w4a8.
export CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1 2 4 8 10 12}"

# Pin persistent Triton-Ascend compile cache directory
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${HOME}/.cache/npu_ultrafast_bench_triton}"
mkdir -p "${TRITON_CACHE_DIR}"

# --- 4. DeepSeek-V4.1-Flash A3 Runtime & Memory Flags (validated combo) ---
export PYTHONUNBUFFERED="1"
# Weights + DSpark draft occupy ~45 GB/die; 0.85 leaves room for KV and graphs.
export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export STREAMS_PER_DEVICE="${STREAMS_PER_DEVICE:-32}"
export INF_NAN_MODE_FORCE_DISABLE="${INF_NAN_MODE_FORCE_DISABLE:-1}"
export SGLANG_SET_CPU_AFFINITY="${SGLANG_SET_CPU_AFFINITY:-1}"
export HCCL_SOCKET_IFNAME="${HCCL_SOCKET_IFNAME:-lo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
# HCCL buffer sizes: 2048+2048 was observed to trigger HCCL module allocation
# failures on the 492 GB checkpoint (HcclAllocComResourceByTiling ~4.3 GB for
# MoeDistributeDispatchV4 and ~2.1 GB for HcclReduceScatter). 200/256 matches
# the validated decode run.
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-200}"
export DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-256}"
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-16}"
export SGLANG_TORCH_PROFILER_DIR="${SGLANG_TORCH_PROFILER_DIR:-/tmp/sglang_profile}"

# Lock single NPU weight layout & kernel selection flags to the validated run.
export WEIGHT_LAYOUT_CONTRACT="${WEIGHT_LAYOUT_CONTRACT:-FRACTAL_NZ}"
export SGLANG_NPU_USE_MLAPO="${SGLANG_NPU_USE_MLAPO:-0}"
export SGLANG_USE_FIA_NZ="${SGLANG_USE_FIA_NZ:-0}"
export SGLANG_NPU_USE_MULTI_STREAM="${SGLANG_NPU_USE_MULTI_STREAM:-0}"
export SGLANG_NPU_SPLIT_SHARED_EXPERT_OVERLAP="${SGLANG_NPU_SPLIT_SHARED_EXPERT_OVERLAP:-0}"
export SGLANG_OPT_FUSE_WQA_WKV="${SGLANG_OPT_FUSE_WQA_WKV:-0}"
export SGLANG_OPT_USE_FUSED_HASH_TOPK="${SGLANG_OPT_USE_FUSED_HASH_TOPK:-False}"
export SGLANG_OPT_DEEPGEMM_HC_PRENORM="${SGLANG_OPT_DEEPGEMM_HC_PRENORM:-False}"
export SGLANG_OPT_FP8_WO_A_GEMM="${SGLANG_OPT_FP8_WO_A_GEMM:-False}"
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER="${SGLANG_DSPARK_NVLINK_VOCAB_GATHER:-0}"
export SGLANG_ENABLE_WAR_BARRIER="${SGLANG_ENABLE_WAR_BARRIER:-0}"
export SGLANG_FORCE_COARSE_WAR_BARRIER="${SGLANG_FORCE_COARSE_WAR_BARRIER:-0}"
export SGLANG_DSV4_FP4_EXPERTS="${SGLANG_DSV4_FP4_EXPERTS:-True}"

# DSpark speculative decoding & overlap flags
export ENABLE_DSPARK_SPEC="${ENABLE_DSPARK_SPEC:-1}"
export SGLANG_ENABLE_SPEC_V2="${SGLANG_ENABLE_SPEC_V2:-1}"
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
export SGLANG_RAGGED_VERIFY_MODE="${SGLANG_RAGGED_VERIFY_MODE:-static}"
export SGLANG_DSPARK_ENABLE_MULTI_STREAM="${SGLANG_DSPARK_ENABLE_MULTI_STREAM:-0}"
export DEEP_NORMAL_MODE_USE_INT8_QUANT="${DEEP_NORMAL_MODE_USE_INT8_QUANT:-1}"
export FORCE_DRAFT_MODEL_NON_QUANT="${FORCE_DRAFT_MODEL_NON_QUANT:-1}"

# TileLang MHC kernels are CUDA/ROCm only; explicitly disable on Ascend NPU
export SGLANG_OPT_USE_TILELANG_MHC_PRE="False"
export SGLANG_OPT_USE_TILELANG_MHC_POST="False"

echo "[env_a3_16die] Configured Atlas 800T A3 (16 Dies): ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES}, TP_SIZE=${TP_SIZE}, MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC}, HCCL_BUFFSIZE=${HCCL_BUFFSIZE}, DEEPEP_HCCL_BUFFSIZE=${DEEPEP_HCCL_BUFFSIZE}, TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"
