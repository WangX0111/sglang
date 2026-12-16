#!/usr/bin/env bash
# =============================================================================
# One-Click Phase 0 Workflow:
#   1. Build KV Snapshots (1K / 8K / 32K / 128K)
#   2. Run Resident ABBA Interleaved Benchmark
#   3. Run 4-Tier Early-Stop Qualification Gate
#   4. Capture msprof (NPU mode) or parse sample op_summary.csv -> A3 SOL Report
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/benchmark/npu_ultrafast_bench/.artifacts}"
CONTEXTS="${CONTEXTS:-1K,8K,32K,128K}"
VARIANTS="${VARIANTS:-legal_fp_reassoc_accum,legal_tiling_reorder,legal_fusion_benign_topk_tieflip,legal_bounded_fast_math}"
GATE_VARIANT="${GATE_VARIANT:-legal_fp_reassoc_accum}"
BENCH_MODE="${BENCH_MODE:-mock}" # mock | npu

mkdir -p "${OUT_DIR}"

if [ "${BENCH_MODE}" = "npu" ]; then
  # shellcheck disable=SC1091
  source "${SCRIPT_DIR}/env_a3_16die.sh"
  MODE_FLAG=""
else
  MODE_FLAG="--mock"
fi

echo "=== [Step 1/3] Resident KV Snapshot (${CONTEXTS}) + ABBA Benchmark ==="
python3 -m benchmark.npu_ultrafast_bench.dev.resident_ab \
  ${MODE_FLAG} \
  --contexts "${CONTEXTS}" \
  --variants "${VARIANTS}" \
  --world-size "${TP_SIZE:-16}" \
  --output-json "${OUT_DIR}/resident_ab.json" \
  --output-md "${OUT_DIR}/resident_ab.md"

echo "=== [Step 2/3] 4-Tier Early-Stop Qualification Gate (${GATE_VARIANT}) ==="
python3 -m benchmark.npu_ultrafast_bench.dev.tiered_gate \
  ${MODE_FLAG} \
  --variant "${GATE_VARIANT}" \
  --contexts "${CONTEXTS}" \
  --world-size "${TP_SIZE:-16}" \
  --output-json "${OUT_DIR}/tiered_gate_${GATE_VARIANT}.json" \
  --output-md "${OUT_DIR}/tiered_gate_${GATE_VARIANT}.md"

echo "=== [Step 3/3] msprof Capture & Atlas 800T A3 16-Die SOL Analysis ==="
MSPROF_STEPS="${MSPROF_STEPS:-1}"
SKIP_MSPROF="${SKIP_MSPROF:-0}"
SAMPLE_MOCK_CSV="${REPO_ROOT}/benchmark/npu_ultrafast_bench/dev/sample_data/dsv41_decode_mock_op_summary.csv"

if [ "${BENCH_MODE}" = "npu" ]; then
  if [ "${SKIP_MSPROF}" = "1" ]; then
    echo "[run_snapshot_and_ab] SKIP_MSPROF=1: msprof collection explicitly skipped; no hardware msprof_sol report generated."
  else
    TARGET_CSV="${MSPROF_CSV:-${OP_SUMMARY_CSV:-}}"
    if [ -z "${TARGET_CSV}" ] && [ -n "${MSPROF_TARGET_CMD:-}" ]; then
      if ! command -v msprof >/dev/null 2>&1; then
        echo "ERROR: BENCH_MODE=npu requested msprof capture (MSPROF_TARGET_CMD set), but 'msprof' binary was not found in PATH." >&2
        exit 2
      fi
      MSPROF_OUT="${OUT_DIR}/msprof_raw"
      mkdir -p "${MSPROF_OUT}"
      msprof --output="${MSPROF_OUT}" --application="${MSPROF_TARGET_CMD}" --aic-metrics=PipeUtilization
      TARGET_CSV="$(find "${MSPROF_OUT}" -name 'op_summary*.csv' | head -n 1 || true)"
      if [ -z "${TARGET_CSV}" ]; then
        echo "ERROR: msprof finished but no op_summary*.csv was produced under ${MSPROF_OUT}. Refusing to fall back to synthetic mock CSV." >&2
        exit 2
      fi
    fi

    if [ -z "${TARGET_CSV}" ]; then
      echo "ERROR: BENCH_MODE=npu requires MSPROF_TARGET_CMD or a real MSPROF_CSV / OP_SUMMARY_CSV (or set SKIP_MSPROF=1 to explicitly skip). Refusing to fall back to built-in synthetic mock CSV." >&2
      exit 2
    fi

    python3 -m benchmark.npu_ultrafast_bench.dev.msprof_sol \
      --csv "${TARGET_CSV}" \
      --mode npu \
      --steps "${MSPROF_STEPS}" \
      --context 8K \
      --num-dies "${TP_SIZE:-16}" \
      --output-json "${OUT_DIR}/msprof_sol_8k.json" \
      --output-md "${OUT_DIR}/msprof_sol_8k.md"
  fi
else
  OP_SUMMARY_CSV="${OP_SUMMARY_CSV:-${SAMPLE_MOCK_CSV}}"
  python3 -m benchmark.npu_ultrafast_bench.dev.msprof_sol \
    --csv "${OP_SUMMARY_CSV}" \
    --mode mock \
    --steps "${MSPROF_STEPS}" \
    --context 8K \
    --num-dies "${TP_SIZE:-16}" \
    --output-json "${OUT_DIR}/msprof_sol_8k.json" \
    --output-md "${OUT_DIR}/msprof_sol_8k.md"
fi

echo "[run_snapshot_and_ab] Artifacts written to ${OUT_DIR}"
