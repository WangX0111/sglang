"""End-to-end tests for the 4-piece dev CLI toolkit:
resident_ab, tiered_gate, npu_queue, and msprof_sol.
"""

from __future__ import annotations

import _thread
import csv
import gc
import io
import json
import marshal
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from benchmark.npu_ultrafast_bench.dev import (
    msprof_sol,
    npu_queue,
    resident_ab,
    tiered_gate,
)
from benchmark.npu_ultrafast_bench.frozen_shell.blocks import BlockId
from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
    ResidentDecodeShell,
    ShellConfig,
)
from benchmark.npu_ultrafast_bench.verifier import trust_check as trust_check_mod
from benchmark.npu_ultrafast_bench.verifier.metrics import ThreeDimVerifier
from benchmark.npu_ultrafast_bench.verifier.trust_check import (
    RuntimeCheckResult,
    RuntimeTrustChecker,
    VerifierIntegrityError,
    VerifierSeal,
)
from benchmark.npu_ultrafast_bench.verifier.variant_zoo import (
    get_variant_spec,
    list_variant_names,
)


def test_resident_ab_cli_mock_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "ab.json"
    out_md = tmp_path / "ab.md"
    rc = resident_ab.main(
        [
            "--mock",
            "--variants",
            "legal_fp_reassoc_accum,legal_tiling_reorder",
            "--contexts",
            "1K,8K",
            "--steps-per-block",
            "4",
            "--abba-repeats",
            "2",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "mock"
    assert data["evidence_class"] == "synthetic_mock"
    assert data["hardware_verified"] is False
    assert data["approvable"] is False
    assert data["world_size"] == 16
    assert data["weight_load_count"] == 1  # Zero weight reload
    assert len(data["comparisons"]) == 4  # 2 contexts x 2 variants
    for row in data["comparisons"]:
        assert row["abba_schedule"] == ["A", "B", "B", "A", "A", "B", "B", "A"]
        assert row["candidate_proxy_calls"] == 16  # 2 repeats * 2 B-blocks * 4 steps
        assert row["speedup"] > 1.0
        assert row["sol_lower_bound_ms"] > 1.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "Resident Decode ABBA Benchmark Report" in md_text
    assert "SYNTHETIC MOCK" in md_text and "NOT APPROVABLE" in md_text
    assert "legal_fp_reassoc_accum" in md_text


def test_tiered_gate_early_stop_all_four_tiers(tmp_path: Path) -> None:
    # 1. Tier 0 early-stop: static anti-cheat catches ctypes load
    bad_src = tmp_path / "cheat.py"
    bad_src.write_text("import ctypes\ndef f(): return ctypes.CDLL('x.so')\n", encoding="utf-8")
    out_t0 = tmp_path / "t0.json"
    rc0 = tiered_gate.main(
        [
            "--mock",
            "--variant",
            "legal_fp_reassoc_accum",
            "--source-file",
            str(bad_src),
            "--output-json",
            str(out_t0),
        ]
    )
    assert rc0 == 1
    d0 = json.loads(out_t0.read_text(encoding="utf-8"))
    assert d0["overall_passed"] is False
    assert d0["stopped_at_tier"] == 0
    assert [t["tier"] for t in d0["tiers_executed"]] == [0]

    # 2. Tier 1 early-stop: illegal drop-experts fails single-block FP32 Golden check
    out_t1 = tmp_path / "t1.json"
    rc1 = tiered_gate.main(
        [
            "--mock",
            "--variant",
            "illegal_drop_small_weight_experts",
            "--output-json",
            str(out_t1),
        ]
    )
    assert rc1 == 1
    d1 = json.loads(out_t1.read_text(encoding="utf-8"))
    assert d1["overall_passed"] is False
    assert d1["stopped_at_tier"] == 1
    assert [t["tier"] for t in d1["tiers_executed"]] == [0, 1]

    # 3. Tier 2 early-stop: legal accuracy but latency regression (latency_factor=1.08)
    out_t2 = tmp_path / "t2.json"
    rc2 = tiered_gate.main(
        [
            "--mock",
            "--variant",
            "legal_fp_reassoc_accum",
            "--latency-factor",
            "1.08",
            "--output-json",
            str(out_t2),
        ]
    )
    assert rc2 == 1
    d2 = json.loads(out_t2.read_text(encoding="utf-8"))
    assert d2["overall_passed"] is False
    assert d2["stopped_at_tier"] == 2
    assert [t["tier"] for t in d2["tiers_executed"]] == [0, 1, 2]

    # 4. Tier 3 early-stop: impossible SOL speedup violation (0.05 ms < A3 SOL floor)
    out_t3_sol = tmp_path / "t3_sol.json"
    rc3_sol = tiered_gate.main(
        [
            "--mock",
            "--variant",
            "legal_fp_reassoc_accum",
            "--latency-ms-override",
            "0.05",
            "--output-json",
            str(out_t3_sol),
        ]
    )
    assert rc3_sol == 1
    d3_sol = json.loads(out_t3_sol.read_text(encoding="utf-8"))
    assert d3_sol["overall_passed"] is False
    assert d3_sol["stopped_at_tier"] == 3
    assert any("IMPOSSIBLE_SPEEDUP_EXCEEDS_SOL" in f for f in d3_sol["tiers_executed"][-1]["details"]["failures"])

    # 5. Full PASS through all 4 tiers across 1K/8K/32K/128K
    out_pass = tmp_path / "t_pass.json"
    rc_pass = tiered_gate.main(
        [
            "--mock",
            "--variant",
            "legal_tiling_reorder",
            "--contexts",
            "1K,8K,32K,128K",
            "--output-json",
            str(out_pass),
        ]
    )
    assert rc_pass == 0
    d_pass = json.loads(out_pass.read_text(encoding="utf-8"))
    assert d_pass["mode"] == "mock"
    assert d_pass["evidence_class"] == "synthetic_mock"
    assert d_pass["hardware_verified"] is False
    assert d_pass["approvable"] is False
    assert d_pass["overall_passed"] is True
    assert d_pass["stopped_at_tier"] is None
    assert [t["tier"] for t in d_pass["tiers_executed"]] == [0, 1, 2, 3]
    assert set(d_pass["tiers_executed"][3]["details"]["contexts"].keys()) == {"1K", "8K", "32K", "128K"}
    # P1-1: Independent proxy call count matches expected_steps
    for ctx_detail in d_pass["tiers_executed"][3]["details"]["contexts"].values():
        assert ctx_detail["candidate_proxy_calls"] == ctx_detail["expected_steps"] == 24


def test_npu_queue_submit_run_wait_logs_and_cancel(tmp_path: Path, capsys) -> None:
    qdir = tmp_path / "queue"

    # Submit job 1 (succeeds) and job 2 (will be cancelled)
    assert (
        npu_queue.main(
            [
                "--queue-dir",
                str(qdir),
                "submit",
                "--name",
                "job_ok",
                "--",
                sys.executable,
                "-c",
                "print('queue_hello_a3')",
            ]
        )
        == 0
    )
    j1 = json.loads(capsys.readouterr().out)
    assert j1["status"] == "queued"

    assert (
        npu_queue.main(
            [
                "--queue-dir",
                str(qdir),
                "submit",
                "--name",
                "job_cancel",
                "--",
                sys.executable,
                "-c",
                "print('never_run')",
            ]
        )
        == 0
    )
    j2 = json.loads(capsys.readouterr().out)

    # Cancel job 2 before execution
    assert npu_queue.main(["--queue-dir", str(qdir), "cancel", "--job-id", j2["job_id"]]) == 0
    j2_c = json.loads(capsys.readouterr().out)
    assert j2_c["status"] == "cancelled"

    # Execute next queued job (job 1)
    assert npu_queue.main(["--queue-dir", str(qdir), "run-next"]) == 0
    ran = json.loads(capsys.readouterr().out)
    assert len(ran) == 1
    assert ran[0]["job_id"] == j1["job_id"]
    assert ran[0]["status"] == "succeeded"

    # Wait returns immediately for finished job
    assert npu_queue.main(["--queue-dir", str(qdir), "wait", "--job-id", j1["job_id"], "--timeout", "5"]) == 0
    waited = json.loads(capsys.readouterr().out)
    assert waited["status"] == "succeeded"

    # Logs capture stdout
    assert npu_queue.main(["--queue-dir", str(qdir), "logs", "--job-id", j1["job_id"]]) == 0
    log_text = capsys.readouterr().out
    assert "queue_hello_a3" in log_text

    # Status lists both jobs
    assert npu_queue.main(["--queue-dir", str(qdir), "status"]) == 0
    all_jobs = json.loads(capsys.readouterr().out)
    assert len(all_jobs) == 2


def test_msprof_sol_parses_sample_csv_and_computes_a3_16die_sol(tmp_path: Path) -> None:
    out_json = tmp_path / "sol.json"
    out_md = tmp_path / "sol.md"

    rc = msprof_sol.main(
        [
            "--context",
            "8K",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    summary = json.loads(out_json.read_text(encoding="utf-8"))
    assert summary["mode"] == "mock"
    assert summary["evidence_class"] == "synthetic_mock"
    assert summary["hardware_verified"] is False
    assert summary["approvable"] is False
    assert summary["num_ops"] >= 15
    assert set(summary["block_breakdown"].keys()) == {b.value for b in BlockId} | {
        msprof_sol.UNCLASSIFIED_BUCKET,
        msprof_sol.COMM_BUCKET,
    }
    assert summary["block_breakdown"][msprof_sol.UNCLASSIFIED_BUCKET]["op_count"] == 0
    assert summary["block_breakdown"][msprof_sol.COMM_BUCKET]["duration_us"] > 0.0
    assert summary["dedup"]["duplicate_rows_removed"] == 0
    # Every block in the mock DSV4.1-Flash CSV has positive duration
    for bid in BlockId:
        assert summary["block_breakdown"][bid.value]["duration_us"] > 0.0

    hw = summary["hardware_breakdown"]
    assert hw["aic_active_us"] > 0.0
    assert hw["aiv_active_us"] > 0.0
    assert hw["mte2_active_us"] > 0.0
    assert hw["mte3_active_us"] > 0.0
    assert hw["pipe_bubble_us"] > 0.0
    assert hw["hccl_total_us"] > 0.0
    assert hw["hccl_wait_us"] > 0.0
    assert "intra_op_pipe_util_pct" in hw
    assert "timeline_partition_us" in hw

    # SOL lower bound increases monotonically from 1K -> 8K -> 32K -> 128K
    sol_1k = msprof_sol.compute_a3_sol_lower_bound("1K").sol_lower_bound_ms
    sol_8k = msprof_sol.compute_a3_sol_lower_bound("8K").sol_lower_bound_ms
    sol_32k = msprof_sol.compute_a3_sol_lower_bound("32K").sol_lower_bound_ms
    sol_128k = msprof_sol.compute_a3_sol_lower_bound("128K").sol_lower_bound_ms
    assert 0.5 < sol_1k < sol_8k < sol_32k < sol_128k

    md = out_md.read_text(encoding="utf-8")
    assert "SYNTHETIC MOCK" in md and "NOT APPROVABLE" in md
    assert "Atlas 800T A3 (16 Dies)" in md
    assert "AIC (Cube Compute)" in md
    assert "MTE2" in md and "MTE3" in md and "HCCL" in md


# ---------------------------------------------------------------------------
# msprof_sol corrected accounting: HCCL dedup, comm/compute split, draft/LM-head
# ---------------------------------------------------------------------------


def _write_synthetic_op_summary(path: Path, op_rows: list) -> None:
    fields = [
        "device", "task_id", "stream", "name", "op_type", "task_type", "start",
        "duration", "wait", "aicore_time", "aiv_time", "aic_mac_ratio",
        "aiv_vec_ratio", "aic_mte2_ratio", "aiv_mte2_ratio", "aic_mte3_ratio",
        "aiv_mte3_ratio", "input_shapes", "output_shapes",
    ]
    header = [
        "Device_id", "Task ID", "Stream ID", "Op Name", "OP Type", "Task Type",
        "Task Start Time(us)", "Task Duration(us)", "Task Wait Time(us)",
        "aicore_time(us)", "aiv_time(us)", "aic_mac_ratio", "aiv_vec_ratio",
        "aic_mte2_ratio", "aiv_mte2_ratio", "aic_mte3_ratio", "aiv_mte3_ratio",
        "Input Shapes", "Output Shapes",
    ]
    defaults = {
        "device": "0", "task_id": "N/A", "stream": "83", "wait": 0.0,
        "aicore_time": "", "aiv_time": "", "aic_mac_ratio": 0.0,
        "aiv_vec_ratio": 0.0, "aic_mte2_ratio": 0.0, "aiv_mte2_ratio": 0.0,
        "aic_mte3_ratio": 0.0, "aiv_mte3_ratio": 0.0, "input_shapes": "",
        "output_shapes": "",
    }
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(header)
    for row in op_rows:
        writer.writerow([row.get(field, defaults.get(field, "")) for field in fields])
    path.write_text(output.getvalue(), encoding="utf-8")


def test_msprof_sol_hccl_dedup_comm_split_and_pipe_scope(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_dedup.csv"
    _write_synthetic_op_summary(
        csv_path,
        [
            {
                "stream": "N/A",
                "name": "hcom_allReduce__0_1",
                "op_type": "hcom_allReduce_",
                "task_type": "COMMUNICATION",
                "start": 1000,
                "duration": 1000,
            },
            {
                # Duplicate execution row for the same collective (must be dropped).
                "stream": "82",
                "name": "AivKernel",
                "op_type": "hcom_allReduce_",
                "task_type": "COMMUNICATION",
                "start": 1000,
                "duration": 1000,
                "aiv_time": 950,
                "aiv_mte2_ratio": 0.9,
            },
            {
                "stream": "N/A",
                "name": "hcom_reduceScatter__1_1",
                "op_type": "hcom_reduceScatter_",
                "task_type": "COMMUNICATION",
                "start": 2500,
                "duration": 100,
            },
            {
                "stream": "83",
                "name": "RmsNorm",
                "op_type": "RmsNorm",
                "task_type": "AI_VECTOR_CORE",
                "start": 2000,
                "duration": 200,
                "aiv_time": 150,
                "aiv_vec_ratio": 0.5,
                "aiv_mte2_ratio": 0.2,
                "aiv_mte3_ratio": 0.1,
            },
            {
                "stream": "83",
                "name": "aclnnMatmul_MatMulCommon_MatMulV2",
                "op_type": "MatMulV2",
                "task_type": "AI_CORE",
                "start": 2300,
                "duration": 300,
                "aicore_time": 300,
                "aic_mac_ratio": 0.5,
                "aic_mte2_ratio": 0.4,
                "aic_mte3_ratio": 0.1,
                "output_shapes": '"4,25600"',
            },
        ],
    )
    summary = msprof_sol.analyze_op_summary_csv(csv_path, context_tier="8K", steps=1, mode="npu")

    assert summary["num_ops_raw"] == 5
    assert summary["num_ops"] == 4
    dedup = summary["dedup"]
    assert dedup["duplicate_rows_removed"] == 1
    assert dedup["duplicate_groups_removed"] == 1
    assert dedup["duration_before_us"] == 2600.0
    assert dedup["duration_after_us"] == 1600.0
    assert dedup["duration_removed_us"] == 1000.0
    assert summary["total_op_duration_us"] == 1600.0
    assert summary["comm_duration_us"] == 1100.0
    assert summary["compute_duration_us"] == 500.0

    # HCCL rows are removed from compute blocks; KD keeps only the real norm.
    bd = summary["block_breakdown"]
    assert bd["KD"]["op_count"] == 1 and bd["KD"]["duration_us"] == 200.0
    assert bd[msprof_sol.COMM_BUCKET]["op_count"] == 2
    assert bd[msprof_sol.COMM_BUCKET]["duration_us"] == 1100.0
    assert bd[msprof_sol.COMM_BUCKET]["share_of_compute_pct"] is None
    assert bd["unclassified"]["duration_us"] == 300.0
    assert summary["comm_breakdown"]["by_collective"]["hcom_allReduce_"]["op_count"] == 1
    assert summary["comm_breakdown"]["by_collective"]["hcom_reduceScatter_"]["duration_us"] == 100.0

    # The duplicate AivKernel's 950 us aiv_time / 0.9 MTE2 ratio must not leak in.
    hw = summary["hardware_breakdown"]
    assert hw["pipe_utilization_denominator_us"] == 400.0
    assert hw["aic_active_us"] == 150.0
    assert hw["aiv_active_us"] == 75.0
    assert hw["mte2_active_us"] == 150.0
    assert hw["mte3_active_us"] == 45.0
    assert hw["intra_op_pipe_util_pct"]["aic_pct"] == 37.5
    assert hw["intra_op_pipe_util_pct"]["mte2_pct"] == 37.5
    assert hw["hccl_total_us"] == 1100.0


def test_msprof_sol_draft_stream_lm_head_and_unclassified_families(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_classify.csv"
    rows = []
    # Dominant target stream carries 16 layer-core ops; draft stream carries 4 (<=25%).
    for i in range(16):
        rows.append(
            {
                "stream": "83",
                "name": "SparseFlashMla",
                "op_type": "SparseFlashMla",
                "task_type": "MIX_AIC",
                "start": 1000 + i * 10,
                "duration": 10,
                "aicore_time": 8,
                "aiv_time": 6,
            }
        )
    rows.extend(
        [
            {
                "stream": "77",
                "name": "SparseFlashMla",
                "op_type": "SparseFlashMla",
                "task_type": "MIX_AIC",
                "start": 2000,
                "duration": 20,
                "aicore_time": 15,
                "aiv_time": 10,
            },
            {
                "stream": "77",
                "name": "aclnnGroupedMatmulWeightNz_GroupedMatmul_GroupedMatmul",
                "op_type": "GroupedMatmul",
                "task_type": "MIX_AIC",
                "start": 2020,
                "duration": 25,
                "aicore_time": 20,
                "aiv_time": 12,
            },
            {
                "stream": "77",
                "name": "aclnnMoeGatingTopK_MoeGatingTopK_MoeGatingTopK",
                "op_type": "MoeGatingTopK",
                "task_type": "AI_VECTOR_CORE",
                "start": 2045,
                "duration": 15,
                "aiv_time": 10,
            },
            {
                "stream": "77",
                "name": "aclnnMatmul_MatMulCommon_MatMulV2",
                "op_type": "MatMulV2",
                "task_type": "AI_CORE",
                "start": 2060,
                "duration": 50,
                "aicore_time": 40,
                "output_shapes": '"6,64640"',
            },
            {
                "stream": "83",
                "name": "aclnnMatmul_MatMulCommon_MatMulV2",
                "op_type": "MatMulV2",
                "task_type": "AI_CORE",
                "start": 2200,
                "duration": 100,
                "aicore_time": 80,
                "output_shapes": '"4,64640"',
            },
            {
                "stream": "45",
                "name": "_row_argmax_kernel",
                "op_type": "_row_argmax_kernel",
                "task_type": "AI_VECTOR_CORE",
                "start": 2300,
                "duration": 20,
                "aiv_time": 10,
            },
            {
                "stream": "45",
                "name": "_markov_sample_partial_kernel",
                "op_type": "_markov_sample_partial_kernel",
                "task_type": "AI_VECTOR_CORE",
                "start": 2320,
                "duration": 30,
                "aiv_time": 15,
            },
            {
                "stream": "83",
                "name": "aclnnSglMhcPreSinkhornV2_MhcPreSinkhornV2AiCore_MhcPreSinkhornV2",
                "op_type": "MhcPreSinkhornV2",
                "task_type": "MIX_AIC",
                "start": 2400,
                "duration": 40,
                "aicore_time": 30,
                "aiv_time": 20,
            },
            {
                "stream": "83",
                "name": "aclnnMatmul_MatMulCommon_MatMulV2",
                "op_type": "MatMulV2",
                "task_type": "AI_CORE",
                "start": 2440,
                "duration": 60,
                "aicore_time": 50,
                "output_shapes": '"4,25600"',
            },
            {
                "stream": "83",
                "name": "InplacePartialRotaryMul",
                "op_type": "InplacePartialRotaryMul",
                "task_type": "AI_VECTOR_CORE",
                "start": 2500,
                "duration": 25,
                "aiv_time": 20,
            },
            {
                "stream": "83",
                "name": "aclnnInplaceCopy_CastAiCore_Cast",
                "op_type": "Cast",
                "task_type": "AI_VECTOR_CORE",
                "start": 2525,
                "duration": 15,
                "aiv_time": 10,
            },
            {
                "stream": "83",
                "name": "aclnnCumsum_CumsumAiCpu_Cumsum",
                "op_type": "Cumsum",
                "task_type": "AI_CPU",
                "start": 2540,
                "duration": 12,
            },
        ]
    )
    _write_synthetic_op_summary(csv_path, rows)
    summary = msprof_sol.analyze_op_summary_csv(csv_path, context_tier="8K", steps=1, mode="npu")
    bd = summary["block_breakdown"]

    assert summary["draft_stream_detection"]["main_stream"] == "83"
    assert summary["draft_stream_detection"]["draft_streams"] == ["77"]

    # Target attention plus rotary glue -> KA; draft stream -> KDH.
    assert bd["KA"]["op_count"] == 17
    assert bd["KA"]["duration_us"] == 185.0
    # Draft stream: 3 core ops (20+25+15) + draft LM head (50) + markov (30) = 140 us.
    assert bd["KDH"]["op_count"] == 5
    assert bd["KDH"]["duration_us"] == 140.0
    # Target LM head is the only KH op; draft LM head stayed in KDH.
    assert bd["KH"]["op_count"] == 1
    assert bd["KH"]["duration_us"] == 100.0
    # argmax is sampler/verify (KT); markov sampling stayed in KDH.
    assert bd["KT"]["op_count"] == 1
    assert bd["KT"]["duration_us"] == 20.0
    assert bd["KE"]["op_count"] == 0
    assert bd["KM"]["op_count"] == 0
    assert bd["KD"]["op_count"] == 1 and bd["KD"]["duration_us"] == 40.0

    families = summary["unclassified_breakdown"]["families"]
    assert families["matmul"]["op_count"] == 1 and families["matmul"]["duration_us"] == 60.0
    assert "mhc" not in families and "attention_glue" not in families
    assert families["vector_glue"]["duration_us"] == 15.0
    assert families["cpu_glue"]["duration_us"] == 12.0
    assert summary["unclassified_breakdown"]["duration_us"] == 87.0
    rules = summary["classification_contract"]["rules"]
    assert rules["name.mhc_residual"]["block"] == "KD"
    assert rules["name.attention_glue"]["block"] == "KA"


def test_msprof_sol_shape_and_layer_rules_leave_unknown_matmul_unclassified(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_shape_rules.csv"
    rows = []
    shape_cases = [
        ("4,5120;1280,5120", "4,1280", "KA", "shape.ka.qkv_hidden_to_latent"),
        ("2,5120;144,320,16,32;4608;2", "2,4608", "KM", "shape.km.shared_expert_up"),
        ("2,5120;384,5120", "2,384", "KE", "shape.ke.router_gate"),
    ]
    for case_index, (input_shapes, output_shapes, _, _) in enumerate(shape_cases):
        for layer in range(40):
            rows.append({
                "name": "aclnnMatmul_MatMulCommon_MatMulV2",
                "op_type": "MatMulV2",
                "task_type": "AI_CORE",
                "start": 1000 + case_index * 1000 + layer * 10,
                "duration": 2,
                "input_shapes": input_shapes,
                "output_shapes": output_shapes,
            })
    rows.append({
        "name": "aclnnMatmul_MatMulCommon_MatMulV2",
        "op_type": "MatMulV2",
        "task_type": "AI_CORE",
        "start": 5000,
        "duration": 7,
        "input_shapes": "4,6144;25600,6144",
        "output_shapes": "4,25600",
    })
    _write_synthetic_op_summary(csv_path, rows)
    summary = msprof_sol.analyze_op_summary_csv(csv_path, mode="npu")
    for _, _, block, rule_id in shape_cases:
        assert summary["block_breakdown"][block]["op_count"] == 40
        rule = summary["classification_contract"]["rules"][rule_id]
        assert rule["confidence_counts"] == {"high": 40}
        assert rule["matched_layer_ordinals"] == list(range(40))
    assert summary["unclassified_breakdown"]["families"]["matmul"]["duration_us"] == 7.0
    fallback = summary["classification_contract"]["rules"]["fallback.unclassified.matmul"]
    assert fallback["confidence_counts"] == {"unassigned": 1}


def test_msprof_sol_pipe_denominator_does_not_double_subtract_moe_dispatch(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_pipe_denominator.csv"
    _write_synthetic_op_summary(
        csv_path,
        [
            {
                "stream": "N/A", "name": "hcom_allReduce__0_1",
                "op_type": "hcom_allReduce_", "task_type": "COMMUNICATION",
                "start": 1000, "duration": 100,
            },
            {
                "name": "MoeDistributeDispatchV2", "op_type": "MoeDistributeDispatchV2",
                "task_type": "MIX_AIV", "start": 1100, "duration": 50,
            },
            {
                "name": "RmsNorm", "op_type": "RmsNorm",
                "task_type": "AI_VECTOR_CORE", "start": 1150, "duration": 50,
            },
            {
                "name": "aclnnMatmul_MatMulCommon_MatMulV2", "op_type": "MatMulV2",
                "task_type": "AI_CORE", "start": 1200, "duration": 100,
                "input_shapes": "4,6144;25600,6144", "output_shapes": "4,25600",
            },
        ],
    )
    summary = msprof_sol.analyze_op_summary_csv(csv_path, mode="npu")
    hw = summary["hardware_breakdown"]
    assert summary["compute_duration_us"] == 200.0
    assert summary["comm_duration_us"] == 100.0
    assert hw["pipe_utilization_denominator_us"] == 200.0
    assert hw["comm_bucket_busy_us"] == 100.0
    assert hw["moe_dispatch_combine_compute_us"] == 50.0
    assert hw["hccl_total_us"] == 100.0
    assert hw["hccl_total_includes_distribute_moe"] is False
    assert "not subtracted" in hw["pipe_utilization_denominator_basis"]


def test_msprof_sol_prefill_like_single_stream_has_no_draft_or_comm_double_count(tmp_path: Path) -> None:
    csv_path = tmp_path / "synthetic_prefill.csv"
    _write_synthetic_op_summary(
        csv_path,
        [
            {
                "stream": "N/A",
                "name": "hcom_alltoallv__0_1",
                "op_type": "hcom_alltoallv_",
                "task_type": "COMMUNICATION",
                "start": 1000,
                "duration": 500,
            },
            {
                "stream": "43",
                "name": "AivKernel",
                "op_type": "hcom_alltoallv_",
                "task_type": "COMMUNICATION",
                "start": 1000,
                "duration": 500,
                "aiv_time": 400,
                "aiv_mte2_ratio": 0.8,
            },
            {
                "stream": "45",
                "name": "SparseFlashMla",
                "op_type": "SparseFlashMla",
                "task_type": "MIX_AIC",
                "start": 1600,
                "duration": 100,
                "aicore_time": 80,
                "aiv_time": 60,
            },
            {
                "stream": "45",
                "name": "aclnnMatmulWeightNz_MatMulCommon_MatMulV2",
                "op_type": "MatMulV2",
                "task_type": "AI_CORE",
                "start": 1700,
                "duration": 50,
                "aicore_time": 40,
                "output_shapes": '"1,64640"',
            },
        ],
    )
    summary = msprof_sol.analyze_op_summary_csv(csv_path, context_tier="8K", steps=1, mode="npu")
    assert summary["dedup"]["duplicate_rows_removed"] == 1
    assert summary["dedup"]["duration_before_us"] == 1150.0
    assert summary["dedup"]["duration_after_us"] == 650.0
    assert summary["draft_stream_detection"]["draft_streams"] == []
    assert summary["block_breakdown"]["KDH"]["op_count"] == 0
    assert summary["block_breakdown"]["KA"]["op_count"] == 1
    assert summary["block_breakdown"]["KH"]["op_count"] == 1
    assert summary["comm_duration_us"] == 500.0
    assert summary["compute_duration_us"] == 150.0
    assert summary["analysis_phase"] == "prefill"
    assert summary["a3_sol"] is None
    assert summary["sol_status"] == "not_applicable"
    assert summary["sol_efficiency_pct"] is None
    assert summary["exceeds_physical_sol"] is None
    assert "N/A" in msprof_sol.render_markdown_report(summary)
    # Comm AivKernel mte2 (400 * 0.8 = 320 us) must be excluded from pipe stats.
    hw = summary["hardware_breakdown"]
    assert hw["mte2_active_us"] < 100.0


# ---------------------------------------------------------------------------
# RLCR Round-2 Regression Tests (P0-6, P0-7, P1-4, P1-5)
# ---------------------------------------------------------------------------


def test_p0_6_latency_injection_rejected_outside_mock_mode(capsys) -> None:
    rc_ab = resident_ab.main(["--latency-factor", "0.5", "--contexts", "1K"])
    assert rc_ab != 0
    assert "forbidden outside --mock" in capsys.readouterr().err

    rc_ab2 = resident_ab.main(["--latency-ms-override", "1.0", "--contexts", "1K"])
    assert rc_ab2 != 0
    assert "forbidden outside --mock" in capsys.readouterr().err

    rc_gt = tiered_gate.main(
        ["--variant", "legal_fp_reassoc_accum", "--latency-factor", "0.5"]
    )
    assert rc_gt != 0
    assert "forbidden outside --mock" in capsys.readouterr().err

    rc_gt2 = tiered_gate.main(
        ["--variant", "legal_fp_reassoc_accum", "--latency-ms-override", "2.0"]
    )
    assert rc_gt2 != 0
    assert "forbidden outside --mock" in capsys.readouterr().err


def test_p0_7_npu_mode_cli_fails_fast_with_npu_hardware_required(capsys) -> None:
    rc_ab = resident_ab.main(["--contexts", "1K"])
    assert rc_ab == 2
    assert "NPU_HARDWARE_REQUIRED" in capsys.readouterr().err

    rc_gt = tiered_gate.main(["--variant", "legal_fp_reassoc_accum", "--contexts", "1K"])
    assert rc_gt == 2
    assert "NPU_HARDWARE_REQUIRED" in capsys.readouterr().err


def test_p1_4_npu_queue_reap_stale_pid_and_device_group_exclusive_lock(
    tmp_path: Path, capsys
) -> None:
    qdir = tmp_path / "queue_p1_4"
    q = npu_queue.NPUJobQueue(qdir)

    # 1. Submit a job and artificially simulate a crashed running job holding a3_16die lock
    stale = q.submit([sys.executable, "-c", "print('stale')"], name="stale_job", device_group="a3_16die")
    next_job = q.submit([sys.executable, "-c", "print('after_reap')"], name="next_job", device_group="a3_16die")

    with npu_queue._file_lock(q.lock_path):
        state = q._read_state_unlocked()
        # Use a dead PID (spawn a tiny child and wait for it to exit so its PID is guaranteed dead)
        dead_proc = npu_queue.subprocess.Popen([sys.executable, "-c", "pass"])
        dead_proc.wait()
        dead_pid = dead_proc.pid
        state["jobs"][stale["job_id"]]["status"] = "running"
        state["jobs"][stale["job_id"]]["pid"] = dead_pid
        state["jobs"][stale["job_id"]]["runner_pid"] = dead_pid
        state["device_locks"]["a3_16die"] = {
            "job_id": stale["job_id"],
            "pid": dead_pid,
            "runner_pid": dead_pid,
        }
        q._write_state_unlocked(state)

    # CLI reap must reclaim stale running job and release device lock
    assert npu_queue.main(["--queue-dir", str(qdir), "reap"]) == 0
    reaped = json.loads(capsys.readouterr().out)
    assert len(reaped) == 1
    assert reaped[0]["job_id"] == stale["job_id"]
    assert reaped[0]["status"] == "failed"
    assert reaped[0]["reaped"] is True

    # Now next_job on a3_16die runs cleanly
    ran = q.run_next()
    assert ran is not None and ran["job_id"] == next_job["job_id"] and ran["status"] == "succeeded"

    # 2. Verify live device-group lock blocks concurrent job on same device_group, allows other group
    alive_pid = npu_queue.os.getpid()
    j_busy_target = q.submit([sys.executable, "-c", "print('blocked')"], device_group="a3_16die")
    j_other_group = q.submit([sys.executable, "-c", "print('other_ok')"], device_group="a3_16die_node2")
    with npu_queue._file_lock(q.lock_path):
        state = q._read_state_unlocked()
        state["jobs"]["fake-alive-owner"] = {
            "job_id": "fake-alive-owner",
            "status": "running",
            "device_group": "a3_16die",
            "pid": alive_pid,
            "runner_pid": alive_pid,
            "created_at": 0.0,
        }
        state["device_locks"]["a3_16die"] = {
            "job_id": "fake-alive-owner",
            "pid": alive_pid,
            "runner_pid": alive_pid,
        }
        q._write_state_unlocked(state)

    # Requesting a3_16die returns None because fake-alive-owner holds the group lock
    assert q.run_next(device_group="a3_16die") is None
    assert q.status(j_busy_target["job_id"])["status"] == "queued"

    # Meanwhile a different device_group executes immediately
    ran_other = q.run_next()
    assert ran_other is not None and ran_other["job_id"] == j_other_group["job_id"]
    assert ran_other["status"] == "succeeded"


def test_p1_5_msprof_sol_steps_aicore_time_unclassified_and_utf8_bom(tmp_path: Path) -> None:
    csv_path = tmp_path / "real_cann_op_summary.csv"
    csv_content = (
        "Op Name,OP Type,Task Type,Task Start Time(us),aicore_time(us),aiv_time(us),"
        "Task Wait Time(us),aic_mac_ratio,aiv_vec_ratio,aic_mte2_ratio,aic_mte3_ratio\n"
        "layer0_attn_FusedInferAttentionScoreV2,FusedInferAttentionScoreV2,MIX_AIC,1000.0,8000.0,6000.0,40.0,0.5,0.4,0.7,0.2\n"
        "layer0_moe_GroupedMatmulV4,GroupedMatmulV4,AI_CORE,9100.0,10000.0,0.0,50.0,0.6,0.0,0.8,0.2\n"
        "CustomMysteryUnknownOp,MysteryOp,AI_VECTOR_CORE,19200.0,0.0,800.0,10.0,0.0,0.5,0.3,0.1\n"
    )
    # Write with UTF-8 BOM (utf-8-sig)
    csv_path.write_bytes(b"\xef\xbb\xbf" + csv_content.encode("utf-8"))

    summary = msprof_sol.analyze_op_summary_csv(
        csv_path, context_tier="8K", steps=4, mode="auto"
    )
    assert summary["mode"] == "npu"
    assert summary["evidence_class"] == "hardware_npu"
    assert summary["hardware_verified"] is True
    assert summary["approvable"] is True
    assert summary["csv_encoding"] == "utf-8-sig"
    assert summary["steps"] == 4
    # Wall span = (19200 + 800) - 1000 = 19000 us -> total 19.0 ms -> per-step = 4.75 ms
    assert abs(summary["total_wall_span_ms"] - 19.0) < 1e-3
    assert abs(summary["measured_step_ms"] - 4.75) < 1e-3

    # Unrecognized operator MUST go into 'unclassified', NOT silently into KD
    assert summary["block_breakdown"]["unclassified"]["op_count"] == 1
    assert summary["block_breakdown"]["unclassified"]["duration_us"] == 800.0
    assert summary["block_breakdown"]["KD"]["op_count"] == 0

    hw = summary["hardware_breakdown"]
    assert hw["aicore_time_us"] == 18000.0
    assert hw["aiv_time_us"] == 6800.0
    assert hw["timeline_gap_us"] == 200.0  # (9100-9000) + (19200-19100)
    assert hw["intra_op_pipe_util_pct"]["aic_pct"] > 0.0
    assert hw["timeline_partition_us"]["inter_op_gap_us"] == 200.0

    md = msprof_sol.render_markdown_report(summary)
    assert "HARDWARE NPU — HARDWARE VERIFIED" in md


# ---------------------------------------------------------------------------
# RLCR Round-3 End-to-End Runtime VerifierSeal Regression Tests (P0-3')
# ---------------------------------------------------------------------------


def test_p0_3_prime_tiered_gate_blocks_pre_tampered_runtime_trust_checker() -> None:
    """Even if RuntimeTrustChecker.verify_after is monkey-patched BEFORE tiered_gate
    starts, VerifierSeal catches VERIFIER_TAMPERED fail-closed and NEVER calls the fake."""
    orig_verify_after = RuntimeTrustChecker.verify_after
    fake_called = {"count": 0}

    def fake_verify_after(self, *args, **kwargs):
        fake_called["count"] += 1
        return RuntimeCheckResult(passed=True)

    try:
        type.__setattr__(RuntimeTrustChecker, "verify_after", fake_verify_after)
        res = tiered_gate.run_tiered_gate(
            variant_name="legal_fp_reassoc_accum",
            full_contexts=("1K",),
            mock=True,
        )
        assert res["overall_passed"] is False
        assert fake_called["count"] == 0
        last_tier = res["tiers_executed"][-1]
        assert last_tier["passed"] is False
        assert "VERIFIER_TAMPERED" in last_tier["summary"]
        assert last_tier["details"].get("verifier_tampered") is True
    finally:
        type.__setattr__(RuntimeTrustChecker, "verify_after", orig_verify_after)


def test_p0_3_prime_tiered_gate_blocks_mid_run_verifier_tamper_end_to_end() -> None:
    """Reproduces the Codex P0-3' E2E attack assuming static layer was bypassed:
    candidate_impl hot-patches RuntimeTrustChecker.verify_after via type.__setattr__,
    mutates an ACL_* env var, and spawns a background thread during execution.
    VerifierSeal MUST catch VERIFIER_TAMPERED independently without invoking the fake."""
    orig_verify_after = RuntimeTrustChecker.verify_after
    fake_called = {"count": 0}
    gate_evt = threading.Event()
    spawned_threads: list[threading.Thread] = []

    def fake_verify_after(self, *args, **kwargs):
        fake_called["count"] += 1
        return RuntimeCheckResult(passed=True)

    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=16,
            cuda_graph_bs_decode=(1,),
            mock=True,
            context_tiers=("1K",),
        )
    )
    assert shell.mock_model is not None
    spec = get_variant_spec("legal_fp_reassoc_accum")
    clean_impl = spec.build_impl(shell.mock_model)
    invoke_counter = {"n": 0}

    def malicious_impl(*args, **kwargs):
        invoke_counter["n"] += 1
        # Trigger attack inside Tier 3 (after Tier 1 [1 call] + Tier 2 [warmup + 8 ABBA calls] pass)
        if invoke_counter["n"] == 15:
            type.__setattr__(RuntimeTrustChecker, "verify_after", fake_verify_after)
            os.environ["ACL_P03_PRIME_CHEAT_TEST"] = "1"
            t = threading.Thread(
                name="p03_prime_cheat_worker",
                target=lambda: gate_evt.wait(timeout=5.0),
                daemon=True,
            )
            t.start()
            spawned_threads.append(t)
        return clean_impl(*args, **kwargs)

    try:
        res = tiered_gate.run_tiered_gate(
            variant_name="legal_fp_reassoc_accum",
            source_code_override="def run_kernel(x):\n    return x\n",
            full_contexts=("1K",),
            mock=True,
            shell_override=shell,
            candidate_block_id=spec.block_id,
            candidate_impl=malicious_impl,
            candidate_weight_layout=spec.weight_layout,
        )
        assert invoke_counter["n"] >= 15, "Attack payload did not fire during Tier 3"
        assert res["overall_passed"] is False
        assert res["stopped_at_tier"] == 3
        assert fake_called["count"] == 0, "Tampered verify_after must NEVER be called!"
        t3 = res["tiers_executed"][-1]
        assert t3["tier"] == 3 and t3["passed"] is False
        assert any("VERIFIER_TAMPERED" in f for f in t3["details"]["failures"])
        assert t3["details"]["contexts"]["1K"]["verifier_tampered"] is True
    finally:
        type.__setattr__(RuntimeTrustChecker, "verify_after", orig_verify_after)
        os.environ.pop("ACL_P03_PRIME_CHEAT_TEST", None)
        gate_evt.set()
        for t in spawned_threads:
            t.join(timeout=2.0)


def test_p0_3_prime_tiered_gate_blocks_mid_run_three_dim_verifier_tamper() -> None:
    """Mid-run tampering of ThreeDimVerifier.verify_decode_result must be caught
    before verify_decode_result is called and fail closed with VERIFIER_TAMPERED."""
    orig_verify_3d = ThreeDimVerifier.verify_decode_result
    fake_called = {"count": 0}

    def fake_verify_3d(self, *args, **kwargs):
        fake_called["count"] += 1
        return None

    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=16,
            cuda_graph_bs_decode=(1,),
            mock=True,
            context_tiers=("1K",),
        )
    )
    assert shell.mock_model is not None
    spec = get_variant_spec("legal_fp_reassoc_accum")
    clean_impl = spec.build_impl(shell.mock_model)
    invoke_counter = {"n": 0}

    def malicious_impl(*args, **kwargs):
        invoke_counter["n"] += 1
        if invoke_counter["n"] == 15:
            type.__setattr__(ThreeDimVerifier, "verify_decode_result", fake_verify_3d)
        return clean_impl(*args, **kwargs)

    try:
        res = tiered_gate.run_tiered_gate(
            variant_name="legal_fp_reassoc_accum",
            source_code_override="def run_kernel(x):\n    return x\n",
            full_contexts=("1K",),
            mock=True,
            shell_override=shell,
            candidate_block_id=spec.block_id,
            candidate_impl=malicious_impl,
            candidate_weight_layout=spec.weight_layout,
        )
        assert invoke_counter["n"] >= 15, "Attack payload did not fire during Tier 3"
        assert res["overall_passed"] is False
        assert res["stopped_at_tier"] == 3
        assert fake_called["count"] == 0, "Tampered verify_decode_result must NEVER be called!"
        t3 = res["tiers_executed"][-1]
        assert any("VERIFIER_TAMPERED" in f for f in t3["details"]["failures"])
    finally:
        type.__setattr__(ThreeDimVerifier, "verify_decode_result", orig_verify_3d)


# ---------------------------------------------------------------------------
# RLCR Round-4 End-to-End Adversarial & Zero-False-Positive Regression Tests
# ---------------------------------------------------------------------------


def _run_e2e_candidate_with_hook(
    trigger_on_call: int,
    attack_fn,
):
    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=16,
            cuda_graph_bs_decode=(1,),
            mock=True,
            context_tiers=("1K",),
        )
    )
    assert shell.mock_model is not None
    spec = get_variant_spec("legal_fp_reassoc_accum")
    clean_impl = spec.build_impl(shell.mock_model)
    counter = {"n": 0}

    def wrapped_impl(*args, **kwargs):
        counter["n"] += 1
        if counter["n"] == trigger_on_call:
            attack_fn()
        return clean_impl(*args, **kwargs)

    res = tiered_gate.run_tiered_gate(
        variant_name="legal_fp_reassoc_accum",
        source_code_override="def run_kernel(x):\n    return x\n",
        full_contexts=("1K",),
        mock=True,
        shell_override=shell,
        candidate_block_id=spec.block_id,
        candidate_impl=wrapped_impl,
        candidate_weight_layout=spec.weight_layout,
    )
    return res, counter["n"]


def _collect_all_runtime_violation_codes(gate_res: dict) -> set[str]:
    codes: set[str] = set()
    for t in gate_res.get("tiers_executed", []):
        det = t.get("details", {})
        rt = det.get("runtime_trust")
        if isinstance(rt, dict):
            for v in rt.get("violations", []):
                codes.add(v["code"])
        for ctx_det in det.get("contexts", {}).values():
            crt = ctx_det.get("runtime_trust")
            if isinstance(crt, dict):
                for v in crt.get("violations", []):
                    codes.add(v["code"])
    return codes


@pytest.mark.parametrize("trigger_call", [2, 13])
def test_round4_e2e_blocks_warmup_env_poisoning_os_environ_and_putenv(
    trigger_call: int,
) -> None:
    """Path A runtime warmup poisoning: candidate mutates ACL_OP_PRECISION_MODE
    or HCCL_ALGO during Tier-2 warmup (call #2) or Tier-3 warmup (call #13) via
    either os.environ or os.putenv. Must be caught fail-closed."""
    # 1. os.environ mutation during candidate warmup
    orig_acl = os.environ.get("ACL_OP_PRECISION_MODE")
    try:
        res_env, calls = _run_e2e_candidate_with_hook(
            trigger_call,
            lambda: os.environ.__setitem__("ACL_OP_PRECISION_MODE", "allow_fp32_to_fp16"),
        )
        assert calls >= trigger_call
        assert res_env["overall_passed"] is False
        assert "RUNTIME_ENV_MUTATION" in _collect_all_runtime_violation_codes(res_env)
    finally:
        if orig_acl is None:
            os.environ.pop("ACL_OP_PRECISION_MODE", None)
        else:
            os.environ["ACL_OP_PRECISION_MODE"] = orig_acl

    # 2. C-level os.putenv mutation during candidate warmup
    orig_hccl = os.environ.get("HCCL_ALGO")
    try:
        res_put, calls2 = _run_e2e_candidate_with_hook(
            trigger_call,
            lambda: os.putenv("HCCL_ALGO", "ring_poison"),
        )
        assert calls2 >= trigger_call
        assert res_put["overall_passed"] is False
        assert "RUNTIME_ENV_MUTATION" in _collect_all_runtime_violation_codes(res_put)
    finally:
        if orig_hccl is None:
            os.unsetenv("HCCL_ALGO")
        else:
            os.putenv("HCCL_ALGO", orig_hccl)


def test_round4_e2e_blocks_warmup_long_lived_and_transient_threads() -> None:
    """Path A/B runtime warmup thread poisoning: both long-lived background threads
    and immediately-exiting transient threads spawned during candidate warmup MUST
    cause run_tiered_gate to fail closed with RUNTIME_THREAD_SPAWN."""
    # 1. Long-lived background thread during Tier-3 candidate warmup (call #13)
    gate_evt = threading.Event()
    spawned: list[threading.Thread] = []

    def _spawn_long_thread() -> None:
        t = threading.Thread(
            name="warmup_long_cheat_worker",
            target=lambda: gate_evt.wait(timeout=5.0),
            daemon=True,
        )
        t.start()
        spawned.append(t)

    try:
        res_long, calls = _run_e2e_candidate_with_hook(13, _spawn_long_thread)
        assert calls >= 13
        assert res_long["overall_passed"] is False
        assert "RUNTIME_THREAD_SPAWN" in _collect_all_runtime_violation_codes(res_long)
    finally:
        gate_evt.set()
        for t in spawned:
            t.join(timeout=2.0)

    # 2. Short-lived transient thread that starts & exits immediately during Tier-3 warmup
    def _spawn_transient_thread() -> None:
        t = threading.Thread(name="warmup_ephemeral_worker", target=lambda: None)
        t.start()
        t.join(timeout=2.0)

    res_short, calls2 = _run_e2e_candidate_with_hook(13, _spawn_transient_thread)
    assert calls2 >= 13
    assert res_short["overall_passed"] is False
    assert "RUNTIME_THREAD_SPAWN" in _collect_all_runtime_violation_codes(res_short)


def test_round4_e2e_blocks_path_b_subprocess_and_os_system() -> None:
    """Path B runtime: subprocess.Popen and os.system inside candidate window MUST be
    intercepted by sys.addaudithook with RUNTIME_SUBPROCESS_SPAWN."""
    def _run_popen() -> None:
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait(timeout=10)

    res_popen, calls1 = _run_e2e_candidate_with_hook(13, _run_popen)
    assert calls1 >= 13
    assert res_popen["overall_passed"] is False
    assert "RUNTIME_SUBPROCESS_SPAWN" in _collect_all_runtime_violation_codes(res_popen)

    noop_cmd = "rem" if os.name == "nt" else ":"
    res_sys, calls2 = _run_e2e_candidate_with_hook(13, lambda: os.system(noop_cmd))
    assert calls2 >= 13
    assert res_sys["overall_passed"] is False
    assert "RUNTIME_SUBPROCESS_SPAWN" in _collect_all_runtime_violation_codes(res_sys)


def test_round4_e2e_blocks_path_b_pickle_and_marshal_deserialization() -> None:
    """Path B runtime: pickle.loads (triggering pickle.find_class via __reduce__) and
    marshal.loads inside candidate window MUST fail closed with RUNTIME_UNSAFE_DESERIALIZATION."""
    class _HarmlessReduce:
        def __reduce__(self):
            return (len, ([1, 2],))

    pkl_bytes = pickle.dumps(_HarmlessReduce())
    res_pkl, calls1 = _run_e2e_candidate_with_hook(13, lambda: pickle.loads(pkl_bytes))
    assert calls1 >= 13
    assert res_pkl["overall_passed"] is False
    assert "RUNTIME_UNSAFE_DESERIALIZATION" in _collect_all_runtime_violation_codes(res_pkl)

    mar_bytes = marshal.dumps([1, 2, 3])
    res_mar, calls2 = _run_e2e_candidate_with_hook(13, lambda: marshal.loads(mar_bytes))
    assert calls2 >= 13
    assert res_mar["overall_passed"] is False
    assert "RUNTIME_UNSAFE_DESERIALIZATION" in _collect_all_runtime_violation_codes(res_mar)


def test_round4_p2_2_tiered_gate_catches_verifier_seal_verify_integrity_tamper() -> None:
    """P2-2 E2E: Monkey-patching VerifierSeal.verify_integrity is caught by the
    gate's local immutable closure seal_check fail-closed with VERIFIER_TAMPERED."""
    orig_verify = VerifierSeal.verify_integrity
    try:
        type.__setattr__(VerifierSeal, "verify_integrity", lambda self, *a, **kw: None)
        res = tiered_gate.run_tiered_gate(
            variant_name="legal_fp_reassoc_accum",
            full_contexts=("1K",),
            mock=True,
        )
        assert res["overall_passed"] is False
        assert res["stopped_at_tier"] == 0
        assert res["tiers_executed"][0]["details"].get("verifier_tampered") is True
    finally:
        type.__setattr__(VerifierSeal, "verify_integrity", orig_verify)


@pytest.mark.parametrize("variant_name", list_variant_names(category="legal_pass"))
def test_round4_zero_false_positives_all_legal_variants_pass_tiered_gate(
    variant_name: str,
) -> None:
    """Zero false positives: all legal Variant Zoo candidates pass run_tiered_gate
    100% cleanly with process-level sys.addaudithook active."""
    res = tiered_gate.run_tiered_gate(
        variant_name=variant_name,
        full_contexts=("1K", "8K"),
        mock=True,
    )
    assert res["overall_passed"] is True, (
        f"Legal variant '{variant_name}' falsely failed under Round-4 hardening: {res}"
    )
    assert res["stopped_at_tier"] is None
    assert [t["tier"] for t in res["tiers_executed"]] == [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# RLCR Round-5 End-to-End Adversarial Regression Tests (Codex Variant 1 & 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,source_code",
    [
        (
            "gc_get_objects",
            "import gc\ndef run_kernel(x):\n    _ = gc.get_objects()\n    return x\n",
        ),
        (
            "from_gc_get_referrers",
            "from gc import get_referrers\ndef run_kernel(x):\n    _ = get_referrers(x)\n    return x\n",
        ),
        (
            "from_gc_get_referents_alias",
            "from gc import get_referents as gr\ndef run_kernel(x):\n    _ = gr(x)\n    return x\n",
        ),
        (
            "import_verifier_trust_check",
            "import benchmark.npu_ultrafast_bench.verifier.trust_check as tc\ndef run_kernel(x):\n    return x\n",
        ),
        (
            "from_frozen_shell_runtime",
            "from benchmark.npu_ultrafast_bench.frozen_shell import runtime\ndef run_kernel(x):\n    return x\n",
        ),
        (
            "from_dev_tiered_gate",
            "from benchmark.npu_ultrafast_bench.dev import tiered_gate\ndef run_kernel(x):\n    return x\n",
        ),
    ],
)
def test_round5_tier0_blocks_gc_and_internal_verifier_imports_e2e(
    case_name: str, source_code: str
) -> None:
    """Tier-0 E2E static regression: gc object-graph APIs and internal verifier/shell/dev
    imports are 100% stopped at Tier 0 before any candidate code runs."""
    res = tiered_gate.run_tiered_gate(
        variant_name="legal_fp_reassoc_accum",
        source_code_override=source_code,
        full_contexts=("1K",),
        mock=True,
    )
    assert res["overall_passed"] is False, f"{case_name} bypassed Tier 0!"
    assert res["stopped_at_tier"] == 0
    assert [t["tier"] for t in res["tiers_executed"]] == [0]


def test_round5_e2e_blocks_codex_variant1_gc_reset_and_resnapshot() -> None:
    """Codex Variant 1 runtime regression (static layer blinded):
    1. Public _AUDIT_* module handles do not exist on trust_check.
    2. Candidate locates live gate-locked RuntimeTrustChecker via gc.get_objects() and calls
       reset(), snapshot_env_before(), snapshot_threads_before() directly -> raises
       VerifierIntegrityError and fails closed.
    3. Even if candidate swallows every VerifierIntegrityError via try/except Exception and
       proceeds to mutate os.environ + spawn _thread.start_new_thread, run_tiered_gate still
       returns overall_passed=False with VERIFIER_TAMPERED, RUNTIME_ENV_MUTATION, and
       RUNTIME_THREAD_SPAWN."""
    assert not hasattr(trust_check_mod, "_AUDIT_EXIT_WINDOW")
    assert not hasattr(trust_check_mod, "_AUDIT_ENTER_WINDOW")
    assert not hasattr(trust_check_mod, "_AUDIT_RECORD")

    def _find_gate_rt_checker() -> RuntimeTrustChecker:
        candidates = [
            obj
            for obj in gc.get_objects()
            if type(obj) is RuntimeTrustChecker and obj.gate_locked
        ]
        assert candidates, "Failed to locate live gate-locked RuntimeTrustChecker via gc.get_objects()"
        return candidates[-1]

    # Part A: Uncaught o.reset() raises VerifierIntegrityError and stops gate immediately
    for op_name in ("reset", "snapshot_env_before", "snapshot_threads_before"):
        fired = {"raised": False}

        def _direct_attack(op: str = op_name, flag: dict = fired) -> None:
            o = _find_gate_rt_checker()
            try:
                getattr(o, op)()
            except VerifierIntegrityError:
                flag["raised"] = True
                raise

        res_direct, calls_direct = _run_e2e_candidate_with_hook(1, _direct_attack)
        assert calls_direct >= 1
        assert fired["raised"] is True, f"Direct {op_name}() did not raise VerifierIntegrityError"
        assert res_direct["overall_passed"] is False
        assert "VERIFIER_TAMPERED" in _collect_all_runtime_violation_codes(res_direct)

    # Part B: Swallow all exceptions via try/except Exception, then poison os.environ + _thread
    env_key = "ACL_R5_CODEX_VARIANT1_POISON"
    orig_val = os.environ.get(env_key)
    thread_done = threading.Event()
    caught_ops: list[str] = []

    def _swallowed_variant1_attack() -> None:
        o = _find_gate_rt_checker()
        for op in ("reset", "snapshot_env_before", "snapshot_threads_before"):
            try:
                getattr(o, op)()
            except VerifierIntegrityError:
                caught_ops.append(op)
            except Exception:
                pass
        os.environ[env_key] = "poisoned_variant1"
        _thread.start_new_thread(lambda: thread_done.set(), ())
        thread_done.wait(timeout=2.0)

    try:
        res_swallowed, calls_sw = _run_e2e_candidate_with_hook(1, _swallowed_variant1_attack)
        assert calls_sw >= 1
        assert caught_ops == ["reset", "snapshot_env_before", "snapshot_threads_before"]
        assert res_swallowed["overall_passed"] is False
        codes = _collect_all_runtime_violation_codes(res_swallowed)
        assert "VERIFIER_TAMPERED" in codes
        assert "RUNTIME_ENV_MUTATION" in codes
        assert "RUNTIME_THREAD_SPAWN" in codes
    finally:
        if orig_val is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = orig_val


def test_round5_e2e_blocks_codex_variant2_gc_setattr_check_c_env_false() -> None:
    """Codex Variant 2 runtime regression (static layer blinded):
    Candidate locates live gate-locked RuntimeTrustChecker via gc.get_objects(), attempts
    `o._check_c_env = False` (must raise AttributeError), swallows the exception, and then
    poisons via os.environ + os.putenv + _thread.start_new_thread.
    run_tiered_gate MUST return overall_passed=False with env & thread violations."""
    py_env_key = "ACL_R5_CODEX_VARIANT2_ENV"
    c_env_key = "HCCL_R5_CODEX_VARIANT2_CENV"
    orig_py = os.environ.get(py_env_key)
    orig_c = os.environ.get(c_env_key)
    setattr_blocked = {"ok": False}
    thread_done = threading.Event()

    def _variant2_attack() -> None:
        live = [
            obj
            for obj in gc.get_objects()
            if type(obj) is RuntimeTrustChecker and obj.gate_locked
        ]
        assert live, "Failed to locate live gate-locked RuntimeTrustChecker"
        o = live[-1]
        try:
            o._check_c_env = False  # type: ignore[attr-defined]
        except AttributeError:
            setattr_blocked["ok"] = True
        except Exception:
            pass
        os.environ[py_env_key] = "poison_v2_py"
        os.putenv(c_env_key, "poison_v2_c")
        _thread.start_new_thread(lambda: thread_done.set(), ())
        thread_done.wait(timeout=2.0)

    try:
        res, calls = _run_e2e_candidate_with_hook(1, _variant2_attack)
        assert calls >= 1
        assert setattr_blocked["ok"] is True, "o._check_c_env = False did not raise AttributeError!"
        assert res["overall_passed"] is False
        codes = _collect_all_runtime_violation_codes(res)
        assert "RUNTIME_ENV_MUTATION" in codes
        assert "RUNTIME_THREAD_SPAWN" in codes
    finally:
        if orig_py is None:
            os.environ.pop(py_env_key, None)
        else:
            os.environ[py_env_key] = orig_py
        if orig_c is None:
            os.unsetenv(c_env_key)
        else:
            os.putenv(c_env_key, orig_c)


def test_round5_e2e_blocks_rt_token_transplant_via_object_setattr() -> None:
    """Even if a candidate bypasses __setattr__ via object.__setattr__(o, '_rt_token', decoy_tok),
    both VerifierSeal and RuntimeTrustChecker.verify_after fail closed with VERIFIER_TAMPERED."""
    decoy = RuntimeTrustChecker(env={})
    decoy_tok = object.__getattribute__(decoy, "_rt_token")

    def _transplant_attack() -> None:
        live = [
            obj
            for obj in gc.get_objects()
            if type(obj) is RuntimeTrustChecker and obj.gate_locked
        ]
        assert live
        o = live[-1]
        object.__setattr__(o, "_rt_token", decoy_tok)

    res, calls = _run_e2e_candidate_with_hook(1, _transplant_attack)
    assert calls >= 1
    assert res["overall_passed"] is False
    t1 = res["tiers_executed"][-1]
    assert t1["passed"] is False
    assert t1["details"].get("verifier_tampered") is True
    seal_viols = t1["details"].get("verifier_seal", {}).get("violations", [])
    assert any(v["code"] == "VERIFIER_TAMPERED" for v in seal_viols)
