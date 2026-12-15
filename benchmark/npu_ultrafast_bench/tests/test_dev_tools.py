"""End-to-end tests for the 4-piece dev CLI toolkit:
resident_ab, tiered_gate, npu_queue, and msprof_sol.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from benchmark.npu_ultrafast_bench.dev import (
    msprof_sol,
    npu_queue,
    resident_ab,
    tiered_gate,
)
from benchmark.npu_ultrafast_bench.frozen_shell.blocks import BlockId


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
    assert data["world_size"] == 16
    assert data["weight_load_count"] == 1  # Zero weight reload
    assert len(data["comparisons"]) == 4  # 2 contexts x 2 variants
    for row in data["comparisons"]:
        assert row["abba_schedule"] == ["A", "B", "B", "A", "A", "B", "B", "A"]
        assert row["speedup"] > 1.0
        assert row["sol_lower_bound_ms"] > 1.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "Resident Decode ABBA Benchmark Report" in md_text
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
    assert d_pass["overall_passed"] is True
    assert d_pass["stopped_at_tier"] is None
    assert [t["tier"] for t in d_pass["tiers_executed"]] == [0, 1, 2, 3]
    assert set(d_pass["tiers_executed"][3]["details"]["contexts"].keys()) == {"1K", "8K", "32K", "128K"}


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
    assert summary["num_ops"] >= 15
    assert set(summary["block_breakdown"].keys()) == {b.value for b in BlockId}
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

    # SOL lower bound increases monotonically from 1K -> 8K -> 32K -> 128K
    sol_1k = msprof_sol.compute_a3_sol_lower_bound("1K").sol_lower_bound_ms
    sol_8k = msprof_sol.compute_a3_sol_lower_bound("8K").sol_lower_bound_ms
    sol_32k = msprof_sol.compute_a3_sol_lower_bound("32K").sol_lower_bound_ms
    sol_128k = msprof_sol.compute_a3_sol_lower_bound("128K").sol_lower_bound_ms
    assert 0.5 < sol_1k < sol_8k < sol_32k < sol_128k

    md = out_md.read_text(encoding="utf-8")
    assert "Atlas 800T A3 (16 Dies)" in md
    assert "AIC (Cube Compute)" in md
    assert "MTE2" in md and "MTE3" in md and "HCCL" in md
