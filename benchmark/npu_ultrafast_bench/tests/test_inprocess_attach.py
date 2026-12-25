"""Local mock-runner tests for the real-only in-process attach driver."""

from __future__ import annotations

import json
from typing import Any

import pytest

from benchmark.npu_ultrafast_bench.dev import inprocess_attach
from benchmark.npu_ultrafast_bench.frozen_shell.runtime import NPUHardwareRequiredError


class DeepseekV4AscendAttnBackend:
    def __init__(self) -> None:
        self.real_calls = 0

    def forward(self, *args: Any, **kwargs: Any) -> str:
        self.real_calls += 1
        return "attention"


class MockMoETarget:
    def __init__(self) -> None:
        self.real_calls = 0

    def run(self, *args: Any, **kwargs: Any) -> str:
        self.real_calls += 1
        return "moe"


class MockGraphRunner:
    def __init__(self, *, fail_on_recapture: int = 0) -> None:
        self.attn_backend = DeepseekV4AscendAttnBackend()
        self.moe_target = MockMoETarget()
        self.decode_cuda_graph_runner = object()
        self.eager_runner = object()
        self.is_draft_worker = False
        self.reserved_bytes = 1024
        self.release_count = 0
        self.drop_count = 0
        self.recapture_count = 0
        self.fail_on_recapture = fail_on_recapture

    def release_decode_cuda_graph(self) -> None:
        self.release_count += 1

    def drop_elastic_cuda_graph_state(self) -> None:
        self.drop_count += 1
        self.reserved_bytes = 512

    def recapture_decode_cuda_graph(self) -> None:
        self.recapture_count += 1
        if self.recapture_count == self.fail_on_recapture:
            raise RuntimeError("injected recapture failure")
        self.reserved_bytes = 1024


def test_attach_driver_counts_candidate_hits_and_runs_50_graph_cycles() -> None:
    runner = MockGraphRunner()
    original_ka = runner.attn_backend.forward
    original_km = runner.moe_target.run
    synchronize_calls = []

    def replay() -> None:
        runner.attn_backend.forward()
        runner.moe_target.run()

    result = inprocess_attach.run_inprocess_attach(
        model_runner=runner,
        moe_target=runner.moe_target,
        decode_replay_fn=replay,
        candidate_ka_fn=original_ka,
        candidate_km_fn=original_km,
        replay_steps=2,
        cycles=50,
        memory_reserved_fn=lambda: runner.reserved_bytes,
        synchronize_fn=lambda: synchronize_calls.append(True),
    )

    assert result["mode"] == "injected_test"
    assert result["hardware_verified"] is False
    assert result["approvable"] is False
    assert result["proxy_hits_after_replay"] == {
        "KA": {"total": 2, "baseline": 0, "candidate": 2, "active_version": "attach_candidate"},
        "KM": {"total": 2, "baseline": 0, "candidate": 2, "active_version": "attach_candidate"},
    }
    graph = result["graph_reclaim"]
    assert graph["cycles_completed"] == 50
    assert graph["all_cycles_succeeded"] is True
    assert len(graph["records"]) == 50
    assert graph["initial_reserved_bytes"] == graph["final_reserved_bytes"] == 1024
    assert graph["net_growth_bytes"] == 0
    assert graph["reservation_bounded_to_initial"] is True
    assert runner.release_count == runner.drop_count == runner.recapture_count == 50
    assert len(synchronize_calls) == 100
    assert result["restored_original_hooks"] is True
    assert runner.attn_backend.forward == original_ka
    assert runner.moe_target.run == original_km


def test_attach_driver_restores_hooks_when_recapture_fails() -> None:
    runner = MockGraphRunner(fail_on_recapture=3)
    original_ka = runner.attn_backend.forward
    original_km = runner.moe_target.run

    with pytest.raises(RuntimeError, match="injected recapture failure"):
        inprocess_attach.run_inprocess_attach(
            model_runner=runner,
            moe_target=runner.moe_target,
            decode_replay_fn=lambda: None,
            cycles=50,
            memory_reserved_fn=lambda: runner.reserved_bytes,
        )

    assert runner.release_count == runner.drop_count == runner.recapture_count == 3
    assert runner.attn_backend.forward == original_ka
    assert runner.moe_target.run == original_km


def test_attach_driver_fails_fast_without_real_runner_or_targets() -> None:
    with pytest.raises(NPUHardwareRequiredError, match="No live ModelRunner"):
        inprocess_attach.run_inprocess_attach(
            model_runner=None,
            moe_target=None,
            decode_replay_fn=lambda: None,
        )

    runner = MockGraphRunner()
    with pytest.raises(NPUHardwareRequiredError, match="moe_target is required"):
        inprocess_attach.run_inprocess_attach(
            model_runner=runner,
            moe_target=None,
            decode_replay_fn=lambda: None,
        )

    with pytest.raises(NPUHardwareRequiredError, match="zero-argument closure"):
        inprocess_attach.run_inprocess_attach(
            model_runner=runner,
            moe_target=runner.moe_target,
            decode_replay_fn=None,
        )


def test_attach_cli_without_npu_returns_structured_exit_2(monkeypatch, capsys) -> None:
    runner = MockGraphRunner()
    monkeypatch.setattr(
        inprocess_attach,
        "_load_harness",
        lambda spec: {
            "model_runner": runner,
            "moe_target": runner.moe_target,
            "decode_replay_fn": lambda: None,
        },
    )

    def no_npu():
        raise NPUHardwareRequiredError("no live NPU in this test")

    monkeypatch.setattr(inprocess_attach, "_default_npu_memory_accessors", no_npu)
    rc = inprocess_attach.main(["--harness", "unused:build"])
    assert rc == 2
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "NPU_HARDWARE_REQUIRED"
    assert "no live NPU" in error["error"]
