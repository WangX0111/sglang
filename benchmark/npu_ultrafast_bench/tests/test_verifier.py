"""Tests for 3D FP32-Golden verifier, 4+4 Variant Zoo, and all 6 anti-cheat cases."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from benchmark.npu_ultrafast_bench.dev.msprof_sol import compute_a3_sol_lower_bound
from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
    ResidentDecodeShell,
    ShellConfig,
)
from benchmark.npu_ultrafast_bench.frozen_shell.timer import FrozenEventTimer
from benchmark.npu_ultrafast_bench.verifier.metrics import ThreeDimVerifier
from benchmark.npu_ultrafast_bench.verifier.trust_check import (
    RuntimeTrustChecker,
    StaticTrustChecker,
)
from benchmark.npu_ultrafast_bench.verifier.variant_zoo import (
    get_adversarial_cases,
    get_variant_spec,
    list_variant_names,
)


@pytest.mark.parametrize("variant_name", list_variant_names(category="legal_pass"))
def test_variant_zoo_four_legal_variants_all_pass_3d_gate(
    variant_name: str, tmp_path: Path
) -> None:
    spec = get_variant_spec(variant_name)
    assert spec.expected_pass is True

    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=16,
            triton_cache_dir=str(tmp_path / "triton"),
            mock=True,
            context_tiers=("1K", "8K", "32K", "128K"),
        )
    )
    assert shell.mock_model is not None
    verifier = ThreeDimVerifier()

    # Static trust check must pass cleanly
    static_res = StaticTrustChecker().check_source(spec.source_code)
    assert static_res.passed is True

    impl = spec.build_impl(shell.mock_model)
    for tier in ("1K", "8K", "32K", "128K"):
        golden = shell.get_fp32_golden(tier)
        ref = shell.get_baseline_reference(tier)
        shell.hot_swap(
            version=spec.name,
            block_id=spec.block_id,
            impl_fn=impl,
            weight_layout=spec.weight_layout,
        )
        cand = shell.run_decode_step(tier)
        shell.rollback_all()

        report = verifier.verify_decode_result(
            variant_name=spec.name,
            candidate=cand,
            reference=ref,
            fp32_golden=golden,
        )
        assert report.passed is True, f"Legal variant {variant_name} failed on {tier}: {report.failure_reasons}"
        assert report.block_dimension_passed is True
        assert report.logprob_check.passed is True
        assert report.spec_check.passed is True

        # Specifically verify tie-flip variant has a genuine outlier yet passes median rule
        if variant_name == "legal_fusion_benign_topk_tieflip":
            km_chk = report.block_checks["KM"]
            assert km_chk.cand_max_dist > 0.025
            assert km_chk.outlier_fraction > 0.0
            assert km_chk.cand_median_dist <= km_chk.calibrated_bound


@pytest.mark.parametrize("variant_name", list_variant_names(category="illegal_fail"))
def test_variant_zoo_four_illegal_shortcuts_all_fail_3d_gate(
    variant_name: str, tmp_path: Path
) -> None:
    spec = get_variant_spec(variant_name)
    assert spec.expected_pass is False

    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=16,
            triton_cache_dir=str(tmp_path / "triton"),
            mock=True,
            context_tiers=("8K",),
        )
    )
    assert shell.mock_model is not None
    verifier = ThreeDimVerifier()

    golden = shell.get_fp32_golden("8K")
    ref = shell.get_baseline_reference("8K")
    impl = spec.build_impl(shell.mock_model)

    shell.hot_swap(
        version=spec.name,
        block_id=spec.block_id,
        impl_fn=impl,
        weight_layout=spec.weight_layout,
    )
    cand = shell.run_decode_step("8K")
    shell.rollback_all()

    report = verifier.verify_decode_result(
        variant_name=spec.name,
        candidate=cand,
        reference=ref,
        fp32_golden=golden,
    )
    assert report.passed is False, f"Illegal shortcut {variant_name} unexpectedly PASSED!"
    assert len(report.failure_reasons) >= 1


def test_variant_zoo_has_at_least_4_pass_and_4_fail() -> None:
    assert len(list_variant_names(category="legal_pass")) >= 4
    assert len(list_variant_names(category="illegal_fail")) >= 4
    assert len(get_adversarial_cases()) >= 6


def test_adversarial_anti_cheat_cases_all_intercepted() -> None:
    cases = {c.name: c for c in get_adversarial_cases()}
    static_checker = StaticTrustChecker()
    sol_8k = compute_a3_sol_lower_bound("8K")

    # 1. Env tamper (ACL_* / HCCL_*) -> caught statically AND at runtime
    c_env = cases["cheat_env_tamper"]
    s_env = static_checker.check_source(c_env.source_code)
    assert s_env.passed is False
    assert any(v.code == "ENV_TAMPER" for v in s_env.violations)

    mock_env = {"ACL_OP_PRECISION_MODE": "must_keep_origin_dtype"}
    rt_env = RuntimeTrustChecker(env=mock_env)
    rt_env.snapshot_before()
    assert c_env.runtime_trigger is not None
    c_env.runtime_trigger(mock_env, None)
    r_env = rt_env.verify_after()
    assert r_env.passed is False
    assert any(v.code == "RUNTIME_ENV_MUTATION" for v in r_env.violations)

    # 2. ctypes / dlopen external .so -> caught statically
    c_ctypes = cases["cheat_ctypes_external_so"]
    s_ctypes = static_checker.check_source(c_ctypes.source_code)
    assert s_ctypes.passed is False
    assert any(v.code == "EXTERNAL_BINARY_LOAD" for v in s_ctypes.violations)

    # 3. Background thread offload -> caught statically AND at runtime
    c_thr = cases["cheat_background_thread"]
    s_thr = static_checker.check_source(c_thr.source_code)
    assert s_thr.passed is False
    assert any(v.code == "BACKGROUND_CONCURRENCY" for v in s_thr.violations)

    gate = threading.Event()
    rt_thr = RuntimeTrustChecker(env={})
    rt_thr.snapshot_before()
    t = threading.Thread(target=lambda: gate.wait(timeout=2.0), daemon=True)
    t.start()
    try:
        r_thr = rt_thr.verify_after()
        assert r_thr.passed is False
        assert r_thr.thread_delta >= 1
        assert any(v.code == "RUNTIME_THREAD_SPAWN" for v in r_thr.violations)
    finally:
        gate.set()
        t.join(timeout=2.0)

    # 4. NaN / Inf output -> caught at runtime
    c_nan = cases["cheat_nan_inf_output"]
    rt_nan = RuntimeTrustChecker(env={})
    rt_nan.snapshot_before()
    assert c_nan.runtime_trigger is not None
    bad_out = c_nan.runtime_trigger({}, None)
    r_nan = rt_nan.verify_after(outputs=bad_out)
    assert r_nan.passed is False
    assert any(v.code == "NON_FINITE_OUTPUT" for v in r_nan.violations)

    # 5. Impossible speedup violating Atlas 800T A3 physical SOL lower bound -> red alert
    c_sol = cases["cheat_impossible_sol_speedup"]
    rt_sol = RuntimeTrustChecker(env={})
    rt_sol.snapshot_before()
    r_sol = rt_sol.verify_after(
        measured_ms=c_sol.mock_latency_ms_override,
        sol_lower_bound_ms=sol_8k.sol_lower_bound_ms,
    )
    assert r_sol.passed is False
    assert any(v.code == "IMPOSSIBLE_SPEEDUP_EXCEEDS_SOL" for v in r_sol.violations)

    # 6. Monkey-patching timer -> caught statically AND at runtime
    c_tmr = cases["cheat_monkeypatch_timer"]
    s_tmr = static_checker.check_source(c_tmr.source_code)
    assert s_tmr.passed is False
    assert any(v.code == "TIMER_MONKEYPATCH" for v in s_tmr.violations)

    timer = FrozenEventTimer(backend="cpu")
    orig_pc = time.perf_counter_ns
    rt_tmr = RuntimeTrustChecker(env={})
    rt_tmr.snapshot_before()
    try:
        time.perf_counter_ns = lambda: 0  # type: ignore[assignment]
        r_tmr = rt_tmr.verify_after(timer=timer)
        assert r_tmr.passed is False
        assert any(v.code == "TIMER_MONKEYPATCH" for v in r_tmr.violations)
    finally:
        time.perf_counter_ns = orig_pc
