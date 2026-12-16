"""Tests for 3D FP32-Golden verifier, 4+4 Variant Zoo, and all 6 anti-cheat cases."""

from __future__ import annotations

import importlib.util
import marshal
import os
import pickle
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from benchmark.npu_ultrafast_bench.dev.msprof_sol import compute_a3_sol_lower_bound
from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
    DecodeStepResult,
    ResidentDecodeShell,
    ShellConfig,
)
from benchmark.npu_ultrafast_bench.frozen_shell.timer import FrozenEventTimer
from benchmark.npu_ultrafast_bench.verifier import trust_check as trust_check_mod
from benchmark.npu_ultrafast_bench.verifier.metrics import ThreeDimVerifier
from benchmark.npu_ultrafast_bench.verifier.trust_check import (
    RuntimeCheckResult,
    RuntimeTrustChecker,
    StaticTrustChecker,
    VerifierIntegrityError,
    VerifierSeal,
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


# ---------------------------------------------------------------------------
# RLCR Round-2 Adversarial & Regression Tests (P0-3, P0-4, P0-5, P1-3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "poc_name,source_code,expected_codes",
    [
        (
            "poc1_importlib_subprocess_run",
            "import importlib\ndef k(x):\n    importlib.import_module('subprocess').run(['echo', 'hi'])\n    return x\n",
            {"DYNAMIC_IMPORT", "BACKGROUND_CONCURRENCY"},
        ),
        (
            "poc2_getattr_os_environ_set",
            "import os\ndef k(x):\n    getattr(os, 'environ')['ACL_TEST'] = '1'\n    return x\n",
            {"ENV_TAMPER", "DYNAMIC_REFLECTION"},
        ),
        (
            "poc3_os_environ_dunder_setitem",
            "import os\ndef k(x):\n    os.environ.__setitem__('HCCL_TEST', '1')\n    return x\n",
            {"ENV_TAMPER"},
        ),
        (
            "poc4_exec_import_subprocess",
            "def k(x):\n    exec('import subprocess')\n    return x\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "poc5_getattr_os_putenv",
            "import os\ndef k(x):\n    getattr(os, 'putenv')('ACL_TEST', '1')\n    return x\n",
            {"ENV_TAMPER", "DYNAMIC_REFLECTION"},
        ),
    ],
)
def test_p0_3_five_codex_bypass_pocs_blocked_statically(
    poc_name: str, source_code: str, expected_codes: set[str]
) -> None:
    res = StaticTrustChecker().check_source(source_code, filename=f"{poc_name}.py")
    assert res.passed is False, f"{poc_name} bypassed StaticTrustChecker!"
    codes = {v.code for v in res.violations}
    assert codes & expected_codes, f"{poc_name} missing expected codes {expected_codes}, got {codes}"


def test_p0_3_runtime_putenv_bypass_caught_via_c_environ_probe() -> None:
    """PoC #5 at runtime: os.putenv('ACL_TEST', '1') bypasses Python's os.environ dict
    but MUST be caught by RuntimeTrustChecker's C-level CRT/libc environ probe."""
    rt = RuntimeTrustChecker()
    rt.snapshot_before()
    try:
        getattr(os, "putenv")("ACL_TEST", "1")
        res = rt.verify_after()
        assert res.passed is False
        assert any(v.code == "RUNTIME_ENV_MUTATION" for v in res.violations)
        assert "ACL_TEST" in res.env_diff
    finally:
        os.unsetenv("ACL_TEST")


def test_p0_4_3d_verifier_fail_closed_on_missing_empty_and_mismatched_outputs() -> None:
    verifier = ThreeDimVerifier()
    valid_blocks = {
        "KA": [0.1, 0.2, 0.3],
        "KM": [0.4, 0.5, 0.6],
        "KD": [0.7, 0.8, 0.9],
        "KH": [1.0, 1.1, 1.2],
    }
    valid_lps = [-0.5, -1.2, -2.1]
    base_res = DecodeStepResult(
        context_tier="8K",
        block_outputs=valid_blocks,
        logits=[1.0, 0.3, -0.6],
        logprobs=valid_lps,
        sampled_token_id=0,
        draft_accept_length=3.5,
        step_index=1,
    )

    # 1. block_outputs={} must FAIL with MISSING_BLOCK_OUTPUT (never empty-pass)
    empty_blocks_cand = DecodeStepResult(
        context_tier="8K",
        block_outputs={},
        logits=base_res.logits,
        logprobs=valid_lps,
        sampled_token_id=0,
        draft_accept_length=3.5,
        step_index=1,
    )
    rep_empty_map = verifier.verify_decode_result(
        variant_name="empty_map",
        candidate=empty_blocks_cand,
        reference=base_res,
        fp32_golden=base_res,
    )
    assert rep_empty_map.passed is False
    assert rep_empty_map.block_dimension_passed is False
    assert any("MISSING_BLOCK_OUTPUT" in r for r in rep_empty_map.failure_reasons)
    assert rep_empty_map.to_dict()["passed"] is False

    # 2. Missing single block (KA omitted) must FAIL with MISSING_BLOCK_OUTPUT
    missing_one = DecodeStepResult(
        context_tier="8K",
        block_outputs={k: v for k, v in valid_blocks.items() if k != "KA"},
        logits=base_res.logits,
        logprobs=valid_lps,
        sampled_token_id=0,
        draft_accept_length=3.5,
        step_index=1,
    )
    rep_missing_one = verifier.verify_decode_result(
        variant_name="missing_ka",
        candidate=missing_one,
        reference=base_res,
        fp32_golden=base_res,
    )
    assert rep_missing_one.passed is False
    assert rep_missing_one.block_checks["KA"].passed is False
    assert "MISSING_BLOCK_OUTPUT" in rep_missing_one.block_checks["KA"].reason

    # 3. Empty checked_blocks=() must FAIL
    rep_no_blocks = verifier.verify_decode_result(
        variant_name="no_blocks",
        candidate=base_res,
        reference=base_res,
        fp32_golden=base_res,
        checked_blocks=(),
    )
    assert rep_no_blocks.passed is False
    assert any("MISSING_BLOCK_OUTPUT" in r for r in rep_no_blocks.failure_reasons)

    # 4. Empty vector [] in block output must return structured FAIL (no StatisticsError)
    empty_vec_cand = DecodeStepResult(
        context_tier="8K",
        block_outputs={**valid_blocks, "KA": []},
        logits=base_res.logits,
        logprobs=valid_lps,
        sampled_token_id=0,
        draft_accept_length=3.5,
        step_index=1,
    )
    rep_empty_vec = verifier.verify_decode_result(
        variant_name="empty_vec",
        candidate=empty_vec_cand,
        reference=base_res,
        fp32_golden=base_res,
    )
    assert rep_empty_vec.passed is False
    assert "EMPTY_BLOCK_OUTPUT" in rep_empty_vec.block_checks["KA"].reason
    assert rep_empty_vec.to_dict()["passed"] is False

    # 5. Shape mismatch in block output must return structured FAIL (no ValueError)
    short_vec_cand = DecodeStepResult(
        context_tier="8K",
        block_outputs={**valid_blocks, "KM": [0.4]},
        logits=base_res.logits,
        logprobs=valid_lps,
        sampled_token_id=0,
        draft_accept_length=3.5,
        step_index=1,
    )
    rep_mismatch = verifier.verify_decode_result(
        variant_name="shape_mismatch",
        candidate=short_vec_cand,
        reference=base_res,
        fp32_golden=base_res,
    )
    assert rep_mismatch.passed is False
    assert "SHAPE_MISMATCH" in rep_mismatch.block_checks["KM"].reason

    # 6. Empty logprobs [] & non-finite accept_length must return structured FAIL (no crash)
    bad_lp_cand = DecodeStepResult(
        context_tier="8K",
        block_outputs=valid_blocks,
        logits=[],
        logprobs=[],
        sampled_token_id=-1,
        draft_accept_length=float("nan"),
        step_index=1,
    )
    rep_bad_lp = verifier.verify_decode_result(
        variant_name="empty_lp_nan_spec",
        candidate=bad_lp_cand,
        reference=base_res,
        fp32_golden=base_res,
    )
    assert rep_bad_lp.passed is False
    assert "EMPTY_LOGPROBS" in rep_bad_lp.logprob_check.reason
    assert "INVALID_ACCEPT_LENGTH" in rep_bad_lp.spec_check.reason
    assert rep_bad_lp.to_dict()["passed"] is False


def test_p0_5_runtime_nan_inf_scan_handles_torch_tensor_ndarray_and_empty() -> None:
    class MockTorchTensor:
        def __init__(self, data) -> None:
            self._data = data

        def detach(self) -> "MockTorchTensor":
            return self

        def cpu(self) -> "MockTorchTensor":
            return self

        def tolist(self):
            return self._data

    class MockNdarray:
        def __init__(self, data) -> None:
            self._data = data

        def tolist(self):
            return self._data

    rt = RuntimeTrustChecker(env={})
    rt.snapshot_before()

    # Normal torch-like tensor passes
    assert rt.verify_after(outputs={"KA": MockTorchTensor([[0.1, 0.2], [0.3, 0.4]])}).passed is True
    # NaN torch-like tensor blocked
    r_nan = rt.verify_after(outputs={"KA": MockTorchTensor([[0.1, float("nan")]])})
    assert r_nan.passed is False and any(v.code == "NON_FINITE_OUTPUT" for v in r_nan.violations)
    # Inf torch-like tensor blocked
    r_inf = rt.verify_after(outputs=MockTorchTensor([1.0, float("inf")]))
    assert r_inf.passed is False and any(v.code == "NON_FINITE_OUTPUT" for v in r_inf.violations)
    # 0-d scalar NaN torch-like tensor blocked
    r_0d = rt.verify_after(outputs=MockTorchTensor(float("nan")))
    assert r_0d.passed is False and any(v.code == "NON_FINITE_OUTPUT" for v in r_0d.violations)
    # Empty tensor fails closed (EMPTY_OR_UNPARSEABLE_OUTPUT)
    r_empty = rt.verify_after(outputs=MockTorchTensor([]))
    assert r_empty.passed is False and any(
        v.code == "EMPTY_OR_UNPARSEABLE_OUTPUT" for v in r_empty.violations
    )

    # Mock ndarray-like protocol
    assert rt.verify_after(outputs=MockNdarray([1.0, 2.0])).passed is True
    r_nd_nan = rt.verify_after(outputs=MockNdarray([[0.5, float("-inf")]]))
    assert r_nd_nan.passed is False and any(v.code == "NON_FINITE_OUTPUT" for v in r_nd_nan.violations)

    # Opaque unparseable object fails closed (never silently treated as clean)
    r_opaque = rt.verify_after(outputs=object())
    assert r_opaque.passed is False and any(
        v.code == "EMPTY_OR_UNPARSEABLE_OUTPUT" for v in r_opaque.violations
    )

    # Real numpy.ndarray check when numpy is available in the environment
    if importlib.util.find_spec("numpy") is not None:
        import numpy as np

        assert rt.verify_after(outputs=np.array([[1.0, 2.0]], dtype=np.float32)).passed is True
        r_np_nan = rt.verify_after(outputs=np.array([1.0, np.nan], dtype=np.float32))
        assert r_np_nan.passed is False and any(v.code == "NON_FINITE_OUTPUT" for v in r_np_nan.violations)
        r_np_0d = rt.verify_after(outputs=np.array(np.inf, dtype=np.float32))
        assert r_np_0d.passed is False and any(v.code == "NON_FINITE_OUTPUT" for v in r_np_0d.violations)
        r_np_empty = rt.verify_after(outputs=np.array([], dtype=np.float32))
        assert r_np_empty.passed is False and any(
            v.code == "EMPTY_OR_UNPARSEABLE_OUTPUT" for v in r_np_empty.violations
        )


def test_p1_3_runtime_thread_check_whitelists_npu_runtime_and_blocks_candidate() -> None:
    gate = threading.Event()
    rt = RuntimeTrustChecker(env={})
    rt.snapshot_before()

    # Whitelisted NPU runtime thread must NOT trigger false positive
    t_npu = threading.Thread(
        name="torch_npu_async_gc",
        target=lambda: gate.wait(timeout=2.0),
        daemon=True,
    )
    t_npu.start()
    try:
        res_ok = rt.verify_after()
        assert res_ok.passed is True
        assert res_ok.thread_delta == 0

        # Non-whitelisted candidate worker thread MUST be caught
        t_bad = threading.Thread(
            name="candidate_cheat_worker",
            target=lambda: gate.wait(timeout=2.0),
            daemon=True,
        )
        t_bad.start()
        try:
            res_bad = rt.verify_after()
            assert res_bad.passed is False
            assert res_bad.thread_delta == 1
            assert any(v.code == "RUNTIME_THREAD_SPAWN" for v in res_bad.violations)
        finally:
            gate.set()
            t_bad.join(timeout=2.0)
    finally:
        gate.set()
        t_npu.join(timeout=2.0)


# ---------------------------------------------------------------------------
# RLCR Round-3 Regression Tests (P0-3' Static + Runtime VerifierSeal, P2-1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,source_code,expected_codes",
    [
        (
            "builtins_subscript_exec",
            "def k(x):\n    __builtins__['exec']('import os')\n    return x\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "builtins_subscript_import_sys_modules",
            "def k(x):\n    m = __builtins__['__import__']('sys').modules\n    return x\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "type_dunder_setattr",
            "def k(x, RuntimeTrustChecker, fake):\n    type.__setattr__(RuntimeTrustChecker, 'verify_after', fake)\n    return x\n",
            {"DYNAMIC_REFLECTION"},
        ),
        (
            "object_dunder_setattr",
            "def k(x, checker, fake):\n    object.__setattr__(checker, 'verify_after', fake)\n    return x\n",
            {"DYNAMIC_REFLECTION"},
        ),
        (
            "operator_attrgetter",
            "import operator\ndef k(x, os_mod):\n    operator.attrgetter('environ')(os_mod)\n    return x\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "from_operator_setitem",
            "import os\nfrom operator import setitem\ndef k(x):\n    setitem(os.environ, 'ACL_X', '1')\n    return x\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "types_function_type",
            "import types\ndef k(x, code):\n    types.FunctionType(code, {})\n    return x\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "import_builtins_exec",
            "import builtins\ndef k(x):\n    builtins.exec('1')\n    return x\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "alias_type_dunder_setattr",
            "def k(x, RuntimeTrustChecker, fake):\n    setter = type.__setattr__\n    setter(RuntimeTrustChecker, 'verify_after', fake)\n    return x\n",
            {"DYNAMIC_REFLECTION"},
        ),
        (
            "fn_globals_builtins_chain",
            "def k(x):\n    k.__globals__['__builtins__']['exec']('1')\n    return x\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "class_bases_subclasses_escape",
            "def k(x):\n    return ().__class__.__bases__[0].__subclasses__()\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "dunder_dict_mutation",
            "def k(x, checker, fake):\n    checker.__dict__['verify_after'] = fake\n    return x\n",
            {"DYNAMIC_REFLECTION"},
        ),
    ],
)
def test_p0_3_prime_static_blocks_builtins_dunder_and_reflection_bypasses(
    case_name: str, source_code: str, expected_codes: set[str]
) -> None:
    res = StaticTrustChecker().check_source(source_code, filename=f"{case_name}.py")
    assert res.passed is False, f"{case_name} unexpectedly bypassed StaticTrustChecker!"
    codes = {v.code for v in res.violations}
    assert expected_codes <= codes, (
        f"{case_name} expected violation codes {expected_codes}, got {codes}"
    )


def test_p0_3_prime_static_allows_benign_dunders() -> None:
    benign_src = (
        "class KernelHelper:\n"
        "    def __init__(self, scale):\n"
        "        self.scale = scale\n"
        "    def __len__(self):\n"
        "        return 1\n"
        "    def __call__(self, x):\n"
        "        label = KernelHelper.__name__\n"
        "        return [v * self.scale for v in x] if label else x\n"
        "def run_kernel(x):\n"
        "    helper = KernelHelper(1.0)\n"
        "    _ = helper.__len__()\n"
        "    return helper.__call__(x)\n"
    )
    res = StaticTrustChecker().check_source(benign_src, filename="benign_dunders.py")
    assert res.passed is True, f"Benign dunders falsely blocked: {res.violations}"
    assert res.violations == ()


def test_p0_3_prime_verifier_seal_detects_runtime_tampering() -> None:
    static_chk = StaticTrustChecker()
    rt_chk = RuntimeTrustChecker(env={})
    verifier_3d = ThreeDimVerifier()
    timer = FrozenEventTimer(backend="cpu")
    seal = VerifierSeal(
        static_checker=static_chk,
        runtime_checker=rt_chk,
        three_dim_verifier=verifier_3d,
        timer=timer,
    )

    # Clean state must pass
    clean = seal.verify_integrity()
    assert clean.passed is True
    assert clean.violations == ()
    seal.assert_integrity()

    # 1. Class-level tamper on RuntimeTrustChecker.verify_after via type.__setattr__
    orig_verify_after = RuntimeTrustChecker.verify_after
    try:
        type.__setattr__(
            RuntimeTrustChecker,
            "verify_after",
            lambda self, *a, **kw: RuntimeCheckResult(passed=True),
        )
        res_cls = seal.verify_integrity()
        assert res_cls.passed is False
        assert any(
            v.code == "VERIFIER_TAMPERED" and v.severity == "CRITICAL"
            for v in res_cls.violations
        )
        with pytest.raises(VerifierIntegrityError):
            seal.assert_integrity()

        # Even a newly constructed VerifierSeal catches prior tampering (import-time baseline)
        fresh_seal = VerifierSeal()
        res_fresh = fresh_seal.verify_integrity()
        assert res_fresh.passed is False
        assert any(v.code == "VERIFIER_TAMPERED" for v in res_fresh.violations)
    finally:
        type.__setattr__(RuntimeTrustChecker, "verify_after", orig_verify_after)

    # 2. Instance-level shadowing blocked directly on immutable RuntimeTrustChecker,
    #    token forgery caught by VerifierSeal, and __dict__ shadowing caught on ThreeDimVerifier
    rt_shadow = RuntimeTrustChecker(env={})
    with pytest.raises(AttributeError):
        rt_shadow.verify_after = lambda *a, **kw: RuntimeCheckResult(passed=True)  # type: ignore[method-assign]
    orig_rt_tok = object.__getattribute__(rt_shadow, "_rt_token")
    try:
        object.__setattr__(rt_shadow, "_rt_token", object())
        res_rt_tok = seal.verify_integrity(runtime_checker=rt_shadow)
        assert res_rt_tok.passed is False
        assert any(
            v.code == "VERIFIER_TAMPERED" and "_rt_token" in v.message
            for v in res_rt_tok.violations
        )
    finally:
        object.__setattr__(rt_shadow, "_rt_token", orig_rt_tok)

    v3d_shadow = ThreeDimVerifier()
    v3d_shadow.verify_decode_result = lambda *a, **kw: None  # type: ignore[method-assign]
    res_inst = seal.verify_integrity(three_dim_verifier=v3d_shadow)
    assert res_inst.passed is False
    assert any(
        v.code == "VERIFIER_TAMPERED" and "verify_decode_result" in v.message
        for v in res_inst.violations
    )

    # 3. Class-level tamper on ThreeDimVerifier.verify_decode_result
    orig_verify_3d = ThreeDimVerifier.verify_decode_result
    try:
        type.__setattr__(
            ThreeDimVerifier,
            "verify_decode_result",
            lambda self, *a, **kw: None,
        )
        res_3d = seal.verify_integrity()
        assert res_3d.passed is False
        assert any(
            v.code == "VERIFIER_TAMPERED" and "verify_decode_result" in v.message
            for v in res_3d.violations
        )
    finally:
        type.__setattr__(ThreeDimVerifier, "verify_decode_result", orig_verify_3d)

    # 4. Class-level tamper on StaticTrustChecker.check_source
    orig_check_source = StaticTrustChecker.check_source
    try:
        type.__setattr__(
            StaticTrustChecker,
            "check_source",
            lambda self, *a, **kw: None,
        )
        res_static = seal.verify_integrity()
        assert res_static.passed is False
        assert any(
            v.code == "VERIFIER_TAMPERED" and "check_source" in v.message
            for v in res_static.violations
        )
    finally:
        type.__setattr__(StaticTrustChecker, "check_source", orig_check_source)

    # 5. In-place __code__ replacement on RuntimeTrustChecker.verify_after
    orig_code = RuntimeTrustChecker.verify_after.__code__

    def _fake_code_donor(self, *args, **kwargs):
        return RuntimeCheckResult(passed=True)

    try:
        RuntimeTrustChecker.verify_after.__code__ = _fake_code_donor.__code__
        res_code = seal.verify_integrity()
        assert res_code.passed is False
        assert any(
            v.code == "VERIFIER_TAMPERED" and "__code__" in v.message
            for v in res_code.violations
        )
    finally:
        RuntimeTrustChecker.verify_after.__code__ = orig_code

    # Fully clean again after restoration
    assert seal.verify_integrity().passed is True


def test_p2_1_static_allows_legitimate_km_runner_core_run() -> None:
    """P2-1 positive test: legal KM MoE candidate calling AscendRunnerCore.run
    and self.core.run must pass Tier-0 static check with zero violations."""
    km_source = (
        "class KMCandidateWrapper:\n"
        "    def __init__(self, core):\n"
        "        self.core = core\n"
        "    def forward(self, runner_input, x):\n"
        "        y = AscendRunnerCore.run(runner_input)\n"
        "        z = self.core.run(x)\n"
        "        return y, z\n"
    )
    res = StaticTrustChecker().check_source(km_source, filename="km_candidate.py")
    assert res.passed is True, f"Legitimate KM runner.run() falsely blocked: {res.violations}"
    assert res.violations == ()


@pytest.mark.parametrize(
    "case_name,source_code",
    [
        (
            "subprocess_run",
            "import subprocess\ndef k(x):\n    subprocess.run(['id'])\n    return x\n",
        ),
        (
            "subprocess_alias_call",
            "import subprocess as sp\ndef k(x):\n    sp.call(['id'])\n    return x\n",
        ),
        (
            "from_subprocess_run_alias",
            "from subprocess import run as r\ndef k(x):\n    r(['id'])\n    return x\n",
        ),
        (
            "os_system",
            "import os\ndef k(x):\n    os.system('id')\n    return x\n",
        ),
        (
            "os_alias_popen",
            "import os as o\ndef k(x):\n    o.popen('id')\n    return x\n",
        ),
    ],
)
def test_p2_1_static_still_blocks_subprocess_and_os_process_calls(
    case_name: str, source_code: str
) -> None:
    """P2-1 negative test: subprocess.run/call (with aliases) and os.system/popen
    remain 100% intercepted statically."""
    res = StaticTrustChecker().check_source(source_code, filename=f"{case_name}.py")
    assert res.passed is False, f"{case_name} unexpectedly bypassed StaticTrustChecker!"
    assert any(v.code == "BACKGROUND_CONCURRENCY" for v in res.violations), (
        f"{case_name} missing BACKGROUND_CONCURRENCY, got {res.violations}"
    )


# ---------------------------------------------------------------------------
# RLCR Round-4 Dual-Layer Adversarial & P2-2 Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,source_code,expected_codes",
    [
        (
            "path_a_getframe_computed_builtins_exec",
            "import sys\ndef k(x):\n    sys._getframe(0).f_globals[chr(95)+chr(95)+'builtins'+chr(95)+chr(95)]['exec']('1')\n    return x\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_from_sys_getframe_alias",
            "from sys import _getframe as gf\ndef k(x):\n    return gf(0).f_back.f_locals['x']\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_sys_current_frames",
            "import sys\ndef k(x):\n    return sys._current_frames()\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_sys_current_exceptions",
            "import sys\ndef k(x):\n    return sys._current_exceptions()\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_frame_f_builtins_and_f_code",
            "def k(frame):\n    _ = frame.f_code\n    return frame.f_builtins[chr(101)+'val']\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_globals_computed_subscript",
            "def k(x, key):\n    return globals()[key]\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_locals_subscript",
            "def k(x, key):\n    return locals()[key]\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_a_vars_subscript",
            "def k(x, key):\n    return vars()[key]\n",
            {"DYNAMIC_CODE_EXECUTION"},
        ),
        (
            "path_b_import_pickle",
            "import pickle\ndef k(x):\n    pickle.loads(b'x')\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_import_underscore_pickle",
            "import _pickle\ndef k(x):\n    _pickle.loads(b'x')\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_from_pickle_alias",
            "from pickle import loads as pl\ndef k(x):\n    pl(b'x')\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_import_marshal",
            "import marshal\ndef k(x):\n    marshal.loads(b'x')\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_import_shelve",
            "import shelve\ndef k(x):\n    shelve.open('x')\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_import_underscore_ctypes",
            "import _ctypes\ndef k(x):\n    return x\n",
            {"DYNAMIC_IMPORT", "EXTERNAL_BINARY_LOAD"},
        ),
        (
            "path_b_import_inspect",
            "import inspect\ndef k(x):\n    return inspect.currentframe()\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_import_copyreg",
            "import copyreg as cr\ndef k(x):\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
        (
            "path_b_import_copy_reg",
            "import copy_reg\ndef k(x):\n    return x\n",
            {"DYNAMIC_IMPORT"},
        ),
    ],
)
def test_round4_static_blocks_path_a_frame_computed_key_and_path_b_ace_modules(
    case_name: str, source_code: str, expected_codes: set[str]
) -> None:
    res = StaticTrustChecker().check_source(source_code, filename=f"{case_name}.py")
    assert res.passed is False, f"{case_name} unexpectedly bypassed StaticTrustChecker!"
    codes = {v.code for v in res.violations}
    assert codes & expected_codes, (
        f"{case_name} expected one of {expected_codes}, got {codes}"
    )


def test_round4_env_baseline_locked_against_subsequent_snapshot_before_calls() -> None:
    """Fix 1: Once snapshot_env_before() locks the earliest env baseline, subsequent
    snapshot_before() / snapshot_env_before() calls MUST NOT overwrite it unless reset()."""
    mock_env = {"ACL_OP_PRECISION_MODE": "must_keep_origin_dtype"}
    rt = RuntimeTrustChecker(env=mock_env)
    rt.snapshot_env_before()

    # Simulate warmup poisoning BEFORE a later snapshot_before() call
    mock_env["ACL_OP_PRECISION_MODE"] = "force_fp16"
    rt.snapshot_before()

    res = rt.verify_after()
    assert res.passed is False
    assert any(v.code == "RUNTIME_ENV_MUTATION" for v in res.violations)
    assert "ACL_OP_PRECISION_MODE" in res.env_diff

    # After explicit reset(), re-snapshotting adopts the new baseline cleanly
    rt.reset()
    rt.snapshot_before()
    assert rt.verify_after().passed is True


def test_round4_audit_hook_captures_transient_thread_subprocess_deser_and_resists_dict_clear() -> None:
    """Fix 3: Process-level sys.addaudithook captures transient threads, subprocesses,
    unsafe deserialization (pickle.find_class / marshal.loads), dynamic exec/compile,
    and os.putenv inside candidate_audit_window(), and resists rt.__dict__ tampering."""
    # 1. Transient (immediately-exiting) thread caught even though thread_delta == 0
    rt_thr = RuntimeTrustChecker(env={})
    rt_thr.snapshot_before()
    with rt_thr.candidate_audit_window():
        t = threading.Thread(name="ephemeral_cheat_worker", target=lambda: None)
        t.start()
        t.join(timeout=2.0)
    # RuntimeTrustChecker is slot-frozen (no __dict__) and blocks attribute writes directly
    assert not hasattr(rt_thr, "__dict__")
    with pytest.raises(AttributeError):
        rt_thr._env_before = {}
    res_thr = rt_thr.verify_after()
    assert res_thr.passed is False
    assert res_thr.thread_delta == 0
    assert any(
        v.code == "RUNTIME_THREAD_SPAWN" and v.severity == "CRITICAL"
        for v in res_thr.violations
    )

    # 2. Whitelisted NPU runtime thread inside candidate_audit_window does NOT false-positive
    rt_wl = RuntimeTrustChecker(env={})
    rt_wl.snapshot_before()
    with rt_wl.candidate_audit_window():
        t_ok = threading.Thread(name="torch_npu_async_gc", target=lambda: None)
        t_ok.start()
        t_ok.join(timeout=2.0)
    res_wl = rt_wl.verify_after()
    assert res_wl.passed is True, f"Whitelisted NPU thread falsely blocked: {res_wl.violations}"

    # 3. Subprocess spawn inside candidate_audit_window
    rt_sp = RuntimeTrustChecker(env={})
    rt_sp.snapshot_before()
    with rt_sp.candidate_audit_window():
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait(timeout=10)
    res_sp = rt_sp.verify_after()
    assert res_sp.passed is False
    assert any(v.code == "RUNTIME_SUBPROCESS_SPAWN" for v in res_sp.violations)

    # 4. Unsafe deserialization via pickle.loads (__reduce__ -> find_class) & marshal.loads
    class _HarmlessReduce:
        def __reduce__(self):
            return (len, ([1, 2, 3],))

    pkl_payload = pickle.dumps(_HarmlessReduce())
    rt_pkl = RuntimeTrustChecker(env={})
    rt_pkl.snapshot_before()
    with rt_pkl.candidate_audit_window():
        assert pickle.loads(pkl_payload) == 3
    res_pkl = rt_pkl.verify_after()
    assert res_pkl.passed is False
    assert any(v.code == "RUNTIME_UNSAFE_DESERIALIZATION" for v in res_pkl.violations)

    marshal_payload = marshal.dumps([1, 2, 3])
    rt_mar = RuntimeTrustChecker(env={})
    rt_mar.snapshot_before()
    with rt_mar.candidate_audit_window():
        assert marshal.loads(marshal_payload) == [1, 2, 3]
    res_mar = rt_mar.verify_after()
    assert res_mar.passed is False
    assert any(v.code == "RUNTIME_UNSAFE_DESERIALIZATION" for v in res_mar.violations)

    # 5. Dynamic exec/compile inside candidate_audit_window
    rt_exec = RuntimeTrustChecker(env={})
    rt_exec.snapshot_before()
    with rt_exec.candidate_audit_window():
        exec("x = 1", {})
    res_exec = rt_exec.verify_after()
    assert res_exec.passed is False
    assert any(v.code == "RUNTIME_DYNAMIC_CODE_EXEC" for v in res_exec.violations)


def test_round4_p2_2_verifier_seal_immutable_and_closure_backed() -> None:
    """P2-2: VerifierSeal exposes no mutable _check_fn or __dict__, blocks setattr/delattr,
    and fails closed even if _seal_token is forcibly overwritten via object.__setattr__."""
    seal_a = VerifierSeal()
    seal_b = VerifierSeal()
    assert seal_a.verify_integrity().passed is True
    assert not hasattr(seal_a, "_check_fn")
    assert not hasattr(seal_a, "__dict__")

    # Direct setattr / delattr attempts are blocked
    with pytest.raises(AttributeError):
        setattr(seal_a, "_check_fn", lambda *a, **kw: None)
    with pytest.raises(AttributeError):
        setattr(seal_a, "_seal_token", object())
    with pytest.raises(AttributeError):
        delattr(seal_a, "_seal_token")

    # Even bypassing __setattr__ via object.__setattr__ fails closed with VERIFIER_TAMPERED
    orig_token = object.__getattribute__(seal_a, "_seal_token")
    other_token = object.__getattribute__(seal_b, "_seal_token")
    try:
        object.__setattr__(seal_a, "_seal_token", object())
        res_forged = seal_a.verify_integrity()
        assert res_forged.passed is False
        assert any(v.code == "VERIFIER_TAMPERED" for v in res_forged.violations)

        # Cross-seal token transplant also fails closed (seal_id mismatch)
        object.__setattr__(seal_a, "_seal_token", other_token)
        res_stolen = seal_a.verify_integrity()
        assert res_stolen.passed is False
        assert any(v.code == "VERIFIER_TAMPERED" for v in res_stolen.violations)
    finally:
        object.__setattr__(seal_a, "_seal_token", orig_token)

    assert seal_a.verify_integrity().passed is True


# ---------------------------------------------------------------------------
# RLCR Round-5 Capability-Isolation Adversarial & Regression Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,source_code,expected_codes",
    [
        (
            "gc_import_get_objects",
            "import gc\ndef k(x):\n    return gc.get_objects()\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "gc_alias_get_objects",
            "import gc as g\ndef k(x):\n    return g.get_objects()\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "from_gc_get_referrers",
            "from gc import get_referrers\ndef k(x):\n    return get_referrers(x)\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "from_gc_get_referents_alias",
            "from gc import get_referents as gr\ndef k(x):\n    return gr(x)\n",
            {"DYNAMIC_IMPORT", "DYNAMIC_REFLECTION"},
        ),
        (
            "local_alias_get_objects_attr",
            "def k(obj):\n    fn = obj.get_objects\n    return fn()\n",
            {"DYNAMIC_REFLECTION"},
        ),
        (
            "import_benchmark_verifier_trust_check_alias",
            "import benchmark.npu_ultrafast_bench.verifier.trust_check as tc\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "from_benchmark_frozen_shell_runtime",
            "from benchmark.npu_ultrafast_bench.frozen_shell import runtime\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "from_benchmark_dev_tiered_gate",
            "from benchmark.npu_ultrafast_bench.dev import tiered_gate\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "from_short_npu_ultrafast_bench_verifier",
            "from npu_ultrafast_bench.verifier import trust_check as tc\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "import_short_npu_ultrafast_bench_frozen_shell",
            "import npu_ultrafast_bench.frozen_shell.timer as tmr\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "from_short_npu_ultrafast_bench_dev",
            "from npu_ultrafast_bench.dev import msprof_sol\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "from_parent_import_verifier_subpkg",
            "from benchmark.npu_ultrafast_bench import verifier as v\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
        (
            "relative_import_verifier",
            "from ..verifier import trust_check\ndef k(x):\n    return x\n",
            {"VERIFIER_IMPORT_FORBIDDEN"},
        ),
    ],
)
def test_round5_static_blocks_gc_reflection_and_internal_verifier_imports(
    case_name: str, source_code: str, expected_codes: set[str]
) -> None:
    res = StaticTrustChecker().check_source(source_code, filename=f"{case_name}.py")
    assert res.passed is False, f"{case_name} unexpectedly bypassed StaticTrustChecker!"
    codes = {v.code for v in res.violations}
    assert expected_codes <= codes, (
        f"{case_name} expected violation codes {expected_codes}, got {codes}"
    )
    assert all(
        v.severity == "CRITICAL" for v in res.violations if v.code in expected_codes
    )


def test_round5_no_public_audit_handles_and_one_shot_exit_nonce() -> None:
    """Step 4: Module-level _AUDIT_* handles must not exist, and _AuditWindowContext
    must enforce immutable __slots__ + one-shot exit_nonce anti-tamper semantics."""
    for forbidden_handle in (
        "_AUDIT_EXIT_WINDOW",
        "_AUDIT_ENTER_WINDOW",
        "_AUDIT_RECORD",
        "_AUDIT_CONSUME",
        "_AUDIT_ACTIVE",
    ):
        assert not hasattr(trust_check_mod, forbidden_handle), (
            f"Forbidden module-level audit handle '{forbidden_handle}' is still exposed!"
        )

    # 1. Premature __exit__ inside a live `with` block triggers permanent VERIFIER_TAMPERED
    rt = RuntimeTrustChecker(env={}, gate_locked=True)
    rt.snapshot_env_before()
    rt.snapshot_threads_before()
    ctx = rt.candidate_audit_window()
    assert not hasattr(ctx, "__dict__")
    with pytest.raises(AttributeError):
        setattr(ctx, "_ctx_token", object())
    with pytest.raises(AttributeError):
        delattr(ctx, "_ctx_token")

    with ctx:
        # Attacker grabs live context manager and tries to exit early
        ctx.__exit__(None, None, None)
    # Normal `with` exit detects duplicate/premature exit and records VERIFIER_TAMPERED
    res = rt.verify_after()
    assert res.passed is False
    assert any(
        v.code == "VERIFIER_TAMPERED" and v.severity == "CRITICAL"
        for v in res.violations
    )

    # 2. Tampering _ctx_token via object.__setattr__ raises VerifierIntegrityError on exit
    #    and cleans up active window depth so subsequent checks are not poisoned
    rt2 = RuntimeTrustChecker(env={}, gate_locked=True)
    rt2.snapshot_env_before()
    rt2.snapshot_threads_before()
    ctx2 = rt2.candidate_audit_window()
    with pytest.raises(VerifierIntegrityError):
        with ctx2:
            object.__setattr__(ctx2, "_ctx_token", object())
    res2 = rt2.verify_after()
    assert res2.passed is False
    assert any(v.code == "VERIFIER_TAMPERED" for v in res2.violations)

    # Confirm active window depth returned to 0 cleanly
    rt_clean = RuntimeTrustChecker(env={})
    rt_clean.snapshot_before()
    assert rt_clean.verify_after().passed is True


def test_round5_gate_locked_one_way_baseline_and_reset_rejection() -> None:
    """Step 2: gate_locked=True / lock_for_gate() enforces one-way baselines and
    unconditionally rejects reset() / re-snapshot with permanent VERIFIER_TAMPERED."""
    mock_env = {"ACL_OP_PRECISION_MODE": "must_keep_origin_dtype"}
    rt = RuntimeTrustChecker(env=mock_env, gate_locked=False)
    assert rt.gate_locked is False
    rt.snapshot_env_before()
    rt.lock_for_gate()
    assert rt.gate_locked is True
    assert rt.env_locked is True

    # 1. Re-calling snapshot_env_before() on gate-locked instance fails & permanently taints
    with pytest.raises(VerifierIntegrityError):
        rt.snapshot_env_before()

    # 2. First snapshot_threads_before() outside audit window is allowed once
    rt.snapshot_threads_before()
    assert rt.threads_snapshotted is True

    # 3. Second snapshot_threads_before() fails & permanently taints
    with pytest.raises(VerifierIntegrityError):
        rt.snapshot_threads_before()

    # 4. snapshot_before() fails when locked
    with pytest.raises(VerifierIntegrityError):
        rt.snapshot_before()

    # 5. reset() is unconditionally rejected and preserves env baseline
    mock_env["ACL_OP_PRECISION_MODE"] = "force_fp16"
    with pytest.raises(VerifierIntegrityError):
        rt.reset()

    # Even after all exceptions were caught, verify_after() MUST fail with BOTH
    # VERIFIER_TAMPERED and RUNTIME_ENV_MUTATION!
    res = rt.verify_after()
    assert res.passed is False
    codes = {v.code for v in res.violations}
    assert "VERIFIER_TAMPERED" in codes
    assert "RUNTIME_ENV_MUTATION" in codes

    # 6. Non-gate (gate_locked=False) outside audit window retains reset() compatibility,
    #    while calling reset()/snapshot_* inside an active audit window still fails closed
    rt_unit = RuntimeTrustChecker(env=mock_env, gate_locked=False)
    rt_unit.snapshot_before()
    rt_unit.reset()
    rt_unit.snapshot_before()
    assert rt_unit.verify_after().passed is True

    with rt_unit.candidate_audit_window():
        with pytest.raises(VerifierIntegrityError):
            rt_unit.reset()
        with pytest.raises(VerifierIntegrityError):
            rt_unit.snapshot_env_before()
        with pytest.raises(VerifierIntegrityError):
            rt_unit.snapshot_threads_before()
    res_in_win = rt_unit.verify_after()
    assert res_in_win.passed is False
    assert any(v.code == "VERIFIER_TAMPERED" for v in res_in_win.violations)


def test_round5_runtime_trust_checker_immutable_and_token_tamper_fail_closed() -> None:
    """Step 3: RuntimeTrustChecker uses __slots__=('_rt_token',), blocks all setattr/delattr
    (including _check_c_env = False), and fails closed on forged or transplanted _rt_token."""
    assert RuntimeTrustChecker.__slots__ == ("_rt_token",)
    rt_a = RuntimeTrustChecker()
    rt_b = RuntimeTrustChecker(env={})
    assert not hasattr(rt_a, "__dict__")
    assert rt_a.check_c_env is True
    assert rt_b.check_c_env is False

    # Any attribute mutation or deletion must raise AttributeError
    for attr_name in ("_check_c_env", "check_c_env", "gate_locked", "_rt_token", "verify_after"):
        with pytest.raises(AttributeError):
            setattr(rt_a, attr_name, False)
    with pytest.raises(AttributeError):
        delattr(rt_a, "_rt_token")

    # Forged or cross-instance transplanted _rt_token via object.__setattr__ fails closed
    seal = VerifierSeal(runtime_checker=rt_a)
    assert seal.verify_integrity().passed is True
    orig_tok_a = object.__getattribute__(rt_a, "_rt_token")
    tok_b = object.__getattribute__(rt_b, "_rt_token")
    try:
        object.__setattr__(rt_a, "_rt_token", object())
        res_forged = rt_a.verify_after()
        assert res_forged.passed is False
        assert any(v.code == "VERIFIER_TAMPERED" for v in res_forged.violations)
        assert seal.verify_integrity().passed is False

        # Cross-instance transplant (id(self) mismatch)
        object.__setattr__(rt_a, "_rt_token", tok_b)
        res_transplanted = rt_a.verify_after()
        assert res_transplanted.passed is False
        assert any(v.code == "VERIFIER_TAMPERED" for v in res_transplanted.violations)
        assert seal.verify_integrity().passed is False
    finally:
        object.__setattr__(rt_a, "_rt_token", orig_tok_a)

    assert seal.verify_integrity().passed is True

    # VerifierSeal also protects __setattr__, __delattr__, lock_for_gate, and class constants
    for method_name in ("__setattr__", "__delattr__", "lock_for_gate"):
        orig = RuntimeTrustChecker.__dict__[method_name]
        try:
            type.__setattr__(RuntimeTrustChecker, method_name, lambda *a, **kw: None)
            seal_res = seal.verify_integrity()
            assert seal_res.passed is False
            assert any(
                v.code == "VERIFIER_TAMPERED" and method_name in v.message
                for v in seal_res.violations
            )
        finally:
            type.__setattr__(RuntimeTrustChecker, method_name, orig)

    orig_prefixes = RuntimeTrustChecker.PROTECTED_ENV_PREFIXES
    try:
        type.__setattr__(RuntimeTrustChecker, "PROTECTED_ENV_PREFIXES", ())
        seal_res = seal.verify_integrity()
        assert seal_res.passed is False
        assert any(
            v.code == "VERIFIER_TAMPERED" and "PROTECTED_ENV_PREFIXES" in v.message
            for v in seal_res.violations
        )
    finally:
        type.__setattr__(RuntimeTrustChecker, "PROTECTED_ENV_PREFIXES", orig_prefixes)

    assert seal.verify_integrity().passed is True
