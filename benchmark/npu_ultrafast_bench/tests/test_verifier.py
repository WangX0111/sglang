"""Tests for 3D FP32-Golden verifier, 4+4 Variant Zoo, and all 6 anti-cheat cases."""

from __future__ import annotations

import importlib.util
import os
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

    # 2. Instance-level shadowing on rt_checker.verify_after
    rt_shadow = RuntimeTrustChecker(env={})
    rt_shadow.verify_after = lambda *a, **kw: RuntimeCheckResult(passed=True)  # type: ignore[method-assign]
    res_inst = seal.verify_integrity(runtime_checker=rt_shadow)
    assert res_inst.passed is False
    assert any(
        v.code == "VERIFIER_TAMPERED" and "verify_after" in v.message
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
