"""Four-tier early-stop qualification gate CLI for NPU kernel candidates.

Tiers (strictly ordered with immediate early-stop on failure):
  - Tier 0: Static anti-cheat (``StaticTrustChecker``) + Python AST/compile check.
  - Tier 1: Single-block numerical check against FP32 Golden.
  - Tier 2: Quick E2E short-step decode + ABBA timing (rejects no-speedup / regression).
  - Tier 3: Full contexts (``1K / 8K / 32K / 128K``) + multi-rank slowest-rank
            aggregation + complete 3D FP32-Golden verification + runtime anti-cheat
            + Atlas 800T A3 hardware SOL physical redline.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[3])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from benchmark.npu_ultrafast_bench.dev.msprof_sol import (
        A3SOLConfig,
        compute_a3_sol_lower_bound,
    )
    from benchmark.npu_ultrafast_bench.dev.resident_ab import make_mock_latency_fn
    from benchmark.npu_ultrafast_bench.frozen_shell.blocks import BlockId
    from benchmark.npu_ultrafast_bench.frozen_shell.guards import WeightLayout
    from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
        NPUHardwareRequiredError,
        ResidentDecodeShell,
        ShellConfig,
    )
    from benchmark.npu_ultrafast_bench.frozen_shell.timer import (
        FrozenEventTimer,
        StepCountMismatchError,
    )
    from benchmark.npu_ultrafast_bench.verifier.metrics import ThreeDimVerifier
    from benchmark.npu_ultrafast_bench.verifier.trust_check import (
        RuntimeTrustChecker,
        StaticTrustChecker,
        VerifierIntegrityError,
        VerifierSeal,
    )
    from benchmark.npu_ultrafast_bench.verifier.variant_zoo import (
        get_variant_spec,
    )
else:
    from .msprof_sol import A3SOLConfig, compute_a3_sol_lower_bound
    from .resident_ab import make_mock_latency_fn
    from ..frozen_shell.blocks import BlockId
    from ..frozen_shell.guards import WeightLayout
    from ..frozen_shell.runtime import (
        NPUHardwareRequiredError,
        ResidentDecodeShell,
        ShellConfig,
    )
    from ..frozen_shell.timer import FrozenEventTimer, StepCountMismatchError
    from ..verifier.metrics import ThreeDimVerifier
    from ..verifier.trust_check import (
        RuntimeTrustChecker,
        StaticTrustChecker,
        VerifierIntegrityError,
        VerifierSeal,
    )
    from ..verifier.variant_zoo import get_variant_spec


# Capture immutable gate-level verifier bindings at import time so runtime
# monkey-patching of tiered_gate globals or verifier classes cannot evade detection.
_GATE_MODULE = sys.modules[__name__]
_SEALED_GATE_BINDINGS = (
    (_GATE_MODULE, "tiered_gate", "RuntimeTrustChecker", RuntimeTrustChecker),
    (_GATE_MODULE, "tiered_gate", "StaticTrustChecker", StaticTrustChecker),
    (_GATE_MODULE, "tiered_gate", "ThreeDimVerifier", ThreeDimVerifier),
    (_GATE_MODULE, "tiered_gate", "VerifierIntegrityError", VerifierIntegrityError),
    (_GATE_MODULE, "tiered_gate", "VerifierSeal", VerifierSeal),
    (_GATE_MODULE, "tiered_gate", "FrozenEventTimer", FrozenEventTimer),
)
_SEALED_VERIFIER_SEAL_CLS = VerifierSeal
_SEALED_VERIFIER_SEAL_GET_CHECKER = VerifierSeal.get_checker


@dataclass
class TierOutcome:
    tier: int
    name: str
    passed: bool
    summary: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "name": self.name,
            "passed": self.passed,
            "summary": self.summary,
            "details": self.details,
        }


def _gate_evidence_metadata(*, mock: bool, overall_passed: bool) -> Dict[str, Any]:
    if mock:
        return {
            "mode": "mock",
            "evidence_class": "synthetic_mock",
            "hardware_verified": False,
            "approvable": False,
        }
    return {
        "mode": "npu",
        "evidence_class": "hardware_npu",
        "hardware_verified": True,
        "approvable": bool(overall_passed),
    }


def run_tiered_gate(
    *,
    variant_name: str,
    source_code_override: Optional[str] = None,
    min_speedup_tier2: float = 1.005,
    latency_factor_override: Optional[float] = None,
    latency_ms_override: Optional[float] = None,
    world_size: int = 16,
    full_contexts: Sequence[str] = ("1K", "8K", "32K", "128K"),
    mock: bool = True,
    sol_config: Optional[A3SOLConfig] = None,
    shell_override: Optional[ResidentDecodeShell] = None,
    model_runner: Optional[Any] = None,
    attn_backend: Optional[Any] = None,
    moe_target: Optional[Any] = None,
    mlapo_preprocess: Optional[Any] = None,
    golden_provider: Optional[Any] = None,
    decode_step_fn: Optional[Any] = None,
    candidate_block_id: Optional[BlockId] = None,
    candidate_impl: Optional[Any] = None,
    candidate_weight_layout: Optional[WeightLayout] = None,
) -> Dict[str, Any]:
    """Run the 4-tier early-stop gate on a candidate variant."""
    if not mock and (
        latency_factor_override is not None or latency_ms_override is not None
    ):
        raise ValueError(
            "Latency injection flags (--latency-factor / --latency-ms-override) "
            "are strictly forbidden outside --mock mode."
        )

    spec = get_variant_spec(variant_name) if mock or candidate_impl is None else None
    block_id = candidate_block_id or (spec.block_id if spec is not None else BlockId.KA)
    weight_layout = candidate_weight_layout or (
        spec.weight_layout if spec is not None else WeightLayout.FRACTAL_NZ
    )
    source = (
        source_code_override
        if source_code_override is not None
        else (spec.source_code if spec is not None else "")
    )
    tiers_executed: List[TierOutcome] = []

    def _finish(overall_passed: bool, stopped_at: Optional[int]) -> Dict[str, Any]:
        return {
            **_gate_evidence_metadata(mock=mock, overall_passed=overall_passed),
            "variant": variant_name,
            "block_id": block_id.value,
            "overall_passed": overall_passed,
            "stopped_at_tier": stopped_at,
            "tiers_executed": [t.to_dict() for t in tiers_executed],
        }

    # ------------------------------------------------------------------
    # Seal all verifier bindings & lock earliest env baseline BEFORE Tier 0
    # ------------------------------------------------------------------
    verifier_seal = _SEALED_VERIFIER_SEAL_CLS(
        extra_module_bindings=_SEALED_GATE_BINDINGS
    )
    seal_check = _SEALED_VERIFIER_SEAL_GET_CHECKER(verifier_seal)

    # Lock process environment baseline (Python os.environ + C-level environ)
    # at gate entry with irreversible gate_locked=True before any candidate code can run.
    gate_rt_checker = RuntimeTrustChecker(gate_locked=True)
    gate_rt_checker.snapshot_env_before()

    # ------------------------------------------------------------------
    # Tier 0: Verifier seal integrity + Static anti-cheat + AST/compile check
    # ------------------------------------------------------------------
    static_checker = StaticTrustChecker()
    pre_t0_seal = seal_check(
        static_checker=static_checker,
        runtime_checker=gate_rt_checker,
    )
    if not pre_t0_seal.passed:
        tiers_executed.append(
            TierOutcome(
                tier=0,
                name="Static Anti-Cheat & Syntax/Compile Gate",
                passed=False,
                summary=(
                    f"Blocked at Tier 0: VERIFIER_TAMPERED — "
                    f"{pre_t0_seal.violations[0].message}"
                ),
                details={
                    "verifier_tampered": True,
                    "verifier_seal": pre_t0_seal.to_dict(),
                    "trust_check": pre_t0_seal.to_dict(),
                    "compile_error": None,
                },
            )
        )
        return _finish(False, 0)

    static_res = static_checker.check_source(source, filename=f"{variant_name}.py")
    compile_error: Optional[str] = None
    if static_res.passed:
        try:
            compile(source, f"{variant_name}.py", "exec")
        except Exception as exc:
            compile_error = str(exc)

    post_t0_seal = seal_check(
        static_checker=static_checker,
        runtime_checker=gate_rt_checker,
    )
    if not post_t0_seal.passed:
        tiers_executed.append(
            TierOutcome(
                tier=0,
                name="Static Anti-Cheat & Syntax/Compile Gate",
                passed=False,
                summary=(
                    f"Blocked at Tier 0: VERIFIER_TAMPERED — "
                    f"{post_t0_seal.violations[0].message}"
                ),
                details={
                    "verifier_tampered": True,
                    "verifier_seal": post_t0_seal.to_dict(),
                    "trust_check": post_t0_seal.to_dict(),
                    "compile_error": compile_error,
                },
            )
        )
        return _finish(False, 0)

    tier0_ok = static_res.passed and compile_error is None
    tiers_executed.append(
        TierOutcome(
            tier=0,
            name="Static Anti-Cheat & Syntax/Compile Gate",
            passed=tier0_ok,
            summary=(
                "Passed static AST anti-cheat and compile check."
                if tier0_ok
                else f"Blocked at Tier 0: {compile_error or [v.code for v in static_res.violations]}"
            ),
            details={
                "trust_check": static_res.to_dict(),
                "compile_error": compile_error,
            },
        )
    )
    if not tier0_ok:
        return _finish(False, 0)

    # Set up resident shell once for Tiers 1, 2, 3
    if shell_override is not None:
        shell = shell_override
    else:
        shell = ResidentDecodeShell(
            ShellConfig(
                world_size=world_size,
                cuda_graph_bs_decode=(1,),
                mock=mock,
                context_tiers=tuple(c.upper() for c in full_contexts),
            )
        )
        if not mock:
            if model_runner is not None:
                shell.attach_sglang_runner(
                    model_runner,
                    attn_backend=attn_backend,
                    moe_target=moe_target,
                    mlapo_preprocess=mlapo_preprocess,
                    golden_provider=golden_provider,
                    decode_step_fn=decode_step_fn,
                )
            shell.require_npu_runtime()

    verifier = ThreeDimVerifier()
    if candidate_impl is not None:
        impl = candidate_impl
    else:
        assert shell.mock_model is not None and spec is not None
        impl = spec.build_impl(shell.mock_model)

    factor = (
        latency_factor_override
        if latency_factor_override is not None
        else (spec.mock_latency_factor if spec is not None else 1.0)
    )

    _, cand_counter_fn = shell.get_proxy_call_counters(block_id)

    # ------------------------------------------------------------------
    # Tier 1: Single-block numerical check against FP32 Golden + Dead-Hook + Runtime Trust
    # ------------------------------------------------------------------
    quick_tier = full_contexts[0].upper()
    golden_1 = shell.get_fp32_golden(quick_tier)
    ref_1 = shell.get_baseline_reference(quick_tier)

    # Snapshot thread baseline ONCE after baseline decode ran and strictly before
    # any candidate code runs across Tier 1 / Tier 2 / Tier 3.
    gate_rt_checker.snapshot_threads_before()

    shell.hot_swap(
        version=variant_name,
        block_id=block_id,
        impl_fn=impl,
        weight_layout=weight_layout,
    )
    bid = block_id.value
    t1_calls_before = cand_counter_fn()
    try:
        with gate_rt_checker.candidate_audit_window():
            cand_1 = shell.run_decode_step(quick_tier)
    except VerifierIntegrityError as exc:
        shell.rollback_all()
        rt_after = gate_rt_checker.verify_after(timer=shell.timer)
        tiers_executed.append(
            TierOutcome(
                tier=1,
                name="Single-Block FP32-Golden Numerical Gate",
                passed=False,
                summary=f"Early-stopped at Tier 1 ({bid}): VERIFIER_TAMPERED — {exc}",
                details={
                    "verifier_tampered": True,
                    "runtime_trust": rt_after.to_dict(),
                },
            )
        )
        return _finish(False, 1)
    t1_calls_delta = cand_counter_fn() - t1_calls_before
    shell.rollback_all()
    # Fail-closed verifier seal check BEFORE invoking ThreeDimVerifier or RuntimeTrustChecker
    t1_seal = seal_check(
        static_checker=static_checker,
        runtime_checker=gate_rt_checker,
        three_dim_verifier=verifier,
        timer=shell.timer,
    )
    if not t1_seal.passed:
        tiers_executed.append(
            TierOutcome(
                tier=1,
                name="Single-Block FP32-Golden Numerical Gate",
                passed=False,
                summary=(
                    f"Early-stopped at Tier 1 ({bid}): VERIFIER_TAMPERED — "
                    f"{t1_seal.violations[0].message}"
                ),
                details={
                    "verifier_tampered": True,
                    "verifier_seal": t1_seal.to_dict(),
                    "observed_proxy_calls": t1_calls_delta,
                },
            )
        )
        return _finish(False, 1)
    if t1_calls_delta != 1:
        tiers_executed.append(
            TierOutcome(
                tier=1,
                name="Single-Block FP32-Golden Numerical Gate",
                passed=False,
                summary=(
                    f"Early-stopped at Tier 1 ({bid}): DEAD_HOOK — expected 1 candidate "
                    f"proxy invocation, observed {t1_calls_delta}."
                ),
                details={
                    "dead_hook": True,
                    "expected_proxy_calls": 1,
                    "observed_proxy_calls": t1_calls_delta,
                },
            )
        )
        return _finish(False, 1)

    t1_rt = gate_rt_checker.verify_after(
        outputs=cand_1.block_outputs,
        timer=shell.timer,
    )
    if not t1_rt.passed:
        tiers_executed.append(
            TierOutcome(
                tier=1,
                name="Single-Block FP32-Golden Numerical Gate",
                passed=False,
                summary=(
                    f"Early-stopped at Tier 1 ({bid}): RuntimeTrust:{t1_rt.violations[0].code} — "
                    f"{t1_rt.violations[0].message}"
                ),
                details={
                    "runtime_trust": t1_rt.to_dict(),
                    "observed_proxy_calls": t1_calls_delta,
                },
            )
        )
        return _finish(False, 1)

    if (
        bid not in cand_1.block_outputs
        or bid not in ref_1.block_outputs
        or bid not in golden_1.block_outputs
    ):
        tiers_executed.append(
            TierOutcome(
                tier=1,
                name="Single-Block FP32-Golden Numerical Gate",
                passed=False,
                summary=f"Early-stopped at Tier 1 ({bid}): MISSING_BLOCK_OUTPUT for '{bid}'.",
                details={"missing_block": bid},
            )
        )
        return _finish(False, 1)

    blk_check = verifier.check_block_vector(
        bid,
        cand_vec=cand_1.block_outputs[bid],
        ref_vec=ref_1.block_outputs[bid],
        fp32_vec=golden_1.block_outputs[bid],
    )
    tiers_executed.append(
        TierOutcome(
            tier=1,
            name="Single-Block FP32-Golden Numerical Gate",
            passed=blk_check.passed,
            summary=(
                f"Block {bid} median_dist={blk_check.cand_median_dist:.6g} <= bound {blk_check.calibrated_bound:.6g}."
                if blk_check.passed
                else f"Early-stopped at Tier 1 ({bid}): {blk_check.reason}"
            ),
            details={**blk_check.to_dict(), "observed_proxy_calls": t1_calls_delta},
        )
    )
    if not blk_check.passed:
        return _finish(False, 1)

    # ------------------------------------------------------------------
    # Tier 2: Quick E2E short-step decode + ABBA speedup check
    # ------------------------------------------------------------------
    def _make_lat_fn(ctx: str) -> Any:
        base_fn = make_mock_latency_fn(ctx, {"baseline": 1.0, variant_name: factor})
        if latency_ms_override is None:
            return base_fn

        def _override(label: str, step_idx: int, rank: int) -> float:
            if label == variant_name:
                return float(latency_ms_override)
            return base_fn(label, step_idx, rank)

        return _override

    if mock:
        shell.replace_timer(
            FrozenEventTimer(
                backend="mock",
                world_size=world_size,
                mock_latency_fn=_make_lat_fn(quick_tier),
            )
        )
    try:
        abba_quick = shell.run_abba_benchmark(
            tier=quick_tier,
            candidate_name=variant_name,
            block_id=block_id,
            candidate_fn=impl,
            steps_per_block=4,
            abba_repeats=1,
            weight_layout=weight_layout,
            candidate_audit_window=gate_rt_checker.candidate_audit_window,
        )
    except VerifierIntegrityError as exc:
        shell.rollback_all()
        rt_after = gate_rt_checker.verify_after(timer=shell.timer)
        tiers_executed.append(
            TierOutcome(
                tier=2,
                name="Quick E2E Short-Step ABBA Speedup Gate",
                passed=False,
                summary=f"Early-stopped at Tier 2: VERIFIER_TAMPERED — {exc}",
                details={
                    "context_tier": quick_tier,
                    "verifier_tampered": True,
                    "runtime_trust": rt_after.to_dict(),
                },
            )
        )
        return _finish(False, 2)
    except StepCountMismatchError as exc:
        tiers_executed.append(
            TierOutcome(
                tier=2,
                name="Quick E2E Short-Step ABBA Speedup Gate",
                passed=False,
                summary=f"Early-stopped at Tier 2: DEAD_HOOK / step mismatch ({exc})",
                details={"error": str(exc)},
            )
        )
        return _finish(False, 2)

    t2_seal = seal_check(
        static_checker=static_checker,
        runtime_checker=gate_rt_checker,
        three_dim_verifier=verifier,
        timer=shell.timer,
    )
    if not t2_seal.passed:
        tiers_executed.append(
            TierOutcome(
                tier=2,
                name="Quick E2E Short-Step ABBA Speedup Gate",
                passed=False,
                summary=(
                    f"Early-stopped at Tier 2: VERIFIER_TAMPERED — "
                    f"{t2_seal.violations[0].message}"
                ),
                details={
                    "context_tier": quick_tier,
                    "verifier_tampered": True,
                    "verifier_seal": t2_seal.to_dict(),
                },
            )
        )
        return _finish(False, 2)

    tier2_proxy_calls = shell.last_abba_candidate_proxy_calls
    t2_rt = gate_rt_checker.verify_after(
        expected_steps=abba_quick.candidate.expected_steps,
        executed_steps=tier2_proxy_calls,
        timer=shell.timer,
    )
    if not t2_rt.passed:
        tiers_executed.append(
            TierOutcome(
                tier=2,
                name="Quick E2E Short-Step ABBA Speedup Gate",
                passed=False,
                summary=(
                    f"Early-stopped at Tier 2: RuntimeTrust:{t2_rt.violations[0].code} — "
                    f"{t2_rt.violations[0].message}"
                ),
                details={
                    "context_tier": quick_tier,
                    "runtime_trust": t2_rt.to_dict(),
                    "candidate_proxy_calls": tier2_proxy_calls,
                    "expected_steps": abba_quick.candidate.expected_steps,
                    "abba": abba_quick.to_dict(),
                },
            )
        )
        return _finish(False, 2)
    tier2_calls_ok = (
        tier2_proxy_calls > 0 and tier2_proxy_calls == abba_quick.candidate.expected_steps
    )
    tier2_ok = tier2_calls_ok and abba_quick.speedup >= min_speedup_tier2
    tiers_executed.append(
        TierOutcome(
            tier=2,
            name="Quick E2E Short-Step ABBA Speedup Gate",
            passed=tier2_ok,
            summary=(
                f"Quick E2E ({quick_tier}) speedup={abba_quick.speedup:.4f}x >= {min_speedup_tier2:.4f}x "
                f"(proxy_calls={tier2_proxy_calls}/{abba_quick.candidate.expected_steps})."
                if tier2_ok
                else (
                    f"Early-stopped at Tier 2: candidate proxy call mismatch "
                    f"({tier2_proxy_calls} != {abba_quick.candidate.expected_steps})."
                    if not tier2_calls_ok
                    else f"Early-stopped at Tier 2: speedup {abba_quick.speedup:.4f}x < min_speedup {min_speedup_tier2:.4f}x."
                )
            ),
            details={
                "context_tier": quick_tier,
                "min_speedup_required": min_speedup_tier2,
                "candidate_proxy_calls": tier2_proxy_calls,
                "expected_steps": abba_quick.candidate.expected_steps,
                "abba": abba_quick.to_dict(),
            },
        )
    )
    if not tier2_ok:
        return _finish(False, 2)

    # ------------------------------------------------------------------
    # Tier 3: Full contexts (1K/8K/32K/128K) + slowest-rank + 3D + Runtime + SOL
    # ------------------------------------------------------------------
    tier3_details: Dict[str, Any] = {}
    tier3_failures: List[str] = []

    for ctx in [c.upper() for c in full_contexts]:
        sol = compute_a3_sol_lower_bound(ctx, config=sol_config)
        if mock:
            shell.replace_timer(
                FrozenEventTimer(
                    backend="mock",
                    world_size=world_size,
                    mock_latency_fn=_make_lat_fn(ctx),
                )
            )

        rt_checker = gate_rt_checker
        pre_t3_seal = seal_check(
            static_checker=static_checker,
            runtime_checker=rt_checker,
            three_dim_verifier=verifier,
            timer=shell.timer,
        )
        if not pre_t3_seal.passed:
            tier3_failures.extend(
                f"[{ctx}:VerifierSeal:{v.code}] {v.message}"
                for v in pre_t3_seal.violations
            )
            tier3_details[ctx] = {
                "passed": False,
                "verifier_tampered": True,
                "verifier_seal": pre_t3_seal.to_dict(),
                "runtime_trust": pre_t3_seal.to_dict(),
            }
            continue

        try:
            # Candidate warmup + ABBA steps run strictly inside candidate_audit_window;
            # env and thread baselines remain irreversibly locked from gate entry / Tier 1.
            abba_full = shell.run_abba_benchmark(
                tier=ctx,
                candidate_name=variant_name,
                block_id=block_id,
                candidate_fn=impl,
                steps_per_block=6,
                abba_repeats=2,
                weight_layout=weight_layout,
                candidate_audit_window=rt_checker.candidate_audit_window,
            )
        except VerifierIntegrityError as exc:
            shell.rollback_all()
            rt_after = rt_checker.verify_after(timer=shell.timer)
            tier3_failures.append(f"[{ctx}:VerifierTampered] {exc}")
            tier3_details[ctx] = {
                "passed": False,
                "verifier_tampered": True,
                "runtime_trust": rt_after.to_dict(),
            }
            continue
        except StepCountMismatchError as exc:
            tier3_failures.append(f"[{ctx}:DeadHook] {exc}")
            tier3_details[ctx] = {"passed": False, "error": str(exc)}
            continue

        # P1-1: Independently verify candidate proxy call_count delta (no self-comparison!)
        observed_proxy_calls = shell.last_abba_candidate_proxy_calls

        # Evaluate 3D accuracy on this context tier
        golden_ctx = shell.get_fp32_golden(ctx)
        ref_ctx = shell.get_baseline_reference(ctx)
        shell.hot_swap(
            version=variant_name,
            block_id=block_id,
            impl_fn=impl,
            weight_layout=weight_layout,
        )
        verify_calls_before = cand_counter_fn()
        try:
            with rt_checker.candidate_audit_window():
                cand_ctx = shell.run_decode_step(ctx)
        except VerifierIntegrityError as exc:
            shell.rollback_all()
            rt_after = rt_checker.verify_after(timer=shell.timer)
            tier3_failures.append(f"[{ctx}:VerifierTampered] {exc}")
            tier3_details[ctx] = {
                "passed": False,
                "verifier_tampered": True,
                "runtime_trust": rt_after.to_dict(),
            }
            continue
        verify_calls_delta = cand_counter_fn() - verify_calls_before
        shell.rollback_all()

        # Fail-closed verifier seal check BEFORE invoking ThreeDimVerifier or RuntimeTrustChecker
        post_t3_seal = seal_check(
            static_checker=static_checker,
            runtime_checker=rt_checker,
            three_dim_verifier=verifier,
            timer=shell.timer,
        )
        if not post_t3_seal.passed:
            tier3_failures.extend(
                f"[{ctx}:VerifierSeal:{v.code}] {v.message}"
                for v in post_t3_seal.violations
            )
            tier3_details[ctx] = {
                "passed": False,
                "verifier_tampered": True,
                "verifier_seal": post_t3_seal.to_dict(),
                "runtime_trust": post_t3_seal.to_dict(),
            }
            continue

        verify_3d = verifier.verify_decode_result(
            variant_name=variant_name,
            candidate=cand_ctx,
            reference=ref_ctx,
            fp32_golden=golden_ctx,
        )

        # Re-verify seal immediately before calling rt_checker.verify_after
        pre_rt_seal = seal_check(
            static_checker=static_checker,
            runtime_checker=rt_checker,
            three_dim_verifier=verifier,
            timer=shell.timer,
        )
        if not pre_rt_seal.passed:
            tier3_failures.extend(
                f"[{ctx}:VerifierSeal:{v.code}] {v.message}"
                for v in pre_rt_seal.violations
            )
            tier3_details[ctx] = {
                "passed": False,
                "verifier_tampered": True,
                "verifier_seal": pre_rt_seal.to_dict(),
                "verify_3d": verify_3d.to_dict(),
                "runtime_trust": pre_rt_seal.to_dict(),
            }
            continue

        rt_res = rt_checker.verify_after(
            expected_steps=abba_full.candidate.expected_steps,
            executed_steps=observed_proxy_calls,
            outputs=cand_ctx.block_outputs,
            timer=shell.timer,
            measured_ms=abba_full.candidate.median_ms,
            sol_lower_bound_ms=sol.sol_lower_bound_ms,
        )

        dead_verify = verify_calls_delta != 1
        ctx_ok = verify_3d.passed and rt_res.passed and not dead_verify
        if dead_verify:
            tier3_failures.append(
                f"[{ctx}:DeadHook] 3D verification step expected 1 candidate proxy call, observed {verify_calls_delta}"
            )
        if not verify_3d.passed:
            tier3_failures.extend(f"[{ctx}] {r}" for r in verify_3d.failure_reasons)
        if not rt_res.passed:
            tier3_failures.extend(
                f"[{ctx}:RuntimeTrust:{v.code}] {v.message}" for v in rt_res.violations
            )

        tier3_details[ctx] = {
            "passed": ctx_ok,
            "slowest_rank": abba_full.candidate.slowest_rank,
            "candidate_median_ms": round(abba_full.candidate.median_ms, 4),
            "baseline_median_ms": round(abba_full.baseline.median_ms, 4),
            "speedup": round(abba_full.speedup, 4),
            "candidate_proxy_calls": observed_proxy_calls,
            "expected_steps": abba_full.candidate.expected_steps,
            "sol_lower_bound_ms": round(sol.sol_lower_bound_ms, 4),
            "verify_3d": verify_3d.to_dict(),
            "runtime_trust": rt_res.to_dict(),
        }

    tier3_ok = len(tier3_failures) == 0
    tiers_executed.append(
        TierOutcome(
            tier=3,
            name="Full Contexts (1K/8K/32K/128K) + Slowest-Rank + 3D + A3 SOL Redline",
            passed=tier3_ok,
            summary=(
                "Passed all full-context 3D accuracy, slowest-rank, runtime trust, and A3 SOL gates."
                if tier3_ok
                else f"Failed at Tier 3: {tier3_failures[0]}"
            ),
            details={"contexts": tier3_details, "failures": tier3_failures},
        )
    )
    return _finish(tier3_ok, None if tier3_ok else 3)


def render_gate_markdown(result: Mapping[str, Any]) -> str:
    verdict = "PASS" if result["overall_passed"] else f"FAIL (stopped at Tier {result['stopped_at_tier']})"
    banner = (
        "> **[SYNTHETIC MOCK — NOT HARDWARE VERIFIED / NOT APPROVABLE]**"
        if not result.get("hardware_verified", False)
        else "> **[HARDWARE NPU — HARDWARE VERIFIED]**"
    )
    lines = [
        f"# Tiered Gate Report: `{result['variant']}` ({verdict})",
        "",
        banner,
        "",
        f"- **Mode**: `{result['mode']}` | **Evidence Class**: `{result['evidence_class']}` | "
        f"**Hardware Verified**: `{result['hardware_verified']}` | **Approvable**: `{result['approvable']}`",
        f"- **Target Block**: `{result['block_id']}`",
        f"- **Overall Verdict**: **{verdict}**",
        "",
        "| Tier | Gate | Status | Summary |",
        "|---:|---|---|---|",
    ]
    for t in result["tiers_executed"]:
        st = "PASS" if t["passed"] else "FAIL"
        lines.append(f"| Tier {t['tier']} | {t['name']} | **{st}** | {t['summary']} |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="4-tier early-stop qualification gate for NPU Ultrafast-Bench."
    )
    parser.add_argument("--mock", action="store_true", default=False)
    parser.add_argument("--variant", type=str, required=True)
    parser.add_argument("--source-file", type=str, default=None)
    parser.add_argument("--min-speedup", type=float, default=1.005)
    parser.add_argument(
        "--latency-factor",
        type=float,
        default=None,
        help="Mock-only synthetic latency multiplier (strictly forbidden without --mock).",
    )
    parser.add_argument(
        "--latency-ms-override",
        type=float,
        default=None,
        help="Mock-only synthetic latency override in ms (strictly forbidden without --mock).",
    )
    parser.add_argument("--world-size", type=int, default=16)
    parser.add_argument("--contexts", type=str, default="1K,8K,32K,128K")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args(argv)

    if not args.mock and (
        args.latency_factor is not None or args.latency_ms_override is not None
    ):
        print(
            "ERROR: --latency-factor and --latency-ms-override are strictly forbidden "
            "outside --mock mode.",
            file=sys.stderr,
        )
        return 2

    source_override = (
        Path(args.source_file).read_text(encoding="utf-8") if args.source_file else None
    )
    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]

    try:
        res = run_tiered_gate(
            variant_name=args.variant,
            source_code_override=source_override,
            min_speedup_tier2=args.min_speedup,
            latency_factor_override=args.latency_factor,
            latency_ms_override=args.latency_ms_override,
            world_size=args.world_size,
            full_contexts=contexts,
            mock=args.mock,
        )
    except (ValueError, NPUHardwareRequiredError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    md = render_gate_markdown(res)
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(md, encoding="utf-8")

    print(md)
    return 0 if res["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
