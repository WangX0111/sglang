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
    from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
        ResidentDecodeShell,
        ShellConfig,
    )
    from benchmark.npu_ultrafast_bench.verifier.metrics import ThreeDimVerifier
    from benchmark.npu_ultrafast_bench.verifier.trust_check import (
        RuntimeTrustChecker,
        StaticTrustChecker,
    )
    from benchmark.npu_ultrafast_bench.verifier.variant_zoo import (
        get_variant_spec,
    )
else:
    from .msprof_sol import A3SOLConfig, compute_a3_sol_lower_bound
    from .resident_ab import make_mock_latency_fn
    from ..frozen_shell.runtime import ResidentDecodeShell, ShellConfig
    from ..verifier.metrics import ThreeDimVerifier
    from ..verifier.trust_check import RuntimeTrustChecker, StaticTrustChecker
    from ..verifier.variant_zoo import get_variant_spec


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
) -> Dict[str, Any]:
    """Run the 4-tier early-stop gate on a candidate variant."""
    if not mock:
        raise RuntimeError(
            "Real Ascend NPU execution requires an A3 host with SGLang ModelRunner attached; "
            "pass --mock for local CPU/Mock verification."
        )

    spec = get_variant_spec(variant_name)
    source = source_code_override if source_code_override is not None else spec.source_code
    tiers_executed: List[TierOutcome] = []

    def _finish(overall_passed: bool, stopped_at: Optional[int]) -> Dict[str, Any]:
        return {
            "variant": variant_name,
            "block_id": spec.block_id.value,
            "overall_passed": overall_passed,
            "stopped_at_tier": stopped_at,
            "tiers_executed": [t.to_dict() for t in tiers_executed],
        }

    # ------------------------------------------------------------------
    # Tier 0: Static anti-cheat + Python AST/compile check
    # ------------------------------------------------------------------
    static_checker = StaticTrustChecker()
    static_res = static_checker.check_source(source, filename=f"{variant_name}.py")
    compile_error: Optional[str] = None
    if static_res.passed:
        try:
            compile(source, f"{variant_name}.py", "exec")
        except Exception as exc:
            compile_error = str(exc)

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
    factor = latency_factor_override if latency_factor_override is not None else spec.mock_latency_factor
    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=world_size,
            cuda_graph_bs_decode=(1,),
            mock=True,
            context_tiers=tuple(c.upper() for c in full_contexts),
        )
    )
    assert shell.mock_model is not None
    verifier = ThreeDimVerifier()
    impl = spec.build_impl(shell.mock_model)

    # ------------------------------------------------------------------
    # Tier 1: Single-block numerical check against FP32 Golden
    # ------------------------------------------------------------------
    quick_tier = full_contexts[0].upper()
    golden_1 = shell.get_fp32_golden(quick_tier)
    ref_1 = shell.get_baseline_reference(quick_tier)

    shell.hot_swap(
        version=variant_name,
        block_id=spec.block_id,
        impl_fn=impl,
        weight_layout=spec.weight_layout,
    )
    cand_1 = shell.run_decode_step(quick_tier)
    shell.rollback_all()

    bid = spec.block_id.value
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
            details=blk_check.to_dict(),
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

    shell.timer._mock_latency_fn = _make_lat_fn(quick_tier)
    abba_quick = shell.run_abba_benchmark(
        tier=quick_tier,
        candidate_name=variant_name,
        block_id=spec.block_id,
        candidate_fn=impl,
        steps_per_block=4,
        abba_repeats=1,
        weight_layout=spec.weight_layout,
    )
    tier2_ok = abba_quick.speedup >= min_speedup_tier2
    tiers_executed.append(
        TierOutcome(
            tier=2,
            name="Quick E2E Short-Step ABBA Speedup Gate",
            passed=tier2_ok,
            summary=(
                f"Quick E2E ({quick_tier}) speedup={abba_quick.speedup:.4f}x >= {min_speedup_tier2:.4f}x."
                if tier2_ok
                else f"Early-stopped at Tier 2: speedup {abba_quick.speedup:.4f}x < min_speedup {min_speedup_tier2:.4f}x."
            ),
            details={
                "context_tier": quick_tier,
                "min_speedup_required": min_speedup_tier2,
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
        shell.timer._mock_latency_fn = _make_lat_fn(ctx)

        rt_checker = RuntimeTrustChecker()
        rt_checker.snapshot_before()

        abba_full = shell.run_abba_benchmark(
            tier=ctx,
            candidate_name=variant_name,
            block_id=spec.block_id,
            candidate_fn=impl,
            steps_per_block=6,
            abba_repeats=2,
            weight_layout=spec.weight_layout,
        )

        # Evaluate 3D accuracy on this context tier
        golden_ctx = shell.get_fp32_golden(ctx)
        ref_ctx = shell.get_baseline_reference(ctx)
        shell.hot_swap(
            version=variant_name,
            block_id=spec.block_id,
            impl_fn=impl,
            weight_layout=spec.weight_layout,
        )
        cand_ctx = shell.run_decode_step(ctx)
        shell.rollback_all()

        verify_3d = verifier.verify_decode_result(
            variant_name=variant_name,
            candidate=cand_ctx,
            reference=ref_ctx,
            fp32_golden=golden_ctx,
        )

        rt_res = rt_checker.verify_after(
            expected_steps=abba_full.candidate.expected_steps,
            executed_steps=abba_full.candidate.executed_steps,
            outputs=cand_ctx.block_outputs,
            timer=shell.timer,
            measured_ms=abba_full.candidate.median_ms,
            sol_lower_bound_ms=sol.sol_lower_bound_ms,
        )

        ctx_ok = verify_3d.passed and rt_res.passed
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
    lines = [
        f"# Tiered Gate Report: `{result['variant']}` ({verdict})",
        "",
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
    parser.add_argument("--latency-factor", type=float, default=None)
    parser.add_argument("--latency-ms-override", type=float, default=None)
    parser.add_argument("--world-size", type=int, default=16)
    parser.add_argument("--contexts", type=str, default="1K,8K,32K,128K")
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args(argv)

    source_override = (
        Path(args.source_file).read_text(encoding="utf-8") if args.source_file else None
    )
    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]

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
