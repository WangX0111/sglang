"""Weight-resident ABBA interleaved A/B benchmark CLI (zero weight reload).

Loads resident model weights and frozen KV snapshots ONCE, then evaluates
``baseline + N candidate variants`` using ABBA interleaved timing across
selected context length tiers (``1K / 8K / 32K / 128K``), outputting
structured JSON and a Markdown comparison table.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    from benchmark.npu_ultrafast_bench.frozen_shell.guards import CONTEXT_LENGTH_TIERS
    from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
        ResidentDecodeShell,
        ShellConfig,
    )
    from benchmark.npu_ultrafast_bench.verifier.variant_zoo import (
        get_variant_spec,
        list_variant_names,
    )
else:
    from .msprof_sol import A3SOLConfig, compute_a3_sol_lower_bound
    from ..frozen_shell.guards import CONTEXT_LENGTH_TIERS
    from ..frozen_shell.runtime import ResidentDecodeShell, ShellConfig
    from ..verifier.variant_zoo import get_variant_spec, list_variant_names


# Realistic Atlas 800T A3 16-Die mock baseline TPOT latencies (ms) per context tier
_MOCK_BASELINE_LATENCY_MS: Dict[str, float] = {
    "1K": 6.80,
    "8K": 7.45,
    "32K": 9.20,
    "128K": 14.60,
}


def make_mock_latency_fn(
    context_tier: str,
    variant_factors: Mapping[str, float],
) -> Any:
    """Deterministic multi-rank latency model for Atlas 800T A3 16-Die mock runs."""
    base_ms = _MOCK_BASELINE_LATENCY_MS.get(context_tier.upper(), 7.50)

    def _latency_ms(label: str, step_idx: int, rank: int) -> float:
        factor = variant_factors.get(label, 1.0)
        # Mild deterministic rank skew (rank 15 slightly slowest) + tiny step ripple
        rank_skew = 1.0 + (rank % 16) * 0.0025
        step_ripple = 1.0 + (((step_idx % 5) - 2) * 0.0015)
        return base_ms * factor * rank_skew * step_ripple

    return _latency_ms


def run_resident_ab(
    *,
    variants: Sequence[str],
    contexts: Sequence[str] = ("1K", "8K"),
    steps_per_block: int = 8,
    abba_repeats: int = 2,
    world_size: int = 16,
    mock: bool = True,
    sol_config: Optional[A3SOLConfig] = None,
) -> Dict[str, Any]:
    """Execute resident weight-no-reload ABBA benchmark for baseline + N variants."""
    if not mock:
        raise RuntimeError(
            "Real Ascend NPU mode requires attaching an active SGLang ModelRunner "
            "via ResidentDecodeShell.attach_sglang_runner() on an A3 host; "
            "pass --mock for local CPU/Mock end-to-end execution."
        )

    normalized_contexts = [c.upper() for c in contexts]
    for c in normalized_contexts:
        if c not in CONTEXT_LENGTH_TIERS:
            raise ValueError(f"Unsupported context tier '{c}'. Use one of {list(CONTEXT_LENGTH_TIERS)}")

    specs = [get_variant_spec(v) for v in variants]
    factor_map = {"baseline": 1.0, **{s.name: s.mock_latency_factor for s in specs}}

    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=world_size,
            cuda_graph_bs_decode=(1,),
            mock=True,
            context_tiers=tuple(normalized_contexts),
        )
    )
    assert shell.mock_model is not None

    results: List[Dict[str, Any]] = []
    for tier in normalized_contexts:
        # Update timer's deterministic latency curve for this context tier
        shell.timer._mock_latency_fn = make_mock_latency_fn(tier, factor_map)
        sol = compute_a3_sol_lower_bound(tier, config=sol_config)

        for spec in specs:
            impl = spec.build_impl(shell.mock_model)
            abba = shell.run_abba_benchmark(
                tier=tier,
                candidate_name=spec.name,
                block_id=spec.block_id,
                candidate_fn=impl,
                steps_per_block=steps_per_block,
                abba_repeats=abba_repeats,
                weight_layout=spec.weight_layout,
            )
            cand_ms = abba.candidate.median_ms
            sol_eff = (sol.sol_lower_bound_ms / cand_ms) * 100.0 if cand_ms > 0 else 0.0
            results.append(
                {
                    "context_tier": tier,
                    "variant": spec.name,
                    "block_id": spec.block_id.value,
                    "baseline_median_ms": round(abba.baseline.median_ms, 4),
                    "candidate_median_ms": round(cand_ms, 4),
                    "speedup": round(abba.speedup, 4),
                    "delta_ms": round(abba.delta_ms, 4),
                    "delta_pct": round(abba.delta_pct, 2),
                    "slowest_rank": abba.candidate.slowest_rank,
                    "sol_lower_bound_ms": round(sol.sol_lower_bound_ms, 4),
                    "sol_efficiency_pct": round(sol_eff, 2),
                    "abba_schedule": list(abba.schedule),
                    "abba_detail": abba.to_dict(),
                }
            )

    return {
        "mode": "mock" if mock else "npu",
        "world_size": world_size,
        "weight_load_count": shell.load_count,
        "cuda_graph_bs_decode": list(shell.config.cuda_graph_bs_decode),
        "weight_layout": shell.config.weight_layout.value,
        "contexts": normalized_contexts,
        "variants_evaluated": [s.name for s in specs],
        "graph_transactions_executed": len(shell.graph_tx.history) if shell.graph_tx else 0,
        "comparisons": results,
    }


def render_ab_markdown(report: Mapping[str, Any]) -> str:
    lines: List[str] = [
        "# Resident Decode ABBA Benchmark Report",
        "",
        f"- **Mode**: `{report['mode']}` | **World Size**: `{report['world_size']} Dies`",
        f"- **Weight Reload Count**: `{report['weight_load_count']}` (resident no-reload)",
        f"- **Weight Layout Lock**: `{report['weight_layout']}` | **Graph Buckets**: `{report['cuda_graph_bs_decode']}`",
        "",
        "| Context | Variant | Block | Baseline (ms) | Candidate (ms) | Speedup | Delta (%) | Slowest Rank | A3 SOL Floor (ms) | SOL Eff (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["comparisons"]:
        lines.append(
            f"| `{row['context_tier']}` | `{row['variant']}` | `{row['block_id']}` | "
            f"{row['baseline_median_ms']:.4f} | {row['candidate_median_ms']:.4f} | "
            f"{row['speedup']:.3f}x | {row['delta_pct']:+.2f}% | "
            f"R{row['slowest_rank']} | {row['sol_lower_bound_ms']:.4f} | {row['sol_efficiency_pct']:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Weight-resident ABBA interleaved A/B benchmark engine for Ascend A3."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Run in local CPU/Mock mode without torch_npu.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(list_variant_names(category="legal_pass")),
        help="Comma-separated Variant Zoo names to benchmark against baseline.",
    )
    parser.add_argument(
        "--contexts",
        type=str,
        default="1K,8K,32K,128K",
        help="Comma-separated KV snapshot context tiers (1K,8K,32K,128K).",
    )
    parser.add_argument("--steps-per-block", type=int, default=6)
    parser.add_argument("--abba-repeats", type=int, default=2)
    parser.add_argument("--world-size", type=int, default=16)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args(argv)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    contexts = [c.strip() for c in args.contexts.split(",") if c.strip()]

    report = run_resident_ab(
        variants=variants,
        contexts=contexts,
        steps_per_block=args.steps_per_block,
        abba_repeats=args.abba_repeats,
        world_size=args.world_size,
        mock=args.mock,
    )
    md = render_ab_markdown(report)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
