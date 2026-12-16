"""msprof ``op_summary.csv`` parser and Atlas 800T A3 16-Die SOL analyzer CLI.

Parses Ascend CANN ``msprof`` ``op_summary.csv`` traces and produces structured
JSON + Markdown reports containing:
  1. Per-Block (``KI``, ``KD``, ``KDH``, ``KE``, ``KA``, ``KM``, ``KH``, ``KT``)
     time breakdown and percentage shares;
  2. Hardware execution breakdown: AIC (Cube), AIV (Vector), MTE2 (load),
     MTE3 (store), Pipe Bubble (wait/inter-op gap), and HCCL wait duration;
  3. Atlas 800T A3 (8 cards x 2 Dies = 16 Dies) theoretical HBM bandwidth &
     communication Speed-of-Light (SOL) lower bound with explicit configurable
     assumptions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[3])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from benchmark.npu_ultrafast_bench.frozen_shell.blocks import BlockId
    from benchmark.npu_ultrafast_bench.frozen_shell.guards import CONTEXT_LENGTH_TIERS
else:
    from ..frozen_shell.blocks import BlockId
    from ..frozen_shell.guards import CONTEXT_LENGTH_TIERS


@dataclass(frozen=True)
class A3SOLConfig:
    """Explicit theoretical Speed-of-Light (SOL) model for Atlas 800T A3 (16 Dies).

    All numbers are configurable and clearly marked as theoretical modeling
    assumptions for DeepSeek-V4.1-Flash W8A8 batch=1 decode on 8 cards (16 Dies):
      - ``num_dies``: 16 (Atlas 800T A3: 8 cards x 2 Dies/card, 64GB HBM/Die)
      - ``per_die_hbm_bw_gbps``: theoretical peak HBM bandwidth per Die (GB/s)
      - ``active_weight_gb_per_step``: total active weights streamed per decode step across all Dies (GB)
      - ``kv_bytes_per_token_total``: MLA compressed KV + indexer state read per context token across all Dies (bytes)
      - ``comm_volume_mb_per_step``: collective TP AllReduce + EP Dispatch/Combine traffic per decode step (MB)
      - ``hccs_eff_comm_bw_gbps``: effective intra-node HCCS/HCCL collective bandwidth (GB/s)
      - ``fixed_launch_overhead_ms``: irreducible ACLGraph dispatch/launch floor (ms)
    """

    num_dies: int = 16
    per_die_hbm_bw_gbps: float = 1600.0
    active_weight_gb_per_step: float = 34.0
    kv_bytes_per_token_total: int = 73728  # ~72 KB/token across layers (MLA latent + index K)
    comm_volume_mb_per_step: float = 48.0
    hccs_eff_comm_bw_gbps: float = 200.0
    fixed_launch_overhead_ms: float = 0.25


@dataclass(frozen=True)
class A3SOLResult:
    """Calculated theoretical SOL lower bound for a given decode context length."""

    context_tier: str
    context_len: int
    aggregate_hbm_bw_gbps: float
    weight_read_gb: float
    kv_read_gb: float
    t_weight_hbm_ms: float
    t_kv_hbm_ms: float
    t_total_hbm_ms: float
    t_comm_ms: float
    fixed_launch_overhead_ms: float
    # Strict physical lower bound (assumes ideal 100% compute/HBM/comm overlap)
    sol_lower_bound_ms: float
    # Conservative non-overlapped roof (HBM + Comm + Launch)
    sol_non_overlapped_ms: float
    assumptions: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "context_tier": self.context_tier,
            "context_len": self.context_len,
            "aggregate_hbm_bw_gbps": round(self.aggregate_hbm_bw_gbps, 2),
            "weight_read_gb": round(self.weight_read_gb, 4),
            "kv_read_gb": round(self.kv_read_gb, 6),
            "t_weight_hbm_ms": round(self.t_weight_hbm_ms, 6),
            "t_kv_hbm_ms": round(self.t_kv_hbm_ms, 6),
            "t_total_hbm_ms": round(self.t_total_hbm_ms, 6),
            "t_comm_ms": round(self.t_comm_ms, 6),
            "fixed_launch_overhead_ms": round(self.fixed_launch_overhead_ms, 6),
            "sol_lower_bound_ms": round(self.sol_lower_bound_ms, 6),
            "sol_non_overlapped_ms": round(self.sol_non_overlapped_ms, 6),
            "assumptions": self.assumptions,
        }


def compute_a3_sol_lower_bound(
    context_tier: str = "8K",
    config: Optional[A3SOLConfig] = None,
) -> A3SOLResult:
    """Compute theoretical Atlas 800T A3 (16 Dies) SOL lower bound for decode."""
    cfg = config or A3SOLConfig()
    norm_tier = context_tier.upper()
    if norm_tier in CONTEXT_LENGTH_TIERS:
        ctx_len = CONTEXT_LENGTH_TIERS[norm_tier]
    else:
        ctx_len = int(context_tier)

    agg_hbm_bw_gbps = cfg.num_dies * cfg.per_die_hbm_bw_gbps
    weight_gb = cfg.active_weight_gb_per_step
    kv_gb = (ctx_len * cfg.kv_bytes_per_token_total) / (1024.0 ** 3)

    # Time (ms) = GB / (GB/s) * 1000
    t_weight_ms = (weight_gb / agg_hbm_bw_gbps) * 1000.0
    t_kv_ms = (kv_gb / agg_hbm_bw_gbps) * 1000.0
    t_hbm_ms = t_weight_ms + t_kv_ms

    comm_gb = cfg.comm_volume_mb_per_step / 1024.0
    t_comm_ms = (comm_gb / cfg.hccs_eff_comm_bw_gbps) * 1000.0

    # Strict physical lower bound even under ideal 100% HBM/Comm overlap
    sol_lower_ms = max(t_hbm_ms, t_comm_ms) + cfg.fixed_launch_overhead_ms
    sol_non_overlapped_ms = t_hbm_ms + t_comm_ms + cfg.fixed_launch_overhead_ms

    return A3SOLResult(
        context_tier=norm_tier,
        context_len=ctx_len,
        aggregate_hbm_bw_gbps=agg_hbm_bw_gbps,
        weight_read_gb=weight_gb,
        kv_read_gb=kv_gb,
        t_weight_hbm_ms=t_weight_ms,
        t_kv_hbm_ms=t_kv_ms,
        t_total_hbm_ms=t_hbm_ms,
        t_comm_ms=t_comm_ms,
        fixed_launch_overhead_ms=cfg.fixed_launch_overhead_ms,
        sol_lower_bound_ms=sol_lower_ms,
        sol_non_overlapped_ms=sol_non_overlapped_ms,
        assumptions={
            **asdict(cfg),
            "note": (
                "Theoretical Atlas 800T A3 (8 cards = 16 Dies) SOL estimate; "
                "all parameters are explicit modeling assumptions and configurable."
            ),
        },
    )


UNCLASSIFIED_BUCKET = "unclassified"


def classify_op_to_block(op_name: str, op_type: str, task_type: str = "") -> Optional[BlockId]:
    """Map an Ascend CANN op_summary row to one of the 7-Block IDs, or ``None`` if unrecognized."""
    text = f"{op_name} {op_type}".lower()

    if any(k in text for k in ("dspark", "draft", "mtp")):
        return BlockId.KDH
    if any(k in text for k in ("lmhead", "lm_head", "vocab_proj")):
        return BlockId.KH
    if any(k in text for k in ("topk_topp", "topktopp", "sampler", "sample")):
        return BlockId.KT
    if any(k in text for k in ("embed", "gatherv2", "input_ids")):
        return BlockId.KI
    if any(k in text for k in ("gating", "routing", "dispatch", "combine", "topksoftmax")):
        return BlockId.KE
    if any(k in text for k in ("groupedmatmul", "mega_moe", "fuseep", "swiglu", "moe_ffn")):
        return BlockId.KM
    if any(k in text for k in ("attention", "mla", "fia", "oproj", "o_proj", "indexer", "rope")):
        return BlockId.KA
    if any(k in text for k in ("rmsnorm", "layernorm", "residual", "allreduce", "hcom")):
        return BlockId.KD
    if task_type.upper() == "HCCL":
        return BlockId.KE
    return None


def _parse_float(
    row: Mapping[str, str],
    keys: Sequence[str],
    default: float = 0.0,
) -> float:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip() not in ("", "N/A", "-"):
            try:
                return float(val)
            except ValueError:
                continue
    return default


def _parse_optional_float(
    row: Mapping[str, str],
    keys: Sequence[str],
) -> Optional[float]:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip() not in ("", "N/A", "-"):
            try:
                return float(val)
            except ValueError:
                continue
    return None


def _read_csv_rows_with_fallback(path: Path) -> Tuple[List[Dict[str, str]], str]:
    """Read CSV with ``utf-8-sig`` first and safe encoding fallbacks (gb18030 / latin-1)."""
    last_exc: Optional[Exception] = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                rows = [
                    {
                        (k.strip() if isinstance(k, str) else k): v
                        for k, v in row.items()
                        if k is not None
                    }
                    for row in reader
                ]
            return rows, enc
        except UnicodeDecodeError as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Failed to decode CSV '{path}': {last_exc}")


def _resolve_msprof_mode(csv_path: Path, mode: str) -> str:
    norm = mode.strip().lower()
    if norm in ("mock", "npu"):
        return norm
    if norm != "auto":
        raise ValueError(f"Unsupported mode '{mode}' (expected 'auto', 'mock', or 'npu')")
    try:
        if csv_path.resolve() == default_sample_csv_path().resolve():
            return "mock"
    except OSError:
        pass
    if "mock" in csv_path.name.lower():
        return "mock"
    return "npu"


def analyze_op_summary_csv(
    csv_path: str | Path,
    *,
    context_tier: str = "8K",
    steps: int = 1,
    mode: str = "auto",
    sol_config: Optional[A3SOLConfig] = None,
) -> Dict[str, Any]:
    """Parse an Ascend ``op_summary.csv`` and compute block, hardware, and SOL metrics."""
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    path = Path(csv_path)
    resolved_mode = _resolve_msprof_mode(path, mode)
    rows, detected_encoding = _read_csv_rows_with_fallback(path)

    block_us: Dict[str, float] = {b.value: 0.0 for b in BlockId}
    block_counts: Dict[str, int] = {b.value: 0 for b in BlockId}
    block_us[UNCLASSIFIED_BUCKET] = 0.0
    block_counts[UNCLASSIFIED_BUCKET] = 0

    total_op_us = 0.0
    total_wait_us = 0.0
    hccl_us = 0.0
    hccl_wait_us = 0.0

    # Direct hardware core time columns from real CANN msprof
    aicore_time_us = 0.0
    aiv_time_us = 0.0

    # Overlapping intra-op pipe active microsecond accumulators
    aic_us = 0.0
    aiv_us = 0.0
    mte2_us = 0.0
    mte3_us = 0.0

    # Timeline gap bubble estimation
    parsed_spans: List[Tuple[float, float]] = []

    for row in rows:
        op_name = row.get("Op Name", row.get("Name", ""))
        op_type = row.get("OP Type", row.get("Op Type", ""))
        task_type = row.get("Task Type", "")

        aic_col = _parse_optional_float(row, ("aicore_time(us)", "aic_time(us)"))
        aiv_col = _parse_optional_float(row, ("aiv_time(us)", "aiv_vec_time(us)"))
        dur_col = _parse_optional_float(
            row, ("Task Duration(us)", "Duration(us)", "duration_us", "Task Duration")
        )
        if dur_col is not None and dur_col > 0.0:
            dur_us = dur_col
        elif aic_col is not None or aiv_col is not None:
            # Prefer real CANN aicore_time(us) / aiv_time(us) when Task Duration is absent/zero
            if task_type.upper() == "MIX_AIC" and aic_col is not None and aiv_col is not None:
                dur_us = max(aic_col, aiv_col)
            else:
                dur_us = max(aic_col or 0.0, 0.0) + max(aiv_col or 0.0, 0.0)
        else:
            dur_us = 0.0

        wait_us = _parse_float(row, ("Task Wait Time(us)", "Wait Time(us)"))
        start_us = _parse_float(row, ("Task Start Time(us)", "Start Time(us)"))

        aic_r = _parse_float(row, ("aic_mac_ratio", "mac_ratio"))
        aiv_r = _parse_float(row, ("aiv_vec_ratio", "vec_ratio"))
        mte2_r = max(
            _parse_float(row, ("aic_mte2_ratio", "mte2_ratio")),
            _parse_float(row, ("aiv_mte2_ratio",)),
        )
        mte3_r = max(
            _parse_float(row, ("aic_mte3_ratio", "mte3_ratio")),
            _parse_float(row, ("aiv_mte3_ratio",)),
        )

        bid = classify_op_to_block(op_name, op_type, task_type)
        bucket_key = bid.value if bid is not None else UNCLASSIFIED_BUCKET
        block_us[bucket_key] += dur_us
        block_counts[bucket_key] += 1

        total_op_us += dur_us
        total_wait_us += wait_us

        is_hccl = (
            task_type.upper() == "HCCL"
            or "hcom" in op_name.lower()
            or "distribute" in op_name.lower()
        )
        if is_hccl:
            hccl_us += dur_us
            hccl_wait_us += wait_us

        if aic_col is not None:
            aicore_time_us += aic_col
            aic_base = aic_col
        else:
            aic_base = dur_us
        if aiv_col is not None:
            aiv_time_us += aiv_col
            aiv_base = aiv_col
        else:
            aiv_base = dur_us

        # Intra-op pipe active times (overlapping pipes inside each kernel)
        if aic_col is not None and aic_r == 0.0 and task_type.upper() in ("AI_CORE", "MIX_AIC"):
            aic_us += aic_col
        else:
            aic_us += aic_base * aic_r

        if aiv_col is not None and aiv_r == 0.0 and task_type.upper() in ("AI_VECTOR_CORE", "MIX_AIC"):
            aiv_us += aiv_col
        else:
            aiv_us += aiv_base * aiv_r

        mte_base = max(aic_col or 0.0, aiv_col or 0.0) if (aic_col is not None or aiv_col is not None) else dur_us
        mte2_us += mte_base * mte2_r
        mte3_us += mte_base * mte3_r

        if start_us > 0 or dur_us > 0:
            parsed_spans.append((start_us, start_us + dur_us))

    # Compute wall span & inter-op timeline gap bubble (non-overlapping with kernel execution)
    gap_bubble_us = 0.0
    wall_span_us = total_op_us
    if parsed_spans:
        parsed_spans.sort(key=lambda x: x[0])
        wall_span_us = max(e for _, e in parsed_spans) - parsed_spans[0][0]
        cur_end = parsed_spans[0][1]
        for s, e in parsed_spans[1:]:
            if s > cur_end:
                gap_bubble_us += s - cur_end
            if e > cur_end:
                cur_end = e

    # Keep pipe_bubble cleanly separated from intra-op pipe utilization metrics
    pipe_bubble_us = max(total_wait_us, gap_bubble_us)
    wall_denom_us = max(wall_span_us, total_op_us, 1e-9)
    op_denom_us = max(total_op_us, 1e-9)

    block_breakdown: Dict[str, Dict[str, Any]] = {}
    for bucket_key in [b.value for b in BlockId] + [UNCLASSIFIED_BUCKET]:
        us = block_us[bucket_key]
        block_breakdown[bucket_key] = {
            "op_count": block_counts[bucket_key],
            "duration_us": round(us, 3),
            "per_step_duration_us": round(us / steps, 3),
            "share_pct": round((us / total_op_us) * 100.0, 2) if total_op_us > 0 else 0.0,
        }

    compute_busy_us = max(0.0, wall_span_us - gap_bubble_us - hccl_us)
    hw_breakdown = {
        # Overlapping intra-op pipe utilization (relative to kernel execution time)
        "aic_active_us": round(aic_us, 3),
        "aic_share_pct": round((aic_us / op_denom_us) * 100.0, 2),
        "aiv_active_us": round(aiv_us, 3),
        "aiv_share_pct": round((aiv_us / op_denom_us) * 100.0, 2),
        "mte2_active_us": round(mte2_us, 3),
        "mte2_share_pct": round((mte2_us / op_denom_us) * 100.0, 2),
        "mte3_active_us": round(mte3_us, 3),
        "mte3_share_pct": round((mte3_us / op_denom_us) * 100.0, 2),
        "aicore_time_us": round(aicore_time_us, 3),
        "aiv_time_us": round(aiv_time_us, 3),
        "intra_op_pipe_util_pct": {
            "denominator": "total_op_duration_us (pipes overlap inside kernels)",
            "aic_pct": round((aic_us / op_denom_us) * 100.0, 2),
            "aiv_pct": round((aiv_us / op_denom_us) * 100.0, 2),
            "mte2_pct": round((mte2_us / op_denom_us) * 100.0, 2),
            "mte3_pct": round((mte3_us / op_denom_us) * 100.0, 2),
        },
        # Inter-op timeline bubble & HCCL (relative to wall_span_us, kept separate from intra-op pipes)
        "task_wait_us": round(total_wait_us, 3),
        "timeline_gap_us": round(gap_bubble_us, 3),
        "pipe_bubble_us": round(pipe_bubble_us, 3),
        "pipe_bubble_pct": round((pipe_bubble_us / wall_denom_us) * 100.0, 2),
        "hccl_total_us": round(hccl_us, 3),
        "hccl_wait_us": round(hccl_wait_us, 3),
        "hccl_share_pct": round((hccl_us / wall_denom_us) * 100.0, 2),
        "timeline_partition_us": {
            "denominator": "wall_span_us (non-overlapping wall-clock partition)",
            "compute_busy_us": round(compute_busy_us, 3),
            "hccl_busy_us": round(hccl_us, 3),
            "inter_op_gap_us": round(gap_bubble_us, 3),
        },
    }

    total_wall_ms = wall_span_us / 1000.0
    measured_step_ms = (wall_span_us / steps) / 1000.0
    sol = compute_a3_sol_lower_bound(context_tier=context_tier, config=sol_config)
    sol_efficiency_pct = (
        (sol.sol_lower_bound_ms / measured_step_ms) * 100.0 if measured_step_ms > 0 else 0.0
    )
    exceeds_sol = measured_step_ms < sol.sol_lower_bound_ms * 0.95
    is_mock = resolved_mode == "mock"

    return {
        "mode": resolved_mode,
        "evidence_class": "synthetic_mock" if is_mock else "hardware_npu",
        "hardware_verified": not is_mock,
        "approvable": False if is_mock else (not exceeds_sol),
        "source_csv": str(path),
        "csv_encoding": detected_encoding,
        "steps": steps,
        "num_ops": len(rows),
        "total_op_duration_us": round(total_op_us, 3),
        "wall_span_us": round(wall_span_us, 3),
        "total_wall_span_ms": round(total_wall_ms, 4),
        "measured_step_ms": round(measured_step_ms, 4),
        "block_breakdown": block_breakdown,
        "hardware_breakdown": hw_breakdown,
        "a3_sol": sol.to_dict(),
        "sol_efficiency_pct": round(sol_efficiency_pct, 2),
        "exceeds_physical_sol": exceeds_sol,
    }


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render msprof + A3 SOL analysis into a concise Markdown report."""
    banner = (
        "> **[SYNTHETIC MOCK — NOT HARDWARE VERIFIED / NOT APPROVABLE]**"
        if not summary.get("hardware_verified", False)
        else "> **[HARDWARE NPU — HARDWARE VERIFIED]**"
    )
    lines: List[str] = [
        "# Atlas 800T A3 (16 Dies) msprof & SOL Analysis Report",
        "",
        banner,
        "",
        f"- **Mode**: `{summary['mode']}` | **Evidence Class**: `{summary['evidence_class']}` | "
        f"**Hardware Verified**: `{summary['hardware_verified']}` | **Approvable**: `{summary['approvable']}`",
        f"- **Source CSV**: `{summary['source_csv']}` (`encoding={summary.get('csv_encoding', 'utf-8')}`)",
        f"- **Operators Parsed**: `{summary['num_ops']}` | **Captured Steps**: `{summary.get('steps', 1)}`",
        f"- **Per-Step Decode Span**: `{summary['measured_step_ms']:.4f} ms` "
        f"(total trace wall span: `{summary['wall_span_us']:.1f} us` / `{summary.get('steps', 1)}` steps)",
        f"- **Context Tier**: `{summary['a3_sol']['context_tier']}` (`{summary['a3_sol']['context_len']}` tokens)",
        f"- **Atlas 800T A3 16-Die SOL Lower Bound**: `{summary['a3_sol']['sol_lower_bound_ms']:.4f} ms` "
        f"(Non-overlapped roof: `{summary['a3_sol']['sol_non_overlapped_ms']:.4f} ms`)",
        f"- **Achieved SOL Efficiency**: `{summary['sol_efficiency_pct']:.2f}%`",
        "",
        "## 1. Per-Block Time Breakdown",
        "",
        "| Block | Op Count | Total Duration (us) | Per-Step (us) | Share (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for bid, stats in summary["block_breakdown"].items():
        lines.append(
            f"| `{bid}` | {stats['op_count']} | {stats['duration_us']:.2f} | "
            f"{stats.get('per_step_duration_us', stats['duration_us']):.2f} | {stats['share_pct']:.2f}% |"
        )

    hw = summary["hardware_breakdown"]
    lines.extend(
        [
            "",
            "## 2. Ascend NPU Pipe & Communication Breakdown",
            "",
            "### 2a. Intra-Op Pipe Utilization (Overlapping Pipes, % of Total Op Execution)",
            "",
            "| Pipe Metric | Active Time (us) | Intra-Op Util (%) |",
            "|---|---:|---:|",
            f"| AIC (Cube Compute) | {hw['aic_active_us']:.2f} | {hw['aic_share_pct']:.2f}% |",
            f"| AIV (Vector Compute) | {hw['aiv_active_us']:.2f} | {hw['aiv_share_pct']:.2f}% |",
            f"| MTE2 (GM -> UB/L1 Load) | {hw['mte2_active_us']:.2f} | {hw['mte2_share_pct']:.2f}% |",
            f"| MTE3 (UB/L1 -> GM Store) | {hw['mte3_active_us']:.2f} | {hw['mte3_share_pct']:.2f}% |",
            "",
            "### 2b. Inter-Op Timeline Bubble & HCCL (% of Wall Span, Separate from Intra-Op Pipes)",
            "",
            "| Timeline Metric | Time (us) | Share of Wall Span (%) |",
            "|---|---:|---:|",
            f"| Pipe Bubble (max(wait={hw.get('task_wait_us', 0.0):.1f}, gap={hw.get('timeline_gap_us', 0.0):.1f})) | {hw['pipe_bubble_us']:.2f} | {hw['pipe_bubble_pct']:.2f}% |",
            f"| HCCL Comm Total (Wait={hw['hccl_wait_us']:.1f} us) | {hw['hccl_total_us']:.2f} | {hw['hccl_share_pct']:.2f}% |",
            "",
            "## 3. Atlas 800T A3 16-Die SOL Assumptions",
            "",
            f"- Aggregate HBM BW: `{summary['a3_sol']['aggregate_hbm_bw_gbps']:.1f} GB/s` "
            f"(`{summary['a3_sol']['assumptions']['num_dies']}` Dies x "
            f"`{summary['a3_sol']['assumptions']['per_die_hbm_bw_gbps']:.1f} GB/s`)",
            f"- Weight HBM Floor: `{summary['a3_sol']['t_weight_hbm_ms']:.4f} ms` "
            f"(`{summary['a3_sol']['weight_read_gb']:.2f} GB` active weights/step)",
            f"- KV Cache HBM Floor: `{summary['a3_sol']['t_kv_hbm_ms']:.4f} ms` "
            f"(`{summary['a3_sol']['kv_read_gb']:.4f} GB` KV read/step)",
            f"- HCCS/HCCL Comm Floor: `{summary['a3_sol']['t_comm_ms']:.4f} ms` "
            f"(`{summary['a3_sol']['assumptions']['comm_volume_mb_per_step']} MB` @ "
            f"`{summary['a3_sol']['assumptions']['hccs_eff_comm_bw_gbps']} GB/s`)",
            f"- Fixed Launch Overhead Floor: `{summary['a3_sol']['fixed_launch_overhead_ms']:.4f} ms`",
        ]
    )
    return "\n".join(lines) + "\n"


def default_sample_csv_path() -> Path:
    return Path(__file__).resolve().parent / "sample_data" / "dsv41_decode_mock_op_summary.csv"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parse msprof op_summary.csv and compute Atlas 800T A3 16-Die SOL breakdown."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=str(default_sample_csv_path()),
        help="Path to msprof op_summary.csv (defaults to built-in DSV4.1-Flash mock sample).",
    )
    parser.add_argument(
        "--context",
        type=str,
        default="8K",
        help="Context length tier (1K, 8K, 32K, 128K) for SOL calculation.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="Number of decode steps captured in the msprof CSV (normalizes wall span to per-step).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("auto", "mock", "npu"),
        default="auto",
        help="Evidence provenance mode ('auto' marks built-in/mock CSVs as synthetic_mock).",
    )
    parser.add_argument("--num-dies", type=int, default=16)
    parser.add_argument("--per-die-hbm-bw-gbps", type=float, default=1600.0)
    parser.add_argument("--active-weight-gb", type=float, default=34.0)
    parser.add_argument("--comm-volume-mb", type=float, default=48.0)
    parser.add_argument("--hccs-bw-gbps", type=float, default=200.0)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--output-md", type=str, default=None)
    args = parser.parse_args(argv)

    sol_cfg = A3SOLConfig(
        num_dies=args.num_dies,
        per_die_hbm_bw_gbps=args.per_die_hbm_bw_gbps,
        active_weight_gb_per_step=args.active_weight_gb,
        comm_volume_mb_per_step=args.comm_volume_mb,
        hccs_eff_comm_bw_gbps=args.hccs_bw_gbps,
    )
    summary = analyze_op_summary_csv(
        args.csv,
        context_tier=args.context,
        steps=args.steps,
        mode=args.mode,
        sol_config=sol_cfg,
    )
    md = render_markdown_report(summary)

    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.output_md:
        Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_md).write_text(md, encoding="utf-8")

    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
