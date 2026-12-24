"""msprof ``op_summary.csv`` parser and Atlas 800T A3 16-Die SOL analyzer CLI.

Parses Ascend CANN ``msprof`` ``op_summary.csv`` traces and produces structured
JSON + Markdown reports containing:
  1. Per-Block (``KI``, ``KD``, ``KDH``, ``KE``, ``KA``, ``KM``, ``KH``, ``KT``)
     compute time breakdown plus a separate ``comm`` bucket (HCCL collectives),
     and an ``unclassified`` bucket with operator-family decomposition;
  2. Hardware execution breakdown: AIC (Cube), AIV (Vector), MTE2 (load),
     MTE3 (store), Pipe Bubble (wait/inter-op gap), and HCCL wait duration;
     intra-op pipe numerators exclude communication rows;
  3. Atlas 800T A3 (8 cards x 2 Dies = 16 Dies) theoretical HBM bandwidth &
     communication Speed-of-Light (SOL) lower bound with explicit configurable
     assumptions.

Dedup contract: real CANN traces emit a communication collective twice -- once
as an ``hcom_*`` summary row (``Stream ID=N/A``) and once as an ``AivKernel``
execution row with the same ``(Device_id, Task Start Time(us),
Task Duration(us), OP Type)``. The parser keeps the ``hcom_*`` summary row and
drops the duplicate ``AivKernel`` row so each collective is counted once.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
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


COMM_BUCKET = "comm"
UNCLASSIFIED_BUCKET = "unclassified"

# DSpark draft workers run their 3 draft layers and draft head on a secondary
# decode stream. On a 12-23 real A3 decode trace the secondary stream carried
# 6 SparseFlashMla ops (3 draft layers x 2 steps), vs 80 on the target stream;
# core-op counts alone identify it without hardcoding stream ids. Any other
# stream carrying a small minority (<=25%) of the dominant stream's layer-core
# ops is treated as a draft stream.
DRAFT_STREAM_CORE_OP_TYPES = frozenset(
    {"sparseflashmla", "moegatingtopk", "groupedmatmul"}
)
DRAFT_STREAM_MAX_CORE_RATIO = 0.25

# LM head projection emits a logits shard whose feature dimension is the vocab
# (or vocab / attention-TP). In the real 1017-w4a8 16-Die decode trace the
# target LM head is MatMulV2 4,5120;320,4040,16,16 -> 4,64640 (64640 = 129280/2),
# while hidden/FFN projections top out at 25600/16384. Use a conservative
# feature-dimension floor plus name-based matching for other TP shards.
LM_HEAD_MIN_OUTPUT_DIM = 32768


def _get_str(row: Mapping[str, str], *keys: str) -> str:
    for key in keys:
        val = row.get(key)
        if val is not None and str(val).strip() not in ("", "N/A", "NA", "None"):
            return str(val).strip()
    return ""


def is_comm_row(row: Mapping[str, str]) -> bool:
    """Return True for HCCL communication rows (summary or execution rows)."""
    task_type = _get_str(row, "Task Type").upper()
    op_type = _get_str(row, "OP Type", "Op Type").lower()
    op_name = _get_str(row, "Op Name", "Name").lower()
    return (
        task_type in ("COMMUNICATION", "HCCL")
        or op_type.startswith("hcom_")
        or op_name.startswith("hcom_")
    )


def _comm_dedup_key(row: Mapping[str, str]) -> Tuple[str, str, str, str]:
    return (
        _get_str(row, "Device_id"),
        _get_str(row, "Task Start Time(us)", "Start Time(us)"),
        _get_str(row, "Task Duration(us)", "Duration(us)", "duration_us", "Task Duration"),
        _get_str(row, "OP Type", "Op Type"),
    )


def _row_duration_us(row: Mapping[str, str]) -> float:
    """Best-effort row duration using the same fallback rules as the analyzer."""
    aic_col = _parse_optional_float(row, ("aicore_time(us)", "aic_time(us)"))
    aiv_col = _parse_optional_float(row, ("aiv_time(us)", "aiv_vec_time(us)"))
    dur_col = _parse_optional_float(
        row, ("Task Duration(us)", "Duration(us)", "duration_us", "Task Duration")
    )
    if dur_col is not None and dur_col > 0.0:
        return dur_col
    if aic_col is not None or aiv_col is not None:
        task_type = _get_str(row, "Task Type").upper()
        if task_type == "MIX_AIC" and aic_col is not None and aiv_col is not None:
            return max(aic_col, aiv_col)
        return max(aic_col or 0.0, 0.0) + max(aiv_col or 0.0, 0.0)
    return 0.0


def _dedup_comm_rows(
    rows: Sequence[Mapping[str, str]],
) -> Tuple[List[Mapping[str, str]], Dict[str, Any]]:
    """Drop duplicate HCCL rows while keeping every collective counted once.

    Real CANN traces emit each collective as an ``hcom_*`` summary row plus an
    ``AivKernel`` execution row with identical start/duration/OP Type. Only
    rows classified as communication are grouped, so legitimately repeated
    compute ops are never collapsed.
    """
    duration_before = sum(_row_duration_us(r) for r in rows)
    groups: Dict[Tuple[str, str, str, str], List[Mapping[str, str]]] = (
        collections.defaultdict(list)
    )
    for row in rows:
        if is_comm_row(row):
            groups[_comm_dedup_key(row)].append(row)

    dropped_ids: set[int] = set()
    duplicate_groups = 0
    for group in groups.values():
        if len(group) <= 1:
            continue
        duplicate_groups += 1
        # Prefer the hcom_* summary row over the AivKernel execution detail row.
        ordered = sorted(
            group,
            key=lambda r: 0 if "hcom" in _get_str(r, "Op Name", "Name").lower() else 1,
        )
        for duplicate in ordered[1:]:
            dropped_ids.add(id(duplicate))

    deduped = [row for row in rows if id(row) not in dropped_ids]
    duration_after = sum(_row_duration_us(r) for r in deduped)
    removed = duration_before - duration_after
    stats: Dict[str, Any] = {
        "enabled": True,
        "method": (
            "communication rows grouped by (Device_id, Task Start Time(us), "
            "Task Duration(us), OP Type); keep hcom_* summary over AivKernel duplicate"
        ),
        "duplicate_groups_removed": duplicate_groups,
        "duplicate_rows_removed": len(dropped_ids),
        "rows_before": len(rows),
        "rows_after": len(deduped),
        "duration_before_us": round(duration_before, 3),
        "duration_removed_us": round(removed, 3),
        "duration_after_us": round(duration_after, 3),
    }
    return deduped, stats


def _detect_draft_streams(rows: Sequence[Mapping[str, str]]) -> Dict[str, Any]:
    """Identify DSpark draft streams by secondary-stream layer-core op counts."""
    core_counts: collections.Counter[str] = collections.Counter()
    for row in rows:
        if is_comm_row(row):
            continue
        stream_id = _get_str(row, "Stream ID")
        if not stream_id or stream_id.upper() in ("N/A", "NA", "NONE"):
            continue
        op_type = _get_str(row, "OP Type", "Op Type").lower()
        if op_type in DRAFT_STREAM_CORE_OP_TYPES:
            core_counts[stream_id] += 1
    if not core_counts:
        return {
            "main_stream": None,
            "draft_streams": [],
            "core_op_counts_by_stream": {},
            "rule": "no layer-core ops with stream ids; draft classification falls back to op names",
        }
    ordered = core_counts.most_common()
    main_stream, main_count = ordered[0]
    threshold = max(1, int(main_count * DRAFT_STREAM_MAX_CORE_RATIO))
    draft_streams = sorted(
        sid for sid, count in ordered if sid != main_stream and 0 < count <= threshold
    )
    return {
        "main_stream": main_stream,
        "draft_streams": draft_streams,
        "core_op_counts_by_stream": dict(ordered),
        "core_op_types": sorted(DRAFT_STREAM_CORE_OP_TYPES),
        "rule": (
            "non-comm stream other than dominant layer-core stream carrying "
            f"<= {DRAFT_STREAM_MAX_CORE_RATIO:.0%} of its SparseFlashMla/MoeGatingTopK/GroupedMatmul count"
        ),
    }


def _parse_shape_dims(text: str) -> List[int]:
    if not text:
        return []
    return [int(x) for x in re.findall(r"\d+", str(text))]


def _is_lm_head_op(op_name: str, op_type: str, output_shapes: str = "") -> bool:
    """Match LM head / vocab projection ops without relying on fragile names."""
    text = f"{op_name} {op_type}".lower()
    if any(k in text for k in ("lmhead", "lm_head", "vocab_proj", "vocabproj")):
        return True
    if "matmul" in op_type.lower():
        dims = _parse_shape_dims(output_shapes)
        if dims and max(dims) >= LM_HEAD_MIN_OUTPUT_DIM:
            return True
    return False


def classify_op_to_block(
    op_name: str,
    op_type: str,
    task_type: str = "",
    output_shapes: str = "",
) -> Optional[BlockId]:
    """Map a non-communication op_summary row to a compute block, or ``None``.

    Communication rows (``is_comm_row``) must be separated into ``comm`` before
    calling this function; they no longer map to ``KD`` or ``KE``.
    Rules are ordered from most specific to broadest:
      - DSpark/draft markers (name based; draft-stream ops are also handled by
        the caller via ``_detect_draft_streams``) -> KDH.
      - LM head / vocab projection (name or large vocab-dim matmul) -> KH.
      - Sampler / speculative verify accept/output-token glue -> KT.
      - Embedding -> KI; MoE routing/dispatch/combine shell -> KE;
        grouped GEMM / SwiGLU experts -> KM; attention/MLA/indexer/RoPE -> KA;
        RMSNorm/residual spine -> KD.
    """
    text = f"{op_name} {op_type}".lower()

    # Real decode trace evidence: ``_fused_correct_drafts_and_bonus_kernel``
    # (DSpark verify correction), ``_markov_sample_partial_kernel`` /
    # ``_markov_sample_finish_kernel`` (DSpark Markov draft sampling, normally
    # already captured by the draft-stream rule), and mock ``dspark_draft_*``.
    if any(k in text for k in ("dspark", "draft", "mtp", "markov")):
        return BlockId.KDH
    # Real decode trace: target LM head MatMulV2 ``4,5120;320,4040,16,16 ->
    # 4,64640`` (vocab shard 64640 = 129280/2); prefill ``1,64640``.
    if _is_lm_head_op(op_name, op_type, output_shapes):
        return BlockId.KH
    # Real decode stream-45 verify glue: ``_row_argmax_kernel`` (over 4x129280
    # logits), ``_build_out_tokens_kernel``, ``_finalize_accept_lens_kernel``;
    # mock sample ``sampler_TopKTopPSample``. All belong to KT per block spec
    # (Logits -> Top-K/Top-P / Spec Verify).
    if any(
        k in text
        for k in (
            "topk_topp",
            "topktopp",
            "sampler",
            "sample",
            "argmax",
            "accept_len",
            "out_tokens",
        )
    ):
        return BlockId.KT
    if any(k in text for k in ("embed", "gatherv2", "input_ids")):
        return BlockId.KI
    if any(k in text for k in ("gating", "routing", "dispatch", "combine", "topksoftmax")):
        return BlockId.KE
    if any(k in text for k in ("groupedmatmul", "mega_moe", "fuseep", "swiglu", "moe_ffn")):
        return BlockId.KM
    if any(k in text for k in ("attention", "mla", "fia", "oproj", "o_proj", "indexer", "rope")):
        return BlockId.KA
    if any(k in text for k in ("rmsnorm", "layernorm", "residual")):
        return BlockId.KD
    return None


def _unclassified_family(op_name: str, op_type: str, task_type: str = "") -> str:
    """Bucket unclassified ops into auditable families instead of guessing blocks.

    Observed on the real decode trace: ``matmul`` covers MatMulV2 /
    QuantBatchMatmulV3 / TransposeBatchMatMul / BatchMatMulV2 not mapped to
    KH/KM; ``mhc`` covers MhcPreSinkhornV2 / MhcPost / ``_mhc_combine_kernel``;
    ``attention_glue`` covers rotary/compressor/SWA/KV-scatter/padding glue
    whose exact block (KA vs KD) is not asserted without further evidence;
    remaining vector/CPU kernels are kept as ``vector_glue`` / ``cpu_glue``.
    """
    text = f"{op_name} {op_type}".lower()
    if "mhc" in text or "sinkhorn" in text:
        return "mhc"
    if "matmul" in op_type.lower():
        return "matmul"
    # InplacePartialRotaryMul, CompressorV2, _zero_dead_attn_rows_by_loc_kernel,
    # _fill_padded_rows_kernel, _scatter_dsv41_bf16_rows_kernel, metadata ops.
    if any(
        k in text
        for k in (
            "rotary",
            "compressor",
            "swa",
            "zero_dead_attn",
            "fill_padded",
            "scatter_dsv41",
            "metadata",
        )
    ):
        return "attention_glue"
    tt = task_type.upper()
    if tt == "AI_CPU":
        return "cpu_glue"
    if tt in ("AI_VECTOR_CORE", "MIX_AIV"):
        return "vector_glue"
    return "other"


def _comm_collective_label(op_type: str, op_name: str) -> str:
    label = op_type.strip() or op_name.strip()
    return label or "unknown"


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
    raw_rows, detected_encoding = _read_csv_rows_with_fallback(path)
    rows, dedup_stats = _dedup_comm_rows(raw_rows)
    draft_info = _detect_draft_streams(rows)
    draft_streams = set(draft_info.get("draft_streams", []))

    block_us: Dict[str, float] = {b.value: 0.0 for b in BlockId}
    block_counts: Dict[str, int] = {b.value: 0 for b in BlockId}
    for key in (COMM_BUCKET, UNCLASSIFIED_BUCKET):
        block_us[key] = 0.0
        block_counts[key] = 0

    comm_collective: Dict[str, List[Any]] = {}
    unclassified_family_us: Dict[str, float] = collections.defaultdict(float)
    unclassified_family_cnt: collections.Counter[str] = collections.Counter()
    unclassified_family_ops: Dict[str, Dict[Tuple[str, str], List[Any]]] = (
        collections.defaultdict(dict)
    )

    total_op_us = 0.0
    total_wait_us = 0.0
    hccl_us = 0.0
    hccl_wait_us = 0.0

    # Direct hardware core time columns from real CANN msprof (compute rows only)
    aicore_time_us = 0.0
    aiv_time_us = 0.0

    # Overlapping intra-op pipe active microsecond accumulators (compute rows only)
    aic_us = 0.0
    aiv_us = 0.0
    mte2_us = 0.0
    mte3_us = 0.0

    # Timeline gap bubble estimation (uses all deduplicated rows, comm included)
    parsed_spans: List[Tuple[float, float]] = []

    for row in rows:
        op_name = row.get("Op Name", row.get("Name", "")) or ""
        op_type = row.get("OP Type", row.get("Op Type", "")) or ""
        task_type = row.get("Task Type", "") or ""
        output_shapes = row.get("Output Shapes", "") or ""
        stream_id = _get_str(row, "Stream ID")

        aic_col = _parse_optional_float(row, ("aicore_time(us)", "aic_time(us)"))
        aiv_col = _parse_optional_float(row, ("aiv_time(us)", "aiv_vec_time(us)"))
        dur_us = _row_duration_us(row)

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

        is_comm = is_comm_row(row)
        if is_comm:
            bucket_key = COMM_BUCKET
        elif stream_id in draft_streams:
            # Draft stream rows include draft layers, draft LM head/embedding
            # and Markov sampling; keep them in KDH so draft cost is isolated.
            bucket_key = BlockId.KDH.value
        else:
            bid = classify_op_to_block(
                op_name, op_type, task_type, output_shapes=output_shapes
            )
            bucket_key = bid.value if bid is not None else UNCLASSIFIED_BUCKET

        block_us[bucket_key] += dur_us
        block_counts[bucket_key] += 1

        if is_comm:
            label = _comm_collective_label(op_type, op_name)
            acc = comm_collective.setdefault(label, [0, 0.0])
            acc[0] += 1
            acc[1] += dur_us
        elif bucket_key == UNCLASSIFIED_BUCKET:
            family = _unclassified_family(op_name, op_type, task_type)
            unclassified_family_us[family] += dur_us
            unclassified_family_cnt[family] += 1
            op_acc = unclassified_family_ops[family].setdefault(
                (op_type, op_name), [0, 0.0]
            )
            op_acc[0] += 1
            op_acc[1] += dur_us

        total_op_us += dur_us
        total_wait_us += wait_us

        # Existing HCCL timeline accounting: communication summaries plus the
        # MoE dispatch/combine MIX_AIV kernels (names contain "distribute").
        is_hccl = is_comm or ("distribute" in op_name.lower())
        if is_hccl:
            hccl_us += dur_us
            hccl_wait_us += wait_us

        if start_us > 0 or dur_us > 0:
            parsed_spans.append((start_us, start_us + dur_us))

        # Communication rows (including any unmatched COMMUNICATION AivKernel)
        # are excluded from compute pipe numerators.
        if is_comm:
            continue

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
    comm_us = block_us[COMM_BUCKET]
    compute_us = max(total_op_us - comm_us, 0.0)

    def _pct(num: float, denom: float) -> float:
        return round((num / denom) * 100.0, 2) if denom > 0 else 0.0

    block_breakdown: Dict[str, Dict[str, Any]] = {}
    for bucket_key in [b.value for b in BlockId] + [COMM_BUCKET, UNCLASSIFIED_BUCKET]:
        us = block_us[bucket_key]
        block_breakdown[bucket_key] = {
            "op_count": block_counts[bucket_key],
            "duration_us": round(us, 3),
            "per_step_duration_us": round(us / steps, 3),
            "share_pct": _pct(us, total_op_us),
            "share_of_compute_pct": (
                None if bucket_key == COMM_BUCKET else _pct(us, compute_us)
            ),
        }

    comm_by_collective: Dict[str, Dict[str, Any]] = {}
    for label, (count, us) in sorted(
        comm_collective.items(), key=lambda kv: -float(kv[1][1])
    ):
        comm_by_collective[label] = {
            "op_count": int(count),
            "duration_us": round(float(us), 3),
            "per_step_duration_us": round(float(us) / steps, 3),
            "share_pct": _pct(float(us), total_op_us),
        }
    comm_breakdown: Dict[str, Any] = {
        "bucket": COMM_BUCKET,
        "op_count": block_counts[COMM_BUCKET],
        "duration_us": round(comm_us, 3),
        "per_step_duration_us": round(comm_us / steps, 3),
        "share_pct": _pct(comm_us, total_op_us),
        "by_collective": comm_by_collective,
    }

    unclassified_families: Dict[str, Dict[str, Any]] = {}
    for family in sorted(
        unclassified_family_us, key=lambda f: -unclassified_family_us[f]
    ):
        top_ops = sorted(
            unclassified_family_ops[family].items(),
            key=lambda kv: -float(kv[1][1]),
        )[:5]
        unclassified_families[family] = {
            "op_count": int(unclassified_family_cnt[family]),
            "duration_us": round(unclassified_family_us[family], 3),
            "per_step_duration_us": round(unclassified_family_us[family] / steps, 3),
            "share_pct": _pct(unclassified_family_us[family], total_op_us),
            "share_of_unclassified_pct": _pct(
                unclassified_family_us[family], block_us[UNCLASSIFIED_BUCKET]
            ),
            "top_ops": [
                {
                    "op_type": key[0],
                    "op_name": key[1],
                    "op_count": int(val[0]),
                    "duration_us": round(float(val[1]), 3),
                }
                for key, val in top_ops
            ],
        }
    unclassified_breakdown: Dict[str, Any] = {
        "bucket": UNCLASSIFIED_BUCKET,
        "op_count": block_counts[UNCLASSIFIED_BUCKET],
        "duration_us": round(block_us[UNCLASSIFIED_BUCKET], 3),
        "per_step_duration_us": round(block_us[UNCLASSIFIED_BUCKET] / steps, 3),
        "share_pct": _pct(block_us[UNCLASSIFIED_BUCKET], total_op_us),
        "families": unclassified_families,
    }

    compute_busy_us = max(0.0, wall_span_us - gap_bubble_us - hccl_us)
    pipe_denom_us = compute_busy_us if compute_busy_us > 0 else max(compute_us, 1e-9)
    hw_breakdown = {
        "pipe_active_scope": "compute_ops_only (communication/HCCL rows excluded from pipe numerators)",
        "pipe_utilization_denominator_us": round(pipe_denom_us, 3),
        "pipe_utilization_denominator_basis": (
            "compute_busy_us = wall_span_us - timeline_gap_us - hccl_busy_us"
        ),
        "compute_op_duration_us": round(compute_us, 3),
        # Overlapping intra-op pipe utilization (relative to compute-busy wall)
        "aic_active_us": round(aic_us, 3),
        "aic_share_pct": _pct(aic_us, pipe_denom_us),
        "aiv_active_us": round(aiv_us, 3),
        "aiv_share_pct": _pct(aiv_us, pipe_denom_us),
        "mte2_active_us": round(mte2_us, 3),
        "mte2_share_pct": _pct(mte2_us, pipe_denom_us),
        "mte3_active_us": round(mte3_us, 3),
        "mte3_share_pct": _pct(mte3_us, pipe_denom_us),
        "aicore_time_us": round(aicore_time_us, 3),
        "aiv_time_us": round(aiv_time_us, 3),
        "intra_op_pipe_util_pct": {
            "denominator": (
                "compute_busy_us = wall_span_us - timeline_gap_us - hccl_busy_us "
                "(communication rows excluded from active-time numerators)"
            ),
            "denominator_us": round(pipe_denom_us, 3),
            "aic_pct": _pct(aic_us, pipe_denom_us),
            "aiv_pct": _pct(aiv_us, pipe_denom_us),
            "mte2_pct": _pct(mte2_us, pipe_denom_us),
            "mte3_pct": _pct(mte3_us, pipe_denom_us),
        },
        # Inter-op timeline bubble & HCCL (relative to wall_span_us, kept separate from intra-op pipes)
        "task_wait_us": round(total_wait_us, 3),
        "timeline_gap_us": round(gap_bubble_us, 3),
        "pipe_bubble_us": round(pipe_bubble_us, 3),
        "pipe_bubble_pct": _pct(pipe_bubble_us, wall_denom_us),
        "hccl_total_us": round(hccl_us, 3),
        "hccl_wait_us": round(hccl_wait_us, 3),
        "hccl_share_pct": _pct(hccl_us, wall_denom_us),
        "hccl_total_includes_distribute_moe": True,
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
        "num_ops_raw": len(raw_rows),
        "dedup": dedup_stats,
        "total_op_duration_us": round(total_op_us, 3),
        "comm_duration_us": round(comm_us, 3),
        "compute_duration_us": round(compute_us, 3),
        "comm_share_pct": _pct(comm_us, total_op_us),
        "compute_share_pct": _pct(compute_us, total_op_us),
        "wall_span_us": round(wall_span_us, 3),
        "total_wall_span_ms": round(total_wall_ms, 4),
        "measured_step_ms": round(measured_step_ms, 4),
        "block_breakdown": block_breakdown,
        "comm_breakdown": comm_breakdown,
        "unclassified_breakdown": unclassified_breakdown,
        "draft_stream_detection": draft_info,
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
    dedup = summary.get("dedup", {})
    lines: List[str] = [
        "# Atlas 800T A3 (16 Dies) msprof & SOL Analysis Report",
        "",
        banner,
        "",
        f"- **Mode**: `{summary['mode']}` | **Evidence Class**: `{summary['evidence_class']}` | "
        f"**Hardware Verified**: `{summary['hardware_verified']}` | **Approvable**: `{summary['approvable']}`",
        f"- **Source CSV**: `{summary['source_csv']}` (`encoding={summary.get('csv_encoding', 'utf-8')}`)",
        f"- **Operators Parsed**: `{summary['num_ops']}` (deduped from `{summary.get('num_ops_raw', summary['num_ops'])}` raw rows) "
        f"| **Captured Steps**: `{summary.get('steps', 1)}`",
        f"- **HCCL Dedup**: removed `{dedup.get('duplicate_rows_removed', 0)}` duplicate comm rows "
        f"(`{dedup.get('rows_before', summary['num_ops'])}` -> `{dedup.get('rows_after', summary['num_ops'])}`); "
        f"duration `{dedup.get('duration_before_us', 0.0) / 1000.0:.3f} ms` -> "
        f"`{summary['total_op_duration_us'] / 1000.0:.3f} ms` "
        f"(comm `{summary.get('comm_duration_us', 0.0) / 1000.0:.3f} ms`, "
        f"compute `{summary.get('compute_duration_us', 0.0) / 1000.0:.3f} ms`)",
        f"- **Per-Step Decode Span**: `{summary['measured_step_ms']:.4f} ms` "
        f"(total trace wall span: `{summary['wall_span_us']:.1f} us` / `{summary.get('steps', 1)}` steps)",
        f"- **Context Tier**: `{summary['a3_sol']['context_tier']}` (`{summary['a3_sol']['context_len']}` tokens)",
        f"- **Atlas 800T A3 16-Die SOL Lower Bound**: `{summary['a3_sol']['sol_lower_bound_ms']:.4f} ms` "
        f"(Non-overlapped roof: `{summary['a3_sol']['sol_non_overlapped_ms']:.4f} ms`)",
        f"- **Achieved SOL Efficiency**: `{summary['sol_efficiency_pct']:.2f}%`",
        "",
        "## 1. Per-Block Time Breakdown (Dedup Total Share)",
        "",
        "| Block | Op Count | Total Duration (us) | Per-Step (us) | Share of Dedup Total (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for bid, stats in summary["block_breakdown"].items():
        lines.append(
            f"| `{bid}` | {stats['op_count']} | {stats['duration_us']:.2f} | "
            f"{stats.get('per_step_duration_us', stats['duration_us']):.2f} | {stats['share_pct']:.2f}% |"
        )

    comm_bd = summary.get("comm_breakdown", {})
    lines.extend(
        [
            "",
            "### 1b. Communication Bucket (`comm`) by Collective",
            "",
            "| Collective | Op Count | Duration (us) | Per-Step (us) | Share of Dedup Total (%) |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, stats in comm_bd.get("by_collective", {}).items():
        lines.append(
            f"| `{label}` | {stats['op_count']} | {stats['duration_us']:.2f} | "
            f"{stats['per_step_duration_us']:.2f} | {stats['share_pct']:.2f}% |"
        )

    unc_bd = summary.get("unclassified_breakdown", {})
    lines.extend(
        [
            "",
            "### 1c. Unclassified Operator Families",
            "",
            "| Family | Op Count | Duration (us) | Per-Step (us) | Share of Dedup Total (%) | Share of Unclassified (%) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    families = unc_bd.get("families", {})
    if families:
        for family, stats in families.items():
            lines.append(
                f"| `{family}` | {stats['op_count']} | {stats['duration_us']:.2f} | "
                f"{stats['per_step_duration_us']:.2f} | {stats['share_pct']:.2f}% | "
                f"{stats['share_of_unclassified_pct']:.2f}% |"
            )
    else:
        lines.append("| _(none)_ | 0 | 0.00 | 0.00 | 0.00% | 0.00% |")

    hw = summary["hardware_breakdown"]
    lines.extend(
        [
            "",
            "## 2. Ascend NPU Pipe & Communication Breakdown",
            "",
            "### 2a. Intra-Op Pipe Utilization (Overlapping Pipes; Non-Comm Ops, % of Compute-Busy Wall)",
            "",
            f"- Pipe denominator: `{hw.get('pipe_utilization_denominator_us', 0.0):.2f} us` "
            f"({hw.get('pipe_utilization_denominator_basis', 'compute_busy_us')})",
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
