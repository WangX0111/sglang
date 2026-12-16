"""Five hard Phase-0 engineering guards for Ascend A3 resident decode benchmarking.

1. ``ACLGraphSwapTransaction``: enforces
   ``release_decode_cuda_graph -> drop_elastic_cuda_graph_state -> recapture_decode_cuda_graph``
   with default minimal bucket ``cuda_graph_bs_decode=(1,)``.
2. ``WeightLayoutGuard``: locks one physical NPU weight layout per resident session
   and rejects cross-layout swaps that could corrupt storage via ``npu_format_cast`` /
   ``release_mega_moe_stacked_weight`` / ``_release_weight_cache``.
3. ``MultiRankSwapCoordinator``: executes synchronized TP/EP swap transactions
   ``drain -> swap_handles -> barrier -> recapture`` with automatic all-rank
   rollback to baseline if any rank fails (preventing permanent HCCL hang).
4. ``KVSnapshotDriver``: enforces ``--disable-radix-cache``, manages ``1K/8K/32K/128K``
   KV snapshots, reserves a single fixed scratch slot for ``out_cache_loc`` cyclic
   overwrite, freezes ``seq_lens`` / ``seq_lens_cpu`` / ``input_ids`` / ``positions``,
   and detects state drift.
5. ``CompileJitterGuard``: forces ``--enable-torch-compile=False`` and
   ``SGLANG_NPU_ENABLE_STATIC_KERNEL=0`` in Phase 0, pins persistent
   ``TRITON_CACHE_DIR``, and enforces independent pre-timing warmup steps.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .blocks import resolve_sglang_symbol


# ---------------------------------------------------------------------------
# Guard 1: ACLGraph Swap Transaction
# ---------------------------------------------------------------------------


@dataclass
class GraphTransactionRecord:
    """Audit record for one ACLGraph release/drop/recapture transaction."""

    version: str
    buckets: Tuple[int, ...]
    phases_completed: List[str] = field(default_factory=list)
    succeeded: bool = False
    error: Optional[str] = None


class ACLGraphSwapTransaction:
    """Enforces the exact SGLang decode graph swap lifecycle on NPU.

    Mandatory phase order:
      1. ``release_decode_cuda_graph``
      2. ``drop_elastic_cuda_graph_state``
      3. ``recapture_decode_cuda_graph``
    """

    REQUIRED_PHASES: Tuple[str, ...] = (
        "release_decode_cuda_graph",
        "drop_elastic_cuda_graph_state",
        "recapture_decode_cuda_graph",
    )

    def __init__(
        self,
        *,
        cuda_graph_bs_decode: Sequence[int] = (1,),
        release_fn: Optional[Callable[[], Any]] = None,
        drop_elastic_fn: Optional[Callable[[], Any]] = None,
        recapture_fn: Optional[Callable[[Tuple[int, ...]], Any]] = None,
    ) -> None:
        buckets = tuple(int(b) for b in cuda_graph_bs_decode)
        if not buckets or any(b <= 0 for b in buckets):
            raise ValueError(f"Invalid cuda_graph_bs_decode buckets: {buckets}")
        self._buckets = buckets
        self._release_fn = release_fn
        self._drop_elastic_fn = drop_elastic_fn
        self._recapture_fn = recapture_fn
        self._history: List[GraphTransactionRecord] = []

    @property
    def cuda_graph_bs_decode(self) -> Tuple[int, ...]:
        return self._buckets

    @property
    def history(self) -> List[GraphTransactionRecord]:
        return list(self._history)

    @classmethod
    def from_model_runner(
        cls,
        model_runner: Any,
        *,
        cuda_graph_bs_decode: Sequence[int] = (1,),
        release_decode_cuda_graph_fn: Optional[Callable[..., Any]] = None,
        drop_elastic_cuda_graph_state_fn: Optional[Callable[..., Any]] = None,
    ) -> "ACLGraphSwapTransaction":
        """Bind to real SGLang ``ModelRunner`` + ``cuda_graph_setup`` symbols (strict fail-closed).

        Matches real ``ModelRunner`` attributes (``decode_cuda_graph_runner``,
        ``eager_runner``, ``recapture_decode_cuda_graph()``) and module-level
        ``cuda_graph_setup`` functions (``release_decode_cuda_graph``,
        ``drop_elastic_cuda_graph_state``). Never silently skips a missing symbol
        or attribute.
        """
        if not callable(getattr(model_runner, "recapture_decode_cuda_graph", None)):
            raise RuntimeError(
                "Target model_runner lacks callable 'recapture_decode_cuda_graph' (fail-closed)"
            )

        has_runner_release = callable(getattr(model_runner, "release_decode_cuda_graph", None))
        has_runner_drop = callable(getattr(model_runner, "drop_elastic_cuda_graph_state", None))

        need_module_release = release_decode_cuda_graph_fn is not None or not has_runner_release
        need_module_drop = drop_elastic_cuda_graph_state_fn is not None or not has_runner_drop

        if need_module_release or need_module_drop:
            missing_attrs = [
                attr
                for attr in ("decode_cuda_graph_runner", "eager_runner")
                if not hasattr(model_runner, attr)
            ]
            if missing_attrs:
                raise AttributeError(
                    "Target model_runner is missing required ModelRunner graph attribute(s): "
                    f"{', '.join(missing_attrs)} (fail-closed)"
                )

        real_release = release_decode_cuda_graph_fn
        if real_release is None and not has_runner_release:
            real_release = resolve_sglang_symbol(
                "sglang.srt.model_executor.model_runner_components.cuda_graph_setup:release_decode_cuda_graph"
            )
            if real_release is None:
                raise RuntimeError(
                    "Failed to resolve sglang.srt.model_executor.model_runner_components."
                    "cuda_graph_setup:release_decode_cuda_graph (fail-closed; "
                    "pass release_decode_cuda_graph_fn explicitly for mock runners)."
                )

        real_drop = drop_elastic_cuda_graph_state_fn
        if real_drop is None and not has_runner_drop:
            real_drop = resolve_sglang_symbol(
                "sglang.srt.model_executor.model_runner_components.cuda_graph_setup:drop_elastic_cuda_graph_state"
            )
            if real_drop is None:
                raise RuntimeError(
                    "Failed to resolve sglang.srt.model_executor.model_runner_components."
                    "cuda_graph_setup:drop_elastic_cuda_graph_state (fail-closed; "
                    "pass drop_elastic_cuda_graph_state_fn explicitly for mock runners)."
                )

        def _release() -> None:
            if release_decode_cuda_graph_fn is not None:
                release_decode_cuda_graph_fn(
                    decode_runner=model_runner.decode_cuda_graph_runner,
                    eager_runner=model_runner.eager_runner,
                )
            elif has_runner_release:
                model_runner.release_decode_cuda_graph()
            else:
                assert real_release is not None
                real_release(
                    decode_runner=model_runner.decode_cuda_graph_runner,
                    eager_runner=model_runner.eager_runner,
                )

        def _drop() -> None:
            if drop_elastic_cuda_graph_state_fn is not None:
                drop_elastic_cuda_graph_state_fn(
                    decode_runner=model_runner.decode_cuda_graph_runner,
                    eager_runner=model_runner.eager_runner,
                )
                if not getattr(model_runner, "is_draft_worker", False):
                    model_runner.decode_cuda_graph_runner = None
            elif has_runner_drop:
                model_runner.drop_elastic_cuda_graph_state()
            else:
                assert real_drop is not None
                real_drop(
                    decode_runner=model_runner.decode_cuda_graph_runner,
                    eager_runner=model_runner.eager_runner,
                )
                if not getattr(model_runner, "is_draft_worker", False):
                    model_runner.decode_cuda_graph_runner = None

        recap_method = model_runner.recapture_decode_cuda_graph
        try:
            recap_params = inspect.signature(recap_method).parameters
            accepts_buckets = "cuda_graph_bs_decode" in recap_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in recap_params.values()
            )
        except (TypeError, ValueError):
            accepts_buckets = False

        def _recapture(buckets: Tuple[int, ...]) -> None:
            if accepts_buckets:
                recap_method(cuda_graph_bs_decode=buckets)
            else:
                recap_method()

        return cls(
            cuda_graph_bs_decode=cuda_graph_bs_decode,
            release_fn=_release,
            drop_elastic_fn=_drop,
            recapture_fn=_recapture,
        )

    def execute(
        self,
        version: str,
        apply_swap_fn: Callable[[], Any],
    ) -> GraphTransactionRecord:
        """Run the strict release -> drop -> swap -> recapture transaction (fail-closed)."""
        record = GraphTransactionRecord(version=version, buckets=self._buckets)
        try:
            if self._release_fn is None:
                raise RuntimeError(
                    "ACLGraphSwapTransaction cannot execute without release_fn (fail-closed)"
                )
            self._release_fn()
            record.phases_completed.append("release_decode_cuda_graph")

            if self._drop_elastic_fn is None:
                raise RuntimeError(
                    "ACLGraphSwapTransaction cannot execute without drop_elastic_fn (fail-closed)"
                )
            self._drop_elastic_fn()
            record.phases_completed.append("drop_elastic_cuda_graph_state")

            apply_swap_fn()
            record.phases_completed.append("apply_swap")

            if self._recapture_fn is None:
                raise RuntimeError(
                    "ACLGraphSwapTransaction cannot execute without recapture_fn (fail-closed)"
                )
            self._recapture_fn(self._buckets)
            record.phases_completed.append("recapture_decode_cuda_graph")

            record.succeeded = True
            self._history.append(record)
            return record
        except Exception as exc:
            record.succeeded = False
            record.error = str(exc)
            self._history.append(record)
            raise


# ---------------------------------------------------------------------------
# Guard 2: Weight Layout Guard
# ---------------------------------------------------------------------------


class WeightLayout(str, Enum):
    """Physical NPU weight layout contracts for a resident session."""

    FRACTAL_NZ = "FRACTAL_NZ"
    ND_ACL_DISABLED = "ND_ACL_DISABLED"
    ASCEND_FUSEEP = "ASCEND_FUSEEP"
    MEGA_MOE = "MEGA_MOE"


DESTRUCTIVE_LAYOUTS = frozenset({WeightLayout.ASCEND_FUSEEP, WeightLayout.MEGA_MOE})


class WeightLayoutViolationError(RuntimeError):
    """Raised when a candidate attempts a cross-layout or storage-destructive swap."""


class WeightLayoutGuard:
    """Locks a single physical NPU weight layout for the entire resident session.

    Prevents cross-layout swaps that trigger irreversible weight storage transforms
    such as ``npu_format_cast``, ``release_mega_moe_stacked_weight``, or
    ``_release_weight_cache``.
    """

    FORBIDDEN_MUTATION_OPS = frozenset(
        {
            "npu_format_cast",
            "release_mega_moe_stacked_weight",
            "_release_weight_cache",
            "process_fuseep_weights",
            "prepare_mega_moe_arch22_weights",
        }
    )

    def __init__(self, locked_layout: WeightLayout) -> None:
        if not isinstance(locked_layout, WeightLayout):
            locked_layout = WeightLayout(str(locked_layout))
        self._locked_layout = locked_layout
        self._checked_swaps: List[Tuple[str, WeightLayout]] = []

    @property
    def locked_layout(self) -> WeightLayout:
        return self._locked_layout

    @property
    def checked_swaps(self) -> List[Tuple[str, WeightLayout]]:
        return list(self._checked_swaps)

    def validate_swap(
        self,
        candidate_name: str,
        candidate_layout: WeightLayout,
        *,
        mutates_weight_storage: bool = False,
        requested_ops: Sequence[str] = (),
    ) -> None:
        if not isinstance(candidate_layout, WeightLayout):
            candidate_layout = WeightLayout(str(candidate_layout))

        if candidate_layout != self._locked_layout:
            destructive_note = ""
            if (
                candidate_layout in DESTRUCTIVE_LAYOUTS
                or self._locked_layout in DESTRUCTIVE_LAYOUTS
            ):
                destructive_note = (
                    " (cross-switching ASCEND_FUSEEP/MEGA_MOE destroys original weight "
                    "storage via release_mega_moe_stacked_weight/_release_weight_cache)"
                )
            raise WeightLayoutViolationError(
                f"Candidate '{candidate_name}' requires layout {candidate_layout.value}, "
                f"but resident session is locked to {self._locked_layout.value}{destructive_note}."
            )

        if mutates_weight_storage:
            raise WeightLayoutViolationError(
                f"Candidate '{candidate_name}' declares in-place weight storage mutation, "
                f"which is forbidden in a resident session."
            )

        forbidden_hits = [op for op in requested_ops if op in self.FORBIDDEN_MUTATION_OPS]
        if forbidden_hits:
            raise WeightLayoutViolationError(
                f"Candidate '{candidate_name}' invokes forbidden layout-destructive op(s): "
                f"{', '.join(forbidden_hits)}"
            )

        self._checked_swaps.append((candidate_name, candidate_layout))


# ---------------------------------------------------------------------------
# Guard 3: Multi-Rank TP/EP Swap Coordinator
# ---------------------------------------------------------------------------


class SwapRollbackError(RuntimeError):
    """Raised when a multi-rank swap fails on one or more ranks and all ranks roll back."""

    def __init__(
        self,
        message: str,
        *,
        failed_ranks: Dict[int, str],
        rollback_succeeded: bool,
    ) -> None:
        super().__init__(message)
        self.failed_ranks = failed_ranks
        self.rollback_succeeded = rollback_succeeded


@dataclass
class RankEndpoint:
    """Abstraction of one TP/EP worker rank participating in a synchronized swap."""

    rank: int
    drain_fn: Callable[[], Any]
    swap_handle_fn: Callable[[str], Any]
    recapture_fn: Callable[[str], Any]
    rollback_fn: Callable[[], Any]
    active_version: str = "baseline"


@dataclass
class MultiRankSwapReport:
    """Structured result of a coordinated multi-rank swap transaction."""

    version: str
    world_size: int
    phases: List[str]
    succeeded: bool
    rolled_back: bool
    failed_ranks: Dict[int, str] = field(default_factory=dict)


class MultiRankSwapCoordinator:
    """Coordinated TP/EP hot-swap protocol preventing HCCL permanent hangs.

    Protocol: ``drain -> swap_handles -> barrier -> recapture``.
    If ANY rank raises an error during any phase, the coordinator immediately
    rolls ALL ranks back to baseline before re-raising ``SwapRollbackError``.
    """

    def __init__(
        self,
        ranks: Sequence[RankEndpoint],
        *,
        barrier_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        if not ranks:
            raise ValueError("MultiRankSwapCoordinator requires at least one rank")
        self._ranks: List[RankEndpoint] = sorted(ranks, key=lambda r: r.rank)
        self._barrier_fn = barrier_fn
        self._history: List[MultiRankSwapReport] = []

    @property
    def world_size(self) -> int:
        return len(self._ranks)

    @property
    def history(self) -> List[MultiRankSwapReport]:
        return list(self._history)

    def _barrier(self, tag: str) -> None:
        if self._barrier_fn is not None:
            self._barrier_fn(tag)

    def _rollback_all(self) -> bool:
        all_ok = True
        for ep in self._ranks:
            try:
                ep.rollback_fn()
                ep.active_version = "baseline"
            except Exception:
                all_ok = False
        self._barrier("rollback_complete")
        return all_ok

    def swap_all(self, version: str) -> MultiRankSwapReport:
        phases: List[str] = []
        failed_ranks: Dict[int, str] = {}

        # Phase 1: drain
        phases.append("drain")
        for ep in self._ranks:
            try:
                ep.drain_fn()
            except Exception as exc:
                failed_ranks[ep.rank] = f"drain: {exc}"
        if failed_ranks:
            rolled = self._rollback_all()
            report = MultiRankSwapReport(
                version=version,
                world_size=self.world_size,
                phases=phases + ["rollback_all"],
                succeeded=False,
                rolled_back=rolled,
                failed_ranks=failed_ranks,
            )
            self._history.append(report)
            raise SwapRollbackError(
                f"Multi-rank drain failed on ranks {sorted(failed_ranks)}; rolled back all ranks.",
                failed_ranks=failed_ranks,
                rollback_succeeded=rolled,
            )

        # Phase 2: swap_handles
        phases.append("swap_handles")
        for ep in self._ranks:
            try:
                ep.swap_handle_fn(version)
                ep.active_version = version
            except Exception as exc:
                failed_ranks[ep.rank] = f"swap_handles: {exc}"
        if failed_ranks:
            rolled = self._rollback_all()
            report = MultiRankSwapReport(
                version=version,
                world_size=self.world_size,
                phases=phases + ["rollback_all"],
                succeeded=False,
                rolled_back=rolled,
                failed_ranks=failed_ranks,
            )
            self._history.append(report)
            raise SwapRollbackError(
                f"Multi-rank swap_handles failed on ranks {sorted(failed_ranks)}; rolled back all ranks.",
                failed_ranks=failed_ranks,
                rollback_succeeded=rolled,
            )

        # Phase 3: barrier (all ranks agree handles are swapped before recapture)
        phases.append("barrier")
        self._barrier(f"post_swap:{version}")

        # Phase 4: recapture
        phases.append("recapture")
        for ep in self._ranks:
            try:
                ep.recapture_fn(version)
            except Exception as exc:
                failed_ranks[ep.rank] = f"recapture: {exc}"
        if failed_ranks:
            rolled = self._rollback_all()
            report = MultiRankSwapReport(
                version=version,
                world_size=self.world_size,
                phases=phases + ["rollback_all"],
                succeeded=False,
                rolled_back=rolled,
                failed_ranks=failed_ranks,
            )
            self._history.append(report)
            raise SwapRollbackError(
                f"Multi-rank recapture failed on ranks {sorted(failed_ranks)}; rolled back all ranks.",
                failed_ranks=failed_ranks,
                rollback_succeeded=rolled,
            )

        self._barrier(f"post_recapture:{version}")
        report = MultiRankSwapReport(
            version=version,
            world_size=self.world_size,
            phases=phases,
            succeeded=True,
            rolled_back=False,
        )
        self._history.append(report)
        return report


# ---------------------------------------------------------------------------
# Guard 4: KV Snapshot Driver
# ---------------------------------------------------------------------------


CONTEXT_LENGTH_TIERS: Dict[str, int] = {
    "1K": 1024,
    "8K": 8192,
    "32K": 32768,
    "128K": 131072,
}


class KVSnapshotError(RuntimeError):
    """Raised when KV snapshot invariants or anti-drift checks are violated."""


@dataclass
class KVSnapshot:
    """Frozen decode KV snapshot with a single dedicated scratch slot."""

    tier: str
    context_len: int
    scratch_slot: int
    out_cache_loc: int
    seq_lens: List[int]
    seq_lens_cpu: List[int]
    input_ids: List[int]
    positions: List[int]
    prefix_kv_digest: str
    frozen_kv_body: List[float]
    scratch_slot_value: float = 0.0
    write_count: int = 0

    def metadata_fingerprint(self) -> str:
        payload = {
            "tier": self.tier,
            "context_len": self.context_len,
            "scratch_slot": self.scratch_slot,
            "out_cache_loc": self.out_cache_loc,
            "seq_lens": self.seq_lens,
            "seq_lens_cpu": self.seq_lens_cpu,
            "input_ids": self.input_ids,
            "positions": self.positions,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class KVSnapshotDriver:
    """Manages immutable ``1K/8K/32K/128K`` KV snapshots with zero state drift.

    Hard invariants:
      - ``disable_radix_cache`` MUST be ``True`` (matches ``--disable-radix-cache``).
      - Reserves 1 dedicated ``scratch_slot`` at index ``context_len`` for
        ``out_cache_loc`` cyclic overwrite so KV write bandwidth is preserved while
        prefix KV slots ``[0, context_len)`` never change.
      - Freezes ``seq_lens``, ``seq_lens_cpu``, ``input_ids``, ``positions`` and
        verifies zero drift before/after every decode round.
    """

    def __init__(self, *, disable_radix_cache: bool = True) -> None:
        if not disable_radix_cache:
            raise KVSnapshotError(
                "KVSnapshotDriver requires --disable-radix-cache (disable_radix_cache=True) "
                "to prevent RadixCache tree mutations across A/B decode rounds."
            )
        self._disable_radix_cache = True
        self._snapshots: Dict[str, KVSnapshot] = {}
        self._expected_meta_digests: Dict[str, str] = {}
        self._expected_prefix_digests: Dict[str, str] = {}

    @property
    def disable_radix_cache(self) -> bool:
        return self._disable_radix_cache

    @staticmethod
    def _digest_floats(values: Sequence[float]) -> str:
        raw = ",".join(f"{v:.8f}" for v in values).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def build_snapshot(
        self,
        tier: str,
        *,
        batch_size: int = 1,
        seed: int = 42,
        probe_width: int = 16,
    ) -> KVSnapshot:
        """Build and freeze a KV snapshot for one of ``1K / 8K / 32K / 128K``."""
        norm_tier = tier.upper()
        if norm_tier not in CONTEXT_LENGTH_TIERS:
            raise KVSnapshotError(
                f"Unsupported context tier '{tier}'. Expected one of {sorted(CONTEXT_LENGTH_TIERS)}."
            )
        ctx_len = CONTEXT_LENGTH_TIERS[norm_tier]
        scratch_slot = ctx_len  # Dedicated slot right past the frozen prefix

        # Deterministic synthetic KV body summary (in real NPU mode, points to KV pool handles)
        frozen_body = [
            round(((seed * 31 + idx * 17 + ctx_len) % 997) / 997.0 - 0.5, 6)
            for idx in range(probe_width)
        ]
        prefix_digest = self._digest_floats(frozen_body)

        snap = KVSnapshot(
            tier=norm_tier,
            context_len=ctx_len,
            scratch_slot=scratch_slot,
            out_cache_loc=scratch_slot,
            seq_lens=[ctx_len] * batch_size,
            seq_lens_cpu=[ctx_len] * batch_size,
            input_ids=[1000 + i for i in range(batch_size)],
            positions=[ctx_len] * batch_size,
            prefix_kv_digest=prefix_digest,
            frozen_kv_body=frozen_body,
        )
        self._snapshots[norm_tier] = snap
        self._expected_meta_digests[norm_tier] = snap.metadata_fingerprint()
        self._expected_prefix_digests[norm_tier] = prefix_digest
        return snap

    def get_snapshot(self, tier: str) -> KVSnapshot:
        norm_tier = tier.upper()
        if norm_tier not in self._snapshots:
            raise KeyError(f"KV snapshot for tier '{norm_tier}' has not been built")
        return self._snapshots[norm_tier]

    def write_scratch_kv(self, tier: str, new_kv_val: float, *, target_slot: Optional[int] = None) -> None:
        """Perform a controlled KV cache write, strictly restricted to the scratch slot."""
        snap = self.get_snapshot(tier)
        slot = snap.out_cache_loc if target_slot is None else target_slot
        if slot != snap.scratch_slot:
            raise KVSnapshotError(
                f"Attempted KV write to slot {slot}, violating frozen scratch slot {snap.scratch_slot}!"
            )
        snap.scratch_slot_value = float(new_kv_val)
        snap.write_count += 1

    def restore_snapshot(self, tier: str) -> KVSnapshot:
        """Reset transient scratch slot state while confirming frozen prefix is untouched."""
        snap = self.get_snapshot(tier)
        self.verify_no_drift(tier)
        snap.scratch_slot_value = 0.0
        snap.out_cache_loc = snap.scratch_slot
        return snap

    def verify_no_drift(self, tier: str) -> bool:
        """Verify zero drift in seq_lens, seq_lens_cpu, input_ids, positions, and KV prefix."""
        norm_tier = tier.upper()
        snap = self.get_snapshot(norm_tier)
        if snap.out_cache_loc != snap.scratch_slot:
            raise KVSnapshotError(
                f"out_cache_loc drifted from {snap.scratch_slot} to {snap.out_cache_loc}"
            )
        actual_meta = snap.metadata_fingerprint()
        expected_meta = self._expected_meta_digests[norm_tier]
        if actual_meta != expected_meta:
            raise KVSnapshotError(
                f"Frozen decode metadata drifted for tier {norm_tier} "
                f"(seq_lens/seq_lens_cpu/input_ids/positions mutated)."
            )
        actual_prefix = self._digest_floats(snap.frozen_kv_body)
        expected_prefix = self._expected_prefix_digests[norm_tier]
        if actual_prefix != expected_prefix:
            raise KVSnapshotError(
                f"Frozen KV prefix body was corrupted for tier {norm_tier}."
            )
        return True

    def clone_frozen_metadata(self, tier: str) -> Dict[str, Any]:
        snap = self.get_snapshot(tier)
        return {
            "tier": snap.tier,
            "context_len": snap.context_len,
            "scratch_slot": snap.scratch_slot,
            "out_cache_loc": snap.out_cache_loc,
            "seq_lens": copy.deepcopy(snap.seq_lens),
            "seq_lens_cpu": copy.deepcopy(snap.seq_lens_cpu),
            "input_ids": copy.deepcopy(snap.input_ids),
            "positions": copy.deepcopy(snap.positions),
        }


# ---------------------------------------------------------------------------
# Guard 5: Compile Jitter Guard
# ---------------------------------------------------------------------------


class CompileJitterViolationError(RuntimeError):
    """Raised when Phase-0 anti-jitter compile invariants are violated."""


class CompileJitterGuard:
    """Prevents ``npugraph_ex`` / static-kernel / Triton JIT compile jitter in Phase 0.

    Phase 0 invariants:
      - ``enable_torch_compile`` MUST be ``False``.
      - ``SGLANG_NPU_ENABLE_STATIC_KERNEL`` MUST be ``0`` / ``False``.
      - ``TRITON_CACHE_DIR`` MUST be pinned to a persistent directory.
      - Independent ``pre_timing_warmup_steps >= 1`` MUST run before timing.
    """

    def __init__(
        self,
        *,
        enable_torch_compile: bool = False,
        enable_static_kernel: Optional[bool] = None,
        triton_cache_dir: Optional[str] = None,
        pre_timing_warmup_steps: int = 3,
        env: Optional[Dict[str, str]] = None,
        create_cache_dir: bool = True,
    ) -> None:
        self._env = env if env is not None else os.environ
        if enable_torch_compile:
            raise CompileJitterViolationError(
                "Phase 0 forbids --enable-torch-compile (npugraph_ex conflicts with "
                "dynamic callable hot-swap and causes recompile tail jitter)."
            )
        env_static = str(self._env.get("SGLANG_NPU_ENABLE_STATIC_KERNEL", "0")).strip().lower()
        env_static_on = env_static in ("1", "true", "yes", "on")
        if enable_static_kernel is True or (enable_static_kernel is None and env_static_on):
            raise CompileJitterViolationError(
                "Phase 0 forbids SGLANG_NPU_ENABLE_STATIC_KERNEL=1; set it to 0."
            )
        if pre_timing_warmup_steps < 1:
            raise CompileJitterViolationError(
                "CompileJitterGuard requires pre_timing_warmup_steps >= 1 outside graph capture warmups."
            )

        resolved_cache = (
            triton_cache_dir
            or self._env.get("TRITON_CACHE_DIR")
            or str(Path.home() / ".cache" / "npu_ultrafast_bench_triton")
        )
        if create_cache_dir:
            Path(resolved_cache).mkdir(parents=True, exist_ok=True)
        if env is not None:
            env["TRITON_CACHE_DIR"] = resolved_cache
            env["SGLANG_NPU_ENABLE_STATIC_KERNEL"] = "0"

        self.enable_torch_compile = False
        self.enable_static_kernel = False
        self.triton_cache_dir = resolved_cache
        self.pre_timing_warmup_steps = pre_timing_warmup_steps
        self.warmup_runs_executed = 0

    def verify_environment(self, env: Optional[Mapping[str, str]] = None) -> None:
        source = env if env is not None else self._env
        static_val = str(source.get("SGLANG_NPU_ENABLE_STATIC_KERNEL", "0")).strip().lower()
        if static_val in ("1", "true", "yes", "on"):
            raise CompileJitterViolationError(
                "SGLANG_NPU_ENABLE_STATIC_KERNEL was enabled mid-session."
            )

    def run_pre_timing_warmup(self, step_fn: Callable[[], Any]) -> int:
        """Execute independent pre-timing warmup steps prior to benchmark measurement."""
        self.verify_environment()
        for _ in range(self.pre_timing_warmup_steps):
            step_fn()
            self.warmup_runs_executed += 1
        return self.pre_timing_warmup_steps
