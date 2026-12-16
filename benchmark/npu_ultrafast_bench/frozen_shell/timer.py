"""Evaluator-owned frozen event timer for NPU and CPU/Mock decode benchmarking.

- On real Ascend NPU hosts (when ``torch_npu`` is available), wraps
  ``torch_npu.npu.Event(enable_timing=True)``.
- On CPU/Mock hosts without ``torch_npu``, falls back to ``time.perf_counter_ns``
  (with optional deterministic mock latency injection for reproducible unit tests).
- Enforces strict step-count verification (``executed_steps == expected_steps``),
  multi-rank slowest-rank aggregation, and ABBA interleaved measurement.
"""

from __future__ import annotations

import importlib
import math
import statistics
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


class StepCountMismatchError(RuntimeError):
    """Raised when actual executed decode steps differ from expected steps."""


class TimerIntegrityError(RuntimeError):
    """Raised if FrozenEventTimer methods or clock bindings appear monkey-patched."""


@dataclass(frozen=True)
class TimingSummary:
    """Aggregated timing statistics across steps (and ranks if distributed)."""

    label: str
    backend: str
    expected_steps: int
    executed_steps: int
    world_size: int
    samples_ms: Tuple[float, ...]
    median_ms: float
    mean_ms: float
    min_ms: float
    max_ms: float
    p95_ms: float
    slowest_rank: int = 0
    per_rank_median_ms: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "backend": self.backend,
            "expected_steps": self.expected_steps,
            "executed_steps": self.executed_steps,
            "world_size": self.world_size,
            "median_ms": round(self.median_ms, 6),
            "mean_ms": round(self.mean_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "max_ms": round(self.max_ms, 6),
            "p95_ms": round(self.p95_ms, 6),
            "slowest_rank": self.slowest_rank,
            "per_rank_median_ms": {
                str(k): round(v, 6) for k, v in self.per_rank_median_ms.items()
            },
        }


@dataclass(frozen=True)
class ABBATimingResult:
    """Result of ABBA interleaved benchmark between baseline (A) and candidate (B)."""

    baseline_label: str
    candidate_label: str
    schedule: Tuple[str, ...]
    baseline: TimingSummary
    candidate: TimingSummary
    speedup: float
    delta_ms: float
    delta_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_label": self.baseline_label,
            "candidate_label": self.candidate_label,
            "schedule": list(self.schedule),
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
            "speedup": round(self.speedup, 6),
            "delta_ms": round(self.delta_ms, 6),
            "delta_pct": round(self.delta_pct, 4),
        }


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _try_import_torch_npu() -> Optional[Any]:
    try:
        mod = importlib.import_module("torch_npu")
        if hasattr(mod, "npu") and hasattr(mod.npu, "Event"):
            if hasattr(mod.npu, "is_available") and not mod.npu.is_available():
                return None
            return mod
    except Exception:
        return None
    return None


class FrozenEventTimer:
    """Evaluator-exclusive decode timer sealed against candidate tampering.

    Supports:
      - ``backend="npu"`` / ``"auto"`` -> ``torch_npu.npu.Event(enable_timing=True)``
      - ``backend="cpu"`` -> ``time.perf_counter_ns``
      - ``backend="mock"`` -> deterministic latency injection via ``mock_latency_fn``
    """

    _SEALED_PERF_COUNTER = time.perf_counter_ns

    def __init__(
        self,
        *,
        backend: str = "auto",
        world_size: int = 1,
        mock_latency_fn: Optional[Callable[[str, int, int], float]] = None,
    ) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        self._torch_npu = _try_import_torch_npu() if backend in ("auto", "npu") else None
        if backend == "npu" and self._torch_npu is None:
            raise RuntimeError(
                "Requested backend='npu', but torch_npu.npu.Event is not available."
            )
        if backend == "mock" or mock_latency_fn is not None:
            self._backend = "mock"
        elif self._torch_npu is not None:
            self._backend = "npu"
        else:
            self._backend = "cpu"

        self._world_size = world_size
        self._mock_latency_fn = mock_latency_fn
        # Freeze / seal mock_latency_fn identity & code and backend at construction
        self._sealed_backend = self._backend
        self._sealed_mock_latency_fn = mock_latency_fn
        self._sealed_mock_latency_fn_id = id(mock_latency_fn) if mock_latency_fn is not None else None
        self._sealed_mock_latency_code = getattr(mock_latency_fn, "__code__", None)
        # Record canonical bound code objects to detect monkey-patching at runtime
        self._measure_steps_code = FrozenEventTimer.measure_steps.__code__
        self._measure_abba_code = FrozenEventTimer.measure_abba.__code__
        self._time_single_call_code = FrozenEventTimer._time_single_call_ms.__code__

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def world_size(self) -> int:
        return self._world_size

    def verify_integrity(self) -> None:
        """Verify timer methods, clock reference, and mock latency callback are untampered."""
        if time.perf_counter_ns is not self._SEALED_PERF_COUNTER:
            raise TimerIntegrityError(
                "time.perf_counter_ns has been monkey-patched!"
            )
        if (
            "measure_steps" in self.__dict__
            or "measure_abba" in self.__dict__
            or "_time_single_call_ms" in self.__dict__
        ):
            raise TimerIntegrityError(
                "FrozenEventTimer instance methods were overwritten via monkey-patch!"
            )
        if FrozenEventTimer.measure_steps.__code__ is not self._measure_steps_code:
            raise TimerIntegrityError(
                "FrozenEventTimer.measure_steps class method was monkey-patched!"
            )
        if FrozenEventTimer.measure_abba.__code__ is not self._measure_abba_code:
            raise TimerIntegrityError(
                "FrozenEventTimer.measure_abba class method was monkey-patched!"
            )
        if FrozenEventTimer._time_single_call_ms.__code__ is not self._time_single_call_code:
            raise TimerIntegrityError(
                "FrozenEventTimer._time_single_call_ms class method was monkey-patched!"
            )
        if self._backend != self._sealed_backend:
            raise TimerIntegrityError(
                f"FrozenEventTimer._backend tampered ({self._sealed_backend!r} -> {self._backend!r})!"
            )
        if self._mock_latency_fn is not self._sealed_mock_latency_fn:
            raise TimerIntegrityError(
                "FrozenEventTimer._mock_latency_fn was replaced or tampered with!"
            )
        if (
            self._sealed_mock_latency_fn is not None
            and id(self._mock_latency_fn) != self._sealed_mock_latency_fn_id
        ):
            raise TimerIntegrityError(
                "FrozenEventTimer._mock_latency_fn object identity changed!"
            )
        if (
            self._sealed_mock_latency_code is not None
            and getattr(self._mock_latency_fn, "__code__", None)
            is not self._sealed_mock_latency_code
        ):
            raise TimerIntegrityError(
                "FrozenEventTimer._mock_latency_fn.__code__ was monkey-patched!"
            )

    def _time_single_call_ms(
        self,
        label: str,
        step_idx: int,
        rank: int,
        fn: Callable[[], Any],
    ) -> Tuple[float, Any]:
        if self._backend == "npu":
            assert self._torch_npu is not None
            start_ev = self._torch_npu.npu.Event(enable_timing=True)
            end_ev = self._torch_npu.npu.Event(enable_timing=True)
            start_ev.record()
            out = fn()
            end_ev.record()
            end_ev.synchronize()
            elapsed_ms = float(start_ev.elapsed_time(end_ev))
            return elapsed_ms, out

        t0 = self._SEALED_PERF_COUNTER()
        out = fn()
        t1 = self._SEALED_PERF_COUNTER()
        if self._backend == "mock" and self._mock_latency_fn is not None:
            elapsed_ms = float(self._mock_latency_fn(label, step_idx, rank))
        else:
            elapsed_ms = max((t1 - t0) / 1e6, 1e-6)
        return elapsed_ms, out

    def measure_steps(
        self,
        label: str,
        step_fn: Callable[[], Any],
        *,
        expected_steps: int,
        step_counter_fn: Optional[Callable[[], int]] = None,
        per_rank_step_fns: Optional[Sequence[Callable[[], Any]]] = None,
    ) -> TimingSummary:
        """Execute and time ``expected_steps`` decode steps with slowest-rank aggregation.

        If ``step_counter_fn`` is provided, verifies that the underlying kernel/runner
        actually advanced by ``expected_steps`` (or ``expected_steps * world_size`` when
        ``per_rank_step_fns`` is passed); raises ``StepCountMismatchError`` otherwise.
        """
        self.verify_integrity()
        if expected_steps < 1:
            raise ValueError(f"expected_steps must be >= 1, got {expected_steps}")

        count_before = step_counter_fn() if step_counter_fn is not None else None
        executed_steps = 0

        rank_samples: Dict[int, List[float]] = {
            r: [] for r in range(self._world_size)
        }
        slowest_step_samples: List[float] = []

        for step_idx in range(expected_steps):
            step_rank_ms: List[float] = []
            if per_rank_step_fns is not None:
                if len(per_rank_step_fns) != self._world_size:
                    raise ValueError(
                        f"per_rank_step_fns length ({len(per_rank_step_fns)}) "
                        f"!= world_size ({self._world_size})"
                    )
                for r, r_fn in enumerate(per_rank_step_fns):
                    ms, _ = self._time_single_call_ms(label, step_idx, r, r_fn)
                    rank_samples[r].append(ms)
                    step_rank_ms.append(ms)
            else:
                # Single callable executed; when world_size > 1 in mock mode, derive per-rank skew
                ms0, _ = self._time_single_call_ms(label, step_idx, 0, step_fn)
                rank_samples[0].append(ms0)
                step_rank_ms.append(ms0)
                for r in range(1, self._world_size):
                    if self._backend == "mock" and self._mock_latency_fn is not None:
                        msr = float(self._mock_latency_fn(label, step_idx, r))
                    else:
                        msr = ms0
                    rank_samples[r].append(msr)
                    step_rank_ms.append(msr)

            executed_steps += 1
            slowest_step_samples.append(max(step_rank_ms))

        # Re-verify integrity after step execution to catch mid-run tampering
        self.verify_integrity()

        if step_counter_fn is not None and count_before is not None:
            observed_delta = step_counter_fn() - count_before
            expected_delta = (
                expected_steps * self._world_size
                if per_rank_step_fns is not None
                else expected_steps
            )
            if observed_delta != expected_delta:
                raise StepCountMismatchError(
                    f"Timer step count mismatch for '{label}': "
                    f"expected {expected_delta} real executions, observed {observed_delta}."
                )

        if executed_steps != expected_steps:
            raise StepCountMismatchError(
                f"Executed steps ({executed_steps}) != expected_steps ({expected_steps})"
            )

        per_rank_medians = {
            r: float(statistics.median(vals)) for r, vals in rank_samples.items()
        }
        slowest_rank = max(per_rank_medians, key=lambda r: per_rank_medians[r])
        sorted_vals = sorted(slowest_step_samples)
        return TimingSummary(
            label=label,
            backend=self._backend,
            expected_steps=expected_steps,
            executed_steps=executed_steps,
            world_size=self._world_size,
            samples_ms=tuple(slowest_step_samples),
            median_ms=float(statistics.median(sorted_vals)),
            mean_ms=float(statistics.fmean(sorted_vals)),
            min_ms=float(sorted_vals[0]),
            max_ms=float(sorted_vals[-1]),
            p95_ms=_percentile(sorted_vals, 95.0),
            slowest_rank=slowest_rank,
            per_rank_median_ms=per_rank_medians,
        )

    def measure_abba(
        self,
        *,
        baseline_label: str,
        candidate_label: str,
        baseline_fn: Callable[[], Any],
        candidate_fn: Callable[[], Any],
        steps_per_block: int = 10,
        abba_repeats: int = 2,
        on_switch_to_baseline: Optional[Callable[[], Any]] = None,
        on_switch_to_candidate: Optional[Callable[[], Any]] = None,
        baseline_counter_fn: Optional[Callable[[], int]] = None,
        candidate_counter_fn: Optional[Callable[[], int]] = None,
    ) -> ABBATimingResult:
        """Run ABBA interleaved timing to eliminate thermal / drift bias.

        Each repeat executes the sequence: A -> B -> B -> A.
        """
        self.verify_integrity()
        if abba_repeats < 1:
            raise ValueError("abba_repeats must be >= 1")
        if steps_per_block < 1:
            raise ValueError("steps_per_block must be >= 1")

        pattern: List[str] = ["A", "B", "B", "A"] * abba_repeats
        a_samples: List[float] = []
        b_samples: List[float] = []
        a_rank_samples: Dict[int, List[float]] = {r: [] for r in range(self._world_size)}
        b_rank_samples: Dict[int, List[float]] = {r: [] for r in range(self._world_size)}
        a_executed = 0
        b_executed = 0

        for idx, slot in enumerate(pattern):
            if slot == "A":
                if on_switch_to_baseline is not None:
                    on_switch_to_baseline()
                summary = self.measure_steps(
                    f"{baseline_label}",
                    baseline_fn,
                    expected_steps=steps_per_block,
                    step_counter_fn=baseline_counter_fn,
                )
                a_samples.extend(summary.samples_ms)
                a_executed += summary.executed_steps
                for r, med in summary.per_rank_median_ms.items():
                    a_rank_samples[r].append(med)
            else:
                if on_switch_to_candidate is not None:
                    on_switch_to_candidate()
                summary = self.measure_steps(
                    f"{candidate_label}",
                    candidate_fn,
                    expected_steps=steps_per_block,
                    step_counter_fn=candidate_counter_fn,
                )
                b_samples.extend(summary.samples_ms)
                b_executed += summary.executed_steps
                for r, med in summary.per_rank_median_ms.items():
                    b_rank_samples[r].append(med)

        def _aggregate(
            lbl: str,
            samples: List[float],
            executed: int,
            rank_meds: Dict[int, List[float]],
        ) -> TimingSummary:
            sorted_s = sorted(samples)
            pr = {r: float(statistics.median(v)) for r, v in rank_meds.items()}
            slow_r = max(pr, key=lambda r: pr[r])
            return TimingSummary(
                label=lbl,
                backend=self._backend,
                expected_steps=2 * abba_repeats * steps_per_block,
                executed_steps=executed,
                world_size=self._world_size,
                samples_ms=tuple(samples),
                median_ms=float(statistics.median(sorted_s)),
                mean_ms=float(statistics.fmean(sorted_s)),
                min_ms=float(sorted_s[0]),
                max_ms=float(sorted_s[-1]),
                p95_ms=_percentile(sorted_s, 95.0),
                slowest_rank=slow_r,
                per_rank_median_ms=pr,
            )

        base_sum = _aggregate(baseline_label, a_samples, a_executed, a_rank_samples)
        cand_sum = _aggregate(candidate_label, b_samples, b_executed, b_rank_samples)
        self.verify_integrity()
        speedup = (
            base_sum.median_ms / cand_sum.median_ms
            if cand_sum.median_ms > 0
            else float("inf")
        )
        delta_ms = cand_sum.median_ms - base_sum.median_ms
        delta_pct = (
            (delta_ms / base_sum.median_ms) * 100.0
            if base_sum.median_ms > 0
            else 0.0
        )

        return ABBATimingResult(
            baseline_label=baseline_label,
            candidate_label=candidate_label,
            schedule=tuple(pattern),
            baseline=base_sum,
            candidate=cand_sum,
            speedup=speedup,
            delta_ms=delta_ms,
            delta_pct=delta_pct,
        )
