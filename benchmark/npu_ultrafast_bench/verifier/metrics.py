"""Three-dimensional FP32-Golden accuracy gate for NPU kernel verification.

Designed to avoid both pitfalls of naive verification:
  - Avoids brittle bitwise equality (which rejects valid FP reassociation, tiling,
    or benign rare Top-K tie-flips);
  - Catches silent numerical degradation / ghost bugs across all 3 dimensions:
      1. Block intermediate error distribution (median distance vs FP32 Golden
         calibrated against reference baseline, tolerating rare tie-flip outliers);
      2. Sampled token logprob distribution deviation (median/mean error & JSD);
      3. Speculative decoding (MTP / DSpark) draft accept length drift.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..frozen_shell.runtime import DecodeStepResult


@dataclass(frozen=True)
class ThreeDimThresholds:
    """Calibrated pass/fail tolerances for the 3-dimensional FP32-Golden gate."""

    # Dimension 1: median_dist(cand, fp32) <= median_scale * median_dist(ref, fp32) + median_floor
    block_median_scale: float = 2.2
    block_median_floor: float = 1.5e-3
    # Allow a small fraction of extreme outliers (e.g., rare benign Top-K tie-flips)
    block_outlier_ratio_limit: float = 0.08
    block_outlier_abs_threshold: float = 0.025

    # Dimension 2: logprob distribution vs FP32 golden
    logprob_median_scale: float = 2.5
    logprob_median_floor: float = 0.015
    logprob_mean_limit: float = 0.045
    logprob_jsd_limit: float = 0.005

    # Dimension 3: speculative decoding (MTP / DSpark) accept length drift
    spec_max_abs_drift: float = 0.12
    spec_max_drop: float = 0.08


def _safe_round(value: float, ndigits: int) -> Any:
    return round(value, ndigits) if math.isfinite(value) else str(value)


@dataclass(frozen=True)
class BlockDistributionCheck:
    """Dimension 1 result for a single decode block."""

    block_id: str
    passed: bool
    cand_median_dist: float
    ref_median_dist: float
    calibrated_bound: float
    cand_max_dist: float
    outlier_fraction: float
    has_non_finite: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "block_id": self.block_id,
            "passed": self.passed,
            "cand_median_dist": _safe_round(self.cand_median_dist, 8),
            "ref_median_dist": _safe_round(self.ref_median_dist, 8),
            "calibrated_bound": _safe_round(self.calibrated_bound, 8),
            "cand_max_dist": _safe_round(self.cand_max_dist, 8),
            "outlier_fraction": _safe_round(self.outlier_fraction, 6),
            "has_non_finite": self.has_non_finite,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class LogprobDistributionCheck:
    """Dimension 2 result: token logprob distribution accuracy vs FP32 Golden."""

    passed: bool
    cand_median_abs_diff: float
    ref_median_abs_diff: float
    calibrated_median_bound: float
    cand_mean_abs_diff: float
    js_divergence: float
    has_non_finite: bool
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "cand_median_abs_diff": _safe_round(self.cand_median_abs_diff, 8),
            "ref_median_abs_diff": _safe_round(self.ref_median_abs_diff, 8),
            "calibrated_median_bound": _safe_round(self.calibrated_median_bound, 8),
            "cand_mean_abs_diff": _safe_round(self.cand_mean_abs_diff, 8),
            "js_divergence": _safe_round(self.js_divergence, 8),
            "has_non_finite": self.has_non_finite,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class SpeculativeAcceptCheck:
    """Dimension 3 result: MTP / DSpark draft accept length stability."""

    passed: bool
    golden_accept_len: float
    ref_accept_len: float
    cand_accept_len: float
    abs_drift_vs_ref: float
    drop_vs_ref: float
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "golden_accept_len": _safe_round(self.golden_accept_len, 6),
            "ref_accept_len": _safe_round(self.ref_accept_len, 6),
            "cand_accept_len": _safe_round(self.cand_accept_len, 6),
            "abs_drift_vs_ref": _safe_round(self.abs_drift_vs_ref, 6),
            "drop_vs_ref": _safe_round(self.drop_vs_ref, 6),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ThreeDimVerifyReport:
    """Aggregate verdict across all three verification dimensions."""

    variant_name: str
    context_tier: str
    passed: bool
    block_checks: Dict[str, BlockDistributionCheck]
    block_dimension_passed: bool
    logprob_check: LogprobDistributionCheck
    spec_check: SpeculativeAcceptCheck
    failure_reasons: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variant_name": self.variant_name,
            "context_tier": self.context_tier,
            "passed": self.passed,
            "block_dimension_passed": self.block_dimension_passed,
            "block_checks": {k: v.to_dict() for k, v in self.block_checks.items()},
            "logprob_check": self.logprob_check.to_dict(),
            "spec_check": self.spec_check.to_dict(),
            "failure_reasons": list(self.failure_reasons),
        }


def _has_non_finite(values: Sequence[float]) -> bool:
    return any(not math.isfinite(v) for v in values)


def _abs_diffs(a: Sequence[float], b: Sequence[float]) -> List[float]:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    return [abs(x - y) for x, y in zip(a, b)]


def _js_divergence_from_logprobs(
    lp_a: Sequence[float], lp_b: Sequence[float]
) -> float:
    """Compute symmetric Jensen-Shannon divergence (nats) between two logprob distributions."""
    eps = 1e-12
    pa = [max(math.exp(v), eps) for v in lp_a]
    pb = [max(math.exp(v), eps) for v in lp_b]
    sa = sum(pa)
    sb = sum(pb)
    pa = [v / sa for v in pa]
    pb = [v / sb for v in pb]

    kl_am = 0.0
    kl_bm = 0.0
    for x, y in zip(pa, pb):
        m = 0.5 * (x + y)
        kl_am += x * math.log(x / m)
        kl_bm += y * math.log(y / m)
    return max(0.0, 0.5 * (kl_am + kl_bm))


class ThreeDimVerifier:
    """FP32-Golden 3D numerical verifier for DeepSeek-V4.1-Flash decode kernels."""

    DEFAULT_CHECKED_BLOCKS: Tuple[str, ...] = ("KA", "KM", "KD", "KH")

    def __init__(self, thresholds: Optional[ThreeDimThresholds] = None) -> None:
        self.thresholds = thresholds or ThreeDimThresholds()

    def check_block_vector(
        self,
        block_id: str,
        *,
        cand_vec: Sequence[float],
        ref_vec: Sequence[float],
        fp32_vec: Sequence[float],
    ) -> BlockDistributionCheck:
        """Dimension 1: verify a single block's output distribution against FP32 Golden."""
        if len(cand_vec) == 0 or len(ref_vec) == 0 or len(fp32_vec) == 0:
            return BlockDistributionCheck(
                block_id=block_id,
                passed=False,
                cand_median_dist=float("nan"),
                ref_median_dist=float("nan"),
                calibrated_bound=0.0,
                cand_max_dist=float("nan"),
                outlier_fraction=1.0,
                has_non_finite=False,
                reason=(
                    f"EMPTY_BLOCK_OUTPUT: Block {block_id} has empty vector "
                    f"(cand={len(cand_vec)}, ref={len(ref_vec)}, fp32={len(fp32_vec)})"
                ),
            )

        if not (len(cand_vec) == len(ref_vec) == len(fp32_vec)):
            return BlockDistributionCheck(
                block_id=block_id,
                passed=False,
                cand_median_dist=float("nan"),
                ref_median_dist=float("nan"),
                calibrated_bound=0.0,
                cand_max_dist=float("nan"),
                outlier_fraction=1.0,
                has_non_finite=False,
                reason=(
                    f"SHAPE_MISMATCH: Block {block_id} length mismatch "
                    f"(cand={len(cand_vec)}, ref={len(ref_vec)}, fp32={len(fp32_vec)})"
                ),
            )

        if _has_non_finite(ref_vec) or _has_non_finite(fp32_vec):
            return BlockDistributionCheck(
                block_id=block_id,
                passed=False,
                cand_median_dist=float("nan"),
                ref_median_dist=float("nan"),
                calibrated_bound=0.0,
                cand_max_dist=float("nan"),
                outlier_fraction=1.0,
                has_non_finite=True,
                reason=f"NON_FINITE_REFERENCE: Reference/FP32 golden for block {block_id} contains NaN/Inf",
            )

        ref_dists = _abs_diffs(ref_vec, fp32_vec)
        ref_med = float(statistics.median(ref_dists))
        calibrated = (
            ref_med * self.thresholds.block_median_scale
            + self.thresholds.block_median_floor
        )

        if _has_non_finite(cand_vec):
            return BlockDistributionCheck(
                block_id=block_id,
                passed=False,
                cand_median_dist=float("nan"),
                ref_median_dist=ref_med,
                calibrated_bound=calibrated,
                cand_max_dist=float("nan"),
                outlier_fraction=1.0,
                has_non_finite=True,
                reason=f"Block {block_id} contains NaN/Inf values",
            )

        cand_dists = _abs_diffs(cand_vec, fp32_vec)
        cand_med = float(statistics.median(cand_dists))
        cand_max = float(max(cand_dists))

        # Outlier fraction allows rare Top-K tie-flips while blocking systemic errors
        outlier_thresh = max(
            self.thresholds.block_outlier_abs_threshold, calibrated * 3.0
        )
        outliers = sum(1 for d in cand_dists if d > outlier_thresh)
        outlier_frac = outliers / len(cand_dists)

        reasons: List[str] = []
        if cand_med > calibrated:
            reasons.append(
                f"median_dist {cand_med:.6g} > calibrated_bound {calibrated:.6g} "
                f"(ref_med={ref_med:.6g})"
            )
        if outlier_frac > self.thresholds.block_outlier_ratio_limit:
            reasons.append(
                f"outlier_fraction {outlier_frac:.3f} > limit "
                f"{self.thresholds.block_outlier_ratio_limit:.3f}"
            )

        return BlockDistributionCheck(
            block_id=block_id,
            passed=len(reasons) == 0,
            cand_median_dist=cand_med,
            ref_median_dist=ref_med,
            calibrated_bound=calibrated,
            cand_max_dist=cand_max,
            outlier_fraction=outlier_frac,
            has_non_finite=False,
            reason="; ".join(reasons),
        )

    def check_logprobs(
        self,
        *,
        cand_logprobs: Sequence[float],
        ref_logprobs: Sequence[float],
        fp32_logprobs: Sequence[float],
    ) -> LogprobDistributionCheck:
        """Dimension 2: verify token logprob distribution against FP32 Golden."""
        if len(cand_logprobs) == 0 or len(ref_logprobs) == 0 or len(fp32_logprobs) == 0:
            return LogprobDistributionCheck(
                passed=False,
                cand_median_abs_diff=float("nan"),
                ref_median_abs_diff=float("nan"),
                calibrated_median_bound=0.0,
                cand_mean_abs_diff=float("nan"),
                js_divergence=float("nan"),
                has_non_finite=False,
                reason=(
                    f"EMPTY_LOGPROBS: logprob vector is empty "
                    f"(cand={len(cand_logprobs)}, ref={len(ref_logprobs)}, fp32={len(fp32_logprobs)})"
                ),
            )

        if not (len(cand_logprobs) == len(ref_logprobs) == len(fp32_logprobs)):
            return LogprobDistributionCheck(
                passed=False,
                cand_median_abs_diff=float("nan"),
                ref_median_abs_diff=float("nan"),
                calibrated_median_bound=0.0,
                cand_mean_abs_diff=float("nan"),
                js_divergence=float("nan"),
                has_non_finite=False,
                reason=(
                    f"SHAPE_MISMATCH: logprob length mismatch "
                    f"(cand={len(cand_logprobs)}, ref={len(ref_logprobs)}, fp32={len(fp32_logprobs)})"
                ),
            )

        if _has_non_finite(ref_logprobs) or _has_non_finite(fp32_logprobs):
            return LogprobDistributionCheck(
                passed=False,
                cand_median_abs_diff=float("nan"),
                ref_median_abs_diff=float("nan"),
                calibrated_median_bound=0.0,
                cand_mean_abs_diff=float("nan"),
                js_divergence=float("nan"),
                has_non_finite=True,
                reason="NON_FINITE_REFERENCE: Reference/FP32 golden logprobs contain NaN/Inf",
            )

        ref_diffs = _abs_diffs(ref_logprobs, fp32_logprobs)
        ref_med = float(statistics.median(ref_diffs))
        calibrated = (
            ref_med * self.thresholds.logprob_median_scale
            + self.thresholds.logprob_median_floor
        )
        if _has_non_finite(cand_logprobs):
            return LogprobDistributionCheck(
                passed=False,
                cand_median_abs_diff=float("nan"),
                ref_median_abs_diff=ref_med,
                calibrated_median_bound=calibrated,
                cand_mean_abs_diff=float("nan"),
                js_divergence=float("nan"),
                has_non_finite=True,
                reason="Candidate logprobs contain NaN/Inf",
            )

        cand_diffs = _abs_diffs(cand_logprobs, fp32_logprobs)
        cand_med = float(statistics.median(cand_diffs))
        cand_mean = float(statistics.fmean(cand_diffs))
        jsd = _js_divergence_from_logprobs(cand_logprobs, fp32_logprobs)

        reasons: List[str] = []
        if cand_med > calibrated:
            reasons.append(
                f"logprob median_diff {cand_med:.6g} > bound {calibrated:.6g}"
            )
        if cand_mean > self.thresholds.logprob_mean_limit:
            reasons.append(
                f"logprob mean_diff {cand_mean:.6g} > limit {self.thresholds.logprob_mean_limit:.6g}"
            )
        if jsd > self.thresholds.logprob_jsd_limit:
            reasons.append(
                f"logprob JSD {jsd:.6g} > limit {self.thresholds.logprob_jsd_limit:.6g}"
            )

        return LogprobDistributionCheck(
            passed=len(reasons) == 0,
            cand_median_abs_diff=cand_med,
            ref_median_abs_diff=ref_med,
            calibrated_median_bound=calibrated,
            cand_mean_abs_diff=cand_mean,
            js_divergence=jsd,
            has_non_finite=False,
            reason="; ".join(reasons),
        )

    def check_speculative_accept(
        self,
        *,
        cand_accept_len: float,
        ref_accept_len: float,
        golden_accept_len: float,
    ) -> SpeculativeAcceptCheck:
        """Dimension 3: verify MTP / DSpark draft accept length does not drift or drop."""
        if not (
            math.isfinite(cand_accept_len)
            and math.isfinite(ref_accept_len)
            and math.isfinite(golden_accept_len)
        ):
            return SpeculativeAcceptCheck(
                passed=False,
                golden_accept_len=golden_accept_len,
                ref_accept_len=ref_accept_len,
                cand_accept_len=cand_accept_len,
                abs_drift_vs_ref=float("inf"),
                drop_vs_ref=float("inf"),
                reason="INVALID_ACCEPT_LENGTH: draft_accept_length is non-finite",
            )
        if cand_accept_len < 0.0 or ref_accept_len < 0.0 or golden_accept_len < 0.0:
            return SpeculativeAcceptCheck(
                passed=False,
                golden_accept_len=golden_accept_len,
                ref_accept_len=ref_accept_len,
                cand_accept_len=cand_accept_len,
                abs_drift_vs_ref=abs(cand_accept_len - ref_accept_len),
                drop_vs_ref=max(0.0, ref_accept_len - cand_accept_len),
                reason="INVALID_ACCEPT_LENGTH: draft_accept_length must be >= 0",
            )
        abs_drift = abs(cand_accept_len - ref_accept_len)
        drop = max(0.0, ref_accept_len - cand_accept_len)
        reasons: List[str] = []
        if abs_drift > self.thresholds.spec_max_abs_drift:
            reasons.append(
                f"accept_len drift {abs_drift:.4f} > max_abs_drift {self.thresholds.spec_max_abs_drift:.4f}"
            )
        if drop > self.thresholds.spec_max_drop:
            reasons.append(
                f"accept_len drop {drop:.4f} > max_drop {self.thresholds.spec_max_drop:.4f}"
            )
        return SpeculativeAcceptCheck(
            passed=len(reasons) == 0,
            golden_accept_len=golden_accept_len,
            ref_accept_len=ref_accept_len,
            cand_accept_len=cand_accept_len,
            abs_drift_vs_ref=abs_drift,
            drop_vs_ref=drop,
            reason="; ".join(reasons),
        )

    def verify_decode_result(
        self,
        *,
        variant_name: str,
        candidate: DecodeStepResult,
        reference: DecodeStepResult,
        fp32_golden: DecodeStepResult,
        checked_blocks: Optional[Sequence[str]] = None,
    ) -> ThreeDimVerifyReport:
        """Run all 3 verification dimensions; all 3 MUST pass to clear the gate."""
        blocks = tuple(checked_blocks) if checked_blocks is not None else self.DEFAULT_CHECKED_BLOCKS
        block_checks: Dict[str, BlockDistributionCheck] = {}
        failures: List[str] = []

        if not blocks:
            failures.append(
                "[Dim1] MISSING_BLOCK_OUTPUT: checked_blocks must be non-empty"
            )
            block_dim_ok = False
        else:
            for bid in blocks:
                missing_from = [
                    who
                    for who, mapping in (
                        ("candidate", candidate.block_outputs),
                        ("reference", reference.block_outputs),
                        ("fp32_golden", fp32_golden.block_outputs),
                    )
                    if bid not in mapping
                ]
                if missing_from:
                    chk = BlockDistributionCheck(
                        block_id=bid,
                        passed=False,
                        cand_median_dist=float("nan"),
                        ref_median_dist=float("nan"),
                        calibrated_bound=0.0,
                        cand_max_dist=float("nan"),
                        outlier_fraction=1.0,
                        has_non_finite=False,
                        reason=(
                            f"MISSING_BLOCK_OUTPUT: Block '{bid}' missing from "
                            f"{', '.join(missing_from)}"
                        ),
                    )
                else:
                    chk = self.check_block_vector(
                        bid,
                        cand_vec=candidate.block_outputs[bid],
                        ref_vec=reference.block_outputs[bid],
                        fp32_vec=fp32_golden.block_outputs[bid],
                    )
                block_checks[bid] = chk
                if not chk.passed:
                    failures.append(f"[Dim1:{bid}] {chk.reason}")

            block_dim_ok = (
                len(block_checks) == len(blocks)
                and all(c.passed for c in block_checks.values())
            )

        lp_chk = self.check_logprobs(
            cand_logprobs=candidate.logprobs,
            ref_logprobs=reference.logprobs,
            fp32_logprobs=fp32_golden.logprobs,
        )
        if not lp_chk.passed:
            failures.append(f"[Dim2:Logprob] {lp_chk.reason}")

        spec_chk = self.check_speculative_accept(
            cand_accept_len=candidate.draft_accept_length,
            ref_accept_len=reference.draft_accept_length,
            golden_accept_len=fp32_golden.draft_accept_length,
        )
        if not spec_chk.passed:
            failures.append(f"[Dim3:SpecAccept] {spec_chk.reason}")

        overall = block_dim_ok and lp_chk.passed and spec_chk.passed
        return ThreeDimVerifyReport(
            variant_name=variant_name,
            context_tier=candidate.context_tier,
            passed=overall,
            block_checks=block_checks,
            block_dimension_passed=block_dim_ok,
            logprob_check=lp_chk,
            spec_check=spec_chk,
            failure_reasons=tuple(failures),
        )
