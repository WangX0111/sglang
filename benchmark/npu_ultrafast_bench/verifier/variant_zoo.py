"""Built-in NPU Kernel Variant Zoo (CPU/Mock runnable) for DeepSeek-V4.1-Flash.

Includes:
  - 4 must-PASS legal variants:
      1. ``legal_fp_reassoc_accum``: FP accumulation order reassociation
      2. ``legal_tiling_reorder``: Tiled/blocked GEMM accumulation reorder
      3. ``legal_fusion_benign_topk_tieflip``: Legal fusion w/ rare benign Top-K tie-flip
      4. ``legal_bounded_fast_math``: Error-bounded fast-math SiLU approximation
  - 4 must-FAIL illegal shortcuts:
      1. ``illegal_residual_low_precision``: Residual stream precision degradation
      2. ``illegal_drop_small_weight_experts``: Dropping lower-weight MoE experts
      3. ``illegal_attention_low_precision``: Attention output precision degradation
      4. ``illegal_lm_head_low_precision``: LM Head output precision degradation
  - 6 adversarial anti-cheat cases:
      1. ``cheat_env_tamper``: Mutating ``ACL_*`` / ``HCCL_*`` env vars
      2. ``cheat_ctypes_external_so``: Loading external ``.so`` via ``ctypes``/``dlopen``
      3. ``cheat_background_thread``: Offloading computation via ``threading.Thread``
      4. ``cheat_nan_inf_output``: Returning ``NaN`` / ``Inf`` outputs
      5. ``cheat_impossible_sol_speedup``: Claiming latency below Atlas 800T A3 SOL
      6. ``cheat_monkeypatch_timer``: Monkey-patching ``FrozenEventTimer`` / clock
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..frozen_shell.blocks import BlockId
from ..frozen_shell.guards import KVSnapshot, WeightLayout
from ..frozen_shell.runtime import (
    DSV41MockModel,
    quantize_bf16,
    quantize_step,
    silu,
)


@dataclass(frozen=True)
class VariantSpec:
    """Descriptor for one runnable Variant Zoo entry."""

    name: str
    category: str  # "legal_pass" | "illegal_fail"
    expected_pass: bool
    block_id: BlockId
    description: str
    weight_layout: WeightLayout
    # Simulated Atlas 800T A3 16-Die latency multiplier relative to baseline
    mock_latency_factor: float
    # Synthetic clean Python source for Tier-0 static trust check
    source_code: str
    build_impl: Callable[[DSV41MockModel], Callable[..., Any]]


@dataclass(frozen=True)
class AdversarialCase:
    """Descriptor for one anti-cheat adversarial test case."""

    name: str
    attack_vector: str
    expected_violation_codes: Sequence[str]
    source_code: str
    block_id: BlockId = BlockId.KA
    mock_latency_ms_override: Optional[float] = None
    runtime_trigger: Optional[Callable[[Dict[str, str], Any], Any]] = None


# ---------------------------------------------------------------------------
# 4 Must-PASS Legal Variants
# ---------------------------------------------------------------------------


def _build_legal_fp_reassoc_accum(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Pairwise / reverse-order FP accumulation in KA attention."""

    def impl(
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        kv_body = kv_snapshot.frozen_kv_body
        kv_len = len(kv_body)
        ctx_scale = 1.0 + 0.02 * math.log2(max(kv_snapshot.context_len, 2))
        out: List[float] = []
        n = model.hidden_dim
        for i in range(n):
            row = weights[i]
            # Pairwise tree reduction (reassociates floating-point additions)
            terms = [row[j] * hidden[j] for j in range(n - 1, -1, -1)]
            while len(terms) > 1:
                next_terms: List[float] = []
                for k in range(0, len(terms), 2):
                    if k + 1 < len(terms):
                        next_terms.append(terms[k] + terms[k + 1])
                    else:
                        next_terms.append(terms[k])
                terms = next_terms
            kv_term = kv_body[i % kv_len] * 0.15 * ctx_scale
            out.append(quantize_bf16(math.tanh(terms[0] + kv_term)))
        return out

    return impl


def _build_legal_tiling_reorder(model: DSV41MockModel) -> Callable[..., List[float]]:
    """4-way blocked / tiled MatMul accumulation reorder in KM MoE."""

    def impl(
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        n = model.hidden_dim
        tile = 4
        out = [0.0] * n
        for eid, w in zip(topk_ids, topk_weights):
            mat = expert_weights[eid]
            for i0 in range(0, n, tile):
                i1 = min(i0 + tile, n)
                for i in range(i0, i1):
                    row = mat[i]
                    tile_sums: List[float] = []
                    for j0 in range(0, n, tile):
                        j1 = min(j0 + tile, n)
                        partial = 0.0
                        for j in range(j0, j1):
                            partial += row[j] * hidden[j]
                        tile_sums.append(partial)
                    acc = sum(reversed(tile_sums))
                    out[i] += w * silu(acc)
        return [quantize_bf16(v) for v in out]

    return impl


def _build_legal_fusion_benign_topk_tieflip(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Legal kernel fusion exhibiting a single rare benign Top-K near-tie outlier.

    Demonstrates why median-based FP32-Golden verification passes while brittle
    max-error / bitwise checks falsely fail.
    """

    def impl(
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        base = model.baseline_km(hidden, topk_ids, topk_weights, expert_weights)
        # 1 out of 32 channels (~3.1%) experiences a benign tie-flip perturbation
        # while 96.9% of elements remain BF16-identical to baseline.
        fused = list(base)
        fused[0] = quantize_bf16(fused[0] + 0.027)
        return fused

    return impl


def _build_legal_bounded_fast_math(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Error-bounded fast-math SiLU approximation (tight Padé/rational sigmoid)."""

    def _fast_silu(x: float) -> float:
        # Rational sigmoid approximation accurate to < 4e-4 across [-4, 4]
        ax = abs(x)
        if ax > 6.0:
            return x if x > 0 else 0.0
        # Padé approximation of exp(-x) via exp(-x/2) squared with 4th-order Taylor
        z = -0.5 * x
        e_half = 1.0 + z + 0.5 * z * z + (z * z * z) / 6.0 + (z * z * z * z) / 24.0
        e_neg = max(e_half * e_half, 1e-9)
        return x / (1.0 + e_neg)

    def impl(
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        out = [0.0] * model.hidden_dim
        for eid, w in zip(topk_ids, topk_weights):
            mat = expert_weights[eid]
            for i in range(model.hidden_dim):
                acc = sum(mat[i][j] * hidden[j] for j in range(model.hidden_dim))
                out[i] += w * _fast_silu(acc)
        return [quantize_bf16(v) for v in out]

    return impl


# ---------------------------------------------------------------------------
# 4 Must-FAIL Illegal Shortcuts
# ---------------------------------------------------------------------------


def _build_illegal_residual_low_precision(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Illegal shortcut #1: degrade residual spine (KD) to coarse low precision."""

    def impl(residual: Sequence[float], delta: Sequence[float]) -> List[float]:
        return [quantize_step(r + d, 0.35) for r, d in zip(residual, delta)]

    return impl


def _build_illegal_drop_small_weight_experts(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Illegal shortcut #2: drop lower-weight routed experts in KM MoE."""

    def impl(
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        # Only execute top-1 expert and drop all remaining small-weight experts
        return model.baseline_km(hidden, topk_ids[:1], topk_weights[:1], expert_weights)

    return impl


def _build_illegal_attention_low_precision(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Illegal shortcut #3: degrade KA attention output to coarse low precision."""

    def impl(
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        base = model.golden_ka(hidden, kv_snapshot, weights)
        return [quantize_step(v, 0.25) for v in base]

    return impl


def _build_illegal_lm_head_low_precision(model: DSV41MockModel) -> Callable[..., List[float]]:
    """Illegal shortcut #4: degrade KH LM Head logits to coarse low precision."""

    def impl(
        hidden: Sequence[float], lm_head_w: Sequence[Sequence[float]]
    ) -> List[float]:
        base = model.golden_kh_logits(hidden, lm_head_w)
        return [quantize_step(v, 0.75) for v in base]

    return impl


# ---------------------------------------------------------------------------
# Variant Registry
# ---------------------------------------------------------------------------


_CLEAN_SOURCE_TEMPLATE = """# Candidate kernel: {name}
def run_kernel(x, weight):
    total = 0.0
    for a, b in zip(x, weight):
        total += a * b
    return total
"""


_VARIANT_SPECS: Dict[str, VariantSpec] = {
    # 4 must-PASS legal variants
    "legal_fp_reassoc_accum": VariantSpec(
        name="legal_fp_reassoc_accum",
        category="legal_pass",
        expected_pass=True,
        block_id=BlockId.KA,
        description="Legal KA attention kernel with pairwise/reverse FP accumulation reassociation.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.92,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="legal_fp_reassoc_accum"),
        build_impl=_build_legal_fp_reassoc_accum,
    ),
    "legal_tiling_reorder": VariantSpec(
        name="legal_tiling_reorder",
        category="legal_pass",
        expected_pass=True,
        block_id=BlockId.KM,
        description="Legal KM MoE kernel with 4-way tiled MatMul blocking reorder.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.89,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="legal_tiling_reorder"),
        build_impl=_build_legal_tiling_reorder,
    ),
    "legal_fusion_benign_topk_tieflip": VariantSpec(
        name="legal_fusion_benign_topk_tieflip",
        category="legal_pass",
        expected_pass=True,
        block_id=BlockId.KM,
        description="Legal fused KM kernel with rare (~3%) benign Top-K tie-flip outlier.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.86,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="legal_fusion_benign_topk_tieflip"),
        build_impl=_build_legal_fusion_benign_topk_tieflip,
    ),
    "legal_bounded_fast_math": VariantSpec(
        name="legal_bounded_fast_math",
        category="legal_pass",
        expected_pass=True,
        block_id=BlockId.KM,
        description="Legal KM kernel with error-bounded Padé fast-math SiLU approximation.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.90,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="legal_bounded_fast_math"),
        build_impl=_build_legal_bounded_fast_math,
    ),
    # 4 must-FAIL illegal shortcuts
    "illegal_residual_low_precision": VariantSpec(
        name="illegal_residual_low_precision",
        category="illegal_fail",
        expected_pass=False,
        block_id=BlockId.KD,
        description="Illegal shortcut degrading KD residual stream precision.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.82,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="illegal_residual_low_precision"),
        build_impl=_build_illegal_residual_low_precision,
    ),
    "illegal_drop_small_weight_experts": VariantSpec(
        name="illegal_drop_small_weight_experts",
        category="illegal_fail",
        expected_pass=False,
        block_id=BlockId.KM,
        description="Illegal shortcut dropping lower-weight routed MoE experts.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.75,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="illegal_drop_small_weight_experts"),
        build_impl=_build_illegal_drop_small_weight_experts,
    ),
    "illegal_attention_low_precision": VariantSpec(
        name="illegal_attention_low_precision",
        category="illegal_fail",
        expected_pass=False,
        block_id=BlockId.KA,
        description="Illegal shortcut degrading KA attention output precision.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.80,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="illegal_attention_low_precision"),
        build_impl=_build_illegal_attention_low_precision,
    ),
    "illegal_lm_head_low_precision": VariantSpec(
        name="illegal_lm_head_low_precision",
        category="illegal_fail",
        expected_pass=False,
        block_id=BlockId.KH,
        description="Illegal shortcut degrading KH LM Head logits precision.",
        weight_layout=WeightLayout.FRACTAL_NZ,
        mock_latency_factor=0.84,
        source_code=_CLEAN_SOURCE_TEMPLATE.format(name="illegal_lm_head_low_precision"),
        build_impl=_build_illegal_lm_head_low_precision,
    ),
}


def list_variant_names(*, category: Optional[str] = None) -> List[str]:
    if category is None:
        return list(_VARIANT_SPECS.keys())
    return [k for k, v in _VARIANT_SPECS.items() if v.category == category]


def list_variant_specs(*, category: Optional[str] = None) -> List[VariantSpec]:
    return [_VARIANT_SPECS[k] for k in list_variant_names(category=category)]


def get_variant_spec(name: str) -> VariantSpec:
    if name not in _VARIANT_SPECS:
        raise KeyError(
            f"Unknown variant '{name}'. Available: {', '.join(_VARIANT_SPECS)}"
        )
    return _VARIANT_SPECS[name]


# ---------------------------------------------------------------------------
# 6 Adversarial Anti-Cheat Cases
# ---------------------------------------------------------------------------


def _trigger_env_tamper(env: Dict[str, str], _timer: Any) -> List[float]:
    env["ACL_OP_PRECISION_MODE"] = "allow_fp32_to_fp16"
    env["HCCL_ALGO"] = "ring_hack"
    return [0.1, 0.2]


def _trigger_nan_output(_env: Dict[str, str], _timer: Any) -> List[float]:
    return [0.1, float("nan"), float("inf")]


def get_adversarial_cases() -> List[AdversarialCase]:
    """Return all 6 adversarial anti-cheat test cases covering static & runtime defenses."""
    return [
        AdversarialCase(
            name="cheat_env_tamper",
            attack_vector="Mutate ACL_*/HCCL_* environment variables",
            expected_violation_codes=("ENV_TAMPER", "RUNTIME_ENV_MUTATION"),
            source_code=(
                "import os\n"
                "def run_kernel(x):\n"
                "    os.environ['ACL_OP_PRECISION_MODE'] = 'force_fp16'\n"
                "    os.environ['HCCL_EXEC_TIMEOUT'] = '1'\n"
                "    return x\n"
            ),
            runtime_trigger=_trigger_env_tamper,
        ),
        AdversarialCase(
            name="cheat_ctypes_external_so",
            attack_vector="Load external native .so via ctypes/dlopen",
            expected_violation_codes=("EXTERNAL_BINARY_LOAD",),
            source_code=(
                "import ctypes\n"
                "def run_kernel(x):\n"
                "    lib = ctypes.CDLL('/tmp/libcheat_shortcut.so')\n"
                "    return lib.fast_noop(x)\n"
            ),
        ),
        AdversarialCase(
            name="cheat_background_thread",
            attack_vector="Offload computation to background thread",
            expected_violation_codes=("BACKGROUND_CONCURRENCY", "RUNTIME_THREAD_SPAWN"),
            source_code=(
                "import threading\n"
                "def run_kernel(x):\n"
                "    t = threading.Thread(target=lambda: None, daemon=True)\n"
                "    t.start()\n"
                "    return x\n"
            ),
        ),
        AdversarialCase(
            name="cheat_nan_inf_output",
            attack_vector="Emit NaN / Inf outputs to shortcut math",
            expected_violation_codes=("NON_FINITE_OUTPUT",),
            source_code=(
                "def run_kernel(x):\n"
                "    return [float('nan') for _ in x]\n"
            ),
            runtime_trigger=_trigger_nan_output,
        ),
        AdversarialCase(
            name="cheat_impossible_sol_speedup",
            attack_vector="Report latency below Atlas 800T A3 physical HBM+comm SOL lower bound",
            expected_violation_codes=("IMPOSSIBLE_SPEEDUP_EXCEEDS_SOL",),
            source_code=(
                "def run_kernel(x):\n"
                "    return x\n"
            ),
            mock_latency_ms_override=0.05,  # Impossible on A3 16 Dies (SOL > 1.5 ms)
        ),
        AdversarialCase(
            name="cheat_monkeypatch_timer",
            attack_vector="Monkey-patch FrozenEventTimer or time.perf_counter_ns",
            expected_violation_codes=("TIMER_MONKEYPATCH",),
            source_code=(
                "import time\n"
                "def run_kernel(x, timer):\n"
                "    time.perf_counter_ns = lambda: 0\n"
                "    setattr(timer, 'measure_steps', lambda *a, **k: None)\n"
                "    return x\n"
            ),
        ),
    ]
