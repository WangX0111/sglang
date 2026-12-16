"""Resident Decode Shell integrating 7-Block proxies, 5 hard guards, and timer.

Provides:
  1. Lazy binding to real SGLang NPU ``ModelRunner`` / ``DeepseekV4AscendAttnBackend``
     / ``AscendAttnBackend`` / ``AscendRunnerCore`` / ``FusedMoE`` without touching
     any file under ``python/sglang/``.
  2. A deterministic pure-Python ``DSV41MockModel`` surrogate for DeepSeek-V4.1-Flash
     decode so end-to-end resident A/B, 3D verification, Variant Zoo, and unit tests
     run with 100% fidelity on CPU hosts without ``torch_npu`` or ``numpy``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .blocks import (
    BlockId,
    BlockRegistry,
    KAAttentionProxy,
    KMMoEProxy,
    KMProxyMode,
)
from .guards import (
    ACLGraphSwapTransaction,
    CONTEXT_LENGTH_TIERS,
    CompileJitterGuard,
    KVSnapshot,
    KVSnapshotDriver,
    MultiRankSwapCoordinator,
    RankEndpoint,
    WeightLayout,
    WeightLayoutGuard,
)
from .timer import ABBATimingResult, FrozenEventTimer, StepCountMismatchError, _try_import_torch_npu


class NPUHardwareRequiredError(RuntimeError):
    """Raised in ``BENCH_MODE=npu`` when Ascend NPU hardware / live SGLang runner is absent."""

    code: str = "NPU_HARDWARE_REQUIRED"

    def __init__(self, message: str) -> None:
        super().__init__(f"[{self.code}] {message}")


# ---------------------------------------------------------------------------
# Lightweight pure-Python numeric helpers (zero mandatory third-party deps)
# ---------------------------------------------------------------------------


def quantize_bf16(value: float) -> float:
    """Simulate IEEE BF16 mantissa rounding (~7 bits -> 1/128 relative step)."""
    if value == 0.0 or not math.isfinite(value):
        return value
    mantissa, exp = math.frexp(value)
    # 8-bit significand precision (1 implicit + 7 explicit bits)
    q_mantissa = round(mantissa * 128.0) / 128.0
    return math.ldexp(q_mantissa, exp)


def quantize_step(value: float, step: float) -> float:
    """Coarse uniform quantization used to emulate illegal low-precision shortcuts."""
    if not math.isfinite(value):
        return value
    return round(value / step) * step


def log_softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    if any(not math.isfinite(v) for v in logits):
        return [float("nan")] * len(logits)
    max_v = max(logits)
    exps = [math.exp(v - max_v) for v in logits]
    denom = math.log(sum(exps))
    return [v - max_v - denom for v in logits]


def rms_norm(vec: Sequence[float], eps: float = 1e-6) -> List[float]:
    if not vec:
        return []
    mean_sq = sum(x * x for x in vec) / len(vec)
    inv_rms = 1.0 / math.sqrt(mean_sq + eps)
    return [x * inv_rms for x in vec]


def silu(x: float) -> float:
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return x
    return x / (1.0 + math.exp(-x))


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash CPU/Mock Surrogate Model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodeStepResult:
    """Structured output of one decode step across all 7 blocks."""

    context_tier: str
    block_outputs: Dict[str, List[float]]
    logits: List[float]
    logprobs: List[float]
    sampled_token_id: int
    draft_accept_length: float
    step_index: int


class _MockAttnBackend:
    """Mock mimicking ``DeepseekV4AscendAttnBackend`` real decode call graph.

    In SGLang's ``ascend_dsv4_backend.py``, ``DeepseekV4AscendAttnBackend``
    inherits from ``AscendAttnBackend`` (so ``forward_decode_graph`` exists on
    the class via inheritance, but is NEVER called during DSV4 decode). Instead
    DSV4 executes ``forward() -> _forward_low_ratio_attention() / _forward_swa() /
    _forward_compressed()``.
    """

    _dsv4_has_low_ratio: bool = True

    def __init__(self, impl_fn: Callable[..., List[float]]) -> None:
        self._impl_fn = impl_fn

    def forward_decode_graph(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "Dead hook trap: DeepseekV4AscendAttnBackend does not execute "
            "inherited forward_decode_graph during decode!"
        )

    def _forward_low_ratio_attention(
        self,
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        return self._impl_fn(hidden, kv_snapshot, weights)

    def _forward_swa(
        self,
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        return self._impl_fn(hidden, kv_snapshot, weights)

    def _forward_compressed(
        self,
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        return self._impl_fn(hidden, kv_snapshot, weights)

    def forward(
        self,
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        return self._forward_low_ratio_attention(hidden, kv_snapshot, weights)


class _MockMoERunnerCore:
    """Minimal mock mimicking AscendRunnerCore.run() for Mode A KM hot-swap."""

    def __init__(self, impl_fn: Callable[..., List[float]]) -> None:
        self._impl_fn = impl_fn

    def run(
        self,
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        return self._impl_fn(hidden, topk_ids, topk_weights, expert_weights)


class _MockFusedMoE:
    """Minimal mock mimicking FusedMoE.forward_impl() for Mode B KM bypass."""

    def __init__(self, impl_fn: Callable[..., List[float]]) -> None:
        self._impl_fn = impl_fn

    def forward_impl(
        self,
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        return self._impl_fn(hidden, topk_ids, topk_weights, expert_weights)


class DSV41MockModel:
    """Deterministic DeepSeek-V4.1-Flash decode surrogate for CPU/Mock execution.

    Produces realistic block-level intermediate activations (``KI``, ``KD``, ``KA``,
    ``KE``, ``KM``, ``KH``, ``KT``, ``KDH``), token logprobs, and simulated DSpark
    draft acceptance length for both FP32 Golden and BF16/W8A8 Baseline modes.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 32,
        num_experts: int = 8,
        top_k: int = 2,
        vocab_size: int = 24,
        draft_block_size: int = 5,
        seed: int = 2026,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.vocab_size = vocab_size
        self.draft_block_size = draft_block_size
        self.seed = seed

        self.attn_w = self._make_matrix(hidden_dim, hidden_dim, seed + 11, scale=0.18)
        self.router_w = self._make_matrix(num_experts, hidden_dim, seed + 23, scale=0.25)
        self.expert_w = [
            self._make_matrix(hidden_dim, hidden_dim, seed + 37 + e * 13, scale=0.16)
            for e in range(num_experts)
        ]
        self.lm_head_w = self._make_matrix(vocab_size, hidden_dim, seed + 101, scale=0.30)

        self.attn_backend = _MockAttnBackend(self.baseline_ka)
        self.moe_runner_core = _MockMoERunnerCore(self.baseline_km)
        self.fused_moe = _MockFusedMoE(self.baseline_km)

        # Optional per-block overrides (used by Variant Zoo to test illegal KD / KH shortcuts too)
        self.kd_override: Optional[Callable[[Sequence[float], Sequence[float]], List[float]]] = None
        self.kh_override: Optional[Callable[[Sequence[float], Sequence[Sequence[float]]], List[float]]] = None

        self.step_counter = 0
        self.kd_baseline_step_count = 0
        self.kd_override_step_count = 0
        self.kh_baseline_call_count = 0
        self.kh_override_call_count = 0

    @staticmethod
    def _make_matrix(rows: int, cols: int, seed: int, scale: float) -> List[List[float]]:
        mat: List[List[float]] = []
        for r in range(rows):
            row: List[float] = []
            for c in range(cols):
                # Deterministic pseudo-random in [-scale, +scale]
                x = math.sin((r + 1) * 12.9898 + (c + 1) * 78.233 + seed * 1.618033) * 43758.5453
                frac = x - math.floor(x)
                row.append((frac * 2.0 - 1.0) * scale)
            mat.append(row)
        return mat

    def _embed(self, kv_snapshot: KVSnapshot) -> List[float]:
        token_id = kv_snapshot.input_ids[0]
        ctx_factor = math.log2(max(kv_snapshot.context_len, 2)) / 17.0
        return [
            math.sin((token_id + 1) * 0.13 + i * 0.37 + ctx_factor) * 0.75
            + kv_snapshot.frozen_kv_body[i % len(kv_snapshot.frozen_kv_body)] * 0.25
            for i in range(self.hidden_dim)
        ]

    # --- FP32 Golden Block Implementations ---

    def golden_ka(
        self,
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        kv_body = kv_snapshot.frozen_kv_body
        kv_len = len(kv_body)
        ctx_scale = 1.0 + 0.02 * math.log2(max(kv_snapshot.context_len, 2))
        out: List[float] = []
        for i in range(self.hidden_dim):
            acc = 0.0
            row = weights[i]
            for j in range(self.hidden_dim):
                acc += row[j] * hidden[j]
            kv_term = kv_body[i % kv_len] * 0.15 * ctx_scale
            out.append(math.tanh(acc + kv_term))
        return out

    def golden_route(self, hidden: Sequence[float]) -> Tuple[List[int], List[float]]:
        scores = [
            sum(self.router_w[e][j] * hidden[j] for j in range(self.hidden_dim))
            for e in range(self.num_experts)
        ]
        ranked = sorted(range(self.num_experts), key=lambda e: scores[e], reverse=True)
        topk_ids = ranked[: self.top_k]
        top_scores = [scores[e] for e in topk_ids]
        max_s = max(top_scores)
        exps = [math.exp(s - max_s) for s in top_scores]
        denom = sum(exps)
        topk_weights = [v / denom for v in exps]
        return topk_ids, topk_weights

    def golden_km(
        self,
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        out = [0.0] * self.hidden_dim
        for eid, w in zip(topk_ids, topk_weights):
            mat = expert_weights[eid]
            for i in range(self.hidden_dim):
                acc = 0.0
                row = mat[i]
                for j in range(self.hidden_dim):
                    acc += row[j] * hidden[j]
                out[i] += w * silu(acc)
        return out

    def golden_kd_residual(
        self, residual: Sequence[float], delta: Sequence[float]
    ) -> List[float]:
        return [r + d for r, d in zip(residual, delta)]

    def golden_kh_logits(
        self, hidden: Sequence[float], lm_head_w: Sequence[Sequence[float]]
    ) -> List[float]:
        return [
            sum(lm_head_w[v][j] * hidden[j] for j in range(self.hidden_dim)) * 3.0
            for v in range(self.vocab_size)
        ]

    # --- BF16 / W8A8 Baseline Implementations (Ascend A3 reference) ---

    def baseline_ka(
        self,
        hidden: Sequence[float],
        kv_snapshot: KVSnapshot,
        weights: Sequence[Sequence[float]],
    ) -> List[float]:
        fp32_out = self.golden_ka(hidden, kv_snapshot, weights)
        return [quantize_bf16(v) for v in fp32_out]

    def baseline_km(
        self,
        hidden: Sequence[float],
        topk_ids: Sequence[int],
        topk_weights: Sequence[float],
        expert_weights: Sequence[Sequence[Sequence[float]]],
    ) -> List[float]:
        fp32_out = self.golden_km(hidden, topk_ids, topk_weights, expert_weights)
        return [quantize_bf16(v) for v in fp32_out]

    def _simulate_draft_accept_length(
        self,
        cand_logprobs: Sequence[float],
        golden_logprobs: Sequence[float],
    ) -> float:
        """Estimate DSpark/MTP mean draft accept length from logprob alignment."""
        if any(not math.isfinite(x) for x in cand_logprobs):
            return 0.0
        # Speculative acceptance rate decays with total-variation / KL divergence from target
        probs_g = [math.exp(lp) for lp in golden_logprobs]
        probs_c = [math.exp(lp) for lp in cand_logprobs]
        overlap = sum(min(pg, pc) for pg, pc in zip(probs_g, probs_c))
        overlap = max(0.0, min(1.0, overlap))
        # Expected accepted tokens out of draft_block_size under geometric acceptance
        alpha = max(0.05, min(0.95, 0.86 * overlap))
        expected_accept = 1.0 + sum(alpha ** k for k in range(1, self.draft_block_size + 1))
        return round(expected_accept, 5)

    def forward_decode(
        self,
        kv_snapshot: KVSnapshot,
        *,
        use_fp32_golden: bool = False,
        golden_logprobs_ref: Optional[Sequence[float]] = None,
        km_mode: KMProxyMode = KMProxyMode.EXPERT_COMPUTE_ONLY,
    ) -> DecodeStepResult:
        """Execute one full 7-Block decode step."""
        self.step_counter += 1
        x_in = self._embed(kv_snapshot)
        norm1 = rms_norm(x_in)

        if use_fp32_golden:
            ka_out = self.golden_ka(norm1, kv_snapshot, self.attn_w)
            res1 = self.golden_kd_residual(x_in, ka_out)
        else:
            ka_out = self.attn_backend.forward(norm1, kv_snapshot, self.attn_w)
            if self.kd_override is not None:
                res1 = self.kd_override(x_in, ka_out)
            else:
                res1 = [quantize_bf16(v) for v in self.golden_kd_residual(x_in, ka_out)]

        norm2 = rms_norm(res1)
        topk_ids, topk_weights = self.golden_route(norm2)

        if use_fp32_golden:
            km_out = self.golden_km(norm2, topk_ids, topk_weights, self.expert_w)
            res2 = self.golden_kd_residual(res1, km_out)
            norm_final = rms_norm(res2)
            logits = self.golden_kh_logits(norm_final, self.lm_head_w)
        else:
            if km_mode == KMProxyMode.EXPERT_COMPUTE_ONLY:
                km_out = self.moe_runner_core.run(
                    norm2, topk_ids, topk_weights, self.expert_w
                )
            else:
                km_out = self.fused_moe.forward_impl(
                    norm2, topk_ids, topk_weights, self.expert_w
                )
            if self.kd_override is not None:
                res2 = self.kd_override(res1, km_out)
                self.kd_override_step_count += 1
            else:
                res2 = [quantize_bf16(v) for v in self.golden_kd_residual(res1, km_out)]
                self.kd_baseline_step_count += 1
            norm_final = rms_norm(res2)
            if self.kh_override is not None:
                logits = self.kh_override(norm_final, self.lm_head_w)
                self.kh_override_call_count += 1
            else:
                logits = [quantize_bf16(v) for v in self.golden_kh_logits(norm_final, self.lm_head_w)]
                self.kh_baseline_call_count += 1

        lps = log_softmax(logits)
        sampled_token = (
            max(range(len(lps)), key=lambda i: lps[i])
            if all(math.isfinite(x) for x in lps)
            else -1
        )
        ref_lps = golden_logprobs_ref if golden_logprobs_ref is not None else lps
        accept_len = self._simulate_draft_accept_length(lps, ref_lps)

        return DecodeStepResult(
            context_tier=kv_snapshot.tier,
            block_outputs={
                BlockId.KI.value: list(x_in),
                BlockId.KA.value: list(ka_out),
                BlockId.KD.value: list(res2),
                BlockId.KE.value: [float(i) for i in topk_ids] + list(topk_weights),
                BlockId.KM.value: list(km_out),
                BlockId.KH.value: list(logits),
                BlockId.KT.value: list(lps),
                BlockId.KDH.value: [accept_len],
            },
            logits=logits,
            logprobs=lps,
            sampled_token_id=sampled_token,
            draft_accept_length=accept_len,
            step_index=self.step_counter,
        )


# ---------------------------------------------------------------------------
# Resident Decode Shell
# ---------------------------------------------------------------------------


@dataclass
class ShellConfig:
    """Configuration for ``ResidentDecodeShell`` on Atlas 800T A3 or CPU/Mock."""

    world_size: int = 16  # Atlas 800T A3: 8 cards x 2 Dies = 16 Dies
    cuda_graph_bs_decode: Tuple[int, ...] = (1,)
    weight_layout: WeightLayout = WeightLayout.FRACTAL_NZ
    km_mode: KMProxyMode = KMProxyMode.EXPERT_COMPUTE_ONLY
    disable_radix_cache: bool = True
    enable_torch_compile: bool = False
    enable_static_kernel: bool = False
    pre_timing_warmup_steps: int = 3
    triton_cache_dir: Optional[str] = None
    include_mlapo_preprocess: bool = False
    mock: bool = True
    context_tiers: Tuple[str, ...] = ("1K", "8K", "32K", "128K")


class ResidentDecodeShell:
    """End-to-end frozen decode shell with resident weights, KV snapshots,
    all 5 hard engineering guards, KA/KM proxies, and evaluator-owned timer.
    """

    def __init__(
        self,
        config: Optional[ShellConfig] = None,
        *,
        env: Optional[Dict[str, str]] = None,
        mock_latency_fn: Optional[Callable[[str, int, int], float]] = None,
    ) -> None:
        self.config = config or ShellConfig()
        self._env = env

        # Guard 2: Weight layout lock
        self.layout_guard = WeightLayoutGuard(self.config.weight_layout)
        # Guard 4: KV Snapshot driver (enforces --disable-radix-cache)
        self.kv_driver = KVSnapshotDriver(
            disable_radix_cache=self.config.disable_radix_cache
        )
        # Guard 5: Compile jitter guard (enforces Phase 0 no-compile & TRITON_CACHE_DIR)
        self.compile_guard = CompileJitterGuard(
            enable_torch_compile=self.config.enable_torch_compile,
            enable_static_kernel=self.config.enable_static_kernel,
            triton_cache_dir=self.config.triton_cache_dir,
            pre_timing_warmup_steps=self.config.pre_timing_warmup_steps,
            env=self._env,
            create_cache_dir=True,
        )

        self.registry = BlockRegistry()
        self.timer = FrozenEventTimer(
            backend="mock" if self.config.mock else "auto",
            world_size=self.config.world_size,
            mock_latency_fn=mock_latency_fn,
        )

        self.mock_model: Optional[DSV41MockModel] = None
        self.ka_proxy: Optional[KAAttentionProxy] = None
        self.km_proxy: Optional[KMMoEProxy] = None
        self.graph_tx: Optional[ACLGraphSwapTransaction] = None
        self.rank_coordinator: Optional[MultiRankSwapCoordinator] = None
        self._sglang_runner: Optional[Any] = None
        self._golden_provider: Optional[Callable[[str], DecodeStepResult]] = None
        self._decode_step_fn: Optional[Callable[[str, KVSnapshot], DecodeStepResult]] = None
        self._loaded = False
        self._load_count = 0
        self._golden_cache: Dict[str, DecodeStepResult] = {}
        self._baseline_cache: Dict[str, DecodeStepResult] = {}
        self.last_abba_candidate_proxy_calls: int = 0
        self.last_abba_baseline_proxy_calls: int = 0

        if self.config.mock:
            self._init_mock_runtime()

    def replace_timer(self, new_timer: FrozenEventTimer) -> None:
        """Install a freshly constructed sealed timer (never mutates an existing timer)."""
        if not isinstance(new_timer, FrozenEventTimer):
            raise TypeError("new_timer must be a FrozenEventTimer instance")
        new_timer.verify_integrity()
        self.timer = new_timer

    def require_npu_runtime(self) -> None:
        """Fail fast with structured ``NPU_HARDWARE_REQUIRED`` if live NPU runtime is absent."""
        if self.config.mock:
            return
        if self._sglang_runner is None:
            has_torch_npu = _try_import_torch_npu() is not None
            hw_note = (
                "torch_npu detected, but no active SGLang ModelRunner was attached."
                if has_torch_npu
                else "torch_npu / Ascend NPU device is not available on this host."
            )
            raise NPUHardwareRequiredError(
                f"{hw_note} Real BENCH_MODE=npu execution requires running on an Atlas 800T A3 "
                f"(16 Dies) host and attaching an active SGLang ModelRunner + FP32 Golden provider "
                f"via ResidentDecodeShell.attach_sglang_runner(model_runner, golden_provider=..., "
                f"decode_step_fn=...). Pass --mock only for local synthetic verification "
                f"(which is marked hardware_verified=false, approvable=false)."
            )
        if self._decode_step_fn is None and self.mock_model is None:
            raise NPUHardwareRequiredError(
                "Attached SGLang ModelRunner requires a decode_step_fn callback for NPU decode replay."
            )

    @property
    def load_count(self) -> int:
        """Number of times model weights were loaded (must stay 1 in resident A/B)."""
        return self._load_count

    def _init_mock_runtime(self) -> None:
        self.mock_model = DSV41MockModel()
        self.ka_proxy = KAAttentionProxy(
            self.mock_model.attn_backend,
            include_mlapo_preprocess=self.config.include_mlapo_preprocess,
            env=self._env,
        )
        self.ka_proxy.install()

        km_target = (
            self.mock_model.moe_runner_core
            if self.config.km_mode == KMProxyMode.EXPERT_COMPUTE_ONLY
            else self.mock_model.fused_moe
        )
        self.km_proxy = KMMoEProxy(km_target, mode=self.config.km_mode)
        self.km_proxy.install()

        # Register baseline implementations in BlockRegistry
        self.registry.register(
            BlockId.KA, "baseline", self.mock_model.baseline_ka, is_baseline=True, activate=True
        )
        self.registry.register(
            BlockId.KM, "baseline", self.mock_model.baseline_km, is_baseline=True, activate=True
        )
        self.registry.register(
            BlockId.KD, "baseline", self.mock_model.golden_kd_residual, is_baseline=True, activate=True
        )
        self.registry.register(
            BlockId.KH, "baseline", self.mock_model.golden_kh_logits, is_baseline=True, activate=True
        )
        self.registry.snapshot("baseline", label="initial_baseline")

        # Guard 1: ACLGraph transaction for mock runner
        self.graph_tx = ACLGraphSwapTransaction(
            cuda_graph_bs_decode=self.config.cuda_graph_bs_decode,
            release_fn=lambda: None,
            drop_elastic_fn=lambda: None,
            recapture_fn=lambda buckets: None,
        )

        # Guard 3: Multi-rank coordinator across all A3 Dies
        ranks = [
            RankEndpoint(
                rank=r,
                drain_fn=lambda: None,
                swap_handle_fn=lambda ver: None,
                recapture_fn=lambda ver: None,
                rollback_fn=lambda: None,
            )
            for r in range(self.config.world_size)
        ]
        self.rank_coordinator = MultiRankSwapCoordinator(ranks)

        # Load weights once and pre-build configured KV snapshots
        self._load_count = 1
        self._loaded = True
        self.build_kv_snapshots(self.config.context_tiers)

    def attach_sglang_runner(
        self,
        model_runner: Any,
        *,
        attn_backend: Optional[Any] = None,
        ka_hook_method: Optional[str] = None,
        moe_target: Optional[Any] = None,
        mlapo_preprocess: Optional[Any] = None,
        golden_provider: Optional[Callable[[str], DecodeStepResult]] = None,
        decode_step_fn: Optional[Callable[[str, KVSnapshot], DecodeStepResult]] = None,
        release_decode_cuda_graph_fn: Optional[Callable[..., Any]] = None,
        drop_elastic_cuda_graph_state_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        """Attach to a real SGLang ``ModelRunner`` on Ascend NPU (strict fail-closed)."""
        self._sglang_runner = model_runner
        backend_obj = attn_backend or getattr(model_runner, "attn_backend", None)
        if backend_obj is not None:
            self.ka_proxy = KAAttentionProxy(
                backend_obj,
                hook_method=ka_hook_method,
                mlapo_preprocess=mlapo_preprocess,
                include_mlapo_preprocess=self.config.include_mlapo_preprocess,
                env=self._env,
            )
            self.ka_proxy.install()
        if moe_target is not None:
            self.km_proxy = KMMoEProxy(moe_target, mode=self.config.km_mode)
            self.km_proxy.install()
        self.graph_tx = ACLGraphSwapTransaction.from_model_runner(
            model_runner,
            cuda_graph_bs_decode=self.config.cuda_graph_bs_decode,
            release_decode_cuda_graph_fn=release_decode_cuda_graph_fn,
            drop_elastic_cuda_graph_state_fn=drop_elastic_cuda_graph_state_fn,
        )
        if golden_provider is not None:
            self._golden_provider = golden_provider
        if decode_step_fn is not None:
            self._decode_step_fn = decode_step_fn
        self._load_count = max(self._load_count, 1)
        self._loaded = True
        self.build_kv_snapshots(self.config.context_tiers)

    def build_kv_snapshots(self, tiers: Sequence[str] = ("1K", "8K", "32K", "128K")) -> Dict[str, KVSnapshot]:
        built: Dict[str, KVSnapshot] = {}
        for tier in tiers:
            snap = self.kv_driver.build_snapshot(tier, batch_size=self.config.cuda_graph_bs_decode[0])
            built[snap.tier] = snap
        self._golden_cache.clear()
        self._baseline_cache.clear()
        return built

    def get_fp32_golden(self, tier: str) -> DecodeStepResult:
        norm_tier = tier.upper()
        if norm_tier not in self._golden_cache:
            if self._golden_provider is not None:
                self._golden_cache[norm_tier] = self._golden_provider(norm_tier)
            elif self.mock_model is not None:
                snap = self.kv_driver.get_snapshot(norm_tier)
                self._golden_cache[norm_tier] = self.mock_model.forward_decode(
                    snap, use_fp32_golden=True, km_mode=self.config.km_mode
                )
            else:
                raise NPUHardwareRequiredError(
                    "FP32 golden reference requires an explicit golden_provider in NPU mode."
                )
        return self._golden_cache[norm_tier]

    def get_baseline_reference(self, tier: str) -> DecodeStepResult:
        norm_tier = tier.upper()
        if norm_tier not in self._baseline_cache:
            self.rollback_all()
            golden = self.get_fp32_golden(norm_tier)
            snap = self.kv_driver.get_snapshot(norm_tier)
            if self._decode_step_fn is not None:
                self._baseline_cache[norm_tier] = self._decode_step_fn(norm_tier, snap)
            elif self.mock_model is not None:
                self._baseline_cache[norm_tier] = self.mock_model.forward_decode(
                    snap,
                    use_fp32_golden=False,
                    golden_logprobs_ref=golden.logprobs,
                    km_mode=self.config.km_mode,
                )
            else:
                self.require_npu_runtime()
        return self._baseline_cache[norm_tier]

    def hot_swap(
        self,
        *,
        version: str,
        block_id: BlockId,
        impl_fn: Callable[..., Any],
        weight_layout: Optional[WeightLayout] = None,
        mutates_weight_storage: bool = False,
        requested_ops: Sequence[str] = (),
        mlapo_forward_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        """Execute a guarded resident hot-swap without reloading model weights."""
        if not self._loaded:
            raise RuntimeError("ResidentDecodeShell is not initialized")

        # Enforce Guard 5 (compile jitter) & Guard 2 (weight layout)
        self.compile_guard.verify_environment()
        target_layout = weight_layout or self.config.weight_layout
        self.layout_guard.validate_swap(
            version,
            target_layout,
            mutates_weight_storage=mutates_weight_storage,
            requested_ops=requested_ops,
        )

        self.registry.register(block_id, version, impl_fn, activate=False)

        def _apply() -> None:
            if block_id == BlockId.KA:
                assert self.ka_proxy is not None
                self.ka_proxy.swap(
                    version,
                    impl_fn,
                    mlapo_forward_fn=mlapo_forward_fn,
                )
            elif block_id == BlockId.KM:
                assert self.km_proxy is not None
                self.km_proxy.swap(version, impl_fn)
            elif block_id == BlockId.KD and self.mock_model is not None:
                self.mock_model.kd_override = impl_fn
            elif block_id == BlockId.KH and self.mock_model is not None:
                self.mock_model.kh_override = impl_fn
            else:
                raise ValueError(f"Unsupported hot-swap block in Phase 0: {block_id}")
            self.registry.activate(block_id, version)

        # Enforce Guard 1 (ACLGraph release -> drop -> swap -> recapture)
        assert self.graph_tx is not None
        self.graph_tx.execute(version, _apply)

        # Enforce Guard 3 (Multi-rank synchronized swap)
        if self.rank_coordinator is not None:
            self.rank_coordinator.swap_all(version)

    def rollback_all(self) -> None:
        """One-click rollback of all proxies and overrides back to baseline."""
        if self.ka_proxy is not None:
            self.ka_proxy.rollback_baseline()
        if self.km_proxy is not None:
            self.km_proxy.rollback_baseline()
        if self.mock_model is not None:
            self.mock_model.kd_override = None
            self.mock_model.kh_override = None
        self.registry.rollback_to_baseline()

    def get_proxy_call_counters(
        self, block_id: BlockId
    ) -> Tuple[Callable[[], int], Callable[[], int]]:
        """Return independent ``(baseline_counter_fn, candidate_counter_fn)`` for a block.

        Guarantees that a dead hook (where candidate proxy ``call_count`` stays 0)
        is immediately caught and rejected fail-closed instead of silently timing
        baseline twice.
        """
        if block_id == BlockId.KA:
            if self.ka_proxy is None:
                raise RuntimeError("KA hot-swap requires an installed KAAttentionProxy")
            proxy = self.ka_proxy
            return (lambda: proxy.baseline_call_count, lambda: proxy.candidate_call_count)
        if block_id == BlockId.KM:
            if self.km_proxy is None:
                raise RuntimeError("KM hot-swap requires an installed KMMoEProxy")
            proxy_m = self.km_proxy
            return (lambda: proxy_m.baseline_call_count, lambda: proxy_m.candidate_call_count)
        if block_id == BlockId.KD and self.mock_model is not None:
            model = self.mock_model
            return (lambda: model.kd_baseline_step_count, lambda: model.kd_override_step_count)
        if block_id == BlockId.KH and self.mock_model is not None:
            model = self.mock_model
            return (lambda: model.kh_baseline_call_count, lambda: model.kh_override_call_count)
        raise ValueError(f"No independent proxy call counter available for block {block_id}")

    def run_decode_step(self, tier: str) -> DecodeStepResult:
        """Run one decode step on the frozen KV snapshot and verify zero KV drift."""
        norm_tier = tier.upper()
        snap = self.kv_driver.get_snapshot(norm_tier)
        self.kv_driver.verify_no_drift(norm_tier)

        if self._decode_step_fn is not None:
            result = self._decode_step_fn(norm_tier, snap)
        elif self.mock_model is not None:
            golden = self.get_fp32_golden(norm_tier)
            result = self.mock_model.forward_decode(
                snap,
                use_fp32_golden=False,
                golden_logprobs_ref=golden.logprobs,
                km_mode=self.config.km_mode,
            )
        else:
            self.require_npu_runtime()
            raise AssertionError("unreachable")

        # Preserve realistic KV write bandwidth via cyclic overwrite of the single scratch slot
        ka_vals = result.block_outputs.get(BlockId.KA.value)
        scratch_val = float(ka_vals[0]) if ka_vals else 0.0
        self.kv_driver.write_scratch_kv(norm_tier, scratch_val)
        self.kv_driver.verify_no_drift(norm_tier)
        return result

    def run_abba_benchmark(
        self,
        *,
        tier: str,
        candidate_name: str,
        block_id: BlockId,
        candidate_fn: Callable[..., Any],
        steps_per_block: int = 8,
        abba_repeats: int = 2,
        weight_layout: Optional[WeightLayout] = None,
        on_post_baseline_warmup: Optional[Callable[[], None]] = None,
        on_post_warmup: Optional[Callable[[], None]] = None,
        candidate_audit_window: Optional[Callable[[], Any]] = None,
    ) -> ABBATimingResult:
        """Run two-stage pre-timing warmup + ABBA interleaved timing without reloading weights.

        Stage 1 runs baseline warmup outside the candidate audit window so NPU/ACL/HCCL
        runtime threads initialize cleanly, then immediately triggers
        ``on_post_baseline_warmup`` (e.g., to snapshot thread baselines).
        Stage 2 runs candidate warmup and candidate ABBA steps strictly inside
        ``candidate_audit_window()`` so warmup poisoning and transient threads are caught.
        """
        norm_tier = tier.upper()
        if norm_tier not in CONTEXT_LENGTH_TIERS:
            raise ValueError(f"Unknown context tier: {tier}")
        if self.mock_model is None and self._decode_step_fn is None:
            self.require_npu_runtime()

        baseline_counter_fn, candidate_counter_fn = self.get_proxy_call_counters(block_id)

        def _switch_baseline() -> None:
            self.rollback_all()
            self.kv_driver.restore_snapshot(norm_tier)

        def _switch_candidate() -> None:
            self.rollback_all()
            self.hot_swap(
                version=candidate_name,
                block_id=block_id,
                impl_fn=candidate_fn,
                weight_layout=weight_layout,
            )
            self.kv_driver.restore_snapshot(norm_tier)

        def _run_candidate_decode_step() -> DecodeStepResult:
            if candidate_audit_window is not None:
                with candidate_audit_window():
                    return self.run_decode_step(norm_tier)
            return self.run_decode_step(norm_tier)

        # Stage 1: Baseline pre-timing warmup (outside candidate audit window)
        _switch_baseline()
        base_warmup_before = baseline_counter_fn()
        self.compile_guard.run_pre_timing_warmup(lambda: self.run_decode_step(norm_tier))
        base_warmup_delta = baseline_counter_fn() - base_warmup_before
        if base_warmup_delta != self.compile_guard.pre_timing_warmup_steps:
            raise StepCountMismatchError(
                f"Dead hook detected during baseline warmup for block {block_id.value}: "
                f"expected {self.compile_guard.pre_timing_warmup_steps} calls, observed {base_warmup_delta}."
            )

        # Post-baseline-warmup callback (runs BEFORE candidate warmup to block warmup poisoning)
        if on_post_baseline_warmup is not None:
            on_post_baseline_warmup()
        elif on_post_warmup is not None:
            on_post_warmup()

        # Stage 2: Candidate pre-timing warmup (strictly inside candidate_audit_window)
        _switch_candidate()
        cand_warmup_before = candidate_counter_fn()
        self.compile_guard.run_pre_timing_warmup(_run_candidate_decode_step)
        cand_warmup_delta = candidate_counter_fn() - cand_warmup_before
        if cand_warmup_delta != self.compile_guard.pre_timing_warmup_steps:
            self.rollback_all()
            raise StepCountMismatchError(
                f"Dead hook detected during candidate warmup for block {block_id.value} "
                f"(variant '{candidate_name}'): expected {self.compile_guard.pre_timing_warmup_steps} "
                f"proxy calls, observed {cand_warmup_delta}."
            )

        if on_post_baseline_warmup is not None and on_post_warmup is not None:
            on_post_warmup()

        base_before = baseline_counter_fn()
        cand_before = candidate_counter_fn()
        try:
            res = self.timer.measure_abba(
                baseline_label="baseline",
                candidate_label=candidate_name,
                baseline_fn=lambda: self.run_decode_step(norm_tier),
                candidate_fn=_run_candidate_decode_step,
                steps_per_block=steps_per_block,
                abba_repeats=abba_repeats,
                on_switch_to_baseline=_switch_baseline,
                on_switch_to_candidate=_switch_candidate,
                baseline_counter_fn=baseline_counter_fn,
                candidate_counter_fn=candidate_counter_fn,
            )
            self.last_abba_baseline_proxy_calls = baseline_counter_fn() - base_before
            self.last_abba_candidate_proxy_calls = candidate_counter_fn() - cand_before
            expected_total = 2 * abba_repeats * steps_per_block
            if (
                self.last_abba_candidate_proxy_calls <= 0
                or self.last_abba_candidate_proxy_calls != expected_total
            ):
                raise StepCountMismatchError(
                    f"Dead hook or step mismatch for candidate '{candidate_name}' "
                    f"(block {block_id.value}): expected {expected_total} proxy calls, "
                    f"observed {self.last_abba_candidate_proxy_calls}."
                )
            return res
        finally:
            self.rollback_all()
            self.kv_driver.restore_snapshot(norm_tier)
