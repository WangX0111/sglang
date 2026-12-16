"""7-Block decode boundary contract and zero-invasive KA/KM hot-swap proxies.

All SGLang NPU runtime symbols (``DeepseekV4AscendAttnBackend``,
``AscendAttnBackend``, ``NPUFusedMLAPreprocess``, ``AscendRunnerCore``,
``FusedMoE``) are lazily resolved so this module works identically on CPU/Mock
hosts without ``torch_npu`` installed and on Ascend A3 hosts.
"""

from __future__ import annotations

import copy
import importlib
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


class BlockId(str, Enum):
    """Canonical 7-Block (+ draft-head split) decode boundary identifiers.

    Taxonomy:
      - KI:  Input / Embedding / Position preparation
      - KD:  Decode Layer Norm & Residual spine (RMSNorm + Residual Add)
      - KDH: Decode Speculative Draft Head (MTP / DSpark draft step)
      - KE:  Expert Router / Gating / Top-K & Dispatch-Combine shell
      - KA:  Attention (MLA / DSA / DSV4 decode attention + optional MLAPO)
      - KM:  MoE Experts (Grouped MatMul + SwiGLU + optional comm-compute fusion)
      - KH:  LM Head (Final Norm + Vocab Projection)
      - KT:  Token Sampling / Verification (Logits -> Top-K/Top-P / Spec Verify)
    """

    KI = "KI"
    KD = "KD"
    KDH = "KDH"
    KE = "KE"
    KA = "KA"
    KM = "KM"
    KH = "KH"
    KT = "KT"


@dataclass(frozen=True)
class BlockBoundarySpec:
    """Declarative boundary contract for one decode block."""

    block_id: BlockId
    name: str
    description: str
    input_contract: Tuple[str, ...]
    output_contract: Tuple[str, ...]
    sglang_target_symbols: Tuple[str, ...]
    hot_swappable_phase0: bool = False
    frozen_invariants: Tuple[str, ...] = ()


BLOCK_SPECS: Dict[BlockId, BlockBoundarySpec] = {
    BlockId.KI: BlockBoundarySpec(
        block_id=BlockId.KI,
        name="Input & Embedding",
        description="Static decode buffer load (input_ids/positions) and token embedding lookup.",
        input_contract=("input_ids[B]", "positions[B]"),
        output_contract=("hidden_states[B, H]",),
        sglang_target_symbols=(
            "sglang.srt.model_executor.runner.decode_cuda_graph_runner:DecodeCudaGraphRunner.load_batch",
        ),
        hot_swappable_phase0=False,
        frozen_invariants=("input_ids/positions frozen across KV-snapshot replay",),
    ),
    BlockId.KD: BlockBoundarySpec(
        block_id=BlockId.KD,
        name="Decode Residual & Norm Spine",
        description="RMSNorm, fused add_rms_norm, and residual accumulation spine.",
        input_contract=("hidden_states[B, H]", "residual[B, H]"),
        output_contract=("normed_hidden[B, H]", "residual[B, H]"),
        sglang_target_symbols=(
            "sglang.srt.layers.layernorm:RMSNorm.forward_npu",
        ),
        hot_swappable_phase0=False,
        frozen_invariants=("residual stream precision MUST remain BF16/FP32-equivalent",),
    ),
    BlockId.KDH: BlockBoundarySpec(
        block_id=BlockId.KDH,
        name="Speculative Draft Head (MTP / DSpark)",
        description="Speculative draft token generation & verify metadata head.",
        input_contract=("hidden_states[B, H]", "draft_kv_state"),
        output_contract=("draft_tokens[B, K]", "draft_logits[B, K, V]"),
        sglang_target_symbols=(
            "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend:NPUCudaGraphBackend.replay",
        ),
        hot_swappable_phase0=False,
        frozen_invariants=("accept_length drift bounded by verifier",),
    ),
    BlockId.KE: BlockBoundarySpec(
        block_id=BlockId.KE,
        name="Expert Routing & Dispatch Shell",
        description="MoE router Top-K gating and AscendOps/DeepEP dispatch-combine shell.",
        input_contract=("hidden_states[B, H]",),
        output_contract=("topk_weights[B, K]", "topk_ids[B, K]", "dispatched_tokens"),
        sglang_target_symbols=(
            "sglang.srt.hardware_backend.npu.moe.topk:fused_topk_npu",
            "sglang.srt.layers.moe.token_dispatcher.ascend_ops:AscendOpsDispatcher",
        ),
        hot_swappable_phase0=False,
        frozen_invariants=("HCCL/DeepEP communication group & symm buffers remain frozen",),
    ),
    BlockId.KA: BlockBoundarySpec(
        block_id=BlockId.KA,
        name="Decode Attention (MLA / DSA / DSV4)",
        description="Decode attention core via DeepseekV4AscendAttnBackend / AscendAttnBackend.",
        input_contract=("q", "k", "v", "layer", "forward_batch", "save_kv_cache"),
        output_contract=("attn_output[B, H]",),
        sglang_target_symbols=(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend:AscendAttnBackend.forward_decode_graph",
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend:DeepseekV4AscendAttnBackend.forward",
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend:LowRatioCompressAscendBackendMixin._forward_low_ratio_attention",
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend:DeepseekV4AscendAttnBackend._forward_swa",
            "sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend:DeepseekV4AscendAttnBackend._forward_compressed",
            "sglang.srt.hardware_backend.npu.attention.mla_preprocess:NPUFusedMLAPreprocess.forward",
        ),
        hot_swappable_phase0=True,
        frozen_invariants=(
            "SGLANG_NPU_USE_MLAPO contract locked or NPUFusedMLAPreprocess included in KA",
            "out_cache_loc writes only to fixed scratch slot",
        ),
    ),
    BlockId.KM: BlockBoundarySpec(
        block_id=BlockId.KM,
        name="MoE Expert Compute / Comm-Compute Fusion",
        description="Mode A: AscendRunnerCore.run() pure expert compute; Mode B: FusedMoE.forward_impl() bypass.",
        input_contract=("runner_input_or_hidden_states", "router_logits_or_topk"),
        output_contract=("moe_output[B, H]",),
        sglang_target_symbols=(
            "sglang.srt.layers.moe.moe_runner.ascend:AscendRunnerCore.run",
            "sglang.srt.layers.moe.fused_moe_triton.layer:FusedMoE.forward_impl",
            "sglang.srt.hardware_backend.npu.moe.fuseep:forward_fuseep",
            "sglang.srt.hardware_backend.npu.moe.mega_moe:run_mega_moe",
        ),
        hot_swappable_phase0=True,
        frozen_invariants=(
            "Single WeightLayout locked per resident session",
            "Mode A leaves AscendOpsDispatcher/DeepEP communication untouched",
        ),
    ),
    BlockId.KH: BlockBoundarySpec(
        block_id=BlockId.KH,
        name="LM Head Projection",
        description="Final RMSNorm and vocabulary projection (DP LM Head on A3 16 Dies).",
        input_contract=("hidden_states[B, H]",),
        output_contract=("logits[B, V]",),
        sglang_target_symbols=(
            "sglang.srt.layers.logits_processor:LogitsProcessor.forward",
        ),
        hot_swappable_phase0=False,
        frozen_invariants=("Logits precision checked by 3D logprob verifier",),
    ),
    BlockId.KT: BlockBoundarySpec(
        block_id=BlockId.KT,
        name="Token Sampler & Verifier",
        description="SamplingPipeline / Sampler (sgl_kernel_npu top_k_top_p) and D2H sync.",
        input_contract=("logits[B, V]", "sampling_info"),
        output_contract=("next_token_ids[B]", "logprobs[B]"),
        sglang_target_symbols=(
            "sglang.srt.layers.sampler:Sampler.forward",
        ),
        hot_swappable_phase0=False,
        frozen_invariants=("Sampler & evaluator timer are strictly immutable",),
    ),
}


def resolve_sglang_symbol(
    symbol_path: str,
    *,
    strict: bool = False,
) -> Optional[Any]:
    """Lazily resolve a ``module.path:Attr.subattr`` SGLang symbol.

    When ``strict=False`` (default), returns ``None`` cleanly when running on a
    CPU/Mock host without ``torch`` or ``torch_npu``, rather than raising
    ``ImportError`` at module import time.
    When ``strict=True``, raises ``ValueError`` / ``ImportError`` /
    ``AttributeError`` immediately if the symbol cannot be resolved.
    """
    if ":" not in symbol_path:
        if strict:
            raise ValueError(
                f"Invalid SGLang symbol path (expected 'module:Attr'): {symbol_path!r}"
            )
        return None
    mod_name, attr_chain = symbol_path.split(":", 1)
    if strict:
        obj: Any = importlib.import_module(mod_name)
        for part in attr_chain.split("."):
            obj = getattr(obj, part)
        return obj

    try:
        obj = importlib.import_module(mod_name)
    except Exception:
        return None
    for part in attr_chain.split("."):
        obj = getattr(obj, part, None)
        if obj is None:
            return None
    return obj


@dataclass(frozen=True)
class BlockImplEntry:
    """Registered implementation version for a given BlockId."""

    block_id: BlockId
    version: str
    impl: Callable[..., Any]
    metadata: Dict[str, Any] = field(default_factory=dict)
    is_baseline: bool = False


@dataclass(frozen=True)
class BlockSnapshot:
    """Immutable snapshot of active block versions for one-click rollback."""

    snapshot_id: str
    created_at_s: float
    active_versions: Dict[BlockId, str]
    label: str = ""


class BlockRegistry:
    """Registry managing 7-Block implementations, active selection, snapshots, and rollback."""

    def __init__(self, specs: Optional[Mapping[BlockId, BlockBoundarySpec]] = None) -> None:
        self._specs: Dict[BlockId, BlockBoundarySpec] = dict(specs or BLOCK_SPECS)
        self._entries: Dict[BlockId, Dict[str, BlockImplEntry]] = {
            bid: {} for bid in self._specs
        }
        self._baselines: Dict[BlockId, str] = {}
        self._active: Dict[BlockId, str] = {}
        self._snapshots: Dict[str, BlockSnapshot] = {}
        self._swap_listeners: List[Callable[[BlockId, BlockImplEntry], None]] = []

    @property
    def specs(self) -> Mapping[BlockId, BlockBoundarySpec]:
        return self._specs

    def get_spec(self, block_id: BlockId) -> BlockBoundarySpec:
        return self._specs[block_id]

    def register(
        self,
        block_id: BlockId,
        version: str,
        impl: Callable[..., Any],
        *,
        is_baseline: bool = False,
        activate: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> BlockImplEntry:
        if block_id not in self._specs:
            raise KeyError(f"Unknown BlockId: {block_id}")
        if not callable(impl):
            raise TypeError(f"Block implementation for {block_id}:{version} must be callable")
        entry = BlockImplEntry(
            block_id=block_id,
            version=version,
            impl=impl,
            metadata=dict(metadata or {}),
            is_baseline=is_baseline,
        )
        self._entries[block_id][version] = entry
        if is_baseline or block_id not in self._baselines:
            self._baselines[block_id] = version
        if activate or block_id not in self._active:
            self.activate(block_id, version)
        return entry

    def add_swap_listener(self, listener: Callable[[BlockId, BlockImplEntry], None]) -> None:
        self._swap_listeners.append(listener)

    def activate(self, block_id: BlockId, version: str) -> BlockImplEntry:
        if block_id not in self._entries or version not in self._entries[block_id]:
            raise KeyError(f"Block {block_id.value} version '{version}' is not registered")
        entry = self._entries[block_id][version]
        self._active[block_id] = version
        for listener in self._swap_listeners:
            listener(block_id, entry)
        return entry

    def get_active(self, block_id: BlockId) -> BlockImplEntry:
        if block_id not in self._active:
            raise KeyError(f"No active implementation for block {block_id.value}")
        return self._entries[block_id][self._active[block_id]]

    def get_baseline(self, block_id: BlockId) -> BlockImplEntry:
        if block_id not in self._baselines:
            raise KeyError(f"No baseline registered for block {block_id.value}")
        return self._entries[block_id][self._baselines[block_id]]

    def active_versions(self) -> Dict[BlockId, str]:
        return dict(self._active)

    def list_versions(self, block_id: BlockId) -> List[str]:
        return list(self._entries[block_id].keys())

    def snapshot(self, snapshot_id: str, label: str = "") -> BlockSnapshot:
        snap = BlockSnapshot(
            snapshot_id=snapshot_id,
            created_at_s=time.time(),
            active_versions=copy.deepcopy(self._active),
            label=label,
        )
        self._snapshots[snapshot_id] = snap
        return snap

    def restore_snapshot(self, snapshot_id: str) -> Dict[BlockId, str]:
        if snapshot_id not in self._snapshots:
            raise KeyError(f"Snapshot '{snapshot_id}' not found")
        snap = self._snapshots[snapshot_id]
        for block_id, version in snap.active_versions.items():
            self.activate(block_id, version)
        return self.active_versions()

    def rollback_to_baseline(self, block_ids: Optional[Sequence[BlockId]] = None) -> Dict[BlockId, str]:
        targets = list(block_ids) if block_ids is not None else list(self._baselines.keys())
        for block_id in targets:
            if block_id in self._baselines:
                self.activate(block_id, self._baselines[block_id])
        return self.active_versions()


class MLAPOContractError(RuntimeError):
    """Raised when KA hot-swap violates the SGLANG_NPU_USE_MLAPO boundary contract."""


class KAAttentionProxy:
    """Zero-model-edit hot-swap proxy for ``KA`` (Attention decode path).

    Explicitly distinguishes between:
      - ``DeepseekV4AscendAttnBackend`` (in ``ascend_dsv4_backend.py``):
        real decode entry is ``forward`` (dispatching to
        ``_forward_low_ratio_attention``, ``_forward_swa``, or
        ``_forward_compressed``; inherited ``forward_decode_graph`` is unused).
        Binds ``forward`` by default, or any explicitly requested DSV4 sub-path
        (``_forward_low_ratio_attention`` / ``_forward_swa`` / ``_forward_compressed``).
      - ``AscendAttnBackend`` (in ``ascend_backend.py``):
        real decode entry is ``forward_decode_graph`` (or ``forward_decode``).

    Enforces the ``SGLANG_NPU_USE_MLAPO`` contract:
      - If ``SGLANG_NPU_USE_MLAPO=1`` at attach time:
        1. Toggling ``SGLANG_NPU_USE_MLAPO`` mid-session is strictly forbidden;
        2. Swapping a candidate that alters MLA preprocessing requires either
           locking MLAPO unchanged (``include_mlapo_preprocess=False``) OR
           explicitly binding ``NPUFusedMLAPreprocess.forward`` into ``KA``.
    """

    DSV4_HOOK_METHODS: Tuple[str, ...] = (
        "forward",
        "_forward_low_ratio_attention",
        "_forward_swa",
        "_forward_compressed",
    )
    ASCEND_HOOK_METHODS: Tuple[str, ...] = (
        "forward_decode_graph",
        "forward_decode",
        "forward",
    )

    @classmethod
    def detect_backend_kind(cls, attn_backend: Any) -> str:
        """Distinguish ``DeepseekV4AscendAttnBackend`` from ``AscendAttnBackend``."""
        mro_names = [c.__name__ for c in type(attn_backend).__mro__]
        if any("DeepseekV4" in name or "DSV4" in name for name in mro_names):
            return "deepseek_v4"
        if hasattr(attn_backend, "_forward_low_ratio_attention") or (
            hasattr(attn_backend, "_forward_swa")
            and hasattr(attn_backend, "_forward_compressed")
        ):
            return "deepseek_v4"
        if hasattr(attn_backend, "_dsv4_has_low_ratio"):
            return "deepseek_v4"
        return "ascend_attn"

    @classmethod
    def resolve_hook_method(
        cls,
        attn_backend: Any,
        hook_method: Optional[str] = None,
    ) -> Tuple[str, str]:
        """Return ``(backend_kind, attr_name)`` for binding KA without dead hooks."""
        backend_kind = cls.detect_backend_kind(attn_backend)
        if hook_method is not None:
            if not callable(getattr(attn_backend, hook_method, None)):
                raise AttributeError(
                    f"Target attention backend ({type(attn_backend).__name__}) "
                    f"does not expose callable '{hook_method}'"
                )
            if backend_kind == "deepseek_v4" and hook_method == "forward_decode_graph":
                raise ValueError(
                    "Refusing to bind dead hook 'forward_decode_graph' on "
                    "DeepseekV4AscendAttnBackend; use 'forward', "
                    "'_forward_low_ratio_attention', '_forward_swa', or '_forward_compressed'."
                )
            return backend_kind, hook_method

        if backend_kind == "deepseek_v4":
            for method in cls.DSV4_HOOK_METHODS:
                if callable(getattr(attn_backend, method, None)):
                    return backend_kind, method
            raise AttributeError(
                f"DeepseekV4 attention backend ({type(attn_backend).__name__}) must expose "
                f"one of {cls.DSV4_HOOK_METHODS}"
            )

        for method in cls.ASCEND_HOOK_METHODS:
            if callable(getattr(attn_backend, method, None)):
                return backend_kind, method
        raise AttributeError(
            f"Target attention backend ({type(attn_backend).__name__}) must expose "
            f"one of {cls.ASCEND_HOOK_METHODS}"
        )

    def __init__(
        self,
        attn_backend: Any,
        *,
        hook_method: Optional[str] = None,
        mlapo_preprocess: Optional[Any] = None,
        include_mlapo_preprocess: bool = False,
        env: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._backend_kind, self._hook_attr = self.resolve_hook_method(
            attn_backend, hook_method=hook_method
        )
        self._backend = attn_backend
        self._mlapo_preprocess = mlapo_preprocess
        self._include_mlapo_preprocess = include_mlapo_preprocess
        self._env_source = env

        self._initial_mlapo_enabled = self._read_mlapo_flag()
        if self._initial_mlapo_enabled and self._include_mlapo_preprocess:
            if self._mlapo_preprocess is None or not hasattr(self._mlapo_preprocess, "forward"):
                raise MLAPOContractError(
                    "include_mlapo_preprocess=True with SGLANG_NPU_USE_MLAPO=1 requires "
                    "an NPUFusedMLAPreprocess object exposing '.forward'"
                )

        self._baseline_decode_graph: Callable[..., Any] = getattr(
            attn_backend, self._hook_attr
        )
        self._active_decode_graph: Callable[..., Any] = self._baseline_decode_graph
        self._active_version: str = "baseline"

        self._baseline_mlapo_forward: Optional[Callable[..., Any]] = (
            mlapo_preprocess.forward
            if mlapo_preprocess is not None and hasattr(mlapo_preprocess, "forward")
            else None
        )
        self._active_mlapo_forward: Optional[Callable[..., Any]] = (
            self._baseline_mlapo_forward
        )
        self._installed = False
        self.call_count = 0
        self.baseline_call_count = 0
        self.candidate_call_count = 0

    def _read_mlapo_flag(self) -> bool:
        source = self._env_source if self._env_source is not None else os.environ
        raw = str(source.get("SGLANG_NPU_USE_MLAPO", "0")).strip().lower()
        return raw in ("1", "true", "yes", "on")

    @property
    def backend_kind(self) -> str:
        return self._backend_kind

    @property
    def hook_method(self) -> str:
        return self._hook_attr

    @property
    def mlapo_enabled(self) -> bool:
        return self._initial_mlapo_enabled

    @property
    def active_version(self) -> str:
        return self._active_version

    def verify_mlapo_contract(self) -> None:
        """Ensure SGLANG_NPU_USE_MLAPO has not drifted since session attachment."""
        current = self._read_mlapo_flag()
        if current != self._initial_mlapo_enabled:
            raise MLAPOContractError(
                f"SGLANG_NPU_USE_MLAPO drifted mid-session: "
                f"locked={int(self._initial_mlapo_enabled)}, current={int(current)}"
            )

    def install(self) -> None:
        """Bind proxy dispatcher onto the target backend without editing SGLang source."""
        if self._installed:
            return
        setattr(self._backend, self._hook_attr, self._dispatch_decode_graph)
        if self._include_mlapo_preprocess and self._mlapo_preprocess is not None:
            self._mlapo_preprocess.forward = self._dispatch_mlapo_forward
        self._installed = True

    def uninstall(self) -> None:
        """Restore original backend callables cleanly."""
        if not self._installed:
            return
        setattr(self._backend, self._hook_attr, self._baseline_decode_graph)
        if (
            self._include_mlapo_preprocess
            and self._mlapo_preprocess is not None
            and self._baseline_mlapo_forward is not None
        ):
            self._mlapo_preprocess.forward = self._baseline_mlapo_forward
        self._active_decode_graph = self._baseline_decode_graph
        self._active_mlapo_forward = self._baseline_mlapo_forward
        self._active_version = "baseline"
        self._installed = False

    def swap(
        self,
        version: str,
        decode_graph_fn: Callable[..., Any],
        *,
        mlapo_forward_fn: Optional[Callable[..., Any]] = None,
        requires_mlapo_override: bool = False,
    ) -> None:
        """Hot-swap the active KA callable after checking MLAPO boundary invariants."""
        self.verify_mlapo_contract()
        if not callable(decode_graph_fn):
            raise TypeError("decode_graph_fn must be callable")
        if self._initial_mlapo_enabled:
            if (requires_mlapo_override or mlapo_forward_fn is not None) and not self._include_mlapo_preprocess:
                raise MLAPOContractError(
                    "Cannot override NPUFusedMLAPreprocess.forward when SGLANG_NPU_USE_MLAPO=1 "
                    "and include_mlapo_preprocess=False; lock MLAPO unchanged or enroll "
                    "NPUFusedMLAPreprocess inside KA boundary."
                )
        elif mlapo_forward_fn is not None:
            raise MLAPOContractError(
                "Candidate provided mlapo_forward_fn while SGLANG_NPU_USE_MLAPO=0."
            )

        if not self._installed:
            self.install()
        self._active_decode_graph = decode_graph_fn
        if mlapo_forward_fn is not None:
            self._active_mlapo_forward = mlapo_forward_fn
        else:
            self._active_mlapo_forward = self._baseline_mlapo_forward
        self._active_version = version

    def rollback_baseline(self) -> None:
        self._active_decode_graph = self._baseline_decode_graph
        self._active_mlapo_forward = self._baseline_mlapo_forward
        self._active_version = "baseline"

    def _dispatch_decode_graph(self, *args: Any, **kwargs: Any) -> Any:
        self.verify_mlapo_contract()
        self.call_count += 1
        if self._active_version == "baseline":
            self.baseline_call_count += 1
        else:
            self.candidate_call_count += 1
        return self._active_decode_graph(*args, **kwargs)

    def _dispatch_mlapo_forward(self, *args: Any, **kwargs: Any) -> Any:
        self.verify_mlapo_contract()
        assert self._active_mlapo_forward is not None
        return self._active_mlapo_forward(*args, **kwargs)


class KMProxyMode(str, Enum):
    """KM hot-swap attachment modes matching SGLang Ascend MoE architecture."""

    # Mode A: Hot-swap only AscendRunnerCore.run() expert compute; communication untouched.
    EXPERT_COMPUTE_ONLY = "mode_a_expert_compute"
    # Mode B: Hot-swap FusedMoE.forward_impl() comm-compute bypass hook (fuseep / mega_moe isomorphic).
    COMM_COMPUTE_BYPASS = "mode_b_comm_compute_bypass"


class KMMoEProxy:
    """Zero-model-edit hot-swap proxy for ``KM`` (MoE expert compute or fusion bypass).

    Supports:
      - Mode A (``EXPERT_COMPUTE_ONLY``): wraps ``AscendRunnerCore.run()``, leaving
        ``AscendOpsDispatcher`` / ``DeepEP`` communication completely untouched.
      - Mode B (``COMM_COMPUTE_BYPASS``): wraps ``FusedMoE.forward_impl()`` bypass
        hook (isomorphic to ``forward_fuseep`` / ``run_mega_moe``).
    """

    def __init__(
        self,
        target: Any,
        *,
        mode: KMProxyMode = KMProxyMode.EXPERT_COMPUTE_ONLY,
    ) -> None:
        self._target = target
        self._mode = mode
        self._attr_name = (
            "run" if mode == KMProxyMode.EXPERT_COMPUTE_ONLY else "forward_impl"
        )
        if not hasattr(target, self._attr_name):
            raise AttributeError(
                f"KM target for {mode.value} must expose '{self._attr_name}'"
            )
        self._baseline_fn: Callable[..., Any] = getattr(target, self._attr_name)
        self._active_fn: Callable[..., Any] = self._baseline_fn
        self._active_version: str = "baseline"
        self._installed = False
        self.call_count = 0
        self.baseline_call_count = 0
        self.candidate_call_count = 0

    @property
    def mode(self) -> KMProxyMode:
        return self._mode

    @property
    def active_version(self) -> str:
        return self._active_version

    def install(self) -> None:
        if self._installed:
            return
        setattr(self._target, self._attr_name, self._dispatch)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        setattr(self._target, self._attr_name, self._baseline_fn)
        self._active_fn = self._baseline_fn
        self._active_version = "baseline"
        self._installed = False

    def swap(self, version: str, impl_fn: Callable[..., Any]) -> None:
        if not callable(impl_fn):
            raise TypeError("KM impl_fn must be callable")
        if not self._installed:
            self.install()
        self._active_fn = impl_fn
        self._active_version = version

    def rollback_baseline(self) -> None:
        self._active_fn = self._baseline_fn
        self._active_version = "baseline"

    def _dispatch(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        if self._active_version == "baseline":
            self.baseline_call_count += 1
        else:
            self.candidate_call_count += 1
        return self._active_fn(*args, **kwargs)
