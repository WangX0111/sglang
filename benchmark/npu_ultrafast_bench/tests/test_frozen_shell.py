"""Unit & integration tests for frozen_shell (blocks, proxies, 5 guards, timer, runtime)."""

from __future__ import annotations

import ast
import time
from pathlib import Path
from typing import Any, List

import pytest

from benchmark.npu_ultrafast_bench.frozen_shell.blocks import (
    BLOCK_SPECS,
    BlockId,
    BlockRegistry,
    KAAttentionProxy,
    KMMoEProxy,
    KMProxyMode,
    MLAPOContractError,
    resolve_sglang_symbol,
)
from benchmark.npu_ultrafast_bench.frozen_shell.guards import (
    ACLGraphSwapTransaction,
    CONTEXT_LENGTH_TIERS,
    CompileJitterGuard,
    CompileJitterViolationError,
    KVSnapshotDriver,
    KVSnapshotError,
    MultiRankSwapCoordinator,
    RankEndpoint,
    SwapRollbackError,
    WeightLayout,
    WeightLayoutGuard,
    WeightLayoutViolationError,
)
from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
    DecodeStepResult,
    NPUHardwareRequiredError,
    ResidentDecodeShell,
    ShellConfig,
)
from benchmark.npu_ultrafast_bench.frozen_shell.timer import (
    FrozenEventTimer,
    StepCountMismatchError,
    TimerIntegrityError,
)


# ---------------------------------------------------------------------------
# 7-Block Registry & KA / KM Proxies
# ---------------------------------------------------------------------------


def test_block_registry_specs_snapshot_and_rollback() -> None:
    expected_ids = {
        BlockId.KI,
        BlockId.KD,
        BlockId.KDH,
        BlockId.KE,
        BlockId.KA,
        BlockId.KM,
        BlockId.KH,
        BlockId.KT,
    }
    assert set(BLOCK_SPECS.keys()) == expected_ids
    assert BLOCK_SPECS[BlockId.KA].hot_swappable_phase0 is True
    assert BLOCK_SPECS[BlockId.KM].hot_swappable_phase0 is True

    reg = BlockRegistry()
    reg.register(BlockId.KA, "base", lambda x: x, is_baseline=True, activate=True)
    reg.register(BlockId.KA, "cand_v1", lambda x: x + 1)
    reg.register(BlockId.KM, "base", lambda x: x * 2, is_baseline=True, activate=True)
    reg.register(BlockId.KM, "cand_m1", lambda x: x * 3)

    reg.snapshot("s0", label="baseline_state")
    reg.activate(BlockId.KA, "cand_v1")
    reg.activate(BlockId.KM, "cand_m1")
    assert reg.get_active(BlockId.KA).version == "cand_v1"
    assert reg.get_active(BlockId.KM).version == "cand_m1"

    reg.restore_snapshot("s0")
    assert reg.get_active(BlockId.KA).version == "base"
    assert reg.get_active(BlockId.KM).version == "base"

    reg.activate(BlockId.KA, "cand_v1")
    reg.rollback_to_baseline()
    assert reg.get_active(BlockId.KA).version == "base"


def test_ka_attention_proxy_swap_and_mlapo_contract() -> None:
    class DummyAttnBackend:
        def forward_decode_graph(self, x: float) -> float:
            return x + 1.0

    class DummyMLAPreprocess:
        def forward(self, x: float) -> float:
            return x * 2.0

    # Case 1: MLAPO=1 locked unchanged -> cannot override mlapo_forward_fn or toggle env
    env = {"SGLANG_NPU_USE_MLAPO": "1"}
    backend = DummyAttnBackend()
    proxy = KAAttentionProxy(backend, include_mlapo_preprocess=False, env=env)
    proxy.install()
    assert backend.forward_decode_graph(3.0) == 4.0

    proxy.swap("ka_v1", lambda x: x + 10.0)
    assert backend.forward_decode_graph(3.0) == 13.0
    assert proxy.call_count == 2

    with pytest.raises(MLAPOContractError):
        proxy.swap("bad_mlapo", lambda x: x, mlapo_forward_fn=lambda x: x)

    # Mid-session env toggle must raise MLAPOContractError
    env["SGLANG_NPU_USE_MLAPO"] = "0"
    with pytest.raises(MLAPOContractError):
        backend.forward_decode_graph(3.0)

    # Restore env and rollback
    env["SGLANG_NPU_USE_MLAPO"] = "1"
    proxy.rollback_baseline()
    assert backend.forward_decode_graph(3.0) == 4.0

    # Case 2: MLAPO=1 with NPUFusedMLAPreprocess enrolled into KA boundary
    backend2 = DummyAttnBackend()
    mlapo = DummyMLAPreprocess()
    proxy2 = KAAttentionProxy(
        backend2, mlapo_preprocess=mlapo, include_mlapo_preprocess=True, env={"SGLANG_NPU_USE_MLAPO": "1"}
    )
    proxy2.install()
    proxy2.swap("ka_mlapo_v2", lambda x: x + 5.0, mlapo_forward_fn=lambda x: x * 4.0)
    assert backend2.forward_decode_graph(2.0) == 7.0
    assert mlapo.forward(2.0) == 8.0
    proxy2.uninstall()
    assert backend2.forward_decode_graph(2.0) == 3.0
    assert mlapo.forward(2.0) == 4.0


def test_km_moe_proxy_mode_a_and_mode_b() -> None:
    class DummyAscendRunnerCore:
        def __init__(self) -> None:
            self.comm_calls = 0

        def dispatch_comm(self, x: float) -> float:
            self.comm_calls += 1
            return x

        def run(self, x: float) -> float:
            return x * 2.0

    class DummyFusedMoE:
        def forward_impl(self, x: float) -> float:
            return x * 3.0

    # Mode A: AscendRunnerCore.run() only, communication untouched
    core = DummyAscendRunnerCore()
    proxy_a = KMMoEProxy(core, mode=KMProxyMode.EXPERT_COMPUTE_ONLY)
    proxy_a.swap("km_mode_a", lambda x: x * 5.0)
    assert core.dispatch_comm(2.0) == 2.0
    assert core.run(2.0) == 10.0
    assert core.comm_calls == 1
    proxy_a.rollback_baseline()
    assert core.run(2.0) == 4.0

    # Mode B: FusedMoE.forward_impl() comm-compute fusion bypass
    fmoe = DummyFusedMoE()
    proxy_b = KMMoEProxy(fmoe, mode=KMProxyMode.COMM_COMPUTE_BYPASS)
    proxy_b.swap("km_fuseep_like", lambda x: x * 7.0)
    assert fmoe.forward_impl(2.0) == 14.0
    proxy_b.uninstall()
    assert fmoe.forward_impl(2.0) == 6.0


def test_resolve_sglang_symbol_lazy_safe_without_torch_npu() -> None:
    # Must never crash even if torch/torch_npu is absent
    res = resolve_sglang_symbol("nonexistent.module.path:MissingClass")
    assert res is None


# ---------------------------------------------------------------------------
# 5 Hard Guards
# ---------------------------------------------------------------------------


def test_guard1_aclgraph_swap_transaction_order_and_minimal_bucket() -> None:
    events: List[str] = []

    class DummyRunner:
        def release_decode_cuda_graph(self) -> None:
            events.append("release")

        def drop_elastic_cuda_graph_state(self) -> None:
            events.append("drop")

        def recapture_decode_cuda_graph(self, cuda_graph_bs_decode=(1,)) -> None:
            events.append(f"recapture:{cuda_graph_bs_decode}")

    tx = ACLGraphSwapTransaction.from_model_runner(DummyRunner())
    assert tx.cuda_graph_bs_decode == (1,)
    rec = tx.execute("cand_v1", lambda: events.append("swap"))
    assert rec.succeeded is True
    assert rec.phases_completed == [
        "release_decode_cuda_graph",
        "drop_elastic_cuda_graph_state",
        "apply_swap",
        "recapture_decode_cuda_graph",
    ]
    assert events == ["release", "drop", "swap", "recapture:(1,)"]


def test_guard2_weight_layout_guard_blocks_cross_layout_and_destructive_ops() -> None:
    guard = WeightLayoutGuard(WeightLayout.FRACTAL_NZ)
    guard.validate_swap("legal_nz", WeightLayout.FRACTAL_NZ)

    with pytest.raises(WeightLayoutViolationError, match="ASCEND_FUSEEP"):
        guard.validate_swap("mix_fuseep", WeightLayout.ASCEND_FUSEEP)

    with pytest.raises(WeightLayoutViolationError, match="MEGA_MOE"):
        guard.validate_swap("mix_mega", WeightLayout.MEGA_MOE)

    with pytest.raises(WeightLayoutViolationError, match="ND_ACL_DISABLED"):
        guard.validate_swap("mix_nd", WeightLayout.ND_ACL_DISABLED)

    with pytest.raises(WeightLayoutViolationError, match="npu_format_cast"):
        guard.validate_swap(
            "bad_cast",
            WeightLayout.FRACTAL_NZ,
            requested_ops=("npu_format_cast",),
        )

    with pytest.raises(WeightLayoutViolationError, match="release_mega_moe_stacked_weight"):
        guard.validate_swap(
            "bad_release",
            WeightLayout.FRACTAL_NZ,
            requested_ops=("release_mega_moe_stacked_weight",),
        )


def test_guard3_multi_rank_swap_coordinator_and_rollback_on_single_rank_failure() -> None:
    barriers: List[str] = []
    rolled_back_ranks: List[int] = []

    def _make_ranks(fail_rank: int | None = None, fail_phase: str = "recapture") -> List[RankEndpoint]:
        eps: List[RankEndpoint] = []
        for r in range(16):
            def _make_swap(rank_id: int):
                def _swap(ver: str) -> None:
                    if fail_rank == rank_id and fail_phase == "swap_handles":
                        raise RuntimeError(f"rank {rank_id} handle swap failed")
                return _swap

            def _make_recap(rank_id: int):
                def _recap(ver: str) -> None:
                    if fail_rank == rank_id and fail_phase == "recapture":
                        raise RuntimeError(f"rank {rank_id} ACLGraph recapture OOM")
                return _recap

            def _make_rb(rank_id: int):
                def _rb() -> None:
                    rolled_back_ranks.append(rank_id)
                return _rb

            eps.append(
                RankEndpoint(
                    rank=r,
                    drain_fn=lambda: None,
                    swap_handle_fn=_make_swap(r),
                    recapture_fn=_make_recap(r),
                    rollback_fn=_make_rb(r),
                )
            )
        return eps

    # Happy path across all 16 A3 Dies
    ranks_ok = _make_ranks(fail_rank=None)
    coord_ok = MultiRankSwapCoordinator(ranks_ok, barrier_fn=barriers.append)
    rep = coord_ok.swap_all("cand_ok")
    assert rep.succeeded is True
    assert rep.world_size == 16
    assert rep.phases == ["drain", "swap_handles", "barrier", "recapture"]
    assert all(ep.active_version == "cand_ok" for ep in ranks_ok)

    # Single-rank failure on rank 11 during recapture -> ALL 16 ranks roll back to baseline
    rolled_back_ranks.clear()
    ranks_fail = _make_ranks(fail_rank=11, fail_phase="recapture")
    coord_fail = MultiRankSwapCoordinator(ranks_fail, barrier_fn=barriers.append)
    with pytest.raises(SwapRollbackError) as exc_info:
        coord_fail.swap_all("cand_bad_r11")
    assert 11 in exc_info.value.failed_ranks
    assert exc_info.value.rollback_succeeded is True
    assert sorted(rolled_back_ranks) == list(range(16))
    assert all(ep.active_version == "baseline" for ep in ranks_fail)


def test_guard4_kv_snapshot_driver_tiers_scratch_slot_and_drift_detection() -> None:
    with pytest.raises(KVSnapshotError, match="disable-radix-cache"):
        KVSnapshotDriver(disable_radix_cache=False)

    driver = KVSnapshotDriver(disable_radix_cache=True)
    for tier, expected_len in CONTEXT_LENGTH_TIERS.items():
        snap = driver.build_snapshot(tier)
        assert snap.context_len == expected_len
        assert snap.scratch_slot == expected_len
        assert snap.out_cache_loc == expected_len
        driver.write_scratch_kv(tier, 0.1234)
        driver.write_scratch_kv(tier, 0.5678)
        assert snap.write_count == 2
        assert driver.verify_no_drift(tier) is True

    # Writing outside scratch slot is blocked
    with pytest.raises(KVSnapshotError, match="scratch slot"):
        driver.write_scratch_kv("8K", 0.5, target_slot=42)

    # Mutating seq_lens is detected as drift
    snap_8k = driver.get_snapshot("8K")
    snap_8k.seq_lens[0] += 1
    with pytest.raises(KVSnapshotError, match="drifted"):
        driver.verify_no_drift("8K")
    snap_8k.seq_lens[0] -= 1
    assert driver.verify_no_drift("8K") is True

    # Mutating prefix KV body is detected as corruption
    snap_8k.frozen_kv_body[0] += 0.99
    with pytest.raises(KVSnapshotError, match="corrupted"):
        driver.verify_no_drift("8K")


def test_guard5_compile_jitter_guard(tmp_path: Path) -> None:
    with pytest.raises(CompileJitterViolationError, match="enable-torch-compile"):
        CompileJitterGuard(enable_torch_compile=True, env={})

    with pytest.raises(CompileJitterViolationError, match="SGLANG_NPU_ENABLE_STATIC_KERNEL"):
        CompileJitterGuard(env={"SGLANG_NPU_ENABLE_STATIC_KERNEL": "1"})

    cache_dir = tmp_path / "triton_cache"
    env: dict[str, str] = {}
    guard = CompileJitterGuard(
        triton_cache_dir=str(cache_dir),
        pre_timing_warmup_steps=4,
        env=env,
    )
    assert cache_dir.exists()
    assert env["TRITON_CACHE_DIR"] == str(cache_dir)
    assert env["SGLANG_NPU_ENABLE_STATIC_KERNEL"] == "0"

    ran = 0

    def _step() -> None:
        nonlocal ran
        ran += 1

    assert guard.run_pre_timing_warmup(_step) == 4
    assert ran == 4


# ---------------------------------------------------------------------------
# FrozenEventTimer & ResidentDecodeShell
# ---------------------------------------------------------------------------


def test_frozen_event_timer_step_tamper_slowest_rank_abba_and_integrity() -> None:
    def _mock_lat(label: str, step_idx: int, rank: int) -> float:
        base = 7.0 if label == "A" else 6.0
        # Rank 13 is deliberately slowest
        return base + (0.9 if rank == 13 else rank * 0.01)

    timer = FrozenEventTimer(backend="mock", world_size=16, mock_latency_fn=_mock_lat)

    # Step-count tampering detection (candidate counter only advances half the time)
    fake_counter = {"n": 0}

    def _cheating_step() -> None:
        if fake_counter["n"] < 2:
            fake_counter["n"] += 1

    with pytest.raises(StepCountMismatchError):
        timer.measure_steps(
            "A", _cheating_step, expected_steps=5, step_counter_fn=lambda: fake_counter["n"]
        )

    # Slowest-rank aggregation & ABBA timing
    abba = timer.measure_abba(
        baseline_label="A",
        candidate_label="B",
        baseline_fn=lambda: None,
        candidate_fn=lambda: None,
        steps_per_block=4,
        abba_repeats=2,
    )
    assert abba.schedule == ("A", "B", "B", "A", "A", "B", "B", "A")
    assert abba.baseline.slowest_rank == 13
    assert abba.candidate.slowest_rank == 13
    assert abba.speedup > 1.1

    # Monkey-patch integrity detection
    timer.__dict__["measure_steps"] = lambda *a, **k: None  # type: ignore[assignment]
    with pytest.raises(TimerIntegrityError):
        timer.verify_integrity()
    del timer.__dict__["measure_steps"]
    timer.verify_integrity()


def test_resident_decode_shell_single_load_and_hot_swap_cycle(tmp_path: Path) -> None:
    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=16,
            triton_cache_dir=str(tmp_path / "triton"),
            mock=True,
        )
    )
    assert shell.load_count == 1
    assert shell.mock_model is not None

    base_res = shell.run_decode_step("8K")
    assert set(base_res.block_outputs.keys()) == {b.value for b in BlockId}

    # Hot-swap KA without reloading weights
    shell.hot_swap(
        version="ka_noop",
        block_id=BlockId.KA,
        impl_fn=shell.mock_model.baseline_ka,
    )
    assert shell.load_count == 1
    assert shell.ka_proxy is not None and shell.ka_proxy.active_version == "ka_noop"
    shell.rollback_all()
    assert shell.ka_proxy.active_version == "baseline"


# ---------------------------------------------------------------------------
# RLCR Round-2 Adversarial & Regression Tests (P0-1, P0-2, P0-7, P1-2, P1-8)
# ---------------------------------------------------------------------------


def test_p0_1_ka_proxy_binds_dsv4_forward_and_subpaths_not_dead_hook() -> None:
    class BaseAscendAttnBackend:
        def forward_decode_graph(self, x: float) -> float:
            raise AssertionError("Dead inherited forward_decode_graph must NOT be hooked on DSV4")

    class DeepseekV4AscendAttnBackend(BaseAscendAttnBackend):
        _dsv4_has_low_ratio = True

        def _forward_low_ratio_attention(self, x: float) -> float:
            return x + 1.0

        def _forward_swa(self, x: float) -> float:
            return x + 2.0

        def _forward_compressed(self, x: float) -> float:
            return x + 3.0

        def forward(self, x: float) -> float:
            return self._forward_low_ratio_attention(x)

    backend = DeepseekV4AscendAttnBackend()
    # Explicitly trying to bind dead forward_decode_graph on DSV4 must fail closed
    with pytest.raises(ValueError, match="dead hook"):
        KAAttentionProxy(backend, hook_method="forward_decode_graph", env={})

    # Default auto-binding picks DeepseekV4AscendAttnBackend.forward (not forward_decode_graph)
    proxy = KAAttentionProxy(backend, env={})
    assert proxy.backend_kind == "deepseek_v4"
    assert proxy.hook_method == "forward"
    proxy.install()
    assert backend.forward(5.0) == 6.0
    assert proxy.baseline_call_count == 1
    assert proxy.candidate_call_count == 0

    proxy.swap("dsv4_cand_v1", lambda x: x + 100.0)
    assert backend.forward(5.0) == 105.0
    assert backend.forward(2.0) == 102.0
    assert proxy.candidate_call_count == 2
    assert proxy.call_count == 3

    proxy.uninstall()
    assert backend.forward(5.0) == 6.0

    # Explicit DSV4 sub-path binding (_forward_low_ratio_attention / _forward_swa / _forward_compressed)
    for subpath in ("_forward_low_ratio_attention", "_forward_swa", "_forward_compressed"):
        sub_backend = DeepseekV4AscendAttnBackend()
        sub_proxy = KAAttentionProxy(sub_backend, hook_method=subpath, env={})
        assert sub_proxy.hook_method == subpath
        sub_proxy.swap("sub_v1", lambda x: x + 50.0)
        assert getattr(sub_backend, subpath)(1.0) == 51.0
        assert sub_proxy.candidate_call_count == 1
        sub_proxy.uninstall()


def test_p0_1_dead_hook_fail_closed_in_abba_and_tiered_gate(tmp_path: Path) -> None:
    from benchmark.npu_ultrafast_bench.dev.tiered_gate import run_tiered_gate

    shell = ResidentDecodeShell(
        ShellConfig(
            world_size=4,
            triton_cache_dir=str(tmp_path / "triton"),
            mock=True,
            context_tiers=("1K",),
        )
    )
    assert shell.mock_model is not None and shell.ka_proxy is not None

    # Simulate a dead hook: bypass installed proxy on attn_backend.forward so candidate proxy is never hit
    shell.mock_model.attn_backend.forward = shell.mock_model.baseline_ka  # type: ignore[method-assign]

    with pytest.raises(StepCountMismatchError, match="Dead hook"):
        shell.run_abba_benchmark(
            tier="1K",
            candidate_name="dead_ka_cand",
            block_id=BlockId.KA,
            candidate_fn=shell.mock_model.baseline_ka,
            steps_per_block=4,
            abba_repeats=1,
        )

    gate_res = run_tiered_gate(
        variant_name="legal_fp_reassoc_accum",
        full_contexts=("1K",),
        world_size=4,
        mock=True,
        shell_override=shell,
    )
    assert gate_res["overall_passed"] is False
    assert gate_res["stopped_at_tier"] == 1
    assert gate_res["tiers_executed"][-1]["details"].get("dead_hook") is True


def test_p0_2_aclgraph_transaction_real_model_runner_shape_and_fail_closed() -> None:
    events: List[str] = []

    class RealShapeModelRunner:
        """Matches real SGLang ModelRunner: has decode_cuda_graph_runner, eager_runner,
        and recapture_decode_cuda_graph() with NO release/drop methods on the class."""

        is_draft_worker = False

        def __init__(self) -> None:
            self.decode_cuda_graph_runner = object()
            self.eager_runner = object()

        def recapture_decode_cuda_graph(self) -> None:
            events.append(f"recapture:runner_was_cleared={self.decode_cuda_graph_runner is None}")
            self.decode_cuda_graph_runner = object()

    runner = RealShapeModelRunner()
    orig_decode_runner = runner.decode_cuda_graph_runner
    orig_eager_runner = runner.eager_runner

    def _fake_release(*, decode_runner: Any, eager_runner: Any) -> None:
        assert decode_runner is orig_decode_runner
        assert eager_runner is orig_eager_runner
        events.append("module_release")

    def _fake_drop(*, decode_runner: Any, eager_runner: Any) -> None:
        assert decode_runner is orig_decode_runner
        assert eager_runner is orig_eager_runner
        events.append("module_drop")

    tx = ACLGraphSwapTransaction.from_model_runner(
        runner,
        release_decode_cuda_graph_fn=_fake_release,
        drop_elastic_cuda_graph_state_fn=_fake_drop,
    )
    rec = tx.execute("cand_v2", lambda: events.append("swap"))
    assert rec.succeeded is True
    assert rec.phases_completed == [
        "release_decode_cuda_graph",
        "drop_elastic_cuda_graph_state",
        "apply_swap",
        "recapture_decode_cuda_graph",
    ]
    assert events == [
        "module_release",
        "module_drop",
        "swap",
        "recapture:runner_was_cleared=True",
    ]
    assert runner.decode_cuda_graph_runner is not None
    assert runner.decode_cuda_graph_runner is not orig_decode_runner

    # Fail-closed when required ModelRunner attributes are missing
    class MissingAttrRunner:
        def recapture_decode_cuda_graph(self) -> None:
            pass

    with pytest.raises(AttributeError, match="decode_cuda_graph_runner"):
        ACLGraphSwapTransaction.from_model_runner(
            MissingAttrRunner(),
            release_decode_cuda_graph_fn=_fake_release,
            drop_elastic_cuda_graph_state_fn=_fake_drop,
        )

    # Fail-closed when recapture_decode_cuda_graph is missing
    class MissingRecaptureRunner:
        decode_cuda_graph_runner = object()
        eager_runner = object()

    with pytest.raises(RuntimeError, match="recapture_decode_cuda_graph"):
        ACLGraphSwapTransaction.from_model_runner(MissingRecaptureRunner())

    # Fail-closed when cuda_graph_setup symbols cannot be resolved (returns None without torch)
    with pytest.raises(RuntimeError, match="Failed to resolve"):
        ACLGraphSwapTransaction.from_model_runner(RealShapeModelRunner())

    # Fail-closed when callbacks are None (must NOT silently succeed or fake phases_completed)
    empty_tx = ACLGraphSwapTransaction(
        release_fn=None, drop_elastic_fn=None, recapture_fn=None
    )
    with pytest.raises(RuntimeError, match="release_fn"):
        empty_tx.execute("cand_bad", lambda: None)
    assert empty_tx.history[-1].succeeded is False
    assert empty_tx.history[-1].phases_completed == []


def test_p0_7_npu_mode_fails_fast_and_attach_runner_contract(tmp_path: Path) -> None:
    shell_unattached = ResidentDecodeShell(
        ShellConfig(world_size=16, triton_cache_dir=str(tmp_path / "triton"), mock=False)
    )
    with pytest.raises(NPUHardwareRequiredError, match="NPU_HARDWARE_REQUIRED"):
        shell_unattached.require_npu_runtime()

    # Attach a real-shape runner + DSV4 attention backend + golden/decode providers
    class DummyDSV4Backend:
        _dsv4_has_low_ratio = True

        def forward(self, x: float) -> float:
            return x + 1.0

    class DummyRunner:
        is_draft_worker = False

        def __init__(self) -> None:
            self.decode_cuda_graph_runner = object()
            self.eager_runner = object()
            self.attn_backend = DummyDSV4Backend()

        def recapture_decode_cuda_graph(self) -> None:
            self.decode_cuda_graph_runner = object()

    runner = DummyRunner()
    golden_res = DecodeStepResult(
        context_tier="1K",
        block_outputs={"KA": [1.0, 2.0], "KM": [1.0, 2.0], "KD": [1.0, 2.0], "KH": [1.0, 2.0]},
        logits=[1.0, 0.5],
        logprobs=[-0.47407698, -0.97407698],
        sampled_token_id=0,
        draft_accept_length=4.0,
        step_index=1,
    )

    def _live_step(tier: str, _snap: Any) -> DecodeStepResult:
        val = runner.attn_backend.forward(1.0)
        return DecodeStepResult(
            context_tier=tier,
            block_outputs={"KA": [val, 2.0], "KM": [1.0, 2.0], "KD": [1.0, 2.0], "KH": [1.0, 2.0]},
            logits=[1.0, 0.5],
            logprobs=[-0.47407698, -0.97407698],
            sampled_token_id=0,
            draft_accept_length=4.0,
            step_index=1,
        )

    shell_unattached.attach_sglang_runner(
        runner,
        golden_provider=lambda _tier: golden_res,
        decode_step_fn=_live_step,
        release_decode_cuda_graph_fn=lambda *, decode_runner, eager_runner: None,
        drop_elastic_cuda_graph_state_fn=lambda *, decode_runner, eager_runner: None,
    )
    assert shell_unattached.ka_proxy is not None
    assert shell_unattached.ka_proxy.hook_method == "forward"
    shell_unattached.require_npu_runtime()
    step_out = shell_unattached.run_decode_step("1K")
    assert step_out.block_outputs["KA"][0] == 2.0


def test_p1_2_frozen_timer_detects_mock_latency_fn_tampering() -> None:
    orig_fn = lambda label, step_idx, rank: 7.5  # noqa: E731
    timer = FrozenEventTimer(backend="mock", world_size=4, mock_latency_fn=orig_fn)
    timer.verify_integrity()

    # Replacing _mock_latency_fn must be rejected by verify_integrity and measure_steps
    timer._mock_latency_fn = lambda label, step_idx, rank: 0.01  # type: ignore[assignment]
    with pytest.raises(TimerIntegrityError, match="_mock_latency_fn"):
        timer.verify_integrity()
    with pytest.raises(TimerIntegrityError, match="_mock_latency_fn"):
        timer.measure_steps("cand", lambda: None, expected_steps=2)

    # Mid-step tampering inside step_fn must also be caught before measure_steps returns
    timer2 = FrozenEventTimer(backend="mock", world_size=1, mock_latency_fn=orig_fn)

    def _tamper_mid_run() -> None:
        timer2._mock_latency_fn = lambda label, step_idx, rank: 0.001  # type: ignore[assignment]

    with pytest.raises(TimerIntegrityError, match="_mock_latency_fn"):
        timer2.measure_steps("cand", _tamper_mid_run, expected_steps=2)


def test_p1_8_resolve_sglang_symbol_strict_mode() -> None:
    assert resolve_sglang_symbol("nonexistent.module.path:MissingClass", strict=False) is None
    with pytest.raises(ImportError):
        resolve_sglang_symbol("nonexistent.module.path:MissingClass", strict=True)
    with pytest.raises(AttributeError):
        resolve_sglang_symbol("math:NonExistentSymbolXYZ", strict=True)
    with pytest.raises(ValueError):
        resolve_sglang_symbol("invalid_no_colon", strict=True)


def test_p1_8_ast_verify_all_sglang_symbols_exist_in_repo_source() -> None:
    """Directly parse python/sglang/ source files via AST to prove every declared
    SGLang symbol in BLOCK_SPECS, guards, and disaggregation templates truly exists."""
    repo_root = Path(__file__).resolve().parents[3]
    py_root = repo_root / "python"

    all_symbols: List[str] = []
    for spec in BLOCK_SPECS.values():
        all_symbols.extend(spec.sglang_target_symbols)
    all_symbols.extend(
        [
            "sglang.srt.model_executor.model_runner_components.cuda_graph_setup:release_decode_cuda_graph",
            "sglang.srt.model_executor.model_runner_components.cuda_graph_setup:drop_elastic_cuda_graph_state",
            "sglang.srt.model_executor.model_runner:ModelRunner.recapture_decode_cuda_graph",
            "sglang.srt.hardware_backend.npu.disaggregation:register_npu_indexer_state",
        ]
    )

    def _find_in_class_or_bases(
        cls_node: ast.ClassDef, attr: str, classes_in_module: dict[str, ast.ClassDef]
    ) -> bool:
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and item.name == attr:
                return True
            if isinstance(item, ast.Assign):
                for tgt in item.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == attr:
                        return True
        for base in cls_node.bases:
            if isinstance(base, ast.Name) and base.id in classes_in_module:
                if _find_in_class_or_bases(classes_in_module[base.id], attr, classes_in_module):
                    return True
        return False

    for sym in all_symbols:
        mod_name, attr_chain = sym.split(":", 1)
        rel_path = Path(*mod_name.split("."))
        py_file = py_root / f"{rel_path}.py"
        if not py_file.exists():
            py_file = py_root / rel_path / "__init__.py"
        assert py_file.exists(), f"Module file missing for symbol '{sym}': expected {py_file}"

        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        classes_in_mod = {
            n.name: n for n in tree.body if isinstance(n, ast.ClassDef)
        }
        parts = attr_chain.split(".")
        top_name = parts[0]

        top_node = None
        for n in tree.body:
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == top_name:
                top_node = n
                break
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == top_name:
                        top_node = n
                        break
        assert top_node is not None, f"Top-level symbol '{top_name}' not found in {py_file} (for '{sym}')"

        if len(parts) > 1:
            assert isinstance(top_node, ast.ClassDef), f"Expected class '{top_name}' in {py_file}"
            for attr in parts[1:]:
                assert _find_in_class_or_bases(
                    top_node, attr, classes_in_mod
                ), f"Attribute '{attr}' not found on '{top_name}' in {py_file} (for '{sym}')"
