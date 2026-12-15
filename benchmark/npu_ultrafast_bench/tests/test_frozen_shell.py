"""Unit & integration tests for frozen_shell (blocks, proxies, 5 guards, timer, runtime)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List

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
