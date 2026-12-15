# DeepSeek-V4.1-Flash on Ascend Atlas 800T A3 — Ultrafast-Bench (Phase 0 Prototype)

> **Zero-invasive Phase 0 prototype** residing strictly under `benchmark/npu_ultrafast_bench/` (no modifications to `python/sglang/`).
> Target hardware: **Ascend Atlas 800T A3** single-node **8 cards = 16 Dies** (64 GB HBM/Die, `ASCEND_VISIBLE_DEVICES=0-15`, `--tp-size 16`), with reserved 2-node **1P1D** disaggregation templates (`--disaggregation-transfer-backend ascend` / `memfabric_hybrid`).

---

## 1. Architecture Overview

1. **`frozen_shell/`** — Frozen decode shell + weight-resident hot-swap runtime:
   - `blocks.py`: 7-Block boundary contract (`KI`, `KD`, `KDH`, `KE`, `KA`, `KM`, `KH`, `KT`), `BlockRegistry` (register / activate / snapshot / one-click baseline rollback), `KAAttentionProxy` (lazy proxy for `DeepseekV4AscendAttnBackend` / `AscendAttnBackend` enforcing `SGLANG_NPU_USE_MLAPO`), and `KMMoEProxy` (Mode A `AscendRunnerCore.run()` expert-only swap; Mode B `FusedMoE.forward_impl()` comm-compute fusion bypass isomorphic to `forward_fuseep` / `run_mega_moe`).
   - `guards.py`: 5 hard engineering guards:
     1. `ACLGraphSwapTransaction` (`release_decode_cuda_graph -> drop_elastic_cuda_graph_state -> recapture_decode_cuda_graph`, default bucket `cuda_graph_bs_decode=(1,)`);
     2. `WeightLayoutGuard` (locks one layout among `FRACTAL_NZ` / `ND_ACL_DISABLED` / `ASCEND_FUSEEP` / `MEGA_MOE`, blocks cross-layout destructive swaps);
     3. `MultiRankSwapCoordinator` (`drain -> swap_handles -> barrier -> recapture` with automatic all-rank rollback on any single-rank failure);
     4. `KVSnapshotDriver` (enforces `--disable-radix-cache`, builds `1K / 8K / 32K / 128K` snapshots with 1 fixed scratch slot for `out_cache_loc`, freezes `seq_lens` / `seq_lens_cpu` / `input_ids` / `positions`, checks zero drift);
     5. `CompileJitterGuard` (forces `--enable-torch-compile=False` & `SGLANG_NPU_ENABLE_STATIC_KERNEL=0` in Phase 0, pins persistent `TRITON_CACHE_DIR`, enforces independent pre-timing warmup).
   - `timer.py`: Evaluator-exclusive `FrozenEventTimer` (`torch_npu.npu.Event(enable_timing=True)` on NPU, high-precision CPU/Mock fallback locally), strict step-count check, slowest-rank aggregation, and **ABBA interleaved timing**.
   - `runtime.py`: `ResidentDecodeShell` unifying all components, supporting lazy SGLang `ModelRunner` attachment and a complete pure-Python DeepSeek-V4.1-Flash CPU/Mock proxy loop.

2. **`dev/`** — 4-piece harness-agnostic CLI acceleration toolkit:
   - `resident_ab.py`: Resident weight-no-reload ABBA A/B engine (`--mock` supported locally).
   - `tiered_gate.py`: 4-tier early-stop qualification gate (Tier 0 static trust + AST/compile -> Tier 1 single-block FP32 Golden -> Tier 2 quick E2E ABBA speedup -> Tier 3 full `1K/8K/32K/128K` + slowest-rank + 3D verification + runtime trust + A3 SOL redline).
   - `npu_queue.py`: Cross-platform file-locked async job queue (`submit` / `status` / `wait` / `logs` / `cancel` / `run-next`) compatible with Windows and Linux.
   - `msprof_sol.py` + `sample_data/dsv41_decode_mock_op_summary.csv`: Parses Ascend `op_summary.csv` into per-Block shares, AIC/AIV/MTE2/MTE3/Pipe Bubble/HCCL breakdown, and Atlas 800T A3 16-Die theoretical HBM+comm SOL lower bound.

3. **`verifier/`** — 3D FP32-Golden accuracy gate, static/runtime anti-cheat, and built-in **NPU Kernel Variant Zoo**:
   - `metrics.py`: 3-dimensional FP32-Golden verification (Block median distance w/ tie-flip tolerance + Token logprob distribution + MTP/DSpark draft accept length stability).
   - `trust_check.py`: Static AST/source anti-cheat + runtime anti-cheat (env diff, active thread delta, step count, `NaN/Inf`, timer integrity, and A3 SOL physical redline).
   - `variant_zoo.py`: 4 must-PASS legal variants + 4 must-FAIL illegal shortcuts + 6 adversarial anti-cheat test cases.

4. **`a3_launch/`** — Atlas 800T A3 16-Die launch scripts & reserved 2-node 1P1D templates:
   - `env_a3_16die.sh`, `launch_a3_16die_dsv41.sh`, `run_snapshot_and_ab.sh`
   - `templates/1p1d_a3_ascend_disagg.yaml`, `templates/launch_1p1d_prefill_decode.sh`

---

## 2. Directory Structure

```text
benchmark/npu_ultrafast_bench/
├── __init__.py
├── README.md
├── frozen_shell/
│   ├── __init__.py
│   ├── blocks.py
│   ├── guards.py
│   ├── timer.py
│   └── runtime.py
├── verifier/
│   ├── __init__.py
│   ├── metrics.py
│   ├── trust_check.py
│   └── variant_zoo.py
├── dev/
│   ├── __init__.py
│   ├── resident_ab.py
│   ├── tiered_gate.py
│   ├── npu_queue.py
│   ├── msprof_sol.py
│   └── sample_data/
│       └── dsv41_decode_mock_op_summary.csv
├── a3_launch/
│   ├── env_a3_16die.sh
│   ├── launch_a3_16die_dsv41.sh
│   ├── run_snapshot_and_ab.sh
│   └── templates/
│       ├── 1p1d_a3_ascend_disagg.yaml
│       └── launch_1p1d_prefill_decode.sh
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_frozen_shell.py
    ├── test_verifier.py
    ├── test_dev_tools.py
    └── test_a3_launch.py
```

---

## 3. Local CPU / Mock Quickstart (Zero `torch_npu` Dependency)

Run from the repository root:

```bash
# 1. Full pytest suite
python -m pytest benchmark/npu_ultrafast_bench/tests -v

# 2. Resident weight-no-reload ABBA benchmark (Mock 16 Dies)
python -m benchmark.npu_ultrafast_bench.dev.resident_ab --mock \
  --variants legal_fp_reassoc_accum,legal_tiling_reorder,legal_fusion_benign_topk_tieflip,legal_bounded_fast_math \
  --contexts 1K,8K,32K,128K

# 3. 4-Tier Early-Stop Qualification Gate (Legal PASS vs Illegal FAIL)
python -m benchmark.npu_ultrafast_bench.dev.tiered_gate --mock --variant legal_fp_reassoc_accum
python -m benchmark.npu_ultrafast_bench.dev.tiered_gate --mock --variant illegal_drop_small_weight_experts

# 4. msprof op_summary.csv -> Block + Pipe + Atlas 800T A3 16-Die SOL Report
python -m benchmark.npu_ultrafast_bench.dev.msprof_sol --context 8K

# 5. Cross-platform file-locked async queue
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue submit --name demo -- python -c "print('hello npu queue')"
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue run-next
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue status
```

---

## 4. Atlas 800T A3 (Single-Node 8 Cards = 16 Dies) On-Board Runbook

1. **Configure Environment**:
   ```bash
   source benchmark/npu_ultrafast_bench/a3_launch/env_a3_16die.sh
   ```
2. **Launch Single-Node 16-Die DeepSeek-V4.1-Flash Server**:
   ```bash
   export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-W8A8
   export PORT=30000
   bash benchmark/npu_ultrafast_bench/a3_launch/launch_a3_16die_dsv41.sh
   ```
   *(Use `DRY_RUN=1` to inspect the resolved launch command before starting.)*
3. **Run Snapshot + ABBA + Tiered Gate + `msprof` SOL Pipeline**:
   ```bash
   BENCH_MODE=npu bash benchmark/npu_ultrafast_bench/a3_launch/run_snapshot_and_ab.sh
   ```
4. **Reserved 2-Node 1P1D Extension (`--disaggregation-transfer-backend ascend`)**:
   - Inspect `a3_launch/templates/1p1d_a3_ascend_disagg.yaml`.
   - Set `ASCEND_MF_STORE_URL=tcp://<PREFILL_IP>:24680` and `ASCEND_MF_TRANSFER_PROTOCOL=sdma` (intra-supernode) or `device_rdma` (cross-node).
   - Launch `ROLE=prefill` and `ROLE=decode` using `a3_launch/templates/launch_1p1d_prefill_decode.sh`.

---

## 5. Verification Boundary: Local CPU/Mock vs Pending Real A3 16-Die On-Board Validation

| Component / Capability | Local CPU / Mock Status | Pending Real Atlas 800T A3 (16 Dies) Hardware Verification |
|---|---|---|
| 7-Block contracts (`KI`–`KT`), `BlockRegistry` snapshot & rollback | **Verified** (pytest + mock shell) | Bind real `DeepseekV4AscendAttnBackend` / `AscendRunnerCore` / `FusedMoE` instances via `attach_sglang_runner()` |
| `KAAttentionProxy` MLAPO contract & `KMMoEProxy` Mode A / Mode B hooks | **Verified** (unit & integration tests) | Verify zero graph break with `SGLANG_NPU_USE_MLAPO=1` and `NPUFusedMLAPreprocess.forward` on CANN 9.0 |
| 5 Hard Guards (`ACLGraphSwapTransaction`, `WeightLayoutGuard`, `MultiRankSwapCoordinator`, `KVSnapshotDriver`, `CompileJitterGuard`) | **Verified** (all violation & rollback paths covered) | Validate real `NPUGraph` memory pool reclamation & zero HBM fragmentation across 50+ repeated `release -> drop -> recapture` cycles on 16 Dies; verify real HCCL `tp_group.barrier()` rollback under injected single-rank failure |
| `FrozenEventTimer` (`torch_npu.npu.Event` / ABBA / step check / slowest-rank) | **Verified** (CPU/Mock backend + integrity checks) | Validate `torch_npu.npu.Event(enable_timing=True)` overhead & multi-rank jitter stability on real 16-Die decode |
| 3D FP32-Golden Verifier, Static/Runtime Anti-Cheat, 4+4 Variant Zoo + 6 Adversarial Cases | **Verified** (100% pass/fail matrix in pytest) | Calibrate `ThreeDimThresholds` against real DeepSeek-V4.1-Flash W8A8 BF16 vs FP32 Golden outputs and real DSpark draft accept lengths |
| 4-Piece CLI (`resident_ab`, `tiered_gate`, `npu_queue`, `msprof_sol`) | **Verified** (end-to-end CLI smoke + pytest) | Validate `msprof_sol.py` against live CANN `msprof` `op_summary*.csv` exports and calibrate `A3SOLConfig` bandwidth parameters against measured A3 16-Die microbenchmarks |
| `a3_launch/` scripts & 1P1D `memfabric_hybrid` templates | **Verified** (syntax/flag/template assertions) | Execute single-node 16-Die DSV4.1-Flash launch and 2-node 1P1D (`sdma` / `device_rdma`) transfer validation on real A3 cluster |
