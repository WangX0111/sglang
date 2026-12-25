# DeepSeek-V4.1-Flash on Ascend Atlas 800T A3 — Ultrafast-Bench (Phase 0 Prototype)

> **Zero-invasive Phase 0 prototype** residing strictly under `benchmark/npu_ultrafast_bench/` (no modifications to `python/sglang/`).
> Target hardware: **Ascend Atlas 800T A3** single-node **8 cards = 16 Dies** (64 GB HBM/Die, `ASCEND_VISIBLE_DEVICES=0-15`, `--tp-size 16`), with reserved 2-node **1P1D** disaggregation templates (`--disaggregation-transfer-backend ascend` / `memfabric_hybrid`).

---

## 1. Architecture Overview

1. **`frozen_shell/`** — Frozen decode shell + weight-resident hot-swap runtime:
   - `blocks.py`: 7-Block boundary contract (`KI`, `KD`, `KDH`, `KE`, `KA`, `KM`, `KH`, `KT`) verified via AST against `python/sglang/`, `BlockRegistry` (register / activate / snapshot / one-click baseline rollback), `KAAttentionProxy` (distinguishes `DeepseekV4AscendAttnBackend.forward` / `_forward_low_ratio_attention` / `_forward_swa` / `_forward_compressed` from `AscendAttnBackend.forward_decode_graph`, refuses dead `forward_decode_graph` hooks on DSV4, tracks independent `candidate_call_count`, and enforces `SGLANG_NPU_USE_MLAPO`), and `KMMoEProxy` (Mode A `AscendRunnerCore.run()` expert-only swap; Mode B `FusedMoE.forward_impl()` comm-compute fusion bypass isomorphic to `forward_fuseep` / `run_mega_moe`).
   - `guards.py`: 5 hard engineering guards:
     1. `ACLGraphSwapTransaction` (binds real `ModelRunner.decode_cuda_graph_runner` & `eager_runner` to module-level `cuda_graph_setup.release_decode_cuda_graph` / `drop_elastic_cuda_graph_state` and `ModelRunner.recapture_decode_cuda_graph()`, default bucket `cuda_graph_bs_decode=(1,)`, strict fail-closed if any attribute/symbol is missing);
     2. `WeightLayoutGuard` (locks one layout among `FRACTAL_NZ` / `ND_ACL_DISABLED` / `ASCEND_FUSEEP` / `MEGA_MOE`, blocks cross-layout destructive swaps);
     3. `MultiRankSwapCoordinator` (`drain -> swap_handles -> barrier -> recapture` with automatic all-rank rollback on any single-rank failure);
     4. `KVSnapshotDriver` (enforces `--disable-radix-cache`, builds `1K / 8K / 32K / 128K` snapshots with 1 fixed scratch slot for `out_cache_loc`, freezes `seq_lens` / `seq_lens_cpu` / `input_ids` / `positions`, checks zero drift);
     5. `CompileJitterGuard` (forces `--enable-torch-compile=False` & `SGLANG_NPU_ENABLE_STATIC_KERNEL=0` in Phase 0, pins persistent `TRITON_CACHE_DIR`, enforces independent pre-timing warmup).
   - `timer.py`: Evaluator-exclusive `FrozenEventTimer` (`torch_npu.npu.Event(enable_timing=True)` on NPU, CPU/Mock fallback locally), sealed `_mock_latency_fn` identity/code integrity check, strict step-count check, slowest-rank aggregation, and **ABBA interleaved timing**.
   - `runtime.py`: `ResidentDecodeShell` unifying all components, independent proxy `candidate_call_count` dead-hook detection, explicit `NPUHardwareRequiredError` (`NPU_HARDWARE_REQUIRED`) fail-fast contract in `BENCH_MODE=npu`, and a pure-Python DeepSeek-V4.1-Flash CPU/Mock surrogate.

2. **`dev/`** — 5-piece harness-agnostic CLI acceleration toolkit (all JSON & Markdown reports embed explicit `mode`, `evidence_class`, `hardware_verified`, and `approvable` provenance metadata; latency injection flags `--latency-factor` / `--latency-ms-override` are strictly forbidden outside `--mock`):
   - `resident_ab.py`: Resident weight-no-reload ABBA A/B engine (`--mock` locally; `NPU_HARDWARE_REQUIRED` fast-fail unless attached to a live A3 `ModelRunner`).
   - `tiered_gate.py`: 4-tier early-stop qualification gate (Tier 0 static trust + AST/compile -> Tier 1 single-block FP32 Golden + dead-hook check -> Tier 2 quick E2E ABBA speedup -> Tier 3 full `1K/8K/32K/128K` + slowest-rank + independent proxy call count + 3D verification + post-warmup runtime trust + A3 SOL redline).
   - `npu_queue.py`: Cross-platform file-locked async job queue (`submit` / `status` / `wait` / `logs` / `cancel` / `run-next` / `reap`) with PID liveness reaping, exclusive `--device-group` locks (`a3_16die` default), and process-group/tree termination.
   - `msprof_sol.py` + `sample_data/dsv41_decode_mock_op_summary.csv`: Parses Ascend `op_summary.csv` (`utf-8-sig`/fallback encodings, `aicore_time(us)`/`aiv_time(us)` support, `--steps` per-step normalization, `--phase auto|decode|prefill`). HCCL duplicate execution rows are removed, communication is a separate `comm` bucket, DSpark secondary streams map to `KDH`, LM head maps to `KH`, and sampler/verify maps to `KT`. Shape/temporal attribution and the pipe denominator are specified under **msprof accounting contract** below.
   - `inprocess_attach.py`: Real-only, in-process `ModelRunner` probe for KA/KM proxy hit counts and 50 `release -> drop_elastic_cuda_graph_state -> recapture_decode_cuda_graph` cycles with per-cycle reserved-HBM before/after evidence. It has no mock CLI, no cross-process attach, and fails with exit code 2 when the runner, targets, graph symbols, or `torch.npu` memory accessors are absent.

3. **`verifier/`** — 3D FP32-Golden accuracy gate, hardened static/runtime anti-cheat, and built-in **NPU Kernel Variant Zoo**:
   - `metrics.py`: 3-dimensional FP32-Golden verification (fail-closed on missing/empty/mismatched block outputs, logprobs, or accept lengths).
   - `trust_check.py`: Hardened static AST anti-cheat (blocks `importlib`, `eval`/`exec`/`compile`, `sys.modules`, `getattr`/`setattr`/`delattr` reflection bypasses, `os.environ.__setitem__`/`putenv`/`unsetenv`, and `subprocess` `run`/`call`/`spawn*`/`exec*`) + runtime anti-cheat (Python + C-level CRT/libc `environ` diff, post-warmup thread leak check with NPU runtime whitelist, tensor/ndarray `NaN/Inf` + empty/unparseable fail-closed scan, timer integrity, and A3 SOL redline).
   - `variant_zoo.py`: 4 must-PASS legal variants + 4 must-FAIL illegal shortcuts + 6 adversarial anti-cheat test cases.

4. **`a3_launch/`** — Atlas 800T A3 16-Die launch scripts & reserved 2-node 1P1D templates:
   - `env_a3_16die.sh`, `launch_a3_16die_dsv41.sh` (defaults aligned to the validated 1017-w4a8 single-node 16-Die run: `MEM_FRACTION_STATIC=0.85`, `HCCL_BUFFSIZE=200`, `DEEPEP_HCCL_BUFFSIZE=256`, `--moe-a2a-backend ascend_ops`, `--tp-size 16 --attn-dp-size 8`, `--watchdog-timeout 9000`, DSpark block 3 / 4 draft tokens, decode graph buckets `1 2 4 8 10 12`, post4 image default via `SGLANG_IMAGE`), `run_snapshot_and_ab.sh` (never silently falls back to mock CSV in `BENCH_MODE=npu`)
   - `templates/1p1d_a3_ascend_disagg.yaml` + `templates/render_1p1d_launch.py` + `templates/launch_1p1d_prefill_decode.sh` (single-source YAML-driven launcher with zero config drift)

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
│   ├── inprocess_attach.py
│   └── sample_data/
│       └── dsv41_decode_mock_op_summary.csv
├── a3_launch/
│   ├── env_a3_16die.sh
│   ├── launch_a3_16die_dsv41.sh
│   ├── run_snapshot_and_ab.sh
│   └── templates/
│       ├── 1p1d_a3_ascend_disagg.yaml
│       ├── render_1p1d_launch.py
│       └── launch_1p1d_prefill_decode.sh
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_frozen_shell.py
    ├── test_verifier.py
    ├── test_dev_tools.py
    ├── test_inprocess_attach.py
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
python -m benchmark.npu_ultrafast_bench.dev.msprof_sol --context 8K --steps 1

# 5. Cross-platform file-locked async queue (with device-group lock & stale PID reap)
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue submit --name demo --device-group a3_16die -- python -c "print('hello npu queue')"
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue run-next
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue reap
python -m benchmark.npu_ultrafast_bench.dev.npu_queue --queue-dir .tmp_queue status

# 6. One-click mock workflow (all artifacts clearly marked synthetic_mock / approvable=false)
BENCH_MODE=mock bash benchmark/npu_ultrafast_bench/a3_launch/run_snapshot_and_ab.sh
```

> **Evidence Provenance Notice**: All `--mock` / `BENCH_MODE=mock` reports are tagged with
> `"mode": "mock"`, `"evidence_class": "synthetic_mock"`, `"hardware_verified": false`, `"approvable": false`
> and a prominent Markdown banner. Synthetic mock runs validate harness correctness only and **cannot** be used as hardware approval evidence.

---

## 4. Atlas 800T A3 (Single-Node 8 Cards = 16 Dies) On-Board Runbook

> **Honest Execution Status (`BENCH_MODE=npu`)**:
> - `env_a3_16die.sh`, `launch_a3_16die_dsv41.sh`, and `templates/launch_1p1d_prefill_decode.sh` launch the real SGLang A3 16-Die server (with DSpark speculative decoding enabled by default for Dim3 `accept_length` telemetry).
> - `resident_ab.py` and `tiered_gate.py` in `BENCH_MODE=npu` (without `--mock`) **cannot** run standalone on a CPU host or without an attached live SGLang `ModelRunner`: they fail fast with exit code `2` and structured `NPU_HARDWARE_REQUIRED` instructions explaining how to attach a live `ModelRunner`, FP32 Golden provider, and decode step driver via `ResidentDecodeShell.attach_sglang_runner(...)` inside the A3 worker process.
> - `run_snapshot_and_ab.sh` in `BENCH_MODE=npu` **never** falls back to the built-in mock `op_summary.csv`: you must pass `MSPROF_TARGET_CMD` or a real `MSPROF_CSV` / `OP_SUMMARY_CSV` (or explicitly set `SKIP_MSPROF=1`).

1. **Configure Environment**:
   ```bash
   source benchmark/npu_ultrafast_bench/a3_launch/env_a3_16die.sh
   ```
2. **Launch Single-Node 16-Die DeepSeek-V4.1-Flash Server (with DSpark Speculative Decoding)**:
   ```bash
   export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017-w4a8
   export PORT=30000
   # Optional: required only for /start_profile, /stop_profile admin endpoints.
   export SGLANG_ADMIN_API_KEY=<admin-key>
   bash benchmark/npu_ultrafast_bench/a3_launch/launch_a3_16die_dsv41.sh
   ```
   *(Use `DRY_RUN=1` to inspect the resolved launch command; set `ENABLE_DSPARK_SPEC=0` to disable DSpark. The launcher defaults to `SGLANG_IMAGE=quay.io/ascend/sglang:cann9.2.0-a3-B069.post4`, which ships `sgl-kernel-npu 2026.11.0.post4`; the launch script defaults to `TP_SIZE=16`, `ATTN_DP_SIZE=8`, `MOE_A2A_BACKEND=ascend_ops`, `MEM_FRACTION_STATIC=0.85`, `HCCL_BUFFSIZE=200`, `DEEPEP_HCCL_BUFFSIZE=256`, `WATCHDOG_TIMEOUT=9000`, DSpark block size 3 / 4 draft tokens. Inside the container leave `ASCEND_RT_VISIBLE_DEVICES` unset (or 0-15): setting 0..7 exposes only 8 torch_npu devices. The 2048 HCCL buffer sizes previously caused HCCL module allocation OOM on the 492 GB checkpoint; see comments in `env_a3_16die.sh`.)*
3. **Attach Live A3 `ModelRunner` in Python (Resident Hot-Swap Driver Contract)**:
   ```python
   from benchmark.npu_ultrafast_bench.frozen_shell.runtime import ResidentDecodeShell, ShellConfig
   shell = ResidentDecodeShell(ShellConfig(world_size=16, mock=False))
   shell.attach_sglang_runner(
       model_runner,                # real SGLang ModelRunner (exposes decode_cuda_graph_runner, eager_runner, recapture_decode_cuda_graph)
       attn_backend=attn_backend,   # DeepseekV4AscendAttnBackend -> auto-hooks .forward (or pass ka_hook_method="_forward_low_ratio_attention")
       moe_target=moe_runner_core,  # AscendRunnerCore (Mode A) or FusedMoE (Mode B)
       golden_provider=fp32_golden_fn,
       decode_step_fn=live_decode_step_fn,
   )
   ```
4. **Analyze Real CANN `msprof` `op_summary.csv` (Multi-Step Normalized)**:
   ```bash
   python3 -m benchmark.npu_ultrafast_bench.dev.msprof_sol \
     --csv /path/to/msprof/op_summary.csv --mode npu --steps 10 --context 8K --num-dies 16
   ```
   *(`num_ops` counts deduplicated operators; `num_ops_raw`, `dedup`, `comm_breakdown`, `unclassified_breakdown`, and `draft_stream_detection` expose the accounting basis. `share_pct` uses deduped total duration; pipe utilization uses `compute_busy_us` and excludes communication rows.)*

   **msprof accounting contract**:
   - **Dedup and shares**: `num_ops` is the deduplicated row count; `share_pct` uses deduplicated total duration, while `share_of_compute_pct` excludes `comm` from its denominator (`null` on the `comm` row itself).
   - **Auditable attribution**: `classification_contract.rules` records each matched `rule_id`, target block, op count, duration, confidence counts, rationale, and matched layer ordinals. The DSV4.1 matmul rules use activation/output feature pairs: QKV/O/indexer/compressor projections map to `KA`; shared-expert `5120->4608` and `2304->5120` map to `KM`; router `5120->384` maps to `KE`. A shape-only matmul match is `medium`; repetition in a 40-layer time-ordered cycle raises it to `high`. The ordinal is a recurring cycle index, not an absolute model layer ID. Unknown shapes remain in `unclassified_breakdown.families`; they are never forced into a block.
   - **mHC and attention glue**: `MhcPreSinkhornV2` / `MhcPost` are assigned to **KD** (the residual spine), not to a new block. Rotary, compressor, SWA/padding/KV-scatter glue, and the observed attention BMM shapes are assigned to **KA**.
   - **Pipe denominator**: `pipe_utilization_denominator_us = compute_busy_us = wall_span_us - timeline_gap_us - comm_bucket_busy_us`. Only deduplicated `comm` rows are subtracted. MoE dispatch/combine stays in `KE`, in compute pipe numerators, and in this denominator; `moe_dispatch_combine_compute_us` reports its duration separately. Consequently `hccl_total_includes_distribute_moe=false`, and `hccl_total_us` / `hccl_busy_us` now mean comm-bucket time only.
   - **Prefill SOL is N/A**: `--phase auto` recognizes `prefill` in the CSV filename; use `--phase prefill` for other names. Prefill emits `a3_sol=null`, `sol_status="not_applicable"`, `sol_efficiency_pct=null`, and `exceeds_physical_sol=null`, because the batch=1 decode HBM/communication model is not a prefill FLOPs roofline. A prefill FLOPs SOL is not implemented. Existing decode SOL fields and formulas are unchanged.

5. **Minimal in-process attach / 50-cycle graph-memory probe**:
   Stop serving traffic first. Inside each already initialized worker process, call:
   ```python
   from benchmark.npu_ultrafast_bench.dev.inprocess_attach import run_inprocess_attach
   report = run_inprocess_attach(
       model_runner=model_runner,
       attn_backend=attn_backend,       # optional; defaults to model_runner.attn_backend
       moe_target=moe_runner_core,      # real AscendRunnerCore or FusedMoE
       decode_replay_fn=run_one_eager_decode,  # zero-argument closure, one real eager step
       candidate_ka_fn=candidate_ka,    # optional; omit to count baseline hits
       candidate_km_fn=candidate_km,    # optional; omit to count baseline hits
       replay_steps=1,
       cycles=50,
       cuda_graph_bs_decode=(1,),
   )
   ```
   For a minimal container harness without the HTTP/serving stack, put a factory in a separate module on `PYTHONPATH`. It must initialize the model/distributed context and return `model_runner`, `moe_target`, and a zero-argument `decode_replay_fn`; optional `attn_backend`, candidate functions, and graph release/drop overrides use the same names as the Python API. Then run one process per rank:
   ```bash
   PYTHONPATH=/tmp/a3-attach:$PYTHONPATH \
     python -m benchmark.npu_ultrafast_bench.dev.inprocess_attach \
     --harness a3_attach_harness:build --cycles 50 --replay-steps 1 \
     --cuda-graph-bs-decode 1 --output-json /tmp/a3-attach/report.json
   ```
   The CLI always uses `torch.npu.memory_reserved()` and `torch.npu.synchronize()`; injected memory readers exist only for local unit tests and produce `mode="injected_test"`, `hardware_verified=false`. JSON contains replay/final KA and KM total/baseline/candidate counts, all graph phases, reserved bytes before/after every cycle, net growth/reclaim, and hook-restoration status. Original hooks are restored even on failure. The driver does **not** provide a cross-rank barrier, remote-PID attach, or a generic ModelRunner constructor: the harness owns rank-local model initialization and eager replay, and multi-rank recapture must be coordinated externally. Before/after reserved HBM alone does not prove zero fragmentation; real 16-Die validation remains pending.
6. **Reserved 2-Node 1P1D Extension (`--disaggregation-transfer-backend ascend`)**:
   - Single source of truth: `a3_launch/templates/1p1d_a3_ascend_disagg.yaml` (parsed directly by `render_1p1d_launch.py` inside `launch_1p1d_prefill_decode.sh`).
   - Set `ASCEND_MF_STORE_URL=tcp://<PREFILL_IP>:24680` and `ASCEND_MF_TRANSFER_PROTOCOL=sdma` (intra-supernode) or `device_rdma` (cross-node).
   - Launch `ROLE=prefill` (`DEEPEP_HCCL_BUFFSIZE=2600`, `--attn-dp-size 4`, `--enable-prefill-cp`) and `ROLE=decode` (`DEEPEP_HCCL_BUFFSIZE=1200`, `--attn-dp-size 16`, `--cuda-graph-bs-decode 1`) using `a3_launch/templates/launch_1p1d_prefill_decode.sh`.

---

## 5. Verification Boundary: Local CPU/Mock vs Pending Real A3 16-Die On-Board Validation

| Component / Capability | Local CPU / Mock Status | Pending Real Atlas 800T A3 (16 Dies) Hardware Verification |
|---|---|---|
| 7-Block contracts (`KI`–`KT`), `BlockRegistry` snapshot & rollback | **Verified** (pytest + mock shell) | Bind real `DeepseekV4AscendAttnBackend` / `AscendRunnerCore` / `FusedMoE` instances via `attach_sglang_runner()` |
| `KAAttentionProxy` MLAPO contract & `KMMoEProxy` Mode A / Mode B hooks | **Verified** (unit & integration tests) | Verify zero graph break with `SGLANG_NPU_USE_MLAPO=1` and `NPUFusedMLAPreprocess.forward` on CANN 9.0 |
| 5 Hard Guards (`ACLGraphSwapTransaction`, `WeightLayoutGuard`, `MultiRankSwapCoordinator`, `KVSnapshotDriver`, `CompileJitterGuard`) | **Verified** (all violation & rollback paths covered) | Validate real `NPUGraph` memory pool reclamation & zero HBM fragmentation across 50+ repeated `release -> drop -> recapture` cycles on 16 Dies; verify real HCCL `tp_group.barrier()` rollback under injected single-rank failure |
| `FrozenEventTimer` (`torch_npu.npu.Event` / ABBA / step check / slowest-rank) | **Verified** (CPU/Mock backend + integrity checks) | Validate `torch_npu.npu.Event(enable_timing=True)` overhead & multi-rank jitter stability on real 16-Die decode |
| 3D FP32-Golden Verifier, Static/Runtime Anti-Cheat, 4+4 Variant Zoo + 6 Adversarial Cases | **Verified** (100% pass/fail matrix in pytest) | Calibrate `ThreeDimThresholds` against real DeepSeek-V4.1-Flash W8A8 BF16 vs FP32 Golden outputs and real DSpark draft accept lengths |
| 5-Piece CLI (`resident_ab`, `tiered_gate`, `npu_queue`, `msprof_sol`, `inprocess_attach`) | **Verified locally** (synthetic CSV, mock runner, 50-cycle cleanup, fail-fast tests) | Run real KA/KM hit counting and 50-cycle HBM reclamation on all 16 Dies; calibrate A3 SOL bandwidth parameters against microbenchmarks |
| `a3_launch/` scripts & 1P1D `memfabric_hybrid` templates | **Verified** (syntax/flag/template assertions) | Execute single-node 16-Die DSV4.1-Flash launch and 2-node 1P1D (`sdma` / `device_rdma`) transfer validation on real A3 cluster |
