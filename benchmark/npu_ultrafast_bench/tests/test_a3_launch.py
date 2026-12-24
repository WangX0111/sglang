"""Integrity tests for a3_launch scripts, 1P1D templates, and README boundaries."""

from __future__ import annotations

from pathlib import Path


BENCH_ROOT = Path(__file__).resolve().parents[1]
LAUNCH_DIR = BENCH_ROOT / "a3_launch"


def test_env_a3_16die_script_required_flags() -> None:
    text = (LAUNCH_DIR / "env_a3_16die.sh").read_text(encoding="utf-8")
    assert "ASCEND_VISIBLE_DEVICES" in text
    assert "0-15" in text
    assert "TP_SIZE" in text and "16" in text
    assert "/usr/local/Ascend/ascend-toolkit/set_env.sh" in text
    assert "/usr/local/Ascend/nnal/atb/set_env.sh" in text
    assert "TRITON_CACHE_DIR" in text
    assert 'SGLANG_NPU_ENABLE_STATIC_KERNEL="0"' in text
    assert 'DISABLE_RADIX_CACHE="1"' in text
    assert "CUDA_GRAPH_BS_DECODE" in text
    assert "--enable-superkernel" not in text


def test_env_a3_16die_set_env_unbound_guard_and_validated_defaults() -> None:
    """Regression test: CANN 9.2 set_env.sh needs set +u, and defaults match the validated 16-Die run."""
    env_text = (LAUNCH_DIR / "env_a3_16die.sh").read_text(encoding="utf-8")
    lines = [line.strip() for line in env_text.splitlines()]

    for target in (
        "source /usr/local/Ascend/ascend-toolkit/set_env.sh",
        "source /usr/local/Ascend/nnal/atb/set_env.sh",
    ):
        idx = lines.index(target)
        before_window = lines[max(0, idx - 3) : idx]
        after_window = lines[idx + 1 : min(len(lines), idx + 3)]
        assert "set +u" in before_window, f"Missing 'set +u' guard before {target}"
        assert "set -u" in after_window, f"Missing 'set -u' restore after {target}"

    assert 'export MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"' in env_text
    assert 'export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-200}"' in env_text
    assert 'export DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-256}"' in env_text
    # Document why 2048 was rejected (HCCL module allocation OOM on the 492 GB checkpoint).
    assert "HcclAllocComResourceByTiling" in env_text
    assert "HcclReduceScatter" in env_text
    assert 'export SGLANG_NPU_USE_MLAPO="${SGLANG_NPU_USE_MLAPO:-0}"' in env_text
    assert 'export SGLANG_USE_FIA_NZ="${SGLANG_USE_FIA_NZ:-0}"' in env_text
    assert 'export SGLANG_OPT_FUSE_WQA_WKV="${SGLANG_OPT_FUSE_WQA_WKV:-0}"' in env_text
    assert 'export CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1 2 4 8 10 12}"' in env_text
    assert "leave ASCEND_RT_VISIBLE_DEVICES unset" in env_text

    launch_text = (LAUNCH_DIR / "launch_a3_16die_dsv41.sh").read_text(encoding="utf-8")
    assert 'MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"' in launch_text


def test_launch_a3_16die_dsv41_script_flags_and_no_hardcoded_secrets() -> None:
    text = (LAUNCH_DIR / "launch_a3_16die_dsv41.sh").read_text(encoding="utf-8")
    active_lines = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "MODEL_PATH" in active_lines
    assert "--device npu" in active_lines
    assert '--tp-size "${TP_SIZE}"' in active_lines
    assert '--attn-dp-size "${ATTN_DP_SIZE}"' in active_lines
    assert 'ATTN_DP_SIZE="${ATTN_DP_SIZE:-8}"' in active_lines
    assert '--moe-a2a-backend "${MOE_A2A_BACKEND}"' in active_lines
    assert 'MOE_A2A_BACKEND="${MOE_A2A_BACKEND:-ascend_ops}"' in active_lines
    assert "--moe-ascend-ops-config" in active_lines
    assert "--language-model-only" in active_lines
    assert '--json-model-override-args "${JSON_MODEL_OVERRIDE_ARGS}"' in active_lines
    assert "DeepseekV4ForCausalLM" in active_lines
    assert 'quantization_config' in active_lines and 'null' in active_lines
    assert "--watchdog-timeout" in active_lines
    assert 'WATCHDOG_TIMEOUT="${WATCHDOG_TIMEOUT:-9000}"' in active_lines
    assert 'deepep' not in active_lines.lower()
    assert '--moe-a2a-backend "${MOE_A2A_BACKEND}"' in active_lines
    assert "--disable-radix-cache" in active_lines
    assert "--cuda-graph-bs-decode" in active_lines
    assert 'CUDA_GRAPH_BS_DECODE="${CUDA_GRAPH_BS_DECODE:-1 2 4 8 10 12}"' in active_lines
    assert "--attention-backend" in active_lines
    assert "--enable-torch-compile" not in active_lines
    assert "--enable-superkernel" not in text
    # Admin API key is read from the environment, never hardcoded.
    assert "SGLANG_ADMIN_API_KEY" in active_lines
    assert '--admin-api-key "${SGLANG_ADMIN_API_KEY}"' in active_lines
    assert "export SGLANG_ADMIN_API_KEY=" not in active_lines
    # Validated image default documented; no hardcoded private paths / hostnames.
    assert "quay.io/ascend/sglang:cann9.2.0-a3-B069.post4" in text
    assert "C:/Users" not in text
    assert "C:\\Users" not in text


def test_run_snapshot_and_ab_script_workflow() -> None:
    text = (LAUNCH_DIR / "run_snapshot_and_ab.sh").read_text(encoding="utf-8")
    assert "1K,8K,32K,128K" in text
    assert "benchmark.npu_ultrafast_bench.dev.resident_ab" in text
    assert "benchmark.npu_ultrafast_bench.dev.tiered_gate" in text
    assert "benchmark.npu_ultrafast_bench.dev.msprof_sol" in text
    assert "msprof" in text


def test_1p1d_templates_ascend_memfabric_hybrid_config() -> None:
    yaml_text = (LAUNCH_DIR / "templates" / "1p1d_a3_ascend_disagg.yaml").read_text(encoding="utf-8")
    assert 'transfer_backend: "ascend"' in yaml_text
    assert "memfabric_hybrid.TransferEngine" in yaml_text
    assert "ascend_mf_store_url" in yaml_text
    assert "ASCEND_MF_TRANSFER_PROTOCOL" in yaml_text
    assert "sdma" in yaml_text
    assert "device_rdma" in yaml_text
    assert "dies_per_node: 16" in yaml_text

    sh_text = (LAUNCH_DIR / "templates" / "launch_1p1d_prefill_decode.sh").read_text(encoding="utf-8")
    assert "render_1p1d_launch.py" in sh_text
    assert "ASCEND_MF_STORE_URL" in sh_text
    assert "ASCEND_MF_TRANSFER_PROTOCOL" in sh_text
    assert "sdma" in sh_text
    assert "device_rdma" in sh_text
    assert "--disaggregation-mode prefill" in sh_text
    assert "--disaggregation-transfer-backend ascend" in sh_text


def test_p0_6_run_snapshot_and_ab_never_falls_back_to_mock_csv_in_npu_mode() -> None:
    text = (LAUNCH_DIR / "run_snapshot_and_ab.sh").read_text(encoding="utf-8")
    assert "SKIP_MSPROF" in text
    assert "Refusing to fall back to built-in synthetic mock CSV" in text
    assert "--mode npu" in text
    assert "--mode mock" in text


def test_p1_6_launch_script_includes_dspark_speculative_args() -> None:
    text = (LAUNCH_DIR / "launch_a3_16die_dsv41.sh").read_text(encoding="utf-8")
    assert "--speculative-algorithm" in text
    assert "DSPARK" in text
    assert "--speculative-draft-model-path" in text
    assert 'SPECULATIVE_DRAFT_MODEL_QUANTIZATION="${SPECULATIVE_DRAFT_MODEL_QUANTIZATION:-modelslim}"' in text
    assert '--speculative-num-draft-tokens "${SPECULATIVE_NUM_DRAFT_TOKENS}"' in text
    assert 'SPECULATIVE_NUM_DRAFT_TOKENS="${SPECULATIVE_NUM_DRAFT_TOKENS:-4}"' in text
    assert '--speculative-dspark-block-size "${SPECULATIVE_DSPARK_BLOCK_SIZE}"' in text
    assert 'SPECULATIVE_DSPARK_BLOCK_SIZE="${SPECULATIVE_DSPARK_BLOCK_SIZE:-3}"' in text


def test_p1_7_1p1d_yaml_and_launcher_stay_in_sync_without_drift() -> None:
    from benchmark.npu_ultrafast_bench.a3_launch.templates import render_1p1d_launch

    yaml_path = LAUNCH_DIR / "templates" / "1p1d_a3_ascend_disagg.yaml"
    cfg = render_1p1d_launch.load_1p1d_yaml(yaml_path)

    prefill = render_1p1d_launch.build_1p1d_plan(
        cfg,
        role="prefill",
        model_path="/weights/dsv41",
        prefill_node_ip="10.0.0.1",
        transfer_protocol="sdma",
    )
    decode = render_1p1d_launch.build_1p1d_plan(
        cfg,
        role="decode",
        model_path="/weights/dsv41",
        prefill_node_ip="10.0.0.1",
        transfer_protocol="device_rdma",
    )

    # Verify prefill vs decode DEEPEP_HCCL_BUFFSIZE & required common envs
    assert prefill["envs"]["DEEPEP_HCCL_BUFFSIZE"] == "2600"
    assert decode["envs"]["DEEPEP_HCCL_BUFFSIZE"] == "1200"
    for plan in (prefill, decode):
        for key in (
            "INF_NAN_MODE_FORCE_DISABLE",
            "SGLANG_SET_CPU_AFFINITY",
            "HCCL_SOCKET_IFNAME",
            "SGLANG_ENABLE_SPEC_V2",
            "SGLANG_DISAGGREGATION_WAITING_TIMEOUT",
            "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT",
        ):
            assert key in plan["envs"], f"Missing required env {key} in {plan['role']} plan"

    # Verify CLI args stay strictly synced with YAML
    p_cmd = prefill["cmd"]
    assert "--disaggregation-mode" in p_cmd and p_cmd[p_cmd.index("--disaggregation-mode") + 1] == "prefill"
    assert "--disaggregation-transfer-backend" in p_cmd and p_cmd[p_cmd.index("--disaggregation-transfer-backend") + 1] == "ascend"
    assert "--attn-dp-size" in p_cmd and p_cmd[p_cmd.index("--attn-dp-size") + 1] == "4"
    assert "--enable-prefill-cp" in p_cmd
    assert "--cp-strategy" in p_cmd and p_cmd[p_cmd.index("--cp-strategy") + 1] == "zigzag"
    assert "--speculative-algorithm" in p_cmd and p_cmd[p_cmd.index("--speculative-algorithm") + 1] == "DSPARK"
    assert "--speculative-num-draft-tokens" in p_cmd and p_cmd[p_cmd.index("--speculative-num-draft-tokens") + 1] == "6"
    assert "--speculative-dspark-block-size" in p_cmd and p_cmd[p_cmd.index("--speculative-dspark-block-size") + 1] == "5"

    d_cmd = decode["cmd"]
    assert "--disaggregation-mode" in d_cmd and d_cmd[d_cmd.index("--disaggregation-mode") + 1] == "decode"
    assert "--attn-dp-size" in d_cmd and d_cmd[d_cmd.index("--attn-dp-size") + 1] == "16"
    assert "--disable-radix-cache" in d_cmd
    assert "--cuda-graph-bs-decode" in d_cmd and d_cmd[d_cmd.index("--cuda-graph-bs-decode") + 1] == "1"
    assert "--speculative-algorithm" in d_cmd and d_cmd[d_cmd.index("--speculative-algorithm") + 1] == "DSPARK"


def test_readme_documents_mock_vs_a3_hardware_boundary() -> None:
    readme = (BENCH_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Local CPU / Mock" in readme
    assert "Atlas 800T A3" in readme
    assert "16 Dies" in readme
    assert "1P1D" in readme
    assert "NPU_HARDWARE_REQUIRED" in readme
    assert "approvable" in readme
    assert "Pending Real Atlas 800T A3" in readme


def test_a3_launch_shell_scripts_are_lf_and_bash_syntax_valid() -> None:
    import os
    import shutil
    import subprocess

    scripts = sorted(LAUNCH_DIR.rglob("*.sh"))
    assert len(scripts) >= 4
    for script in scripts:
        data = script.read_bytes()
        assert b"\r" not in data, f"{script} must use LF line endings"
        # On Windows a bare "bash" may resolve to the WSL launcher stub rather
        # than a POSIX shell; syntax is checked in CI/Linux environments.
        if os.name != "nt" and shutil.which("bash"):
            subprocess.run(["bash", "-n", str(script)], check=True)
