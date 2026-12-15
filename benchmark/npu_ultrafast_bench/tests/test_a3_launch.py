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


def test_launch_a3_16die_dsv41_script_flags_and_no_hardcoded_secrets() -> None:
    text = (LAUNCH_DIR / "launch_a3_16die_dsv41.sh").read_text(encoding="utf-8")
    active_lines = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "MODEL_PATH" in active_lines
    assert "--device npu" in active_lines
    assert '--tp-size "${TP_SIZE}"' in active_lines
    assert "--disable-radix-cache" in active_lines
    assert "--cuda-graph-bs-decode" in active_lines
    assert "--attention-backend" in active_lines
    assert "--enable-torch-compile" not in active_lines
    assert "--enable-superkernel" not in text
    # Ensure no hardcoded private Windows/home weights path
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
    assert "--disaggregation-transfer-backend ascend" in sh_text
    assert "ASCEND_MF_STORE_URL" in sh_text
    assert "ASCEND_MF_TRANSFER_PROTOCOL" in sh_text
    assert "sdma" in sh_text
    assert "device_rdma" in sh_text
    assert "--disaggregation-mode prefill" in sh_text
    assert "--disaggregation-mode decode" in sh_text


def test_readme_documents_mock_vs_a3_hardware_boundary() -> None:
    readme = (BENCH_ROOT / "README.md").read_text(encoding="utf-8")
    assert "Local CPU / Mock" in readme
    assert "Atlas 800T A3" in readme
    assert "16 Dies" in readme
    assert "1P1D" in readme
    assert "Pending Real Atlas 800T A3" in readme
