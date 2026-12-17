# SPDX-License-Identifier: Apache-2.0
"""Unit tests for RFork warm-start loader & Ascend NPU fast-start state machines.

Covers all 4 Mac mini verification steps without requiring NPU/GPU hardware:
  1. RForkTensorManifest extraction (skips empty/released tensors, preserves
     MLA derived weights W_UK_T/W_UV and FRACTAL_NZ storage_nbytes).
  2. Cross-process Seed -> Target clone via mmap shared memory with 5-round
     bit-exact Logits verification and zero disk/post-processing calls.
  3. Checkpoint Engine readiness gate (--load-format dummy + wait for weights).
  4. Tiered fallback (RFork -> NetLoader -> Disk) on TP/EP mismatch, transfer
     timeout, and Seed disconnect mid-transfer, plus YR_TE_RPC_PORT_MIN/MAX
     port-range enforcement.
"""

from __future__ import annotations

import array
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def _load_rfork_module():
    try:
        import sglang.srt.model_loader.rfork_loader as mod

        return mod
    except Exception:
        # Allows running the pure-Python protocol & state-machine tests even
        # outside a full PyTorch/SGLang venv (e.g., bare macOS Python).
        repo_root = Path(__file__).resolve().parents[4]
        mod_path = (
            repo_root / "python" / "sglang" / "srt" / "model_loader" / "rfork_loader.py"
        )
        spec = importlib.util.spec_from_file_location("rfork_loader", str(mod_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["rfork_loader"] = mod
        spec.loader.exec_module(mod)
        return mod


rfork = _load_rfork_module()


class _FakeTensor:
    """Zero-dependency float32 tensor with PyTorch-compatible API."""

    def __init__(
        self,
        shape: Tuple[int, ...],
        data: Optional[Iterable[float]] = None,
        dtype: str = "float32",
        npu_format: int = int(rfork.NpuFormat.ACL_FORMAT_ND),
        storage_nbytes: Optional[int] = None,
    ):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.npu_format = int(npu_format)
        expected = 1
        for d in self.shape:
            expected *= d
        if expected == 0:
            self._buf = array.array("f")
        elif data is None:
            self._buf = array.array("f", [0.0] * expected)
        else:
            vals = array.array("f", data)
            if len(vals) != expected:
                raise ValueError(f"Expected {expected} elems, got {len(vals)}")
            self._buf = vals

        raw_bytes = len(self._buf) * self.element_size()
        if storage_nbytes is not None:
            self.storage_nbytes = int(storage_nbytes)
        elif self.npu_format == int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ) and raw_bytes > 0:
            self.storage_nbytes = ((raw_bytes + 511) // 512) * 512
        else:
            self.storage_nbytes = raw_bytes

    def numel(self) -> int:
        return len(self._buf)

    def element_size(self) -> int:
        return 4

    def to_bytes(self) -> bytes:
        raw = self._buf.tobytes()
        if len(raw) < self.storage_nbytes:
            return raw + b"\x00" * (self.storage_nbytes - len(raw))
        return raw

    def copy_from_bytes(self, raw: bytes) -> None:
        nbytes = self.numel() * self.element_size()
        new_buf = array.array("f")
        new_buf.frombytes(raw[:nbytes])
        self._buf = new_buf

    def copy_(self, other: "_FakeTensor") -> "_FakeTensor":
        self._buf = array.array("f", other._buf)
        self.npu_format = other.npu_format
        self.storage_nbytes = other.storage_nbytes
        return self


def _matvec(weight: _FakeTensor, x: List[float]) -> List[float]:
    rows, cols = weight.shape
    w = weight._buf
    return [sum(w[r * cols + c] * x[c] for c in range(cols)) for r in range(rows)]


class _MiniMLAModel:
    DERIVED_NAMES = ("attn.w_uk_t", "attn.w_uv")

    def __init__(self, hidden_size: int = 16, vocab_size: int = 8):
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self._params: Dict[str, _FakeTensor] = {}
        self._buffers: Dict[str, _FakeTensor] = {}
        self.disk_load_count = 0
        self.postprocess_count = 0

    def named_parameters(self):
        return list(self._params.items())

    def named_buffers(self):
        return list(self._buffers.items())

    def get_tensor(self, name: str) -> _FakeTensor:
        return self._params[name] if name in self._params else self._buffers[name]

    def load_from_disk_and_postprocess(self, seed: int = 42) -> None:
        self.disk_load_count += 1
        self.postprocess_count += 1
        h, v = self.hidden_size, self.vocab_size
        raw_kv = _FakeTensor(
            (h, h), [math.sin((i + 1) * 0.13 + seed) * 0.5 for i in range(h * h)]
        )
        raw_lm = _FakeTensor(
            (v, h), [math.cos((i + 1) * 0.17 + seed) * 0.5 for i in range(v * h)]
        )
        w_uk_t = [0.0] * (h * h)
        for r in range(h):
            for c in range(h):
                w_uk_t[c * h + r] = raw_kv._buf[r * h + c] * 0.9
        self._buffers["attn.w_uk_t"] = _FakeTensor(
            (h, h), w_uk_t, npu_format=int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ)
        )
        self._buffers["attn.w_uv"] = _FakeTensor(
            (h, h),
            [val * 1.1 + 0.01 for val in raw_kv._buf],
            npu_format=int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ),
        )
        self._params["lm_head.weight"] = _FakeTensor(
            (v, h), raw_lm._buf, npu_format=int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ)
        )
        # Released raw tensor (numel == 0) must be skipped by RFork manifest
        self._params["attn.w_kv_raw"] = _FakeTensor((0,))

    def init_dummy_skeleton(self) -> None:
        h, v = self.hidden_size, self.vocab_size
        self._params["attn.w_kv_raw"] = _FakeTensor((0,))
        self._params["lm_head.weight"] = _FakeTensor(
            (v, h), npu_format=int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ)
        )
        self._buffers["attn.w_uk_t"] = _FakeTensor(
            (h, h), npu_format=int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ)
        )
        self._buffers["attn.w_uv"] = _FakeTensor(
            (h, h), npu_format=int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ)
        )

    def allocate_from_manifest(self, manifest) -> Dict[str, _FakeTensor]:
        self._params.clear()
        self._buffers.clear()
        targets: Dict[str, _FakeTensor] = {}
        for desc in manifest.tensors:
            t = _FakeTensor(
                tuple(desc.shape),
                dtype=desc.dtype,
                npu_format=desc.npu_format,
                storage_nbytes=desc.storage_nbytes,
            )
            if desc.is_buffer:
                self._buffers[desc.name] = t
            else:
                self._params[desc.name] = t
            targets[desc.name] = t
        return targets

    def forward_logits(self, token_id: int) -> List[float]:
        h = self.hidden_size
        x = [math.sin((token_id + 1) * (i + 1) * 0.25) for i in range(h)]
        k_proj = _matvec(self._buffers["attn.w_uk_t"], x)
        v_proj = _matvec(self._buffers["attn.w_uv"], k_proj)
        hidden = [math.tanh(a + b) for a, b in zip(x, v_proj)]
        return _matvec(self._params["lm_head.weight"], hidden)


def _run_seed_subprocess() -> None:
    fp = rfork.TopologyFingerprint(**json.loads(sys.argv[2]))
    seed_model = _MiniMLAModel()
    seed_model.load_from_disk_and_postprocess(seed=42)
    manifest, live = rfork.ManifestExtractor(compute_hash=True).extract(
        seed_model, fp, derived_names=_MiniMLAModel.DERIVED_NAMES
    )
    backend = rfork.LocalSharedMemoryTransferBackend(
        port_config=rfork.PortRangeConfig(30500, 30600)
    )
    endpoint = backend.publish_manifest(manifest, live)
    seed_logits = [seed_model.forward_logits(tok) for tok in range(5)]
    print(json.dumps({"endpoint": endpoint, "seed_logits": seed_logits}), flush=True)
    sys.stdin.readline()
    backend.close()


class TestRForkModelLoader(unittest.TestCase):
    def _default_fp(self, **overrides):
        base = dict(
            model_id="deepseek-ai/DeepSeek-V3",
            weights_revision="rev-20261206",
            tp_size=8,
            tp_rank=0,
            ep_size=8,
            ep_rank=0,
            quant_method="modelslim",
            dtype="float32",
            device_arch="npu_mock",
        )
        base.update(overrides)
        return rfork.TopologyFingerprint(**base)

    def test_step1_manifest_skips_empty_and_preserves_fractal_nz(self) -> None:
        model = _MiniMLAModel()
        model.load_from_disk_and_postprocess(seed=42)
        manifest, live = rfork.ManifestExtractor(compute_hash=True).extract(
            model, self._default_fp(), derived_names=_MiniMLAModel.DERIVED_NAMES
        )
        self.assertIn("attn.w_kv_raw", manifest.skipped_empty_tensors)
        self.assertNotIn("attn.w_kv_raw", live)
        self.assertEqual(
            {d.name for d in manifest.tensors},
            {"lm_head.weight", "attn.w_uk_t", "attn.w_uv"},
        )
        for desc in manifest.tensors:
            self.assertEqual(desc.npu_format, int(rfork.NpuFormat.ACL_FORMAT_FRACTAL_NZ))
            self.assertGreaterEqual(desc.storage_nbytes, desc.nbytes)
            self.assertIsNotNone(desc.content_sha256)

    def test_step2_cross_process_rfork_clone_and_5_round_logits(self) -> None:
        fp = self._default_fp()
        proc = subprocess.Popen(
            [
                sys.executable,
                os.path.abspath(__file__),
                "--seed-worker",
                json.dumps(fp.__dict__),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            line = proc.stdout.readline()
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                self.fail(f"Seed worker exited without output: {err}")
            info = json.loads(line)
            target = _MiniMLAModel()
            orchestrator = rfork.RForkFallbackOrchestrator(
                expected_fingerprint=fp,
                transfer_backend=rfork.LocalSharedMemoryTransferBackend(
                    port_config=rfork.PortRangeConfig(30500, 30600)
                ),
            )
            report = orchestrator.load_into(
                target,
                seed_endpoint=info["endpoint"],
                allocate_fn=lambda m, mf: m.allocate_from_manifest(mf),
            )
            self.assertEqual(report.source_used, "rfork")
            self.assertGreater(report.pulled_bytes, 0)
            self.assertEqual(target.disk_load_count, 0)
            self.assertEqual(target.postprocess_count, 0)
            for tok in range(5):
                self.assertEqual(target.forward_logits(tok), info["seed_logits"][tok])
        finally:
            if proc.stdin:
                try:
                    proc.stdin.write("STOP\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            proc.wait(timeout=5.0)

    def test_step3_checkpoint_engine_readiness_gate(self) -> None:
        ref = _MiniMLAModel()
        ref.load_from_disk_and_postprocess(seed=42)
        expected_logits = ref.forward_logits(3)
        buckets = [
            rfork.WeightBucket(0, {"attn.w_uk_t": ref.get_tensor("attn.w_uk_t")}),
            rfork.WeightBucket(1, {"attn.w_uv": ref.get_tensor("attn.w_uv")}),
            rfork.WeightBucket(2, {"lm_head.weight": ref.get_tensor("lm_head.weight")}),
        ]

        target = _MiniMLAModel()
        target.init_dummy_skeleton()
        gate = rfork.CheckpointEngineReadinessGate(target)
        gate.mark_skeleton_ready()
        self.assertFalse(gate.is_ready)

        gate.start_async_stream(buckets, per_bucket_delay_s=0.04)
        out: Dict[str, List[float]] = {}

        def _req() -> None:
            self.assertTrue(gate.wait_for_initial_weights(timeout_s=3.0))
            out["logits"] = target.forward_logits(3)

        t = threading.Thread(target=_req)
        t.start()
        time.sleep(0.02)
        self.assertTrue(t.is_alive())
        self.assertFalse(gate.is_ready)
        t.join(timeout=3.0)
        self.assertTrue(gate.is_ready)
        self.assertEqual(gate.state, rfork.ReadinessState.WEIGHTS_READY)
        self.assertEqual(out["logits"], expected_logits)

    def test_step4a_tp_ep_mismatch_falls_back_to_netloader(self) -> None:
        ref = _MiniMLAModel()
        ref.load_from_disk_and_postprocess(seed=42)
        manifest, live = rfork.ManifestExtractor().extract(
            ref, self._default_fp(tp_size=8, ep_size=8)
        )
        seed_backend = rfork.LocalSharedMemoryTransferBackend(
            rfork.PortRangeConfig(30601, 30650)
        )
        endpoint = seed_backend.publish_manifest(manifest, live)
        try:
            target = _MiniMLAModel()
            orchestrator = rfork.RForkFallbackOrchestrator(
                expected_fingerprint=self._default_fp(tp_size=4, ep_size=4),
                transfer_backend=rfork.LocalSharedMemoryTransferBackend(
                    rfork.PortRangeConfig(30601, 30650)
                ),
                netloader_buckets_provider=lambda: [rfork.WeightBucket(0, live)],
            )
            report = orchestrator.load_into(
                target,
                seed_endpoint=endpoint,
                allocate_fn=lambda m, mf: m.allocate_from_manifest(mf),
                skeleton_init_fn=lambda m: m.init_dummy_skeleton(),
            )
            self.assertEqual(report.source_used, "netloader")
            self.assertTrue(any("Topology mismatch" in r for r in report.fallback_reasons))
            self.assertEqual(target.forward_logits(1), ref.forward_logits(1))
        finally:
            seed_backend.close()

    def test_step4b_transfer_timeout_falls_back_to_disk(self) -> None:
        ref = _MiniMLAModel()
        ref.load_from_disk_and_postprocess(seed=42)
        fp = self._default_fp()
        manifest, live = rfork.ManifestExtractor().extract(ref, fp)
        slow_seed = rfork.LocalSharedMemoryTransferBackend(
            rfork.PortRangeConfig(30651, 30700), inject_delay_s=0.35
        )
        endpoint = slow_seed.publish_manifest(manifest, live)
        try:
            target = _MiniMLAModel()
            orchestrator = rfork.RForkFallbackOrchestrator(
                expected_fingerprint=fp,
                transfer_backend=rfork.LocalSharedMemoryTransferBackend(
                    rfork.PortRangeConfig(30651, 30700)
                ),
                disk_fallback_fn=lambda m: m.load_from_disk_and_postprocess(seed=42),
            )
            report = orchestrator.load_into(
                target,
                seed_endpoint=endpoint,
                allocate_fn=lambda m, mf: m.allocate_from_manifest(mf),
                rfork_timeout_s=0.08,
            )
            self.assertEqual(report.source_used, "disk")
            self.assertTrue(any("timed out" in r for r in report.fallback_reasons))
            self.assertEqual(target.forward_logits(2), ref.forward_logits(2))
        finally:
            slow_seed.close()

    def test_step4c_seed_drop_mid_transfer_falls_back_to_disk(self) -> None:
        ref = _MiniMLAModel()
        ref.load_from_disk_and_postprocess(seed=42)
        fp = self._default_fp()
        manifest, live = rfork.ManifestExtractor().extract(ref, fp)
        flaky_seed = rfork.LocalSharedMemoryTransferBackend(
            rfork.PortRangeConfig(30701, 30750), inject_drop_on_pull=True
        )
        endpoint = flaky_seed.publish_manifest(manifest, live)
        try:
            target = _MiniMLAModel()
            orchestrator = rfork.RForkFallbackOrchestrator(
                expected_fingerprint=fp,
                transfer_backend=rfork.LocalSharedMemoryTransferBackend(
                    rfork.PortRangeConfig(30701, 30750)
                ),
                disk_fallback_fn=lambda m: m.load_from_disk_and_postprocess(seed=42),
            )
            report = orchestrator.load_into(
                target,
                seed_endpoint=endpoint,
                allocate_fn=lambda m, mf: m.allocate_from_manifest(mf),
                rfork_timeout_s=0.5,
            )
            self.assertEqual(report.source_used, "disk")
            self.assertTrue(any("closed connection" in r for r in report.fallback_reasons))
            self.assertEqual(target.forward_logits(4), ref.forward_logits(4))
        finally:
            flaky_seed.close()

    def test_step4d_port_range_constraint_enforced(self) -> None:
        cfg = rfork.PortRangeConfig(30000, 30100)
        cfg.validate(30050)
        with self.assertRaises(rfork.PortConstraintError):
            cfg.validate(29999)
        with self.assertRaises(rfork.PortConstraintError):
            cfg.validate(30101)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--seed-worker":
        _run_seed_subprocess()
    else:
        unittest.main(verbosity=2)
