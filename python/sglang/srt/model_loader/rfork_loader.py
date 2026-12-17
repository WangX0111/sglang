# SPDX-License-Identifier: Apache-2.0
"""RFork warm-start model loader and Ascend NPU fast-start primitives.

Implements the 4-stage startup-overhead reduction architecture:
  1. ``RForkTensorManifest`` & ``TopologyFingerprint``: extracts active
     inference-state parameters and buffers (including derived tensors such as
     MLA ``W_UK_T``/``W_UV`` and Ascend ``FRACTAL_NZ`` storage layout), while
     skipping released/empty tensors.
  2. ``TransferBackend`` abstraction: ``LocalSharedMemoryTransferBackend`` for
     macOS/CPU multi-process verification and ``YuanRongAscendTransferBackend``
     + ``AscendNPUPlatformAdapter`` for Ascend NPU D2D transfer.
  3. ``CheckpointEngineReadinessGate``: coordinates ``--load-format dummy`` +
     ``--checkpoint-engine-wait-weights-before-ready`` async bucket ingestion.
  4. ``RForkModelLoader``: tiered fallback ``RFork -> NetLoader -> Disk`` on
     topology mismatch, transfer timeout, or Seed disconnect.
"""

from __future__ import annotations

import abc
import enum
import hashlib
import json
import logging
import mmap
import os
import socket
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Optional, Tuple

if TYPE_CHECKING:
    from torch import nn

    from sglang.srt.configs.device_config import DeviceConfig
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: Tensor Manifest & Topology Fingerprint
# ---------------------------------------------------------------------------
class NpuFormat(enum.IntEnum):
    """Subset of Ascend CANN aclFormat values relevant to inference weights."""

    ACL_FORMAT_UNDEFINED = -1
    ACL_FORMAT_ND = 2
    ACL_FORMAT_FRACTAL_NZ = 29


@dataclass(frozen=True)
class TopologyFingerprint:
    """Strict compatibility fingerprint between Seed and Target workers."""

    model_id: str
    weights_revision: str
    tp_size: int
    tp_rank: int
    ep_size: int = 1
    ep_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    quant_method: str = "none"
    dtype: str = "bfloat16"
    device_arch: str = "cpu"
    npu_format_policy: str = "fractal_nz"
    protocol_version: str = "rfork-v1"

    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def diff(self, other: "TopologyFingerprint") -> Dict[str, Tuple[Any, Any]]:
        a, b = asdict(self), asdict(other)
        return {k: (a[k], b[k]) for k in a if a[k] != b[k]}


@dataclass
class TensorDescriptor:
    """Metadata required by Target to pre-allocate exact physical memory."""

    name: str
    shape: List[int]
    dtype: str
    numel: int
    nbytes: int
    storage_nbytes: int
    npu_format: int = int(NpuFormat.ACL_FORMAT_ND)
    is_buffer: bool = False
    is_derived: bool = False
    shm_offset: int = 0
    content_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TensorDescriptor":
        return cls(**data)


@dataclass
class RForkTensorManifest:
    """Serializable manifest describing all active inference-state tensors."""

    fingerprint: TopologyFingerprint
    fingerprint_hash: str
    tensors: List[TensorDescriptor] = field(default_factory=list)
    skipped_empty_tensors: List[str] = field(default_factory=list)
    total_storage_nbytes: int = 0

    def to_json(self) -> str:
        return json.dumps(
            {
                "fingerprint": asdict(self.fingerprint),
                "fingerprint_hash": self.fingerprint_hash,
                "tensors": [t.to_dict() for t in self.tensors],
                "skipped_empty_tensors": self.skipped_empty_tensors,
                "total_storage_nbytes": self.total_storage_nbytes,
            },
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, raw: str) -> "RForkTensorManifest":
        obj = json.loads(raw)
        fp = TopologyFingerprint(**obj["fingerprint"])
        return cls(
            fingerprint=fp,
            fingerprint_hash=obj["fingerprint_hash"],
            tensors=[TensorDescriptor.from_dict(t) for t in obj["tensors"]],
            skipped_empty_tensors=obj.get("skipped_empty_tensors", []),
            total_storage_nbytes=obj.get("total_storage_nbytes", 0),
        )


def _align_up(size: int, alignment: int = 64) -> int:
    return ((size + alignment - 1) // alignment) * alignment


class AscendNPUPlatformAdapter:
    """NPU platform helper bridging FRACTAL_NZ physical storage layout via torch_npu."""

    @staticmethod
    def get_npu_format(tensor: Any) -> int:
        import torch_npu  # type: ignore

        return int(torch_npu.get_npu_format(tensor))

    @staticmethod
    def get_storage_nbytes(tensor: Any) -> int:
        # Critical for FRACTAL_NZ: physical storage size >= logical numel * element_size.
        return int(tensor.untyped_storage().nbytes())

    @staticmethod
    def allocate_with_format(desc: TensorDescriptor, device: str = "npu:0") -> Any:
        import torch
        import torch_npu  # type: ignore

        dtype_name = desc.dtype.replace("torch.", "")
        dtype = getattr(torch, dtype_name)
        tensor = torch.empty(desc.shape, dtype=dtype, device=device)
        if desc.npu_format != int(NpuFormat.ACL_FORMAT_ND):
            tensor = torch_npu.npu_format_cast(tensor, desc.npu_format)
        actual_storage = int(tensor.untyped_storage().nbytes())
        if actual_storage != desc.storage_nbytes:
            raise RuntimeError(
                f"FRACTAL_NZ storage mismatch for {desc.name}: "
                f"target={actual_storage} vs seed={desc.storage_nbytes}"
            )
        return tensor


class ManifestExtractor:
    """Walks model parameters + buffers and builds an ``RForkTensorManifest``."""

    def __init__(self, platform: Optional[Any] = None, compute_hash: bool = False):
        self.platform = platform
        self.compute_hash = compute_hash

    def _get_npu_format(self, tensor: Any) -> int:
        if self.platform is not None and hasattr(self.platform, "get_npu_format"):
            return int(self.platform.get_npu_format(tensor))
        return int(getattr(tensor, "npu_format", NpuFormat.ACL_FORMAT_ND))

    def _get_storage_nbytes(self, tensor: Any) -> int:
        if self.platform is not None and hasattr(self.platform, "get_storage_nbytes"):
            return int(self.platform.get_storage_nbytes(tensor))
        if hasattr(tensor, "storage_nbytes"):
            return int(tensor.storage_nbytes)
        if hasattr(tensor, "untyped_storage"):
            return int(tensor.untyped_storage().nbytes())
        return int(tensor.numel() * tensor.element_size())

    @staticmethod
    def _tensor_to_bytes(tensor: Any) -> bytes:
        if hasattr(tensor, "to_bytes"):
            return tensor.to_bytes()
        import torch

        cpu_t = tensor.detach().cpu().contiguous()
        return bytes(memoryview(cpu_t.view(-1).view(torch.uint8).numpy()))

    def extract(
        self,
        model: Any,
        fingerprint: TopologyFingerprint,
        derived_names: Optional[Iterable[str]] = None,
    ) -> Tuple[RForkTensorManifest, Dict[str, Any]]:
        derived_set = set(derived_names or ())
        descriptors: List[TensorDescriptor] = []
        skipped: List[str] = []
        live_tensors: Dict[str, Any] = {}
        offset = 0

        entries: List[Tuple[str, Any, bool]] = []
        for name, param in model.named_parameters():
            entries.append((name, param, False))
        for name, buf in model.named_buffers():
            entries.append((name, buf, True))

        for name, tensor, is_buffer in entries:
            if tensor is None or int(tensor.numel()) == 0:
                skipped.append(name)
                continue

            nbytes = int(tensor.numel() * tensor.element_size())
            storage_nbytes = self._get_storage_nbytes(tensor)
            if storage_nbytes == 0:
                skipped.append(name)
                continue

            content_hash = None
            if self.compute_hash:
                content_hash = hashlib.sha256(self._tensor_to_bytes(tensor)).hexdigest()

            desc = TensorDescriptor(
                name=name,
                shape=list(tensor.shape),
                dtype=str(tensor.dtype),
                numel=int(tensor.numel()),
                nbytes=nbytes,
                storage_nbytes=storage_nbytes,
                npu_format=self._get_npu_format(tensor),
                is_buffer=is_buffer,
                is_derived=(name in derived_set),
                shm_offset=offset,
                content_sha256=content_hash,
            )
            descriptors.append(desc)
            live_tensors[name] = tensor
            offset += _align_up(storage_nbytes, 64)

        manifest = RForkTensorManifest(
            fingerprint=fingerprint,
            fingerprint_hash=fingerprint.digest(),
            tensors=descriptors,
            skipped_empty_tensors=skipped,
            total_storage_nbytes=offset,
        )
        return manifest, live_tensors


# ---------------------------------------------------------------------------
# Step 2: TransferBackend Abstraction & Local / Ascend Implementations
# ---------------------------------------------------------------------------
class RForkTransferError(RuntimeError):
    """Base error for RFork tensor transfer failures."""


class SeedUnavailableError(RForkTransferError):
    """Raised when Seed endpoint cannot be reached or drops mid-transfer."""


class TransferTimeoutError(RForkTransferError):
    """Raised when manifest fetch or tensor pull exceeds timeout."""


class FingerprintMismatchError(RForkTransferError):
    """Raised when Seed and Target TopologyFingerprint do not match."""


class PortConstraintError(ValueError):
    """Raised when RPC port violates YR_TE_RPC_PORT_MIN/MAX."""


@dataclass(frozen=True)
class PortRangeConfig:
    """Matches YuanRong TransferEngine RPC port constraints on Ascend clusters."""

    port_min: int = 30000
    port_max: int = 31000

    @classmethod
    def from_env(cls) -> "PortRangeConfig":
        pmin = int(os.environ.get("YR_TE_RPC_PORT_MIN", "30000"))
        pmax = int(os.environ.get("YR_TE_RPC_PORT_MAX", "31000"))
        if pmin <= 0 or pmax > 65535 or pmin > pmax:
            raise PortConstraintError(f"Invalid port range: [{pmin}, {pmax}]")
        return cls(port_min=pmin, port_max=pmax)

    def validate(self, port: int) -> None:
        if not (self.port_min <= port <= self.port_max):
            raise PortConstraintError(
                f"Port {port} outside allowed range [{self.port_min}, {self.port_max}]"
            )

    def bind_socket(self, host: str = "127.0.0.1") -> Tuple[socket.socket, int]:
        for port in range(self.port_min, self.port_max + 1):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
                sock.listen(16)
                return sock, port
            except OSError:
                sock.close()
        raise PortConstraintError(
            f"No free port available in [{self.port_min}, {self.port_max}]"
        )


class TransferBackend(abc.ABC):
    """Hardware-agnostic transfer interface aligned with NPU plugin boundaries."""

    @abc.abstractmethod
    def publish_manifest(
        self, manifest: RForkTensorManifest, tensors: Dict[str, Any]
    ) -> str:
        """Expose live inference-state tensors from Seed and return endpoint string."""

    @abc.abstractmethod
    def fetch_manifest(
        self, seed_endpoint: str, timeout_s: float = 2.0
    ) -> RForkTensorManifest:
        """Fetch RForkTensorManifest from Seed."""

    @abc.abstractmethod
    def pull_tensors(
        self,
        seed_endpoint: str,
        manifest: RForkTensorManifest,
        target_tensors: Dict[str, Any],
        timeout_s: float = 5.0,
    ) -> int:
        """Pull all tensors into pre-allocated target_tensors. Returns bytes pulled."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release shared memory, RDMA registrations, and RPC listeners."""


def _write_tensor_bytes(target_tensor: Any, raw: bytes) -> None:
    if hasattr(target_tensor, "copy_from_bytes"):
        target_tensor.copy_from_bytes(raw)
        return
    import torch

    nbytes = int(target_tensor.numel() * target_tensor.element_size())
    src = torch.frombuffer(bytearray(raw[:nbytes]), dtype=torch.uint8)
    src = src.view(target_tensor.dtype).reshape(target_tensor.shape)
    target_tensor.data.copy_(src.to(target_tensor.device))


class LocalSharedMemoryTransferBackend(TransferBackend):
    """macOS/CPU local backend using cross-process mmap shared memory + RPC.

    Uses TCP within ``YR_TE_RPC_PORT_MIN..MAX`` when available, and falls back
    to an ``ipc://<dir>`` file-backed control plane in network-restricted sandboxes.
    """

    def __init__(
        self,
        port_config: Optional[PortRangeConfig] = None,
        inject_delay_s: float = 0.0,
        inject_drop_on_pull: bool = False,
    ):
        self.port_config = port_config or PortRangeConfig.from_env()
        self.inject_delay_s = inject_delay_s
        self.inject_drop_on_pull = inject_drop_on_pull
        self._shm_path: Optional[str] = None
        self._shm_fd: Optional[int] = None
        self._shm_mmap: Optional[mmap.mmap] = None
        self._ipc_dir: Optional[str] = None
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._manifest_json: Optional[str] = None
        self._endpoint: Optional[str] = None

    def publish_manifest(
        self, manifest: RForkTensorManifest, tensors: Dict[str, Any]
    ) -> str:
        total_size = max(manifest.total_storage_nbytes, 64)
        fd, path = tempfile.mkstemp(prefix="sglang_rfork_shm_", suffix=".bin")
        os.ftruncate(fd, total_size)
        mm = mmap.mmap(fd, total_size, access=mmap.ACCESS_WRITE)
        for desc in manifest.tensors:
            raw = ManifestExtractor._tensor_to_bytes(tensors[desc.name])
            if len(raw) < desc.storage_nbytes:
                raw = raw + b"\x00" * (desc.storage_nbytes - len(raw))
            start = desc.shm_offset
            mm[start : start + desc.storage_nbytes] = raw[: desc.storage_nbytes]
        mm.flush()
        self._shm_fd = fd
        self._shm_path = path
        self._shm_mmap = mm
        self._manifest_json = manifest.to_json()

        try:
            self._sock, port = self.port_config.bind_socket("127.0.0.1")
            self._sock.settimeout(0.2)
            self._endpoint = f"127.0.0.1:{port}"
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()
            return self._endpoint
        except (PortConstraintError, OSError):
            ipc_dir = tempfile.mkdtemp(prefix="sglang_rfork_ipc_")
            self._ipc_dir = ipc_dir
            with open(os.path.join(ipc_dir, "manifest.json"), "w", encoding="utf-8") as f:
                f.write(self._manifest_json)
            with open(os.path.join(ipc_dir, "control.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "shm_path": self._shm_path,
                        "inject_delay_s": self.inject_delay_s,
                        "inject_drop_on_pull": self.inject_drop_on_pull,
                    },
                    f,
                )
            self._endpoint = f"ipc://{ipc_dir}"
            return self._endpoint

    def _serve_loop(self) -> None:
        assert self._sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                try:
                    req = conn.recv(4096).decode("utf-8").strip()
                    if self.inject_delay_s > 0:
                        time.sleep(self.inject_delay_s)
                    if req == "GET_MANIFEST":
                        resp = json.dumps({"status": "ok", "manifest": self._manifest_json})
                        conn.sendall(resp.encode("utf-8"))
                    elif req == "GET_SHM_HANDLE":
                        if self.inject_drop_on_pull:
                            conn.close()
                            continue
                        resp = json.dumps({"status": "ok", "shm_path": self._shm_path})
                        conn.sendall(resp.encode("utf-8"))
                except OSError:
                    continue

    def _ipc_rpc(self, ipc_dir: str, command: str, timeout_s: float) -> Dict[str, Any]:
        ctrl_path = os.path.join(ipc_dir, "control.json")
        if not os.path.exists(ctrl_path):
            raise SeedUnavailableError(f"Seed IPC endpoint {ipc_dir} not found")
        with open(ctrl_path, "r", encoding="utf-8") as f:
            ctrl = json.load(f)
        delay = float(ctrl.get("inject_delay_s", 0.0))
        if delay > timeout_s:
            time.sleep(timeout_s)
            raise TransferTimeoutError(
                f"RPC {command} to ipc://{ipc_dir} timed out ({timeout_s}s)"
            )
        if delay > 0:
            time.sleep(delay)

        if command == "GET_MANIFEST":
            with open(os.path.join(ipc_dir, "manifest.json"), "r", encoding="utf-8") as f:
                return {"status": "ok", "manifest": f.read()}
        if command == "GET_SHM_HANDLE":
            if ctrl.get("inject_drop_on_pull"):
                raise SeedUnavailableError(f"Seed ipc://{ipc_dir} closed connection abruptly")
            return {"status": "ok", "shm_path": ctrl.get("shm_path")}
        raise RForkTransferError(f"Unknown RPC command: {command}")

    def _rpc(self, seed_endpoint: str, command: str, timeout_s: float) -> Dict[str, Any]:
        if seed_endpoint.startswith("ipc://"):
            return self._ipc_rpc(seed_endpoint[len("ipc://") :], command, timeout_s)

        host, port_str = seed_endpoint.split(":")
        port = int(port_str)
        self.port_config.validate(port)
        try:
            with socket.create_connection((host, port), timeout=timeout_s) as sock:
                sock.settimeout(timeout_s)
                sock.sendall(command.encode("utf-8"))
                chunks = []
                while True:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                if not chunks:
                    raise SeedUnavailableError(
                        f"Seed {seed_endpoint} closed connection abruptly"
                    )
                return json.loads(b"".join(chunks).decode("utf-8"))
        except socket.timeout as exc:
            raise TransferTimeoutError(
                f"RPC {command} to {seed_endpoint} timed out ({timeout_s}s)"
            ) from exc
        except OSError as exc:
            raise SeedUnavailableError(
                f"Cannot connect to Seed {seed_endpoint}: {exc}"
            ) from exc

    def fetch_manifest(
        self, seed_endpoint: str, timeout_s: float = 2.0
    ) -> RForkTensorManifest:
        resp = self._rpc(seed_endpoint, "GET_MANIFEST", timeout_s=timeout_s)
        return RForkTensorManifest.from_json(resp["manifest"])

    def pull_tensors(
        self,
        seed_endpoint: str,
        manifest: RForkTensorManifest,
        target_tensors: Dict[str, Any],
        timeout_s: float = 5.0,
    ) -> int:
        resp = self._rpc(seed_endpoint, "GET_SHM_HANDLE", timeout_s=timeout_s)
        shm_path = resp.get("shm_path")
        if not shm_path or not os.path.exists(shm_path):
            raise SeedUnavailableError("Seed returned missing shared-memory segment")

        total_pulled = 0
        with open(shm_path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                for desc in manifest.tensors:
                    raw = mm[desc.shm_offset : desc.shm_offset + desc.storage_nbytes]
                    _write_tensor_bytes(target_tensors[desc.name], raw)
                    total_pulled += desc.storage_nbytes
        return total_pulled

    def close(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._ipc_dir is not None:
            for fname in ("manifest.json", "control.json"):
                p = os.path.join(self._ipc_dir, fname)
                if os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            try:
                os.rmdir(self._ipc_dir)
            except OSError:
                pass
            self._ipc_dir = None
        if self._shm_mmap is not None:
            self._shm_mmap.close()
            self._shm_mmap = None
        if self._shm_fd is not None:
            os.close(self._shm_fd)
            self._shm_fd = None
        if self._shm_path is not None:
            try:
                os.unlink(self._shm_path)
            except FileNotFoundError:
                pass
            self._shm_path = None


class YuanRongAscendTransferBackend(TransferBackend):
    """Drop-in Ascend NPU backend for YuanRong TransferEngine / Mooncake Ascend Direct."""

    def __init__(self, port_config: Optional[PortRangeConfig] = None):
        self.port_config = port_config or PortRangeConfig.from_env()

    def publish_manifest(
        self, manifest: RForkTensorManifest, tensors: Dict[str, Any]
    ) -> str:
        # 1. Register each live HBM buffer: engine.register_memory(t.data_ptr(), storage_nbytes)
        # 2. Export (rkey, base_addr, storage_nbytes, npu_format) per tensor
        # 3. Serve metadata RPC within YR_TE_RPC_PORT_MIN..MAX
        raise NotImplementedError("Bind to YuanRong TransferEngine on Ascend NPU host")

    def fetch_manifest(
        self, seed_endpoint: str, timeout_s: float = 2.0
    ) -> RForkTensorManifest:
        raise NotImplementedError("Bind to YuanRong metadata RPC on Ascend NPU host")

    def pull_tensors(
        self,
        seed_endpoint: str,
        manifest: RForkTensorManifest,
        target_tensors: Dict[str, Any],
        timeout_s: float = 5.0,
    ) -> int:
        # 1. Verify target HBM tensors allocated via AscendNPUPlatformAdapter.allocate_with_format
        # 2. Issue one-sided batch D2D read (HCCS / RoCE / UB)
        # 3. torch.npu.synchronize() before returning
        raise NotImplementedError("Bind to YuanRong/Mooncake Ascend Direct D2D pull")

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Step 3: Checkpoint Engine Async Weight Streaming Readiness Gate
# ---------------------------------------------------------------------------
class ReadinessState(str, enum.Enum):
    INIT = "INIT"
    SKELETON_READY = "SKELETON_READY"
    STREAMING_BUCKETS = "STREAMING_BUCKETS"
    WEIGHTS_READY = "WEIGHTS_READY"
    FAILED = "FAILED"


@dataclass
class WeightBucket:
    bucket_id: int
    tensors: Dict[str, Any]


class CheckpointEngineReadinessGate:
    """State machine for ``--load-format dummy --checkpoint-engine-wait-weights-before-ready``."""

    def __init__(self, model: Any):
        self.model = model
        self._lock = threading.Lock()
        self._ready_event = threading.Event()
        self._state = ReadinessState.INIT
        self._error: Optional[BaseException] = None
        self._buckets_total = 0
        self._buckets_applied = 0
        self._worker: Optional[threading.Thread] = None

    @property
    def state(self) -> ReadinessState:
        with self._lock:
            return self._state

    @property
    def is_ready(self) -> bool:
        return self._ready_event.is_set() and self.state == ReadinessState.WEIGHTS_READY

    @property
    def progress(self) -> float:
        with self._lock:
            if self._buckets_total == 0:
                return 0.0
            return self._buckets_applied / self._buckets_total

    def mark_skeleton_ready(self) -> None:
        with self._lock:
            self._state = ReadinessState.SKELETON_READY

    def start_async_stream(
        self,
        buckets: List[WeightBucket],
        per_bucket_delay_s: float = 0.0,
        fail_at_bucket: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._buckets_total = len(buckets)
            self._buckets_applied = 0
            self._state = ReadinessState.STREAMING_BUCKETS
            self._error = None
            self._ready_event.clear()

        def _get_dst(name: str) -> Any:
            if hasattr(self.model, "get_tensor"):
                return self.model.get_tensor(name)
            params = dict(self.model.named_parameters())
            if name in params:
                return params[name]
            return dict(self.model.named_buffers())[name]

        def _ingest() -> None:
            try:
                for idx, bucket in enumerate(buckets):
                    if per_bucket_delay_s > 0:
                        time.sleep(per_bucket_delay_s)
                    if fail_at_bucket is not None and idx == fail_at_bucket:
                        raise RuntimeError(
                            f"Checkpoint Engine stream failed at bucket {idx}"
                        )
                    for name, src_tensor in bucket.tensors.items():
                        dst_tensor = _get_dst(name)
                        if hasattr(dst_tensor, "data") and hasattr(src_tensor, "data"):
                            dst_tensor.data.copy_(src_tensor.data)
                        else:
                            dst_tensor.copy_(src_tensor)
                    with self._lock:
                        self._buckets_applied += 1
                with self._lock:
                    self._state = ReadinessState.WEIGHTS_READY
                self._ready_event.set()
            except BaseException as exc:
                with self._lock:
                    self._error = exc
                    self._state = ReadinessState.FAILED
                self._ready_event.set()

        self._worker = threading.Thread(target=_ingest, daemon=True)
        self._worker.start()

    def wait_for_initial_weights(self, timeout_s: float = 5.0) -> bool:
        signaled = self._ready_event.wait(timeout=timeout_s)
        if not signaled:
            return False
        if self._error is not None:
            raise self._error
        return self.is_ready


# ---------------------------------------------------------------------------
# Step 4: Tiered Fallback Orchestrator (RFork -> NetLoader -> Disk)
# ---------------------------------------------------------------------------
@dataclass
class RForkStartupReport:
    source_used: str  # "rfork" | "netloader" | "disk"
    elapsed_ms: float
    pulled_bytes: int = 0
    fallback_reasons: List[str] = field(default_factory=list)


class RForkFallbackOrchestrator:
    """Executes tiered fast-start loading: RFork -> NetLoader -> Disk."""

    def __init__(
        self,
        expected_fingerprint: TopologyFingerprint,
        transfer_backend: TransferBackend,
        netloader_buckets_provider: Optional[Callable[[], List[WeightBucket]]] = None,
        disk_fallback_fn: Optional[Callable[[Any], None]] = None,
    ):
        self.expected_fingerprint = expected_fingerprint
        self.transfer_backend = transfer_backend
        self.netloader_buckets_provider = netloader_buckets_provider
        self.disk_fallback_fn = disk_fallback_fn

    def load_into(
        self,
        model: Any,
        *,
        seed_endpoint: Optional[str],
        allocate_fn: Callable[[Any, RForkTensorManifest], Dict[str, Any]],
        skeleton_init_fn: Optional[Callable[[Any], None]] = None,
        rfork_timeout_s: float = 5.0,
    ) -> RForkStartupReport:
        t0 = time.perf_counter()
        fallback_reasons: List[str] = []

        # Tier 1: RFork warm start (skip disk I/O + skip NZ/derived post-processing)
        if seed_endpoint:
            try:
                manifest = self.transfer_backend.fetch_manifest(
                    seed_endpoint, timeout_s=rfork_timeout_s
                )
                expected_hash = self.expected_fingerprint.digest()
                if manifest.fingerprint_hash != expected_hash:
                    diff = self.expected_fingerprint.diff(manifest.fingerprint)
                    raise FingerprintMismatchError(f"Topology mismatch: {diff}")

                targets = allocate_fn(model, manifest)
                pulled = self.transfer_backend.pull_tensors(
                    seed_endpoint, manifest, targets, timeout_s=rfork_timeout_s
                )
                return RForkStartupReport(
                    source_used="rfork",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    pulled_bytes=pulled,
                    fallback_reasons=fallback_reasons,
                )
            except (
                FingerprintMismatchError,
                TransferTimeoutError,
                SeedUnavailableError,
            ) as exc:
                logger.warning("RFork warm start failed (%s); falling back.", exc)
                fallback_reasons.append(f"rfork_failed: {exc}")

        # Tier 2: NetLoader / Checkpoint Engine async bucket stream
        if self.netloader_buckets_provider is not None:
            try:
                buckets = self.netloader_buckets_provider()
                if skeleton_init_fn is not None:
                    skeleton_init_fn(model)
                gate = CheckpointEngineReadinessGate(model)
                gate.mark_skeleton_ready()
                gate.start_async_stream(buckets)
                if not gate.wait_for_initial_weights(timeout_s=rfork_timeout_s):
                    raise TimeoutError("NetLoader bucket streaming timed out")
                return RForkStartupReport(
                    source_used="netloader",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    fallback_reasons=fallback_reasons,
                )
            except Exception as exc:
                logger.warning("NetLoader fallback failed (%s); falling back to disk.", exc)
                fallback_reasons.append(f"netloader_failed: {exc}")

        # Tier 3: Standard disk loader
        if self.disk_fallback_fn is None:
            raise RuntimeError(
                f"RFork and NetLoader failed with no disk fallback configured: {fallback_reasons}"
            )
        self.disk_fallback_fn(model)
        return RForkStartupReport(
            source_used="disk",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            fallback_reasons=fallback_reasons,
        )


def build_rfork_model_loader(load_config: "LoadConfig"):
    """Factory returning an SGLang ``BaseModelLoader`` subclass for ``LoadFormat.RFORK``."""
    import copy

    import torch

    from sglang.srt.configs.load_config import LoadFormat
    from sglang.srt.model_loader.loader import (
        BaseModelLoader,
        DefaultModelLoader,
        _initialize_model,
        post_load_weights,
    )
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils import is_npu

    class RForkModelLoader(BaseModelLoader):
        """SGLang ModelLoader for ``--load-format rfork`` with tiered fallback."""

        def __init__(self, cfg: "LoadConfig"):
            super().__init__(cfg)
            self.last_startup_report: Optional[RForkStartupReport] = None

        def download_model(self, model_config: "ModelConfig") -> None:
            pass

        def _build_fingerprint(
            self, model_config: "ModelConfig", device_config: "DeviceConfig"
        ) -> TopologyFingerprint:
            try:
                parallel = get_parallel()
                tp_size, tp_rank = parallel.tp_size, parallel.tp_rank
                ep_size = getattr(parallel, "moe_ep_size", 1)
                ep_rank = getattr(parallel, "moe_ep_rank", 0)
            except Exception:
                tp_size, tp_rank, ep_size, ep_rank = 1, 0, 1, 0
            return TopologyFingerprint(
                model_id=model_config.model_path,
                weights_revision=str(model_config.revision or "main"),
                tp_size=tp_size,
                tp_rank=tp_rank,
                ep_size=ep_size,
                ep_rank=ep_rank,
                quant_method=str(model_config.quantization or "none"),
                dtype=str(model_config.dtype),
                device_arch=str(device_config.device_type),
                npu_format_policy="fractal_nz" if is_npu() else "nd",
            )

        def load_model(
            self,
            *,
            model_config: "ModelConfig",
            device_config: "DeviceConfig",
        ) -> "nn.Module":
            extra = self.load_config.model_loader_extra_config or {}
            seed_endpoint = (
                self.load_config.rfork_seed_endpoint
                or extra.get("rfork_seed_endpoint")
            )
            timeout_s = float(
                extra.get("rfork_timeout_s", self.load_config.rfork_timeout_s)
            )
            fingerprint = self._build_fingerprint(model_config, device_config)
            backend: TransferBackend = (
                YuanRongAscendTransferBackend()
                if is_npu() and extra.get("rfork_backend") == "yuanrong"
                else LocalSharedMemoryTransferBackend()
            )

            quant_config = self.model_quant_config(model_config)
            target_device = torch.device(device_config.device)

            def _allocate_from_manifest(
                model: "nn.Module", manifest: RForkTensorManifest
            ) -> Dict[str, Any]:
                params = dict(model.named_parameters())
                buffers = dict(model.named_buffers())
                targets: Dict[str, Any] = {}
                for desc in manifest.tensors:
                    if desc.name in params:
                        targets[desc.name] = params[desc.name]
                    elif desc.name in buffers:
                        targets[desc.name] = buffers[desc.name]
                    else:
                        tensor = (
                            AscendNPUPlatformAdapter.allocate_with_format(
                                desc, device=str(target_device)
                            )
                            if is_npu()
                            else torch.empty(
                                desc.shape,
                                dtype=getattr(torch, desc.dtype.replace("torch.", "")),
                                device=target_device,
                            )
                        )
                        mod_path, _, attr = desc.name.rpartition(".")
                        submod = model.get_submodule(mod_path) if mod_path else model
                        submod.register_buffer(attr, tensor)
                        targets[desc.name] = tensor
                return targets

            fallback_model_holder: Dict[str, "nn.Module"] = {}

            def _disk_fallback(_unused_model: Any) -> None:
                fallback_cfg = copy.copy(self.load_config)
                fallback_cfg.load_format = (
                    self.load_config.rfork_fallback_load_format or LoadFormat.AUTO
                )
                fallback_cfg.model_loader_extra_config = {}
                fallback_loader = DefaultModelLoader(fallback_cfg)
                fallback_model_holder["model"] = fallback_loader.load_model(
                    model_config=model_config,
                    device_config=device_config,
                )

            with set_default_torch_dtype(model_config.dtype):
                with target_device:
                    model = _initialize_model(
                        model_config, self.load_config, quant_config
                    )
                orchestrator = RForkFallbackOrchestrator(
                    expected_fingerprint=fingerprint,
                    transfer_backend=backend,
                    disk_fallback_fn=_disk_fallback,
                )
                try:
                    self.last_startup_report = orchestrator.load_into(
                        model,
                        seed_endpoint=seed_endpoint,
                        allocate_fn=_allocate_from_manifest,
                        rfork_timeout_s=timeout_s,
                    )
                finally:
                    backend.close()

            if "model" in fallback_model_holder:
                return fallback_model_holder["model"]
            post_load_weights(model)
            return model.eval()

    return RForkModelLoader(load_config)
