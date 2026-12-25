"""In-process ModelRunner attach probe for real KA/KM hits and ACLGraph HBM churn.

Run this module inside an initialized Ascend worker, or point ``--harness`` at a
factory that builds the minimal ModelRunner and one eager decode closure in the
current process. There is no cross-process attach and no mock CLI mode: missing
runners, targets, NPU memory accessors, or graph symbols fail with exit code 2.

The harness factory returns a mapping with required ``model_runner``,
``moe_target``, and zero-argument ``decode_replay_fn`` entries. Optional entries
are ``attn_backend``, ``candidate_ka_fn``, ``candidate_km_fn``,
``release_decode_cuda_graph_fn``, and ``drop_elastic_cuda_graph_state_fn``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

if __package__ in (None, ""):
    _REPO_ROOT = str(Path(__file__).resolve().parents[3])
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    from benchmark.npu_ultrafast_bench.frozen_shell.blocks import (
        KAAttentionProxy,
        KMMoEProxy,
    )
    from benchmark.npu_ultrafast_bench.frozen_shell.guards import (
        ACLGraphSwapTransaction,
    )
    from benchmark.npu_ultrafast_bench.frozen_shell.runtime import (
        NPUHardwareRequiredError,
    )
else:
    from ..frozen_shell.blocks import KAAttentionProxy, KMMoEProxy
    from ..frozen_shell.guards import ACLGraphSwapTransaction
    from ..frozen_shell.runtime import NPUHardwareRequiredError


def _default_npu_memory_accessors() -> Tuple[Callable[[], int], Callable[[], Any]]:
    try:
        import torch
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise NPUHardwareRequiredError(
            "The in-process attach probe requires torch, torch_npu, and a live Ascend device. "
            "Run inside the model worker/container; local mock coverage must inject a memory reader in tests."
        ) from exc
    if not callable(torch.npu.memory_reserved) or not callable(torch.npu.synchronize):
        raise NPUHardwareRequiredError(
            "torch.npu must expose memory_reserved() and synchronize(); no host-memory fallback is allowed."
        )
    return lambda: int(torch.npu.memory_reserved()), torch.npu.synchronize


def _proxy_counts(proxy: Any) -> Dict[str, Any]:
    return {
        "total": proxy.call_count,
        "baseline": proxy.baseline_call_count,
        "candidate": proxy.candidate_call_count,
        "active_version": proxy.active_version,
    }


def _read_reserved_bytes(
    reader: Callable[[], int],
    synchronize: Callable[[], Any],
) -> int:
    synchronize()
    value = int(reader())
    if value < 0:
        raise RuntimeError(f"NPU reserved-memory reader returned a negative value: {value}")
    return value


def _run_graph_cycles(
    graph_tx: ACLGraphSwapTransaction,
    *,
    cycles: int,
    read_reserved: Callable[[], int],
) -> Dict[str, Any]:
    records = []
    for index in range(cycles):
        before = read_reserved()
        transaction = graph_tx.execute(
            version=f"attach_probe_cycle_{index}",
            apply_swap_fn=lambda: None,
        )
        after = read_reserved()
        records.append(
            {
                "cycle": index,
                "reserved_before_bytes": before,
                "reserved_after_bytes": after,
                "net_growth_bytes": after - before,
                "net_reclaimed_bytes": before - after,
                "phases_completed": list(transaction.phases_completed),
                "succeeded": transaction.succeeded,
            }
        )
    initial = records[0]["reserved_before_bytes"]
    final = records[-1]["reserved_after_bytes"]
    return {
        "cycles_requested": cycles,
        "cycles_completed": len(records),
        "all_cycles_succeeded": all(r["succeeded"] for r in records),
        "initial_reserved_bytes": initial,
        "final_reserved_bytes": final,
        "net_growth_bytes": final - initial,
        "total_net_reclaimed_bytes": sum(r["net_reclaimed_bytes"] for r in records),
        "max_cycle_growth_bytes": max(r["net_growth_bytes"] for r in records),
        "reservation_bounded_to_initial": final <= initial,
        "records": records,
    }


def run_inprocess_attach(
    *,
    model_runner: Any,
    moe_target: Any,
    decode_replay_fn: Callable[[], Any],
    attn_backend: Optional[Any] = None,
    candidate_ka_fn: Optional[Callable[..., Any]] = None,
    candidate_km_fn: Optional[Callable[..., Any]] = None,
    release_decode_cuda_graph_fn: Optional[Callable[..., Any]] = None,
    drop_elastic_cuda_graph_state_fn: Optional[Callable[..., Any]] = None,
    cuda_graph_bs_decode: Sequence[int] = (1,),
    replay_steps: int = 1,
    cycles: int = 50,
    memory_reserved_fn: Optional[Callable[[], int]] = None,
    synchronize_fn: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Attach proxies, replay eager decode, and execute real graph memory cycles."""
    if model_runner is None:
        raise NPUHardwareRequiredError(
            "No live ModelRunner was supplied; cross-process attach and silent mocks are not supported."
        )
    if moe_target is None:
        raise NPUHardwareRequiredError(
            "A real AscendRunnerCore or FusedMoE moe_target is required for KM hit accounting."
        )
    if not callable(decode_replay_fn):
        raise NPUHardwareRequiredError(
            "decode_replay_fn must be a zero-argument closure that executes one real eager decode step."
        )
    if replay_steps < 1 or cycles < 1:
        raise ValueError("replay_steps and cycles must both be >= 1")

    using_live_npu_reader = memory_reserved_fn is None
    if using_live_npu_reader:
        memory_reader, synchronize = _default_npu_memory_accessors()
    else:
        memory_reader = memory_reserved_fn
        synchronize = synchronize_fn if synchronize_fn is not None else lambda: None

    backend = attn_backend if attn_backend is not None else model_runner.attn_backend
    ka_proxy = KAAttentionProxy(backend)
    km_proxy = KMMoEProxy(moe_target)
    graph_tx = ACLGraphSwapTransaction.from_model_runner(
        model_runner,
        cuda_graph_bs_decode=cuda_graph_bs_decode,
        release_decode_cuda_graph_fn=release_decode_cuda_graph_fn,
        drop_elastic_cuda_graph_state_fn=drop_elastic_cuda_graph_state_fn,
    )

    try:
        ka_proxy.install()
        km_proxy.install()
        if candidate_ka_fn is not None:
            ka_proxy.swap("attach_candidate", candidate_ka_fn)
        if candidate_km_fn is not None:
            km_proxy.swap("attach_candidate", candidate_km_fn)

        for _ in range(replay_steps):
            decode_replay_fn()
        hits_after_replay = {
            "KA": _proxy_counts(ka_proxy),
            "KM": _proxy_counts(km_proxy),
        }
        graph_evidence = _run_graph_cycles(
            graph_tx,
            cycles=cycles,
            read_reserved=lambda: _read_reserved_bytes(memory_reader, synchronize),
        )
        final_hits = {"KA": _proxy_counts(ka_proxy), "KM": _proxy_counts(km_proxy)}
    finally:
        km_proxy.uninstall()
        ka_proxy.uninstall()

    return {
        "mode": "npu" if using_live_npu_reader else "injected_test",
        "evidence_class": "hardware_npu" if using_live_npu_reader else "synthetic_injected",
        "hardware_verified": using_live_npu_reader,
        "approvable": False,
        "replay_steps": replay_steps,
        "proxy_hits_after_replay": hits_after_replay,
        "proxy_hits_final": final_hits,
        "graph_reclaim": graph_evidence,
        "restored_original_hooks": True,
        "limitations": [
            "Reserved-memory before/after values do not by themselves prove fragmentation-free recapture.",
            "Zero proxy hits on graph replay indicate a dead or capture-bypassed hook; they are never synthesized.",
            "Run one probe per rank and quiesce serving traffic before release/drop/recapture.",
        ],
    }


def _load_harness(spec: str) -> Mapping[str, Any]:
    module_name, separator, function_name = spec.rpartition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("--harness must use the form module:function")
    factory = getattr(importlib.import_module(module_name), function_name)
    if not callable(factory):
        raise TypeError(f"Harness factory '{spec}' is not callable")
    harness = factory()
    if not isinstance(harness, Mapping):
        raise TypeError("Harness factory must return a mapping of attach arguments")
    return harness


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attach to a live in-process ModelRunner; no mock or cross-process mode."
    )
    parser.add_argument("--harness", required=True, help="Factory returning attach arguments, as module:function.")
    parser.add_argument("--cycles", type=int, default=50)
    parser.add_argument("--replay-steps", type=int, default=1)
    parser.add_argument("--cuda-graph-bs-decode", type=int, nargs="+", default=[1])
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args(argv)

    try:
        harness = dict(_load_harness(args.harness))
        forbidden = {"memory_reserved_fn", "synchronize_fn"} & harness.keys()
        if forbidden:
            raise ValueError("CLI harnesses cannot inject memory accessors; use the real torch.npu reader")
        summary = run_inprocess_attach(
            **harness,
            cycles=args.cycles,
            replay_steps=args.replay_steps,
            cuda_graph_bs_decode=tuple(args.cuda_graph_bs_decode),
        )
    except Exception as exc:
        code = exc.code if isinstance(exc, NPUHardwareRequiredError) else "ATTACH_DRIVER_ERROR"
        print(json.dumps({"status": "error", "code": code, "error": str(exc)}), file=sys.stderr)
        return 2

    rendered = json.dumps(summary, indent=2)
    if args.output_json:
        output = Path(args.output_json)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
