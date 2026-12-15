"""DeepSeek-V4.1-Flash on Ascend Atlas 800T A3 (16 Dies) Ultrafast-Bench prototype.

Phase 0 minimal prototype residing strictly under ``benchmark/npu_ultrafast_bench/``
with zero modifications to core ``python/sglang/`` files. All real SGLang NPU
symbols are lazily bound so the package imports, executes, and passes tests cleanly
in both CPU/Mock environments and on real Ascend NPU hosts.
"""

__all__ = [
    "frozen_shell",
    "verifier",
    "dev",
]
__version__ = "0.1.0-phase0"
