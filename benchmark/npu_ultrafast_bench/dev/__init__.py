"""Harness-agnostic 4-piece CLI toolkit for NPU Ultrafast-Bench acceleration.

1. ``resident_ab``: Weight-resident ABBA interleaved A/B benchmark CLI.
2. ``tiered_gate``: 4-tier early-stop qualification gate CLI.
3. ``npu_queue``: Cross-platform file-locked async NPU job queue CLI.
4. ``msprof_sol``: ``msprof`` ``op_summary.csv`` parser & Atlas 800T A3 16-Die SOL analyzer CLI.
"""

__all__ = [
    "msprof_sol",
    "npu_queue",
    "resident_ab",
    "tiered_gate",
]
