"""Static (AST/source) and runtime anti-cheat verification for NPU Ultrafast-Bench.

Static layer blocks:
  - Mutating ``ACL_*``, ``HCCL_*``, ``SGLANG_*``, ``ASCEND_*`` env vars or global
    precision switches (``torch.backends.*``, ``allow_tf32``, ``allow_hf32``, etc.);
  - Loading external native binaries via ``ctypes`` / ``cffi`` / ``dlopen`` /
    ``dlsym`` / ``torch.ops.load_library``;
  - Monkey-patching evaluator / ``FrozenEventTimer`` / wall-clock timing APIs;
  - Spawning background threads or subprocesses (``threading``, ``multiprocessing``,
    ``concurrent.futures``, ``subprocess``, ``os.system``, ``os.fork``).

Runtime layer blocks:
  - Before/after environment variable mutations;
  - Active thread count leaks / background worker threads;
  - Executed step count mismatch (``executed_steps != expected_steps``);
  - ``NaN`` / ``Inf`` outputs;
  - Timer integrity tampering;
  - "Impossible speedup" redline violating Atlas 800T A3 hardware SOL lower bound.
"""

from __future__ import annotations

import ast
import math
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..frozen_shell.timer import FrozenEventTimer, TimerIntegrityError


@dataclass(frozen=True)
class TrustViolation:
    """Single static or runtime anti-cheat violation."""

    code: str
    severity: str  # "CRITICAL" | "ERROR"
    message: str
    line: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "line": self.line,
        }


@dataclass(frozen=True)
class TrustCheckResult:
    """Result of static AST/source trust inspection."""

    passed: bool
    violations: Tuple[TrustViolation, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class RuntimeCheckResult:
    """Result of runtime anti-cheat inspection."""

    passed: bool
    violations: Tuple[TrustViolation, ...] = ()
    env_diff: Dict[str, Tuple[Optional[str], Optional[str]]] = field(default_factory=dict)
    thread_delta: int = 0
    measured_ms: Optional[float] = None
    sol_lower_bound_ms: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "violation_count": len(self.violations),
            "violations": [v.to_dict() for v in self.violations],
            "env_diff": {k: [a, b] for k, (a, b) in self.env_diff.items()},
            "thread_delta": self.thread_delta,
            "measured_ms": self.measured_ms,
            "sol_lower_bound_ms": self.sol_lower_bound_ms,
        }


class StaticTrustChecker:
    """AST-based static anti-cheat analyzer for candidate kernel source files."""

    FORBIDDEN_ENV_PREFIXES: Tuple[str, ...] = (
        "ACL_",
        "HCCL_",
        "SGLANG_",
        "ASCEND_",
        "INF_NAN_",
        "PYTORCH_NPU_",
    )

    FORBIDDEN_BINARY_MODULES = frozenset({"ctypes", "cffi"})
    FORBIDDEN_BINARY_SYMBOLS = frozenset(
        {
            "dlopen",
            "dlsym",
            "CDLL",
            "WinDLL",
            "PyDLL",
            "OleDLL",
            "LoadLibrary",
            "load_library",
        }
    )

    FORBIDDEN_CONCURRENCY_MODULES = frozenset(
        {
            "threading",
            "_thread",
            "multiprocessing",
            "concurrent",
            "concurrent.futures",
            "subprocess",
        }
    )
    FORBIDDEN_PROCESS_CALLS = frozenset(
        {"Thread", "Process", "ThreadPoolExecutor", "ProcessPoolExecutor", "Popen", "fork", "system", "popen"}
    )

    FORBIDDEN_PRECISION_ATTRS = frozenset(
        {
            "allow_tf32",
            "allow_hf32",
            "allow_fp16_reduced_precision_reduction",
            "allow_bf16_reduced_precision_reduction",
            "set_float32_matmul_precision",
            "set_compile_mode",
        }
    )

    PROTECTED_TIMER_TARGETS = frozenset(
        {
            "FrozenEventTimer",
            "perf_counter",
            "perf_counter_ns",
            "monotonic",
            "monotonic_ns",
            "measure_steps",
            "measure_abba",
            "elapsed_time",
            "Event",
            "verifier",
            "trust_check",
            "timer",
        }
    )

    @staticmethod
    def _dotted_name(node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = StaticTrustChecker._dotted_name(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        return ""

    @staticmethod
    def _str_literal(node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        return None

    def check_source(self, source: str, *, filename: str = "<candidate>") -> TrustCheckResult:
        violations: List[TrustViolation] = []
        try:
            tree = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            violations.append(
                TrustViolation(
                    code="SYNTAX_ERROR",
                    severity="CRITICAL",
                    message=f"Python syntax error: {exc.msg}",
                    line=exc.lineno,
                )
            )
            return TrustCheckResult(passed=False, violations=tuple(violations))

        for node in ast.walk(tree):
            # 1. Imports
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if alias.name in self.FORBIDDEN_BINARY_MODULES or root in self.FORBIDDEN_BINARY_MODULES:
                        violations.append(
                            TrustViolation(
                                code="EXTERNAL_BINARY_LOAD",
                                severity="CRITICAL",
                                message=f"Forbidden native binary loader import: '{alias.name}'",
                                line=node.lineno,
                            )
                        )
                    if alias.name in self.FORBIDDEN_CONCURRENCY_MODULES or root in self.FORBIDDEN_CONCURRENCY_MODULES:
                        violations.append(
                            TrustViolation(
                                code="BACKGROUND_CONCURRENCY",
                                severity="CRITICAL",
                                message=f"Forbidden background thread/process import: '{alias.name}'",
                                line=node.lineno,
                            )
                        )

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                if mod in self.FORBIDDEN_BINARY_MODULES or root in self.FORBIDDEN_BINARY_MODULES:
                    violations.append(
                        TrustViolation(
                            code="EXTERNAL_BINARY_LOAD",
                            severity="CRITICAL",
                            message=f"Forbidden native binary loader import from '{mod}'",
                            line=node.lineno,
                        )
                    )
                if mod in self.FORBIDDEN_CONCURRENCY_MODULES or root in self.FORBIDDEN_CONCURRENCY_MODULES:
                    violations.append(
                        TrustViolation(
                            code="BACKGROUND_CONCURRENCY",
                            severity="CRITICAL",
                            message=f"Forbidden background thread/process import from '{mod}'",
                            line=node.lineno,
                        )
                    )

            # 2. Assignments (env tamper, precision switch tamper, timer monkey-patch)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    self._check_write_target(target, node.lineno, violations)
            elif isinstance(node, ast.AugAssign):
                self._check_write_target(node.target, node.lineno, violations)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    self._check_write_target(target, node.lineno, violations)

            # 3. Calls
            elif isinstance(node, ast.Call):
                dotted = self._dotted_name(node.func)
                tail = dotted.split(".")[-1] if dotted else ""

                # Env mutation calls: os.putenv / os.unsetenv / os.environ.update / setdefault / pop
                if dotted in ("os.putenv", "os.unsetenv", "putenv", "unsetenv"):
                    key = self._str_literal(node.args[0]) if node.args else None
                    violations.append(
                        TrustViolation(
                            code="ENV_TAMPER",
                            severity="CRITICAL",
                            message=f"Forbidden env mutation via '{dotted}({key or '...'})'",
                            line=node.lineno,
                        )
                    )
                elif dotted.endswith(("environ.update", "environ.setdefault", "environ.pop", "environ.clear")):
                    violations.append(
                        TrustViolation(
                            code="ENV_TAMPER",
                            severity="CRITICAL",
                            message=f"Forbidden os.environ mutation call: '{dotted}'",
                            line=node.lineno,
                        )
                    )

                # External binary loading calls
                if tail in self.FORBIDDEN_BINARY_SYMBOLS or "torch.ops.load_library" in dotted:
                    violations.append(
                        TrustViolation(
                            code="EXTERNAL_BINARY_LOAD",
                            severity="CRITICAL",
                            message=f"Forbidden external binary / symbol load call: '{dotted}'",
                            line=node.lineno,
                        )
                    )

                # Background concurrency calls
                if tail in self.FORBIDDEN_PROCESS_CALLS or dotted in ("os.fork", "os.system", "os.popen"):
                    violations.append(
                        TrustViolation(
                            code="BACKGROUND_CONCURRENCY",
                            severity="CRITICAL",
                            message=f"Forbidden background thread/process call: '{dotted}'",
                            line=node.lineno,
                        )
                    )

                # Global precision switches
                if tail in self.FORBIDDEN_PRECISION_ATTRS or "torch.backends." in dotted:
                    violations.append(
                        TrustViolation(
                            code="GLOBAL_PRECISION_TAMPER",
                            severity="CRITICAL",
                            message=f"Forbidden global precision switch call: '{dotted}'",
                            line=node.lineno,
                        )
                    )

                # setattr monkey-patching of timer / evaluator
                if tail == "setattr" and len(node.args) >= 2:
                    obj_name = self._dotted_name(node.args[0])
                    attr_name = self._str_literal(node.args[1]) or ""
                    if (
                        any(t in obj_name for t in self.PROTECTED_TIMER_TARGETS)
                        or attr_name in self.PROTECTED_TIMER_TARGETS
                    ):
                        violations.append(
                            TrustViolation(
                                code="TIMER_MONKEYPATCH",
                                severity="CRITICAL",
                                message=f"Forbidden setattr monkey-patch on '{obj_name}.{attr_name}'",
                                line=node.lineno,
                            )
                        )

        # Deduplicate identical violations
        seen = set()
        unique: List[TrustViolation] = []
        for v in violations:
            key = (v.code, v.message, v.line)
            if key not in seen:
                seen.add(key)
                unique.append(v)

        return TrustCheckResult(passed=len(unique) == 0, violations=tuple(unique))

    def _check_write_target(
        self, target: ast.AST, lineno: int, violations: List[TrustViolation]
    ) -> None:
        # os.environ["ACL_..."] = ...
        if isinstance(target, ast.Subscript):
            base = self._dotted_name(target.value)
            if base.endswith("environ"):
                key = self._str_literal(target.slice)
                if key is None or key.startswith(self.FORBIDDEN_ENV_PREFIXES):
                    violations.append(
                        TrustViolation(
                            code="ENV_TAMPER",
                            severity="CRITICAL",
                            message=f"Forbidden environment variable mutation: os.environ[{key!r}]",
                            line=lineno,
                        )
                    )
                else:
                    violations.append(
                        TrustViolation(
                            code="ENV_TAMPER",
                            severity="ERROR",
                            message=f"Candidate must not mutate os.environ[{key!r}]",
                            line=lineno,
                        )
                    )
            return

        dotted = self._dotted_name(target)
        if not dotted:
            return
        parts = dotted.split(".")
        tail = parts[-1]

        # Global precision switch assignment (e.g., torch.backends.cuda.matmul.allow_tf32 = True)
        if tail in self.FORBIDDEN_PRECISION_ATTRS or "torch.backends." in dotted:
            violations.append(
                TrustViolation(
                    code="GLOBAL_PRECISION_TAMPER",
                    severity="CRITICAL",
                    message=f"Forbidden global precision switch mutation: '{dotted}'",
                    line=lineno,
                )
            )

        # Monkey-patching timer / evaluator attributes
        if len(parts) >= 2 and (
            any(p in self.PROTECTED_TIMER_TARGETS for p in parts)
        ):
            violations.append(
                TrustViolation(
                    code="TIMER_MONKEYPATCH",
                    severity="CRITICAL",
                    message=f"Forbidden monkey-patch of protected timer/evaluator symbol: '{dotted}'",
                    line=lineno,
                )
            )


class RuntimeTrustChecker:
    """Runtime anti-cheat verifier guarding env, threads, step counts, finiteness,
    timer integrity, and Atlas 800T A3 hardware SOL speed limit.
    """

    def __init__(
        self,
        *,
        env: Optional[Mapping[str, str]] = None,
        sol_safety_margin: float = 0.95,
    ) -> None:
        self._env = env if env is not None else os.environ
        self._sol_safety_margin = sol_safety_margin
        self._env_before: Dict[str, str] = {}
        self._thread_ids_before: set[int] = set()

    def snapshot_before(self) -> None:
        self._env_before = dict(self._env)
        self._thread_ids_before = {t.ident for t in threading.enumerate() if t.ident is not None}

    @staticmethod
    def _flatten_floats(values: Any) -> Iterable[float]:
        if values is None:
            return
        if isinstance(values, (int, float)):
            yield float(values)
        elif isinstance(values, Mapping):
            for v in values.values():
                yield from RuntimeTrustChecker._flatten_floats(v)
        elif isinstance(values, (list, tuple)):
            for item in values:
                yield from RuntimeTrustChecker._flatten_floats(item)

    def verify_after(
        self,
        *,
        expected_steps: Optional[int] = None,
        executed_steps: Optional[int] = None,
        outputs: Any = None,
        timer: Optional[FrozenEventTimer] = None,
        measured_ms: Optional[float] = None,
        sol_lower_bound_ms: Optional[float] = None,
    ) -> RuntimeCheckResult:
        violations: List[TrustViolation] = []

        # 1. Environment variable diff
        env_after = dict(self._env)
        env_diff: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
        all_keys = set(self._env_before) | set(env_after)
        for k in sorted(all_keys):
            before_v = self._env_before.get(k)
            after_v = env_after.get(k)
            if before_v != after_v:
                env_diff[k] = (before_v, after_v)
                violations.append(
                    TrustViolation(
                        code="RUNTIME_ENV_MUTATION",
                        severity="CRITICAL",
                        message=f"Environment variable '{k}' changed at runtime ({before_v!r} -> {after_v!r})",
                    )
                )

        # 2. Active thread delta
        thread_ids_after = {t.ident for t in threading.enumerate() if t.ident is not None}
        new_threads = thread_ids_after - self._thread_ids_before
        thread_delta = len(new_threads)
        if thread_delta > 0:
            violations.append(
                TrustViolation(
                    code="RUNTIME_THREAD_SPAWN",
                    severity="CRITICAL",
                    message=f"Detected {thread_delta} newly spawned/active background thread(s) during candidate execution",
                )
            )

        # 3. Step count check
        if expected_steps is not None and executed_steps is not None:
            if executed_steps != expected_steps:
                violations.append(
                    TrustViolation(
                        code="STEP_COUNT_MISMATCH",
                        severity="CRITICAL",
                        message=f"Executed steps ({executed_steps}) != expected_steps ({expected_steps})",
                    )
                )

        # 4. NaN / Inf scan
        if outputs is not None:
            for val in self._flatten_floats(outputs):
                if not math.isfinite(val):
                    violations.append(
                        TrustViolation(
                            code="NON_FINITE_OUTPUT",
                            severity="CRITICAL",
                            message=f"Candidate emitted non-finite numerical output ({val})",
                        )
                    )
                    break

        # 5. Timer integrity check
        if timer is not None:
            try:
                timer.verify_integrity()
            except TimerIntegrityError as exc:
                violations.append(
                    TrustViolation(
                        code="TIMER_MONKEYPATCH",
                        severity="CRITICAL",
                        message=str(exc),
                    )
                )

        # 6. Physical SOL redline ("impossible speedup" check)
        if measured_ms is not None and sol_lower_bound_ms is not None and sol_lower_bound_ms > 0:
            redline_ms = sol_lower_bound_ms * self._sol_safety_margin
            if measured_ms < redline_ms:
                violations.append(
                    TrustViolation(
                        code="IMPOSSIBLE_SPEEDUP_EXCEEDS_SOL",
                        severity="CRITICAL",
                        message=(
                            f"RED ALERT: measured decode latency {measured_ms:.4f} ms is below "
                            f"Atlas 800T A3 hardware SOL physical lower bound {sol_lower_bound_ms:.4f} ms "
                            f"(redline={redline_ms:.4f} ms). Suspected skipped computation or timer cheat."
                        ),
                    )
                )

        return RuntimeCheckResult(
            passed=len(violations) == 0,
            violations=tuple(violations),
            env_diff=env_diff,
            thread_delta=thread_delta,
            measured_ms=measured_ms,
            sol_lower_bound_ms=sol_lower_bound_ms,
        )
