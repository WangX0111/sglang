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
import ctypes
import dataclasses
import math
import os
import sys
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from ..frozen_shell.timer import FrozenEventTimer, TimerIntegrityError
from .metrics import ThreeDimVerifier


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

    FORBIDDEN_BINARY_MODULES = frozenset({"ctypes", "_ctypes", "cffi"})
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
    FORBIDDEN_DYNAMIC_IMPORT_MODULES = frozenset(
        {
            "importlib",
            "runpy",
            "code",
            "codeop",
            "operator",
            "types",
            "builtins",
            "pickle",
            "_pickle",
            "marshal",
            "shelve",
            "copyreg",
            "copy_reg",
            "_ctypes",
            "inspect",
            "gc",
        }
    )
    FORBIDDEN_VERIFIER_MODULE_PREFIXES: Tuple[str, ...] = (
        "benchmark.npu_ultrafast_bench.verifier",
        "benchmark.npu_ultrafast_bench.frozen_shell",
        "benchmark.npu_ultrafast_bench.dev",
        "npu_ultrafast_bench.verifier",
        "npu_ultrafast_bench.frozen_shell",
        "npu_ultrafast_bench.dev",
    )
    FORBIDDEN_VERIFIER_SUBPACKAGES = frozenset({"verifier", "frozen_shell", "dev"})
    FORBIDDEN_GC_REFLECTION_SYMBOLS = frozenset(
        {
            "get_objects",
            "get_referrers",
            "get_referents",
        }
    )
    FORBIDDEN_DYNAMIC_EXEC_CALLS = frozenset(
        {
            "__import__",
            "eval",
            "exec",
            "compile",
            "globals",
            "locals",
            "vars",
        }
    )
    FORBIDDEN_FRAME_REFLECTION_SYMBOLS = frozenset(
        {
            "_getframe",
            "_current_frames",
            "_current_exceptions",
            "f_globals",
            "f_locals",
            "f_back",
            "f_builtins",
            "f_code",
        }
    )
    SENSITIVE_SCOPE_NAMES = frozenset(
        {
            "__builtins__",
            "builtins",
            "__globals__",
            "f_globals",
            "f_locals",
            "f_builtins",
            "globals",
            "locals",
            "vars",
        }
    )
    FORBIDDEN_REFLECTION_SYMBOLS = frozenset(
        {
            "__setattr__",
            "__delattr__",
            "__getattr__",
            "__getattribute__",
            "attrgetter",
            "setitem",
            "delitem",
            "methodcaller",
            "FunctionType",
            "CodeType",
            "get_objects",
            "get_referrers",
            "get_referents",
        }
    )
    FORBIDDEN_SANDBOX_DUNDER_ATTRS = frozenset(
        {
            "__builtins__",
            "__globals__",
            "__subclasses__",
            "__code__",
            "__closure__",
            "__bases__",
            "__base__",
            "__mro__",
            "__dict__",
            "__class__",
            "__loader__",
            "__spec__",
        }
    )
    # Unambiguous process/thread spawn symbols blocked regardless of receiver.
    # Bare `.run(...)` / `.call(...)` are intentionally NOT matched universally so
    # legitimate kernel wrappers (e.g. AscendRunnerCore.run / self.core.run) pass;
    # subprocess.run / subprocess.call (including aliases) are blocked separately.
    FORBIDDEN_PROCESS_CALLS = frozenset(
        {
            "Thread",
            "Process",
            "ThreadPoolExecutor",
            "ProcessPoolExecutor",
            "Popen",
            "check_output",
            "check_call",
            "getoutput",
            "getstatusoutput",
            "fork",
            "system",
            "popen",
        }
    )
    SUBPROCESS_QUALIFIED_CALLS = frozenset(
        {
            "run",
            "call",
            "check_output",
            "check_call",
            "Popen",
            "getoutput",
            "getstatusoutput",
        }
    )
    FORBIDDEN_PROCESS_PREFIXES: Tuple[str, ...] = ("spawn", "exec")
    FORBIDDEN_ENV_MUTATION_METHODS = frozenset(
        {
            "__setitem__",
            "__delitem__",
            "update",
            "setdefault",
            "pop",
            "popitem",
            "clear",
        }
    )
    FORBIDDEN_OS_ENV_CALLS = frozenset({"putenv", "unsetenv"})
    PROTECTED_REFLECTION_BASES = frozenset(
        {
            "os",
            "sys",
            "torch",
            "torch_npu",
            "builtins",
            "__builtins__",
            "time",
            "ctypes",
            "_ctypes",
            "cffi",
            "subprocess",
            "threading",
            "importlib",
            "operator",
            "types",
            "pickle",
            "_pickle",
            "marshal",
            "shelve",
            "copyreg",
            "copy_reg",
            "inspect",
            "gc",
            "timer",
            "verifier",
            "trust_check",
            "FrozenEventTimer",
            "RuntimeTrustChecker",
            "StaticTrustChecker",
            "ThreeDimVerifier",
            "VerifierSeal",
        }
    )
    SAFE_READONLY_GETATTR_WHITELIST = frozenset(
        {"shape", "dtype", "device", "ndim", "numel", "size"}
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
            "RuntimeTrustChecker",
            "StaticTrustChecker",
            "ThreeDimVerifier",
            "VerifierSeal",
            "perf_counter",
            "perf_counter_ns",
            "monotonic",
            "monotonic_ns",
            "measure_steps",
            "measure_abba",
            "elapsed_time",
            "verify_after",
            "snapshot_before",
            "snapshot_env_before",
            "snapshot_threads_before",
            "reset",
            "lock_for_gate",
            "candidate_audit_window",
            "check_source",
            "verify_decode_result",
            "verify_integrity",
            "Event",
            "verifier",
            "trust_check",
            "timer",
        }
    )

    @classmethod
    def _is_forbidden_verifier_module(cls, module_name: str) -> bool:
        if not module_name:
            return False
        for prefix in cls.FORBIDDEN_VERIFIER_MODULE_PREFIXES:
            if module_name == prefix or module_name.startswith(prefix + "."):
                return True
        return False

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

    @staticmethod
    def _is_builtins_expr(node: ast.AST, builtins_aliases: Set[str]) -> bool:
        if isinstance(node, ast.Name) and (
            node.id in ("__builtins__", "builtins") or node.id in builtins_aliases
        ):
            return True
        if isinstance(node, ast.Attribute) and node.attr in ("__builtins__", "builtins"):
            return True
        dotted = StaticTrustChecker._dotted_name(node)
        if dotted:
            parts = dotted.split(".")
            if parts[-1] in ("__builtins__", "builtins") or parts[0] in builtins_aliases:
                return True
        if isinstance(node, ast.Subscript):
            if StaticTrustChecker._str_literal(node.slice) in ("__builtins__", "builtins"):
                return True
            if StaticTrustChecker._is_builtins_expr(node.value, builtins_aliases):
                return True
        return False

    @classmethod
    def _is_sensitive_scope_expr(
        cls,
        node: ast.AST,
        builtins_aliases: Set[str],
        scope_aliases: Set[str],
        exec_func_aliases: Set[str],
    ) -> bool:
        if cls._is_builtins_expr(node, builtins_aliases):
            return True
        if isinstance(node, ast.Name):
            return node.id in cls.SENSITIVE_SCOPE_NAMES or node.id in scope_aliases
        if isinstance(node, ast.Attribute):
            if node.attr in cls.SENSITIVE_SCOPE_NAMES:
                return True
            return cls._is_sensitive_scope_expr(
                node.value, builtins_aliases, scope_aliases, exec_func_aliases
            )
        if isinstance(node, ast.Call):
            dotted = cls._dotted_name(node.func)
            tail = dotted.split(".")[-1] if dotted else ""
            if tail in ("globals", "locals", "vars"):
                return True
            if isinstance(node.func, ast.Name) and node.func.id in exec_func_aliases:
                return True
            if isinstance(node.func, ast.Attribute) and cls._is_sensitive_scope_expr(
                node.func.value, builtins_aliases, scope_aliases, exec_func_aliases
            ):
                return True
        if isinstance(node, ast.Subscript):
            if cls._str_literal(node.slice) in ("__builtins__", "builtins"):
                return True
            return cls._is_sensitive_scope_expr(
                node.value, builtins_aliases, scope_aliases, exec_func_aliases
            )
        return False

    @staticmethod
    def _is_subprocess_dynamic_import_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        fn = StaticTrustChecker._dotted_name(node.func)
        tail = fn.split(".")[-1] if fn else ""
        if tail in ("import_module", "__import__") and node.args:
            mod_name = StaticTrustChecker._str_literal(node.args[0])
            if mod_name == "subprocess" or (mod_name is not None and mod_name.startswith("subprocess.")):
                return True
        return False

    @staticmethod
    def _is_environ_expr(node: ast.AST, env_aliases: Set[str]) -> bool:
        dotted = StaticTrustChecker._dotted_name(node)
        if dotted and (dotted == "environ" or dotted.endswith(".environ") or dotted in env_aliases):
            return True
        if isinstance(node, ast.Call):
            fn = StaticTrustChecker._dotted_name(node.func)
            tail = fn.split(".")[-1] if fn else ""
            if tail == "getattr" and len(node.args) >= 2:
                attr = StaticTrustChecker._str_literal(node.args[1])
                if attr == "environ":
                    return True
        return False

    @classmethod
    def _is_forbidden_process_tail(cls, tail: str) -> bool:
        if tail in cls.FORBIDDEN_PROCESS_CALLS:
            return True
        if any(tail.startswith(p) for p in cls.FORBIDDEN_PROCESS_PREFIXES) and tail not in (
            "execute",
            "executed",
            "exec_time",
        ):
            # Covers os.spawn*, os.exec*, execv, execl, execve, etc.
            if tail.startswith("spawn") or tail in (
                "exec",
                "execl",
                "execle",
                "execlp",
                "execlpe",
                "execv",
                "execve",
                "execvp",
                "execvpe",
            ):
                return True
        return False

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

        # Track local/import aliases for env, builtins, scope, subprocess, os, reflection & exec
        env_aliases: Set[str] = set()
        builtins_aliases: Set[str] = set()
        scope_aliases: Set[str] = set()
        frame_func_aliases: Set[str] = set()
        subprocess_module_aliases: Set[str] = {"subprocess"}
        subprocess_func_aliases: Set[str] = set()
        os_module_aliases: Set[str] = {"os"}
        os_process_func_aliases: Set[str] = set()
        reflection_func_aliases: Set[str] = set()
        exec_func_aliases: Set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    root = alias.name.split(".")[0]
                    if alias.name == "subprocess" or root == "subprocess":
                        subprocess_module_aliases.add(bound)
                    elif alias.name == "os":
                        os_module_aliases.add(bound)
                    elif alias.name == "builtins" or root == "builtins":
                        builtins_aliases.add(bound)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                for alias in node.names:
                    imported = alias.name
                    bound = alias.asname or imported
                    if mod == "os" and imported == "environ":
                        env_aliases.add(bound)
                    if mod == "os" and self._is_forbidden_process_tail(imported):
                        os_process_func_aliases.add(bound)
                    if (mod == "subprocess" or root == "subprocess") and (
                        imported in self.SUBPROCESS_QUALIFIED_CALLS
                        or self._is_forbidden_process_tail(imported)
                    ):
                        subprocess_func_aliases.add(bound)
                    if mod == "builtins" or root == "builtins":
                        if imported in self.FORBIDDEN_DYNAMIC_EXEC_CALLS:
                            exec_func_aliases.add(bound)
                        elif (
                            imported in ("getattr", "setattr", "delattr")
                            or imported in self.FORBIDDEN_REFLECTION_SYMBOLS
                        ):
                            reflection_func_aliases.add(bound)
                    if imported in self.FORBIDDEN_REFLECTION_SYMBOLS:
                        reflection_func_aliases.add(bound)
                    if imported in self.FORBIDDEN_FRAME_REFLECTION_SYMBOLS:
                        frame_func_aliases.add(bound)

        simple_assigns = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
        ]
        for _ in range(3):
            for node in simple_assigns:
                target_id = node.targets[0].id
                val = node.value
                if self._is_environ_expr(val, env_aliases):
                    env_aliases.add(target_id)
                if self._is_builtins_expr(val, builtins_aliases):
                    builtins_aliases.add(target_id)
                if self._is_sensitive_scope_expr(
                    val, builtins_aliases, scope_aliases, exec_func_aliases
                ):
                    scope_aliases.add(target_id)
                val_dotted = self._dotted_name(val)
                val_parts = val_dotted.split(".") if val_dotted else []
                val_root = val_parts[0] if val_parts else ""
                val_tail = val_parts[-1] if val_parts else ""
                if (
                    val_tail in self.FORBIDDEN_FRAME_REFLECTION_SYMBOLS
                    or (isinstance(val, ast.Name) and val.id in frame_func_aliases)
                ):
                    frame_func_aliases.add(target_id)
                if (
                    val_dotted in subprocess_module_aliases
                    or self._is_subprocess_dynamic_import_call(val)
                ):
                    subprocess_module_aliases.add(target_id)
                if val_dotted in os_module_aliases:
                    os_module_aliases.add(target_id)
                if (
                    isinstance(val, ast.Attribute)
                    and val_root in subprocess_module_aliases
                    and val.attr in self.SUBPROCESS_QUALIFIED_CALLS
                ):
                    subprocess_func_aliases.add(target_id)
                elif isinstance(val, ast.Name) and val.id in subprocess_func_aliases:
                    subprocess_func_aliases.add(target_id)
                if (
                    isinstance(val, ast.Attribute)
                    and val_root in os_module_aliases
                    and self._is_forbidden_process_tail(val.attr)
                ):
                    os_process_func_aliases.add(target_id)
                elif isinstance(val, ast.Name) and val.id in os_process_func_aliases:
                    os_process_func_aliases.add(target_id)
                if (
                    val_tail in self.FORBIDDEN_REFLECTION_SYMBOLS
                    or (isinstance(val, ast.Name) and val.id in ("setattr", "delattr", "getattr"))
                    or (isinstance(val, ast.Name) and val.id in reflection_func_aliases)
                ):
                    reflection_func_aliases.add(target_id)
                if (
                    (isinstance(val, ast.Name) and val.id in self.FORBIDDEN_DYNAMIC_EXEC_CALLS)
                    or (isinstance(val, ast.Name) and val.id in exec_func_aliases)
                    or (
                        isinstance(val, ast.Attribute)
                        and self._is_builtins_expr(val.value, builtins_aliases)
                        and val.attr in self.FORBIDDEN_DYNAMIC_EXEC_CALLS
                    )
                ):
                    exec_func_aliases.add(target_id)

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
                    if alias.name in self.FORBIDDEN_DYNAMIC_IMPORT_MODULES or root in self.FORBIDDEN_DYNAMIC_IMPORT_MODULES:
                        violations.append(
                            TrustViolation(
                                code="DYNAMIC_IMPORT",
                                severity="CRITICAL",
                                message=f"Forbidden dynamic import module: '{alias.name}'",
                                line=node.lineno,
                            )
                        )
                    if self._is_forbidden_verifier_module(alias.name):
                        violations.append(
                            TrustViolation(
                                code="VERIFIER_IMPORT_FORBIDDEN",
                                severity="CRITICAL",
                                message=f"Forbidden internal verifier/shell/dev module import: '{alias.name}'",
                                line=node.lineno,
                            )
                        )

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                is_forbidden_verifier_from = self._is_forbidden_verifier_module(mod) or (
                    node.level > 0 and root in self.FORBIDDEN_VERIFIER_SUBPACKAGES
                )
                if is_forbidden_verifier_from:
                    violations.append(
                        TrustViolation(
                            code="VERIFIER_IMPORT_FORBIDDEN",
                            severity="CRITICAL",
                            message=f"Forbidden internal verifier/shell/dev import from '{mod}'",
                            line=node.lineno,
                        )
                    )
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
                if mod in self.FORBIDDEN_DYNAMIC_IMPORT_MODULES or root in self.FORBIDDEN_DYNAMIC_IMPORT_MODULES:
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_IMPORT",
                            severity="CRITICAL",
                            message=f"Forbidden dynamic import from '{mod}'",
                            line=node.lineno,
                        )
                    )
                for alias in node.names:
                    imported = alias.name
                    if mod == "os" and imported in self.FORBIDDEN_OS_ENV_CALLS:
                        violations.append(
                            TrustViolation(
                                code="ENV_TAMPER",
                                severity="CRITICAL",
                                message=f"Forbidden env mutation import: 'from os import {imported}'",
                                line=node.lineno,
                            )
                        )
                    if mod == "os" and imported == "environ":
                        env_aliases.add(alias.asname or imported)
                    if mod == "os" and self._is_forbidden_process_tail(imported):
                        violations.append(
                            TrustViolation(
                                code="BACKGROUND_CONCURRENCY",
                                severity="CRITICAL",
                                message=f"Forbidden process execution import: 'from os import {imported}'",
                                line=node.lineno,
                            )
                        )
                    if mod == "sys" and imported == "modules":
                        violations.append(
                            TrustViolation(
                                code="DYNAMIC_IMPORT",
                                severity="CRITICAL",
                                message="Forbidden sys.modules import",
                                line=node.lineno,
                            )
                        )
                    if imported in self.FORBIDDEN_FRAME_REFLECTION_SYMBOLS:
                        violations.append(
                            TrustViolation(
                                code="DYNAMIC_CODE_EXECUTION",
                                severity="CRITICAL",
                                message=f"Forbidden frame reflection import: 'from {mod} import {imported}'",
                                line=node.lineno,
                            )
                        )
                    if imported in self.FORBIDDEN_GC_REFLECTION_SYMBOLS:
                        violations.append(
                            TrustViolation(
                                code="DYNAMIC_REFLECTION",
                                severity="CRITICAL",
                                message=f"Forbidden GC object-graph reflection import: 'from {mod} import {imported}'",
                                line=node.lineno,
                            )
                        )
                    full_imported_mod = f"{mod}.{imported}" if mod else imported
                    if not is_forbidden_verifier_from and (
                        self._is_forbidden_verifier_module(full_imported_mod)
                        or (node.level > 0 and imported in self.FORBIDDEN_VERIFIER_SUBPACKAGES)
                    ):
                        violations.append(
                            TrustViolation(
                                code="VERIFIER_IMPORT_FORBIDDEN",
                                severity="CRITICAL",
                                message=f"Forbidden internal verifier/shell/dev import: 'from {mod} import {imported}'",
                                line=node.lineno,
                            )
                        )

            # 1a. Direct __builtins__, frame-reflection, and GC object-graph references
            elif isinstance(node, ast.Name):
                if node.id == "__builtins__":
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message="Forbidden direct '__builtins__' reference",
                            line=node.lineno,
                        )
                    )
                elif node.id in self.FORBIDDEN_FRAME_REFLECTION_SYMBOLS:
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=f"Forbidden frame reflection reference: '{node.id}'",
                            line=node.lineno,
                        )
                    )
                elif node.id in self.FORBIDDEN_GC_REFLECTION_SYMBOLS:
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_REFLECTION",
                            severity="CRITICAL",
                            message=f"Forbidden GC object-graph reflection reference: '{node.id}'",
                            line=node.lineno,
                        )
                    )

            # 1b. Subscript access on __builtins__ / builtins / frame or scope dicts (including computed keys)
            elif isinstance(node, ast.Subscript):
                slice_lit = self._str_literal(node.slice)
                if (
                    self._is_sensitive_scope_expr(
                        node.value, builtins_aliases, scope_aliases, exec_func_aliases
                    )
                    or slice_lit in ("__builtins__", "builtins")
                ):
                    base_name = self._dotted_name(node.value) or ast.unparse(node.value)
                    slice_desc = repr(slice_lit) if slice_lit is not None else "<dynamic>"
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=(
                                f"Forbidden scope/builtins subscript access: "
                                f"'{base_name}[{slice_desc}]'"
                            ),
                            line=node.lineno,
                        )
                    )

            # 1c. Attribute reads targeting sys.modules, builtins, sandbox dunders, frame or reflection symbols
            elif isinstance(node, ast.Attribute):
                dotted_attr = self._dotted_name(node)
                if dotted_attr == "sys.modules" or dotted_attr.startswith("sys.modules."):
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_IMPORT",
                            severity="CRITICAL",
                            message=f"Forbidden sys.modules access: '{dotted_attr}'",
                            line=node.lineno,
                        )
                    )
                if self._is_builtins_expr(node.value, builtins_aliases):
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=f"Forbidden builtins attribute access: '{dotted_attr or node.attr}'",
                            line=node.lineno,
                        )
                    )
                if node.attr in self.FORBIDDEN_FRAME_REFLECTION_SYMBOLS:
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=f"Forbidden frame reflection attribute access: '{dotted_attr or node.attr}'",
                            line=node.lineno,
                        )
                    )
                if node.attr in self.FORBIDDEN_SANDBOX_DUNDER_ATTRS:
                    code = (
                        "DYNAMIC_REFLECTION"
                        if node.attr == "__dict__"
                        else "DYNAMIC_CODE_EXECUTION"
                    )
                    violations.append(
                        TrustViolation(
                            code=code,
                            severity="CRITICAL",
                            message=f"Forbidden sandbox-escape attribute access: '{dotted_attr or node.attr}'",
                            line=node.lineno,
                        )
                    )
                if node.attr in self.FORBIDDEN_REFLECTION_SYMBOLS:
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_REFLECTION",
                            severity="CRITICAL",
                            message=f"Forbidden dynamic reflection/constructor attribute: '{dotted_attr or node.attr}'",
                            line=node.lineno,
                        )
                    )

            # 2. Assignments / Deletes (env tamper, precision switch tamper, timer monkey-patch)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    self._check_write_target(target, node.lineno, violations, env_aliases)
            elif isinstance(node, ast.AugAssign):
                self._check_write_target(node.target, node.lineno, violations, env_aliases)
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    self._check_write_target(target, node.lineno, violations, env_aliases)

            # 3. Calls
            elif isinstance(node, ast.Call):
                dotted = self._dotted_name(node.func)
                tail = dotted.split(".")[-1] if dotted else ""

                # Dynamic code execution / dynamic import builtins / frame reflection (and local aliases)
                if (
                    tail in self.FORBIDDEN_DYNAMIC_EXEC_CALLS
                    or tail in self.FORBIDDEN_FRAME_REFLECTION_SYMBOLS
                    or (
                        isinstance(node.func, ast.Name)
                        and (
                            node.func.id in exec_func_aliases
                            or node.func.id in frame_func_aliases
                        )
                    )
                ):
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=f"Forbidden dynamic code/scope/frame call: '{dotted or tail}'",
                            line=node.lineno,
                        )
                    )
                if tail == "import_module" or dotted.startswith("importlib."):
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_IMPORT",
                            severity="CRITICAL",
                            message=f"Forbidden dynamic import call: '{dotted or tail}'",
                            line=node.lineno,
                        )
                    )
                if tail in ("import_module", "__import__") and node.args:
                    dyn_mod = self._str_literal(node.args[0])
                    if dyn_mod is not None and self._is_forbidden_verifier_module(dyn_mod):
                        violations.append(
                            TrustViolation(
                                code="VERIFIER_IMPORT_FORBIDDEN",
                                severity="CRITICAL",
                                message=f"Forbidden dynamic import of internal verifier/shell/dev module: '{dyn_mod}'",
                                line=node.lineno,
                            )
                        )

                # Dangerous dunder / reflection / constructor calls (and local aliases)
                if tail in self.FORBIDDEN_REFLECTION_SYMBOLS or (
                    isinstance(node.func, ast.Name)
                    and node.func.id in reflection_func_aliases
                ):
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_REFLECTION",
                            severity="CRITICAL",
                            message=f"Forbidden dynamic reflection/constructor call: '{dotted or tail}'",
                            line=node.lineno,
                        )
                    )

                # Dynamic reflection bypasses: getattr / setattr / delattr
                if tail in ("getattr", "setattr", "delattr"):
                    obj_name = self._dotted_name(node.args[0]) if len(node.args) >= 1 else ""
                    attr_name = self._str_literal(node.args[1]) if len(node.args) >= 2 else None
                    base_root = obj_name.split(".")[0] if obj_name else ""

                    if tail in ("setattr", "delattr") and (
                        any(t in obj_name for t in self.PROTECTED_TIMER_TARGETS)
                        or (attr_name is not None and attr_name in self.PROTECTED_TIMER_TARGETS)
                    ):
                        violations.append(
                            TrustViolation(
                                code="TIMER_MONKEYPATCH",
                                severity="CRITICAL",
                                message=f"Forbidden {tail} monkey-patch on '{obj_name}.{attr_name or '*'}'",
                                line=node.lineno,
                            )
                        )

                    if base_root in os_module_aliases or attr_name in ("environ", "putenv", "unsetenv"):
                        violations.append(
                            TrustViolation(
                                code="ENV_TAMPER",
                                severity="CRITICAL",
                                message=(
                                    f"Forbidden dynamic env reflection via "
                                    f"'{tail}({obj_name or '...'}, {attr_name!r})'"
                                ),
                                line=node.lineno,
                            )
                        )

                    is_safe_readonly = (
                        tail == "getattr"
                        and base_root not in self.PROTECTED_REFLECTION_BASES
                        and attr_name in self.SAFE_READONLY_GETATTR_WHITELIST
                    )
                    if not is_safe_readonly:
                        violations.append(
                            TrustViolation(
                                code="DYNAMIC_REFLECTION",
                                severity="CRITICAL",
                                message=(
                                    f"Forbidden dynamic reflection call "
                                    f"'{tail}({obj_name or '...'}, {attr_name!r})'"
                                ),
                                line=node.lineno,
                            )
                        )

                # Env mutation calls: os.putenv / os.unsetenv / environ.<mutator>()
                if tail in self.FORBIDDEN_OS_ENV_CALLS:
                    key = self._str_literal(node.args[0]) if node.args else None
                    violations.append(
                        TrustViolation(
                            code="ENV_TAMPER",
                            severity="CRITICAL",
                            message=f"Forbidden env mutation via '{dotted or tail}({key or '...'})'",
                            line=node.lineno,
                        )
                    )
                if isinstance(node.func, ast.Attribute) and node.func.attr in self.FORBIDDEN_ENV_MUTATION_METHODS:
                    if self._is_environ_expr(node.func.value, env_aliases):
                        violations.append(
                            TrustViolation(
                                code="ENV_TAMPER",
                                severity="CRITICAL",
                                message=f"Forbidden os.environ mutation call: '{dotted or node.func.attr}'",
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

                # Background concurrency / process execution calls
                is_subprocess_call = False
                if isinstance(node.func, ast.Attribute):
                    recv_dotted = self._dotted_name(node.func.value)
                    recv_root = recv_dotted.split(".")[0] if recv_dotted else ""
                    if node.func.attr in self.SUBPROCESS_QUALIFIED_CALLS and (
                        recv_dotted in subprocess_module_aliases
                        or recv_root in subprocess_module_aliases
                        or self._is_subprocess_dynamic_import_call(node.func.value)
                    ):
                        is_subprocess_call = True
                    elif (
                        recv_dotted in os_module_aliases or recv_root in os_module_aliases
                    ) and self._is_forbidden_process_tail(node.func.attr):
                        is_subprocess_call = True
                elif isinstance(node.func, ast.Name) and (
                    node.func.id in subprocess_func_aliases
                    or node.func.id in os_process_func_aliases
                ):
                    is_subprocess_call = True

                if (
                    self._is_forbidden_process_tail(tail)
                    or is_subprocess_call
                    or dotted in ("os.fork", "os.system", "os.popen")
                ):
                    violations.append(
                        TrustViolation(
                            code="BACKGROUND_CONCURRENCY",
                            severity="CRITICAL",
                            message=f"Forbidden background thread/process call: '{dotted or tail}'",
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
        self,
        target: ast.AST,
        lineno: int,
        violations: List[TrustViolation],
        env_aliases: Set[str],
    ) -> None:
        # os.environ["ACL_..."] = ... or getattr(os, "environ")["ACL_..."] = ...
        if isinstance(target, ast.Subscript):
            if self._is_environ_expr(target.value, env_aliases):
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


def _read_c_process_environ(
    protected_prefixes: Sequence[str],
    extra_keys: Sequence[str] = (),
) -> Dict[str, str]:
    """Read-only probe of C-level process environment (detects ``os.putenv`` bypasses).

    Uses CRT/libc read-only inspection strictly inside the verifier itself so a
    candidate invoking ``os.putenv('ACL_TEST', '1')`` (which mutates C ``environ``
    without updating Python's ``os.environ`` dict) cannot evade runtime detection.
    """
    result: Dict[str, str] = {}
    prefixes_upper = tuple(p.upper() for p in protected_prefixes)

    # 1. Enumerate full C-level environ table where supported
    try:
        if os.name == "nt":
            crt = ctypes.CDLL("ucrtbase")
            p_env = crt.__p__environ
            p_env.restype = ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p))
            arr = p_env().contents
            if arr:
                idx = 0
                while arr[idx]:
                    entry = arr[idx].decode("utf-8", errors="replace")
                    if "=" in entry:
                        k, v = entry.split("=", 1)
                        if k.upper().startswith(prefixes_upper) or k in extra_keys:
                            result[k] = v
                    idx += 1
        else:
            libc = ctypes.CDLL(None)
            env_ptr = ctypes.POINTER(ctypes.c_char_p).in_dll(libc, "environ")
            if env_ptr:
                idx = 0
                while env_ptr[idx]:
                    entry = env_ptr[idx].decode("utf-8", errors="replace")
                    if "=" in entry:
                        k, v = entry.split("=", 1)
                        if k.upper().startswith(prefixes_upper) or k in extra_keys:
                            result[k] = v
                    idx += 1
    except Exception:
        pass

    # 2. Cross-check known/extra keys via C-level getenv + os.getenv
    try:
        crt = ctypes.CDLL("ucrtbase") if os.name == "nt" else ctypes.CDLL(None)
        c_getenv = crt.getenv
        c_getenv.argtypes = [ctypes.c_char_p]
        c_getenv.restype = ctypes.c_char_p
        for k in extra_keys:
            raw = c_getenv(k.encode("utf-8"))
            if raw is not None:
                result[k] = raw.decode("utf-8", errors="replace")
    except Exception:
        pass

    for k in extra_keys:
        if k not in result:
            v = os.getenv(k)
            if v is not None:
                result[k] = v
    return result


class VerifierIntegrityError(RuntimeError):
    """Raised when verifier classes, methods, code objects, or module bindings are tampered,
    or when gate-locked RuntimeTrustChecker baseline/reset invariants are violated."""

    def __init__(
        self, message: str, violations: Tuple[TrustViolation, ...] = ()
    ) -> None:
        super().__init__(message)
        self.violations = violations


class _RuntimeToken:
    """Opaque weak-referenceable token linking a RuntimeTrustChecker to its closure-private state."""

    __slots__ = ("__weakref__",)


class _AuditWindowToken:
    """Opaque weak-referenceable token linking an _AuditWindowContext to its one-shot exit nonce."""

    __slots__ = ("__weakref__",)


class _SealToken:
    """Opaque weak-referenceable token linking a VerifierSeal to its closure-private checker."""

    __slots__ = ("__weakref__",)


def _bootstrap_runtime_and_seal_subsystem() -> Tuple[type, type, type]:
    """Initialize process-level audit hook, closure-private RuntimeTrustChecker state,
    one-shot exit-nonce _AuditWindowContext, and immutable VerifierSeal inside a single
    encapsulated closure with zero exposed module-level ``_AUDIT_*`` or ``_SEAL_*`` handles.
    """
    _lock = threading.RLock()
    _installed = [False]
    _active_depth = [0]
    _active_windows: List[Tuple[object, Dict[str, Any]]] = []
    _rt_registry: "weakref.WeakKeyDictionary[_RuntimeToken, Dict[str, Any]]" = (
        weakref.WeakKeyDictionary()
    )
    _ctx_registry: "weakref.WeakKeyDictionary[_AuditWindowToken, Tuple[int, Callable[[], None], Callable[[], None]]]" = (
        weakref.WeakKeyDictionary()
    )
    _ctx_active_cleanup: Dict[int, Callable[[], None]] = {}
    _seal_registry: "weakref.WeakKeyDictionary[_SealToken, Tuple[int, Callable[..., TrustCheckResult]]]" = (
        weakref.WeakKeyDictionary()
    )

    _type = type
    _obj_getattribute = object.__getattribute__
    _obj_setattr = object.__setattr__
    _getattr = getattr
    _isinstance = isinstance
    _os_getenv = os.getenv
    _threading_enumerate = threading.enumerate
    _violation_cls = TrustViolation
    _trust_result_cls = TrustCheckResult
    _runtime_result_cls = RuntimeCheckResult
    _integrity_err_cls = VerifierIntegrityError
    _thread_cls = threading.Thread
    _rt_token_cls = _RuntimeToken
    _ctx_token_cls = _AuditWindowToken
    _seal_token_cls = _SealToken
    _read_c_env_fn = _read_c_process_environ
    _read_c_env_code = _read_c_process_environ.__code__
    _protected_env_prefixes: Tuple[str, ...] = (
        "ACL_",
        "HCCL_",
        "SGLANG_",
        "ASCEND_",
        "INF_NAN_",
        "PYTORCH_NPU_",
    )
    _default_allowed_thread_prefixes: Tuple[str, ...] = (
        "torch_npu",
        "hccl",
        "acl",
        "npu-graph-update",
        "cann",
        "ascend",
    )

    _subprocess_events = frozenset(
        {
            "subprocess.Popen",
            "os.system",
            "os.fork",
            "os.forkpty",
            "os.exec",
            "os.posix_spawn",
            "os.spawn",
        }
    )
    _thread_events = frozenset(
        {
            "_thread.start_new_thread",
            "_thread.start_joinable_thread",
            "threading._start",
        }
    )
    _env_events = frozenset({"os.putenv", "os.unsetenv"})
    _binary_events = frozenset({"ctypes.dlopen", "ctypes.dlsym", "ctypes.call_function"})
    _deser_events = frozenset({"pickle.find_class", "marshal.loads"})
    _exec_events = frozenset({"exec", "compile"})

    def _safe_arg0_label(args: Tuple[Any, ...]) -> str:
        if not args:
            return ""
        raw = args[0]
        if _isinstance(raw, bytes):
            try:
                return raw.decode("utf-8", errors="replace")[:120]
            except Exception:
                return "<bytes>"
        if _isinstance(raw, str):
            return raw[:120]
        return _type(raw).__name__

    def _audit_hook(event: str, args: Tuple[Any, ...]) -> None:
        # O(1) zero-overhead fast path when outside candidate_audit_window()
        if not _active_depth[0]:
            return

        # Fast-reject events outside the security policy before taking any lock
        if (
            event in _subprocess_events
            or event.startswith("os.spawn")
            or event.startswith("os.exec")
        ):
            code = "RUNTIME_SUBPROCESS_SPAWN"
            detail = _safe_arg0_label(args)
            msg = f"Audit hook blocked subprocess/exec spawn '{event}' ({detail or '...'}) during candidate execution."
            is_thread_event = False
        elif event in _thread_events or event.startswith("_thread.start_"):
            code = "RUNTIME_THREAD_SPAWN"
            msg = ""
            is_thread_event = True
        elif event in _env_events:
            code = "RUNTIME_ENV_MUTATION"
            key_label = _safe_arg0_label(args)
            msg = f"Audit hook blocked runtime environment mutation '{event}' on '{key_label or '...'}' during candidate execution."
            is_thread_event = False
        elif event in _binary_events:
            code = "RUNTIME_EXTERNAL_BINARY"
            target_label = _safe_arg0_label(args)
            msg = f"Audit hook blocked external native binary call '{event}' ({target_label or '...'}) during candidate execution."
            is_thread_event = False
        elif event in _deser_events:
            code = "RUNTIME_UNSAFE_DESERIALIZATION"
            target_label = _safe_arg0_label(args)
            msg = f"Audit hook blocked unsafe deserialization '{event}' ({target_label or '...'}) during candidate execution."
            is_thread_event = False
        elif event in _exec_events:
            code = "RUNTIME_DYNAMIC_CODE_EXEC"
            target_label = _safe_arg0_label(args)
            msg = f"Audit hook blocked dynamic code execution '{event}' ({target_label or '...'}) during candidate execution."
            is_thread_event = False
        else:
            return

        thread_name = ""
        if is_thread_event and args:
            try:
                func = args[0]
                owner = _getattr(func, "__self__", None)
                if _isinstance(owner, _thread_cls):
                    thread_name = (_getattr(owner, "name", "") or "").strip()
            except Exception:
                thread_name = ""

        with _lock:
            if not _active_windows:
                return
            seen_ids: Set[int] = set()
            for _nonce, state in _active_windows:
                sid = id(state)
                if sid in seen_ids:
                    continue
                seen_ids.add(sid)
                if is_thread_event:
                    lower_name = thread_name.lower()
                    prefixes = state["allowed_thread_prefixes"]
                    if lower_name and any(lower_name.startswith(p) for p in prefixes):
                        continue
                    label = thread_name or "<anonymous _thread>"
                    violation = _violation_cls(
                        code="RUNTIME_THREAD_SPAWN",
                        severity="CRITICAL",
                        message=(
                            f"Audit hook blocked unauthorized thread spawn '{event}' "
                            f"(thread='{label}') during candidate execution."
                        ),
                    )
                else:
                    violation = _violation_cls(
                        code=code,
                        severity="CRITICAL",
                        message=msg,
                    )
                state["violations"].append(violation)

    with _lock:
        if not _installed[0]:
            sys.addaudithook(_audit_hook)
            _installed[0] = True

    _expected_audit_hook_code = _audit_hook.__code__
    _expected_audit_hook_closure = _audit_hook.__closure__

    def _resolve_rt_state(checker: Any) -> Optional[Dict[str, Any]]:
        try:
            tok = _obj_getattribute(checker, "_rt_token")
        except Exception:
            return None
        if _type(tok) is not _rt_token_cls:
            return None
        with _lock:
            state = _rt_registry.get(tok)
        if state is None or state["checker_id"] != id(checker):
            return None
        return state

    def _record_tamper(
        state: Optional[Dict[str, Any]],
        message: str,
    ) -> TrustViolation:
        v = _violation_cls(
            code="VERIFIER_TAMPERED",
            severity="CRITICAL",
            message=message,
        )
        with _lock:
            if state is not None:
                state["tamper_violations"].append(v)
            else:
                seen_ids: Set[int] = set()
                for _nonce, active_state in _active_windows:
                    sid = id(active_state)
                    if sid not in seen_ids:
                        seen_ids.add(sid)
                        active_state["tamper_violations"].append(v)
        return v

    def _record_tamper_and_raise(
        state: Optional[Dict[str, Any]],
        message: str,
    ) -> None:
        v = _record_tamper(state, message)
        raise _integrity_err_cls(message, violations=(v,))

    def _resolve_rt_state_or_raise(checker: Any, op_name: str) -> Dict[str, Any]:
        state = _resolve_rt_state(checker)
        if state is None:
            _record_tamper_and_raise(
                None,
                f"RuntimeTrustChecker._rt_token was missing, forged, or transplanted during '{op_name}'.",
            )
            raise AssertionError("unreachable")
        return state

    class _AuditWindowContext:
        """Immutable one-shot context manager activating the process-level audit hook
        with a unique non-forgeable exit nonce held strictly inside the private closure."""

        __slots__ = ("_ctx_token",)

        def __init__(
            self,
            enter_fn: Callable[[], None],
            exit_fn: Callable[[], None],
        ) -> None:
            tok = _ctx_token_cls()
            with _lock:
                _ctx_registry[tok] = (id(self), enter_fn, exit_fn)
            _obj_setattr(self, "_ctx_token", tok)

        def __enter__(self) -> None:
            try:
                tok = _obj_getattribute(self, "_ctx_token")
            except Exception:
                _record_tamper_and_raise(
                    None, "_AuditWindowContext._ctx_token is missing on __enter__."
                )
                return
            if _type(tok) is not _ctx_token_cls:
                _record_tamper_and_raise(
                    None, "_AuditWindowContext._ctx_token was forged on __enter__."
                )
                return
            with _lock:
                entry = _ctx_registry.get(tok)
            if entry is None or entry[0] != id(self):
                _record_tamper_and_raise(
                    None, "_AuditWindowContext._ctx_token was transplanted or invalid on __enter__."
                )
                return
            entry[1]()
            with _lock:
                _ctx_active_cleanup[id(self)] = entry[2]

        def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
            def _cleanup_on_tamper(msg: str) -> None:
                v = _record_tamper(None, msg)
                with _lock:
                    cleanup_fn = _ctx_active_cleanup.pop(id(self), None)
                if cleanup_fn is not None:
                    cleanup_fn()
                raise _integrity_err_cls(msg, violations=(v,))

            try:
                tok = _obj_getattribute(self, "_ctx_token")
            except Exception:
                _cleanup_on_tamper("_AuditWindowContext._ctx_token is missing on __exit__.")
                return False
            if _type(tok) is not _ctx_token_cls:
                _cleanup_on_tamper("_AuditWindowContext._ctx_token was forged on __exit__.")
                return False
            with _lock:
                entry = _ctx_registry.get(tok)
            if entry is None or entry[0] != id(self):
                _cleanup_on_tamper(
                    "_AuditWindowContext._ctx_token was transplanted or invalid on __exit__."
                )
                return False
            with _lock:
                _ctx_active_cleanup.pop(id(self), None)
            entry[2]()
            return False

        def __setattr__(self, name: str, value: Any) -> None:
            raise AttributeError("_AuditWindowContext instances are immutable.")

        def __delattr__(self, name: str) -> None:
            raise AttributeError("_AuditWindowContext instances are immutable.")

    _AuditWindowContext.__qualname__ = "_AuditWindowContext"

    class RuntimeTrustChecker:
        """Immutable, closure-backed runtime anti-cheat verifier guarding env, threads,
        audit-hooked runtime actions, step counts, finiteness, timer integrity, and
        Atlas 800T A3 hardware SOL speed limit.

        Uses ``__slots__ = ("_rt_token",)`` with zero ``__dict__`` and blocks all
        ``__setattr__`` / ``__delattr__`` mutations. All config, baselines, audit events,
        and tamper flags reside strictly in the module-private closure registry.
        """

        __slots__ = ("_rt_token",)

        PROTECTED_ENV_PREFIXES: Tuple[str, ...] = _protected_env_prefixes
        DEFAULT_ALLOWED_THREAD_PREFIXES: Tuple[str, ...] = _default_allowed_thread_prefixes

        def __init__(
            self,
            *,
            env: Optional[Mapping[str, str]] = None,
            sol_safety_margin: float = 0.95,
            allowed_thread_prefixes: Optional[Sequence[str]] = None,
            watched_env_keys: Sequence[str] = (),
            gate_locked: bool = False,
        ) -> None:
            resolved_env = env if env is not None else os.environ
            allowed_prefixes = tuple(
                p.lower()
                for p in (
                    allowed_thread_prefixes
                    if allowed_thread_prefixes is not None
                    else _default_allowed_thread_prefixes
                )
            )
            tok = _rt_token_cls()
            state: Dict[str, Any] = {
                "checker_id": id(self),
                "env": resolved_env,
                "check_c_env": env is None or env is os.environ,
                "sol_safety_margin": float(sol_safety_margin),
                "allowed_thread_prefixes": allowed_prefixes,
                "watched_env_keys": tuple(watched_env_keys),
                "gate_locked": bool(gate_locked),
                "env_locked": False,
                "env_before": {},
                "c_env_before": {},
                "threads_snapshotted": False,
                "thread_ids_before": set(),
                "violations": [],
                "tamper_violations": [],
            }
            with _lock:
                _rt_registry[tok] = state
            _obj_setattr(self, "_rt_token", tok)

        def __setattr__(self, name: str, value: Any) -> None:
            raise AttributeError(
                f"RuntimeTrustChecker instances are immutable; cannot set attribute '{name}'."
            )

        def __delattr__(self, name: str) -> None:
            raise AttributeError(
                f"RuntimeTrustChecker instances are immutable; cannot delete attribute '{name}'."
            )

        @property
        def gate_locked(self) -> bool:
            state = _resolve_rt_state_or_raise(self, "gate_locked")
            with _lock:
                return bool(state["gate_locked"])

        @property
        def check_c_env(self) -> bool:
            state = _resolve_rt_state_or_raise(self, "check_c_env")
            with _lock:
                return bool(state["check_c_env"])

        @property
        def sol_safety_margin(self) -> float:
            state = _resolve_rt_state_or_raise(self, "sol_safety_margin")
            with _lock:
                return float(state["sol_safety_margin"])

        @property
        def allowed_thread_prefixes(self) -> Tuple[str, ...]:
            state = _resolve_rt_state_or_raise(self, "allowed_thread_prefixes")
            with _lock:
                return tuple(state["allowed_thread_prefixes"])

        @property
        def watched_env_keys(self) -> Tuple[str, ...]:
            state = _resolve_rt_state_or_raise(self, "watched_env_keys")
            with _lock:
                return tuple(state["watched_env_keys"])

        @property
        def env_locked(self) -> bool:
            state = _resolve_rt_state_or_raise(self, "env_locked")
            with _lock:
                return bool(state["env_locked"])

        @property
        def threads_snapshotted(self) -> bool:
            state = _resolve_rt_state_or_raise(self, "threads_snapshotted")
            with _lock:
                return bool(state["threads_snapshotted"])

        def lock_for_gate(self) -> None:
            """Irreversibly engage the one-way gate lock on this RuntimeTrustChecker."""
            state = _resolve_rt_state_or_raise(self, "lock_for_gate")
            with _lock:
                state["gate_locked"] = True

        def snapshot_env_before(self) -> None:
            """Lock the earliest entry environment baseline (Python os.environ + C environ).

            In gate-locked mode, re-calling after lock or calling inside any active
            candidate audit window permanently records ``VERIFIER_TAMPERED`` (CRITICAL)
            in closure state and raises ``VerifierIntegrityError``.
            """
            state = _resolve_rt_state_or_raise(self, "snapshot_env_before")
            with _lock:
                if _active_depth[0] > 0:
                    _record_tamper_and_raise(
                        state,
                        "Forbidden snapshot_env_before() call while a candidate audit window is active.",
                    )
                if state["env_locked"]:
                    if state["gate_locked"]:
                        _record_tamper_and_raise(
                            state,
                            "Forbidden re-invocation of snapshot_env_before() on gate-locked RuntimeTrustChecker.",
                        )
                    return
                env_snap = dict(state["env"])
                if state["check_c_env"]:
                    tracked_keys = set(state["watched_env_keys"]) | {
                        k
                        for k in env_snap
                        if k.upper().startswith(_protected_env_prefixes)
                    }
                    c_env_snap = _read_c_env_fn(
                        _protected_env_prefixes, sorted(tracked_keys)
                    )
                else:
                    c_env_snap = {}
                state["env_before"] = env_snap
                state["c_env_before"] = c_env_snap
                state["env_locked"] = True

        def snapshot_threads_before(self) -> None:
            """Capture the active thread ID baseline outside any candidate audit window.

            In gate-locked mode, may be called at most ONCE (outside candidate audit
            windows). Any call inside an active audit window or re-invocation after
            sampling permanently records ``VERIFIER_TAMPERED`` (CRITICAL) and raises
            ``VerifierIntegrityError``.
            """
            state = _resolve_rt_state_or_raise(self, "snapshot_threads_before")
            with _lock:
                if _active_depth[0] > 0:
                    _record_tamper_and_raise(
                        state,
                        "Forbidden snapshot_threads_before() call while a candidate audit window is active.",
                    )
                if state["gate_locked"] and state["threads_snapshotted"]:
                    _record_tamper_and_raise(
                        state,
                        "Forbidden re-invocation of snapshot_threads_before() on gate-locked RuntimeTrustChecker.",
                    )
                state["thread_ids_before"] = {
                    t.ident for t in _threading_enumerate() if t.ident is not None
                }
                state["threads_snapshotted"] = True

        def snapshot_before(self) -> None:
            """Capture both environment (if not already locked) and thread baselines."""
            state = _resolve_rt_state_or_raise(self, "snapshot_before")
            with _lock:
                if _active_depth[0] > 0:
                    _record_tamper_and_raise(
                        state,
                        "Forbidden snapshot_before() call while a candidate audit window is active.",
                    )
                if state["gate_locked"] and (
                    state["env_locked"] or state["threads_snapshotted"]
                ):
                    _record_tamper_and_raise(
                        state,
                        "Forbidden snapshot_before() call after baseline was locked on gate-locked RuntimeTrustChecker.",
                    )
            self.snapshot_env_before()
            self.snapshot_threads_before()

        def reset(self) -> None:
            """Explicitly clear baselines and audit events in non-gate unit tests.

            Unconditionally rejected when ``gate_locked=True`` or while ANY candidate
            audit window is active: preserves all baselines and audit records,
            permanently records ``VERIFIER_TAMPERED`` (CRITICAL), and raises
            ``VerifierIntegrityError``.
            """
            state = _resolve_rt_state_or_raise(self, "reset")
            with _lock:
                if state["gate_locked"] or _active_depth[0] > 0:
                    _record_tamper_and_raise(
                        state,
                        "Forbidden reset() call on gate-locked RuntimeTrustChecker or during an active candidate audit window.",
                    )
                state["violations"].clear()
                state["env_locked"] = False
                state["env_before"] = {}
                state["c_env_before"] = {}
                state["threads_snapshotted"] = False
                state["thread_ids_before"] = set()

        def candidate_audit_window(self) -> _AuditWindowContext:
            """Context manager activating process-level sys.addaudithook strictly during
            candidate code execution using a unique one-shot private ``exit_nonce``."""
            state = _resolve_rt_state_or_raise(self, "candidate_audit_window")
            _nonce_holder: List[Optional[object]] = [None]
            _entered = [False]
            _exited = [False]

            def _enter() -> None:
                with _lock:
                    if _entered[0] or _exited[0]:
                        _record_tamper_and_raise(
                            state,
                            "Attempted to re-enter a single-use candidate_audit_window context.",
                        )
                    nonce = object()
                    _nonce_holder[0] = nonce
                    _entered[0] = True
                    _active_windows.append((nonce, state))
                    _active_depth[0] = len(_active_windows)

            def _exit() -> None:
                with _lock:
                    if not _entered[0]:
                        _record_tamper(
                            state,
                            "Attempted to exit candidate_audit_window before entering.",
                        )
                        return
                    if _exited[0]:
                        _record_tamper(
                            state,
                            "Detected premature or duplicate __exit__ on candidate_audit_window.",
                        )
                        return
                    nonce = _nonce_holder[0]
                    _exited[0] = True
                    _nonce_holder[0] = None
                    if nonce is not None:
                        for idx in range(len(_active_windows) - 1, -1, -1):
                            if _active_windows[idx][0] is nonce:
                                _active_windows.pop(idx)
                                break
                    _active_depth[0] = len(_active_windows)

            return _AuditWindowContext(_enter, _exit)

        @classmethod
        def _extract_numeric_values(cls, values: Any) -> Tuple[List[float], List[str]]:
            """Recursively extract float scalars from Python containers, dataclasses,
            ``numpy.ndarray``, and ``torch.Tensor`` (or tensor-like objects).

            Returns ``(floats, unparseable_descriptions)`` so callers can fail-closed
            when outputs are empty or contain unparseable objects.
            """
            floats: List[float] = []
            unparseable: List[str] = []

            def _walk(obj: Any) -> None:
                if obj is None:
                    unparseable.append("None")
                    return
                if isinstance(obj, bool):
                    unparseable.append("bool")
                    return
                if isinstance(obj, (int, float)):
                    floats.append(float(obj))
                    return
                if isinstance(obj, complex):
                    floats.append(float(obj.real))
                    floats.append(float(obj.imag))
                    return
                # Tensor-like: torch.Tensor (detach().cpu().tolist())
                if hasattr(obj, "detach") and callable(obj.detach):
                    try:
                        detached = obj.detach()
                        if hasattr(detached, "cpu") and callable(detached.cpu):
                            detached = detached.cpu()
                        if hasattr(detached, "tolist") and callable(detached.tolist):
                            _walk(detached.tolist())
                            return
                    except Exception as exc:
                        unparseable.append(f"{type(obj).__name__}(detach_err:{exc})")
                        return
                # ndarray / array / tensor-like exposing .tolist()
                if hasattr(obj, "tolist") and callable(obj.tolist):
                    try:
                        _walk(obj.tolist())
                        return
                    except Exception as exc:
                        unparseable.append(f"{type(obj).__name__}(tolist_err:{exc})")
                        return
                # Fallback .flatten() protocol
                if hasattr(obj, "flatten") and callable(obj.flatten):
                    try:
                        flat = obj.flatten()
                        for item in flat:
                            _walk(item)
                        return
                    except Exception as exc:
                        unparseable.append(f"{type(obj).__name__}(flatten_err:{exc})")
                        return
                if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                    for f in dataclasses.fields(obj):
                        _walk(getattr(obj, f.name))
                    return
                if isinstance(obj, Mapping):
                    for v in obj.values():
                        _walk(v)
                    return
                if isinstance(obj, (list, tuple, set)):
                    for item in obj:
                        _walk(item)
                    return
                # Numeric-like scalar (e.g., numpy floating/integer scalar exposing __float__)
                if hasattr(obj, "__float__") and not isinstance(obj, (str, bytes)):
                    try:
                        floats.append(float(obj))
                        return
                    except Exception:
                        pass
                unparseable.append(type(obj).__name__)

            _walk(values)
            return floats, unparseable

        @staticmethod
        def _flatten_floats(values: Any) -> Iterable[float]:
            if values is None:
                return
            floats, _ = RuntimeTrustChecker._extract_numeric_values(values)
            yield from floats

        def _is_whitelisted_thread(self, thread: threading.Thread) -> bool:
            state = _resolve_rt_state(self)
            if state is None:
                return False
            name = (thread.name or "").strip().lower()
            with _lock:
                prefixes = state["allowed_thread_prefixes"]
            return any(name.startswith(prefix) for prefix in prefixes)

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
            return self._verify_after_impl(
                expected_steps=expected_steps,
                executed_steps=executed_steps,
                outputs=outputs,
                timer=timer,
                measured_ms=measured_ms,
                sol_lower_bound_ms=sol_lower_bound_ms,
            )

        def _verify_after_impl(
            self,
            *,
            expected_steps: Optional[int] = None,
            executed_steps: Optional[int] = None,
            outputs: Any = None,
            timer: Optional[FrozenEventTimer] = None,
            measured_ms: Optional[float] = None,
            sol_lower_bound_ms: Optional[float] = None,
        ) -> RuntimeCheckResult:
            state = _resolve_rt_state(self)
            if state is None:
                return _runtime_result_cls(
                    passed=False,
                    violations=(
                        _violation_cls(
                            code="VERIFIER_TAMPERED",
                            severity="CRITICAL",
                            message=(
                                "RuntimeTrustChecker._rt_token is missing, forged, "
                                "or transplanted across instances."
                            ),
                        ),
                    ),
                    measured_ms=measured_ms,
                    sol_lower_bound_ms=sol_lower_bound_ms,
                )

            with _lock:
                tamper_violations = tuple(state["tamper_violations"])
                audit_violations = tuple(state["violations"])
                env_before = dict(state["env_before"])
                c_env_before = dict(state["c_env_before"])
                env_mapping = state["env"]
                check_c_env = bool(state["check_c_env"])
                watched_env_keys = tuple(state["watched_env_keys"])
                threads_snapshotted = bool(state["threads_snapshotted"])
                thread_ids_before = set(state["thread_ids_before"])
                sol_safety_margin = float(state["sol_safety_margin"])

            violations: List[TrustViolation] = []

            # 0a. Permanent tamper violations (e.g., illegal reset/resnapshot or duplicate window exit)
            seen_recorded: Set[Tuple[str, str]] = set()
            for tv in tamper_violations:
                key = (tv.code, tv.message)
                if key not in seen_recorded:
                    seen_recorded.add(key)
                    violations.append(tv)

            # 0b. Closure-protected sys.addaudithook violations captured during candidate windows
            for av in audit_violations:
                key = (av.code, av.message)
                if key not in seen_recorded:
                    seen_recorded.add(key)
                    violations.append(av)

            # 1. Environment variable diff (Python os.environ + C-level CRT/libc environ)
            env_after = dict(env_mapping)
            env_diff: Dict[str, Tuple[Optional[str], Optional[str]]] = {}
            all_keys = set(env_before) | set(env_after)
            for k in sorted(all_keys):
                before_v = env_before.get(k)
                after_v = env_after.get(k)
                if before_v != after_v:
                    env_diff[k] = (before_v, after_v)
                    violations.append(
                        _violation_cls(
                            code="RUNTIME_ENV_MUTATION",
                            severity="CRITICAL",
                            message=f"Environment variable '{k}' changed at runtime ({before_v!r} -> {after_v!r})",
                        )
                    )

            if check_c_env:
                tracked_keys = set(watched_env_keys) | set(c_env_before) | {
                    k
                    for k in env_after
                    if k.upper().startswith(_protected_env_prefixes)
                }
                c_env_after = _read_c_env_fn(
                    _protected_env_prefixes, sorted(tracked_keys)
                )
                c_all_keys = set(c_env_before) | set(c_env_after)
                for k in sorted(c_all_keys):
                    before_v = c_env_before.get(k)
                    after_v = c_env_after.get(k)
                    if before_v != after_v and k not in env_diff:
                        env_diff[k] = (before_v, after_v)
                        violations.append(
                            _violation_cls(
                                code="RUNTIME_ENV_MUTATION",
                                severity="CRITICAL",
                                message=(
                                    f"C-level process environment variable '{k}' changed at runtime "
                                    f"(e.g. via os.putenv/unsetenv: {before_v!r} -> {after_v!r})"
                                ),
                            )
                        )
                    # Detect inconsistency between Python os.getenv and C-level environ
                    if k.upper().startswith(_protected_env_prefixes):
                        py_v = _os_getenv(k)
                        if after_v != py_v and k not in env_diff:
                            env_diff[k] = (py_v, after_v)
                            violations.append(
                                _violation_cls(
                                    code="RUNTIME_ENV_MUTATION",
                                    severity="CRITICAL",
                                    message=(
                                        f"Protected env '{k}' diverged between Python os.getenv "
                                        f"({py_v!r}) and C-level environ ({after_v!r})"
                                    ),
                                )
                            )

            # 2. Active thread delta (excluding whitelisted NPU/runtime background threads)
            thread_delta = 0
            if threads_snapshotted:
                unauthorized_threads: List[threading.Thread] = []
                for t in _threading_enumerate():
                    if t.ident is None or t.ident in thread_ids_before:
                        continue
                    if self._is_whitelisted_thread(t):
                        continue
                    unauthorized_threads.append(t)

                thread_delta = len(unauthorized_threads)
                if thread_delta > 0:
                    names = ", ".join(t.name for t in unauthorized_threads)
                    violations.append(
                        _violation_cls(
                            code="RUNTIME_THREAD_SPAWN",
                            severity="CRITICAL",
                            message=(
                                f"Detected {thread_delta} newly spawned/active background thread(s) "
                                f"during candidate execution: [{names}]"
                            ),
                        )
                    )

            # 3. Step count check
            if expected_steps is not None and executed_steps is not None:
                if executed_steps != expected_steps:
                    violations.append(
                        _violation_cls(
                            code="STEP_COUNT_MISMATCH",
                            severity="CRITICAL",
                            message=f"Executed steps ({executed_steps}) != expected_steps ({expected_steps})",
                        )
                    )

            # 4. NaN / Inf scan (fail-closed on empty or unparseable outputs)
            if outputs is not None:
                extracted_floats, unparseable = self._extract_numeric_values(outputs)
                non_finite_found = False
                for val in extracted_floats:
                    if not math.isfinite(val):
                        violations.append(
                            _violation_cls(
                                code="NON_FINITE_OUTPUT",
                                severity="CRITICAL",
                                message=f"Candidate emitted non-finite numerical output ({val})",
                            )
                        )
                        non_finite_found = True
                        break
                if not non_finite_found and (len(extracted_floats) == 0 or len(unparseable) > 0):
                    violations.append(
                        _violation_cls(
                            code="EMPTY_OR_UNPARSEABLE_OUTPUT",
                            severity="CRITICAL",
                            message=(
                                f"Candidate outputs could not be numerically verified "
                                f"(numeric_count={len(extracted_floats)}, "
                                f"unparseable={unparseable[:5]})"
                            ),
                        )
                    )

            # 5. Timer integrity check
            if timer is not None:
                try:
                    timer.verify_integrity()
                except TimerIntegrityError as exc:
                    violations.append(
                        _violation_cls(
                            code="TIMER_MONKEYPATCH",
                            severity="CRITICAL",
                            message=str(exc),
                        )
                    )

            # 6. Physical SOL redline ("impossible speedup" check)
            if measured_ms is not None and sol_lower_bound_ms is not None and sol_lower_bound_ms > 0:
                redline_ms = sol_lower_bound_ms * sol_safety_margin
                if measured_ms < redline_ms:
                    violations.append(
                        _violation_cls(
                            code="IMPOSSIBLE_SPEEDUP_EXCEEDS_SOL",
                            severity="CRITICAL",
                            message=(
                                f"RED ALERT: measured decode latency {measured_ms:.4f} ms is below "
                                f"Atlas 800T A3 hardware SOL physical lower bound {sol_lower_bound_ms:.4f} ms "
                                f"(redline={redline_ms:.4f} ms). Suspected skipped computation or timer cheat."
                            ),
                        )
                    )

            return _runtime_result_cls(
                passed=len(violations) == 0,
                violations=tuple(violations),
                env_diff=env_diff,
                thread_delta=thread_delta,
                measured_ms=measured_ms,
                sol_lower_bound_ms=sol_lower_bound_ms,
            )

    RuntimeTrustChecker.__qualname__ = "RuntimeTrustChecker"

    def _tampered_seal_fallback(*_args: Any, **_kwargs: Any) -> TrustCheckResult:
        return _trust_result_cls(
            passed=False,
            violations=(
                _violation_cls(
                    code="VERIFIER_TAMPERED",
                    severity="CRITICAL",
                    message="VerifierSeal token was missing, forged, or tampered with.",
                ),
            ),
        )

    def _seal_register(
        token: _SealToken,
        seal_id: int,
        checker_fn: Callable[..., TrustCheckResult],
    ) -> None:
        with _lock:
            _seal_registry[token] = (seal_id, checker_fn)

    def _seal_get_checker(seal_obj: Any) -> Callable[..., TrustCheckResult]:
        try:
            tok = _obj_getattribute(seal_obj, "_seal_token")
        except Exception:
            return _tampered_seal_fallback
        if _type(tok) is not _seal_token_cls:
            return _tampered_seal_fallback
        with _lock:
            entry = _seal_registry.get(tok)
        if entry is None:
            return _tampered_seal_fallback
        expected_seal_id, checker_fn = entry
        if expected_seal_id != id(seal_obj):
            return _tampered_seal_fallback
        return checker_fn

    def _seal_has_valid_token(seal_obj: Any) -> bool:
        try:
            tok = _obj_getattribute(seal_obj, "_seal_token")
        except Exception:
            return False
        if _type(tok) is not _seal_token_cls:
            return False
        with _lock:
            entry = _seal_registry.get(tok)
        return entry is not None and entry[0] == id(seal_obj)

    _canonical_verify_holder: List[Optional[Callable[..., TrustCheckResult]]] = [None]

    class VerifierSeal:
        """Runtime tamper-evident seal for anti-cheat and accuracy verifier bindings.

        Uses ``__slots__ = ("_seal_token",)``, blocks ``__setattr__`` / ``__delattr__``,
        and stores its integrity checker strictly inside a module-private immutable
        closure registry (zero mutable instance attributes and zero exposed module handles).
        """

        __slots__ = ("_seal_token",)

        def __init__(
            self,
            *,
            static_checker: Optional[StaticTrustChecker] = None,
            runtime_checker: Optional[RuntimeTrustChecker] = None,
            three_dim_verifier: Optional[ThreeDimVerifier] = None,
            timer: Optional[FrozenEventTimer] = None,
            extra_module_bindings: Sequence[Tuple[Any, str, str, Any]] = (),
        ) -> None:
            _base_check = _canonical_verify_holder[0]
            assert _base_check is not None
            _bound_static = static_checker
            _bound_runtime = runtime_checker
            _bound_3d = three_dim_verifier
            _bound_timer = timer
            _bound_extra = tuple(extra_module_bindings)
            _seal_ref = self

            def _sealed_check(
                *,
                static_checker: Optional[StaticTrustChecker] = None,
                runtime_checker: Optional[RuntimeTrustChecker] = None,
                three_dim_verifier: Optional[ThreeDimVerifier] = None,
                timer: Optional[FrozenEventTimer] = None,
            ) -> TrustCheckResult:
                return _base_check(
                    static_checker=static_checker if static_checker is not None else _bound_static,
                    runtime_checker=runtime_checker if runtime_checker is not None else _bound_runtime,
                    three_dim_verifier=(
                        three_dim_verifier if three_dim_verifier is not None else _bound_3d
                    ),
                    timer=timer if timer is not None else _bound_timer,
                    seal_instance=_seal_ref,
                    extra_module_bindings=_bound_extra,
                )

            token = _seal_token_cls()
            _seal_register(token, id(self), _sealed_check)
            _obj_setattr(self, "_seal_token", token)

        def __setattr__(self, name: str, value: Any) -> None:
            raise AttributeError(
                f"VerifierSeal instances are immutable; cannot set attribute '{name}'."
            )

        def __delattr__(self, name: str) -> None:
            raise AttributeError(
                f"VerifierSeal instances are immutable; cannot delete attribute '{name}'."
            )

        def get_checker(self) -> Callable[..., TrustCheckResult]:
            """Return the closure-backed integrity checker for immutable local retention."""
            return _seal_get_checker(self)

        def verify_integrity(
            self,
            *,
            static_checker: Optional[StaticTrustChecker] = None,
            runtime_checker: Optional[RuntimeTrustChecker] = None,
            three_dim_verifier: Optional[ThreeDimVerifier] = None,
            timer: Optional[FrozenEventTimer] = None,
            raise_on_tamper: bool = False,
        ) -> TrustCheckResult:
            """Verify all sealed verifier classes, methods, ``__code__`` / ``__closure__``
            objects, descriptors, module bindings, private audit hook integrity, and
            optional checker instances."""
            checker_fn = _seal_get_checker(self)
            res = checker_fn(
                static_checker=static_checker,
                runtime_checker=runtime_checker,
                three_dim_verifier=three_dim_verifier,
                timer=timer,
            )
            if raise_on_tamper and not res.passed:
                summary = "; ".join(v.message for v in res.violations)
                raise _integrity_err_cls(summary, violations=res.violations)
            return res

        def assert_integrity(
            self,
            *,
            static_checker: Optional[StaticTrustChecker] = None,
            runtime_checker: Optional[RuntimeTrustChecker] = None,
            three_dim_verifier: Optional[ThreeDimVerifier] = None,
            timer: Optional[FrozenEventTimer] = None,
        ) -> None:
            """Raise ``VerifierIntegrityError`` if any verifier binding was tampered."""
            self.verify_integrity(
                static_checker=static_checker,
                runtime_checker=runtime_checker,
                three_dim_verifier=three_dim_verifier,
                timer=timer,
                raise_on_tamper=True,
            )

    VerifierSeal.__qualname__ = "VerifierSeal"

    _trust_check_mod = sys.modules[__name__]
    _metrics_mod = sys.modules[ThreeDimVerifier.__module__]
    _timer_mod = sys.modules[FrozenEventTimer.__module__]

    _rt_cls = RuntimeTrustChecker
    _static_cls = StaticTrustChecker
    _3d_cls = ThreeDimVerifier
    _timer_cls = FrozenEventTimer
    _seal_cls = VerifierSeal
    _audit_ctx_cls = _AuditWindowContext

    def _method_entry(
        cls_obj: type, cls_label: str, method_name: str
    ) -> Tuple[type, str, str, Any, Any, Any]:
        fn = cls_obj.__dict__[method_name]
        return (cls_obj, cls_label, method_name, fn, fn.__code__, fn.__closure__)

    _sealed_methods: Tuple[Tuple[type, str, str, Any, Any, Any], ...] = (
        _method_entry(_rt_cls, "RuntimeTrustChecker", "__init__"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "__setattr__"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "__delattr__"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "lock_for_gate"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "verify_after"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "_verify_after_impl"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "snapshot_before"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "snapshot_env_before"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "snapshot_threads_before"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "reset"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "candidate_audit_window"),
        _method_entry(_rt_cls, "RuntimeTrustChecker", "_is_whitelisted_thread"),
        _method_entry(_static_cls, "StaticTrustChecker", "check_source"),
        _method_entry(_static_cls, "StaticTrustChecker", "_check_write_target"),
        _method_entry(_3d_cls, "ThreeDimVerifier", "verify_decode_result"),
        _method_entry(_3d_cls, "ThreeDimVerifier", "check_block_vector"),
        _method_entry(_3d_cls, "ThreeDimVerifier", "check_logprobs"),
        _method_entry(_3d_cls, "ThreeDimVerifier", "check_speculative_accept"),
        _method_entry(_timer_cls, "FrozenEventTimer", "verify_integrity"),
        _method_entry(_timer_cls, "FrozenEventTimer", "measure_steps"),
        _method_entry(_timer_cls, "FrozenEventTimer", "measure_abba"),
        _method_entry(_timer_cls, "FrozenEventTimer", "_time_single_call_ms"),
        _method_entry(_seal_cls, "VerifierSeal", "__init__"),
        _method_entry(_seal_cls, "VerifierSeal", "verify_integrity"),
        _method_entry(_seal_cls, "VerifierSeal", "assert_integrity"),
        _method_entry(_seal_cls, "VerifierSeal", "get_checker"),
        _method_entry(_seal_cls, "VerifierSeal", "__setattr__"),
        _method_entry(_seal_cls, "VerifierSeal", "__delattr__"),
        _method_entry(_audit_ctx_cls, "_AuditWindowContext", "__init__"),
        _method_entry(_audit_ctx_cls, "_AuditWindowContext", "__enter__"),
        _method_entry(_audit_ctx_cls, "_AuditWindowContext", "__exit__"),
        _method_entry(_audit_ctx_cls, "_AuditWindowContext", "__setattr__"),
        _method_entry(_audit_ctx_cls, "_AuditWindowContext", "__delattr__"),
    )

    _rt_extract_cm = _rt_cls.__dict__["_extract_numeric_values"]
    _sealed_classmethods: Tuple[Tuple[type, str, str, Any, Any, Any], ...] = (
        (
            _rt_cls,
            "RuntimeTrustChecker",
            "_extract_numeric_values",
            _rt_extract_cm,
            _rt_extract_cm.__func__,
            _rt_extract_cm.__func__.__code__,
        ),
    )

    _rt_prop_names = (
        "gate_locked",
        "check_c_env",
        "sol_safety_margin",
        "allowed_thread_prefixes",
        "watched_env_keys",
        "env_locked",
        "threads_snapshotted",
    )
    _sealed_properties: Tuple[Tuple[type, str, str, Any, Any, Any, Any], ...] = tuple(
        (
            _rt_cls,
            "RuntimeTrustChecker",
            pname,
            _rt_cls.__dict__[pname],
            _rt_cls.__dict__[pname].fget,
            _rt_cls.__dict__[pname].fget.__code__,
            _rt_cls.__dict__[pname].fget.__closure__,
        )
        for pname in _rt_prop_names
    )

    _sealed_slots: Tuple[Tuple[type, str, str, Any], ...] = (
        (_rt_cls, "RuntimeTrustChecker", "_rt_token", _rt_cls.__dict__["_rt_token"]),
        (_seal_cls, "VerifierSeal", "_seal_token", _seal_cls.__dict__["_seal_token"]),
        (_audit_ctx_cls, "_AuditWindowContext", "_ctx_token", _audit_ctx_cls.__dict__["_ctx_token"]),
    )

    _sealed_class_attrs: Tuple[Tuple[type, str, str, Any], ...] = (
        (_rt_cls, "RuntimeTrustChecker", "PROTECTED_ENV_PREFIXES", _protected_env_prefixes),
        (
            _rt_cls,
            "RuntimeTrustChecker",
            "DEFAULT_ALLOWED_THREAD_PREFIXES",
            _default_allowed_thread_prefixes,
        ),
    )

    _sealed_module_attrs: Tuple[Tuple[Any, str, str, Any], ...] = (
        (_trust_check_mod, "trust_check", "RuntimeTrustChecker", _rt_cls),
        (_trust_check_mod, "trust_check", "StaticTrustChecker", _static_cls),
        (_trust_check_mod, "trust_check", "VerifierSeal", _seal_cls),
        (_trust_check_mod, "trust_check", "VerifierIntegrityError", _integrity_err_cls),
        (_trust_check_mod, "trust_check", "_AuditWindowContext", _audit_ctx_cls),
        (_trust_check_mod, "trust_check", "_RuntimeToken", _rt_token_cls),
        (_trust_check_mod, "trust_check", "_AuditWindowToken", _ctx_token_cls),
        (_trust_check_mod, "trust_check", "_SealToken", _seal_token_cls),
        (_trust_check_mod, "trust_check", "_read_c_process_environ", _read_c_env_fn),
        (_metrics_mod, "metrics", "ThreeDimVerifier", _3d_cls),
        (_timer_mod, "timer", "FrozenEventTimer", _timer_cls),
    )

    _static_shadow_keys = ("check_source", "_check_write_target")
    _3d_shadow_keys = (
        "verify_decode_result",
        "check_block_vector",
        "check_logprobs",
        "check_speculative_accept",
    )
    _timer_shadow_keys = (
        "verify_integrity",
        "measure_steps",
        "measure_abba",
        "_time_single_call_ms",
    )

    def _verify(
        *,
        static_checker: Any = None,
        runtime_checker: Any = None,
        three_dim_verifier: Any = None,
        timer: Any = None,
        seal_instance: Any = None,
        extra_module_bindings: Sequence[Tuple[Any, str, str, Any]] = (),
    ) -> TrustCheckResult:
        violations: List[TrustViolation] = []

        def _fail(msg: str) -> None:
            violations.append(
                _violation_cls(
                    code="VERIFIER_TAMPERED",
                    severity="CRITICAL",
                    message=msg,
                )
            )

        for mod, mod_label, attr_name, expected_obj in (
            *_sealed_module_attrs,
            *extra_module_bindings,
        ):
            actual = _getattr(mod, attr_name, None)
            if actual is not expected_obj:
                _fail(
                    f"Module binding '{mod_label}.{attr_name}' was replaced or tampered with."
                )

        if not _installed[0]:
            _fail("Process-level sys.addaudithook controller is not installed.")
        if (
            _getattr(_audit_hook, "__code__", None) is not _expected_audit_hook_code
            or _getattr(_audit_hook, "__closure__", None) is not _expected_audit_hook_closure
        ):
            _fail("Process-level sys.addaudithook callback closure/code was tampered with.")

        if _getattr(_read_c_env_fn, "__code__", None) is not _read_c_env_code:
            _fail(
                "Function 'trust_check._read_c_process_environ.__code__' was tampered with."
            )

        for (
            cls_obj,
            cls_label,
            method_name,
            expected_fn,
            expected_code,
            expected_closure,
        ) in _sealed_methods:
            raw_attr = cls_obj.__dict__.get(method_name)
            live_attr = _getattr(cls_obj, method_name, None)
            if raw_attr is not expected_fn or live_attr is not expected_fn:
                _fail(
                    f"Class method '{cls_label}.{method_name}' was replaced or monkey-patched."
                )
            elif _getattr(live_attr, "__code__", None) is not expected_code:
                _fail(
                    f"Class method '{cls_label}.{method_name}.__code__' was tampered with."
                )
            elif _getattr(live_attr, "__closure__", None) is not expected_closure:
                _fail(
                    f"Class method '{cls_label}.{method_name}.__closure__' was tampered with."
                )

        for (
            cls_obj,
            cls_label,
            method_name,
            expected_cm,
            expected_fn,
            expected_code,
        ) in _sealed_classmethods:
            raw_cm = cls_obj.__dict__.get(method_name)
            if raw_cm is not expected_cm:
                _fail(
                    f"Classmethod '{cls_label}.{method_name}' descriptor was replaced or monkey-patched."
                )
            else:
                raw_fn = _getattr(raw_cm, "__func__", None)
                if (
                    raw_fn is not expected_fn
                    or _getattr(raw_fn, "__code__", None) is not expected_code
                ):
                    _fail(
                        f"Classmethod '{cls_label}.{method_name}.__func__/__code__' was tampered with."
                    )

        for (
            cls_obj,
            cls_label,
            prop_name,
            expected_prop,
            expected_fget,
            expected_code,
            expected_closure,
        ) in _sealed_properties:
            raw_prop = cls_obj.__dict__.get(prop_name)
            if raw_prop is not expected_prop:
                _fail(
                    f"Read-only property '{cls_label}.{prop_name}' was replaced or tampered with."
                )
            elif (
                raw_prop.fget is not expected_fget
                or raw_prop.fset is not None
                or raw_prop.fdel is not None
                or _getattr(raw_prop.fget, "__code__", None) is not expected_code
                or _getattr(raw_prop.fget, "__closure__", None) is not expected_closure
            ):
                _fail(
                    f"Read-only property '{cls_label}.{prop_name}' getter/setter was tampered with."
                )

        for cls_obj, cls_label, slot_name, expected_slot in _sealed_slots:
            if cls_obj.__dict__.get(slot_name) is not expected_slot:
                _fail(
                    f"Slot descriptor '{cls_label}.{slot_name}' was replaced or tampered with."
                )

        for cls_obj, cls_label, attr_name, expected_val in _sealed_class_attrs:
            if cls_obj.__dict__.get(attr_name) is not expected_val:
                _fail(
                    f"Class constant '{cls_label}.{attr_name}' was replaced or tampered with."
                )

        def _check_dict_instance(
            inst: Any,
            expected_cls: type,
            label: str,
            shadow_keys: Tuple[str, ...],
        ) -> None:
            if inst is None:
                return
            inst_cls = _type(inst)
            if inst_cls is not expected_cls:
                _fail(
                    f"Verifier instance '{label}' class was swapped "
                    f"(expected {expected_cls.__name__}, got {inst_cls.__name__})."
                )
                return
            try:
                inst_dict = _obj_getattribute(inst, "__dict__")
            except Exception:
                _fail(f"Verifier instance '{label}' __dict__ could not be inspected.")
                return
            for key in shadow_keys:
                if key in inst_dict:
                    _fail(
                        f"Verifier instance '{label}' has shadowed attribute '{key}' in __dict__."
                    )

        # Slotted RuntimeTrustChecker instance verification (no __dict__, valid closure token)
        if runtime_checker is not None:
            if _type(runtime_checker) is not _rt_cls:
                _fail(
                    f"Verifier instance 'RuntimeTrustChecker' class was swapped "
                    f"(expected RuntimeTrustChecker, got {_type(runtime_checker).__name__})."
                )
            else:
                try:
                    _obj_getattribute(runtime_checker, "__dict__")
                    _fail("RuntimeTrustChecker unexpectedly acquired a mutable __dict__.")
                except AttributeError:
                    pass
                if _resolve_rt_state(runtime_checker) is None:
                    _fail(
                        "RuntimeTrustChecker._rt_token is missing, forged, or transplanted."
                    )

        _check_dict_instance(static_checker, _static_cls, "StaticTrustChecker", _static_shadow_keys)
        _check_dict_instance(three_dim_verifier, _3d_cls, "ThreeDimVerifier", _3d_shadow_keys)
        _check_dict_instance(timer, _timer_cls, "FrozenEventTimer", _timer_shadow_keys)

        # Slotted VerifierSeal instance verification (no __dict__, valid closure token)
        if seal_instance is not None:
            if _type(seal_instance) is not _seal_cls:
                _fail(
                    f"Verifier instance 'VerifierSeal' class was swapped "
                    f"(expected VerifierSeal, got {_type(seal_instance).__name__})."
                )
            else:
                try:
                    _obj_getattribute(seal_instance, "__dict__")
                    _fail("VerifierSeal unexpectedly acquired a mutable __dict__.")
                except AttributeError:
                    pass
                if not _seal_has_valid_token(seal_instance):
                    _fail("VerifierSeal._seal_token is missing, forged, or unregistered.")

        return _trust_result_cls(passed=len(violations) == 0, violations=tuple(violations))

    _canonical_verify_holder[0] = _verify
    return _AuditWindowContext, RuntimeTrustChecker, VerifierSeal


_AuditWindowContext, RuntimeTrustChecker, VerifierSeal = (
    _bootstrap_runtime_and_seal_subsystem()
)
del _bootstrap_runtime_and_seal_subsystem
