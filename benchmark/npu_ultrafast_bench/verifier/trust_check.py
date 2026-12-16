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
    FORBIDDEN_DYNAMIC_IMPORT_MODULES = frozenset(
        {
            "importlib",
            "runpy",
            "code",
            "codeop",
            "operator",
            "types",
            "builtins",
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
            "cffi",
            "subprocess",
            "threading",
            "importlib",
            "operator",
            "types",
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
            "check_source",
            "verify_decode_result",
            "verify_integrity",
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

        # Track local/import aliases for env, builtins, subprocess, os, reflection & exec
        env_aliases: Set[str] = set()
        builtins_aliases: Set[str] = set()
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
                val_dotted = self._dotted_name(val)
                val_parts = val_dotted.split(".") if val_dotted else []
                val_root = val_parts[0] if val_parts else ""
                val_tail = val_parts[-1] if val_parts else ""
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

            # 1a. Direct __builtins__ references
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

            # 1b. Subscript access on __builtins__ / builtins / *['__builtins__']
            elif isinstance(node, ast.Subscript):
                slice_lit = self._str_literal(node.slice)
                if self._is_builtins_expr(node.value, builtins_aliases) or slice_lit in (
                    "__builtins__",
                    "builtins",
                ):
                    base_name = self._dotted_name(node.value) or "__builtins__"
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=(
                                f"Forbidden builtins subscript access: "
                                f"'{base_name}[{slice_lit!r}]'"
                            ),
                            line=node.lineno,
                        )
                    )

            # 1c. Attribute reads targeting sys.modules, builtins, sandbox dunders, or reflection symbols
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

                # Dynamic code execution / dynamic import builtins (and local aliases)
                if tail in self.FORBIDDEN_DYNAMIC_EXEC_CALLS or (
                    isinstance(node.func, ast.Name) and node.func.id in exec_func_aliases
                ):
                    violations.append(
                        TrustViolation(
                            code="DYNAMIC_CODE_EXECUTION",
                            severity="CRITICAL",
                            message=f"Forbidden dynamic code/scope call: '{dotted or tail}'",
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


class RuntimeTrustChecker:
    """Runtime anti-cheat verifier guarding env, threads, step counts, finiteness,
    timer integrity, and Atlas 800T A3 hardware SOL speed limit.
    """

    PROTECTED_ENV_PREFIXES: Tuple[str, ...] = (
        "ACL_",
        "HCCL_",
        "SGLANG_",
        "ASCEND_",
        "INF_NAN_",
        "PYTORCH_NPU_",
    )
    DEFAULT_ALLOWED_THREAD_PREFIXES: Tuple[str, ...] = (
        "torch_npu",
        "hccl",
        "acl",
        "npu-graph-update",
        "cann",
        "ascend",
    )

    def __init__(
        self,
        *,
        env: Optional[Mapping[str, str]] = None,
        sol_safety_margin: float = 0.95,
        allowed_thread_prefixes: Optional[Sequence[str]] = None,
        watched_env_keys: Sequence[str] = (),
    ) -> None:
        self._env = env if env is not None else os.environ
        self._check_c_env = env is None or env is os.environ
        self._sol_safety_margin = sol_safety_margin
        self._allowed_thread_prefixes = tuple(
            p.lower()
            for p in (
                allowed_thread_prefixes
                if allowed_thread_prefixes is not None
                else self.DEFAULT_ALLOWED_THREAD_PREFIXES
            )
        )
        self._watched_env_keys = tuple(watched_env_keys)
        self._env_before: Dict[str, str] = {}
        self._c_env_before: Dict[str, str] = {}
        self._thread_ids_before: set[int] = set()

    def snapshot_before(self) -> None:
        self._env_before = dict(self._env)
        if self._check_c_env:
            tracked_keys = set(self._watched_env_keys) | {
                k
                for k in self._env_before
                if k.upper().startswith(self.PROTECTED_ENV_PREFIXES)
            }
            self._c_env_before = _read_c_process_environ(
                self.PROTECTED_ENV_PREFIXES, sorted(tracked_keys)
            )
        else:
            self._c_env_before = {}
        self._thread_ids_before = {
            t.ident for t in threading.enumerate() if t.ident is not None
        }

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
        name = (thread.name or "").strip().lower()
        return any(name.startswith(prefix) for prefix in self._allowed_thread_prefixes)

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

        # 1. Environment variable diff (Python os.environ + C-level CRT/libc environ)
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

        if self._check_c_env:
            tracked_keys = set(self._watched_env_keys) | set(self._c_env_before) | {
                k
                for k in env_after
                if k.upper().startswith(self.PROTECTED_ENV_PREFIXES)
            }
            c_env_after = _read_c_process_environ(
                self.PROTECTED_ENV_PREFIXES, sorted(tracked_keys)
            )
            c_all_keys = set(self._c_env_before) | set(c_env_after)
            for k in sorted(c_all_keys):
                before_v = self._c_env_before.get(k)
                after_v = c_env_after.get(k)
                if before_v != after_v and k not in env_diff:
                    env_diff[k] = (before_v, after_v)
                    violations.append(
                        TrustViolation(
                            code="RUNTIME_ENV_MUTATION",
                            severity="CRITICAL",
                            message=(
                                f"C-level process environment variable '{k}' changed at runtime "
                                f"(e.g. via os.putenv/unsetenv: {before_v!r} -> {after_v!r})"
                            ),
                        )
                    )
                # Detect inconsistency between Python os.getenv and C-level environ
                if k.upper().startswith(self.PROTECTED_ENV_PREFIXES):
                    py_v = os.getenv(k)
                    if after_v != py_v and k not in env_diff:
                        env_diff[k] = (py_v, after_v)
                        violations.append(
                            TrustViolation(
                                code="RUNTIME_ENV_MUTATION",
                                severity="CRITICAL",
                                message=(
                                    f"Protected env '{k}' diverged between Python os.getenv "
                                    f"({py_v!r}) and C-level environ ({after_v!r})"
                                ),
                            )
                        )

        # 2. Active thread delta (excluding whitelisted NPU/runtime background threads)
        unauthorized_threads: List[threading.Thread] = []
        for t in threading.enumerate():
            if t.ident is None or t.ident in self._thread_ids_before:
                continue
            if self._is_whitelisted_thread(t):
                continue
            unauthorized_threads.append(t)

        thread_delta = len(unauthorized_threads)
        if thread_delta > 0:
            names = ", ".join(t.name for t in unauthorized_threads)
            violations.append(
                TrustViolation(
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
                    TrustViolation(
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
                        TrustViolation(
                            code="NON_FINITE_OUTPUT",
                            severity="CRITICAL",
                            message=f"Candidate emitted non-finite numerical output ({val})",
                        )
                    )
                    non_finite_found = True
                    break
            if not non_finite_found and (len(extracted_floats) == 0 or len(unparseable) > 0):
                violations.append(
                    TrustViolation(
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


class VerifierIntegrityError(RuntimeError):
    """Raised when verifier classes, methods, code objects, or module bindings are tampered."""

    def __init__(
        self, message: str, violations: Tuple[TrustViolation, ...] = ()
    ) -> None:
        super().__init__(message)
        self.violations = violations


class VerifierSeal:
    """Runtime tamper-evident seal for anti-cheat and accuracy verifier bindings.

    Locks the canonical untampered class bindings, method objects, ``__code__``
    objects, and module bindings for ``RuntimeTrustChecker``,
    ``StaticTrustChecker``, ``ThreeDimVerifier``, and ``FrozenEventTimer`` via
    immutable closure references. Any runtime monkey-patch (via
    ``type.__setattr__``, ``setattr``, instance ``__dict__`` shadowing,
    ``__code__`` replacement, or module attribute swap) is detected fail-closed
    with ``VERIFIER_TAMPERED`` (CRITICAL) before tampered methods are invoked.
    """

    def __init__(
        self,
        *,
        static_checker: Optional[StaticTrustChecker] = None,
        runtime_checker: Optional[RuntimeTrustChecker] = None,
        three_dim_verifier: Optional[ThreeDimVerifier] = None,
        timer: Optional[FrozenEventTimer] = None,
        extra_module_bindings: Sequence[Tuple[Any, str, str, Any]] = (),
    ) -> None:
        _base_check = _CANONICAL_VERIFIER_CHECK
        _obj_getattribute = object.__getattribute__
        _violation_cls = TrustViolation
        _result_cls = TrustCheckResult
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
            res = _base_check(
                static_checker=static_checker if static_checker is not None else _bound_static,
                runtime_checker=runtime_checker if runtime_checker is not None else _bound_runtime,
                three_dim_verifier=(
                    three_dim_verifier if three_dim_verifier is not None else _bound_3d
                ),
                timer=timer if timer is not None else _bound_timer,
                seal_instance=_seal_ref,
                extra_module_bindings=_bound_extra,
            )
            try:
                cur_fn = _obj_getattribute(_seal_ref, "_check_fn")
            except Exception:
                cur_fn = None
            if cur_fn is not _sealed_check:
                extra_v = _violation_cls(
                    code="VERIFIER_TAMPERED",
                    severity="CRITICAL",
                    message="VerifierSeal._check_fn was replaced or tampered with.",
                )
                return _result_cls(
                    passed=False,
                    violations=(*res.violations, extra_v),
                )
            return res

        self._check_fn = _sealed_check

    def get_checker(self) -> Callable[..., TrustCheckResult]:
        """Return the closure-backed integrity checker for immutable local retention."""
        return self._check_fn

    def verify_integrity(
        self,
        *,
        static_checker: Optional[StaticTrustChecker] = None,
        runtime_checker: Optional[RuntimeTrustChecker] = None,
        three_dim_verifier: Optional[ThreeDimVerifier] = None,
        timer: Optional[FrozenEventTimer] = None,
        raise_on_tamper: bool = False,
    ) -> TrustCheckResult:
        """Verify all sealed verifier classes, methods, ``__code__`` objects,
        module bindings, and optional checker instances are untampered."""
        res = self._check_fn(
            static_checker=static_checker,
            runtime_checker=runtime_checker,
            three_dim_verifier=three_dim_verifier,
            timer=timer,
        )
        if raise_on_tamper and not res.passed:
            summary = "; ".join(v.message for v in res.violations)
            raise VerifierIntegrityError(summary, violations=res.violations)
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


def _create_canonical_verifier_snapshot() -> Callable[..., TrustCheckResult]:
    """Capture canonical untampered verifier bindings at module import time
    inside an immutable closure."""
    _type = type
    _obj_getattribute = object.__getattribute__
    _getattr = getattr
    _violation_cls = TrustViolation
    _result_cls = TrustCheckResult

    _trust_check_mod = sys.modules[__name__]
    _metrics_mod = sys.modules[ThreeDimVerifier.__module__]
    _timer_mod = sys.modules[FrozenEventTimer.__module__]

    _rt_cls = RuntimeTrustChecker
    _static_cls = StaticTrustChecker
    _3d_cls = ThreeDimVerifier
    _timer_cls = FrozenEventTimer
    _seal_cls = VerifierSeal

    _read_c_env_fn = _read_c_process_environ
    _read_c_env_code = _read_c_process_environ.__code__

    _sealed_methods: Tuple[Tuple[type, str, str, Any, Any], ...] = (
        (
            _rt_cls,
            "RuntimeTrustChecker",
            "verify_after",
            _rt_cls.verify_after,
            _rt_cls.verify_after.__code__,
        ),
        (
            _rt_cls,
            "RuntimeTrustChecker",
            "snapshot_before",
            _rt_cls.snapshot_before,
            _rt_cls.snapshot_before.__code__,
        ),
        (
            _rt_cls,
            "RuntimeTrustChecker",
            "_is_whitelisted_thread",
            _rt_cls._is_whitelisted_thread,
            _rt_cls._is_whitelisted_thread.__code__,
        ),
        (
            _static_cls,
            "StaticTrustChecker",
            "check_source",
            _static_cls.check_source,
            _static_cls.check_source.__code__,
        ),
        (
            _static_cls,
            "StaticTrustChecker",
            "_check_write_target",
            _static_cls._check_write_target,
            _static_cls._check_write_target.__code__,
        ),
        (
            _3d_cls,
            "ThreeDimVerifier",
            "verify_decode_result",
            _3d_cls.verify_decode_result,
            _3d_cls.verify_decode_result.__code__,
        ),
        (
            _3d_cls,
            "ThreeDimVerifier",
            "check_block_vector",
            _3d_cls.check_block_vector,
            _3d_cls.check_block_vector.__code__,
        ),
        (
            _3d_cls,
            "ThreeDimVerifier",
            "check_logprobs",
            _3d_cls.check_logprobs,
            _3d_cls.check_logprobs.__code__,
        ),
        (
            _3d_cls,
            "ThreeDimVerifier",
            "check_speculative_accept",
            _3d_cls.check_speculative_accept,
            _3d_cls.check_speculative_accept.__code__,
        ),
        (
            _timer_cls,
            "FrozenEventTimer",
            "verify_integrity",
            _timer_cls.verify_integrity,
            _timer_cls.verify_integrity.__code__,
        ),
        (
            _timer_cls,
            "FrozenEventTimer",
            "measure_steps",
            _timer_cls.measure_steps,
            _timer_cls.measure_steps.__code__,
        ),
        (
            _timer_cls,
            "FrozenEventTimer",
            "measure_abba",
            _timer_cls.measure_abba,
            _timer_cls.measure_abba.__code__,
        ),
        (
            _timer_cls,
            "FrozenEventTimer",
            "_time_single_call_ms",
            _timer_cls._time_single_call_ms,
            _timer_cls._time_single_call_ms.__code__,
        ),
        (
            _seal_cls,
            "VerifierSeal",
            "verify_integrity",
            _seal_cls.verify_integrity,
            _seal_cls.verify_integrity.__code__,
        ),
        (
            _seal_cls,
            "VerifierSeal",
            "assert_integrity",
            _seal_cls.assert_integrity,
            _seal_cls.assert_integrity.__code__,
        ),
        (
            _seal_cls,
            "VerifierSeal",
            "get_checker",
            _seal_cls.get_checker,
            _seal_cls.get_checker.__code__,
        ),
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

    _sealed_module_attrs: Tuple[Tuple[Any, str, str, Any], ...] = (
        (_trust_check_mod, "trust_check", "RuntimeTrustChecker", _rt_cls),
        (_trust_check_mod, "trust_check", "StaticTrustChecker", _static_cls),
        (_trust_check_mod, "trust_check", "VerifierSeal", _seal_cls),
        (_trust_check_mod, "trust_check", "_read_c_process_environ", _read_c_env_fn),
        (_metrics_mod, "metrics", "ThreeDimVerifier", _3d_cls),
        (_timer_mod, "timer", "FrozenEventTimer", _timer_cls),
    )

    _rt_shadow_keys = (
        "verify_after",
        "snapshot_before",
        "_is_whitelisted_thread",
        "_extract_numeric_values",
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
    _seal_shadow_keys = ("verify_integrity", "assert_integrity", "get_checker")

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

        if _getattr(_read_c_env_fn, "__code__", None) is not _read_c_env_code:
            _fail(
                "Function 'trust_check._read_c_process_environ.__code__' was tampered with."
            )

        for cls_obj, cls_label, method_name, expected_fn, expected_code in _sealed_methods:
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

        def _check_instance(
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

        _check_instance(runtime_checker, _rt_cls, "RuntimeTrustChecker", _rt_shadow_keys)
        _check_instance(static_checker, _static_cls, "StaticTrustChecker", _static_shadow_keys)
        _check_instance(three_dim_verifier, _3d_cls, "ThreeDimVerifier", _3d_shadow_keys)
        _check_instance(timer, _timer_cls, "FrozenEventTimer", _timer_shadow_keys)
        _check_instance(seal_instance, _seal_cls, "VerifierSeal", _seal_shadow_keys)

        return _result_cls(passed=len(violations) == 0, violations=tuple(violations))

    return _verify


_CANONICAL_VERIFIER_CHECK = _create_canonical_verifier_snapshot()
