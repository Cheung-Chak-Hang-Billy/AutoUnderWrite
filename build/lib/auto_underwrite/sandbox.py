"""A small sandbox for LLM-generated pricing code.

This is a research-grade guard, not a hardened security boundary. It combines
AST checks, restricted builtins, a restricted import hook, and a timeout. For
untrusted code in production, run the executor in a separate container.
"""

from __future__ import annotations

import ast
import builtins
import math
import signal
import threading
from typing import Any, Dict, List, Optional


class SandboxError(RuntimeError):
    pass


FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "os",
    "sys",
    "subprocess",
    "socket",
    "requests",
    "urllib",
    "pathlib",
    "shutil",
    "pickle",
    "marshal",
    "ctypes",
    "importlib",
}

FORBIDDEN_ATTRS = {
    "system",
    "popen",
    "read",
    "readline",
    "readlines",
    "write",
    "writelines",
    "open",
    "remove",
    "unlink",
    "rmdir",
    "mkdir",
    "makedirs",
    "chdir",
    "getenv",
    "environ",
    "exec",
    "eval",
    "compile",
    "__globals__",
    "__builtins__",
    "__subclasses__",
    "__mro__",
    "__bases__",
    "import_module",
    "load",
    "loads",
    "dump",
    "dumps",
    "read_csv",
    "read_pickle",
    "to_csv",
    "save",
    "savetxt",
    "loadtxt",
    "fromfile",
    "tofile",
    "memmap",
}

ALLOWED_IMPORT_ROOTS = {"math", "numpy", "scipy", "statistics"}

ALLOWED_BUILTINS = {
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "max",
    "min",
    "pow",
    "range",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "ZeroDivisionError",
    "ArithmeticError",
    "True",
    "False",
    "None",
}


def _module_allowed(name: str) -> bool:
    root = name.split(".")[0]
    return root in ALLOWED_IMPORT_ROOTS


class _Validator(ast.NodeVisitor):
    def __init__(self) -> None:
        self.issues: List[str] = []

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            if not _module_allowed(alias.name):
                self.issues.append(f"import not allowed: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        module = node.module or ""
        if not _module_allowed(module):
            self.issues.append(f"import not allowed: {module}")
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:  # noqa: N802
        if node.id in FORBIDDEN_NAMES:
            self.issues.append(f"forbidden name: {node.id}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        if node.attr in FORBIDDEN_ATTRS or node.attr.startswith("__"):
            self.issues.append(f"forbidden attribute: {node.attr}")
        self.generic_visit(node)


def validate_code(
    code: str,
    function_name: str = "compute_moments",
    targets: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Return a list of static validation issues. Empty means acceptable."""

    issues: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]

    validator = _Validator()
    validator.visit(tree)
    issues.extend(validator.issues)

    functions = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if function_name not in functions:
        # Accept the two common aliases so the caller can be flexible.
        aliases = {"compute_moments", "simulate_moments", "compute_premiums"}
        if not (aliases & functions):
            issues.append(f"missing required function: {function_name}")

    if targets:
        issues.extend(scan_target_leakage(code, targets))
    return issues


def scan_target_leakage(
    code: str, targets: Dict[str, float], rel_tol: float = 1e-6
) -> List[str]:
    """Flag numeric or string constants that equal a target value."""

    issues: List[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return issues
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            value = node.value
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                for name, target in targets.items():
                    if target == 0:
                        continue
                    if abs(float(value) - float(target)) <= rel_tol * abs(float(target)):
                        issues.append(
                            f"possible target constant {value} for {name} "
                            f"(line {getattr(node, 'lineno', '?')})"
                        )
            elif isinstance(value, str):
                for name, target in targets.items():
                    if str(target) in value:
                        issues.append(
                            f"possible target string {target} for {name} "
                            f"(line {getattr(node, 'lineno', '?')})"
                        )
    return issues


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    if level != 0:
        raise SandboxError("relative imports are not allowed")
    if not _module_allowed(name):
        raise SandboxError(f"import not allowed: {name}")
    return builtins.__import__(name, globals_, locals_, fromlist, level)


def _safe_builtins() -> Dict[str, Any]:
    safe = {name: getattr(builtins, name) for name in ALLOWED_BUILTINS}
    safe["__import__"] = _safe_import
    return safe


class SafeExecutor:
    """Compile and execute a generated model under the static guard."""

    def __init__(
        self,
        code: str,
        function_name: str = "compute_moments",
        targets: Optional[Dict[str, float]] = None,
    ) -> None:
        self.code = code
        self.function_name = function_name
        self.issues = validate_code(code, function_name, targets)
        if self.issues:
            raise SandboxError("; ".join(self.issues))
        self._namespace: Dict[str, Any] = {
            "__builtins__": _safe_builtins(),
            "__name__": "generated_model",
            "math": math,
        }
        try:
            import numpy as np

            self._namespace["np"] = np
        except Exception:
            pass
        compiled = compile(code, "<generated_model>", "exec")
        exec(compiled, self._namespace, self._namespace)  # noqa: S102
        self._function = self._resolve_function()

    def _resolve_function(self) -> Any:
        if self.function_name in self._namespace:
            return self._namespace[self.function_name]
        for alias in ("compute_moments", "simulate_moments", "compute_premiums"):
            if alias in self._namespace:
                return self._namespace[alias]
        raise SandboxError(f"missing required function: {self.function_name}")

    def call(
        self, params: Dict[str, float], inputs: Dict[str, Any], timeout: float = 10.0
    ) -> Dict[str, float]:
        if timeout <= 0:
            return self._call(params, inputs)

        if threading.current_thread() is not threading.main_thread():
            return self._call(params, inputs)

        previous = signal.getsignal(signal.SIGALRM)

        def _handler(signum: int, frame: Any) -> None:
            raise SandboxError(f"model execution timed out after {timeout}s")

        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            return self._call(params, inputs)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous)

    def _call(self, params: Dict[str, float], inputs: Dict[str, Any]) -> Dict[str, float]:
        try:
            result = self._function(dict(params), dict(inputs))
        except Exception as exc:  # noqa: BLE001
            raise SandboxError(f"model raised {type(exc).__name__}: {exc}") from exc
        if not isinstance(result, dict):
            raise SandboxError("model must return a dictionary")
        outputs: Dict[str, float] = {}
        for key, value in result.items():
            try:
                outputs[str(key)] = float(value)
            except (TypeError, ValueError) as exc:
                raise SandboxError(f"non-numeric output for {key}: {value!r}") from exc
        return outputs
