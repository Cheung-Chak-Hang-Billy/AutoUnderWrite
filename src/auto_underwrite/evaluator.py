"""Parameter optimization and robustness checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import RunConfig
from .sandbox import SafeExecutor, SandboxError
from .types import PuzzleSpec

try:
    from scipy.optimize import differential_evolution
except Exception:  # pragma: no cover
    differential_evolution = None


@dataclass
class OptimizationResult:
    params: Dict[str, float]
    outputs: Dict[str, float]
    loss: float
    success: bool
    robustness: bool
    evaluations: int = 0
    message: str = ""
    violations: List[str] = field(default_factory=list)


def _relative_squared_error(value: float, target: float) -> float:
    if target == 0:
        return (value - target) ** 2
    return ((value - target) / target) ** 2


class Evaluator:
    def __init__(
        self,
        spec: PuzzleSpec,
        puzzle: Any,
        run_config: Optional[RunConfig] = None,
        timeout: float = 10.0,
    ) -> None:
        self.spec = spec
        self.puzzle = puzzle
        self.run_config = run_config or RunConfig()
        self.timeout = timeout
        self.function_name = str(spec.metadata.get("function_name", "compute_moments"))
        self.targets = {t.name: t for t in spec.fit_targets}

    def _executor(self, code: str) -> SafeExecutor:
        target_values = {t.name: t.value for t in self.spec.targets}
        return SafeExecutor(code, self.function_name, target_values)

    def _entries(self, calibration: Dict[str, Any]) -> List[Dict[str, Any]]:
        entries = list(calibration.get("parameters", [])) if calibration else []
        if entries:
            return entries
        return [
            {
                "name": name,
                "bounds": bounds,
                "default": (float(bounds[0]) + float(bounds[1])) / 2.0,
            }
            for name, bounds in self.spec.parameter_bounds.items()
        ]

    def _defaults(self, entries: List[Dict[str, Any]]) -> Dict[str, float]:
        params = {}
        for entry in entries:
            name = entry["name"]
            bounds = entry.get("bounds") or self.spec.parameter_bounds.get(name, [0.0, 1.0])
            low, high = float(bounds[0]), float(bounds[1])
            value = entry.get("default", (low + high) / 2.0)
            params[name] = float(min(max(float(value), low), high))
        return params

    def _loss(
        self,
        params: Dict[str, float],
        executor: SafeExecutor,
        inputs: Dict[str, Any],
    ) -> Tuple[float, Dict[str, float], List[str]]:
        try:
            outputs = executor.call(params, inputs, timeout=self.timeout)
        except SandboxError:
            return 1e6, {}, ["model execution failed"]
        violations = self.puzzle.validate_outputs(outputs, params)
        loss = 0.0
        for name, target in self.targets.items():
            value = outputs.get(name)
            if value is None or not math.isfinite(float(value)):
                loss += 100.0 * float(target.weight)
                continue
            loss += float(target.weight) * _relative_squared_error(float(value), target.value)
        loss += 10.0 * len(violations)
        return float(loss), outputs, violations

    def _robustness(
        self, executor: SafeExecutor, entries: List[Dict[str, Any]], inputs: Dict[str, Any]
    ) -> bool:
        defaults = self._defaults(entries)
        test_cases = [defaults]
        for entry in entries:
            name = entry["name"]
            for value in entry.get("test_values", [])[:2]:
                candidate = dict(defaults)
                candidate[name] = float(value)
                test_cases.append(candidate)
        for case in test_cases:
            try:
                outputs = executor.call(case, inputs, timeout=self.timeout)
            except SandboxError:
                return False
            if any(not math.isfinite(float(v)) for v in outputs.values()):
                return False
        return True

    def optimize(
        self,
        code: str,
        calibration: Dict[str, Any],
        inputs: Dict[str, Any],
        seed: int = 42,
    ) -> OptimizationResult:
        try:
            executor = self._executor(code)
        except SandboxError as exc:
            return OptimizationResult({}, {}, 1e6, False, False, message=str(exc))

        entries = self._entries(calibration)
        defaults = self._defaults(entries)
        robustness = self._robustness(executor, entries, inputs)
        default_loss, default_outputs, default_violations = self._loss(
            defaults, executor, inputs
        )
        if not entries:
            return OptimizationResult(
                defaults,
                default_outputs,
                default_loss,
                success=robustness and bool(default_outputs),
                robustness=robustness,
                evaluations=1,
                violations=default_violations,
                message="no free parameters",
            )

        names = [e["name"] for e in entries]
        bounds = []
        for entry in entries:
            b = entry.get("bounds") or self.spec.parameter_bounds.get(entry["name"], [0.0, 1.0])
            bounds.append((float(b[0]), float(b[1])))

        evaluations = 0

        def objective(x: np.ndarray) -> float:
            nonlocal evaluations
            evaluations += 1
            params = {name: float(val) for name, val in zip(names, x)}
            loss, _, _ = self._loss(params, executor, inputs)
            return loss

        if differential_evolution is None:
            best_params = defaults
            best_loss = default_loss
            best_outputs = default_outputs
            best_violations = default_violations
        else:
            result = differential_evolution(
                objective,
                bounds=bounds,
                maxiter=int(self.run_config.optimizer_maxiter),
                popsize=int(self.run_config.optimizer_popsize),
                tol=float(self.run_config.optimizer_tol),
                polish=True,
                seed=int(seed),
                workers=1,
                updating="immediate",
                disp=False,
            )
            best_params = {name: float(val) for name, val in zip(names, result.x)}
            best_loss, best_outputs, best_violations = self._loss(
                best_params, executor, inputs
            )
            if default_loss < best_loss:
                best_params = defaults
                best_loss = default_loss
                best_outputs = default_outputs
                best_violations = default_violations

        success = robustness and bool(best_outputs) and best_loss < 1e5
        return OptimizationResult(
            params=best_params,
            outputs=best_outputs,
            loss=float(best_loss),
            success=success,
            robustness=robustness,
            evaluations=evaluations,
            violations=best_violations,
            message="" if success else "optimization failed or produced invalid outputs",
        )
