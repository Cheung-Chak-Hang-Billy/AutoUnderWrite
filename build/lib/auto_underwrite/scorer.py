"""Quantitative scoring for AutoUnderwrite candidates."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from .config import ScoringConfig
from .types import PuzzleSpec, ScoreBreakdown


def _pct_error(value: float, target: float) -> float:
    if target == 0:
        return abs(value - target)
    return abs(value - target) / abs(target)


def _fit_score(
    outputs: Dict[str, float],
    targets: List[Any],
    decay: float,
) -> float:
    errors = []
    for target in targets:
        value = outputs.get(target.name)
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
            errors.append(1.0)
            continue
        errors.append(min(_pct_error(float(value), float(target.value)), 1.0))
    if not errors:
        return 0.0
    mean_error_pct = 100.0 * (sum(errors) / len(errors))
    return max(0.0, min(100.0, 100.0 * math.exp(-mean_error_pct / decay)))


def _plausibility(
    params: Dict[str, float],
    calibration: Dict[str, Any],
    spec: PuzzleSpec,
    cap: float,
) -> float:
    if not params:
        return 100.0
    entries = calibration.get("parameters", []) if calibration else []
    if not entries:
        entries = [{"name": k, "bounds": v} for k, v in spec.parameter_bounds.items()]
    if not entries:
        return 100.0
    within = 0
    max_deviation = 0.0
    for entry in entries:
        name = entry.get("name")
        bounds = entry.get("bounds") or spec.parameter_bounds.get(name or "", None)
        if not bounds or len(bounds) != 2:
            continue
        value = params.get(name)
        low, high = float(bounds[0]), float(bounds[1])
        if value is None or not math.isfinite(float(value)):
            max_deviation = max(max_deviation, 1.0)
            continue
        value = float(value)
        if low - 1e-12 <= value <= high + 1e-12:
            within += 1
        else:
            span = max(high - low, 1e-9)
            if value < low:
                dev = (low - value) / span
            else:
                dev = (value - high) / span
            max_deviation = max(max_deviation, dev)
    n = len(entries)
    base = 100.0 * within / n if n else 100.0
    penalty = min(cap, 100.0 * max_deviation)
    return max(0.0, base - penalty)


def score_candidate(
    spec: PuzzleSpec,
    outputs: Dict[str, float],
    params: Dict[str, float],
    calibration: Optional[Dict[str, Any]] = None,
    violations: Optional[List[str]] = None,
    config: Optional[ScoringConfig] = None,
) -> ScoreBreakdown:
    config = config or ScoringConfig()
    calibration = calibration or {}
    violations = violations or []

    fit = _fit_score(outputs, spec.fit_targets, config.fit_decay)
    holdout_fit = _fit_score(outputs, spec.holdout_targets, config.fit_decay)
    plausibility = _plausibility(params, calibration, spec, config.plausibility_penalty_cap)

    entries = calibration.get("parameters", []) if calibration else []
    n_free = len(entries) if entries else len(params)
    parsimony = max(0.0, 100.0 - config.parsimony_step * n_free)

    total = (
        config.w_fit * fit
        + config.w_plausibility * plausibility
        + config.w_parsimony * parsimony
    )
    gates: Dict[str, Any] = {
        "holdout_fit": holdout_fit,
        "holdout_gate": holdout_fit >= config.holdout_min,
        "axiom_gate": not violations,
        "n_free": n_free,
    }
    if holdout_fit < config.holdout_min:
        total = min(total, config.holdout_cap)
        gates["holdout_cap_applied"] = True
    if violations:
        total = min(total, config.axiom_cap)
        gates["axiom_cap_applied"] = True

    return ScoreBreakdown(
        fit=round(fit, 2),
        plausibility=round(plausibility, 2),
        parsimony=round(parsimony, 2),
        holdout_fit=round(holdout_fit, 2),
        total=round(total, 2),
        violations=violations,
        gates=gates,
    )
