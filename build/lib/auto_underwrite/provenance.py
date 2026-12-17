"""Target estimation and provenance checks for the benchmark puzzles.

The functions here are deliberately small and dependency-light so that every
benchmark number can be reproduced from the transcribed data snapshots.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def read_curve(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "expected_loss": float(row["expected_loss"]),
                    "multiple": float(row["multiple"]),
                    "market_state": row["market_state"],
                    "source": row.get("source", ""),
                }
            )
    return rows


def read_simple(path: str | Path) -> List[Dict[str, str]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def log_log_fit(points: Sequence[Tuple[float, float]]) -> Tuple[float, float, float]:
    """OLS of log(multiple) on log(expected loss).

    Returns (intercept, slope, r_squared). The slope is the local elasticity of
    the multiple with respect to expected loss.
    """

    x = np.log(np.asarray([p[0] for p in points], dtype=float))
    y = np.log(np.asarray([p[1] for p in points], dtype=float))
    if len(x) < 2 or np.allclose(x, x[0]):
        raise ValueError("need at least two distinct expected-loss values")
    slope, intercept = np.polyfit(x, y, 1)
    fitted = intercept + slope * x
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(intercept), float(slope), float(r2)


def predict_multiple(intercept: float, slope: float, expected_loss: float) -> float:
    return float(math.exp(intercept + slope * math.log(expected_loss)))


def implied_expected_loss(intercept: float, slope: float, multiple: float) -> float:
    return float(math.exp((math.log(multiple) - intercept) / slope))


def bootstrap_curve(
    points: Sequence[Tuple[float, float]],
    target_multiple: float = 2.69,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Nonparametric bootstrap over curve points.

    Returns percentile intervals for the log-log slope and for the expected
    loss implied by the published average multiple.
    """

    rng = np.random.default_rng(seed)
    slopes: List[float] = []
    implied_el: List[float] = []
    n = len(points)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sample = [points[i] for i in idx]
        if len({round(p[0], 12) for p in sample}) < 2:
            continue
        try:
            intercept, slope, _ = log_log_fit(sample)
            slopes.append(slope)
            implied_el.append(implied_expected_loss(intercept, slope, target_multiple))
        except (ValueError, ZeroDivisionError, FloatingPointError):
            continue

    def interval(values: List[float]) -> List[float]:
        if not values:
            return [float("nan"), float("nan")]
        return [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ]

    return {
        "n_boot": len(slopes),
        "slope_ci95": interval(slopes),
        "implied_el_for_avg_multiple_ci95": interval(implied_el),
    }


def path_moments(multiples: Sequence[float]) -> Dict[str, float]:
    """Amplitude and AR(1) of a short repricing path."""

    values = [float(x) for x in multiples if x > 0]
    if len(values) < 2:
        raise ValueError("need at least two positive multiples")
    amplitude = max(values) / min(values)
    logs = np.log(np.asarray(values, dtype=float))
    centered = logs - logs.mean()
    denom = float(np.sum(centered[:-1] ** 2))
    ar1 = float(np.sum(centered[1:] * centered[:-1]) / denom) if denom > 0 else 0.0
    return {
        "amplitude": float(amplitude),
        "ar1": ar1,
        "n_obs": len(values),
        "note": (
            "A four-point alternating path cannot identify multi-year persistence; "
            "the AR(1) prior must come from the annual cycle index."
        ),
    }


def estimate_targets(root: Optional[Path] = None) -> Dict[str, Any]:
    root = root or ROOT
    raw = root / "data" / "raw"

    curve = read_curve(raw / "lane_mahul_2008_curve.csv")
    mid = [
        (row["expected_loss"], row["multiple"])
        for row in curve
        if row["market_state"] == "mid"
    ]
    hard = {
        row["expected_loss"]: row["multiple"]
        for row in curve
        if row["market_state"] == "hard"
    }
    soft = {
        row["expected_loss"]: row["multiple"]
        for row in curve
        if row["market_state"] == "soft"
    }

    intercept, slope, r2 = log_log_fit(mid)
    implied_el = implied_expected_loss(intercept, slope, 2.69)
    multiple_at_implied_el = predict_multiple(intercept, slope, implied_el)
    boot = bootstrap_curve(mid, target_multiple=2.69)

    peak_rows = read_simple(raw / "peak_peril.csv")
    peak = {row["peril"]: float(row["multiple"]) for row in peak_rows}
    peak_ratio = peak["US Wind"] / peak["Euro Quake"]

    hard_soft = {
        str(el): hard[el] / soft[el] for el in sorted(hard.keys() & soft.keys())
    }

    path_rows = read_simple(raw / "same_risk_path.csv")
    path = [float(row["multiple"]) for row in path_rows]
    path_stats = path_moments(path)

    return {
        "curve": {
            "n_points": len(mid),
            "log_log_intercept": intercept,
            "log_log_slope": slope,
            "r_squared": r2,
            "published_average_multiple": 2.69,
            "implied_expected_loss_for_2_69": implied_el,
            "multiple_at_implied_el": multiple_at_implied_el,
            "bootstrap": boot,
        },
        "holdout": {
            "peak_peril_ratio": peak_ratio,
            "hard_soft_ratio_by_el": hard_soft,
            "hard_soft_ratio_at_2pct": hard_soft.get("0.02"),
        },
        "same_risk_path": path_stats,
        "checks": {
            "log_log_r2_above_0_9": r2 >= 0.90,
            "implied_el_inside_plausible_range": 0.02 <= implied_el <= 0.10,
            "peak_ratio_near_2_12": abs(peak_ratio - 2.12) <= 0.05,
            "hard_soft_near_1_36": abs(hard_soft.get("0.02", 0.0) - 1.36) <= 0.02,
            "path_ar1_is_not_persistence_target": abs(path_stats["ar1"] - 0.80) > 0.5,
        },
        "provenance": {
            "source": "Lane, M. and Mahul, O. (2008), World Bank Policy Research Working Paper 4765",
            "status": {
                "curve": "published",
                "multiple_at_implied_el": "derived",
                "peak_peril_ratio": "derived",
                "hard_soft_ratio": "derived",
                "same_risk_amplitude": "derived",
                "persistence": "provisional (annual cycle index required)",
                "capital_price_correlation": "provisional",
            },
            "notes": [
                "The 2.69 all-deal average is not a weighted average of the 0.5%-5% curve.",
                "The implied average expected loss solves the published log-log curve at multiple 2.69.",
                "The four-point repricing path gives an amplitude of 1.40 but a negative AR(1).",
                "The 12-month response is one annual simulation period.",
            ],
        },
    }


def dumps(estimates: Dict[str, Any]) -> str:
    import json

    return json.dumps(estimates, indent=2, allow_nan=True)
