"""Catastrophe multiple-curve puzzle."""

from __future__ import annotations

import math
from typing import Any, Dict, List

from ..base import Puzzle


class CatMultiplePuzzle(Puzzle):
    """Standard-deviation baseline and validation for the CAT multiple curve."""

    def _curve(self, safety_loading: float, fixed_cost: float = 0.0) -> Dict[str, float]:
        grid: List[float] = list(self.spec.calibration_inputs["expected_loss_grid"])
        avg_el = float(self.spec.calibration_inputs.get("average_expected_loss", 0.06))
        limit = float(self.spec.calibration_inputs.get("layer_limit", 1.0))

        def multiple_at(p: float) -> float:
            mu = p * limit
            sigma = math.sqrt(max(p * (1.0 - p), 0.0)) * limit
            return float(1.0 + safety_loading * sigma / mu + fixed_cost / mu)

        multiples = [multiple_at(p) for p in grid]
        return {
            "multiple_avg": multiple_at(avg_el),
            "multiple_low_el": multiples[0],
            "multiple_el_1": multiples[1],
            "multiple_el_2": multiples[2],
            "multiple_high_el": multiples[3],
            "peak_peril_ratio": 1.0,
            "hard_soft_ratio": 1.0,
        }

    def baseline(self, **kwargs: Any) -> Dict[str, float]:
        safety_loading = float(kwargs.get("safety_loading", 0.15))
        fixed_cost = float(kwargs.get("fixed_cost", 0.0))
        return self._curve(safety_loading, fixed_cost)

    def baseline_details(self) -> Dict[str, Any]:
        outputs = self.baseline()
        p_low = float(self.spec.calibration_inputs["expected_loss_grid"][0])
        low_target = next(
            t.value for t in self.spec.targets if t.name == "multiple_low_el"
        )
        implied_lambda = (low_target - 1.0) / math.sqrt((1.0 - p_low) / p_low)
        return {
            "name": self.spec.baseline_name,
            "outputs": outputs,
            "implied_lambda_for_low_target": implied_lambda,
            "notes": (
                "A plausible safety loading is roughly 0.10-0.20. Matching the "
                "low-layer target requires about 0.5, which is the quantitative gap."
            ),
        }

    def validate_outputs(
        self, outputs: Dict[str, float], params: Dict[str, float]
    ) -> List[str]:
        violations = super().validate_outputs(outputs, params)
        curve_names = [
            "multiple_low_el",
            "multiple_el_1",
            "multiple_el_2",
            "multiple_high_el",
        ]
        available = [name for name in curve_names if name in outputs]
        for left, right in zip(available, available[1:]):
            if outputs[left] < outputs[right] - 1e-9:
                violations.append(f"{left} is below {right}")
        for name, value in outputs.items():
            if isinstance(value, (int, float)) and value < 0:
                violations.append(f"negative output: {name}")
        if "premium_ge_expected_loss" in self.spec.constraints:
            for name in ["multiple_avg"] + curve_names:
                if name in outputs and outputs[name] < 1.0 - 1e-9:
                    violations.append(f"{name} below 1.0 (premium below expected loss)")
        if "peak_peril_ge_nonpeak" in self.spec.constraints:
            if outputs.get("peak_peril_ratio", 1.0) < 1.0 - 1e-9:
                violations.append("peak peril multiple below non-peak multiple")
        return violations
