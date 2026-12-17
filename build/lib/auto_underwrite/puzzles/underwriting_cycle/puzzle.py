"""Catastrophe underwriting-cycle puzzle."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from ..base import Puzzle


class UnderwritingCyclePuzzle(Puzzle):
    """Dynamic cycle puzzle with a frictionless baseline."""

    def baseline(self, **kwargs: Any) -> Dict[str, float]:
        return {
            "cycle_amplitude": 1.0,
            "persistence": 0.0,
            "post_shock_response": 0.0,
            "hard_soft_ratio": 1.0,
            "capital_price_correlation": 0.0,
        }

    def baseline_details(self) -> Dict[str, Any]:
        return {
            "name": self.spec.baseline_name,
            "outputs": self.baseline(),
            "notes": (
                "Instant capital adjustment removes the cycle. The observed "
                "amplitude, persistence, and shock response must come from "
                "financing frictions, adjustment costs, or belief dynamics."
            ),
        }

    def prepare_inputs(self, seed: int, run_config: Any) -> Dict[str, Any]:
        inputs = dict(self.spec.calibration_inputs)
        n_paths = int(getattr(run_config, "simulation_paths", inputs.get("n_paths", 300)))
        n_periods = int(
            getattr(run_config, "simulation_periods", inputs.get("n_periods", 120))
        )
        burnin = int(getattr(run_config, "simulation_burnin", inputs.get("burnin", 20)))
        rng = np.random.default_rng(seed)
        sigma = float(inputs.get("shock_sigma", 0.05))
        mean = float(inputs.get("shock_mean", 0.0))
        shocks = rng.normal(mean, sigma, size=(n_paths, n_periods))
        impulse = np.zeros((n_paths, n_periods), dtype=float)
        impulse_period = int(inputs.get("impulse_period", n_periods // 2))
        impulse_size = float(inputs.get("impulse_size", 1.0))
        if 0 <= impulse_period < n_periods:
            impulse[:, impulse_period] = impulse_size
        inputs.update(
            {
                "seed": seed,
                "shocks": shocks,
                "impulse": impulse,
                "n_paths": n_paths,
                "n_periods": n_periods,
                "burnin": burnin,
            }
        )
        return inputs

    def validate_outputs(
        self, outputs: Dict[str, float], params: Dict[str, float]
    ) -> List[str]:
        violations = super().validate_outputs(outputs, params)
        amplitude = outputs.get("cycle_amplitude")
        persistence = outputs.get("persistence")
        post_shock = outputs.get("post_shock_response")
        hard_soft = outputs.get("hard_soft_ratio")
        corr = outputs.get("capital_price_correlation")
        if amplitude is not None and amplitude < 1.0 - 1e-9:
            violations.append("cycle amplitude below 1.0")
        if persistence is not None and not (0.0 <= persistence <= 1.0):
            violations.append("persistence outside [0, 1]")
        if post_shock is not None and post_shock < -1e-9:
            violations.append("post-shock response is negative")
        if hard_soft is not None and hard_soft < 1.0 - 1e-9:
            violations.append("hard/soft ratio below 1.0")
        if corr is not None and not (-1.0 <= corr <= 1.0):
            violations.append("capital-price correlation outside [-1, 1]")
        return violations
