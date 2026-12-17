"""Configuration loading and defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


@dataclass
class LLMConfig:
    provider: str = "mock"  # "mock" or "openai"
    model: str = "gpt-oss-120b"
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 120.0
    max_retries: int = 3
    max_tokens: int = 8192
    # DeepSeek thinking mode. Use "disabled" for fast, structured JSON stages;
    # leave empty to omit the field for other OpenAI-compatible providers.
    thinking: str = ""
    # Budget guard. Zero means unlimited. Prices are per million tokens and are
    # used only to estimate spend from the API's reported token usage.
    input_cost_per_million: float = 0.15
    output_cost_per_million: float = 0.60
    max_cost_usd: float = 0.0
    max_calls: int = 0
    temperatures: Dict[str, float] = field(
        default_factory=lambda: {
            "problem_analysis": 0.7,
            "theory_evolution": 0.7,
            "math_audit": 0.1,
            "fix_math": 0.1,
            "pseudocode": 0.2,
            "pseudocode_review": 0.2,
            "coding": 0.2,
            "code_review": 0.2,
            "calibration": 0.2,
            "referee": 0.3,
        }
    )

    @property
    def api_key(self) -> str:
        return os.environ.get(self.api_key_env, "")

    @classmethod
    def load(cls, path: Path | None = None) -> "LLMConfig":
        data = _read_yaml(path or (ROOT / "configs" / "llm.yaml"))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ScoringConfig:
    w_fit: float = 0.50
    w_plausibility: float = 0.25
    w_parsimony: float = 0.25
    fit_decay: float = 20.0
    parsimony_step: float = 10.0
    plausibility_penalty_cap: float = 30.0
    holdout_cap: float = 60.0
    axiom_cap: float = 40.0
    holdout_min: float = 60.0

    @classmethod
    def load(cls, path: Path | None = None) -> "ScoringConfig":
        data = _read_yaml(path or (ROOT / "configs" / "scoring.yaml"))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class RunConfig:
    n_runs: int = 100
    seed: int = 42
    max_workers: int = 1
    strategy_probs: Dict[str, float] = field(
        default_factory=lambda: {"random": 0.35, "mutate": 0.35, "crossover": 0.30}
    )
    parent_score_threshold: float = 35.0
    parent_top_k: int = 10
    max_generations: int = 20
    optimizer_maxiter: int = 60
    optimizer_popsize: int = 12
    optimizer_tol: float = 1e-6
    robustness_timeout: float = 10.0
    simulation_paths: int = 500
    simulation_periods: int = 120
    simulation_burnin: int = 20

    @classmethod
    def load(cls, path: Path | None = None) -> "RunConfig":
        data = _read_yaml(path or (ROOT / "configs" / "run.yaml"))
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})
