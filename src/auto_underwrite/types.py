"""Core data structures shared by the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class Target:
    """An empirical moment a candidate theory must reproduce."""

    name: str
    value: float
    tolerance: float = 0.0
    role: str = "fit"  # "fit" or "holdout"
    weight: float = 1.0
    source: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "value": self.value,
            "tolerance": self.tolerance,
            "role": self.role,
            "weight": self.weight,
            "source": self.source,
        }


@dataclass
class PuzzleSpec:
    """A frozen specification of an insurance-pricing puzzle."""

    id: str
    title: str
    description: str
    facts: List[str]
    baseline_name: str
    targets: List[Target]
    holdout: List[Target]
    calibration_inputs: Dict[str, Any]
    parameter_bounds: Dict[str, List[float]]
    outputs: List[str]
    constraints: List[str] = field(default_factory=list)
    prompt_fragments: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def fit_targets(self) -> List[Target]:
        return [t for t in self.targets if t.role == "fit"]

    @property
    def holdout_targets(self) -> List[Target]:
        return list(self.holdout)

    def target_map(self) -> Dict[str, Target]:
        return {t.name: t for t in self.targets + self.holdout}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "facts": self.facts,
            "baseline_name": self.baseline_name,
            "targets": [t.to_dict() for t in self.targets],
            "holdout": [t.to_dict() for t in self.holdout],
            "calibration_inputs": self.calibration_inputs,
            "parameter_bounds": self.parameter_bounds,
            "outputs": self.outputs,
            "constraints": self.constraints,
            "prompt_fragments": self.prompt_fragments,
            "metadata": self.metadata,
        }


@dataclass
class Candidate:
    """A theory proposal and all artifacts produced for it."""

    model_name: str
    proposal: Dict[str, Any]
    strategy: str = "random"
    persona: str = "default"
    parents: List[str] = field(default_factory=list)
    analysis: str = ""
    audit: str = ""
    fixed_proposal: Optional[Dict[str, Any]] = None
    repair_history: List[Dict[str, Any]] = field(default_factory=list)
    pseudocode: str = ""
    code: str = ""
    calibration: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, float] = field(default_factory=dict)
    outputs: Dict[str, float] = field(default_factory=dict)
    fit: float = 0.0
    plausibility: float = 0.0
    parsimony: float = 0.0
    holdout_fit: float = 0.0
    total: float = 0.0
    referee: Dict[str, Any] = field(default_factory=dict)
    violations: List[str] = field(default_factory=list)
    stage: str = "created"
    error: str = ""
    seed: int = 0
    generation: int = 0
    run_index: int = -1

    def to_record(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "proposal": self.proposal,
            "strategy": self.strategy,
            "persona": self.persona,
            "parents": self.parents,
            "analysis": self.analysis,
            "audit": self.audit,
            "fixed_proposal": self.fixed_proposal,
            "repair_history": self.repair_history,
            "pseudocode": self.pseudocode,
            "code": self.code,
            "calibration": self.calibration,
            "parameters": self.parameters,
            "outputs": self.outputs,
            "fit": self.fit,
            "plausibility": self.plausibility,
            "parsimony": self.parsimony,
            "holdout_fit": self.holdout_fit,
            "total": self.total,
            "referee": self.referee,
            "violations": self.violations,
            "stage": self.stage,
            "error": self.error,
            "seed": self.seed,
            "generation": self.generation,
            "run_index": self.run_index,
        }


@dataclass
class ScoreBreakdown:
    fit: float
    plausibility: float
    parsimony: float
    holdout_fit: float
    total: float
    violations: List[str] = field(default_factory=list)
    gates: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fit": self.fit,
            "plausibility": self.plausibility,
            "parsimony": self.parsimony,
            "holdout_fit": self.holdout_fit,
            "total": self.total,
            "violations": self.violations,
            "gates": self.gates,
        }
