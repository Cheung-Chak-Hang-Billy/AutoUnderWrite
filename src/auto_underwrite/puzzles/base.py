"""Puzzle abstraction and registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

import yaml

from ..types import PuzzleSpec, Target

PUZZLE_ROOT = Path(__file__).resolve().parent


def spec_from_dict(data: Dict[str, Any]) -> PuzzleSpec:
    targets = [Target(**t) for t in data.get("targets", [])]
    holdout = [Target(**{**t, "role": t.get("role", "holdout")}) for t in data.get("holdout", [])]
    return PuzzleSpec(
        id=data["id"],
        title=data["title"],
        description=data["description"].strip(),
        facts=[str(x) for x in data.get("facts", [])],
        baseline_name=data.get("baseline_name", data.get("baseline", {}).get("name", "")),
        targets=targets,
        holdout=holdout,
        calibration_inputs=data.get("calibration_inputs", {}),
        parameter_bounds=data.get("parameter_bounds", {}),
        outputs=data.get("outputs", []),
        constraints=data.get("constraints", []),
        prompt_fragments=data.get("prompt_fragments", {}),
        metadata=data.get("metadata", {}),
    )


@dataclass
class Puzzle:
    """Base class for a puzzle implementation."""

    spec: PuzzleSpec
    root: Path

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def mock_dir(self) -> Path:
        return self.root / "mock"

    def baseline(self, **kwargs: Any) -> Dict[str, float]:
        raise NotImplementedError

    def baseline_details(self) -> Dict[str, Any]:
        return {"name": self.spec.baseline_name, "outputs": self.baseline()}

    def validate_outputs(
        self, outputs: Dict[str, float], params: Dict[str, float]
    ) -> List[str]:
        violations = []
        for name in self.spec.outputs:
            value = outputs.get(name)
            if value is None:
                violations.append(f"missing output: {name}")
            elif value != value:  # NaN
                violations.append(f"NaN output: {name}")
            elif not isinstance(value, (int, float)):
                violations.append(f"non-numeric output: {name}")
        return violations

    def prepare_inputs(self, seed: int, run_config: Any) -> Dict[str, Any]:
        inputs = dict(self.spec.calibration_inputs)
        inputs["seed"] = seed
        return inputs

    def target_values(self) -> Dict[str, float]:
        return {t.name: t.value for t in self.spec.targets + self.spec.holdout}


def _module_for(puzzle_id: str) -> str:
    mapping = {
        "cat_multiple": "cat_multiple.puzzle",
        "underwriting_cycle": "underwriting_cycle.puzzle",
    }
    if puzzle_id not in mapping:
        raise KeyError(f"Unknown puzzle: {puzzle_id}")
    return mapping[puzzle_id]


def load_puzzle(puzzle_id: str, root: Optional[Path] = None) -> Puzzle:
    import importlib

    root = root or (PUZZLE_ROOT / puzzle_id)
    spec_path = root / "spec.yaml"
    if not spec_path.exists():
        raise FileNotFoundError(f"Missing puzzle spec: {spec_path}")
    with spec_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    spec = spec_from_dict(data)
    module_name = f"auto_underwrite.puzzles.{_module_for(puzzle_id)}"
    module = importlib.import_module(module_name)
    # Each puzzle module exposes a class named after the puzzle id in CamelCase.
    class_name = "".join(part.capitalize() for part in puzzle_id.split("_")) + "Puzzle"
    cls: Type[Puzzle] = getattr(module, class_name)
    return cls(spec=spec, root=root)
