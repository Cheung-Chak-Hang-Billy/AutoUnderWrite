import json
from pathlib import Path

from auto_underwrite.config import RunConfig
from auto_underwrite.evaluator import Evaluator
from auto_underwrite.puzzles import load_puzzle


def _fixture(puzzle_id: str, name: str) -> str:
    path = Path("src/auto_underwrite/puzzles") / puzzle_id / "mock" / name
    return path.read_text(encoding="utf-8")


def test_cat_optimizer_recovers_outputs():
    puzzle = load_puzzle("cat_multiple")
    code = _fixture("cat_multiple", "code.py")
    calibration = json.loads(_fixture("cat_multiple", "calibration.json"))
    cfg = RunConfig(optimizer_maxiter=8, optimizer_popsize=6)
    evaluator = Evaluator(puzzle.spec, puzzle, cfg)
    inputs = puzzle.prepare_inputs(1, cfg)
    result = evaluator.optimize(code, calibration, inputs, seed=1)
    assert result.success
    assert result.loss < 0.1
    assert result.outputs["multiple_low_el"] > result.outputs["multiple_high_el"]


def test_cycle_optimizer_produces_finite_moments():
    puzzle = load_puzzle("underwriting_cycle")
    code = _fixture("underwriting_cycle", "code.py")
    calibration = json.loads(_fixture("underwriting_cycle", "calibration.json"))
    cfg = RunConfig(
        optimizer_maxiter=8,
        optimizer_popsize=6,
        simulation_paths=40,
        simulation_periods=40,
        simulation_burnin=8,
    )
    evaluator = Evaluator(puzzle.spec, puzzle, cfg)
    inputs = puzzle.prepare_inputs(3, cfg)
    result = evaluator.optimize(code, calibration, inputs, seed=3)
    assert result.success
    assert 0.0 <= result.outputs["persistence"] <= 1.0
    assert result.outputs["cycle_amplitude"] >= 1.0


def test_optimizer_rejects_invalid_code():
    puzzle = load_puzzle("cat_multiple")
    cfg = RunConfig(optimizer_maxiter=2, optimizer_popsize=4)
    evaluator = Evaluator(puzzle.spec, puzzle, cfg)
    result = evaluator.optimize(
        "def compute_moments(params, inputs):\n    return open('x')\n",
        {"parameters": []},
        {},
        seed=1,
    )
    assert not result.success
