import json

import pytest

from auto_underwrite.config import RunConfig, ScoringConfig
from auto_underwrite.llm import MockLLM
from auto_underwrite.orchestrator import Orchestrator
from auto_underwrite.puzzles import load_puzzle
from auto_underwrite.registry import Registry


def _run(puzzle_id, n, tmp_path, seed=1):
    puzzle = load_puzzle(puzzle_id)
    registry = Registry(tmp_path / f"{puzzle_id}.sqlite")
    cfg = RunConfig(
        n_runs=n,
        seed=seed,
        optimizer_maxiter=6,
        optimizer_popsize=4,
        simulation_paths=60,
        simulation_periods=50,
        simulation_burnin=10,
    )
    orch = Orchestrator(
        puzzle=puzzle,
        llm=MockLLM(puzzle.mock_dir),
        registry=registry,
        run_config=cfg,
        scoring_config=ScoringConfig(),
    )
    summary = orch.run(n_runs=n)
    return registry, summary


def test_mock_pipeline_cat(tmp_path):
    registry, summary = _run("cat_multiple", 2, tmp_path)
    try:
        assert summary["n_scored"] >= 1
        models = registry.get_models(summary["experiment_id"])
        scored = [m for m in models if m["stage"] == "scored"]
        assert scored
        record = json.loads(scored[0]["record_json"])
        assert record["code"]
        assert record["pseudocode"]
        assert record["outputs"]
        assert record["referee"]["score"] > 0
    finally:
        registry.close()


def test_mock_pipeline_cycle(tmp_path):
    registry, summary = _run("underwriting_cycle", 1, tmp_path, seed=3)
    try:
        assert summary["n_scored"] >= 1
        top = registry.get_top(summary["experiment_id"], k=1)
        assert top
        assert top[0]["model_name"]
        assert top[0]["stage"] == "scored"
    finally:
        registry.close()


def test_resume_skips_completed_indices(tmp_path):
    registry, summary = _run("cat_multiple", 2, tmp_path)
    puzzle = load_puzzle("cat_multiple")
    try:
        experiment_id = summary["experiment_id"]
        first = registry.get_models(experiment_id)
        assert len(first) == 2
        assert registry.completed_indices(experiment_id) == {0, 1}

        cfg = RunConfig(
            n_runs=4,
            seed=1,
            optimizer_maxiter=6,
            optimizer_popsize=4,
        )
        orch = Orchestrator(
            puzzle=puzzle,
            llm=MockLLM(puzzle.mock_dir),
            registry=registry,
            run_config=cfg,
            scoring_config=ScoringConfig(),
        )
        resumed = orch.run(n_runs=4, experiment_id=experiment_id, resume=True)
        assert resumed["n_skipped_existing"] == 2
        assert resumed["n_attempted"] == 2
        models = registry.get_models(experiment_id)
        assert len(models) == 4
        assert registry.completed_indices(experiment_id) == {0, 1, 2, 3}
    finally:
        registry.close()


def test_duplicate_experiment_requires_resume(tmp_path):
    registry, summary = _run("cat_multiple", 1, tmp_path)
    puzzle = load_puzzle("cat_multiple")
    try:
        orch = Orchestrator(
            puzzle=puzzle,
            llm=MockLLM(puzzle.mock_dir),
            registry=registry,
            run_config=RunConfig(n_runs=1),
            scoring_config=ScoringConfig(),
        )
        with pytest.raises(ValueError):
            orch.run(n_runs=1, experiment_id=summary["experiment_id"])
    finally:
        registry.close()


class _FlakyJSONLLM:
    def __init__(self, good: str) -> None:
        self.good = good
        self.calls = 0

    def complete(self, stage, system, user, temperature=None):
        self.calls += 1
        return "not json" if self.calls == 1 else self.good


class _RepairLLM(MockLLM):
    """Fails the first audit, fails the first repair, passes the second."""

    def __init__(self, fixture_dir):
        super().__init__(fixture_dir)
        self.audit_calls = 0
        self.fix_prompts = []

    def complete(self, stage, system, user, temperature=None):
        if stage == "math_audit":
            self.audit_calls += 1
            return "OVERALL: FAIL" if self.audit_calls <= 2 else "OVERALL: PASS"
        if stage == "fix_math":
            self.fix_prompts.append(user)
            n = len(self.fix_prompts)
            return json.dumps(
                {
                    "model_name": f"FIXED{n}",
                    "key_insight": "x",
                    "formulas": {},
                    "parameters": [],
                    "mechanism_explanation": "x",
                    "full_proposal": "x",
                }
            )
        return super().complete(stage, system, user, temperature)


def test_second_repair_uses_first_fixed_proposal(tmp_path):
    puzzle = load_puzzle("cat_multiple")
    registry = Registry(tmp_path / "repair.sqlite")
    llm = _RepairLLM(puzzle.mock_dir)
    cfg = RunConfig(
        n_runs=1,
        optimizer_maxiter=4,
        optimizer_popsize=4,
    )
    try:
        orch = Orchestrator(
            puzzle=puzzle,
            llm=llm,
            registry=registry,
            run_config=cfg,
            scoring_config=ScoringConfig(),
        )
        summary = orch.run(n_runs=1, experiment_id="repair")
        assert len(llm.fix_prompts) == 2
        assert "FIXED1" in llm.fix_prompts[1]
        top = registry.get_models("repair")
        assert len(top) == 1
        record = json.loads(top[0]["record_json"])
        assert record["stage"] == "scored"
        assert [h["passed"] for h in record["repair_history"]] == [False, True]
        assert record["fixed_proposal"]["model_name"] == "FIXED2"
        assert top[0]["model_name"] == "FIXED2"
        assert summary["n_scored"] == 1
    finally:
        registry.close()


def test_json_call_retries_on_malformed_response(tmp_path):
    puzzle = load_puzzle("cat_multiple")
    registry = Registry(tmp_path / "retry.sqlite")
    llm = _FlakyJSONLLM('{"a": 1}')
    try:
        orch = Orchestrator(
            puzzle=puzzle,
            llm=llm,
            registry=registry,
            run_config=RunConfig(n_runs=1),
            scoring_config=ScoringConfig(),
        )
        result = orch._json_call(
            "theory_evolution", {"system": "s", "user": "u"}, retries=1
        )
        assert result == {"a": 1}
        assert llm.calls == 2
    finally:
        registry.close()
