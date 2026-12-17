"""Pipeline orchestration: generation, verification, evaluation, registry."""

from __future__ import annotations

import json
import random
import traceback
from typing import Any, Dict, List, Optional

from .config import RunConfig, ScoringConfig
from .evaluator import Evaluator
from .llm import LLMClient, extract_code, extract_json, verdict_is_pass
from .personas import sample_persona
from .prompts import (
    analysis_prompt,
    audit_prompt,
    calibration_prompt,
    code_prompt,
    code_review_prompt,
    evolution_prompt,
    fix_prompt,
    pseudocode_prompt,
    pseudocode_review_prompt,
    referee_prompt,
)
from .registry import Registry
from .sandbox import SafeExecutor, SandboxError, validate_code
from .scorer import score_candidate
from .types import Candidate, PuzzleSpec


class Orchestrator:
    def __init__(
        self,
        puzzle: Any,
        llm: LLMClient,
        registry: Registry,
        run_config: Optional[RunConfig] = None,
        scoring_config: Optional[ScoringConfig] = None,
    ) -> None:
        self.puzzle = puzzle
        self.spec: PuzzleSpec = puzzle.spec
        self.llm = llm
        self.registry = registry
        self.run_config = run_config or RunConfig()
        self.scoring_config = scoring_config or ScoringConfig()
        self.evaluator = Evaluator(
            self.spec,
            puzzle,
            self.run_config,
            timeout=self.run_config.robustness_timeout,
        )

    def _prompt_call(self, stage: str, prompt: Dict[str, str]) -> str:
        return self.llm.complete(stage, prompt["system"], prompt["user"])

    def _fail(
        self, experiment_id: str, candidate: Candidate, stage: str, error: str
    ) -> None:
        candidate.stage = stage
        candidate.error = error
        record = candidate.to_record()
        model_id = self.registry.save_model(experiment_id, record)
        self.registry.log_event(experiment_id, stage, "failed", model_id, error)

    def _choose_strategy(self, experiment_id: str, rng: random.Random) -> str:
        scored = self.registry.get_models(experiment_id, successful_only=True)
        if not scored:
            return "random"
        probs = self.run_config.strategy_probs
        names = ["random", "mutate", "crossover"]
        weights = [max(0.0, float(probs.get(name, 0.0))) for name in names]
        if sum(weights) <= 0:
            return "random"
        return rng.choices(names, weights=weights, k=1)[0]

    def _choose_parents(
        self, experiment_id: str, strategy: str, rng: random.Random
    ) -> List[Dict[str, Any]]:
        if strategy == "random":
            return []
        pool = self.registry.get_top(
            experiment_id,
            k=self.run_config.parent_top_k,
            min_score=self.run_config.parent_score_threshold,
            successful_only=True,
        )
        if not pool:
            return []
        weights = [max(1.0, float(p.get("referee_score", 0.0)) + 1.0) for p in pool]
        if strategy == "mutate":
            return [rng.choices(pool, weights=weights, k=1)[0]]
        if len(pool) < 2:
            return [pool[0]]
        chosen = rng.choices(pool, weights=weights, k=2)
        if chosen[0]["id"] == chosen[1]["id"]:
            others = [p for p in pool if p["id"] != chosen[0]["id"]]
            if others:
                chosen[1] = rng.choice(others)
        return chosen

    def _fallback_calibration(self) -> Dict[str, Any]:
        return {
            "parameters": [
                {
                    "name": name,
                    "bounds": bounds,
                    "default": (float(bounds[0]) + float(bounds[1])) / 2.0,
                    "test_values": [float(bounds[0]), float(bounds[1])],
                }
                for name, bounds in self.spec.parameter_bounds.items()
            ]
        }

    def _run_one(self, experiment_id: str, run_index: int, seed: int) -> None:
        rng = random.Random(seed)
        strategy = self._choose_strategy(experiment_id, rng)
        parents = self._choose_parents(experiment_id, strategy, rng)
        persona = sample_persona(rng)
        generation = 0
        if parents:
            generation = 1 + max(int(p.get("generation", 0)) for p in parents)

        candidate = Candidate(
            model_name="un_named",
            proposal={},
            strategy=strategy,
            persona=persona,
            parents=[str(p["id"]) for p in parents],
            seed=seed,
            generation=generation,
            stage="analysis",
        )

        try:
            analysis = self._prompt_call(
                "problem_analysis", analysis_prompt(self.spec, persona)
            )
            candidate.analysis = analysis

            evo = self._prompt_call(
                "theory_evolution",
                evolution_prompt(self.spec, analysis, strategy, parents),
            )
            proposal = extract_json(evo)
            candidate.proposal = proposal
            candidate.model_name = str(proposal.get("model_name", f"model_{run_index}"))

            candidate.stage = "math_audit"
            audit = self._prompt_call("math_audit", audit_prompt(proposal))
            candidate.audit = audit
            if not verdict_is_pass(audit):
                passed = False
                for _ in range(2):
                    fixed_text = self._prompt_call(
                        "fix_math", fix_prompt(proposal, audit)
                    )
                    try:
                        fixed = extract_json(fixed_text)
                    except Exception:
                        continue
                    fixed_audit = self._prompt_call("math_audit", audit_prompt(fixed))
                    if verdict_is_pass(fixed_audit):
                        candidate.fixed_proposal = fixed
                        proposal = fixed
                        candidate.proposal = fixed
                        candidate.audit = fixed_audit
                        passed = True
                        break
                    audit = fixed_audit
                if not passed:
                    self._fail(experiment_id, candidate, "math_audit", "audit failed")
                    return

            candidate.stage = "pseudocode"
            pseudo_prompt = pseudocode_prompt(self.spec, proposal)
            pseudocode = self._prompt_call("pseudocode", pseudo_prompt)
            candidate.pseudocode = pseudocode
            review = self._prompt_call(
                "pseudocode_review",
                pseudocode_review_prompt(proposal, pseudocode),
            )
            if not verdict_is_pass(review):
                passed = False
                for _ in range(2):
                    retry_prompt = dict(pseudo_prompt)
                    retry_prompt["user"] += "\n\nReviewer feedback:\n" + review
                    pseudocode = self._prompt_call("pseudocode", retry_prompt)
                    review = self._prompt_call(
                        "pseudocode_review",
                        pseudocode_review_prompt(proposal, pseudocode),
                    )
                    if verdict_is_pass(review):
                        candidate.pseudocode = pseudocode
                        passed = True
                        break
                if not passed:
                    self._fail(
                        experiment_id, candidate, "pseudocode", "pseudocode review failed"
                    )
                    return

            candidate.stage = "coding"
            function_name = str(
                self.spec.metadata.get("function_name", "compute_moments")
            )
            target_values = {t.name: t.value for t in self.spec.targets}
            code_prompt_data = code_prompt(self.spec, proposal, pseudocode)
            code = ""
            code_ok = False
            for attempt in range(3):
                code_text = self._prompt_call("coding", code_prompt_data)
                try:
                    code = extract_code(code_text)
                except Exception as exc:
                    if attempt == 2:
                        self._fail(experiment_id, candidate, "coding", str(exc))
                        return
                    continue
                issues = validate_code(code, function_name, target_values)
                review = self._prompt_call(
                    "code_review", code_review_prompt(self.spec, pseudocode, code)
                )
                if not issues and verdict_is_pass(review):
                    code_ok = True
                    break
                code_prompt_data = dict(code_prompt_data)
                code_prompt_data["user"] += (
                    f"\n\nAttempt {attempt + 1} failed. Issues: {issues}. "
                    f"Reviewer feedback: {review}. Fix the code."
                )
            if not code_ok:
                self._fail(experiment_id, candidate, "coding", "code validation failed")
                return
            candidate.code = code
            try:
                SafeExecutor(code, function_name, target_values)
            except SandboxError as exc:
                self._fail(experiment_id, candidate, "coding", str(exc))
                return

            candidate.stage = "calibration"
            cal_text = self._prompt_call(
                "calibration", calibration_prompt(self.spec, proposal, code)
            )
            try:
                calibration = extract_json(cal_text)
            except Exception:
                calibration = self._fallback_calibration()
            if not calibration.get("parameters"):
                calibration = self._fallback_calibration()
            candidate.calibration = calibration

            candidate.stage = "optimizer"
            inputs = self.puzzle.prepare_inputs(seed, self.run_config)
            result = self.evaluator.optimize(code, calibration, inputs, seed=seed)
            if not result.success:
                self._fail(
                    experiment_id,
                    candidate,
                    "optimizer",
                    result.message or "optimization failed",
                )
                return
            candidate.parameters = result.params
            candidate.outputs = result.outputs

            candidate.stage = "scoring"
            violations = self.puzzle.validate_outputs(result.outputs, result.params)
            score = score_candidate(
                self.spec,
                result.outputs,
                result.params,
                calibration,
                violations,
                self.scoring_config,
            )
            candidate.fit = score.fit
            candidate.plausibility = score.plausibility
            candidate.parsimony = score.parsimony
            candidate.holdout_fit = score.holdout_fit
            candidate.total = score.total
            candidate.violations = score.violations

            candidate.stage = "referee"
            ref_text = self._prompt_call(
                "referee",
                referee_prompt(
                    self.spec,
                    proposal,
                    score.to_dict(),
                    result.outputs,
                    {
                        "audit": "pass",
                        "pseudocode_review": "pass",
                        "code_review": "pass",
                        "robustness": result.robustness,
                        "violations": score.violations,
                    },
                ),
            )
            try:
                referee = extract_json(ref_text)
            except Exception:
                referee = {
                    "score": score.total,
                    "recommendation": "major_revision",
                    "summary": "Referee response could not be parsed; using quantitative score.",
                }
            referee.setdefault("score", score.total)
            candidate.referee = referee
            candidate.stage = "scored"
            record = candidate.to_record()
            model_id = self.registry.save_model(experiment_id, record)
            self.registry.log_event(experiment_id, "scored", "ok", model_id, "")
        except Exception as exc:  # noqa: BLE001
            self._fail(
                experiment_id,
                candidate,
                candidate.stage or "unknown",
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}",
            )

    def run(
        self,
        n_runs: Optional[int] = None,
        experiment_id: Optional[str] = None,
        experiment_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        n_runs = int(n_runs or self.run_config.n_runs)
        config = {
            "puzzle": self.spec.id,
            "n_runs": n_runs,
            "seed": self.run_config.seed,
            "strategy_probs": self.run_config.strategy_probs,
            "parent_score_threshold": self.run_config.parent_score_threshold,
            "optimizer_maxiter": self.run_config.optimizer_maxiter,
            "optimizer_popsize": self.run_config.optimizer_popsize,
        }
        experiment_id = self.registry.create_experiment(
            self.spec.id, config, experiment_id=experiment_id or experiment_name
        )
        self.registry.log_event(experiment_id, "run", "started", detail=json.dumps(config))
        for i in range(n_runs):
            seed = int(self.run_config.seed) + i
            self._run_one(experiment_id, i, seed)
            self.registry.log_event(
                experiment_id,
                "run",
                "progress",
                detail=f"{i + 1}/{n_runs}",
            )
        summary = self.registry.summary(experiment_id)
        summary["baseline"] = self.puzzle.baseline_details()
        summary["experiment_id"] = experiment_id
        self.registry.log_event(experiment_id, "run", "completed", detail=json.dumps(summary))
        return summary
