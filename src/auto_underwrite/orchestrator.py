"""Pipeline orchestration: generation, verification, evaluation, registry."""

from __future__ import annotations

import json
import random
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import RunConfig, ScoringConfig
from .evaluator import Evaluator
from .llm import (
    BudgetExceeded,
    LLMClient,
    extract_code,
    extract_json,
    verdict_is_pass,
)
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

    def _json_call(
        self, stage: str, prompt: Dict[str, str], retries: int = 2
    ) -> Dict[str, Any]:
        """Call the model and parse JSON, re-asking if the response is malformed."""
        text = self._prompt_call(stage, prompt)
        last_error: Optional[Exception] = None
        for attempt in range(retries + 1):
            try:
                return extract_json(text)
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt == retries:
                    break
                repair_prompt = {
                    "system": prompt["system"],
                    "user": (
                        prompt["user"]
                        + "\n\nYour previous response could not be parsed as JSON: "
                        + f"{exc}.\nReturn ONLY one complete JSON object. "
                        "Use double quotes for all keys and strings. "
                        "Do not use markdown fences. Do not add prose."
                    ),
                }
                text = self._prompt_call(stage, repair_prompt)
        assert last_error is not None
        raise last_error

    @staticmethod
    def _note(message: str) -> None:
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] {message}",
            file=sys.stderr,
            flush=True,
        )

    def _fail(
        self, experiment_id: str, candidate: Candidate, stage: str, error: str
    ) -> Dict[str, Any]:
        candidate.stage = stage
        candidate.error = error
        record = candidate.to_record()
        model_id = self.registry.save_model(experiment_id, record)
        self.registry.log_event(experiment_id, stage, "failed", model_id, error)
        return {
            "run_index": candidate.run_index,
            "scored": False,
            "stage": stage,
            "model_name": candidate.model_name,
            "error": error.splitlines()[0] if error else "",
        }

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
            run_index=run_index,
            stage="analysis",
        )

        try:
            analysis = self._prompt_call(
                "problem_analysis", analysis_prompt(self.spec, persona)
            )
            candidate.analysis = analysis
            self._note(f"run {candidate.run_index}: problem analyzed")

            proposal = self._json_call(
                "theory_evolution",
                evolution_prompt(self.spec, analysis, strategy, parents),
            )
            candidate.proposal = proposal
            candidate.model_name = str(proposal.get("model_name", f"model_{run_index}"))

            candidate.stage = "math_audit"
            audit = self._prompt_call("math_audit", audit_prompt(proposal))
            candidate.audit = audit
            if not verdict_is_pass(audit):
                passed = False
                current = proposal
                for attempt in range(2):
                    try:
                        fixed = self._json_call(
                            "fix_math", fix_prompt(current, audit), retries=1
                        )
                    except Exception:
                        continue
                    fixed_audit = self._prompt_call("math_audit", audit_prompt(fixed))
                    fixed_passed = verdict_is_pass(fixed_audit)
                    candidate.repair_history.append(
                        {
                            "attempt": attempt + 1,
                            "model_name": str(fixed.get("model_name", "")),
                            "passed": fixed_passed,
                            "audit_tail": fixed_audit[-600:],
                        }
                    )
                    if fixed_passed:
                        candidate.fixed_proposal = fixed
                        proposal = fixed
                        candidate.proposal = fixed
                        candidate.model_name = str(
                            fixed.get("model_name", candidate.model_name)
                        )
                        candidate.audit = fixed_audit
                        passed = True
                        break
                    # The next repair must see the proposal the audit just judged,
                    # not the original proposal.
                    current = fixed
                    audit = fixed_audit
                if not passed:
                    return self._fail(
                        experiment_id, candidate, "math_audit", "audit failed"
                    )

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
                    return self._fail(
                        experiment_id, candidate, "pseudocode", "pseudocode review failed"
                    )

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
                        return self._fail(experiment_id, candidate, "coding", str(exc))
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
                return self._fail(
                    experiment_id, candidate, "coding", "code validation failed"
                )
            candidate.code = code
            self._note(f"run {candidate.run_index}: code passed sandbox")
            try:
                SafeExecutor(code, function_name, target_values)
            except SandboxError as exc:
                return self._fail(experiment_id, candidate, "coding", str(exc))

            candidate.stage = "calibration"
            try:
                calibration = self._json_call(
                    "calibration",
                    calibration_prompt(self.spec, proposal, code),
                    retries=1,
                )
            except Exception:
                calibration = self._fallback_calibration()
            if not calibration.get("parameters"):
                calibration = self._fallback_calibration()
            candidate.calibration = calibration

            candidate.stage = "optimizer"
            inputs = self.puzzle.prepare_inputs(seed, self.run_config)
            result = self.evaluator.optimize(code, calibration, inputs, seed=seed)
            if not result.success:
                return self._fail(
                    experiment_id,
                    candidate,
                    "optimizer",
                    result.message or "optimization failed",
                )
            candidate.parameters = result.params
            candidate.outputs = result.outputs
            self._note(f"run {candidate.run_index}: calibrated")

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
            self._note(f"run {candidate.run_index}: refereeing")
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
            return {
                "run_index": candidate.run_index,
                "scored": True,
                "stage": "scored",
                "model_name": candidate.model_name,
                "total": score.total,
                "holdout_fit": score.holdout_fit,
                "referee_score": float(referee.get("score", 0.0) or 0.0),
                "violations": len(score.violations),
            }
        except BudgetExceeded:
            # Do not store a partial row: the run index stays pending so a later
            # resume retries it after the budget is raised.
            raise
        except Exception as exc:  # noqa: BLE001
            return self._fail(
                experiment_id,
                candidate,
                candidate.stage or "unknown",
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}",
            )

    def _budget_exhausted(self) -> bool:
        max_cost = float(getattr(self.llm, "max_cost_usd", 0.0) or 0.0)
        max_calls = int(getattr(self.llm, "max_calls", 0) or 0)
        usage = getattr(self.llm, "usage", None)
        if usage is None:
            return False
        if max_cost and usage.cost_usd >= max_cost:
            return True
        if max_calls and usage.calls >= max_calls:
            return True
        return False

    def _log_usage(self, experiment_id: str, session_runs: int = 0) -> None:
        usage = getattr(self.llm, "usage", None)
        if usage is not None:
            payload = usage.to_dict()
            payload["session_runs"] = int(session_runs)
            self.registry.log_event(
                experiment_id, "usage", "snapshot", detail=json.dumps(payload)
            )

    def run(
        self,
        n_runs: Optional[int] = None,
        experiment_id: Optional[str] = None,
        experiment_name: Optional[str] = None,
        resume: bool = False,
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
            "max_workers": self.run_config.max_workers,
            "model": getattr(self.llm, "config", None).model
            if getattr(self.llm, "config", None)
            else "mock",
        }
        existing = (
            self.registry.get_experiment(experiment_id) if experiment_id else None
        )
        if existing and not resume:
            raise ValueError(
                f"experiment '{experiment_id}' already exists; pass --resume to continue it"
            )
        if not existing:
            experiment_id = self.registry.create_experiment(
                self.spec.id, config, experiment_id=experiment_id or experiment_name
            )
            self.registry.log_event(
                experiment_id, "run", "started", detail=json.dumps(config)
            )
        else:
            self.registry.log_event(
                experiment_id, "run", "resumed", detail=json.dumps(config)
            )
        assert experiment_id is not None

        completed = self.registry.completed_indices(experiment_id) if existing else set()
        pending = [i for i in range(n_runs) if i not in completed]
        skipped = len(completed & set(range(n_runs)))
        attempted = 0
        stopped_reason = ""
        workers = max(1, int(self.run_config.max_workers or 1))
        lock = threading.Lock()

        def one(index: int) -> None:
            nonlocal attempted, stopped_reason
            if self._budget_exhausted():
                with lock:
                    stopped_reason = stopped_reason or "budget"
                return
            seed = int(self.run_config.seed) + index
            started = time.monotonic()
            try:
                result = self._run_one(experiment_id, index, seed) or {}
                with lock:
                    attempted += 1
                    done = attempted
                    total = len(pending)
                elapsed = time.monotonic() - started
                if result.get("scored"):
                    self._note(
                        f"[{done}/{total}] run {index} scored "
                        f"total={float(result.get('total', 0.0)):.1f} "
                        f"holdout={float(result.get('holdout_fit', 0.0)):.1f} "
                        f"({elapsed:.0f}s)"
                    )
                else:
                    self._note(
                        f"[{done}/{total}] run {index} FAILED at "
                        f"{result.get('stage', 'unknown')}: "
                        f"{str(result.get('error', ''))[:120]} ({elapsed:.0f}s)"
                    )
                self.registry.log_event(
                    experiment_id, "run", "progress", detail=f"{done} this session"
                )
            except BudgetExceeded as exc:
                with lock:
                    stopped_reason = stopped_reason or str(exc)
            finally:
                if attempted and attempted % 5 == 0:
                    self._log_usage(experiment_id, attempted)

        self._note(
            f"Experiment {experiment_id}: {skipped} already complete, "
            f"{len(pending)} pending, workers={workers}"
        )
        if not pending:
            self._note("Nothing to do: all requested runs already have a stored outcome.")
        else:
            self._note("Ctrl-C is safe. Rerun the same command with --resume to continue.")

        try:
            if workers == 1:
                for index in pending:
                    one(index)
                    if stopped_reason:
                        break
                    if self._budget_exhausted():
                        stopped_reason = "budget"
                        break
            else:
                pool = ThreadPoolExecutor(max_workers=workers)
                futures = {pool.submit(one, index): index for index in pending}
                try:
                    for future in as_completed(futures):
                        try:
                            future.result()
                        except Exception:  # noqa: BLE001 - already recorded in registry
                            pass
                        if stopped_reason:
                            for other in futures:
                                other.cancel()
                except KeyboardInterrupt:
                    stopped_reason = "interrupted"
                    for other in futures:
                        other.cancel()
                    raise
                finally:
                    pool.shutdown(wait=False, cancel_futures=True)
        except KeyboardInterrupt:
            self._log_usage(experiment_id, attempted)
            self._note(
                "Interrupted. Completed runs are saved; rerun the same command "
                "with --resume to continue."
            )
            raise

        self._log_usage(experiment_id, attempted)
        summary = self.registry.summary(experiment_id)
        summary["baseline"] = self.puzzle.baseline_details()
        summary["experiment_id"] = experiment_id
        summary["n_requested"] = n_runs
        summary["n_attempted"] = attempted
        summary["n_skipped_existing"] = skipped
        summary["stopped_reason"] = stopped_reason
        summary["llm_usage"] = self.registry.latest_usage(experiment_id)
        self.registry.log_event(experiment_id, "run", "completed", detail=json.dumps(summary))
        return summary
