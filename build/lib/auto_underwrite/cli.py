"""Command-line interface for AutoUnderwrite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from .config import LLMConfig, RunConfig, ScoringConfig
from .llm import LLMError, MockLLM, OpenAICompatibleLLM
from .orchestrator import Orchestrator
from .puzzles import load_puzzle
from .registry import Registry


def _load(puzzle_id: str):
    return load_puzzle(puzzle_id)


def cmd_run(args: argparse.Namespace) -> int:
    puzzle = _load(args.puzzle)
    run_config = RunConfig.load(Path(args.config)) if args.config else RunConfig()
    if args.n:
        run_config.n_runs = int(args.n)
    if args.seed is not None:
        run_config.seed = int(args.seed)
    scoring_config = ScoringConfig.load(Path(args.scoring)) if args.scoring else ScoringConfig()
    llm_config = LLMConfig.load(Path(args.llm_config)) if args.llm_config else LLMConfig()
    use_mock = args.mock or llm_config.provider == "mock"
    llm = MockLLM(puzzle.mock_dir) if use_mock else OpenAICompatibleLLM(llm_config)

    registry = Registry(args.registry)
    try:
        orchestrator = Orchestrator(
            puzzle=puzzle,
            llm=llm,
            registry=registry,
            run_config=run_config,
            scoring_config=scoring_config,
        )
        summary = orchestrator.run(
            n_runs=run_config.n_runs,
            experiment_id=args.experiment,
        )
    finally:
        registry.close()

    text = json.dumps(summary, indent=2, default=str)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


def cmd_baselines(args: argparse.Namespace) -> int:
    puzzle_ids = [args.puzzle] if args.puzzle else ["cat_multiple", "underwriting_cycle"]
    output: Dict[str, Any] = {}
    for puzzle_id in puzzle_ids:
        puzzle = _load(puzzle_id)
        output[puzzle_id] = {
            "title": puzzle.spec.title,
            "baseline": puzzle.baseline_details(),
            "targets": [t.to_dict() for t in puzzle.spec.targets],
            "holdout": [t.to_dict() for t in puzzle.spec.holdout],
        }
    print(json.dumps(output, indent=2))
    return 0


def cmd_spec(args: argparse.Namespace) -> int:
    puzzle = _load(args.puzzle)
    print(json.dumps(puzzle.spec.to_dict(), indent=2))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    registry = Registry(args.registry)
    try:
        if args.experiment:
            summary = registry.summary(args.experiment)
            summary["top"] = [
                {
                    "id": m["id"],
                    "model_name": m["model_name"],
                    "strategy": m["strategy"],
                    "fit": m["fit"],
                    "plausibility": m["plausibility"],
                    "parsimony": m["parsimony"],
                    "holdout_fit": m["holdout_fit"],
                    "total": m["total"],
                    "referee_score": m["referee_score"],
                }
                for m in registry.get_top(args.experiment, k=10)
            ]
        else:
            summary = {"error": "provide --experiment"}
    finally:
        registry.close()
    text = json.dumps(summary, indent=2, default=str)
    print(text)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    registry = Registry(args.registry)
    try:
        path = registry.export_jsonl(args.experiment, args.output)
    finally:
        registry.close()
    print(json.dumps({"exported": str(path)}))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    registry = Registry(args.registry)
    try:
        summary = registry.summary(args.experiment)
        scored = registry.get_models(args.experiment, successful_only=True)
        checks = {
            "has_scored_models": bool(scored),
            "has_model_above_60": any(float(m["total"]) >= 60 for m in scored),
            "has_holdout_pass": any(float(m["holdout_fit"]) >= 60 for m in scored),
            "all_outputs_finite": all(
                not (m["total"] != m["total"]) for m in scored  # NaN check
            ),
        }
        result = {"summary": summary, "checks": checks, "passed": all(checks.values())}
    finally:
        registry.close()
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="au", description="AutoUnderwrite: LLM discovery for insurance pricing"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the discovery pipeline")
    run.add_argument("--puzzle", required=True, choices=["cat_multiple", "underwriting_cycle"])
    run.add_argument("--n", type=int, default=None)
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--mock", action="store_true", help="use deterministic fixtures")
    run.add_argument("--experiment", default=None)
    run.add_argument("--registry", default="runs/registry.sqlite")
    run.add_argument("--config", default=None)
    run.add_argument("--scoring", default=None)
    run.add_argument("--llm-config", default=None)
    run.add_argument("--output", default=None)
    run.set_defaults(func=cmd_run)

    baselines = sub.add_parser("baselines", help="print baseline predictions")
    baselines.add_argument("--puzzle", default=None)
    baselines.set_defaults(func=cmd_baselines)

    spec = sub.add_parser("spec", help="print a puzzle specification")
    spec.add_argument("--puzzle", required=True)
    spec.set_defaults(func=cmd_spec)

    report = sub.add_parser("report", help="summarize an experiment")
    report.add_argument("--experiment", required=True)
    report.add_argument("--registry", default="runs/registry.sqlite")
    report.add_argument("--output", default=None)
    report.set_defaults(func=cmd_report)

    export = sub.add_parser("export", help="export experiment records to JSONL")
    export.add_argument("--experiment", required=True)
    export.add_argument("--registry", default="runs/registry.sqlite")
    export.add_argument("--output", required=True)
    export.set_defaults(func=cmd_export)

    validate = sub.add_parser("validate", help="run validation checks on an experiment")
    validate.add_argument("--experiment", required=True)
    validate.add_argument("--registry", default="runs/registry.sqlite")
    validate.set_defaults(func=cmd_validate)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except LLMError as exc:
        print(json.dumps({"error": str(exc)}))
        return 2
