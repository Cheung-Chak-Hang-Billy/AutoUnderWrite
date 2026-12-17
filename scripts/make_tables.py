#!/usr/bin/env python
"""Build paper tables from a registry.

Usage:
    python scripts/make_tables.py --registry runs/pilot.sqlite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from auto_underwrite.puzzles import load_puzzle
from auto_underwrite.registry import Registry
from auto_underwrite.scorer import score_candidate

ROOT = Path(__file__).resolve().parents[1]


def _baseline_row(puzzle_id: str) -> Dict[str, Any]:
    puzzle = load_puzzle(puzzle_id)
    outputs = puzzle.baseline()
    violations = puzzle.validate_outputs(outputs, {})
    score = score_candidate(
        puzzle.spec, outputs, {}, {"parameters": []}, violations
    )
    return {
        "model_name": f"{puzzle.spec.baseline_name} (baseline)",
        "strategy": "baseline",
        "fit": score.fit,
        "plausibility": score.plausibility,
        "parsimony": score.parsimony,
        "holdout_fit": score.holdout_fit,
        "total": score.total,
        "referee_score": 0.0,
    }


def _table(rows: List[Dict[str, Any]]) -> str:
    lines = [
        "| Model | Strategy | Fit | Plaus. | Pars. | Holdout | Total | Referee |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {model_name} | {strategy} | {fit:.2f} | {plausibility:.1f} | "
            "{parsimony:.1f} | {holdout_fit:.2f} | {total:.2f} | {referee_score:.0f} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def _latex(rows: List[Dict[str, Any]], caption: str, label: str) -> str:
    body = []
    for row in rows:
        body.append(
            "{model} & {strategy} & {fit:.2f} & {plausibility:.1f} & "
            "{parsimony:.1f} & {holdout:.2f} & {total:.2f} & {referee:.0f} \\\\".format(
                model=row["model_name"].replace("_", "\\_"),
                strategy=row["strategy"],
                fit=row["fit"],
                plausibility=row["plausibility"],
                parsimony=row["parsimony"],
                holdout=row["holdout_fit"],
                total=row["total"],
                referee=row["referee_score"],
            )
        )
    return (
        "\\begin{table}[t]\n\\centering\n"
        f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\small\n"
        "\\begin{tabular}{llrrrrrr}\n\\toprule\n"
        "Model & Strategy & Fit & Plaus. & Pars. & Holdout & Total & Referee \\\\\n"
        "\\midrule\n"
        + "\n".join(body)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=str(ROOT / "runs" / "pilot.sqlite"))
    parser.add_argument("--outdir", default=str(ROOT / "paper" / "tables"))
    args = parser.parse_args()

    registry = Registry(args.registry)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    experiments = registry.list_experiments()
    if not experiments:
        raise SystemExit(f"No experiments in {args.registry}")

    latest: Dict[str, Dict[str, Any]] = {}
    for experiment in experiments:
        latest[experiment["puzzle_id"]] = experiment

    all_rows: List[Dict[str, Any]] = []
    payload: Dict[str, Any] = {}
    for puzzle_id, experiment in latest.items():
        rows = [_baseline_row(puzzle_id)]
        for model in registry.get_top(
            experiment["id"], k=5, min_score=0.0, successful_only=True
        ):
            rows.append(
                {
                    "model_name": model["model_name"],
                    "strategy": model["strategy"],
                    "fit": float(model["fit"]),
                    "plausibility": float(model["plausibility"]),
                    "parsimony": float(model["parsimony"]),
                    "holdout_fit": float(model["holdout_fit"]),
                    "total": float(model["total"]),
                    "referee_score": float(model.get("referee_score", 0.0)),
                }
            )
        summary = registry.summary(experiment["id"])
        payload[puzzle_id] = {
            "experiment_id": experiment["id"],
            "summary": summary,
            "rows": rows,
        }
        all_rows.extend(rows)

        markdown = f"# {puzzle_id}\n\nExperiment: `{experiment['id']}`\n\n" + _table(rows)
        (outdir / f"{puzzle_id}.md").write_text(markdown, encoding="utf-8")
        (outdir / f"{puzzle_id}.tex").write_text(
            _latex(rows, f"Pilot results: {puzzle_id}.", f"tab:{puzzle_id}"),
            encoding="utf-8",
        )

    (outdir / "pilot_results.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    (outdir / "combined.md").write_text(_table(all_rows), encoding="utf-8")
    print(f"Wrote tables to {outdir}")
    registry.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
