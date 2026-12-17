#!/usr/bin/env python
"""Project full-run cost from a pilot experiment.

Usage:
    python scripts/estimate_cost.py --registry runs/smoke.sqlite \
        --experiment cat_smoke --runs 1000
"""

from __future__ import annotations

import argparse
import json

from auto_underwrite.registry import Registry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="runs/real.sqlite")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--runs", type=int, default=1000)
    parser.add_argument("--input-price", type=float, default=0.15)
    parser.add_argument("--output-price", type=float, default=0.60)
    args = parser.parse_args()

    registry = Registry(args.registry)
    try:
        summary = registry.summary(args.experiment)
        usage = summary.get("llm_usage") or {}
    finally:
        registry.close()

    attempted = int(usage.get("session_runs") or summary.get("n_attempted") or 0)
    if not attempted or not usage:
        raise SystemExit(
            "No per-session usage recorded. Run a small real pilot first "
            "(the mock client records no tokens)."
        )

    prompt = float(usage.get("prompt_tokens", 0))
    completion = float(usage.get("completion_tokens", 0))
    per_run_prompt = prompt / attempted
    per_run_completion = completion / attempted
    projected_cost = (
        per_run_prompt * args.runs / 1_000_000.0 * args.input_price
        + per_run_completion * args.runs / 1_000_000.0 * args.output_price
    )

    payload = {
        "experiment": args.experiment,
        "pilot_runs": attempted,
        "pilot_tokens": {"prompt": int(prompt), "completion": int(completion)},
        "per_run_tokens": {
            "prompt": round(per_run_prompt, 1),
            "completion": round(per_run_completion, 1),
            "total": round(per_run_prompt + per_run_completion, 1),
        },
        "projected_runs": args.runs,
        "projected_tokens": {
            "prompt": int(per_run_prompt * args.runs),
            "completion": int(per_run_completion * args.runs),
        },
        "projected_cost_usd": round(projected_cost, 2),
        "prices_per_million": {
            "input": args.input_price,
            "output": args.output_price,
        },
        "stages": usage.get("stages", {}),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
