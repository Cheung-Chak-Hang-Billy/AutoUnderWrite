#!/usr/bin/env python
"""Estimate benchmark targets from the transcribed data snapshots.

Usage:
    python scripts/estimate_targets.py [--output data/snapshots/targets_estimated.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from auto_underwrite.provenance import ROOT, estimate_targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(ROOT / "data" / "snapshots" / "targets_estimated.json"),
    )
    args = parser.parse_args()

    estimates = estimate_targets()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(estimates, indent=2, allow_nan=True), encoding="utf-8")
    print(json.dumps(estimates, indent=2, allow_nan=True))
    print(f"\nWrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
