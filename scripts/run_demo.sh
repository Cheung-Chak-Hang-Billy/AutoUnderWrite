#!/usr/bin/env bash
# Reproduce the deterministic pilot and the paper tables.
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
REGISTRY="${REGISTRY:-runs/pilot.sqlite}"

mkdir -p runs paper/tables
rm -f "$REGISTRY"

"$PYTHON" -m auto_underwrite run \
  --puzzle cat_multiple --mock --n 1 --seed 1 \
  --experiment cat_pilot --registry "$REGISTRY" \
  | tee runs/cat_pilot.json

"$PYTHON" -m auto_underwrite run \
  --puzzle underwriting_cycle --mock --n 1 --seed 2 \
  --experiment cycle_pilot --registry "$REGISTRY" \
  | tee runs/cycle_pilot.json

"$PYTHON" -m auto_underwrite report \
  --experiment cat_pilot --registry "$REGISTRY" \
  --output runs/cat_report.json

"$PYTHON" -m auto_underwrite report \
  --experiment cycle_pilot --registry "$REGISTRY" \
  --output runs/cycle_report.json

"$PYTHON" scripts/make_tables.py --registry "$REGISTRY"

echo "Pilot complete. Tables are in paper/tables/."
