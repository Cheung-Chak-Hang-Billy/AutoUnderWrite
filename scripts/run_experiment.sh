#!/usr/bin/env bash
# Run the real (LLM-backed) experiment for one puzzle.
#
#   PUZZLE=cat_multiple N=1000 WORKERS=4 ./scripts/run_experiment.sh
#
# The real provider is configured in configs/llm.yaml. The API key is read from
# the environment variable named there (OPENAI_API_KEY by default).
set -euo pipefail

cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-.venv/bin/python}"
PUZZLE="${PUZZLE:-cat_multiple}"
N="${N:-1000}"
SEED="${SEED:-42}"
WORKERS="${WORKERS:-4}"
REGISTRY="${REGISTRY:-runs/real.sqlite}"
EXPERIMENT="${EXPERIMENT:-${PUZZLE}_real}"
LLM_CONFIG="${LLM_CONFIG:-configs/llm.yaml}"
MAX_COST="${MAX_COST:-0}"
MAX_CALLS="${MAX_CALLS:-0}"
RESUME="${RESUME:-1}"
RETRY_FAILED="${RETRY_FAILED:-0}"

if [ ! -x "$PYTHON" ]; then
  echo "Python not found at $PYTHON. Run: python3 -m venv .venv && make install" >&2
  exit 1
fi

if [ -z "${OPENAI_API_KEY:-}" ] && grep -q 'api_key_env: OPENAI_API_KEY' "$LLM_CONFIG"; then
  echo "OPENAI_API_KEY is not set. Export it or change api_key_env in $LLM_CONFIG." >&2
  exit 1
fi

if ! grep -q 'provider: openai' "$LLM_CONFIG"; then
  echo "Provider in $LLM_CONFIG is not 'openai'; this script is for real runs." >&2
  echo "Set provider: openai (any OpenAI-compatible endpoint works)." >&2
  exit 1
fi

mkdir -p runs

ARGS=(
  run
  --puzzle "$PUZZLE"
  --n "$N"
  --seed "$SEED"
  --workers "$WORKERS"
  --experiment "$EXPERIMENT"
  --registry "$REGISTRY"
  --llm-config "$LLM_CONFIG"
  --output "runs/${EXPERIMENT}_summary.json"
)

if [ "$RESUME" = "1" ]; then
  ARGS+=(--resume)
fi
if [ "$RETRY_FAILED" = "1" ]; then
  ARGS+=(--retry-failed)
fi
if [ "$MAX_COST" != "0" ]; then
  ARGS+=(--max-cost "$MAX_COST")
fi
if [ "$MAX_CALLS" != "0" ]; then
  ARGS+=(--max-calls "$MAX_CALLS")
fi

echo "Puzzle:     $PUZZLE"
echo "Runs:       $N"
echo "Workers:    $WORKERS"
echo "Registry:   $REGISTRY"
echo "Experiment: $EXPERIMENT"
echo "Resume:     $RESUME"
echo "Max cost:   $MAX_COST (0 = unlimited)"
echo

"$PYTHON" -m auto_underwrite "${ARGS[@]}"
