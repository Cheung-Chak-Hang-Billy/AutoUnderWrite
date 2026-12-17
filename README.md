# AutoUnderwrite

**AutoUnderwrite** is an AutoTheory-style, LLM-driven discovery system for insurance-pricing theories. It generates candidate pricing mechanisms, audits their mathematics, translates them into executable code, calibrates them against empirical moments, scores them for fit, plausibility, and parsimony, and stores every candidate in a reproducible registry.

The repository ships with two benchmark puzzles:

1. **The Catastrophe Multiple Curve** — why catastrophe bonds and reinsurance trade at roughly 2–5× expected loss, and why the multiple is steeply decreasing in expected loss.
2. **The Catastrophe Underwriting Cycle** — why prices cycle between hard and soft markets even when expected losses are stable.

This is a research prototype. It is designed to be transparent and reproducible, not to be used as an automated underwriting decision system.

---

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Inspect the puzzles and baselines
au baselines
au spec --puzzle cat_multiple

# Run the deterministic mock pipeline
au run --puzzle cat_multiple --mock --n 2 --registry runs/demo.sqlite

# Summarize
au report --experiment <experiment_id> --registry runs/demo.sqlite

# Or run the deterministic pilot and build the paper tables
./scripts/run_demo.sh
```

The mock pipeline uses deterministic fixtures under each puzzle's `mock/` directory. It exercises every stage without making LLM calls.

Useful make targets:

```bash
make test       # run the test suite
make targets    # reproduce the target estimates from data/raw
make pilot      # run both puzzles and build paper/tables
make smoke      # one real LLM run, to check keys and provider settings
make paper      # compile paper/main.tex (requires pdflatex)
```

### Run the real 1,000-run experiment

The real run uses any OpenAI-compatible endpoint. Set the provider in
`configs/llm.yaml`, export the key, and use the launcher:

```bash
export OPENAI_API_KEY=...

# 1. Smoke test one run
make smoke PUZZLE=cat_multiple

# 2. Measure cost on 20 runs
.venv/bin/au run --puzzle cat_multiple --n 20 --seed 1 \
  --experiment cat_cost --registry runs/cost.sqlite
.venv/bin/python scripts/estimate_cost.py \
  --registry runs/cost.sqlite --experiment cat_cost --runs 1000

# 3. Main run (resumable, budget-guarded)
PUZZLE=cat_multiple N=1000 WORKERS=4 MAX_COST=50 \
  ./scripts/run_experiment.sh

# 4. Summarize
.venv/bin/au report --experiment cat_multiple_real --registry runs/real.sqlite
```

`--resume` continues an interrupted experiment without repeating completed
runs. `--workers` overlaps network-bound LLM calls. `--max-cost` and
`--max-calls` stop the process when the budget is exhausted, leaving unfinished
runs pending. See `docs/running_experiments.md` for provider setup, cost
planning, monitoring SQL, and scientific caveats.

---

## The AutoTheory structure

AutoUnderwrite keeps the ten-stage AutoTheory pipeline:

| Stage | Purpose |
|---|---|
| 0. Problem analysis | Analyze the puzzle, baseline failure, dead ends, constraints |
| 1. Theory evolution | Random, mutate, or crossover pricing mechanisms |
| 2. Mathematical audit | Check derivations, dimensions, boundary conditions, monotonicity |
| 3. Pseudocode + review | Translate the proposal into structured pricing pseudocode |
| 4. Code + review | Translate pseudocode into sandboxed Python |
| 5. Calibration agent | Specify parameter bounds, defaults, and test values |
| 6. Parameter optimization | Differential evolution on relative squared errors |
| 7. Quantitative scoring | Fit 50%, plausibility 25%, parsimony 25% |
| 8. Simulated referee | Structured referee report used for mutation |
| 9. Registry | Save all artifacts, scores, code, seeds, and metadata |

Diversity comes from 20 expert personas, with a 20% default / 80% one-to-three-persona mixture.

---

## Insurance-specific design choices

AutoTheory was built for asset-pricing puzzles. Insurance requires several changes:

- **Premium functional instead of SDF.** A theory maps loss primitives, capital, ambiguity, and market structure into a premium or rate-on-line.
- **Actuarial axioms.** Premium ≥ expected loss, monotonicity, scale invariance, sensible boundary behavior, peak-peril ordering.
- **Hidden holdout moments.** The generation LLM sees three fit targets; holdout moments from a different peril or period are used only for validation.
- **Anti-hardcoding sandbox.** Generated code cannot read files or the network, cannot import dangerous modules, and is scanned for constants equal to target values.
- **Negative controls.** Shuffled-target runs are part of the validation plan to detect curve-fitting.
- **Insurance plausibility bounds.** Risk aversion, safety loading, cost of capital, ambiguity aversion, capital ratio, and other parameters must lie in defensible ranges.

---

## Puzzle 1: The Catastrophe Multiple Curve

Benchmark facts from Lane & Mahul (2008):

- At 0.5% expected loss: **8.15×**; at 1%: **5.24×**; at 2%: **3.79×**; at 5%: **2.91×**.
- All-deal long-run average: **2.69×**.
- Peak-peril vs non-peak ratio: **2.79 / 1.31 ≈ 2.13**.
- Hard-market vs soft-market ratio at 2% expected loss: **4.66 / 3.42 ≈ 1.36**.

The baseline is the actuarial standard-deviation principle:

\[
P = \mu + \lambda \sigma + c,
\qquad
M = 1 + \lambda \frac{\sigma}{\mu} + \frac{c}{\mu}.
\]

With a plausible safety loading, the baseline predicts a flatter curve and a lower level. Matching the low-layer target requires an implied loading near 0.5, which is the quantitative gap.

### Target reconciliation

The 2.69 average is **not** a weighted average of the four curve points: every point in the 0.5%–5% range is at least 2.91, so no weighting can produce 2.69. The `multiple_avg` output is therefore the model's multiple at the sample-average expected loss. A log-log fit to the published curve has slope −0.444 and \(R^2=0.967\), and solving at a multiple of 2.69 gives an average expected loss of **5.16%**. That derived value is the calibration input. Run `python scripts/estimate_targets.py` to reproduce the estimate and its bootstrap interval. See `docs/data_provenance.md`.

---

## Puzzle 2: The Catastrophe Underwriting Cycle

The frictionless competitive-capital baseline predicts:

- cycle amplitude = 1,
- persistence = 0,
- post-shock response = 0.

The data show persistent hard and soft markets, delayed capital inflows, and a negative capital-price correlation. The puzzle requires dynamic state variables and conditional moments. The simulation is annual, so the 12-month response is one period. Cycle amplitude is \(\exp(2\,\mathrm{sd}(\log M_t))\) after burn-in. See `src/auto_underwrite/puzzles/underwriting_cycle/spec.yaml`.

---

## Pilot results

The repository ships with deterministic fixtures so the whole pipeline runs without an API key. The fixtures are **authored models, not LLM discoveries**; they exist to test the machinery and to make the scoring reproducible.

| Model | Fit | Plaus. | Pars. | Holdout | Total | Referee |
|---|---:|---:|---:|---:|---:|---:|
| Standard-deviation baseline | 8.87 | 100.0 | 100.0 | 13.77 | 54.44 | — |
| Tail-loading fixture | 92.14 | 100.0 | 70.0 | 94.16 | 88.57 | 76 |
| Frictionless-capital baseline | 2.22 | 100.0 | 100.0 | 4.24 | 51.11 | — |
| Capital-gap fixture | 100.0 | 100.0 | 50.0 | 69.54 | 87.50 | 72 |

Reproduce with `./scripts/run_demo.sh`, or read the generated tables in `paper/tables/`.

---

## Repository layout

```text
src/auto_underwrite/
  cli.py                 # `au` command line
  orchestrator.py        # ten-stage pipeline
  evaluator.py           # differential evolution and robustness
  scorer.py              # fit/plausibility/parsimony and gates
  sandbox.py             # AST checks, restricted execution, leakage scan
  registry.py            # SQLite registry
  provenance.py          # target estimation and data checks
  llm.py                 # mock and OpenAI-compatible clients
  personas.py            # 20 expert personas
  prompts.py             # stage prompts
  puzzles/
    cat_multiple/
    underwriting_cycle/
configs/
data/raw/                # transcribed published moments
data/snapshots/          # estimated targets with provenance
docs/                    # design and data-provenance notes
paper/main.tex           # working paper
paper/tables/            # generated pilot tables
scripts/                 # target estimator, table builder, demo
tests/
```

---

## Scoring

\[
\text{Fit}=100\exp(-\bar e/20),
\qquad
\text{Parsimony}=\max(0,100-10n_{\text{free}}),
\]

\[
\text{Total}=0.50\,\text{Fit}+0.25\,\text{Plausibility}+0.25\,\text{Parsimony}.
\]

`\bar e` is the average percentage error across fit targets. Holdout and axiom gates cap the total when a model fails generalization or violates a pricing axiom. See `configs/scoring.yaml`.

---

## Reproducibility

Every experiment stores:

- puzzle and target version,
- config and seed,
- proposal, audit, pseudocode, code,
- calibration bounds and optimized parameters,
- outputs, sub-scores, holdout score, referee report,
- token and cost metadata (when using a real LLM).

Export a run with:

```bash
au export --experiment <id> --registry runs/cat.sqlite --output runs/cat.jsonl
```

---

## Status

This is a working research scaffold:

- The full pipeline runs end-to-end with deterministic mock fixtures.
- Both puzzle specs, baselines, scoring, sandbox, registry, and CLI are implemented.
- Targets are reproduced from transcribed data, with a documented correction of the 2.69 average and the cycle time units.
- The paper draft is in `paper/main.tex`; pilot tables are generated from the registry.
- Real LLM calls are supported through an OpenAI-compatible endpoint.
- Phase 0 data construction (freezing deal-level data and re-estimating targets) is the next step before a publication-scale run.

**Not yet done:** the 1,000-run LLM experiment, independent referees, and the frozen deal-level panel. The pilot fixtures are authored and must not be reported as discovery results.

See `docs/design.md` for the full design, `docs/running_experiments.md` for the real-run guide, `docs/data_provenance.md` for data notes, and `paper/README.md` for the paper plan.
