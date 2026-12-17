# AutoUnderwrite: design document

## 1. Purpose

AutoUnderwrite is a research system that searches for **economic mechanisms**
that reproduce empirical insurance-pricing moments. It is not a pricing engine
and it does not recommend underwriting actions. The output is a ranked registry
of candidate theories, each with a derivation, pseudocode, executable code,
calibrated parameters, out-of-sample checks, and a referee report.

The design adapts AutoTheory (the LLM-driven theory-discovery pipeline for asset
pricing) to insurance. Three changes are substantive:

1. The object being discovered is a **premium functional**, not a stochastic
   discount factor.
2. Candidate code must satisfy **actuarial axioms** and cannot read data at
   runtime.
3. Generalization is measured with **hidden holdout moments** from a different
   peril, market state, or time period.

## 2. Pipeline

| Stage | Input | Output | Failure handling |
|---:|---|---|---|
| 0 | Puzzle spec, persona | Structured problem analysis | Record failure |
| 1 | Analysis, strategy, parents | JSON theory proposal | Retry via strategy |
| 2 | Proposal | PASS/FAIL math audit | Up to 2 fix-and-reaudit cycles |
| 3 | Proposal | Structured pseudocode | Up to 2 review retries |
| 4 | Pseudocode | Python implementation | Up to 3 code attempts |
| 5 | Code, proposal | Parameter bounds, defaults, test values | Fallback to spec bounds |
| 6 | Code, bounds, common inputs | Optimized parameters and outputs | Differential evolution, then robustness |
| 7 | Outputs, parameters | Fit, plausibility, parsimony, holdout, gates | Score caps on failure |
| 8 | Proposal, scores, outputs | Referee report | Fallback to quantitative score |
| 9 | All artifacts | SQLite registry rows and events | Reproducible export |

Stages 0–1 generate. Stages 2–4 verify. Stages 5–9 evaluate. The split matters:
the generator never sees the holdout moments, and the scorer never edits the
theory.

### Stage 1: strategies and personas

Each run draws a strategy from `{random, mutate, crossover}` with default
probabilities 0.35/0.35/0.30 and a persona configuration.

- With probability 0.2 the persona is `default`.
- Otherwise the system samples 1–3 distinct perspectives from 19 non-default
  personas.

The 20 personas cover actuarial, ruin-theoretic, financial, behavioral,
informational, institutional, network, econometric, catastrophe-modeling,
reinsurance, and contrarian perspectives. The persona only changes the prompt;
it never changes the scoring.

Mutate and crossover select parents from the top-scoring successful models above
a score threshold, weighted by referee score. Mutation prompts prefer
simplification. Crossover prompts prefer fewer parameters than the sum of the
parents.

### Stage 2: mathematical audit

The audit checks dimensional consistency, boundary conditions, monotonicity,
market clearing, first-order conditions, and whether the premium formula follows
from the primitives. It returns `OVERALL: PASS` or `OVERALL: FAIL` and up to two
fix-and-reaudit cycles are allowed. The audit does **not** check whether the
calibrated numbers match the data; that is the scorer's job.

### Stages 3–4: pseudocode and code

Pseudocode is organized into `PARAMETERS`, `DERIVATION`, `COMPUTE OUTPUTS`, and
`CONDITIONAL MOMENTS`. The code stage extracts a Python function, validates it
statically, executes it in the sandbox, and reviews it against the pseudocode.
Any target constant, file access, network access, or forbidden import is a hard
failure.

### Stage 5–6: calibration and optimization

The calibration agent proposes bounds, defaults, and robustness test values.
The evaluator runs differential evolution on the sum of relative squared errors
to the visible targets, with a penalty for axiom violations. Defaults are
retained if they beat the optimizer. Robustness requires finite outputs at the
default and at the declared test values.

## 3. Scoring

For fit targets with observed values \(y_i\) and model outputs \(\hat y_i\),

\[
e = \frac{1}{n}\sum_{i=1}^{n}\min\left(\frac{|\hat y_i-y_i|}{|y_i|},1\right),
\qquad
\text{Fit}=100\exp\left(-\frac{100e}{20}\right).
\]

Parsimony is

\[
\text{Parsimony}=\max(0,100-10\,n_{\text{free}}).
\]

Plausibility starts at 100 and subtracts a capped penalty for parameters outside
their economically defensible bounds. The total is

\[
\text{Total}=0.50\,\text{Fit}+0.25\,\text{Plausibility}+0.25\,\text{Parsimony}.
\]

Two gates apply after the weighted total:

- **Holdout gate:** if the holdout fit is below 60, the total is capped at 60.
- **Axiom gate:** if any actuarial axiom is violated, the total is capped at 40.

The caps prevent a model from buying a high score with in-sample fit while
failing out of sample or violating a pricing axiom. The referee score is stored
separately and is **not** part of the total; it is used for parent selection and
for human review.

### Why the score is not the referee score

AutoTheory reports a high correlation between its quantitative score and its
LLM referee score, which is a warning sign: the same model family generated the
theory and judged it. AutoUnderwrite keeps the two separate, records both, and
recommends human or independent-model validation for any headline claim.

## 4. Actuarial axioms

The current checks are deliberately simple and auditable:

1. **Premium covers expected loss:** every multiple is at least 1.
2. **Monotonicity in expected loss:** the multiple is non-increasing as expected
   loss rises.
3. **Peak-peril ordering:** peak perils are not cheaper than non-peak perils.
4. **Positivity and finiteness:** every output is finite and non-negative.
5. **Amplitude and persistence bounds:** cycle amplitude is at least 1 and
   persistence lies in [0, 1].
6. **Positive shock response:** a large loss does not reduce prices.

Future checks should include scale invariance, additivity for independent
layers, no-arbitrage bounds, and consistency with limited liability.

## 5. Sandbox

Generated code is untrusted. The sandbox combines:

- **AST validation:** rejects `open`, `exec`, `eval`, `compile`, dangerous
  modules, dunder attributes, and file or network methods.
- **Restricted builtins:** only safe builtins and a restricted import hook.
- **Allowed imports:** `math`, `numpy`, `scipy`, `statistics`.
- **Target-leakage scan:** flags numeric or string constants equal to a visible
  target.
- **Timeout:** `SIGALRM` on the main thread; long-running code is killed.
- **Determinism:** common random inputs are prepared once and passed to every
  candidate.

This is a research-grade guard, not a security boundary. Untrusted production
code should run in a separate container with no network and a read-only
filesystem.

## 6. Registry

SQLite tables:

- `experiments`: puzzle, timestamp, config, data hash, git commit.
- `models`: name, strategy, persona, generation, sub-scores, holdout, total,
  referee score, stage, error, full record JSON, code.
- `events`: stage-level status and detail.

The full record JSON preserves the analysis, audit, fixed proposal, pseudocode,
code, calibration, parameters, outputs, violations, and referee report. This is
what makes a run auditable after the fact.

## 7. Puzzle 1: the catastrophe multiple curve

**Question.** Why do catastrophe layers trade at 2–8x expected loss, with a
steeply decreasing multiple, when standard actuarial and no-arbitrage
benchmarks predict a much flatter and lower curve?

**Baseline.** The standard-deviation principle:

\[
P=\mu+\lambda\sigma+c,
\qquad
M=1+\lambda\frac{\sigma}{\mu}+\frac{c}{\mu}.
\]

With a plausible safety loading (0.10–0.20), the baseline predicts roughly
3.1x at a 0.5% expected loss and 1.7x at 5%. The data are 8.15x and 2.91x.
Matching the low layer requires an implied loading near 0.5.

**Visible targets.** Five points: the all-deal average (2.69), 0.5% (8.15), 1%
(5.24), 2% (3.79), and 5% (2.91).

**Holdout.** Peak-peril ratio 2.13; hard/soft ratio 1.36 at a 2% expected loss.

**Target reconciliation.** The 2.69 average is evaluated at the sample-average
expected loss of 5.16%, derived by solving the published log-log curve. It is
not a weighted average of the four curve points. See
`docs/data_provenance.md`.

## 8. Puzzle 2: the catastrophe underwriting cycle

**Question.** Why do catastrophe prices cycle between hard and soft markets when
expected losses are stable?

**Baseline.** Frictionless competitive capital: price equals expected loss plus
a constant cost of capital, capital adjusts instantly, and there is no
predictable cycle. The baseline predicts amplitude 1, persistence 0, and a zero
shock response.

**Visible targets.** Cycle amplitude 1.40, annual AR(1) persistence 0.80, and a
one-year post-shock response of +40%.

**Holdout.** Hard/soft ratio 1.36 and a strongly negative capital-price
correlation (−0.75 ± 0.25).

**Time units.** The simulation is annual. The 12-month response is one period.
This corrects an earlier draft that used a 12-period horizon while treating
persistence as an annual AR(1).

**Amplitude definition.** \(\exp(2\,\mathrm{sd}(\log M_t))\) after burn-in. A
global max/min across paths is too sensitive to rare tail draws.

## 9. Experimental protocol

### Pilot

- 100 runs per puzzle, 10 seeds, mock fixtures.
- Purpose: pipeline integration, scoring calibration, runtime.

### Main run

- 1,000 runs per puzzle.
- 5 seeds per configuration.
- Personas sampled as specified; strategies adaptive.
- Holdout moments never shown to the generator.
- All runs stored in the registry; failures are reported, not discarded.

### Run operations

Real runs are long and expensive, so the runner supports three operational
controls:

- **Resume.** Each model row stores its `run_index`. On `--resume`, completed
  indices are skipped, so an interrupted process continues without re-spending
  tokens. Runs that died before storing a row are retried.
- **Budget guard.** The client records prompt and completion tokens from the
  API response, estimates cost from configured per-million prices, and stops
  before the next call when `--max-cost` or `--max-calls` is exhausted. The
  summary records `stopped_reason`; unfinished indices stay pending.
- **Workers.** `--workers` overlaps network-bound LLM calls. `--workers 1` is
  deterministic; higher values let parent selection see results in completion
  order. The run's seed is fixed either way, and every artifact is stored.

The registry summary includes the latest token/cost snapshot. The
`scripts/estimate_cost.py` helper projects a full run from a small real pilot.

### Controls

- Shuffled-target runs.
- Placebo target vectors.
- No-holdout ablation.
- No-persona and single-persona ablations.
- Independent referee model on the top 50 models.

### Statistics

- Bootstrap confidence intervals for target estimates.
- Permutation tests for the difference between strategy families.
- False-discovery control across the many candidate models.
- Report the full distribution, not only the best score.

## 10. Threats to validity

1. **Data provenance.** The benchmark numbers are transcribed from published
   tables, not estimated from a frozen deal panel. Phase 0 is required before
   publication-scale claims.
2. **Target coherence.** The 2.69 average and the curve points refer to
   different sample moments; the design resolves this explicitly rather than
   hiding it.
3. **LLM non-determinism.** Provider updates can change results. Record model
   names, versions, temperatures, prompts, and seeds; re-run the audit on a
   frozen provider snapshot.
4. **Sandbox escape.** The in-process sandbox is not a hardened boundary.
5. **Referee endogeneity.** The referee shares a model family with the
   generator. Use independent referees and human review.
6. **Multiple testing.** Searching over many theories inflates the best score.
   Holdout gates and negative controls mitigate but do not eliminate this.
7. **Reduced-form mechanisms.** A model can fit the moments with a flexible
   curve that has no microfoundation. Parsimony and the referee report are the
   defenses, and they are imperfect.

## 11. Extension points

- Add a loss-distribution layer with explicit event sets.
- Add a capital and solvency module with regulatory constraints.
- Add a multi-peril panel and cross-sectional holdouts.
- Add an independent referee provider.
- Add a containerized executor for untrusted code.
- Add an active-learning loop that proposes new data moments.
