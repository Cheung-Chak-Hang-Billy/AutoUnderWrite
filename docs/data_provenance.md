# Data provenance and target construction

This document records where every benchmark number comes from, what it means, and
which quantities are still provisional. The goal is to prevent the discovery
pipeline from treating a hardcoded prior as an estimated moment.

## Status labels

| Label | Meaning |
|---|---|
| **published** | Reported in a cited source; transcribed here. |
| **derived** | Computed from published numbers by a documented formula. |
| **prior** | A defensible benchmark value that has not yet been re-estimated from a frozen deal-level dataset. |
| **provisional** | A placeholder used to exercise the pipeline; must be re-estimated in Phase 0. |

## Puzzle 1: the catastrophe multiple curve

### Source

Lane, M. and Mahul, O. (2008), *Catastrophe Risk Pricing: An Empirical
Analysis*, World Bank Policy Research Working Paper 4765.

The reported multiple is the rate-on-line divided by expected loss. A layer with
a 2% expected loss and a 3.79 multiple therefore has a rate-on-line of about
7.58% of limit.

### Transcribed curve (published)

| Expected loss | Multiple, mid-cycle | Multiple, hard market | Multiple, soft market |
|---:|---:|---:|---:|
| 0.5% | 8.15 | 11.64 | 6.70 |
| 1.0% | 5.24 | 6.99 | 4.51 |
| 2.0% | 3.79 | 4.66 | 3.42 |
| 5.0% | 2.91 | 3.26 | 2.77 |

`data/raw/lane_mahul_2008_curve.csv` contains these rows.

### The 2.69 average

The all-deal average multiple is **2.69** over the long run and **2.33** after
adjusting for the cycle. This is *not* a weighted average of the four curve
points: every point in the 0.5%–5% range is at least 2.91, so no weighting of
those four points can produce 2.69. The average reflects the deal mix and the
average expected loss of the sample.

We therefore define the model output `multiple_avg` as the model's multiple at
the sample-average expected loss, set to **5.16%** in the calibration inputs.
This value is *derived*: it solves the published log-log curve at a multiple of
2.69. A log-log fit to the four mid-cycle points has slope −0.444 and
R² = 0.967, and implies an average expected loss of 5.16% (bootstrap 95% CI
2.8%–6.6%). Phase 0 must still estimate the actual deal-weighted average
expected loss from the deal panel, but the current input is not an arbitrary
round number.

This choice is recorded in `puzzles/cat_multiple/spec.yaml` and in the paper's
target-reconciliation appendix. It is a substantive correction: the naive
"average multiple over the grid" would have made the target impossible.

### Holdout moments

- **Peak-peril ratio = 2.79 / 1.31 = 2.13.** US wind versus European
  earthquake. Published levels, derived ratio.
- **Hard/soft ratio = 4.66 / 3.42 = 1.36** at a 2% expected loss. Published
  levels, derived ratio.

Both are hidden from the generation model and used only for the holdout gate.

### Same-risk repricing path

The path **3.1 → 2.5 → 3.5 → 2.8** over five years is reported for
identical-risk deals. Its peak-to-trough amplitude is 3.5 / 2.5 = **1.40**, which
is the cycle-amplitude target for Puzzle 2. The path is not used to estimate
persistence: with four annual observations that alternate, the AR(1) coefficient
is about **−0.76**, not 0.80. Persistence must come from the longer annual cycle
index, not from this short path.

## Puzzle 2: the underwriting cycle

### Published and derived facts

- Lane's cycle index ranges from about 0.76 (2000) to 1.65 (mid-2006). The
  amplitude of that range is 1.65 / 0.76 = 2.17, but this is an index range, not
  the same-risk deal amplitude. We do not use it as the calibration target.
- Same-risk path amplitude = **1.40** (derived, see above).
- Hard/soft ratio at 2% expected loss = **1.36** (derived from published levels).
- Post-Katrina hardening was followed by capital inflows and softening by 2008
  (published narrative).

### Provisional targets

| Target | Value | Status | Basis |
|---|---:|---|---|
| Cycle amplitude | 1.40 | derived | Same-risk path peak/trough |
| Persistence (annual AR(1)) | 0.80 | provisional | Prior from the annual cycle index; must be re-estimated |
| 12-month post-shock response | 0.40 | derived/prior | 2.5 → 3.5 repricing is +40%; exact timing is a prior |
| Hard/soft ratio | 1.36 | derived | Published hard/soft levels at 2% EL |
| Capital-price correlation | −0.75 | provisional | Strong negative comovement; sign is robust, magnitude is a prior |

### Time units

The simulation runs at **annual frequency**. The 12-month response horizon is
therefore one period (`response_horizon: 1`). Earlier drafts used `+12`
periods, which implicitly treated periods as months while calibrating
persistence at an annual AR(1). That unit inconsistency is corrected here.

### Cycle amplitude definition

Cycle amplitude is defined as

\[
\text{amplitude} = \exp\left(2\,\mathrm{sd}(\log M_t)\right),
\]

after burn-in. This is a stable dispersion measure; a global max/min over 300
paths and 100 periods is dominated by rare tail draws and is not comparable
across models.

## What Phase 0 must do

1. Freeze a deal-level cat bond and reinsurance panel with fields: deal id, date,
   peril, layer attachment, limit, expected loss, rate-on-line, multiple,
   market state, and source.
2. Estimate the multiple curve with deal-level weights and confidence intervals.
3. Estimate the sample-average expected loss and the all-deal average multiple
   from the same panel, so that `multiple_avg` is a genuine moment.
4. Digitize the annual Lane cycle index and estimate AR(1) persistence with
   confidence intervals.
5. Estimate the capital-price correlation from a consistent capital and price
   panel.
6. Replace every **prior** and **provisional** value in the specs with an
   estimated value and record the estimation script and data hash.

## Negative controls

For both puzzles, run the pipeline on:

- **shuffled targets** (the visible targets permuted across output names),
- **placebo puzzles** (randomly generated target vectors with the same scale),
- **ablation without holdout** (to measure how much of the fit is holdout-driven),
- **no-persona** and **single-persona** runs (to measure diversity effects).

A model that scores well on shuffled targets is fitting noise. These controls are
part of the validation protocol, not optional extras.
