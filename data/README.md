# Data

All files here are small, human-readable snapshots used to document benchmark
targets. They are not a substitute for the frozen deal-level panel that Phase 0
must construct.

```text
data/
  raw/                 transcribed published numbers
  snapshots/           derived target estimates and provenance metadata
```

## Files

- `raw/lane_mahul_2008_curve.csv` — the catastrophe multiple curve by expected
  loss and market state, transcribed from Lane & Mahul (2008), Table 3.
- `raw/peak_peril.csv` — US wind and European earthquake multiples.
- `raw/same_risk_path.csv` — the identical-risk repricing path.
- `snapshots/targets_estimated.json` — output of `scripts/estimate_targets.py`.

Run the estimator:

```bash
python scripts/estimate_targets.py
```

See `docs/data_provenance.md` for the reconciliation of the 2.69 average, the
time-unit correction, and the list of provisional targets.
