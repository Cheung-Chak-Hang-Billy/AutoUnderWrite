# Running the real LLM experiment

This document is the operational guide for the 1,000-run experiment. The mock
pilot (`./scripts/run_demo.sh`) proves the plumbing. The real run replaces the
fixture-backed client with an LLM.

## 1. What changes in a real run

Only the LLM client changes. The pipeline, scoring, sandbox, optimizer, and
registry are identical.

- `provider: mock` reads files under `puzzles/*/mock/`.
- `provider: openai` calls any OpenAI-compatible `/chat/completions` endpoint.

A real run therefore exercises theory generation, audits, code writing,
calibration, optimization, scoring, and refereeing with actual model output.
Generated code is still untrusted and still passes the sandbox.

## 2. Configure a provider

Edit `configs/llm.yaml`:

```yaml
provider: openai
model: gpt-oss-120b
base_url: https://api.openai.com/v1
api_key_env: OPENAI_API_KEY
timeout: 120.0
max_retries: 3
max_tokens: 8192
thinking: ""            # "disabled" for DeepSeek thinking models; "" omits it

# Set these to your provider's actual per-million-token prices.
# They are used only to estimate spend from reported token usage.
input_cost_per_million: 0.15
output_cost_per_million: 0.60
max_cost_usd: 0.0
max_calls: 0
```

Then export the key:

```bash
export OPENAI_API_KEY="sk-..."
```

The client is deliberately generic. Examples:

- **OpenAI**: `base_url: https://api.openai.com/v1`.
- **Azure OpenAI**: use the deployment URL as `base_url` and put the deployment
  name in `model`; set `api_key_env` to your Azure key variable.
- **Local vLLM / Ollama / LM Studio**: point `base_url` at the local
  OpenAI-compatible server and set `api_key_env` to a variable containing any
  non-empty dummy key.

Model choice matters for scientific validity. Record the exact provider, model
identifier, and version in the paper. Do not silently change models mid-run.

## 3. Preflight: one run

Do a single real run first. It catches missing keys, bad model names, rate
limits, and malformed JSON before spending money.

```bash
.venv/bin/au run \
  --puzzle cat_multiple \
  --n 1 \
  --seed 1 \
  --experiment cat_smoke \
  --registry runs/smoke.sqlite \
  --max-cost 1.00
```

Inspect the result:

```bash
.venv/bin/au report --experiment cat_smoke --registry runs/smoke.sqlite
```

Check that `n_scored` is at least 1 and that `llm_usage.calls` is non-zero. If
the run fails at the audit or coding stage, the registry stores the failure and
the stage where it stopped. That is expected: AutoTheory reports audit rejection
rates of 41% and 66% on its two puzzles. A generation failure is a result, not a
crash. Malformed JSON is retried automatically with a repair prompt; persistent
parse failures usually mean `max_tokens` is too low or the model is too weak.

## 4. Cost calibration: 10–20 runs

Do a small real pilot on each puzzle, then project cost from measured usage:

```bash
.venv/bin/au run --puzzle cat_multiple --n 20 --seed 1 \
  --experiment cat_cost --registry runs/cost.sqlite \
  --output runs/cat_cost.json

.venv/bin/python scripts/estimate_cost.py \
  --registry runs/cost.sqlite --experiment cat_cost --runs 1000
```

`estimate_cost.py` reads the token usage recorded by the client and multiplies
by the configured prices. Use your provider's actual prices. A 20-run pilot is
usually enough to see whether a full run is $10 or $500.

For reference, AutoTheory reports roughly 215M tokens and about $25 for its two
puzzle campaigns (about 3,150 scored runs), or roughly 68k tokens per run. Our
pipeline adds an optimizer and a referee stage but uses no multi-turn debate, so
40k–120k tokens per run is a reasonable planning range. Measure, do not assume.

## 5. The main run

Run each puzzle separately. Use a distinct experiment ID and registry.

```bash
PUZZLE=cat_multiple N=1000 WORKERS=4 MAX_COST=50 \
  ./scripts/run_experiment.sh
```

```bash
PUZZLE=underwriting_cycle N=1000 WORKERS=4 MAX_COST=50 \
  ./scripts/run_experiment.sh
```

Equivalent direct command:

```bash
.venv/bin/au run \
  --puzzle cat_multiple \
  --n 1000 \
  --seed 42 \
  --experiment cat_multiple_real \
  --registry runs/real.sqlite \
  --workers 4 \
  --max-cost 50 \
  --resume \
  --output runs/cat_multiple_real_summary.json
```

### Resume

`--resume` continues an existing experiment. Completed run indices are tracked
in the registry, so an interrupted process resumes without re-spending tokens on
finished runs. A run that dies mid-pipeline without storing a row is retried.

Always pass both `--experiment` and `--registry` on resume. Without them the run
starts a new experiment.

Progress is printed to **stderr** as runs finish. The summary JSON is printed to
stdout, so `> runs/summary.json` still captures valid JSON. Pressing Ctrl-C is
safe: in-flight runs are abandoned, completed rows are already committed, and
the process exits immediately. Rerun the same command with `--resume` to
continue.

If runs failed for an infrastructure reason (bad request, expired key, network),
those indices are still marked as stored and `--resume` will skip them. To retry
them, add `--retry-failed` (or set `RETRY_FAILED=1` for the launcher). This
deletes non-scored rows so those indices run again; scored rows are kept. Do
**not** use `--retry-failed` to retry genuine audit or coding failures: those are
experimental outcomes, and deleting them biases the reported rejection rate.

### Parallelism

`--workers` overlaps network-bound LLM calls. It does not parallelize the
optimizer. Trade-offs:

- `--workers 1` is fully deterministic and is the right choice for a
  reproduction package.
- `--workers 4–8` is much faster, but parent selection can see different
  partial results depending on completion order. The per-run seed is still
  fixed, and every artifact is stored.
- The in-process sandbox skips its `SIGALRM` model timeout on worker threads.
  Use `--workers 1` if you do not trust the generated code. For a hardened run,
  move execution to a container.

Record the worker count in the paper.

### Budget guard

`--max-cost` and `--max-calls` stop the process when the budget is exhausted.
The orchestrator records `stopped_reason` and leaves unfinished indices pending,
so you can raise the budget and resume. Budgets are per process, not per
experiment; a resumed session starts a fresh budget.

`max_cost_usd` and `max_calls` in `configs/llm.yaml` set defaults. CLI flags
override them.

### Monitoring

SQLite is the source of truth:

```bash
sqlite3 runs/real.sqlite \
  "SELECT stage, COUNT(*) FROM models GROUP BY stage ORDER BY 2 DESC;"

sqlite3 runs/real.sqlite \
  "SELECT model_name, ROUND(total,1), ROUND(holdout_fit,1), referee_score
   FROM models WHERE stage='scored' ORDER BY total DESC LIMIT 10;"

sqlite3 runs/real.sqlite \
  "SELECT COUNT(*) FROM models WHERE experiment_id='cat_multiple_real';"
```

`au report` prints the same summary plus the latest token usage snapshot.

## 6. After the run

1. Export every record:

   ```bash
   .venv/bin/au export --experiment cat_multiple_real \
     --registry runs/real.sqlite --output runs/cat_multiple_real.jsonl
   ```

2. Validate the experiment:

   ```bash
   .venv/bin/au validate --experiment cat_multiple_real --registry runs/real.sqlite
   ```

3. Build paper tables:

   ```bash
   .venv/bin/python scripts/make_tables.py \
     --registry runs/real.sqlite --outdir paper/tables/real
   ```

4. Replace the fixture pilot table in `paper/main.tex` with the real
   distribution. Report the full distribution, the gate pass rates, and the
   failure stages, not only the best score.

5. Run the controls from `docs/design.md`: shuffled targets, placebo target
   vectors, no-holdout ablation, persona ablations, and an independent referee
   on the top 50 models.

## 7. Scientific caveats

- **The targets are not yet frozen from a deal-level panel.** Phase 0 in
  `docs/data_provenance.md` is still required before publication-scale claims.
- **The referee shares a model family with the generator.** Store both scores,
  but use an independent model or human review for headline claims.
- **Low yield is a result, not a bug.** A harder puzzle can have a much higher
  audit rejection rate. Keep the audit and scoring identical across puzzles; if
  only one puzzle is made easier to pass, the comparison is meaningless.
- **Multiple testing inflates the best score.** Report the distribution and the
  negative controls.
- **Provider drift breaks reproducibility.** Record model versions and keep a
  frozen snapshot or cached responses where possible.
- **A high score is not a discovery.** A candidate is a serious theory only
  after the holdout and axiom gates, an interpretability review, and
  out-of-sample validation on data it never saw.

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Missing API key` | Key not exported, or wrong `api_key_env` | Export the variable named in the config |
| `experiment ... already exists` | No `--resume` | Add `--resume`, or use a new experiment ID |
| Most runs fail at `math_audit` | Model is weak or prompt is too strict | Try a stronger model; inspect failure records |
| `No JSON object` / `Unterminated string` | Truncated or malformed output | Raise `max_tokens`; retries are automatic |
| `Empty content ... reasoning_chars` | DeepSeek thinking mode spent the output budget on reasoning | Set `thinking: disabled` in `configs/llm.yaml` |
| `HTTP 400 ... max_tokens` | `max_tokens` above the provider limit | DeepSeek maximum is 8192 |
| Most runs fail at `coding` | Generated code uses forbidden calls | Inspect `record.error`; code prompts may need tightening |
| `LLM request failed after retries` | Rate limit, timeout, or bad URL | Lower `--workers`, raise `timeout`, check `base_url` |
| Optimizer is slow | Large `optimizer_popsize` / `maxiter` | Lower them in `configs/run.yaml` |
| Costs much higher than projected | Long retries or verbose outputs | Lower `max_tokens`, tighten prompts, reduce repair cycles |
| Process died | Machine sleep, network, or OOM | Rerun with `--resume` |
