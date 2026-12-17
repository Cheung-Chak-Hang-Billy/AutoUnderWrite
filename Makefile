PY ?= .venv/bin/python
REGISTRY ?= runs/pilot.sqlite
PUZZLE ?= cat_multiple
N ?= 1000
WORKERS ?= 4
MAX_COST ?= 0

.PHONY: install test lint targets pilot tables paper clean smoke experiment

install:
	python3 -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -e ".[dev]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check src tests scripts

targets:
	$(PY) scripts/estimate_targets.py

pilot:
	PYTHON=$(PY) REGISTRY=$(REGISTRY) ./scripts/run_demo.sh

tables:
	$(PY) scripts/make_tables.py --registry $(REGISTRY)

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex

# One real LLM run per puzzle, to check keys and provider settings.
smoke:
	$(PY) -m auto_underwrite run --puzzle $(PUZZLE) --n 1 --seed 1 \
		--experiment $(PUZZLE)_smoke --registry runs/smoke.sqlite \
		--max-cost 2.0 --resume

# Full real experiment. Override PUZZLE, N, WORKERS, MAX_COST.
experiment:
	PYTHON=$(PY) PUZZLE=$(PUZZLE) N=$(N) WORKERS=$(WORKERS) MAX_COST=$(MAX_COST) \
		./scripts/run_experiment.sh

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	rm -rf paper/main.aux paper/main.log paper/main.out paper/main.toc
	rm -rf runs
