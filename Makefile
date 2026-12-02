# FreshFlow: one-command entry points. Every target runs inside the uv environment (uv.lock, Python 3.12).
# Seeds are fixed (contracts.SEED = 0; final runs use seeds 0 1 2). Override e.g. `make train SEEDS="0" DEVICE=cuda`.

PY      := uv run python
SEEDS   ?= 0 1 2
DEVICE  ?=
DEVFLAG := $(if $(DEVICE),--device $(DEVICE),)
SAMPLE_TMP := .smoke

.PHONY: help setup data recover hpo train train-lgbm train-neural backtest evaluate figures reproduce \
        test lint format smoke clean

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

setup:  ## create the virtual environment from uv.lock (pip alternative: pip install -r requirements.txt)
	uv sync

data:  ## download FreshRetailNet-50K / -LT (pinned revisions, SHA-256 checked), build caches, recovered demand
	$(PY) scripts/download_data.py
	$(PY) scripts/recover_demand.py ratio

recover:  ## (re)write the recovered-demand arrays used by the *recovered* variant
	$(PY) scripts/recover_demand.py ratio

hpo:  ## re-run the Optuna TPE studies (slow; results/hpo/, copy best.json to configs/hpo/ to use them)
	@for ds in A B; do for v in raw masked recovered; do \
	  $(PY) scripts/run_hpo.py --model LightGBM --ds $$ds --variant $$v --sampler tpe --trials 60; done; \
	  for m in GRU Transformer Mamba; do for v in raw masked; do \
	  n=$$( [ $$m = Mamba ] && echo 25 || echo 30 ); \
	  $(PY) scripts/run_hpo.py --model $$m --ds $$ds --variant $$v --sampler tpe --trials $$n $(DEVFLAG); done; done; done

train: train-lgbm train-neural  ## train every final cell (4 models x 3 variants x 2 datasets) and save checkpoints

train-lgbm:  ## LightGBM final cells, seeds $(SEEDS) (~1 min per seed on 6 CPU threads)
	@for ds in A B; do for v in raw masked recovered; do \
	  $(PY) scripts/train.py --model LightGBM --ds $$ds --variant $$v --seeds $(SEEDS); done; done

train-neural:  ## GRU / Transformer / Mamba final cells (GPU recommended: DEVICE=cuda or mps)
	@for ds in A B; do for m in GRU Transformer Mamba; do for v in raw masked recovered; do \
	  $(PY) scripts/train.py --model $$m --ds $$ds --variant $$v --seeds $(SEEDS) $(DEVFLAG); done; done; done

backtest:  ## origin-68/75 rolling backtest (origin-75 forecasts fit the ensemble weights out of sample)
	$(PY) scripts/backtest.py --models LightGBM GRU Transformer Mamba --origins 68 75 --seeds 0 $(DEVFLAG)

evaluate:  ## score the test week once: results/final/{summary,ablation}.csv, ensemble.json, paired_tests.csv
	$(PY) scripts/evaluate.py
	$(PY) scripts/paired_tests.py

figures:  ## plots in results/figures/ (PNG + plotted data as CSV)
	$(PY) scripts/make_figures.py

reproduce: data train backtest evaluate figures  ## full pipeline from raw data to tables and plots

test:  ## unit tests (data-dependent tests are skipped until `make data` has run)
	uv run pytest -q

lint:  ## ruff lint + format check
	uv run ruff check src scripts tests
	uv run ruff format --check src scripts tests

format:  ## apply ruff formatting and safe fixes
	uv run ruff check --fix src scripts tests
	uv run ruff format src scripts tests

smoke:  ## end-to-end check on the bundled 50-series sample (no download, < 1 min)
	rm -rf $(SAMPLE_TMP) && mkdir -p $(SAMPLE_TMP) && cp data/sample/*.parquet $(SAMPLE_TMP)/
	FRESHFLOW_DATA_DIR=$(SAMPLE_TMP) $(PY) -m freshflow.data build A
	FRESHFLOW_DATA_DIR=$(SAMPLE_TMP) FRESHFLOW_RESULTS_DIR=$(SAMPLE_TMP)/results \
	  $(PY) scripts/train.py --model LightGBM --ds A --variant masked --seeds 0 --threads 2 --no-checkpoint

clean:  ## remove caches and smoke-test output (keeps data/ and results/)
	rm -rf $(SAMPLE_TMP) .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
