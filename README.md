# FreshFlow

Seven-day sales forecasting for every (store, product) pair when stockouts hide part of the demand. Three
training variants: `raw` (recorded sales), `masked` (stockout flags as input, stockout days left out of the loss)
and `recovered` (estimated demand). Each is trained with four models: LightGBM, GRU, Transformer and Mamba.
Datasets: [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K) (A) and
[FreshRetailNet-LT](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-LT) (B).

## Results

Test-week WAPE (%), averaged over seeds 0, 1, 2. Lower is better. Source:
[`results/final/summary.csv`](results/final/summary.csv).

| Model | A raw | A masked | A recovered | B raw | B masked | B recovered |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM | 31.60 | 30.29 | **30.25** | 23.89 | **22.68** | 26.28 |
| GRU | 30.82 | 28.94 | 30.55 | 23.81 | 23.02 | 25.62 |
| Transformer | 30.21 | **28.57** | 31.13 | 24.80 | 23.79 | 26.61 |
| Mamba | 30.56 | 29.03 | 30.97 | 23.69 | 23.00 | 25.15 |

`masked` beats `raw` for every model on both datasets, and every gap is significant
([`paired_tests.csv`](results/final/paired_tests.csv)).

## Setup

```bash
make setup        # uv sync (Python 3.12); or: pip install -r requirements.txt && pip install -e .
make data         # download datasets (pinned revisions, SHA-256 checked) and build caches into ./data
```

Raw data is not committed. `data/sample/` holds 50 series for a quick check: `make smoke`.

## Train and evaluate

```bash
make train        # all final models (GPU for neural nets: DEVICE=cuda or DEVICE=mps), saves checkpoints/
make evaluate     # test-week scores -> results/final/
make figures      # plots -> results/figures/
make reproduce    # data + train + backtest + evaluate + figures
make test lint    # unit tests, ruff
```

Seeds are fixed: seed 0 for the data panel and the bootstrap, seeds 0, 1, 2 for the final models. Tuned
configurations are in `configs/hpo/` (`make hpo` re-runs the search).

## Layout

```
src/freshflow/   data loading, metrics, demand recovery, models, tuning
configs/hpo/     tuned hyper-parameters per dataset × model × variant
scripts/         download_data, train, evaluate, backtest, make_figures, ...
notebooks/       results_overview.ipynb
tests/           unit tests
results/         metrics tables, forecasts, tuning trials, plots, logs
checkpoints/     LightGBM (.txt), GRU / Transformer / Mamba weights (.pt + .json config)
```
