"""Shared constants: array layouts, forecast windows, experiment grid and paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("FRESHFLOW_DATA_DIR", REPO / "data"))
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = Path(os.environ.get("FRESHFLOW_RESULTS_DIR", REPO / "results"))
FIGURES_DIR = Path(os.environ.get("FRESHFLOW_FIGURES_DIR", RESULTS_DIR / "figures"))

DATASETS = ("A", "B")
DATASET_NAMES = {"A": "FreshRetailNet-50K", "B": "FreshRetailNet-LT-2025"}
H0, H1 = 6, 22
N_HOURS = H1 - H0
HOURS = list(range(H0, H1))
D_TRAIN, D_TEST = 90, 7
COV_COLS = ("discount", "holiday_flag", "activity_flag", "precpt", "avg_temperature", "avg_humidity", "avg_wind_level")
FUTURE_COV_IDX = (0, 1, 2)
ID_COLS = (
    "store_id",
    "product_id",
    "city_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
)
DEV_SIZE = 5_000
DEV_SEED = 0
SEED = 0

HIST = 28
HORIZON = 7
TRAIN_ORIGINS = tuple(range(HIST - 1, 76))
VAL_ORIGIN = 82
TEST_ORIGIN = 89


def hist_slice(o: int) -> slice:
    return slice(o - HIST + 1, o + 1)


def target_slice(o: int) -> slice:
    """Only valid for o + HORIZON < D_TRAIN; the test origin's targets live in the test arrays."""
    assert o + HORIZON < D_TRAIN, "test-origin targets are in the test split"
    return slice(o + 1, o + 1 + HORIZON)


MODELS = ("LightGBM", "GRU", "Transformer", "Mamba")
REFERENCE_MODELS = ("SSA",)
VARIANTS = ("raw", "recovered", "masked")
VARIANT_DOC = {
    "raw": "recorded sales only, in history and targets",
    "recovered": "recovered daily demand (recover/ratio) in history and targets",
    "masked": "recorded sales + stockout hours per history day; loss skips target days with any stockout hour",
}
CANONICAL_ESTIMATOR = "ratio_cal28_v1"


def recovered_path(ds: str, estimator: str = CANONICAL_ESTIMATOR) -> Path:
    """Recovered daily demand on train days, float32 [N, 90]; equals `daily` on clean days."""
    return CACHE_DIR / ds / "recovered" / f"{estimator}.npy"


def exp_dir(name: str) -> Path:
    return RESULTS_DIR / name


def run_name(ds: str, model: str, variant: str, slice_: str = "dev") -> str:
    """Canonical experiment directory name for one grid cell, e.g. 'grid_A_LightGBM_raw_dev'."""
    return f"grid_{ds}_{model}_{variant}_{slice_}"


PRED_COLS = ("series_idx", "h", "yhat")
RUN_KEYS = ("dataset", "model", "variant", "slice", "seed", "wall_time_s", "n_params")


class SeqForecaster(Protocol):
    """GRU, Transformer and Mamba implement only this (as torch.nn.Module)."""

    def __call__(self, hist, future, static): ...


SHAPES = ("end_block", "whole_day", "several_blocks", "interior_block", "start_block")


def classify_shapes(stockout: np.ndarray) -> np.ndarray:
    """Shape code per day for a bool array [..., 16]. -1 = clean day, else index into SHAPES."""
    m = np.asarray(stockout, dtype=bool)
    flat = m.reshape(-1, m.shape[-1])
    cens = flat.any(1)
    whole = flat.all(1)
    blocks = flat[:, 0].astype(np.int16) + (flat[:, 1:] & ~flat[:, :-1]).sum(1)
    one = cens & ~whole & (blocks == 1)
    out = np.full(len(flat), -1, dtype=np.int8)
    out[cens & ~whole & (blocks > 1)] = SHAPES.index("several_blocks")
    out[one & ~flat[:, -1] & ~flat[:, 0]] = SHAPES.index("interior_block")
    out[one & flat[:, 0]] = SHAPES.index("start_block")
    out[one & flat[:, -1]] = SHAPES.index("end_block")
    out[whole] = SHAPES.index("whole_day")
    return out.reshape(m.shape[:-1])
