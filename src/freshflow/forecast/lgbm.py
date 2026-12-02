"""Global LightGBM direct 7-day forecaster."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..contracts import HORIZON, SEED, TEST_ORIGIN, TRAIN_ORIGINS, VAL_ORIGIN
from ..data import Dataset
from .features import CATEGORICAL, build_features, feature_names, target_censored, targets, window_inputs

OBJECTIVES = {
    "l2": dict(objective="regression"),
    "l1": dict(objective="regression_l1"),
    "tweedie": dict(objective="tweedie"),
}
BASE_PARAMS = dict(metric="l1", num_threads=6, seed=SEED, deterministic=True, force_row_wise=True, verbosity=-1)
MAX_ROUNDS = 3000
EARLY_STOP = 100


VARIANT_FLAGS = {
    "raw": (False, False),
    "masked": (True, True),
    "recovered": (False, False),
    "maskloss": (False, True),
    "sofeat": (True, False),
}


def variant_values(ds: Dataset, variant: str) -> np.ndarray:
    """[N, 90] daily series the variant sees in history and targets."""
    if variant in ("raw", "masked", "maskloss", "sofeat"):
        return np.asarray(ds.train.daily, np.float32)
    if variant == "recovered":
        rec = np.asarray(ds.recovered(), np.float32)
        assert rec.shape == ds.train.daily.shape, f"recovered has shape {rec.shape}"
        assert np.isfinite(rec).all() and (rec >= 0).all(), "recovered demand has NaN or negative values"
        return rec
    raise ValueError(variant)


def origin_matrix(ds: Dataset, values: np.ndarray, o: int, masked: bool) -> np.ndarray:
    """Features [N * 7, F] for one train/validation origin (or the test origin)."""
    stock = ds.train.stockout if masked else None
    if o == TEST_ORIGIN:
        w = window_inputs(
            values, ds.train.cov, stock, ds.train_dates, o, ds.meta, fut_cov=ds.test.cov, fut_dates=ds.test_dates
        )
    else:
        w = window_inputs(values, ds.train.cov, stock, ds.train_dates, o, ds.meta)
    return build_features(w, masked)


@dataclass
class Design:
    X: np.ndarray
    y: np.ndarray
    clean: np.ndarray
    y_recorded: np.ndarray


def design(ds: Dataset, values: np.ndarray, origins, masked: bool, drop: bool | None = None) -> Design:
    """`masked` adds the stockout features; `drop` (default: same as masked) removes censored target days."""
    drop = masked if drop is None else drop
    parts: list[Design] = []
    for o in origins:
        X = origin_matrix(ds, values, o, masked)
        clean = ~target_censored(ds.train.stockout, o)
        d = Design(X, targets(values, o), clean, targets(ds.train.daily, o))
        if drop:
            d = Design(d.X[clean], d.y[clean], d.clean[clean], d.y_recorded[clean])
        parts.append(d)
    out = Design(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("X", "y", "clean", "y_recorded")))
    return out


def wape(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.abs(yhat - y).sum() / max(y.sum(), 1e-9))


@dataclass
class FitResult:
    objective: str
    booster: lgb.Booster
    best_iteration: int
    val_l1: float
    val_wape_clean: float
    val_wape_all: float
    fit_time_s: float
    curve: list[float] = field(default_factory=list)


def fit_one(
    train_set: lgb.Dataset, val_set: lgb.Dataset, val: Design, objective: str, log: Callable[[str], None]
) -> FitResult:
    params = {**BASE_PARAMS, **OBJECTIVES[objective]}
    hist: dict = {}
    t0 = time.time()
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=MAX_ROUNDS,
        valid_sets=[val_set],
        valid_names=["val"],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.record_evaluation(hist)],
    )
    dt = time.time() - t0
    curve = hist["val"]["l1"]
    for i in range(0, len(curve), 50):
        log(f"  [{objective}] iter {i + 1:5d}  val l1 {curve[i]:.5f}")
    best = booster.best_iteration
    p = np.clip(booster.predict(val.X, num_iteration=best), 0, None)
    res = FitResult(
        objective,
        booster,
        best,
        float(curve[best - 1]),
        wape(val.y_recorded[val.clean], p[val.clean]),
        wape(val.y, p),
        dt,
        [float(c) for c in curve],
    )
    log(
        f"  [{objective}] best_iter {best}  val l1 {res.val_l1:.5f}  val WAPE clean {res.val_wape_clean:.4f}  "
        f"val WAPE all {res.val_wape_all:.4f}  fit {dt:.1f}s"
    )
    return res


def run(ds: Dataset, variant: str, objectives=tuple(OBJECTIVES), log: Callable[[str], None] = print) -> dict:
    """Train, select the objective on validation, predict the test week. Returns predictions + run info."""
    masked = variant == "masked"
    names = feature_names(masked)
    values = variant_values(ds, variant)
    t0 = time.time()
    tr = design(ds, values, TRAIN_ORIGINS, masked)
    va = design(ds, values, [VAL_ORIGIN], masked)
    log(
        f"train rows {len(tr.y):,}  val rows {len(va.y):,}  features {len(names)}  "
        f"(train rows dropped as censored: {masked})  build {time.time() - t0:.1f}s"
    )
    cat = [c for c in CATEGORICAL if c in names]
    train_set = lgb.Dataset(
        tr.X,
        tr.y,
        feature_name=names,
        categorical_feature=cat,
        free_raw_data=True,
        params={"verbosity": -1, "num_threads": BASE_PARAMS["num_threads"]},
    )
    val_set = lgb.Dataset(va.X, va.y, reference=train_set, feature_name=names, categorical_feature=cat)
    n_train = len(tr.y)
    del tr
    fits = [fit_one(train_set, val_set, va, obj, log) for obj in objectives]
    best = min(fits, key=lambda f: f.val_wape_clean)
    log(f"selected objective: {best.objective} (lowest validation WAPE on clean target days)")

    Xt = origin_matrix(ds, values, TEST_ORIGIN, masked)
    yhat = np.clip(best.booster.predict(Xt, num_iteration=best.best_iteration), 0, None).astype(np.float32)
    preds = pd.DataFrame(
        {
            "series_idx": np.repeat(ds.idx, HORIZON).astype(np.int64),
            "h": np.tile(np.arange(HORIZON), ds.n).astype(np.int8),
            "yhat": yhat,
        }
    )
    imp = best.booster.feature_importance("gain")
    top = sorted(zip(names, imp.tolist()), key=lambda t: -t[1])[:15]
    info = dict(
        objective=best.objective,
        objective_selection={
            f.objective: dict(
                best_iteration=f.best_iteration,
                val_l1=f.val_l1,
                val_wape_clean=f.val_wape_clean,
                val_wape_all=f.val_wape_all,
                fit_time_s=round(f.fit_time_s, 1),
            )
            for f in fits
        },
        best_iteration=best.best_iteration,
        val_loss=dict(metric="l1", value=best.val_l1),
        val_wape_clean=best.val_wape_clean,
        val_wape_all=best.val_wape_all,
        n_trees=best.best_iteration,
        n_leaves_total=n_leaves_upto(best.booster, best.best_iteration),
        features=names,
        categorical_features=cat,
        n_train_rows=n_train,
        n_val_rows=int(len(va.y)),
        params={
            **BASE_PARAMS,
            **OBJECTIVES[best.objective],
            "num_boost_round_max": MAX_ROUNDS,
            "early_stopping_rounds": EARLY_STOP,
        },
        top_features_gain=[[n, round(v, 1)] for n, v in top],
        val_curve_l1=best.curve,
    )
    return dict(predictions=preds, info=info, booster=best.booster)


def n_leaves_upto(booster: lgb.Booster, n_iter: int) -> int:
    """Leaves summed over the first n_iter trees (the ones used for prediction); one fitted value per leaf."""
    trees = booster.dump_model(num_iteration=n_iter)["tree_info"]
    return int(sum(t["num_leaves"] for t in trees))


@dataclass
class LgbmFit:
    booster: lgb.Booster
    best_iteration: int
    train_curve: list[float]
    val_curve: list[float]
    score_pred: np.ndarray | None
    score_wape: float | None
    fit_time_s: float
    params: dict


def lgbm_params(params: dict) -> tuple[dict, int]:
    """Translate a search-space dict into LightGBM params; returns (params, max rounds).
    `objective` takes l1 / l2 / tweedie; `n_estimators` caps the rounds (default MAX_ROUNDS).
    """
    p = dict(params)
    rounds = int(p.pop("n_estimators", MAX_ROUNDS))
    out = {**BASE_PARAMS, **OBJECTIVES[p.pop("objective", "l1")]}
    if out["objective"] != "tweedie":
        p.pop("tweedie_variance_power", None)
    if p.get("bagging_fraction", 1.0) < 1.0:
        p.setdefault("bagging_freq", 1)
    out.update(p)
    return out, rounds


def predict_origin(ds: Dataset, variant: str, booster: lgb.Booster, best_iteration: int, o: int) -> np.ndarray:
    """[N, 7] forecasts at origin o (train/validation origin or TEST_ORIGIN), clipped at 0."""
    X = origin_matrix(ds, variant_values(ds, variant), o, VARIANT_FLAGS[variant][0])
    return np.clip(booster.predict(X, num_iteration=best_iteration), 0, None).reshape(ds.n, HORIZON)


def fit_lgbm(
    ds: Dataset,
    variant: str,
    params: dict,
    train_origins,
    es_origin: int,
    score_origin: int | None,
    log: Callable[[str], None] = print,
) -> LgbmFit:
    """Train on `train_origins`, early-stop on `es_origin`, optionally forecast `score_origin` and score it.
    Tuning trial: train 27..68, es 75, score 82. Final refit: train 27..75, es 82, score None (test predicted
    separately with predict_origin).
    """
    from .features import clean_wape

    masked, drop = VARIANT_FLAGS[variant]
    names = feature_names(masked)
    values = variant_values(ds, variant)
    lp, rounds = lgbm_params(params)
    tr = design(ds, values, list(train_origins), masked, drop)
    va = design(ds, values, [es_origin], masked, drop)
    cat = [c for c in CATEGORICAL if c in names]
    ds_params = {"verbosity": -1, "num_threads": lp["num_threads"]}
    train_set = lgb.Dataset(
        tr.X, tr.y, feature_name=names, categorical_feature=cat, free_raw_data=True, params=ds_params
    )
    val_set = lgb.Dataset(va.X, va.y, reference=train_set, feature_name=names, categorical_feature=cat)
    hist: dict = {}
    t0 = time.time()
    booster = lgb.train(
        lp,
        train_set,
        num_boost_round=rounds,
        valid_sets=[train_set, val_set],
        valid_names=["train", "val"],
        callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False, first_metric_only=True), lgb.record_evaluation(hist)],
    )
    dt = time.time() - t0
    best = booster.best_iteration or rounds
    pred = wape_ = None
    if score_origin is not None:
        pred = predict_origin(ds, variant, booster, best, score_origin)
        wape_ = clean_wape(ds, pred, score_origin)
    log(
        f"  lgbm {variant} best_iter {best}  val l1 {hist['val']['l1'][best - 1]:.5f}"
        + (f"  score WAPE {wape_:.4f}" if wape_ is not None else "")
        + f"  fit {dt:.1f}s"
    )
    return LgbmFit(
        booster,
        best,
        [float(v) for v in hist["train"]["l1"]],
        [float(v) for v in hist["val"]["l1"]],
        pred,
        wape_,
        dt,
        lp,
    )
