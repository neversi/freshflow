"""Hyper-parameter search: search spaces, LightGBM grid, Optuna study runner, sweeps."""

from __future__ import annotations

import itertools
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from .contracts import HORIZON, VAL_ORIGIN
from .data import Dataset, Split, load
from .forecast.features import clean_wape
from .forecast.seq_harness import TrainConfig, build_data, pick_device, predict_origin, train_model

INNER_TRAIN = tuple(range(27, 69))
INNER_ES = 75
SCORE_ORIGIN = VAL_ORIGIN
EPOCH_CAP = {"GRU": 40, "Transformer": 40, "Mamba": 20}
PATIENCE = 8

LGBM_GRID = [
    dict(objective=o, learning_rate=0.05, num_leaves=nl, min_data_in_leaf=md)
    for o, nl, md in itertools.product(("l1", "l2", "tweedie"), (15, 31, 63, 127, 255), (20, 100, 300, 1000))
]


def suggest_lgbm(trial: optuna.Trial) -> dict:
    p = dict(
        objective=trial.suggest_categorical("objective", ["l1", "l2", "tweedie"]),
        learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
        min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 20, 1000, log=True),
        feature_fraction=trial.suggest_float("feature_fraction", 0.5, 1.0),
        bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
        lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
    )
    if p["objective"] == "tweedie":
        p["tweedie_variance_power"] = trial.suggest_float("tweedie_variance_power", 1.1, 1.9)
    return p


def suggest_lgbm_grid(trial: optuna.Trial) -> dict:
    """Same names as suggest_lgbm, restricted to the grid dimensions (GridSampler enumerates LGBM_GRID)."""
    return dict(
        objective=trial.suggest_categorical("objective", ["l1", "l2", "tweedie"]),
        learning_rate=trial.suggest_categorical("learning_rate", [0.05]),
        num_leaves=trial.suggest_categorical("num_leaves", [15, 31, 63, 127, 255]),
        min_data_in_leaf=trial.suggest_categorical("min_data_in_leaf", [20, 100, 300, 1000]),
    )


def _train_cfg(trial: optuna.Trial, model: str) -> TrainConfig:
    return TrainConfig(
        max_epochs=EPOCH_CAP[model],
        patience=PATIENCE,
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
        batch_size=trial.suggest_categorical("batch_size", [512, 1024, 2048]),
    )


def suggest_seq(trial: optuna.Trial, model: str) -> tuple[dict, TrainConfig]:
    """(model hparams, TrainConfig) for GRU / Transformer / Mamba."""
    drop = trial.suggest_float("dropout", 0.0, 0.3)
    if model == "GRU":
        hp = dict(
            hidden=trial.suggest_categorical("hidden", [32, 64, 128]),
            layers=trial.suggest_categorical("layers", [1, 2]),
            head_hidden=trial.suggest_categorical("head_hidden", [64, 128, 256]),
            dropout=drop,
        )
    elif model == "Transformer":
        heads = trial.suggest_categorical("n_heads", [2, 4])
        hp = dict(
            n_heads=heads,
            d_model=trial.suggest_categorical("d_model", [32, 64, 128]),
            n_layers=trial.suggest_categorical("n_layers", [1, 2, 3]),
            dropout=drop,
        )
        assert hp["d_model"] % heads == 0
    elif model == "Mamba":
        hp = dict(
            d_model=trial.suggest_categorical("d_model", [32, 64, 96]),
            d_state=trial.suggest_categorical("d_state", [8, 16]),
            n_layers=trial.suggest_categorical("n_layers", [1, 2, 3]),
            expand=trial.suggest_categorical("expand", [1, 2]),
            dropout=drop,
        )
    else:
        raise ValueError(model)
    return hp, _train_cfg(trial, model)


def seq_config_from_params(model: str, params: dict) -> tuple[dict, TrainConfig]:
    """Rebuild (hparams, cfg) from a finished trial's params (used by the final refits)."""
    return suggest_seq(optuna.trial.FixedTrial(params), model)


def _subset(ds: Dataset, n: int) -> Dataset:
    rows = np.arange(min(n, ds.n))
    sub = lambda s: Split(*(np.asarray(a[rows]) for a in (s.sales, s.stockout, s.daily, s.cov, s.present)))  # noqa
    return Dataset(
        ds.name, ds.meta.iloc[rows].reset_index(drop=True), sub(ds.train), sub(ds.test), ds.train_dates, ds.test_dates
    )


def _sampler(name: str, seed: int):
    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed, multivariate=True, n_startup_trials=10)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "grid":
        space = {k: sorted({p[k] for p in LGBM_GRID}, key=str) for k in LGBM_GRID[0]}
        return optuna.samplers.GridSampler(space, seed=seed)
    raise ValueError(name)


def _pred_frame(ds: Dataset, yhat: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        dict(
            series_idx=np.repeat(ds.idx, HORIZON).astype(np.int64),
            h=np.tile(np.arange(HORIZON), ds.n).astype(np.int64),
            yhat=np.asarray(yhat, np.float64).reshape(-1),
        )
    )


def _write_trials(study: optuna.Study, out_dir: Path) -> None:
    rows = []
    for t in study.trials:
        rows.append(
            dict(
                number=t.number,
                state=t.state.name,
                value=t.value,
                train_err=t.user_attrs.get("train_err"),
                val_err=t.user_attrs.get("val_err"),
                kept=t.user_attrs.get("kept"),
                seconds=t.user_attrs.get("seconds"),
                params=json.dumps(t.params, sort_keys=True),
            )
        )
    pd.DataFrame(rows).to_csv(out_dir / "trials.csv", index=False)


def run_study(
    model: str,
    ds_name: str,
    variant: str,
    sampler: str,
    n_trials: int,
    out_dir,
    device=None,
    seed: int = 0,
    smoke: int | None = None,
    ds: Dataset | None = None,
    lgbm_overrides: dict | None = None,
) -> optuna.Study:
    """Run (or resume) one study until n_trials trials have finished (COMPLETE or PRUNED). Returns the study."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ds if ds is not None else load(ds_name, dev=True)
    if smoke:
        ds = _subset(ds, smoke)
    is_seq = model != "LightGBM"
    if sampler == "grid" and is_seq:
        raise ValueError("grid search is only defined for LightGBM")
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3) if is_seq else optuna.pruners.NopPruner()
    study = optuna.create_study(
        study_name=out_dir.name,
        storage=f"sqlite:///{out_dir / 'study.db'}",
        load_if_exists=True,
        direction="minimize",
        sampler=_sampler(sampler, seed),
        pruner=pruner,
    )
    study.set_user_attr(
        "config",
        dict(
            model=model,
            dataset=ds_name,
            variant=variant,
            sampler=sampler,
            seed=seed,
            n_series=int(ds.n),
            inner_train=[INNER_TRAIN[0], INNER_TRAIN[-1]],
            es_origin=INNER_ES,
            score_origin=SCORE_ORIGIN,
        ),
    )
    data = build_data(ds, variant, pick_device(device)) if is_seq else None
    best_seen = [study.best_value if any(t.state.name == "COMPLETE" for t in study.trials) else math.inf]

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        if is_seq:
            hp, cfg = suggest_seq(trial, model)
            cfg = replace(cfg, seed=seed)

            def report(epoch, val_loss):
                trial.report(val_loss, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            m, hist, info = train_model(
                data,
                model,
                hp,
                cfg,
                log=lambda s: None,
                train_origins=INNER_TRAIN,
                val_origin=INNER_ES,
                epoch_callback=report,
            )
            pred = predict_origin(m, data, SCORE_ORIGIN)
            row = hist.loc[hist["epoch"] == info["best_epoch"]].iloc[0]
            attrs = dict(
                train_err=float(row["train_loss"]),
                val_err=float(row["val_loss"]),
                kept=int(info["best_epoch"]),
                config=dict(hparams=hp, train_config=asdict(cfg)),
            )
        else:
            p = suggest_lgbm_grid(trial) if sampler == "grid" else suggest_lgbm(trial)
            p.update(lgbm_overrides or {})
            from .forecast import lgbm

            fit = lgbm.fit_lgbm(ds, variant, p, INNER_TRAIN, INNER_ES, SCORE_ORIGIN, log=lambda s: None)
            pred = fit.score_pred
            k = fit.best_iteration
            attrs = dict(train_err=fit.train_curve[k - 1], val_err=fit.val_curve[k - 1], kept=k, config=dict(params=p))
        value = clean_wape(ds, pred, SCORE_ORIGIN)
        attrs["seconds"] = round(time.time() - t0, 1)
        for key, v in attrs.items():
            trial.set_user_attr(key, v)
        if value < best_seen[0]:
            best_seen[0] = value
            _pred_frame(ds, pred).to_parquet(out_dir / "best_val82.parquet", index=False)
            (out_dir / "best.json").write_text(
                json.dumps(
                    dict(
                        model=model,
                        dataset=ds_name,
                        variant=variant,
                        sampler=sampler,
                        trial=trial.number,
                        value=value,
                        params=trial.params,
                        **attrs,
                    ),
                    indent=1,
                    default=float,
                )
            )
        return value

    def after(study_, trial_):
        _write_trials(study_, out_dir)
        if budget_reached(study_, n_trials):
            study_.stop()

    attempts = 2 * n_trials - len(study.trials)
    if not budget_reached(study, n_trials) and attempts > 0:
        study.optimize(
            objective, n_trials=attempts, callbacks=[after], gc_after_trial=True, catch=(FloatingPointError,)
        )
    _write_trials(study, out_dir)
    return study


COUNTED_STATES = (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)


def counted_trials(study: optuna.Study) -> int:
    """Trials that count toward the budget: finished evaluations (COMPLETE or PRUNED)."""
    return sum(t.state in COUNTED_STATES for t in study.get_trials(deepcopy=False))


def budget_reached(study: optuna.Study, n_trials: int) -> bool:
    return counted_trials(study) >= n_trials


def run_sweep(
    model: str,
    ds_name: str,
    variant: str,
    param: str,
    values,
    base: dict,
    out_dir,
    device=None,
    seed: int = 0,
    ds: Dataset | None = None,
) -> pd.DataFrame:
    """Train/validation error against one hyper-parameter (the Mo4 validation curve), inner protocol.
    `base` = LightGBM params, or {"hparams": {...}, "train_config": {...}} for a sequence model.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ds if ds is not None else load(ds_name, dev=True)
    data = build_data(ds, variant, pick_device(device)) if model != "LightGBM" else None
    rows = []
    for v in values:
        t0 = time.time()
        if model == "LightGBM":
            from .forecast import lgbm

            fit = lgbm.fit_lgbm(
                ds, variant, {**base, param: v}, INNER_TRAIN, INNER_ES, SCORE_ORIGIN, log=lambda s: None
            )
            k = fit.best_iteration
            r = dict(train_err=fit.train_curve[k - 1], val_err=fit.val_curve[k - 1], kept=k, score_wape=fit.score_wape)
        else:
            hp = {**base["hparams"], param: v}
            cfg = replace(TrainConfig(**base["train_config"]), seed=seed)
            m, hist, info = train_model(
                data, model, hp, cfg, log=lambda s: None, train_origins=INNER_TRAIN, val_origin=INNER_ES
            )
            row = hist.loc[hist["epoch"] == info["best_epoch"]].iloc[0]
            r = dict(
                train_err=float(row["train_loss"]),
                val_err=float(row["val_loss"]),
                kept=info["best_epoch"],
                score_wape=clean_wape(ds, predict_origin(m, data, SCORE_ORIGIN), SCORE_ORIGIN),
            )
        rows.append({param: v, **r, "seconds": round(time.time() - t0, 1)})
        pd.DataFrame(rows).to_csv(out_dir / "sweep.csv", index=False)
    return pd.DataFrame(rows)
