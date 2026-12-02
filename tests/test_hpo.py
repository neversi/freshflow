"""Tests for search spaces, grid and the study runner on synthetic data."""

import json

import optuna
import pandas as pd
import pytest
from test_tuning_protocol import _ds

from freshflow import hpo
from freshflow.contracts import HORIZON


def test_grid_has_60_distinct_points_over_lgbm_keys():
    assert len(hpo.LGBM_GRID) == 60
    assert len({json.dumps(p, sort_keys=True) for p in hpo.LGBM_GRID}) == 60
    for p in hpo.LGBM_GRID:
        assert p["objective"] in ("l1", "l2", "tweedie")
        assert set(p) <= {"objective", "learning_rate", "num_leaves", "min_data_in_leaf"}


def test_transformer_space_heads_divide_d_model():
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(200):
        t = study.ask()
        hp, cfg = hpo.suggest_seq(t, "Transformer")
        assert hp["d_model"] % hp["n_heads"] == 0
        assert cfg.max_epochs == 40 and cfg.patience == 8
        study.tell(t, 0.0)


def test_mamba_epoch_cap():
    t = optuna.create_study().ask()
    _, cfg = hpo.suggest_seq(t, "Mamba")
    assert cfg.max_epochs == 20


def test_lgbm_space_keys():
    t = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1)).ask()
    p = hpo.suggest_lgbm(t)
    assert {
        "objective",
        "learning_rate",
        "num_leaves",
        "min_data_in_leaf",
        "feature_fraction",
        "bagging_fraction",
        "lambda_l2",
    } <= set(p)


SMALL = dict(num_threads=1, n_estimators=40)


def test_run_study_resumes_and_writes_outputs(tmp_path):
    ds = _ds()
    hpo.run_study("LightGBM", "A", "masked", "tpe", 2, tmp_path, ds=ds, lgbm_overrides=SMALL)
    study = hpo.run_study("LightGBM", "A", "masked", "tpe", 3, tmp_path, ds=ds, lgbm_overrides=SMALL)
    assert len(study.trials) == 3
    trials = pd.read_csv(tmp_path / "trials.csv")
    assert len(trials) == 3 and {"number", "state", "value", "train_err", "val_err", "seconds"} <= set(trials)
    best = json.loads((tmp_path / "best.json").read_text())
    assert best["value"] == pytest.approx(study.best_value)
    pred = pd.read_parquet(tmp_path / "best_val82.parquet")
    assert len(pred) == ds.n * HORIZON and list(pred.columns) == ["series_idx", "h", "yhat"]


def test_grid_sampler_covers_points(tmp_path):
    ds = _ds()
    study = hpo.run_study("LightGBM", "A", "raw", "grid", 3, tmp_path, ds=ds, lgbm_overrides=SMALL)
    seen = [t.params for t in study.trials]
    assert all(p in hpo.LGBM_GRID for p in seen)


def test_nan_trial_fails_without_crashing(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise FloatingPointError("training loss is nan")

    monkeypatch.setattr(hpo, "train_model", boom)
    study = hpo.run_study("GRU", "A", "raw", "tpe", 2, tmp_path, ds=_ds(), device="cpu")
    assert [t.state for t in study.trials] == [optuna.trial.TrialState.FAIL] * 4


def test_resume_does_not_count_a_stale_running_trial(tmp_path):
    """A VM killed mid-trial leaves a RUNNING trial in study.db; it must not take a slot of the budget."""
    ds = _ds()
    hpo.run_study("LightGBM", "A", "masked", "tpe", 1, tmp_path, ds=ds, lgbm_overrides=SMALL)
    stale = optuna.load_study(study_name=tmp_path.name, storage=f"sqlite:///{tmp_path / 'study.db'}")
    stale.ask()
    study = hpo.run_study("LightGBM", "A", "masked", "tpe", 3, tmp_path, ds=ds, lgbm_overrides=SMALL)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    assert len(done) == 3


def test_budget_counts_complete_and_pruned_only(tmp_path):
    study = optuna.create_study()
    for v in (0.1, 0.2):
        t = study.ask()
        study.tell(t, v)
    t = study.ask()
    study.tell(t, state=optuna.trial.TrialState.PRUNED)
    t = study.ask()
    study.tell(t, state=optuna.trial.TrialState.FAIL)
    study.ask()
    assert hpo.counted_trials(study) == 3
    assert hpo.budget_reached(study, 3) and not hpo.budget_reached(study, 4)


def test_seq_study_runs_and_saves_best(tmp_path, monkeypatch):
    monkeypatch.setitem(hpo.EPOCH_CAP, "GRU", 2)
    ds = _ds()
    study = hpo.run_study("GRU", "A", "masked", "random", 2, tmp_path, ds=ds, device="cpu")
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    assert len(pd.read_parquet(tmp_path / "best_val82.parquet")) == ds.n * HORIZON


def test_sweep_records_train_and_val_error(tmp_path):
    df = hpo.run_sweep(
        "LightGBM", "A", "masked", "num_leaves", [3, 7], {"objective": "l1", **SMALL}, tmp_path, ds=_ds()
    )
    assert list(df["num_leaves"]) == [3, 7]
    assert {"train_err", "val_err", "score_wape"} <= set(df) and (tmp_path / "sweep.csv").exists()
