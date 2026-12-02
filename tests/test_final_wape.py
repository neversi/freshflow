"""Tests for ensemble weights, bias factor, model selection and train.py."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate as fw  # noqa: E402


def _y(n=500, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.gamma(2.0, 1.0, n)
    clean = rng.random(n) > 0.2
    return y, clean


def test_weights_on_simplex():
    y, clean = _y()
    rng = np.random.default_rng(1)
    preds = {m: y * rng.uniform(0.7, 1.3, len(y)) for m in ("a", "b", "c")}
    w = fw.ensemble_weights(preds, y, clean)
    assert set(w) == {"a", "b", "c"}
    assert all(v >= -1e-9 for v in w.values())
    assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)


def test_weights_pick_the_perfect_model():
    y, clean = _y()
    rng = np.random.default_rng(2)
    preds = {"perfect": y.copy(), "noisy": y + rng.normal(0, 1.0, len(y))}
    w = fw.ensemble_weights(preds, y, clean)
    assert w["perfect"] > 0.95


def test_weighted_ensemble_never_worse_than_best_member():
    y, clean = _y()
    rng = np.random.default_rng(3)
    preds = {m: np.clip(y + rng.normal(0, s, len(y)), 0, None) for m, s in (("a", 0.5), ("b", 0.8))}
    w = fw.ensemble_weights(preds, y, clean)
    best = min(fw.wape(p, y, clean) for p in preds.values())
    assert fw.wape(fw.combine(preds, w), y, clean) <= best + 1e-9


def test_missing_model_is_excluded_not_zero_filled():
    y, clean = _y()
    frames = {"a": y.copy(), "b": None, "c": y * 1.1}
    kept = fw.available(frames)
    assert set(kept) == {"a", "c"}


def test_bias_factor_recovers_scale():
    y, clean = _y()
    k = fw.bias_factor(0.9 * y, y, clean)
    assert k == pytest.approx(1 / 0.9, abs=0.011)


def test_bias_factor_is_one_for_unbiased_forecast():
    y, clean = _y()
    assert fw.bias_factor(y.copy(), y, clean) == pytest.approx(1.0, abs=1e-9)


def test_keep_rule_only_adds_improving_rows():
    rows = [
        dict(technique="t0", val82=0.30),
        dict(technique="t1", val82=0.29),
        dict(technique="t2", val82=0.295),
        dict(technique="t3", val82=0.28),
    ]
    kept = fw.apply_keep_rule(pd.DataFrame(rows))
    assert list(kept["kept"]) == [True, True, False, True]


import train as rf  # noqa: E402
from test_tuning_protocol import _ds  # noqa: E402

from freshflow.contracts import HORIZON  # noqa: E402


def test_run_cell_lightgbm_writes_both_protocols(tmp_path):
    ds = _ds()
    cfg = {"params": {"objective": "l1", "num_leaves": 7, "min_data_in_leaf": 5, "n_estimators": 40, "num_threads": 1}}
    out = rf.run_cell("LightGBM", "A", "masked", [0, 1], tmp_path, config=cfg, ds=ds)
    for k in (0, 1):
        d = out / f"seed{k}"
        assert len(pd.read_parquet(d / "val82.parquet")) == ds.n * HORIZON
        assert len(pd.read_parquet(d / "predictions.parquet")) == ds.n * HORIZON
        curves = pd.read_csv(d / "curves.csv")
        assert {"round", "train_l1", "val_l1"} <= set(curves)
        run = json.loads((d / "run.json").read_text())
        assert run["seed"] == k and run["protocol"]["final"]["es_origin"] == 82


def test_run_cell_seq_writes_history(tmp_path):
    ds = _ds()
    cfg = {"hparams": {"hidden": 8}, "train_config": {"max_epochs": 2, "patience": 2, "batch_size": 256}}
    out = rf.run_cell("GRU", "A", "raw", [0], tmp_path, config=cfg, ds=ds, device="cpu")
    h = pd.read_csv(out / "seed0" / "history.csv")
    assert {"epoch", "train_loss", "val_loss"} <= set(h) and len(h) >= 1


def test_resolve_config_recovered_uses_masked_for_seq(tmp_path):
    for v, body in (("masked", {"hparams": {"hidden": 32}, "train_config": {"lr": 1e-3}}),):
        d = tmp_path
        (d / f"A_GRU_{v}.json").write_text(json.dumps({"config": body}))
    cfg, source = rf.resolve_config("GRU", "A", "recovered", tmp_path)
    assert cfg["hparams"] == {"hidden": 32} and source.endswith("A_GRU_masked.json")


def test_paired_significance_rule():
    import paired_tests as pt

    assert pt.significant(-0.9, -0.1) and pt.significant(0.1, 0.5)
    assert not pt.significant(-0.2, 0.3)


def _pooled(t, y, clean):
    return fw.wape(t, y, clean)


def _model(y, factors):
    """One forecast per seed: y scaled by each factor (WAPE of seed s = |factor_s - 1|)."""
    return {"val": [f * y for f in factors], "test": [f * y for f in factors]}


def test_pipeline_selects_best_single_on_mean_single_seed_wape():
    y, clean = _y()
    tuned = {
        "lucky_seed0": _model(y, [1.01, 1.30, 1.30]),
        "steady": _model(y, [1.10, 1.10, 1.10]),
    }
    old = {"old": _model(y, [1.5])}
    p = fw.build_pipeline(old, tuned, y, clean, lambda t: _pooled(t, y, clean))
    tuned_row = next(r for r in p["rows"] if r["technique"].startswith("Tuned"))
    assert tuned_row["note"].startswith("steady")


def test_pipeline_ensemble_members_are_seed_averaged():
    y, clean = _y()
    tuned = {"a": _model(y, [0.8, 1.2, 1.0]), "b": _model(y, [1.1, 1.1, 1.1])}
    p = fw.build_pipeline({"old": _model(y, [1.5])}, tuned, y, clean, lambda t: _pooled(t, y, clean))
    np.testing.assert_allclose(p["members_val"]["a"], np.mean(tuned["a"]["val"], 0))


def test_pipeline_bias_factor_uses_last_kept_step():
    y, clean = _y()
    old = {"old": _model(y, [0.95])}
    tuned = {"a": _model(y, [1.3, 1.3, 1.3]), "b": _model(y, [1.25, 1.25, 1.25])}
    p = fw.build_pipeline(old, tuned, y, clean, lambda t: _pooled(t, y, clean))
    k = p["bias_factor"]
    assert k == pytest.approx(1 / 0.95, abs=0.011)
    np.testing.assert_allclose(p["final_test"], k * old["old"]["test"][0])


def test_pipeline_rows_follow_keep_rule():
    y, clean = _y()
    tuned = {"a": _model(y, [1.2, 0.85, 1.1]), "b": _model(y, [1.05, 1.08, 0.97])}
    p = fw.build_pipeline({"old": _model(y, [1.4])}, tuned, y, clean, lambda t: _pooled(t, y, clean))
    vals = [r["val82"] for r in p["rows"]]
    best = np.inf
    for r, v in zip(p["rows"], vals):
        assert r["kept"] == (v < best)
        best = min(best, v) if r["kept"] else best


def test_backtest_protocol_uses_only_days_before_the_scored_week():
    import backtest as bt

    p = bt.protocol(75)
    assert p["score_origin"] == 75 and p["es_origin"] == 68 and max(p["train_origins"]) == 61
    assert max(p["train_origins"]) + 7 < p["es_origin"] + 1 and p["es_origin"] + 7 == p["score_origin"]


def test_backtest_per_date_wape_matches_hand_computation():
    import backtest as bt

    y = np.array([[1.0, 2.0], [3.0, 4.0]])
    yhat = np.array([[2.0, 2.0], [3.0, 2.0]])
    clean = np.array([[True, True], [True, False]])
    assert bt.per_date_wape(yhat, y, clean) == pytest.approx(0.125)


def test_pipeline_fits_weights_on_the_fit_week_when_given():
    """Weights and k come from origin-75 forecasts; origin 82 only decides keep/not (out of sample)."""
    y, clean = _y()
    yf, cf = _y(seed=5)
    tuned = {
        "a": {**_model(y, [1.2, 1.2, 1.2]), "fit": [yf.copy()]},
        "b": {**_model(y, [1.0, 1.0, 1.0]), "fit": [1.3 * yf]},
    }
    p = fw.build_pipeline(
        {"old": _model(y, [1.5])}, tuned, y, clean, lambda t: _pooled(t, y, clean), y_fit=yf, clean_fit=cf
    )
    assert p["weights"]["a"] > 0.95 and p["fit_week"] is True


def test_pipeline_bias_factor_fitted_on_the_fit_week():
    y, clean = _y()
    yf, cf = _y(seed=5)
    tuned = {"a": {**_model(y, [1.0, 1.0, 1.0]), "fit": [0.9 * yf]}}
    p = fw.build_pipeline(
        {"old": _model(y, [1.5])}, tuned, y, clean, lambda t: _pooled(t, y, clean), y_fit=yf, clean_fit=cf
    )
    assert p["bias_factor"] == pytest.approx(1 / 0.9, abs=0.011)


def test_below_recorded_share_on_censored_days():
    y = np.array([[2.0, 3.0], [1.0, 4.0]])
    yhat = np.array([[1.0, 5.0], [0.5, 4.0]])
    censored = np.array([[True, True], [True, False]])
    assert fw.below_recorded_share(yhat, y, censored) == pytest.approx(2 / 3)
