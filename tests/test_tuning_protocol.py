"""Tests for the tuning protocol: origins, forecasts at any origin, clean WAPE."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from freshflow.contracts import D_TEST, D_TRAIN, HIST, HORIZON, ID_COLS, TEST_ORIGIN, TRAIN_ORIGINS, VAL_ORIGIN
from freshflow.data import Dataset, Split
from freshflow.forecast import lgbm
from freshflow.forecast.features import clean_wape
from freshflow.forecast.seq_harness import CAT_COLS, TrainConfig, build_data, predict_origin, predict_test, train_model

INNER_TRAIN = range(27, 69)


def _ds(n=40, seed=0):
    rng = np.random.default_rng(seed)
    level = rng.gamma(2.0, 1.0, (n, 1))
    daily = (level * rng.gamma(4.0, 0.25, (n, D_TRAIN))).astype(np.float32)
    so = rng.random((n, D_TRAIN, 16)) < 0.02
    cov = rng.random((n, D_TRAIN, 7)).astype(np.float32)
    tr = Split(np.zeros((n, D_TRAIN, 16), np.float32), so, daily, cov, np.ones((n, D_TRAIN), bool))
    te = Split(
        np.full((n, D_TEST, 16), np.nan, np.float32),
        np.ones((n, D_TEST, 16), bool),
        np.full((n, D_TEST), 1e6, np.float32),
        rng.random((n, D_TEST, 7)).astype(np.float32),
        np.ones((n, D_TEST), bool),
    )
    cols = dict.fromkeys(list(ID_COLS) + list(CAT_COLS))
    meta = pd.DataFrame({"series_idx": np.arange(n)} | {c: rng.integers(0, 3, n) for c in cols})
    dates = pd.date_range("2024-03-28", periods=D_TRAIN + D_TEST).strftime("%Y-%m-%d").tolist()
    return Dataset("A", meta, tr, te, dates[:D_TRAIN], dates[D_TRAIN:])


def _with_daily(ds, daily):
    tr = Split(ds.train.sales, ds.train.stockout, daily, ds.train.cov, ds.train.present)
    return Dataset(ds.name, ds.meta, tr, ds.test, ds.train_dates, ds.test_dates)


def test_clean_wape_perfect_forecast_is_zero():
    ds = _ds()
    yhat = np.asarray(ds.train.daily[:, VAL_ORIGIN + 1 : VAL_ORIGIN + 1 + HORIZON])
    assert clean_wape(ds, yhat, VAL_ORIGIN) == pytest.approx(0.0)


def test_clean_wape_ignores_censored_target_days():
    ds = _ds()
    so = np.asarray(ds.train.stockout).copy()
    so[:5, VAL_ORIGIN + 1] = True
    ds = Dataset(
        ds.name,
        ds.meta,
        Split(ds.train.sales, so, ds.train.daily, ds.train.cov, ds.train.present),
        ds.test,
        ds.train_dates,
        ds.test_dates,
    )
    yhat = np.asarray(ds.train.daily[:, VAL_ORIGIN + 1 : VAL_ORIGIN + 1 + HORIZON]).copy()
    yhat[:5, 0] += 1000.0
    assert clean_wape(ds, yhat, VAL_ORIGIN) == pytest.approx(0.0)


def test_clean_wape_is_pooled_against_recorded_sales():
    ds = _ds()
    y = np.asarray(ds.train.daily[:, VAL_ORIGIN + 1 : VAL_ORIGIN + 1 + HORIZON])
    assert clean_wape(ds, 2 * y, VAL_ORIGIN) == pytest.approx(1.0)


PARAMS = dict(objective="l1", n_estimators=60, num_leaves=7, min_data_in_leaf=5, num_threads=1)


def test_fit_lgbm_inner_protocol_ignores_days_after_score_targets_start():
    ds = _ds()
    a = lgbm.fit_lgbm(ds, "masked", PARAMS, INNER_TRAIN, es_origin=75, score_origin=VAL_ORIGIN)
    poisoned = np.asarray(ds.train.daily).copy()
    poisoned[:, VAL_ORIGIN + 1 :] = 999.0
    b = lgbm.fit_lgbm(_with_daily(ds, poisoned), "masked", PARAMS, INNER_TRAIN, es_origin=75, score_origin=VAL_ORIGIN)
    assert a.score_pred.shape == (ds.n, HORIZON)
    np.testing.assert_allclose(a.score_pred, b.score_pred)


def test_fit_lgbm_records_train_and_val_curves():
    fit = lgbm.fit_lgbm(_ds(), "raw", PARAMS, INNER_TRAIN, es_origin=75, score_origin=VAL_ORIGIN)
    assert len(fit.train_curve) == len(fit.val_curve) >= fit.best_iteration >= 1
    assert 0.0 <= fit.score_wape < 5.0


def test_fit_lgbm_without_score_origin():
    fit = lgbm.fit_lgbm(_ds(), "raw", PARAMS, TRAIN_ORIGINS, es_origin=VAL_ORIGIN, score_origin=None)
    assert fit.score_pred is None and fit.score_wape is None


def test_lgbm_predict_origin_test_week_shape():
    ds = _ds()
    fit = lgbm.fit_lgbm(ds, "raw", PARAMS, TRAIN_ORIGINS, es_origin=VAL_ORIGIN, score_origin=None)
    p = lgbm.predict_origin(ds, "raw", fit.booster, fit.best_iteration, TEST_ORIGIN)
    assert p.shape == (ds.n, HORIZON) and (p >= 0).all()


class Dummy(nn.Module):
    def __init__(self, n_hist, n_future, n_static, **kw):
        super().__init__()
        self.lin = nn.Linear(n_hist * HIST + n_future * HORIZON + n_static, HORIZON)

    def forward(self, hist, future, static):
        return self.lin(torch.cat([hist.flatten(1), future.flatten(1), static], -1))


CFG = TrainConfig(max_epochs=2, patience=5, batch_size=256)


def test_train_model_explicit_default_origins_match_defaults():
    d = build_data(_ds(), "masked")
    _, h1, _ = train_model(d, "Dummy", cfg=CFG, model_cls=Dummy, log=lambda s: None)
    _, h2, _ = train_model(
        d, "Dummy", cfg=CFG, model_cls=Dummy, log=lambda s: None, train_origins=TRAIN_ORIGINS, val_origin=VAL_ORIGIN
    )
    pd.testing.assert_frame_equal(h1.drop(columns="seconds"), h2.drop(columns="seconds"))


def test_train_model_inner_protocol_ignores_score_week():
    ds = _ds()
    d1 = build_data(ds, "raw")
    poisoned = np.asarray(ds.train.daily).copy()
    poisoned[:, VAL_ORIGIN + 1 :] = 999.0
    d2 = build_data(_with_daily(ds, poisoned), "raw")
    kw = dict(cfg=CFG, model_cls=Dummy, log=lambda s: None, train_origins=INNER_TRAIN, val_origin=75)
    m1, h1, _ = train_model(d1, "Dummy", **kw)
    m2, h2, _ = train_model(d2, "Dummy", **kw)
    pd.testing.assert_frame_equal(h1.drop(columns="seconds"), h2.drop(columns="seconds"))
    np.testing.assert_allclose(predict_origin(m1, d1, VAL_ORIGIN), predict_origin(m2, d2, VAL_ORIGIN), rtol=1e-6)


def test_epoch_callback_exception_propagates():
    d = build_data(_ds(), "raw")

    def cb(epoch, val_loss):
        raise RuntimeError(f"stop at {epoch}")

    with pytest.raises(RuntimeError, match="stop at 1"):
        train_model(d, "Dummy", cfg=CFG, model_cls=Dummy, log=lambda s: None, epoch_callback=cb)


def test_predict_origin_test_equals_predict_test():
    d = build_data(_ds(), "raw")
    m, _, _ = train_model(d, "Dummy", cfg=CFG, model_cls=Dummy, log=lambda s: None)
    np.testing.assert_allclose(predict_origin(m, d, TEST_ORIGIN), predict_test(m, d))


def test_ablation_variants_split_features_and_loss_mask():
    """maskloss = censored targets dropped, no stockout features; sofeat = stockout features, censored targets kept."""
    from freshflow.forecast.features import feature_names

    ds = _ds()
    rows = {}
    for v in ("raw", "masked", "maskloss", "sofeat"):
        fit = lgbm.fit_lgbm(ds, v, PARAMS, INNER_TRAIN, es_origin=75, score_origin=VAL_ORIGIN)
        rows[v] = (fit.booster.num_feature(), fit.booster.num_trees() >= 1)
    n_plain, n_stock = len(feature_names(False)), len(feature_names(True))
    assert rows["raw"][0] == rows["maskloss"][0] == n_plain
    assert rows["masked"][0] == rows["sofeat"][0] == n_stock


def test_ablation_variant_row_counts():
    ds = _ds()
    values = lgbm.variant_values(ds, "raw")
    n = {
        v: len(lgbm.design(ds, values, INNER_TRAIN, *lgbm.VARIANT_FLAGS[v]).y)
        for v in ("raw", "masked", "maskloss", "sofeat")
    }
    assert n["maskloss"] == n["masked"] < n["raw"] == n["sofeat"]
