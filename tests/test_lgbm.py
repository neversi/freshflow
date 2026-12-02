import numpy as np
import pandas as pd
import pytest

from freshflow.contracts import D_TRAIN, HIST, HORIZON, ID_COLS, N_HOURS, TEST_ORIGIN, TRAIN_ORIGINS, VAL_ORIGIN
from freshflow.forecast.features import (
    FUT_NAMES,
    build_features,
    feature_names,
    target_censored,
    targets,
    window_inputs,
)

N = 6
DATES = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-03-28", periods=D_TRAIN)]


def _arrays(seed=0):
    rng = np.random.default_rng(seed)
    values = rng.gamma(1.0, 1.0, (N, D_TRAIN)).astype(np.float32)
    cov = rng.random((N, D_TRAIN, 7)).astype(np.float32)
    stock = rng.random((N, D_TRAIN, N_HOURS)) < 0.2
    static = pd.DataFrame({c: rng.integers(0, 5, N) for c in ID_COLS})
    return values, cov, stock, static


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("o", [min(TRAIN_ORIGINS), max(TRAIN_ORIGINS), VAL_ORIGIN])
def test_shapes(masked, o):
    values, cov, stock, static = _arrays()
    X = build_features(window_inputs(values, cov, stock if masked else None, DATES, o, static), masked)
    assert X.shape == (N * HORIZON, len(feature_names(masked)))
    assert X.dtype == np.float32
    assert targets(values, o).shape == (N * HORIZON,) and target_censored(stock, o).shape == (N * HORIZON,)


def test_test_origin_shapes():
    values, cov, stock, static = _arrays()
    test_cov = np.random.default_rng(1).random((N, 7, 7)).astype(np.float32)
    test_dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-06-26", periods=7)]
    X = build_features(window_inputs(values, cov, stock, DATES, TEST_ORIGIN, static, test_cov, test_dates), True)
    assert X.shape == (N * HORIZON, len(feature_names(True)))


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("o", [min(TRAIN_ORIGINS), 50, max(TRAIN_ORIGINS), VAL_ORIGIN])
def test_no_leakage(masked, o):
    """Changing anything on days > o, except the target days' future covariates, leaves the features unchanged."""
    values, cov, stock, static = _arrays()
    base = build_features(window_inputs(values, cov, stock if masked else None, DATES, o, static), masked)
    v2, c2, s2, _ = _arrays(seed=99)
    v2[:, : o + 1], s2[:, : o + 1] = values[:, : o + 1], stock[:, : o + 1]
    c2[:, : o + 1] = cov[:, : o + 1]
    fut = slice(o + 1, o + 1 + HORIZON)
    c2[:, fut, :3] = cov[:, fut, :3]
    got = build_features(window_inputs(v2, c2, s2 if masked else None, DATES, o, static), masked)
    np.testing.assert_array_equal(base, got)


@pytest.mark.parametrize("masked", [False, True])
def test_future_weather_is_not_an_input(masked):
    o = 40
    values, cov, stock, static = _arrays()
    base = build_features(window_inputs(values, cov, stock if masked else None, DATES, o, static), masked)
    c2 = cov.copy()
    c2[:, o + 1 :, 3:] += 100.0
    got = build_features(window_inputs(values, c2, stock if masked else None, DATES, o, static), masked)
    np.testing.assert_array_equal(base, got)


def test_future_covariates_do_enter():
    o = 40
    values, cov, stock, static = _arrays()
    base = build_features(window_inputs(values, cov, None, DATES, o, static), False)
    c2 = cov.copy()
    c2[:, o + 1 : o + 1 + HORIZON, 0] += 1.0
    got = build_features(window_inputs(values, c2, None, DATES, o, static), False)
    names = feature_names(False)
    changed = {names[j] for j in np.flatnonzero((base != got).any(0))}
    assert changed == {"tgt_discount", "tgt_discount_minus_hist"}
    assert set(f"tgt_{c}" for c in FUT_NAMES) <= set(names)


def test_feature_values():
    values, cov, stock, static = _arrays()
    o = 60
    X = build_features(window_inputs(values, cov, stock, DATES, o, static), True)
    names = feature_names(True)
    col = lambda n: X[:, names.index(n)].reshape(N, HORIZON)  # noqa: E731
    np.testing.assert_allclose(col("lag_1")[:, 0], values[:, o])
    np.testing.assert_allclose(col("lag_28")[:, 0], values[:, o - HIST + 1])
    np.testing.assert_allclose(col("h")[0], np.arange(HORIZON))
    for h in range(HORIZON):
        np.testing.assert_allclose(col("sw_lag_1")[:, h], values[:, o + 1 + h - 7])
    np.testing.assert_allclose(col("so_hours_lag_1")[:, 0], stock[:, o].sum(-1))
    wd = pd.to_datetime(DATES[o + 1 : o + 1 + HORIZON]).day_of_week
    np.testing.assert_allclose(col("tgt_weekday")[0], wd)
    np.testing.assert_allclose(targets(values, o).reshape(N, HORIZON), values[:, o + 1 : o + 8])


def _fake_dataset(n=40, seed=0):
    from freshflow.data import Dataset, Split

    rng = np.random.default_rng(seed)
    tr = Split(
        rng.random((n, D_TRAIN, N_HOURS)).astype(np.float32),
        rng.random((n, D_TRAIN, N_HOURS)) < 0.1,
        rng.gamma(1.0, 1.0, (n, D_TRAIN)).astype(np.float32),
        rng.random((n, D_TRAIN, 7)).astype(np.float32),
        np.ones((n, D_TRAIN), bool),
    )
    te = Split(
        np.full((n, 7, N_HOURS), np.nan, np.float32),
        np.ones((n, 7, N_HOURS), bool),
        np.full((n, 7), np.nan, np.float32),
        rng.random((n, 7, 7)).astype(np.float32),
        np.ones((n, 7), bool),
    )
    meta = pd.DataFrame({"series_idx": np.arange(n) * 3, **{c: rng.integers(0, 4, n) for c in ID_COLS}})
    test_dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-06-26", periods=7)]
    return Dataset("A", meta, tr, te, DATES, test_dates)


@pytest.mark.parametrize("variant", ["raw", "recovered", "masked"])
def test_run_end_to_end(variant, monkeypatch):
    from freshflow.forecast import lgbm

    ds = _fake_dataset()
    rec = ds.train.daily * 1.5
    monkeypatch.setattr(type(ds), "recovered", lambda self, estimator="ratio": rec)
    out = lgbm.run(ds, variant, objectives=("l2",), log=lambda m: None)
    p = out["predictions"]
    assert list(p.columns) == ["series_idx", "h", "yhat"] and len(p) == ds.n * HORIZON
    assert (p["yhat"] >= 0).all() and p["yhat"].notna().all()
    assert set(p["series_idx"]) == set(ds.idx)
    n_rows = len(TRAIN_ORIGINS) * ds.n * HORIZON
    if variant == "masked":
        cens = sum(target_censored(ds.train.stockout, o).sum() for o in TRAIN_ORIGINS)
        assert out["info"]["n_train_rows"] == n_rows - cens
    else:
        assert out["info"]["n_train_rows"] == n_rows
