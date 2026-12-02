"""Tests for the recovery estimators."""

import numpy as np
import pandas as pd
import pytest

from freshflow.recover import ESTIMATORS, recover_ratio
from freshflow.recover.ratio import fit_profiles

RNG = np.random.default_rng(0)


def synth(n=6, d=40, scale=10.0):
    """Every day of every series follows its profile exactly; daily = window total (no out-of-window sales)."""
    prof = RNG.dirichlet(np.ones(16) * 2, size=n).astype(np.float32)
    level = (scale * RNG.uniform(0.5, 2.0, size=(n, d))).astype(np.float32)
    sales = (level[..., None] * prof[:, None, :]).astype(np.float32)
    daily = sales.sum(-1)
    meta = pd.DataFrame(
        {
            "series_idx": np.arange(n),
            "store_id": np.arange(n) % 2,
            "product_id": np.arange(n),
            "first_category_id": 0,
            "second_category_id": 0,
            "third_category_id": np.arange(n) % 3,
        }
    )
    return sales, daily, meta, prof


def test_profile_recovered_exactly_without_shrinkage():
    sales, daily, meta, prof = synth()
    so = np.zeros(sales.shape, bool)
    p = fit_profiles(sales, so, daily, meta, np.ones(daily.shape, bool), kappa=1e-9)
    np.testing.assert_allclose(p, prof, rtol=1e-4, atol=1e-6)


def test_ratio_exact_on_known_profile():
    sales, daily, meta, prof = synth()
    so = np.zeros(sales.shape, bool)
    so[:, 30:, 10:] = True
    so[:, 25, :4] = True
    so[:, 26, 5:8] = True
    fit = np.zeros(daily.shape, bool)
    fit[:, :25] = True
    obs_sales = np.where(so, 0.0, sales).astype(np.float32)
    rec_daily = obs_sales.sum(-1)
    est, hh = recover_ratio(obs_sales, so, rec_daily, meta, fit, hourly=True, kappa=1e-9, floor=0.01)
    np.testing.assert_allclose(est, daily, rtol=1e-4)
    np.testing.assert_allclose(hh, sales, rtol=1e-3, atol=1e-5)


def test_hidden_sales_ignored():
    """With a synthetic mask on a clean day the hidden hours' recorded sales must not leak into the estimate."""
    sales, daily, meta, _ = synth()
    so = np.zeros(sales.shape, bool)
    so[:, 35:, 12:] = True
    fit = np.zeros(daily.shape, bool)
    fit[:, :30] = True
    a = recover_ratio(sales, so, daily, meta, fit, kappa=1e-9, floor=0.01)
    b = recover_ratio(
        np.where(so, 0, sales).astype(np.float32), so, np.where(so, 0, sales).sum(-1), meta, fit, kappa=1e-9, floor=0.01
    )
    np.testing.assert_allclose(a, b, rtol=1e-5)
    np.testing.assert_allclose(a, daily, rtol=1e-4)


def test_floor_caps_multiplier():
    sales, daily, meta, prof = synth()
    so = np.zeros(sales.shape, bool)
    so[:, 39, :] = True
    so[:, 39, 0] = False
    fit = np.ones(daily.shape, bool)
    fit[:, 39] = False
    obs = np.where(so, 0, sales).astype(np.float32)
    rd = obs.sum(-1)
    info = {}
    est = recover_ratio(obs, so, rd, meta, fit, kappa=1e-9, floor=0.5, info=info)
    avail = info["avail"][:, 39]
    np.testing.assert_allclose(avail, prof[:, 0], rtol=1e-4)
    exp = rd[:, 39] / np.maximum(avail, 0.5)
    np.testing.assert_allclose(est[:, 39], exp, rtol=1e-5)
    assert (info["floor_active"][:, 39] == (avail < 0.5)).all()
    assert (est[:, 39] <= rd[:, 39] / 0.5 + 1e-6).all()
    so2 = np.zeros(sales.shape, bool)
    so2[:, 39, :] = True
    est2 = recover_ratio(obs, so2, rd + 1.0, meta, fit, floor=0.25)
    np.testing.assert_allclose(est2[:, 39], 1.0 / 0.25, rtol=1e-5)


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_clean_days_unchanged(name):
    sales, daily, meta, _ = synth()
    daily = daily + 0.37
    so = np.zeros(sales.shape, bool)
    so[:, 20:, 9:] = True
    fit = np.ones(daily.shape, bool)
    est, hh = ESTIMATORS[name](sales, so, daily, meta, fit, hourly=True)
    assert est.dtype == np.float32 and est.shape == daily.shape and hh.shape == sales.shape
    np.testing.assert_array_equal(est[:, :20], daily[:, :20])
    np.testing.assert_array_equal(hh[:, :20], sales[:, :20])
    np.testing.assert_array_equal(hh[~so], sales[~so])
    assert (est[:, 20:] >= daily[:, 20:] - sales[:, 20:, 9:].sum(-1) - 1e-5).all()


@pytest.mark.parametrize("name", ["knn", "hour_mean"])
def test_constant_series_exact(name):
    """A series whose every clean day is the same is recovered exactly by kNN and hour-mean too."""
    sales, daily, meta, _ = synth()
    sales = np.broadcast_to(sales[:, :1], sales.shape).copy()
    daily = sales.sum(-1)
    so = np.zeros(sales.shape, bool)
    so[:, 30:, 11:] = True
    so[:, 29, :] = True
    fit = np.ones(daily.shape, bool)
    est = (
        ESTIMATORS[name](sales, so, daily, meta, fit, k=5)
        if name == "knn"
        else ESTIMATORS[name](sales, so, daily, meta, fit)
    )
    np.testing.assert_allclose(est, daily, rtol=1e-4)


def test_fit_days_respected():
    """Days outside fit_days must not influence the profile."""
    sales, daily, meta, _ = synth()
    so = np.zeros(sales.shape, bool)
    fit = np.zeros(daily.shape, bool)
    fit[:, :20] = True
    p1 = fit_profiles(sales, so, daily, meta, fit)
    s2 = sales.copy()
    s2[:, 20:] = RNG.uniform(size=s2[:, 20:].shape)
    p2 = fit_profiles(s2, so, daily, meta, fit)
    np.testing.assert_array_equal(p1, p2)
