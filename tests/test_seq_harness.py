"""Tests for the sequence-model harness on synthetic data."""

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from freshflow.contracts import D_TEST, D_TRAIN, HIST, HORIZON, TEST_ORIGIN, TRAIN_ORIGINS, VAL_ORIGIN
from freshflow.data import Dataset, Split
from freshflow.forecast.seq_harness import (
    CAT_COLS,
    TrainConfig,
    build_data,
    make_batch,
    masked_loss,
    predict_test,
    stockout_day_features,
    train_model,
    window_index,
)


def _ds(n=12, seed=0):
    rng = np.random.default_rng(seed)
    daily = rng.gamma(2.0, 1.0, (n, D_TRAIN)).astype(np.float32)
    so = rng.random((n, D_TRAIN, 16)) < 0.03
    cov = rng.random((n, D_TRAIN, 7)).astype(np.float32)
    tr = Split(np.zeros((n, D_TRAIN, 16), np.float32), so, daily, cov, np.ones((n, D_TRAIN), bool))
    te = Split(
        np.full((n, D_TEST, 16), np.nan, np.float32),
        np.ones((n, D_TEST, 16), bool),
        np.full((n, D_TEST), 1e6, np.float32),
        rng.random((n, D_TEST, 7)).astype(np.float32),
        np.ones((n, D_TEST), bool),
    )
    meta = pd.DataFrame({"series_idx": np.arange(100, 100 + n)} | {c: rng.integers(0, 3, n) for c in CAT_COLS})
    dates = pd.date_range("2024-03-28", periods=D_TRAIN + D_TEST).strftime("%Y-%m-%d").tolist()
    return Dataset("A", meta, tr, te, dates[:D_TRAIN], dates[D_TRAIN:])


class Dummy(nn.Module):
    def __init__(self, n_hist, n_future, n_static, **kw):
        super().__init__()
        self.lin = nn.Linear(n_hist * HIST + n_future * HORIZON + n_static, HORIZON)

    def forward(self, hist, future, static):
        return self.lin(torch.cat([hist.flatten(1), future.flatten(1), static], -1))


@pytest.mark.parametrize("variant,F", [("raw", 15), ("masked", 17), ("recovered", 15)])
def test_window_shapes(variant, F):
    ds = _ds()
    rec = np.asarray(ds.train.daily) * 1.1 if variant == "recovered" else None
    d = build_data(ds, variant, recovered=rec)
    rows, orig = window_index(d.n, TRAIN_ORIGINS)
    assert len(rows) == d.n * len(TRAIN_ORIGINS)
    h, f, s, c, y, w, sc = make_batch(d, rows[:5], orig[:5])
    assert h.shape == (5, HIST, F) and f.shape == (5, HORIZON, 10) and s.shape == (5, 3) and y.shape == (5, 7)
    assert c.shape == (5, len(CAT_COLS)) and d.n_hist == F and len(d.names["hist"]) == F


def test_history_uses_only_days_up_to_origin():
    ds = _ds()
    d = build_data(ds, "masked")
    o = 40
    rows, orig = window_index(d.n, [o])
    h1, f1, s1, *_ = make_batch(d, rows, orig)
    d.y[:, o + 1 :] = 1e6
    d.day_hist[:, o + 1 :] = 1e6
    h2, f2, s2, *_ = make_batch(d, rows, orig)
    assert torch.equal(h1, h2) and torch.equal(s1, s2)
    y = np.asarray(ds.train.daily)[:, o - HIST + 1 : o + 1]
    sc = np.maximum(y.mean(1), 0.1)
    np.testing.assert_allclose(h1[..., 0].numpy(), y / sc[:, None], rtol=1e-5)


def test_test_origin_never_reads_test_sales():
    ds = _ds()
    for variant in ("raw", "masked"):
        d = build_data(ds, variant)
        rows, orig = window_index(d.n, [TEST_ORIGIN])
        h, f, s, c, y, w, sc = make_batch(d, rows, orig)
        assert float(h.abs().max()) < 1e3 and float(y.abs().max()) == 0 and float(w.max()) == 0
        assert float(d.y[:, D_TRAIN:].abs().max()) == 0


def test_masked_weight_zero_on_stockout_target_days():
    ds = _ds()
    d = build_data(ds, "masked")
    rows, orig = window_index(d.n, [VAL_ORIGIN])
    *_, w, _sc = make_batch(d, rows, orig)
    so_days = np.asarray(ds.train.stockout)[:, VAL_ORIGIN + 1 : VAL_ORIGIN + 8].any(-1)
    assert so_days.any() and (~so_days).any()
    np.testing.assert_array_equal(w.numpy() == 0, so_days)
    *_, w_raw, _ = make_batch(build_data(ds, "raw"), rows, orig)
    assert float(w_raw.min()) == 1.0
    pred, tgt = torch.zeros(2, 7), torch.ones(2, 7)
    wt = torch.ones(2, 7)
    wt[0, 3] = 0
    l1, _ = masked_loss(pred, tgt, wt, torch.ones(2), 1.0)
    tgt2 = tgt.clone()
    tgt2[0, 3] = 1e6
    l2, _ = masked_loss(pred, tgt2, wt, torch.ones(2), 1.0)
    assert torch.isclose(l1, l2)


def test_stockout_features():
    so = np.zeros((3, 16), bool)
    so[1, 10:] = True
    so[2, :] = True
    f = stockout_day_features(so)
    np.testing.assert_allclose(f[:, 0], [0, 6 / 16, 1])
    np.testing.assert_allclose(f[:, 1], [1, 10 / 16, 0])


def test_dummy_model_trains_and_predicts():
    ds = _ds()
    d = build_data(ds, "masked")
    model, hist, info = train_model(
        d, "Dummy", cfg=TrainConfig(max_epochs=2, batch_size=64), model_cls=Dummy, log=lambda s: None
    )
    assert len(hist) == 2 and np.isfinite(hist[["train_loss", "val_loss"]].to_numpy()).all()
    yhat = predict_test(model, d)
    assert yhat.shape == (d.n, HORIZON) and (yhat >= 0).all()
