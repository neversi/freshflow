"""Tests that recovered caches are rebuilt without leakage."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import recover_demand as t2_write_recovered

from freshflow import contracts
from freshflow.contracts import (
    D_TRAIN,
    HORIZON,
    ID_COLS,
    TRAIN_ORIGINS,
    VAL_ORIGIN,
    hist_slice,
    recovered_path,
    target_slice,
)
from freshflow.data import Dataset, Split
from freshflow.forecast import lgbm, seq_harness


def dataset():
    n = 8
    rng = np.random.default_rng(41)
    so = rng.random((n, D_TRAIN, 16)) < 0.04
    sales = rng.uniform(1, 10, size=so.shape).astype("float32")
    sales[so] = 0
    cov = rng.random((n, D_TRAIN, 7)).astype("float32")
    train = Split(sales, so, sales.sum(-1), cov, np.ones((n, D_TRAIN), bool))
    test = Split(*(a[:, :HORIZON].copy() for a in (sales, so, train.daily, cov, train.present)))
    meta = pd.DataFrame({key: np.arange(n) % 3 for key in ID_COLS})
    meta["series_idx"] = np.arange(n)
    dates = pd.date_range("2024-03-28", periods=D_TRAIN + HORIZON).strftime("%Y-%m-%d").tolist()
    return Dataset("A", meta, train, test, dates[:D_TRAIN], dates[D_TRAIN:])


def change_after(ds, origin):
    tr = ds.train.subset(np.arange(ds.n))
    future = slice(origin + 1, None)
    tr.sales[:, future] *= np.linspace(2, 30, 16, dtype=np.float32)
    tr.stockout[:, future, 3] = ~tr.stockout[:, future, 3]
    tr.sales[tr.stockout] = 0
    tr.daily[:, future] = tr.sales[:, future].sum(-1)
    tr.cov[:, future, 3:] += 1000
    return replace(ds, train=tr)


def rebuild(ds, monkeypatch):
    monkeypatch.setattr(t2_write_recovered, "load", lambda name: ds)
    t2_write_recovered.write(ds.name, "ratio")
    path = recovered_path(ds.name)
    profiles = np.load(path.with_suffix(".profiles.npy"))
    calibrated = np.load(path)
    np.save(recovered_path(ds.name, "ratio"), np.zeros_like(calibrated))
    np.testing.assert_array_equal(ds.recovered("ratio"), calibrated)
    values = lgbm.variant_values(ds, "recovered")
    sequence = seq_harness.build_data(ds, "recovered")
    np.testing.assert_array_equal(values, calibrated)
    np.testing.assert_array_equal(sequence.y[:, :D_TRAIN].numpy(), calibrated)
    assert (values > ds.train.daily).any()
    return profiles, values, sequence


@pytest.mark.parametrize("origin", [min(TRAIN_ORIGINS), 53, VAL_ORIGIN])
def test_future_observations_cannot_change_origin_inputs(origin, monkeypatch, tmp_path):
    monkeypatch.setattr(contracts, "CACHE_DIR", tmp_path)
    ds = dataset()
    changed = change_after(ds, origin)
    p1, y1, s1 = rebuild(ds, monkeypatch)
    p2, y2, s2 = rebuild(changed, monkeypatch)
    np.testing.assert_array_equal(p1, p2)
    np.testing.assert_array_equal(y1[:, hist_slice(origin)], y2[:, hist_slice(origin)])
    np.testing.assert_array_equal(
        lgbm.origin_matrix(ds, y1, origin, False), lgbm.origin_matrix(changed, y2, origin, False)
    )
    idx = seq_harness.window_index(ds.n, [origin])
    batch1 = seq_harness.make_batch(s1, *idx)
    batch2 = seq_harness.make_batch(s2, *idx)
    for j in (0, 1, 2, 3, 6):
        np.testing.assert_array_equal(batch1[j].numpy(), batch2[j].numpy())
    assert not np.array_equal(y1[:, target_slice(origin)], y2[:, target_slice(origin)])
    assert not np.array_equal(batch1[4].numpy(), batch2[4].numpy())


def test_validation_cannot_change_training_examples(monkeypatch, tmp_path):
    monkeypatch.setattr(contracts, "CACHE_DIR", tmp_path)
    ds = dataset()
    changed = change_after(ds, VAL_ORIGIN)
    changed.train.cov[:, VAL_ORIGIN + 1 :, :3] += 50
    p1, y1, s1 = rebuild(ds, monkeypatch)
    p2, y2, s2 = rebuild(changed, monkeypatch)
    np.testing.assert_array_equal(p1, p2)
    assert not np.array_equal(y1[:, VAL_ORIGIN + 1 :], y2[:, VAL_ORIGIN + 1 :])
    a = lgbm.design(ds, y1, TRAIN_ORIGINS, masked=False)
    b = lgbm.design(changed, y2, TRAIN_ORIGINS, masked=False)
    for key in ("X", "y", "y_recorded", "clean"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    idx = seq_harness.window_index(ds.n, TRAIN_ORIGINS)
    for before, after in zip(seq_harness.make_batch(s1, *idx), seq_harness.make_batch(s2, *idx), strict=True):
        np.testing.assert_array_equal(before.numpy(), after.numpy())
