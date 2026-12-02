import json

import numpy as np
import pandas as pd
import pytest

from freshflow import metrics
from freshflow.data import load


def test_wape_wpe_hand_computed():
    y = [2, 2, 4, 4, 2]
    yhat = [1, 4, 4, 2, 2]
    d = [0, 0, 1, 1, 1]
    r = metrics.wape_wpe(y, yhat, d)
    assert r["wape_pub"] == pytest.approx((0.75 + 0.20) / 2)
    assert r["wpe_pub"] == pytest.approx((0.25 - 0.20) / 2)
    assert r["wape_pooled"] == pytest.approx(5 / 14)
    assert r["wpe_pooled"] == pytest.approx(-1 / 14)


def test_wpe_sign_is_over_forecast_positive():
    r = metrics.wape_wpe([1, 1], [2, 2], [0, 1])
    assert r["wpe_pub"] == pytest.approx(1.0) and r["wpe_pooled"] == pytest.approx(1.0)
    r = metrics.wape_wpe([2, 2], [1, 1], [0, 1])
    assert r["wpe_pub"] == pytest.approx(-0.5)


def test_date_labels_need_not_be_contiguous():
    a = metrics.wape_wpe([2, 2, 4], [1, 4, 4], [3, 3, 6])
    b = metrics.wape_wpe([2, 2, 4], [1, 4, 4], [0, 0, 1])
    assert a == b


def _perfect(dev):
    y = np.asarray(dev.test.daily)
    n = dev.n
    return pd.DataFrame(
        {"series_idx": np.repeat(dev.idx, 7), "h": np.tile(np.arange(7), n), "yhat": np.nan_to_num(y).reshape(-1)}
    )


@pytest.mark.needs_data
def test_score_perfect_prediction_on_dev():
    dev = load("B", dev=True)
    pred = _perfect(dev)
    res = metrics.score(pred, "B", n_boot=50)
    o = res["segments"]["overall"]
    assert res["n_series"] == dev.n
    assert o["n_rows"] == int(dev.clean_test().sum())
    assert o["wape_pub"] == pytest.approx(0, abs=1e-12) and o["wpe_pooled"] == pytest.approx(0, abs=1e-12)
    assert set(res["segments"]) == {"overall", "psd<1", "psd>=1", *(f"decile_{k}" for k in range(10))}
    assert res["segments"]["psd<1"]["n_rows"] + res["segments"]["psd>=1"]["n_rows"] == o["n_rows"]


@pytest.mark.needs_data
def test_score_matches_wape_wpe_and_interval_brackets_point():
    dev = load("B", dev=True)
    pred = _perfect(dev)
    pred["yhat"] = pred["yhat"] * 0.8 + 0.1
    res = metrics.score(pred, "B", n_boot=200)["segments"]["overall"]
    scored = dev.clean_test()
    y = np.asarray(dev.test.daily)[scored]
    yhat = pred["yhat"].to_numpy().reshape(dev.n, 7)[scored]
    dates = np.broadcast_to(np.arange(7), scored.shape)[scored]
    ref = metrics.wape_wpe(y, yhat, dates)
    for k in metrics.METRICS:
        assert res[k] == pytest.approx(ref[k])
        assert res[k + "_lo"] <= res[k] <= res[k + "_hi"]


@pytest.mark.needs_data
def test_score_rejects_missing_prediction_on_scored_row():
    dev = load("B", dev=True)
    pred = _perfect(dev)
    scored = dev.clean_test().reshape(-1)
    pred.loc[np.flatnonzero(scored)[0], "yhat"] = np.nan
    with pytest.raises(ValueError):
        metrics.score(pred, "B", n_boot=10)


@pytest.mark.needs_data
def test_score_diff_zero_for_identical_runs():
    dev = load("B", dev=True)
    pred = _perfect(dev)
    pred["yhat"] += 0.3
    d = metrics.score_diff(pred, pred.copy(), "B", n_boot=50)["segments"]["overall"]
    assert d["wape_pub"] == 0 and d["wape_pub_lo"] == 0 and d["wape_pub_hi"] == 0


@pytest.mark.needs_data
def test_score_run_and_collect(tmp_path):
    dev = load("B", dev=True)
    exp = tmp_path / "grid_B_Toy_raw_dev"
    exp.mkdir()
    _perfect(dev).to_parquet(exp / "predictions.parquet", index=False)
    (exp / "run.json").write_text(
        json.dumps(dict(dataset="B", model="Toy", variant="raw", slice="dev", seed=0, wall_time_s=0, n_params=0))
    )
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "metrics.json").write_text(json.dumps({"checks": []}))
    metrics.score_run(exp)
    df = metrics.collect(tmp_path)
    assert len(df) == 13 and set(df["model"]) == {"Toy"}
    assert (tmp_path / "summary.csv").exists()
