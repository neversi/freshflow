"""Feature matrix for the global LightGBM forecaster."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..contracts import COV_COLS, FUTURE_COV_IDX, HIST, HORIZON, ID_COLS, hist_slice

WEATHER_IDX = tuple(i for i in range(len(COV_COLS)) if i not in FUTURE_COV_IDX)
FUT_NAMES = tuple(COV_COLS[i] for i in FUTURE_COV_IDX)
WEATHER_NAMES = tuple(COV_COLS[i] for i in WEATHER_IDX)
N_ONSET_LAGS = 7


@dataclass
class WindowInputs:
    """Everything the features of one origin may see. N series."""

    hist: np.ndarray
    hist_cov: np.ndarray
    hist_stock: np.ndarray | None
    fut_cov: np.ndarray
    fut_dates: pd.DatetimeIndex
    static: pd.DataFrame


def window_inputs(
    values: np.ndarray,
    cov: np.ndarray,
    stockout: np.ndarray | None,
    dates,
    o: int,
    static: pd.DataFrame,
    fut_cov: np.ndarray | None = None,
    fut_dates=None,
) -> WindowInputs:
    """Slice the inputs of origin o from train-day arrays."""
    hs = hist_slice(o)
    if fut_cov is None:
        ts = slice(o + 1, o + 1 + HORIZON)
        assert ts.stop <= values.shape[1], "targets beyond the train arrays: pass fut_cov/fut_dates"
        fut_cov, fut_dates = cov[:, ts], list(dates)[ts]
    fut = np.asarray(fut_cov)[:, :, list(FUTURE_COV_IDX)].astype(np.float32)
    assert fut.shape[1] == HORIZON and len(fut_dates) == HORIZON
    return WindowInputs(
        hist=np.asarray(values[:, hs], dtype=np.float32),
        hist_cov=np.asarray(cov[:, hs], dtype=np.float32),
        hist_stock=None if stockout is None else np.asarray(stockout[:, hs], dtype=bool),
        fut_cov=fut,
        fut_dates=pd.DatetimeIndex(pd.to_datetime(list(fut_dates))),
        static=static[list(ID_COLS)].reset_index(drop=True),
    )


def feature_names(masked: bool) -> list[str]:
    names = ["h"]
    names += [f"lag_{k}" for k in range(1, HIST + 1)]
    names += ["mean_3", "mean_7", "mean_14", "mean_28", "std_7", "std_28", "max_28", "zero_frac_28", "ratio_7_28"]
    names += [f"sw_lag_{k}" for k in range(1, 5)] + ["sw_mean"]
    names += ["tgt_weekday", "tgt_dom", "tgt_weekend"]
    names += [f"tgt_{c}" for c in FUT_NAMES]
    names += ["hist_discount_mean_28", "tgt_discount_minus_hist", "hist_activity_mean_28"]
    names += [f"hist_{c}_last" for c in WEATHER_NAMES] + [f"hist_{c}_mean_7" for c in WEATHER_NAMES]
    if masked:
        names += [f"so_hours_lag_{k}" for k in range(1, HIST + 1)]
        names += [f"so_onset_lag_{k}" for k in range(1, N_ONSET_LAGS + 1)]
        names += ["so_days_7", "so_days_28", "so_hours_mean_28"]
    names += list(ID_COLS)
    return names


CATEGORICAL = list(ID_COLS) + ["tgt_weekday"]


def build_features(w: WindowInputs, masked: bool) -> np.ndarray:
    """Feature matrix [N * 7, F] float32, row = series i * 7 + h, columns = feature_names(masked)."""
    x = w.hist
    n = x.shape[0]
    rep = lambda a: np.repeat(np.asarray(a, np.float32), HORIZON)  # noqa: E731  per series -> per row
    per_h = lambda a: np.asarray(a, np.float32).reshape(n * HORIZON)  # noqa: E731  [N, 7] -> per row
    cols: list[np.ndarray] = [np.tile(np.arange(HORIZON, dtype=np.float32), n)]

    cols += [rep(x[:, HIST - k]) for k in range(1, HIST + 1)]
    m28 = x.mean(1)
    m7 = x[:, -7:].mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(m28 > 0, m7 / m28, np.nan)
    cols += [
        rep(v)
        for v in (
            x[:, -3:].mean(1),
            m7,
            x[:, -14:].mean(1),
            m28,
            x[:, -7:].std(1),
            x.std(1),
            x.max(1),
            (x == 0).mean(1),
            ratio,
        )
    ]

    sw = np.stack([x[:, [HIST + h - 7 * k for h in range(HORIZON)]] for k in range(1, 5)], 0)
    cols += [per_h(sw[k]) for k in range(4)] + [per_h(sw.mean(0))]

    wd = np.asarray(w.fut_dates.day_of_week, np.float32)
    dom = np.asarray(w.fut_dates.day, np.float32)
    cols += [np.tile(wd, n), np.tile(dom, n), np.tile((wd >= 5).astype(np.float32), n)]
    cols += [per_h(w.fut_cov[:, :, j]) for j in range(len(FUT_NAMES))]

    disc_hist = w.hist_cov[:, :, COV_COLS.index("discount")].mean(1)
    cols += [
        rep(disc_hist),
        per_h(w.fut_cov[:, :, 0] - disc_hist[:, None]),
        rep(w.hist_cov[:, :, COV_COLS.index("activity_flag")].mean(1)),
    ]
    cols += [rep(w.hist_cov[:, -1, j]) for j in WEATHER_IDX] + [rep(w.hist_cov[:, -7:, j].mean(1)) for j in WEATHER_IDX]

    if masked:
        assert w.hist_stock is not None, "masked variant needs stockout history"
        so = w.hist_stock
        hours = so.sum(-1).astype(np.float32)
        onset = np.where(so.any(-1), so.argmax(-1), np.nan).astype(np.float32)
        cols += [rep(hours[:, HIST - k]) for k in range(1, HIST + 1)]
        cols += [rep(onset[:, HIST - k]) for k in range(1, N_ONSET_LAGS + 1)]
        cols += [rep((hours[:, -7:] > 0).sum(1)), rep((hours > 0).sum(1)), rep(hours.mean(1))]

    cols += [rep(w.static[c].to_numpy()) for c in ID_COLS]
    out = np.column_stack(cols).astype(np.float32, copy=False)
    assert out.shape == (n * HORIZON, len(feature_names(masked)))
    return out


def targets(values: np.ndarray, o: int) -> np.ndarray:
    """Targets of a train/validation origin as a per-row vector [N * 7] (row = series * 7 + h)."""
    return np.asarray(values[:, o + 1 : o + 1 + HORIZON], np.float32).reshape(-1)


def target_censored(stockout: np.ndarray, o: int) -> np.ndarray:
    """[N * 7] bool: the target day has at least one stockout hour."""
    return np.asarray(stockout[:, o + 1 : o + 1 + HORIZON].any(-1)).reshape(-1)


def clean_wape(ds, yhat: np.ndarray, o: int) -> float:
    """Pooled WAPE of yhat [N, 7] at train/validation origin o, against recorded sales on target days with no
    stockout hour (the official score's row filter), whatever variant produced the forecast.
    """
    y = targets(ds.train.daily, o)
    clean = ~target_censored(ds.train.stockout, o)
    p = np.asarray(yhat, np.float64).reshape(-1)
    return float(np.abs(p[clean] - y[clean]).sum() / max(float(y[clean].sum()), 1e-9))
