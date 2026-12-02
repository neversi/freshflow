"""Order simulation: is the more accurate forecast also the cheaper one?"""

from __future__ import annotations

import numpy as np
import pandas as pd

K_GRID = tuple(round(0.7 + 0.05 * i, 2) for i in range(19))
COST_RATIOS = (1.0, 2.0, 3.0)
SERVICE_LOST_PCT = 10.0


def actual_and_forecast(pred: pd.DataFrame, ds) -> tuple[np.ndarray, np.ndarray]:
    """Align predictions (series_idx, h, yhat) to the dataset's clean test rows. Returns flat (y, yhat)."""
    pos = pd.Series(np.arange(ds.n), index=ds.idx)
    rows = pos.reindex(pred["series_idx"].to_numpy()).to_numpy()
    if np.isnan(rows).any():
        raise ValueError("predictions contain series not in the dataset slice")
    yhat = np.full((ds.n, 7), np.nan)
    yhat[rows.astype(int), pred["h"].to_numpy()] = pred["yhat"].to_numpy()
    clean = ds.clean_test()
    y = np.asarray(ds.test.daily, dtype=float)
    if np.isnan(yhat[clean]).any():
        raise ValueError("predictions missing for some clean test rows")
    return y[clean], yhat[clean]


def simulate(y: np.ndarray, yhat: np.ndarray, ks=K_GRID) -> pd.DataFrame:
    """One row per k: waste and lost sales as % of total demand on the scored rows."""
    total = y.sum()
    out = []
    for k in ks:
        q = np.maximum(yhat, 0) * k
        waste, lost = np.maximum(q - y, 0).sum(), np.maximum(y - q, 0).sum()
        out.append(
            dict(
                k=k, waste_pct=100 * waste / total, lost_pct=100 * lost / total, fill_rate_pct=100 * (1 - lost / total)
            )
        )
    return pd.DataFrame(out)


def store_sums(y: np.ndarray, yhat: np.ndarray, store_row: np.ndarray, n_stores: int, ks=K_GRID):
    """Per-store waste and lost-sales sums for each k, plus per-store demand: W[n_stores, K], L[n_stores, K], D[n_stores]."""
    q = np.maximum(yhat, 0)[:, None] * np.asarray(ks)[None, :]
    W = np.zeros((n_stores, len(ks)))
    L = np.zeros((n_stores, len(ks)))
    np.add.at(W, store_row, np.maximum(q - y[:, None], 0))
    np.add.at(L, store_row, np.maximum(y[:, None] - q, 0))
    D = np.bincount(store_row, weights=y, minlength=n_stores)
    return W, L, D


def waste_at_lost(waste_pct: np.ndarray, lost_pct: np.ndarray, level: float = SERVICE_LOST_PCT) -> np.ndarray:
    """Waste (% of demand) a pipeline needs to hold lost sales at `level` %, interpolated along its k-curve."""
    w, l = np.atleast_2d(waste_pct), np.atleast_2d(lost_pct)
    out = np.full(w.shape[0], np.nan)
    for i in range(w.shape[0]):
        x, f = l[i][::-1], w[i][::-1]
        if x[0] <= level <= x[-1]:
            out[i] = np.interp(level, x, f)
    return out if np.ndim(waste_pct) > 1 else out[0]


def min_cost(curve: pd.DataFrame, ratio: float) -> tuple[float, float]:
    """Cheapest point on the k grid for cost = waste + ratio * lost (in % of demand). Returns (cost, k)."""
    cost = curve["waste_pct"] + ratio * curve["lost_pct"]
    i = int(cost.idxmin())
    return float(cost[i]), float(curve.loc[i, "k"])
