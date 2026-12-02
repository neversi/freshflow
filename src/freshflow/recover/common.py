"""Shared helpers of the recovery estimators."""

from __future__ import annotations

import numpy as np

CHUNK = 2_000


def chunks(n: int, size: int = CHUNK):
    for a in range(0, n, size):
        yield slice(a, min(a + size, n))


def check_inputs(sales, stockout, daily, fit_days) -> tuple[int, int]:
    n, d, h = sales.shape
    assert h == 16, sales.shape
    assert stockout.shape == (n, d, h), (stockout.shape, sales.shape)
    assert daily.shape == (n, d) and fit_days.shape == (n, d), (daily.shape, fit_days.shape)
    return n, d


def load_chunk(sales, stockout, daily, fit_days, sl: slice):
    """Materialise one chunk of series as float32 / bool arrays; NaN sales are treated as 0."""
    s = np.nan_to_num(np.asarray(sales[sl], dtype=np.float32))
    hid = np.asarray(stockout[sl], dtype=bool)
    y = np.nan_to_num(np.asarray(daily[sl], dtype=np.float32))
    fit = np.asarray(fit_days[sl], dtype=bool)
    clean_fit = fit & ~hid.any(-1)
    return s, hid, y, clean_fit


def observed(s: np.ndarray, hid: np.ndarray, y: np.ndarray) -> np.ndarray:
    """daily minus the sales recorded in hidden hours (never below 0)."""
    return np.maximum(y - (s * hid).sum(-1), 0.0).astype(np.float32)


def finish(y, obs, est, hid, s, fill_h, hourly: bool):
    """Put the estimate on days with hidden hours; return daily (and hourly)."""
    rec = hid.any(-1)
    out = np.where(rec, np.maximum(est, obs), y).astype(np.float32)
    if not hourly:
        return out, None
    hh = np.where(hid, fill_h, s).astype(np.float32)
    return out, hh


def run_chunked(fn, sales, stockout, daily, fit_days, hourly: bool, size: int = CHUNK):
    """Apply fn(sl, s, hid, y, clean_fit) -> (daily_chunk, hourly_chunk|None) over series chunks."""
    n, d = check_inputs(sales, stockout, daily, fit_days)
    out = np.empty((n, d), np.float32)
    hh = np.empty((n, d, 16), np.float32) if hourly else None
    for sl in chunks(n, size):
        s, hid, y, cf = load_chunk(sales, stockout, daily, fit_days, sl)
        o, h = fn(sl, s, hid, y, cf)
        out[sl] = o
        if hourly:
            hh[sl] = h
    return (out, hh) if hourly else out
