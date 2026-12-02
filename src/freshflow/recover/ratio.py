"""Profile-ratio recovery with hierarchical shrinkage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..contracts import TRAIN_ORIGINS
from .common import check_inputs, chunks, finish, load_chunk, observed, run_chunked

UNIT = 0.1
FLOOR = 0.4
KAPPA = 500.0
BASIS = "units"
CHAIN = "store_adj"

SPEC_LEVELS = ("store_id", "first_category_id", "second_category_id", "third_category_id", "product_id")
CAT_LEVELS = ("first_category_id", "second_category_id", "third_category_id", "product_id")


def clean_hour_sums(sales, stockout, daily, fit_days) -> tuple[np.ndarray, np.ndarray]:
    """Per series: summed sales per hour over clean fit days [N,16] (float64) and number of clean fit days [N]."""
    n, _ = check_inputs(sales, stockout, daily, fit_days)
    tot = np.zeros((n, 16), np.float64)
    nd = np.zeros(n, np.int64)
    for sl in chunks(n):
        s, _hid, _y, cf = load_chunk(sales, stockout, daily, fit_days, sl)
        tot[sl] = np.einsum("idh,id->ih", s, cf.astype(np.float32), dtype=np.float64)
        nd[sl] = cf.sum(1)
    return tot, nd


def _posterior(cnt, weight_n, prior, kappa, basis):
    """cnt [N,16] group counts per series, weight_n [N] (units or days), prior [N,16] -> posterior [N,16]."""
    tot = cnt.sum(1, keepdims=True)
    raw = np.divide(cnt, tot, out=prior.copy(), where=tot > 0)
    if basis == "units":
        w = tot / (tot + kappa)
    else:
        w = weight_n[:, None] / (weight_n[:, None] + kappa)
    return w * raw + (1 - w) * prior


def _group(meta: pd.DataFrame, col: str, cnt: np.ndarray, nd: np.ndarray):
    codes = pd.factorize(meta[col].to_numpy())[0]
    g_cnt = np.zeros((codes.max() + 1, 16))
    np.add.at(g_cnt, codes, cnt)
    g_nd = np.bincount(codes, weights=nd)
    return g_cnt[codes], g_nd[codes]


def fit_profiles(
    sales,
    stockout,
    daily,
    meta: pd.DataFrame,
    fit_days,
    kappa: float = KAPPA,
    basis: str = BASIS,
    chain: str = CHAIN,
    sums=None,
) -> np.ndarray:
    """Shrunk hourly profile per series [N,16] (rows sum to 1). `sums` = precomputed clean_hour_sums output."""
    tot, nd = sums if sums is not None else clean_hour_sums(sales, stockout, daily, fit_days)
    assert len(meta) == len(tot), "meta rows must align with the arrays"
    cnt = tot / UNIT
    g = cnt.sum(0)
    if g.sum() <= 0:
        g = np.ones(16)
    glob = np.broadcast_to(g / g.sum(), cnt.shape).copy()
    post = glob
    if chain == "spec":
        for col in SPEC_LEVELS:
            post = _posterior(*_group(meta, col, cnt, nd), post, kappa, basis)
    elif chain == "store_adj":
        for col in CAT_LEVELS:
            post = _posterior(*_group(meta, col, cnt, nd), post, kappa, basis)
        store = _posterior(*_group(meta, "store_id", cnt, nd), glob, kappa, basis)
        post = post * store / np.maximum(glob, 1e-12)
        post /= post.sum(1, keepdims=True)
    else:
        raise ValueError(chain)
    post = _posterior(cnt, nd.astype(np.float64), post, kappa, basis)
    return (post / post.sum(1, keepdims=True)).astype(np.float32)


def recover_ratio(
    sales,
    stockout,
    daily,
    meta: pd.DataFrame,
    fit_days,
    *,
    hourly: bool = False,
    floor: float = FLOOR,
    kappa: float = KAPPA,
    basis: str = BASIS,
    chain: str = CHAIN,
    profiles: np.ndarray | None = None,
    info: dict | None = None,
):
    """Profile-ratio estimate on every day with a hidden hour; other days returned unchanged."""
    n, d = check_inputs(sales, stockout, daily, fit_days)
    p = profiles if profiles is not None else fit_profiles(sales, stockout, daily, meta, fit_days, kappa, basis, chain)
    avail_all = np.ones((n, d), np.float32) if info is not None else None

    def fn(sl, s, hid, y, cf):
        pp = p[sl]
        vis = ~hid
        avail = np.einsum("idh,ih->id", vis.astype(np.float32), pp)
        div = np.maximum(avail, floor)
        obs = observed(s, hid, y)
        est = obs / div
        fill = pp[:, None, :] * ((s * vis).sum(-1) / div)[..., None] if hourly else None
        if avail_all is not None:
            avail_all[sl] = np.where(hid.any(-1), avail, 1.0)
        return finish(y, obs, est, hid, s, fill, hourly)

    out = run_chunked(fn, sales, stockout, daily, fit_days, hourly)
    if info is not None:
        rec = _any_hidden(stockout)
        info.update(avail=avail_all, floor_active=rec & (avail_all < floor), profiles=p)
    return out


def _any_hidden(stockout) -> np.ndarray:
    n = stockout.shape[0]
    out = np.empty(stockout.shape[:2], bool)
    for sl in chunks(n):
        out[sl] = np.asarray(stockout[sl]).any(-1)
    return out


def forecast_ratio(train, meta: pd.DataFrame, *, diagnostics=None) -> tuple[np.ndarray, np.ndarray]:
    """Freeze the profile at the first forecast origin. Transform each day using its own observations."""
    stop = min(TRAIN_ORIGINS) + 1
    if train.daily.shape[1] < stop:
        raise ValueError(f"Ratio calibration requires {stop} days")
    profiles = fit_profiles(
        train.sales[:, :stop], train.stockout[:, :stop], train.daily[:, :stop], meta, train.present[:, :stop]
    )
    daily = recover_ratio(train.sales, train.stockout, train.daily, meta, train.present, profiles=profiles)
    if diagnostics is not None:
        diagnostics["n_clipped"] = int((daily < train.daily).sum())
    np.maximum(daily, train.daily, out=daily)
    if not (np.isfinite(profiles).all() and np.isfinite(daily[train.present]).all()):
        raise ValueError("Non-finite ratio profile or recovered demand")
    return profiles, daily
