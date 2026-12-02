"""kNN recovery over similar clean days of the same series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import finish, observed, run_chunked

K = 10
SCALE = "none"
C_FRAC = 0.25
KNN_CHUNK = 400


def recover_knn(
    sales,
    stockout,
    daily,
    meta: pd.DataFrame,
    fit_days,
    *,
    hourly: bool = False,
    k: int = K,
    scale: str = SCALE,
    c_frac: float = C_FRAC,
    info: dict | None = None,
):
    no_clean = [0]

    def fn(sl, s, hid, y, cf):
        b, d, _ = s.shape
        vis = (~hid).astype(np.float32)
        hidf = hid.astype(np.float32)
        st = s.transpose(0, 2, 1)
        d2 = vis @ (s * s).transpose(0, 2, 1) - 2 * ((vis * s) @ st) + (vis * s * s).sum(-1)[..., None]
        np.maximum(d2, 0, out=d2)
        t = np.arange(d)
        d2 += 1e-7 * np.abs(t[:, None] - t[None, :])[None].astype(np.float32)
        d2[np.broadcast_to(~cf[:, None, :], d2.shape)] = np.inf
        kk = min(k, d)
        idx = np.argpartition(d2, kk - 1, axis=2)[:, :, :kk] if kk < d else np.broadcast_to(t, d2.shape)
        valid = np.isfinite(np.take_along_axis(d2, idx, 2)).astype(np.float32)
        nv = valid.sum(-1)
        nvs = np.maximum(nv, 1)
        hsum = np.take_along_axis(hidf @ st, idx, 2)
        vsum = np.take_along_axis(vis @ st, idx, 2)
        hbar = (hsum * valid).sum(-1) / nvs
        vbar = (vsum * valid).sum(-1) / nvs
        vt = (vis * s).sum(-1)
        if scale == "ratio":
            ncf = cf.sum(1)
            mw = (s.sum(-1) * cf).sum(1) / np.maximum(ncf, 1)
            c = (c_frac * mw)[:, None] + 1e-6
            sc = (vt + c) / (vbar + c)
        elif scale == "none":
            sc = np.ones_like(vt)
        else:
            raise ValueError(scale)
        obs = observed(s, hid, y)
        has = nv > 0
        est = np.where(has, obs + hbar * sc, obs)
        no_clean[0] += int((cf.sum(1) == 0).sum())
        fill = None
        if hourly:
            nb = np.take_along_axis(s[:, None, :, :], idx[..., None], 2)
            fill = (nb * valid[..., None]).sum(2) / nvs[..., None] * (sc * has)[..., None]
        return finish(y, obs, est, hid, s, fill, hourly)

    out = run_chunked(fn, sales, stockout, daily, fit_days, hourly, size=KNN_CHUNK)
    if info is not None:
        info["no_clean"] = no_clean[0]
    return out
