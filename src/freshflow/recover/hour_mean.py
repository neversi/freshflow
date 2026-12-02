"""Hour-mean recovery: fill each hidden hour with the series' mean sale at that hour."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .common import finish, observed, run_chunked
from .ratio import clean_hour_sums


def recover_hour_mean(
    sales, stockout, daily, meta: pd.DataFrame, fit_days, *, hourly: bool = False, info: dict | None = None
):
    tot, nd = clean_hour_sums(sales, stockout, daily, fit_days)
    mean_h = np.divide(tot, nd[:, None], out=np.zeros_like(tot), where=nd[:, None] > 0).astype(np.float32)
    if info is not None:
        info["no_clean"] = int((nd == 0).sum())

    def fn(sl, s, hid, y, cf):
        m = np.broadcast_to(mean_h[sl][:, None, :], s.shape)
        obs = observed(s, hid, y)
        est = obs + (m * hid).sum(-1)
        return finish(y, obs, est, hid, s, m, hourly)

    return run_chunked(fn, sales, stockout, daily, fit_days, hourly)
