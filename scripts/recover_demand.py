"""Write recovered daily train demand for every series of A and B."""

from __future__ import annotations

import json
import sys
import time

import numpy as np

from freshflow.contracts import CANONICAL_ESTIMATOR, DATASETS, RESULTS_DIR, recovered_path
from freshflow.data import load
from freshflow.recover import ESTIMATORS
from freshflow.recover.ratio import forecast_ratio


def write(ds_name: str, est: str) -> dict:
    ds = load(ds_name)
    tr = ds.train
    t0 = time.time()
    diagnostics = {}
    if est == "ratio":
        profiles, rec = forecast_ratio(tr, ds.meta, diagnostics=diagnostics)
        est = CANONICAL_ESTIMATOR
    else:
        rec = ESTIMATORS[est](tr.sales, tr.stockout, tr.daily, ds.meta, tr.present)
    secs = time.time() - t0
    daily = np.asarray(tr.daily, np.float32)
    cens = np.zeros(daily.shape, bool)
    for a in range(0, len(daily), 5000):
        cens[a : a + 5000] = np.asarray(tr.stockout[a : a + 5000]).any(-1)
    n_clipped = diagnostics.get("n_clipped")
    if n_clipped is None:
        n_clipped = int((rec < daily).sum())
    out = np.maximum(rec, daily).astype(np.float32)
    assert out.shape == (ds.n, 90) and np.isfinite(out).all()
    assert (out[~cens] == daily[~cens]).all()
    path = recovered_path(ds_name, est)
    path.parent.mkdir(parents=True, exist_ok=True)
    if est == CANONICAL_ESTIMATOR:
        np.save(path.with_suffix(".profiles.npy"), profiles)
    np.save(path, out)
    r = dict(
        dataset=ds_name,
        estimator=est,
        path=str(path),
        n_series=int(ds.n),
        wall_time_s=round(secs, 2),
        censored_days=int(cens.sum()),
        clip_at_recorded_share=float(n_clipped / max(cens.sum(), 1)),
        mean_ratio_recovered_to_recorded_on_censored=float(out[cens].sum() / max(daily[cens].sum(), 1e-9)),
    )
    print(r, flush=True)
    return r


if __name__ == "__main__":
    ests = sys.argv[1:] or ["ratio", "knn", "hour_mean"]
    out_dir = RESULTS_DIR / "t2_recovery"
    out_dir.mkdir(parents=True, exist_ok=True)
    for est in ests:
        rows = [write(d, est) for d in DATASETS]
        (out_dir / f"write_{rows[0]['estimator']}.json").write_text(json.dumps(rows, indent=1))
