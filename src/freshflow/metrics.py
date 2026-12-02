"""Official scoring: WAPE and WPE with store-bootstrap intervals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import D_TEST, PRED_COLS, RESULTS_DIR, RUN_KEYS
from .data import load

N_BOOT = 1000
BOOT_SEED = 0
METRICS = ("wape_pub", "wpe_pub", "wape_pooled", "wpe_pooled")
SCORE_VERSION = 1


def _from_sums(abs_e: np.ndarray, e: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-date sums [..., n_dates] -> the four metrics [...]. A date with sum y <= 0 is left out of the mean."""
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = y > 0
        wape_t = np.where(ok, abs_e / np.where(ok, y, 1), np.nan)
        wpe_t = np.where(ok, e / np.where(ok, y, 1), np.nan)
        ys = y.sum(-1)
        pooled_ok = ys > 0
        return dict(
            wape_pub=np.nanmean(wape_t, -1) if wape_t.size else np.nan,
            wpe_pub=np.nanmean(wpe_t, -1) if wpe_t.size else np.nan,
            wape_pooled=np.where(pooled_ok, abs_e.sum(-1) / np.where(pooled_ok, ys, 1), np.nan),
            wpe_pooled=np.where(pooled_ok, e.sum(-1) / np.where(pooled_ok, ys, 1), np.nan),
        )


def wape_wpe(y, yhat, date_idx) -> dict[str, float]:
    """WAPE and WPE under both protocols for already-filtered (scored) rows."""
    y, yhat = np.asarray(y, np.float64), np.asarray(yhat, np.float64)
    _, d = np.unique(np.asarray(date_idx), return_inverse=True)
    nd = d.max() + 1 if len(d) else 0
    e = yhat - y
    s = [np.bincount(d, w, minlength=nd) for w in (np.abs(e), e, y)]
    return {k: float(v) for k, v in _from_sums(*s).items()}


def _segments(meta: pd.DataFrame) -> dict[str, np.ndarray]:
    psd, dec = meta["psd"].to_numpy(), meta["vol_decile"].to_numpy()
    seg = {"overall": np.ones(len(meta), bool), "psd<1": psd < 1, "psd>=1": psd >= 1}
    for k in range(10):
        seg[f"decile_{k}"] = dec == k
    return seg


def _store_counts(stores: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> np.ndarray:
    """[n_boot, n_stores] multiplicity of each (sorted unique) store per replicate."""
    rng = np.random.default_rng(seed)
    n = len(stores)
    draws = rng.integers(0, n, size=(n_boot, n))
    return np.stack([np.bincount(r, minlength=n) for r in draws]).astype(np.float64)


def _prepare(pred: pd.DataFrame, ds_name: str):
    """Align predictions to the dataset; returns (meta, yhat[N,7], y[N,7], scored[N,7])."""
    missing = set(PRED_COLS) - set(pred.columns)
    if missing:
        raise ValueError(f"predictions lack columns {missing}")
    ds = load(ds_name)
    sidx = np.sort(pred["series_idx"].unique()).astype(np.int64)
    if sidx.min() < 0 or sidx.max() >= ds.n:
        raise ValueError("series_idx out of range for dataset " + ds_name)
    if pred.duplicated(["series_idx", "h"]).any():
        raise ValueError("duplicate (series_idx, h) rows in predictions")
    row = np.searchsorted(sidx, pred["series_idx"].to_numpy())
    h = pred["h"].to_numpy().astype(np.int64)
    if h.min() < 0 or h.max() >= D_TEST:
        raise ValueError("h must be in 0..6")
    yhat = np.full((len(sidx), D_TEST), np.nan)
    yhat[row, h] = pred["yhat"].to_numpy(np.float64)
    meta = ds.meta.iloc[sidx].reset_index(drop=True)
    y = np.asarray(ds.test.daily[sidx], np.float64)
    scored = ds.clean_test()[sidx]
    bad = scored & ~np.isfinite(yhat)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} scored rows have no finite prediction (missing or NaN yhat)")
    return meta, yhat, y, scored


def _score_arrays(meta, yhat, y, scored, counts=None, n_boot=N_BOOT, seed=BOOT_SEED) -> dict:
    stores, store_row = np.unique(meta["store_id"].to_numpy(), return_inverse=True)
    if counts is None:
        counts = _store_counts(stores, n_boot, seed)
    e = np.where(scored, yhat - y, 0.0)
    yy = np.where(scored, y, 0.0)
    out = {}
    for name, seg in _segments(meta).items():
        m = seg[:, None] & scored
        sums = []
        for w in (np.abs(e), e, yy):
            w = np.where(m, w, 0.0)
            sd = np.zeros((len(stores), D_TEST))
            np.add.at(sd, store_row, w)
            sums.append(sd)
        point = _from_sums(*(s.sum(0) for s in sums))
        boot = _from_sums(*(counts @ s for s in sums))
        r = {"n_series": int(seg.sum()), "n_rows": int(m.sum())}
        for k in METRICS:
            r[k] = float(point[k])
            r[k + "_lo"], r[k + "_hi"] = (float(v) for v in np.nanpercentile(boot[k], [2.5, 97.5]))
        out[name] = r
    return out


def score(pred: pd.DataFrame, ds_name: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Score a prediction frame [series_idx, h, yhat] on dataset `ds_name` ("A" or "B")."""
    meta, yhat, y, scored = _prepare(pred, ds_name)
    segs = _score_arrays(meta, yhat, y, scored, n_boot=n_boot, seed=seed)
    return dict(
        dataset=ds_name,
        n_series=int(len(meta)),
        n_stores=int(meta["store_id"].nunique()),
        n_rows_scored=int(scored.sum()),
        n_boot=n_boot,
        boot_seed=seed,
        score_version=SCORE_VERSION,
        segments=segs,
    )


def score_diff(
    pred_a: pd.DataFrame, pred_b: pd.DataFrame, ds_name: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED
) -> dict:
    """Paired comparison: metric(b) - metric(a) per segment, with a store-bootstrap 95% interval."""
    ma, ya_hat, y, scored = _prepare(pred_a, ds_name)
    mb, yb_hat, _, _ = _prepare(pred_b, ds_name)
    if not np.array_equal(ma["series_idx"].to_numpy(), mb["series_idx"].to_numpy()):
        raise ValueError("score_diff needs both predictions on the same series")
    stores = np.unique(ma["store_id"].to_numpy())
    counts = _store_counts(stores, n_boot, seed)
    stores, store_row = np.unique(ma["store_id"].to_numpy(), return_inverse=True)
    out = {}
    for name, seg in _segments(ma).items():
        m = seg[:, None] & scored
        vals = []
        for yhat in (ya_hat, yb_hat):
            e = np.where(m, yhat - y, 0.0)
            sums = []
            for w in (np.abs(e), e, np.where(m, y, 0.0)):
                sd = np.zeros((len(stores), D_TEST))
                np.add.at(sd, store_row, w)
                sums.append(sd)
            vals.append((_from_sums(*(s.sum(0) for s in sums)), _from_sums(*(counts @ s for s in sums))))
        r = {"n_rows": int(m.sum())}
        for k in METRICS:
            r[k] = float(vals[1][0][k] - vals[0][0][k])
            d = vals[1][1][k] - vals[0][1][k]
            r[k + "_lo"], r[k + "_hi"] = (float(v) for v in np.nanpercentile(d, [2.5, 97.5]))
        out[name] = r
    return dict(dataset=ds_name, n_boot=n_boot, boot_seed=seed, segments=out)


def score_run(exp_dir: str | Path) -> dict:
    """Read <exp_dir>/predictions.parquet + run.json, write <exp_dir>/metrics.json, return it."""
    exp_dir = Path(exp_dir)
    run = json.loads((exp_dir / "run.json").read_text())
    missing = [k for k in RUN_KEYS if k not in run]
    if missing:
        raise ValueError(f"{exp_dir}/run.json lacks keys {missing}")
    pred = pd.read_parquet(exp_dir / "predictions.parquet", columns=list(PRED_COLS))
    res = score(pred, run["dataset"])
    res = {"run": {k: run[k] for k in RUN_KEYS}, "exp": exp_dir.name, **res}
    (exp_dir / "metrics.json").write_text(json.dumps(res, indent=1))
    return res


def collect(results_dir: str | Path = RESULTS_DIR) -> pd.DataFrame:
    """Rebuild results/summary.csv from every results/*/metrics.json written by score_run."""
    results_dir = Path(results_dir)
    rows = []
    for f in sorted(results_dir.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        if "segments" not in m or "run" not in m:
            continue
        run = m["run"]
        for seg, v in m["segments"].items():
            rows.append(
                dict(
                    dataset=run["dataset"],
                    model=run["model"],
                    variant=run["variant"],
                    slice=run["slice"],
                    segment=seg,
                    exp=m["exp"],
                    **v,
                )
            )
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["dataset", "model", "variant", "slice", "segment"]).reset_index(drop=True)
    df.to_csv(results_dir / "summary.csv", index=False)
    return df


def _main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("score", "collect"):
        print(__doc__)
        sys.exit(2)
    if argv[0] == "score":
        for d in argv[1:]:
            o = score_run(d)["segments"]["overall"]
            print(
                f"{d}: WAPE {100 * o['wape_pub']:.2f}% [{100 * o['wape_pub_lo']:.2f}, {100 * o['wape_pub_hi']:.2f}]"
                f"  WPE {100 * o['wpe_pub']:+.2f}%  (publisher protocol; rows {o['n_rows']})",
                flush=True,
            )
    else:
        df = collect()
        print(f"summary.csv: {len(df)} rows from {df['exp'].nunique() if len(df) else 0} runs")


if __name__ == "__main__":
    _main(sys.argv[1:])
