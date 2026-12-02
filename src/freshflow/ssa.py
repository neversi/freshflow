"""SSA baseline from the dataset publisher, re-implemented on the FreshFlow caches."""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from .contracts import COV_COLS, D_TRAIN, SEED, exp_dir, run_name
from .data import load

HOLIDAY_OVERRIDE = ("2024-05-02", "2024-05-03", "2024-05-04")
HOLIDAY_LABEL = 5
CHUNK = 5_000


def _calendar(dates: list[str], holiday: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """holiday [N, T] -> (holiday after override, dow [N, T]) with the publisher's recoding."""
    dt = pd.to_datetime(pd.Series(dates))
    hol = holiday.copy()
    hol[:, dt.dt.strftime("%Y-%m-%d").isin(HOLIDAY_OVERRIDE).to_numpy()] = 0
    dow = np.broadcast_to(dt.dt.day_of_week.to_numpy()[None, :], hol.shape).copy()
    dow[hol == 1] = HOLIDAY_LABEL
    dow[(hol == 0) & np.isin(dow, [5, 6])] = 0
    return hol, dow


def ssa_predict(
    target: np.ndarray, disc: np.ndarray, holiday: np.ndarray, precpt: np.ndarray, dates: list[str], chunk: int = CHUNK
) -> np.ndarray:
    """target [N, 90] train series; disc / holiday / precpt [N, 97] over train + test days; dates: 97 strings.
    Returns predictions [N, 7] for the 7 days after the train window.
    """
    n, enc = target.shape
    assert enc == D_TRAIN and disc.shape == (n, len(dates))
    time_idx = (pd.to_datetime(pd.Series(dates)) - pd.to_datetime(dates[0])).dt.days.to_numpy().astype(np.float64)
    _, dow = _calendar(dates, holiday)
    is_precpt = (precpt > 3.5).astype(int)
    tgt = target.astype(np.float64)

    enc_dow = dow[:, :enc]
    index = enc_dow[..., None] == np.arange(6)
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_sale = np.nanmean(np.where(index, tgt[..., None], np.nan), axis=1) + 0.001
            season_ratio = np.nanmedian(mean_sale[..., None] / mean_sale[:, None, :], axis=0)

    out = np.empty((n, len(dates) - enc))
    for s in range(0, n, chunk):
        sl = slice(s, s + chunk)
        x_t = time_idx[None, :enc]
        d_enc, d_dec = disc[sl, :enc].astype(np.float64), disc[sl, enc:].astype(np.float64)
        date_distance = 18 - x_t[:, None, :] / 5
        discount_distance = 1 - np.abs(d_dec[..., None] - d_enc[:, None, :])
        decoder_dow = dow[sl, enc:][..., None]
        encoder_dow = dow[sl, :enc][:, None, :]
        dow_distance = decoder_dow - encoder_dow
        decoder_precpt = is_precpt[sl, enc:][..., None]
        encoder_precpt = is_precpt[sl, :enc][:, None, :]
        precpt_distance = decoder_precpt - encoder_precpt
        date_distance = np.where(
            (decoder_dow == HOLIDAY_LABEL).astype(int) - (encoder_dow == HOLIDAY_LABEL).astype(int) == 0,
            date_distance - 3,
            date_distance,
        )
        date_distance = np.where(
            (decoder_dow != HOLIDAY_LABEL) & (encoder_dow == HOLIDAY_LABEL), date_distance + 3, date_distance
        )
        date_distance = np.where(dow_distance == 0, date_distance - 3, date_distance)
        date_distance = np.where((precpt_distance == 0) & (decoder_precpt == 1), date_distance - 3, date_distance)
        date_distance = np.where(precpt_distance != 0, date_distance + 3, date_distance)
        date_distance = np.clip(date_distance, a_min=1, a_max=18)
        weight = (18 - date_distance) * discount_distance**2
        weight = np.exp(weight) / np.exp(weight).sum(axis=-1, keepdims=True)
        ratio = season_ratio[decoder_dow, encoder_dow]
        out[sl] = ((weight * ratio) @ tgt[sl, :, None])[..., 0]
    return out


def run(ds_name: str, slice_: str = "dev") -> dict:
    """SSA on raw sales for every series of the slice ('dev' or 'full'); writes predictions + run.json, scores."""
    from .metrics import score_run

    t0 = time.time()
    ds = load(ds_name, dev=(slice_ == "dev"))
    tr, te = ds.train, ds.test
    cov = np.concatenate([np.asarray(tr.cov), np.asarray(te.cov)], axis=1)
    ci = {c: i for i, c in enumerate(COV_COLS)}
    disc, hol, prec = cov[..., ci["discount"]], cov[..., ci["holiday_flag"]], cov[..., ci["precpt"]]
    disc = np.where(np.isnan(disc), 1.0, disc)
    hol, prec = np.nan_to_num(hol), np.nan_to_num(prec)
    pred = ssa_predict(np.asarray(tr.daily), disc, hol, prec, ds.train_dates + ds.test_dates)
    n, h = pred.shape
    df = pd.DataFrame(
        {"series_idx": np.repeat(ds.idx, h), "h": np.tile(np.arange(h), n), "yhat": pred.reshape(-1).astype(np.float64)}
    )
    out = exp_dir(run_name(ds_name, "SSA", "raw", slice_))
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "predictions.parquet", index=False)
    info = dict(
        dataset=ds_name,
        model="SSA",
        variant="raw",
        slice=slice_,
        seed=SEED,
        wall_time_s=round(time.time() - t0, 2),
        n_params=0,
        source="Dingdong-Inc/frn-50k-baseline@8af694a demand_forecasting/SSA/ssa_forecasting.py",
        n_series=int(n),
    )
    (out / "run.json").write_text(json.dumps(info, indent=1))
    return score_run(out)


if __name__ == "__main__":
    ds_name = sys.argv[1] if len(sys.argv) > 1 else "A"
    for sl in sys.argv[2:] or ["dev"]:
        o = run(ds_name, sl)["segments"]["overall"]
        print(
            f"SSA raw {ds_name} {sl}: WAPE {100 * o['wape_pub']:.2f}%  WPE {100 * o['wpe_pub']:+.2f}%  "
            f"(pooled {100 * o['wape_pooled']:.2f}% / {100 * o['wpe_pooled']:+.2f}%)",
            flush=True,
        )
