#!/usr/bin/env python3
"""Rolling backtest: does the ranking of training variants hold on earlier weeks?"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

VARIANTS = ("raw", "masked", "recovered")


def protocol(score_origin: int) -> dict:
    """Train origins 27..s-14, early stop on s-7, score s (no target day of training reaches the early-stopping week)."""
    return dict(
        train_origins=tuple(range(27, score_origin - 13)), es_origin=score_origin - 7, score_origin=score_origin
    )


def per_date_wape(yhat: np.ndarray, y: np.ndarray, clean: np.ndarray) -> float:
    """[N, 7] arrays: WAPE per target date over clean rows, then the mean over dates (the publisher's protocol)."""
    out = []
    for d in range(y.shape[1]):
        m = clean[:, d]
        if m.any() and y[m, d].sum() > 0:
            out.append(np.abs(yhat[m, d] - y[m, d]).sum() / y[m, d].sum())
    return float(np.mean(out))


def per_date_wpe(yhat: np.ndarray, y: np.ndarray, clean: np.ndarray) -> float:
    out = []
    for d in range(y.shape[1]):
        m = clean[:, d]
        if m.any() and y[m, d].sum() > 0:
            out.append((yhat[m, d] - y[m, d]).sum() / y[m, d].sum())
    return float(np.mean(out))


def main() -> None:
    from freshflow.contracts import HORIZON, RESULTS_DIR
    from freshflow.data import load
    from freshflow.forecast.features import target_censored, targets

    sys.path.insert(0, str(REPO / "scripts"))
    from run_final import resolve_config

    a = argparse.ArgumentParser()
    a.add_argument("--models", nargs="+", default=["LightGBM"])
    a.add_argument("--origins", nargs="+", type=int, default=[68, 75])
    a.add_argument("--seeds", nargs="+", type=int, default=[0])
    a.add_argument("--variants", nargs="+", default=list(VARIANTS))
    a.add_argument("--device", default=None)
    a.add_argument("--threads", type=int, default=6)
    args = a.parse_args()
    out = RESULTS_DIR / "backtest"
    out.mkdir(parents=True, exist_ok=True)
    for ds_name in ("A", "B"):
        ds = load(ds_name, dev=True)
        for model in args.models:
            for variant in args.variants:
                cfg, _ = resolve_config(model, ds_name, variant)
                data = None
                if model != "LightGBM":
                    from freshflow.forecast.seq_harness import build_data, pick_device

                    data = build_data(ds, variant, pick_device(args.device))
                for o in args.origins:
                    p = protocol(o)
                    for seed in args.seeds:
                        f = out / f"{ds_name}_{model}_{variant}_o{o}_seed{seed}.parquet"
                        if f.exists():
                            continue
                        if model == "LightGBM":
                            from freshflow.forecast import lgbm

                            params = {**cfg["params"], "num_threads": args.threads, "seed": seed}
                            fit = lgbm.fit_lgbm(
                                ds, variant, params, p["train_origins"], p["es_origin"], o, log=lambda s: None
                            )
                            yhat = fit.score_pred
                        else:
                            from dataclasses import replace

                            from freshflow.forecast.seq_harness import TrainConfig, predict_origin, train_model

                            tc = replace(TrainConfig(**cfg.get("train_config", {})), seed=seed)
                            tc = replace(tc, max_epochs=max(tc.max_epochs, 60))
                            m, _, _ = train_model(
                                data,
                                model,
                                dict(cfg.get("hparams", {})),
                                tc,
                                log=lambda s: None,
                                train_origins=p["train_origins"],
                                val_origin=p["es_origin"],
                            )
                            yhat = predict_origin(m, data, o)
                        pd.DataFrame(
                            dict(
                                series_idx=np.repeat(ds.idx, HORIZON),
                                h=np.tile(np.arange(HORIZON), ds.n),
                                yhat=np.asarray(yhat).reshape(-1),
                            )
                        ).to_parquet(f, index=False)
                        print(f"{f.name} done", flush=True)
    rows = []
    for ds_name in ("A", "B"):
        ds = load(ds_name, dev=True)
        for f in sorted(out.glob(f"{ds_name}_*_o*_seed*.parquet")):
            _, model, variant, o, _ = f.stem.split("_")
            rows.append(dict(dataset=ds_name, model=model, variant=variant, origin=int(o[1:]), file=f))
        df = pd.DataFrame(rows)
    res = []
    for (ds_name, model, variant, o), g in df.groupby(["dataset", "model", "variant", "origin"]):
        ds = load(ds_name, dev=True)
        y = targets(ds.train.daily, o).reshape(ds.n, HORIZON).astype(np.float64)
        clean = ~target_censored(ds.train.stockout, o).reshape(ds.n, HORIZON)
        preds = [
            pd.read_parquet(f).sort_values(["series_idx", "h"])["yhat"].to_numpy().reshape(ds.n, HORIZON)
            for f in g.file
        ]
        yhat = np.mean(preds, 0)
        res.append(
            dict(
                dataset=ds_name,
                model=model,
                variant=variant,
                origin=o,
                n_seeds=len(preds),
                wape=100 * per_date_wape(yhat, y, clean),
                wpe=100 * per_date_wpe(yhat, y, clean),
            )
        )
    r = pd.DataFrame(res)
    r.to_csv(out / "backtest.csv", index=False)
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
