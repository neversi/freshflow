#!/usr/bin/env python3
"""Train the final models with the tuned configurations and save checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from freshflow.contracts import HORIZON, RESULTS_DIR, TEST_ORIGIN, TRAIN_ORIGINS, VAL_ORIGIN  # noqa: E402
from freshflow.data import Dataset, load  # noqa: E402
from freshflow.forecast.features import clean_wape  # noqa: E402
from freshflow.forecast.seq_harness import (  # noqa
    TrainConfig,
    build_data,
    n_params,
    pick_device,
    predict_origin,
    train_model,
)
from freshflow.hpo import INNER_ES, INNER_TRAIN  # noqa: E402

FINAL_MAX_EPOCHS = 60
CONFIG_DIR = REPO / "configs" / "hpo"
CHECKPOINT_DIR = REPO / "checkpoints"
OLD_LGBM_OBJECTIVE = {
    ("A", "raw"): "l2",
    ("A", "masked"): "tweedie",
    ("B", "raw"): "l1",
    ("B", "masked"): "tweedie",
    ("A", "recovered"): "l1",
    ("B", "recovered"): "l1",
}


def resolve_config(model: str, ds_name: str, variant: str, hpo_root=None) -> tuple[dict, str]:
    """(config, source path). LightGBM: {"params"}; sequence models: {"hparams", "train_config"}."""
    hpo_root = Path(hpo_root or CONFIG_DIR)
    v = variant if (model == "LightGBM" or variant != "recovered") else "masked"
    if variant in ("maskloss", "sofeat"):
        v = "masked"
    path = hpo_root / f"{ds_name}_{model}_{v}.json"
    return json.loads(path.read_text())["config"], str(path)


def old_config(model: str, ds_name: str, variant: str) -> dict:
    if model == "LightGBM":
        return {"params": {"objective": OLD_LGBM_OBJECTIVE[(ds_name, variant)]}}
    return {"hparams": {}, "train_config": asdict(TrainConfig())}


def _frame(ds: Dataset, yhat: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        dict(
            series_idx=np.repeat(ds.idx, HORIZON).astype(np.int64),
            h=np.tile(np.arange(HORIZON), ds.n).astype(np.int64),
            yhat=np.asarray(yhat, np.float64).reshape(-1),
        )
    )


def run_cell(
    model: str,
    ds_name: str,
    variant: str,
    seeds,
    out_root,
    config: dict,
    ds: Dataset | None = None,
    device=None,
    tag: str = "",
    source: str = "",
    threads: int = 6,
    log=print,
    checkpoint_dir: Path | None = None,
) -> Path:
    """Fit one (dataset, model, variant) cell for every seed; write forecasts and run metadata."""
    out = Path(out_root) / f"{ds_name}_{model}_{variant}{'_' + tag if tag else ''}"
    ds = ds if ds is not None else load(ds_name, dev=(tag != "full"))
    proto = dict(
        tuning=dict(train=[INNER_TRAIN[0], INNER_TRAIN[-1]], es_origin=INNER_ES, scored_origin=VAL_ORIGIN),
        final=dict(train=[TRAIN_ORIGINS[0], TRAIN_ORIGINS[-1]], es_origin=VAL_ORIGIN, predicted=TEST_ORIGIN),
    )
    data = None if model == "LightGBM" else build_data(ds, variant, pick_device(device))
    for seed in seeds:
        d = out / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        meta = dict(
            dataset=ds_name,
            model=model,
            variant=variant,
            tag=tag,
            seed=seed,
            n_series=int(ds.n),
            config=config,
            config_source=source,
            protocol=proto,
        )
        if model == "LightGBM":
            from freshflow.forecast import lgbm

            params = {"num_threads": threads, **config["params"], "seed": seed}
            inner = lgbm.fit_lgbm(ds, variant, params, INNER_TRAIN, INNER_ES, VAL_ORIGIN, log=log)
            val82 = inner.score_pred
            fin = lgbm.fit_lgbm(ds, variant, params, TRAIN_ORIGINS, VAL_ORIGIN, None, log=log)
            test = lgbm.predict_origin(ds, variant, fin.booster, fin.best_iteration, TEST_ORIGIN)
            pd.DataFrame(
                dict(round=np.arange(1, len(fin.train_curve) + 1), train_l1=fin.train_curve, val_l1=fin.val_curve)
            ).to_csv(d / "curves.csv", index=False)
            if checkpoint_dir is not None:
                Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
                fin.booster.save_model(
                    str(Path(checkpoint_dir) / f"{out.name}_seed{seed}.txt"), num_iteration=fin.best_iteration
                )
            meta.update(
                best_iteration_tuning=inner.best_iteration,
                best_iteration=fin.best_iteration,
                n_leaves_total=lgbm.n_leaves_upto(fin.booster, fin.best_iteration),
            )
        else:
            hp = dict(config.get("hparams", {}))
            cfg = replace(TrainConfig(**config.get("train_config", {})), seed=seed)
            cfg_final = replace(cfg, max_epochs=max(cfg.max_epochs, FINAL_MAX_EPOCHS))
            m_in, h_in, i_in = train_model(
                data, model, hp, cfg_final, log=lambda s: None, train_origins=INNER_TRAIN, val_origin=INNER_ES
            )
            val82 = predict_origin(m_in, data, VAL_ORIGIN)
            m, hist, info = train_model(data, model, hp, cfg_final, log=log)
            test = predict_origin(m, data, TEST_ORIGIN)
            if checkpoint_dir is not None:
                import torch

                Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
                stem = Path(checkpoint_dir) / f"{out.name}_seed{seed}"
                torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, stem.with_suffix(".pt"))
                stem.with_suffix(".json").write_text(
                    json.dumps(dict(model=model, hparams=hp, train_config=asdict(cfg_final)), indent=1)
                )
            hist.to_csv(d / "history.csv", index=False)
            h_in.to_csv(d / "history_tuning.csv", index=False)
            meta.update(
                train_config=asdict(cfg_final),
                n_params=n_params(m),
                best_epoch=info["best_epoch"],
                epochs=info["epochs"],
                best_epoch_tuning=i_in["best_epoch"],
                device=str(data.y.device),
            )
        _frame(ds, val82).to_parquet(d / "val82.parquet", index=False)
        _frame(ds, test).to_parquet(d / "predictions.parquet", index=False)
        meta.update(val82_clean_wape=clean_wape(ds, val82, VAL_ORIGIN), wall_time_s=round(time.time() - t0, 1))
        (d / "run.json").write_text(json.dumps(meta, indent=1, default=float))
        log(f"{out.name} seed {seed}: val82 WAPE {meta['val82_clean_wape']:.4f}  {meta['wall_time_s']}s")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["LightGBM", "GRU", "Transformer", "Mamba"])
    p.add_argument("--ds", required=True, choices=["A", "B"])
    p.add_argument("--variant", required=True, choices=["raw", "masked", "recovered", "maskloss", "sofeat"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--no-checkpoint", action="store_true", help="do not save model weights")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--old", action="store_true", help="pre-tuning configuration")
    g.add_argument("--full", action="store_true", help="all series (LightGBM)")
    a = p.parse_args()
    if a.old:
        cfg, src, tag = old_config(a.model, a.ds, a.variant), "pre-tuning defaults", "old"
    else:
        cfg, src = resolve_config(a.model, a.ds, a.variant)
        tag = "full" if a.full else ""
    run_cell(
        a.model,
        a.ds,
        a.variant,
        a.seeds,
        RESULTS_DIR / "final",
        cfg,
        device=a.device,
        tag=tag,
        source=src,
        threads=a.threads,
        checkpoint_dir=None if a.no_checkpoint else CHECKPOINT_DIR,
    )


if __name__ == "__main__":
    main()
