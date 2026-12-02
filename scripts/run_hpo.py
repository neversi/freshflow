#!/usr/bin/env python3
"""Run or resume one hyper-parameter study, or a complexity sweep."""

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import optuna  # noqa: E402

from freshflow import hpo  # noqa: E402
from freshflow.contracts import RESULTS_DIR  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, choices=["LightGBM", "GRU", "Transformer", "Mamba"])
p.add_argument("--ds", required=True, choices=["A", "B"])
p.add_argument("--variant", required=True, choices=["raw", "masked", "recovered"])
p.add_argument("--sampler", default="tpe", choices=["tpe", "random", "grid"])
p.add_argument("--trials", type=int, default=30)
p.add_argument("--device", default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--smoke", type=int, default=None, help="use only the first N series (plumbing check)")
p.add_argument("--threads", type=int, default=6, help="LightGBM threads")
p.add_argument("--sweep", default=None, help="hyper-parameter name for a complexity sweep")
p.add_argument("--values", nargs="*", type=float, default=None)
p.add_argument("--base", default=None, help="best.json whose configuration the sweep starts from")
p.add_argument("--out", default=None)
a = p.parse_args()

optuna.logging.set_verbosity(optuna.logging.WARNING)
t0 = time.time()
if a.sweep:
    best = json.loads(Path(a.base).read_text())
    base = dict(best["config"]["params"], num_threads=a.threads) if a.model == "LightGBM" else best["config"]
    values = [int(v) if float(v).is_integer() else v for v in a.values]
    out = Path(a.out or RESULTS_DIR / "hpo" / f"sweep_{a.ds}_{a.model}_{a.variant}_{a.sweep}")
    df = hpo.run_sweep(a.model, a.ds, a.variant, a.sweep, values, base, out, device=a.device, seed=a.seed)
    print(df.to_string(index=False))
else:
    out = Path(a.out or RESULTS_DIR / "hpo" / f"{a.ds}_{a.model}_{a.variant}_{a.sampler}")
    over = {"num_threads": a.threads} if a.model == "LightGBM" else None
    study = hpo.run_study(
        a.model,
        a.ds,
        a.variant,
        a.sampler,
        a.trials,
        out,
        device=a.device,
        seed=a.seed,
        smoke=a.smoke,
        lgbm_overrides=over,
    )
    states = {}
    for t in study.trials:
        states[t.state.name] = states.get(t.state.name, 0) + 1
    print(f"{out.name}: {states}  best {study.best_value:.5f}  params {study.best_params}")
print(f"wall {time.time() - t0:.0f}s  -> {out}")
