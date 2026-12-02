#!/usr/bin/env python3
"""Paired store-bootstrap tests of WAPE differences on the test week."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

MODELS = ("LightGBM", "GRU", "Transformer", "Mamba")


def significant(lo: float, hi: float) -> bool:
    """The interval excludes zero."""
    return bool(lo > 0 or hi < 0)


def seed_mean(cell: Path) -> pd.DataFrame | None:
    files = sorted(cell.glob("seed*/predictions.parquet"))
    if not files:
        return None
    frames = [pd.read_parquet(f).sort_values(["series_idx", "h"]).reset_index(drop=True) for f in files]
    out = frames[0][["series_idx", "h"]].copy()
    out["yhat"] = np.mean([f["yhat"].to_numpy() for f in frames], 0)
    return out


def main() -> None:
    from freshflow.contracts import RESULTS_DIR
    from freshflow.metrics import score_diff

    F = RESULTS_DIR / "final"
    rows = []

    def add(name, ds, a, b):
        if a is None or b is None:
            return
        d = score_diff(a, b, ds)["segments"]["overall"]
        rows.append(
            dict(
                dataset=ds,
                comparison=name,
                diff=100 * d["wape_pub"],
                lo=100 * d["wape_pub_lo"],
                hi=100 * d["wape_pub_hi"],
                significant=significant(d["wape_pub_lo"], d["wape_pub_hi"]),
            )
        )

    for ds in "AB":
        for m in MODELS:
            raw = seed_mean(F / f"{ds}_{m}_raw")
            add(f"{m}: masked - raw", ds, raw, seed_mean(F / f"{ds}_{m}_masked"))
            add(f"{m}: recovered - raw", ds, raw, seed_mean(F / f"{ds}_{m}_recovered"))
        pipe = F / f"pipeline_{ds}_test.parquet"
        single = F / f"best_single_{ds}_test.parquet"
        if pipe.exists() and single.exists():
            add("pipeline - best tuned single", ds, pd.read_parquet(single), pd.read_parquet(pipe))
        ob = F / f"old_best_{ds}_test.parquet"
        if pipe.exists() and ob.exists():
            add(
                "pipeline - untuned best (old configuration, chosen on validation)",
                ds,
                pd.read_parquet(ob),
                pd.read_parquet(pipe),
            )
    out = pd.DataFrame(rows)
    out.to_csv(F / "paired_tests.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
