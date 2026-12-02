#!/usr/bin/env python3
"""Cut a small sample of FreshRetailNet-50K in the original Parquet format."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from freshflow.contracts import D_TRAIN, DATA_DIR, SEED  # noqa: E402
from freshflow.data import SOURCES  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--out", type=Path, default=REPO / "data" / "sample")
    p.add_argument("--n-series", type=int, default=50)
    a = p.parse_args()
    src = SOURCES["A"]
    train = pq.read_table(a.data_dir / src["train"])
    test = pq.read_table(a.data_dir / src["test"])
    in_window = pc.and_(pc.greater_equal(train["dt"], src["train_start"]), pc.less_equal(train["dt"], src["train_end"]))
    keys = train.filter(in_window).select(["store_id", "product_id"]).to_pandas()
    counts = keys.value_counts()
    test_keys = set(map(tuple, test.select(["store_id", "product_id"]).to_pandas().to_numpy()))
    eligible = [k for k, n in counts.items() if n == D_TRAIN and k in test_keys]
    rng = np.random.default_rng(SEED)
    chosen = [eligible[i] for i in sorted(rng.choice(len(eligible), size=a.n_series, replace=False))]
    code = lambda t: t["store_id"].to_numpy() * 100_000 + t["product_id"].to_numpy()  # noqa: E731
    wanted = np.array([s * 100_000 + q for s, q in chosen])
    a.out.mkdir(parents=True, exist_ok=True)
    for table, name in ((train, src["train"]), (test, src["test"])):
        part = table.filter(np.isin(code(table), wanted))
        pq.write_table(part, a.out / name, compression="zstd")
        print(f"{name}: {part.num_rows} rows, {a.n_series} series")


if __name__ == "__main__":
    main()
