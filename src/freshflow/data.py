"""Data layer: Parquet to fixed-layout NumPy caches, and dev panels."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq

from .contracts import (
    CACHE_DIR,
    CANONICAL_ESTIMATOR,
    COV_COLS,
    D_TEST,
    D_TRAIN,
    DATA_DIR,
    DEV_SEED,
    DEV_SIZE,
    H0,
    H1,
    ID_COLS,
    N_HOURS,
    TRAIN_ORIGINS,
)

SOURCES = {
    "A": dict(
        train="frn50k_train.parquet",
        test="frn50k_eval.parquet",
        train_start="2024-03-28",
        train_end="2024-06-25",
        test_start="2024-06-26",
        test_end="2024-07-02",
    ),
    "B": dict(
        train="frnlt_train.parquet",
        test="frnlt_eval.parquet",
        train_start="2025-04-15",
        train_end="2025-07-13",
        test_start="2025-07-14",
        test_end="2025-07-20",
    ),
}
B_DATE_CUT = "2024-07-02"
SCALAR_COLS = list(ID_COLS) + ["dt", "sale_amount", "stock_hour6_22_cnt"] + list(COV_COLS)


def _list_matrix(col: pa.ChunkedArray, width: int, dtype) -> np.ndarray:
    arr = col.combine_chunks()
    flat = arr.flatten().to_numpy(zero_copy_only=False)
    if len(flat) != len(arr) * width:
        raise ValueError(f"list column is not fixed-width {width}")
    return flat.astype(dtype, copy=False).reshape(len(arr), width)


def _read(path: Path, start: str, end: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    dates = pads.field("dt")
    batches = pads.dataset(path, format="parquet").to_batches(
        columns=[*SCALAR_COLS, "hours_sale", "hours_stock_status"],
        filter=(dates >= start) & (dates <= end),
        batch_size=32_768,
        batch_readahead=1,
        fragment_readahead=1,
        use_threads=False,
    )
    frames, sales, stock = [], [], []
    for batch in batches:
        tbl = pa.Table.from_batches([batch])
        frames.append(tbl.select(SCALAR_COLS).to_pandas())
        sales.append(_list_matrix(tbl.column("hours_sale"), 24, np.float32)[:, H0:H1].copy())
        stock.append(_list_matrix(tbl.column("hours_stock_status"), 24, np.int8)[:, H0:H1].astype(bool))
    return pd.concat(frames, ignore_index=True), np.concatenate(sales), np.concatenate(stock)


def _dates(start: str, end: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="D")]


def dev_panel(volume: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Stratified panel on a caller-specified observation period."""
    decile = pd.qcut(volume.rank(method="first"), 10, labels=False).to_numpy(dtype=np.int8)
    rng = np.random.default_rng(DEV_SEED)
    in_dev = np.zeros(len(volume), bool)
    for d in range(10):
        members = np.flatnonzero(decile == d)
        in_dev[rng.choice(members, size=min(DEV_SIZE // 10, len(members)), replace=False)] = True
    return decile, in_dev


def build(ds: str) -> Path:
    src = SOURCES[ds]
    out = CACHE_DIR / ds
    out.mkdir(parents=True, exist_ok=True)
    tr_dates, te_dates = _dates(src["train_start"], src["train_end"]), _dates(src["test_start"], src["test_end"])
    assert len(tr_dates) == D_TRAIN and len(te_dates) == D_TEST
    if ds == "B":
        assert src["train_start"] > B_DATE_CUT

    df, sales, stock = _read(DATA_DIR / src["train"], src["train_start"], src["train_end"])
    tdf, tsales, tstock = _read(DATA_DIR / src["test"], src["test_start"], src["test_end"])
    n_days = df.groupby(["store_id", "product_id"])["dt"].transform("size").to_numpy()
    in_test = pd.MultiIndex.from_frame(df[["store_id", "product_id"]]).isin(
        pd.MultiIndex.from_frame(tdf[["store_id", "product_id"]])
    )
    keep = (n_days == D_TRAIN) & in_test
    df, sales, stock = df[keep].reset_index(drop=True), sales[keep], stock[keep]
    order = np.lexsort((df["dt"].to_numpy(), df["product_id"].to_numpy(), df["store_id"].to_numpy()))
    df, sales, stock = df.iloc[order].reset_index(drop=True), sales[order], stock[order]
    n = len(df) // D_TRAIN
    assert n * D_TRAIN == len(df)
    assert (df["dt"].to_numpy().reshape(n, D_TRAIN) == np.array(tr_dates)).all(), "date grid broken"
    flags_ok = (stock.sum(1) == df["stock_hour6_22_cnt"].to_numpy()).all()
    assert flags_ok, "hourly flags do not sum to stock_hour6_22_cnt"

    meta = df.iloc[::D_TRAIN][list(ID_COLS)].reset_index(drop=True)
    meta.insert(0, "series_idx", np.arange(n))
    daily = df["sale_amount"].to_numpy(np.float32).reshape(n, D_TRAIN)
    cov = df[list(COV_COLS)].to_numpy(np.float32).reshape(n, D_TRAIN, len(COV_COLS))
    np.save(out / "train_sales.npy", sales.reshape(n, D_TRAIN, N_HOURS))
    np.save(out / "train_stockout.npy", stock.reshape(n, D_TRAIN, N_HOURS))
    np.save(out / "train_daily.npy", daily)
    np.save(out / "train_cov.npy", cov)

    key = meta.set_index(["store_id", "product_id"])["series_idx"]
    idx = key.reindex(pd.MultiIndex.from_frame(tdf[["store_id", "product_id"]])).to_numpy()
    day = pd.Index(te_dates).get_indexer(tdf["dt"])
    ok = ~np.isnan(idx) & (day >= 0)
    idx, day = idx[ok].astype(np.int64), day[ok]
    t_sales = np.full((n, D_TEST, N_HOURS), np.nan, np.float32)
    t_stock = np.zeros((n, D_TEST, N_HOURS), bool)
    t_daily = np.full((n, D_TEST), np.nan, np.float32)
    t_cov = np.full((n, D_TEST, len(COV_COLS)), np.nan, np.float32)
    present = np.zeros((n, D_TEST), bool)
    t_sales[idx, day], t_stock[idx, day] = tsales[ok], tstock[ok]
    t_daily[idx, day] = tdf["sale_amount"].to_numpy(np.float32)[ok]
    t_cov[idx, day] = tdf[list(COV_COLS)].to_numpy(np.float32)[ok]
    present[idx, day] = True
    np.save(out / "test_sales.npy", t_sales)
    np.save(out / "test_stockout.npy", t_stock)
    np.save(out / "test_daily.npy", t_daily)
    np.save(out / "test_cov.npy", t_cov)
    np.save(out / "test_present.npy", present)

    meta["psd"] = daily.mean(1)
    decile, in_dev = dev_panel(meta["psd"])
    meta["vol_decile"] = decile
    meta["in_dev"] = in_dev
    meta["n_test_rows"] = present.sum(1).astype(np.int8)
    if ds == "B":
        hist = pq.read_table(
            DATA_DIR / src["train"], columns=["store_id", "product_id", "dt"], filters=[("dt", ">", B_DATE_CUT)]
        ).to_pandas()
        n_hist = hist.groupby(["store_id", "product_id"]).size()
        meta["n_history_days"] = n_hist.reindex(pd.MultiIndex.from_frame(meta[["store_id", "product_id"]])).to_numpy()
    else:
        meta["n_history_days"] = D_TRAIN
    meta.to_parquet(out / "meta.parquet", index=False)
    info = dict(
        dataset=ds,
        n_series=int(n),
        train_dates=tr_dates,
        test_dates=te_dates,
        train_rows=int(n * D_TRAIN),
        test_rows=int(present.sum()),
        source=src,
        date_cut=B_DATE_CUT if ds == "B" else None,
        test_rows_in_source=int(len(tdf)),
        test_rows_unmatched=int((~ok).sum()),
    )
    (out / "info.json").write_text(json.dumps(info, indent=1))
    return out


@dataclass
class Split:
    sales: np.ndarray
    stockout: np.ndarray
    daily: np.ndarray
    cov: np.ndarray
    present: np.ndarray

    def subset(self, rows: np.ndarray) -> "Split":
        return Split(*(np.asarray(a[rows]) for a in (self.sales, self.stockout, self.daily, self.cov, self.present)))


@dataclass
class Dataset:
    name: str
    meta: pd.DataFrame
    train: Split
    test: Split
    train_dates: list[str]
    test_dates: list[str]

    @property
    def n(self) -> int:
        return len(self.meta)

    @property
    def idx(self) -> np.ndarray:
        return self.meta["series_idx"].to_numpy()

    def clean_test(self) -> np.ndarray:
        """[N, 7] bool: rows that are scored (present and stock_hour6_22_cnt == 0)."""
        return self.test.present & ~self.test.stockout.any(-1)

    def recovered(self, estimator: str = CANONICAL_ESTIMATOR) -> np.ndarray:
        """Recovered daily train demand [N, 90] for this slice."""
        from .contracts import recovered_path

        if estimator == "ratio":
            estimator = CANONICAL_ESTIMATOR
        return np.load(recovered_path(self.name, estimator), mmap_mode="r")[self.idx]


def load(
    ds: str, dev: bool = False, mmap: bool = True, *, calibration_panel: bool = False, train_only: bool = False
) -> Dataset:
    d = CACHE_DIR / ds
    if not (d / "info.json").exists():
        raise FileNotFoundError(f"cache for {ds} missing; run: uv run python -m freshflow.data build")
    mode = "r" if mmap else None
    ld = lambda f: np.load(d / f, mmap_mode=mode)  # noqa: E731
    info = json.loads((d / "info.json").read_text())
    meta = pd.read_parquet(d / "meta.parquet")
    train = Split(
        ld("train_sales.npy"),
        ld("train_stockout.npy"),
        ld("train_daily.npy"),
        ld("train_cov.npy"),
        np.ones((info["n_series"], D_TRAIN), bool),
    )
    test_dates = info["test_dates"]
    if train_only:
        test_dates = []
        test = Split(*(a[:, :0] for a in (train.sales, train.stockout, train.daily, train.cov, train.present)))
    else:
        test = Split(
            ld("test_sales.npy"),
            ld("test_stockout.npy"),
            ld("test_daily.npy"),
            ld("test_cov.npy"),
            ld("test_present.npy"),
        )
    if dev:
        if calibration_panel:
            volume = pd.Series(train.daily[:, : min(TRAIN_ORIGINS) + 1].mean(1))
            _, in_dev = dev_panel(volume)
        else:
            in_dev = meta["in_dev"].to_numpy()
        rows = np.flatnonzero(in_dev)
        meta = meta.iloc[rows].reset_index(drop=True)
        train, test = train.subset(rows), test.subset(rows)
    return Dataset(ds, meta, train, test, info["train_dates"], test_dates)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        for name in sys.argv[2:] or ["A", "B"]:
            print("built", build(name), flush=True)
