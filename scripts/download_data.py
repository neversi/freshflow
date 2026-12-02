"""Download and verify the exact public Parquet inputs used by FreshFlow."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

from freshflow import data
from freshflow.contracts import DATA_DIR

BASE = "https://huggingface.co/datasets/Dingdong-Inc"
DATASETS = {
    "A": (
        "FreshRetailNet-50K",
        "c374e85975c82816c495acfa904cc55ab14a47d3",
        {
            "train": "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d",
            "test": "1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e",
        },
        50000,
        20784,
    ),
    "B": (
        "FreshRetailNet-LT",
        "dcf724623c45d4b0029521297618eff1a95668ec",
        {
            "train": "e744c537ed16a8254c50f8456de7c5614866d4d8b6787e3cc3b67be02ea2f1e3",
            "test": "370ca7f995d2a059744e1659eb681e60db694bec2f80a84252426afdd2b6d626",
        },
        7551,
        17738,
    ),
}
REPO = Path(__file__).resolve().parents[1]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ensure_input(path, url, expected):
    if path.is_file():
        if file_hash(path) != expected:
            raise ValueError(f"{path} has a different SHA-256. Use a separate data directory.")
        return
    print(f"Downloading {path.name}", flush=True)
    with TemporaryDirectory(prefix="download-", dir=path.parent) as temporary:
        partial = Path(temporary) / path.name
        with urlopen(url, timeout=90) as response, partial.open("wb") as stream:
            while chunk := response.read(2**20):
                stream.write(chunk)
        if file_hash(partial) != expected:
            raise ValueError(f"SHA-256 mismatch for {url}")
        partial.replace(path)


def verify_cache(name, expected_series, expected_rows):
    full = data.load(name)
    dev = data.load(name, dev=True)
    assert (full.n, dev.n, int(dev.clean_test().sum())) == (expected_series, 5000, expected_rows)
    raw = REPO / "results" / "colab_mamba_raw" / f"grid_{name}_Mamba_raw_dev" / "predictions.parquet"
    if raw.is_file():
        ids = pd.read_parquet(raw, columns=["series_idx"]).series_idx.unique()
        np.testing.assert_array_equal(np.sort(ids), dev.idx)
    print(f"{name}: {full.n:,} full, {dev.n:,} dev, {expected_rows:,} scored dev rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    data.DATA_DIR = args.data_dir.resolve()
    data.CACHE_DIR = data.DATA_DIR / "cache"
    data.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, (repo, revision, hashes, series, scored) in DATASETS.items():
        for key, remote in (("train", "train"), ("test", "eval")):
            path = data.DATA_DIR / data.SOURCES[name][key]
            url = f"{BASE}/{repo}/resolve/{revision}/data/{remote}.parquet"
            ensure_input(path, url, hashes[key])
        cache_root = data.CACHE_DIR
        destination = cache_root / name
        if not destination.exists():
            print(f"Building cache {name}", flush=True)
            with TemporaryDirectory(prefix="build-", dir=cache_root) as temporary:
                data.CACHE_DIR = Path(temporary)
                try:
                    built = data.build(name)
                    verify_cache(name, series, scored)
                    built.rename(destination)
                finally:
                    data.CACHE_DIR = cache_root
        else:
            verify_cache(name, series, scored)


if __name__ == "__main__":
    main()
