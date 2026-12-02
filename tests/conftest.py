"""Test-session setup."""

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def pytest_collection_modifyitems(config, items):
    """Skip tests marked `needs_data` when the dataset caches are not built (see `make data`)."""
    from freshflow.contracts import CACHE_DIR

    if (CACHE_DIR / "A" / "info.json").exists() and (CACHE_DIR / "B" / "info.json").exists():
        return
    skip = pytest.mark.skip(reason="dataset caches missing; run `make data` or set FRESHFLOW_DATA_DIR")
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)
