"""Shared figure style; every figure goes through `figure()` and `save()`."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .contracts import FIGURES_DIR  # noqa: E402

MODEL_COLORS = {"LightGBM": "#0072B2", "GRU": "#E69F00", "Transformer": "#009E73", "Mamba": "#CC79A7", "SSA": "#7F7F7F"}
VARIANT_COLORS = {"raw": "#A0A0A0", "recovered": "#D55E00", "masked": "#332288"}
ESTIMATOR_COLORS = {
    "ratio": "#D55E00",
    "knn": "#117733",
    "hour_mean": "#A0A0A0",
    "plain_ratio": "#E69F00",
    "kmeans": "#882255",
    "ridge": "#44AA99",
    "gru_hourly": "#AA4499",
}
MASK_COLORS = {"M_real": "#000000", "M_pub": "#56B4E9"}
DATASET_COLORS = {"A": "#0072B2", "B": "#882255"}
DATASET_LABELS = {"A": "A: FreshRetailNet-50K", "B": "B: FreshRetailNet-LT-2025"}
SHAPE_LABELS = {
    "end_block": "block to closing",
    "whole_day": "whole day",
    "several_blocks": "several blocks",
    "interior_block": "interior block",
    "start_block": "block from opening",
}

WIDTH, HEIGHT = 13.333, 7.5
RC = {
    "figure.figsize": (WIDTH, HEIGHT),
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 20,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 16,
    "legend.frameon": False,
    "figure.titlesize": 24,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "lines.linewidth": 3,
    "lines.markersize": 9,
    "font.family": "DejaVu Sans",
}
plt.rcParams.update(RC)


def figure(ncols: int = 1, nrows: int = 1, **kw):
    """16:9 figure. With ncols=2 for per-dataset panels, put A in axes[0] (left) and B in axes[1] (right)."""
    kw.setdefault("constrained_layout", True)
    return plt.subplots(nrows, ncols, figsize=(WIDTH, HEIGHT), **kw)


def save(fig, name: str, data: pd.DataFrame) -> None:
    """Write figures/<name>.png and figures/<name>.csv (the plotted numbers)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{name}.png")
    data.to_csv(FIGURES_DIR / f"{name}.csv", index=False)
    plt.close(fig)


def table_figure(df: pd.DataFrame, name: str, title: str | None = None, wrap: int = 40, fontsize: int = 18) -> None:
    """Render a small table (tab_*) as a 16:9 PNG with the same CSV beside it. Cells wrap at `wrap` characters."""
    import textwrap

    fig, ax = plt.subplots(figsize=(WIDTH, HEIGHT))
    ax.axis("off")
    cells = [[textwrap.fill(str(v), wrap) for v in row] for row in df.astype(str).to_numpy()]
    cols = [textwrap.fill(str(c), wrap) for c in df.columns]
    tbl = ax.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    lines = [max(c.count("\n") + 1 for c in cols)] + [max(c.count("\n") + 1 for c in row) for row in cells]
    unit = 0.055 * fontsize / 18
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_height(unit * (lines[r] + 0.6))
    renderer = fig.canvas.get_renderer()
    ax_w = ax.get_window_extent(renderer).width
    for _ in range(6):
        need = {}
        for (r, c), cell in tbl.get_celld().items():
            w = cell.get_text().get_window_extent(renderer).width / ax_w + 0.03
            need[c] = max(need.get(c, 0), w)
        if sum(need.values()) <= 1.0:
            break
        fontsize -= 1
        tbl.set_fontsize(fontsize)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_width(need[c])
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#DDDDDD")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#F0F0F0")
    if title:
        ax.set_title(title, pad=20)
    save(fig, name, df)
