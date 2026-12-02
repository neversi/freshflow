#!/usr/bin/env python3
"""Plot the final results from results/ (PNG plus the plotted data as CSV)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import matplotlib.pyplot as plt  # noqa: E402

from freshflow import plotstyle as ps  # noqa: E402

R = REPO / "results"
HPO, FINAL = R / "hpo", R / "final"
MODELS = ["LightGBM", "GRU", "Transformer", "Mamba"]
NEURAL = ["GRU", "Transformer", "Mamba"]
VARIANTS = ["raw", "masked", "recovered"]
DS_SHORT = {"A": "A: 50K (2024)", "B": "B: LT (2025)"}
SAMPLER_STYLE = {"grid": ("#7F7F7F", ":"), "random": ("#E69F00", "--"), "tpe": ("#0072B2", "-")}
RC = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
    "axes.titleweight": "bold",
    "savefig.dpi": 300,
    "figure.dpi": 150,
}
N: dict[str, str] = {}


def pfig(w, h, nrows=1, ncols=1, **kw):
    with plt.rc_context(RC):
        fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True, **kw)
    return fig, ax


def save(fig, name, df):
    """Write results/figures/<name>.png and the plotted data as <name>.csv."""
    with plt.rc_context(RC):
        ps.save(fig, name, df)


def trials(ds, model, variant, sampler="tpe") -> pd.DataFrame | None:
    f = HPO / f"{ds}_{model}_{variant}_{sampler}" / "trials.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f).sort_values("number")
    t["best"] = t["value"].where(t["state"] == "COMPLETE").cummin().ffill()
    return t


def fmt(x, nd=2, pct=False):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}" + ("\\%" if pct else "")


def fig_hpo():
    rc = plt.rc_context(RC)
    rc.__enter__()
    fig, axes = pfig(7.16, 3.3, 2, 2)
    rows = []
    for j, ds in enumerate("AB"):
        ax = axes[0, j]
        for s, (c, ls) in SAMPLER_STYLE.items():
            t = trials(ds, "LightGBM", "masked", s)
            if t is None:
                continue
            ax.plot(t["number"] + 1, 100 * t["best"], color=c, ls=ls, label={"tpe": "TPE"}.get(s, s.capitalize()))
            ok = t[t.state == "COMPLETE"]
            ax.scatter(ok["number"] + 1, 100 * ok["value"], s=4, color=c, alpha=0.35, lw=0)
            rows += [
                dict(dataset=ds, model="LightGBM", sampler=s, trial=int(r.number) + 1, value=r.value, best=r.best)
                for r in t.itertuples()
            ]
        ax.set_title(f"{DS_SHORT[ds]}, LightGBM masked")
        ax.set_ylabel("validation WAPE (%)")
        lo = [trials(ds, "LightGBM", "masked", s) for s in SAMPLER_STYLE]
        lo = [100 * t["best"].min() for t in lo if t is not None]
        if lo:
            ax.set_ylim(min(lo) - 0.3, min(lo) + 2.5)
        ax.legend(loc="upper right")
        ax = axes[1, j]
        for m in NEURAL:
            for v, ls in (("masked", "-"), ("raw", "--")):
                t = trials(ds, m, v)
                if t is None:
                    continue
                ax.plot(t["number"] + 1, 100 * t["best"], color=ps.MODEL_COLORS[m], ls=ls, label=f"{m} {v}")
                rows += [
                    dict(dataset=ds, model=m, sampler=f"tpe_{v}", trial=int(r.number) + 1, value=r.value, best=r.best)
                    for r in t.itertuples()
                ]
        ax.set_title(f"{DS_SHORT[ds]}, neural models (TPE)")
        ax.set_xlabel("trial")
        ax.set_ylabel("validation WAPE (%)")
        if ax.lines and j == 0:
            fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=6)
    rc.__exit__(None, None, None)
    save(fig, "fig_hpo", pd.DataFrame(rows))


def _final_seed0(ds, model, variant, tag=""):
    d = FINAL / f"{ds}_{model}_{variant}{'_' + tag if tag else ''}" / "seed0"
    return d if (d / "run.json").exists() else None


def fig_curves():
    rc = plt.rc_context(RC)
    rc.__enter__()
    fig, axes = pfig(7.16, 3.2, 2, 4)
    rows = []
    for i, ds in enumerate("AB"):
        for j, m in enumerate(MODELS):
            ax = axes[i, j]
            for v in ("raw", "masked"):
                d = _final_seed0(ds, m, v)
                if d is None:
                    continue
                col = ps.VARIANT_COLORS[v]
                if m == "LightGBM":
                    c = pd.read_csv(d / "curves.csv")
                    x, tr, va = c["round"], c["train_l1"], c["val_l1"]
                    kept = json.loads((d / "run.json").read_text())["best_iteration"]
                else:
                    c = pd.read_csv(d / "history.csv")
                    x, tr, va = c["epoch"], c["train_loss"], c["val_loss"]
                    kept = json.loads((d / "run.json").read_text())["best_epoch"]
                ax.plot(x, tr, color=col, ls="--", lw=1)
                ax.plot(x, va, color=col, ls="-", lw=1.3)
                k = list(x).index(kept)
                ax.plot([kept], [va.iloc[k]], marker="*", color=col, ms=8, mec="k", mew=0.4)
                rows += [
                    dict(dataset=ds, model=m, variant=v, step=int(a), train=float(b), val=float(cc), kept=int(kept))
                    for a, b, cc in zip(x, tr, va)
                ]
            if i == 0:
                ax.set_title(m)
            if j == 0:
                ax.set_ylabel(f"{ds}: L1 loss")
            if i == 1:
                ax.set_xlabel("boosting round" if m == "LightGBM" else "epoch")
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=ps.VARIANT_COLORS["raw"], label="raw"),
        Line2D([], [], color=ps.VARIANT_COLORS["masked"], label="masked"),
        Line2D([], [], color="k", ls="--", lw=1, label="training"),
        Line2D([], [], color="k", ls="-", label="validation"),
        Line2D([], [], color="w", marker="*", mfc="k", ms=8, label="kept"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=5)
    rc.__exit__(None, None, None)
    save(fig, "fig_curves", pd.DataFrame(rows))


def fig_complexity():
    """Train vs validation error against LightGBM leaves (the Mo4 validation curve), A left, B right.
    The GRU hidden-size sweep is written to the CSV but not drawn: early stopping keeps 2-23 epochs per size, so its
    training error is not monotone in capacity (reported in the text).
    """
    files = {ds: HPO / f"sweep_{ds}_LightGBM_masked_num_leaves" / "sweep.csv" for ds in "AB"}
    if not any(f.exists() for f in files.values()):
        return
    rc = plt.rc_context(RC)
    rc.__enter__()
    fig, axes = pfig(3.5, 1.75, 1, 2)
    rows = []
    for j, ds in enumerate("AB"):
        ax = axes[j]
        if not files[ds].exists():
            continue
        s = pd.read_csv(files[ds])
        ax.plot(s["num_leaves"], s["train_err"], color="#7F7F7F", ls="--", marker="o", ms=2.5, label="training")
        ax.plot(s["num_leaves"], s["val_err"], color=ps.DATASET_COLORS[ds], marker="o", ms=2.5, label="validation")
        k = s["val_err"].idxmin()
        ax.plot(
            s.loc[k, "num_leaves"], s.loc[k, "val_err"], marker="*", color=ps.DATASET_COLORS[ds], ms=8, mec="k", mew=0.4
        )
        ax.axvspan(15, 255, color="#0072B2", alpha=0.07, lw=0)
        ax.text(62, ax.get_ylim()[1], "TPE range", ha="center", va="top", fontsize=6, color="#555555")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("number of leaves")
        ax.set_title(DS_SHORT[ds])
        if j == 0:
            ax.set_ylabel("L1 loss (sales units)")
        ax.legend(loc="center right", fontsize=6)
        rows += [
            dict(
                dataset=ds,
                model="LightGBM",
                param="num_leaves",
                value=r.num_leaves,
                train_err=r.train_err,
                val_err=r.val_err,
                score_wape=r.score_wape,
            )
            for r in s.itertuples()
        ]
    for ds in "AB":
        g = HPO / f"sweep_{ds}_GRU_masked_hidden" / "sweep.csv"
        if g.exists():
            rows += [
                dict(
                    dataset=ds,
                    model="GRU",
                    param="hidden",
                    value=r.hidden,
                    train_err=r.train_err,
                    val_err=r.val_err,
                    score_wape=r.score_wape,
                )
                for r in pd.read_csv(g).itertuples()
            ]
    rc.__exit__(None, None, None)
    save(fig, "fig_complexity", pd.DataFrame(rows))


def fig_main(summary: pd.DataFrame):
    if summary.empty:
        return
    rc = plt.rc_context(RC)
    rc.__enter__()
    fig, axes = pfig(3.5, 2.1, 1, 2)
    rows = []
    off = {"raw": -0.22, "masked": 0.0, "recovered": 0.22}
    for j, ds in enumerate("AB"):
        ax = axes[j]
        s = summary[(summary.dataset == ds) & (summary.tag.fillna("") == "")]
        for i, m in enumerate(MODELS):
            for v in VARIANTS:
                r = s[(s.model == m) & (s.variant == v)]
                if r.empty:
                    continue
                r = r.iloc[0]
                x = i + off[v]
                y, lo, hi = r.seedavg_test_wape, r.seedavg_test_wape_lo, r.seedavg_test_wape_hi
                ax.errorbar(
                    x,
                    y,
                    yerr=[[y - lo], [hi - y]],
                    fmt="o",
                    color=ps.VARIANT_COLORS[v],
                    ms=3.5,
                    elinewidth=0.8,
                    capsize=0,
                )
                if not np.isnan(r.before_tuning_test_wape) and v != "recovered":
                    ax.plot(
                        x,
                        r.before_tuning_test_wape,
                        marker="o",
                        mfc="none",
                        color=ps.VARIANT_COLORS[v],
                        ms=3.5,
                        mew=0.7,
                    )
                rows.append(
                    dict(dataset=ds, model=m, variant=v, wape=y, lo=lo, hi=hi, before=r.before_tuning_test_wape)
                )
        ax.set_xticks(range(4), ["LGBM", "GRU", "Trf", "Mamba"])
        ax.set_title(DS_SHORT[ds])
        if j == 0:
            ax.set_ylabel("test WAPE (%)")
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=ps.VARIANT_COLORS[v], marker="o", ls="", ms=3.5, label=v) for v in VARIANTS]
    h.append(Line2D([], [], color="k", marker="o", mfc="none", ls="", ms=3.5, label="before tuning"))
    fig.legend(handles=h, loc="outside lower center", ncol=4)
    rc.__exit__(None, None, None)
    save(fig, "fig_main", pd.DataFrame(rows))


def main() -> None:
    fig_hpo()
    fig_curves()
    fig_complexity()
    summary = pd.read_csv(FINAL / "summary.csv") if (FINAL / "summary.csv").exists() else pd.DataFrame()
    if not summary.empty:
        summary["tag"] = summary["tag"].fillna("")
        fig_main(summary)
    print("figures written to", ps.FIGURES_DIR)


if __name__ == "__main__":
    main()
