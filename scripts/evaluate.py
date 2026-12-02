#!/usr/bin/env python3
"""Score the test week once and build the WAPE-reduction pipeline chosen on validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

MODELS = ("LightGBM", "GRU", "Transformer", "Mamba")


def wape(yhat: np.ndarray, y: np.ndarray, clean: np.ndarray) -> float:
    return float(np.abs(yhat[clean] - y[clean]).sum() / max(float(y[clean].sum()), 1e-9))


def below_recorded_share(yhat: np.ndarray, y: np.ndarray, censored: np.ndarray) -> float:
    """Share of censored test cells where the forecast is below recorded sales (a lower bound on demand there)."""
    return float((yhat[censored] < y[censored]).mean())


def available(preds: dict) -> dict:
    """Drop models without forecasts (None): they are excluded from the ensemble, never zero-filled."""
    return {m: p for m, p in preds.items() if p is not None}


def combine(preds: dict, weights: dict) -> np.ndarray:
    return sum(weights[m] * np.asarray(preds[m], np.float64) for m in weights)


def ensemble_weights(preds: dict, y: np.ndarray, clean: np.ndarray) -> dict:
    """Non-negative weights summing to 1 that minimise pooled WAPE on clean rows (SLSQP from equal weights;
    the best single model is also tried as a start so the result is never worse than it).
    """
    names = list(preds)
    P = np.stack([np.asarray(preds[m], np.float64)[clean] for m in names], 1)
    yc = y[clean]
    den = max(float(yc.sum()), 1e-9)
    f = lambda w: float(np.abs(P @ w - yc).sum() / den)  # noqa: E731
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1.0},)
    starts = [np.full(len(names), 1.0 / len(names))]
    best_single = int(np.argmin([f(np.eye(len(names))[i]) for i in range(len(names))]))
    starts.append(np.eye(len(names))[best_single])
    best = None
    for w0 in starts:
        r = minimize(
            f,
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * len(names),
            constraints=cons,
            options=dict(maxiter=500, ftol=1e-10),
        )
        w = np.clip(r.x, 0, None)
        w = w / w.sum()
        if best is None or f(w) < f(best):
            best = w
    if f(np.eye(len(names))[best_single]) <= f(best):
        best = np.eye(len(names))[best_single]
    return {m: float(v) for m, v in zip(names, best)}


def bias_factor(yhat: np.ndarray, y: np.ndarray, clean: np.ndarray, grid=None) -> float:
    """Global multiplier k (forecast x k) minimising clean WAPE; k = 1 wins ties."""
    grid = np.round(np.arange(0.90, 1.1501, 0.01), 2) if grid is None else np.asarray(grid)
    grid = np.unique(np.append(grid, 1.0))
    scores = np.array([wape(k * yhat, y, clean) for k in grid])
    best = scores.min()
    cands = grid[np.isclose(scores, best, rtol=0, atol=1e-12)]
    return float(1.0 if np.any(np.isclose(cands, 1.0)) else cands[np.argmin(np.abs(cands - 1.0))])


def build_pipeline(
    old: dict,
    tuned: dict,
    y: np.ndarray,
    clean: np.ndarray,
    test_score,
    y_fit: np.ndarray | None = None,
    clean_fit: np.ndarray | None = None,
) -> dict:
    """WAPE-reduction steps on the masked models, every choice made on origin-82 (validation) forecasts."""
    fit_mode = y_fit is not None and all("fit" in c and c["fit"] for c in tuned.values())
    rows: list[dict] = []
    state = {"best": np.inf, "v": None, "t": None, "f": None}

    def score(t):
        r = test_score(t)
        return r if isinstance(r, tuple) else (r, float("nan"))

    def push(tech, v_arr, t_arr, note, val=None, test=None, f_arr=None):
        vv = 100 * wape(v_arr, y, clean) if val is None else val
        if test is None:
            tw, tp = score(t_arr)
            test = (100 * tw, 100 * tp)
        kept = bool(vv < state["best"])
        rows.append(dict(technique=tech, val82=vv, test=test[0], test_wpe=test[1], note=note, kept=kept))
        if kept:
            state.update(best=vv, v=v_arr, t=t_arr, f=f_arr)
        return kept

    old_best = None
    if old:
        old_best = min(old, key=lambda k: wape(old[k]["val"][0], y, clean))
        push("Old configuration, best single model", old[old_best]["val"][0], old[old_best]["test"][0], old_best)
    single = {k: float(np.mean([wape(v, y, clean) for v in c["val"]])) for k, c in tuned.items()}
    m = min(single, key=single.get)
    c = tuned[m]
    per_seed = [score(t) for t in c["test"]]
    fit_of = (lambda cc: np.mean(cc["fit"], 0)) if fit_mode else (lambda cc: None)
    push(
        "Tuned, best single model (mean over seeds)",
        c["val"][0],
        c["test"][0],
        f"{m}, {len(c['val'])} seeds",
        val=100 * single[m],
        test=(100 * np.mean([a for a, _ in per_seed]), 100 * np.mean([b for _, b in per_seed])),
        f_arr=fit_of(c),
    )
    push(
        "+ seed averaging", np.mean(c["val"], 0), np.mean(c["test"], 0), f"{m}, {len(c['val'])} seeds", f_arr=fit_of(c)
    )
    members_val = available({k: np.mean(cc["val"], 0) for k, cc in tuned.items()})
    members_test = {k: np.mean(cc["test"], 0) for k, cc in tuned.items() if k in members_val}
    members_fit = {k: fit_of(cc) for k, cc in tuned.items() if k in members_val}
    eq = {k: 1 / len(members_val) for k in members_val}
    push(
        "+ equal-weight ensemble",
        combine(members_val, eq),
        combine(members_test, eq),
        ", ".join(members_val),
        f_arr=combine(members_fit, eq) if fit_mode else None,
    )
    w = ensemble_weights(members_fit, y_fit, clean_fit) if fit_mode else ensemble_weights(members_val, y, clean)
    push(
        "+ validation-weighted ensemble",
        combine(members_val, w),
        combine(members_test, w),
        json.dumps({k: round(v, 2) for k, v in w.items()}),
        f_arr=combine(members_fit, w) if fit_mode else None,
    )
    if fit_mode and state["f"] is not None:
        k = bias_factor(state["f"], y_fit, clean_fit)
    else:
        k = bias_factor(state["v"], y, clean)
    push(f"+ bias factor k = {k:.2f}", k * state["v"], k * state["t"], "on the pipeline so far")
    return dict(
        rows=rows,
        final_val=state["v"],
        final_test=state["t"],
        bias_factor=k,
        weights=w,
        members_val=members_val,
        best_single=m,
        best_single_test=np.mean(c["test"], 0),
        fit_week=bool(fit_mode),
        old_best=old_best,
        old_best_test=old[old_best]["test"][0] if old_best else None,
    )


def apply_keep_rule(rows: pd.DataFrame) -> pd.DataFrame:
    """A technique row is kept only if it lowers validation WAPE below the last kept row."""
    out = rows.copy()
    kept, best = [], np.inf
    for v in out["val82"]:
        k = bool(v < best)
        kept.append(k)
        if k:
            best = v
    out["kept"] = kept
    return out


def _aligned(path: Path, idx: np.ndarray) -> np.ndarray | None:
    """Forecasts [N*7] in the dev slice's (series, h) order; None if the file is missing."""
    if not path.exists():
        return None
    df = pd.read_parquet(path)
    df = df[df["series_idx"].isin(idx)]
    key = pd.DataFrame({"series_idx": np.repeat(idx, 7), "h": np.tile(np.arange(7), len(idx))})
    m = key.merge(df, on=["series_idx", "h"], how="left")
    if m["yhat"].isna().any():
        raise ValueError(f"{path}: forecasts missing for {int(m['yhat'].isna().sum())} rows")
    return m["yhat"].to_numpy(np.float64)


def _frame(idx: np.ndarray, yhat: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {"series_idx": np.repeat(idx, 7).astype(np.int64), "h": np.tile(np.arange(7), len(idx)), "yhat": yhat}
    )


def main() -> None:
    from freshflow.contracts import RESULTS_DIR
    from freshflow.data import load
    from freshflow.forecast.features import target_censored, targets
    from freshflow.metrics import score

    root = RESULTS_DIR / "final"
    old = pd.read_csv(RESULTS_DIR / "summary.csv")
    old = old[(old["segment"] == "overall") & (old["slice"] == "dev")]
    summary, ablation, ens_info = [], [], {}
    for ds_name in ("A", "B"):
        ds = load(ds_name, dev=True)
        idx = ds.idx
        y82 = targets(ds.train.daily, 82).astype(np.float64)
        y_test = np.asarray(ds.test.daily, np.float64)
        cens_test = np.asarray(ds.test.present, bool) & np.asarray(ds.test.stockout, bool).any(-1)
        c82 = ~target_censored(ds.train.stockout, 82)

        def test_score(yhat):
            s = score(_frame(idx, yhat), ds_name, n_boot=200)["segments"]["overall"]
            return s

        cells = {}
        for cell in sorted(root.glob(f"{ds_name}_*")):
            if not cell.is_dir():
                continue
            seeds = sorted(cell.glob("seed*"))
            val = [_aligned(s / "val82.parquet", idx) for s in seeds]
            tst = [_aligned(s / "predictions.parquet", idx) for s in seeds]
            val, tst = [v for v in val if v is not None], [t for t in tst if t is not None]
            if not tst:
                continue
            _, model, variant, *tag = cell.name.split("_")
            cells[cell.name] = dict(model=model, variant=variant, tag="_".join(tag), val=val, test=tst)
            per_seed = [test_score(t) for t in tst]
            avg_t = np.mean(tst, 0)
            s_avg = test_score(avg_t)
            below = below_recorded_share(avg_t.reshape(-1, 7), y_test, cens_test)
            before = old[(old["dataset"] == ds_name) & (old["model"] == model) & (old["variant"] == variant)]
            summary.append(
                dict(
                    dataset=ds_name,
                    model=model,
                    variant=variant,
                    tag=cell.name.split("_", 3)[3] if tag else "",
                    n_seeds=len(tst),
                    n_rows=per_seed[0]["n_rows"],
                    test_wape_mean=100 * np.mean([s["wape_pub"] for s in per_seed]),
                    test_wape_sd=100 * np.std([s["wape_pub"] for s in per_seed], ddof=1) if len(tst) > 1 else np.nan,
                    test_wpe_mean=100 * np.mean([s["wpe_pub"] for s in per_seed]),
                    test_wape_pooled_mean=100 * np.mean([s["wape_pooled"] for s in per_seed]),
                    seedavg_test_wape=100 * s_avg["wape_pub"],
                    seedavg_test_wape_lo=100 * s_avg["wape_pub_lo"],
                    seedavg_test_wape_hi=100 * s_avg["wape_pub_hi"],
                    seedavg_test_wpe=100 * s_avg["wpe_pub"],
                    val82_wape_mean=100 * np.mean([wape(v, y82, c82) for v in val]) if val else np.nan,
                    seedavg_val82_wape=100 * wape(np.mean(val, 0), y82, c82) if val else np.nan,
                    before_tuning_test_wape=100 * before["wape_pub"].iloc[0] if len(before) else np.nan,
                    censored_below_recorded=100 * below,
                )
            )

        tuned = {c["model"]: c for c in cells.values() if c["variant"] == "masked" and c["tag"] == "" and c["val"]}
        olds = {c["model"]: c for c in cells.values() if c["variant"] == "masked" and c["tag"] == "old" and c["val"]}
        rows = []

        def add(tech, v, t, note=""):
            s = test_score(t)
            rows.append(
                dict(
                    dataset=ds_name,
                    technique=tech,
                    val82=100 * wape(v, y82, c82),
                    test=100 * s["wape_pub"],
                    test_wpe=100 * s["wpe_pub"],
                    note=note,
                )
            )

        bt = RESULTS_DIR / "backtest"
        for mname, cc in tuned.items():
            fits = [_aligned(f, idx) for f in sorted(bt.glob(f"{ds_name}_{mname}_masked_o75_seed*.parquet"))]
            if fits:
                cc["fit"] = fits
        y75 = targets(ds.train.daily, 75).astype(np.float64)
        c75 = ~target_censored(ds.train.stockout, 75)
        if tuned:
            pipe = build_pipeline(
                olds,
                tuned,
                y82,
                c82,
                lambda t: (lambda s: (s["wape_pub"], s["wpe_pub"]))(test_score(t)),
                y_fit=y75,
                clean_fit=c75,
            )
            rows += [dict(dataset=ds_name, **r) for r in pipe["rows"]]
            ens_info[ds_name] = dict(
                weights=pipe["weights"],
                bias_factor=pipe["bias_factor"],
                best_single=pipe["best_single"],
                fitted_on_origin_75=pipe["fit_week"],
            )
            _frame(idx, pipe["final_test"]).to_parquet(root / f"pipeline_{ds_name}_test.parquet", index=False)
            _frame(idx, pipe["best_single_test"]).to_parquet(root / f"best_single_{ds_name}_test.parquet", index=False)
            if pipe["old_best"]:
                _frame(idx, pipe["old_best_test"]).to_parquet(root / f"old_best_{ds_name}_test.parquet", index=False)
                ens_info[ds_name]["old_best"] = pipe["old_best"]
        full = cells.get(f"{ds_name}_LightGBM_masked_full")
        if full and full["val"]:
            add("LightGBM masked, all 50,000 series (scored on dev)", full["val"][0], full["test"][0], "scale row")
            best_kept = min((r["val82"] for r in rows if r.get("kept")), default=np.inf)
            rows[-1]["kept"] = bool(rows[-1]["val82"] < best_kept)
        if rows:
            ablation.append(pd.DataFrame(rows))

    pd.DataFrame(summary).to_csv(root / "summary.csv", index=False)
    if ablation:
        pd.concat(ablation).to_csv(root / "ablation.csv", index=False)
    (root / "ensemble.json").write_text(json.dumps(ens_info, indent=1))
    print(pd.DataFrame(summary).round(2).to_string(index=False))
    if ablation:
        print(pd.concat(ablation).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
