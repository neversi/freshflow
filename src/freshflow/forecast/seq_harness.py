"""Training harness for GRU, Transformer and Mamba: windows, scaling, loss, training loop."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..contracts import (
    COV_COLS,
    D_TEST,
    D_TRAIN,
    FUTURE_COV_IDX,
    HIST,
    HORIZON,
    N_HOURS,
    SEED,
    TEST_ORIGIN,
    TRAIN_ORIGINS,
    VAL_ORIGIN,
    VARIANTS,
    exp_dir,
    recovered_path,
    run_name,
)
from ..data import Dataset

MODEL_REGISTRY = {
    "GRU": "freshflow.forecast.gru:GRUForecaster",
    "Transformer": "freshflow.forecast.transformer:TransformerForecaster",
    "Mamba": "freshflow.forecast.mamba:MambaForecaster",
}
CAT_COLS = ("city_id", "management_group_id", "first_category_id", "second_category_id", "third_category_id")
EMB_DIM = 4
SCALE_FLOOR = 0.1
D_ALL = D_TRAIN + D_TEST
WEATHER_IDX = tuple(i for i in range(len(COV_COLS)) if i not in FUTURE_COV_IDX)
LOSS_DOC = (
    "scale-weighted L1 on scaled values = MAE in sale units / mean train-window scale; "
    "masked: target days with any stockout hour get weight 0"
)


def load_model_class(name: str):
    mod, cls = MODEL_REGISTRY[name].split(":")
    return getattr(importlib.import_module(mod), cls)


def pick_device(pref: str | None = None) -> torch.device:
    if pref:
        return torch.device(pref)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def seed_everything(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def feature_spec(variant: str) -> dict[str, list[str]]:
    wd = [f"weekday_{i}" for i in range(7)]
    fut_cov = [COV_COLS[i] for i in FUTURE_COV_IDX]
    hist = ["y_scaled"] + wd + fut_cov + [COV_COLS[i] for i in WEATHER_IDX]
    if variant == "masked":
        hist += ["stockout_share", "stockout_onset"]
    static = ["log1p_scale", "zero_share", "cv"] + [f"emb_{c}[{EMB_DIM}]" for c in CAT_COLS]
    return dict(hist=hist, future=wd + fut_cov, static=static)


@dataclass
class SeqData:
    """Per-day tensors over all 97 days (train 0..89, test 90..96) for one dataset slice and variant."""

    y: torch.Tensor
    day_hist: torch.Tensor
    day_fut: torch.Tensor
    weight: torch.Tensor
    cats: torch.Tensor
    cat_sizes: list[int]
    series_idx: np.ndarray
    variant: str
    names: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.y.shape[0]

    @property
    def n_hist(self) -> int:
        return 1 + self.day_hist.shape[-1]

    @property
    def n_future(self) -> int:
        return self.day_fut.shape[-1]

    @property
    def n_static_num(self) -> int:
        return 3


def _weekday_onehot(dates: list[str]) -> np.ndarray:
    wd = pd.to_datetime(pd.Series(dates)).dt.day_of_week.to_numpy()
    return np.eye(7, dtype=np.float32)[wd]


def stockout_day_features(stockout: np.ndarray) -> np.ndarray:
    """[..., 16] bool -> [..., 2]: share of hours out of stock, onset = first stockout hour / 16 (1.0 if none)."""
    so = np.asarray(stockout, bool)
    share = so.mean(-1)
    first = np.where(so.any(-1), so.argmax(-1), N_HOURS)
    return np.stack([share, first / N_HOURS], -1).astype(np.float32)


def build_data(
    ds: Dataset, variant: str, device: torch.device | str = "cpu", recovered: np.ndarray | None = None
) -> SeqData:
    """Assemble the per-day tensors. `recovered` overrides the recovered file (tests only)."""
    assert variant in VARIANTS, variant
    n = ds.n
    if variant == "recovered":
        y_train = recovered if recovered is not None else ds.recovered()
        y_train = np.asarray(y_train, np.float32)
        if not np.isfinite(y_train).all():
            raise ValueError("recovered series contains non-finite values")
    else:
        y_train = np.asarray(ds.train.daily, np.float32)
    y = np.zeros((n, D_ALL), np.float32)
    y[:, :D_TRAIN] = y_train

    cov_tr = np.asarray(ds.train.cov, np.float32)
    cov_te = np.asarray(ds.test.cov, np.float32)
    w_tr = cov_tr[..., list(WEATHER_IDX)]
    cal = w_tr[:, : min(TRAIN_ORIGINS) + 1] if variant == "recovered" else w_tr
    mu, sd = cal.mean((0, 1)), cal.std((0, 1)) + 1e-6
    weather = np.zeros((n, D_ALL, len(WEATHER_IDX)), np.float32)
    weather[:, :D_TRAIN] = (w_tr - mu) / sd
    fut_cov = np.zeros((n, D_ALL, len(FUTURE_COV_IDX)), np.float32)
    fut_cov[:, :D_TRAIN] = cov_tr[..., list(FUTURE_COV_IDX)]
    te = cov_te[..., list(FUTURE_COV_IDX)]
    fill = np.array([1.0, 0.0, 0.0], np.float32)
    fut_cov[:, D_TRAIN:] = np.where(np.isnan(te), fill, te)
    wd = np.broadcast_to(_weekday_onehot(list(ds.train_dates) + list(ds.test_dates)), (n, D_ALL, 7))

    day_fut = np.concatenate([wd, fut_cov], -1)
    parts = [wd, fut_cov, weather]
    weight = np.zeros((n, D_ALL), np.float32)
    weight[:, :D_TRAIN] = 1.0
    if variant == "masked":
        so_tr = np.asarray(ds.train.stockout, bool)
        so_feat = np.zeros((n, D_ALL, 2), np.float32)
        so_feat[:, :D_TRAIN] = stockout_day_features(so_tr)
        parts.append(so_feat)
        weight[:, :D_TRAIN] = (~so_tr.any(-1)).astype(np.float32)
    day_hist = np.concatenate(parts, -1)

    cats, sizes = [], []
    for c in CAT_COLS:
        codes, uniq = pd.factorize(ds.meta[c])
        cats.append(codes)
        sizes.append(len(uniq))
    cats = np.stack(cats, -1).astype(np.int64)

    t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    return SeqData(
        t(y),
        t(day_hist),
        t(day_fut),
        t(weight),
        t(cats, torch.long),
        sizes,
        ds.idx.copy(),
        variant,
        feature_spec(variant),
    )


_H = torch.arange(-HIST + 1, 1)
_T = torch.arange(1, HORIZON + 1)


def make_batch(data: SeqData, rows: torch.Tensor, origins: torch.Tensor):
    """Cut windows for (series row, origin) pairs. Returns hist, future, static_num, cats, target_scaled, weight, scale."""
    dev = data.y.device
    rows, origins = rows.to(dev), origins.to(dev)
    hd = origins[:, None] + _H.to(dev)[None]
    td = origins[:, None] + _T.to(dev)[None]
    r = rows[:, None]
    y_h = data.y[r, hd]
    mean = y_h.mean(1)
    scale = mean.clamp_min(SCALE_FLOOR)
    ys = y_h / scale[:, None]
    hist = torch.cat([ys[..., None], data.day_hist[r, hd]], -1)
    future = data.day_fut[r, td]
    static = torch.stack([torch.log1p(scale), (y_h <= 0).float().mean(1), y_h.std(1) / scale], -1)
    target = data.y[r, td] / scale[:, None]
    weight = data.weight[r, td]
    return hist, future, static, data.cats[rows], target, weight, scale


def window_index(n: int, origins) -> tuple[torch.Tensor, torch.Tensor]:
    origins = torch.as_tensor(list(origins), dtype=torch.long)
    rows = torch.arange(n).repeat(len(origins))
    return rows, origins.repeat_interleave(n)


class SeqWrapper(nn.Module):
    """Harness-side wrapper: embeds category ids and concatenates them to the numeric static features."""

    def __init__(self, model_cls, n_hist: int, n_future: int, n_static_num: int, cat_sizes: list[int], **hparams):
        super().__init__()
        self.embs = nn.ModuleList(nn.Embedding(s, EMB_DIM) for s in cat_sizes)
        self.n_static = n_static_num + EMB_DIM * len(cat_sizes)
        self.model = model_cls(n_hist, n_future, self.n_static, **hparams)

    def forward(self, hist, future, static_num, cats):
        static = torch.cat([static_num] + [e(cats[:, i]) for i, e in enumerate(self.embs)], -1)
        return self.model(hist, future, static)


def masked_loss(pred, target, weight, scale, scale_ref: float):
    """Scale-weighted L1 on scaled values; weight 0 removes a target day. Returns (loss, sum of weights)."""
    w = weight * (scale[:, None] / scale_ref)
    den = weight.sum()
    return (w * (pred - target).abs()).sum() / den.clamp_min(1.0), den


@dataclass
class TrainConfig:
    max_epochs: int = 60
    patience: int = 8
    batch_size: int = 1024
    lr: float = 5e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    seed: int = SEED
    min_delta: float = 1e-4


def _evaluate(model, data, rows, origins, scale_ref, bs):
    model.eval()
    tot, den = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(rows), bs * 4):
            h, f, s, c, y, w, sc = make_batch(data, rows[i : i + bs * 4], origins[i : i + bs * 4])
            loss, d = masked_loss(model(h, f, s, c), y, w, sc, scale_ref)
            tot += float(loss) * float(d)
            den += float(d)
    return tot / max(den, 1.0)


def train_model(
    data: SeqData,
    model_name: str,
    hparams: dict | None = None,
    cfg: TrainConfig | None = None,
    model_cls=None,
    log=print,
    train_origins=TRAIN_ORIGINS,
    val_origin: int = VAL_ORIGIN,
    epoch_callback=None,
):
    """Train on `train_origins`, early-stop on `val_origin`. Returns (model, history DataFrame, info dict).
    `epoch_callback(epoch, val_loss)` runs after every epoch; an exception it raises (e.g. optuna.TrialPruned)
    propagates to the caller.
    """
    cfg = cfg or TrainConfig()
    hparams = dict(hparams or {})
    seed_everything(cfg.seed)
    model_cls = model_cls or load_model_class(model_name)
    model = SeqWrapper(model_cls, data.n_hist, data.n_future, data.n_static_num, data.cat_sizes, **hparams)
    dev = data.y.device
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    tr_rows, tr_orig = window_index(data.n, train_origins)
    va_rows, va_orig = window_index(data.n, [val_origin])
    with torch.no_grad():
        ref = []
        for i in range(0, len(tr_rows), 65536):
            *_, sc = make_batch(data, tr_rows[i : i + 65536], tr_orig[i : i + 65536])
            ref.append(sc)
        scale_ref = float(torch.cat(ref).mean())

    gen = torch.Generator().manual_seed(cfg.seed)
    best, best_state, best_epoch, bad, hist = math.inf, None, -1, 0, []
    t_start = time.time()
    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(tr_rows), generator=gen)
        tot, den = 0.0, 0.0
        for i in range(0, len(perm), cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            h, f, s, c, y, w, sc = make_batch(data, tr_rows[b], tr_orig[b])
            loss, d = masked_loss(model(h, f, s, c), y, w, sc, scale_ref)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            tot += float(loss.detach()) * float(d)
            den += float(d)
        tr_loss = tot / max(den, 1.0)
        va_loss = _evaluate(model, data, va_rows, va_orig, scale_ref, cfg.batch_size)
        secs = time.time() - t0
        hist.append(dict(epoch=epoch, train_loss=tr_loss, val_loss=va_loss, seconds=secs))
        log(f"epoch {epoch:3d}  train {tr_loss:.5f}  val {va_loss:.5f}  {secs:.1f}s")
        if not math.isfinite(tr_loss):
            raise FloatingPointError(f"training loss is {tr_loss} at epoch {epoch}")
        if epoch_callback is not None:
            epoch_callback(epoch, va_loss)
        if va_loss < best - cfg.min_delta:
            best, best_epoch, bad = va_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    info = dict(
        epochs=len(hist),
        best_epoch=best_epoch,
        best_val_loss=best,
        train_time_s=time.time() - t_start,
        scale_ref=scale_ref,
        n_train_windows=int(len(tr_rows)),
        n_val_windows=int(len(va_rows)),
    )
    return model, pd.DataFrame(hist), info


def predict_test(model, data: SeqData, bs: int = 4096) -> np.ndarray:
    """[N, 7] forecasts in sale units for the test week (origin 89), clipped at 0."""
    return predict_origin(model, data, TEST_ORIGIN, bs)


def predict_origin(model, data: SeqData, origin: int, bs: int = 4096) -> np.ndarray:
    """[N, 7] forecasts in sale units at any origin (history days <= origin only), clipped at 0."""
    rows, origins = window_index(data.n, [origin])
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            h, f, s, c, _y, _w, sc = make_batch(data, rows[i : i + bs], origins[i : i + bs])
            out.append((model(h, f, s, c) * sc[:, None]).clamp_min(0).cpu())
    return torch.cat(out).numpy()


def n_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def run(
    ds: Dataset,
    model_name: str,
    variant: str,
    slice_: str = "dev",
    hparams: dict | None = None,
    cfg: TrainConfig | None = None,
    device: str | None = None,
    log=print,
) -> dict:
    """One grid cell: build data, train, predict the test week, write predictions/run.json/history.csv."""
    t0 = time.time()
    cfg = cfg or TrainConfig()
    dev = pick_device(device)
    if variant == "recovered" and not recovered_path(ds.name).exists():
        raise FileNotFoundError(f"{recovered_path(ds.name)} missing; run scripts/recover_demand.py")
    data = build_data(ds, variant, dev)
    log(f"{ds.name} {model_name} {variant} {slice_}: N={data.n} F={data.n_hist} Ff={data.n_future} device={dev}")
    model, history, info = train_model(data, model_name, hparams, cfg, log=log)
    yhat = predict_test(model, data)
    out = exp_dir(run_name(ds.name, model_name, variant, slice_))
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(
        dict(
            series_idx=np.repeat(data.series_idx, HORIZON).astype(np.int64),
            h=np.tile(np.arange(HORIZON), data.n).astype(np.int64),
            yhat=yhat.reshape(-1).astype(np.float64),
        )
    )
    pred.to_parquet(out / "predictions.parquet", index=False)
    history.to_csv(out / "history.csv", index=False)
    meta = dict(
        dataset=ds.name,
        model=model_name,
        variant=variant,
        slice=slice_,
        seed=cfg.seed,
        wall_time_s=round(time.time() - t0, 1),
        n_params=n_params(model),
        hparams=hparams or {},
        train_config=cfg.__dict__,
        device=str(dev),
        n_series=data.n,
        n_hist=data.n_hist,
        n_future=data.n_future,
        n_static=model.n_static,
        features=data.names,
        loss=LOSS_DOC,
        scaling=f"y / max(mean of 28 history days, {SCALE_FLOOR})",
        origins=dict(train=[min(TRAIN_ORIGINS), max(TRAIN_ORIGINS)], val=VAL_ORIGIN, test=TEST_ORIGIN),
        torch=torch.__version__,
        **info,
    )
    if variant == "recovered":
        rp = recovered_path(ds.name)
        meta["recovered_file"] = dict(
            path=str(rp), mtime=time.ctime(rp.stat().st_mtime), md5=hashlib.md5(rp.read_bytes()).hexdigest()
        )
    (out / "run.json").write_text(json.dumps(meta, indent=1, default=float))
    log(f"wrote {out}  wall {meta['wall_time_s']}s  best val {info['best_val_loss']:.5f} @ epoch {info['best_epoch']}")
    return meta
