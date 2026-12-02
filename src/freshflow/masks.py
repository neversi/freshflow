"""Hide-masks: which hours of a clean day to hide when testing a recovery estimator."""

from __future__ import annotations

import numpy as np

from .contracts import N_HOURS

PUB_CHUNK_DAYS = 30
PUB_MAX_MISSING_PATCH = 7
PUB_MIN_MISSING_PATCH = 3


def mimic_missing(patch_ts, p=0.5, max_missing_patch=7, min_missing_patch=3, rng=None):
    """patch_ts: float [batch, n_days, 16] with NaN at already-missing (stockout) hours."""
    rng = np.random if rng is None else rng
    patch_len = patch_ts.shape[-1]
    patch_num = patch_ts.shape[1]
    batch_size = patch_ts.shape[0]
    patch_time = np.arange(patch_len)[None, None, :]
    patch_missing_cnt = np.isnan(patch_ts).sum(axis=-1, keepdims=True)
    non_missing_idx = patch_missing_cnt == 0
    non_missing_cumsum = np.zeros_like(non_missing_idx.astype(int))
    sum_vec = np.zeros_like(non_missing_idx[:, 0].astype(int))
    conti_idx = np.zeros_like(non_missing_idx)
    for i in range(patch_num):
        sum_vec = np.where(non_missing_idx[:, i], sum_vec, 0)
        sum_vec = sum_vec + non_missing_idx[:, i].astype(int)
        non_missing_cumsum[:, i] = sum_vec.copy()
        if i > max_missing_patch:
            conti_len = rng.randint(low=min_missing_patch, high=max_missing_patch + 1, size=sum_vec.shape)
            conti_len = np.where((conti_len < sum_vec) & (rng.rand(*sum_vec.shape) < p / 10), conti_len, 0)
            conti_tmp = np.arange(batch_size * max_missing_patch).reshape(batch_size, max_missing_patch, 1)
            conti_tmp = max_missing_patch - (conti_tmp - conti_tmp[:, 0:1])
            conti_tmp = (conti_tmp <= conti_len[:, None]) & (conti_tmp > 1)
            conti_idx[:, i - max_missing_patch + 1 : i + 1] = (
                conti_idx[:, i - max_missing_patch + 1 : i + 1] | conti_tmp
            )

    intra_rand_idx = (rng.rand(*patch_missing_cnt.shape) < p) & non_missing_idx
    patch_missing_start_time = rng.randint(low=0, high=int(patch_len * (1 - p)), size=patch_missing_cnt.shape)
    patch_missing_end_time = patch_len - patch_missing_start_time
    intra_missing_idx_front = patch_time >= patch_missing_start_time
    intra_missing_idx_backend = patch_time <= patch_missing_end_time
    shape = list(intra_missing_idx_front.shape)
    shape[-1] = 1
    intra_missing_idx = np.where(rng.rand(*shape) <= 0.5, intra_missing_idx_front, intra_missing_idx_backend)
    intra_idx = intra_rand_idx & intra_missing_idx

    sample_idx = intra_idx | conti_idx

    patch_ts_missing = np.where(sample_idx, np.nan, patch_ts)
    valid_idx = ~np.isnan(patch_ts) & np.isnan(patch_ts_missing)
    return valid_idx


def _apply_to(stockout: np.ndarray, apply_to) -> np.ndarray:
    clean = ~stockout.any(-1)
    return clean if apply_to is None else clean & np.asarray(apply_to, bool)


def m_pub(stockout, missing_rate: float = 0.3, seed: int = 0, apply_to=None) -> np.ndarray:
    """Publisher's mask on a stockout array [N, D, 16] -> hide [N, D, 16] (only on clean days)."""
    so = np.asarray(stockout, bool)
    n, d, hrs = so.shape
    assert hrs == N_HOURS
    pad = (-d) % PUB_CHUNK_DAYS
    ts = np.where(so, np.nan, 0.0)
    if pad:
        ts = np.concatenate([np.full((n, pad, hrs), np.nan), ts], axis=1)
    chunks = ts.reshape(-1, PUB_CHUNK_DAYS, hrs)
    hide = mimic_missing(
        chunks,
        p=missing_rate,
        max_missing_patch=PUB_MAX_MISSING_PATCH,
        min_missing_patch=PUB_MIN_MISSING_PATCH,
        rng=np.random.RandomState(seed),
    )
    hide = hide.reshape(n, d + pad, hrs)[:, pad:]
    return hide & _apply_to(so, apply_to)[..., None]


def sample_real_patterns(pool: np.ndarray, pool_group: np.ndarray, group: np.ndarray, seed: int = 0) -> np.ndarray:
    """Flat helper: for each target row (group[M]) draw uniformly, with replacement, one pattern from pool[K, 16]
    whose pool_group equals the target's group. Groups are processed in sorted order with one Generator(seed).
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((len(group), pool.shape[-1]), bool)
    for g in np.unique(group):
        tgt = np.flatnonzero(group == g)
        src = np.flatnonzero(pool_group == g)
        if len(src) == 0:
            raise ValueError(f"no censored day in group {g} to sample from")
        out[tgt] = pool[src[rng.integers(0, len(src), size=len(tgt))]]
    return out


def m_real(stockout, decile, seed: int = 0, apply_to=None) -> np.ndarray:
    """Real-shape mask on a stockout array [N, D, 16] -> hide [N, D, 16]."""
    so = np.asarray(stockout, bool)
    dec = np.broadcast_to(np.asarray(decile)[:, None], so.shape[:2])
    cens = so.any(-1)
    tgt = _apply_to(so, apply_to)
    hide = np.zeros_like(so)
    hide[tgt] = sample_real_patterns(so[cens], dec[cens], dec[tgt], seed)
    return hide
