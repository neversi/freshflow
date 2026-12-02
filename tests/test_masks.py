import numpy as np
import pytest

from freshflow.contracts import SHAPES, classify_shapes
from freshflow.masks import m_pub, m_real, mimic_missing


def _toy_stockout(n=400, d=90, seed=1):
    rng = np.random.default_rng(seed)
    so = np.zeros((n, d, 16), bool)
    cens = rng.random((n, d)) < 0.4
    start = rng.integers(0, 16, size=(n, d))
    so[cens] = np.arange(16)[None, :] >= start[cens][:, None]
    whole = cens & (rng.random((n, d)) < 0.2)
    so[whole] = True
    return so


def _mix(hide):
    s = classify_shapes(hide)
    c = s >= 0
    return {k: (s == i).sum() / c.sum() for i, k in enumerate(SHAPES)}


def test_m_pub_only_on_clean_days_and_at_least_six_hours():
    so = _toy_stockout()
    hide = m_pub(so, 0.3, seed=0)
    assert not (hide.any(-1) & so.any(-1)).any()
    n_hidden = hide.sum(-1)
    assert n_hidden[n_hidden > 0].min() >= 6
    assert (m_pub(so, 0.3, seed=0) == hide).all()
    assert not (m_pub(so, 0.3, seed=1) == hide).all()


def test_m_pub_shapes_are_whole_end_or_start():
    hide = m_pub(np.zeros((300, 90, 16), bool), 0.3, seed=0)
    mix = _mix(hide)
    assert mix["several_blocks"] == 0 and mix["interior_block"] == 0


def test_m_pub_on_fully_observed_series_gives_about_a_third_each():
    mix = _mix(m_pub(np.zeros((5000, 90, 16), bool), 0.3, seed=0))
    assert mix["whole_day"] == pytest.approx(0.34, abs=0.02)
    assert mix["end_block"] == pytest.approx(0.35, abs=0.02)
    assert mix["start_block"] == pytest.approx(0.31, abs=0.02)


def test_mimic_missing_rng_matches_global_numpy_stream():
    ts = np.where(_toy_stockout(50, 30), np.nan, 0.0)
    np.random.seed(7)
    a = mimic_missing(ts, p=0.3, max_missing_patch=7, min_missing_patch=3)
    b = mimic_missing(ts, p=0.3, max_missing_patch=7, min_missing_patch=3, rng=np.random.RandomState(7))
    assert (a == b).all()


def test_m_pub_apply_to_and_odd_length():
    so = _toy_stockout(100, 45)
    win = np.zeros((100, 45), bool)
    win[:, -14:] = True
    hide = m_pub(so, 0.3, seed=0, apply_to=win)
    assert hide.shape == so.shape
    assert not hide[:, :-14].any() and hide[:, -14:].any()


def test_m_real_every_clean_day_gets_a_pattern_from_its_decile():
    so = _toy_stockout()
    dec = np.repeat(np.arange(10), 40)
    so[dec == 3] &= np.arange(16) >= 12
    hide = m_real(so, dec, seed=0)
    clean = ~so.any(-1)
    assert (hide.any(-1) == clean).all()
    assert not hide[dec == 3][..., :12].any()
    for g in range(10):
        pool = {r.tobytes() for r in so[dec == g][so[dec == g].any(-1)]}
        placed = hide[dec == g][clean[dec == g]]
        assert all(r.tobytes() in pool for r in placed[:200])
    assert (m_real(so, dec, seed=0) == hide).all()


def test_m_real_reproduces_pool_shape_mix():
    so = _toy_stockout(2000)
    dec = np.repeat(np.arange(10), 200)
    real = _mix(so)
    sim = _mix(m_real(so, dec, seed=0))
    for k in SHAPES:
        assert sim[k] == pytest.approx(real[k], abs=0.02)
