import numpy as np

from freshflow.decision import K_GRID, min_cost, simulate, store_sums, waste_at_lost


def test_waste_at_lost_interpolates_along_the_curve_without_choosing_k():
    lost = np.array([20.0, 0.0])
    waste = np.array([0.0, 40.0])
    assert np.isclose(waste_at_lost(waste, lost, 10.0), 20.0)
    assert np.isnan(waste_at_lost(waste, lost, 25.0))
    w = np.array([[0.0, 40.0], [0.0, 20.0]])
    l = np.array([[20.0, 0.0], [20.0, 0.0]])
    assert np.allclose(waste_at_lost(w, l, 10.0), [20.0, 10.0])


def test_store_sums_add_up_to_the_pooled_curve():
    y = np.array([2.0, 4.0, 1.0])
    yhat = np.array([3.0, 2.0, 1.0])
    store_row = np.array([0, 1, 1])
    ks = (1.0, 2.0)
    W, L, D = store_sums(y, yhat, store_row, 2, ks)
    assert W.shape == L.shape == (2, 2) and D.shape == (2,)
    c = simulate(y, yhat, ks=ks)
    assert np.allclose(100 * W.sum(0) / D.sum(), c.waste_pct) and np.allclose(100 * L.sum(0) / D.sum(), c.lost_pct)


def test_k_grid_is_wide_enough_for_a_service_level_comparison():
    assert min(K_GRID) <= 0.8 and max(K_GRID) >= 1.5


def test_simulate_hand_case():
    y = np.array([2.0, 4.0])
    yhat = np.array([3.0, 2.0])
    c = simulate(y, yhat, ks=(1.0, 2.0)).set_index("k")
    assert np.isclose(c.loc[1.0, "waste_pct"], 100 / 6) and np.isclose(c.loc[1.0, "lost_pct"], 200 / 6)
    assert np.isclose(c.loc[2.0, "waste_pct"], 400 / 6) and c.loc[2.0, "lost_pct"] == 0


def test_min_cost_prefers_overstock_when_lost_sales_expensive():
    y = np.array([2.0, 4.0])
    yhat = np.array([3.0, 2.0])
    c = simulate(y, yhat, ks=(1.0, 2.0))
    assert min_cost(c, 1.0)[1] == 1.0
    assert min_cost(c, 3.0)[1] == 2.0
