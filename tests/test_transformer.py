"""Tests for the Transformer forecaster."""

import pytest
import torch

from freshflow.contracts import HIST, HORIZON
from freshflow.forecast.transformer import TransformerForecaster, n_params

DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
REF = dict(n_hist=12, n_future=11, n_static=8)


def _batch(B, F, Ff, S, device, L=HIST, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, L, F, generator=g).to(device),
        torch.randn(B, HORIZON, Ff, generator=g).to(device),
        torch.randn(B, S, generator=g).to(device),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("F,Ff,S", [(1, 1, 1), (12, 11, 8), (28, 4, 0), (5, 0, 3), (2, 7, 30)])
@pytest.mark.parametrize("B", [1, 3, 32])
def test_shape(device, F, Ff, S, B):
    torch.manual_seed(0)
    m = TransformerForecaster(F, Ff, S).to(device)
    for train in (True, False):
        m.train(train)
        with torch.set_grad_enabled(train):
            y = m(*_batch(B, F, Ff, S, device))
        assert y.shape == (B, HORIZON)
        assert y.device.type == device
        assert torch.isfinite(y).all()


def test_unknown_hparams_ignored_and_hparams_used():
    m = TransformerForecaster(**REF, d_model=32, n_heads=2, n_layers=1, dropout=0.0, lr=1e-3, batch_size=256, foo="x")
    assert len(m.encoder.layers) == 1
    assert m.hist_proj.out_features == 32


def test_shorter_and_longer_history():
    m = TransformerForecaster(**REF, max_hist=90).eval()
    for L in (7, 28, 90):
        h, f, s = _batch(4, 12, 11, 8, "cpu", L=L)
        assert m(h, f, s).shape == (4, HORIZON)
    with pytest.raises(ValueError):
        TransformerForecaster(**REF)(*_batch(2, 12, 11, 8, "cpu", L=HIST + 1))


@pytest.mark.parametrize("device", DEVICES)
def test_backward_finite_grads(device):
    torch.manual_seed(0)
    m = TransformerForecaster(**REF).to(device)
    h, f, s = _batch(16, 12, 11, 8, device)
    loss = (m(h, f, s) - torch.randn(16, HORIZON).to(device)).pow(2).mean()
    loss.backward()
    grads = [p.grad for p in m.parameters()]
    assert all(g is not None for g in grads), "every parameter must receive a gradient"
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0


def test_future_and_static_reach_output():
    torch.manual_seed(0)
    m = TransformerForecaster(**REF).eval()
    h, f, s = _batch(4, 12, 11, 8, "cpu")
    y = m(h, f, s)
    assert not torch.allclose(y, m(h, f + 1.0, s))
    assert not torch.allclose(y, m(h, f, s + 1.0))
    assert not torch.allclose(y, m(h + 1.0, f, s))


def test_overfit_tiny_batch():
    """Loss on a fixed 32-sample synthetic batch must drop by > 80 % in 200 Adam steps (cpu, dropout 0)."""
    torch.manual_seed(0)
    m = TransformerForecaster(**REF, dropout=0.0)
    h, f, s = _batch(32, 12, 11, 8, "cpu", seed=1)
    y = h[:, -7:, 0] + 0.5 * f[..., 0] + 0.3 * s[:, :1]
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    losses = []
    for _ in range(200):
        opt.zero_grad()
        loss = (m(h, f, s) - y).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    drop = 1 - losses[-1] / losses[0]
    print(f"\noverfit: loss {losses[0]:.4g} -> {losses[-1]:.3g} (drop {drop:.1%})")
    assert drop > 0.8


def test_param_count_reference():
    m = TransformerForecaster(**REF)
    n = n_params(m)
    print(f"\nTransformerForecaster(F=12, Ff=11, S=8, defaults) n_params = {n:,}")
    assert 10_000 < n < 500_000
