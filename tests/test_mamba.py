"""Tests for the Mamba forecaster."""

import pytest
import torch

from freshflow.contracts import HIST, HORIZON
from freshflow.forecast.mamba import MambaBlock, MambaForecaster

MPS = torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS else [])
REF = dict(n_hist=12, n_future=11, n_static=8)


def _batch(B, F, Ff, S, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, HIST, F, generator=g).to(device),
        torch.randn(B, HORIZON, Ff, generator=g).to(device),
        torch.randn(B, S, generator=g).to(device),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("B,F,Ff,S", [(1, 1, 1, 1), (4, 12, 11, 8), (32, 30, 11, 0), (7, 5, 0, 3)])
def test_shape(device, B, F, Ff, S):
    torch.manual_seed(0)
    m = MambaForecaster(F, Ff, S, some_unknown_hparam=123).to(device)
    y = m(*_batch(B, F, Ff, S, device))
    assert y.shape == (B, HORIZON)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("device", DEVICES)
def test_backward_finite(device):
    torch.manual_seed(0)
    m = MambaForecaster(**REF).to(device)
    y = m(*_batch(32, 12, 11, 8, device))
    y.pow(2).mean().backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
    assert sum(p.grad.abs().sum().item() for p in m.parameters()) > 0


def test_block_is_causal():
    torch.manual_seed(0)
    blk = MambaBlock(16, d_state=8, expand=2, d_conv=4).eval()
    u = torch.randn(3, HIST, 16)
    t0 = 10
    v = u.clone()
    v[:, t0 + 1 :] = torch.randn_like(v[:, t0 + 1 :]) * 5
    a, b = blk(u), blk(v)
    assert torch.allclose(a[:, : t0 + 1], b[:, : t0 + 1], atol=1e-6)
    assert not torch.allclose(a[:, t0 + 1 :], b[:, t0 + 1 :], atol=1e-3)


def test_encoder_stack_is_causal():
    torch.manual_seed(0)
    m = MambaForecaster(**REF, n_layers=3).eval()
    h, _, _ = _batch(2, 12, 11, 8)
    h2 = h.clone()
    h2[:, 20:] += 3.0
    a, b = m.encode(h), m.encode(h2)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-6)


def test_overfits_tiny_batch():
    torch.manual_seed(0)
    device = "mps" if MPS else "cpu"
    hist, fut, stat = _batch(32, 12, 11, 8, device, seed=1)
    y = (hist[:, -7:, 0] + 0.5 * fut[..., 0] + stat[:, :1]).detach()
    m = MambaForecaster(**REF, dropout=0.0).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(m(hist, fut, stat), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    drop = 1 - losses[-1] / losses[0]
    print(f"overfit: loss {losses[0]:.4f} -> {losses[-1]:.4f} (drop {drop:.1%})")
    assert drop > 0.8


def test_compiled_scan_matches_eager_scan():
    """The torch.compile'd scan used on CUDA gives the eager scan's output and gradients."""
    import torch

    from freshflow.forecast.mamba import MambaBlock, compiled_scan

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator(device="cpu").manual_seed(0)
    B, L, Di, N = 4, 28, 8, 4
    x = torch.randn(B, L, Di, generator=g).to(dev).requires_grad_()
    delta = (torch.rand(B, L, Di, generator=g) * 0.1).to(dev)
    A = -torch.arange(1, N + 1).float().repeat(Di, 1).to(dev)
    Bm, Cm = torch.randn(B, L, N, generator=g).to(dev), torch.randn(B, L, N, generator=g).to(dev)
    y1 = MambaBlock.selective_scan(x, delta, A, Bm, Cm)
    (gx1,) = torch.autograd.grad(y1.sum(), x)
    y2 = compiled_scan()(x, delta, A, Bm, Cm)
    (gx2,) = torch.autograd.grad(y2.sum(), x)
    torch.testing.assert_close(y1, y2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(gx1, gx2, rtol=1e-4, atol=1e-5)


def test_block_uses_compiled_scan_only_on_cuda():
    import torch

    from freshflow.forecast.mamba import use_compiled_scan

    assert use_compiled_scan(torch.device("cpu")) is False
    assert use_compiled_scan(torch.device("mps")) is False
    assert use_compiled_scan(torch.device("cuda")) is True
