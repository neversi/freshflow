"""Mamba (selective state-space) forecaster in pure PyTorch."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class MambaBlock(nn.Module):
    """Selective SSM block (no residual / norm; see `ResidualMamba`)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        dt_rank: int | None = None,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ):
        super().__init__()
        self.d_inner = d_inner = expand * d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.dt_rank = dt_rank = dt_rank or math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))

        dt = torch.exp(torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = dt.clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        nn.init.uniform_(self.dt_proj.weight, -(dt_rank**-0.5), dt_rank**-0.5)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        """u: [B, L, d_model] -> [B, L, d_model]."""
        L = u.shape[1]
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = self.conv1d(x.transpose(1, 2))[..., :L].transpose(1, 2)
        x = F.silu(x)

        dt, Bm, Cm = self.x_proj(x).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log)

        scan = compiled_scan() if use_compiled_scan(x.device) else self.selective_scan
        y = scan(x, delta, A, Bm, Cm)
        y = y + x * self.D
        return self.out_proj(y * F.silu(z))

    @staticmethod
    def selective_scan(x, delta, A, Bm, Cm):
        """Sequential scan. x, delta: [B, L, Di]; A: [Di, N]; Bm, Cm: [B, L, N] -> y [B, L, Di]."""
        dA = torch.exp(delta.unsqueeze(-1) * A)
        dBx = (delta * x).unsqueeze(-1) * Bm.unsqueeze(2)
        h = torch.zeros_like(dA[:, 0])
        ys = []
        for t in range(x.shape[1]):
            h = dA[:, t] * h + dBx[:, t]
            ys.append(torch.einsum("bdn,bn->bd", h, Cm[:, t]))
        return torch.stack(ys, dim=1)


_COMPILED = None


def use_compiled_scan(device: torch.device) -> bool:
    """torch.compile fuses the 28-step scan into a few kernels (measured 22x faster fwd+bwd on an L4, Nov 2026).
    CUDA only: MPS/CPU keep the eager loop.
    """
    return torch.device(device).type == "cuda"


def compiled_scan():
    """The selective scan compiled once per process (same maths as MambaBlock.selective_scan)."""
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = torch.compile(MambaBlock.selective_scan, dynamic=True)
    return _COMPILED


class ResidualMamba(nn.Module):
    def __init__(self, d_model: int, dropout: float, **block_kw):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mixer = MambaBlock(d_model, **block_kw)
        self.drop = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return u + self.drop(self.mixer(self.norm(u)))


class MambaForecaster(nn.Module):
    """Stack of Mamba blocks over the 28 history days + per-horizon MLP head. Unknown kwargs are ignored."""

    def __init__(
        self,
        n_hist: int,
        n_future: int,
        n_static: int,
        d_model: int = 64,
        d_state: int = 16,
        n_layers: int = 2,
        expand: int = 2,
        d_conv: int = 4,
        dropout: float = 0.1,
        horizon: int = 7,
        **kw,
    ):
        super().__init__()
        self.n_hist, self.n_future, self.n_static, self.horizon = n_hist, n_future, n_static, horizon

        self.in_proj = nn.Linear(n_hist, d_model)
        self.layers = nn.ModuleList(
            ResidualMamba(d_model, dropout, d_state=d_state, expand=expand, d_conv=d_conv) for _ in range(n_layers)
        )
        self.norm_f = nn.RMSNorm(d_model)

        self.fut_proj = nn.Linear(n_future, d_model) if n_future > 0 else None
        self.stat_proj = nn.Linear(n_static, d_model) if n_static > 0 else None
        self.h_emb = nn.Parameter(torch.randn(horizon, d_model) * 0.02)

        n_in = d_model * (2 + (self.stat_proj is not None))
        self.head = nn.Sequential(nn.Linear(n_in, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def encode(self, hist: torch.Tensor) -> torch.Tensor:
        """hist [B, L, F] -> per-step representation [B, L, d_model] (causal in time)."""
        u = self.in_proj(hist)
        for layer in self.layers:
            u = layer(u)
        return self.norm_f(u)

    def forward(self, hist: torch.Tensor, future: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        B = hist.shape[0]
        h_last = self.encode(hist)[:, -1]
        f = self.h_emb.expand(B, -1, -1)
        if self.fut_proj is not None:
            f = f + self.fut_proj(future)
        parts = [h_last.unsqueeze(1).expand(-1, self.horizon, -1), f]
        if self.stat_proj is not None:
            parts.append(self.stat_proj(static).unsqueeze(1).expand(-1, self.horizon, -1))
        return self.head(torch.cat(parts, dim=-1)).squeeze(-1)
