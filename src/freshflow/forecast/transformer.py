"""Transformer forecaster implementing the SeqForecaster interface."""

from __future__ import annotations

import torch
from torch import nn

from freshflow.contracts import HIST, HORIZON


class TransformerForecaster(nn.Module):
    def __init__(
        self,
        n_hist: int,
        n_future: int,
        n_static: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        d_ff: int | None = None,
        n_dec_layers: int = 1,
        max_hist: int = HIST,
        horizon: int = HORIZON,
        **kw,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        d_ff = d_ff or 2 * d_model
        self.n_hist, self.n_future, self.n_static = n_hist, n_future, n_static
        self.max_hist, self.horizon = max_hist, horizon

        self.hist_proj = nn.Linear(n_hist, d_model)
        self.day_pos = nn.Parameter(torch.zeros(max_hist, d_model))
        self.static_proj = nn.Linear(n_static, d_model) if n_static > 0 else None
        self.static_tok = nn.Parameter(torch.zeros(1, 1, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, n_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )

        self.horizon_emb = nn.Parameter(torch.zeros(horizon, d_model))
        self.future_proj = nn.Linear(n_future, d_model) if n_future > 0 else None
        dec_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, d_ff, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, n_dec_layers, norm=nn.LayerNorm(d_model))

        self.head = nn.Linear(d_model, 1)

        for p in (self.day_pos, self.static_tok, self.horizon_emb):
            nn.init.normal_(p, std=0.02)

    def forward(self, hist: torch.Tensor, future: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        B, L, _ = hist.shape
        if L > self.max_hist:
            raise ValueError(f"history length {L} > max_hist {self.max_hist}; pass max_hist=")

        pos = self.day_pos[:L].flip(0)
        x = self.hist_proj(hist) + pos

        s = self.static_tok.expand(B, 1, -1)
        if self.static_proj is not None:
            s_emb = self.static_proj(static).unsqueeze(1)
            s = s + s_emb
        else:
            s_emb = 0.0
        memory = self.encoder(torch.cat([s, x], dim=1))

        q = self.horizon_emb.unsqueeze(0).expand(B, -1, -1) + s_emb
        if self.future_proj is not None:
            q = q + self.future_proj(future)
        h = self.decoder(q, memory)
        return self.head(h).squeeze(-1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
