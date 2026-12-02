"""GRU forecaster implementing the SeqForecaster interface."""

from __future__ import annotations

import torch
from torch import nn


class GRUForecaster(nn.Module):
    def __init__(
        self,
        n_hist: int,
        n_future: int,
        n_static: int,
        hidden: int = 64,
        layers: int = 1,
        head_hidden: int = 128,
        dropout: float = 0.1,
        horizon: int = 7,
    ):
        super().__init__()
        self.inp = nn.Linear(n_hist, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden + horizon * n_future + n_static, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, horizon),
        )

    def forward(self, hist: torch.Tensor, future: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(torch.relu(self.inp(hist)))
        z = torch.cat([h[-1], future.flatten(1), static], -1)
        return self.head(z)
