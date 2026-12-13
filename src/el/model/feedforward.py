"""Feed-forward network (position-wise) di dalam blok Transformer."""

import torch
import torch.nn as nn

from el.model.neural_network import MLP


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int, activation: str, dropout: float):
        super().__init__()
        self.mlp = MLP(dim, [ff_dim], dim, activation=activation, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.mlp(x))
