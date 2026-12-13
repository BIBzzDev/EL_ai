"""Satu blok Transformer decoder: LayerNorm -> attention -> residual -> LayerNorm -> FFN -> residual."""

import torch
import torch.nn as nn

from el.model.attention import MultiHeadSelfAttention
from el.model.feedforward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, context_length: int, ff_dim: int,
                 activation: str, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, context_length, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, ff_dim, activation, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))   # residual connection
        x = x + self.ffn(self.ln2(x))    # residual connection
        return x
