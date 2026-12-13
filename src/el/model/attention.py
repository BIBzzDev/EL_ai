"""Multi-head causal self-attention (Query, Key, Value)."""

import math

import torch
import torch.nn as nn

from el.model.neural_network import Linear


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, context_length: int, dropout: float):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("embedding_dim harus habis dibagi num_heads.")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q_proj = Linear(dim, dim)   # Query
        self.k_proj = Linear(dim, dim)   # Key
        self.v_proj = Linear(dim, dim)   # Value
        self.out_proj = Linear(dim, dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        # Causal mask: posisi i hanya boleh melihat posisi <= i. True = boleh dilihat.
        mask = torch.tril(torch.ones(context_length, context_length, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, context_length, context_length), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h, d = self.num_heads, self.head_dim
        q = self.q_proj(x).view(b, t, h, d).transpose(1, 2)  # (B, H, T, D)
        k = self.k_proj(x).view(b, t, h, d).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, d).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d)  # (B, H, T, T)
        scores = scores.masked_fill(~self.causal_mask[:, :, :t, :t], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = torch.matmul(weights, v)                     # (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(b, t, c)  # gabungkan semua head
        return self.resid_dropout(self.out_proj(out))
