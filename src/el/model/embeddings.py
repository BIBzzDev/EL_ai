"""Token embedding + positional embedding."""

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Mengubah token ID menjadi vektor (representasi numerik setiap token)."""

    def __init__(self, vocab_size: int, dim: int, pad_id: int):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedding.weight[pad_id].zero_()

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(idx)


class PositionalEmbedding(nn.Module):
    """Embedding posisi yang dipelajari: memberi tahu model urutan token."""

    def __init__(self, context_length: int, dim: int):
        super().__init__()
        self.context_length = context_length
        self.embedding = nn.Embedding(context_length, dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, seq_len: int, device) -> torch.Tensor:
        if seq_len > self.context_length:
            raise ValueError(f"Panjang urutan {seq_len} melebihi context_length {self.context_length}.")
        positions = torch.arange(seq_len, device=device)
        return self.embedding(positions)


class ModelEmbeddings(nn.Module):
    """Gabungan: token embedding + positional embedding -> representasi konteks awal."""

    def __init__(self, vocab_size: int, dim: int, context_length: int, pad_id: int, dropout: float):
        super().__init__()
        self.token = TokenEmbedding(vocab_size, dim, pad_id)
        self.position = PositionalEmbedding(context_length, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, t = idx.shape
        x = self.token(idx) + self.position(t, idx.device).unsqueeze(0)
        return self.dropout(x)
