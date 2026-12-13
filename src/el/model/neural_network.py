"""Komponen neural network dasar, ditulis eksplisit.

- Linear : satu lapisan neuron. Setiap baris weight = satu neuron.
           Rumus: y = x @ W^T + b  (weights W dan biases b adalah parameter yang dilatih).
- get_activation : fungsi aktivasi (gelu, relu, tanh, silu).
- MLP : input layer -> hidden layer(s) -> output layer.

Forward propagation = memanggil forward() dari lapisan ke lapisan.
Backpropagation dihitung otomatis oleh autograd PyTorch ketika loss.backward()
dipanggil; gradien dihitung dengan aturan rantai dari loss kembali ke setiap
weight dan bias, lalu optimizer memperbarui nilainya.
"""

import torch
import torch.nn as nn


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True, init_std: float = 0.02):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, mean=0.0, std=init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(x, self.weight.t())
        if self.bias is not None:
            out = out + self.bias
        return out

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}"


def get_activation(name: str) -> nn.Module:
    name = str(name).lower()
    table = {"gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh, "silu": nn.SiLU}
    if name not in table:
        raise ValueError(f"Aktivasi tidak dikenal: {name!r}. Pilihan: {sorted(table)}")
    return table[name]()


class MLP(nn.Module):
    """Jaringan feed-forward: input layer -> hidden layers -> output layer."""

    def __init__(self, in_dim: int, hidden_dims, out_dim: int, activation: str = "gelu", dropout: float = 0.0):
        super().__init__()
        dims = [in_dim] + list(hidden_dims)
        layers = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers.append(Linear(a, b))
            layers.append(get_activation(activation))
            layers.append(nn.Dropout(dropout))
        layers.append(Linear(dims[-1], out_dim))  # output layer (tanpa aktivasi)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
