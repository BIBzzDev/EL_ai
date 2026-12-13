"""Language model: Transformer decoder sederhana (gaya GPT), autoregressive."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from el.model.embeddings import ModelEmbeddings
from el.model.transformer_block import TransformerBlock

IGNORE_INDEX = -100


class LanguageModel(nn.Module):
    def __init__(self, vocab_size: int, model_cfg: dict, pad_id: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.dim = int(model_cfg["embedding_dim"])
        self.context_length = int(model_cfg["context_length"])
        dropout = float(model_cfg["dropout"])

        self.embeddings = ModelEmbeddings(self.vocab_size, self.dim, self.context_length, self.pad_id, dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=self.dim,
                num_heads=int(model_cfg["num_heads"]),
                context_length=self.context_length,
                ff_dim=int(model_cfg["ff_dim"]),
                activation=str(model_cfg["activation"]),
                dropout=dropout,
            )
            for _ in range(int(model_cfg["num_layers"]))
        ])
        self.final_norm = nn.LayerNorm(self.dim)
        # Output layer memakai ulang matriks token embedding (weight tying) + bias sendiri.
        self.output_bias = nn.Parameter(torch.zeros(self.vocab_size))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        """idx: (B, T) token ID. Mengembalikan (logits (B,T,V), loss atau None)."""
        x = self.embeddings(idx)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = F.linear(x, self.embeddings.token.weight, self.output_bias)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=IGNORE_INDEX,
            )
        return logits, loss

    @torch.no_grad()
    def resize_vocab(self, new_size: int) -> None:
        """Perbesar embedding dan output layer saat vocabulary bertambah.

        Baris lama disalin persis (jadi pengetahuan lama tidak hilang). Baris untuk
        token baru diinisialisasi acak kecil dan bias-nya 0; keduanya akan dipelajari
        saat training lanjutan. Ukuran tidak boleh mengecil.
        """
        old = self.vocab_size
        new_size = int(new_size)
        if new_size < old:
            raise ValueError("Vocabulary tidak boleh mengecil; ID token lama harus tetap valid.")
        if new_size == old:
            return
        old_emb = self.embeddings.token.embedding
        device, dtype = old_emb.weight.device, old_emb.weight.dtype
        new_emb = nn.Embedding(new_size, self.dim, padding_idx=self.pad_id).to(device=device, dtype=dtype)
        nn.init.normal_(new_emb.weight, mean=0.0, std=0.02)
        new_emb.weight[:old] = old_emb.weight
        new_emb.weight[self.pad_id].zero_()
        self.embeddings.token.embedding = new_emb

        new_bias = torch.zeros(new_size, device=device, dtype=dtype)
        new_bias[:old] = self.output_bias
        self.output_bias = nn.Parameter(new_bias)
        self.vocab_size = new_size

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int = 0, eos_id: int = None, banned_ids=None) -> torch.Tensor:
        """Generate token satu per satu (autoregressive). Mendukung batch ukuran 1.

        temperature <= 0 -> greedy. top_k > 0 -> sampling hanya dari k token terbaik.
        """
        was_training = self.training
        self.eval()
        for _ in range(int(max_new_tokens)):
            idx_cond = idx[:, -self.context_length:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].clone()
            if banned_ids:
                logits[:, list(banned_ids)] = float("-inf")
            if temperature is None or temperature <= 0:
                next_id = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / float(temperature)
                if top_k and top_k > 0:
                    k = min(int(top_k), logits.size(-1))
                    kth = torch.topk(logits, k).values[:, -1].unsqueeze(-1)
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if eos_id is not None and idx.size(0) == 1 and int(next_id.item()) == int(eos_id):
                break
        self.train(was_training)
        return idx
