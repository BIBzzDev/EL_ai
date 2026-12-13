"""Sistem checkpoint: simpan/muat model, optimizer, epoch, config, tokenizer, riwayat training."""

import os
import time
from pathlib import Path

import torch

FORMAT_VERSION = 1


class CheckpointError(Exception):
    pass


class CheckpointManager:
    def __init__(self, checkpoint_dir, tokenizer_dir):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.tokenizer_dir = Path(tokenizer_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer_dir.mkdir(parents=True, exist_ok=True)

    def path(self, which: str) -> Path:
        if which not in ("best", "last"):
            raise CheckpointError("Checkpoint harus 'best' atau 'last'.")
        return self.checkpoint_dir / f"{which}.pt"

    def exists(self, which: str) -> bool:
        return self.path(which).exists()

    def save(self, which, model, optimizer, tokenizer, cfg, state):
        """Simpan secara atomik (tulis ke file sementara lalu ganti)."""
        payload = {
            "format_version": FORMAT_VERSION,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "epoch": int(state["epoch"]),
            "global_step": int(state["global_step"]),
            "best_val_loss": float(state["best_val_loss"]),
            "history": state["history"],
            "config": {"model": dict(cfg["model"]), "tokenizer": dict(cfg["tokenizer"])},
            "tokenizer": tokenizer.to_dict(),
            "vocab_size": int(model.vocab_size),
            "num_parameters": int(model.num_parameters()),
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        target = self.path(which)
        tmp = target.with_suffix(".tmp")
        try:
            torch.save(payload, tmp)
            os.replace(tmp, target)
        except OSError as e:
            raise CheckpointError(f"Gagal menyimpan checkpoint ke {target}: {e}")

    def save_tokenizer(self, tokenizer):
        tokenizer.save(self.tokenizer_dir / "vocab.json")

    def load(self, which, device="cpu") -> dict:
        target = self.path(which)
        if not target.exists():
            raise CheckpointError(
                f"Checkpoint '{which}' tidak ditemukan di {target}. Jalankan 'python main.py train' dulu."
            )
        try:
            try:
                data = torch.load(target, map_location=device, weights_only=True)
            except TypeError:  # PyTorch lama tanpa argumen weights_only
                data = torch.load(target, map_location=device)
            except Exception:
                # Fallback untuk versi PyTorch yang menolak sebagian tipe data aman.
                # Hanya muat file buatan Anda sendiri dengan cara ini.
                data = torch.load(target, map_location=device, weights_only=False)
        except Exception as e:
            raise CheckpointError(f"Checkpoint {target} rusak atau tidak bisa dibaca: {e}")
        for key in ("model_state", "optimizer_state", "epoch", "config", "tokenizer"):
            if key not in data:
                raise CheckpointError(f"Checkpoint {target} tidak lengkap (kunci '{key}' hilang).")
        return data
