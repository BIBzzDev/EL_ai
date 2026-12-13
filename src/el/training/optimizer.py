"""Optimizer (gradient descent) dan jadwal learning rate."""

import math

import torch


def build_optimizer(model, tcfg: dict):
    """AdamW / Adam / SGD. Bias dan LayerNorm tidak dikenai weight decay."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or name.endswith("bias") else decay).append(p)
    wd = float(tcfg["weight_decay"])
    groups = [
        {"params": decay, "weight_decay": wd, "name": "decay"},
        {"params": no_decay, "weight_decay": 0.0, "name": "no_decay"},
    ]
    lr = float(tcfg["learning_rate"])
    kind = str(tcfg["optimizer"]).lower()
    if kind == "adamw":
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
    if kind == "adam":
        return torch.optim.Adam(groups, lr=lr, betas=(0.9, 0.95))
    if kind == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9)
    raise ValueError(f"Optimizer tidak dikenal: {kind}")


def apply_weight_decay(optimizer, tcfg: dict):
    """Terapkan weight_decay dari config saat ini (berguna setelah memuat optimizer state lama)."""
    wd = float(tcfg["weight_decay"])
    for g in optimizer.param_groups:
        g["weight_decay"] = wd if g.get("name") == "decay" else 0.0


def get_lr(step: int, total_steps: int, tcfg: dict) -> float:
    """Learning rate pada langkah ke-`step` (dihitung per run): warmup lalu cosine/konstan."""
    base = float(tcfg["learning_rate"])
    min_lr = float(tcfg["min_learning_rate"])
    warm = min(int(tcfg["warmup_steps"]), max(total_steps // 2, 0))
    if warm > 0 and step < warm:
        return base * (step + 1) / warm
    if str(tcfg["lr_schedule"]).lower() == "constant":
        return base
    progress = min(1.0, max(0.0, (step - warm) / max(1, total_steps - warm)))
    return min_lr + 0.5 * (base - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_lr(optimizer, lr: float):
    for g in optimizer.param_groups:
        g["lr"] = lr
