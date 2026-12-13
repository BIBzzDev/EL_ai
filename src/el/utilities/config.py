"""Pembaca dan validator konfigurasi (config/config.yaml)."""

from pathlib import Path

import yaml

PROJECT_ROOT = next(
    (parent for parent in Path(__file__).resolve().parents
     if (parent / "config" / "config.yaml").is_file()),
    Path.cwd(),
)
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

ACTIVATIONS = ("gelu", "relu", "tanh", "silu")
OPTIMIZERS = ("adamw", "adam", "sgd")
SCHEDULES = ("cosine", "constant")

REQUIRED_KEYS = {
    "paths": ["datasets_dir", "train_file", "validation_file", "test_file",
              "checkpoint_dir", "tokenizer_dir", "log_dir"],
    "tokenizer": ["max_vocab_size", "min_frequency", "lowercase"],
    "model": ["embedding_dim", "num_layers", "num_heads", "context_length",
              "ff_dim", "dropout", "activation"],
    "training": ["optimizer", "learning_rate", "min_learning_rate", "lr_schedule",
                 "warmup_steps", "weight_decay", "batch_size", "grad_accum_steps",
                 "epochs", "grad_clip", "patience", "log_every_epochs",
                 "loss_on_answer_only", "seed", "device"],
    "generation": ["checkpoint", "max_new_tokens", "temperature", "top_k"],
}


class ConfigError(Exception):
    """Konfigurasi tidak ditemukan atau tidak valid."""


def load_config(path=None) -> dict:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise ConfigError(f"File konfigurasi tidak ditemukan: {path}")
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError(f"YAML tidak valid di {path}: {e}")
    if not isinstance(cfg, dict):
        raise ConfigError(f"Isi {path} harus berupa pemetaan YAML (key: value).")
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    for section, keys in REQUIRED_KEYS.items():
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ConfigError(f"Bagian '{section}' tidak ada di config.yaml.")
        for key in keys:
            if key not in cfg[section]:
                raise ConfigError(f"Kunci '{section}.{key}' tidak ada di config.yaml.")

    m, t, tok, g = cfg["model"], cfg["training"], cfg["tokenizer"], cfg["generation"]

    def positive_int(section, name, value):
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ConfigError(f"{section}.{name} harus bilangan bulat > 0 (nilai: {value!r}).")

    for name in ("embedding_dim", "num_layers", "num_heads", "context_length", "ff_dim"):
        positive_int("model", name, m[name])
    if m["embedding_dim"] % m["num_heads"] != 0:
        raise ConfigError("model.embedding_dim harus habis dibagi model.num_heads.")
    if not 0 <= float(m["dropout"]) < 1:
        raise ConfigError("model.dropout harus di antara 0 dan 1.")
    if str(m["activation"]).lower() not in ACTIVATIONS:
        raise ConfigError(f"model.activation harus salah satu dari {ACTIVATIONS}.")

    for name in ("batch_size", "grad_accum_steps", "epochs", "log_every_epochs"):
        positive_int("training", name, t[name])
    if str(t["optimizer"]).lower() not in OPTIMIZERS:
        raise ConfigError(f"training.optimizer harus salah satu dari {OPTIMIZERS}.")
    if str(t["lr_schedule"]).lower() not in SCHEDULES:
        raise ConfigError(f"training.lr_schedule harus salah satu dari {SCHEDULES}.")
    if float(t["learning_rate"]) <= 0:
        raise ConfigError("training.learning_rate harus > 0.")
    if float(t["min_learning_rate"]) < 0 or float(t["min_learning_rate"]) > float(t["learning_rate"]):
        raise ConfigError("training.min_learning_rate harus 0..learning_rate.")
    if float(t["weight_decay"]) < 0 or float(t["grad_clip"]) < 0:
        raise ConfigError("training.weight_decay dan grad_clip tidak boleh negatif.")
    if int(t["warmup_steps"]) < 0 or int(t["patience"]) < 0:
        raise ConfigError("training.warmup_steps dan patience tidak boleh negatif.")
    if str(t["device"]).lower() not in ("auto", "cpu", "cuda"):
        raise ConfigError("training.device harus auto, cpu, atau cuda.")

    positive_int("tokenizer", "max_vocab_size", tok["max_vocab_size"])
    positive_int("tokenizer", "min_frequency", tok["min_frequency"])
    if tok["max_vocab_size"] < 16:
        raise ConfigError("tokenizer.max_vocab_size minimal 16.")

    if str(g["checkpoint"]).lower() not in ("best", "last"):
        raise ConfigError("generation.checkpoint harus 'best' atau 'last'.")
    positive_int("generation", "max_new_tokens", g["max_new_tokens"])
    if float(g["temperature"]) < 0:
        raise ConfigError("generation.temperature tidak boleh negatif.")
    if int(g["top_k"]) < 0:
        raise ConfigError("generation.top_k tidak boleh negatif.")


def get_path(cfg: dict, key: str) -> Path:
    """Ambil path dari cfg['paths'][key]; path relatif dihitung dari folder proyek."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else PROJECT_ROOT / p
