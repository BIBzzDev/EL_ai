"""Training engine: train baru dan resume, dengan validation, checkpoint, dan progress."""

import copy
import math
import random
import time

import torch

from el.evaluation.evaluator import evaluate_loss
from el.inference.generator import resolve_device
from el.model.language_model import LanguageModel, IGNORE_INDEX
from el.tokenizer.tokenizer import Tokenizer
from el.training.checkpoint import CheckpointManager
from el.training.dataset_io import load_examples, texts_of, save_manifest
from el.training.dataset_loader import ChatDataset, make_loader
from el.training.optimizer import build_optimizer, apply_weight_decay, get_lr, set_lr
from el.utilities.config import get_path

ARCH_KEYS = ("embedding_dim", "num_layers", "num_heads", "context_length", "ff_dim", "activation")


class TrainingError(Exception):
    pass


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}m{seconds % 60:02d}s" if seconds >= 60 else f"{seconds}s"


class Trainer:
    def __init__(self, cfg: dict, logger):
        self.cfg = cfg
        self.log = logger
        self.tcfg = cfg["training"]
        self.device = resolve_device(self.tcfg["device"])
        self.ckpt = CheckpointManager(get_path(cfg, "checkpoint_dir"), get_path(cfg, "tokenizer_dir"))

    # ---------- data ----------
    def _load_data(self):
        train = load_examples(get_path(self.cfg, "train_file"), self.log)
        val = load_examples(get_path(self.cfg, "validation_file"), self.log)
        return train, val

    def _loaders(self, tokenizer, train_ex, val_ex, context_length):
        answer_only = bool(self.tcfg["loss_on_answer_only"])
        bs = int(self.tcfg["batch_size"])
        train_ds = ChatDataset(train_ex, tokenizer, context_length)
        val_ds = ChatDataset(val_ex, tokenizer, context_length)
        if train_ds.num_truncated or val_ds.num_truncated:
            self.log.warning(f"[peringatan] {train_ds.num_truncated + val_ds.num_truncated} contoh lebih panjang "
                             f"dari context_length ({context_length}) dan dipotong.")
        return (make_loader(train_ds, tokenizer, bs, True, answer_only),
                make_loader(val_ds, tokenizer, bs, False, answer_only))

    # ---------- train baru ----------
    def new_run(self, force: bool = False):
        if self.ckpt.exists("last") and not force:
            raise TrainingError(
                "Sudah ada checkpoint. 'train' akan memulai dari nol dan menimpanya.\n"
                "  - Untuk melanjutkan belajar: python main.py resume\n"
                "  - Untuk tetap mulai dari nol: python main.py train --force")
        set_seed(int(self.tcfg["seed"]))
        train_ex, val_ex = self._load_data()

        tcfg_tok = self.cfg["tokenizer"]
        tokenizer = Tokenizer(tcfg_tok["lowercase"], tcfg_tok["max_vocab_size"], tcfg_tok["min_frequency"])
        cut = tokenizer.build_vocab(texts_of(train_ex))
        if cut:
            self.log.warning(f"[peringatan] {cut} token unik tidak masuk vocabulary karena batas "
                             f"tokenizer.max_vocab_size={tokenizer.max_vocab_size}.")

        model = LanguageModel(len(tokenizer), self.cfg["model"], tokenizer.pad_id).to(self.device)
        optimizer = build_optimizer(model, self.tcfg)
        state = {"epoch": 0, "global_step": 0, "best_val_loss": math.inf, "history": []}

        self.log.info(f"Train baru | train={len(train_ex)} val={len(val_ex)} | vocab={len(tokenizer)} | "
                      f"parameter={model.num_parameters():,} | device={self.device}")
        return self._fit(model, optimizer, tokenizer, train_ex, val_ex, int(self.tcfg["epochs"]), state)

    # ---------- resume ----------
    def resume(self, extra_epochs: int = None):
        ckpt = self.ckpt.load("last", self.device)
        tokenizer = Tokenizer.from_dict(ckpt["tokenizer"])

        # Arsitektur dikunci oleh checkpoint; dropout boleh diubah lewat config.
        model_cfg = dict(ckpt["config"]["model"])
        for key in ARCH_KEYS:
            if self.cfg["model"].get(key) != model_cfg.get(key):
                self.log.warning(f"[peringatan] model.{key} di config ({self.cfg['model'].get(key)}) berbeda dari "
                                 f"checkpoint ({model_cfg.get(key)}). Nilai checkpoint dipakai. "
                                 f"Ubah arsitektur = 'train --force'.")
        model_cfg["dropout"] = self.cfg["model"]["dropout"]
        self.cfg = copy.deepcopy(self.cfg)
        self.cfg["model"] = model_cfg

        set_seed(int(self.tcfg["seed"]) + int(ckpt["epoch"]))
        train_ex, val_ex = self._load_data()

        old_vocab = int(ckpt["vocab_size"])
        added, cut = tokenizer.update_vocab(texts_of(train_ex))
        model = LanguageModel(old_vocab, model_cfg, tokenizer.pad_id)
        model.load_state_dict(ckpt["model_state"])
        resized = False
        if len(tokenizer) > old_vocab:
            model.resize_vocab(len(tokenizer))
            resized = True
            self.log.info(f"Vocabulary bertambah {old_vocab} -> {len(tokenizer)} (+{added} token). "
                          f"Embedding dan output layer diperbesar; bobot lama dipertahankan.")
        if cut:
            self.log.warning(f"[peringatan] {cut} token baru tidak masuk karena batas tokenizer.max_vocab_size. "
                             f"Naikkan batas itu di config.yaml jika perlu.")
        model.to(self.device)

        optimizer = build_optimizer(model, self.tcfg)
        if resized:
            self.log.info("Optimizer state direset karena bentuk parameter berubah (bobot model tetap dipakai).")
        else:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state"])
                apply_weight_decay(optimizer, self.tcfg)
            except (ValueError, KeyError, RuntimeError) as e:
                self.log.warning(f"[peringatan] Optimizer state tidak bisa dimuat ({e}); dimulai ulang.")
                optimizer = build_optimizer(model, self.tcfg)

        train_loader_unused, val_loader = self._loaders(tokenizer, train_ex, val_ex, model.context_length)
        base_val, base_acc, _ = evaluate_loss(model, val_loader, self.device)
        state = {"epoch": int(ckpt["epoch"]), "global_step": int(ckpt["global_step"]),
                 "best_val_loss": base_val, "history": list(ckpt.get("history", []))}

        epochs = int(extra_epochs) if extra_epochs else int(self.tcfg["epochs"])
        self.log.info(f"Resume dari epoch {state['epoch']} | tambahan {epochs} epoch | "
                      f"train={len(train_ex)} val={len(val_ex)} | val loss awal={base_val:.4f} | device={self.device}")
        return self._fit(model, optimizer, tokenizer, train_ex, val_ex, epochs, state)

    # ---------- loop training ----------
    def _fit(self, model, optimizer, tokenizer, train_ex, val_ex, epochs, state):
        t = self.tcfg
        device = self.device
        train_loader, val_loader = self._loaders(tokenizer, train_ex, val_ex, model.context_length)
        accum = int(t["grad_accum_steps"])
        clip = float(t["grad_clip"])
        patience = int(t["patience"])
        log_every = int(t["log_every_epochs"])
        steps_per_epoch = math.ceil(len(train_loader) / accum)
        total_steps = steps_per_epoch * epochs
        run_step, since_best = 0, 0
        started = time.time()
        interrupted = False
        self.ckpt.save_tokenizer(tokenizer)

        try:
            for local_epoch in range(1, epochs + 1):
                e_start = time.time()
                epoch_no = state["epoch"] + 1
                model.train()
                optimizer.zero_grad(set_to_none=True)
                sum_loss, sum_tokens, lr = 0.0, 0, float(t["learning_rate"])

                for i, (x, y) in enumerate(train_loader):
                    x, y = x.to(device), y.to(device)
                    _, loss = model(x, y)           # forward propagation + cross-entropy loss
                    value = float(loss.item())
                    if not math.isfinite(value):
                        raise TrainingError("Loss menjadi NaN/inf. Turunkan learning_rate atau periksa dataset.")
                    n = int((y != IGNORE_INDEX).sum().item())
                    (loss / accum).backward()       # backpropagation: hitung gradien semua parameter
                    sum_loss += value * n
                    sum_tokens += n
                    if (i + 1) % accum == 0 or (i + 1) == len(train_loader):
                        lr = get_lr(run_step, total_steps, t)
                        set_lr(optimizer, lr)
                        if clip > 0:
                            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                        optimizer.step()            # gradient descent: perbarui weights dan biases
                        optimizer.zero_grad(set_to_none=True)
                        run_step += 1
                        state["global_step"] += 1

                state["epoch"] = epoch_no
                train_loss = sum_loss / max(sum_tokens, 1)
                val_loss, val_acc, _ = evaluate_loss(model, val_loader, device)

                status = []
                if val_loss < state["best_val_loss"] - 1e-6:
                    state["best_val_loss"] = val_loss
                    since_best = 0
                    status.append("best")
                else:
                    since_best += 1
                record = {"epoch": epoch_no, "train_loss": round(train_loss, 5), "val_loss": round(float(val_loss), 5),
                          "val_acc": round(float(val_acc), 4), "lr": float(lr), "seconds": round(time.time() - e_start, 3)}
                state["history"].append(record)
                if "best" in status:
                    self.ckpt.save("best", model, optimizer, tokenizer, self.cfg, state)
                self.ckpt.save("last", model, optimizer, tokenizer, self.cfg, state)
                status.append("last")

                if local_epoch == 1 or local_epoch == epochs or local_epoch % log_every == 0:
                    ppl = math.exp(val_loss) if val_loss < 20 else float("inf")
                    self.log.info(
                        f"Epoch {local_epoch:>4}/{epochs} (total {epoch_no}) | train {train_loss:.4f} | "
                        f"val {val_loss:.4f} | ppl {ppl:.1f} | acc {val_acc:.1%} | lr {lr:.2e} | "
                        f"{record['seconds']:.1f}s | checkpoint: {'+'.join(status)}")

                if patience > 0 and since_best >= patience:
                    self.log.info(f"Early stopping: val loss tidak membaik selama {patience} epoch "
                                  f"(terbaik {state['best_val_loss']:.4f}).")
                    break
        except KeyboardInterrupt:
            interrupted = True
            self.log.info("\nTraining dihentikan manual. Checkpoint epoch terakhir yang selesai tetap aman; "
                          "lanjutkan dengan: python main.py resume")

        if state["epoch"] > 0:
            save_manifest(self.cfg)
        self.log.info(f"Selesai{' (dihentikan)' if interrupted else ''} | epoch total {state['epoch']} | "
                      f"val loss terbaik {state['best_val_loss']:.4f} | waktu {_fmt_time(time.time() - started)}")
        return state
