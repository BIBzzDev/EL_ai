"""Evaluasi: loss, perplexity, akurasi token, exact match, dan contoh jawaban."""

import math

import torch

from el.inference.generator import Generator, resolve_device
from el.model.language_model import IGNORE_INDEX
from el.training.dataset_io import load_examples
from el.training.dataset_loader import ChatDataset, make_loader
from el.utilities.config import get_path


@torch.no_grad()
def evaluate_loss(model, loader, device):
    """Mengembalikan (loss_rata2_per_token, akurasi_token_jawaban, jumlah_token)."""
    was_training = model.training
    model.eval()
    total_loss, total_correct, total_tokens = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, loss = model(x, y)
        mask = y != IGNORE_INDEX
        n = int(mask.sum().item())
        if n == 0:
            continue
        total_loss += float(loss.item()) * n
        total_correct += int(((logits.argmax(-1) == y) & mask).sum().item())
        total_tokens += n
    model.train(was_training)
    if total_tokens == 0:
        return float("nan"), 0.0, 0
    return total_loss / total_tokens, total_correct / total_tokens, total_tokens


def _token_f1(ref, hyp):
    if not ref and not hyp:
        return 1.0
    if not ref or not hyp:
        return 0.0
    from collections import Counter
    overlap = sum((Counter(ref) & Counter(hyp)).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / len(hyp), overlap / len(ref)
    return 2 * p * r / (p + r)


def _safe_ppl(loss):
    return math.exp(loss) if loss == loss and loss < 20 else float("inf")


class Evaluator:
    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.log = logger

    def run(self, checkpoint=None, samples=5, max_generation_examples=200):
        device = resolve_device(self.cfg["training"]["device"])
        gen, which, ckpt = Generator.from_checkpoint(self.cfg, checkpoint, device)
        tk, model = gen.tokenizer, gen.model
        ctx = model.context_length
        answer_only = bool(self.cfg["training"]["loss_on_answer_only"])
        batch = int(self.cfg["training"]["batch_size"])

        self.log.info(f"Evaluasi checkpoint '{which}' (epoch {ckpt['epoch']}, "
                      f"{model.num_parameters():,} parameter, vocab {len(tk)})")
        self.log.info("Greedy decoding (temperature 0) dipakai untuk exact match / F1.\n")

        rows, test_examples = [], []
        for split, key in (("train", "train_file"), ("validation", "validation_file"), ("test", "test_file")):
            try:
                examples = load_examples(get_path(self.cfg, key), self.log, require_nonempty=False)
            except Exception as e:
                self.log.warning(f"[peringatan] split '{split}' dilewati: {e}")
                continue
            if not examples:
                self.log.warning(f"[peringatan] split '{split}' kosong, dilewati.")
                continue
            if split == "test":
                test_examples = examples
            loader = make_loader(ChatDataset(examples, tk, ctx), tk, batch, False, answer_only)
            loss, acc, _ = evaluate_loss(model, loader, device)

            subset = examples[:max_generation_examples]
            exact, f1 = 0, 0.0
            for ex in subset:
                hyp = gen.reply(ex["input"], temperature=0)
                ref_t, hyp_t = tk.tokenize(ex["output"]), tk.tokenize(hyp)
                exact += int(ref_t == hyp_t)
                f1 += _token_f1(ref_t, hyp_t)
            rows.append((split, len(examples), loss, _safe_ppl(loss), acc, exact / len(subset), f1 / len(subset)))

        if not rows:
            raise RuntimeError("Tidak ada split dataset yang bisa dievaluasi.")

        self.log.info(f"{'split':<12}{'n':>5}{'loss':>9}{'ppl':>10}{'tok-acc':>10}{'exact':>9}{'F1':>8}")
        for split, n, loss, ppl, acc, exact, f1 in rows:
            self.log.info(f"{split:<12}{n:>5}{loss:>9.4f}{ppl:>10.2f}{acc:>10.1%}{exact:>9.1%}{f1:>8.2f}")

        if test_examples and samples > 0:
            self.log.info("\nContoh jawaban pada data test:")
            for ex in test_examples[:samples]:
                self.log.info(f"  Tanya  : {ex['input']}")
                self.log.info(f"  Acuan  : {ex['output']}")
                self.log.info(f"  Model  : {gen.reply(ex['input'], temperature=0)}\n")

        by = {r[0]: r for r in rows}
        if "train" in by and "test" in by and by["train"][5] - by["test"][5] > 0.3:
            self.log.info("Catatan: exact match pada train jauh lebih tinggi daripada test. "
                          "Model cenderung MENGHAFAL data latih, belum menggeneralisasi. "
                          "Tambahkan data yang lebih banyak dan bervariasi.")
        elif "test" in by:
            self.log.info("Catatan: angka pada dataset sekecil ini hanya indikator awal, "
                          "bukan bukti kemampuan umum.")
        return rows
