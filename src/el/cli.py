#!/usr/bin/env python3
"""EL - language model (Transformer decoder) buatan sendiri.

Perintah:
  python main.py setup       Membuat struktur dan dataset awal
  python main.py train       Training dari awal
  python main.py resume      Melanjutkan training dari checkpoint terakhir
  python main.py chat        Mengobrol dengan model
  python main.py evaluate    Menguji model pada train/validation/test
  python main.py status      Informasi model, dataset, dan hasil training
  python main.py add-data    Memeriksa data baru dan menyiapkan training berikutnya
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from el.tokenizer.tokenizer import Tokenizer, TokenizerError  # noqa: E402
from el.training.dataset_io import (DatasetError, current_manifest, load_manifest,  # noqa: E402
                                 read_jsonl, texts_of)
from el.utilities.config import ConfigError, get_path, load_config  # noqa: E402
from el.utilities.logger import get_logger  # noqa: E402
from el.utilities.seed_data import write_seed_datasets  # noqa: E402

SPLITS = (("train", "train_file"), ("validation", "validation_file"), ("test", "test_file"))


def require_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("PyTorch belum terpasang. Jalankan: pip install -r requirements.txt\n"
              "(lihat README bagian instalasi, termasuk versi CPU saja).")
        sys.exit(2)


def _dataset_paths(cfg):
    return {name: get_path(cfg, key) for name, key in SPLITS}


# ---------------------------------------------------------------- setup
def cmd_setup(args, cfg, log):
    for key in ("datasets_dir", "checkpoint_dir", "tokenizer_dir", "log_dir"):
        get_path(cfg, key).mkdir(parents=True, exist_ok=True)
    paths = _dataset_paths(cfg)
    existing = [n for n, p in paths.items() if p.exists()]
    created = write_seed_datasets(paths)
    if created:
        log.info(f"Dataset awal dibuat: {', '.join(created)} (di folder {get_path(cfg, 'datasets_dir')})")
        if existing:
            log.warning(f"[peringatan] Sebagian file sudah ada ({', '.join(existing)}) dan tidak ditimpa. "
                        f"File yang baru dibuat berasal dari dataset bawaan dan bisa tumpang tindih dengan data Anda.")
    else:
        log.info("Dataset sudah ada; tidak ada yang ditimpa.")
    for name, p in paths.items():
        try:
            ex, err = read_jsonl(p)
            log.info(f"  {name:<11}: {len(ex):>4} contoh valid" + (f", {len(err)} baris bermasalah" if err else ""))
        except DatasetError as e:
            log.error(f"  {name:<11}: {e}")
    log.info("\nPENTING: dataset bawaan sangat kecil dan hanya untuk menguji bahwa sistem berjalan. "
             "Model yang dilatihnya belum 'pintar'.")
    log.info("Langkah berikutnya: python main.py train")


# ---------------------------------------------------------------- train / resume
def cmd_train(args, cfg, log):
    require_torch()
    from el.training.trainer import Trainer
    Trainer(cfg, log).new_run(force=args.force)
    log.info("Coba: python main.py evaluate   lalu   python main.py chat")


def cmd_resume(args, cfg, log):
    require_torch()
    from el.training.checkpoint import CheckpointError
    from el.training.trainer import Trainer
    trainer = Trainer(cfg, log)
    if not trainer.ckpt.exists("last"):
        raise CheckpointError("Belum ada checkpoint untuk dilanjutkan. Jalankan 'python main.py train' dulu.")
    trainer.resume(extra_epochs=args.epochs)


# ---------------------------------------------------------------- chat
CHAT_HELP = ("Perintah: /temp <angka>  /topk <angka>  /max <angka>  /info  /help  | keluar: ketik 'keluar'")


def cmd_chat(args, cfg, log):
    require_torch()
    from el.inference.generator import Generator
    gen, which, ckpt = Generator.from_checkpoint(cfg, args.checkpoint)
    g = cfg["generation"]
    temp = args.temperature if args.temperature is not None else float(g["temperature"])
    topk = args.top_k if args.top_k is not None else int(g["top_k"])
    max_new = args.max_tokens if args.max_tokens is not None else int(g["max_new_tokens"])

    print(f"Model '{which}' dimuat (epoch {ckpt['epoch']}, {gen.model.num_parameters():,} parameter, "
          f"vocab {len(gen.tokenizer)}).")
    print("EL adalah model eksperimental yang belajar dari dataset lokal. Jawabannya masih bisa salah atau tidak masuk akal, "
          "terutama untuk pertanyaan di luar dataset.")
    print(CHAT_HELP + "\n")
    while True:
        try:
            text = input("Kamu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSampai jumpa!")
            break
        if not text:
            continue
        low = text.lower()
        if low in ("keluar", "exit", "quit"):
            print("Sampai jumpa!")
            break
        if low.startswith("/"):
            parts = low.split()
            try:
                if parts[0] == "/temp":
                    temp = float(parts[1])
                elif parts[0] == "/topk":
                    topk = int(parts[1])
                elif parts[0] == "/max":
                    max_new = int(parts[1])
                elif parts[0] == "/info":
                    pass
                else:
                    print(CHAT_HELP)
                    continue
            except (IndexError, ValueError):
                print("Format salah. " + CHAT_HELP)
                continue
            print(f"[temperature={temp}, top_k={topk}, max_tokens={max_new}]")
            continue
        answer = gen.reply(text, max_new_tokens=max_new, temperature=temp, top_k=topk)
        print(f"EL   > {answer}\n")


# ---------------------------------------------------------------- evaluate
def cmd_evaluate(args, cfg, log):
    require_torch()
    from el.evaluation.evaluator import Evaluator
    Evaluator(cfg, log).run(checkpoint=args.checkpoint, samples=args.samples)


# ---------------------------------------------------------------- status
def cmd_status(args, cfg, log):
    log.info("=== KONFIGURASI ===")
    m, t = cfg["model"], cfg["training"]
    log.info(f"Model   : dim={m['embedding_dim']} layers={m['num_layers']} heads={m['num_heads']} "
             f"ctx={m['context_length']} ff={m['ff_dim']} dropout={m['dropout']}")
    log.info(f"Training: optimizer={t['optimizer']} lr={t['learning_rate']} batch={t['batch_size']} "
             f"epochs={t['epochs']} weight_decay={t['weight_decay']}")

    log.info("\n=== DATASET ===")
    manifest = load_manifest(cfg)
    for name, p in _dataset_paths(cfg).items():
        try:
            ex, err = read_jsonl(p)
            line = f"{name:<11}: {len(ex)} contoh valid" + (f", {len(err)} baris bermasalah" if err else "")
            if manifest and name in manifest and manifest[name]["examples"] != len(ex):
                line += f" (saat training terakhir: {manifest[name]['examples']})"
            log.info(line)
        except DatasetError as e:
            log.info(f"{name:<11}: {e}")
    if manifest:
        now = current_manifest(cfg)
        changed = [n for n in now if now[n]["sha256"] != manifest.get(n, {}).get("sha256")]
        log.info("Perubahan sejak training terakhir: " +
                 (", ".join(changed) + " -> jalankan 'python main.py add-data'" if changed else "tidak ada"))

    log.info("\n=== MODEL ===")
    try:
        import torch  # noqa: F401
    except ImportError:
        log.info("PyTorch belum terpasang; informasi checkpoint tidak bisa dibaca.")
        return
    from el.training.checkpoint import CheckpointError, CheckpointManager
    mgr = CheckpointManager(get_path(cfg, "checkpoint_dir"), get_path(cfg, "tokenizer_dir"))
    shown = False
    for which in ("last", "best"):
        if not mgr.exists(which):
            continue
        shown = True
        try:
            ck = mgr.load(which)
        except CheckpointError as e:
            log.info(f"{which}: {e}")
            continue
        log.info(f"Checkpoint {which}: epoch {ck['epoch']} | step {ck['global_step']} | "
                 f"parameter {ck['num_parameters']:,} | vocab {ck['vocab_size']} | disimpan {ck['saved_at']}")
        if which == "last":
            log.info(f"Val loss terbaik: {ck['best_val_loss']:.4f}")
            hist = ck.get("history", [])[-5:]
            if hist:
                log.info("Riwayat 5 epoch terakhir:")
                for h in hist:
                    log.info(f"  epoch {h['epoch']:>4} | train {h['train_loss']:.4f} | val {h['val_loss']:.4f} | "
                             f"acc {h['val_acc']:.1%} | lr {h['lr']:.2e}")
    if not shown:
        log.info("Belum ada checkpoint. Jalankan: python main.py train")


# ---------------------------------------------------------------- add-data
def cmd_add_data(args, cfg, log):
    log.info("=== PEMERIKSAAN DATASET ===")
    manifest = load_manifest(cfg)
    data, problems = {}, 0
    for name, p in _dataset_paths(cfg).items():
        ex, err = read_jsonl(p)
        data[name] = ex
        norm = [e["input"].strip().lower() for e in ex]
        dup = len(norm) - len(set(norm))
        extra = f"  (sebelumnya {manifest[name]['examples']})" if manifest and name in manifest else ""
        log.info(f"{name:<11}: {len(ex)} contoh valid{extra}")
        if err:
            problems += len(err)
            log.warning(f"   {len(err)} baris tidak valid (akan dilewati):")
            for e in err[:5]:
                log.warning(f"     - {e}")
        if dup:
            log.warning(f"   {dup} input ganda dalam file ini (jawaban berbeda untuk pertanyaan sama membingungkan model).")

    train_in = {e["input"].strip().lower() for e in data["train"]}
    for other in ("validation", "test"):
        overlap = sum(1 for e in data[other] if e["input"].strip().lower() in train_in)
        if overlap:
            log.warning(f"[peringatan] {overlap} input di '{other}' juga ada di train: evaluasi jadi terlalu optimis.")
    if not data["train"]:
        raise DatasetError("train.jsonl tidak berisi contoh valid.")

    log.info("\n=== VOCABULARY ===")
    vocab_file = get_path(cfg, "tokenizer_dir") / "vocab.json"
    tok_cfg = cfg["tokenizer"]
    if vocab_file.exists():
        tok = Tokenizer.load(vocab_file)
        new = tok.find_new_tokens(texts_of(data["train"]))
        room = max(tok.max_vocab_size - len(tok), 0)
        log.info(f"Vocabulary saat ini: {len(tok)} token (batas {tok.max_vocab_size}).")
        log.info(f"Token baru dari dataset: {len(new)}" + (f"  contoh: {', '.join(new[:15])}" if new else ""))
        if len(new) > room:
            log.warning(f"[peringatan] {len(new) - room} token tidak muat. Naikkan tokenizer.max_vocab_size.")
        if new:
            log.info("Mekanisme aman: ID token lama tetap; token baru ditambahkan di akhir; matriks embedding "
                     "dan output layer diperbesar dengan menyalin bobot lama (lihat README).")
    else:
        tmp = Tokenizer(tok_cfg["lowercase"], tok_cfg["max_vocab_size"], tok_cfg["min_frequency"])
        tmp.build_vocab(texts_of(data["train"]))
        log.info(f"Belum ada tokenizer terlatih. Dataset ini menghasilkan vocabulary {len(tmp)} token.")

    log.info("\n=== LANGKAH BERIKUTNYA ===")
    ckpt_exists = (get_path(cfg, "checkpoint_dir") / "last.pt").exists()
    now = current_manifest(cfg)
    changed = [n for n in now if not manifest or now[n]["sha256"] != manifest.get(n, {}).get("sha256")]
    if not ckpt_exists:
        log.info("Belum ada model. Jalankan: python main.py train")
    elif not changed:
        log.info("Dataset tidak berubah sejak training terakhir. Tidak perlu training ulang.")
    else:
        log.info(f"File berubah: {', '.join(changed)}")
        log.info("  Opsi A (lanjut, lebih cepat) : python main.py resume --epochs 50")
        log.info("     -> melatih pada SELURUH train.jsonl (data lama + baru), jadi data lama tidak terlupakan.")
        log.info("  Opsi B (bersih, dari nol)    : python main.py train --force")
        log.info("     -> disarankan jika data berubah banyak atau Anda ingin mengubah arsitektur.")
    if problems:
        log.info(f"Perbaiki {problems} baris bermasalah di atas agar semua data ikut terlatih.")


# ---------------------------------------------------------------- CLI
def build_parser():
    p = argparse.ArgumentParser(prog="main.py", description="EL - asisten AI eksperimental berbasis Transformer")
    p.add_argument("--config", default=None, help="path config.yaml (default: config/config.yaml)")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("setup", help="buat struktur folder dan dataset awal")
    t = sub.add_parser("train", help="training dari awal")
    t.add_argument("--force", action="store_true", help="timpa checkpoint yang sudah ada")
    r = sub.add_parser("resume", help="lanjutkan training dari checkpoint terakhir")
    r.add_argument("--epochs", type=int, default=None, help="jumlah epoch TAMBAHAN (default: training.epochs)")
    c = sub.add_parser("chat", help="mengobrol dengan model")
    c.add_argument("--checkpoint", choices=["best", "last"], default=None)
    c.add_argument("--temperature", type=float, default=None)
    c.add_argument("--top-k", type=int, default=None, dest="top_k")
    c.add_argument("--max-tokens", type=int, default=None, dest="max_tokens")
    e = sub.add_parser("evaluate", help="uji model pada train/validation/test")
    e.add_argument("--checkpoint", choices=["best", "last"], default=None)
    e.add_argument("--samples", type=int, default=5, help="jumlah contoh jawaban yang ditampilkan")
    sub.add_parser("status", help="informasi model, dataset, dan hasil training")
    sub.add_parser("add-data", help="periksa data baru dan siapkan training berikutnya")
    return p


COMMANDS = {"setup": cmd_setup, "train": cmd_train, "resume": cmd_resume, "chat": cmd_chat,
            "evaluate": cmd_evaluate, "status": cmd_status, "add-data": cmd_add_data}


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
        log = get_logger("EL", get_path(cfg, "log_dir"))
        COMMANDS[args.command](args, cfg, log)
    except (ConfigError, DatasetError, TokenizerError) as e:
        print(f"\n[ERROR] {e}")
        return 1
    except Exception as e:  # noqa: BLE001 - tampilkan error yang ramah, bukan traceback panjang
        name = type(e).__name__
        if name in ("TrainingError", "CheckpointError"):
            print(f"\n[ERROR] {e}")
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
