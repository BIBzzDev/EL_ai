"""Pembacaan & validasi dataset JSONL (tanpa PyTorch, sehingga bisa dipakai oleh setup/add-data)."""

import hashlib
import json
from pathlib import Path

MAX_CHARS = 2000


class DatasetError(Exception):
    """Dataset tidak ditemukan atau tidak valid."""


def read_jsonl(path):
    """Baca file JSONL. Mengembalikan (examples, errors).

    examples: list dict {"ai_name", "input", "output", "line"}
    errors  : list string "baris N: alasan" untuk baris yang tidak valid (baris itu dilewati).
    """
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"File dataset tidak ditemukan: {path}. Jalankan 'python main.py setup'.")
    examples, errors = [], []
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            for n, raw in enumerate(f, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"baris {n}: bukan JSON valid ({e.msg})")
                    continue
                if not isinstance(obj, dict):
                    errors.append(f"baris {n}: harus berupa objek JSON {{...}}")
                    continue
                inp, out = obj.get("input"), obj.get("output")
                if not isinstance(inp, str) or not isinstance(out, str):
                    errors.append(f"baris {n}: kunci 'input' dan 'output' harus ada dan berupa teks")
                    continue
                if not inp.strip() or not out.strip():
                    errors.append(f"baris {n}: 'input' atau 'output' kosong")
                    continue
                if len(inp) > MAX_CHARS or len(out) > MAX_CHARS:
                    errors.append(f"baris {n}: teks terlalu panjang (>{MAX_CHARS} karakter)")
                    continue
                ai_name = obj.get("ai_name", "EL")
                if not isinstance(ai_name, str) or ai_name.strip() != "EL":
                    errors.append(f"baris {n}: 'ai_name' harus bernilai 'EL'")
                    continue
                examples.append({"ai_name": "EL", "input": inp.strip(), "output": out.strip(), "line": n})
    except UnicodeDecodeError:
        raise DatasetError(f"{path} bukan file UTF-8 yang valid. Simpan ulang dengan encoding UTF-8.")
    return examples, errors


def load_examples(path, logger=None, require_nonempty=True):
    """Baca dan validasi; tampilkan peringatan untuk baris rusak; error jika tidak ada data valid."""
    examples, errors = read_jsonl(path)
    if errors and logger:
        logger.warning(f"[peringatan] {Path(path).name}: {len(errors)} baris tidak valid dilewati.")
        for e in errors[:10]:
            logger.warning(f"   - {e}")
        if len(errors) > 10:
            logger.warning(f"   ... dan {len(errors) - 10} lainnya")
    if require_nonempty and not examples:
        raise DatasetError(f"{path} tidak berisi contoh yang valid. Format tiap baris: "
                           f'{{"ai_name":"EL","input":"...","output":"..."}}')
    return examples


def texts_of(examples):
    """Semua teks (input dan output) untuk membangun vocabulary."""
    out = []
    for ex in examples:
        out.append(ex["input"])
        out.append(ex["output"])
    return out


def file_fingerprint(path):
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------- manifest dataset (untuk mendeteksi perubahan data) ----------
def manifest_path(cfg):
    from el.utilities.config import get_path
    return get_path(cfg, "checkpoint_dir") / "data_manifest.json"


def current_manifest(cfg):
    """Sidik jari dan jumlah contoh valid dari tiga file dataset saat ini."""
    from el.utilities.config import get_path
    out = {}
    for split, key in (("train", "train_file"), ("validation", "validation_file"), ("test", "test_file")):
        p = get_path(cfg, key)
        try:
            n = len(read_jsonl(p)[0])
        except DatasetError:
            n = 0
        out[split] = {"sha256": file_fingerprint(p), "examples": n}
    return out


def save_manifest(cfg):
    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(current_manifest(cfg), f, indent=1)


def load_manifest(cfg):
    path = manifest_path(cfg)
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
