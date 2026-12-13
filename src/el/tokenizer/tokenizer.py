"""Tokenizer tingkat kata (word-level) buatan sendiri.

Fitur: special token (PAD, UNK, BOS, EOS, SEP), membangun vocabulary dari dataset,
encode/decode, simpan/muat, dan update vocabulary yang aman (ID lama tidak berubah;
token baru hanya DITAMBAHKAN di akhir).
"""

import json
import re
from collections import Counter
from pathlib import Path

PAD, UNK, BOS, EOS, SEP = "<pad>", "<unk>", "<bos>", "<eos>", "<sep>"
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS, SEP]

# Satu token = satu kata/angka, atau satu tanda baca.
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_NO_SPACE_BEFORE = set(",.!?;:)%")
_NO_SPACE_AFTER = set("(")
_JOIN_BOTH = set("-/'")
_SENTENCE_END = set(".!?")


class TokenizerError(Exception):
    pass


class Tokenizer:
    def __init__(self, lowercase: bool = True, max_vocab_size: int = 8000, min_frequency: int = 1):
        self.lowercase = bool(lowercase)
        self.max_vocab_size = int(max_vocab_size)
        self.min_frequency = int(min_frequency)
        self.token_to_id = {}
        self.id_to_token = []
        self.surface = {}  # token huruf kecil -> bentuk penulisan aslinya (mis. "indonesia" -> "Indonesia")
        for tok in SPECIAL_TOKENS:
            self._add(tok)

    # ---------- properti ----------
    @property
    def pad_id(self): return self.token_to_id[PAD]
    @property
    def unk_id(self): return self.token_to_id[UNK]
    @property
    def bos_id(self): return self.token_to_id[BOS]
    @property
    def eos_id(self): return self.token_to_id[EOS]
    @property
    def sep_id(self): return self.token_to_id[SEP]

    def __len__(self):
        return len(self.id_to_token)

    def _add(self, token: str) -> int:
        idx = len(self.id_to_token)
        self.token_to_id[token] = idx
        self.id_to_token.append(token)
        return idx

    # ---------- tokenisasi ----------
    def tokenize(self, text: str):
        if self.lowercase:
            text = text.lower()
        return _TOKEN_RE.findall(text)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False):
        ids = [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special: bool = True) -> str:
        pieces = []
        for i in ids:
            i = int(i)
            if i < 0 or i >= len(self.id_to_token):
                continue
            tok = self.id_to_token[i]
            if tok in SPECIAL_TOKENS:
                if skip_special:
                    continue
                pieces.append(tok)
                continue
            pieces.append(self.surface.get(tok, tok))
        text = self._join(pieces)
        if self.lowercase:
            text = re.sub(r"(^|[.!?]\s+)([^\W\d_])", lambda m: m.group(1) + m.group(2).upper(), text)
        return text

    @staticmethod
    def _join(pieces) -> str:
        out = ""
        prev = None
        for p in pieces:
            if prev is None:
                out = p
            else:
                if p in _NO_SPACE_BEFORE and len(p) == 1:
                    out += p
                elif prev in _NO_SPACE_AFTER or p in _JOIN_BOTH or prev in _JOIN_BOTH:
                    out += p
                elif prev in ".," and prev[-1].isascii() and out[:-1][-1:].isdigit() and p.isdigit():
                    out += p  # angka desimal / ribuan: 3.14
                else:
                    out += " " + p
            prev = p
        return out

    # ---------- membangun & memperbarui vocabulary ----------
    def _count(self, texts):
        counts = Counter()
        surface_counts = {}
        for text in texts:
            raw_tokens = _TOKEN_RE.findall(text)
            prev = None
            for raw in raw_tokens:
                tok = raw.lower() if self.lowercase else raw
                counts[tok] += 1
                sentence_initial = prev is None or prev in _SENTENCE_END
                if self.lowercase and not sentence_initial and raw != tok:
                    surface_counts.setdefault(tok, Counter())[raw] += 1
                prev = raw
        return counts, surface_counts

    def _apply_surface(self, surface_counts):
        for tok, c in surface_counts.items():
            if tok in self.token_to_id:
                self.surface[tok] = c.most_common(1)[0][0]

    def build_vocab(self, texts):
        """Bangun vocabulary dari nol (menghapus vocabulary lama)."""
        self.__init__(self.lowercase, self.max_vocab_size, self.min_frequency)
        counts, surface_counts = self._count(texts)
        candidates = [t for t, c in counts.items() if c >= self.min_frequency and t not in self.token_to_id]
        candidates.sort(key=lambda t: (-counts[t], t))
        room = self.max_vocab_size - len(self)
        for tok in candidates[:max(room, 0)]:
            self._add(tok)
        self._apply_surface(surface_counts)
        if len(candidates) > room:
            return len(candidates) - room  # jumlah token yang terpotong batas max_vocab_size
        return 0

    def find_new_tokens(self, texts):
        """Token baru yang AKAN ditambahkan oleh update_vocab (tanpa mengubah apa pun)."""
        counts, _ = self._count(texts)
        new = [t for t, c in counts.items() if c >= self.min_frequency and t not in self.token_to_id]
        new.sort(key=lambda t: (-counts[t], t))
        return new

    def update_vocab(self, texts):
        """Tambahkan token baru di AKHIR vocabulary. ID token lama tidak pernah berubah.

        Mengembalikan (jumlah_ditambahkan, jumlah_terpotong_oleh_batas_max_vocab_size).
        """
        counts, surface_counts = self._count(texts)
        new = [t for t, c in counts.items() if c >= self.min_frequency and t not in self.token_to_id]
        new.sort(key=lambda t: (-counts[t], t))
        room = max(self.max_vocab_size - len(self), 0)
        added = new[:room]
        for tok in added:
            self._add(tok)
        self._apply_surface(surface_counts)
        return len(added), len(new) - len(added)

    # ---------- simpan / muat ----------
    def to_dict(self) -> dict:
        return {
            "lowercase": self.lowercase,
            "max_vocab_size": self.max_vocab_size,
            "min_frequency": self.min_frequency,
            "tokens": list(self.id_to_token),
            "surface": dict(self.surface),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Tokenizer":
        try:
            tok = cls(data["lowercase"], data["max_vocab_size"], data["min_frequency"])
            tokens = data["tokens"]
            if tokens[:len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
                raise TokenizerError("Special token pada vocabulary tidak sesuai.")
            for t in tokens[len(SPECIAL_TOKENS):]:
                tok._add(t)
            tok.surface = dict(data.get("surface", {}))
        except KeyError as e:
            raise TokenizerError(f"Data tokenizer tidak lengkap, kunci hilang: {e}")
        return tok

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path) -> "Tokenizer":
        path = Path(path)
        if not path.exists():
            raise TokenizerError(f"File tokenizer tidak ditemukan: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
