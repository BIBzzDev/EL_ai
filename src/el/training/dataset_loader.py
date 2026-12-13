"""Dataset PyTorch dan batching untuk training (pembacaan JSONL ada di dataset_io.py)."""

import torch
from torch.utils.data import Dataset, DataLoader

from el.model.language_model import IGNORE_INDEX
from el.training.dataset_io import (  # noqa: F401  (di-export ulang agar impor lama tetap bekerja)
    DatasetError, MAX_CHARS, read_jsonl, load_examples, texts_of, file_fingerprint,
    manifest_path, current_manifest, save_manifest, load_manifest,
)


def encode_example(tokenizer, inp, out, max_len):
    """[BOS] pertanyaan [SEP] jawaban [EOS]. Mengembalikan (ids, sep_index, terpotong?)."""
    q = tokenizer.encode(inp)
    a = tokenizer.encode(out)
    budget = max_len - 3  # BOS, SEP, EOS
    truncated = False
    if len(q) + len(a) > budget:
        truncated = True
        if len(a) < budget:
            q = q[:max(1, budget - len(a))]
        else:
            q = q[:1]
        a = a[:budget - len(q)]
    ids = [tokenizer.bos_id] + q + [tokenizer.sep_id] + a + [tokenizer.eos_id]
    sep_index = 1 + len(q)
    return ids, sep_index, truncated


class ChatDataset(Dataset):
    def __init__(self, examples, tokenizer, context_length):
        self.samples = []
        self.num_truncated = 0
        max_len = context_length + 1  # input model = ids[:-1] berpanjang <= context_length
        for ex in examples:
            ids, sep_index, truncated = encode_example(tokenizer, ex["input"], ex["output"], max_len)
            self.samples.append((ids, sep_index))
            self.num_truncated += int(truncated)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def make_collate_fn(pad_id, answer_only=True):
    def collate(batch):
        longest = max(len(ids) for ids, _ in batch)
        x = torch.full((len(batch), longest - 1), pad_id, dtype=torch.long)
        y = torch.full((len(batch), longest - 1), IGNORE_INDEX, dtype=torch.long)
        for i, (ids, sep_index) in enumerate(batch):
            t = torch.tensor(ids, dtype=torch.long)
            n = len(ids) - 1
            x[i, :n] = t[:-1]
            target = t[1:].clone()
            if answer_only:
                target[:sep_index] = IGNORE_INDEX  # jangan hitung loss pada pertanyaan
            y[i, :n] = target
        return x, y
    return collate


def make_loader(dataset, tokenizer, batch_size, shuffle, answer_only=True):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=make_collate_fn(tokenizer.pad_id, answer_only))
