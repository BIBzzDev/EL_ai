"""Inference engine: menerima pertanyaan -> token -> model -> jawaban."""

import torch

from el.model.language_model import LanguageModel
from el.tokenizer.tokenizer import Tokenizer
from el.training.checkpoint import CheckpointManager, CheckpointError
from el.utilities.config import get_path


def resolve_device(setting: str = "auto") -> torch.device:
    setting = str(setting).lower()
    if setting == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("training.device = cuda, tetapi CUDA tidak tersedia. Gunakan auto atau cpu.")
        return torch.device("cuda")
    if setting == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model_from_checkpoint(ckpt: dict, device) -> LanguageModel:
    tokenizer = Tokenizer.from_dict(ckpt["tokenizer"])
    model = LanguageModel(len(tokenizer), ckpt["config"]["model"], tokenizer.pad_id)
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError as e:
        raise CheckpointError(f"Bobot checkpoint tidak cocok dengan arsitektur: {e}")
    return model.to(device)


class Generator:
    def __init__(self, model: LanguageModel, tokenizer: Tokenizer, device, gen_cfg: dict):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.device = device
        self.gen_cfg = gen_cfg

    @classmethod
    def from_checkpoint(cls, cfg: dict, which: str = None, device=None):
        """Muat model terlatih. Mengembalikan (generator, checkpoint_name, metadata_checkpoint)."""
        device = device or resolve_device(cfg["training"]["device"])
        manager = CheckpointManager(get_path(cfg, "checkpoint_dir"), get_path(cfg, "tokenizer_dir"))
        which = (which or cfg["generation"]["checkpoint"]).lower()
        if not manager.exists(which):
            other = "last" if which == "best" else "best"
            if manager.exists(other):
                which = other
            else:
                raise CheckpointError("Belum ada model terlatih. Jalankan 'python main.py train' terlebih dahulu.")
        ckpt = manager.load(which, device)
        model = build_model_from_checkpoint(ckpt, device)
        tokenizer = Tokenizer.from_dict(ckpt["tokenizer"])
        return cls(model, tokenizer, device, cfg["generation"]), which, ckpt

    @torch.no_grad()
    def reply(self, text: str, max_new_tokens: int = None, temperature: float = None, top_k: int = None) -> str:
        g = self.gen_cfg
        max_new = int(max_new_tokens if max_new_tokens is not None else g["max_new_tokens"])
        temp = float(temperature if temperature is not None else g["temperature"])
        k = int(top_k if top_k is not None else g["top_k"])
        tk = self.tokenizer
        ctx = self.model.context_length

        question = tk.encode(text)
        question = question[-(ctx - 2):] if ctx > 2 else question[:1]  # sisakan ruang untuk BOS dan SEP
        ids = [tk.bos_id] + question + [tk.sep_id]
        max_new = max(1, min(max_new, ctx - len(ids)))  # jangan melewati context_length

        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        banned = [tk.pad_id, tk.unk_id, tk.bos_id, tk.sep_id]
        out = self.model.generate(x, max_new, temperature=temp, top_k=k, eos_id=tk.eos_id, banned_ids=banned)
        new = out[0, len(ids):].tolist()
        if tk.eos_id in new:
            new = new[:new.index(tk.eos_id)]
        answer = tk.decode(new)
        return answer if answer.strip() else "(model tidak menghasilkan jawaban)"
