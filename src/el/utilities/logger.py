"""Logger sederhana: tampil di layar dan tersimpan di logs/el.log."""

import logging
import sys
from pathlib import Path


def get_logger(name: str = "EL", log_dir=None, level=logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    logger.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(console)

    if log_dir is not None:
        log_dir = Path(log_dir)
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_dir / "el.log", encoding="utf-8")
            file_handler.setFormatter(
                logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
            )
            logger.addHandler(file_handler)
        except OSError as e:
            logger.warning(f"[peringatan] Tidak bisa menulis log ke file: {e}")
    return logger
