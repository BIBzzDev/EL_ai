#!/usr/bin/env python3
"""Convenience launcher for the EL command-line interface."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from el.cli import main  # noqa: E402

if __name__ == "__main__":
    main()
