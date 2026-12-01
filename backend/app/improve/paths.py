"""Where the improvement loop keeps its state (override with IMPROVE_DIR)."""

import os
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[2] / ".improve"


def improve_dir() -> Path:
    d = Path(os.environ.get("IMPROVE_DIR", DEFAULT_DIR))
    d.mkdir(parents=True, exist_ok=True)
    return d
