"""On-disk cache of trained models, keyed per ticker/model/window."""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

DEFAULT_CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", Path(__file__).resolve().parents[2] / ".model_cache"))
MAX_AGE_SECONDS = 24 * 60 * 60


@dataclass
class CacheEntry:
    model: Any  # fitted Forecaster
    history: Any  # pd.Series used for training
    metrics: dict
    trained_at: float = field(default_factory=time.time)


class ModelCache:
    def __init__(self, directory: Path | str = DEFAULT_CACHE_DIR, max_age: float = MAX_AGE_SECONDS):
        self.dir = Path(directory)
        self.max_age = max_age

    def _path(self, key: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
        return self.dir / f"{safe}.pkl"

    def get(self, key: str, now: Optional[float] = None) -> Optional[CacheEntry]:
        """Return a fresh entry, or None if missing, unreadable or older than max_age."""
        path = self._path(key)
        if not path.exists():
            return None
        try:
            with path.open("rb") as f:
                entry: CacheEntry = pickle.load(f)
        except Exception:
            path.unlink(missing_ok=True)
            return None
        if (now or time.time()) - entry.trained_at > self.max_age:
            return None
        return entry

    def put(self, key: str, entry: CacheEntry) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(entry, f)
        tmp.replace(path)  # atomic swap so readers never see a partial file
