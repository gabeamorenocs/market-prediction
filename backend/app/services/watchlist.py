"""Watchlist: the stocks a user wants to follow, plus quick quotes for them.

The list is stored as a small JSON file next to the rest of the app's state
(``backend/.improve/watchlist.json`` by default), so it survives restarts and
the daily improvement loop can forecast every watched stock.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..data.fetcher import fetch_history, normalize_ticker
from ..improve.paths import improve_dir

MAX_ITEMS = 30
SPARK_DAYS = 65  # ~3 months of trading days

CloseFn = Callable[[str], pd.Series]


class WatchlistFull(ValueError):
    pass


class Watchlist:
    def __init__(self, path: Optional[Path] = None):
        self._path = Path(path) if path else None
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path or improve_dir() / "watchlist.json"

    def _read(self) -> list[dict]:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, ValueError):
            return []

    def _write(self, items: list[dict]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=1))
        os.replace(tmp, self.path)

    def items(self) -> list[dict]:
        with self._lock:
            return self._read()

    def symbols(self) -> list[str]:
        return [i["symbol"] for i in self.items()]

    def add(self, symbol: str, name: str = "") -> tuple[dict, bool]:
        """Returns (item, created). Adding an existing symbol is a no-op."""
        symbol = normalize_ticker(symbol)
        with self._lock:
            items = self._read()
            for it in items:
                if it["symbol"] == symbol:
                    return it, False
            if len(items) >= MAX_ITEMS:
                raise WatchlistFull(f"The watchlist holds at most {MAX_ITEMS} stocks. Remove one first.")
            item = {"symbol": symbol, "name": (name or "").strip()[:120], "added_at": datetime.now(timezone.utc).isoformat()}
            items.append(item)
            self._write(items)
            return item, True

    def remove(self, symbol: str) -> bool:
        symbol = (symbol or "").strip().upper()
        with self._lock:
            items = self._read()
            keep = [i for i in items if i["symbol"] != symbol]
            if len(keep) == len(items):
                return False
            self._write(keep)
            return True


def _default_closes(symbol: str) -> pd.Series:
    return fetch_history(symbol, years=0.6)


class QuoteService:
    """Last close, 1-day and 1-month change and a 3-month sparkline. Cached 10 minutes."""

    def __init__(self, close_fn: CloseFn = _default_closes, ttl: float = 600):
        self.close_fn, self.ttl = close_fn, ttl
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def quote(self, symbol: str) -> dict:
        with self._lock:
            hit = self._cache.get(symbol)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
        close = self.close_fn(symbol).dropna()
        if close.empty:
            raise ValueError(f"No prices for {symbol}")
        last = float(close.iloc[-1])

        def chg(n):
            return round((last / float(close.iloc[-1 - n]) - 1) * 100, 2) if len(close) > n else None

        spark = close.iloc[-SPARK_DAYS:]
        q = {
            "last": round(last, 4),
            "as_of": close.index[-1].strftime("%Y-%m-%d"),
            "change_1d_pct": chg(1),
            "change_1m_pct": chg(21),
            "spark": [round(float(v), 4) for v in spark.to_numpy()],
            "spark_start": spark.index[0].strftime("%Y-%m-%d"),
            "volatility_pct": round(float(np.std(np.diff(np.log(close.to_numpy()))) * np.sqrt(252) * 100), 1)
            if len(close) > 20
            else None,
        }
        with self._lock:
            self._cache[symbol] = (time.time(), q)
        return q
