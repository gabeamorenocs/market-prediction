"""Display-only context for a ticker: current fundamentals, next earnings and
recent news with a lexicon sentiment score. Cached in memory for an hour."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

from ..data import market
from ..data.sentiment import label, score_text

TTL_SECONDS = 3600


class ContextService:
    def __init__(
        self,
        snapshot_fn: Callable[[str], dict] = market.fetch_snapshot,
        news_fn: Callable[[str], list] = market.fetch_news,
        ttl: float = TTL_SECONDS,
    ):
        self.snapshot_fn, self.news_fn, self.ttl = snapshot_fn, news_fn, ttl
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def get(self, ticker: str) -> dict:
        with self._lock:
            hit = self._cache.get(ticker)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
        with ThreadPoolExecutor(max_workers=2) as pool:
            snap_f, news_f = pool.submit(self.snapshot_fn, ticker), pool.submit(self.news_fn, ticker)
            snapshot, news = snap_f.result(), news_f.result()

        for n in news:
            n["sentiment_score"] = score_text(f"{n.get('title', '')}. {n.get('summary', '')}")
            n["sentiment"] = label(n["sentiment_score"])
        scores = [n["sentiment_score"] for n in news]
        avg = round(sum(scores) / len(scores), 3) if scores else None
        result = {
            "ticker": ticker,
            "fundamentals": snapshot,
            "news": news,
            "news_sentiment": {"average": avg, "label": label(avg) if avg is not None else None, "count": len(news)},
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "note": "Context only. News is not used by the models (no free historical news to train on); "
            "fundamentals shown are today's values, not point-in-time.",
        }
        with self._lock:
            self._cache[ticker] = (time.time(), result)
        return result
