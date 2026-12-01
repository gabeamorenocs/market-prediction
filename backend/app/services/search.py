"""Find a stock by company name or ticker ("tesla", "coca cola", "MSFT").

Uses Yahoo Finance's free search (no API key). Results are cached for a day;
if Yahoo is unreachable, a small built-in list of well-known companies is
searched instead so the box still works offline for common names.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

SearchFn = Callable[[str], list[dict]]
ALLOWED_TYPES = {"EQUITY", "ETF", "INDEX"}
TTL_SECONDS = 24 * 3600

POPULAR = [
    ("AAPL", "Apple Inc.", "NASDAQ"),
    ("MSFT", "Microsoft Corporation", "NASDAQ"),
    ("NVDA", "NVIDIA Corporation", "NASDAQ"),
    ("AMZN", "Amazon.com, Inc.", "NASDAQ"),
    ("GOOGL", "Alphabet Inc. (Google)", "NASDAQ"),
    ("META", "Meta Platforms, Inc. (Facebook)", "NASDAQ"),
    ("TSLA", "Tesla, Inc.", "NASDAQ"),
    ("NFLX", "Netflix, Inc.", "NASDAQ"),
    ("AMD", "Advanced Micro Devices, Inc.", "NASDAQ"),
    ("INTC", "Intel Corporation", "NASDAQ"),
    ("JPM", "JPMorgan Chase & Co.", "NYSE"),
    ("BAC", "Bank of America Corporation", "NYSE"),
    ("V", "Visa Inc.", "NYSE"),
    ("MA", "Mastercard Incorporated", "NYSE"),
    ("XOM", "Exxon Mobil Corporation", "NYSE"),
    ("CVX", "Chevron Corporation", "NYSE"),
    ("KO", "The Coca-Cola Company", "NYSE"),
    ("PEP", "PepsiCo, Inc.", "NASDAQ"),
    ("WMT", "Walmart Inc.", "NYSE"),
    ("COST", "Costco Wholesale Corporation", "NASDAQ"),
    ("DIS", "The Walt Disney Company", "NYSE"),
    ("NKE", "NIKE, Inc.", "NYSE"),
    ("MCD", "McDonald's Corporation", "NYSE"),
    ("JNJ", "Johnson & Johnson", "NYSE"),
    ("PFE", "Pfizer Inc.", "NYSE"),
    ("BA", "The Boeing Company", "NYSE"),
    ("SPY", "SPDR S&P 500 ETF Trust", "NYSE Arca"),
    ("QQQ", "Invesco QQQ Trust (Nasdaq-100)", "NASDAQ"),
]


def _yahoo_search(query: str) -> list[dict]:
    import yfinance as yf

    return yf.Search(query, max_results=10, news_count=0, enable_fuzzy_query=True).quotes


def _clean(quotes: list[dict], limit: int) -> list[dict]:
    out, seen = [], set()
    for q in quotes or []:
        sym, kind = q.get("symbol"), (q.get("quoteType") or "").upper()
        if not sym or kind not in ALLOWED_TYPES or sym in seen:
            continue
        seen.add(sym)
        out.append(
            {
                "symbol": sym,
                "name": q.get("longname") or q.get("shortname") or sym,
                "exchange": q.get("exchDisp") or q.get("exchange") or "",
                "type": {"EQUITY": "Stock", "ETF": "ETF", "INDEX": "Index"}[kind],
                "sector": q.get("sectorDisp") or q.get("sector"),
            }
        )
        if len(out) >= limit:
            break
    return out


def popular_matches(query: str, limit: int = 8) -> list[dict]:
    q = query.strip().lower()
    hits = [
        (0 if sym.lower() == q else 1 if sym.lower().startswith(q) else 2, sym, name, ex)
        for sym, name, ex in POPULAR
        if sym.lower().startswith(q) or q in name.lower()
    ]
    return [
        {"symbol": s, "name": n, "exchange": e, "type": "ETF" if s in {"SPY", "QQQ"} else "Stock", "sector": None}
        for _, s, n, e in sorted(hits)[:limit]
    ]


class SearchService:
    def __init__(self, search_fn: SearchFn = _yahoo_search, ttl: float = TTL_SECONDS):
        self.search_fn, self.ttl = search_fn, ttl
        self._cache: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()

    def search(self, query: str, limit: int = 8) -> dict:
        key = " ".join(query.lower().split())
        with self._lock:
            hit = self._cache.get(key)
            if hit and time.time() - hit[0] < self.ttl:
                return hit[1]
        source = "yahoo"
        try:
            results = _clean(self.search_fn(key), limit)
        except Exception:  # offline / Yahoo hiccup: fall back to the built-in list
            results, source = popular_matches(key, limit), "offline"
        if not results and source == "yahoo":
            results = popular_matches(key, limit)
        body = {"query": query, "results": results, "source": source}
        if source == "yahoo":
            with self._lock:
                self._cache[key] = (time.time(), body)
        return body
