"""Exogenous data from yfinance: market indices, interest rates, earnings,
fundamentals snapshot and recent news. Every fetcher fails soft: on error it
returns an empty result so a prediction can still run on the remaining factors."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Callable, Optional

import pandas as pd

log = logging.getLogger(__name__)

# Column name -> Yahoo symbol
MARKET_SYMBOLS = {
    "spx": "^GSPC",  # S&P 500 (broad market)
    "vix": "^VIX",  # implied volatility / fear gauge
    "tnx": "^TNX",  # 10-year Treasury yield, in percent
    "irx": "^IRX",  # 13-week T-bill yield, in percent
}

HistoryFn = Callable[[str, date], pd.DataFrame]


def _default_history(symbol: str, start: date) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(symbol).history(start=start.isoformat(), interval="1d", auto_adjust=True)


def _naive(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return (idx.tz_localize(None) if idx.tz is not None else idx).normalize()


def fetch_market_context(start: date, history_fn: Optional[HistoryFn] = None) -> pd.DataFrame:
    """Daily closes for the market/rate symbols, one column each. Missing symbols are omitted."""
    fn = history_fn or _default_history

    def one(item):
        col, sym = item
        try:
            df = fn(sym, start)
            if df is None or df.empty or "Close" not in df:
                return col, None
            s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            s.index = _naive(s.index)
            return col, s[~s.index.duplicated(keep="last")]
        except Exception as exc:
            log.warning("market data %s failed: %s", sym, exc)
            return col, None

    with ThreadPoolExecutor(max_workers=len(MARKET_SYMBOLS)) as pool:
        results = dict(pool.map(one, MARKET_SYMBOLS.items()))
    cols = {k: v for k, v in results.items() if v is not None and len(v)}
    return pd.DataFrame(cols).sort_index() if cols else pd.DataFrame()


def fetch_earnings(ticker: str, limit: int = 60) -> pd.DataFrame:
    """Past and scheduled earnings: index = report date (tz-naive), columns
    eps_estimate, eps_reported, surprise_pct. Empty on failure / no data (ETFs, indices)."""
    try:
        import yfinance as yf

        df = yf.Ticker(ticker).get_earnings_dates(limit=limit)
    except Exception as exc:
        log.warning("earnings for %s failed: %s", ticker, exc)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.rename(columns={"EPS Estimate": "eps_estimate", "Reported EPS": "eps_reported", "Surprise(%)": "surprise_pct"})
    out = out[[c for c in ("eps_estimate", "eps_reported", "surprise_pct") if c in out]].apply(pd.to_numeric, errors="coerce")
    out.index = _naive(out.index)
    return out[~out.index.duplicated(keep="first")].sort_index()


SNAPSHOT_FIELDS = {
    "shortName": "name",
    "sector": "sector",
    "industry": "industry",
    "marketCap": "market_cap",
    "trailingPE": "trailing_pe",
    "forwardPE": "forward_pe",
    "priceToBook": "price_to_book",
    "beta": "beta",
    "trailingEps": "trailing_eps",
    "dividendYield": "dividend_yield",
    "profitMargins": "profit_margin",
    "revenueGrowth": "revenue_growth",
    "earningsGrowth": "earnings_growth",
    "fiftyTwoWeekHigh": "high_52w",
    "fiftyTwoWeekLow": "low_52w",
}


def fetch_snapshot(ticker: str) -> dict:
    """Current fundamentals (not point-in-time; display only) and next earnings date."""
    try:
        import yfinance as yf

        t = yf.Ticker(ticker)
        info = t.info or {}
    except Exception as exc:
        log.warning("info for %s failed: %s", ticker, exc)
        return {}
    snap = {out: info.get(src) for src, out in SNAPSHOT_FIELDS.items() if info.get(src) is not None}
    try:
        cal = t.calendar or {}
        dates = cal.get("Earnings Date") or []
        if dates:
            snap["next_earnings"] = str(dates[0])
        if cal.get("Earnings Average") is not None:
            snap["next_eps_estimate"] = cal["Earnings Average"]
    except Exception:
        pass
    return snap


def fetch_news(ticker: str, limit: int = 10) -> list[dict]:
    """Most recent headlines (Yahoo only exposes ~10; there is no free history)."""
    try:
        import yfinance as yf

        raw = yf.Ticker(ticker).news or []
    except Exception as exc:
        log.warning("news for %s failed: %s", ticker, exc)
        return []
    items = []
    for n in raw[:limit]:
        c = n.get("content", n)  # yfinance >=0.2.50 nests under "content"
        title = c.get("title")
        if not title:
            continue
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") or c.get("link")
        items.append(
            {
                "title": title,
                "summary": c.get("summary") or "",
                "publisher": (c.get("provider") or {}).get("displayName") or c.get("publisher"),
                "published": c.get("pubDate") or c.get("displayTime"),
                "url": url if isinstance(url, str) and url.startswith("https://") else None,
            }
        )
    return items
