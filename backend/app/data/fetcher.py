"""Historical price ingestion via yfinance (free, no API key)."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Callable, Optional

import pandas as pd

TICKER_PATTERN = re.compile(r"^[A-Z0-9^][A-Z0-9.\-^=]{0,14}$")

# A history function takes (ticker, start_date) and returns a DataFrame with a
# "Close" column indexed by date. It is injectable so tests never hit the network.
HistoryFn = Callable[[str, date], pd.DataFrame]


class InvalidTickerError(ValueError):
    """Raised when a ticker is malformed or returns no price data."""


class DataFetchError(RuntimeError):
    """Raised when the data provider fails for reasons other than a bad ticker."""


def normalize_ticker(ticker: str) -> str:
    t = (ticker or "").strip().upper()
    if not TICKER_PATTERN.match(t):
        raise InvalidTickerError(
            f"'{ticker}' is not a valid ticker symbol. Use letters/digits such as AAPL, BRK-B or ^GSPC."
        )
    return t


def _yfinance_history(ticker: str, start: date) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so tests don't need network access

    return yf.Ticker(ticker).history(start=start.isoformat(), interval="1d", auto_adjust=True)


def history_start(years: float, today: Optional[date] = None) -> date:
    if years <= 0:
        raise ValueError("years must be positive")
    return (today or date.today()) - timedelta(days=int(round(years * 365.25)))


def fetch_ohlcv(
    ticker: str,
    years: float = 5,
    history_fn: Optional[HistoryFn] = None,
    today: Optional[date] = None,
) -> pd.DataFrame:
    """Return daily ``close`` and ``volume`` for ``ticker`` over the last ``years`` years.

    tz-naive DatetimeIndex, ascending, one row per trading day, rows with a
    missing/non-positive close removed. ``volume`` is 0 where the provider has none.
    """
    symbol = normalize_ticker(ticker)
    start = history_start(years, today)
    fn = history_fn or _yfinance_history

    try:
        df = fn(symbol, start)
    except InvalidTickerError:
        raise
    except Exception as exc:  # network errors, provider changes, etc.
        raise DataFetchError(f"Could not download data for {symbol}: {exc}") from exc

    if df is None or len(df) == 0 or "Close" not in df.columns:
        raise InvalidTickerError(f"No price data found for ticker '{symbol}'. Check the symbol and try again.")

    def col(name):
        c = df[name]
        if isinstance(c, pd.DataFrame):  # defensive: multi-index columns
            c = c.iloc[:, 0]
        return pd.to_numeric(c, errors="coerce")

    out = pd.DataFrame({"close": col("Close")})
    out["volume"] = col("Volume").fillna(0.0) if "Volume" in df.columns else 0.0
    out = out[out["close"] > 0].dropna(subset=["close"])

    idx = pd.DatetimeIndex(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index().astype(float)

    if len(out) < 60:
        raise InvalidTickerError(
            f"Only {len(out)} trading days of data for '{symbol}'; at least 60 are needed to train a model."
        )
    return out


def fetch_history(
    ticker: str,
    years: float = 5,
    history_fn: Optional[HistoryFn] = None,
    today: Optional[date] = None,
) -> pd.Series:
    """Return daily closing prices for ``ticker`` over the last ``years`` years
    as a float Series named "close" (see ``fetch_ohlcv``)."""
    return fetch_ohlcv(ticker, years, history_fn, today)["close"].rename("close")
