from datetime import date

import pandas as pd
import pytest

from app.data.fetcher import DataFetchError, InvalidTickerError, fetch_history, normalize_ticker


def test_returns_clean_close_series(fake_history):
    s = fetch_history("test", years=5, history_fn=fake_history)
    assert s.name == "close"
    assert len(s) == 300
    assert s.index.tz is None
    assert s.index.is_monotonic_increasing
    assert (s > 0).all()


def test_start_date_respects_years_window(raw_frame):
    seen = {}

    def fn(ticker, start):
        seen["start"] = start
        return raw_frame

    fetch_history("TEST", years=2, history_fn=fn, today=date(2025, 1, 1))
    assert seen["start"] == date(2023, 1, 2)


def test_unknown_ticker_raises_clear_error(fake_history):
    with pytest.raises(InvalidTickerError, match="No price data"):
        fetch_history("ZZZZ", history_fn=fake_history)


@pytest.mark.parametrize("bad", ["", "   ", "AA PL", "$AAPL", "A" * 20, "../etc"])
def test_malformed_ticker_rejected(bad):
    with pytest.raises(InvalidTickerError):
        normalize_ticker(bad)


@pytest.mark.parametrize("good,expected", [("aapl", "AAPL"), (" brk-b ", "BRK-B"), ("^GSPC", "^GSPC")])
def test_ticker_normalized(good, expected):
    assert normalize_ticker(good) == expected


def test_drops_nans_and_duplicates(raw_frame):
    df = raw_frame.copy()
    df.iloc[5, df.columns.get_loc("Close")] = float("nan")
    df = pd.concat([df, df.iloc[[-1]]])
    s = fetch_history("TEST", history_fn=lambda t, st: df)
    assert s.isna().sum() == 0
    assert s.index.is_unique
    assert len(s) == 299


def test_too_little_history(raw_frame):
    with pytest.raises(InvalidTickerError, match="at least 60"):
        fetch_history("TEST", history_fn=lambda t, st: raw_frame.iloc[:30])


def test_provider_failure_wrapped():
    def boom(t, st):
        raise ConnectionError("network down")

    with pytest.raises(DataFetchError, match="network down"):
        fetch_history("TEST", history_fn=boom)
