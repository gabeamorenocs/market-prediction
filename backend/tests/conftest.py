from pathlib import Path

import numpy as np
import pandas as pd
import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "sample_prices.csv"


@pytest.fixture(autouse=True)
def isolated_improve_dir(tmp_path, monkeypatch):
    """Never touch the real self-improvement state (champion, ledger) in tests."""
    d = tmp_path / "improve"
    monkeypatch.setenv("IMPROVE_DIR", str(d))
    return d


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    """Fixture shaped like yfinance's Ticker.history() output (tz-aware index, Close column)."""
    df = pd.read_csv(FIXTURE, parse_dates=["Date"]).set_index("Date")
    df.index = df.index.tz_localize("America/New_York")
    return df


@pytest.fixture(scope="session")
def prices(raw_frame) -> pd.Series:
    s = raw_frame["Close"].copy()
    s.index = s.index.tz_localize(None)
    s.name = "close"
    return s


@pytest.fixture
def fake_history(raw_frame):
    """A drop-in replacement for the yfinance call: knows only 'TEST'."""

    def _fn(ticker, start):
        if ticker == "TEST":
            return raw_frame
        return pd.DataFrame()

    return _fn


@pytest.fixture(scope="session")
def ohlcv(raw_frame) -> pd.DataFrame:
    df = raw_frame.rename(columns={"Close": "close", "Volume": "volume"})[["close", "volume"]].astype(float)
    df.index = df.index.tz_localize(None)
    return df


@pytest.fixture(scope="session")
def market_frame(ohlcv) -> pd.DataFrame:
    """Synthetic S&P 500 / VIX / 10y / 3m series on the fixture calendar."""
    rng = np.random.default_rng(3)
    n = len(ohlcv)
    return pd.DataFrame(
        {
            "spx": 4000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))),
            "vix": np.clip(18 + np.cumsum(rng.normal(0, 0.6, n)), 10, 60),
            "tnx": 4 + np.cumsum(rng.normal(0, 0.03, n)),
            "irx": 5 + np.cumsum(rng.normal(0, 0.02, n)),
        },
        index=ohlcv.index,
    )


@pytest.fixture(scope="session")
def earnings_frame(ohlcv) -> pd.DataFrame:
    """Quarterly reports every 63 trading days, starting before the fixture window."""
    dates = pd.bdate_range(end=ohlcv.index[-10], periods=12, freq="63B")
    eps = np.linspace(1.0, 1.6, len(dates))
    est = eps * 0.97
    return pd.DataFrame(
        {"eps_estimate": est, "eps_reported": eps, "surprise_pct": (eps / est - 1) * 100}, index=dates
    )


@pytest.fixture(scope="session")
def feature_set(ohlcv, market_frame, earnings_frame):
    from app.data.features import build_features

    return build_features(ohlcv, market_frame, earnings_frame)
