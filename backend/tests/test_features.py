import numpy as np
import pandas as pd
import pytest

from app.data.features import WARMUP, build_features
from app.data.fetcher import fetch_ohlcv
from app.data.sentiment import label, score_text


def test_fetch_ohlcv_has_volume(fake_history):
    df = fetch_ohlcv("TEST", history_fn=fake_history)
    assert list(df.columns) == ["close", "volume"]
    assert (df["volume"] > 0).all()


def test_all_factor_groups_present(feature_set):
    assert set(feature_set.groups) == {"price", "volume", "market", "rates", "earnings", "fundamentals"}
    assert set(feature_set.unavailable) == {"news"}
    assert "historical news" in feature_set.unavailable["news"]


def test_frame_is_clean(feature_set, ohlcv):
    f = feature_set.frame
    assert not f.isna().any().any()
    assert np.isfinite(f.to_numpy()).all()
    assert len(f) == len(ohlcv) - WARMUP
    assert list(f.columns) == ["close", *feature_set.columns]


def test_no_lookahead(ohlcv, market_frame, earnings_frame):
    """Changing anything after day k must not change any feature on days <= k."""
    k = 200
    base = build_features(ohlcv, market_frame, earnings_frame).frame
    p2, m2 = ohlcv.copy(), market_frame.copy()
    p2.iloc[k + 1 :] *= 1.5
    m2.iloc[k + 1 :] *= 0.5
    e2 = earnings_frame.copy()
    e2.loc[e2.index > ohlcv.index[k], "eps_reported"] *= 10
    changed = build_features(p2, m2, e2).frame
    cutoff = ohlcv.index[k]
    pd.testing.assert_frame_equal(base.loc[:cutoff], changed.loc[:cutoff])


def test_earnings_visible_only_after_report_day(feature_set, earnings_frame):
    f = feature_set.frame
    report = earnings_frame.index[earnings_frame.index > f.index[0]][0]
    on_day = f.loc[report, "days_since_earnings"]
    next_day = f.loc[f.index[f.index > report][0], "days_since_earnings"]
    assert on_day > 0.5  # still counting from the previous quarter's report
    assert next_day < 0.05  # the new report is now known


def test_missing_sources_degrade_gracefully(ohlcv):
    no_volume = ohlcv.assign(volume=0.0)
    fs = build_features(no_volume, pd.DataFrame(), pd.DataFrame())
    assert set(fs.groups) == {"price"}
    assert {"volume", "market", "rates", "earnings", "fundamentals", "news"} <= set(fs.unavailable)
    assert not fs.frame.isna().any().any()


def test_partial_market_data(ohlcv, market_frame):
    fs = build_features(ohlcv, market_frame[["tnx"]])
    assert fs.groups["rates"] == ["yield_10y", "yield_10y_chg_20d"]
    assert "market" in fs.unavailable


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Apple beats estimates as iPhone sales surge to record", "positive"),
        ("Tesla shares plunge after deliveries miss, analysts downgrade", "negative"),
        ("Company schedules annual shareholder meeting", "neutral"),
        ("Results did not disappoint investors", "positive"),
    ],
)
def test_sentiment(text, expected):
    assert label(score_text(text)) == expected


def test_sentiment_bounds():
    assert score_text("") == 0.0
    assert -1 <= score_text("surge plunge plunge") <= 1
