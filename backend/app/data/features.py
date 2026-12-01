"""Point-in-time feature engineering for the multi-factor model.

Every feature on row ``t`` uses only information available at the close of
trading day ``t`` (no look-ahead):
  * rolling windows look backwards only;
  * market/rate series are forward-filled onto the stock's calendar, never back-filled;
  * earnings are reported around the close, so a report dated ``d`` only becomes
    visible on the next trading day (``d < t``, strictly).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

QUARTER_DAYS = 91.0
WARMUP = 60  # longest rolling window used below

NEWS_NOTE = (
    "Not used for training: Yahoo exposes only the ~10 latest headlines and there is no free "
    "historical news archive to train or backtest on. Shown as context with a sentiment score instead."
)


@dataclass
class FeatureSet:
    frame: pd.DataFrame  # "close" + feature columns, warm-up rows removed
    groups: dict[str, list[str]]  # factor group -> feature columns
    unavailable: dict[str, str] = field(default_factory=dict)  # factor group -> reason

    @property
    def columns(self) -> list[str]:
        return [c for cols in self.groups.values() for c in cols]


def _price_features(close: pd.Series) -> pd.DataFrame:
    lr = np.log(close)
    r1 = lr.diff()
    return pd.DataFrame(
        {
            "ret_1d": r1,
            "ret_5d": lr.diff(5),
            "ret_20d": lr.diff(20),
            "volatility_20d": r1.rolling(20).std(),
            "ma50_gap": lr - np.log(close.rolling(50).mean()),
        }
    )


def _volume_features(volume: pd.Series) -> pd.DataFrame | None:
    if (volume > 0).mean() < 0.9:
        return None
    v = volume.where(volume > 0).ffill()
    lv = np.log(v)
    return pd.DataFrame(
        {
            "volume_vs_20d": lv - np.log(v.rolling(20).mean()),
            "volume_vs_20d_avg5": (lv - np.log(v.rolling(20).mean())).rolling(5).mean(),
            "volume_trend_5_60": np.log(v.rolling(5).mean() / v.rolling(60).mean()),
        }
    )


def _market_features(close: pd.Series, market: pd.DataFrame) -> pd.DataFrame | None:
    cols = {}
    r1 = np.log(close).diff()
    if "spx" in market:
        spx = np.log(market["spx"])
        m1 = spx.diff()
        cols["spx_ret_1d"] = m1
        cols["spx_ret_20d"] = spx.diff(20)
        cols["rel_strength_20d"] = np.log(close).diff(20) - spx.diff(20)
        cols["beta_60d"] = r1.rolling(60).cov(m1) / m1.rolling(60).var()
    if "vix" in market:
        lv = np.log(market["vix"])
        cols["vix_level"] = lv
        cols["vix_chg_5d"] = lv.diff(5)
    return pd.DataFrame(cols) if cols else None


def _rate_features(market: pd.DataFrame) -> pd.DataFrame | None:
    cols = {}
    if "tnx" in market:
        cols["yield_10y"] = market["tnx"]
        cols["yield_10y_chg_20d"] = market["tnx"].diff(20)
    if "irx" in market:
        cols["yield_3m"] = market["irx"]
    if "tnx" in market and "irx" in market:
        cols["term_spread"] = market["tnx"] - market["irx"]
    return pd.DataFrame(cols) if cols else None


def _asof_reports(index: pd.DatetimeIndex, reports: pd.DataFrame) -> pd.DataFrame:
    """For each date in ``index`` take the latest report strictly before it."""
    left = pd.DataFrame({"t": index})
    right = reports.reset_index(names="report_date").sort_values("report_date")
    merged = pd.merge_asof(left, right, left_on="t", right_on="report_date", allow_exact_matches=False)
    merged.index = index
    return merged


def _earnings_features(close: pd.Series, earnings: pd.DataFrame):
    """Returns (earnings_df | None, fundamentals_df | None)."""
    if earnings is None or earnings.empty or "eps_reported" not in earnings:
        return None, None
    rep = earnings.dropna(subset=["eps_reported"]).sort_index()
    if len(rep) < 2:
        return None, None

    rep = rep.assign(
        ttm_eps=rep["eps_reported"].rolling(4).sum(),
    )
    rep["ttm_eps_prev"] = rep["ttm_eps"].shift(4)
    a = _asof_reports(close.index, rep)

    days_since = (a["t"] - a["report_date"]).dt.days
    earn = pd.DataFrame(
        {
            # phase in the quarterly cycle; next report is expected ~91 days after the last
            "days_since_earnings": (days_since / QUARTER_DAYS).clip(upper=1.5),
            "earnings_due_soon": ((QUARTER_DAYS - days_since) <= 10).astype(float).where(days_since.notna()),
            "last_eps_surprise": (a["surprise_pct"] / 100).clip(-1, 1) if "surprise_pct" in a else np.nan,
        },
        index=close.index,
    )

    fund = None
    if a["ttm_eps"].notna().mean() > 0.8:
        fund = pd.DataFrame({"earnings_yield": a["ttm_eps"] / close}, index=close.index)
        growth = (a["ttm_eps"] - a["ttm_eps_prev"]) / a["ttm_eps_prev"].abs()
        if growth.notna().mean() > 0.8:
            fund["eps_growth_yoy"] = growth.clip(-2, 2)
    return earn, fund


def build_features(prices: pd.DataFrame, market: pd.DataFrame | None = None, earnings: pd.DataFrame | None = None) -> FeatureSet:
    """``prices`` has ``close`` and ``volume`` columns on the stock's trading calendar."""
    close = prices["close"].astype(float)
    idx = close.index
    market = (market.reindex(idx.union(market.index)).sort_index().ffill().reindex(idx)) if market is not None and not market.empty else pd.DataFrame(index=idx)

    blocks: dict[str, pd.DataFrame | None] = {
        "price": _price_features(close),
        "volume": _volume_features(prices["volume"]) if "volume" in prices else None,
        "market": _market_features(close, market),
        "rates": _rate_features(market),
    }
    blocks["earnings"], blocks["fundamentals"] = _earnings_features(close, earnings)

    reasons = {
        "volume": "No reliable volume data for this symbol (e.g. an index).",
        "market": "Market index data (S&P 500 / VIX) could not be downloaded.",
        "rates": "Treasury yield data could not be downloaded.",
        "earnings": "No earnings history for this symbol (ETFs/indices) or the download failed.",
        "fundamentals": "Not enough reported quarterly EPS to compute trailing fundamentals.",
    }
    unavailable: dict[str, str] = {}
    parts, groups = [], {}
    for name, block in blocks.items():
        if block is None or block.empty:
            unavailable[name] = reasons[name]
            continue
        block = block.replace([np.inf, -np.inf], np.nan).ffill()
        # A group that is still mostly empty after the warm-up period is unusable.
        if block.iloc[WARMUP:].isna().mean().max() > 0.2:
            unavailable[name] = reasons[name]
            continue
        parts.append(block)
        groups[name] = list(block.columns)
    unavailable["news"] = NEWS_NOTE

    frame = pd.concat([close.rename("close"), *parts], axis=1).iloc[WARMUP:].dropna()
    return FeatureSet(frame=frame, groups=groups, unavailable=unavailable)
