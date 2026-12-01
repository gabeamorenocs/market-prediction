"""Forecast-vs-actual records: the common currency of the improvement loop.

One *unit* = one forecast made at one origin for one ticker, with the price
path that actually followed. Walk-forward backtests and the live ledger both
produce ``Records``, so the same error analysis and the same error corrector
work on either.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

Z95 = 1.96

# Market/stock conditions at the forecast origin. Errors are broken down by
# these to find *where* the model is wrong (biased or over/under-confident).
REGIME_LABELS = {
    "r_high_vix": "VIX above 20 (fearful market)",
    "r_vix_rising": "VIX up >10% in 5 days",
    "r_high_volatility": "Stock volatility above its 1-year median",
    "r_volume_spike": "Trading volume >15% above normal (5-day avg)",
    "r_earnings_in_window": "Earnings report expected inside the forecast window",
    "r_eps_beat": "Last earnings beat estimates by >5%",
    "r_rates_rising": "10-year yield up >15bp in 20 days",
    "r_inverted_curve": "Yield curve inverted (3m above 10y)",
    "r_market_down": "S&P 500 down over the last 20 days",
    "r_outperforming": "Stock beat the S&P 500 over the last 20 days",
    "r_news_positive": "Positive news sentiment at forecast time (live only)",
    "r_news_negative": "Negative news sentiment at forecast time (live only)",
}


def regime_flags(frame: pd.DataFrame) -> dict[str, bool]:
    """Condition flags at the last row of ``frame`` (point-in-time: only rows up
    to the origin are passed in). Flags whose inputs are missing are omitted."""
    row = frame.iloc[-1]
    out: dict[str, bool] = {}

    def has(c):
        return c in frame.columns and pd.notna(row[c])

    if has("vix_level"):
        out["r_high_vix"] = bool(row["vix_level"] > np.log(20))
    if has("vix_chg_5d"):
        out["r_vix_rising"] = bool(row["vix_chg_5d"] > np.log(1.1))
    if has("volatility_20d"):
        med = frame["volatility_20d"].iloc[-250:].median()
        out["r_high_volatility"] = bool(row["volatility_20d"] > med)
    if has("volume_vs_20d_avg5"):
        out["r_volume_spike"] = bool(row["volume_vs_20d_avg5"] > np.log(1.15))
    if has("days_since_earnings"):
        # next report expected ~91 days after the last; a 30-trading-day window is ~42 calendar days
        out["r_earnings_in_window"] = bool(row["days_since_earnings"] * 91 >= 91 - 42)
    if has("last_eps_surprise"):
        out["r_eps_beat"] = bool(row["last_eps_surprise"] > 0.05)
    if has("yield_10y_chg_20d"):
        out["r_rates_rising"] = bool(row["yield_10y_chg_20d"] > 0.15)
    if has("term_spread"):
        out["r_inverted_curve"] = bool(row["term_spread"] < 0)
    if has("spx_ret_20d"):
        out["r_market_down"] = bool(row["spx_ret_20d"] < 0)
    if has("rel_strength_20d"):
        out["r_outperforming"] = bool(row["rel_strength_20d"] > 0)
    return out


@dataclass
class Records:
    """``meta`` has one row per unit: ticker, origin, p0 (price at origin), end
    (date of the last actual used) and boolean ``r_*`` regime columns. The
    arrays are (units, horizon); ``actual`` is NaN where not yet known."""

    meta: pd.DataFrame
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    actual: np.ndarray

    def __len__(self) -> int:
        return len(self.meta)

    @property
    def horizon(self) -> int:
        return self.mean.shape[1] if self.mean.ndim == 2 else 0

    @classmethod
    def empty(cls, horizon: int = 0) -> "Records":
        z = np.zeros((0, horizon))
        return cls(pd.DataFrame(columns=["ticker", "origin", "p0", "end"]), z, z, z, z)

    @classmethod
    def concat(cls, parts: list["Records"]) -> "Records":
        parts = [p for p in parts if len(p)]
        if not parts:
            return cls.empty()
        meta = pd.concat([p.meta for p in parts], ignore_index=True)
        rcols = [c for c in meta.columns if c.startswith("r_")]
        meta[rcols] = meta[rcols].astype("boolean")
        return cls(meta, *(np.concatenate([getattr(p, k) for p in parts]) for k in ("mean", "lower", "upper", "actual")))

    def subset(self, mask) -> "Records":
        mask = np.asarray(mask, bool)
        return Records(self.meta[mask].reset_index(drop=True), self.mean[mask], self.lower[mask], self.upper[mask], self.actual[mask])

    def regimes(self) -> list[str]:
        return [c for c in self.meta.columns if c.startswith("r_") and self.meta[c].notna().any()]

    # ------------------------------------------------------------ error terms
    def centre_sd(self) -> tuple[np.ndarray, np.ndarray]:
        """Band centre and implied std, in log-price space."""
        lo, hi = np.log(self.lower), np.log(self.upper)
        return (lo + hi) / 2, (hi - lo) / (2 * Z95)

    def z(self) -> np.ndarray:
        """Standardised error: (log actual - log centre) / implied sd. For a well
        calibrated 95% band z has mean 0 and std 1; |z| > 1.96 is a miss."""
        c, sd = self.centre_sd()
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.log(self.actual) - c) / sd

    def unit_scores(self) -> pd.DataFrame:
        """Per-unit accuracy, ignoring steps whose actual isn't known yet."""
        a = self.actual
        known = ~np.isnan(a)
        alpha = 0.05
        miss = (self.lower - a) * (a < self.lower) + (a - self.upper) * (a > self.upper)
        isc = (self.upper - self.lower) + (2 / alpha) * np.where(known, miss, 0)
        isc = np.where(known, isc, np.nan)
        p0 = self.meta["p0"].to_numpy(float)[:, None]
        with np.errstate(invalid="ignore"):
            inside = np.where(known, (a >= self.lower) & (a <= self.upper), np.nan)
            ape = np.abs(a - self.mean) / a * 100
        n = known.sum(1)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows (nothing known yet)
            df = pd.DataFrame(
                {
                    "interval_score_pct": np.nanmean(isc / p0 * 100, axis=1),
                    "coverage": np.nanmean(inside, axis=1) * 100,
                    "mape": np.nanmean(ape, axis=1),
                }
            )
        df.loc[n == 0] = np.nan
        df["steps_known"] = n
        return df

    def summary(self) -> dict:
        s = self.unit_scores().dropna()
        if s.empty:
            return {"units": int(len(self)), "scored_units": 0}
        return {
            "units": int(len(self)),
            "scored_units": int(len(s)),
            "interval_score_pct": round(float(s["interval_score_pct"].mean()), 3),
            "coverage": round(float(s["coverage"].mean()), 1),
            "mape": round(float(s["mape"].mean()), 3),
        }
