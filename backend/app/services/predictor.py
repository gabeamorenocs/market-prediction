"""Orchestrates fetch -> (cached) train -> evaluate -> forecast."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd

from ..data.features import FeatureSet, build_features
from ..data.fetcher import fetch_history, fetch_ohlcv, history_start, normalize_ticker
from ..data.market import fetch_earnings, fetch_market_context
from ..improve.champion import Champion, load_champion
from ..improve.ledger import Ledger
from ..improve.records import regime_flags
from ..models import MODEL_REGISTRY, coverage, horizon_bucket, interval_score, mape, rmse
from .cache import CacheEntry, ModelCache

log = logging.getLogger("market-prediction")

FetchFn = Callable[[str, float], pd.Series]
# Returns (full close history for display, point-in-time feature set for training)
FactorDataFn = Callable[[str, float], "tuple[pd.Series, FeatureSet]"]
Data = Union[pd.Series, pd.DataFrame]

DISCLAIMER = "Educational use only. Predictions are not financial advice."

FACTOR_GROUP_LABELS = {
    "price": "Price momentum & volatility",
    "volume": "Trading volume",
    "market": "Market-wide (S&P 500, VIX, beta)",
    "rates": "Interest rates (10y, 3m, term spread)",
    "earnings": "Earnings cycle & EPS surprises",
    "fundamentals": "Fundamentals (earnings yield, EPS growth)",
    "news": "News headlines",
}

_market_cache: dict[float, tuple[float, pd.DataFrame]] = {}
_market_lock = threading.Lock()


def _market_context(years: float) -> pd.DataFrame:
    """Market/rate series are shared by every ticker: keep them for an hour."""
    with _market_lock:
        hit = _market_cache.get(years)
        if hit and time.time() - hit[0] < 3600:
            return hit[1]
    df = fetch_market_context(history_start(years))
    if not df.empty:
        with _market_lock:
            _market_cache[years] = (time.time(), df)
    return df


def default_factor_data(ticker: str, years: float):
    prices = fetch_ohlcv(ticker, years)
    return prices["close"].rename("close"), build_features(prices, _market_context(years), fetch_earnings(ticker))


def holdout_size(n: int) -> int:
    """Hold out the last ~30 trading days (or 10% of short series) for scoring."""
    return int(max(5, min(30, n // 10)))


def evaluate(make_model: Callable[[int], object], data: Data, holdout: int, groups=None) -> dict:
    """Train on everything except the last ``holdout`` days, forecast them
    multi-step (exactly how the model is used) and score against reality."""
    train, test = data.iloc[:-holdout], data.iloc[-holdout:]
    actual = test["close"] if isinstance(test, pd.DataFrame) else test
    model = make_model(holdout)
    model.fit(train, groups) if getattr(model, "requires_features", False) else model.fit(train)
    fc = model.predict(holdout)
    p0 = float((train["close"] if isinstance(train, pd.DataFrame) else train).iloc[-1])
    return {
        "rmse": round(rmse(actual.values, fc.mean), 4),
        "mape": round(mape(actual.values, fc.mean), 4),
        "band_coverage": round(coverage(actual.values, fc.lower, fc.upper), 1),
        "interval_score_pct": round(interval_score(actual.values, fc.lower, fc.upper) / p0 * 100, 3),
        "holdout_days": holdout,
        "holdout": [
            {"date": d.strftime("%Y-%m-%d"), "actual": round(float(a), 4), "predicted": round(float(p), 4)}
            for d, a, p in zip(actual.index, actual.values, fc.mean)
        ],
    }


def future_trading_days(last: pd.Timestamp, steps: int) -> pd.DatetimeIndex:
    """Next ``steps`` weekdays after ``last`` (exchange holidays are not modelled)."""
    return pd.bdate_range(last + pd.Timedelta(days=1), periods=steps)


class Predictor:
    """Fetch -> (cached) train -> evaluate -> forecast, and log every forecast
    to the ledger so it can later be scored against the real prices."""

    def __init__(
        self,
        cache: Optional[ModelCache] = None,
        fetch_fn: Optional[FetchFn] = None,
        factor_data_fn: Optional[FactorDataFn] = None,
        champion_fn: Callable[[], Champion] = load_champion,
        ledger: Optional[Ledger] = None,
    ):
        self.cache = cache or ModelCache()
        self.champion_fn = champion_fn
        self.ledger = ledger
        self.fetch_fn = fetch_fn or (lambda t, y: fetch_history(t, years=y))
        self.factor_data_fn = factor_data_fn or default_factor_data
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()

    def _lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks[key]

    def _train(
        self, key: str, ticker: str, model_name: str, years: float, horizon: int, champion: Optional[Champion] = None
    ) -> tuple[CacheEntry, bool]:
        # One training job per key at a time; concurrent identical requests wait
        # and then reuse the freshly cached model.
        with self._lock(key):
            cached = self.cache.get(key)
            if cached is not None:
                return cached, True
            cls = MODEL_REGISTRY[model_name]
            if getattr(cls, "requires_features", False):
                history, fs = self.factor_data_fn(ticker, years)
                data, groups = fs.frame, fs.groups
                make = champion.build if champion is not None else (lambda h: cls(horizon=h))
                metrics = evaluate(make, data, holdout_size(len(data)), groups)
                model = make(horizon).fit(data, groups)
                used = getattr(model, "groups", None) or fs.groups
                unavailable = dict(fs.unavailable)
                for g in fs.groups:
                    if g not in used:
                        unavailable[g] = (
                            "Dropped by the self-improvement loop: removing it made walk-forward forecasts "
                            "more accurate on past data."
                        )
                factors = {"used": used, "unavailable": unavailable, "importance": model.importance}
                metrics["regimes"] = regime_flags(data)
            else:
                history = data = self.fetch_fn(ticker, years)
                factors = {"used": {"price": ["close"]}, "unavailable": {}, "importance": {}}
                metrics = evaluate(lambda h: cls(), data, holdout_size(len(data)))
                model = cls().fit(data)
            entry = CacheEntry(model=model, history=history, metrics={**metrics, "factors": factors})
            self.cache.put(key, entry)
            return entry, False

    def predict(self, ticker: str, days: int = 30, model_name: str = "lstm", years: float = 5) -> dict:
        ticker = normalize_ticker(ticker)
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{model_name}'. Choose one of: {', '.join(MODEL_REGISTRY)}")
        key = f"{ticker}_{model_name}_{years:g}y"
        horizon = days
        champion = None
        if getattr(MODEL_REGISTRY[model_name], "requires_features", False):
            # Direct multi-horizon model: one cached model per horizon bucket.
            horizon = horizon_bucket(days)
            champion = self.champion_fn()
            # a new champion (or a refit error corrector) means a new cache entry
            key += f"_h{horizon}_{champion.tag}"
        entry, cache_hit = self._train(key, ticker, model_name, years, horizon, champion)

        series: pd.Series = entry.history
        fc = entry.model.predict(days)
        dates = future_trading_days(series.index[-1], days)
        factors = entry.metrics.get("factors", {})

        def r(x):
            return round(float(x), 4)

        parts = None
        if hasattr(entry.model, "forecast_parts"):
            try:
                parts = entry.model.forecast_parts(days)
            except Exception:  # display-only extra; never fail a forecast over it
                parts = None

        ledger_id = self._record(ticker, model_name, champion, series, fc, entry.metrics.get("regimes"))
        improvement = None
        if champion is not None:
            applies = bool(getattr(entry.model, "corrector_applies", False))
            improvement = {
                "champion": champion.tag,
                "promoted_at": champion.promoted_at,
                "change": champion.change,
                "corrector_applied": applies,
                "corrector": entry.model.corrector.describe() if applies else [],
            }

        return {
            "ticker": ticker,
            "model": model_name,
            "horizon_days": days,
            "historical": [{"date": d.strftime("%Y-%m-%d"), "close": r(v)} for d, v in series.items()],
            "predicted": [
                {"date": d.strftime("%Y-%m-%d"), "predicted": r(m), "lower": r(lo), "upper": r(hi)}
                for d, m, lo, hi in zip(dates, fc.mean, fc.lower, fc.upper)
            ],
            "metadata": {
                "model": model_name,
                "model_label": entry.model.label,
                "model_spec": entry.model.describe(),
                "training_date": datetime.fromtimestamp(entry.trained_at, tz=timezone.utc).isoformat(),
                "cache_hit": cache_hit,
                "training_points": int(len(series)),
                "history_start": series.index[0].strftime("%Y-%m-%d"),
                "history_end": series.index[-1].strftime("%Y-%m-%d"),
                "years": years,
                "confidence_level": fc.confidence,
                "rmse": entry.metrics["rmse"],
                "mape": entry.metrics["mape"],
                "band_coverage": entry.metrics.get("band_coverage"),
                "interval_score_pct": entry.metrics.get("interval_score_pct"),
                "holdout_days": entry.metrics["holdout_days"],
                "holdout": entry.metrics["holdout"],
                "signal_weight": getattr(entry.model, "shrink", None),
                "factors": {
                    "used": [
                        {"group": g, "label": FACTOR_GROUP_LABELS.get(g, g), "features": cols, "importance": factors.get("importance", {}).get(g)}
                        for g, cols in factors.get("used", {}).items()
                    ],
                    "unavailable": [
                        {"group": g, "label": FACTOR_GROUP_LABELS.get(g, g), "reason": why}
                        for g, why in factors.get("unavailable", {}).items()
                    ],
                },
                "improvement": improvement,
                "forecast_parts": parts,
                "ledger_id": ledger_id,
                "last_close": r(series.iloc[-1]),
                "predicted_change_pct": r((fc.mean[-1] / series.iloc[-1] - 1) * 100),
                "disclaimer": DISCLAIMER,
            },
        }

    def _record(self, ticker, model_name, champion, series, fc, regimes) -> Optional[int]:
        if self.ledger is None:
            return None
        try:
            return self.ledger.record(
                ticker,
                model_name,
                origin=series.index[-1].strftime("%Y-%m-%d"),
                p0=float(series.iloc[-1]),
                mean=fc.mean,
                lower=fc.lower,
                upper=fc.upper,
                version=champion.version if champion is not None else 0,
                regimes=regimes,
            )
        except Exception:  # the ledger must never break a prediction
            log.exception("could not record forecast in ledger")
            return None
