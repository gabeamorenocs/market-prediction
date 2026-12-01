"""Rolling-origin backtest: does a model actually beat simpler ones?

For each ticker, pick several forecast origins spaced ``step`` trading days apart
in the most recent history. At each origin, fit every model only on data up to
that day, forecast ``horizon`` days, and score against what happened.

    python -m app.services.backtest AAPL TSLA MSFT --origins 8 --horizon 30

Metrics (averaged over origins, then tickers):
  * MAPE              point accuracy, % (lower is better)
  * Coverage          % of actual prices inside the 95% band (target ~95)
  * Interval score    Winkler score as % of price: band width + penalty for misses (lower is better)
  * Skill vs naive    1 - IS(model)/IS(naive), % (higher is better; >0 beats a random walk)
"""

from __future__ import annotations

import argparse
import json
import time
import warnings

import numpy as np
import pandas as pd

from ..data.features import build_features
from ..data.fetcher import fetch_ohlcv, history_start
from ..data.market import fetch_earnings, fetch_market_context
from ..models import ArimaForecaster, FactorLstmForecaster, LstmForecaster, NaiveForecaster, coverage, interval_score, mape


MODELS = {
    "naive": lambda h: NaiveForecaster(),
    "arima": lambda h: ArimaForecaster(),
    "lstm": lambda h: LstmForecaster(),
    "factor_lstm": lambda h: FactorLstmForecaster(horizon=h),
    "factor_lstm_flat": lambda h: FactorLstmForecaster(horizon=h, drift=False),  # no expected-return drift
}


def backtest_ticker(ticker, market, years=5, horizon=30, n_origins=8, step=21, models=tuple(MODELS)) -> pd.DataFrame:
    prices = fetch_ohlcv(ticker, years)
    fs = build_features(prices, market, fetch_earnings(ticker))
    close = prices["close"]
    rows = []
    for i in range(n_origins):
        o = len(close) - horizon - 1 - i * step
        origin = close.index[o]
        actual = close.iloc[o + 1 : o + 1 + horizon].to_numpy()
        for name in models:
            model = MODELS[name](horizon)
            t0 = time.time()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if getattr(model, "requires_features", False):
                    model.fit(fs.frame.loc[:origin], fs.groups)
                else:
                    model.fit(close.iloc[: o + 1])
                fc = model.predict(horizon)
            p0 = close.iloc[o]
            rows.append(
                {
                    "ticker": ticker,
                    "origin": origin.date().isoformat(),
                    "model": name,
                    "mape": mape(actual, fc.mean),
                    "coverage": coverage(actual, fc.lower, fc.upper),
                    "width_pct": float(np.mean((fc.upper - fc.lower) / p0) * 100),
                    "interval_score_pct": interval_score(actual, fc.lower, fc.upper) / p0 * 100,
                    "end_error_pct": float((fc.mean[-1] / actual[-1] - 1) * 100),
                    "seconds": time.time() - t0,
                }
            )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    per_ticker = df.groupby(["ticker", "model"])[["mape", "coverage", "width_pct", "interval_score_pct"]].mean()
    naive = per_ticker.xs("naive", level="model")["interval_score_pct"] if "naive" in df["model"].unique() else None
    if naive is not None:
        per_ticker["skill_vs_naive"] = [
            (1 - v / naive[t]) * 100 for (t, _), v in per_ticker["interval_score_pct"].items()
        ]
    return per_ticker


DEFAULT_MODELS = ["naive", "arima", "lstm", "factor_lstm"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--years", type=float, default=5)
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--origins", type=int, default=8)
    ap.add_argument("--step", type=int, default=21)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    ap.add_argument("--json", help="write raw per-origin results here")
    args = ap.parse_args(argv)

    market = fetch_market_context(history_start(args.years))
    frames = []
    for t in args.tickers:
        t0 = time.time()
        frames.append(backtest_ticker(t.upper(), market, args.years, args.horizon, args.origins, args.step, args.models))
        print(f"{t.upper()}: done in {time.time() - t0:.0f}s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    if args.json:
        df.to_json(args.json, orient="records", indent=1)

    s = summarize(df)
    pd.set_option("display.width", 200)
    print("\nPer ticker (mean over origins):")
    print(s.round(2).to_string())
    overall = s.groupby(level="model").mean().sort_values("interval_score_pct")
    wins = s["skill_vs_naive"].gt(0).groupby(level="model").sum() if "skill_vs_naive" in s else None
    print(f"\nOverall ({len(args.tickers)} tickers x {args.origins} origins, {args.horizon}-day horizon):")
    if wins is not None:
        overall["tickers_beating_naive"] = wins
    print(overall.round(2).to_string())
    print(json.dumps({"overall": overall.round(3).reset_index().to_dict(orient="records")}))


if __name__ == "__main__":
    main()
