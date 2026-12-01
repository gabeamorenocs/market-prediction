"""Walk-forward evaluation: at each of many past forecast dates, train the model
only on data up to that date, forecast, and record what actually happened.

Results are cached per (model settings, data) so the loop never retrains a
configuration it has already evaluated on the same data.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import pandas as pd

from ..data.features import FeatureSet, build_features
from ..data.fetcher import fetch_ohlcv, history_start
from ..data.market import fetch_earnings, fetch_market_context
from ..models import FactorLstmForecaster, NaiveForecaster
from .champion import Config
from .paths import improve_dir
from .records import Records, regime_flags


@dataclass
class Dataset:
    ticker: str
    prices: pd.DataFrame  # close, volume
    features: FeatureSet

    @property
    def fingerprint(self) -> list:
        f = self.features.frame
        return [self.ticker, f.index[-1].strftime("%Y-%m-%d"), len(f), round(float(f["close"].iloc[-1]), 4)]


def load_datasets(tickers: list[str], years: float = 5) -> tuple[list[Dataset], dict[str, str]]:
    """Download prices + features for each ticker (market data fetched once)."""
    market = fetch_market_context(history_start(years))
    out, failed = [], {}
    for t in tickers:
        try:
            prices = fetch_ohlcv(t, years)
            out.append(Dataset(t, prices, build_features(prices, market, fetch_earnings(t))))
        except Exception as exc:  # bad ticker / network: skip it this round
            failed[t] = str(exc)
    return out, failed


def origin_rows(n_rows: int, horizon: int, n_origins: int, step: int) -> list[int]:
    """Row indices of forecast origins, oldest first; the newest leaves exactly
    ``horizon`` known days after it."""
    rows = [n_rows - horizon - 1 - i * step for i in range(n_origins)]
    return sorted(r for r in rows if r > 0)


def _fit_ticker(job) -> tuple[Records, list[dict]]:
    """Worker: all origins for one ticker under one configuration."""
    import torch

    torch.set_num_threads(1)
    ticker, frame, groups, model_kw, keep, horizon, rows = job
    if keep is not None:
        groups = {g: c for g, c in groups.items() if g in keep or g == "price"}
    cols = ["close", *[c for cs in groups.values() for c in cs]]
    meta, arrs, imps = [], {k: [] for k in ("mean", "lower", "upper", "actual")}, []
    for o in rows:
        model = FactorLstmForecaster(horizon=horizon, **model_kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(frame.iloc[: o + 1][cols], groups)
            fc = model.predict(horizon)
        _append(meta, arrs, ticker, frame, o, horizon, fc)
        imps.append({"ticker": ticker, "origin": frame.index[o], "signal_weight": model.shrink, **model.importance})
    return _records(meta, arrs), imps


def _append(meta, arrs, ticker, frame, o, horizon, fc):
    close = frame["close"]
    meta.append(
        {
            "ticker": ticker,
            "origin": frame.index[o],
            "p0": float(close.iloc[o]),
            "end": frame.index[o + horizon],
            **regime_flags(frame.iloc[: o + 1]),
        }
    )
    arrs["mean"].append(fc.mean)
    arrs["lower"].append(fc.lower)
    arrs["upper"].append(fc.upper)
    arrs["actual"].append(close.iloc[o + 1 : o + 1 + horizon].to_numpy(float))


def _records(meta, arrs) -> Records:
    m = pd.DataFrame(meta)
    rcols = [c for c in m.columns if c.startswith("r_")]
    m[rcols] = m[rcols].astype("boolean")
    return Records(m, *(np.vstack(arrs[k]) for k in ("mean", "lower", "upper", "actual")))


def _cache_path(key: dict):
    h = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    d = improve_dir() / "records"
    d.mkdir(exist_ok=True)
    return d / f"{h}.pkl"


def run_jobs(jobs, workers: int):
    if workers <= 1 or len(jobs) <= 1:
        return [_fit_ticker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=get_context("spawn")) as pool:
        return list(pool.map(_fit_ticker, jobs))


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 2))


def walkforward(
    datasets: list[Dataset],
    config: Config,
    horizon: int = 30,
    n_origins: int = 40,
    step: int = 10,
    workers: int | None = None,
    use_cache: bool = True,
) -> tuple[Records, pd.DataFrame]:
    """Raw (uncorrected) walk-forward records for ``config`` plus per-fit factor importance."""
    key = {
        "kind": "factor",
        "config": config.model_key(),
        "horizon": horizon,
        "origins": n_origins,
        "step": step,
        "data": [d.fingerprint for d in datasets],
    }
    path = _cache_path(key)
    if use_cache and path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    jobs = [
        (d.ticker, d.features.frame, d.features.groups, config.model, config.groups, horizon,
         origin_rows(len(d.features.frame), horizon, n_origins, step))
        for d in datasets
    ]
    results = run_jobs(jobs, workers if workers is not None else default_workers())
    rec = Records.concat([r for r, _ in results])
    imp = pd.DataFrame([i for _, imps in results for i in imps])
    if use_cache:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump((rec, imp), f)
        os.replace(tmp, path)
    return rec, imp


def naive_records(datasets: list[Dataset], horizon: int = 30, n_origins: int = 40, step: int = 10) -> Records:
    """Random-walk baseline on exactly the same origins (cheap: no training)."""
    parts = []
    for d in datasets:
        frame = d.features.frame
        meta, arrs = [], {k: [] for k in ("mean", "lower", "upper", "actual")}
        for o in origin_rows(len(frame), horizon, n_origins, step):
            # volatility from the full price history up to the origin (not just post-warm-up rows)
            hist = d.prices["close"].loc[: frame.index[o]]
            fc = NaiveForecaster().fit(hist).predict(horizon)
            _append(meta, arrs, d.ticker, frame, o, horizon, fc)
        parts.append(_records(meta, arrs))
    return Records.concat(parts)
