"""Past forecasts vs. actual prices, for one stock and one model.

Two sources:
  * backtest -- the model is re-trained as of each of the last ``n_origins``
    dates (spaced ``step`` trading days apart, so the 30-day windows don't
    overlap), forecasts the next ``horizon`` days, and is compared with what
    happened. Nothing after each date is used. The random walk is scored on
    the same dates for reference.
  * live -- forecasts this app actually served (the ledger), with whatever
    actual prices are known so far.

Results are cached on disk per (stock, model, champion, last data date).
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from dataclasses import replace
from typing import Callable, Optional

import numpy as np
import pandas as pd

from ..data.fetcher import normalize_ticker
from ..improve.champion import Champion, load_champion
from ..improve.ledger import Ledger
from ..improve.paths import improve_dir
from ..models import MODEL_REGISTRY, NaiveForecaster, coverage, interval_score, mape

HORIZON = 30


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


class TrackService:
    def __init__(
        self,
        fetch_fn: Callable[[str, float], pd.Series],
        factor_data_fn: Callable,
        ledger: Optional[Ledger] = None,
        champion_fn: Callable[[], Champion] = load_champion,
        n_origins: int = 12,
        step: int = HORIZON,
        horizon: int = HORIZON,
    ):
        self.fetch_fn, self.factor_data_fn, self.ledger, self.champion_fn = fetch_fn, factor_data_fn, ledger, champion_fn
        self.n_origins, self.step, self.horizon = n_origins, step, horizon
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, key):
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def _make(self, model: str, champion: Champion):
        cls = MODEL_REGISTRY[model]
        if getattr(cls, "requires_features", False):
            # champion settings, but no error corrector: it was fitted on errors
            # that happened after these past dates, which would leak the future
            return replace(champion, corrector=None).build(self.horizon)
        return cls()

    def track(self, ticker: str, model: str = "factor_lstm", years: float = 5) -> dict:
        ticker = normalize_ticker(ticker)
        if model not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model '{model}'")
        champion = self.champion_fn()
        features = getattr(MODEL_REGISTRY[model], "requires_features", False)
        if features:
            close, fs = self.factor_data_fn(ticker, years)
            frame, groups = fs.frame, fs.groups
        else:
            close = self.fetch_fn(ticker, years)
            frame, groups = None, None

        tag = champion.tag if features else "-"
        key = hashlib.sha1(
            json.dumps([ticker, model, tag, years, self.n_origins, self.step, self.horizon,
                        close.index[-1].strftime("%Y-%m-%d"), len(close)]).encode()
        ).hexdigest()[:16]
        path = improve_dir() / "track" / f"{key}.json"
        with self._lock(key):
            if path.exists():
                body = json.loads(path.read_text())
            else:
                body = self._compute(ticker, model, champion, close, frame, groups)
                path.parent.mkdir(exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(body))
                os.replace(tmp, path)
        body["live"] = self._live(ticker, model, close)
        return body

    # ------------------------------------------------------------------ backtest
    def _compute(self, ticker, model, champion, close, frame, groups) -> dict:
        H = self.horizon
        base = frame["close"] if frame is not None else close
        n = len(base)
        rows = sorted(r for r in (n - H - 1 - i * self.step for i in range(self.n_origins)) if r > 0)
        segments, scores, naive_scores = [], [], []
        for o in rows:
            origin = base.index[o]
            m = self._make(model, champion)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if frame is not None:
                        m.fit(frame.iloc[: o + 1], groups)
                    else:
                        m.fit(close.loc[:origin])
                    fc = m.predict(H)
                except ValueError:  # not enough history this far back
                    continue
            nv = NaiveForecaster().fit(close.loc[:origin]).predict(H)
            actual = base.iloc[o + 1 : o + 1 + H]
            p0 = float(base.iloc[o])
            a = actual.to_numpy(float)
            segments.append(
                {
                    "origin": origin.strftime("%Y-%m-%d"),
                    "p0": _r(p0),
                    "path": [
                        {"date": d.strftime("%Y-%m-%d"), "predicted": _r(p), "lower": _r(lo), "upper": _r(hi), "actual": _r(av)}
                        for d, p, lo, hi, av in zip(actual.index, fc.mean, fc.lower, fc.upper, a)
                    ],
                    "end_error_pct": _r((fc.mean[-1] / a[-1] - 1) * 100),
                    "naive_end_error_pct": _r((p0 / a[-1] - 1) * 100),
                    "direction_right": bool(np.sign(fc.mean[-1] - p0) == np.sign(a[-1] - p0)) if fc.mean[-1] != p0 else None,
                }
            )
            scores.append((mape(a, fc.mean), coverage(a, fc.lower, fc.upper), interval_score(a, fc.lower, fc.upper) / p0 * 100))
            naive_scores.append((mape(a, nv.mean), coverage(a, nv.lower, nv.upper), interval_score(a, nv.lower, nv.upper) / p0 * 100))

        def avg(s):
            if not s:
                return None
            arr = np.array(s)
            return {"mape": _r(arr[:, 0].mean()), "coverage": _r(arr[:, 1].mean()), "interval_score_pct": _r(arr[:, 2].mean())}

        dirs = [s["direction_right"] for s in segments if s["direction_right"] is not None]
        first = segments[0]["origin"] if segments else base.index[-1].strftime("%Y-%m-%d")
        actual_line = base.loc[pd.Timestamp(first) - pd.Timedelta(days=45) :]
        return {
            "ticker": ticker,
            "model": model,
            "model_label": MODEL_REGISTRY[model].label,
            "horizon_days": H,
            "champion": champion.tag if getattr(MODEL_REGISTRY[model], "requires_features", False) else None,
            "actual": [{"date": d.strftime("%Y-%m-%d"), "close": _r(v)} for d, v in actual_line.items()],
            "backtest": segments,
            "summary": {
                "forecasts": len(segments),
                "model": avg(scores),
                "random_walk": avg(naive_scores),
                "direction_hit_rate": _r(np.mean(dirs) * 100) if dirs else None,
                "direction_calls": len(dirs),
            },
        }

    # ---------------------------------------------------------------------- live
    def _live(self, ticker, model, close) -> list[dict]:
        if self.ledger is None:
            return []
        rec = self.ledger.records(ticker=ticker, model=model)
        out = []
        for i in range(len(rec)):
            origin = rec.meta["origin"].iloc[i]
            H = int((~np.isnan(rec.mean[i]) & (rec.mean[i] != 1.0)).sum()) or rec.horizon
            dates = pd.bdate_range(origin + pd.Timedelta(days=1), periods=H)
            after = close[close.index > origin].iloc[:H]
            path = []
            for h in range(H):
                act = rec.actual[i, h]
                d = after.index[h] if h < len(after) else dates[h]
                path.append(
                    {
                        "date": d.strftime("%Y-%m-%d"),
                        "predicted": _r(rec.mean[i, h]),
                        "lower": _r(rec.lower[i, h]),
                        "upper": _r(rec.upper[i, h]),
                        "actual": _r(act) if not np.isnan(act) else None,
                    }
                )
            out.append({"origin": origin.strftime("%Y-%m-%d"), "p0": _r(rec.meta["p0"].iloc[i]), "path": path})
        return sorted(out, key=lambda s: s["origin"])
