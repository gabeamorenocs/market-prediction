"""Live forecast ledger: every forecast the API serves is written down, and once
the forecast dates pass, ``reconcile`` fetches the real closing prices and
scores the forecast against them.

Unlike a backtest this is a genuine out-of-sample test: nothing about the
future could have leaked into a forecast made in the past. It is also the only
place news sentiment can be evaluated, because news is captured at forecast
time (there is no free historical news archive).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .paths import improve_dir
from .records import Records

NEWS_THRESHOLD = 0.2

SCHEMA = """
CREATE TABLE IF NOT EXISTS forecasts (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    model TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    origin TEXT NOT NULL,
    horizon INTEGER NOT NULL,
    p0 REAL NOT NULL,
    mean TEXT NOT NULL,
    lower TEXT NOT NULL,
    upper TEXT NOT NULL,
    regimes TEXT NOT NULL DEFAULT '{}',
    news_sentiment REAL,
    UNIQUE (ticker, model, version, origin, horizon)
);
CREATE TABLE IF NOT EXISTS outcomes (
    forecast_id INTEGER NOT NULL REFERENCES forecasts(id),
    step INTEGER NOT NULL,
    date TEXT NOT NULL,
    actual REAL NOT NULL,
    PRIMARY KEY (forecast_id, step)
);
"""

# (ticker, first date wanted) -> closes on and after that date
CloseFn = Callable[[str, date], pd.Series]


def _default_closes(ticker: str, start: date) -> pd.Series:
    from ..data.fetcher import fetch_history

    years = max((date.today() - start).days + 10, 30) / 365.25
    return fetch_history(ticker, years=years)


class Ledger:
    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path) if path else improve_dir() / "ledger.sqlite"
        self._lock = threading.Lock()
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    # ------------------------------------------------------------------ write
    def record(
        self,
        ticker: str,
        model: str,
        origin: str,
        p0: float,
        mean,
        lower,
        upper,
        version: int = 0,
        regimes: Optional[dict] = None,
    ) -> int:
        """Store a forecast. One row per ticker/model/version/origin/horizon; a repeat replaces the stored path."""
        row = (
            datetime.now(timezone.utc).isoformat(),
            ticker,
            model,
            int(version),
            origin,
            len(mean),
            float(p0),
            json.dumps([round(float(x), 4) for x in mean]),
            json.dumps([round(float(x), 4) for x in lower]),
            json.dumps([round(float(x), 4) for x in upper]),
            json.dumps({k: bool(v) for k, v in (regimes or {}).items()}),
        )
        with self._lock, self._conn() as c:
            c.execute(
                # Same stock/model/version/date/horizon: keep the forecast that is served now
                # (e.g. after a model fix on the same day), but never touch scored outcomes.
                "INSERT INTO forecasts (created_at, ticker, model, version, origin, horizon, p0, mean, lower, upper, regimes)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT (ticker, model, version, origin, horizon) DO UPDATE SET"
                " created_at=excluded.created_at, p0=excluded.p0, mean=excluded.mean, lower=excluded.lower,"
                " upper=excluded.upper, regimes=excluded.regimes",
                row,
            )
            return int(
                c.execute(
                    "SELECT id FROM forecasts WHERE ticker=? AND model=? AND version=? AND origin=? AND horizon=?",
                    (ticker, model, int(version), origin, len(mean)),
                ).fetchone()[0]
            )

    def set_news(self, forecast_id: int, score: Optional[float]) -> None:
        if score is None:
            return
        with self._lock, self._conn() as c:
            c.execute("UPDATE forecasts SET news_sentiment=? WHERE id=? AND news_sentiment IS NULL", (float(score), forecast_id))

    # -------------------------------------------------------------- reconcile
    def reconcile(self, close_fn: CloseFn = _default_closes, today: Optional[date] = None) -> dict:
        """Fill in actual closes for forecast steps whose date has passed. Step h
        is the h-th trading day after the origin (actual exchange calendar)."""
        today = today or date.today()
        with self._conn() as c:
            pending = c.execute(
                "SELECT f.id, f.ticker, f.origin, f.horizon, COUNT(o.step) AS done FROM forecasts f"
                " LEFT JOIN outcomes o ON o.forecast_id = f.id GROUP BY f.id HAVING done < f.horizon AND f.origin < ?",
                (today.isoformat(),),
            ).fetchall()
        added, failed = 0, []
        by_ticker: dict[str, list] = {}
        for r in pending:
            by_ticker.setdefault(r["ticker"], []).append(r)
        for ticker, rows in by_ticker.items():
            start = min(date.fromisoformat(r["origin"]) for r in rows)
            try:
                closes = close_fn(ticker, start)
            except Exception as exc:  # network etc. -- try again next time
                failed.append(f"{ticker}: {exc}")
                continue
            closes = closes[closes.index.date < today]  # today's bar may still be moving
            new = []
            for r in rows:
                after = closes[closes.index > pd.Timestamp(r["origin"])].iloc[: r["horizon"]]
                new += [(r["id"], h, d.strftime("%Y-%m-%d"), float(v)) for h, (d, v) in enumerate(after.items(), start=1)]
            with self._lock, self._conn() as c:
                before = c.total_changes
                c.executemany("INSERT OR IGNORE INTO outcomes VALUES (?,?,?,?)", new)
                added += c.total_changes - before
        return {"forecasts_checked": len(pending), "outcomes_added": added, "errors": failed}

    # ------------------------------------------------------------------- read
    def records(
        self,
        model: Optional[str] = None,
        version: Optional[int] = None,
        horizon: Optional[int] = None,
        ticker: Optional[str] = None,
    ) -> Records:
        q, args = "SELECT * FROM forecasts WHERE 1=1", []
        for col, val in (("model", model), ("version", version), ("horizon", horizon), ("ticker", ticker)):
            if val is not None:
                q += f" AND {col}=?"
                args.append(val)
        with self._conn() as c:
            rows = c.execute(q, args).fetchall()
            outs = c.execute("SELECT forecast_id, step, date, actual FROM outcomes").fetchall()
        if not rows:
            return Records.empty()
        actual: dict[int, dict[int, float]] = {}
        last_date: dict[int, str] = {}
        for o in outs:
            actual.setdefault(o["forecast_id"], {})[o["step"]] = o["actual"]
            last_date[o["forecast_id"]] = max(last_date.get(o["forecast_id"], ""), o["date"])
        H = max(r["horizon"] for r in rows)

        def pad(xs):
            return np.array(xs + [np.nan] * (H - len(xs)), float)

        meta, arr = [], {k: [] for k in ("mean", "lower", "upper", "actual")}
        for r in rows:
            regimes = json.loads(r["regimes"])
            s = r["news_sentiment"]
            if s is not None:
                regimes["r_news_positive"] = s > NEWS_THRESHOLD
                regimes["r_news_negative"] = s < -NEWS_THRESHOLD
            meta.append(
                {
                    "id": r["id"],
                    "ticker": r["ticker"],
                    "model": r["model"],
                    "version": r["version"],
                    "origin": pd.Timestamp(r["origin"]),
                    "p0": r["p0"],
                    "end": pd.Timestamp(last_date[r["id"]]) if r["id"] in last_date else pd.NaT,
                    **regimes,
                }
            )
            for k in ("mean", "lower", "upper"):
                arr[k].append(pad(json.loads(r[k])))
            got = actual.get(r["id"], {})
            arr["actual"].append(np.array([got.get(h, np.nan) for h in range(1, H + 1)], float))
        m = pd.DataFrame(meta)
        rcols = [c for c in m.columns if c.startswith("r_")]
        m[rcols] = m[rcols].astype("boolean")
        rec = Records(m, *(np.vstack(arr[k]) for k in ("mean", "lower", "upper", "actual")))
        # padded steps beyond a forecast's own horizon must never count
        rec.actual[np.isnan(rec.mean)] = np.nan
        rec.mean[np.isnan(rec.mean)] = rec.lower[np.isnan(rec.lower)] = rec.upper[np.isnan(rec.upper)] = 1.0
        return rec

    def summary(self, ticker: Optional[str] = None) -> dict:
        rec = self.records(ticker=ticker)
        if not len(rec):
            return {"forecasts": 0, "by_model": []}
        known = ~np.isnan(rec.actual)
        by_model = []
        for model in sorted(rec.meta["model"].unique()):
            sub = rec.subset(rec.meta["model"] == model)
            s = sub.summary()
            s.update(
                model=model,
                forecasts=int(len(sub)),
                steps_scored=int((~np.isnan(sub.actual)).sum()),
            )
            by_model.append(s)
        return {
            "forecasts": int(len(rec)),
            "steps_scored": int(known.sum()),
            "first_forecast": rec.meta["origin"].min().strftime("%Y-%m-%d"),
            "by_model": by_model,
        }

