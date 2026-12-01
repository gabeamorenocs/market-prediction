"""Error analysis: compare forecasts with what actually happened and find
*systematic* mistakes, plus problems in the input data.

Each finding carries a ``suggest`` operator name, which the improvement loop
uses to decide what to try next (e.g. a too-narrow band in high-VIX markets ->
try the regime-aware error corrector).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .records import REGIME_LABELS, Records
from .stats import diff_test, log_ratio_test, log_scale_test, mean_test, unit_errors

HORIZON_SLICES = ((1, 5), (6, 15), (16, 30), (31, 365))


def _f(kind, key, message, n, effect, t, t_gate, suggest=None, **extra):
    return {
        "kind": kind,
        "key": key,
        "message": message,
        "n": int(n),
        "effect": None if effect is None or not np.isfinite(effect) else round(float(effect), 4),
        "t": round(float(t), 2),
        "significant": bool(abs(t) >= t_gate),
        "suggest": suggest if abs(t) >= t_gate else None,
        **extra,
    }


def analyze_errors(rec: Records, divisor: float = 6.0, t_gate: float = 2.0, min_n: int = 30) -> list[dict]:
    """Bias and calibration overall, by horizon, by condition and by ticker."""
    if not len(rec):
        return []
    z = rec.z()
    zbar, q, ok = unit_errors(z)
    if ok.sum() < 2:
        return []
    out = []
    known = ~np.isnan(z)
    cov = float(np.mean(np.abs(z[known]) <= 1.96) * 100)

    m, se, t = mean_test(zbar[ok], divisor)
    out.append(
        _f(
            "bias", "overall",
            f"Forecasts were on average {'too low' if m > 0 else 'too high'} by {abs(m):.2f} band-sd",
            ok.sum(), m, t, t_gate, "corrector_bias",
        )
    )
    ls, se, t = log_scale_test(q[ok], divisor)
    out.append(
        _f(
            "calibration", "overall",
            f"95% band was {'too narrow' if ls > 0 else 'too wide'} by ~{abs(np.exp(ls) - 1) * 100:.0f}% "
            f"(actual price inside the band {cov:.1f}% of the time)",
            ok.sum(), ls, t, t_gate, "corrector_scale", coverage=round(cov, 1),
        )
    )

    for a, b in HORIZON_SLICES:
        if a > rec.horizon:
            break
        zs = z[:, a - 1 : b]
        k = ~np.isnan(zs)
        if k.sum() < min_n:
            continue
        c = float(np.mean(np.abs(zs[k]) <= 1.96) * 100)
        _, qs, oks = unit_errors(zs)
        ls, _, t = log_scale_test(qs[oks], divisor)
        out.append(
            _f(
                "horizon", f"{a}-{min(b, rec.horizon)}",
                f"Days {a}-{min(b, rec.horizon)} ahead: price inside band {c:.1f}% of the time",
                oks.sum(), ls, t, t_gate, "corrector_scale", coverage=round(c, 1),
            )
        )

    for r in rec.regimes():
        flag = rec.meta[r].to_numpy(dtype=float, na_value=np.nan)
        on, off = ok & (flag == 1), ok & (flag == 0)
        if on.sum() < min_n or off.sum() < min_n:
            continue
        label = REGIME_LABELS.get(r, r)
        live_only = r.startswith("r_news")
        d, _, t = diff_test(zbar[on], zbar[off], divisor)
        out.append(
            _f(
                "regime_bias", r,
                f"{label}: forecasts {'too low' if d > 0 else 'too high'} by {abs(d):.2f} band-sd more than otherwise",
                on.sum(), d, t, t_gate, None if live_only else "corrector_regimes",
            )
        )
        lr, _, t = log_ratio_test(q[on], q[off], divisor)
        c_on = float(np.mean(np.abs(z[on][known[on]]) <= 1.96) * 100)
        out.append(
            _f(
                "regime_calibration", r,
                f"{label}: band {'too narrow' if lr > 0 else 'too wide'} by ~{abs(np.exp(lr) - 1) * 100:.0f}% "
                f"relative to other times (coverage {c_on:.1f}%)",
                on.sum(), lr, t, t_gate, None if live_only else "corrector_regimes", coverage=round(c_on, 1),
            )
        )

    tickers = rec.meta["ticker"].to_numpy()
    for tk in sorted(set(tickers)):
        sel = ok & (tickers == tk)
        if sel.sum() < 10:
            continue
        m, _, t = mean_test(zbar[sel], divisor / 2)  # one stock: no cross-stock correlation
        out.append(
            _f("ticker_bias", tk, f"{tk}: forecasts {'too low' if m > 0 else 'too high'} by {abs(m):.2f} band-sd", sel.sum(), m, t, t_gate)
        )
    return out


def factor_findings(importance: pd.DataFrame, used_groups: list[str], t_gate: float = 2.0) -> list[dict]:
    """``importance`` has one row per walk-forward fit and one column per factor
    group (permutation importance: % worse interval score when scrambled). A
    group that never reliably helps is a candidate for removal: fewer inputs,
    less room to overfit."""
    out = []
    for g in importance.columns:
        x = importance[g].dropna().to_numpy(float)
        if g == "price" or g not in used_groups or len(x) < 5:
            continue
        m, _, t = mean_test(x, divisor=3.0)
        helps = m > 0 and t >= t_gate
        out.append(
            {
                "kind": "factor",
                "key": g,
                "message": f"{g.capitalize()} factors: {'help' if helps else 'no reliable help'} "
                f"(scrambling them changes the held-out score by {m:+.2f}% on average)",
                "n": len(x),
                "effect": round(m, 3),
                "t": round(t, 2),
                "helps": bool(helps),
                "significant": not helps,
                "suggest": None if helps else f"drop_group:{g}",
            }
        )
    return out


# ------------------------------------------------------------- data quality
STEP_LIKE = {"last_eps_surprise", "eps_growth_yoy", "earnings_due_soon", "days_since_earnings"}


def data_quality(ticker: str, prices: pd.DataFrame, frame: pd.DataFrame | None = None) -> list[dict]:
    """Inconsistencies in the downloaded data that could corrupt training."""
    out = []

    def add(key, msg, severity="warning", **extra):
        out.append({"kind": "data", "key": f"{ticker}:{key}", "ticker": ticker, "message": f"{ticker}: {msg}", "severity": severity, **extra})

    close = prices["close"].astype(float)
    if (close <= 0).any():
        add("nonpositive", f"{int((close <= 0).sum())} non-positive closing prices", "error")
    r = np.log(close[close > 0]).diff().abs()
    big = r[r > np.log(1.4)]
    if len(big):
        add(
            "jumps",
            f"{len(big)} daily move(s) over 40% (largest on {big.idxmax().date()}): check for unadjusted splits or bad ticks",
            "error" if r.max() > np.log(2.5) else "warning",
            dates=[d.strftime("%Y-%m-%d") for d in big.index[:5]],
        )
    gaps = pd.Series(close.index[1:] - close.index[:-1], index=close.index[1:])
    long_gaps = gaps[gaps > pd.Timedelta(days=6)]
    if len(long_gaps):
        add("gaps", f"{len(long_gaps)} gap(s) longer than a week in the price history (largest {long_gaps.max().days} days)")
    if close.index.duplicated().any():
        add("duplicates", "duplicate dates in the price history", "error")
    if "volume" in prices:
        zero = float((prices["volume"] <= 0).mean())
        if 0 < zero < 0.9 and zero > 0.02:
            add("zero_volume", f"{zero * 100:.0f}% of days report zero volume")
    if frame is not None:
        for c in frame.columns:
            if c in STEP_LIKE or c == "close":
                continue
            s = frame[c]
            runs = (s != s.shift()).cumsum()
            longest = int(s.groupby(runs).size().max()) if len(s) else 0
            if longest >= 15:
                add(f"stale:{c}", f"'{c}' did not change for {longest} trading days in a row (stale or forward-filled data)")
    return out
