"""Small statistics helpers shared by error analysis and the error corrector.

Forecast errors are *not* independent: forecasts made 10 days apart with a
30-day horizon share 20 days of outcome, and stocks move together on the same
day. ``divisor`` deflates the sample size to an effective one so t-statistics
are not wildly overconfident (n_eff = n / divisor).
"""

from __future__ import annotations

import numpy as np


def unit_errors(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-unit mean z (bias), mean z^2 (squared scale) and a mask of usable units."""
    known = ~np.isnan(z)
    ok = known.any(1)
    with np.errstate(invalid="ignore"):
        zbar = np.where(ok, np.nanmean(np.where(known, z, np.nan), axis=1), np.nan) if len(z) else np.zeros(0)
        q = np.where(ok, np.nanmean(np.where(known, z**2, np.nan), axis=1), np.nan) if len(z) else np.zeros(0)
    return zbar, q, ok


def mean_test(x: np.ndarray, divisor: float) -> tuple[float, float, float]:
    """Mean, standard error and t of ``x`` with n_eff = n / divisor."""
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return float("nan"), float("nan"), 0.0
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(max(n / divisor, 1.0)))
    return m, se, (m / se if se > 0 else 0.0)


def diff_test(x1: np.ndarray, x0: np.ndarray, divisor: float) -> tuple[float, float, float]:
    """Difference of means (x1 - x0) with its standard error and t."""
    x1, x0 = x1[~np.isnan(x1)], x0[~np.isnan(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return float("nan"), float("nan"), 0.0
    d = float(x1.mean() - x0.mean())
    se = float(np.sqrt(x1.var(ddof=1) / max(len(x1) / divisor, 1) + x0.var(ddof=1) / max(len(x0) / divisor, 1)))
    return d, se, (d / se if se > 0 else 0.0)


def log_scale_test(q: np.ndarray, divisor: float) -> tuple[float, float, float]:
    """log(rms z) from per-unit mean z^2, with a delta-method standard error.
    0 = well-calibrated band; >0 band too narrow; <0 band too wide."""
    q = q[~np.isnan(q)]
    n = len(q)
    if n < 2 or q.mean() <= 0:
        return float("nan"), float("nan"), 0.0
    m = float(q.mean())
    ls = 0.5 * np.log(m)
    se = float(q.std(ddof=1) / (2 * m * np.sqrt(max(n / divisor, 1.0))))
    return float(ls), se, (ls / se if se > 0 else 0.0)


def log_ratio_test(q1: np.ndarray, q0: np.ndarray, divisor: float) -> tuple[float, float, float]:
    """log(rms z | condition) - log(rms z | not condition)."""
    q1, q0 = q1[~np.isnan(q1)], q0[~np.isnan(q0)]
    if len(q1) < 2 or len(q0) < 2 or q1.mean() <= 0 or q0.mean() <= 0:
        return float("nan"), float("nan"), 0.0
    m1, m0 = q1.mean(), q0.mean()
    lr = 0.5 * float(np.log(m1 / m0))
    se = float(
        np.sqrt(
            q1.var(ddof=1) / (4 * m1**2 * max(len(q1) / divisor, 1)) + q0.var(ddof=1) / (4 * m0**2 * max(len(q0) / divisor, 1))
        )
    )
    return lr, se, (lr / se if se > 0 else 0.0)


def soft_threshold(effect: float, se: float, t: float, t_gate: float) -> float:
    """Keep an effect only if |t| clears the gate, and then shrink it by one
    standard error (guards against the winner's curse of picking big effects)."""
    if not np.isfinite(effect) or abs(t) < t_gate:
        return 0.0
    return float(np.sign(effect) * max(abs(effect) - se, 0.0))
