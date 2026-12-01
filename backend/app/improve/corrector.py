"""Error corrector: learns from past forecast errors and adjusts new forecasts.

It works in standardised-error units (z = log error / implied band sd):
  * bias  -- the forecast centre is systematically too low/high -> shift it;
  * scale -- the band is systematically too narrow/wide -> stretch/shrink it;
  * both can depend on the conditions at forecast time (VIX, volume spike,
    earnings due, rates rising, market falling, ...).

Every term must clear a significance gate on *past* errors only, and is then
shrunk. Whether the corrector actually helps is decided out-of-sample by the
improvement loop, never assumed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from ..models.base import Forecast, Forecaster
from .records import REGIME_LABELS, Z95, Records, regime_flags
from .stats import diff_test, log_ratio_test, log_scale_test, mean_test, soft_threshold, unit_errors

BIAS_CLIP = 0.5
SCALE_CLIP = (0.6, 2.0)


@dataclass
class CorrectorSettings:
    enabled: bool = False
    bias: bool = True
    scale: bool = True
    regimes: bool = False
    t_gate: float = 2.0
    divisor: float = 6.0  # n_eff = n / divisor (overlapping windows x correlated stocks)
    min_n: int = 30  # minimum units on each side of a regime split
    min_train: int = 60  # minimum matured units before any correction is applied


@dataclass
class ErrorCorrector:
    horizon: int = 0
    n_train: int = 0
    bias: float = 0.0  # z units
    log_scale: float = 0.0
    regime_bias: dict = field(default_factory=dict)  # regime -> [effect, base rate]
    regime_scale: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, rec: Records, s: CorrectorSettings) -> "ErrorCorrector":
        out = cls(horizon=rec.horizon, n_train=len(rec))
        if not s.enabled or len(rec) < s.min_train:
            return out
        zbar, q, ok = unit_errors(rec.z())
        if s.bias:
            m, se, t = mean_test(zbar[ok], s.divisor)
            out.bias = soft_threshold(m, se, t, s.t_gate)
        if s.scale:
            ls, se, t = log_scale_test(q[ok], s.divisor)
            out.log_scale = soft_threshold(ls, se, t, s.t_gate)
        if s.regimes:
            for r in rec.regimes():
                flag = rec.meta[r].to_numpy(dtype=float, na_value=np.nan)
                on, off = ok & (flag == 1), ok & (flag == 0)
                if on.sum() < s.min_n or off.sum() < s.min_n:
                    continue
                base = float(on.sum() / (on.sum() + off.sum()))
                if s.bias:
                    d, se, t = diff_test(zbar[on], zbar[off], s.divisor)
                    eff = soft_threshold(d, se, t, s.t_gate)
                    if eff:
                        out.regime_bias[r] = [eff, base]
                if s.scale:
                    lr, se, t = log_ratio_test(q[on], q[off], s.divisor)
                    eff = soft_threshold(lr, se, t, s.t_gate)
                    if eff:
                        out.regime_scale[r] = [eff, base]
        return out

    @property
    def active(self) -> bool:
        return bool(self.bias or self.log_scale or self.regime_bias or self.regime_scale)

    def adjustment(self, regimes: dict) -> tuple[float, float]:
        """(bias in z units, band multiplier) for a forecast made under ``regimes``.
        Regime terms are centred on their base rate, so an unknown flag adds nothing."""
        b, ls = self.bias, self.log_scale
        for r, (eff, base) in self.regime_bias.items():
            if not pd.isna(regimes.get(r)):
                b += eff * (float(regimes[r]) - base)
        for r, (eff, base) in self.regime_scale.items():
            if not pd.isna(regimes.get(r)):
                ls += eff * (float(regimes[r]) - base)
        return float(np.clip(b, -BIAS_CLIP, BIAS_CLIP)), float(np.clip(np.exp(ls), *SCALE_CLIP))

    @staticmethod
    def _shift(mean, lower, upper, b, m):
        lo, hi = np.log(lower), np.log(upper)
        c, sd = (lo + hi) / 2, (hi - lo) / (2 * Z95)
        c2, sd2 = c + b * sd, sd * m
        offset = np.log(mean) - c  # 0 for symmetric (log-space) bands
        return np.exp(c2 + offset), np.exp(c2 - Z95 * sd2), np.exp(c2 + Z95 * sd2)

    def apply(self, rec: Records) -> Records:
        if not self.active or not len(rec):
            return rec
        mean, lower, upper = rec.mean.copy(), rec.lower.copy(), rec.upper.copy()
        rcols = rec.regimes()
        for i, row in enumerate(rec.meta[rcols].to_dict("records")):
            b, m = self.adjustment(row)
            mean[i], lower[i], upper[i] = self._shift(rec.mean[i], rec.lower[i], rec.upper[i], b, m)
        return Records(rec.meta, mean, lower, upper, rec.actual)

    def apply_forecast(self, fc: Forecast, regimes: dict) -> Forecast:
        if not self.active:
            return fc
        b, m = self.adjustment(regimes)
        mean, lower, upper = self._shift(fc.mean, fc.lower, fc.upper, b, m)
        return Forecast(mean=mean, lower=lower, upper=upper, confidence=fc.confidence)

    def describe(self) -> list[str]:
        """Plain-English list of what the corrector learned."""
        if not self.active:
            return []
        out = []
        if self.bias:
            out.append(f"Shift every forecast {'up' if self.bias > 0 else 'down'} by {abs(self.bias):.2f} band-sd")
        if self.log_scale:
            out.append(f"{'Widen' if self.log_scale > 0 else 'Narrow'} every band by {abs(np.exp(self.log_scale) - 1) * 100:.0f}%")
        for r, (eff, _) in self.regime_bias.items():
            out.append(f"When {REGIME_LABELS.get(r, r).lower()}: shift {'up' if eff > 0 else 'down'} by {abs(eff):.2f} band-sd")
        for r, (eff, _) in self.regime_scale.items():
            out.append(f"When {REGIME_LABELS.get(r, r).lower()}: {'widen' if eff > 0 else 'narrow'} band by {abs(np.exp(eff) - 1) * 100:.0f}%")
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ErrorCorrector":
        return cls(**d) if d else cls()


def walkforward_correct(rec: Records, s: CorrectorSettings) -> Records:
    """Apply the corrector the honest way: the forecast made at origin ``o`` is
    corrected using only forecasts whose outcomes were fully known before ``o``."""
    if not s.enabled or not len(rec):
        return rec
    origins, ends = rec.meta["origin"], rec.meta["end"]
    mean, lower, upper = rec.mean.copy(), rec.lower.copy(), rec.upper.copy()
    for o in sorted(origins.unique()):
        past = (ends < o).to_numpy()
        if past.sum() < s.min_train:
            continue
        corr = ErrorCorrector.fit(rec.subset(past), s)
        at = np.flatnonzero((origins == o).to_numpy())
        fixed = corr.apply(rec.subset(np.isin(np.arange(len(rec)), at)))
        mean[at], lower[at], upper[at] = fixed.mean, fixed.lower, fixed.upper
    return Records(rec.meta, mean, lower, upper, rec.actual)


class CorrectedForecaster(Forecaster):
    """The live champion: the multi-factor LSTM with the champion's settings and
    factor groups, plus the error corrector learned from its past mistakes."""

    requires_features = True

    def __init__(self, base: Forecaster, groups: list[str] | None, corrector: ErrorCorrector, version: int):
        self.base, self.keep_groups, self.corrector, self.version = base, groups, corrector, version
        self.name, self.label = base.name, base.label
        self.regimes: dict = {}

    def __getattr__(self, item):  # expose shrink, importance, horizon, ... of the base model
        if item in ("base", "__setstate__", "__getstate__"):
            raise AttributeError(item)
        return getattr(self.base, item)

    def fit(self, frame, groups=None):
        groups = groups or {}
        if self.keep_groups is not None:
            groups = {g: cols for g, cols in groups.items() if g in self.keep_groups or g == "price"}
            cols = [c for cols in groups.values() for c in cols]
            frame_used = frame[["close", *cols]]
        else:
            frame_used = frame
        self.base.fit(frame_used, groups)
        self.regimes = regime_flags(frame)
        return self

    @property
    def corrector_applies(self) -> bool:
        return self.corrector.active and getattr(self.base, "horizon", None) == self.corrector.horizon

    def predict(self, steps: int) -> Forecast:
        fc = self.base.predict(steps)
        return self.corrector.apply_forecast(fc, self.regimes) if self.corrector_applies else fc

    def describe(self) -> str:
        d = self.base.describe()
        if self.corrector_applies:
            d += f" + error corrector (champion v{self.version})"
        return d
