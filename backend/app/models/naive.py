"""Random-walk baseline: the best guess for tomorrow's price is today's price."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import Forecast, Forecaster
from .lstm import Z


class NaiveForecaster(Forecaster):
    """Flat forecast at the last close. The band comes from the last year's daily
    volatility scaled by sqrt(h). Hard to beat on liquid stocks -- every other
    model should be judged against it."""

    name = "naive"
    label = "Random walk (baseline)"

    def __init__(self, lookback: int = 250, confidence: float = 0.95):
        self.lookback, self.confidence = lookback, confidence
        self._last = None

    def fit(self, series: pd.Series) -> "NaiveForecaster":
        r = np.diff(np.log(np.asarray(series, dtype=float)))[-self.lookback :]
        self._sd, self._last = float(r.std()), float(series.iloc[-1])
        return self

    def predict(self, steps: int) -> Forecast:
        if self._last is None:
            raise RuntimeError("Model is not fitted")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        band = Z.get(round(self.confidence, 2), 1.96) * self._sd * np.sqrt(np.arange(1, steps + 1))
        mean = np.full(steps, self._last)
        return Forecast(mean=mean, lower=mean * np.exp(-band), upper=mean * np.exp(band), confidence=self.confidence)

    def describe(self) -> str:
        return f"Random walk (volatility from last {self.lookback} days)"
