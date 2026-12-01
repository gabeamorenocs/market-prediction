"""Baseline statistical model: ARIMA on log prices (statsmodels)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .base import Forecast, Forecaster

CANDIDATE_ORDERS = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 2)]


class ArimaForecaster(Forecaster):
    """Fits a handful of small ARIMA(p,1,q) models on log prices and keeps the
    one with the lowest AIC. Working in log space keeps forecasts and their
    confidence intervals strictly positive."""

    name = "arima"
    label = "ARIMA (statsmodels)"

    def __init__(self, orders=None, confidence: float = 0.95):
        self.orders = orders or CANDIDATE_ORDERS
        self.confidence = confidence
        self.order = None
        self._result = None

    def fit(self, series: pd.Series) -> "ArimaForecaster":
        from statsmodels.tsa.arima.model import ARIMA

        y = np.log(np.asarray(series, dtype=float))
        best = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order in self.orders:
                try:
                    res = ARIMA(y, order=order, trend="t" if order[1] == 1 else "c").fit()
                except Exception:
                    continue
                if best is None or res.aic < best.aic:
                    best, self.order = res, order
        if best is None:
            raise RuntimeError("ARIMA failed to fit any candidate order")
        self._result = best
        return self

    def predict(self, steps: int) -> Forecast:
        if self._result is None:
            raise RuntimeError("Model is not fitted")
        if steps < 1:
            raise ValueError("steps must be >= 1")
        fc = self._result.get_forecast(steps=steps)
        mean = np.exp(np.asarray(fc.predicted_mean))
        ci = np.asarray(fc.conf_int(alpha=1 - self.confidence))
        return Forecast(mean=mean, lower=np.exp(ci[:, 0]), upper=np.exp(ci[:, 1]), confidence=self.confidence)

    def describe(self) -> str:
        return f"ARIMA{self.order}" if self.order else self.label
