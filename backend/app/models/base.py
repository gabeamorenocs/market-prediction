"""Common forecaster interface and metrics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Forecast:
    """Point forecast plus a confidence interval, one value per future step."""

    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    confidence: float = 0.95


class Forecaster(ABC):
    name: str = "base"
    label: str = "Base"

    @abstractmethod
    def fit(self, series: pd.Series) -> "Forecaster":
        """Train on a price series (ascending DatetimeIndex)."""

    @abstractmethod
    def predict(self, steps: int) -> Forecast:
        """Forecast the next ``steps`` trading days after the training series."""


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percentage error, in percent."""
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs((a - p) / a)) * 100)


def interval_score(actual, lower, upper, alpha: float = 0.05) -> float:
    """Winkler / interval score (Gneiting & Raftery 2007) for a (1-alpha) interval:
    width + (2/alpha) * distance outside the band. Lower is better; it rewards
    bands that are as narrow as possible while still containing the outcome."""
    a, lo, hi = (np.asarray(x, float) for x in (actual, lower, upper))
    return float(np.mean((hi - lo) + (2 / alpha) * ((lo - a) * (a < lo) + (a - hi) * (a > hi))))


def coverage(actual, lower, upper) -> float:
    """Share of outcomes inside the interval, in percent."""
    a, lo, hi = (np.asarray(x, float) for x in (actual, lower, upper))
    return float(np.mean((a >= lo) & (a <= hi)) * 100)
