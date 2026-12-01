from .arima import ArimaForecaster
from .base import Forecast, Forecaster, coverage, interval_score, mape, rmse
from .factor_lstm import HORIZON_BUCKETS, FactorLstmForecaster, horizon_bucket
from .lstm import LstmForecaster
from .naive import NaiveForecaster

MODEL_REGISTRY = {
    NaiveForecaster.name: NaiveForecaster,
    ArimaForecaster.name: ArimaForecaster,
    LstmForecaster.name: LstmForecaster,
    FactorLstmForecaster.name: FactorLstmForecaster,
}

__all__ = [
    "ArimaForecaster",
    "LstmForecaster",
    "FactorLstmForecaster",
    "NaiveForecaster",
    "Forecast",
    "Forecaster",
    "MODEL_REGISTRY",
    "HORIZON_BUCKETS",
    "horizon_bucket",
    "rmse",
    "mape",
    "coverage",
    "interval_score",
]
