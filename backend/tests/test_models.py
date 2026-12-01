import numpy as np
import pytest

from app.models import ArimaForecaster, LstmForecaster, NaiveForecaster, mape, rmse


def fast_lstm():
    return LstmForecaster(window=20, hidden=8, epochs=5)


@pytest.fixture(params=["naive", "arima", "lstm"])
def fitted(request, prices):
    model = {"naive": NaiveForecaster, "arima": ArimaForecaster, "lstm": fast_lstm}[request.param]()
    return model.fit(prices)


@pytest.mark.parametrize("steps", [1, 10, 30])
def test_predict_shape(fitted, steps):
    fc = fitted.predict(steps)
    assert fc.mean.shape == fc.lower.shape == fc.upper.shape == (steps,)
    assert np.isfinite(fc.mean).all()


def test_predict_confidence_interval_brackets_mean(fitted):
    fc = fitted.predict(20)
    assert (fc.lower <= fc.mean + 1e-9).all()
    assert (fc.mean <= fc.upper + 1e-9).all()
    assert (fc.lower > 0).all()
    assert fc.confidence == 0.95


def test_interval_widens_with_horizon(fitted):
    fc = fitted.predict(20)
    width = fc.upper - fc.lower
    assert width[-1] > width[0]


def test_forecast_starts_near_last_price(fitted, prices):
    fc = fitted.predict(1)
    assert abs(fc.mean[0] / prices.iloc[-1] - 1) < 0.10


@pytest.mark.parametrize("cls", [NaiveForecaster, ArimaForecaster, fast_lstm])
def test_predict_before_fit_raises(cls):
    with pytest.raises(RuntimeError):
        cls().predict(5)


def test_predict_rejects_zero_steps(fitted):
    with pytest.raises(ValueError):
        fitted.predict(0)


def test_lstm_is_deterministic(prices):
    a = fast_lstm().fit(prices).predict(5).mean
    b = fast_lstm().fit(prices).predict(5).mean
    np.testing.assert_allclose(a, b)


def test_arima_picks_an_order(prices):
    m = ArimaForecaster().fit(prices)
    assert m.order is not None and m.order[1] == 1


def test_metrics():
    a, p = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert rmse(a, p) == pytest.approx(np.sqrt((100 + 400) / 2))
    assert mape(a, p) == pytest.approx(10.0)


# ---------------------------------------------------------------- multi-factor
from app.models import FactorLstmForecaster, coverage, horizon_bucket, interval_score  # noqa: E402


def fast_factor(h=20):
    return FactorLstmForecaster(horizon=h, window=10, hidden=8, max_epochs=4, patience=2, min_samples=60)


@pytest.fixture(scope="module")
def factor_model(feature_set):
    return fast_factor().fit(feature_set.frame, feature_set.groups)


@pytest.mark.parametrize("steps", [1, 10, 20])
def test_factor_predict_shape_and_band(factor_model, steps):
    fc = factor_model.predict(steps)
    assert fc.mean.shape == fc.lower.shape == fc.upper.shape == (steps,)
    assert (fc.lower < fc.mean).all() and (fc.mean < fc.upper).all()
    assert (fc.lower > 0).all()


def test_factor_band_never_narrows(factor_model):
    fc = factor_model.predict(20)
    w = np.log(fc.upper) - np.log(fc.lower)
    assert (np.diff(w) >= -1e-9).all()


def test_factor_starts_near_last_price(factor_model, feature_set):
    assert abs(factor_model.predict(1).mean[0] / feature_set.frame["close"].iloc[-1] - 1) < 0.10


def test_factor_importance_per_group(factor_model, feature_set):
    assert set(factor_model.importance) == set(feature_set.groups)
    assert all(np.isfinite(v) for v in factor_model.importance.values())


def test_factor_rejects_steps_beyond_horizon(factor_model):
    with pytest.raises(ValueError, match="trained for up to 20"):
        factor_model.predict(21)


def test_factor_needs_dataframe(prices):
    with pytest.raises(TypeError):
        fast_factor().fit(prices)


def test_factor_insufficient_history(feature_set):
    with pytest.raises(ValueError, match="Not enough history"):
        fast_factor(h=20).fit(feature_set.frame.iloc[:80], feature_set.groups)


def test_factor_is_deterministic(feature_set):
    a = fast_factor().fit(feature_set.frame, feature_set.groups).predict(5).mean
    b = fast_factor().fit(feature_set.frame, feature_set.groups).predict(5).mean
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("days,bucket", [(1, 30), (30, 30), (31, 60), (90, 120), (365, 365)])
def test_horizon_bucket(days, bucket):
    assert horizon_bucket(days) == bucket


def test_interval_metrics():
    a = np.array([10.0, 20.0])
    assert coverage(a, a - 1, a + 1) == 100
    assert interval_score(a, a - 1, a + 1) == pytest.approx(2.0)
    # a miss of 1 below the band costs width + 2/alpha * 1
    assert interval_score([8.0], [9.0], [11.0], alpha=0.05) == pytest.approx(2 + 40)


def test_naive_is_flat_at_last_close(prices):
    fc = NaiveForecaster().fit(prices).predict(10)
    assert np.allclose(fc.mean, prices.iloc[-1])


def test_factor_signal_weight_bounded(factor_model):
    assert 0.0 <= factor_model.shrink <= 1.0


def test_factor_band_at_least_random_walk(factor_model, feature_set):
    """Factors may widen the band but never make it narrower than a random walk's."""
    fc = factor_model.predict(20)
    hist = factor_model._hist_sd_now[:20]
    width = np.log(fc.upper) - np.log(fc.lower)
    assert (width >= 2 * 1.96 * hist - 1e-9).all()


def test_factor_drift_moves_forecast_off_last_close(feature_set):
    m = fast_factor().fit(feature_set.frame, feature_set.groups)
    flat = FactorLstmForecaster(horizon=20, window=10, hidden=8, max_epochs=4, patience=2, min_samples=60, drift=False)
    flat.fit(feature_set.frame, feature_set.groups)
    last = feature_set.frame["close"].iloc[-1]
    parts = m.forecast_parts(20)
    assert parts["drift_pct"] > 0 and 1 <= parts["expected_annual_return_pct"] <= 25
    if m.shrink == 0:
        assert flat.predict(20).mean[-1] == pytest.approx(last)
        assert m.predict(20).mean[-1] == pytest.approx(last * (1 + parts["drift_pct"] / 100), rel=1e-3)
    assert flat.forecast_parts(20)["drift_pct"] == 0


def test_expected_drift_uses_beta_and_rates(feature_set):
    f = feature_set.frame.copy()
    f.loc[f.index[-1], ["yield_3m", "beta_60d"]] = [5.0, 2.0]
    d, info = FactorLstmForecaster._expected_drift(f)
    assert info["risk_free_pct"] == 5.0 and info["beta_adjusted"] == pytest.approx(1.67)
    assert info["expected_annual_return_pct"] == pytest.approx(5 + 1.67 * 5, abs=0.01)
    d0, info0 = FactorLstmForecaster._expected_drift(f.drop(columns=["yield_3m", "beta_60d"]))
    assert info0["expected_annual_return_pct"] == pytest.approx(9.0)  # 4% + 1.0 x 5%
