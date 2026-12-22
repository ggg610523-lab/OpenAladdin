from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openaladdin.forecast import ForecastResult, forecast_prices


def make_prices(n: int = 200, drift: float = 0.0005, vol: float = 0.01, seed: int = 4) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = rng.normal(drift, vol, size=n)
    values = 100.0 * np.cumprod(1.0 + returns)
    return pd.Series(values, index=pd.bdate_range("2023-01-02", periods=n), name="TEST")


@pytest.mark.parametrize("model", ["gbm", "bootstrap", "ensemble"])
def test_forecast_structure_and_properties(model):
    prices = make_prices()
    result = forecast_prices(
        prices,
        horizon=20,
        model=model,
        confidence=0.9,
        n_sims=500,
        seed=5,
        symbol="TEST",
    )
    assert isinstance(result, ForecastResult)
    assert result.model == model
    assert result.symbol == "TEST"
    assert result.horizon == 20
    assert result.confidence == pytest.approx(0.9)
    assert result.n_sims == 500
    assert result.seed == 5
    assert result.last_price == pytest.approx(float(prices.iloc[-1]))
    assert result.as_of == prices.index[-1]
    assert len(result.history) == len(prices)
    assert len(result.forecast_dates) == 21
    for arr in (result.mean, result.median, result.lower, result.upper):
        assert len(arr) == 21
        assert np.all(np.isfinite(arr))
        assert np.all(arr > 0)
        assert arr[0] == pytest.approx(result.last_price)
    assert np.all(result.lower <= result.median)
    assert np.all(result.median <= result.upper)
    assert result.forecast_dates[0] == prices.index[-1]
    assert result.forecast_dates[1] == prices.index[-1] + pd.tseries.offsets.BDay(1)
    assert result.forecast_dates[-1] > prices.index[-1]
    assert result.forecast_dates.is_monotonic_increasing
    assert 0.0 <= result.probability_up <= 1.0
    assert result.expected_price == pytest.approx(result.mean[-1])
    assert result.expected_return == pytest.approx(result.expected_price / result.last_price - 1.0)
    assert result.annualized_volatility > 0


def test_gbm_matches_estimated_moments():
    prices = make_prices()
    result = forecast_prices(prices, horizon=5, model="gbm", n_sims=200, seed=1)
    log_returns = np.diff(np.log(prices.to_numpy()))
    expected_return = np.exp(np.mean(log_returns) * 252) - 1.0
    expected_vol = np.std(log_returns, ddof=1) * np.sqrt(252)
    assert result.annualized_return == pytest.approx(expected_return)
    assert result.annualized_volatility == pytest.approx(expected_vol)


@pytest.mark.parametrize("model", ["gbm", "bootstrap", "ensemble"])
def test_forecast_is_reproducible_and_seed_sensitive(model):
    prices = make_prices()
    first = forecast_prices(prices, horizon=10, model=model, n_sims=300, seed=11)
    second = forecast_prices(prices, horizon=10, model=model, n_sims=300, seed=11)
    other = forecast_prices(prices, horizon=10, model=model, n_sims=300, seed=12)
    np.testing.assert_array_equal(first.mean, second.mean)
    np.testing.assert_array_equal(first.lower, second.lower)
    np.testing.assert_array_equal(first.upper, second.upper)
    assert not np.allclose(first.mean, other.mean)


def test_forecast_cleans_missing_observations():
    prices = make_prices()
    gappy = prices.copy()
    gappy.iloc[10] = np.nan
    gappy.iloc[50] = np.nan
    result = forecast_prices(gappy, horizon=5, model="bootstrap", n_sims=200, seed=2)
    assert len(result.history) == len(prices) - 2
    assert not result.history.isna().any()


def test_sequence_input_and_timeframe_periods():
    values = list(np.linspace(100.0, 130.0, 40) + np.sin(np.arange(40)))
    result = forecast_prices(values, horizon=3, model="gbm", n_sims=100, seed=3, periods_per_year=52)
    assert len(result.forecast_dates) == 4
    log_returns = np.diff(np.log(np.asarray(values)))
    assert result.annualized_volatility == pytest.approx(np.std(log_returns, ddof=1) * np.sqrt(52))


def test_forecast_validation_errors():
    prices = make_prices()
    with pytest.raises(ValueError):
        forecast_prices(prices.iloc[:29])
    with pytest.raises(ValueError):
        forecast_prices(pd.Series([1.0, 2.0, 3.0]))
    bad = prices.copy()
    bad.iloc[3] = 0.0
    with pytest.raises(ValueError):
        forecast_prices(bad)
    negative = prices.copy()
    negative.iloc[3] = -5.0
    with pytest.raises(ValueError):
        forecast_prices(negative)
    with pytest.raises(ValueError):
        forecast_prices(prices, model="prophet")
    with pytest.raises(ValueError):
        forecast_prices(prices, horizon=0)
    with pytest.raises(ValueError):
        forecast_prices(prices, n_sims=1)
    with pytest.raises(ValueError):
        forecast_prices(prices, confidence=1.0)
    with pytest.raises(ValueError):
        forecast_prices(prices, confidence=0.0)
    with pytest.raises(ValueError):
        forecast_prices(pd.Series(dtype=float))
    with pytest.raises(ValueError):
        forecast_prices(prices, periods_per_year=0)
