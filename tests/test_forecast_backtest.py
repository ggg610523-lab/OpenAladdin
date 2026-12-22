from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from openaladdin.forecast import BacktestResult, backtest_forecast


def make_prices(n: int = 220, seed: int = 9) -> pd.Series:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0004, 0.011, size=n)
    values = 100.0 * np.cumprod(1.0 + returns)
    return pd.Series(values, index=pd.bdate_range("2022-01-03", periods=n), name="TEST")


@pytest.mark.parametrize("model", ["gbm", "bootstrap", "ensemble"])
def test_backtest_structure_and_properties(model):
    prices = make_prices()
    result = backtest_forecast(
        prices,
        horizon=10,
        model=model,
        confidence=0.9,
        n_sims=120,
        seed=3,
        step=10,
        max_windows=5,
        min_train_observations=60,
        symbol="TEST",
    )
    assert isinstance(result, BacktestResult)
    assert result.symbol == "TEST"
    assert result.model == model
    assert result.horizon == 10
    assert result.confidence == pytest.approx(0.9)
    assert result.n_sims == 120
    assert result.step == 10
    assert result.max_windows == 5
    assert result.n_windows == len(result.records) == 5
    for record in result.records:
        assert record.target_date > record.origin_date
        assert record.last_price > 0 and record.realized_price > 0
        assert record.lower <= record.upper
        assert record.lower <= record.predicted_median <= record.upper
        assert record.abs_pct_error == pytest.approx(
            abs(record.predicted_median - record.realized_price) / record.realized_price
        )
        assert record.baseline_abs_pct_error == pytest.approx(
            abs(record.last_price - record.realized_price) / record.realized_price
        )
        assert record.in_band == (record.lower <= record.realized_price <= record.upper)
        assert record.direction_correct == (
            (record.predicted_median > record.last_price)
            == (record.realized_price > record.last_price)
        )
    # Records are chronological and only use the most recent origins.
    origins = [r.origin_date for r in result.records]
    assert origins == sorted(origins)
    assert origins[-1] == prices.index[209]
    assert result.mape == pytest.approx(np.mean([r.abs_pct_error for r in result.records]))
    assert result.median_ape == pytest.approx(np.median([r.abs_pct_error for r in result.records]))
    assert result.baseline_mape == pytest.approx(
        np.mean([r.baseline_abs_pct_error for r in result.records])
    )
    assert 0.0 <= result.directional_accuracy <= 1.0
    assert 0.0 <= result.interval_coverage <= 1.0
    assert result.mean_interval_width > 0


def test_backtest_is_reproducible_and_seed_sensitive():
    prices = make_prices(200)
    kwargs = dict(horizon=5, model="ensemble", n_sims=150, step=10, max_windows=4)
    first = backtest_forecast(prices, seed=11, **kwargs)
    second = backtest_forecast(prices, seed=11, **kwargs)
    other = backtest_forecast(prices, seed=12, **kwargs)
    assert [r.predicted_median for r in first.records] == [
        r.predicted_median for r in second.records
    ]
    assert first.interval_coverage == second.interval_coverage
    assert [r.predicted_median for r in first.records] != [
        r.predicted_median for r in other.records
    ]


def test_backtest_max_windows_keeps_most_recent_origins():
    prices = make_prices(200)
    all_windows = backtest_forecast(
        prices, horizon=5, model="gbm", n_sims=100, step=5, max_windows=100
    )
    recent = backtest_forecast(
        prices, horizon=5, model="gbm", n_sims=100, step=5, max_windows=3
    )
    assert recent.n_windows == 3
    assert [r.origin_date for r in recent.records] == [
        r.origin_date for r in all_windows.records[-3:]
    ]


def test_backtest_validation_errors():
    prices = make_prices(80)
    with pytest.raises(ValueError):
        backtest_forecast(prices, horizon=30, min_train_observations=60)  # 80 < 90
    with pytest.raises(ValueError):
        backtest_forecast(prices, model="arima")
    with pytest.raises(ValueError):
        backtest_forecast(prices, horizon=0)
    with pytest.raises(ValueError):
        backtest_forecast(prices, step=0)
    with pytest.raises(ValueError):
        backtest_forecast(prices, max_windows=0)
    with pytest.raises(ValueError):
        backtest_forecast(prices, min_train_observations=29)
    with pytest.raises(ValueError):
        backtest_forecast(prices, confidence=1.5)
    with pytest.raises(ValueError):
        backtest_forecast(pd.Series([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        backtest_forecast(prices, n_sims=1)
