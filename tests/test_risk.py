from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from openaladdin.risk import (
    component_risk_contributions,
    drawdown_analysis,
    ewma_covariance,
    historical_expected_shortfall,
    historical_replay,
    historical_var,
    monte_carlo_expected_shortfall,
    monte_carlo_var,
    nearest_positive_semidefinite,
    parametric_expected_shortfall,
    parametric_var,
    portfolio_volatility,
    sample_covariance,
    shrink_covariance,
    stress_test,
)


def test_sample_covariance_matches_numpy():
    returns = np.array([[0.01, 0.02], [-0.01, -0.02], [0.02, 0.04], [0.0, 0.0]])
    cov = sample_covariance(returns)
    np.testing.assert_allclose(cov, np.cov(returns, rowvar=False, ddof=1))
    assert cov.shape == (2, 2)


def test_ewma_covariance_shape_psd_and_recency():
    rng = np.random.default_rng(0)
    returns = rng.normal(0, 0.01, size=(300, 3))
    cov = ewma_covariance(returns, decay=0.94)
    assert cov.shape == (3, 3)
    np.testing.assert_allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    # A recent volatility spike should raise EWMA variance more than sample variance weighted equally.
    spiked = returns.copy()
    spiked[-5:] *= 10
    assert ewma_covariance(spiked)[0, 0] > ewma_covariance(returns)[0, 0]
    with pytest.raises(ValueError):
        ewma_covariance(returns, decay=1.0)


def test_shrink_covariance_endpoints():
    rng = np.random.default_rng(1)
    returns = rng.normal(0, 0.02, size=(100, 4))
    sample = sample_covariance(returns)
    np.testing.assert_allclose(shrink_covariance(returns, delta=0.0), sample)
    shrunk = shrink_covariance(returns, delta=1.0)
    np.testing.assert_allclose(shrunk, np.diag(np.diag(sample)))
    mid = shrink_covariance(returns, delta=0.5)
    off_diag_mask = ~np.eye(4, dtype=bool)
    np.testing.assert_allclose(mid[off_diag_mask], 0.5 * sample[off_diag_mask])
    np.testing.assert_allclose(np.diag(mid), np.diag(sample))
    with pytest.raises(ValueError):
        shrink_covariance(returns, delta=1.5)


def test_nearest_positive_semidefinite():
    repaired = nearest_positive_semidefinite(np.array([[1.0, 2.0], [2.0, 1.0]]))
    assert np.linalg.eigvalsh(repaired).min() >= 0.0
    np.testing.assert_allclose(repaired, repaired.T)


def test_parametric_var_known_value():
    weights = np.array([1.0])
    cov = np.array([[0.0004]])  # daily sigma = 2%
    var = parametric_var(weights, cov, confidence=0.95, horizon=1, portfolio_value=1000.0)
    expected = norm.ppf(0.95) * 0.02 * 1000.0
    assert var == pytest.approx(expected, rel=1e-12)
    assert var == pytest.approx(32.897, abs=0.01)
    # Scaling properties
    assert parametric_var(weights, cov, horizon=4, portfolio_value=1000.0) == pytest.approx(2 * var)
    assert parametric_var(weights, cov, portfolio_value=2000.0) == pytest.approx(2 * var)
    # Positive drift reduces VaR
    lower = parametric_var(weights, cov, portfolio_value=1000.0, mean_returns=np.array([0.001]))
    assert lower == pytest.approx(var - 1.0)


def test_parametric_expected_shortfall_properties():
    weights = np.array([0.5, 0.5])
    cov = np.array([[0.0004, 0.0001], [0.0001, 0.0009]])
    var = parametric_var(weights, cov, confidence=0.95, portfolio_value=100.0)
    es = parametric_expected_shortfall(weights, cov, confidence=0.95, portfolio_value=100.0)
    assert es > var
    z = norm.ppf(0.95)
    assert es == pytest.approx(var * norm.pdf(z) / (1 - 0.95) / z)


def test_historical_var_and_es():
    # Constant -1% daily returns on a $100 portfolio -> $1 loss each day.
    returns = np.full((100, 1), -0.01)
    assert historical_var(returns, np.array([1.0]), confidence=0.95, portfolio_value=100.0) == pytest.approx(1.0)
    assert historical_expected_shortfall(
        returns, np.array([1.0]), confidence=0.95, portfolio_value=100.0
    ) == pytest.approx(1.0)

    rng = np.random.default_rng(3)
    returns = rng.normal(0.0, 0.01, size=(500, 3))
    weights = np.array([0.4, 0.4, 0.2])
    var = historical_var(returns, weights, confidence=0.95, portfolio_value=1_000_000.0)
    es = historical_expected_shortfall(returns, weights, confidence=0.95, portfolio_value=1_000_000.0)
    losses = -(returns @ weights) * 1_000_000.0
    assert var == pytest.approx(np.quantile(losses, 0.95))
    assert es >= var
    # Higher confidence -> higher VaR
    assert historical_var(
        returns, weights, confidence=0.99, portfolio_value=1_000_000.0
    ) >= var
    # Horizon compounding
    var_2d = historical_var(returns, weights, confidence=0.95, horizon=2)
    assert np.isfinite(var_2d)
    # Multi-period historical uses compounded portfolio returns
    port = returns @ weights
    compounded = np.prod(1 + np.lib.stride_tricks.sliding_window_view(port, 2), axis=1) - 1
    assert var_2d == pytest.approx(np.quantile(-compounded, 0.95))


def test_monte_carlo_var_close_to_parametric_and_reproducible():
    weights = np.array([1.0])
    cov = np.array([[0.0004]])
    mc = monte_carlo_var(weights, cov, confidence=0.95, portfolio_value=1000.0, n_sims=100_000, seed=7)
    param = parametric_var(weights, cov, confidence=0.95, portfolio_value=1000.0)
    assert mc == pytest.approx(param, abs=0.6)
    mc_es = monte_carlo_expected_shortfall(
        weights, cov, confidence=0.95, portfolio_value=1000.0, n_sims=100_000, seed=7
    )
    assert mc_es >= mc
    assert mc == monte_carlo_var(weights, cov, confidence=0.95, portfolio_value=1000.0, n_sims=100_000, seed=7)
    with pytest.raises(ValueError):
        monte_carlo_var(weights, cov, n_sims=0)


def test_risk_contributions_sum_to_volatility():
    weights = np.array([0.5, 0.5])
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    result = component_risk_contributions(weights, cov)
    sigma = np.sqrt(0.5**2 * 0.04 + 0.5**2 * 0.01)
    assert result.volatility == pytest.approx(sigma)
    assert result.component.sum() == pytest.approx(sigma)
    assert result.percent.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(result.marginal, cov @ weights / sigma)
    np.testing.assert_allclose(result.component, weights * result.marginal)
    zero = component_risk_contributions(np.zeros(2), cov)
    assert zero.volatility == 0.0
    assert np.all(zero.component == 0.0)


def test_drawdown_analysis():
    returns = np.array([0.10, -0.20, 0.05, 0.20])
    stats = drawdown_analysis(returns)
    assert stats.max_drawdown == pytest.approx(0.20)
    assert stats.avg_drawdown == pytest.approx((0.20 + 0.16) / 2)
    assert stats.max_drawdown_duration == 2
    assert stats.current_drawdown == pytest.approx(0.0, abs=1e-12)
    assert stats.drawdown_series.shape == returns.shape
    with pytest.raises(ValueError):
        drawdown_analysis(np.array([-1.0]))


def test_stress_testing():
    weights = np.array([0.6, 0.4])
    results = stress_test(
        weights,
        {"equity_crash": np.array([-0.10, -0.20]), "rates_shock": np.array([0.02, -0.05])},
        portfolio_value=1000.0,
    )
    by_name = {r.scenario: r for r in results}
    assert by_name["equity_crash"].portfolio_return == pytest.approx(-0.14)
    assert by_name["equity_crash"].pnl == pytest.approx(-140.0)
    assert by_name["equity_crash"].loss == pytest.approx(140.0)
    assert by_name["rates_shock"].portfolio_return == pytest.approx(-0.008)


def test_historical_replay():
    returns = np.array([[0.01, 0.0], [-0.05, -0.01], [0.02, 0.01], [0.0, 0.0]])
    weights = np.array([1.0, 0.0])
    results = historical_replay(returns, weights, window=2, portfolio_value=100.0)
    assert len(results) == 1
    worst = (1.0 + 0.01) * (1.0 - 0.05) - 1.0  # worst 2-period compounded window
    assert results[0].portfolio_return == pytest.approx(worst)
    assert results[0].loss == pytest.approx(-worst * 100.0)


def test_portfolio_volatility_validation():
    with pytest.raises(ValueError):
        portfolio_volatility(np.array([1.0, 2.0]), np.eye(3))
    with pytest.raises(ValueError):
        parametric_var(np.array([1.0]), np.eye(1), confidence=1.5)
    with pytest.raises(ValueError):
        historical_var(np.zeros((5, 1)), np.array([1.0]), horizon=10)
