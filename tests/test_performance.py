from __future__ import annotations

import numpy as np
import pytest

from openaladdin.performance import (
    alpha_beta,
    annualized_return,
    annualized_volatility,
    brinson_fachler,
    cumulative_return,
    information_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
)


def test_return_statistics():
    assert cumulative_return(np.array([0.1, -0.1])) == pytest.approx(-0.01)
    assert cumulative_return(np.array([])) == 0.0
    assert annualized_return(np.full(252, 0.01)) == pytest.approx(1.01**252 - 1)
    vol = annualized_volatility(np.array([0.01, -0.01, 0.01, -0.01]))
    assert vol == pytest.approx(np.std([0.01, -0.01, 0.01, -0.01], ddof=1) * np.sqrt(252))
    assert max_drawdown(np.array([0.10, -0.20, 0.05, 0.20])) == pytest.approx(0.20)


def test_sharpe_and_sortino():
    returns = np.array([0.01, -0.005, 0.02, 0.0, -0.01, 0.015])
    rf = 0.02
    excess = returns - rf / 252
    expected_sharpe = np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252)
    assert sharpe_ratio(returns, risk_free_rate=rf) == pytest.approx(expected_sharpe)
    assert sharpe_ratio(np.full(10, 0.001)) == 0.0

    downside_dev = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    expected_sortino = np.mean(excess) * 252 / (downside_dev * np.sqrt(252))
    assert sortino_ratio(returns, risk_free_rate=rf) == pytest.approx(expected_sortino)
    assert np.isinf(sortino_ratio(np.full(10, 0.001)))


def test_tracking_error_and_information_ratio():
    active = np.array([0.001, -0.002, 0.003, 0.0, 0.002])
    te = np.std(active, ddof=1) * np.sqrt(252)
    assert tracking_error(active) == pytest.approx(te)
    assert information_ratio(active) == pytest.approx(np.mean(active) * 252 / te)
    assert information_ratio(np.zeros(10)) == 0.0


def test_alpha_beta_exact_linear_relationship():
    rng = np.random.default_rng(11)
    benchmark = rng.normal(0.0005, 0.01, size=500)
    rf = 0.02
    rf_period = rf / 252
    true_beta = 1.25
    true_alpha_period = 0.0002
    returns = rf_period + true_alpha_period + true_beta * (benchmark - rf_period)
    result = alpha_beta(returns, benchmark, risk_free_rate=rf, periods_per_year=252)
    assert result.beta == pytest.approx(true_beta)
    assert result.alpha == pytest.approx(true_alpha_period * 252, abs=1e-9)
    assert result.r_squared == pytest.approx(1.0)


def test_brinson_fachler_additivity_and_formulas():
    pw = {"Tech": 0.6, "Bonds": 0.2, "Cash": 0.2}
    bw = {"Tech": 0.5, "Bonds": 0.35, "Cash": 0.15}
    pr = {"Tech": 0.08, "Bonds": 0.02, "Cash": 0.005}
    br = {"Tech": 0.06, "Bonds": 0.025, "Cash": 0.004}
    result = brinson_fachler(pw, bw, pr, br)

    benchmark_total = sum(bw[k] * br[k] for k in bw)
    portfolio_total = sum(pw[k] * pr[k] for k in pw)
    assert result.benchmark_return == pytest.approx(benchmark_total)
    assert result.portfolio_return == pytest.approx(portfolio_total)
    assert result.active_return == pytest.approx(portfolio_total - benchmark_total)
    assert result.total_effect == pytest.approx(result.active_return)
    assert result.total_effect == pytest.approx(
        result.total_allocation + result.total_selection + result.total_interaction
    )
    row = result.table.loc["Tech"]
    assert row["allocation"] == pytest.approx((0.6 - 0.5) * (0.06 - benchmark_total))
    assert row["selection"] == pytest.approx(0.5 * (0.08 - 0.06))
    assert row["interaction"] == pytest.approx((0.6 - 0.5) * (0.08 - 0.06))
    assert result.table["total"].sum() == pytest.approx(result.total_effect)


def test_brinson_fachler_validation():
    with pytest.raises(ValueError):
        brinson_fachler({"A": 0.5}, {"A": 1.0}, {"A": 0.01}, {"A": 0.01})
    with pytest.raises(ValueError):
        brinson_fachler({"A": 1.0}, {"A": 1.0}, {}, {"A": 0.01})
    with pytest.raises(ValueError):
        brinson_fachler({"A": 1.0}, {"A": 1.0}, {"B": 0.01}, {"A": 0.01})
    # Zero-weight segments may omit returns.
    result = brinson_fachler({"A": 1.0, "B": 0.0}, {"A": 1.0}, {"A": 0.02}, {"A": 0.01})
    assert result.active_return == pytest.approx(0.01)
