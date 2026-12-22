from __future__ import annotations

import numpy as np
import pytest

from openaladdin.optimization import efficient_frontier, mean_variance_optimize


def test_mean_variance_closed_form_two_assets():
    mu = np.array([0.10, 0.05])
    cov = np.diag([0.04, 0.01])
    result = mean_variance_optimize(mu, cov, risk_aversion=2.0)
    # Analytic optimum: w1 = 0.7, w2 = 0.3
    np.testing.assert_allclose(result.weights, [0.7, 0.3], atol=1e-4)
    assert result.expected_return == pytest.approx(0.085, abs=1e-4)
    assert result.volatility == pytest.approx(np.sqrt(0.0205), abs=1e-4)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert result.success


def test_bounds_are_respected():
    mu = np.array([0.10, 0.05])
    cov = np.diag([0.04, 0.01])
    result = mean_variance_optimize(mu, cov, risk_aversion=0.1, bounds=(0.0, 0.5))
    assert np.all(result.weights <= 0.5 + 1e-6)
    assert np.all(result.weights >= -1e-9)
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_target_return_constraint():
    mu = np.array([0.05, 0.10])
    cov = np.diag([0.01, 0.04])
    result = mean_variance_optimize(mu, cov, risk_aversion=1.0, target_return=0.08)
    assert result.expected_return >= 0.08 - 1e-6
    assert result.weights.sum() == pytest.approx(1.0, abs=1e-6)


def test_efficient_frontier():
    mu = np.array([0.08, 0.05, 0.03])
    cov = np.array([[0.04, 0.01, 0.0], [0.01, 0.02, 0.0], [0.0, 0.0, 0.005]])
    frontier = efficient_frontier(mu, cov, n_points=8)
    assert len(frontier) >= 3
    assert list(frontier.columns) == ["risk_aversion", "expected_return", "volatility", "weights"]
    assert frontier["volatility"].is_monotonic_increasing
    for weights in frontier["weights"]:
        assert sum(weights) == pytest.approx(1.0, abs=1e-5)


def test_validation():
    with pytest.raises(ValueError):
        mean_variance_optimize(np.array([0.1, 0.2]), np.eye(3))
    with pytest.raises(ValueError):
        mean_variance_optimize(np.array([0.1, 0.2]), np.eye(2), risk_aversion=-1)
    with pytest.raises(ValueError):
        efficient_frontier(np.array([0.1, 0.2]), np.eye(2), n_points=1)
