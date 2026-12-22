"""Value at Risk, Expected Shortfall, and risk contributions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from .covariance import nearest_positive_semidefinite, sample_covariance


def _validate_confidence(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    return float(confidence)


def _validate_horizon(horizon: int) -> int:
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    return int(horizon)


def _validate_weights_cov(weights: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if not np.all(np.isfinite(w)):
        raise ValueError("weights must contain only finite values")
    c = np.asarray(cov, dtype=float)
    if c.shape != (w.size, w.size):
        raise ValueError(f"covariance must have shape {(w.size, w.size)}, got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("covariance must contain only finite values")
    return w, c


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """Portfolio volatility per period: ``sqrt(w^T Σ w)``."""
    w, c = _validate_weights_cov(weights, cov)
    variance = float(w @ c @ w)
    return float(np.sqrt(max(variance, 0.0)))


# --------------------------------------------------------------------- parametric
def parametric_var(
    weights: np.ndarray,
    cov: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
    mean_returns: np.ndarray | None = None,
) -> float:
    """Parametric (variance-covariance) VaR as a positive loss amount.

    ``VaR = (z_α * sqrt(h) * σ_p - μ_p * h) * V`` where ``z_α = Φ⁻¹(α)``,
    ``σ_p = sqrt(w^T Σ w)``, and ``μ_p = w^T μ`` (zero when ``mean_returns`` is None).
    """
    _validate_confidence(confidence)
    horizon = _validate_horizon(horizon)
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be strictly positive")
    w, c = _validate_weights_cov(weights, cov)
    sigma = portfolio_volatility(w, c)
    mu = 0.0
    if mean_returns is not None:
        m = np.asarray(mean_returns, dtype=float)
        if m.shape != w.shape:
            raise ValueError("mean_returns must have the same shape as weights")
        mu = float(w @ m)
    z = float(norm.ppf(confidence))
    return float((z * np.sqrt(horizon) * sigma - mu * horizon) * portfolio_value)


def parametric_expected_shortfall(
    weights: np.ndarray,
    cov: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
    mean_returns: np.ndarray | None = None,
) -> float:
    """Parametric Expected Shortfall (normal): ``ES = (φ(z)/(1-α)·σ - μ)·V``."""
    _validate_confidence(confidence)
    horizon = _validate_horizon(horizon)
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be strictly positive")
    w, c = _validate_weights_cov(weights, cov)
    sigma = portfolio_volatility(w, c)
    mu = 0.0
    if mean_returns is not None:
        m = np.asarray(mean_returns, dtype=float)
        if m.shape != w.shape:
            raise ValueError("mean_returns must have the same shape as weights")
        mu = float(w @ m)
    z = float(norm.ppf(confidence))
    tail = float(norm.pdf(z) / (1.0 - confidence))
    return float((tail * np.sqrt(horizon) * sigma - mu * horizon) * portfolio_value)


# --------------------------------------------------------------------- historical
def _portfolio_pnl(returns: np.ndarray, weights: np.ndarray, horizon: int) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("returns must be a 2-D array of shape (n_periods, n_assets)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must contain only finite values")
    w = np.asarray(weights, dtype=float)
    if w.shape != (arr.shape[1],):
        raise ValueError(f"weights length {w.size} does not match returns assets {arr.shape[1]}")
    port = arr @ w
    if horizon > 1:
        if arr.shape[0] <= horizon:
            raise ValueError("not enough observations for the requested horizon")
        # Overlapping compounded h-period returns.
        windows = np.lib.stride_tricks.sliding_window_view(port, horizon)
        port = np.prod(1.0 + windows, axis=1) - 1.0
    return port


def _historical_losses(returns: np.ndarray, weights: np.ndarray, horizon: int, portfolio_value: float) -> np.ndarray:
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be strictly positive")
    return -_portfolio_pnl(returns, weights, horizon) * portfolio_value


def historical_var(
    returns: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
) -> float:
    """Historical-simulation VaR: empirical quantile of historical portfolio losses."""
    _validate_confidence(confidence)
    horizon = _validate_horizon(horizon)
    losses = _historical_losses(returns, weights, horizon, portfolio_value)
    return float(np.quantile(losses, confidence, method="linear"))


def historical_expected_shortfall(
    returns: np.ndarray,
    weights: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
) -> float:
    """Historical Expected Shortfall: mean of losses at or beyond the VaR quantile."""
    _validate_confidence(confidence)
    horizon = _validate_horizon(horizon)
    losses = _historical_losses(returns, weights, horizon, portfolio_value)
    threshold = np.quantile(losses, confidence, method="linear")
    tail = losses[losses >= threshold]
    return float(tail.mean()) if tail.size else float(threshold)


# --------------------------------------------------------------------- Monte Carlo
def _simulate_portfolio_returns(
    weights: np.ndarray,
    cov: np.ndarray,
    horizon: int,
    n_sims: int,
    seed: int | None,
    mean_returns: np.ndarray | None,
) -> np.ndarray:
    if not isinstance(n_sims, (int, np.integer)) or n_sims < 1:
        raise ValueError("n_sims must be a positive integer")
    w, c = _validate_weights_cov(weights, cov)
    c = nearest_positive_semidefinite(c, 0.0)
    mean = np.zeros(w.size)
    if mean_returns is not None:
        m = np.asarray(mean_returns, dtype=float)
        if m.shape != w.shape:
            raise ValueError("mean_returns must have the same shape as weights")
        mean = m
    rng = np.random.default_rng(seed)
    cov_h = c * horizon
    asset_returns = rng.multivariate_normal(mean * horizon, cov_h, size=n_sims, method="cholesky")
    return asset_returns @ w


def monte_carlo_var(
    weights: np.ndarray,
    cov: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
    n_sims: int = 10_000,
    seed: int | None = 42,
    mean_returns: np.ndarray | None = None,
) -> float:
    """Monte Carlo VaR: simulate correlated factor returns and take the loss quantile."""
    _validate_confidence(confidence)
    horizon = _validate_horizon(horizon)
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be strictly positive")
    port = _simulate_portfolio_returns(weights, cov, horizon, n_sims, seed, mean_returns)
    losses = -port * portfolio_value
    return float(np.quantile(losses, confidence, method="linear"))


def monte_carlo_expected_shortfall(
    weights: np.ndarray,
    cov: np.ndarray,
    confidence: float = 0.95,
    horizon: int = 1,
    portfolio_value: float = 1.0,
    n_sims: int = 10_000,
    seed: int | None = 42,
    mean_returns: np.ndarray | None = None,
) -> float:
    """Monte Carlo Expected Shortfall: mean simulated loss beyond the VaR quantile."""
    _validate_confidence(confidence)
    horizon = _validate_horizon(horizon)
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be strictly positive")
    port = _simulate_portfolio_returns(weights, cov, horizon, n_sims, seed, mean_returns)
    losses = -port * portfolio_value
    threshold = np.quantile(losses, confidence, method="linear")
    return float(losses[losses >= threshold].mean())


# --------------------------------------------------------------------- contributions
@dataclass(frozen=True)
class RiskContributions:
    """Euler decomposition of portfolio volatility into asset contributions.

    ``component_i = w_i * (Σw)_i / σ_p`` and components sum to ``σ_p``.
    ``percent_i = component_i / σ_p`` and percentages sum to 1.
    """

    volatility: float
    marginal: np.ndarray
    component: np.ndarray
    percent: np.ndarray


def component_risk_contributions(weights: np.ndarray, cov: np.ndarray) -> RiskContributions:
    """Component, marginal, and percentage volatility contributions per asset."""
    w, c = _validate_weights_cov(weights, cov)
    sigma = portfolio_volatility(w, c)
    if sigma <= 0.0:
        zeros = np.zeros_like(w)
        return RiskContributions(volatility=0.0, marginal=zeros, component=zeros, percent=zeros)
    marginal = (c @ w) / sigma
    component = w * marginal
    return RiskContributions(
        volatility=sigma,
        marginal=marginal,
        component=component,
        percent=component / sigma,
    )


def covariance_from_returns_or_given(
    returns: np.ndarray | None,
    covariance: np.ndarray | None,
) -> np.ndarray:
    """Resolve a covariance matrix from either an explicit matrix or a return history."""
    if covariance is not None:
        return np.asarray(covariance, dtype=float)
    if returns is not None:
        return sample_covariance(returns)
    raise ValueError("either returns or covariance must be provided")
