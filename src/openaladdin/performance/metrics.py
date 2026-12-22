"""Return statistics and risk-adjusted performance metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..risk.drawdown import drawdown_analysis


def _validate_1d(values: np.ndarray, name: str = "returns", min_length: int = 1) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < min_length:
        raise ValueError(f"{name} must contain at least {min_length} observations")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def cumulative_return(returns: np.ndarray) -> float:
    """Compound total return: ``prod(1 + r) - 1``."""
    r = _validate_1d(returns, min_length=0)
    if r.size == 0:
        return 0.0
    if np.any(r <= -1.0):
        raise ValueError("returns must be greater than -1")
    return float(np.prod(1.0 + r) - 1.0)


def annualized_return(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Geometric annualized return from periodic returns."""
    r = _validate_1d(returns, min_length=1)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    total = cumulative_return(r)
    return float((1.0 + total) ** (periods_per_year / r.size) - 1.0)


def annualized_volatility(returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualized sample standard deviation of returns."""
    r = _validate_1d(returns, min_length=2)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sharpe ratio.

    ``risk_free_rate`` is an annualized rate; the per-period rate is
    ``risk_free_rate / periods_per_year``. Returns 0.0 when volatility is zero.
    """
    r = _validate_1d(returns, min_length=2)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    excess = r - risk_free_rate / periods_per_year
    std = float(np.std(excess, ddof=1))
    if std <= 1e-15:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sortino ratio using downside deviation below the target.

    Downside deviation uses the full sample count: ``sqrt(mean(min(excess, 0)^2))``.
    Returns ``inf`` when there are no downside observations.
    """
    r = _validate_1d(returns, min_length=2)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    excess = r - risk_free_rate / periods_per_year
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)))
    if downside_dev <= 1e-15:
        return float("inf")
    return float(np.mean(excess) * periods_per_year / (downside_dev * np.sqrt(periods_per_year)))


def tracking_error(active_returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualized standard deviation of active returns."""
    r = _validate_1d(active_returns, name="active_returns", min_length=2)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))


def information_ratio(active_returns: np.ndarray, periods_per_year: int = 252) -> float:
    """Annualized information ratio: mean active return / tracking error."""
    r = _validate_1d(active_returns, name="active_returns", min_length=2)
    te = tracking_error(r, periods_per_year)
    if te <= 1e-15:
        return 0.0
    return float(np.mean(r) * periods_per_year / te)


def max_drawdown(returns: np.ndarray) -> float:
    """Maximum drawdown as a positive magnitude."""
    return drawdown_analysis(returns).max_drawdown


@dataclass(frozen=True)
class AlphaBeta:
    """Jensen's alpha (annualized), beta, and R-squared vs. a benchmark."""

    alpha: float
    beta: float
    r_squared: float


def alpha_beta(
    returns: np.ndarray,
    benchmark_returns: np.ndarray,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> AlphaBeta:
    """CAPM regression of excess returns on benchmark excess returns.

    ``alpha`` is the per-period intercept annualized by multiplication with
    ``periods_per_year``. ``risk_free_rate`` is annualized.
    """
    r = _validate_1d(returns, min_length=2)
    b = _validate_1d(benchmark_returns, name="benchmark_returns", min_length=2)
    if r.size != b.size:
        raise ValueError("returns and benchmark_returns must have the same length")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    rf = risk_free_rate / periods_per_year
    ex_r = r - rf
    ex_b = b - rf
    var_b = float(np.var(ex_b, ddof=1))
    if var_b == 0.0:
        raise ValueError("benchmark returns have zero variance")
    beta = float(np.cov(ex_r, ex_b, ddof=1)[0, 1] / var_b)
    alpha_period = float(np.mean(ex_r) - beta * np.mean(ex_b))
    corr = float(np.corrcoef(ex_r, ex_b)[0, 1])
    return AlphaBeta(
        alpha=alpha_period * periods_per_year,
        beta=beta,
        r_squared=corr**2,
    )
