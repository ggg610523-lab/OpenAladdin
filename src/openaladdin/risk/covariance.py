"""Covariance estimation utilities."""

from __future__ import annotations

import numpy as np


def _validate_returns(returns: np.ndarray, min_periods: int = 2) -> np.ndarray:
    arr = np.asarray(returns, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError("returns must be a 2-D array of shape (n_periods, n_assets)")
    if not np.all(np.isfinite(arr)):
        raise ValueError("returns must contain only finite values")
    if arr.shape[0] < min_periods:
        raise ValueError(f"at least {min_periods} observations are required")
    return arr


def nearest_positive_semidefinite(matrix: np.ndarray, min_eigenvalue: float = 1e-12) -> np.ndarray:
    """Symmetrize a matrix and clip eigenvalues below ``min_eigenvalue``."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(arr)):
        raise ValueError("matrix must contain only finite values")
    sym = 0.5 * (arr + arr.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.clip(eigvals, min_eigenvalue, None)
    repaired = (eigvecs * clipped) @ eigvecs.T
    return 0.5 * (repaired + repaired.T)


def sample_covariance(returns: np.ndarray, ddof: int = 1) -> np.ndarray:
    """Sample covariance matrix of asset returns, shape (n_assets, n_assets)."""
    arr = _validate_returns(returns, min_periods=ddof + 1)
    cov = np.cov(arr, rowvar=False, ddof=ddof)
    return np.atleast_2d(cov)


def ewma_covariance(returns: np.ndarray, decay: float = 0.94, demean: bool = True) -> np.ndarray:
    """Exponentially weighted covariance (RiskMetrics-style decay).

    Weights are ``w_t ∝ (1 - decay) * decay^(T-1-t)`` with the newest observation
    receiving the highest weight. When ``demean`` is True the weighted mean is
    removed and the denominator is ``1 - sum(w_t^2)``.
    """
    arr = _validate_returns(returns)
    if not 0.0 < decay < 1.0:
        raise ValueError("decay must be between 0 and 1 (exclusive)")
    n_periods, n_assets = arr.shape
    exponents = np.arange(n_periods - 1, -1, -1)
    raw = (1.0 - decay) * np.power(decay, exponents)
    weights = raw / raw.sum()
    if demean:
        center = weights @ arr
        centered = arr - center
        denom = 1.0 - float(np.sum(weights**2))
        cov = (centered * weights[:, None]).T @ centered / denom
    else:
        cov = (arr * weights[:, None]).T @ arr
    cov = np.atleast_2d(cov)
    return nearest_positive_semidefinite(cov)


def shrink_covariance(returns: np.ndarray, delta: float = 0.2) -> np.ndarray:
    """Shrink the sample covariance toward its diagonal: ``(1-δ)S + δ·diag(S)``.

    ``delta`` in [0, 1] controls shrinkage intensity. Off-diagonal correlations are
    scaled by ``(1 - delta)`` while variances are preserved.
    """
    if not 0.0 <= delta <= 1.0:
        raise ValueError("delta must be between 0 and 1 inclusive")
    sample = sample_covariance(returns)
    diagonal = np.diag(np.diag(sample))
    return (1.0 - delta) * sample + delta * diagonal
