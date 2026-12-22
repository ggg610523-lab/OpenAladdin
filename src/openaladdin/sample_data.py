"""Deterministic synthetic market data for demos, examples, and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SYMBOLS = ("EQ_US", "EQ_INTL", "BONDS", "GOLD")


def synthetic_returns(
    n_periods: int = 500,
    n_assets: int = 4,
    seed: int = 42,
    mean: float | np.ndarray = 0.0004,
    volatility: float | np.ndarray = 0.01,
    correlation: float = 0.3,
    symbols: list[str] | tuple[str, ...] | None = None,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Generate correlated synthetic daily returns as a DataFrame.

    Returns are drawn from a multivariate normal with equicorrelation
    ``correlation`` (or a supplied square correlation matrix) and per-asset
    volatilities. All randomness comes from ``numpy.random.default_rng(seed)``.
    """
    if not isinstance(n_periods, (int, np.integer)) or n_periods < 2:
        raise ValueError("n_periods must be an integer >= 2")
    if not isinstance(n_assets, (int, np.integer)) or n_assets < 1:
        raise ValueError("n_assets must be a positive integer")
    if symbols is None:
        if n_assets <= len(DEFAULT_SYMBOLS):
            labels = list(DEFAULT_SYMBOLS[:n_assets])
        else:
            labels = list(DEFAULT_SYMBOLS) + [f"ASSET_{i}" for i in range(len(DEFAULT_SYMBOLS), n_assets)]
    else:
        labels = list(symbols)
        if len(labels) != n_assets:
            raise ValueError("symbols length must equal n_assets")

    means = np.broadcast_to(np.asarray(mean, dtype=float), (n_assets,)).copy()
    vols = np.broadcast_to(np.asarray(volatility, dtype=float), (n_assets,)).copy()
    if np.any(vols < 0):
        raise ValueError("volatility must be non-negative")

    if np.isscalar(correlation):
        rho = float(correlation)
        if not -1.0 / (n_assets - 1) <= rho <= 1.0 or n_assets == 1:
            if n_assets > 1:
                raise ValueError("correlation is out of the valid range for the asset count")
        corr = np.full((n_assets, n_assets), rho)
        np.fill_diagonal(corr, 1.0)
    else:
        corr = np.asarray(correlation, dtype=float)
        if corr.shape != (n_assets, n_assets):
            raise ValueError("correlation matrix shape mismatch")
    cov = corr * np.outer(vols, vols)
    # Repair tiny numerical indefiniteness before sampling.
    eigvals, eigvecs = np.linalg.eigh(cov)
    cov = (eigvecs * np.clip(eigvals, 0.0, None)) @ eigvecs.T

    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(means / periods_per_year, cov, size=int(n_periods))
    return pd.DataFrame(draws, columns=labels)
