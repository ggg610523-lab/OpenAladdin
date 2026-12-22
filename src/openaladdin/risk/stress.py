"""Stress testing and scenario analysis."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StressResult:
    """Profit-and-loss impact of a scenario. ``loss`` is positive for losses."""

    scenario: str
    pnl: float
    loss: float
    portfolio_return: float


def apply_shock(weights: np.ndarray, shocks: np.ndarray, portfolio_value: float = 1.0) -> tuple[float, float]:
    """Apply per-asset return shocks; return ``(portfolio_return, pnl)``."""
    w = np.asarray(weights, dtype=float)
    s = np.asarray(shocks, dtype=float)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("weights must be a non-empty 1-D array")
    if s.shape != w.shape:
        raise ValueError("shocks must have the same shape as weights")
    if portfolio_value <= 0:
        raise ValueError("portfolio_value must be strictly positive")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(s)):
        raise ValueError("weights and shocks must be finite")
    port_return = float(w @ s)
    return port_return, port_return * portfolio_value


def stress_test(
    weights: np.ndarray,
    scenarios: Mapping[str, np.ndarray],
    portfolio_value: float = 1.0,
) -> list[StressResult]:
    """Evaluate named deterministic shocks against portfolio weights."""
    if not scenarios:
        raise ValueError("at least one scenario is required")
    results: list[StressResult] = []
    for name, shocks in scenarios.items():
        port_return, pnl = apply_shock(weights, shocks, portfolio_value)
        results.append(
            StressResult(
                scenario=name,
                pnl=pnl,
                loss=-pnl,
                portfolio_return=port_return,
            )
        )
    return results


def historical_replay(
    returns: np.ndarray,
    weights: np.ndarray,
    window: int,
    portfolio_value: float = 1.0,
) -> list[StressResult]:
    """Compound the worst historical ``window``-period move into a named scenario."""
    arr = np.asarray(returns, dtype=float)
    w = np.asarray(weights, dtype=float)
    if arr.ndim != 2:
        raise ValueError("returns must be a 2-D array of shape (n_periods, n_assets)")
    if w.shape != (arr.shape[1],):
        raise ValueError(f"weights length {w.size} does not match returns assets {arr.shape[1]}")
    if not isinstance(window, (int, np.integer)) or not 1 <= window <= arr.shape[0]:
        raise ValueError("window must be an integer between 1 and n_periods")
    port = arr @ w
    windows = np.lib.stride_tricks.sliding_window_view(port, int(window))
    compounded = np.prod(1.0 + windows, axis=1) - 1.0
    worst_idx = int(np.argmin(compounded))
    worst_return = float(compounded[worst_idx])
    pnl = worst_return * portfolio_value
    return [
        StressResult(
            scenario=f"worst_{window}_period_window_at_{worst_idx}",
            pnl=pnl,
            loss=-pnl,
            portfolio_return=worst_return,
        )
    ]
