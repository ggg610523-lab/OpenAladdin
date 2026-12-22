"""Drawdown statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DrawdownStats:
    """Drawdown statistics for a return series.

    ``max_drawdown`` and ``avg_drawdown`` are positive magnitudes (0.25 = 25% loss).
    ``max_drawdown_duration`` is the longest peak-to-recovery stretch in periods
    (unrecovered drawdowns are measured to the end of the sample).
    """

    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration: int
    current_drawdown: float
    drawdown_series: np.ndarray


def drawdown_analysis(returns: np.ndarray) -> DrawdownStats:
    """Compute drawdown path, maximum drawdown, average drawdown, and durations."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError("returns must be a 1-D array")
    if r.size == 0:
        raise ValueError("returns must not be empty")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns must contain only finite values")
    if np.any(r <= -1.0):
        raise ValueError("returns must be greater than -1")

    equity = np.cumprod(1.0 + r)
    peaks = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    drawdowns = equity / peaks - 1.0  # <= 0

    max_drawdown = float(-drawdowns.min()) if drawdowns.size else 0.0
    avg_drawdown = float(-drawdowns[drawdowns < 0].mean()) if np.any(drawdowns < 0) else 0.0
    current_drawdown = float(-drawdowns[-1])

    # Longest underwater stretch: contiguous periods with drawdown < 0.
    duration = 0
    current_run = 0
    for dd in drawdowns:
        if dd < 0:
            current_run += 1
            duration = max(duration, current_run)
        else:
            current_run = 0

    return DrawdownStats(
        max_drawdown=max_drawdown,
        avg_drawdown=avg_drawdown,
        max_drawdown_duration=int(duration),
        current_drawdown=current_drawdown,
        drawdown_series=drawdowns,
    )
