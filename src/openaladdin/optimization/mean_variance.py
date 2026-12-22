"""Portfolio optimization routines."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..risk.covariance import nearest_positive_semidefinite


@dataclass(frozen=True)
class OptimizationResult:
    """Result of a portfolio optimization run."""

    weights: np.ndarray
    expected_return: float
    volatility: float
    risk_aversion: float
    success: bool
    message: str


def _validate_inputs(mu: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(mu, dtype=float)
    if m.ndim != 1 or m.size == 0:
        raise ValueError("mu must be a non-empty 1-D array")
    if not np.all(np.isfinite(m)):
        raise ValueError("mu must contain only finite values")
    c = np.asarray(cov, dtype=float)
    n = m.size
    if c.shape != (n, n):
        raise ValueError(f"cov must have shape {(n, n)}, got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("cov must contain only finite values")
    c = nearest_positive_semidefinite(c)
    return m, c


def _normalize_bounds(bounds, n: int) -> list[tuple[float | None, float | None]]:
    if bounds is None:
        return [(0.0, 1.0)] * n
    if (
        isinstance(bounds, tuple)
        and len(bounds) == 2
        and not isinstance(bounds[0], (tuple, list))
    ):
        low, high = float(bounds[0]), float(bounds[1])
        if low > high:
            raise ValueError("bounds lower value must be <= upper value")
        return [(low, high)] * n
    out = []
    for item in bounds:
        lo, hi = item
        lo = None if lo is None else float(lo)
        hi = None if hi is None else float(hi)
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("bounds lower value must be <= upper value")
        out.append((lo, hi))
    if len(out) != n:
        raise ValueError("per-asset bounds must have length n_assets")
    return out


def mean_variance_optimize(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 1.0,
    bounds=None,
    target_return: float | None = None,
) -> OptimizationResult:
    """Maximize ``w^T μ - (λ/2) w^T Σ w`` subject to ``Σw = 1``, bounds, optional return floor.

    Implemented with SciPy SLSQP. ``bounds`` may be a single ``(low, high)`` tuple
    applied to all assets or a list of per-asset ``(low, high)`` pairs. Defaults to
    long-only ``(0, 1)``.
    """
    m, c = _validate_inputs(mu, cov)
    if not np.isfinite(risk_aversion) or risk_aversion < 0:
        raise ValueError("risk_aversion must be non-negative and finite")
    n = m.size
    bound_list = _normalize_bounds(bounds, n)

    def objective(w: np.ndarray) -> float:
        return float(risk_aversion * 0.5 * (w @ c @ w) - w @ m)

    def gradient(w: np.ndarray) -> np.ndarray:
        return risk_aversion * (c @ w) - m

    constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n)}]
    if target_return is not None:
        if not np.isfinite(target_return):
            raise ValueError("target_return must be finite")
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, t=float(target_return): float(w @ m - t),
                "jac": lambda w: m,
            }
        )

    x0 = np.full(n, 1.0 / n)
    result = minimize(
        objective,
        x0,
        jac=gradient,
        method="SLSQP",
        bounds=bound_list,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )
    weights = np.asarray(result.x, dtype=float)
    success = bool(result.success)
    if not success and result.status not in (8,):  # SLSQP sometimes reports status 8 on exact convergence
        raise ValueError(f"optimization failed: {result.message}")
    return OptimizationResult(
        weights=weights,
        expected_return=float(weights @ m),
        volatility=float(np.sqrt(max(weights @ c @ weights, 0.0))),
        risk_aversion=float(risk_aversion),
        success=success,
        message=str(result.message),
    )


def efficient_frontier(
    mu: np.ndarray,
    cov: np.ndarray,
    n_points: int = 20,
    bounds=None,
    risk_aversion_min: float = 1e-3,
    risk_aversion_max: float = 1e3,
) -> pd.DataFrame:
    """Approximate the efficient frontier by sweeping risk aversion on a log grid.

    Returns a DataFrame sorted by increasing volatility with columns
    ``risk_aversion``, ``expected_return``, ``volatility``, and ``weights``.
    """
    if not isinstance(n_points, (int, np.integer)) or n_points < 2:
        raise ValueError("n_points must be an integer >= 2")
    if risk_aversion_min <= 0 or risk_aversion_max <= risk_aversion_min:
        raise ValueError("risk_aversion bounds must satisfy 0 < min < max")
    m, c = _validate_inputs(mu, cov)
    grid = np.geomspace(risk_aversion_min, risk_aversion_max, int(n_points))
    rows = []
    for lam in grid:
        try:
            res = mean_variance_optimize(m, c, risk_aversion=float(lam), bounds=bounds)
        except ValueError:
            continue
        rows.append(
            {
                "risk_aversion": float(lam),
                "expected_return": res.expected_return,
                "volatility": res.volatility,
                "weights": res.weights.tolist(),
            }
        )
    if not rows:
        raise ValueError("could not compute any frontier points for the given inputs")
    frame = pd.DataFrame(rows).sort_values("volatility").reset_index(drop=True)
    return frame
