"""Risk analytics: covariance, VaR/ES, contributions, drawdowns, stress."""

from __future__ import annotations

from .covariance import (
    ewma_covariance,
    nearest_positive_semidefinite,
    sample_covariance,
    shrink_covariance,
)
from .drawdown import DrawdownStats, drawdown_analysis
from .stress import StressResult, apply_shock, historical_replay, stress_test
from .var import (
    RiskContributions,
    component_risk_contributions,
    covariance_from_returns_or_given,
    historical_expected_shortfall,
    historical_var,
    monte_carlo_expected_shortfall,
    monte_carlo_var,
    parametric_expected_shortfall,
    parametric_var,
    portfolio_volatility,
)

__all__ = [
    "DrawdownStats",
    "RiskContributions",
    "StressResult",
    "apply_shock",
    "component_risk_contributions",
    "covariance_from_returns_or_given",
    "drawdown_analysis",
    "ewma_covariance",
    "historical_expected_shortfall",
    "historical_replay",
    "historical_var",
    "monte_carlo_expected_shortfall",
    "monte_carlo_var",
    "nearest_positive_semidefinite",
    "parametric_expected_shortfall",
    "parametric_var",
    "portfolio_volatility",
    "sample_covariance",
    "shrink_covariance",
    "stress_test",
]
