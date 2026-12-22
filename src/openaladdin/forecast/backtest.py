"""Rolling-origin backtesting for forward price forecasts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models import (
    MIN_OBSERVATIONS,
    MODELS,
    _clean_prices,
    forecast_prices,
)


@dataclass(frozen=True)
class BacktestRecord:
    """Outcome of one forecast evaluated at its origin and realized target date."""

    origin_date: pd.Timestamp
    target_date: pd.Timestamp
    last_price: float
    realized_price: float
    predicted_mean: float
    predicted_median: float
    lower: float
    upper: float
    in_band: bool
    direction_correct: bool
    abs_pct_error: float
    baseline_abs_pct_error: float


@dataclass(frozen=True)
class BacktestResult:
    """Aggregate accuracy metrics and per-window records for a rolling backtest.

    Errors use median/mean forecasts at the horizon divided by the realized price
    (``abs(forecast - realized) / realized``). ``mean_interval_width`` is the average
    confidence-band width relative to the last observed price at each origin.
    """

    symbol: str | None
    model: str
    horizon: int
    confidence: float
    n_sims: int
    seed: int
    step: int
    max_windows: int
    n_windows: int
    mape: float
    median_ape: float
    baseline_mape: float
    directional_accuracy: float
    interval_coverage: float
    mean_interval_width: float
    records: tuple[BacktestRecord, ...]


def backtest_forecast(
    prices: pd.Series | Sequence[float],
    horizon: int = 30,
    model: str = "gbm",
    confidence: float = 0.9,
    n_sims: int = 500,
    seed: int = 42,
    step: int = 5,
    max_windows: int = 20,
    min_train_observations: int = 60,
    periods_per_year: int = 252,
    symbol: str | None = None,
) -> BacktestResult:
    """Evaluate a forecast model on historical rolling origins.

    For each selected origin ``t`` (spaced ``step`` observations apart), the model is
    fit only on prices up to ``t``, forecasts ``horizon`` steps ahead, and is compared
    with the realized price at ``t + horizon``. The most recent ``max_windows``
    origins are evaluated. Each window uses seed ``seed + window_index`` so results
    are reproducible. Statistical evaluation only — not investment advice.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose one of {list(MODELS)}")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(n_sims, (int, np.integer)) or n_sims < 2:
        raise ValueError("n_sims must be an integer >= 2")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if not isinstance(step, (int, np.integer)) or step < 1:
        raise ValueError("step must be a positive integer")
    if not isinstance(max_windows, (int, np.integer)) or max_windows < 1:
        raise ValueError("max_windows must be a positive integer")
    if not isinstance(min_train_observations, (int, np.integer)) or min_train_observations < MIN_OBSERVATIONS:
        raise ValueError(f"min_train_observations must be an integer >= {MIN_OBSERVATIONS}")
    if not isinstance(periods_per_year, (int, np.integer)) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")

    history = _clean_prices(prices, symbol)
    values = history.to_numpy(dtype=float)
    dates = pd.DatetimeIndex(history.index)
    horizon = int(horizon)
    step = int(step)
    max_windows = int(max_windows)
    min_train = int(min_train_observations)
    n_obs = len(values)

    origins = list(range(min_train - 1, n_obs - horizon, step))
    if not origins:
        required = min_train + horizon
        raise ValueError(
            f"backtest requires at least {required} price observations for a "
            f"{horizon}-step horizon (got {n_obs})"
        )
    origins = origins[-max_windows:]

    records: list[BacktestRecord] = []
    for window_index, origin_index in enumerate(origins):
        train = history.iloc[: origin_index + 1]
        last_price = float(values[origin_index])
        realized_price = float(values[origin_index + horizon])
        result = forecast_prices(
            train,
            horizon=horizon,
            model=model,
            confidence=confidence,
            n_sims=int(n_sims),
            seed=int(seed) + window_index,
            periods_per_year=int(periods_per_year),
            symbol=symbol,
        )
        predicted_mean = float(result.mean[-1])
        predicted_median = float(result.median[-1])
        lower = float(result.lower[-1])
        upper = float(result.upper[-1])
        in_band = bool(lower <= realized_price <= upper)
        direction_correct = bool((predicted_median > last_price) == (realized_price > last_price))
        records.append(
            BacktestRecord(
                origin_date=pd.Timestamp(dates[origin_index]),
                target_date=pd.Timestamp(dates[origin_index + horizon]),
                last_price=last_price,
                realized_price=realized_price,
                predicted_mean=predicted_mean,
                predicted_median=predicted_median,
                lower=lower,
                upper=upper,
                in_band=in_band,
                direction_correct=direction_correct,
                abs_pct_error=abs(predicted_median - realized_price) / realized_price,
                baseline_abs_pct_error=abs(last_price - realized_price) / realized_price,
            )
        )

    abs_errors = np.array([r.abs_pct_error for r in records], dtype=float)
    baseline_errors = np.array([r.baseline_abs_pct_error for r in records], dtype=float)
    widths = np.array([(r.upper - r.lower) / r.last_price for r in records], dtype=float)
    return BacktestResult(
        symbol=symbol,
        model=model,
        horizon=horizon,
        confidence=float(confidence),
        n_sims=int(n_sims),
        seed=int(seed),
        step=step,
        max_windows=max_windows,
        n_windows=len(records),
        mape=float(np.mean(abs_errors)),
        median_ape=float(np.median(abs_errors)),
        baseline_mape=float(np.mean(baseline_errors)),
        directional_accuracy=float(np.mean([r.direction_correct for r in records])),
        interval_coverage=float(np.mean([r.in_band for r in records])),
        mean_interval_width=float(np.mean(widths)),
        records=tuple(records),
    )
