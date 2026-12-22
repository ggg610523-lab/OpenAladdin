"""Forward-looking price simulation models (statistical scenarios, not investment advice)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

MODELS = ("gbm", "bootstrap", "ensemble")
MIN_OBSERVATIONS = 30


@dataclass(frozen=True)
class ForecastResult:
    """Simulated future price distribution for a single asset.

    All projection arrays have length ``horizon + 1``. Index 0 is the last observed
    price (anchor); indices 1..horizon correspond to future business days.
    """

    symbol: str | None
    model: str
    horizon: int
    confidence: float
    n_sims: int
    seed: int
    periods_per_year: int
    as_of: pd.Timestamp
    history: pd.Series
    forecast_dates: pd.DatetimeIndex
    mean: np.ndarray
    median: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    annualized_return: float
    annualized_volatility: float
    probability_up: float
    expected_price: float
    expected_return: float
    last_price: float


def _clean_prices(prices: pd.Series | Sequence[float], symbol: str | None) -> pd.Series:
    if isinstance(prices, pd.Series):
        series = prices.copy()
        if not isinstance(series.index, pd.DatetimeIndex):
            dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(series))
            series.index = dates
        else:
            if series.index.tz is not None:
                series.index = series.index.tz_convert("UTC").tz_localize(None)
        series = series.apply(pd.to_numeric, errors="coerce")
        series = series[~series.index.duplicated(keep="last")].sort_index()
        series = series.dropna()
    else:
        values = np.asarray(prices, dtype=float)
        if values.ndim != 1:
            raise ValueError("prices must be a 1-D sequence or pandas Series")
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=values.size)
        series = pd.Series(values, index=dates, dtype=float).dropna()
    if series.empty:
        raise ValueError("price history is empty")
    arr = series.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("prices must contain only finite values")
    if np.any(arr <= 0):
        raise ValueError("prices must be strictly positive")
    if len(series) < MIN_OBSERVATIONS:
        raise ValueError(f"at least {MIN_OBSERVATIONS} price observations are required (got {len(series)})")
    if symbol is not None:
        series.name = symbol
    return series


def _simulate_gbm(
    last_price: float,
    mu: float,
    sigma: float,
    horizon: int,
    n_sims: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_sims, horizon))
    increments = mu + sigma * shocks
    return last_price * np.exp(np.cumsum(increments, axis=1))


def _simulate_bootstrap(
    last_price: float,
    log_returns: np.ndarray,
    horizon: int,
    n_sims: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, log_returns.size, size=(n_sims, horizon))
    increments = log_returns[indices]
    return last_price * np.exp(np.cumsum(increments, axis=1))


def forecast_prices(
    prices: pd.Series | Sequence[float],
    horizon: int = 30,
    model: str = "gbm",
    confidence: float = 0.9,
    n_sims: int = 2000,
    seed: int = 42,
    periods_per_year: int = 252,
    symbol: str | None = None,
) -> ForecastResult:
    """Simulate a future price distribution from historical prices.

    Models
    ------
    * ``gbm`` — geometric Brownian motion on daily log returns with estimated drift
      and volatility.
    * ``bootstrap`` — resample historical daily log returns with replacement.
    * ``ensemble`` — pool ``n_sims`` GBM paths and ``n_sims`` bootstrap paths.

    This is a statistical scenario generator based on historical returns; it is not
    a guarantee or investment advice.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose one of {list(MODELS)}")
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(n_sims, (int, np.integer)) or n_sims < 2:
        raise ValueError("n_sims must be an integer >= 2")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if not isinstance(periods_per_year, (int, np.integer)) or periods_per_year < 1:
        raise ValueError("periods_per_year must be a positive integer")

    history = _clean_prices(prices, symbol)
    values = history.to_numpy(dtype=float)
    horizon = int(horizon)
    n_sims = int(n_sims)
    log_returns = np.diff(np.log(values))
    mu = float(np.mean(log_returns))
    sigma = float(np.std(log_returns, ddof=1))
    last_price = float(values[-1])
    as_of = pd.Timestamp(history.index[-1])

    if model == "gbm":
        paths = _simulate_gbm(last_price, mu, sigma, horizon, n_sims, int(seed))
    elif model == "bootstrap":
        paths = _simulate_bootstrap(last_price, log_returns, horizon, n_sims, int(seed))
    else:
        gbm_paths = _simulate_gbm(last_price, mu, sigma, horizon, n_sims, int(seed))
        boot_paths = _simulate_bootstrap(last_price, log_returns, horizon, n_sims, int(seed) + 1)
        paths = np.vstack([gbm_paths, boot_paths])

    alpha = (1.0 - confidence) / 2.0
    lower_path, upper_path = np.quantile(paths, [alpha, 1.0 - alpha], axis=0)
    mean_path = paths.mean(axis=0)
    median_path = np.median(paths, axis=0)

    anchor = np.array([last_price], dtype=float)
    mean = np.concatenate([anchor, mean_path])
    median = np.concatenate([anchor, median_path])
    lower = np.concatenate([anchor, lower_path])
    upper = np.concatenate([anchor, upper_path])

    future_dates = pd.bdate_range(start=as_of + pd.tseries.offsets.BDay(1), periods=horizon)
    forecast_dates = pd.DatetimeIndex([as_of]).append(future_dates)

    probability_up = float(np.mean(paths[:, -1] > last_price))
    expected_price = float(mean[-1])
    return ForecastResult(
        symbol=symbol,
        model=model,
        horizon=horizon,
        confidence=float(confidence),
        n_sims=n_sims,
        seed=int(seed),
        periods_per_year=int(periods_per_year),
        as_of=as_of,
        history=history,
        forecast_dates=forecast_dates,
        mean=mean,
        median=median,
        lower=lower,
        upper=upper,
        annualized_return=float(np.exp(mu * periods_per_year) - 1.0),
        annualized_volatility=float(sigma * np.sqrt(periods_per_year)),
        probability_up=probability_up,
        expected_price=expected_price,
        expected_return=float(expected_price / last_price - 1.0),
        last_price=last_price,
    )
