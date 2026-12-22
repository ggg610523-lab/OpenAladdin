"""Hybrid Markov + HMM regime model ("Godfrey") for forward price scenarios.

The model combines:

1. A diagonal Gaussian HMM to infer hidden market regimes from return,
   volatility, momentum and optional volume/sentiment features.
2. A Markov chain on those regimes whose transition matrix is estimated with
   Dirichlet-smoothed expected counts from the HMM.
3. Bayesian updating of current regime probabilities (HMM posteriors), which
   serve as the initial distribution for forward Markov projections.
4. Seeded Monte Carlo simulation of regime paths and regime-conditional log
   returns to produce price bands.

Forecasts are probabilistic scenarios grounded in historical data, not
investment advice and not guarantees.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .chain import (
    DEFAULT_SMOOTHING,
    markov_state_probabilities,
    stationary_distribution,
    validate_smoothing,
)
from .features import MIN_OBSERVATIONS, build_features, clean_prices, validate_window
from .hmm import GaussianHMM, fit_gaussian_hmm, validate_n_states


@dataclass(frozen=True)
class GodfreyModel:
    """Fitted Godfrey regime model.

    ``return_mean`` / ``return_std`` are posterior-weighted means and standard
    deviations of one-step log returns in original units for each canonical
    regime (``bearish``, ..., ``high_volatility``).  ``current_probs`` is the
    final filtered/posterior state distribution from the HMM.
    """

    symbol: str | None
    n_states: int
    labels: tuple[str, ...]
    window: int
    smoothing: float
    seed: int
    hmm: GaussianHMM
    features: pd.DataFrame
    return_mean: np.ndarray
    return_std: np.ndarray
    current_probs: np.ndarray
    current_volatility: float
    last_price: float
    as_of: pd.Timestamp
    history: pd.Series


@dataclass(frozen=True)
class GodfreyForecast:
    """Probabilistic regime and price-path forecast from a Godfrey model."""

    symbol: str | None
    n_states: int
    labels: tuple[str, ...]
    window: int
    horizon: int
    confidence: float
    n_sims: int
    seed: int
    as_of: pd.Timestamp
    last_price: float
    current_probs: np.ndarray
    regime_probabilities: np.ndarray
    transition_matrix: np.ndarray
    stationary_distribution: np.ndarray
    expected_regime_returns: np.ndarray
    expected_regime_volatilities: np.ndarray
    mean: np.ndarray
    median: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    probability_up: float
    expected_price: float
    expected_return: float
    most_likely_regime: str
    most_likely_regime_end: str


def _regime_return_parameters(
    gamma: np.ndarray,
    log_returns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior-weighted per-regime mean/std of one-step log returns."""
    n_states = gamma.shape[1]
    overall_mean = float(np.mean(log_returns))
    overall_std = float(np.std(log_returns, ddof=1)) if log_returns.size > 1 else 0.0
    floor = max(1e-8, 0.05 * overall_std)
    means = np.empty(n_states, dtype=float)
    stds = np.empty(n_states, dtype=float)
    for k in range(n_states):
        weights = gamma[:, k]
        total = float(weights.sum())
        if total <= 1e-8:
            means[k] = overall_mean
            stds[k] = max(overall_std, floor)
            continue
        mu = float(np.sum(weights * log_returns) / total)
        var = float(np.sum(weights * (log_returns - mu) ** 2) / total)
        means[k] = mu
        stds[k] = max(np.sqrt(var), floor)
    return means, stds


def fit_godfrey(
    prices: pd.Series | Sequence[float],
    *,
    symbol: str | None = None,
    n_states: int = 4,
    window: int = 10,
    smoothing: float = DEFAULT_SMOOTHING,
    max_iter: int = 60,
    tol: float = 1e-5,
    seed: int = 42,
    volume: Sequence[float] | pd.Series | None = None,
    sentiment: Sequence[float] | pd.Series | None = None,
) -> GodfreyModel:
    """Fit the hybrid Markov/HMM regime model on a price history.

    Requires at least ``MIN_OBSERVATIONS`` (80) valid prices.  The HMM is fit to
    the feature rows that remain after the rolling ``window`` warm-up.
    """
    k = validate_n_states(n_states)
    win = validate_window(window)
    prior = validate_smoothing(smoothing)
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be a positive finite number")
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")

    history = clean_prices(prices, symbol=symbol, min_observations=MIN_OBSERVATIONS)
    features = build_features(
        history,
        window=win,
        volume=volume,
        sentiment=sentiment,
        min_observations=MIN_OBSERVATIONS,
    )
    hmm = fit_gaussian_hmm(
        features.to_numpy(dtype=float),
        n_states=k,
        feature_names=list(features.columns),
        max_iter=int(max_iter),
        tol=float(tol),
        smoothing=prior,
        seed=int(seed),
    )
    gamma = hmm.posteriors
    log_returns = pd.Series(
        np.diff(np.log(history.to_numpy(dtype=float))),
        index=pd.DatetimeIndex(history.index[1:]),
        dtype=float,
    ).reindex(features.index)
    if log_returns.isna().any():
        raise ValueError("failed to align log returns with feature rows")
    return_mean, return_std = _regime_return_parameters(
        gamma, log_returns.to_numpy(dtype=float)
    )
    current = np.asarray(hmm.posteriors[-1], dtype=float)
    current = current / float(current.sum())
    last_volatility = float(features["volatility"].iloc[-1])
    return GodfreyModel(
        symbol=symbol,
        n_states=k,
        labels=hmm.labels,
        window=win,
        smoothing=prior,
        seed=int(seed),
        hmm=hmm,
        features=features,
        return_mean=return_mean,
        return_std=return_std,
        current_probs=current,
        current_volatility=last_volatility,
        last_price=float(history.iloc[-1]),
        as_of=pd.Timestamp(history.index[-1]),
        history=history,
    )


def predict_godfrey(
    model: GodfreyModel,
    *,
    horizon: int = 10,
    n_sims: int = 2000,
    confidence: float = 0.9,
    seed: int | None = None,
) -> GodfreyForecast:
    """Project regime probabilities and simulate regime-conditional price paths.

    Future regime probabilities are analytic: row ``h`` equals
    ``current_probs @ P**h``.  Price paths sample a regime path from the Markov
    chain and then a Gaussian log return from the regime's historical emission
    return distribution; confidence bands are empirical quantiles.
    """
    if not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isinstance(n_sims, (int, np.integer)) or n_sims < 2:
        raise ValueError("n_sims must be an integer >= 2")
    if not np.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    resolved_seed = model.seed if seed is None else int(seed)
    steps = int(horizon)
    sims = int(n_sims)

    transition = model.hmm.transition_matrix
    regime_probs = markov_state_probabilities(transition, model.current_probs, steps)
    stationary = stationary_distribution(transition)

    rng = np.random.default_rng(resolved_seed)
    k = model.n_states
    cumulative = np.cumsum(transition, axis=1)
    cumulative[:, -1] = 1.0
    states = np.empty((sims, steps), dtype=int)
    prev = rng.choice(k, size=sims, p=model.current_probs)
    for step in range(steps):
        draws = rng.random(sims)
        nxt = np.sum(draws[:, None] > cumulative[prev], axis=1)
        nxt = np.minimum(nxt, k - 1)
        states[:, step] = nxt
        prev = nxt
    log_returns = model.return_mean[states] + model.return_std[states] * rng.standard_normal(
        (sims, steps)
    )
    paths = model.last_price * np.exp(np.cumsum(log_returns, axis=1))

    alpha = (1.0 - confidence) / 2.0
    lower_path, upper_path = np.quantile(paths, [alpha, 1.0 - alpha], axis=0)
    anchor = np.array([model.last_price], dtype=float)
    mean = np.concatenate([anchor, paths.mean(axis=0)])
    median = np.concatenate([anchor, np.median(paths, axis=0)])
    lower = np.concatenate([anchor, lower_path])
    upper = np.concatenate([anchor, upper_path])
    expected_price = float(mean[-1])
    probability_up = float(np.mean(paths[:, -1] > model.last_price))

    return GodfreyForecast(
        symbol=model.symbol,
        n_states=model.n_states,
        labels=model.labels,
        window=model.window,
        horizon=steps,
        confidence=float(confidence),
        n_sims=sims,
        seed=resolved_seed,
        as_of=model.as_of,
        last_price=model.last_price,
        current_probs=model.current_probs,
        regime_probabilities=regime_probs,
        transition_matrix=transition,
        stationary_distribution=stationary,
        expected_regime_returns=model.return_mean,
        expected_regime_volatilities=model.return_std,
        mean=mean,
        median=median,
        lower=lower,
        upper=upper,
        probability_up=probability_up,
        expected_price=expected_price,
        expected_return=float(expected_price / model.last_price - 1.0),
        most_likely_regime=model.labels[int(np.argmax(model.current_probs))],
        most_likely_regime_end=model.labels[int(np.argmax(regime_probs[-1]))],
    )


def godfrey_forecast(
    prices: pd.Series | Sequence[float],
    *,
    symbol: str | None = None,
    horizon: int = 10,
    n_states: int = 4,
    window: int = 10,
    smoothing: float = DEFAULT_SMOOTHING,
    max_iter: int = 60,
    tol: float = 1e-5,
    n_sims: int = 2000,
    confidence: float = 0.9,
    seed: int = 42,
    volume: Sequence[float] | pd.Series | None = None,
    sentiment: Sequence[float] | pd.Series | None = None,
) -> GodfreyForecast:
    """Convenience wrapper: fit Godfrey on ``prices`` and return a forecast."""
    model = fit_godfrey(
        prices,
        symbol=symbol,
        n_states=n_states,
        window=window,
        smoothing=smoothing,
        max_iter=max_iter,
        tol=tol,
        seed=seed,
        volume=volume,
        sentiment=sentiment,
    )
    return predict_godfrey(
        model,
        horizon=horizon,
        n_sims=n_sims,
        confidence=confidence,
        seed=seed,
    )
