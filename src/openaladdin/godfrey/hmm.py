"""Diagonal-covariance Gaussian Hidden Markov Model fitted with Baum–Welch EM.

The implementation is dependency-light (NumPy only) and works in log space for
numerical stability.  Each hidden state ``k`` emits a Gaussian feature vector
with diagonal covariance::

    z_t | S_t = k  ~  Normal(means[k], diag(variances[k]))

where features ``z_t`` are standardized using training-set mean and standard
deviation.  Transition probabilities are the Dirichlet-smoothed posterior mean
``(E[N_ij] + alpha) / (sum_j E[N_ij] + K * alpha)``.

States are re-ordered canonically after fitting so that labels are stable:

* 2 states: ``bearish``, ``bullish`` (sorted by mean return).
* 3 states: ``bearish``, ``bullish``, ``high_volatility``.
* 4 states: ``bearish``, ``sideways``, ``bullish``, ``high_volatility``.

For 3–4 states the state with the highest mean volatility emission is labelled
``high_volatility``; the remaining states are sorted by mean return emission.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view  # noqa: F401  (typing parity)
from scipy.special import logsumexp

from .chain import estimate_transition_matrix, validate_smoothing

SUPPORTED_STATES = (2, 3, 4)
MIN_HMM_OBSERVATIONS = 10


@dataclass(frozen=True)
class GaussianHMM:
    """Fitted diagonal-covariance Gaussian HMM in canonical regime order.

    ``means`` and ``variances`` are in standardized feature units; convert with
    ``means * feature_stds + feature_means`` and ``variances * feature_stds**2``
    for interpretation in original units.
    """

    n_states: int
    feature_names: tuple[str, ...]
    labels: tuple[str, ...]
    start_prob: np.ndarray
    transition_matrix: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    feature_means: np.ndarray
    feature_stds: np.ndarray
    log_likelihood: float
    n_iter: int
    converged: bool
    posteriors: np.ndarray
    viterbi_path: np.ndarray


def validate_n_states(n_states: int) -> int:
    if not isinstance(n_states, (int, np.integer)) or int(n_states) not in SUPPORTED_STATES:
        raise ValueError(f"n_states must be one of {list(SUPPORTED_STATES)}")
    return int(n_states)


def canonical_labels(n_states: int) -> tuple[str, ...]:
    """Return canonical regime labels for a supported number of states."""
    k = validate_n_states(n_states)
    if k == 2:
        return ("bearish", "bullish")
    if k == 3:
        return ("bearish", "bullish", "high_volatility")
    return ("bearish", "sideways", "bullish", "high_volatility")


def _canonical_order(
    means: np.ndarray,
    feature_names: Sequence[str],
) -> np.ndarray:
    """Permutation of raw states into canonical label order."""
    n_states = means.shape[0]
    names = list(feature_names)
    ret_idx = names.index("return") if "return" in names else 0
    vol_idx = names.index("volatility") if "volatility" in names else ret_idx
    return_rank = np.argsort(means[:, ret_idx], kind="mergesort")
    if n_states <= 2:
        return return_rank.astype(int)

    high_vol_state = int(np.argmax(means[:, vol_idx]))
    remaining = [int(i) for i in return_rank if int(i) != high_vol_state]
    return np.asarray([*remaining, high_vol_state], dtype=int)


def _emission_log_prob(z: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    """Log Gaussian emission probabilities, shape ``(T, K)``."""
    diff = z[:, None, :] - means[None, :, :]
    log_norm = -0.5 * np.sum(np.log(2.0 * np.pi * variances), axis=1)
    quad = -0.5 * np.sum((diff**2) / variances[None, :, :], axis=2)
    return np.asarray(log_norm[None, :] + quad, dtype=float)


def _forward_backward(
    log_emission: np.ndarray,
    start_prob: np.ndarray,
    transition_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Scaled forward–backward returning ``alpha, beta, B, scale, gamma, log_likelihood``.

    Emission rows are shifted by their maximum before exponentiation to avoid
    overflow; forward/backward vectors are normalized at every step (scaling
    cancels from posterior state and transition responsibilities).
    """
    n_obs, n_states = log_emission.shape
    row_scale = np.max(log_emission, axis=1)
    shifted = log_emission - row_scale[:, None]
    b_emit = np.exp(shifted)

    alpha = np.empty((n_obs, n_states), dtype=float)
    scale = np.empty(n_obs, dtype=float)
    alpha[0] = start_prob * b_emit[0]
    total = float(alpha[0].sum())
    if total <= 0.0:
        raise ValueError("HMM forward pass underflowed; check emission variances")
    scale[0] = total
    alpha[0] /= total
    for t in range(1, n_obs):
        predicted = (alpha[t - 1] @ transition_matrix) * b_emit[t]
        total = float(predicted.sum())
        if total <= 0.0:
            raise ValueError("HMM forward pass underflowed; check emission variances")
        scale[t] = total
        alpha[t] = predicted / total

    beta = np.ones((n_obs, n_states), dtype=float)
    for t in range(n_obs - 2, -1, -1):
        beta[t] = (transition_matrix @ (b_emit[t + 1] * beta[t + 1])) / scale[t + 1]

    gamma = alpha * beta
    row_totals = gamma.sum(axis=1, keepdims=True)
    gamma = np.divide(
        gamma,
        row_totals,
        out=np.full_like(gamma, 1.0 / n_states),
        where=row_totals > 0.0,
    )
    log_likelihood = float(np.sum(np.log(scale)) + np.sum(row_scale))
    return alpha, beta, b_emit, scale, gamma, log_likelihood


def _xi_sum(
    alpha: np.ndarray,
    beta: np.ndarray,
    b_emit: np.ndarray,
    scale: np.ndarray,
    transition_matrix: np.ndarray,
) -> np.ndarray:
    """Expected transition counts ``sum_t xi_t(i, j)`` from scaled quantities."""
    weighted = alpha[:-1, :, None] * transition_matrix[None, :, :]
    weighted = weighted * (b_emit[1:, :] * beta[1:, :])[:, None, :]
    weighted = weighted / scale[1:, None, None]
    return np.asarray(weighted.sum(axis=0), dtype=float)


def _viterbi_path(
    log_emission: np.ndarray,
    start_prob: np.ndarray,
    transition_matrix: np.ndarray,
) -> np.ndarray:
    n_obs, n_states = log_emission.shape
    log_pi = np.log(start_prob)
    log_a = np.log(transition_matrix)
    delta = np.empty((n_obs, n_states), dtype=float)
    back = np.zeros((n_obs, n_states), dtype=int)
    delta[0] = log_pi + log_emission[0]
    for t in range(1, n_obs):
        scores = delta[t - 1][:, None] + log_a
        back[t] = np.argmax(scores, axis=0)
        delta[t] = log_emission[t] + np.max(scores, axis=0)
    path = np.zeros(n_obs, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(n_obs - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def fit_gaussian_hmm(
    features: np.ndarray | Sequence[Sequence[float]],
    n_states: int = 4,
    *,
    feature_names: Sequence[str] | None = None,
    max_iter: int = 60,
    tol: float = 1e-5,
    smoothing: float = 0.5,
    seed: int = 42,
    min_variance: float = 1e-4,
) -> GaussianHMM:
    """Fit a diagonal Gaussian HMM with Baum–Welch EM.

    Parameters
    ----------
    features:
        Array of shape ``(n_observations, n_features)``.
    n_states:
        Number of hidden regimes (2, 3, or 4).
    feature_names:
        Optional names used only for canonical regime labelling (``return`` and
        ``volatility`` are recognized).  Defaults to the first three Godfrey
        feature names.
    max_iter, tol:
        EM iteration cap and absolute log-likelihood convergence tolerance.
    smoothing:
        Symmetric Dirichlet prior strength for transitions and start
        probabilities.
    seed:
        Seed for deterministic initialization jitter.
    min_variance:
        Floor for standardized emission variances.
    """
    k = validate_n_states(n_states)
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be a positive finite number")
    prior_strength = validate_smoothing(smoothing)
    if not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer")
    if not np.isfinite(min_variance) or min_variance <= 0.0:
        raise ValueError("min_variance must be a positive finite number")

    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[0] < MIN_HMM_OBSERVATIONS or x.shape[1] < 1:
        raise ValueError(
            f"features must be a 2-D array with at least {MIN_HMM_OBSERVATIONS} observations"
        )
    if not np.all(np.isfinite(x)):
        raise ValueError("features must contain only finite values")
    n_obs, n_features = x.shape
    if n_obs <= k:
        raise ValueError("features must contain more observations than states")

    if feature_names is None:
        default_names = ("return", "volatility", "momentum", "volume", "sentiment")
        if n_features <= len(default_names):
            names = default_names[:n_features]
        else:
            names = tuple(f"feature_{i}" for i in range(n_features))
    else:
        names = tuple(str(name) for name in feature_names)
        if len(names) != n_features:
            raise ValueError(f"feature_names must have length {n_features}")

    feature_means = x.mean(axis=0)
    feature_stds = x.std(axis=0, ddof=0)
    safe_stds = np.where(feature_stds > 1e-12, feature_stds, 1.0)
    z = (x - feature_means) / safe_stds

    # Deterministic initialization: split observations sorted on the volatility
    # feature (or return if volatility is absent) into K contiguous groups.
    sort_idx = names.index("volatility") if "volatility" in names else names.index("return") if "return" in names else 0
    sorted_rows = np.argsort(z[:, sort_idx], kind="mergesort")
    chunks = np.array_split(sorted_rows, k)
    rng = np.random.default_rng(int(seed))
    means = np.vstack([z[chunk].mean(axis=0) for chunk in chunks])
    means = means + rng.normal(0.0, 1e-3, size=means.shape)
    global_var = np.maximum(z.var(axis=0, ddof=0), 0.1)
    variances = np.tile(global_var, (k, 1))
    variances = np.maximum(variances, min_variance)
    transition_matrix = np.full((k, k), 0.2 / (k - 1), dtype=float)
    np.fill_diagonal(transition_matrix, 0.8)
    start_prob = np.full(k, 1.0 / k, dtype=float)

    log_likelihood = -np.inf
    previous_ll = -np.inf
    converged = False
    n_iter = 0
    for iteration in range(1, int(max_iter) + 1):
        n_iter = iteration
        log_b = _emission_log_prob(z, means, variances)
        fwd_alpha, fwd_beta, b_emit, scale, gamma, log_likelihood = _forward_backward(
            log_b, start_prob, transition_matrix
        )
        xi = _xi_sum(fwd_alpha, fwd_beta, b_emit, scale, transition_matrix)

        nk = gamma.sum(axis=0)
        if np.all(nk > 1e-8):
            new_means = (gamma.T @ z) / nk[:, None]
            diff = z[:, None, :] - new_means[None, :, :]
            new_variances = np.einsum("tk,tkd->kd", gamma, diff**2) / nk[:, None]
            means = new_means
            variances = np.maximum(new_variances, min_variance)
        transition_matrix = estimate_transition_matrix(xi, smoothing=prior_strength)
        start_prob = (gamma[0] + prior_strength) / (1.0 + prior_strength * k)

        if iteration > 1 and abs(log_likelihood - previous_ll) <= tol:
            converged = True
            break
        previous_ll = log_likelihood

    # Final E-step and decoding with the final parameters.
    log_b = _emission_log_prob(z, means, variances)
    _, _, _, _, gamma, log_likelihood = _forward_backward(
        log_b, start_prob, transition_matrix
    )
    path_raw = _viterbi_path(log_b, start_prob, transition_matrix)

    order = _canonical_order(means, names)
    inverse = np.empty(k, dtype=int)
    inverse[order] = np.arange(k)
    labels = canonical_labels(k)
    if k == 3:
        labels = ("bearish", "bullish", "high_volatility")
    elif k == 4:
        labels = ("bearish", "sideways", "bullish", "high_volatility")

    return GaussianHMM(
        n_states=k,
        feature_names=names,
        labels=labels,
        start_prob=start_prob[order] / start_prob[order].sum(),
        transition_matrix=transition_matrix[np.ix_(order, order)],
        means=means[order],
        variances=variances[order],
        feature_means=feature_means,
        feature_stds=safe_stds,
        log_likelihood=float(log_likelihood),
        n_iter=int(n_iter),
        converged=bool(converged),
        posteriors=gamma[:, order],
        viterbi_path=inverse[path_raw],
    )


def hmm_state_posteriors(hmm: GaussianHMM, features: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Posterior state probabilities ``Pr(S_t = k | z_{1:t})`` for new observations."""
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != hmm.means.shape[1] or x.shape[0] < 1:
        raise ValueError(f"features must have shape (n_observations, {hmm.means.shape[1]})")
    if not np.all(np.isfinite(x)):
        raise ValueError("features must contain only finite values")
    z = (x - hmm.feature_means) / hmm.feature_stds
    log_b = _emission_log_prob(z, hmm.means, hmm.variances)
    _, _, _, _, gamma, _ = _forward_backward(log_b, hmm.start_prob, hmm.transition_matrix)
    return gamma
