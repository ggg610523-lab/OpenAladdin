"""Markov-chain primitives for the Godfrey regime engine.

The engine treats market regimes as states of a discrete-time, first-order
Markov chain with transition matrix ``P`` where
``P[i, j] = Pr(S_{t+1} = j | S_t = i)``.  Transition counts are smoothed with a
symmetric Dirichlet prior (add-``smoothing``), so the fitted matrix is the
posterior mean ``(N_ij + alpha) / (N_i + K * alpha)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DEFAULT_SMOOTHING = 0.5


def validate_smoothing(smoothing: float) -> float:
    """Return a validated Dirichlet prior strength (strictly positive)."""
    value = float(smoothing)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("smoothing must be a positive finite number")
    return value


def validate_transition_matrix(
    transition_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    tol: float = 1e-8,
) -> np.ndarray:
    """Validate a row-stochastic square matrix and return a float copy."""
    matrix = np.array(transition_matrix, dtype=float, copy=True)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("transition_matrix must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("transition_matrix must contain only finite values")
    if np.any(matrix < 0.0):
        raise ValueError("transition_matrix entries must be non-negative")
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=tol, rtol=0.0):
        raise ValueError("each row of transition_matrix must sum to 1")
    return matrix


def compute_transition_counts(
    states: Sequence[int] | np.ndarray,
    n_states: int,
) -> np.ndarray:
    """Count observed transitions ``i -> j`` in a sequence of state indices."""
    if not isinstance(n_states, (int, np.integer)) or n_states < 1:
        raise ValueError("n_states must be a positive integer")
    arr = np.asarray(states)
    if arr.ndim != 1 or arr.size < 1:
        raise ValueError("states must be a non-empty 1-D sequence")
    if not np.issubdtype(arr.dtype, np.number):
        raise ValueError("states must contain numeric state indices")
    if not np.all(np.isfinite(arr.astype(float))):
        raise ValueError("states must be finite")
    ints = arr.astype(int)
    if not np.array_equal(ints, arr):
        raise ValueError("states must contain integer indices")
    if np.any(ints < 0) or np.any(ints >= n_states):
        raise ValueError(f"states must be in the range 0..{n_states - 1}")
    counts = np.zeros((int(n_states), int(n_states)), dtype=float)
    if ints.size >= 2:
        np.add.at(counts, (ints[:-1], ints[1:]), 1.0)
    return counts


def estimate_transition_matrix(
    counts: Sequence[Sequence[float]] | np.ndarray,
    *,
    smoothing: float = DEFAULT_SMOOTHING,
) -> np.ndarray:
    """Estimate a row-stochastic transition matrix from transition counts.

    ``P_ij = (N_ij + alpha) / (sum_k N_ik + K * alpha)`` with Dirichlet prior
    strength ``alpha = smoothing``.  The prior keeps every row strictly
    positive, which gives the chain a unique stationary distribution.
    """
    alpha = validate_smoothing(smoothing)
    matrix = np.asarray(counts, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("counts must be a non-empty square matrix")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("counts must contain only finite values")
    if np.any(matrix < 0.0):
        raise ValueError("counts must be non-negative")
    n_states = matrix.shape[0]
    row_totals = matrix.sum(axis=1, keepdims=True)
    posterior = (matrix + alpha) / (row_totals + alpha * n_states)
    return posterior


def stationary_distribution(
    transition_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    tol: float = 1e-8,
) -> np.ndarray:
    """Solve ``pi = pi @ P`` with ``sum(pi) = 1``.

    Returns the unique stationary distribution or raises ``ValueError`` when
    the chain has multiple recurrent classes (singular system).  Chains with
    Dirichlet smoothing are irreducible and therefore always have one.
    """
    matrix = validate_transition_matrix(transition_matrix)
    n_states = matrix.shape[0]
    if n_states == 1:
        return np.array([1.0], dtype=float)

    system = matrix.T - np.eye(n_states)
    system[-1, :] = 1.0
    rhs = np.zeros(n_states, dtype=float)
    rhs[-1] = 1.0
    try:
        pi = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("transition_matrix has no unique stationary distribution") from exc
    if not np.all(np.isfinite(pi)):
        raise ValueError("stationary distribution is not finite")
    if np.any(pi < -tol):
        raise ValueError("transition_matrix has no valid stationary distribution")
    pi = np.clip(pi, 0.0, None)
    total = float(pi.sum())
    if total <= 0.0:
        raise ValueError("stationary distribution has zero total mass")
    pi = pi / total
    if not np.allclose(pi @ matrix, pi, atol=max(tol, 1e-7), rtol=0.0):
        raise ValueError("stationary distribution does not satisfy pi = pi @ P")
    return pi


def markov_state_probabilities(
    transition_matrix: Sequence[Sequence[float]] | np.ndarray,
    initial_distribution: Sequence[float] | np.ndarray | int,
    horizon: int,
) -> np.ndarray:
    """Return ``Pr(S_{t+h} = j)`` for ``h = 0..horizon``.

    ``initial_distribution`` may be a probability vector or an integer state
    index (converted to a one-hot vector).  Row ``h`` equals
    ``initial @ P**h``.  The returned array has shape
    ``(horizon + 1, n_states)``.
    """
    matrix = validate_transition_matrix(transition_matrix)
    if not isinstance(horizon, (int, np.integer)) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    n_states = matrix.shape[0]
    if isinstance(initial_distribution, (int, np.integer)):
        index = int(initial_distribution)
        if index < 0 or index >= n_states:
            raise ValueError(f"initial state must be in the range 0..{n_states - 1}")
        initial = np.zeros(n_states, dtype=float)
        initial[index] = 1.0
    else:
        initial = np.asarray(initial_distribution, dtype=float)
        if initial.shape != (n_states,):
            raise ValueError(f"initial_distribution must have shape ({n_states},)")
        if not np.all(np.isfinite(initial)):
            raise ValueError("initial_distribution must contain only finite values")
        if np.any(initial < 0.0):
            raise ValueError("initial_distribution probabilities must be non-negative")
        total = float(initial.sum())
        if total <= 0.0:
            raise ValueError("initial_distribution must have positive total mass")
        initial = initial / total

    path = np.zeros((int(horizon) + 1, n_states), dtype=float)
    path[0] = initial
    for step in range(1, int(horizon) + 1):
        nxt = path[step - 1] @ matrix
        nxt = np.clip(nxt, 0.0, None)
        total = float(nxt.sum())
        path[step] = nxt / total if total > 0.0 else nxt
    return path


def markov_log_likelihood(
    transition_counts: Sequence[Sequence[float]] | np.ndarray,
    transition_matrix: Sequence[Sequence[float]] | np.ndarray,
) -> float:
    """Log-likelihood ``sum_ij N_ij * log(P_ij)`` of observed transitions."""
    counts = np.asarray(transition_counts, dtype=float)
    matrix = validate_transition_matrix(transition_matrix)
    if counts.shape != matrix.shape:
        raise ValueError("transition_counts and transition_matrix must have the same shape")
    if not np.all(np.isfinite(counts)):
        raise ValueError("transition_counts must contain only finite values")
    if np.any(counts < 0.0):
        raise ValueError("transition_counts must be non-negative")
    mask = counts > 0.0
    if np.any(matrix[mask] <= 0.0):
        return float("-inf")
    return float(np.sum(counts[mask] * np.log(matrix[mask])))


def average_persistence(transition_matrix: Sequence[Sequence[float]] | np.ndarray) -> float:
    """Mean diagonal of the transition matrix (average probability of staying)."""
    matrix = validate_transition_matrix(transition_matrix)
    return float(np.mean(np.diag(matrix)))
