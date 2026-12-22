"""Brinson–Fachler performance attribution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class AttributionResult:
    """Segment-level Brinson–Fachler attribution.

    Effects (per segment ``i`` with portfolio weight ``wp``, benchmark weight ``wb``,
    portfolio return ``rp``, benchmark return ``rb``, and total benchmark return ``Rb``):

    * allocation  = ``(wp - wb) * (rb - Rb)``
    * selection   = ``wb * (rp - rb)``
    * interaction = ``(wp - wb) * (rp - rb)``

    The three effects sum exactly to the active return ``Rp - Rb``.
    """

    table: pd.DataFrame
    total_allocation: float
    total_selection: float
    total_interaction: float
    total_effect: float
    portfolio_return: float
    benchmark_return: float
    active_return: float


def _validate_weights(weights: Mapping[str, float], name: str) -> dict[str, float]:
    if not weights:
        raise ValueError(f"{name} must not be empty")
    out: dict[str, float] = {}
    for key, value in weights.items():
        if not np.isfinite(value):
            raise ValueError(f"{name}[{key!r}] is not finite")
        out[str(key)] = float(value)
    total = sum(out.values())
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(f"{name} must sum to 1.0 (got {total})")
    return out


def _validate_returns(returns: Mapping[str, float], name: str) -> dict[str, float]:
    if not returns:
        raise ValueError(f"{name} must not be empty")
    out: dict[str, float] = {}
    for key, value in returns.items():
        if not np.isfinite(value):
            raise ValueError(f"{name}[{key!r}] is not finite")
        out[str(key)] = float(value)
    return out


def brinson_fachler(
    portfolio_weights: Mapping[str, float],
    benchmark_weights: Mapping[str, float],
    portfolio_returns: Mapping[str, float],
    benchmark_returns: Mapping[str, float],
) -> AttributionResult:
    """Compute single-period Brinson–Fachler attribution across segments.

    Segments present in only one weight mapping default to a weight of 0.0 on the
    missing side; a missing return for a zero-weight segment defaults to 0.0, while a
    missing return for a positive-weight segment raises ``ValueError``.
    """
    pw = _validate_weights(portfolio_weights, "portfolio_weights")
    bw = _validate_weights(benchmark_weights, "benchmark_weights")
    pr = _validate_returns(portfolio_returns, "portfolio_returns")
    br = _validate_returns(benchmark_returns, "benchmark_returns")

    segments = sorted(set(pw) | set(bw) | set(pr) | set(br))
    rows = []
    benchmark_total = sum(bw.get(s, 0.0) * br.get(s, 0.0) for s in segments)
    portfolio_total = sum(pw.get(s, 0.0) * pr.get(s, 0.0) for s in segments)

    for seg in segments:
        w_p = pw.get(seg, 0.0)
        w_b = bw.get(seg, 0.0)
        if seg not in pr:
            if w_p != 0.0:
                raise ValueError(f"missing portfolio return for segment {seg!r}")
            r_p = 0.0
        else:
            r_p = pr[seg]
        if seg not in br:
            if w_b != 0.0:
                raise ValueError(f"missing benchmark return for segment {seg!r}")
            r_b = 0.0
        else:
            r_b = br[seg]
        allocation = (w_p - w_b) * (r_b - benchmark_total)
        selection = w_b * (r_p - r_b)
        interaction = (w_p - w_b) * (r_p - r_b)
        rows.append(
            {
                "segment": seg,
                "portfolio_weight": w_p,
                "benchmark_weight": w_b,
                "portfolio_return": r_p,
                "benchmark_return": r_b,
                "allocation": allocation,
                "selection": selection,
                "interaction": interaction,
                "total": allocation + selection + interaction,
            }
        )

    table = pd.DataFrame(rows).set_index("segment")
    total_allocation = float(table["allocation"].sum())
    total_selection = float(table["selection"].sum())
    total_interaction = float(table["interaction"].sum())
    total_effect = total_allocation + total_selection + total_interaction
    return AttributionResult(
        table=table,
        total_allocation=total_allocation,
        total_selection=total_selection,
        total_interaction=total_interaction,
        total_effect=total_effect,
        portfolio_return=float(portfolio_total),
        benchmark_return=float(benchmark_total),
        active_return=float(portfolio_total - benchmark_total),
    )
