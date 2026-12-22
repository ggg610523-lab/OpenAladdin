"""Fixed-income bond analytics.

Conventions: periodic coupon payments at ``frequency`` per year, face value repaid at
maturity, yield quoted as an annual nominal rate compounded ``frequency`` times/year.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _periods(maturity_years: float, frequency: int) -> int:
    if not isinstance(frequency, (int, np.integer)) or frequency < 1:
        raise ValueError("frequency must be a positive integer")
    if not np.isfinite(maturity_years) or maturity_years <= 0:
        raise ValueError("maturity_years must be strictly positive")
    periods_float = maturity_years * frequency
    periods = int(round(periods_float))
    if periods < 1:
        raise ValueError("bond must have at least one coupon period until maturity")
    if not np.isclose(periods_float, periods, atol=1e-9):
        raise ValueError("maturity_years * frequency must be a whole number of periods")
    return periods


def _validate_common(face: float, coupon_rate: float, frequency: int) -> None:
    if not np.isfinite(face) or face <= 0:
        raise ValueError("face must be strictly positive")
    if not np.isfinite(coupon_rate) or coupon_rate < 0:
        raise ValueError("coupon_rate must be non-negative and finite")
    if not isinstance(frequency, (int, np.integer)) or frequency < 1:
        raise ValueError("frequency must be a positive integer")


def bond_cash_flows(
    face: float,
    coupon_rate: float,
    maturity_years: float,
    frequency: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(years, cash_flows)`` arrays for a bullet bond."""
    _validate_common(face, coupon_rate, frequency)
    n = _periods(maturity_years, frequency)
    years = np.arange(1, n + 1) / frequency
    coupon = face * coupon_rate / frequency
    cash_flows = np.full(n, coupon, dtype=float)
    cash_flows[-1] += face
    return years, cash_flows


def bond_price(
    face: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
) -> float:
    """Discount cash flows at ``ytm``: ``P = Σ CF_t / (1 + y/f)^(f t)``."""
    if not np.isfinite(ytm):
        raise ValueError("ytm must be finite")
    _validate_common(face, coupon_rate, frequency)
    years, cf = bond_cash_flows(face, coupon_rate, maturity_years, frequency)
    y = ytm / frequency
    if y <= -1.0:
        raise ValueError("ytm/frequency must be greater than -1")
    return float(np.sum(cf / (1.0 + y) ** (years * frequency)))


def bond_yield(
    price: float,
    face: float,
    coupon_rate: float,
    maturity_years: float,
    frequency: int = 2,
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Solve for yield to maturity given a price using bracketed bisection."""
    if not np.isfinite(price) or price <= 0:
        raise ValueError("price must be strictly positive")
    _validate_common(face, coupon_rate, frequency)
    _periods(maturity_years, frequency)

    def f(y: float) -> float:
        return bond_price(face, coupon_rate, y, maturity_years, frequency) - price

    lo = -frequency + 1e-6
    hi = 10.0
    f_lo = f(lo)
    f_hi = f(hi)
    if f_lo * f_hi > 0:
        raise ValueError("could not bracket a yield for the given price")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        f_mid = f(mid)
        if abs(f_mid) < tol or (hi - lo) < tol:
            return float(mid)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return float(0.5 * (lo + hi))


def macaulay_duration(
    face: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
) -> float:
    """Present-value-weighted average time to cash flows, in years."""
    years, cf = bond_cash_flows(face, coupon_rate, maturity_years, frequency)
    y = ytm / frequency
    if y <= -1.0:
        raise ValueError("ytm/frequency must be greater than -1")
    pv = cf / (1.0 + y) ** (years * frequency)
    price = pv.sum()
    if price <= 0:
        raise ValueError("bond price must be positive")
    return float(np.sum(years * pv) / price)


def modified_duration(
    face: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
) -> float:
    """Modified duration: ``-dP/dy / P = Macaulay / (1 + ytm/frequency)``."""
    return macaulay_duration(face, coupon_rate, ytm, maturity_years, frequency) / (
        1.0 + ytm / frequency
    )


def convexity(
    face: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
) -> float:
    """Convexity: ``d²P/dy² / P`` in years²."""
    years, cf = bond_cash_flows(face, coupon_rate, maturity_years, frequency)
    y = ytm / frequency
    if y <= -1.0:
        raise ValueError("ytm/frequency must be greater than -1")
    pv = cf / (1.0 + y) ** (years * frequency)
    price = pv.sum()
    if price <= 0:
        raise ValueError("bond price must be positive")
    period_weights = years * frequency
    weighted = (
        np.sum(pv * period_weights * (period_weights + 1.0)) / (1.0 + y) ** 2 / frequency**2
    )
    return float(weighted / price)


def dv01(
    face: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
) -> float:
    """Dollar value of one basis point: ``price * modified_duration * 0.0001``."""
    price = bond_price(face, coupon_rate, ytm, maturity_years, frequency)
    mod = modified_duration(face, coupon_rate, ytm, maturity_years, frequency)
    return float(price * mod * 1e-4)


@dataclass(frozen=True)
class BondAnalytics:
    """Bundle of standard bond analytics."""

    price: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def bond_analytics(
    face: float,
    coupon_rate: float,
    ytm: float,
    maturity_years: float,
    frequency: int = 2,
) -> BondAnalytics:
    """Compute price, durations, convexity, and DV01 for a bullet bond."""
    return BondAnalytics(
        price=bond_price(face, coupon_rate, ytm, maturity_years, frequency),
        ytm=float(ytm),
        macaulay_duration=macaulay_duration(face, coupon_rate, ytm, maturity_years, frequency),
        modified_duration=modified_duration(face, coupon_rate, ytm, maturity_years, frequency),
        convexity=convexity(face, coupon_rate, ytm, maturity_years, frequency),
        dv01=dv01(face, coupon_rate, ytm, maturity_years, frequency),
    )
