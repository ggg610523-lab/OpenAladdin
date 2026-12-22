from __future__ import annotations

import numpy as np
import pytest

from openaladdin.fixed_income import (
    bond_analytics,
    bond_cash_flows,
    bond_price,
    bond_yield,
    convexity,
    dv01,
    macaulay_duration,
    modified_duration,
)


def test_par_bond_prices_at_face():
    price = bond_price(face=1000.0, coupon_rate=0.05, ytm=0.05, maturity_years=10.0, frequency=2)
    assert price == pytest.approx(1000.0)


def test_zero_coupon_closed_form():
    face, ytm, maturity = 1000.0, 0.05, 5.0
    price = bond_price(face, 0.0, ytm, maturity, frequency=1)
    assert price == pytest.approx(face / (1 + ytm) ** maturity)
    assert macaulay_duration(face, 0.0, ytm, maturity, frequency=1) == pytest.approx(5.0)
    assert modified_duration(face, 0.0, ytm, maturity, frequency=1) == pytest.approx(5.0 / 1.05)
    assert convexity(face, 0.0, ytm, maturity, frequency=1) == pytest.approx(5 * 6 / 1.05**2)


def test_yield_roundtrip():
    for ytm in (-0.01, 0.0, 0.037, 0.12):
        price = bond_price(1000.0, 0.04, ytm, 7.5, frequency=2)
        solved = bond_yield(price, 1000.0, 0.04, 7.5, frequency=2)
        assert solved == pytest.approx(ytm, abs=1e-7)


def test_duration_matches_finite_difference():
    kwargs = dict(face=1000.0, coupon_rate=0.05, ytm=0.045, maturity_years=10.0, frequency=2)
    h = 1e-5
    p_up = bond_price(**{**kwargs, "ytm": kwargs["ytm"] + h})
    p_down = bond_price(**{**kwargs, "ytm": kwargs["ytm"] - h})
    p0 = bond_price(**kwargs)
    numeric_mod = -(p_up - p_down) / (2 * h) / p0
    analytic_mod = modified_duration(**kwargs)
    assert numeric_mod == pytest.approx(analytic_mod, rel=1e-5)
    assert macaulay_duration(**kwargs) == pytest.approx(analytic_mod * (1 + kwargs["ytm"] / 2))


def test_convexity_matches_finite_difference():
    kwargs = dict(face=1000.0, coupon_rate=0.05, ytm=0.045, maturity_years=10.0, frequency=2)
    h = 1e-4
    p_up = bond_price(**{**kwargs, "ytm": kwargs["ytm"] + h})
    p_mid = bond_price(**kwargs)
    p_down = bond_price(**{**kwargs, "ytm": kwargs["ytm"] - h})
    numeric_convexity = (p_up - 2 * p_mid + p_down) / (h**2 * p_mid)
    assert numeric_convexity == pytest.approx(convexity(**kwargs), rel=1e-3)


def test_dv01_matches_one_basis_point_move():
    kwargs = dict(face=1000.0, coupon_rate=0.05, ytm=0.045, maturity_years=10.0, frequency=2)
    p0 = bond_price(**kwargs)
    p_down = bond_price(**{**kwargs, "ytm": kwargs["ytm"] - 1e-4})
    assert p_down - p0 == pytest.approx(dv01(**kwargs), rel=1e-3)
    analytics = bond_analytics(**kwargs)
    assert analytics.price == pytest.approx(p0)
    assert analytics.dv01 == pytest.approx(analytics.price * analytics.modified_duration * 1e-4)


def test_cash_flows_and_validation():
    years, flows = bond_cash_flows(1000.0, 0.06, 2.0, frequency=2)
    np.testing.assert_allclose(years, [0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(flows, [30.0, 30.0, 30.0, 1030.0])
    with pytest.raises(ValueError):
        bond_price(1000.0, 0.05, 0.04, 10.1, frequency=2)  # not whole periods
    with pytest.raises(ValueError):
        bond_price(1000.0, 0.05, 0.04, 10.0, frequency=0)
    with pytest.raises(ValueError):
        bond_price(1000.0, 0.05, -2.0, 10.0, frequency=1)  # ytm/freq <= -1
    with pytest.raises(ValueError):
        bond_yield(-10.0, 1000.0, 0.05, 10.0)
