from __future__ import annotations

import numpy as np
import pytest

from openaladdin import Portfolio, Position
from openaladdin.portfolio import CASH_SYMBOL


def make_portfolio() -> Portfolio:
    return Portfolio.from_positions(
        [
            Position("AAPL", quantity=100, price=200.0, asset_class="equity", sector="Technology"),
            Position("AGG", quantity=500, price=100.0, asset_class="fixed_income", sector="Rates"),
        ],
        name="Test",
        cash=50_000.0,
    )


def test_valuation_and_weights():
    pf = make_portfolio()
    assert pf.positions_value == 70_000.0
    assert pf.nav == 120_000.0
    assert pf.market_value == pf.nav
    np.testing.assert_allclose(pf.asset_values(), [20_000.0, 50_000.0])
    np.testing.assert_allclose(pf.asset_values(include_cash=True), [20_000.0, 50_000.0, 50_000.0])
    np.testing.assert_allclose(pf.weights(), np.array([20_000, 50_000]) / 120_000)
    np.testing.assert_allclose(pf.weights(include_cash=True), np.array([20_000, 50_000, 50_000]) / 120_000)
    assert pf.symbols(include_cash=True) == ["AAPL", "AGG", CASH_SYMBOL]
    assert pf.weights(include_cash=True).sum() == pytest.approx(1.0)


def test_exposures():
    pf = make_portfolio()
    assert pf.exposures("asset_class") == {"equity": 20_000.0, "fixed_income": 50_000.0, "Cash": 50_000.0}
    assert pf.exposures("sector") == {"Technology": 20_000.0, "Rates": 50_000.0, "Cash": 50_000.0}
    with pytest.raises(ValueError):
        pf.exposures("not_a_field")


def test_update_price_and_copy():
    pf = make_portfolio()
    pf.update_price("AAPL", 210.0)
    assert pf.positions["AAPL"].market_value == 21_000.0
    clone = pf.copy()
    clone.update_price("AAPL", 1.0)
    assert pf.positions["AAPL"].price == 210.0
    assert clone.positions["AAPL"].price == 1.0
    assert clone.nav < pf.nav


def test_short_position_and_validation():
    pf = Portfolio(cash=-1_000.0)
    pf.add_position(Position("SHORT", quantity=-10, price=50.0))
    assert pf.positions_value == -500.0
    assert pf.nav == -1_500.0
    with pytest.raises(ValueError):
        pf.add_position(Position("SHORT", quantity=1, price=1.0))
    with pytest.raises(ValueError):
        Position("BAD", quantity=1, price=0.0)
    with pytest.raises(ValueError):
        Position("BAD", quantity=float("nan"), price=1.0)
    with pytest.raises(ValueError):
        Position("", quantity=1, price=1.0)
    with pytest.raises(ValueError):
        Portfolio(name="zero").weights()


def test_to_dict():
    data = make_portfolio().to_dict()
    assert data["nav"] == 120_000.0
    assert len(data["positions"]) == 2
    assert data["positions"][0]["symbol"] == "AAPL"
