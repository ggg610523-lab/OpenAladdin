"""Portfolio and position domain model."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

CASH_SYMBOL = "CASH"


def _require_finite(name: str, value: float) -> None:
    if not isinstance(value, (int, float, np.floating, np.integer)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")


@dataclass
class Position:
    """A single holding valued at quantity * price.

    Short positions are allowed via negative ``quantity``. ``price`` must be positive.
    """

    symbol: str
    quantity: float
    price: float
    asset_class: str = "equity"
    sector: str = "Unclassified"
    currency: str = "USD"

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        _require_finite("quantity", self.quantity)
        _require_finite("price", self.price)
        if self.price <= 0:
            raise ValueError("price must be strictly positive")
        self.quantity = float(self.quantity)
        self.price = float(self.price)

    @property
    def market_value(self) -> float:
        """Signed market value in portfolio currency."""
        return self.quantity * self.price


class Portfolio:
    """A collection of positions plus a cash balance.

    Valuation: ``NAV = sum(quantity_i * price_i) + cash``.
    Weights are signed fractions of NAV.
    """

    def __init__(self, name: str = "Portfolio", cash: float = 0.0) -> None:
        _require_finite("cash", cash)
        self.name = name
        self.cash = float(cash)
        self.positions: dict[str, Position] = {}

    # ------------------------------------------------------------------ mutate
    def add_position(self, position: Position) -> Portfolio:
        """Add a position. Raises if a position with the same symbol exists."""
        if position.symbol in self.positions:
            raise ValueError(f"position already exists for symbol {position.symbol!r}")
        self.positions[position.symbol] = position
        return self

    def update_price(self, symbol: str, price: float) -> Portfolio:
        """Mark a position to a new price."""
        if symbol not in self.positions:
            raise ValueError(f"unknown symbol {symbol!r}")
        pos = self.positions[symbol]
        _require_finite("price", price)
        if price <= 0:
            raise ValueError("price must be strictly positive")
        pos.price = float(price)
        return self

    # ------------------------------------------------------------------ queries
    def symbols(self, include_cash: bool = False) -> list[str]:
        """Ordered asset symbols; optionally append the synthetic CASH asset."""
        out = list(self.positions.keys())
        if include_cash:
            out.append(CASH_SYMBOL)
        return out

    @property
    def positions_value(self) -> float:
        return float(sum(p.market_value for p in self.positions.values()))

    @property
    def nav(self) -> float:
        """Net asset value = positions market value + cash."""
        return self.positions_value + self.cash

    @property
    def market_value(self) -> float:
        """Alias of :attr:`nav`."""
        return self.nav

    def asset_values(self, include_cash: bool = False) -> np.ndarray:
        """Market value per asset in :meth:`symbols` order."""
        values = [p.market_value for p in self.positions.values()]
        if include_cash:
            values.append(self.cash)
        return np.asarray(values, dtype=float)

    def weights(self, include_cash: bool = False) -> np.ndarray:
        """Signed portfolio weights summing to 1 (requires non-zero NAV)."""
        if self.nav == 0:
            raise ValueError("cannot compute weights for a portfolio with zero NAV")
        return self.asset_values(include_cash=include_cash) / self.nav

    def exposures(self, by: str = "asset_class") -> dict[str, float]:
        """Aggregate signed market values by position attribute (e.g. asset_class, sector)."""
        if by not in {"asset_class", "sector", "currency"}:
            raise ValueError("by must be one of 'asset_class', 'sector', 'currency'")
        totals: dict[str, float] = {}
        for pos in self.positions.values():
            key = getattr(pos, by)
            totals[key] = totals.get(key, 0.0) + pos.market_value
        if self.cash != 0.0:
            totals["Cash"] = totals.get("Cash", 0.0) + self.cash
        return totals

    def copy(self) -> Portfolio:
        clone = Portfolio(name=self.name, cash=self.cash)
        for symbol, pos in self.positions.items():
            clone.positions[symbol] = Position(
                symbol=pos.symbol,
                quantity=pos.quantity,
                price=pos.price,
                asset_class=pos.asset_class,
                sector=pos.sector,
                currency=pos.currency,
            )
        return clone

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "cash": self.cash,
            "nav": self.nav,
            "positions": [
                {
                    "symbol": p.symbol,
                    "quantity": p.quantity,
                    "price": p.price,
                    "market_value": p.market_value,
                    "asset_class": p.asset_class,
                    "sector": p.sector,
                    "currency": p.currency,
                }
                for p in self.positions.values()
            ],
        }

    @classmethod
    def from_positions(cls, positions: Iterable[Position], name: str = "Portfolio", cash: float = 0.0) -> Portfolio:
        pf = cls(name=name, cash=cash)
        for pos in positions:
            pf.add_position(pos)
        return pf
