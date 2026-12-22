from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from openaladdin.api.app import app

client = TestClient(app)

POSITIONS = [
    {
        "symbol": "AAPL",
        "quantity": 100,
        "price": 190.0,
        "asset_class": "equity",
        "sector": "Technology",
        "currency": "USD",
    },
    {
        "symbol": "AGG",
        "quantity": 500,
        "price": 98.0,
        "asset_class": "fixed_income",
        "sector": "Rates",
        "currency": "USD",
    },
    {
        "symbol": "SAP",
        "quantity": 20,
        "price": 150.0,
        "asset_class": "equity",
        "sector": "Technology",
        "currency": "EUR",
    },
]


def test_portfolio_valuation_weights_and_exposures():
    payload = {"name": "Balanced Fund", "cash": 25_000.0, "positions": POSITIONS}
    res = client.post("/api/v1/portfolio/value", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["name"] == "Balanced Fund"
    assert body["cash"] == pytest.approx(25_000.0)
    assert body["positions_value"] == pytest.approx(100 * 190.0 + 500 * 98.0 + 20 * 150.0)
    assert body["nav"] == pytest.approx(body["positions_value"] + body["cash"])

    symbols = [p["symbol"] for p in body["positions"]]
    assert symbols == ["AAPL", "AGG", "SAP"]
    for position in body["positions"]:
        assert position["market_value"] == pytest.approx(position["quantity"] * position["price"])
        assert position["weight"] == pytest.approx(position["market_value"] / body["nav"])
        assert position["asset_class"] and position["sector"] and position["currency"]

    position_weights = sum(p["weight"] for p in body["positions"])
    assert position_weights + body["cash"] / body["nav"] == pytest.approx(1.0)
    assert sum(p["market_value"] for p in body["positions"]) == pytest.approx(body["positions_value"])

    exposures = {item["dimension"]: item for item in body["exposures"]}
    assert set(exposures) == {"asset_class", "sector", "currency"}
    asset_class = exposures["asset_class"]
    assert asset_class["values"] == pytest.approx(
        {"equity": 19_000.0 + 3_000.0, "fixed_income": 49_000.0, "Cash": 25_000.0}
    )
    assert sum(asset_class["values"].values()) == pytest.approx(body["nav"])
    assert sum(asset_class["weights"].values()) == pytest.approx(1.0)
    assert exposures["sector"]["values"]["Technology"] == pytest.approx(22_000.0)
    assert exposures["currency"]["values"]["EUR"] == pytest.approx(3_000.0)
    assert exposures["currency"]["values"]["USD"] == pytest.approx(68_000.0)


def test_portfolio_allows_short_positions_and_no_cash():
    payload = {
        "cash": 0.0,
        "positions": [
            {"symbol": "LONG", "quantity": 10, "price": 100.0},
            {"symbol": "SHORT", "quantity": -5, "price": 80.0},
        ],
    }
    res = client.post("/api/v1/portfolio/value", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["nav"] == pytest.approx(600.0)
    weights = {p["symbol"]: p["weight"] for p in body["positions"]}
    assert weights["LONG"] == pytest.approx(1000.0 / 600.0)
    assert weights["SHORT"] == pytest.approx(-400.0 / 600.0)
    assert sum(weights.values()) == pytest.approx(1.0)
    # Cash is omitted from exposure values when it is zero.
    asset_class = body["exposures"][0]
    assert "Cash" not in asset_class["values"]
    assert sum(asset_class["weights"].values()) == pytest.approx(1.0)


def test_portfolio_validation_errors():
    def post(payload):
        return client.post("/api/v1/portfolio/value", json=payload)

    assert post({"positions": []}).status_code == 422
    assert post({"positions": [{"symbol": "AAPL", "quantity": 1, "price": 0}]}).status_code == 422
    assert post({"positions": [{"symbol": "AAPL", "quantity": 1, "price": -5}]}).status_code == 422
    assert post({"positions": [{"symbol": "", "quantity": 1, "price": 10}]}).status_code == 422
    duplicate = {"positions": [{"symbol": "AAPL", "quantity": 1, "price": 10}, {"symbol": "AAPL", "quantity": 2, "price": 11}]}
    assert post(duplicate).status_code == 422
    zero_nav = {"cash": -1000.0, "positions": [{"symbol": "A", "quantity": 10, "price": 100.0}]}
    assert post(zero_nav).status_code == 422


def test_portfolio_route_in_openapi():
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/portfolio/value" in paths
    schema = client.get("/openapi.json").json()["components"]["schemas"]["PortfolioResponse"]
    assert {"nav", "positions", "exposures", "cash", "positions_value"} <= set(schema["properties"])


def test_portfolio_weights_are_finite():
    payload = {"positions": POSITIONS}
    body = client.post("/api/v1/portfolio/value", json=payload).json()
    assert math.isfinite(body["nav"])
    assert all(math.isfinite(p["weight"]) for p in body["positions"])
