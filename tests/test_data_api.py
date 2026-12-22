from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from openaladdin.api.app import app, get_data_service
from openaladdin.data import (
    CSVSource,
    DataSourceError,
    DataSourceUnavailableError,
    MarketDataService,
    MarketDataSource,
)

client = TestClient(app)

CSV_BODY = (
    "Date,AAPL,MSFT\n"
    "2024-01-02,185.0,370.0\n"
    "2024-01-03,186.0,372.0\n"
    "2024-01-04,184.5,374.0\n"
)


@pytest.fixture
def csv_service(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text(CSV_BODY, encoding="utf-8")
    service = MarketDataService([CSVSource(path, name="csv")])
    app.dependency_overrides[get_data_service] = lambda: service
    try:
        yield service
    finally:
        app.dependency_overrides.clear()


class BrokenSource(MarketDataSource):
    name = "broken"
    description = "always fails"

    def __init__(self, error: Exception):
        self.error = error

    def fetch_prices(self, symbols, start=None, end=None, interval="1d"):
        raise self.error


def test_data_sources_endpoint_defaults():
    res = client.get("/api/v1/data/sources")
    assert res.status_code == 200
    names = [item["name"] for item in res.json()["sources"]]
    assert names == ["sample", "yfinance", "stooq", "fred", "frankfurter"]
    sample = res.json()["sources"][0]
    assert sample["available"] is True
    assert "synthetic" in sample["description"].lower()


def test_prices_endpoint_with_csv_source(csv_service):
    payload = {
        "source": "csv",
        "symbols": ["MSFT", "AAPL"],
        "start": "2024-01-03",
        "end": "2024-01-04",
    }
    res = client.post("/api/v1/data/prices", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "csv"
    assert body["symbols"] == ["MSFT", "AAPL"]
    assert body["dates"] == ["2024-01-03", "2024-01-04"]
    assert body["prices"]["AAPL"] == pytest.approx([186.0, 184.5])
    assert body["prices"]["MSFT"] == pytest.approx([372.0, 374.0])


def test_returns_endpoint_with_csv_source(csv_service):
    payload = {"source": "csv", "symbols": ["AAPL", "MSFT"]}
    res = client.post("/api/v1/data/returns", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["dates"] == ["2024-01-03", "2024-01-04"]
    assert body["returns"]["AAPL"] == pytest.approx([186.0 / 185.0 - 1.0, 184.5 / 186.0 - 1.0])
    assert body["returns"]["MSFT"] == pytest.approx([372.0 / 370.0 - 1.0, 374.0 / 372.0 - 1.0])


def test_data_endpoint_error_mapping(csv_service, tmp_path):
    # Unknown source
    res = client.post("/api/v1/data/prices", json={"source": "unknown", "symbols": ["AAPL"]})
    assert res.status_code == 422
    assert "unknown data source" in res.json()["detail"]

    # Missing symbol -> 404
    res = client.post("/api/v1/data/prices", json={"source": "csv", "symbols": ["GOOG"]})
    assert res.status_code == 404

    # Invalid date -> 422 (ValueError from engine)
    res = client.post(
        "/api/v1/data/prices",
        json={"source": "csv", "symbols": ["AAPL"], "start": "not-a-date"},
    )
    assert res.status_code == 422

    # Upstream failure -> 502
    app.dependency_overrides[get_data_service] = lambda: MarketDataService(
        [BrokenSource(DataSourceError("upstream down"))]
    )
    res = client.post("/api/v1/data/prices", json={"source": "broken", "symbols": ["AAPL"]})
    assert res.status_code == 502

    # Missing optional dependency -> 503
    app.dependency_overrides[get_data_service] = lambda: MarketDataService(
        [BrokenSource(DataSourceUnavailableError("yfinance not installed"))]
    )
    res = client.post("/api/v1/data/prices", json={"source": "broken", "symbols": ["AAPL"]})
    assert res.status_code == 503


def test_data_routes_in_openapi():
    paths = client.get("/openapi.json").json()["paths"]
    for path in ["/api/v1/data/sources", "/api/v1/data/prices", "/api/v1/data/returns"]:
        assert path in paths


def test_prices_endpoint_use_cache_toggle(tmp_path):
    calls = {"count": 0}

    class CountingCSVSource(CSVSource):
        def fetch_prices(self, symbols, start=None, end=None, interval="1d"):
            calls["count"] += 1
            return super().fetch_prices(symbols, start=start, end=end, interval=interval)

    path = tmp_path / "prices.csv"
    path.write_text(CSV_BODY, encoding="utf-8")
    service = MarketDataService([CountingCSVSource(path, name="csv")], cache_dir=tmp_path / "cache")
    app.dependency_overrides[get_data_service] = lambda: service
    payload = {
        "source": "csv",
        "symbols": ["AAPL", "MSFT"],
        "start": "2024-01-02",
        "end": "2024-01-04",
        "use_cache": True,
    }
    try:
        first = client.post("/api/v1/data/prices", json=payload)
        second = client.post("/api/v1/data/prices", json=payload)
        assert first.status_code == second.status_code == 200
        assert first.json() == second.json()
        assert calls["count"] == 1
        assert list((tmp_path / "cache").glob("prices_csv_*.csv"))
    finally:
        app.dependency_overrides.clear()
