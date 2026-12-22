from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openaladdin.api.app import app, get_data_service
from openaladdin.data import CSVSource, DataSourceError, MarketDataService, MarketDataSource

client = TestClient(app)


def build_price_csv(tmp_path) -> str:
    dates = pd.bdate_range("2023-01-02", "2024-03-01")
    prices = 100.0 + np.linspace(0.0, 25.0, len(dates)) + 5.0 * np.sin(np.arange(len(dates)) / 10.0)
    frame = pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "TEST": np.round(prices, 4)})
    path = tmp_path / "forecast_prices.csv"
    frame.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def forecast_service(tmp_path):
    path = build_price_csv(tmp_path)
    service = MarketDataService([CSVSource(path, name="csv")])
    app.dependency_overrides[get_data_service] = lambda: service
    try:
        yield service
    finally:
        app.dependency_overrides.clear()


class BrokenSource(MarketDataSource):
    name = "broken"
    description = "fails"

    def fetch_prices(self, symbols, start=None, end=None, interval="1d"):
        raise DataSourceError("upstream unavailable")


def forecast_payload(**overrides):
    payload = {
        "symbol": "TEST",
        "source": "csv",
        "lookback_days": 365,
        "end": "2024-03-01",
        "horizon": 10,
        "model": "gbm",
        "confidence": 0.9,
        "n_sims": 500,
        "seed": 7,
    }
    payload.update(overrides)
    return payload


def test_forecast_endpoint_returns_projection(forecast_service):
    res = client.post("/api/v1/forecast/stock", json=forecast_payload())
    assert res.status_code == 200
    body = res.json()
    assert body["symbol"] == "TEST"
    assert body["source"] == "csv"
    assert body["model"] == "gbm"
    assert body["horizon"] == 10
    assert body["confidence"] == pytest.approx(0.9)
    assert body["last_price"] == pytest.approx(body["history_prices"][-1])
    assert body["as_of"] == "2024-03-01"
    assert body["history_dates"][-1] == body["as_of"]
    assert len(body["history_dates"]) == len(body["history_prices"]) == body["diagnostics"]["observations"]
    assert len(body["forecast_dates"]) == 11
    for key in ("forecast_mean", "forecast_median", "forecast_lower", "forecast_upper"):
        assert len(body[key]) == 11
        assert all(np.isfinite(v) and v > 0 for v in body[key])
        assert body[key][0] == pytest.approx(body["last_price"])
    assert body["forecast_dates"][0] == "2024-03-01"
    assert body["forecast_dates"][1] == "2024-03-04"  # next business day (Friday -> Monday)
    for lo, mid, hi in zip(
        body["forecast_lower"], body["forecast_median"], body["forecast_upper"], strict=True
    ):
        assert lo <= mid <= hi
    diag = body["diagnostics"]
    assert diag["expected_price"] == pytest.approx(body["forecast_mean"][-1])
    assert diag["lower_end"] == pytest.approx(body["forecast_lower"][-1])
    assert diag["upper_end"] == pytest.approx(body["forecast_upper"][-1])
    assert 0.0 <= diag["probability_up"] <= 1.0
    assert diag["annualized_volatility"] > 0
    assert diag["as_of"] == "2024-03-01"
    # Lookback of 365 calendar days from 2024-03-01 starts at 2023-03-02 -> roughly 262 business days.
    assert 250 <= diag["observations"] <= 265


@pytest.mark.parametrize("model", ["bootstrap", "ensemble"])
def test_forecast_endpoint_models(forecast_service, model):
    res = client.post(
        "/api/v1/forecast/stock",
        json=forecast_payload(model=model, n_sims=200, horizon=5),
    )
    assert res.status_code == 200
    body = res.json()
    assert body["model"] == model
    assert len(body["forecast_mean"]) == 6


def test_forecast_endpoint_is_reproducible(forecast_service):
    payload = forecast_payload(model="ensemble", n_sims=200)
    first = client.post("/api/v1/forecast/stock", json=payload)
    second = client.post("/api/v1/forecast/stock", json=payload)
    assert first.status_code == second.status_code == 200
    assert first.json()["forecast_median"] == second.json()["forecast_median"]
    assert first.json()["forecast_lower"] == second.json()["forecast_lower"]


def test_forecast_endpoint_error_mapping(forecast_service):
    # Insufficient history in the window -> ValueError -> 422
    res = client.post("/api/v1/forecast/stock", json=forecast_payload(end="2023-01-25"))
    assert res.status_code == 422
    assert "observations" in res.json()["detail"]

    # Missing symbol -> 404
    res = client.post("/api/v1/forecast/stock", json=forecast_payload(symbol="NOPE"))
    assert res.status_code == 404

    # Unknown source -> 422
    res = client.post("/api/v1/forecast/stock", json=forecast_payload(source="nope"))
    assert res.status_code == 422

    # Invalid model/horizon -> Pydantic 422
    res = client.post("/api/v1/forecast/stock", json=forecast_payload(model="prophet"))
    assert res.status_code == 422
    res = client.post("/api/v1/forecast/stock", json=forecast_payload(horizon=0))
    assert res.status_code == 422

    # Upstream failure -> 502
    app.dependency_overrides[get_data_service] = lambda: MarketDataService([BrokenSource()])
    res = client.post("/api/v1/forecast/stock", json=forecast_payload(source="broken"))
    assert res.status_code == 502


def test_forecast_route_in_openapi():
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/forecast/stock" in paths
    assert "/api/v1/forecast/backtest" in paths


def test_forecast_endpoint_works_with_offline_sample_source():
    res = client.post(
        "/api/v1/forecast/stock",
        json=forecast_payload(source="sample", symbol="AAPL", end="2025-06-30", n_sims=200),
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "sample"
    assert body["symbol"] == "AAPL"
    assert body["as_of"] == "2025-06-30"
    assert body["diagnostics"]["observations"] >= 200
    assert len(body["forecast_mean"]) == 11


def test_backtest_endpoint_returns_metrics(forecast_service):
    payload = forecast_payload(
        horizon=10,
        model="ensemble",
        n_sims=200,
        seed=5,
        step=10,
        max_windows=3,
        min_train_observations=60,
    )
    res = client.post("/api/v1/forecast/backtest", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["symbol"] == "TEST"
    assert body["source"] == "csv"
    assert body["model"] == "ensemble"
    assert body["horizon"] == 10
    assert body["confidence"] == pytest.approx(0.9)
    assert body["n_sims"] == 200
    assert body["step"] == 10
    assert body["max_windows"] == 3
    assert body["n_windows"] == len(body["records"]) == 3
    for key in (
        "mape",
        "median_ape",
        "baseline_mape",
        "directional_accuracy",
        "interval_coverage",
        "mean_interval_width",
    ):
        assert np.isfinite(body[key])
    assert body["mape"] >= 0
    assert body["baseline_mape"] >= 0
    assert 0 <= body["directional_accuracy"] <= 1
    assert 0 <= body["interval_coverage"] <= 1
    for record in body["records"]:
        assert record["origin_date"] < record["target_date"]
        assert record["lower"] <= record["predicted_median"] <= record["upper"]
        assert record["in_band"] == (
            record["lower"] <= record["realized_price"] <= record["upper"]
        )
        assert record["abs_pct_error"] >= 0
    # Reproducible with explicit seed.
    again = client.post("/api/v1/forecast/backtest", json=payload)
    assert again.status_code == 200
    assert again.json()["records"] == body["records"]


def test_backtest_endpoint_error_mapping(forecast_service):
    # Too few observations for horizon + minimum training window -> 422
    res = client.post(
        "/api/v1/forecast/backtest",
        json=forecast_payload(horizon=30, min_train_observations=2000),
    )
    assert res.status_code == 422
    # Pydantic validation on step / max_windows / min_train
    for override in ({"step": 0}, {"max_windows": 0}, {"min_train_observations": 10}):
        res = client.post("/api/v1/forecast/backtest", json=forecast_payload(**override))
        assert res.status_code == 422
    # Missing symbol -> 404
    res = client.post("/api/v1/forecast/backtest", json=forecast_payload(symbol="NOPE"))
    assert res.status_code == 404


def test_sample_source_backtest_endpoint():
    res = client.post(
        "/api/v1/forecast/backtest",
        json={
            "symbol": "MSFT",
            "source": "sample",
            "lookback_days": 365,
            "end": "2025-06-30",
            "horizon": 10,
            "model": "gbm",
            "confidence": 0.9,
            "n_sims": 150,
            "seed": 1,
            "step": 15,
            "max_windows": 4,
            "min_train_observations": 60,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "sample"
    assert body["n_windows"] == 4
    assert len(body["records"]) == 4
