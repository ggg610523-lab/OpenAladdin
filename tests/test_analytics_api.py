from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openaladdin.api.app import app

client = TestClient(app)

RETURNS = [
    [0.01, 0.02],
    [-0.02, -0.01],
    [0.015, 0.005],
    [0.005, 0.01],
]


def test_covariance_endpoint_methods_and_validation():
    res = client.post("/api/v1/risk/covariance", json={"returns": RETURNS, "method": "sample"})
    assert res.status_code == 200
    body = res.json()
    assert body["method"] == "sample"
    assert body["n_periods"] == 4
    assert body["n_assets"] == 2
    cov = np.asarray(body["covariance"])
    assert cov.shape == (2, 2)
    assert cov[0, 1] == pytest.approx(cov[1, 0])
    assert cov[0, 0] > 0 and cov[1, 1] > 0
    assert body["volatilities"] == pytest.approx(np.sqrt(np.diag(cov)).tolist())

    ewma = client.post(
        "/api/v1/risk/covariance",
        json={"returns": RETURNS, "method": "ewma", "decay": 0.9},
    )
    assert ewma.status_code == 200
    ewma_cov = np.asarray(ewma.json()["covariance"])
    assert ewma_cov[0, 1] == pytest.approx(ewma_cov[1, 0])
    assert np.linalg.eigvalsh(ewma_cov).min() >= -1e-12

    shrink = client.post(
        "/api/v1/risk/covariance",
        json={"returns": RETURNS, "method": "shrinkage", "delta": 1.0},
    )
    assert shrink.status_code == 200
    shrink_cov = np.asarray(shrink.json()["covariance"])
    # delta=1 removes off-diagonal covariances while preserving variances.
    assert shrink_cov[0, 1] == pytest.approx(0.0, abs=1e-15)
    assert shrink_cov[0, 0] == pytest.approx(cov[0, 0])

    assert client.post("/api/v1/risk/covariance", json={"returns": [[1.0]], "method": "sample"}).status_code == 422
    assert (
        client.post(
            "/api/v1/risk/covariance",
            json={"returns": RETURNS, "method": "ewma", "decay": 1.0},
        ).status_code
        == 422
    )
    assert client.post("/api/v1/risk/covariance", json={"returns": [[0.1, 0.2]], "method": "sample"}).status_code == 422


def test_drawdown_endpoint_direct_and_weighted():
    expected = {
        "max_drawdown": 0.2,
        "avg_drawdown": 0.18,
        "max_drawdown_duration": 2,
        "current_drawdown": 0.16,
    }
    res = client.post("/api/v1/risk/drawdown", json={"returns": [0.1, -0.2, 0.05]})
    assert res.status_code == 200
    body = res.json()
    for key, value in expected.items():
        assert body[key] == pytest.approx(value)
    assert body["drawdown_series"] == pytest.approx([0.0, -0.2, -0.16])

    weighted = client.post(
        "/api/v1/risk/drawdown",
        json={
            "asset_returns": [[0.1, 0.0], [-0.2, 0.0], [0.05, 0.0]],
            "weights": [1.0, 0.0],
        },
    )
    assert weighted.status_code == 200
    for key, value in expected.items():
        assert weighted.json()[key] == pytest.approx(value)

    assert client.post("/api/v1/risk/drawdown", json={}).status_code == 422
    assert (
        client.post(
            "/api/v1/risk/drawdown",
            json={"asset_returns": [[0.1, 0.2]], "weights": [1.0]},
        ).status_code
        == 422
    )
    assert client.post("/api/v1/risk/drawdown", json={"returns": [-1.5, 0.1]}).status_code == 422


def test_stress_endpoint_scenarios_and_historical_replay():
    payload = {
        "weights": [0.5, 0.5],
        "portfolio_value": 1000.0,
        "scenarios": {"Crash": [-0.2, -0.1], "Rally": [0.1, 0.1]},
        "returns": [
            [-0.05, -0.02],
            [0.01, 0.03],
            [-0.08, -0.04],
            [0.02, 0.01],
        ],
        "replay_window": 2,
    }
    res = client.post("/api/v1/risk/stress", json=payload)
    assert res.status_code == 200
    results = {item["scenario"]: item for item in res.json()["results"]}
    assert results["Crash"]["portfolio_return"] == pytest.approx(-0.15)
    assert results["Crash"]["pnl"] == pytest.approx(-150.0)
    assert results["Crash"]["loss"] == pytest.approx(150.0)
    assert results["Rally"]["pnl"] == pytest.approx(100.0)
    assert results["Rally"]["loss"] == pytest.approx(-100.0)

    replay_names = [name for name in results if name.startswith("worst_2_period_window")]
    assert len(replay_names) == 1
    replay = results[replay_names[0]]
    assert replay["loss"] == pytest.approx(-replay["pnl"])
    assert replay["portfolio_return"] <= 0

    assert client.post("/api/v1/risk/stress", json={"weights": [1.0]}).status_code == 422
    assert (
        client.post(
            "/api/v1/risk/stress",
            json={"weights": [1.0, 1.0], "scenarios": {"Bad": [-0.1]}},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/risk/stress",
            json={"weights": [1.0, 1.0], "replay_window": 2},
        ).status_code
        == 422
    )


def test_performance_metrics_endpoint():
    returns = [0.02, -0.01, 0.015, 0.005]
    res = client.post(
        "/api/v1/performance/metrics",
        json={"returns": returns, "periods_per_year": 4, "risk_free_rate": 0.0},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["observations"] == 4
    assert body["periods_per_year"] == 4
    assert body["cumulative_return"] == pytest.approx(np.prod(1 + np.asarray(returns)) - 1.0)
    assert body["annualized_return"] == pytest.approx(body["cumulative_return"])
    assert body["annualized_volatility"] > 0
    assert np.isfinite(body["sharpe_ratio"])
    assert body["sortino_ratio"] is not None and body["sortino_ratio"] > 0
    assert body["max_drawdown"] == pytest.approx(0.01)
    assert body["benchmark"] is None

    benchmark = [0.01, -0.005, 0.01, 0.0]
    res = client.post(
        "/api/v1/performance/metrics",
        json={
            "returns": returns,
            "benchmark_returns": benchmark,
            "periods_per_year": 4,
            "risk_free_rate": 0.01,
        },
    )
    assert res.status_code == 200
    bench = res.json()["benchmark"]
    assert bench is not None
    assert bench["tracking_error"] >= 0
    assert np.isfinite(bench["information_ratio"])
    assert np.isfinite(bench["alpha"]) and np.isfinite(bench["beta"])
    assert 0.0 <= bench["r_squared"] <= 1.0

    # Identical benchmark: beta 1, zero alpha / tracking error.
    same = client.post(
        "/api/v1/performance/metrics",
        json={"returns": returns, "benchmark_returns": returns, "periods_per_year": 4},
    ).json()["benchmark"]
    assert same["beta"] == pytest.approx(1.0)
    assert same["alpha"] == pytest.approx(0.0, abs=1e-12)
    assert same["tracking_error"] == pytest.approx(0.0, abs=1e-12)
    assert same["information_ratio"] == pytest.approx(0.0)
    assert same["r_squared"] == pytest.approx(1.0)

    # No downside returns -> Sortino undefined -> null rather than non-JSON inf.
    no_loss = client.post(
        "/api/v1/performance/metrics",
        json={"returns": [0.01, 0.02, 0.03], "periods_per_year": 4},
    )
    assert no_loss.status_code == 200
    assert no_loss.json()["sortino_ratio"] is None

    assert (
        client.post(
            "/api/v1/performance/metrics",
            json={"returns": returns, "benchmark_returns": [0.01]},
        ).status_code
        == 422
    )
    assert client.post("/api/v1/performance/metrics", json={"returns": [0.1]}).status_code == 422


def test_new_analytics_routes_in_openapi():
    paths = client.get("/openapi.json").json()["paths"]
    for path in [
        "/api/v1/risk/covariance",
        "/api/v1/risk/drawdown",
        "/api/v1/risk/stress",
        "/api/v1/performance/metrics",
    ]:
        assert path in paths
