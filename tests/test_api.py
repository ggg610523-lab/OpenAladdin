from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from openaladdin.api.app import app
from openaladdin.sample_data import synthetic_returns

client = TestClient(app)


def test_health_and_root():
    assert client.get("/health").json()["status"] == "ok"
    root = client.get("/", follow_redirects=False)
    assert root.status_code in (302, 307)
    assert root.headers["location"] == "/ui/"
    info = client.get("/api/v1/info").json()
    assert info["service"] == "openaladdin"


def test_risk_var_parametric():
    payload = {
        "weights": [1.0],
        "covariance": [[0.0004]],
        "confidence": 0.95,
        "portfolio_value": 1000.0,
        "method": "parametric",
    }
    res = client.post("/api/v1/risk/var", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["var"] == pytest.approx(32.897, abs=0.01)
    assert body["expected_shortfall"] > body["var"]
    assert body["volatility"] == pytest.approx(0.02)


def test_risk_var_historical_and_monte_carlo():
    returns = synthetic_returns(n_periods=300, n_assets=3, seed=5)
    payload = {
        "weights": [0.4, 0.4, 0.2],
        "returns": returns.to_numpy().tolist(),
        "confidence": 0.95,
        "portfolio_value": 100_000.0,
        "method": "historical",
    }
    res = client.post("/api/v1/risk/var", json=payload)
    assert res.status_code == 200
    hist = res.json()
    assert hist["expected_shortfall"] >= hist["var"]

    mc_payload = {**payload, "method": "monte_carlo", "n_sims": 20_000, "seed": 9}
    res_mc = client.post("/api/v1/risk/var", json=mc_payload)
    assert res_mc.status_code == 200
    assert res_mc.json()["expected_shortfall"] >= res_mc.json()["var"]
    # Same seed is reproducible.
    again = client.post("/api/v1/risk/var", json=mc_payload)
    assert again.json()["var"] == res_mc.json()["var"]


def test_risk_contributions_endpoint():
    payload = {"weights": [0.5, 0.5], "covariance": [[0.04, 0.0], [0.0, 0.01]]}
    res = client.post("/api/v1/risk/contributions", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert sum(body["component"]) == pytest.approx(body["volatility"])
    assert sum(body["percent"]) == pytest.approx(1.0)


def test_attribution_endpoint():
    payload = {
        "portfolio_weights": {"Tech": 0.6, "Bonds": 0.2, "Cash": 0.2},
        "benchmark_weights": {"Tech": 0.5, "Bonds": 0.35, "Cash": 0.15},
        "portfolio_returns": {"Tech": 0.08, "Bonds": 0.02, "Cash": 0.005},
        "benchmark_returns": {"Tech": 0.06, "Bonds": 0.025, "Cash": 0.004},
    }
    res = client.post("/api/v1/performance/attribution", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["total_effect"] == pytest.approx(body["active_return"])
    assert len(body["table"]) == 3
    assert set(body["table"][0]) >= {"segment", "allocation", "selection", "interaction", "total"}


def test_bond_endpoint():
    payload = {"face": 1000.0, "coupon_rate": 0.05, "ytm": 0.05, "maturity_years": 10.0, "frequency": 2}
    res = client.post("/api/v1/fixed-income/bond", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["price"] == pytest.approx(1000.0)
    assert body["modified_duration"] > 0
    assert body["convexity"] > 0
    assert body["dv01"] > 0


def test_optimization_endpoints():
    payload = {"mu": [0.10, 0.05], "cov": [[0.04, 0.0], [0.0, 0.01]], "risk_aversion": 2.0}
    res = client.post("/api/v1/optimization/mean-variance", json=payload)
    assert res.status_code == 200
    body = res.json()
    np.testing.assert_allclose(body["weights"], [0.7, 0.3], atol=1e-3)

    frontier_res = client.post("/api/v1/optimization/efficient-frontier", json={**payload, "n_points": 5})
    assert frontier_res.status_code == 200
    points = frontier_res.json()["points"]
    assert len(points) >= 2
    vols = [p["volatility"] for p in points]
    assert vols == sorted(vols)


def test_error_mapping():
    # Missing market input -> Pydantic 422
    res = client.post("/api/v1/risk/var", json={"weights": [1.0]})
    assert res.status_code == 422
    # Shape mismatch caught by engine -> ValueError mapped to 422
    res = client.post("/api/v1/risk/var", json={"weights": [1.0, 0.5], "covariance": [[0.04]]})
    assert res.status_code == 422
    assert "shape" in res.json()["detail"]
    # Invalid bond periods -> 422
    res = client.post(
        "/api/v1/fixed-income/bond",
        json={"face": 1000.0, "coupon_rate": 0.05, "ytm": 0.04, "maturity_years": 1.1, "frequency": 2},
    )
    assert res.status_code == 422


def test_openapi_schema_contains_routes():
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    for path in [
        "/health",
        "/api/v1/risk/var",
        "/api/v1/risk/contributions",
        "/api/v1/performance/attribution",
        "/api/v1/fixed-income/bond",
        "/api/v1/optimization/mean-variance",
        "/api/v1/optimization/efficient-frontier",
    ]:
        assert path in paths
