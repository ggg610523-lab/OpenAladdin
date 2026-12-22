from __future__ import annotations

from fastapi.testclient import TestClient

from openaladdin.api.app import app

client = TestClient(app)

TABS = ["forecast", "risk", "stress", "attribution", "performance", "bonds", "optimizer", "portfolio"]


def test_root_redirects_to_ui():
    res = client.get("/", follow_redirects=False)
    assert res.status_code in (302, 307)
    assert res.headers["location"] == "/ui/"


def test_api_info_endpoint():
    body = client.get("/api/v1/info").json()
    assert body["service"] == "openaladdin"
    assert body["ui"] == "/ui/"
    assert body["docs"] == "/docs"


def test_ui_index_is_served():
    res = client.get("/ui/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "Future Prediction" in html
    assert "Run prediction" in html
    assert "./app.js" in html
    assert "./styles.css" in html
    for tab in TABS:
        assert f'data-tab="{tab}"' in html
        assert f'id="tab-{tab}"' in html


def test_ui_forecast_features_markup():
    html = client.get("/ui/").text
    # Offline demo mode, export buttons, projection table, and backtest card.
    assert 'id="forecast-demo"' in html
    assert 'id="forecast-download-csv"' in html
    assert 'id="forecast-download-png"' in html
    assert 'id="forecast-table"' in html
    assert 'id="backtest-submit"' in html
    assert 'id="backtest-results"' in html
    assert 'id="backtest-table"' in html
    assert 'id="forecast-source"' in html
    assert 'value="sample"' in html
    # Stress, performance, optimizer frontier, and portfolio panels.
    for element_id in [
        "stress-contributions",
        "stress-metrics",
        "stress-table",
        "performance-metrics",
        "optimizer-metrics",
        "frontier-chart",
        "portfolio-form",
        "portfolio-metrics",
        "portfolio-exposures",
        "portfolio-table",
    ]:
        assert f'id="{element_id}"' in html


def test_ui_assets_are_served():
    js = client.get("/ui/app.js")
    assert js.status_code == 200
    for endpoint in [
        "/api/v1/forecast/stock",
        "/api/v1/forecast/backtest",
        "/api/v1/data/sources",
        "/api/v1/risk/var",
        "/api/v1/risk/contributions",
        "/api/v1/risk/covariance",
        "/api/v1/risk/drawdown",
        "/api/v1/risk/stress",
        "/api/v1/performance/metrics",
        "/api/v1/performance/attribution",
        "/api/v1/fixed-income/bond",
        "/api/v1/optimization/mean-variance",
        "/api/v1/optimization/efficient-frontier",
        "/api/v1/portfolio/value",
    ]:
        assert endpoint in js.text
    # Source dropdown is populated dynamically from the API.
    assert "option.disabled = !source.available" in js.text
    assert "X-API-Key" in js.text
    assert "downloadForecastCsv" in js.text and "downloadForecastPng" in js.text

    css = client.get("/ui/styles.css")
    assert css.status_code == 200
    assert "--accent" in css.text
    assert ".chart-wrap" in css.text
    assert ".exposure-row" in css.text
    assert ".source-note" in css.text


def test_ui_does_not_shadow_api_routes():
    # API endpoints still resolve normally with the static mount present.
    assert client.get("/health").status_code == 200
    assert client.get("/api/v1/data/sources").status_code == 200
