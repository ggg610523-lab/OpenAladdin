from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from openaladdin.api.app import app, get_data_service
from openaladdin.data import (
    CSVSource,
    DataQualityReport,
    MarketDataService,
    SymbolQuality,
    assess_price_quality,
)

client = TestClient(app)

CSV_BODY = (
    "Date,AAPL,MSFT\n"
    "2024-01-02,185.0,370.0\n"
    "2024-01-03,186.0,372.0\n"
    "2024-01-04,184.5,374.0\n"
    "2024-01-05,187.0,375.0\n"
)


def noisy_frame(n: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    returns = rng.normal(0.0005, 0.01, size=(n, 2))
    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    return pd.DataFrame(prices, index=dates, columns=["AAA", "BBB"])


def test_clean_frame_has_no_issues():
    frame = noisy_frame()
    report = assess_price_quality(frame)
    assert isinstance(report, DataQualityReport)
    assert report.clean is True
    assert report.n_periods == 120
    assert report.start == frame.index[0]
    assert report.end == frame.index[-1]
    assert [s.symbol for s in report.symbols] == ["AAA", "BBB"]
    for symbol in report.symbols:
        assert isinstance(symbol, SymbolQuality)
        assert symbol.observations == 120
        assert symbol.missing == 0 and symbol.missing_pct == 0.0
        assert symbol.stale_observations == 0
        assert symbol.max_stale_run == 1
        assert symbol.non_positive == 0
        assert symbol.outlier_count == 0
        assert symbol.max_gap_days == 3 and symbol.large_gaps == 0
        assert symbol.issues == ()
        assert symbol.has_issues is False
        assert symbol.latest_price == pytest.approx(float(frame[symbol.symbol].iloc[-1]))


def test_report_detects_missing_stale_nonpositive_outlier_and_gaps():
    dates = pd.to_datetime(
        [
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
            "2024-02-01",  # 24-day calendar gap
        ]
    )
    frame = pd.DataFrame(
        {
            # stable then a one-day 40% jump, then flat
            "JUMPY": [100.0, 100.0, 100.0, 140.0, 140.0, 140.0],
            # missing value and a non-positive quote
            "MISSING": [10.0, np.nan, 0.0, 10.5, 10.6, 10.7],
        },
        index=dates,
    )
    report = assess_price_quality(frame, outlier_threshold=3.0, max_gap_days=5)
    by_symbol = {item.symbol: item for item in report.symbols}

    jumpy = by_symbol["JUMPY"]
    assert jumpy.observations == 6 and jumpy.missing == 0
    # prices equal to the previous valid price: two flat pairs around anchor
    assert jumpy.stale_observations == 4
    assert jumpy.max_stale_run == 3
    # return series: 0, 0, log(1.4), 0, 0 -> MAD 0 -> no outliers under MAD rule
    assert jumpy.outlier_count == 0
    assert jumpy.max_gap_days == 24
    assert jumpy.large_gaps == 1
    assert {issue.split()[1] for issue in jumpy.issues} == {"unchanged", "gaps"}
    assert jumpy.has_issues is True

    missing = by_symbol["MISSING"]
    assert missing.observations == 5
    assert missing.missing == 1
    assert missing.missing_pct == pytest.approx(100.0 / 6.0)
    assert missing.non_positive == 1
    assert missing.latest_price == pytest.approx(10.7)
    assert missing.first_date == dates[0]
    assert missing.last_date == dates[-1]
    assert missing.issues
    assert any("missing" in issue for issue in missing.issues)
    assert any("non-positive" in issue for issue in missing.issues)
    assert report.clean is False


def test_outlier_rule_uses_robust_modified_z_score():
    rng = np.random.default_rng(3)
    n = 80
    returns = rng.normal(0.0, 0.01, size=n)
    returns[40] = 0.25  # single large jump
    dates = pd.bdate_range("2024-01-02", periods=n + 1)
    prices = 100.0 * np.cumprod(1.0 + np.concatenate([[0.0], returns]))
    frame = pd.DataFrame({"SPIKE": prices}, index=dates)

    default = assess_price_quality(frame)
    flagged = default.symbols[0]
    assert flagged.outlier_count == 1
    assert any("outlier" in issue for issue in flagged.issues)
    assert flagged.max_gap_days == 3 and flagged.large_gaps == 0

    lenient = assess_price_quality(frame, outlier_threshold=1000.0)
    assert lenient.symbols[0].outlier_count == 0
    assert lenient.clean is True


def test_outlier_rule_requires_minimum_history():
    frame = pd.DataFrame(
        {"A": [370.0, 372.0, 374.0, 375.0]},
        index=pd.bdate_range("2024-01-02", periods=4),
    )
    item = assess_price_quality(frame).symbols[0]
    assert item.outlier_count == 0
    assert item.has_issues is False


def test_missing_count_invariants_and_properties():
    frame = noisy_frame(n=60, seed=11)
    frame.iloc[5, 0] = np.nan
    frame.iloc[10:15, 1] = np.nan
    report = assess_price_quality(frame)
    assert report.clean is False
    for symbol in report.symbols:
        assert symbol.observations + symbol.missing == report.n_periods
        assert symbol.missing_pct == pytest.approx(100.0 * symbol.missing / report.n_periods)
        assert symbol.has_issues == bool(symbol.issues)
        # clean values stay inside [min, max] and counts are non-negative
        assert symbol.observations >= 0
        assert symbol.stale_observations >= 0
        assert 0.0 <= symbol.missing_pct <= 100.0
        assert symbol.max_gap_days >= 0


def test_index_normalization_sorts_dedupes_and_handles_timezones():
    dates = pd.to_datetime(["2024-01-03", "2024-01-02", "2024-01-03"])
    frame = pd.DataFrame({"A": [11.0, 10.0, 12.0]}, index=dates)
    report = assess_price_quality(frame)
    item = report.symbols[0]
    assert report.n_periods == 2
    assert report.start == pd.Timestamp("2024-01-02")
    assert report.end == pd.Timestamp("2024-01-03")
    # duplicate keeps the last value (12.0) so the valid series is [10.0, 12.0]
    assert item.latest_price == pytest.approx(12.0)
    assert item.observations == 2

    tz_frame = pd.DataFrame(
        {"A": [10.0, 12.0]},
        index=pd.date_range("2024-01-02 09:30", periods=2, freq="D", tz="America/New_York"),
    )
    tz_report = assess_price_quality(tz_frame)
    assert tz_report.start.tzinfo is None
    assert tz_report.n_periods == 2


def test_all_missing_column_is_reported_not_crashed():
    frame = pd.DataFrame(
        {"EMPTY": [np.nan, np.nan, np.nan]},
        index=pd.bdate_range("2024-01-02", periods=3),
    )
    item = assess_price_quality(frame).symbols[0]
    assert item.observations == 0
    assert item.missing == 3 and item.missing_pct == pytest.approx(100.0)
    assert item.first_date is None and item.last_date is None and item.latest_price is None
    assert item.max_stale_run == 0
    assert item.has_issues is True


def test_validation_errors():
    with pytest.raises(ValueError):
        assess_price_quality(pd.DataFrame())
    with pytest.raises(ValueError):
        assess_price_quality(pd.DataFrame(index=pd.bdate_range("2024-01-02", periods=2)))
    with pytest.raises(ValueError):
        assess_price_quality(
            pd.DataFrame({"A": ["bad", "worse"]}, index=pd.bdate_range("2024-01-02", periods=2))
        )
    with pytest.raises(ValueError):
        assess_price_quality(pd.DataFrame({"A": [1.0]}, index=["not-a-date"]))
    with pytest.raises(ValueError):
        assess_price_quality(noisy_frame(), outlier_threshold=0.0)
    with pytest.raises(ValueError):
        assess_price_quality(noisy_frame(), max_gap_days=-1)
    with pytest.raises(ValueError):
        assess_price_quality(pd.DataFrame({"A": [1.0, np.inf]}, index=pd.bdate_range("2024-01-02", periods=2)))
    with pytest.raises(ValueError):
        assess_price_quality(pd.DataFrame({" ": [1.0]}, index=pd.bdate_range("2024-01-02", periods=1)))


# ------------------------------------------------------------------ API tests
def test_quality_endpoint_inline_mode():
    payload = {
        "dates": ["2024-01-02", "2024-01-03", "2024-01-04"],
        "prices": {"AAA": [10.0, 10.0, 10.5], "BBB": [5.0, None, 5.2]},
        "outlier_threshold": 4.0,
        "max_gap_days": 3,
    }
    res = client.post("/api/v1/data/quality", json=payload)
    assert res.status_code == 200
    body = res.json()
    assert body["source"] is None
    assert body["n_periods"] == 3
    assert body["start_date"] == "2024-01-02" and body["end_date"] == "2024-01-04"
    assert body["outlier_threshold"] == 4.0
    assert body["max_gap_days_threshold"] == 3
    assert body["clean"] is False
    by_symbol = {item["symbol"]: item for item in body["symbols"]}
    assert by_symbol["AAA"]["stale_observations"] == 1
    assert by_symbol["AAA"]["max_stale_run"] == 2
    assert by_symbol["AAA"]["clean"] is False
    assert by_symbol["BBB"]["missing"] == 1
    assert by_symbol["BBB"]["missing_pct"] == pytest.approx(100.0 / 3.0)
    assert by_symbol["BBB"]["issues"]


def test_quality_endpoint_service_mode_sample_and_validation():
    res = client.post(
        "/api/v1/data/quality",
        json={"source": "sample", "symbols": ["AAPL", "MSFT"], "start": "2024-01-01", "end": "2024-06-30"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["source"] == "sample"
    assert body["clean"] is True
    assert [item["symbol"] for item in body["symbols"]] == ["AAPL", "MSFT"]

    assert client.post("/api/v1/data/quality", json={}).status_code == 422
    assert client.post("/api/v1/data/quality", json={"dates": ["2024-01-02"]}).status_code == 422
    assert (
        client.post(
            "/api/v1/data/quality",
            json={"dates": ["2024-01-02", "2024-01-03"], "prices": {"A": [1.0]}},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/data/quality",
            json={"dates": ["2024-01-02"], "prices": {"A": [1.0]}, "symbols": ["AAPL"]},
        ).status_code
        == 422
    )
    assert client.post("/api/v1/data/quality", json={"source": "nope", "symbols": ["AAPL"]}).status_code == 422
    assert client.post("/api/v1/data/quality", json={"dates": ["bad"], "prices": {"A": [1.0]}}).status_code == 422


def test_quality_endpoint_with_csv_service(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text(CSV_BODY, encoding="utf-8")
    service = MarketDataService([CSVSource(path, name="csv")])
    app.dependency_overrides[get_data_service] = lambda: service
    try:
        res = client.post(
            "/api/v1/data/quality",
            json={"source": "csv", "symbols": ["AAPL", "MSFT"]},
        )
        assert res.status_code == 200
        assert res.json()["clean"] is True
        missing = client.post(
            "/api/v1/data/quality",
            json={"source": "csv", "symbols": ["AAPL", "TSLA"]},
        )
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_quality_route_in_openapi():
    paths = client.get("/openapi.json").json()["paths"]
    assert "/api/v1/data/quality" in paths
