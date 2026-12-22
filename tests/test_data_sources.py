from __future__ import annotations

import pandas as pd
import pytest

from openaladdin.data import (
    CSVSource,
    DataSourceError,
    FrankfurterSource,
    FREDSource,
    MarketDataService,
    MarketDataSource,
    StooqSource,
    SymbolNotFoundError,
    UnknownSourceError,
    YFinanceSource,
    build_default_service,
)

CSV_BODY = (
    "Date,AAPL,MSFT\n"
    "2024-01-02,185.0,370.0\n"
    "2024-01-03,186.0,372.0\n"
    "2024-01-04,184.5,374.0\n"
    "2024-01-05,187.0,375.0\n"
)


def write_csv(tmp_path, body: str = CSV_BODY, name: str = "prices.csv") -> str:
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------- CSV source
def test_csv_source_filters_symbols_and_dates(tmp_path):
    source = CSVSource(write_csv(tmp_path))
    frame = source.fetch_prices(["AAPL", "MSFT"], start="2024-01-03", end="2024-01-04")
    assert list(frame.columns) == ["AAPL", "MSFT"]
    assert list(frame.index.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04"]
    assert frame.loc["2024-01-03", "AAPL"] == pytest.approx(186.0)
    assert frame.loc["2024-01-04", "MSFT"] == pytest.approx(374.0)
    single = source.fetch_prices(["MSFT"])
    assert list(single.columns) == ["MSFT"]
    with pytest.raises(SymbolNotFoundError):
        source.fetch_prices(["GOOG"])
    with pytest.raises(ValueError):
        source.fetch_prices(["AAPL"], start="2024-02-01", end="2024-01-01")
    with pytest.raises(DataSourceError):
        CSVSource(tmp_path / "missing.csv").fetch_prices(["AAPL"])


def test_csv_source_custom_date_column(tmp_path):
    body = "trade_date;AAPL\n2024-01-02;100\n"
    path = tmp_path / "semi.csv"
    path.write_text(body, encoding="utf-8")
    source = CSVSource(path, date_column="trade_date")
    frame = source.fetch_prices(["AAPL"])
    assert frame.iloc[0, 0] == pytest.approx(100.0)


# --------------------------------------------------------------------- yfinance
class FakeYFinance:
    def __init__(self, payload, error: Exception | None = None):
        self.payload = payload
        self.error = error
        self.calls: list[dict] = []

    def download(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.payload


def test_yfinance_single_symbol_flat_columns():
    payload = pd.DataFrame(
        {
            "Open": [1.0, 2.0, 3.0],
            "High": [1.0, 2.0, 3.0],
            "Low": [1.0, 2.0, 3.0],
            "Close": [100.0, 101.0, 102.0],
            "Volume": [10, 20, 30],
        },
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )
    fake = FakeYFinance(payload)
    source = YFinanceSource(client=fake, timeout=5.0)
    frame = source.fetch_prices(["AAPL"], start="2024-01-03", end="2024-01-04", interval="1d")
    assert list(frame.columns) == ["AAPL"]
    assert list(frame.index.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04"]
    assert frame["AAPL"].tolist() == pytest.approx([101.0, 102.0])
    call = fake.calls[0]
    assert call["tickers"] == ["AAPL"]
    assert call["auto_adjust"] is True
    assert call["progress"] is False
    assert call["threads"] is False
    assert call["timeout"] == 5.0
    assert call["interval"] == "1d"


def test_yfinance_multi_symbol_multiindex_and_column_order():
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    columns = pd.MultiIndex.from_product([["Open", "Close"], ["AAPL", "MSFT"]])
    payload = pd.DataFrame(
        [
            [1.0, 2.0, 100.0, 200.0],
            [1.0, 2.0, 101.0, 202.0],
        ],
        index=index,
        columns=columns,
    )
    fake = FakeYFinance(payload)
    source = YFinanceSource(client=fake)
    frame = source.fetch_prices(["MSFT", "AAPL"])
    assert list(frame.columns) == ["MSFT", "AAPL"]
    assert frame["AAPL"].tolist() == pytest.approx([100.0, 101.0])
    assert frame["MSFT"].tolist() == pytest.approx([200.0, 202.0])


def test_yfinance_multiindex_reversed_levels():
    index = pd.to_datetime(["2024-01-02"])
    columns = pd.MultiIndex.from_product([["AAPL"], ["Open", "Close"]])
    payload = pd.DataFrame([[1.0, 100.0]], index=index, columns=columns)
    frame = YFinanceSource(client=FakeYFinance(payload)).fetch_prices(["AAPL"])
    assert frame["AAPL"].tolist() == pytest.approx([100.0])


def test_yfinance_missing_symbol_and_errors():
    index = pd.to_datetime(["2024-01-02"])
    columns = pd.MultiIndex.from_product([["Close"], ["AAPL"]])
    payload = pd.DataFrame([[100.0]], index=index, columns=columns)
    source = YFinanceSource(client=FakeYFinance(payload))
    with pytest.raises(SymbolNotFoundError):
        source.fetch_prices(["AAPL", "MSFT"])
    with pytest.raises(SymbolNotFoundError):
        YFinanceSource(client=FakeYFinance(pd.DataFrame())).fetch_prices(["AAPL"])
    with pytest.raises(DataSourceError):
        YFinanceSource(client=FakeYFinance(None, error=RuntimeError("network down"))).fetch_prices(["AAPL"])
    with pytest.raises(ValueError):
        source.fetch_prices([])
    with pytest.raises(ValueError):
        source.fetch_prices("AAPL")  # type: ignore[arg-type]
    assert source.is_available() is True


# --------------------------------------------------------------------- stooq
def test_stooq_source_multiple_symbols_and_url():
    calls: list[tuple[str, float]] = []

    def fetcher(url: str, timeout: float) -> str:
        calls.append((url, timeout))
        if "s=aapl.us" in url:
            return (
                "Date,Open,High,Low,Close,Volume\n"
                "2024-01-02,185,186,184,185.5,1000\n"
                "2024-01-03,185.5,187,185,186.25,1200\n"
            )
        if "s=msft.us" in url:
            return (
                "Date,Open,High,Low,Close,Volume\n"
                "2024-01-02,370,371,369,370.5,500\n"
                "2024-01-03,370.5,373,370,372.0,600\n"
            )
        return "No data"

    source = StooqSource(fetcher=fetcher, timeout=7.0)
    frame = source.fetch_prices(["aapl.us", "msft.us"], start="2024-01-02", end="2024-01-03")
    assert list(frame.columns) == ["aapl.us", "msft.us"]
    assert frame["aapl.us"].tolist() == pytest.approx([185.5, 186.25])
    assert frame["msft.us"].tolist() == pytest.approx([370.5, 372.0])
    assert len(calls) == 2
    assert all(timeout == 7.0 for _, timeout in calls)
    first_url = calls[0][0]
    assert "https://stooq.com/q/d/l/?" in first_url
    assert "s=aapl.us" in first_url
    assert "d1=20240102" in first_url
    assert "d2=20240103" in first_url
    assert "i=d" in first_url


def test_stooq_errors_and_validation():
    source = StooqSource(fetcher=lambda url, timeout: "No data")
    with pytest.raises(SymbolNotFoundError):
        source.fetch_prices(["bad.sym"])
    with pytest.raises(DataSourceError):
        StooqSource(fetcher=lambda url, timeout: "<html>verify browser</html>").fetch_prices(["aapl.us"])

    def boom(url: str, timeout: float) -> str:
        raise ConnectionError("offline")

    with pytest.raises(DataSourceError):
        StooqSource(fetcher=boom).fetch_prices(["aapl.us"])
    ok = StooqSource(fetcher=lambda url, timeout: "Date,Close\n2024-01-02,1.0\n")
    with pytest.raises(ValueError):
        ok.fetch_prices(["aapl.us"], interval="5m")
    with pytest.raises(ValueError):
        ok.fetch_prices(["aapl.us"], start="2024-02-01", end="2024-01-01")
    assert ok.is_available() is True


# --------------------------------------------------------------------- FRED
def test_fred_source_parses_missing_values_and_ranges():
    urls: list[str] = []

    def fetcher(url: str, timeout: float) -> str:
        urls.append(url)
        if "id=DGS10" in url:
            return "DATE,DGS10\n2024-01-02,4.01\n2024-01-03,.\n2024-01-04,3.95\n"
        return "DATE,FEDFUNDS\n2024-01-02,5.33\n2024-01-03,5.33\n2024-01-04,5.33\n"

    source = FREDSource(fetcher=fetcher)
    frame = source.fetch_prices(["DGS10", "FEDFUNDS"], start="2024-01-02", end="2024-01-04")
    assert list(frame.columns) == ["DGS10", "FEDFUNDS"]
    assert frame.loc["2024-01-02", "DGS10"] == pytest.approx(4.01)
    assert pd.isna(frame.loc["2024-01-03", "DGS10"])
    assert frame.loc["2024-01-04", "FEDFUNDS"] == pytest.approx(5.33)
    assert any("id=DGS10" in u and "cosd=2024-01-02" in u and "coed=2024-01-04" in u for u in urls)
    series = source.fetch_series(["DGS10"], start="2024-01-04")
    assert list(series.index.strftime("%Y-%m-%d")) == ["2024-01-04"]


def test_fred_errors_and_validation():
    with pytest.raises(SymbolNotFoundError):
        FREDSource(fetcher=lambda url, timeout: "<html>Bad Request</html>").fetch_prices(["NOPE"])
    with pytest.raises(SymbolNotFoundError):
        FREDSource(fetcher=lambda url, timeout: "DATE,NOPE\n2024-01-02,.\n").fetch_prices(["NOPE"])
    with pytest.raises(DataSourceError):
        FREDSource(fetcher=lambda url, timeout: "DATE\n2024-01-02\n").fetch_prices(["DGS10"])
    with pytest.raises(ValueError):
        FREDSource(fetcher=lambda url, timeout: "").fetch_prices(["DGS10"], interval="1mo")


# --------------------------------------------------------------------- frankfurter
def test_frankfurter_source_parses_fx_rates():
    urls: list[str] = []

    def fetcher(url: str, timeout: float) -> str:
        urls.append(url)
        return (
            '{"amount":1.0,"base":"USD","start_date":"2024-01-02","end_date":"2024-01-04",'
            '"rates":{"2024-01-02":{"EUR":0.91,"JPY":142.0},'
            '"2024-01-04":{"EUR":0.92,"JPY":143.5}}}'
        )

    source = FrankfurterSource(base="usd", fetcher=fetcher, timeout=4.0)
    frame = source.fetch_prices(["eur", "jpy"], start="2024-01-02", end="2024-01-04")
    assert list(frame.columns) == ["EUR", "JPY"]
    assert list(frame.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-04"]
    assert frame.loc["2024-01-02", "EUR"] == pytest.approx(0.91)
    assert frame.loc["2024-01-04", "JPY"] == pytest.approx(143.5)
    assert urls[0] == (
        "https://api.frankfurter.dev/v1/2024-01-02..2024-01-04?base=USD&symbols=EUR%2CJPY"
    )
    # No dates -> latest endpoint
    source.fetch_prices(["EUR"])
    assert urls[-1] == "https://api.frankfurter.dev/v1/latest?base=USD&symbols=EUR"


def test_frankfurter_errors_and_validation():
    def returns(body: str):
        return FrankfurterSource(fetcher=lambda url, timeout: body)

    with pytest.raises(DataSourceError):
        returns("not json").fetch_prices(["EUR"])
    with pytest.raises(DataSourceError):
        returns('{"error": "bad base"}').fetch_prices(["EUR"])
    with pytest.raises(SymbolNotFoundError):
        returns('{"rates": {}}').fetch_prices(["EUR"])
    with pytest.raises(SymbolNotFoundError):
        returns('{"rates": {"2024-01-02": {"EUR": 0.91}}}').fetch_prices(["GBP"])
    with pytest.raises(ValueError):
        FrankfurterSource(fetcher=lambda url, timeout: "").fetch_prices(["USD"])
    with pytest.raises(ValueError):
        FrankfurterSource(fetcher=lambda url, timeout: "").fetch_prices(["EUR"], interval="1wk")
    with pytest.raises(DataSourceError):
        FrankfurterSource(
            fetcher=lambda url, timeout: (_ for _ in ()).throw(ConnectionError("offline"))
        ).fetch_prices(["EUR"])


# --------------------------------------------------------------------- service
class CountingCSVSource(CSVSource):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    def fetch_prices(self, symbols, start=None, end=None, interval="1d"):
        self.calls += 1
        return super().fetch_prices(symbols, start=start, end=end, interval=interval)


def test_service_fetch_returns_and_cache(tmp_path):
    source = CountingCSVSource(write_csv(tmp_path))
    service = MarketDataService([source], cache_dir=tmp_path / "cache")
    assert service.source_names == ["csv"]
    assert service.source_info()[0]["name"] == "csv"

    returns = service.fetch_returns("csv", ["AAPL", "MSFT"], start="2024-01-02", end="2024-01-05")
    assert list(returns.columns) == ["AAPL", "MSFT"]
    assert list(returns.index.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04", "2024-01-05"]
    assert returns.loc["2024-01-03", "AAPL"] == pytest.approx(186.0 / 185.0 - 1.0)
    assert returns.loc["2024-01-05", "MSFT"] == pytest.approx(375.0 / 374.0 - 1.0)

    # Cache hit avoids calling the adapter again.
    first = service.fetch_prices("csv", ["AAPL"], use_cache=True)
    assert source.calls == 2  # fetch_returns (1) + first cached fetch (1)
    second = service.fetch_prices("csv", ["AAPL"], use_cache=True)
    assert source.calls == 2
    pd.testing.assert_frame_equal(first, second)
    cache_files = list((tmp_path / "cache").glob("prices_csv_*.csv"))
    assert len(cache_files) == 1

    with pytest.raises(UnknownSourceError):
        service.fetch_prices("nope", ["AAPL"])
    with pytest.raises(UnknownSourceError):
        service.fetch_returns("nope", ["AAPL"])


def test_default_service_registration_and_info():
    service = build_default_service()
    assert service.source_names == ["sample", "yfinance", "stooq", "fred", "frankfurter"]
    info = {item["name"]: item for item in service.source_info()}
    assert set(info) == {"sample", "yfinance", "stooq", "fred", "frankfurter"}
    assert info["sample"]["available"] is True
    assert info["stooq"]["available"] is True
    assert info["fred"]["available"] is True
    assert info["frankfurter"]["available"] is True
    assert isinstance(info["yfinance"]["available"], bool)
    assert all(item["description"] for item in info.values())


# --------------------------------------------------------------------- sample source
def test_sample_source_is_deterministic_and_supports_any_symbol():
    from openaladdin.data import SampleSource

    source = SampleSource()
    first = source.fetch_prices(["AAPL", "MSFT", "ZZZZ"], start="2024-01-02", end="2024-03-01")
    second = source.fetch_prices(["AAPL", "MSFT", "ZZZZ"], start="2024-01-02", end="2024-03-01")
    assert list(first.columns) == ["AAPL", "MSFT", "ZZZZ"]
    assert list(first.index.strftime("%Y-%m-%d")) == list(second.index.strftime("%Y-%m-%d"))
    pd.testing.assert_frame_equal(first, second)
    assert (first > 0).all().all()
    assert len(first) > 30
    assert source.is_available() is True

    subset = source.fetch_prices(["MSFT"], start="2024-02-01", end="2024-02-15")
    assert list(subset.index.strftime("%Y-%m-%d")) == [
        d for d in first.index.strftime("%Y-%m-%d") if "2024-02-01" <= d <= "2024-02-15"
    ]
    assert subset["MSFT"].tolist() == pytest.approx(first.loc[subset.index, "MSFT"].tolist())

    with pytest.raises(ValueError):
        source.fetch_prices(["AAPL"], interval="1wk")
    with pytest.raises(ValueError):
        source.fetch_prices(["AAPL"], start="2024-02-01", end="2024-01-01")
    with pytest.raises(ValueError):
        source.fetch_prices([])


def test_base_source_fetch_returns_requires_enough_history():
    class OneRowSource(MarketDataSource):
        name = "one_row"
        description = "single row"

        def fetch_prices(self, symbols, start=None, end=None, interval="1d"):
            return pd.DataFrame({"A": [100.0]}, index=pd.to_datetime(["2024-01-02"]))

    source = OneRowSource()
    assert source.fetch_prices(["A"]).shape == (1, 1)
    with pytest.raises(DataSourceError):
        source.fetch_returns(["A"])
