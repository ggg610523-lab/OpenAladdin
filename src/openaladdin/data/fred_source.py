"""FRED economic data adapter (Federal Reserve Bank of St. Louis CSV endpoint)."""

from __future__ import annotations

import io
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence

import pandas as pd

from .base import (
    DataSourceError,
    MarketDataSource,
    SymbolNotFoundError,
    finalize_price_frame,
    normalize_symbols,
    to_timestamp,
)

_FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
_HEADERS = {"User-Agent": "OpenALADDIN/0.1 (open-source research client)"}


def _default_fetcher(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers=_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - normalize network errors
        raise DataSourceError(f"FRED request failed: {exc}") from exc


class FREDSource(MarketDataSource):
    """Fetch economic time series (e.g. DGS10, FEDFUNDS, CPIAUCSL) from FRED.

    No API key is required for the public CSV graph endpoint. Series IDs must be
    valid FRED mnemonics; the returned frame has dates as index and series IDs as
    columns.
    """

    name = "fred"
    description = "FRED economic time series (free CSV endpoint, no API key required)"

    def __init__(
        self,
        fetcher: Callable[[str, float], str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._fetcher = fetcher or _default_fetcher
        self.timeout = float(timeout)

    def _build_url(self, series_id: str, start, end) -> str:
        start_ts = to_timestamp(start, "start")
        end_ts = to_timestamp(end, "end")
        if start_ts is not None and end_ts is not None and start_ts > end_ts:
            raise ValueError("start date must be on or before end date")
        params: dict[str, str] = {"id": series_id}
        if start_ts is not None:
            params["cosd"] = start_ts.strftime("%Y-%m-%d")
        if end_ts is not None:
            params["coed"] = end_ts.strftime("%Y-%m-%d")
        return f"{_FRED_URL}?{urllib.parse.urlencode(params)}"

    def _fetch_series(self, series_id: str, start, end) -> pd.Series:
        url = self._build_url(series_id, start, end)
        try:
            text = self._fetcher(url, self.timeout)
        except DataSourceError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrap injected/network failures
            raise DataSourceError(f"FRED request failed for {series_id!r}: {exc}") from exc
        stripped = (text or "").lstrip()
        if not stripped or stripped.startswith("<") or stripped.lower().startswith("bad request"):
            raise SymbolNotFoundError(f"FRED returned no data for series {series_id!r}")
        try:
            frame = pd.read_csv(io.StringIO(stripped), na_values=[".", ""])
        except Exception as exc:  # noqa: BLE001 - malformed upstream payload
            raise DataSourceError(f"could not parse FRED CSV for {series_id!r}: {exc}") from exc
        if frame.shape[1] < 2:
            raise DataSourceError(f"unexpected FRED CSV format for {series_id!r}")
        date_col, value_col = frame.columns[0], frame.columns[1]
        values = pd.to_numeric(frame[value_col], errors="coerce")
        series = pd.Series(values.to_numpy(), index=frame[date_col], name=series_id)
        series.index = pd.to_datetime(series.index, errors="coerce")
        series = series[series.index.notna()]
        if series.notna().sum() == 0:
            raise SymbolNotFoundError(f"FRED returned no observations for series {series_id!r}")
        return series

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        if interval != "1d":
            raise ValueError("FRED series are returned at their native frequency; use interval='1d'")
        series_ids = normalize_symbols(symbols)
        collected = [self._fetch_series(series_id, start, end) for series_id in series_ids]
        frame = pd.concat(collected, axis=1, join="outer")
        result = finalize_price_frame(frame, series_ids, start=start, end=end)
        # Economic series legitimately contain holidays/weekends as gaps; keep them.
        return result

    def fetch_series(self, series_ids: Sequence[str], start=None, end=None) -> pd.DataFrame:
        """Alias of :meth:`fetch_prices` using economic-series terminology."""
        return self.fetch_prices(series_ids, start=start, end=end)
