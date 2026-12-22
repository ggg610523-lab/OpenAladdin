"""Stooq historical price adapter (free CSV downloads, no API key)."""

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

_STOOQ_URL = "https://stooq.com/q/d/l/"
_INTERVAL_MAP = {"1d": "d", "1wk": "w", "1mo": "m"}
_HEADERS = {"User-Agent": "OpenALADDIN/0.1 (open-source research client)"}


def _default_fetcher(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers=_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - normalize network errors
        raise DataSourceError(f"stooq request failed: {exc}") from exc


class StooqSource(MarketDataSource):
    """Download daily/weekly/monthly close prices from stooq.com.

    Stooq uses its own tickers (e.g. ``aapl.us``, ``^spx``, ``eurusd``).
    Historical data availability differs by ticker and may require a free account
    for very long histories; requests are throttled by issuing them sequentially.
    """

    name = "stooq"
    description = "Stooq historical prices (free CSV endpoint, no API key required)"

    def __init__(
        self,
        fetcher: Callable[[str, float], str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self._fetcher = fetcher or _default_fetcher
        self.timeout = float(timeout)

    def _build_url(self, symbol: str, start, end, interval: str) -> str:
        start_ts = to_timestamp(start, "start")
        end_ts = to_timestamp(end, "end")
        if start_ts is not None and end_ts is not None and start_ts > end_ts:
            raise ValueError("start date must be on or before end date")
        params = {
            "s": symbol,
            "i": _INTERVAL_MAP[interval],
            "d1": start_ts.strftime("%Y%m%d") if start_ts is not None else "19000101",
            "d2": end_ts.strftime("%Y%m%d") if end_ts is not None else "21001231",
        }
        return f"{_STOOQ_URL}?{urllib.parse.urlencode(params)}"

    def _fetch_symbol(self, symbol: str, start, end, interval: str) -> pd.Series:
        url = self._build_url(symbol, start, end, interval)
        try:
            text = self._fetcher(url, self.timeout)
        except DataSourceError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrap injected/network failures
            raise DataSourceError(f"stooq request failed for {symbol!r}: {exc}") from exc
        stripped = (text or "").lstrip()
        if not stripped or stripped.lower().startswith("no data"):
            raise SymbolNotFoundError(f"stooq returned no data for symbol {symbol!r}")
        if stripped.startswith("<"):
            raise DataSourceError(
                "stooq returned an HTML page (browser verification or access block) instead of CSV"
            )
        try:
            frame = pd.read_csv(io.StringIO(stripped))
        except Exception as exc:  # noqa: BLE001 - malformed upstream payload
            raise DataSourceError(f"could not parse stooq CSV for {symbol!r}: {exc}") from exc
        if "Date" not in frame.columns or "Close" not in frame.columns:
            raise DataSourceError(f"unexpected stooq CSV format for {symbol!r}")
        series = frame.set_index("Date")["Close"]
        series.index = pd.to_datetime(series.index, errors="coerce")
        series = series[series.index.notna()]
        series.name = symbol
        return pd.to_numeric(series, errors="coerce")

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        syms = normalize_symbols(symbols)
        if interval not in _INTERVAL_MAP:
            raise ValueError(f"unsupported interval {interval!r}; choose one of {sorted(_INTERVAL_MAP)}")
        series = [self._fetch_symbol(symbol, start, end, interval) for symbol in syms]
        frame = pd.concat(series, axis=1, join="outer")
        return finalize_price_frame(frame, syms, start=start, end=end)
