"""Frankfurter FX adapter (ECB reference rates, free JSON API, no API key)."""

from __future__ import annotations

import json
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

_FRANKFURTER_URL = "https://api.frankfurter.dev/v1"
_HEADERS = {"User-Agent": "OpenALADDIN/0.1 (open-source research client)"}


def _default_fetcher(url: str, timeout: float) -> str:
    request = urllib.request.Request(url, headers=_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - normalize network errors
        raise DataSourceError(f"Frankfurter request failed: {exc}") from exc


class FrankfurterSource(MarketDataSource):
    """Fetch foreign-exchange reference rates quoted per unit of a base currency.

    Example: with ``base="USD"``, requesting symbols ``["EUR", "JPY"]`` returns the
    number of EUR and JPY per 1 USD, i.e. the USD/EUR and USD/JPY exchange rates.
    Rates are ECB reference rates published on business days.
    """

    name = "frankfurter"
    description = "ECB reference FX rates via the Frankfurter API (free, no API key required)"

    def __init__(
        self,
        base: str = "USD",
        fetcher: Callable[[str, float], str] | None = None,
        timeout: float = 30.0,
    ) -> None:
        if not isinstance(base, str) or not base.strip():
            raise ValueError("base currency must be a non-empty string")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.base = base.strip().upper()
        self._fetcher = fetcher or _default_fetcher
        self.timeout = float(timeout)

    def _build_url(self, symbols: list[str], start, end) -> str:
        start_ts = to_timestamp(start, "start")
        end_ts = to_timestamp(end, "end")
        if start_ts is not None and end_ts is None:
            end_ts = pd.Timestamp.utcnow().normalize().tz_localize(None)
        if start_ts is None and end_ts is not None:
            start_ts = end_ts
        if start_ts is not None and end_ts is not None:
            if start_ts > end_ts:
                raise ValueError("start date must be on or before end date")
            window = f"{start_ts.strftime('%Y-%m-%d')}..{end_ts.strftime('%Y-%m-%d')}"
        else:
            window = "latest"
        query = urllib.parse.urlencode({"base": self.base, "symbols": ",".join(symbols)})
        return f"{_FRANKFURTER_URL}/{window}?{query}"

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        if interval != "1d":
            raise ValueError("Frankfurter returns daily reference rates; use interval='1d'")
        syms = [symbol.upper() for symbol in normalize_symbols(symbols)]
        if self.base in syms:
            raise ValueError(f"quote symbol must differ from the base currency {self.base!r}")
        url = self._build_url(syms, start, end)
        try:
            text = self._fetcher(url, self.timeout)
        except DataSourceError:
            raise
        except Exception as exc:  # noqa: BLE001 - wrap injected/network failures
            raise DataSourceError(f"Frankfurter request failed: {exc}") from exc
        try:
            payload = json.loads(text)
        except (TypeError, ValueError) as exc:
            raise DataSourceError("Frankfurter returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise DataSourceError("Frankfurter returned an unexpected payload")
        if "error" in payload:
            raise DataSourceError(f"Frankfurter API error: {payload['error']}")
        rates = payload.get("rates")
        if not isinstance(rates, dict) or not rates:
            raise SymbolNotFoundError(f"Frankfurter returned no rates for: {', '.join(syms)}")
        frame = pd.DataFrame.from_dict(rates, orient="index")
        frame.index = pd.to_datetime(frame.index, errors="coerce")
        frame = frame[frame.index.notna()]
        if frame.empty:
            raise DataSourceError("Frankfurter returned no dated observations")
        return finalize_price_frame(frame, syms, start=start, end=end)
