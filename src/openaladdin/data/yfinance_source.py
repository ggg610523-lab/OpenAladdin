"""Yahoo Finance adapter backed by the optional ``yfinance`` package."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from typing import Any

import pandas as pd

from .base import (
    DataSourceError,
    DataSourceUnavailableError,
    MarketDataSource,
    SymbolNotFoundError,
    finalize_price_frame,
    normalize_symbols,
)


class YFinanceSource(MarketDataSource):
    """Fetch adjusted close prices from Yahoo Finance.

    ``yfinance`` is an optional dependency (``uv pip install -e ".[data]"``).
    Pass ``client`` in tests to inject a fake module exposing ``download``.
    """

    name = "yfinance"
    description = "Yahoo Finance historical prices via the yfinance package (optional dependency)"

    def __init__(self, client: Any | None = None, auto_adjust: bool = True, timeout: float | None = None) -> None:
        self._client = client
        self.auto_adjust = auto_adjust
        self.timeout = timeout

    def is_available(self) -> bool:
        if self._client is not None:
            return hasattr(self._client, "download")
        try:
            return importlib.util.find_spec("yfinance") is not None
        except (ImportError, ValueError):
            return False

    def _load_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import yfinance as yf
        except ImportError as exc:
            raise DataSourceUnavailableError(
                "yfinance is not installed; install it with `uv pip install -e \".[data]\"`"
            ) from exc
        return yf

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        syms = normalize_symbols(symbols)
        if not isinstance(interval, str) or not interval.strip():
            raise ValueError("interval must be a non-empty string")
        client = self._load_client()
        if not hasattr(client, "download"):
            raise DataSourceUnavailableError("yfinance client does not expose a download() function")

        kwargs: dict[str, Any] = {
            "tickers": syms,
            "start": start,
            "end": end,
            "interval": interval,
            "auto_adjust": self.auto_adjust,
            "progress": False,
            "threads": False,
        }
        if self.timeout is not None:
            kwargs["timeout"] = self.timeout
        try:
            raw = client.download(**kwargs)
        except Exception as exc:  # noqa: BLE001 - wrap third-party failures
            raise DataSourceError(f"yfinance download failed for {', '.join(syms)}: {exc}") from exc

        if raw is None or not isinstance(raw, pd.DataFrame) or raw.empty:
            raise SymbolNotFoundError(f"yfinance returned no data for: {', '.join(syms)}")

        close = self._extract_close(raw, syms)
        return finalize_price_frame(close, syms, start=start, end=end)

    @staticmethod
    def _extract_close(raw: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
        columns = raw.columns
        if isinstance(columns, pd.MultiIndex):
            levels = [set(columns.get_level_values(level)) for level in range(columns.nlevels)]
            if "Close" in levels[0]:
                close = raw.xs("Close", axis=1, level=0)
            elif "Close" in levels[1]:
                close = raw.xs("Close", axis=1, level=1)
            else:
                raise DataSourceError("yfinance response does not contain a 'Close' column")
            if isinstance(close, pd.Series):
                close = close.to_frame(name=symbols[0])
            close = close.copy()
            if len(symbols) == 1 and close.shape[1] == 1 and symbols[0] not in close.columns:
                close.columns = [symbols[0]]
            return close

        # Flat columns: only valid when exactly one symbol was requested.
        if "Close" in columns:
            if len(symbols) != 1:
                raise DataSourceError("yfinance returned flat columns for multiple symbols")
            return raw[["Close"]].rename(columns={"Close": symbols[0]})
        raise DataSourceError("yfinance response does not contain a 'Close' column")
