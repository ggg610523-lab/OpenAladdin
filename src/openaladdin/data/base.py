"""Market data source interfaces and shared helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd


class DataSourceError(RuntimeError):
    """Base class for market data retrieval failures."""


class DataSourceUnavailableError(DataSourceError):
    """Raised when an optional dependency needed by a source is not installed."""


class UnknownSourceError(DataSourceError):
    """Raised when a requested source name is not registered."""


class SymbolNotFoundError(DataSourceError):
    """Raised when a source has no data for a requested symbol."""


def normalize_symbols(symbols: Sequence[str]) -> list[str]:
    """Strip, reject empty values, and de-duplicate symbols preserving order."""
    if isinstance(symbols, str):
        raise ValueError("symbols must be a sequence of ticker strings, not a single string")
    out: list[str] = []
    for symbol in symbols:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbols must be non-empty strings")
        cleaned = symbol.strip()
        if cleaned not in out:
            out.append(cleaned)
    if not out:
        raise ValueError("at least one symbol is required")
    return out


def to_timestamp(value, name: str) -> pd.Timestamp | None:
    """Parse an optional date-like value into a timezone-naive pandas Timestamp."""
    if value is None:
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:  # noqa: BLE001 - normalize library errors
        raise ValueError(f"invalid {name} date: {value!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"invalid {name} date: {value!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def finalize_price_frame(
    frame: pd.DataFrame,
    symbols: Sequence[str],
    start=None,
    end=None,
) -> pd.DataFrame:
    """Normalize a raw wide price frame: naive sorted index, numeric values, date filter.

    Raises ``SymbolNotFoundError`` if any requested symbol is missing and
    ``DataSourceError`` if the requested date window is empty.
    """
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataSourceError("data source returned no rows")
    normalized = frame.copy()
    normalized.index = pd.to_datetime(normalized.index)
    if normalized.index.tz is not None:
        normalized.index = normalized.index.tz_localize(None)
    normalized = normalized[~normalized.index.duplicated(keep="last")].sort_index()
    normalized = normalized.apply(pd.to_numeric, errors="coerce")
    normalized = normalized.loc[:, ~normalized.columns.duplicated(keep="last")]

    start_ts = to_timestamp(start, "start")
    end_ts = to_timestamp(end, "end")
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError("start date must be on or before end date")
    if start_ts is not None:
        normalized = normalized.loc[normalized.index >= start_ts]
    if end_ts is not None:
        normalized = normalized.loc[normalized.index <= end_ts]

    missing = [s for s in symbols if s not in normalized.columns]
    if missing:
        raise SymbolNotFoundError(f"no data available for symbols: {', '.join(missing)}")
    if normalized.empty:
        raise DataSourceError("no data available for the requested date range")
    return normalized.loc[:, list(symbols)]


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert wide prices to simple returns, dropping rows with no observations."""
    returns = prices.pct_change(fill_method=None)
    returns = returns.replace([np.inf, -np.inf], np.nan)
    returns = returns.iloc[1:] if len(returns) else returns
    returns = returns.dropna(how="all")
    if returns.empty:
        raise DataSourceError("not enough price history to compute returns")
    return returns


class MarketDataSource(ABC):
    """Abstract market data adapter returning wide close-price frames."""

    name: str = "base"
    description: str = ""

    def is_available(self) -> bool:
        """Whether this source can be used in the current environment."""
        return True

    @abstractmethod
    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Return close prices indexed by date with one column per symbol."""

    def fetch_returns(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        """Return simple returns computed from :meth:`fetch_prices`."""
        prices = self.fetch_prices(symbols, start=start, end=end, interval=interval)
        return prices_to_returns(prices)
