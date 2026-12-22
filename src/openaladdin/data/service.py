"""Market data service: source registry, retrieval, returns, and optional caching."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from .base import (
    DataSourceError,
    MarketDataSource,
    UnknownSourceError,
    normalize_symbols,
    prices_to_returns,
    to_timestamp,
)
from .csv_source import CSVSource
from .frankfurter_source import FrankfurterSource
from .fred_source import FREDSource
from .sample_source import SampleSource
from .stooq_source import StooqSource
from .yfinance_source import YFinanceSource


class MarketDataService:
    """Coordinate named market data adapters behind a single programmatic API."""

    def __init__(
        self,
        sources: Sequence[MarketDataSource] | Mapping[str, MarketDataSource] | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self._sources: dict[str, MarketDataSource] = {}
        if sources is not None:
            iterable = sources.values() if isinstance(sources, Mapping) else sources
            for source in iterable:
                self.register(source)
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir is not None else None

    def register(self, source: MarketDataSource) -> MarketDataService:
        if not isinstance(source, MarketDataSource):
            raise TypeError("source must be a MarketDataSource instance")
        self._sources[source.name] = source
        return self

    @property
    def source_names(self) -> list[str]:
        return list(self._sources)

    def source_info(self) -> list[dict[str, object]]:
        return [
            {
                "name": source.name,
                "available": bool(source.is_available()),
                "description": source.description,
            }
            for source in self._sources.values()
        ]

    def get_source(self, name: str) -> MarketDataSource:
        if name not in self._sources:
            available = ", ".join(self._sources) or "none"
            raise UnknownSourceError(f"unknown data source {name!r}; available: {available}")
        return self._sources[name]

    # ------------------------------------------------------------------ caching
    def _cache_path(self, source: str, symbols: list[str], start, end, interval: str) -> Path:
        start_ts = to_timestamp(start, "start")
        end_ts = to_timestamp(end, "end")
        key_payload = {
            "source": source,
            "symbols": symbols,
            "start": None if start_ts is None else start_ts.isoformat(),
            "end": None if end_ts is None else end_ts.isoformat(),
            "interval": interval,
        }
        digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return self.cache_dir / f"prices_{source}_{digest}.csv"  # type: ignore[operator]

    # ------------------------------------------------------------------ retrieval
    def fetch_prices(
        self,
        source: str,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
        use_cache: bool = False,
    ) -> pd.DataFrame:
        """Fetch wide close prices from a named source, optionally using disk cache."""
        syms = normalize_symbols(symbols)
        adapter = self.get_source(source)
        cache_path: Path | None = None
        if use_cache and self.cache_dir is not None:
            cache_path = self._cache_path(source, syms, start, end, interval)
            if cache_path.is_file():
                try:
                    cached = pd.read_csv(cache_path, index_col=0, parse_dates=True)
                    cached = cached.apply(pd.to_numeric, errors="coerce")
                    if all(symbol in cached.columns for symbol in syms) and not cached.empty:
                        return cached.loc[:, syms]
                except Exception:  # noqa: BLE001 - fall through to refetch on corrupt cache
                    pass
        frame = adapter.fetch_prices(syms, start=start, end=end, interval=interval)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(cache_path)
        return frame

    def fetch_returns(
        self,
        source: str,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
        use_cache: bool = False,
    ) -> pd.DataFrame:
        """Fetch prices then compute simple periodic returns."""
        prices = self.fetch_prices(
            source, symbols, start=start, end=end, interval=interval, use_cache=use_cache
        )
        return prices_to_returns(prices)


def build_default_service(cache_dir: str | Path | None = None) -> MarketDataService:
    """Create a service pre-registered with sample, yfinance, stooq, FRED, and Frankfurter.

    ``CSVSource`` is intentionally not registered by default: local files are only
    exposed when an application explicitly registers a ``CSVSource`` instance.
    """
    service = MarketDataService(cache_dir=cache_dir)
    service.register(SampleSource())
    service.register(YFinanceSource())
    service.register(StooqSource())
    service.register(FREDSource())
    service.register(FrankfurterSource())
    return service


__all__ = [
    "CSVSource",
    "DataSourceError",
    "FREDSource",
    "FrankfurterSource",
    "MarketDataService",
    "MarketDataSource",
    "StooqSource",
    "UnknownSourceError",
    "YFinanceSource",
    "build_default_service",
]
