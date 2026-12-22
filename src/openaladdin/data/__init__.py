"""Market data adapters and retrieval service."""

from __future__ import annotations

from .base import (
    DataSourceError,
    DataSourceUnavailableError,
    MarketDataSource,
    SymbolNotFoundError,
    UnknownSourceError,
    finalize_price_frame,
    normalize_symbols,
    prices_to_returns,
    to_timestamp,
)
from .csv_source import CSVSource
from .frankfurter_source import FrankfurterSource
from .fred_source import FREDSource
from .quality import DataQualityReport, SymbolQuality, assess_price_quality
from .sample_source import SampleSource
from .service import MarketDataService, build_default_service
from .stooq_source import StooqSource
from .yfinance_source import YFinanceSource

__all__ = [
    "CSVSource",
    "DataQualityReport",
    "DataSourceError",
    "DataSourceUnavailableError",
    "FREDSource",
    "FrankfurterSource",
    "MarketDataService",
    "MarketDataSource",
    "SampleSource",
    "StooqSource",
    "SymbolNotFoundError",
    "SymbolQuality",
    "UnknownSourceError",
    "YFinanceSource",
    "assess_price_quality",
    "build_default_service",
    "finalize_price_frame",
    "normalize_symbols",
    "prices_to_returns",
    "to_timestamp",
]
