"""Deterministic offline demo price source (synthetic data, not real prices)."""

from __future__ import annotations

import zlib
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .base import (
    DataSourceError,
    MarketDataSource,
    finalize_price_frame,
    normalize_symbols,
    to_timestamp,
)

# symbol -> (base price at 2015-01-02, annualized drift, annualized volatility)
_PRESETS: dict[str, tuple[float, float, float]] = {
    "AAPL": (185.0, 0.09, 0.24),
    "MSFT": (370.0, 0.11, 0.22),
    "SPY": (470.0, 0.08, 0.16),
    "AGG": (95.0, 0.02, 0.05),
    "TSLA": (220.0, 0.05, 0.55),
    "NVDA": (90.0, 0.20, 0.45),
}
_DEFAULT_PARAMS = (100.0, 0.07, 0.25)
_ANCHOR = pd.Timestamp("2015-01-02")


class SampleSource(MarketDataSource):
    """Generate deterministic synthetic price history for offline demos and tests.

    Prices are simulated from a per-symbol seeded geometric random walk and are
    **not real market data**. Any ticker is accepted: known demo tickers use
    curated base/drift/volatility presets, others fall back to generic parameters.
    """

    name = "sample"
    description = "Built-in deterministic synthetic demo prices (offline; not real market data)"

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        syms = normalize_symbols(symbols)
        if interval != "1d":
            raise ValueError("sample source supports interval='1d' only")
        end_ts = to_timestamp(end, "end") or pd.Timestamp.today().normalize()
        start_ts = to_timestamp(start, "start") or (end_ts - pd.Timedelta(days=3 * 365))
        if start_ts > end_ts:
            raise ValueError("start date must be on or before end date")

        anchor = min(_ANCHOR, start_ts)
        dates = pd.bdate_range(anchor, end_ts)
        if dates.empty or end_ts < anchor:
            raise DataSourceError("no sample data available for the requested date range")

        columns: dict[str, np.ndarray] = {}
        for symbol in syms:
            base, annual_return, annual_vol = _PRESETS.get(symbol.upper(), _DEFAULT_PARAMS)
            seed = zlib.crc32(symbol.upper().encode("utf-8"))
            rng = np.random.default_rng(seed)
            daily = rng.normal(annual_return / 252.0, annual_vol / np.sqrt(252.0), size=len(dates))
            columns[symbol] = np.round(base * np.exp(np.cumsum(daily)), 4)

        frame = pd.DataFrame(columns, index=dates)
        return finalize_price_frame(frame, syms, start=start, end=end)
