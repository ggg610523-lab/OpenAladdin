"""Local CSV market-data adapter (wide format: date column + one column per symbol)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .base import (
    DataSourceError,
    MarketDataSource,
    finalize_price_frame,
    normalize_symbols,
)

_DATE_HINTS = {"date", "datetime", "timestamp", "time"}


class CSVSource(MarketDataSource):
    """Read wide-format prices from a local CSV file.

    The file must contain a date-like first column (or a column named in
    ``date_column``) followed by one column per symbol. The source is intended
    for offline research, custom feeds, and tests.
    """

    name = "csv"
    description = "Local wide-format CSV price file (offline research and custom feeds)"

    def __init__(self, path: str | Path, name: str = "csv", date_column: str | None = None) -> None:
        self.path = Path(path).expanduser()
        self.name = name
        self.date_column = date_column

    def fetch_prices(
        self,
        symbols: Sequence[str],
        start=None,
        end=None,
        interval: str = "1d",
    ) -> pd.DataFrame:
        syms = normalize_symbols(symbols)
        if not self.path.is_file():
            raise DataSourceError(f"CSV price file not found: {self.path}")
        try:
            frame = pd.read_csv(self.path, sep=None, engine="python")
        except Exception as exc:  # noqa: BLE001 - surface parse errors uniformly
            raise DataSourceError(f"could not read CSV price file {self.path}: {exc}") from exc
        if frame.empty or frame.shape[1] < 2:
            raise DataSourceError(f"CSV price file {self.path} has no usable price columns")

        date_col = self.date_column
        if date_col is None:
            first = str(frame.columns[0])
            if first.strip().lower() in _DATE_HINTS:
                date_col = frame.columns[0]
            else:
                date_col = frame.columns[0]
        if date_col not in frame.columns:
            raise DataSourceError(f"date column {date_col!r} not found in {self.path}")

        dates = pd.to_datetime(frame[date_col], errors="coerce")
        if dates.isna().all():
            raise DataSourceError(f"no parseable dates in column {date_col!r} of {self.path}")
        indexed = frame.drop(columns=[date_col]).copy()
        indexed.index = dates
        indexed = indexed[indexed.index.notna()]
        indexed.columns = [str(col).strip() for col in indexed.columns]
        indexed = indexed.apply(pd.to_numeric, errors="coerce")
        return finalize_price_frame(indexed, syms, start=start, end=end)
