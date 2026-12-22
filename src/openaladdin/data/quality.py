"""Data-quality checks for wide price frames."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAD_Z_SCALE = 0.6745
MIN_OUTLIER_RETURNS = 10


@dataclass(frozen=True)
class SymbolQuality:
    """Per-symbol data-quality diagnostics.

    ``stale_observations`` counts prices equal to the previous valid price and
    ``max_stale_run`` is the longest run of identical consecutive prices
    (1 means no staleness). ``outlier_count`` flags returns whose modified
    z-score ``0.6745 * (r - median(r)) / MAD(r)`` exceeds ``outlier_threshold``
    where ``r`` is the daily log return between consecutive valid prices. At
    least ``MIN_OUTLIER_RETURNS`` returns (11 positive prices) and a positive
    MAD are required, otherwise no outliers are flagged. ``max_gap_days`` is the
    largest calendar-day gap between valid observations and ``large_gaps``
    counts gaps longer than the configured threshold.
    """

    symbol: str
    observations: int
    missing: int
    missing_pct: float
    first_date: pd.Timestamp | None
    last_date: pd.Timestamp | None
    latest_price: float | None
    non_positive: int
    stale_observations: int
    max_stale_run: int
    outlier_count: int
    max_gap_days: int
    large_gaps: int
    issues: tuple[str, ...]

    @property
    def has_issues(self) -> bool:
        return bool(self.issues)


@dataclass(frozen=True)
class DataQualityReport:
    """Aggregate data-quality report over a wide date-indexed price frame."""

    start: pd.Timestamp
    end: pd.Timestamp
    n_periods: int
    outlier_threshold: float
    max_gap_days_threshold: int
    symbols: tuple[SymbolQuality, ...]

    @property
    def clean(self) -> bool:
        return not any(symbol.has_issues for symbol in self.symbols)


def _prepare_price_frame(prices: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(prices, pd.DataFrame) or prices.empty:
        raise ValueError("prices must be a non-empty pandas DataFrame")
    if prices.shape[1] == 0:
        raise ValueError("prices must contain at least one column")
    frame = prices.copy()
    try:
        frame.index = pd.to_datetime(frame.index)
    except Exception as exc:  # noqa: BLE001 - normalize pandas date errors
        raise ValueError("prices index must contain dates") from exc
    if frame.index.tz is not None:
        frame.index = frame.index.tz_localize(None)
    if frame.index.isna().any():
        raise ValueError("prices index must not contain missing dates")
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    try:
        frame = frame.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("prices must contain numeric values") from exc
    if not all(str(column).strip() for column in frame.columns):
        raise ValueError("price column names must be non-empty")
    return frame


def _longest_run_of_equal(values: np.ndarray) -> tuple[int, int]:
    """Return ``(stale_observations, max_run_length)`` for consecutive values."""
    if values.size < 2:
        return 0, int(values.size)
    same = np.isclose(values[1:], values[:-1], rtol=1e-12, atol=0.0, equal_nan=False)
    stale = int(same.sum())
    longest = 1
    run = 1
    for flag in same:
        run = run + 1 if flag else 1
        if run > longest:
            longest = run
    return stale, longest


def assess_price_quality(
    prices: pd.DataFrame,
    *,
    outlier_threshold: float = 5.0,
    max_gap_days: int = 5,
) -> DataQualityReport:
    """Evaluate missing, stale, non-positive, outlier, and gap issues per symbol.

    ``outlier_threshold`` is the absolute modified z-score cutoff for daily log
    returns (requires MAD > 0; constant return series produce no outliers).
    ``max_gap_days`` is the largest tolerated calendar gap between valid prices.
    """
    if not np.isfinite(outlier_threshold) or outlier_threshold <= 0:
        raise ValueError("outlier_threshold must be a positive finite number")
    if not isinstance(max_gap_days, (int, np.integer)) or max_gap_days < 0:
        raise ValueError("max_gap_days must be a non-negative integer")

    frame = _prepare_price_frame(prices)
    n_periods = int(len(frame))
    start = pd.Timestamp(frame.index[0])
    end = pd.Timestamp(frame.index[-1])

    results: list[SymbolQuality] = []
    for column in frame.columns:
        symbol = str(column)
        series = frame[column]
        valid = series.dropna()
        values = valid.to_numpy(dtype=float)
        observations = int(values.size)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"prices for {symbol!r} must contain only finite values or NaN")
        missing = n_periods - observations
        missing_pct = (100.0 * missing / n_periods) if n_periods else 0.0
        non_positive = int(np.sum(values <= 0.0))
        stale_observations, max_stale_run = _longest_run_of_equal(values)

        outlier_count = 0
        positive = values[values > 0.0]
        if positive.size - 1 >= MIN_OUTLIER_RETURNS:
            log_returns = np.diff(np.log(positive))
            median = float(np.median(log_returns))
            mad = float(np.median(np.abs(log_returns - median)))
            if mad > 0.0:
                modified_z = MAD_Z_SCALE * (log_returns - median) / mad
                outlier_count = int(np.sum(np.abs(modified_z) > outlier_threshold))

        max_gap_observed = 0
        large_gaps = 0
        if observations >= 2:
            gaps = np.array(
                [
                    (end_ts - start_ts).total_seconds() / 86400.0
                    for start_ts, end_ts in zip(valid.index[:-1], valid.index[1:], strict=True)
                ],
                dtype=float,
            )
            max_gap_observed = int(round(float(np.max(gaps))))
            large_gaps = int(np.sum(gaps > max_gap_days))

        issues: list[str] = []
        if missing > 0:
            issues.append(f"{missing} missing observations ({missing_pct:.1f}%)")
        if non_positive > 0:
            issues.append(f"{non_positive} non-positive prices")
        if stale_observations > 0:
            issues.append(
                f"{stale_observations} unchanged prices (longest flat run {max_stale_run})"
            )
        if outlier_count > 0:
            issues.append(
                f"{outlier_count} outlier returns (|modified z| > {outlier_threshold:g})"
            )
        if large_gaps > 0:
            issues.append(
                f"{large_gaps} gaps longer than {max_gap_days} days (max {max_gap_observed})"
            )

        results.append(
            SymbolQuality(
                symbol=symbol,
                observations=observations,
                missing=missing,
                missing_pct=missing_pct,
                first_date=pd.Timestamp(valid.index[0]) if observations else None,
                last_date=pd.Timestamp(valid.index[-1]) if observations else None,
                latest_price=float(values[-1]) if observations else None,
                non_positive=non_positive,
                stale_observations=stale_observations,
                max_stale_run=max_stale_run,
                outlier_count=outlier_count,
                max_gap_days=max_gap_observed,
                large_gaps=large_gaps,
                issues=tuple(issues),
            )
        )

    return DataQualityReport(
        start=start,
        end=end,
        n_periods=n_periods,
        outlier_threshold=float(outlier_threshold),
        max_gap_days_threshold=int(max_gap_days),
        symbols=tuple(results),
    )
