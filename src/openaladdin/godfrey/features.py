"""Feature engineering for the Godfrey regime engine.

Godfrey treats observable market features as emissions of a hidden regime
process.  The baseline feature set is:

* ``return`` — one-step log return ``ln(P_t / P_{t-1})``.
* ``volatility`` — rolling standard deviation (``ddof=0``) of log returns over
  ``window`` observations.
* ``momentum`` — rolling sum of log returns over ``window`` observations, i.e.
  ``ln(P_t / P_{t-window})``.

Optional ``volume`` (log volume relative to its rolling mean) and ``sentiment``
level series may be supplied when available.  The first ``window`` rows are
warm-up rows and are dropped.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

MIN_OBSERVATIONS = 80
BASE_FEATURES = ("return", "volatility", "momentum")


def clean_prices(
    prices: pd.Series | Sequence[float],
    symbol: str | None = None,
    *,
    min_observations: int = MIN_OBSERVATIONS,
) -> pd.Series:
    """Coerce a price sequence/Series into a clean, sorted, positive Series.

    Non-datetime indexes are mapped to business-day dates ending today.  Missing
    values are dropped, duplicate dates keep the last value, and non-finite or
    non-positive prices raise ``ValueError``.
    """
    if not isinstance(min_observations, (int, np.integer)) or min_observations < 1:
        raise ValueError("min_observations must be a positive integer")
    if isinstance(prices, pd.Series):
        series = prices.copy()
        if not isinstance(series.index, pd.DatetimeIndex):
            dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(series))
            series.index = dates
        else:
            if series.index.tz is not None:
                series.index = series.index.tz_convert("UTC").tz_localize(None)
        series = series.apply(pd.to_numeric, errors="coerce")
        series = series[~series.index.duplicated(keep="last")].sort_index()
        series = series.dropna()
    else:
        values = np.asarray(prices, dtype=float)
        if values.ndim != 1:
            raise ValueError("prices must be a 1-D sequence or pandas Series")
        dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=values.size)
        series = pd.Series(values, index=dates, dtype=float).dropna()
    if series.empty:
        raise ValueError("price history is empty")
    arr = series.to_numpy(dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("prices must contain only finite values")
    if np.any(arr <= 0.0):
        raise ValueError("prices must be strictly positive")
    if len(series) < int(min_observations):
        raise ValueError(
            f"at least {int(min_observations)} price observations are required "
            f"(got {len(series)})"
        )
    if symbol is not None:
        series.name = symbol
    return series


def _align_optional(
    values: Sequence[float] | pd.Series | None,
    index: pd.DatetimeIndex,
    name: str,
) -> np.ndarray | None:
    if values is None:
        return None
    if isinstance(values, pd.Series):
        series = values.copy()
        if isinstance(series.index, pd.DatetimeIndex):
            if series.index.tz is not None:
                series.index = series.index.tz_convert("UTC").tz_localize(None)
            series = series[~series.index.duplicated(keep="last")].sort_index()
            series = series.reindex(index)
        arr = series.to_numpy(dtype=float)
    else:
        arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size != len(index):
        raise ValueError(f"{name} must have the same length as prices ({len(index)})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def validate_window(window: int) -> int:
    if not isinstance(window, (int, np.integer)) or window < 2:
        raise ValueError("window must be an integer >= 2")
    return int(window)


def build_features(
    prices: pd.Series | Sequence[float],
    window: int = 10,
    volume: Sequence[float] | pd.Series | None = None,
    sentiment: Sequence[float] | pd.Series | None = None,
    *,
    min_observations: int = MIN_OBSERVATIONS,
    symbol: str | None = None,
) -> pd.DataFrame:
    """Build aligned regime features from a price history.

    Parameters
    ----------
    prices:
        Strictly positive price series/sequence with at least
        ``min_observations`` entries (default 80).
    window:
        Rolling window (>= 2) for volatility and momentum.
    volume, sentiment:
        Optional series aligned by date (if a datetime-indexed Series) or by
        position.  Volume must be strictly positive; it is converted to log
        volume relative to its rolling mean.  Sentiment is used as provided.

    Returns
    -------
    pandas.DataFrame
        Indexed by date with columns ``return``, ``volatility``, ``momentum``
        and any supplied ``volume`` / ``sentiment`` columns.  Warm-up rows with
        missing values are dropped.
    """
    win = validate_window(window)
    history = clean_prices(prices, symbol=symbol, min_observations=min_observations)
    index = pd.DatetimeIndex(history.index)
    log_prices = np.log(history.to_numpy(dtype=float))
    log_returns = pd.Series(log_prices, index=index, dtype=float).diff()

    frame = pd.DataFrame(index=index)
    frame["return"] = log_returns
    frame["volatility"] = log_returns.rolling(win, min_periods=win).std(ddof=0)
    frame["momentum"] = log_returns.rolling(win, min_periods=win).sum()

    volume_arr = _align_optional(volume, index, "volume")
    if volume_arr is not None:
        if np.any(volume_arr <= 0.0):
            raise ValueError("volume must be strictly positive")
        log_volume = pd.Series(np.log(volume_arr), index=index, dtype=float)
        volume_baseline = log_volume.rolling(win, min_periods=win).mean()
        frame["volume"] = log_volume - volume_baseline

    sentiment_arr = _align_optional(sentiment, index, "sentiment")
    if sentiment_arr is not None:
        frame["sentiment"] = pd.Series(sentiment_arr, index=index, dtype=float)

    feature_columns = [
        "return",
        "volatility",
        "momentum",
        *(["volume"] if volume_arr is not None else []),
        *(["sentiment"] if sentiment_arr is not None else []),
    ]
    frame = frame[feature_columns].dropna(how="any")
    if len(frame) < 2:
        raise ValueError("not enough observations remain after feature warm-up")
    return frame
