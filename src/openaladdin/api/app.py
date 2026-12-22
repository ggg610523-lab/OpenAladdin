"""FastAPI application exposing OpenALADDIN analytics as a programmatic API."""

from __future__ import annotations

import hmac
import logging
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..config import settings
from ..data import (
    DataSourceError,
    DataSourceUnavailableError,
    MarketDataService,
    SymbolNotFoundError,
    UnknownSourceError,
    assess_price_quality,
    build_default_service,
    normalize_symbols,
    to_timestamp,
)
from ..fixed_income import bond_analytics
from ..forecast import backtest_forecast, forecast_prices
from ..optimization import efficient_frontier, mean_variance_optimize
from ..performance import (
    alpha_beta,
    annualized_return,
    annualized_volatility,
    brinson_fachler,
    cumulative_return,
    information_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    tracking_error,
)
from ..portfolio import Portfolio, Position
from ..risk import (
    component_risk_contributions,
    covariance_from_returns_or_given,
    drawdown_analysis,
    ewma_covariance,
    historical_expected_shortfall,
    historical_replay,
    historical_var,
    monte_carlo_expected_shortfall,
    monte_carlo_var,
    parametric_expected_shortfall,
    parametric_var,
    portfolio_volatility,
    sample_covariance,
    shrink_covariance,
    stress_test,
)
from .schemas import (
    AttributionRequest,
    AttributionResponse,
    BacktestRecordResponse,
    BacktestRequest,
    BacktestResponse,
    BenchmarkMetrics,
    BondRequest,
    BondResponse,
    ContributionsRequest,
    ContributionsResponse,
    CovarianceRequest,
    CovarianceResponse,
    DataQualityRequest,
    DataQualityResponse,
    DataSourceInfo,
    DataSourcesResponse,
    DrawdownRequest,
    DrawdownResponse,
    ExposureGroup,
    ForecastDiagnostics,
    ForecastRequest,
    ForecastResponse,
    FrontierPoint,
    FrontierRequest,
    FrontierResponse,
    OptimizationRequest,
    OptimizationResponse,
    PerformanceRequest,
    PerformanceResponse,
    PortfolioPositionResponse,
    PortfolioRequest,
    PortfolioResponse,
    PricesRequest,
    PricesResponse,
    ReturnsRequest,
    ReturnsResponse,
    RiskRequest,
    RiskResponse,
    StressRequest,
    StressResponse,
    StressScenarioResult,
    SymbolQualityResponse,
)

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger("openaladdin.api")
audit_logger = logging.getLogger("openaladdin.api.audit")

app = FastAPI(
    title="OpenALADDIN API",
    version=__version__,
    description=(
        "Open-source investment management and risk analytics API. "
        "Independent educational project, not affiliated with BlackRock."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = {}
_RATE_WINDOW_SECONDS = 60.0


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limiter state (useful in tests)."""
    with _rate_lock:
        _rate_buckets.clear()


def _api_key_valid(request: Request, expected: str) -> bool:
    supplied = request.headers.get("x-api-key", "").strip()
    if not supplied:
        authorization = request.headers.get("authorization", "").strip()
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
    return bool(supplied) and hmac.compare_digest(supplied, expected)


@app.middleware("http")
async def api_protection_middleware(request: Request, call_next):
    """Optional API-key auth and per-client sliding-window rate limiting for /api/*."""
    if not request.url.path.startswith("/api/"):
        return await call_next(request)

    if settings.api_key and not _api_key_valid(request, settings.api_key):
        return JSONResponse(
            status_code=401,
            content={"detail": "Invalid or missing API key"},
            headers={"WWW-Authenticate": "Bearer"},
        )

    limit = settings.rate_limit_per_minute
    if limit > 0:
        client_host = request.client.host if request.client else "unknown"
        now = time.monotonic()
        with _rate_lock:
            bucket = _rate_buckets.setdefault(client_host, deque())
            cutoff = now - _RATE_WINDOW_SECONDS
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                retry_after = max(1, int(_RATE_WINDOW_SECONDS - (now - bucket[0])) + 1)
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded; try again shortly"},
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

    return await call_next(request)


@app.middleware("http")
async def audit_log_middleware(request: Request, call_next):
    """Write one structured audit log line per API request (method, path, status, latency)."""
    if not request.url.path.startswith("/api/"):
        return await call_next(request)

    client_host = request.client.host if request.client else "unknown"
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        audit_logger.exception(
            "api_request method=%s path=%s status=500 client=%s",
            request.method,
            request.url.path,
            client_host,
        )
        raise
    duration_ms = (time.perf_counter() - started) * 1000.0
    audit_logger.info(
        "api_request method=%s path=%s status=%d duration_ms=%.1f client=%s",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        client_host,
    )
    return response


_default_data_service = build_default_service(cache_dir=settings.cache_dir)


def get_data_service() -> MarketDataService:
    """FastAPI dependency returning the process-wide market data service."""
    return _default_data_service


def _optional_matrix(value: list[list[float]] | None) -> np.ndarray | None:
    return None if value is None else np.asarray(value, dtype=float)


def _format_dates(index: pd.Index) -> list[str]:
    has_time = any(
        getattr(ts, "hour", 0) or getattr(ts, "minute", 0) or getattr(ts, "second", 0)
        for ts in index
    )
    fmt = "%Y-%m-%dT%H:%M:%S" if has_time else "%Y-%m-%d"
    return [pd.Timestamp(ts).strftime(fmt) for ts in index]


def _column_values(series: pd.Series) -> list[float | None]:
    return [None if pd.isna(value) else float(value) for value in series.tolist()]


def _load_price_history(
    service: MarketDataService,
    *,
    symbol: str,
    source: str,
    lookback_days: int,
    end: str | None,
    use_cache: bool = False,
) -> pd.Series:
    end_ts = to_timestamp(end, "end") or pd.Timestamp.today().normalize()
    start_ts = end_ts - pd.Timedelta(days=lookback_days)
    frame = service.fetch_prices(
        source=source,
        symbols=[symbol],
        start=start_ts.strftime("%Y-%m-%d"),
        end=end_ts.strftime("%Y-%m-%d"),
        use_cache=use_cache,
    )
    return frame[symbol].dropna()


@app.exception_handler(ValueError)
async def handle_value_error(_: Request, exc: ValueError) -> JSONResponse:
    """Map analytical/input errors from the engine to HTTP 422."""
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(UnknownSourceError)
async def handle_unknown_source(_: Request, exc: UnknownSourceError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(SymbolNotFoundError)
async def handle_symbol_not_found(_: Request, exc: SymbolNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": str(exc)})


@app.exception_handler(DataSourceUnavailableError)
async def handle_source_unavailable(_: Request, exc: DataSourceUnavailableError) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(DataSourceError)
async def handle_data_source_error(_: Request, exc: DataSourceError) -> JSONResponse:
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/ui/")


@app.get("/api/v1/info", tags=["meta"])
def api_info() -> dict:
    return {
        "service": "openaladdin",
        "version": __version__,
        "docs": "/docs",
        "ui": "/ui/",
        "api_prefix": "/api/v1",
    }


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok", "env": settings.env, "version": __version__}


@app.get("/api/v1/data/sources", response_model=DataSourcesResponse, tags=["data"])
def data_sources(service: MarketDataService = Depends(get_data_service)) -> DataSourcesResponse:
    """List registered market data sources and whether they are usable locally."""
    return DataSourcesResponse(
        sources=[DataSourceInfo.model_validate(info) for info in service.source_info()]
    )


@app.post("/api/v1/data/prices", response_model=PricesResponse, tags=["data"])
def data_prices(
    payload: PricesRequest,
    service: MarketDataService = Depends(get_data_service),
) -> PricesResponse:
    """Fetch historical close prices from yfinance, stooq, FRED, or a registered CSV source."""
    frame = service.fetch_prices(
        source=payload.source,
        symbols=payload.symbols,
        start=payload.start,
        end=payload.end,
        interval=payload.interval,
        use_cache=payload.use_cache,
    )
    return PricesResponse(
        source=payload.source,
        symbols=[str(col) for col in frame.columns],
        interval=payload.interval,
        dates=_format_dates(frame.index),
        prices={str(col): _column_values(frame[col]) for col in frame.columns},
    )


@app.post("/api/v1/data/returns", response_model=ReturnsResponse, tags=["data"])
def data_returns(
    payload: ReturnsRequest,
    service: MarketDataService = Depends(get_data_service),
) -> ReturnsResponse:
    """Fetch prices and return simple periodic returns aligned across symbols."""
    frame = service.fetch_returns(
        source=payload.source,
        symbols=payload.symbols,
        start=payload.start,
        end=payload.end,
        interval=payload.interval,
        use_cache=payload.use_cache,
    )
    return ReturnsResponse(
        source=payload.source,
        symbols=[str(col) for col in frame.columns],
        interval=payload.interval,
        dates=_format_dates(frame.index),
        returns={str(col): _column_values(frame[col]) for col in frame.columns},
    )


@app.post("/api/v1/data/quality", response_model=DataQualityResponse, tags=["data"])
def data_quality(
    payload: DataQualityRequest,
    service: MarketDataService = Depends(get_data_service),
) -> DataQualityResponse:
    """Assess missing, stale, non-positive, outlier, and gap issues in a price frame."""
    source: str | None = None
    if payload.prices is not None and payload.dates is not None:
        if not payload.prices:
            raise ValueError("prices must include at least one symbol column")
        lengths = {len(values) for values in payload.prices.values()}
        if lengths != {len(payload.dates)}:
            raise ValueError("dates and each prices column must have the same length")
        try:
            index = pd.to_datetime(payload.dates)
        except Exception as exc:  # noqa: BLE001 - normalize pandas date errors
            raise ValueError("dates must contain valid dates") from exc
        frame = pd.DataFrame(payload.prices, index=index)
    else:
        frame = service.fetch_prices(
            source=payload.source,
            symbols=payload.symbols or [],
            start=payload.start,
            end=payload.end,
            interval=payload.interval,
            use_cache=payload.use_cache,
        )
        source = payload.source

    report = assess_price_quality(
        frame,
        outlier_threshold=payload.outlier_threshold,
        max_gap_days=payload.max_gap_days,
    )
    return DataQualityResponse(
        source=source,
        start_date=_format_dates([report.start])[0],
        end_date=_format_dates([report.end])[0],
        n_periods=report.n_periods,
        outlier_threshold=report.outlier_threshold,
        max_gap_days_threshold=report.max_gap_days_threshold,
        clean=report.clean,
        symbols=[
            SymbolQualityResponse(
                symbol=item.symbol,
                observations=item.observations,
                missing=item.missing,
                missing_pct=item.missing_pct,
                first_date=_format_dates([item.first_date])[0] if item.first_date is not None else None,
                last_date=_format_dates([item.last_date])[0] if item.last_date is not None else None,
                latest_price=item.latest_price,
                non_positive=item.non_positive,
                stale_observations=item.stale_observations,
                max_stale_run=item.max_stale_run,
                outlier_count=item.outlier_count,
                max_gap_days=item.max_gap_days,
                large_gaps=item.large_gaps,
                issues=list(item.issues),
                clean=not item.has_issues,
            )
            for item in report.symbols
        ],
    )


@app.post("/api/v1/forecast/stock", response_model=ForecastResponse, tags=["forecast"])
def forecast_stock(
    payload: ForecastRequest,
    service: MarketDataService = Depends(get_data_service),
) -> ForecastResponse:
    """Simulate a future price distribution for a stock/ETF from historical prices.

    Statistical scenario simulation only — not investment advice or a guarantee.
    """
    symbol = normalize_symbols([payload.symbol])[0]
    prices = _load_price_history(
        service,
        symbol=symbol,
        source=payload.source,
        lookback_days=payload.lookback_days,
        end=payload.end,
        use_cache=payload.use_cache,
    )
    result = forecast_prices(
        prices,
        horizon=payload.horizon,
        model=payload.model,
        confidence=payload.confidence,
        n_sims=payload.n_sims,
        seed=payload.seed,
        symbol=symbol,
    )
    return ForecastResponse(
        symbol=symbol,
        source=payload.source,
        model=result.model,
        horizon=result.horizon,
        confidence=result.confidence,
        n_sims=result.n_sims,
        seed=result.seed,
        last_price=result.last_price,
        as_of=_format_dates([result.as_of])[0],
        history_dates=_format_dates(result.history.index),
        history_prices=[float(v) for v in result.history.to_numpy()],
        forecast_dates=_format_dates(result.forecast_dates),
        forecast_mean=[float(v) for v in result.mean],
        forecast_median=[float(v) for v in result.median],
        forecast_lower=[float(v) for v in result.lower],
        forecast_upper=[float(v) for v in result.upper],
        diagnostics=ForecastDiagnostics(
            annualized_return=result.annualized_return,
            annualized_volatility=result.annualized_volatility,
            expected_price=result.expected_price,
            expected_return=result.expected_return,
            probability_up=result.probability_up,
            lower_end=float(result.lower[-1]),
            upper_end=float(result.upper[-1]),
            observations=len(result.history),
            as_of=_format_dates([result.as_of])[0],
        ),
    )


@app.post("/api/v1/forecast/backtest", response_model=BacktestResponse, tags=["forecast"])
def forecast_backtest_endpoint(
    payload: BacktestRequest,
    service: MarketDataService = Depends(get_data_service),
) -> BacktestResponse:
    """Rolling-origin backtest of a price forecast model on historical data.

    Reports point-forecast error (MAPE) against a naive last-price baseline,
    directional accuracy, and empirical confidence-band coverage.
    """
    symbol = normalize_symbols([payload.symbol])[0]
    prices = _load_price_history(
        service,
        symbol=symbol,
        source=payload.source,
        lookback_days=payload.lookback_days,
        end=payload.end,
        use_cache=payload.use_cache,
    )
    result = backtest_forecast(
        prices,
        horizon=payload.horizon,
        model=payload.model,
        confidence=payload.confidence,
        n_sims=payload.n_sims,
        seed=payload.seed,
        step=payload.step,
        max_windows=payload.max_windows,
        min_train_observations=payload.min_train_observations,
        symbol=symbol,
    )
    return BacktestResponse(
        symbol=symbol,
        source=payload.source,
        model=result.model,
        horizon=result.horizon,
        confidence=result.confidence,
        n_sims=result.n_sims,
        seed=result.seed,
        step=result.step,
        max_windows=result.max_windows,
        n_windows=result.n_windows,
        mape=result.mape,
        median_ape=result.median_ape,
        baseline_mape=result.baseline_mape,
        directional_accuracy=result.directional_accuracy,
        interval_coverage=result.interval_coverage,
        mean_interval_width=result.mean_interval_width,
        records=[
            BacktestRecordResponse(
                origin_date=_format_dates([record.origin_date])[0],
                target_date=_format_dates([record.target_date])[0],
                last_price=record.last_price,
                realized_price=record.realized_price,
                predicted_mean=record.predicted_mean,
                predicted_median=record.predicted_median,
                lower=record.lower,
                upper=record.upper,
                in_band=record.in_band,
                direction_correct=record.direction_correct,
                abs_pct_error=record.abs_pct_error,
                baseline_abs_pct_error=record.baseline_abs_pct_error,
            )
            for record in result.records
        ],
    )


@app.post("/api/v1/risk/var", response_model=RiskResponse, tags=["risk"])
def risk_var(payload: RiskRequest) -> RiskResponse:
    """Compute VaR and Expected Shortfall (parametric, historical, or Monte Carlo)."""
    weights = np.asarray(payload.weights, dtype=float)
    returns = _optional_matrix(payload.returns)
    covariance = covariance_from_returns_or_given(returns, _optional_matrix(payload.covariance))
    mean_returns = None if payload.mean_returns is None else np.asarray(payload.mean_returns, dtype=float)

    if payload.method == "parametric":
        var = parametric_var(
            weights,
            covariance,
            confidence=payload.confidence,
            horizon=payload.horizon,
            portfolio_value=payload.portfolio_value,
            mean_returns=mean_returns,
        )
        es = parametric_expected_shortfall(
            weights,
            covariance,
            confidence=payload.confidence,
            horizon=payload.horizon,
            portfolio_value=payload.portfolio_value,
            mean_returns=mean_returns,
        )
    elif payload.method == "historical":
        if returns is None:
            raise ValueError("historical method requires the returns matrix")
        var = historical_var(
            returns,
            weights,
            confidence=payload.confidence,
            horizon=payload.horizon,
            portfolio_value=payload.portfolio_value,
        )
        es = historical_expected_shortfall(
            returns,
            weights,
            confidence=payload.confidence,
            horizon=payload.horizon,
            portfolio_value=payload.portfolio_value,
        )
    else:
        var = monte_carlo_var(
            weights,
            covariance,
            confidence=payload.confidence,
            horizon=payload.horizon,
            portfolio_value=payload.portfolio_value,
            n_sims=payload.n_sims,
            seed=payload.seed,
            mean_returns=mean_returns,
        )
        es = monte_carlo_expected_shortfall(
            weights,
            covariance,
            confidence=payload.confidence,
            horizon=payload.horizon,
            portfolio_value=payload.portfolio_value,
            n_sims=payload.n_sims,
            seed=payload.seed,
            mean_returns=mean_returns,
        )

    return RiskResponse(
        method=payload.method,
        var=float(var),
        expected_shortfall=float(es),
        volatility=portfolio_volatility(weights, covariance),
        confidence=payload.confidence,
        horizon=payload.horizon,
        portfolio_value=payload.portfolio_value,
    )


@app.post("/api/v1/risk/contributions", response_model=ContributionsResponse, tags=["risk"])
def risk_contributions(payload: ContributionsRequest) -> ContributionsResponse:
    """Decompose portfolio volatility into per-asset marginal and component contributions."""
    weights = np.asarray(payload.weights, dtype=float)
    returns = _optional_matrix(payload.returns)
    covariance = covariance_from_returns_or_given(returns, _optional_matrix(payload.covariance))
    result = component_risk_contributions(weights, covariance)
    return ContributionsResponse(
        volatility=result.volatility,
        marginal=result.marginal.tolist(),
        component=result.component.tolist(),
        percent=result.percent.tolist(),
    )


@app.post("/api/v1/risk/covariance", response_model=CovarianceResponse, tags=["risk"])
def risk_covariance(payload: CovarianceRequest) -> CovarianceResponse:
    """Estimate covariance from historical returns (sample, EWMA, or diagonal shrinkage)."""
    returns = np.asarray(payload.returns, dtype=float)
    if payload.method == "sample":
        covariance = sample_covariance(returns)
    elif payload.method == "ewma":
        covariance = ewma_covariance(returns, decay=payload.decay)
    else:
        covariance = shrink_covariance(returns, delta=payload.delta)
    return CovarianceResponse(
        method=payload.method,
        n_periods=int(returns.shape[0]),
        n_assets=int(covariance.shape[0]),
        covariance=covariance.tolist(),
        volatilities=np.sqrt(np.diag(covariance)).tolist(),
    )


def _resolve_drawdown_returns(payload: DrawdownRequest) -> np.ndarray:
    if payload.returns is not None:
        return np.asarray(payload.returns, dtype=float)
    if payload.asset_returns is None or payload.weights is None:
        raise ValueError("provide either returns or both asset_returns and weights")
    matrix = np.asarray(payload.asset_returns, dtype=float)
    weights = np.asarray(payload.weights, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("asset_returns must be a 2-D array of shape (n_periods, n_assets)")
    if weights.ndim != 1 or weights.size != matrix.shape[1]:
        raise ValueError(
            f"weights length {weights.size} does not match asset_returns assets {matrix.shape[1]}"
        )
    combined = matrix @ weights
    if not np.all(np.isfinite(combined)):
        raise ValueError("portfolio returns must contain only finite values")
    return combined


@app.post("/api/v1/risk/drawdown", response_model=DrawdownResponse, tags=["risk"])
def risk_drawdown(payload: DrawdownRequest) -> DrawdownResponse:
    """Drawdown statistics for a portfolio return series (direct or weighted assets)."""
    series = _resolve_drawdown_returns(payload)
    result = drawdown_analysis(series)
    return DrawdownResponse(
        max_drawdown=result.max_drawdown,
        avg_drawdown=result.avg_drawdown,
        max_drawdown_duration=result.max_drawdown_duration,
        current_drawdown=result.current_drawdown,
        drawdown_series=[float(value) for value in result.drawdown_series],
    )


@app.post("/api/v1/risk/stress", response_model=StressResponse, tags=["risk"])
def risk_stress(payload: StressRequest) -> StressResponse:
    """Evaluate deterministic shock scenarios and/or worst-case historical replay."""
    weights = np.asarray(payload.weights, dtype=float)
    results = []
    if payload.scenarios:
        scenario_arrays = {
            name: np.asarray(shocks, dtype=float)
            for name, shocks in payload.scenarios.items()
        }
        results.extend(
            stress_test(weights, scenario_arrays, portfolio_value=payload.portfolio_value)
        )
    if payload.returns is not None and payload.replay_window is not None:
        returns = np.asarray(payload.returns, dtype=float)
        results.extend(
            historical_replay(
                returns,
                weights,
                payload.replay_window,
                portfolio_value=payload.portfolio_value,
            )
        )
    return StressResponse(
        results=[
            StressScenarioResult(
                scenario=result.scenario,
                pnl=result.pnl,
                loss=result.loss,
                portfolio_return=result.portfolio_return,
            )
            for result in results
        ]
    )


@app.post("/api/v1/performance/metrics", response_model=PerformanceResponse, tags=["performance"])
def performance_metrics(payload: PerformanceRequest) -> PerformanceResponse:
    """Return, risk-adjusted, drawdown, and optional benchmark-relative metrics."""
    returns = np.asarray(payload.returns, dtype=float)
    periods = payload.periods_per_year
    sortino = sortino_ratio(
        returns, risk_free_rate=payload.risk_free_rate, periods_per_year=periods
    )
    benchmark_metrics = None
    if payload.benchmark_returns is not None:
        benchmark = np.asarray(payload.benchmark_returns, dtype=float)
        if benchmark.size != returns.size:
            raise ValueError("returns and benchmark_returns must have the same length")
        ab = alpha_beta(
            returns,
            benchmark,
            risk_free_rate=payload.risk_free_rate,
            periods_per_year=periods,
        )
        active = returns - benchmark
        benchmark_metrics = BenchmarkMetrics(
            tracking_error=tracking_error(active, periods_per_year=periods),
            information_ratio=information_ratio(active, periods_per_year=periods),
            alpha=ab.alpha,
            beta=ab.beta,
            r_squared=ab.r_squared,
        )
    return PerformanceResponse(
        cumulative_return=cumulative_return(returns),
        annualized_return=annualized_return(returns, periods_per_year=periods),
        annualized_volatility=annualized_volatility(returns, periods_per_year=periods),
        sharpe_ratio=sharpe_ratio(
            returns, risk_free_rate=payload.risk_free_rate, periods_per_year=periods
        ),
        sortino_ratio=float(sortino) if np.isfinite(sortino) else None,
        max_drawdown=max_drawdown(returns),
        risk_free_rate=payload.risk_free_rate,
        periods_per_year=periods,
        observations=int(returns.size),
        benchmark=benchmark_metrics,
    )


@app.post("/api/v1/performance/attribution", response_model=AttributionResponse, tags=["performance"])
def performance_attribution(payload: AttributionRequest) -> AttributionResponse:
    """Single-period Brinson–Fachler attribution (allocation, selection, interaction)."""
    result = brinson_fachler(
        payload.portfolio_weights,
        payload.benchmark_weights,
        payload.portfolio_returns,
        payload.benchmark_returns,
    )
    records = result.table.reset_index().to_dict(orient="records")
    clean_records = [
        {k: (float(v) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in row.items()}
        for row in records
    ]
    return AttributionResponse(
        table=clean_records,
        total_allocation=result.total_allocation,
        total_selection=result.total_selection,
        total_interaction=result.total_interaction,
        total_effect=result.total_effect,
        portfolio_return=result.portfolio_return,
        benchmark_return=result.benchmark_return,
        active_return=result.active_return,
    )


@app.post("/api/v1/portfolio/value", response_model=PortfolioResponse, tags=["portfolio"])
def portfolio_value(payload: PortfolioRequest) -> PortfolioResponse:
    """Value positions plus cash, compute NAV weights, and aggregate exposures."""
    portfolio = Portfolio(name=payload.name, cash=payload.cash)
    for item in payload.positions:
        symbol = normalize_symbols([item.symbol])[0]
        portfolio.add_position(
            Position(
                symbol=symbol,
                quantity=item.quantity,
                price=item.price,
                asset_class=item.asset_class,
                sector=item.sector,
                currency=item.currency,
            )
        )
    nav = portfolio.nav
    if not np.isfinite(nav):
        raise ValueError("portfolio NAV must be finite")
    weights = portfolio.weights()
    symbol_weights = dict(zip(portfolio.symbols(), [float(w) for w in weights], strict=True))

    exposures: list[ExposureGroup] = []
    for dimension in ("asset_class", "sector", "currency"):
        values = portfolio.exposures(by=dimension)
        exposures.append(
            ExposureGroup(
                dimension=dimension,
                values={key: float(value) for key, value in values.items()},
                weights={key: float(value) / nav for key, value in values.items()},
            )
        )

    return PortfolioResponse(
        name=portfolio.name,
        cash=portfolio.cash,
        positions_value=portfolio.positions_value,
        nav=nav,
        positions=[
            PortfolioPositionResponse(
                symbol=position.symbol,
                quantity=position.quantity,
                price=position.price,
                market_value=position.market_value,
                weight=symbol_weights[position.symbol],
                asset_class=position.asset_class,
                sector=position.sector,
                currency=position.currency,
            )
            for position in portfolio.positions.values()
        ],
        exposures=exposures,
    )


@app.post("/api/v1/fixed-income/bond", response_model=BondResponse, tags=["fixed-income"])
def fixed_income_bond(payload: BondRequest) -> BondResponse:
    """Price a bullet bond and compute duration, convexity, and DV01."""
    result = bond_analytics(
        face=payload.face,
        coupon_rate=payload.coupon_rate,
        ytm=payload.ytm,
        maturity_years=payload.maturity_years,
        frequency=payload.frequency,
    )
    return BondResponse(
        price=result.price,
        ytm=result.ytm,
        macaulay_duration=result.macaulay_duration,
        modified_duration=result.modified_duration,
        convexity=result.convexity,
        dv01=result.dv01,
    )


@app.post("/api/v1/optimization/mean-variance", response_model=OptimizationResponse, tags=["optimization"])
def optimization_mean_variance(payload: OptimizationRequest) -> OptimizationResponse:
    """Constrained mean-variance optimization."""
    result = mean_variance_optimize(
        np.asarray(payload.mu, dtype=float),
        np.asarray(payload.cov, dtype=float),
        risk_aversion=payload.risk_aversion,
        bounds=payload.bounds,
        target_return=payload.target_return,
    )
    return OptimizationResponse(
        weights=result.weights.tolist(),
        expected_return=result.expected_return,
        volatility=result.volatility,
        risk_aversion=result.risk_aversion,
        success=result.success,
        message=result.message,
    )


@app.post("/api/v1/optimization/efficient-frontier", response_model=FrontierResponse, tags=["optimization"])
def optimization_frontier(payload: FrontierRequest) -> FrontierResponse:
    """Approximate mean-variance efficient frontier."""
    frame = efficient_frontier(
        np.asarray(payload.mu, dtype=float),
        np.asarray(payload.cov, dtype=float),
        n_points=payload.n_points,
        bounds=payload.bounds,
        risk_aversion_min=payload.risk_aversion_min,
        risk_aversion_max=payload.risk_aversion_max,
    )
    points = [
        FrontierPoint(
            risk_aversion=float(row.risk_aversion),
            expected_return=float(row.expected_return),
            volatility=float(row.volatility),
            weights=[float(x) for x in row.weights],
        )
        for row in frame.itertuples(index=False)
    ]
    return FrontierResponse(points=points)


_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
if _WEB_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(_WEB_DIR), html=True), name="ui")
