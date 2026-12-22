"""Pydantic request/response models for the OpenALADDIN HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Bound = tuple[float | None, float | None]


class RiskRequest(BaseModel):
    """Request for VaR and Expected Shortfall under a chosen method."""

    weights: list[float] = Field(min_length=1)
    returns: list[list[float]] | None = Field(
        default=None, description="Historical asset returns, shape (n_periods, n_assets)"
    )
    covariance: list[list[float]] | None = Field(
        default=None, description="Asset covariance matrix, shape (n_assets, n_assets)"
    )
    confidence: float = Field(default=0.95, gt=0.0, lt=1.0)
    horizon: int = Field(default=1, ge=1)
    portfolio_value: float = Field(default=1.0, gt=0.0)
    method: Literal["parametric", "historical", "monte_carlo"] = "parametric"
    n_sims: int = Field(default=10_000, ge=1, le=1_000_000)
    seed: int = 42
    mean_returns: list[float] | None = None

    @model_validator(mode="after")
    def _require_market_input(self) -> RiskRequest:
        if self.returns is None and self.covariance is None:
            raise ValueError("either returns or covariance must be provided")
        return self


class RiskResponse(BaseModel):
    method: str
    var: float
    expected_shortfall: float
    volatility: float
    confidence: float
    horizon: int
    portfolio_value: float


class ContributionsRequest(BaseModel):
    weights: list[float] = Field(min_length=1)
    returns: list[list[float]] | None = None
    covariance: list[list[float]] | None = None

    @model_validator(mode="after")
    def _require_market_input(self) -> ContributionsRequest:
        if self.returns is None and self.covariance is None:
            raise ValueError("either returns or covariance must be provided")
        return self


class ContributionsResponse(BaseModel):
    volatility: float
    marginal: list[float]
    component: list[float]
    percent: list[float]


class CovarianceRequest(BaseModel):
    returns: list[list[float]] = Field(min_length=2)
    method: Literal["sample", "ewma", "shrinkage"] = "sample"
    decay: float = Field(default=0.94, gt=0.0, lt=1.0)
    delta: float = Field(default=0.2, ge=0.0, le=1.0)


class CovarianceResponse(BaseModel):
    method: str
    n_periods: int
    n_assets: int
    covariance: list[list[float]]
    volatilities: list[float]


class DrawdownRequest(BaseModel):
    returns: list[float] | None = None
    asset_returns: list[list[float]] | None = None
    weights: list[float] | None = None

    @model_validator(mode="after")
    def _resolve_portfolio_returns(self) -> DrawdownRequest:
        if self.returns is not None:
            return self
        if self.asset_returns is not None and self.weights is not None:
            return self
        raise ValueError("provide either returns or both asset_returns and weights")


class DrawdownResponse(BaseModel):
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration: int
    current_drawdown: float
    drawdown_series: list[float]


class StressRequest(BaseModel):
    weights: list[float] = Field(min_length=1)
    portfolio_value: float = Field(default=1.0, gt=0.0)
    scenarios: dict[str, list[float]] | None = None
    returns: list[list[float]] | None = None
    replay_window: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _require_scenarios_or_replay(self) -> StressRequest:
        has_scenarios = bool(self.scenarios)
        has_replay = self.returns is not None and self.replay_window is not None
        if not has_scenarios and not has_replay:
            raise ValueError("provide named scenarios or both returns and replay_window")
        if self.replay_window is not None and self.returns is None:
            raise ValueError("replay_window requires returns")
        return self


class StressScenarioResult(BaseModel):
    scenario: str
    pnl: float
    loss: float
    portfolio_return: float


class StressResponse(BaseModel):
    results: list[StressScenarioResult]


class BenchmarkMetrics(BaseModel):
    tracking_error: float
    information_ratio: float
    alpha: float
    beta: float
    r_squared: float


class PerformanceRequest(BaseModel):
    returns: list[float] = Field(min_length=2)
    benchmark_returns: list[float] | None = None
    risk_free_rate: float = 0.0
    periods_per_year: int = Field(default=252, ge=1)


class PerformanceResponse(BaseModel):
    cumulative_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float | None
    max_drawdown: float
    risk_free_rate: float
    periods_per_year: int
    observations: int
    benchmark: BenchmarkMetrics | None = None


class AttributionRequest(BaseModel):
    portfolio_weights: dict[str, float]
    benchmark_weights: dict[str, float]
    portfolio_returns: dict[str, float]
    benchmark_returns: dict[str, float]


class AttributionResponse(BaseModel):
    table: list[dict[str, float | str]]
    total_allocation: float
    total_selection: float
    total_interaction: float
    total_effect: float
    portfolio_return: float
    benchmark_return: float
    active_return: float


class BondRequest(BaseModel):
    face: float = Field(gt=0.0)
    coupon_rate: float = Field(ge=0.0)
    ytm: float
    maturity_years: float = Field(gt=0.0)
    frequency: int = Field(default=2, ge=1)


class BondResponse(BaseModel):
    price: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


class OptimizationRequest(BaseModel):
    mu: list[float] = Field(min_length=1)
    cov: list[list[float]]
    risk_aversion: float = Field(default=1.0, ge=0.0)
    bounds: list[Bound] | None = None
    target_return: float | None = None


class OptimizationResponse(BaseModel):
    weights: list[float]
    expected_return: float
    volatility: float
    risk_aversion: float
    success: bool
    message: str


class FrontierRequest(BaseModel):
    mu: list[float] = Field(min_length=1)
    cov: list[list[float]]
    n_points: int = Field(default=20, ge=2, le=200)
    bounds: list[Bound] | None = None
    risk_aversion_min: float = Field(default=1e-3, gt=0.0)
    risk_aversion_max: float = Field(default=1e3, gt=0.0)


class FrontierPoint(BaseModel):
    risk_aversion: float
    expected_return: float
    volatility: float
    weights: list[float]


class FrontierResponse(BaseModel):
    points: list[FrontierPoint]


class PricesRequest(BaseModel):
    source: str = "yfinance"
    symbols: list[str] = Field(min_length=1)
    start: str | None = None
    end: str | None = None
    interval: str = "1d"
    use_cache: bool = False


class ReturnsRequest(PricesRequest):
    pass


class PricesResponse(BaseModel):
    source: str
    symbols: list[str]
    interval: str
    dates: list[str]
    prices: dict[str, list[float | None]]


class ReturnsResponse(BaseModel):
    source: str
    symbols: list[str]
    interval: str
    dates: list[str]
    returns: dict[str, list[float | None]]


class DataSourceInfo(BaseModel):
    name: str
    available: bool
    description: str


class DataSourcesResponse(BaseModel):
    sources: list[DataSourceInfo]


class DataQualityRequest(BaseModel):
    """Request a data-quality report from an external source or inline dates/prices."""

    source: str = "yfinance"
    symbols: list[str] | None = None
    start: str | None = None
    end: str | None = None
    interval: str = "1d"
    use_cache: bool = False
    dates: list[str] | None = None
    prices: dict[str, list[float | None]] | None = None
    outlier_threshold: float = Field(default=5.0, gt=0.0)
    max_gap_days: int = Field(default=5, ge=0)

    @model_validator(mode="after")
    def _require_one_input_mode(self) -> DataQualityRequest:
        has_inline = self.dates is not None or self.prices is not None
        if has_inline:
            if self.dates is None or self.prices is None:
                raise ValueError("inline mode requires both dates and prices")
            if self.symbols is not None:
                raise ValueError("provide either dates + prices or symbols, not both")
        elif self.symbols is None:
            raise ValueError("provide either dates + prices or symbols")
        return self


class SymbolQualityResponse(BaseModel):
    symbol: str
    observations: int
    missing: int
    missing_pct: float
    first_date: str | None
    last_date: str | None
    latest_price: float | None
    non_positive: int
    stale_observations: int
    max_stale_run: int
    outlier_count: int
    max_gap_days: int
    large_gaps: int
    issues: list[str]
    clean: bool


class DataQualityResponse(BaseModel):
    source: str | None
    start_date: str
    end_date: str
    n_periods: int
    outlier_threshold: float
    max_gap_days_threshold: int
    clean: bool
    symbols: list[SymbolQualityResponse]


class PositionInput(BaseModel):
    symbol: str = Field(min_length=1)
    quantity: float
    price: float = Field(gt=0.0)
    asset_class: str = "equity"
    sector: str = "Unclassified"
    currency: str = "USD"


class PortfolioRequest(BaseModel):
    name: str = "Portfolio"
    cash: float = 0.0
    positions: list[PositionInput] = Field(min_length=1)


class PortfolioPositionResponse(BaseModel):
    symbol: str
    quantity: float
    price: float
    market_value: float
    weight: float
    asset_class: str
    sector: str
    currency: str


class ExposureGroup(BaseModel):
    dimension: str
    values: dict[str, float]
    weights: dict[str, float]


class PortfolioResponse(BaseModel):
    name: str
    cash: float
    positions_value: float
    nav: float
    positions: list[PortfolioPositionResponse]
    exposures: list[ExposureGroup]


class ForecastRequest(BaseModel):
    symbol: str = Field(min_length=1)
    source: str = "yfinance"
    lookback_days: int = Field(default=365, ge=30, le=3650)
    end: str | None = None
    horizon: int = Field(default=30, ge=1, le=252)
    model: Literal["gbm", "bootstrap", "ensemble"] = "gbm"
    confidence: float = Field(default=0.9, gt=0.0, lt=1.0)
    n_sims: int = Field(default=2000, ge=100, le=20000)
    seed: int = 42
    use_cache: bool = False


class BacktestRequest(ForecastRequest):
    step: int = Field(default=5, ge=1, le=60)
    max_windows: int = Field(default=20, ge=1, le=60)
    min_train_observations: int = Field(default=60, ge=30, le=2000)


class BacktestRecordResponse(BaseModel):
    origin_date: str
    target_date: str
    last_price: float
    realized_price: float
    predicted_mean: float
    predicted_median: float
    lower: float
    upper: float
    in_band: bool
    direction_correct: bool
    abs_pct_error: float
    baseline_abs_pct_error: float


class BacktestResponse(BaseModel):
    symbol: str
    source: str
    model: str
    horizon: int
    confidence: float
    n_sims: int
    seed: int
    step: int
    max_windows: int
    n_windows: int
    mape: float
    median_ape: float
    baseline_mape: float
    directional_accuracy: float
    interval_coverage: float
    mean_interval_width: float
    records: list[BacktestRecordResponse]


class ForecastDiagnostics(BaseModel):
    annualized_return: float
    annualized_volatility: float
    expected_price: float
    expected_return: float
    probability_up: float
    lower_end: float
    upper_end: float
    observations: int
    as_of: str


class ForecastResponse(BaseModel):
    symbol: str
    source: str
    model: str
    horizon: int
    confidence: float
    n_sims: int
    seed: int
    last_price: float
    as_of: str
    history_dates: list[str]
    history_prices: list[float]
    forecast_dates: list[str]
    forecast_mean: list[float]
    forecast_median: list[float]
    forecast_lower: list[float]
    forecast_upper: list[float]
    diagnostics: ForecastDiagnostics
