# INSTRUCTIONS.md — Setup, Usage, and Contribution Guide

## Prerequisites

- Python 3.12 (managed via `uv`)
- `uv` package manager (https://docs.astral.sh/uv/)
- Optional extras:
  - `.[data]` adds `yfinance` for live Yahoo Finance prices.
  - `.[e2e]` adds Playwright for the optional real-browser UI smoke test.
- Tests, CSV/sample sources, Stooq, FRED, Frankfurter, lint, and type checks need no extra
  packages. The default test suite never touches the network.

## Quick Start

```bash
# 1. Create the environment and install the package in editable mode
uv venv --python 3.12
uv pip install -e ".[dev]"
# Optional: enable live Yahoo Finance downloads
uv pip install -e ".[data]"

# 2. Run the test suite (offline, fast)
uv run pytest -q

# 3. Lint and type-check
uv run ruff check src tests examples
uv run mypy

# 4. Run the end-to-end library demo
uv run python examples/demo.py

# 5. Start the HTTP API and web dashboard
uv run uvicorn openaladdin.api.app:app --reload
# Open http://127.0.0.1:8000/ui/ for the web dashboard (root / redirects there)
# Open http://127.0.0.1:8000/docs for interactive OpenAPI docs
```

Optional real-browser smoke test (Chromium via Playwright; skipped in normal pytest runs):

```bash
uv pip install -e ".[dev,e2e]"
uv run playwright install chromium
OPENALADDIN_E2E=1 uv run pytest -q tests/test_ui_e2e.py
```

## Library Usage

### Portfolio and risk

```python
from openaladdin.portfolio import Portfolio, Position
from openaladdin.risk import (
    component_risk_contributions,
    historical_expected_shortfall,
    historical_var,
    parametric_expected_shortfall,
    parametric_var,
    sample_covariance,
)

pf = Portfolio(cash=100_000.0)
pf.add_position(Position("AAPL", quantity=500, price=190.0, asset_class="equity", sector="Technology"))
pf.add_position(Position("AGG", quantity=1000, price=98.0, asset_class="fixed_income", sector="Rates"))

weights = pf.weights(include_cash=True)
returns = ...  # shape (n_periods, len(pf.symbols(include_cash=True))), aligned to symbols
cov = sample_covariance(returns)
var = parametric_var(weights, cov, confidence=0.95, portfolio_value=pf.nav)
es = parametric_expected_shortfall(weights, cov, confidence=0.95, portfolio_value=pf.nav)
hist_var = historical_var(returns, weights, confidence=0.95)
contrib = component_risk_contributions(weights, cov)
```

VaR/ES are positive loss magnitudes; drawdowns are positive magnitudes; component risk
contributions sum to portfolio volatility.

### Data quality

```python
from openaladdin.data import assess_price_quality

report = assess_price_quality(prices, outlier_threshold=5.0, max_gap_days=5)
print(report.clean, report.n_periods)
for item in report.symbols:
    print(item.symbol, item.missing, item.stale_observations, item.outlier_count, item.issues)
```

Checks per symbol: missing observations, non-positive prices, unchanged/stale prices,
outlier daily log returns (modified z-score using median/MAD, requires at least 10 returns
and MAD > 0), and calendar gaps longer than `max_gap_days`. Business-day price data normally
has 3-day gaps over weekends, so the default 5-day threshold does not flag them.

### Fixed income

```python
from openaladdin.fixed_income import bond_analytics

result = bond_analytics(face=1000, coupon_rate=0.05, ytm=0.045, maturity_years=10, frequency=2)
print(result.price, result.modified_duration, result.convexity, result.dv01)
```

### Performance attribution and metrics

```python
from openaladdin.performance import brinson_fachler, sharpe_ratio, sortino_ratio, alpha_beta

report = brinson_fachler(
    portfolio_weights={"Tech": 0.6, "Bonds": 0.2, "Cash": 0.2},
    benchmark_weights={"Tech": 0.5, "Bonds": 0.35, "Cash": 0.15},
    portfolio_returns={"Tech": 0.08, "Bonds": 0.02, "Cash": 0.005},
    benchmark_returns={"Tech": 0.06, "Bonds": 0.025, "Cash": 0.004},
)
print(report.total_effect)
```

### Optimization

```python
from openaladdin.optimization import efficient_frontier, mean_variance_optimize

opt = mean_variance_optimize(mu, cov, risk_aversion=3.0, bounds=(0.0, 1.0))
frontier = efficient_frontier(mu, cov, n_points=20)
```

### Future price prediction and backtesting

```python
from openaladdin.forecast import backtest_forecast, forecast_prices

result = forecast_prices(
    prices,                 # pandas Series of positive prices (>= 30 observations)
    horizon=30,             # trading days ahead
    model="ensemble",       # "gbm", "bootstrap", or "ensemble"
    confidence=0.9,
    n_sims=2000,
    seed=42,
    symbol="AAPL",
)
print(result.last_price, result.expected_price)
print(result.lower[-1], result.upper[-1])

backtest = backtest_forecast(
    prices,
    horizon=10,
    model="ensemble",
    n_sims=500,
    seed=42,
    step=5,
    max_windows=12,
    min_train_observations=60,
    symbol="AAPL",
)
print(backtest.mape, backtest.baseline_mape, backtest.directional_accuracy, backtest.interval_coverage)
```

Models: `gbm` simulates log-normal paths from the historical mean and volatility of daily log
returns; `bootstrap` resamples historical daily log returns with replacement; `ensemble` pools
GBM and bootstrap paths. Projection arrays (`mean`, `median`, `lower`, `upper`) have length
`horizon + 1`, anchored at the last observed price; `forecast_dates` are future business days.
This is a statistical scenario simulation, not investment advice or a guarantee.

`backtest_forecast` evaluates rolling origins: at each origin the model is fit only on data up
to that point, forecasts `horizon` steps ahead, and is compared with the realized price and a
naive last-price baseline. Reported metrics: `mape` / `median_ape` (absolute percentage error
of the median forecast), `baseline_mape`, `directional_accuracy`, `interval_coverage`, and
`mean_interval_width`. Each window uses `seed + window_index` for reproducibility.

## Market Data Sources

Programmatic adapters live in `openaladdin.data`. Every source returns a wide
`pandas.DataFrame` indexed by date with one close/level column per symbol.

| Source | Class | Symbols / examples | Notes |
|---|---|---|---|
| `sample` | `SampleSource` | any ticker (`AAPL`, `MSFT`, `SPY`, ...) | Offline deterministic synthetic prices (not real market data); presets for common demo tickers |
| `yfinance` | `YFinanceSource` | `AAPL`, `MSFT`, `SPY`, `^GSPC` | Optional `yfinance` package (`.[data]`); adjusted close; intervals `1d`, `1wk`, `1mo`, intraday |
| `stooq` | `StooqSource` | `aapl.us`, `^spx`, `eurusd` | Free CSV endpoint; intervals `1d`, `1wk`, `1mo`; may present browser verification on some networks |
| `fred` | `FREDSource` | `DGS10`, `FEDFUNDS`, `CPIAUCSL` | Free CSV endpoint; economic series levels, native frequency |
| `frankfurter` | `FrankfurterSource` | quote currencies `EUR`, `JPY`, `GBP` (base defaults to `USD`) | Free ECB reference FX rates; `interval="1d"` |
| `csv` | `CSVSource(path)` | column names in your file | Offline / custom feeds; wide format: date column + one column per symbol |

```python
from openaladdin.data import build_default_service, CSVSource

service = build_default_service(cache_dir="./.cache/market_data")
# Registered by default: sample, yfinance, stooq, fred, frankfurter.

# Offline deterministic prices -> simple returns
returns = service.fetch_returns("sample", ["AAPL", "MSFT"], start="2024-01-01", end="2024-12-31")

# Live Yahoo Finance prices (requires .[data])
live = service.fetch_returns("yfinance", ["SPY", "TLT", "GLD"], start="2023-01-01", end="2024-01-01", use_cache=True)

# FX reference rates (USD base): EUR and JPY per USD
fx = service.fetch_prices("frankfurter", ["EUR", "JPY"], start="2024-01-02", end="2024-01-05")

# Custom local CSV
service.register(CSVSource("prices.csv", name="csv"))
prices = service.fetch_prices("csv", ["AAPL", "MSFT"])
```

Error model: `DataSourceError` (upstream/parse failure), `DataSourceUnavailableError`
(missing optional dependency), `UnknownSourceError` (unregistered source), and
`SymbolNotFoundError` (no data for symbol). `use_cache=True` caches price frames
as CSV under `cache_dir`.

## HTTP API

Start with `uv run uvicorn openaladdin.api.app:app --reload`. Base path: `/api/v1`.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service health |
| GET | `/api/v1/info` | Service metadata (version, docs, UI URL, API prefix) |
| GET | `/api/v1/data/sources` | List registered market data sources and availability |
| POST | `/api/v1/data/prices` | Fetch close prices (`source`, `symbols`, `start`, `end`, `interval`, `use_cache`) |
| POST | `/api/v1/data/returns` | Fetch prices and compute simple returns |
| POST | `/api/v1/data/quality` | Data-quality report for inline `dates` + `prices` or a registered source + `symbols` |
| POST | `/api/v1/forecast/stock` | Simulated future price distribution (`symbol`, `source`, `lookback_days`, `end`, `horizon`, `model`, `confidence`, `n_sims`, `seed`, `use_cache`) |
| POST | `/api/v1/forecast/backtest` | Rolling-origin backtest metrics + per-window records (`step`, `max_windows`, `min_train_observations`) |
| POST | `/api/v1/risk/var` | Parametric, historical, or Monte Carlo VaR + ES |
| POST | `/api/v1/risk/contributions` | Component volatility risk contributions |
| POST | `/api/v1/risk/covariance` | Covariance estimate (`sample`, `ewma`, `shrinkage`) |
| POST | `/api/v1/risk/drawdown` | Drawdown statistics for direct or weight-combined returns |
| POST | `/api/v1/risk/stress` | Named shock scenarios and/or worst-window historical replay |
| POST | `/api/v1/performance/metrics` | Return, risk-adjusted, drawdown, and optional benchmark-relative metrics |
| POST | `/api/v1/performance/attribution` | Brinson–Fachler attribution |
| POST | `/api/v1/portfolio/value` | Value positions + cash, compute NAV weights and exposures |
| POST | `/api/v1/fixed-income/bond` | Bond price, yield, duration, convexity, DV01 |
| POST | `/api/v1/optimization/mean-variance` | Constrained mean-variance optimization |
| POST | `/api/v1/optimization/efficient-frontier` | Approximate efficient frontier |

Data endpoints return `dates` plus a `prices` or `returns` mapping keyed by symbol
(missing observations are JSON `null`). Forecast returns aligned `history_dates`/`history_prices`
and `forecast_dates` with `forecast_mean`, `forecast_median`, `forecast_lower`, `forecast_upper`
(anchored at the last observed price), plus `diagnostics`. Backtest responses include aggregate
metrics and `records` per origin/target pair. Error status mapping: unknown source / bad input →
`422`, symbol not found → `404`, missing dependency → `503`, upstream failure → `502`.

### API protection and audit logging

- **Optional API key**: set `OPENALADDIN_API_KEY` to require `X-API-Key: <key>` or
  `Authorization: Bearer <key>` on every `/api/*` request. `/health`, `/ui/`, `/docs`, and
  `/openapi.json` remain public. With no key configured the API is open (default for local use).
- **Rate limiting**: `OPENALADDIN_RATE_LIMIT_PER_MINUTE` (default `600`, `0` disables) applies
  an in-memory sliding-window limit per client host for `/api/*` and returns HTTP `429` with
  `Retry-After`. Single-process only.
- **Audit logging**: every `/api/*` request emits one line on logger `openaladdin.api.audit`
  with method, path, status, duration, and client host.
- **CORS**: `OPENALADDIN_CORS_ORIGINS` (comma-separated; default `*` for local development).

Request/response schemas are documented interactively at `/docs`.

## Web UI

Start the API and open http://127.0.0.1:8000/ui/ (the root `/` redirects to `/ui/`).
The dashboard is static, dependency-free HTML/CSS/JS under `src/openaladdin/web/`, served
by FastAPI with no frontend build step. All tabs call the same REST API. On load, the UI
populates the source dropdown from `GET /api/v1/data/sources` and runs an offline synthetic
demo forecast so the chart is populated without network access.

| Tab | Purpose |
|---|---|
| **Future Prediction** (default) | Ticker, source, lookback, horizon, model, confidence, simulations, seed, cached-data toggle; chart of historical price, simulated mean/median, and confidence band with hover tooltip; projection table; CSV and PNG export; **Model validation** card runs the rolling backtest |
| **Risk (VaR)** | Parametric, historical, or Monte Carlo VaR / ES from weights and covariance or returns JSON |
| **Stress & Drawdown** | Drawdown stats, covariance estimate (sample / EWMA / shrinkage), component risk contributions, named scenarios, and historical replay |
| **Attribution** | Brinson–Fachler allocation, selection, and interaction table |
| **Performance** | Return, risk-adjusted, and drawdown metrics with optional benchmark-relative table (tracking error, information ratio, alpha, beta, R²) |
| **Fixed Income** | Bond price, duration, convexity, DV01 |
| **Optimizer** | Mean-variance optimal weights and portfolio statistics plus an efficient-frontier chart |
| **Portfolio** | Positions + cash valuation, NAV weights, positions table, and asset-class / sector / currency exposures |

Source notes warn when a non-equity series is selected: `sample` uses synthetic prices,
`fred` returns economic series levels, and `frankfurter` returns FX rates — a forecast on
those projects the series level, not a stock price. Live `yfinance` predictions require the
optional data extra (`uv pip install -e ".[data]"`).

If `OPENALADDIN_API_KEY` is enabled, configure the browser key in the console with
`localStorage.setItem('openaladdin_api_key', '<key>')`; the UI sends it as `X-API-Key`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `OPENALADDIN_ENV` | `development` | Runtime environment label |
| `OPENALADDIN_LOG_LEVEL` | `INFO` | Logging verbosity |
| `OPENALADDIN_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `OPENALADDIN_API_KEY` | unset | If set, require this key on `/api/*` via `X-API-Key` or Bearer token |
| `OPENALADDIN_RATE_LIMIT_PER_MINUTE` | `600` | Per-client `/api/*` request limit per 60s (0 disables) |
| `OPENALADDIN_CACHE_DIR` | `.cache/market_data` | Default disk cache directory for market data (empty disables) |

## Contribution Workflow

1. Read `AGENTS.md` for conventions and guardrails.
2. Check `PROGRESS.md` for the next unclaimed task.
3. Add code + tests; run `uv run pytest -q`, `uv run ruff check src tests examples`, and `uv run mypy`.
4. Update `PROGRESS.md` and any affected docs in the same change.
5. Keep commits scoped to one vertical slice.

## Troubleshooting

- **`uv: command not found`** — install uv or run via `~/.local/bin/uv`.
- **Wrong Python version** — recreate the venv: `rm -rf .venv && uv venv --python 3.12`.
- **Tests fail on numerical tolerances** — tests use explicit seeds and `pytest.approx`; do not loosen tolerances without documenting why.
- **Browser E2E test skipped** — set `OPENALADDIN_E2E=1` and install `.[e2e]` plus `uv run playwright install chromium`.
