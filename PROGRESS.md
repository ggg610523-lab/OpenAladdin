# PROGRESS.md — Roadmap and Work Log

> Living document. Update status, decisions, and follow-ups after every work session.

## Status Legend

- [x] Done and tested
- [~] In progress / partial
- [ ] Planned

## Phase 0 — Documentation and Scaffold

- [x] Functional overview and algorithm reference (`BlackRock_Aladdin_Functions_and_Algorithms.md`)
- [x] `AGENTS.md`, `INSTRUCTIONS.md`, `INFRASTRUCTURE.md`, `PROGRESS.md`
- [x] `README.md`, `pyproject.toml`, `.gitignore`, `Dockerfile`
- [~] Git repository initialization (initialized locally; baseline commit pending)

## Phase 1 — Core Analytics Engine (Python library)

### Portfolio and data model
- [x] `Position`, `Portfolio`, cash handling, valuation, weights, exposure aggregation
- [x] Input validation (non-finite values, non-positive prices, duplicate symbols, zero NAV)

### Risk engine
- [x] Covariance: sample, EWMA (RiskMetrics decay), diagonal shrinkage, PSD repair
- [x] VaR: parametric (variance–covariance), historical simulation, Monte Carlo
- [x] Expected Shortfall: parametric, historical, Monte Carlo
- [x] Component / marginal risk contributions and risk decomposition
- [x] Drawdown statistics (max drawdown, average drawdown, duration, current drawdown)
- [x] Stress scenarios: deterministic shocks and historical window replay

### Performance and attribution
- [x] Return statistics: cumulative, annualized, volatility, Sharpe, Sortino, Information Ratio, tracking error
- [x] Maximum drawdown, Jensen's alpha / beta
- [x] Brinson–Fachler attribution (allocation, selection, interaction) with additivity checks

### Fixed income
- [x] Bond pricing (periodic coupons), yield solving (bracketed bisection)
- [x] Macaulay duration, modified duration, convexity, DV01
- [ ] Credit spread / spread duration helper (deferred to Phase 3)

### Optimization
- [x] Constrained mean-variance optimization (SLSQP)
- [x] Efficient frontier generation

### Forecasting
- [x] Forward price simulation module (`src/openaladdin/forecast/`): `gbm`, `bootstrap`, `ensemble`
- [x] Seeded Monte Carlo, empirical confidence bands, business-day forecast dates, diagnostics
- [x] Validation (≥ 30 observations, finite strictly positive prices, horizon/confidence/simulation checks)

### Quality
- [x] Pytest suite for all modules (known values + property tests): **86 tests passing**
- [x] Deterministic Monte Carlo with seeds (risk and forecast)

## Phase 2 — API and Developer Experience (API-first)

- [x] FastAPI app with `/health`, `/api/v1/info` and `/api/v1` analytics endpoints
- [x] Pydantic request/response schemas and error mapping
- [x] OpenAPI docs verification (test coverage for route registration)
- [x] `examples/demo.py` end-to-end walkthrough (verified)
- [x] API tests via TestClient
- [x] Forecast endpoint `POST /api/v1/forecast/stock`
- [x] Static web dashboard served at `/ui/` (`/` redirects to `/ui/`)

## Phase 3 — Backlog (Future)

- [ ] Persistent security master and time-series store (PostgreSQL/TimescaleDB)
- [x] Market-data ingestion adapters (`yfinance`, Stooq, FRED, Frankfurter FX, CSV) with registry, caching, returns conversion, and API endpoints
- [ ] Data-quality checks and reports (stale prices, outliers, coverage gaps)
- [ ] Factor risk model (PCA/exposure-based) and factor attribution
- [ ] Black–Litterman and risk-parity optimization
- [ ] Fixed-income curve bootstrapping, key-rate durations, OAS for MBS, credit spread duration
- [ ] Multi-period geometric attribution linking
- [ ] Compliance rule engine and pre-trade checks
- [ ] Private markets (eFront-style) cash-flow forecasting (IRR, TVPI, DPI)
- [ ] Authentication, API keys, rate limiting, audit trail, background job queue
- [x] Web dashboard (vanilla HTML/CSS/JS at `/ui/`, Future Prediction tab; future: richer charts, saved portfolios)

## Decisions

- **API-first:** The Python library is canonical; the REST API is a thin typed layer over it. Phases 1–2 shipped without a web UI; a no-build vanilla HTML/CSS/JS dashboard was added in Session 4 at `/ui/` per user request and consumes the same REST API.
- **Forecasts:** `forecast_prices` simulates future price distributions from historical daily log returns. `gbm` estimates drift/volatility of log returns and simulates normal increments; `bootstrap` resamples historical log returns with replacement; `ensemble` pools GBM and bootstrap paths. Seeded with `numpy.random.default_rng(seed)`; bands are empirical quantiles anchored at the last observed price; horizon dates are future business days. Statistical scenarios only — not investment advice or guarantees. Requires ≥ 30 observations.
- **Market data:** Adapters use fixed provider endpoints and stdlib `urllib`; only `yfinance` is an optional third-party dependency. Upstream failures are wrapped in typed `DataSourceError` hierarchy. Tests inject fake clients/fetchers so the suite remains offline and fast. Live network validation (2026-12-22): yfinance and Frankfurter succeeded; Stooq returned a browser-verification HTML page; FRED timed out from this network.
- **Shrinkage:** Implemented diagonal shrinkage `(1-δ)S + δ·diag(S)` rather than Ledoit–Wolf; keeps covariance PSD and preserves variances.
- **Conventions:** VaR/ES reported as positive loss amounts; drawdowns as positive magnitudes; bond yields annual nominal compounded at coupon frequency; expected returns/vol in optimization are per-period unless annualized by caller.
- **Monte Carlo:** `numpy.random.default_rng(seed)`; Cholesky simulation with PSD repair fallback.
- **Numerical guard:** Sharpe and Information Ratio return 0.0 when volatility/tracking error is numerically zero.

## Work Log

### Session 1 — 2026-12-22
- Created project documentation: `AGENTS.md`, `INSTRUCTIONS.md`, `INFRASTRUCTURE.md`, `PROGRESS.md`.
- Scaffolded `pyproject.toml`, `.gitignore`, `README.md`, `Dockerfile`.

### Session 2 — 2026-12-22
- User direction: **build the programmable API first, no web-based UI.**
- Implemented Python 3.12 package under `src/openaladdin/`: `portfolio.py`, `risk/` (covariance, var, drawdown, stress), `performance/` (metrics, attribution), `fixed_income/` (bonds), `optimization/` (mean_variance), `sample_data.py`, `config.py`.
- Implemented FastAPI app (`api/schemas.py`, `api/app.py`) with 7 analytics endpoints plus `/health` and `/`; ValueError mapped to HTTP 422; CORS configurable.
- Added `examples/demo.py` and 45 tests; fixed convexity scaling by frequency² (found by finite-difference test), zero-volatility ratio guard, and test expectation bugs.
- Result: `uv run pytest -q` → 45 passed (1 unrelated Starlette deprecation warning); `uv run python examples/demo.py` runs end-to-end.
- Next: commit baseline, then Phase 3 candidates (persistence, factor risk model, compliance engine, or auth/rate limiting for API).

### Session 3 — 2026-12-22
- Added market data layer `src/openaladdin/data/`: `MarketDataSource` base + typed errors, `YFinanceSource`, `StooqSource`, `FREDSource` (economic series), `FrankfurterSource` (ECB FX), `CSVSource` (local wide CSV), `MarketDataService` with registry, optional disk cache, and `fetch_returns`.
- Added API endpoints: `GET /api/v1/data/sources`, `POST /api/v1/data/prices`, `POST /api/v1/data/returns`; error mapping 422/404/503/502.
- Added `data` optional dependency extra (`yfinance`); tests use injected fake clients/fetchers (offline).
- Live validation: fixed yfinance keyword after discovering live failure (`tickers`, not `symbols`) — yfinance AAPL/MSFT and Frankfurter EUR/JPY fetched successfully. Stooq currently returns an HTML browser-verification page from this network; FRED requests timed out from this network but parsing is covered by unit tests. Raised default HTTP timeouts to 30s due to slow network.
- Result: `uv run pytest -q` → 65 passed. Next: data-quality checks, persistence/security master, or auth/rate limiting.

### Session 4 — 2026-12-22
- User direction: **add a web UI with a Future Prediction tab that predicts future stock prices.**
- Added `src/openaladdin/forecast/`: `forecast_prices` (`gbm`, `bootstrap`, `ensemble`), `ForecastResult`, validation (≥ 30 observations, positive/finite prices), seeded simulations, business-day forecast dates, empirical confidence bands, diagnostics (annualized return/volatility, expected price/return, probability up).
- Added `POST /api/v1/forecast/stock` with Pydantic `ForecastRequest`/`ForecastResponse`. `GET /` now 307-redirects to `/ui/`; API metadata moved to `GET /api/v1/info`. Errors map ValueError/UnknownSourceError → 422, SymbolNotFoundError → 404, DataSourceUnavailableError → 503, DataSourceError → 502.
- Added web UI at `src/openaladdin/web/` (vanilla HTML/CSS/JS, no build step), served by FastAPI at `/ui/`: **Future Prediction** (default tab; historical price + simulated mean/median + confidence band on canvas with hover tooltip and summary metrics), **Risk (VaR)**, **Attribution**, **Fixed Income**, **Optimizer** tabs backed by the REST API.
- Added tests `tests/test_forecast.py`, `tests/test_forecast_api.py`, `tests/test_web_ui.py`; updated root test in `tests/test_api.py`. JS syntax checked with `node --check`.
- Live validation (local uvicorn): `/` → 307 `/ui/`, `/ui/` → 200, `/ui/app.js` → 200; live yfinance ensemble forecast for AAPL succeeded (as_of 2026-12-21, 251 obs, last price ~342.01, expected price ~354.30, 90% band 303.84–408.53, probability_up 0.644).
- Result: `uv run pytest -q` → **86 passed** (1 unrelated Starlette deprecation warning).
- Next: optionally verify the UI in a real browser; commit baseline; then data-quality checks or persistence.
