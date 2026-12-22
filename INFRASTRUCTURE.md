# INFRASTRUCTURE.md — Architecture and Operations

## Overview

OpenALADDIN is a modular Python analytics engine with a thin FastAPI layer. The design goal is a **single source of truth for analytics**: the same portfolio, covariance, forecast, and attribution code paths power the library, the API, demos, and tests.

```
┌────────────────────────────────────────────────────────────────────┐
│ Clients: web dashboard (/ui/) · REST API (/api/v1) · Python users  │
└───────────────────────────────┬────────────────────────────────────┘
                                │
┌───────────────────────────────▼────────────────────────────────────┐
│ FastAPI app (api/app.py, api/schemas.py)                           │
│ CORS · optional API key · per-host rate limit · audit logging      │
│ validation & error mapping · OpenAPI docs · static /ui mount       │
└───────────────────────────────┬────────────────────────────────────┘
                                │ calls pure functions
┌────────────────────────────────────────────────────────────────────┐
│ portfolio.py │ risk/      │ performance/ │ fixed_income/           │
│ Portfolio    │ covariance │ metrics      │ pricing, yield          │
│ Position     │ VaR/ES     │ attribution  │ duration, convexity     │
│ weights      │ stress/dd  │              │ DV01                    │
├──────────────┴────────────┴──────────────┴─────────────────────────┤
│ optimization/ (mean-variance, frontier)                            │
│ forecast/ (seeded price simulation + rolling-origin backtest)       │
│ data/ (market-data adapters, registry, cache, data-quality checks)  │
└────────────────────────────────────────────────────────────────────┘
                  NumPy · SciPy · Pandas (numeric core)
```

A static web dashboard (`src/openaladdin/web/`) is served by the same FastAPI app at `/ui/` (the root `/` redirects there) and calls the REST API; no frontend build step is required.

## Components

| Layer | Location | Responsibility |
|---|---|---|
| Domain model | `src/openaladdin/portfolio.py` | `Position`, `Portfolio`, cash, valuation (`NAV = Σ quantity_i × price_i + cash`), signed NAV weights, exposure aggregation by asset class / sector / currency |
| Market data | `src/openaladdin/data/` | Adapters (`sample`, `yfinance`, `stooq`, `fred`, `frankfurter`, `csv`), normalization, source registry, returns conversion, optional CSV disk cache |
| Data quality | `src/openaladdin/data/quality.py` | Per-symbol missing, non-positive, stale, outlier-return, and calendar-gap diagnostics (`assess_price_quality`) |
| Risk engine | `src/openaladdin/risk/` | Covariance: sample, EWMA, diagonal shrinkage `(1-δ)S + δ·diag(S)`, PSD repair. VaR: parametric, historical, Monte Carlo. Plus ES, component risk contributions, drawdowns, stress scenarios and historical replay |
| Performance | `src/openaladdin/performance/` | Return statistics, risk-adjusted metrics (Sharpe, Sortino, Information Ratio, tracking error, alpha/beta), Brinson–Fachler attribution |
| Fixed income | `src/openaladdin/fixed_income/` | Bond pricing, yield solving, Macaulay/modified duration, convexity, DV01 |
| Optimization | `src/openaladdin/optimization/` | Constrained mean-variance optimization and efficient frontier via SLSQP |
| Forecast | `src/openaladdin/forecast/` | Seeded forward price simulation (`gbm`, `bootstrap`, `ensemble`), empirical confidence bands, business-day projection dates; rolling-origin `backtest_forecast` |
| Sample data | `src/openaladdin/sample_data.py` | Deterministic synthetic correlated returns for demos and tests |
| Configuration | `src/openaladdin/config.py` | Environment-driven `Settings` (env label, log level, CORS, API key, rate limit, cache directory) |
| API | `src/openaladdin/api/app.py`, `schemas.py` | Typed REST endpoints under `/api/v1`, optional API-key auth, per-host rate limiting, audit logging, validation/error mapping, OpenAPI docs, static UI mount at `/ui/` |
| Web UI | `src/openaladdin/web/` | Dependency-free HTML/CSS/JS dashboard at `/ui/` with 8 tabs: Future Prediction, Risk (VaR), Stress & Drawdown, Attribution, Performance, Fixed Income, Optimizer, Portfolio |
| Examples | `examples/demo.py` | End-to-end library walkthrough including data quality, forecast, and backtest |
| Engineering | `pyproject.toml`, `.github/workflows/ci.yml`, `Dockerfile`, `LICENSE` | Packaging, lint/type/test configuration, CI, container image, MIT license |

## Technology Stack

| Concern | Choice | Rationale |
|---|---|---|
| Language | Python 3.12 | Ecosystem for numerical finance; package supports Python ≥ 3.11 |
| Numerics | NumPy, SciPy | Vectorized linear algebra, optimization, distributions |
| Tabular | Pandas | Price/return time series, CSV/JSON ingestion, data-quality reporting |
| API | FastAPI + Uvicorn | Typed validation, auto OpenAPI docs, middleware support |
| Packaging | `pyproject.toml` (hatchling) + uv | Reproducible, fast environments; optional extras `data`, `dev`, `e2e` |
| Testing | pytest, httpx, `fastapi.testclient.TestClient` | Unit, property, and API tests; optional Playwright browser smoke test |
| Quality gates | ruff, mypy, GitHub Actions | Lint/import/format hygiene and static type checking before merge |
| Deployment | Docker (`python:3.12-slim`, non-root user) | Reproducible container runtime |

## Market Data Layer

`MarketDataService` maps source names to `MarketDataSource` adapters. Each adapter returns a normalized wide close/level frame (timezone-naive sorted `DatetimeIndex`, numeric columns, requested symbol order, date filtering). Missing symbols raise `SymbolNotFoundError`; retrieval failures raise `DataSourceError`.

| Adapter | Upstream | Transport / dependency | Notes |
|---|---|---|---|
| `SampleSource` (`sample`) | None — deterministic synthetic GBM prices | stdlib + NumPy | Offline demo/test source, **not real market data**. Seed derived from CRC32 of the uppercase ticker; curated presets for `AAPL`, `MSFT`, `SPY`, `AGG`, `TSLA`, `NVDA`, generic fallback for any other ticker. Daily only; history anchored at 2015-01-02 |
| `YFinanceSource` (`yfinance`) | Yahoo Finance via `yfinance` | Optional package `yfinance` (`.[data]`) | Lazy import; injectable client for tests; extracts `Close` from flat or MultiIndex frames; supports daily and intraday intervals |
| `StooqSource` (`stooq`) | `stooq.com` CSV | stdlib `urllib` | Sequential per-symbol requests; detects HTML bot-verification pages |
| `FREDSource` (`fred`) | `fred.stlouisfed.org` CSV | stdlib `urllib` | Economic series levels; `.` missing values become `NaN` |
| `FrankfurterSource` (`frankfurter`) | `api.frankfurter.dev/v1` JSON | stdlib `urllib` | ECB FX reference rates, configurable base currency |
| `CSVSource` (`csv`, explicit instance) | Local file | `pandas.read_csv` | Wide CSV, delimiter sniffing, custom date column; offline/custom workflows. Never registered or exposed by default |

`build_default_service()` registers `sample`, `yfinance`, `stooq`, `fred`, and `frankfurter` in that order. `CSVSource` is instantiated and registered explicitly by the application — local file access is never exposed through the HTTP API.

`MarketDataService.fetch_returns` derives simple returns from prices. Optional disk caching (`use_cache=True`) stores CSV snapshots keyed by a SHA-256 hash of `(source, sorted symbols, start, end, interval)` under `cache_dir`; a corrupt cache file falls back to refetching.

### Data-quality checks

`assess_price_quality(prices, outlier_threshold=5.0, max_gap_days=5)` accepts a wide date-indexed price frame, normalizes the index (parse dates, strip timezone, de-duplicate keeping the last row, sort), and reports per symbol:

- **Missing**: count and percentage of NaN observations across the frame.
- **Non-positive**: prices ≤ 0.
- **Stale**: consecutive valid prices that are unchanged (`numpy.isclose` relative tolerance `1e-12`), plus the longest flat run.
- **Outlier returns**: daily log returns from consecutive positive prices; modified z-score `0.6745 × (r − median(r)) / MAD(r)`. At least 10 returns (11 positive prices) and `MAD > 0` are required, otherwise no outliers are flagged. Default cutoff is `|z| > 5.0`.
- **Calendar gaps**: largest gap in calendar days between valid observations and count of gaps longer than `max_gap_days`. Weekend gaps (3 calendar days) do not trip the default 5-day threshold.

`DataQualityReport.clean` is true only when no symbol has issues. Exposed at `POST /api/v1/data/quality` for inline `dates` + `prices` or a registered source + `symbols`.

## API Surface

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | 307 redirect to `/ui/` |
| GET | `/health` | Liveness/readiness JSON (env, version) |
| GET | `/api/v1/info` | Service metadata, docs URL, API prefix |
| GET | `/api/v1/data/sources` | Registered sources with availability and description |
| POST | `/api/v1/data/prices` | Fetch close/level prices from a source |
| POST | `/api/v1/data/returns` | Fetch prices and compute simple returns |
| POST | `/api/v1/data/quality` | Data-quality report (inline prices or source) |
| POST | `/api/v1/forecast/stock` | Simulated forward price distribution, bands, diagnostics |
| POST | `/api/v1/forecast/backtest` | Rolling-origin backtest metrics and per-window records |
| POST | `/api/v1/risk/var` | Parametric, historical, or Monte Carlo VaR + ES |
| POST | `/api/v1/risk/contributions` | Component volatility risk contributions |
| POST | `/api/v1/risk/covariance` | Sample, EWMA, or shrinkage covariance |
| POST | `/api/v1/risk/drawdown` | Drawdown statistics from returns or weights + returns |
| POST | `/api/v1/risk/stress` | Named shock scenarios and/or worst-window historical replay |
| POST | `/api/v1/performance/metrics` | Return, risk-adjusted, drawdown, and benchmark-relative metrics |
| POST | `/api/v1/performance/attribution` | Brinson–Fachler attribution |
| POST | `/api/v1/portfolio/value` | Value positions + cash, signed NAV weights, exposures |
| POST | `/api/v1/fixed-income/bond` | Bond price, yield, duration, convexity, DV01 |
| POST | `/api/v1/optimization/mean-variance` | Constrained mean-variance optimization |
| POST | `/api/v1/optimization/efficient-frontier` | Approximate efficient frontier |

Error status mapping: validation/analytical `ValueError` and unknown source → `422`; unknown symbol → `404`; missing optional dependency → `503`; upstream data-source failure → `502`. Forecast and backtest results are statistical scenario simulations — not investment advice or guarantees.

## Data Flow

1. **Inputs** — prices/returns from a market-data adapter (including the offline `sample` source), inline dates/prices, positions/prices, weights/covariance, historical price series, or portfolio JSON.
2. **Validation** — Pydantic schema validation at the API boundary; library functions validate shapes, finiteness, positive prices, weight sums, horizon/confidence/simulation parameters, and duplicate symbols, raising `ValueError` with a clear message.
3. **Computation** — pure NumPy/SciPy routines; Monte Carlo and forecast simulations use explicit seeds. Backtests refit each window only on data available at that origin.
4. **Output** — typed dataclasses (library) serialized by Pydantic response models (API); dates formatted as `YYYY-MM-DD` (or ISO timestamps for intraday data).
5. **State / persistence** — none in the analytics engine; the API is stateless. The only optional on-disk state is the market-data CSV cache, plus process-local rate-limiter counters and stdout audit logs.

## Deployment

### Local development

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv pip install -e ".[data]"   # optional: live Yahoo Finance via yfinance
uv run uvicorn openaladdin.api.app:app --host 127.0.0.1 --port 8000
# Web dashboard: http://127.0.0.1:8000/ui/ · OpenAPI docs: http://127.0.0.1:8000/docs
```

### Container (production-like)

```bash
docker build -t openaladdin:latest .
docker run --rm -p 8000:8000 openaladdin:latest
```

Container image: `python:3.12-slim`, non-root `appuser`, only runtime dependencies, includes `LICENSE`, `README.md`, and `src/`. Runs a single Uvicorn worker by default (scale horizontally behind a load balancer; the analytics engine is stateless — see rate-limit and audit caveats below).

### CI and quality gates

`.github/workflows/ci.yml` defines two jobs:

- **test** — `uv sync --extra dev`, then `uv run ruff check src tests examples`, `uv run mypy`, and `uv run pytest -q`.
- **browser-e2e** — `uv sync --extra dev --extra e2e`, installs Chromium with `uv run playwright install --with-deps chromium`, and runs `OPENALADDIN_E2E=1 uv run pytest -q tests/test_ui_e2e.py`.

The default pytest suite is fully offline and skips the Playwright test unless `OPENALADDIN_E2E=1`. The browser test starts its own Uvicorn server on a free port with caching disabled and rate limiting off, then drives Chromium through the dashboard (offline demo forecast, canvas painting, tooltip, CSV/PNG downloads, source switching, backtest, all 8 tabs, inline error handling) while asserting there are no browser console or page errors.

## Configuration

Environment variables (see `openaladdin/config.py`, loaded once at import time):

| Variable | Default | Notes |
|---|---|---|
| `OPENALADDIN_ENV` | `development` | Free-form environment label returned by `/health` |
| `OPENALADDIN_LOG_LEVEL` | `INFO` | Standard logging level |
| `OPENALADDIN_CORS_ORIGINS` | `*` | Comma-separated allowed origins; whitespace trimmed; set to explicit origins in production |
| `OPENALADDIN_API_KEY` | unset/empty | If set, require this shared key on every `/api/*` request via `X-API-Key: <key>` or `Authorization: Bearer <key>`. Empty disables auth |
| `OPENALADDIN_RATE_LIMIT_PER_MINUTE` | `600` | Per-client sliding-window limit for `/api/*` requests per 60 seconds; `0` disables. Must be a non-negative integer (`ValueError` on invalid values) |
| `OPENALADDIN_CACHE_DIR` | `.cache/market_data` | Default directory for optional market-data CSV cache; empty string disables caching (`None`) |

The E2E test fixture overrides `OPENALADDIN_CACHE_DIR=""` and `OPENALADDIN_RATE_LIMIT_PER_MINUTE=0` for deterministic isolation. No credentials are required for the sample/CSV sources or FRED/Stooq/Frankfurter; future integrations (market-data vendors, databases, SSO) must read credentials from environment variables or a secret manager — never from source files.

## Reliability and Performance

- Pure functions and deterministic outputs; Monte Carlo, forecast, and backtest simulations take explicit seeds. Each backtest window uses `seed + window_index`.
- Forecast projections require ≥ 30 valid observations and validate that prices are finite and strictly positive; projection dates are future business days.
- Backtests require at least `min_train_observations + horizon` prices and evaluate origins spaced by `step`, keeping the most recent `max_windows` origins.
- Cholesky decomposition falls back to eigenvalue clipping (nearest PSD) when covariance matrices are near-singular.
- Data-quality checks require ≥ 10 log returns and positive MAD before applying the modified z-score rule, avoiding false outlier flags on short or flat histories.
- Stateless API is trivially horizontally scalable; heavy simulations should move to background workers once job queues are introduced.
- Numerical tolerances are covered by tests (`pytest.approx`); the default suite runs in a few seconds.

## Security and Compliance

- No real client data, credentials, or vendor feeds in the repository. `sample` is synthetic and clearly labelled; `CSVSource` is only available when explicitly registered in-process.
- Input validation at the API boundary; library raises `ValueError`, mapped to HTTP 422. API key comparisons use `hmac.compare_digest` (constant-time) and are optional (the default local configuration is open).
- `/api/*` is protected by optional API key and rate limiting; `/health`, `/ui/`, `/docs`, and `/openapi.json` stay public for local use and health probes.
- Rate limiting is an in-memory, per-client-host sliding window guarded by a thread lock. It is single-process only and resets on restart; production multi-worker deployments should enforce limits at a shared layer (e.g., reverse proxy or Redis).
- Every `/api/*` request emits one structured audit line on logger `openaladdin.api.audit` (`api_request method=… path=… status=… duration_ms=… client=…`), including rejected (401/429) requests. Logs go to the process log stream, not a durable audit store.
- CORS is configurable; default `*` is for local development only. Restrict origins, terminate TLS, and set `OPENALADDIN_API_KEY` in production-like deployments.
- Data adapters contact fixed, allow-listed hosts only (no user-supplied URLs); local file access is limited to `CSVSource` instances created by the application, never via the HTTP API. `FRED`/`Stooq`/`Frankfurter` require no API keys.
- **Disclaimer:** educational open-source project; not affiliated with BlackRock; not investment advice. Forecasts/backtests are scenario statistics, not guarantees.

## Observability

- Startup log and `/health` endpoint (status/env/version).
- Uvicorn access logs in development.
- Audit logger `openaladdin.api.audit` with one line per API request (method, path, status, duration, client host). Unhandled API exceptions are logged with stack traces at the audit boundary before re-raising.
- Current limitations / future work: no Prometheus metrics, request IDs/correlation IDs, distributed tracing, or durable audit store yet.

## Future Infrastructure Backlog

- PostgreSQL/TimescaleDB for security master, positions, portfolios, and time series.
- Redis-backed caching for covariance matrices, risk runs, and distributed rate limiting.
- Job queue (e.g. Celery/RQ) for batch Monte Carlo, nightly risk reports, and scheduled backtests.
- Durable audit store, request IDs, metrics/tracing, and alerting.
- Object storage for report/export artifacts.
- OIDC/SSO authentication, per-user API keys, and role-based access control.
- Richer web dashboard: saved portfolios, streaming quotes, persisted results, and additional analytics views.
- Factor risk model, fixed-income curve bootstrapping/key-rate durations/OAS, compliance checks, and private-markets cash-flow forecasting (tracked in `PROGRESS.md`).
