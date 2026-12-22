# OpenALADDIN

Open-source investment management and risk analytics engine inspired by the functional
architecture of institutional platforms like BlackRock Aladdin. Independent project, not
affiliated with or endorsed by BlackRock.

## Features

- **Portfolio model & valuation** — positions, cash, NAV, signed weights, and asset-class /
  sector / currency exposures via library and `POST /api/v1/portfolio/value`
- **Risk engine** — sample / EWMA / shrinkage covariance, parametric / historical / Monte Carlo VaR,
  Expected Shortfall, component risk contributions, drawdowns, stress scenarios and historical replay
- **Performance** — return statistics, Sharpe / Sortino / Information Ratio / alpha / beta,
  Brinson–Fachler attribution
- **Fixed income** — bond pricing, yield solving, duration, convexity, DV01
- **Optimization** — constrained mean-variance optimization and efficient frontier
- **Future prediction & validation** — seeded price-path simulation (`gbm`, `bootstrap`, `ensemble`)
  with confidence bands and diagnostics; rolling-origin backtests reporting MAPE vs a naive
  baseline, directional accuracy, and confidence-band coverage (statistical scenarios, not advice)
- **Market data** — adapters for Yahoo Finance (`yfinance`, optional), Stooq, FRED economic series,
  Frankfurter FX rates, local CSV, and an offline synthetic `sample` source; source registry,
  returns conversion, optional disk cache, and price data-quality checks (missing, stale,
  non-positive, outlier, and gap diagnostics)
- **REST API** — FastAPI service with OpenAPI docs, optional API-key protection, per-client rate
  limiting, structured audit logging, and configurable CORS
- **Web dashboard** — no-build HTML/CSS/JS UI at `/ui/` with 8 tabs: Future Prediction (offline
  demo mode, source selector, chart tooltip, projection table, CSV/PNG export, model validation),
  Risk (VaR), Stress & Drawdown, Attribution, Performance, Fixed Income, Optimizer (with frontier
  chart), and Portfolio

## Quick Start

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
uv pip install -e ".[data]"   # optional: live Yahoo Finance via yfinance
uv run pytest -q
uv run ruff check src tests examples
uv run mypy
uv run python examples/demo.py
uv run uvicorn openaladdin.api.app:app --reload
```

Then open http://127.0.0.1:8000/ui/ for the web dashboard (the root `/` redirects there)
or http://127.0.0.1:8000/docs for interactive OpenAPI docs. The dashboard loads an offline
synthetic demo forecast automatically, so no network access or API keys are needed to explore it.

Optional real-browser smoke test (Playwright + Chromium):

```bash
uv pip install -e ".[dev,e2e]"
uv run playwright install chromium
OPENALADDIN_E2E=1 uv run pytest -q tests/test_ui_e2e.py
```

## Documentation

- `AGENTS.md` — conventions for coding agents
- `INSTRUCTIONS.md` — operator and contributor guide (library, data, API, UI, configuration)
- `INFRASTRUCTURE.md` — architecture, security, and deployment
- `PROGRESS.md` — roadmap and work log
- `BlackRock_Aladdin_Functions_and_Algorithms.md` — background reference

## License

MIT — see `LICENSE`. Provided for educational and research purposes only — not investment advice.
Forecasts are statistical scenario simulations from historical data and are not guarantees.
# OpenAladdin
# OpenAladdin
