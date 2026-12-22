# AGENTS.md — Guide for Coding Agents

## Project

**OpenALADDIN** is an open-source, educational investment-management and risk-analytics platform inspired by the *functional architecture* of BlackRock Aladdin. It is **not affiliated with, endorsed by, or derived from BlackRock proprietary code**. Never copy proprietary materials or use BlackRock trademarks as product branding.

Mission: provide transparent, tested implementations of the core algorithms behind an institutional investment platform — portfolio management, risk (VaR / ES / stress), performance attribution, fixed-income analytics, portfolio optimization, and forward price simulation — exposed through a Python library, an HTTP API, and a lightweight web dashboard.

## Repository Map

```
AGENTS.md            This file — rules for agents
INSTRUCTIONS.md      Operator / contributor handbook (setup, run, usage)
INFRASTRUCTURE.md    Architecture, stack, data flow, deployment, configuration
PROGRESS.md          Living roadmap and task status — UPDATE AFTER EVERY WORK SESSION
README.md            Public entry point
pyproject.toml       Packaging, dependencies, tool config
src/openaladdin/     Library source
  portfolio.py       Portfolio, Position, valuation, weights
  risk/              Covariance, VaR, ES, risk contributions, drawdowns, stress
  performance/       Returns, risk-adjusted metrics, Brinson attribution
  fixed_income/      Bond pricing, yield, duration, convexity, DV01
  optimization/      Mean-variance and efficient frontier
  forecast/          Seeded forward price simulation (GBM / bootstrap / ensemble)
  data/              Market data adapters (yfinance, stooq, FRED, Frankfurter, CSV), caching service
  api/               FastAPI application
  web/               Static web dashboard (HTML/CSS/JS) served at /ui/
  sample_data.py     Deterministic synthetic data for demos/tests
tests/               pytest suite (mirrors src layout)
examples/            Runnable demos
```

## Commands

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"          # core + tests
uv pip install -e ".[dev,data]"     # adds yfinance for live Yahoo Finance data
uv run pytest -q
uv run python examples/demo.py
uv run uvicorn openaladdin.api.app:app --reload
```

- Always activate/use the project virtualenv (`.venv`) through `uv run`.
- Run the full test suite before declaring work done.
- Do not commit `.venv/`, caches, or generated artifacts.

## Coding Conventions

- Python 3.12+, full type hints, `from __future__ import annotations`.
- Pure functions for math; dataclasses for domain objects; no hidden global state.
- NumPy arrays are the canonical numeric format; validate shapes and raise `ValueError` with clear messages.
- Document formulas in docstrings (e.g., `VaR = z * sqrt(w^T Σ w)`), and cite conventions (e.g., sample vs. EWMA covariance).
- Keep numerical routines deterministic: any Monte Carlo function accepts an explicit `seed`.
- Avoid heavy dependencies beyond `numpy`, `scipy`, `pandas`, `fastapi`, `uvicorn`, `pydantic`.
- Errors: raise `ValueError` for invalid input in the library; the API maps them to HTTP 422.

## Testing Requirements

- Every new analytical function needs unit tests: known-value cases plus property tests (e.g., ES ≥ VaR, Brinson components sum to active return, duration matches finite-difference price sensitivity).
- Tests must be fast and offline (no network, no real market data).
- API tests use `fastapi.testclient.TestClient`.

## Scope Guardrails

- **In scope:** analytics engine, portfolio/risk/performance/fixed income/optimization modules, forecast module, REST API, web dashboard, sample data, docs, examples.
- **Out of scope for now:** order execution, real market-data feeds, real custodian integrations, authentication/SSO, persistent database, proprietary vendor models.
- Do not fabricate "official BlackRock" behavior; label everything as an open reimplementation of standard financial methods.

## Workflow / Definition of Done

1. Read `PROGRESS.md` to see current tasks.
2. Implement the smallest coherent vertical slice, with tests.
3. Run `uv run pytest -q`; all green.
4. Update `PROGRESS.md` (mark done, log decisions, add follow-ups) and `INSTRUCTIONS.md` if usage changed.
5. Report changed files and remaining risks to the user.
