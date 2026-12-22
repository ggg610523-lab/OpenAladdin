"""End-to-end OpenALADDIN demo using deterministic synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from openaladdin import Portfolio, Position
from openaladdin.data import MarketDataService, SampleSource, assess_price_quality
from openaladdin.fixed_income import bond_analytics
from openaladdin.forecast import backtest_forecast, forecast_prices
from openaladdin.optimization import efficient_frontier, mean_variance_optimize
from openaladdin.performance import (
    annualized_return,
    annualized_volatility,
    brinson_fachler,
    sharpe_ratio,
)
from openaladdin.risk import (
    component_risk_contributions,
    drawdown_analysis,
    ewma_covariance,
    historical_expected_shortfall,
    historical_var,
    monte_carlo_var,
    parametric_var,
    stress_test,
)
from openaladdin.sample_data import synthetic_returns


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main() -> None:
    symbols = ["EQ_US", "EQ_INTL", "BONDS", "GOLD"]
    prices = {"EQ_US": 500.0, "EQ_INTL": 220.0, "BONDS": 98.0, "GOLD": 185.0}
    portfolio = Portfolio.from_positions(
        [
            Position("EQ_US", quantity=8_000, price=prices["EQ_US"], asset_class="equity", sector="US Equity"),
            Position("EQ_INTL", quantity=12_000, price=prices["EQ_INTL"], asset_class="equity", sector="Intl Equity"),
            Position("BONDS", quantity=30_000, price=prices["BONDS"], asset_class="fixed_income", sector="Rates"),
            Position("GOLD", quantity=5_000, price=prices["GOLD"], asset_class="commodity", sector="Commodities"),
        ],
        name="Demo Multi-Asset Fund",
        cash=500_000.0,
    )

    section("1. Portfolio")
    print(f"NAV: ${portfolio.nav:,.2f}")
    print(pd.DataFrame(portfolio.to_dict()["positions"]).to_string(index=False))

    returns = synthetic_returns(
        n_periods=750,
        n_assets=len(symbols),
        symbols=symbols,
        seed=42,
        volatility=[0.011, 0.013, 0.003, 0.009],
        correlation=0.25,
    )
    weights = portfolio.weights()  # cash excluded from risk assets here
    print("\nWeights (ex-cash):", dict(zip(symbols, np.round(weights, 4).tolist(), strict=True)))

    section("2. Risk")
    cov = ewma_covariance(returns.to_numpy(), decay=0.94)
    value = portfolio.positions_value
    print(f"Parametric 95% 1-day VaR : ${parametric_var(weights, cov, 0.95, portfolio_value=value):,.0f}")
    print(
        f"Historical 95% 1-day VaR : "
        f"${historical_var(returns.to_numpy(), weights, 0.95, portfolio_value=value):,.0f}"
    )
    print(
        f"Historical 95% ES        : "
        f"${historical_expected_shortfall(returns.to_numpy(), weights, 0.95, portfolio_value=value):,.0f}"
    )
    print(
        f"Monte Carlo 95% VaR      : "
        f"${monte_carlo_var(weights, cov, 0.95, portfolio_value=value, n_sims=50_000, seed=7):,.0f}"
    )

    contrib = component_risk_contributions(weights, cov)
    print("\nRisk contributions (daily volatility):")
    print(
        pd.DataFrame(
            {
                "symbol": symbols,
                "weight": np.round(weights, 4),
                "component": np.round(contrib.component, 6),
                "percent": np.round(contrib.percent, 4),
            }
        ).to_string(index=False)
    )

    port_returns = returns.to_numpy() @ weights
    dd = drawdown_analysis(port_returns)
    print(f"\nMax drawdown: {dd.max_drawdown:.2%}; longest underwater stretch: {dd.max_drawdown_duration} days")

    stress = stress_test(
        weights,
        {
            "Equity -15% / Bonds +2% / Gold +5%": np.array([-0.15, -0.15, 0.02, 0.05]),
            "Rates +100bp": np.array([-0.04, -0.04, -0.06, 0.0]),
            "Risk-off": np.array([-0.10, -0.12, 0.03, 0.04]),
        },
        portfolio_value=value,
    )
    print("\nStress scenarios:")
    for result in stress:
        print(f"  {result.scenario:<45} P&L ${result.pnl:>14,.0f}")

    section("3. Performance")
    print(f"Annualized return     : {annualized_return(port_returns):.2%}")
    print(f"Annualized volatility : {annualized_volatility(port_returns):.2%}")
    print(f"Sharpe ratio (0% rf)  : {sharpe_ratio(port_returns):.2f}")

    attribution = brinson_fachler(
        portfolio_weights={"Equity": 0.55, "Fixed Income": 0.30, "Commodities": 0.15},
        benchmark_weights={"Equity": 0.50, "Fixed Income": 0.40, "Commodities": 0.10},
        portfolio_returns={"Equity": 0.074, "Fixed Income": 0.018, "Commodities": 0.041},
        benchmark_returns={"Equity": 0.068, "Fixed Income": 0.022, "Commodities": 0.035},
    )
    print("\nBrinson-Fachler attribution:")
    print(attribution.table.round(5).to_string())
    print(
        f"Active return: {attribution.active_return:.4%} = "
        f"allocation {attribution.total_allocation:.4%} + "
        f"selection {attribution.total_selection:.4%} + "
        f"interaction {attribution.total_interaction:.4%}"
    )

    section("4. Fixed Income")
    bond = bond_analytics(face=1000.0, coupon_rate=0.05, ytm=0.045, maturity_years=10.0, frequency=2)
    print(f"10y 5% bond @ 4.5% ytm -> price ${bond.price:.2f}")
    print(
        f"Macaulay duration {bond.macaulay_duration:.2f}y, "
        f"modified duration {bond.modified_duration:.2f}, "
        f"convexity {bond.convexity:.2f}, DV01 ${bond.dv01:.2f}"
    )

    section("5. Optimization")
    mu = np.array([0.075, 0.060, 0.025, 0.040])
    cov_assets = ewma_covariance(returns.to_numpy(), decay=0.97) * 252
    opt = mean_variance_optimize(mu, cov_assets, risk_aversion=3.0)
    print("Mean-variance optimal weights (risk aversion 3.0):")
    for symbol, weight in zip(symbols, opt.weights, strict=True):
        print(f"  {symbol:<8} {weight:8.2%}")
    print(f"  Expected return {opt.expected_return:.2%}, volatility {opt.volatility:.2%}")

    frontier = efficient_frontier(mu, cov_assets, n_points=8)
    print("\nEfficient frontier (selected points):")
    print(frontier[["risk_aversion", "expected_return", "volatility"]].round(4).to_string(index=False))

    section("6. Market data, quality checks & forecast (offline synthetic demo source)")
    service = MarketDataService([SampleSource()])
    prices = service.fetch_prices(
        "sample", ["AAPL", "MSFT"], start="2023-01-03", end="2025-06-30"
    )
    quality = assess_price_quality(prices)
    print(
        f"Loaded {len(prices)} rows for {list(prices.columns)}; data clean: {quality.clean}"
    )
    for item in quality.symbols:
        issues = "; ".join(item.issues) if item.issues else "none"
        print(
            f"  {item.symbol}: {item.observations} obs, missing {item.missing}, "
            f"outliers {item.outlier_count}, issues: {issues}"
        )

    aapl = prices["AAPL"]
    forecast = forecast_prices(
        aapl,
        horizon=30,
        model="ensemble",
        confidence=0.9,
        n_sims=1000,
        seed=42,
        symbol="AAPL",
    )
    print("\nAAPL ensemble forecast (30 trading days, 90% band, synthetic data):")
    print(
        f"  Last price ${forecast.last_price:,.2f} -> expected ${forecast.expected_price:,.2f} "
        f"({forecast.expected_return:+.2%}), P(up) {forecast.probability_up:.1%}"
    )
    print(
        f"  Band ${forecast.lower[-1]:,.2f} - ${forecast.upper[-1]:,.2f} "
        f"by {forecast.forecast_dates[-1].date()}"
    )

    backtest = backtest_forecast(
        aapl,
        horizon=10,
        model="ensemble",
        n_sims=200,
        seed=7,
        step=10,
        max_windows=6,
        min_train_observations=60,
        symbol="AAPL",
    )
    print(
        f"\nRolling backtest ({backtest.n_windows} windows, 10-day horizon): "
        f"MAPE {backtest.mape:.2%} vs naive {backtest.baseline_mape:.2%}, "
        f"directional accuracy {backtest.directional_accuracy:.1%}, "
        f"band coverage {backtest.interval_coverage:.1%}"
    )
    print(
        "\nAll forecast numbers above come from synthetic demo data and are statistical "
        "scenarios — not investment advice. Start the API with "
        "`uv run uvicorn openaladdin.api.app:app` and open http://127.0.0.1:8000/ui/ "
        "for the interactive dashboard."
    )


if __name__ == "__main__":
    main()
