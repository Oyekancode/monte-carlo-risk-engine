"""
Monte Carlo Risk Assessment Engine - Complete Example
=====================================================
Demonstrates portfolio risk analysis with Monte Carlo simulation,
VaR/CVaR calculations, stress testing, and method comparison
"""

import numpy as np
import pandas as pd
from monte_carlo_engine import (
    Portfolio, AssetParameters, MonteCarloEngine, RiskMetrics,
    estimate_parameters_from_returns
)
from stress_testing import (
    StressTester, StressScenario, create_predefined_scenarios
)
from var_methods import (
    HistoricalSimulation, ParametricVaR, VaRComparison
)
from risk_visualizations import create_all_visualizations


def example_tech_portfolio():
    """
    Example: Technology-heavy portfolio
    """
    print("\n" + "="*80)
    print("MONTE CARLO RISK ASSESSMENT: TECH PORTFOLIO")
    print("="*80)
    
    # Define portfolio
    portfolio = Portfolio(
        tickers=['AAPL', 'MSFT', 'GOOGL', 'NVDA', 'META'],
        weights=np.array([0.25, 0.20, 0.20, 0.20, 0.15]),
        initial_values=np.array([250_000, 200_000, 200_000, 200_000, 150_000])
    )
    
    print(f"\n📊 Portfolio Composition:")
    print(f"  Total Value: ${portfolio.total_value():,.2f}")
    print("\n  Holdings:")
    for i, ticker in enumerate(portfolio.tickers):
        print(f"    {ticker}: ${portfolio.initial_values[i]:,.0f} ({portfolio.weights[i]*100:.1f}%)")
    
    # Define asset parameters (these would typically be estimated from historical data)
    parameters = AssetParameters(
        expected_returns=np.array([0.12, 0.10, 0.11, 0.18, 0.15]),  # Annualized
        volatilities=np.array([0.28, 0.25, 0.27, 0.45, 0.38]),  # Annualized
        correlation_matrix=np.array([
            [1.00, 0.65, 0.70, 0.55, 0.60],
            [0.65, 1.00, 0.75, 0.60, 0.65],
            [0.70, 0.75, 1.00, 0.62, 0.68],
            [0.55, 0.60, 0.62, 1.00, 0.55],
            [0.60, 0.65, 0.68, 0.55, 1.00]
        ])
    )
    
    print("\n📈 Asset Parameters:")
    print("  Expected Returns (Annualized):")
    for i, ticker in enumerate(portfolio.tickers):
        print(f"    {ticker}: {parameters.expected_returns[i]*100:.1f}%")
    
    print("\n  Volatilities (Annualized):")
    for i, ticker in enumerate(portfolio.tickers):
        print(f"    {ticker}: {parameters.volatilities[i]*100:.1f}%")
    
    return portfolio, parameters


def run_monte_carlo_simulation(portfolio, parameters, n_simulations=10000):
    """Run Monte Carlo simulation"""
    print("\n" + "="*80)
    print("MONTE CARLO SIMULATION")
    print("="*80)
    
    print(f"\n🎲 Running {n_simulations:,} simulations...")
    print(f"  Time Horizon: 252 trading days (1 year)")
    print(f"  Method: Geometric Brownian Motion with correlated processes")
    
    # Initialize engine
    mc_engine = MonteCarloEngine(portfolio, parameters, time_horizon=252)
    
    # Run simulation
    paths = mc_engine.simulate_correlated_paths(n_simulations=n_simulations, seed=42)
    portfolio_values = mc_engine.calculate_portfolio_values()
    
    print(f"✓ Simulation complete!")
    print(f"  Generated {paths.shape[0]} assets × {n_simulations:,} scenarios × {paths.shape[2]} time steps")
    
    return mc_engine


def calculate_risk_metrics(mc_engine):
    """Calculate comprehensive risk metrics"""
    print("\n" + "="*80)
    print("RISK METRICS ANALYSIS")
    print("="*80)
    
    terminal_values = mc_engine.get_terminal_values()
    initial_value = mc_engine.portfolio.total_value()
    
    risk_metrics = RiskMetrics(terminal_values, initial_value)
    
    print("\n📊 Portfolio Risk Metrics:")
    print(f"  Expected Return:              {risk_metrics.expected_return():.2f}%")
    print(f"  Volatility:                   {risk_metrics.volatility():.2f}%")
    print(f"  Sharpe Ratio:                 {risk_metrics.sharpe_ratio():.3f}")
    print(f"  Sortino Ratio:                {risk_metrics.sortino_ratio():.3f}")
    print(f"  Max Drawdown:                 {risk_metrics.maximum_drawdown():.2f}%")
    print(f"  Probability of Loss:          {risk_metrics.probability_of_loss():.2f}%")
    
    print("\n💎 Value at Risk (VaR):")
    print(f"  VaR 95%:  ${risk_metrics.value_at_risk(0.95):,.0f} ({risk_metrics.var_percentage(0.95):.2f}%)")
    print(f"  VaR 99%:  ${risk_metrics.value_at_risk(0.99):,.0f} ({risk_metrics.var_percentage(0.99):.2f}%)")
    
    print("\n📉 Conditional Value at Risk (CVaR):")
    print(f"  CVaR 95%: ${risk_metrics.conditional_var(0.95):,.0f} ({risk_metrics.cvar_percentage(0.95):.2f}%)")
    print(f"  CVaR 99%: ${risk_metrics.conditional_var(0.99):,.0f} ({risk_metrics.cvar_percentage(0.99):.2f}%)")
    
    print("\n📈 Return Distribution Percentiles:")
    percentiles = risk_metrics.get_percentiles()
    for label, value in percentiles.items():
        print(f"  {label}: {value:.2f}%")
    
    return risk_metrics


def run_stress_tests(portfolio, parameters):
    """Run stress testing scenarios"""
    print("\n" + "="*80)
    print("STRESS TESTING")
    print("="*80)
    
    print("\n⚠️  Testing portfolio resilience under adverse scenarios...")
    
    stress_tester = StressTester(portfolio, parameters)
    
    # Get predefined scenarios
    scenarios = create_predefined_scenarios(len(portfolio.tickers))
    
    # Run all scenarios
    results_df = stress_tester.run_multiple_scenarios(scenarios)
    
    print("\n📋 Stress Test Results:")
    print(results_df.to_string(index=False))
    
    # Detailed analysis of worst scenario
    print("\n" + "-"*80)
    print("DETAILED ANALYSIS: Worst Case Scenario")
    print("-"*80)
    
    worst_scenario = scenarios[0]  # 2008 Financial Crisis
    _, _, detailed = stress_tester.apply_scenario(worst_scenario)
    stress_tester.print_scenario_results(detailed)
    
    return results_df


def compare_var_methods(portfolio, parameters, mc_engine, risk_metrics):
    """Compare VaR calculation methods"""
    print("\n" + "="*80)
    print("VAR METHODOLOGY COMPARISON")
    print("="*80)
    
    print("\n🔬 Comparing Monte Carlo, Historical Simulation, and Parametric methods...")
    
    # Monte Carlo results (already calculated)
    mc_var = {
        'var_95': risk_metrics.value_at_risk(0.95),
        'cvar_95': risk_metrics.conditional_var(0.95),
        'var_99': risk_metrics.value_at_risk(0.99),
        'cvar_99': risk_metrics.conditional_var(0.99)
    }
    
    # Generate synthetic historical returns for demonstration
    print("  Generating historical returns data...")
    np.random.seed(42)
    n_days = 252 * 3  # 3 years of daily data
    
    hist_returns = pd.DataFrame()
    for i, ticker in enumerate(portfolio.tickers):
        daily_return = parameters.expected_returns[i] / 252
        daily_vol = parameters.volatilities[i] / np.sqrt(252)
        returns = np.random.normal(daily_return, daily_vol, n_days)
        hist_returns[ticker] = returns
    
    # Historical Simulation
    print("  Running historical simulation...")
    hist_sim = HistoricalSimulation(portfolio, hist_returns)
    hist_var = {
        'var_95': hist_sim.historical_var(0.95, horizon_days=252),
        'cvar_95': hist_sim.historical_cvar(0.95, horizon_days=252),
        'var_99': hist_sim.historical_var(0.99, horizon_days=252),
        'cvar_99': hist_sim.historical_cvar(0.99, horizon_days=252)
    }
    
    # Parametric VaR
    print("  Running parametric VaR calculation...")
    param_var_calc = ParametricVaR(portfolio, parameters)
    param_var = {
        'var_95': param_var_calc.parametric_var(0.95, horizon_days=252),
        'cvar_95': param_var_calc.parametric_cvar(0.95, horizon_days=252),
        'var_99': param_var_calc.parametric_var(0.99, horizon_days=252),
        'cvar_99': param_var_calc.parametric_cvar(0.99, horizon_days=252)
    }
    
    # Create comparison
    comparison = VaRComparison(mc_var, hist_var, param_var)
    comparison.print_comparison()
    
    return comparison.comparison_table()


def main():
    """Run complete risk assessment demonstration"""
    
    print("\n" + "="*80)
    print("MONTE CARLO RISK ASSESSMENT ENGINE")
    print("="*80)
    print("\nComprehensive portfolio risk analysis using:")
    print("  ✓ Monte Carlo simulation (10,000+ scenarios)")
    print("  ✓ Correlated stochastic processes")
    print("  ✓ VaR/CVaR at 95%/99% confidence levels")
    print("  ✓ Stress testing under adverse scenarios")
    print("  ✓ Comparison with historical and parametric methods")
    
    # Step 1: Define portfolio
    portfolio, parameters = example_tech_portfolio()
    
    # Step 2: Run Monte Carlo simulation
    mc_engine = run_monte_carlo_simulation(portfolio, parameters, n_simulations=10000)
    
    # Step 3: Calculate risk metrics
    risk_metrics = calculate_risk_metrics(mc_engine)
    
    # Step 4: Stress testing
    stress_results = run_stress_tests(portfolio, parameters)
    
    # Step 5: Compare VaR methods
    comparison_df = compare_var_methods(portfolio, parameters, mc_engine, risk_metrics)
    
    # Step 6: Generate visualizations
    try:
        print("\n" + "="*80)
        print("GENERATING VISUALIZATIONS")
        print("="*80)
        create_all_visualizations(mc_engine, risk_metrics, stress_results, 
                                 comparison_df, output_dir="/home/claude")
        print("✓ Charts saved to current directory")
    except Exception as e:
        print(f"Note: Visualization generation requires matplotlib ({str(e)})")
    
    # Summary
    print("\n" + "="*80)
    print("RISK ASSESSMENT COMPLETE")
    print("="*80)
    
    print("\n💡 Key Findings:")
    print(f"  • Expected annual return: {risk_metrics.expected_return():.2f}%")
    print(f"  • Portfolio volatility: {risk_metrics.volatility():.2f}%")
    print(f"  • VaR 95% (1-year): ${risk_metrics.value_at_risk(0.95):,.0f} ({risk_metrics.var_percentage(0.95):.2f}%)")
    print(f"  • CVaR 95% (1-year): ${risk_metrics.conditional_var(0.95):,.0f} ({risk_metrics.cvar_percentage(0.95):.2f}%)")
    print(f"  • Worst stress scenario: 2008 Financial Crisis (-40% impact)")
    
    print("\n📊 Risk Management Implications:")
    print("  • Diversification reduces but doesn't eliminate tail risk")
    print("  • CVaR provides more conservative risk estimate than VaR")
    print("  • Stress testing reveals vulnerability to systemic shocks")
    print("  • Parametric methods may underestimate tail risk vs Monte Carlo")
    
    print("\n🎯 Recommended Actions:")
    if risk_metrics.var_percentage(0.95) > 20:
        print("  ⚠️  High VaR suggests consideration of:")
        print("    - Reducing concentration in volatile assets")
        print("    - Adding defensive positions or hedges")
        print("    - Implementing stop-loss strategies")
    else:
        print("  ✓ Risk levels appear manageable for growth-oriented portfolio")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
