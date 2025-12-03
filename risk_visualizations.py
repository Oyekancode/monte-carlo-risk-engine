"""
Visualization Tools for Monte Carlo Risk Assessment
===================================================
Create professional charts for risk analysis and reporting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import List, Dict
from monte_carlo_engine import MonteCarloEngine, RiskMetrics


def plot_return_distribution(terminal_returns: np.ndarray, 
                            confidence_levels: List[float] = [0.95, 0.99],
                            save_path: str = None):
    """
    Plot distribution of terminal returns with VaR markers.
    
    Parameters:
    -----------
    terminal_returns : np.ndarray
        Simulated terminal returns
    confidence_levels : List[float]
        VaR confidence levels to mark
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Histogram
    ax.hist(terminal_returns * 100, bins=100, density=True, 
           alpha=0.7, color='steelblue', edgecolor='black', linewidth=0.5)
    
    # Overlay normal distribution for comparison
    mu = np.mean(terminal_returns) * 100
    sigma = np.std(terminal_returns) * 100
    x = np.linspace(terminal_returns.min() * 100, terminal_returns.max() * 100, 100)
    from scipy import stats
    ax.plot(x, stats.norm.pdf(x, mu, sigma), 'r--', linewidth=2, 
           label='Normal Distribution', alpha=0.8)
    
    # Mark VaR levels
    colors = ['orange', 'red']
    for i, conf in enumerate(confidence_levels):
        var = np.percentile(terminal_returns, (1 - conf) * 100) * 100
        ax.axvline(var, color=colors[i], linestyle='--', linewidth=2,
                  label=f'VaR {conf*100:.0f}%: {var:.2f}%')
    
    # Mark mean
    ax.axvline(mu, color='green', linestyle='-', linewidth=2,
              label=f'Expected Return: {mu:.2f}%')
    
    ax.set_xlabel('Portfolio Return (%)', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Distribution of Simulated Portfolio Returns', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Chart saved: {save_path}")
    
    return fig


def plot_simulation_paths(mc_engine: MonteCarloEngine, 
                         n_paths_to_show: int = 100,
                         save_path: str = None):
    """
    Plot sample simulation paths.
    
    Parameters:
    -----------
    mc_engine : MonteCarloEngine
        Monte Carlo engine with simulation results
    n_paths_to_show : int
        Number of paths to display
    save_path : str, optional
        Path to save figure
    """
    if mc_engine.portfolio_values is None:
        raise ValueError("Must run simulations first")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Select random paths to show
    n_total = mc_engine.portfolio_values.shape[0]
    indices = np.random.choice(n_total, min(n_paths_to_show, n_total), replace=False)
    
    # Plot paths
    for idx in indices:
        ax.plot(mc_engine.portfolio_values[idx, :], 
               color='steelblue', alpha=0.1, linewidth=0.5)
    
    # Plot mean path
    mean_path = np.mean(mc_engine.portfolio_values, axis=0)
    ax.plot(mean_path, color='red', linewidth=2.5, label='Mean Path')
    
    # Plot percentiles
    p5 = np.percentile(mc_engine.portfolio_values, 5, axis=0)
    p95 = np.percentile(mc_engine.portfolio_values, 95, axis=0)
    ax.plot(p5, color='orange', linestyle='--', linewidth=2, label='5th Percentile')
    ax.plot(p95, color='green', linestyle='--', linewidth=2, label='95th Percentile')
    
    # Mark initial value
    initial = mc_engine.portfolio.total_value()
    ax.axhline(initial, color='black', linestyle=':', linewidth=1.5, 
              label=f'Initial Value: ${initial:,.0f}')
    
    ax.set_xlabel('Trading Days', fontsize=12)
    ax.set_ylabel('Portfolio Value ($)', fontsize=12)
    ax.set_title(f'Monte Carlo Simulation: {n_paths_to_show} Sample Paths', 
                fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Format y-axis
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Chart saved: {save_path}")
    
    return fig


def plot_var_cvar_comparison(risk_metrics: RiskMetrics, save_path: str = None):
    """
    Plot VaR and CVaR at different confidence levels.
    
    Parameters:
    -----------
    risk_metrics : RiskMetrics
        Risk metrics object
    save_path : str, optional
        Path to save figure
    """
    confidence_levels = [0.90, 0.95, 0.99]
    
    var_values = [risk_metrics.var_percentage(cl) for cl in confidence_levels]
    cvar_values = [risk_metrics.cvar_percentage(cl) for cl in confidence_levels]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(confidence_levels))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, var_values, width, label='VaR', 
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, cvar_values, width, label='CVaR', 
                   color='coral', alpha=0.8)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}%',
                   ha='center', va='bottom', fontsize=10)
    
    ax.set_xlabel('Confidence Level', fontsize=12)
    ax.set_ylabel('Loss (% of Portfolio)', fontsize=12)
    ax.set_title('Value at Risk (VaR) vs Conditional VaR (CVaR)', 
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{cl*100:.0f}%' for cl in confidence_levels])
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Chart saved: {save_path}")
    
    return fig


def plot_tail_risk_analysis(terminal_returns: np.ndarray, save_path: str = None):
    """
    Plot Q-Q plot and tail analysis.
    
    Parameters:
    -----------
    terminal_returns : np.ndarray
        Simulated terminal returns
    save_path : str, optional
        Path to save figure
    """
    from scipy import stats
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Q-Q plot
    stats.probplot(terminal_returns, dist="norm", plot=ax1)
    ax1.set_title('Q-Q Plot: Returns vs Normal Distribution', 
                 fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Tail analysis
    sorted_returns = np.sort(terminal_returns) * 100
    n = len(sorted_returns)
    tail_pct = 0.05  # Focus on worst 5%
    n_tail = int(n * tail_pct)
    
    ax2.hist(sorted_returns[:n_tail], bins=30, density=True,
            alpha=0.7, color='red', edgecolor='black', linewidth=0.5)
    ax2.set_xlabel('Return (%)', fontsize=12)
    ax2.set_ylabel('Probability Density', fontsize=12)
    ax2.set_title(f'Left Tail Distribution (Worst {tail_pct*100:.0f}% of Outcomes)', 
                 fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Chart saved: {save_path}")
    
    return fig


def plot_stress_test_results(stress_results: pd.DataFrame, save_path: str = None):
    """
    Plot stress test scenario impacts.
    
    Parameters:
    -----------
    stress_results : pd.DataFrame
        Stress test results
    save_path : str, optional
        Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Extract percentage changes
    scenarios = stress_results['Scenario'].values
    losses = []
    for loss_str in stress_results['Portfolio Loss (%)'].values:
        # Parse percentage string
        loss_val = float(loss_str.replace('%', ''))
        losses.append(loss_val)
    
    # Sort by severity
    sorted_indices = np.argsort(losses)
    scenarios = scenarios[sorted_indices]
    losses = np.array(losses)[sorted_indices]
    
    # Color code by severity
    colors = ['green' if l >= 0 else 'yellow' if l > -10 else 'orange' if l > -25 else 'red' 
             for l in losses]
    
    bars = ax.barh(range(len(scenarios)), losses, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels
    for i, (bar, loss) in enumerate(zip(bars, losses)):
        ax.text(loss - 1, i, f'{loss:.1f}%', 
               ha='right' if loss < 0 else 'left', va='center', fontweight='bold')
    
    ax.set_yticks(range(len(scenarios)))
    ax.set_yticklabels(scenarios)
    ax.set_xlabel('Portfolio Impact (%)', fontsize=12)
    ax.set_title('Stress Test: Portfolio Impact by Scenario', 
                fontsize=14, fontweight='bold')
    ax.axvline(0, color='black', linewidth=1.5)
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Chart saved: {save_path}")
    
    return fig


def plot_method_comparison(comparison_df: pd.DataFrame, save_path: str = None):
    """
    Plot comparison of VaR methods.
    
    Parameters:
    -----------
    comparison_df : pd.DataFrame
        Comparison table from VaRComparison
    save_path : str, optional
        Path to save figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    methods = comparison_df['Method'].values
    
    # Extract VaR 95%
    var_95 = []
    for val_str in comparison_df['VaR 95%'].values:
        val = float(val_str.replace('$', '').replace(',', ''))
        var_95.append(val)
    
    # Extract CVaR 95%
    cvar_95 = []
    for val_str in comparison_df['CVaR 95%'].values:
        val = float(val_str.replace('$', '').replace(',', ''))
        cvar_95.append(val)
    
    # VaR comparison
    x = np.arange(len(methods))
    width = 0.35
    
    ax1.bar(x, var_95, width, label='VaR 95%', color='steelblue', alpha=0.8)
    ax1.set_ylabel('VaR ($)', fontsize=12)
    ax1.set_title('VaR 95% by Method', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=15, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    # CVaR comparison
    ax2.bar(x, cvar_95, width, label='CVaR 95%', color='coral', alpha=0.8)
    ax2.set_ylabel('CVaR ($)', fontsize=12)
    ax2.set_title('CVaR 95% by Method', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=15, ha='right')
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Chart saved: {save_path}")
    
    return fig


def create_all_visualizations(mc_engine: MonteCarloEngine, 
                             risk_metrics: RiskMetrics,
                             stress_results: pd.DataFrame = None,
                             comparison_df: pd.DataFrame = None,
                             output_dir: str = "."):
    """
    Generate all visualization charts.
    
    Parameters:
    -----------
    mc_engine : MonteCarloEngine
        Monte Carlo engine with results
    risk_metrics : RiskMetrics
        Risk metrics calculator
    stress_results : pd.DataFrame, optional
        Stress test results
    comparison_df : pd.DataFrame, optional
        Method comparison results
    output_dir : str
        Directory to save charts
    """
    print("\n📊 Generating visualizations...")
    
    terminal_returns = mc_engine.get_terminal_returns()
    
    # Return distribution
    plot_return_distribution(terminal_returns, 
                            save_path=f"{output_dir}/return_distribution.png")
    
    # Simulation paths
    plot_simulation_paths(mc_engine, 
                         save_path=f"{output_dir}/simulation_paths.png")
    
    # VaR/CVaR comparison
    plot_var_cvar_comparison(risk_metrics, 
                            save_path=f"{output_dir}/var_cvar_comparison.png")
    
    # Tail risk analysis
    plot_tail_risk_analysis(terminal_returns, 
                           save_path=f"{output_dir}/tail_risk_analysis.png")
    
    # Stress test results (if provided)
    if stress_results is not None:
        plot_stress_test_results(stress_results, 
                                save_path=f"{output_dir}/stress_test_results.png")
    
    # Method comparison (if provided)
    if comparison_df is not None:
        plot_method_comparison(comparison_df, 
                             save_path=f"{output_dir}/method_comparison.png")
    
    print("✓ All visualizations generated!\n")
    
    plt.close('all')
