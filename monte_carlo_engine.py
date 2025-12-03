"""
Monte Carlo Risk Assessment Engine
===================================
Sophisticated portfolio risk measurement using Monte Carlo simulation,
VaR/CVaR calculations, and stress testing.
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from datetime import datetime, timedelta


@dataclass
class Portfolio:
    """Portfolio definition with positions and weights"""
    tickers: List[str]
    weights: np.ndarray
    initial_values: np.ndarray  # Initial value per position
    
    def __post_init__(self):
        """Validate portfolio data"""
        if len(self.tickers) != len(self.weights):
            raise ValueError("Number of tickers must match number of weights")
        if not np.isclose(np.sum(self.weights), 1.0):
            raise ValueError(f"Weights must sum to 1.0, got {np.sum(self.weights)}")
        if len(self.initial_values) != len(self.tickers):
            raise ValueError("Number of initial values must match number of tickers")
    
    def total_value(self) -> float:
        """Calculate total portfolio value"""
        return np.sum(self.initial_values)


@dataclass
class AssetParameters:
    """Statistical parameters for each asset"""
    expected_returns: np.ndarray  # Annualized expected returns
    volatilities: np.ndarray      # Annualized volatilities
    correlation_matrix: np.ndarray
    
    def __post_init__(self):
        """Validate parameters"""
        n = len(self.expected_returns)
        if len(self.volatilities) != n:
            raise ValueError("Dimension mismatch in parameters")
        if self.correlation_matrix.shape != (n, n):
            raise ValueError("Correlation matrix dimensions don't match number of assets")
        # Check correlation matrix is valid
        if not np.allclose(self.correlation_matrix, self.correlation_matrix.T):
            raise ValueError("Correlation matrix must be symmetric")
        if not np.allclose(np.diag(self.correlation_matrix), 1.0):
            raise ValueError("Correlation matrix diagonal must be 1.0")


class MonteCarloEngine:
    """
    Monte Carlo simulation engine for portfolio risk assessment.
    
    Uses geometric Brownian motion with correlated processes.
    """
    
    def __init__(self, portfolio: Portfolio, parameters: AssetParameters, 
                 time_horizon: int = 252, dt: float = 1/252):
        """
        Initialize Monte Carlo engine.
        
        Parameters:
        -----------
        portfolio : Portfolio
            Portfolio definition
        parameters : AssetParameters
            Statistical parameters for simulation
        time_horizon : int
            Time horizon in trading days (default 252 = 1 year)
        dt : float
            Time step in years (default 1/252 = 1 day)
        """
        self.portfolio = portfolio
        self.parameters = parameters
        self.time_horizon = time_horizon
        self.dt = dt
        
        # Generate Cholesky decomposition for correlated random variables
        self.cholesky = np.linalg.cholesky(parameters.correlation_matrix)
        
        # Store simulation results
        self.simulated_paths = None
        self.portfolio_values = None
        
    def simulate_correlated_paths(self, n_simulations: int = 10000, 
                                  seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate correlated asset price paths using geometric Brownian motion.
        
        Parameters:
        -----------
        n_simulations : int
            Number of Monte Carlo scenarios
        seed : int, optional
            Random seed for reproducibility
            
        Returns:
        --------
        np.ndarray : Simulated paths (n_assets, n_simulations, time_steps)
        """
        if seed is not None:
            np.random.seed(seed)
        
        n_assets = len(self.portfolio.tickers)
        n_steps = self.time_horizon
        
        # Initialize array for simulated paths
        paths = np.zeros((n_assets, n_simulations, n_steps + 1))
        
        # Set initial values
        for i in range(n_assets):
            paths[i, :, 0] = self.portfolio.initial_values[i]
        
        # Generate correlated random shocks
        for t in range(1, n_steps + 1):
            # Independent standard normal random variables
            Z = np.random.standard_normal((n_assets, n_simulations))
            
            # Apply Cholesky decomposition for correlation
            correlated_Z = self.cholesky @ Z
            
            # Geometric Brownian Motion
            for i in range(n_assets):
                drift = (self.parameters.expected_returns[i] - 
                        0.5 * self.parameters.volatilities[i]**2) * self.dt
                diffusion = self.parameters.volatilities[i] * np.sqrt(self.dt) * correlated_Z[i]
                
                paths[i, :, t] = paths[i, :, t-1] * np.exp(drift + diffusion)
        
        self.simulated_paths = paths
        return paths
    
    def calculate_portfolio_values(self) -> np.ndarray:
        """
        Calculate portfolio values from simulated asset paths.
        
        Returns:
        --------
        np.ndarray : Portfolio values (n_simulations, time_steps)
        """
        if self.simulated_paths is None:
            raise ValueError("Must run simulate_correlated_paths first")
        
        n_simulations = self.simulated_paths.shape[1]
        n_steps = self.simulated_paths.shape[2]
        
        portfolio_values = np.zeros((n_simulations, n_steps))
        
        # Calculate weighted portfolio value for each simulation and time step
        for t in range(n_steps):
            for i, weight in enumerate(self.portfolio.weights):
                portfolio_values[:, t] += self.simulated_paths[i, :, t]
        
        self.portfolio_values = portfolio_values
        return portfolio_values
    
    def calculate_returns(self) -> np.ndarray:
        """
        Calculate portfolio returns from simulated values.
        
        Returns:
        --------
        np.ndarray : Portfolio returns (n_simulations, time_steps - 1)
        """
        if self.portfolio_values is None:
            raise ValueError("Must calculate portfolio values first")
        
        returns = np.diff(self.portfolio_values, axis=1) / self.portfolio_values[:, :-1]
        return returns
    
    def get_terminal_values(self) -> np.ndarray:
        """
        Get portfolio values at the end of simulation horizon.
        
        Returns:
        --------
        np.ndarray : Terminal portfolio values (n_simulations,)
        """
        if self.portfolio_values is None:
            raise ValueError("Must calculate portfolio values first")
        
        return self.portfolio_values[:, -1]
    
    def get_terminal_returns(self) -> np.ndarray:
        """
        Calculate returns from initial to terminal value.
        
        Returns:
        --------
        np.ndarray : Terminal returns (n_simulations,)
        """
        terminal_values = self.get_terminal_values()
        initial_value = self.portfolio.total_value()
        return (terminal_values - initial_value) / initial_value


class RiskMetrics:
    """Calculate various risk metrics from Monte Carlo simulations"""
    
    def __init__(self, terminal_values: np.ndarray, initial_value: float):
        """
        Initialize risk metrics calculator.
        
        Parameters:
        -----------
        terminal_values : np.ndarray
            Simulated terminal portfolio values
        initial_value : float
            Initial portfolio value
        """
        self.terminal_values = terminal_values
        self.initial_value = initial_value
        self.losses = initial_value - terminal_values
        self.returns = (terminal_values - initial_value) / initial_value
    
    def value_at_risk(self, confidence_level: float = 0.95) -> float:
        """
        Calculate Value at Risk (VaR) at given confidence level.
        
        VaR is the maximum loss not exceeded with a given confidence level.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95%)
            
        Returns:
        --------
        float : VaR in dollars
        """
        percentile = (1 - confidence_level) * 100
        var = np.percentile(self.losses, 100 - percentile)
        return var
    
    def conditional_var(self, confidence_level: float = 0.95) -> float:
        """
        Calculate Conditional Value at Risk (CVaR/ES) at given confidence level.
        
        CVaR is the expected loss given that the loss exceeds VaR.
        Also known as Expected Shortfall (ES).
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95 for 95%)
            
        Returns:
        --------
        float : CVaR in dollars
        """
        var = self.value_at_risk(confidence_level)
        # Expected loss given loss exceeds VaR
        cvar = np.mean(self.losses[self.losses >= var])
        return cvar
    
    def var_percentage(self, confidence_level: float = 0.95) -> float:
        """Calculate VaR as percentage of portfolio value"""
        return self.value_at_risk(confidence_level) / self.initial_value * 100
    
    def cvar_percentage(self, confidence_level: float = 0.95) -> float:
        """Calculate CVaR as percentage of portfolio value"""
        return self.conditional_var(confidence_level) / self.initial_value * 100
    
    def probability_of_loss(self) -> float:
        """Calculate probability of losing money"""
        return np.mean(self.losses > 0) * 100
    
    def expected_return(self) -> float:
        """Calculate expected return"""
        return np.mean(self.returns) * 100
    
    def expected_value(self) -> float:
        """Calculate expected terminal value"""
        return np.mean(self.terminal_values)
    
    def volatility(self) -> float:
        """Calculate return volatility"""
        return np.std(self.returns) * 100
    
    def sharpe_ratio(self, risk_free_rate: float = 0.02) -> float:
        """
        Calculate Sharpe ratio.
        
        Parameters:
        -----------
        risk_free_rate : float
            Risk-free rate (annualized)
        """
        excess_return = np.mean(self.returns) - risk_free_rate
        return excess_return / np.std(self.returns) if np.std(self.returns) > 0 else 0
    
    def maximum_drawdown(self) -> float:
        """Calculate maximum drawdown as percentage"""
        min_value = np.min(self.terminal_values)
        return (self.initial_value - min_value) / self.initial_value * 100
    
    def downside_deviation(self, target_return: float = 0.0) -> float:
        """
        Calculate downside deviation (semi-standard deviation).
        
        Parameters:
        -----------
        target_return : float
            Target return threshold
        """
        downside_returns = self.returns[self.returns < target_return]
        if len(downside_returns) == 0:
            return 0.0
        return np.sqrt(np.mean(downside_returns**2)) * 100
    
    def sortino_ratio(self, risk_free_rate: float = 0.02, target_return: float = 0.0) -> float:
        """
        Calculate Sortino ratio.
        
        Parameters:
        -----------
        risk_free_rate : float
            Risk-free rate
        target_return : float
            Target return threshold
        """
        excess_return = np.mean(self.returns) - risk_free_rate
        downside_dev = self.downside_deviation(target_return) / 100
        return excess_return / downside_dev if downside_dev > 0 else 0
    
    def get_percentiles(self, percentiles: List[float] = [1, 5, 10, 25, 50, 75, 90, 95, 99]) -> Dict:
        """
        Get various percentiles of return distribution.
        
        Parameters:
        -----------
        percentiles : List[float]
            List of percentiles to calculate
            
        Returns:
        --------
        Dict : Percentile values
        """
        return {
            f"{p}th percentile": np.percentile(self.returns, p) * 100
            for p in percentiles
        }
    
    def summary_statistics(self) -> pd.DataFrame:
        """
        Generate comprehensive risk metrics summary.
        
        Returns:
        --------
        pd.DataFrame : Summary statistics
        """
        stats = {
            'Metric': [
                'Expected Return (%)',
                'Volatility (%)',
                'Sharpe Ratio',
                'Sortino Ratio',
                'Max Drawdown (%)',
                'Probability of Loss (%)',
                '',
                'VaR 95% ($)',
                'VaR 95% (%)',
                'CVaR 95% ($)',
                'CVaR 95% (%)',
                '',
                'VaR 99% ($)',
                'VaR 99% (%)',
                'CVaR 99% ($)',
                'CVaR 99% (%)',
            ],
            'Value': [
                f"{self.expected_return():.2f}",
                f"{self.volatility():.2f}",
                f"{self.sharpe_ratio():.3f}",
                f"{self.sortino_ratio():.3f}",
                f"{self.maximum_drawdown():.2f}",
                f"{self.probability_of_loss():.2f}",
                '',
                f"${self.value_at_risk(0.95):,.0f}",
                f"{self.var_percentage(0.95):.2f}",
                f"${self.conditional_var(0.95):,.0f}",
                f"{self.cvar_percentage(0.95):.2f}",
                '',
                f"${self.value_at_risk(0.99):,.0f}",
                f"{self.var_percentage(0.99):.2f}",
                f"${self.conditional_var(0.99):,.0f}",
                f"{self.cvar_percentage(0.99):.2f}",
            ]
        }
        
        return pd.DataFrame(stats)


def estimate_parameters_from_returns(returns: pd.DataFrame, 
                                     annualization_factor: int = 252) -> AssetParameters:
    """
    Estimate asset parameters from historical returns.
    
    Parameters:
    -----------
    returns : pd.DataFrame
        Historical returns (columns = assets, rows = time periods)
    annualization_factor : int
        Factor to annualize returns and volatilities (252 for daily data)
        
    Returns:
    --------
    AssetParameters : Estimated parameters
    """
    # Calculate mean returns (annualized)
    expected_returns = returns.mean() * annualization_factor
    
    # Calculate volatilities (annualized)
    volatilities = returns.std() * np.sqrt(annualization_factor)
    
    # Calculate correlation matrix
    correlation_matrix = returns.corr().values
    
    return AssetParameters(
        expected_returns=expected_returns.values,
        volatilities=volatilities.values,
        correlation_matrix=correlation_matrix
    )
