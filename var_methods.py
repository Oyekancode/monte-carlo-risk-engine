"""
Alternative VaR Calculation Methods
===================================
Historical Simulation and Parametric (Variance-Covariance) approaches
for comparison with Monte Carlo simulation
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from scipy import stats
from monte_carlo_engine import Portfolio, AssetParameters


class HistoricalSimulation:
    """
    Historical Simulation approach to VaR calculation.
    
    Uses actual historical returns to estimate future risk without
    assuming any particular distribution.
    """
    
    def __init__(self, portfolio: Portfolio, historical_returns: pd.DataFrame):
        """
        Initialize historical simulation.
        
        Parameters:
        -----------
        portfolio : Portfolio
            Portfolio definition
        historical_returns : pd.DataFrame
            Historical returns (columns = tickers, rows = dates)
        """
        self.portfolio = portfolio
        self.historical_returns = historical_returns
        
        # Validate tickers match
        if not all(ticker in historical_returns.columns for ticker in portfolio.tickers):
            raise ValueError("Not all portfolio tickers found in historical returns")
    
    def calculate_portfolio_returns(self) -> np.ndarray:
        """
        Calculate historical portfolio returns using current weights.
        
        Returns:
        --------
        np.ndarray : Historical portfolio returns
        """
        portfolio_returns = np.zeros(len(self.historical_returns))
        
        for i, ticker in enumerate(self.portfolio.tickers):
            weight = self.portfolio.weights[i]
            portfolio_returns += weight * self.historical_returns[ticker].values
        
        return portfolio_returns
    
    def historical_var(self, confidence_level: float = 0.95, 
                      horizon_days: int = 1) -> float:
        """
        Calculate VaR using historical simulation.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level (e.g., 0.95)
        horizon_days : int
            Time horizon in days
            
        Returns:
        --------
        float : Historical VaR in dollars
        """
        portfolio_returns = self.calculate_portfolio_returns()
        
        # Scale returns to horizon if needed
        if horizon_days > 1:
            portfolio_returns = portfolio_returns * np.sqrt(horizon_days)
        
        # Calculate losses
        initial_value = self.portfolio.total_value()
        losses = -portfolio_returns * initial_value
        
        # VaR is the percentile of loss distribution
        percentile = (1 - confidence_level) * 100
        var = np.percentile(losses, 100 - percentile)
        
        return var
    
    def historical_cvar(self, confidence_level: float = 0.95,
                       horizon_days: int = 1) -> float:
        """
        Calculate CVaR using historical simulation.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        horizon_days : int
            Time horizon in days
            
        Returns:
        --------
        float : Historical CVaR in dollars
        """
        portfolio_returns = self.calculate_portfolio_returns()
        
        if horizon_days > 1:
            portfolio_returns = portfolio_returns * np.sqrt(horizon_days)
        
        initial_value = self.portfolio.total_value()
        losses = -portfolio_returns * initial_value
        
        # CVaR is average of losses exceeding VaR
        var = self.historical_var(confidence_level, horizon_days)
        cvar = np.mean(losses[losses >= var])
        
        return cvar
    
    def bootstrap_var(self, confidence_level: float = 0.95,
                     n_simulations: int = 10000,
                     horizon_days: int = 1,
                     seed: int = None) -> Tuple[float, float]:
        """
        Calculate VaR using bootstrap resampling of historical returns.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        n_simulations : int
            Number of bootstrap samples
        horizon_days : int
            Time horizon in days
        seed : int, optional
            Random seed
            
        Returns:
        --------
        Tuple : (VaR, standard error)
        """
        if seed is not None:
            np.random.seed(seed)
        
        portfolio_returns = self.calculate_portfolio_returns()
        initial_value = self.portfolio.total_value()
        
        vars = []
        
        for _ in range(n_simulations):
            # Bootstrap sample
            sample_returns = np.random.choice(portfolio_returns, 
                                             size=horizon_days, 
                                             replace=True)
            
            # Calculate return over horizon
            horizon_return = np.sum(sample_returns)
            loss = -horizon_return * initial_value
            vars.append(loss)
        
        # Calculate VaR from bootstrap distribution
        percentile = (1 - confidence_level) * 100
        var = np.percentile(vars, 100 - percentile)
        se = np.std(vars)
        
        return var, se


class ParametricVaR:
    """
    Parametric (Variance-Covariance) VaR calculation.
    
    Assumes returns follow a normal distribution and uses
    portfolio volatility to estimate risk.
    """
    
    def __init__(self, portfolio: Portfolio, parameters: AssetParameters):
        """
        Initialize parametric VaR calculator.
        
        Parameters:
        -----------
        portfolio : Portfolio
            Portfolio definition
        parameters : AssetParameters
            Asset parameters (returns, volatilities, correlations)
        """
        self.portfolio = portfolio
        self.parameters = parameters
        
    def portfolio_volatility(self) -> float:
        """
        Calculate portfolio volatility using variance-covariance matrix.
        
        Returns:
        --------
        float : Annualized portfolio volatility
        """
        # Covariance matrix from correlation and volatilities
        vols = self.parameters.volatilities
        corr = self.parameters.correlation_matrix
        
        # Cov = diag(vol) * Corr * diag(vol)
        cov_matrix = np.outer(vols, vols) * corr
        
        # Portfolio variance: w' * Cov * w
        portfolio_var = self.portfolio.weights @ cov_matrix @ self.portfolio.weights
        
        return np.sqrt(portfolio_var)
    
    def portfolio_expected_return(self) -> float:
        """
        Calculate portfolio expected return.
        
        Returns:
        --------
        float : Annualized expected return
        """
        return self.portfolio.weights @ self.parameters.expected_returns
    
    def parametric_var(self, confidence_level: float = 0.95,
                      horizon_days: int = 1) -> float:
        """
        Calculate VaR using parametric (normal distribution) approach.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        horizon_days : int
            Time horizon in days
            
        Returns:
        --------
        float : Parametric VaR in dollars
        """
        # Portfolio statistics
        expected_return = self.portfolio_expected_return()
        portfolio_vol = self.portfolio_volatility()
        
        # Scale to horizon
        horizon_years = horizon_days / 252
        horizon_mean = expected_return * horizon_years
        horizon_vol = portfolio_vol * np.sqrt(horizon_years)
        
        # Z-score for confidence level
        z_score = stats.norm.ppf(1 - confidence_level)
        
        # VaR calculation
        initial_value = self.portfolio.total_value()
        var = initial_value * (horizon_mean + z_score * horizon_vol)
        
        return -var  # Return as positive loss
    
    def parametric_cvar(self, confidence_level: float = 0.95,
                       horizon_days: int = 1) -> float:
        """
        Calculate CVaR using parametric approach.
        
        For normal distribution:
        CVaR = μ + σ * φ(Φ⁻¹(α)) / (1-confidence_level)
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        horizon_days : int
            Time horizon in days
            
        Returns:
        --------
        float : Parametric CVaR in dollars
        """
        expected_return = self.portfolio_expected_return()
        portfolio_vol = self.portfolio_volatility()
        
        # Scale to horizon
        horizon_years = horizon_days / 252
        horizon_mean = expected_return * horizon_years
        horizon_vol = portfolio_vol * np.sqrt(horizon_years)
        
        # Calculate CVaR for normal distribution
        alpha = 1 - confidence_level
        z_alpha = stats.norm.ppf(alpha)
        phi_z = stats.norm.pdf(z_alpha)
        
        cvar_multiplier = -phi_z / alpha
        
        initial_value = self.portfolio.total_value()
        cvar = initial_value * (horizon_mean + horizon_vol * cvar_multiplier)
        
        return -cvar  # Return as positive loss
    
    def modified_parametric_var(self, confidence_level: float = 0.95,
                               horizon_days: int = 1,
                               skewness: float = 0.0,
                               kurtosis: float = 3.0) -> float:
        """
        Calculate modified VaR accounting for skewness and kurtosis.
        
        Uses Cornish-Fisher expansion for non-normal distributions.
        
        Parameters:
        -----------
        confidence_level : float
            Confidence level
        horizon_days : int
            Time horizon
        skewness : float
            Skewness of return distribution
        kurtosis : float
            Kurtosis of return distribution
            
        Returns:
        --------
        float : Modified parametric VaR
        """
        expected_return = self.portfolio_expected_return()
        portfolio_vol = self.portfolio_volatility()
        
        horizon_years = horizon_days / 252
        horizon_mean = expected_return * horizon_years
        horizon_vol = portfolio_vol * np.sqrt(horizon_years)
        
        # Standard normal quantile
        z = stats.norm.ppf(1 - confidence_level)
        
        # Cornish-Fisher expansion
        z_cf = (z + 
                (z**2 - 1) * skewness / 6 +
                (z**3 - 3*z) * (kurtosis - 3) / 24 -
                (2*z**3 - 5*z) * skewness**2 / 36)
        
        initial_value = self.portfolio.total_value()
        var = initial_value * (horizon_mean + z_cf * horizon_vol)
        
        return -var


class VaRComparison:
    """Compare VaR estimates from different methods"""
    
    def __init__(self, monte_carlo_var: Dict[str, float],
                 historical_var: Dict[str, float],
                 parametric_var: Dict[str, float]):
        """
        Initialize comparison.
        
        Parameters:
        -----------
        monte_carlo_var : Dict
            VaR/CVaR from Monte Carlo
        historical_var : Dict
            VaR/CVaR from historical simulation
        parametric_var : Dict
            VaR/CVaR from parametric method
        """
        self.mc_var = monte_carlo_var
        self.hist_var = historical_var
        self.param_var = parametric_var
    
    def comparison_table(self) -> pd.DataFrame:
        """
        Create comparison table of VaR estimates.
        
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        data = {
            'Method': ['Monte Carlo', 'Historical Simulation', 'Parametric (Normal)'],
            'VaR 95%': [
                f"${self.mc_var['var_95']:,.0f}",
                f"${self.hist_var['var_95']:,.0f}",
                f"${self.param_var['var_95']:,.0f}"
            ],
            'CVaR 95%': [
                f"${self.mc_var['cvar_95']:,.0f}",
                f"${self.hist_var['cvar_95']:,.0f}",
                f"${self.param_var['cvar_95']:,.0f}"
            ],
            'VaR 99%': [
                f"${self.mc_var['var_99']:,.0f}",
                f"${self.hist_var['var_99']:,.0f}",
                f"${self.param_var['var_99']:,.0f}"
            ],
            'CVaR 99%': [
                f"${self.mc_var['cvar_99']:,.0f}",
                f"${self.hist_var['cvar_99']:,.0f}",
                f"${self.param_var['cvar_99']:,.0f}"
            ]
        }
        
        return pd.DataFrame(data)
    
    def calculate_differences(self) -> pd.DataFrame:
        """
        Calculate percentage differences between methods.
        
        Returns:
        --------
        pd.DataFrame : Differences table
        """
        # Use Monte Carlo as baseline
        mc_var_95 = self.mc_var['var_95']
        mc_cvar_95 = self.mc_var['cvar_95']
        
        data = {
            'Metric': ['VaR 95%', 'CVaR 95%'],
            'Historical vs MC': [
                f"{(self.hist_var['var_95'] / mc_var_95 - 1) * 100:+.1f}%",
                f"{(self.hist_var['cvar_95'] / mc_cvar_95 - 1) * 100:+.1f}%"
            ],
            'Parametric vs MC': [
                f"{(self.param_var['var_95'] / mc_var_95 - 1) * 100:+.1f}%",
                f"{(self.param_var['cvar_95'] / mc_cvar_95 - 1) * 100:+.1f}%"
            ]
        }
        
        return pd.DataFrame(data)
    
    def print_comparison(self):
        """Print formatted comparison"""
        print("\n" + "="*80)
        print("VAR METHODOLOGY COMPARISON")
        print("="*80)
        
        print("\n📊 Risk Estimates by Method:")
        print(self.comparison_table().to_string(index=False))
        
        print("\n📈 Differences from Monte Carlo Baseline:")
        print(self.calculate_differences().to_string(index=False))
        
        print("\n💡 Interpretation:")
        print("  • Monte Carlo: Most flexible, captures complex dynamics")
        print("  • Historical: No distributional assumptions, limited by data")
        print("  • Parametric: Fast but assumes normality (may underestimate tail risk)")
        print("\n" + "="*80 + "\n")
