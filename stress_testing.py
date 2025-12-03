"""
Stress Testing Framework
========================
Analyze portfolio behavior under adverse market scenarios
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from dataclasses import dataclass
from monte_carlo_engine import Portfolio, AssetParameters, MonteCarloEngine


@dataclass
class StressScenario:
    """Definition of a stress test scenario"""
    name: str
    description: str
    return_shocks: np.ndarray  # Return shocks per asset (e.g., -0.30 for -30%)
    volatility_multiplier: float = 1.0  # Volatility scaling factor
    correlation_adjustment: Optional[np.ndarray] = None  # New correlation matrix


class StressTester:
    """
    Framework for stress testing portfolio under adverse scenarios.
    
    Includes predefined crisis scenarios and custom scenario capabilities.
    """
    
    def __init__(self, portfolio: Portfolio, parameters: AssetParameters):
        """
        Initialize stress tester.
        
        Parameters:
        -----------
        portfolio : Portfolio
            Portfolio to stress test
        parameters : AssetParameters
            Base case parameters
        """
        self.portfolio = portfolio
        self.base_parameters = parameters
        
    def apply_scenario(self, scenario: StressScenario) -> Tuple[float, float, Dict]:
        """
        Apply stress scenario to portfolio.
        
        Parameters:
        -----------
        scenario : StressScenario
            Stress scenario definition
            
        Returns:
        --------
        Tuple : (portfolio_value_change, percentage_change, detailed_results)
        """
        # Calculate direct impact of return shocks
        initial_value = self.portfolio.total_value()
        stressed_values = self.portfolio.initial_values * (1 + scenario.return_shocks)
        stressed_portfolio_value = np.sum(stressed_values)
        
        value_change = stressed_portfolio_value - initial_value
        pct_change = value_change / initial_value * 100
        
        # Asset-level impacts
        asset_impacts = {
            ticker: {
                'initial_value': self.portfolio.initial_values[i],
                'stressed_value': stressed_values[i],
                'value_change': stressed_values[i] - self.portfolio.initial_values[i],
                'pct_change': scenario.return_shocks[i] * 100,
                'contribution_to_loss': (stressed_values[i] - self.portfolio.initial_values[i]) / value_change * 100 if value_change != 0 else 0
            }
            for i, ticker in enumerate(self.portfolio.tickers)
        }
        
        results = {
            'scenario_name': scenario.name,
            'description': scenario.description,
            'initial_value': initial_value,
            'stressed_value': stressed_portfolio_value,
            'value_change': value_change,
            'percentage_change': pct_change,
            'asset_impacts': asset_impacts
        }
        
        return value_change, pct_change, results
    
    def run_multiple_scenarios(self, scenarios: List[StressScenario]) -> pd.DataFrame:
        """
        Run multiple stress scenarios and compare results.
        
        Parameters:
        -----------
        scenarios : List[StressScenario]
            List of scenarios to test
            
        Returns:
        --------
        pd.DataFrame : Comparison of scenario impacts
        """
        results = []
        
        for scenario in scenarios:
            value_change, pct_change, detailed = self.apply_scenario(scenario)
            
            results.append({
                'Scenario': scenario.name,
                'Description': scenario.description,
                'Portfolio Loss ($)': f"${value_change:,.0f}",
                'Portfolio Loss (%)': f"{pct_change:.2f}%",
                'Severity': self._classify_severity(pct_change)
            })
        
        return pd.DataFrame(results)
    
    def _classify_severity(self, pct_change: float) -> str:
        """Classify stress scenario severity"""
        if pct_change >= 0:
            return "Positive"
        elif pct_change > -5:
            return "Mild"
        elif pct_change > -15:
            return "Moderate"
        elif pct_change > -30:
            return "Severe"
        else:
            return "Extreme"
    
    def print_scenario_results(self, results: Dict):
        """Print detailed scenario results"""
        print("\n" + "="*80)
        print(f"STRESS TEST: {results['scenario_name']}")
        print("="*80)
        print(f"\n{results['description']}\n")
        
        print(f"Initial Portfolio Value:     ${results['initial_value']:,.2f}")
        print(f"Stressed Portfolio Value:    ${results['stressed_value']:,.2f}")
        print(f"Value Change:                ${results['value_change']:,.2f}")
        print(f"Percentage Change:           {results['percentage_change']:.2f}%")
        
        print("\n" + "-"*80)
        print("ASSET-LEVEL IMPACTS")
        print("-"*80)
        
        for ticker, impact in results['asset_impacts'].items():
            print(f"\n{ticker}:")
            print(f"  Initial Value:        ${impact['initial_value']:,.2f}")
            print(f"  Stressed Value:       ${impact['stressed_value']:,.2f}")
            print(f"  Value Change:         ${impact['value_change']:,.2f}")
            print(f"  Return Shock:         {impact['pct_change']:.2f}%")
            if results['value_change'] != 0:
                print(f"  Contribution to Loss: {impact['contribution_to_loss']:.1f}%")
        
        print("\n" + "="*80 + "\n")


def create_predefined_scenarios(n_assets: int) -> List[StressScenario]:
    """
    Create predefined historical crisis scenarios.
    
    Parameters:
    -----------
    n_assets : int
        Number of assets in portfolio
        
    Returns:
    --------
    List[StressScenario] : Predefined scenarios
    """
    scenarios = []
    
    # 2008 Financial Crisis
    scenarios.append(StressScenario(
        name="2008 Financial Crisis",
        description="Global financial crisis with severe equity market crash",
        return_shocks=np.array([-0.40] * n_assets),  # -40% across the board
        volatility_multiplier=2.5
    ))
    
    # COVID-19 Crash (March 2020)
    scenarios.append(StressScenario(
        name="COVID-19 Market Crash",
        description="Rapid market decline due to pandemic uncertainty",
        return_shocks=np.array([-0.35] * n_assets),  # -35%
        volatility_multiplier=3.0
    ))
    
    # Dot-com Bubble Burst
    scenarios.append(StressScenario(
        name="Dot-com Crash",
        description="Technology sector collapse in 2000-2002",
        return_shocks=np.array([-0.50] * n_assets),  # -50% for tech-heavy
        volatility_multiplier=2.0
    ))
    
    # Flash Crash
    scenarios.append(StressScenario(
        name="Flash Crash",
        description="Sudden intraday market collapse",
        return_shocks=np.array([-0.15] * n_assets),  # -15% rapid drop
        volatility_multiplier=4.0
    ))
    
    # Moderate Correction
    scenarios.append(StressScenario(
        name="Market Correction",
        description="Standard 10-15% market pullback",
        return_shocks=np.array([-0.12] * n_assets),  # -12%
        volatility_multiplier=1.5
    ))
    
    # Stagflation Scenario
    scenarios.append(StressScenario(
        name="Stagflation",
        description="High inflation with low growth",
        return_shocks=np.array([-0.20] * n_assets),  # -20%
        volatility_multiplier=1.8
    ))
    
    # Interest Rate Shock
    scenarios.append(StressScenario(
        name="Interest Rate Shock",
        description="Rapid rise in interest rates",
        return_shocks=np.array([-0.25] * n_assets),  # -25%
        volatility_multiplier=1.6
    ))
    
    # Mild Stress
    scenarios.append(StressScenario(
        name="Mild Stress",
        description="Minor market decline",
        return_shocks=np.array([-0.05] * n_assets),  # -5%
        volatility_multiplier=1.2
    ))
    
    return scenarios


def create_sector_rotation_scenario(portfolio: Portfolio, 
                                    sector_map: Dict[str, str],
                                    declining_sectors: List[str],
                                    decline_magnitude: float = -0.30) -> StressScenario:
    """
    Create scenario where specific sectors decline.
    
    Parameters:
    -----------
    portfolio : Portfolio
        Portfolio to analyze
    sector_map : Dict[str, str]
        Mapping of ticker to sector
    declining_sectors : List[str]
        Sectors that will decline
    decline_magnitude : float
        Magnitude of decline for affected sectors
        
    Returns:
    --------
    StressScenario : Sector-specific stress scenario
    """
    return_shocks = np.zeros(len(portfolio.tickers))
    
    for i, ticker in enumerate(portfolio.tickers):
        sector = sector_map.get(ticker, "Unknown")
        if sector in declining_sectors:
            return_shocks[i] = decline_magnitude
        else:
            return_shocks[i] = -0.05  # Mild decline for other sectors
    
    return StressScenario(
        name="Sector Rotation",
        description=f"Decline in {', '.join(declining_sectors)} sectors",
        return_shocks=return_shocks,
        volatility_multiplier=1.5
    )


def reverse_stress_test(portfolio: Portfolio, 
                        parameters: AssetParameters,
                        target_loss_pct: float = -0.25) -> Dict:
    """
    Reverse stress test: Find scenario that causes target loss.
    
    Parameters:
    -----------
    portfolio : Portfolio
        Portfolio to analyze
    parameters : AssetParameters
        Base parameters
    target_loss_pct : float
        Target loss as percentage (e.g., -0.25 for -25%)
        
    Returns:
    --------
    Dict : Required shocks to achieve target loss
    """
    # Simple approach: uniform shock
    uniform_shock = target_loss_pct
    
    # Calculate impact
    initial_value = portfolio.total_value()
    stressed_values = portfolio.initial_values * (1 + uniform_shock)
    final_value = np.sum(stressed_values)
    actual_loss = (final_value - initial_value) / initial_value
    
    results = {
        'target_loss_pct': target_loss_pct * 100,
        'uniform_shock_required': uniform_shock * 100,
        'actual_loss_pct': actual_loss * 100,
        'initial_value': initial_value,
        'final_value': final_value,
        'description': f"Uniform {uniform_shock*100:.1f}% shock across all assets required"
    }
    
    return results


class ScenarioGenerator:
    """Generate custom stress scenarios"""
    
    @staticmethod
    def correlation_breakdown(base_correlation: np.ndarray, 
                             increase_factor: float = 0.5) -> np.ndarray:
        """
        Simulate correlation breakdown (all correlations increase toward 1).
        
        Parameters:
        -----------
        base_correlation : np.ndarray
            Base correlation matrix
        increase_factor : float
            Factor to increase correlations (0-1)
            
        Returns:
        --------
        np.ndarray : Stressed correlation matrix
        """
        stressed = base_correlation.copy()
        n = len(stressed)
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    # Move correlations toward 1 (or -1 if negative)
                    sign = np.sign(stressed[i, j])
                    stressed[i, j] = stressed[i, j] + sign * increase_factor * (1 - abs(stressed[i, j]))
        
        return stressed
    
    @staticmethod
    def volatility_spike(base_volatilities: np.ndarray,
                        spike_factor: float = 2.0) -> np.ndarray:
        """
        Simulate volatility spike.
        
        Parameters:
        -----------
        base_volatilities : np.ndarray
            Base volatilities
        spike_factor : float
            Multiplier for volatilities
            
        Returns:
        --------
        np.ndarray : Stressed volatilities
        """
        return base_volatilities * spike_factor
    
    @staticmethod
    def tail_event(severity: str = 'moderate') -> float:
        """
        Generate return shock based on tail event severity.
        
        Parameters:
        -----------
        severity : str
            'mild', 'moderate', 'severe', or 'extreme'
            
        Returns:
        --------
        float : Return shock
        """
        shocks = {
            'mild': -0.10,      # -10%
            'moderate': -0.20,  # -20%
            'severe': -0.35,    # -35%
            'extreme': -0.50    # -50%
        }
        return shocks.get(severity, -0.20)
