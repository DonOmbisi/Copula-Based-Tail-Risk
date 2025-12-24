"""
Backtesting Module
Implements Kupiec and Christoffersen tests for VaR backtesting
"""
import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, Dict, List
import matplotlib.pyplot as plt

class Backtester:
    """
    Backtesting framework for VaR and CVaR models.
    
    Key Formulas:
    1. Kupiec Test (Unconditional Coverage):
        LR_uc = -2 ln[(1-p)^{T-N} p^N] + 2 ln[(1-N/T)^{T-N} (N/T)^N]
        ~ χ²(1) under null hypothesis of correct coverage
    
    2. Christoffersen Test (Conditional Coverage):
        LR_cc = LR_uc + LR_ind
        LR_ind tests independence of violations
    
    3. Violation ratio: VR = N/(T * (1-α))
    """
    
    def __init__(self, returns: pd.DataFrame, 
                 portfolio_weights: np.ndarray,
                 var_forecasts: pd.Series,
                 cvar_forecasts: pd.Series = None):
        """
        Initialize backtester.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Historical returns (n_periods x n_assets)
        portfolio_weights : np.ndarray
            Portfolio weights for each period
        var_forecasts : pd.Series
            VaR forecasts for each period
        cvar_forecasts : pd.Series, optional
            CVaR forecasts for each period
        """
        self.returns = returns
        self.weights = portfolio_weights
        self.var_forecasts = var_forecasts
        self.cvar_forecasts = cvar_forecasts
        
        # Calculate portfolio returns
        if isinstance(portfolio_weights, np.ndarray) and len(portfolio_weights.shape) == 1:
            # Constant weights
            self.portfolio_returns = returns @ portfolio_weights
        else:
            # Time-varying weights
            self.portfolio_returns = pd.Series(
                index=returns.index,
                data=[returns.iloc[i] @ portfolio_weights[i] 
                     for i in range(len(returns))]
            )
        
        self.violations = None
        self.results = {}
    
    def calculate_violations(self, alpha: float = 0.95) -> pd.Series:
        """
        Calculate VaR violations (exceedances).
        
        Parameters:
        -----------
        alpha : float
            VaR confidence level
            
        Returns:
        --------
        pd.Series of violation indicators
        """
        portfolio_losses = -self.portfolio_returns
        violations = (portfolio_losses > self.var_forecasts).astype(int)
        self.violations = violations
        return violations
    
    def kupiec_test(self, alpha: float = 0.95) -> Dict:
        """
        Perform Kupiec unconditional coverage test.
        
        Parameters:
        -----------
        alpha : float
            VaR confidence level
            
        Returns:
        --------
        dict with test results
        """
        if self.violations is None:
            self.calculate_violations(alpha)
        
        T = len(self.violations)
        N = self.violations.sum()
        p = 1 - alpha  # Expected violation rate
        
        # Likelihood ratio test
        if N == 0:
            LR_uc = -2 * T * np.log(1 - p)
        elif N == T:
            LR_uc = -2 * T * np.log(p)
        else:
            LR_uc = -2 * (np.log((1-p)**(T-N) * p**N) - 
                         np.log((1-N/T)**(T-N) * (N/T)**N))
        
        # p-value
        p_value = 1 - stats.chi2.cdf(LR_uc, df=1)
        
        # Violation ratio
        violation_ratio = N / (T * p)
        
        result = {
            'test': 'Kupiec Unconditional Coverage',
            'LR_statistic': LR_uc,
            'p_value': p_value,
            'reject_null': p_value < 0.05,
            'T': T,
            'N': N,
            'expected_violations': T * p,
            'violation_ratio': violation_ratio,
            'actual_violation_rate': N / T,
            'expected_violation_rate': p
        }
        
        self.results['kupiec'] = result
        return result
    
    def christoffersen_test(self, alpha: float = 0.95) -> Dict:
        """
        Perform Christoffersen conditional coverage test.
        
        Parameters:
        -----------
        alpha : float
            VaR confidence level
            
        Returns:
        --------
        dict with test results
        """
        if self.violations is None:
            self.calculate_violations(alpha)
        
        # Transition counts
        violations = self.violations.values
        n00 = n01 = n10 = n11 = 0
        
        for i in range(1, len(violations)):
            if violations[i-1] == 0 and violations[i] == 0:
                n00 += 1
            elif violations[i-1] == 0 and violations[i] == 1:
                n01 += 1
            elif violations[i-1] == 1 and violations[i] == 0:
                n10 += 1
            elif violations[i-1] == 1 and violations[i] == 1:
                n11 += 1
        
        # Conditional probabilities
        pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
        pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
        pi = (n01 + n11) / (n00 + n01 + n10 + n11)
        
        # Independence test statistic
        if pi0 == 0 or pi1 == 0 or pi == 0 or pi0 == 1 or pi1 == 1:
            LR_ind = 0
        else:
            LR_ind = -2 * (np.log((1-pi0)**n00 * pi0**n01 * (1-pi1)**n10 * pi1**n11) -
                          np.log((1-pi)**(n00+n10) * pi**(n01+n11)))
        
        # Conditional coverage test (Kupiec + Independence)
        kupiec_result = self.kupiec_test(alpha)
        LR_cc = kupiec_result['LR_statistic'] + LR_ind
        
        p_value_ind = 1 - stats.chi2.cdf(LR_ind, df=1)
        p_value_cc = 1 - stats.chi2.cdf(LR_cc, df=2)
        
        result = {
            'test': 'Christoffersen Conditional Coverage',
            'LR_independence': LR_ind,
            'LR_conditional': LR_cc,
            'p_value_independence': p_value_ind,
            'p_value_conditional': p_value_cc,
            'reject_independence': p_value_ind < 0.05,
            'reject_conditional': p_value_cc < 0.05,
            'pi0': pi0,  # P(violation today | no violation yesterday)
            'pi1': pi1,  # P(violation today | violation yesterday)
            'transition_counts': {'n00': n00, 'n01': n01, 'n10': n10, 'n11': n11}
        }
        
        self.results['christoffersen'] = result
        return result
    
    def plot_violations(self, window: int = 252) -> plt.Figure:
        """
        Plot VaR violations over time.
        
        Parameters:
        -----------
        window : int
            Rolling window for violation rate
            
        Returns:
        --------
        matplotlib Figure
        """
        if self.violations is None:
            self.calculate_violations()
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot 1: Portfolio returns with VaR
        portfolio_losses = -self.portfolio_returns
        axes[0].plot(portfolio_losses.index, portfolio_losses, 
                    'b-', alpha=0.7, label='Portfolio Loss')
        axes[0].plot(self.var_forecasts.index, self.var_forecasts, 
                    'r-', label='VaR Forecast')
        
        # Highlight violations
        violation_dates = self.violations[self.violations == 1].index
        violation_losses = portfolio_losses.loc[violation_dates]
        axes[0].scatter(violation_dates, violation_losses, 
                       color='red', s=50, zorder=5, label='VaR Violations')
        
        axes[0].set_title('VaR Violations Timeline')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Rolling violation rate
        rolling_violation_rate = self.violations.rolling(window=window).mean()
        expected_rate = 1 - 0.95  # Assuming alpha=0.95
        
        axes[1].plot(rolling_violation_rate.index, rolling_violation_rate, 
                    'g-', label=f'{window}-day Rolling Violation Rate')
        axes[1].axhline(y=expected_rate, color='r', linestyle='--', 
                       label=f'Expected Rate ({expected_rate:.3f})')
        axes[1].set_title('Rolling VaR Violation Rate')
        axes[1].set_ylabel('Violation Rate')
        axes[1].set_xlabel('Date')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig