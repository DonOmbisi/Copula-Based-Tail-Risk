
### 3. **Main Implementation Files**

#### **src/extreme_value.py**

"""
Extreme Value Analysis Module
Implements Peaks-Over-Threshold (POT) method with GPD fitting
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
import warnings

class ExtremeValueAnalyzer:
    """
    Class for univariate extreme value analysis using POT method.
    
    Key Formulas:
    1. Generalized Pareto Distribution (GPD):
        G(x; ξ, σ) = 1 - (1 + ξ*(x-u)/σ)^{-1/ξ} for ξ ≠ 0
        G(x; 0, σ) = 1 - exp(-(x-u)/σ) for ξ = 0
    
    2. Mean Excess Function:
        e(u) = E[X - u | X > u]
    
    3. Pickands-Balkema-de Haan Theorem:
        For large u, (X-u | X>u) ~ GPD(ξ, σ)
    """
    
    def __init__(self, returns: pd.DataFrame, confidence_level: float = 0.95):
        """
        Initialize with asset returns.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Asset returns (n_samples x n_assets)
        confidence_level : float
            Confidence level for VaR/CVaR
        """
        self.returns = returns
        self.confidence = confidence_level
        self.results = {}
        
    def mean_excess_plot(self, asset: str, max_thresholds: int = 50):
        """
        Create mean excess plot for threshold selection.
        
        Parameters:
        -----------
        asset : str
            Asset column name
        max_thresholds : int
            Maximum number of thresholds to evaluate
        """
        data = self.returns[asset].dropna()
        thresholds = np.quantile(data, np.linspace(0.7, 0.99, max_thresholds))
        
        mean_excess = []
        for u in thresholds:
            excess = data[data > u] - u
            if len(excess) > 0:
                mean_excess.append(excess.mean())
            else:
                mean_excess.append(np.nan)
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Mean excess plot
        axes[0].scatter(thresholds, mean_excess, alpha=0.6)
        axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        axes[0].set_xlabel('Threshold u')
        axes[0].set_ylabel('Mean Excess e(u)')
        axes[0].set_title(f'Mean Excess Plot for {asset}')
        axes[0].grid(True, alpha=0.3)
        
        # Threshold stability plot
        if len(thresholds) > 10:
            from scipy.stats import linregress
            valid_idx = ~np.isnan(mean_excess)
            slope, intercept, r_value, _, _ = linregress(
                thresholds[valid_idx], np.array(mean_excess)[valid_idx]
            )
            axes[1].plot(thresholds, intercept + slope * thresholds, 
                        'r--', label=f'Slope: {slope:.3f}')
            axes[1].scatter(thresholds, mean_excess, alpha=0.6)
            axes[1].set_xlabel('Threshold u')
            axes[1].set_ylabel('Mean Excess e(u)')
            axes[1].set_title(f'Threshold Stability Plot (R²={r_value**2:.3f})')
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig, (thresholds, mean_excess)
    
    def fit_gpd(self, data: np.ndarray, threshold: float) -> Dict:
        """
        Fit Generalized Pareto Distribution using MLE.
        
        Parameters:
        -----------
        data : np.ndarray
            Asset returns
        threshold : float
            Threshold for POT method
            
        Returns:
        --------
        dict with parameters, standard errors, and diagnostics
        """
        # Extract exceedances
        exceedances = data[data > threshold] - threshold
        n_exceed = len(exceedances)
        
        if n_exceed < 10:
            warnings.warn(f"Only {n_exceed} exceedances. Results may be unreliable.")
        
        # Initial parameter estimates using method of moments
        sigma0 = exceedances.mean() * (exceedances.mean()**2 / exceedances.var() + 1) / 2
        xi0 = (exceedances.mean()**2 / exceedances.var() - 1) / 2
        
        # Negative log-likelihood function for GPD
        def neg_log_likelihood(params):
            xi, sigma = params[0], params[1]
            if sigma <= 0:
                return 1e10
            
            # Handle different cases for ξ
            if abs(xi) < 1e-8:  # ξ ≈ 0
                return n_exceed * np.log(sigma) + np.sum(exceedances) / sigma
            else:
                # Check support condition
                if xi > 0 and np.any(exceedances <= -sigma/xi):
                    return 1e10
                term = 1 + xi * exceedances / sigma
                if np.any(term <= 0):
                    return 1e10
                return n_exceed * np.log(sigma) + (1 + 1/xi) * np.sum(np.log(term))
        
        # Optimize using L-BFGS-B
        result = minimize(neg_log_likelihood, [xi0, sigma0], 
                         method='L-BFGS-B', bounds=[(-0.5, 0.5), (1e-8, None)])
        
        xi_hat, sigma_hat = result.x
        
        # Calculate standard errors using observed Fisher information
        n = len(exceedances)
        if abs(xi_hat) < 1e-8:
            # For ξ = 0 (exponential case)
            fisher = np.array([
                [n / sigma_hat**2, 0],
                [0, 2*n / sigma_hat**2]
            ])
        else:
            # For ξ ≠ 0
            fisher = self._calculate_fisher_information(exceedances, xi_hat, sigma_hat)
        
        try:
            cov_matrix = np.linalg.inv(fisher)
            std_errors = np.sqrt(np.diag(cov_matrix))
        except:
            std_errors = [np.nan, np.nan]
        
        # Calculate VaR and CVaR
        n_total = len(data)
        p = n_exceed / n_total
        var_alpha = threshold + (sigma_hat / xi_hat) * (((1 - self.confidence)/p)**(-xi_hat) - 1)
        cvar_alpha = var_alpha + (sigma_hat + xi_hat * (var_alpha - threshold)) / (1 - xi_hat)
        
        return {
            'threshold': threshold,
            'xi': xi_hat,
            'sigma': sigma_hat,
            'xi_std': std_errors[0],
            'sigma_std': std_errors[1],
            'n_exceed': n_exceed,
            'exceedance_rate': n_exceed / n_total,
            'var_alpha': var_alpha,
            'cvar_alpha': cvar_alpha,
            'log_likelihood': -result.fun,
            'converged': result.success
        }
    
    def _calculate_fisher_information(self, exceedances: np.ndarray, xi: float, sigma: float) -> np.ndarray:
        """Calculate Fisher information matrix for GPD."""
        n = len(exceedances)
        z = 1 + xi * exceedances / sigma
        
        # Second derivatives
        d2L_dxi2 = -2 * np.sum(np.log(z)) / xi**3 + (1 + 1/xi) * np.sum(exceedances**2 / (sigma**2 * z**2))
        d2L_dsigma2 = n / sigma**2 - 2 * (1 + 1/xi) * np.sum(exceedances / (sigma**3 * z)) \
                     + (1 + 1/xi) * np.sum(exceedances**2 * (1 + xi) / (sigma**4 * z**2))
        d2L_dxidsigma = -np.sum(exceedances / (sigma**2 * z)) \
                       + (1 + 1/xi) * np.sum(exceedances**2 / (sigma**3 * z**2))
        
        return -np.array([
            [d2L_dxi2, d2L_dxidsigma],
            [d2L_dxidsigma, d2L_dsigma2]
        ])
    
    def gpd_qq_plot(self, asset: str, threshold: float, ax=None):
        """
        Create QQ plot for GPD fit assessment.
        
        Parameters:
        -----------
        asset : str
            Asset column name
        threshold : float
            Threshold used for GPD fitting
        ax : matplotlib axis, optional
            Axis to plot on
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
        
        data = self.returns[asset].dropna()
        exceedances = data[data > threshold] - threshold
        n = len(exceedances)
        
        # Fit GPD
        gpd_result = self.fit_gpd(data.values, threshold)
        xi, sigma = gpd_result['xi'], gpd_result['sigma']
        
        # Theoretical quantiles
        empirical_quantiles = np.sort(exceedances)
        theoretical_probs = np.arange(1, n + 1) / (n + 1)
        
        if abs(xi) < 1e-8:
            theoretical_quantiles = -sigma * np.log(1 - theoretical_probs)
        else:
            theoretical_quantiles = (sigma / xi) * ((1 - theoretical_probs)**(-xi) - 1)
        
        # Plot
        ax.scatter(theoretical_quantiles, empirical_quantiles, alpha=0.6)
        min_val = min(theoretical_quantiles.min(), empirical_quantiles.min())
        max_val = max(theoretical_quantiles.max(), empirical_quantiles.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5)
        ax.set_xlabel('Theoretical GPD Quantiles')
        ax.set_ylabel('Empirical Quantiles')
        ax.set_title(f'QQ Plot for {asset} (u={threshold:.4f})')
        ax.grid(True, alpha=0.3)
        
        # Calculate and display R²
        from scipy.stats import linregress
        slope, intercept, r_value, _, _ = linregress(theoretical_quantiles, empirical_quantiles)
        ax.text(0.05, 0.95, f'R² = {r_value**2:.4f}', 
                transform=ax.transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        return ax