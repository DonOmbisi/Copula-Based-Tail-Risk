"""
Visualization Module
Provides plotting utilities for risk analysis and portfolio optimization
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple
import warnings

class RiskVisualizer:
    """
    Visualization utilities for extreme value analysis, copula modeling, 
    and portfolio optimization results.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize visualizer.
        
        Parameters:
        -----------
        style : str
            Matplotlib style
        figsize : tuple
            Default figure size
        """
        try:
            plt.style.use(style)
        except:
            plt.style.use('default')
        
        self.figsize = figsize
        sns.set_palette("husl")
    
    def plot_efficient_frontier(self, frontier: pd.DataFrame, 
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot CVaR efficient frontier.
        
        Parameters:
        -----------
        frontier : pd.DataFrame
            Efficient frontier data
        save_path : str, optional
            Path to save figure
            
        Returns:
        --------
        matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Check if frontier is empty
        if frontier.empty:
            ax.text(0.5, 0.5, 'No efficient frontier data available', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('CVaR Efficient Frontier (No Data)')
            ax.set_xlabel('Annualized Volatility')
            ax.set_ylabel('Annualized Expected Return')
            return fig
        
        # Check if required columns exist
        required_cols = ['volatility', 'expected_return', 'cvar']
        missing_cols = [col for col in required_cols if col not in frontier.columns]
        if missing_cols:
            ax.text(0.5, 0.5, f'Missing columns: {missing_cols}', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title('CVaR Efficient Frontier (Incomplete Data)')
            ax.set_xlabel('Annualized Volatility')
            ax.set_ylabel('Annualized Expected Return')
            return fig
        
        # Plot frontier
        ax.plot(frontier['volatility'] * np.sqrt(252), 
               frontier['expected_return'] * 252,
               'b-', linewidth=2, label='CVaR Efficient Frontier')
        
        # Highlight minimum CVaR portfolio
        min_cvar_idx = frontier['cvar'].idxmin()
        min_cvar_port = frontier.loc[min_cvar_idx]
        ax.scatter(min_cvar_port['volatility'] * np.sqrt(252),
                  min_cvar_port['expected_return'] * 252,
                  color='red', s=100, zorder=5, label='Min CVaR Portfolio')
        
        # Add labels for key points
        ax.annotate(f'Min CVaR\nCVaR: {min_cvar_port["cvar"]:.4f}',
                   xy=(min_cvar_port['volatility'] * np.sqrt(252),
                       min_cvar_port['expected_return'] * 252),
                   xytext=(10, 10), textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                   arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        ax.set_xlabel('Annualized Volatility')
        ax.set_ylabel('Annualized Expected Return')
        ax.set_title('CVaR Efficient Frontier')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_portfolio_composition(self, weights: np.ndarray, 
                                 asset_names: List[str],
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot portfolio composition as pie chart and bar chart.
        
        Parameters:
        -----------
        weights : np.ndarray
            Portfolio weights
        asset_names : list
            Asset names
        save_path : str, optional
            Path to save figure
            
        Returns:
        --------
        matplotlib Figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Pie chart
        colors = plt.cm.Set3(np.linspace(0, 1, len(asset_names)))
        wedges, texts, autotexts = ax1.pie(weights, labels=asset_names, autopct='%1.1f%%',
                                          colors=colors, startangle=90)
        ax1.set_title('Portfolio Composition')
        
        # Bar chart
        bars = ax2.bar(asset_names, weights, color=colors)
        ax2.set_title('Portfolio Weights')
        ax2.set_ylabel('Weight')
        ax2.set_ylim(0, max(weights) * 1.1)
        
        # Add value labels on bars
        for bar, weight in zip(bars, weights):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{weight:.3f}', ha='center', va='bottom')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_gpd_fit(self, data: np.ndarray, threshold: float,
                    gpd_params: Dict, asset_name: str,
                    save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot GPD fit with empirical and theoretical distributions.
        
        Parameters:
        -----------
        data : np.ndarray
            Return data
        threshold : float
            GPD threshold
        gpd_params : dict
            GPD parameters (xi, sigma)
        asset_name : str
            Asset name for title
        save_path : str, optional
            Path to save figure
            
        Returns:
        --------
        matplotlib Figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Extract exceedances
        exceedances = data[data > threshold] - threshold
        n_exceed = len(exceedances)
        
        # Plot 1: Histogram with fitted GPD
        ax1.hist(exceedances, bins=30, density=True, alpha=0.7, 
                label='Empirical Exceedances', color='skyblue')
        
        # Plot fitted GPD
        x_range = np.linspace(0, exceedances.max(), 100)
        xi, sigma = gpd_params['xi'], gpd_params['sigma']
        
        if abs(xi) < 1e-8:
            # Exponential case
            gpd_pdf = (1/sigma) * np.exp(-x_range/sigma)
        else:
            # General case
            term = 1 + xi * x_range / sigma
            gpd_pdf = (1/sigma) * term**(-1/xi - 1)
        
        ax1.plot(x_range, gpd_pdf, 'r-', linewidth=2, label='Fitted GPD')
        ax1.axvline(x=0, color='k', linestyle='--', alpha=0.5)
        ax1.set_xlabel('Excess over Threshold')
        ax1.set_ylabel('Density')
        ax1.set_title(f'GPD Fit for {asset_name}\nThreshold = {threshold:.4f}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: QQ Plot
        from scipy.stats import linregress
        
        # Theoretical quantiles
        empirical_quantiles = np.sort(exceedances)
        theoretical_probs = np.arange(1, n_exceed + 1) / (n_exceed + 1)
        
        if abs(xi) < 1e-8:
            theoretical_quantiles = -sigma * np.log(1 - theoretical_probs)
        else:
            theoretical_quantiles = (sigma / xi) * ((1 - theoretical_probs)**(-xi) - 1)
        
        ax2.scatter(theoretical_quantiles, empirical_quantiles, alpha=0.6)
        min_val = min(theoretical_quantiles.min(), empirical_quantiles.min())
        max_val = max(theoretical_quantiles.max(), empirical_quantiles.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5)
        
        # Calculate R²
        slope, intercept, r_value, _, _ = linregress(theoretical_quantiles, empirical_quantiles)
        ax2.text(0.05, 0.95, f'R² = {r_value**2:.4f}', 
                transform=ax2.transAxes, fontsize=12,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax2.set_xlabel('Theoretical GPD Quantiles')
        ax2.set_ylabel('Empirical Quantiles')
        ax2.set_title(f'QQ Plot for {asset_name}')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_correlation_matrix(self, correlation: np.ndarray, 
                              asset_names: List[str],
                              title: str = 'Correlation Matrix',
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot correlation matrix heatmap.
        
        Parameters:
        -----------
        correlation : np.ndarray
            Correlation matrix
        asset_names : list
            Asset names
        title : str
            Plot title
        save_path : str, optional
            Path to save figure
            
        Returns:
        --------
        matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create heatmap
        mask = np.triu(np.ones_like(correlation, dtype=bool))
        sns.heatmap(correlation, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.3f', cbar_kws={"shrink": .8},
                   xticklabels=asset_names, yticklabels=asset_names, ax=ax)
        
        ax.set_title(title)
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_tail_comparison(self, returns: pd.DataFrame, 
                           portfolio_weights: np.ndarray,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        Compare portfolio returns with individual asset tails.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Asset returns
        portfolio_weights : np.ndarray
            Portfolio weights
        save_path : str, optional
            Path to save figure
            
        Returns:
        --------
        matplotlib Figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Calculate portfolio returns
        portfolio_returns = returns @ portfolio_weights
        
        # Plot empirical distributions
        for asset in returns.columns[:5]:  # Limit to first 5 assets
            asset_returns = returns[asset]
            sorted_returns = np.sort(asset_returns)
            ecdf = np.arange(1, len(sorted_returns) + 1) / len(sorted_returns)
            ax.plot(sorted_returns, ecdf, alpha=0.7, label=asset)
        
        # Plot portfolio
        sorted_port = np.sort(portfolio_returns)
        ecdf_port = np.arange(1, len(sorted_port) + 1) / len(sorted_port)
        ax.plot(sorted_port, ecdf_port, 'k-', linewidth=2, label='Portfolio')
        
        # Focus on tail region
        ax.set_xlim(left=np.percentile(returns.values, 1))
        ax.set_ylim(bottom=0.01, top=0.5)
        
        ax.set_xlabel('Returns')
        ax.set_ylabel('Cumulative Probability')
        ax.set_title('Tail Distribution Comparison')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig