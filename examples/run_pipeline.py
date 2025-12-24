"""
Complete pipeline example demonstrating the full workflow.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import project modules
import sys
sys.path.append('../src')

from data_loader import DataLoader
from extreme_value import ExtremeValueAnalyzer
from copula_models import CopulaModel
from cvar_optimizer import CVaROptimizer
from backtesting import Backtester
from visualization import RiskVisualizer

def main():
    """Run complete tail risk modeling pipeline."""
    
    print("=" * 80)
    print("EXTREME VALUE & COPULA-BASED TAIL RISK WITH CVAR OPTIMIZATION")
    print("=" * 80)
    
    # 1. DATA LOADING
    print("\n1. Loading Data...")
    # Example with S&P 500 stocks
    tickers = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'TSLA', 'JPM', 'JNJ', 'XOM']
    end_date = datetime.now()
    start_date = end_date - timedelta(days=5*365)  # 5 years of data
    
    # Download data
    data = yf.download(tickers, start=start_date, end=end_date)
    
    # Extract adjusted close prices - handle different data structures
    if 'Adj Close' in data.columns:
        data = data['Adj Close']
    elif 'Close' in data.columns:
        data = data['Close']
    else:
        # For single ticker, data might be a Series
        if len(tickers) == 1:
            data = data['Close'].to_frame()
        else:
            raise ValueError("Could not find price data in downloaded data")
    
    returns = data.pct_change().dropna()
    
    print(f"   Loaded {len(returns)} days of returns for {len(tickers)} assets")
    print(f"   Date range: {returns.index[0].date()} to {returns.index[-1].date()}")
    
    # 2. EXTREME VALUE ANALYSIS
    print("\n2. Extreme Value Analysis...")
    eva = ExtremeValueAnalyzer(returns, confidence_level=0.95)
    
    # Analyze each asset
    gpd_results = {}
    for asset in returns.columns[:3]:  # Analyze first 3 assets for demonstration
        print(f"   Analyzing {asset}...")
        
        # Threshold selection using mean excess plot
        fig, (thresholds, mean_excess) = eva.mean_excess_plot(asset)
        plt.savefig(f'../output/{asset}_mean_excess.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Select threshold (e.g., 95th percentile)
        threshold = np.quantile(returns[asset].dropna(), 0.95)
        print(f"     Selected threshold: {threshold:.4f}")
        
        # Fit GPD
        result = eva.fit_gpd(returns[asset].values, threshold)
        gpd_results[asset] = result
        
        # QQ plot
        fig, ax = plt.subplots(figsize=(8, 6))
        eva.gpd_qq_plot(asset, threshold, ax=ax)
        plt.savefig(f'../output/{asset}_gpd_qq.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"     ξ (shape): {result['xi']:.4f} ± {result['xi_std']:.4f}")
        print(f"     σ (scale): {result['sigma']:.4f} ± {result['sigma_std']:.4f}")
        print(f"     95% VaR: {result['var_alpha']:.4f}, 95% CVaR: {result['cvar_alpha']:.4f}")
    
    # 3. COPULA MODELING
    print("\n3. Copula Modeling...")
    copula = CopulaModel(returns)
    
    # Fit marginals
    copula.fit_marginals(method='empirical')
    
    # Fit Gaussian copula
    print("   Fitting Gaussian copula...")
    gaussian_result = copula.fit_gaussian_copula()
    print(f"     Log-likelihood: {gaussian_result['log_likelihood']:.2f}")
    
    # Fit t-copula
    print("   Fitting t-copula...")
    t_result = copula.fit_t_copula()
    print(f"     Log-likelihood: {t_result['log_likelihood']:.2f}")
    print(f"     Degrees of freedom: {t_result['df']:.2f}")
    
    # Generate scenarios
    print("   Generating scenarios...")
    scenarios = copula.generate_scenarios('t', n_scenarios=10000)
    print(f"     Generated {len(scenarios)} scenarios")
    
    # 4. CVaR OPTIMIZATION
    print("\n4. CVaR Portfolio Optimization...")
    optimizer = CVaROptimizer(scenarios, expected_returns=returns.mean())
    
    # Optimize for minimum CVaR
    print("   Optimizing for minimum 95% CVaR...")
    weights, results = optimizer.optimize(alpha=0.95)
    
    print(f"     Optimal CVaR: {results['cvar']:.4f}")
    print(f"     Portfolio return: {results['expected_return']*252:.2%} annualized")
    print(f"     Portfolio volatility: {results['volatility']*np.sqrt(252):.2%} annualized")
    
    # Display portfolio weights
    print("\n     Optimal Weights:")
    for asset, weight in zip(returns.columns, weights):
        print(f"       {asset}: {weight:.2%}")
    
    # Compute efficient frontier
    print("   Computing efficient frontier...")
    frontier = optimizer.efficient_frontier(alpha=0.95, n_points=15)
    print(f"   Frontier columns: {frontier.columns.tolist()}")
    print(f"   Frontier shape: {frontier.shape}")
    
    # 5. BACKTESTING
    print("\n5. Backtesting...")
    
    # Create VaR forecasts using historical simulation
    window = 252  # 1 year rolling window
    var_forecasts = pd.Series(index=returns.index[window:], dtype=float)
    
    for i in range(window, len(returns)):
        # Use historical VaR from rolling window
        window_returns = returns.iloc[i-window:i] @ weights
        var_forecasts.iloc[i-window] = -np.quantile(window_returns, 0.05)
    
    # Initialize backtester
    backtester = Backtester(
        returns=returns.iloc[window:],
        portfolio_weights=weights,
        var_forecasts=var_forecasts
    )
    
    # Run backtests
    print("   Running Kupiec test...")
    kupiec_result = backtester.kupiec_test(alpha=0.95)
    print(f"     Violation ratio: {kupiec_result['violation_ratio']:.3f}")
    print(f"     p-value: {kupiec_result['p_value']:.4f}")
    print(f"     Model adequate: {not kupiec_result['reject_null']}")
    
    print("   Running Christoffersen test...")
    christoffersen_result = backtester.christoffersen_test(alpha=0.95)
    print(f"     p-value (conditional): {christoffersen_result['p_value_conditional']:.4f}")
    print(f"     Model adequate: {not christoffersen_result['reject_conditional']}")
    
    # 6. VISUALIZATION
    print("\n6. Generating Visualizations...")
    visualizer = RiskVisualizer()
    
    # Plot efficient frontier
    fig1 = visualizer.plot_efficient_frontier(frontier)
    plt.savefig('../output/efficient_frontier.png', dpi=150, bbox_inches='tight')
    
    # Plot portfolio composition
    fig2 = visualizer.plot_portfolio_composition(weights, returns.columns)
    plt.savefig('../output/portfolio_composition.png', dpi=150, bbox_inches='tight')
    
    # Plot backtest results
    fig3 = backtester.plot_violations()
    plt.savefig('../output/backtest_violations.png', dpi=150, bbox_inches='tight')
    
    # 7. STRESS TESTING
    print("\n7. Stress Testing...")
    
    # Create stressed correlation scenario
    stressed_corr = t_result['correlation'] * 1.5  # Increase correlations
    np.fill_diagonal(stressed_corr, 1.0)
    
    print("   Generating stressed scenarios...")
    # Generate scenarios with stressed correlations
    n_scenarios = 10000
    df = t_result['df']
    
    # Generate from multivariate t with stressed correlations
    normal_samples = np.random.multivariate_normal(
        np.zeros(len(tickers)), stressed_corr, n_scenarios
    )
    chi2_samples = np.random.chisquare(df, n_scenarios)
    stressed_scenarios = normal_samples / np.sqrt(chi2_samples / df)[:, np.newaxis]
    
    # Transform to uniform then to returns
    uniform_stressed = stats.norm.cdf(stressed_scenarios)
    stressed_returns = pd.DataFrame(index=range(n_scenarios), columns=returns.columns)
    
    for i, asset in enumerate(returns.columns):
        asset_returns = returns[asset].dropna()
        stressed_returns[asset] = stats.norm.ppf(
            uniform_stressed[:, i], 
            asset_returns.mean(), 
            asset_returns.std()
        )
    
    # Re-optimize under stressed conditions
    print("   Re-optimizing under stressed conditions...")
    stressed_optimizer = CVaROptimizer(stressed_returns, expected_returns=returns.mean())
    stressed_weights, stressed_results = stressed_optimizer.optimize(alpha=0.95)
    
    print(f"     Stressed CVaR: {stressed_results['cvar']:.4f}")
    print(f"     CVaR increase: {(stressed_results['cvar']/results['cvar'] - 1):.2%}")
    
    # Compare allocations
    allocation_comparison = pd.DataFrame({
        'Baseline': weights,
        'Stressed': stressed_weights
    }, index=returns.columns)
    
    print("\n     Allocation Changes:")
    print(allocation_comparison.round(4))
    
    # 8. SAVE RESULTS
    print("\n8. Saving Results...")
    
    # Save GPD results
    gpd_df = pd.DataFrame(gpd_results).T
    gpd_df.to_csv('../output/gpd_results.csv')
    
    # Save portfolio results
    portfolio_results = pd.DataFrame({
        'Metric': ['CVaR (95%)', 'Expected Return', 'Volatility', 'Sharpe Ratio'],
        'Value': [
            results['cvar'],
            results['expected_return'],
            results['volatility'],
            results.get('sharpe_ratio', np.nan)
        ]
    })
    portfolio_results.to_csv('../output/portfolio_results.csv', index=False)
    
    # Save backtest results
    backtest_results = pd.DataFrame([kupiec_result, christoffersen_result])
    backtest_results.to_csv('../output/backtest_results.csv')
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print("\nOutput files saved in '../output/' directory")
    print("Visualizations saved as PNG files")
    
    return {
        'gpd_results': gpd_results,
        'copula': copula,
        'optimizer': optimizer,
        'weights': weights,
        'results': results,
        'backtester': backtester,
        'stressed_results': stressed_results
    }

if __name__ == "__main__":
    results = main()