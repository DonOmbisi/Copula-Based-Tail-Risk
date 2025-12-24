"""
CVaR Optimization Module
Implements Rockafellar-Uryasev CVaR optimization
"""
import numpy as np
import pandas as pd
import cvxpy as cp
from typing import Dict, Tuple, List, Optional
import warnings

class CVaROptimizer:
    """
    CVaR Portfolio Optimization using Rockafellar-Uryasev formulation.
    
    Key Formulas (Rockafellar & Uryasev, 2000):
    1. CVaR_α(L) = min_{ζ∈ℝ} {ζ + (1/(1-α)) E[(L - ζ)₊]}
    2. Portfolio loss: L(w) = -wᵀR
    3. Optimization problem:
        min_{w, ζ} CVaR_α(-wᵀR)
        s.t. w ≥ 0, ∑w = 1, other constraints
    
    where (x)₊ = max(x, 0)
    """
    
    def __init__(self, returns: pd.DataFrame, 
                 expected_returns: Optional[pd.Series] = None,
                 risk_free_rate: float = 0.02):
        """
        Initialize CVaR optimizer.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Historical or simulated returns (n_scenarios x n_assets)
        expected_returns : pd.Series, optional
            Expected returns for each asset
        risk_free_rate : float
            Annual risk-free rate
        """
        self.returns = returns
        self.n_assets = returns.shape[1]
        self.asset_names = returns.columns.tolist()
        
        if expected_returns is None:
            self.expected_returns = returns.mean()
        else:
            self.expected_returns = expected_returns
        
        self.risk_free_rate = risk_free_rate
        self.weights = None
        self.optimization_result = None
        
    def optimize(self, alpha: float = 0.95, 
                 target_return: Optional[float] = None,
                 constraints: List = None) -> Tuple[np.ndarray, Dict]:
        """
        Optimize portfolio weights to minimize CVaR.
        
        Parameters:
        -----------
        alpha : float
            Confidence level for CVaR (e.g., 0.95 for 95% CVaR)
        target_return : float, optional
            Minimum expected portfolio return constraint
        constraints : list, optional
            Additional CVXPY constraints
            
        Returns:
        --------
        weights : np.ndarray
            Optimal portfolio weights
        results : dict
            Optimization results including CVaR, VaR, etc.
        """
        n_scenarios = len(self.returns)
        n_assets = self.n_assets
        
        # Convert returns to numpy array
        R = self.returns.values
        
        # Decision variables
        w = cp.Variable(n_assets)  # Portfolio weights
        zeta = cp.Variable()  # VaR at level alpha
        u = cp.Variable(n_scenarios)  # Auxiliary variables for loss excess
        
        # Expected portfolio return
        portfolio_return = self.expected_returns.values @ w
        
        # Portfolio loss per scenario
        portfolio_loss = -R @ w
        
        # CVaR objective (Rockafellar-Uryasev formulation)
        cvar = zeta + (1 / (n_scenarios * (1 - alpha))) * cp.sum(u)
        
        # Constraints
        constr = [
            w >= 0,  # No short selling
            cp.sum(w) == 1,  # Fully invested
            u >= 0,
            u >= portfolio_loss - zeta  # u = max(portfolio_loss - zeta, 0)
        ]
        
        # Add target return constraint if specified
        if target_return is not None:
            constr.append(portfolio_return >= target_return)
        
        # Add any additional constraints
        if constraints:
            constr.extend(constraints)
        
        # Solve optimization problem
        problem = cp.Problem(cp.Minimize(cvar), constr)
        
        try:
            problem.solve(solver=cp.ECOS, verbose=False)
            
            if problem.status not in ["optimal", "optimal_inaccurate"]:
                warnings.warn(f"Optimization status: {problem.status}")
                # Fall back to mean-CVaR optimization
                return self._mean_cvar_optimization(alpha, target_return)
            
            # Extract results
            optimal_weights = w.value
            optimal_zeta = zeta.value
            optimal_cvar = cvar.value
            
            # Calculate actual CVaR from optimal weights
            portfolio_returns_optimal = R @ optimal_weights
            portfolio_losses_optimal = -portfolio_returns_optimal
            var_actual = np.quantile(portfolio_losses_optimal, alpha)
            cvar_actual = portfolio_losses_optimal[portfolio_losses_optimal >= var_actual].mean()
            
            # Calculate portfolio statistics
            portfolio_return_actual = portfolio_returns_optimal.mean()
            portfolio_volatility = portfolio_returns_optimal.std()
            
            self.weights = optimal_weights
            self.optimization_result = {
                'weights': optimal_weights,
                'cvar': cvar_actual,
                'var': var_actual,
                'zeta': optimal_zeta,
                'expected_return': portfolio_return_actual,
                'volatility': portfolio_volatility,
                'sharpe_ratio': (portfolio_return_actual - self.risk_free_rate/252) / portfolio_volatility,
                'status': problem.status,
                'optimal': problem.status == "optimal"
            }
            
            return optimal_weights, self.optimization_result
            
        except Exception as e:
            warnings.warn(f"Optimization failed: {e}")
            # Fall back to equal weights
            equal_weights = np.ones(n_assets) / n_assets
            portfolio_returns_equal = R @ equal_weights
            portfolio_losses_equal = -portfolio_returns_equal
            var_equal = np.quantile(portfolio_losses_equal, alpha)
            cvar_equal = portfolio_losses_equal[portfolio_losses_equal >= var_equal].mean()
            
            self.weights = equal_weights
            self.optimization_result = {
                'weights': equal_weights,
                'cvar': cvar_equal,
                'var': var_equal,
                'expected_return': portfolio_returns_equal.mean(),
                'volatility': portfolio_returns_equal.std(),
                'status': 'failed_fallback_equal',
                'optimal': False
            }
            
            return equal_weights, self.optimization_result
    
    def _mean_cvar_optimization(self, alpha: float, target_return: Optional[float]) -> Tuple[np.ndarray, Dict]:
        """
        Fallback optimization using mean-CVaR efficient frontier.
        """
        n_scenarios = len(self.returns)
        R = self.returns.values
        
        # Generate grid of target returns
        if target_return is None:
            min_return = self.expected_returns.min()
            max_return = self.expected_returns.max()
            target_returns = np.linspace(min_return, max_return, 20)
        else:
            target_returns = [target_return]
        
        efficient_portfolios = []
        
        for ret in target_returns:
            try:
                # For each target return, minimize CVaR
                w = cp.Variable(self.n_assets)
                zeta = cp.Variable()
                u = cp.Variable(n_scenarios)
                
                portfolio_return = self.expected_returns.values @ w
                portfolio_loss = -R @ w
                cvar = zeta + (1 / (n_scenarios * (1 - alpha))) * cp.sum(u)
                
                problem = cp.Problem(
                    cp.Minimize(cvar),
                    [
                        w >= 0,
                        cp.sum(w) == 1,
                        portfolio_return >= ret,
                        u >= 0,
                        u >= portfolio_loss - zeta
                    ]
                )
                
                problem.solve(solver=cp.ECOS, verbose=False)
                
                if problem.status in ["optimal", "optimal_inaccurate"]:
                    weights = w.value
                    portfolio_returns = R @ weights
                    portfolio_losses = -portfolio_returns
                    var = np.quantile(portfolio_losses, alpha)
                    cvar_val = portfolio_losses[portfolio_losses >= var].mean()
                    
                    efficient_portfolios.append({
                        'weights': weights,
                        'target_return': ret,
                        'actual_return': portfolio_returns.mean(),
                        'cvar': cvar_val,
                        'var': var,
                        'volatility': portfolio_returns.std()
                    })
            except:
                continue
        
        if efficient_portfolios:
            # Select portfolio with minimum CVaR
            best_portfolio = min(efficient_portfolios, key=lambda x: x['cvar'])
            self.weights = best_portfolio['weights']
            self.optimization_result = best_portfolio
            return best_portfolio['weights'], best_portfolio
        else:
            # Ultimate fallback: minimum variance portfolio
            return self._min_variance_portfolio(alpha)
    
    def _min_variance_portfolio(self, alpha: float) -> Tuple[np.ndarray, Dict]:
        """Fallback minimum variance portfolio."""
        n_assets = self.n_assets
        returns_array = self.returns.values
        
        # Calculate covariance matrix
        cov_matrix = np.cov(returns_array, rowvar=False)
        
        # Minimum variance optimization
        w = cp.Variable(n_assets)
        problem = cp.Problem(
            cp.Minimize(cp.quad_form(w, cov_matrix)),
            [w >= 0, cp.sum(w) == 1]
        )
        problem.solve(solver=cp.ECOS)
        
        if problem.status == "optimal":
            weights = w.value
            portfolio_returns = returns_array @ weights
            portfolio_losses = -portfolio_returns
            var = np.quantile(portfolio_losses, alpha)
            cvar_val = portfolio_losses[portfolio_losses >= var].mean()
            
            result = {
                'weights': weights,
                'cvar': cvar_val,
                'var': var,
                'expected_return': portfolio_returns.mean(),
                'volatility': portfolio_returns.std(),
                'status': 'min_variance_fallback',
                'optimal': True
            }
            self.weights = weights
            self.optimization_result = result
            return weights, result
        else:
            # Final fallback: equal weights
            equal_weights = np.ones(n_assets) / n_assets
            portfolio_returns = returns_array @ equal_weights
            portfolio_losses = -portfolio_returns
            var = np.quantile(portfolio_losses, alpha)
            cvar_val = portfolio_losses[portfolio_losses >= var].mean()
            
            result = {
                'weights': equal_weights,
                'cvar': cvar_val,
                'var': var,
                'expected_return': portfolio_returns.mean(),
                'volatility': portfolio_returns.std(),
                'status': 'equal_weights_fallback',
                'optimal': False
            }
            self.weights = equal_weights
            self.optimization_result = result
            return equal_weights, result
    
    def efficient_frontier(self, alpha: float = 0.95, n_points: int = 20) -> pd.DataFrame:
        """
        Compute CVaR efficient frontier.
        
        Parameters:
        -----------
        alpha : float
            CVaR confidence level
        n_points : int
            Number of points on efficient frontier
            
        Returns:
        --------
        pd.DataFrame with frontier points
        """
        min_return = self.expected_returns.min()
        max_return = self.expected_returns.max()
        target_returns = np.linspace(min_return, max_return, n_points)
        
        frontier_points = []
        
        for target_ret in target_returns:
            try:
                weights, results = self.optimize(alpha, target_ret)
                if results.get('optimal', False) and 'cvar' in results:
                    frontier_points.append({
                        'target_return': target_ret,
                        'actual_return': results['expected_return'],
                        'cvar': results['cvar'],
                        'var': results['var'],
                        'volatility': results['volatility'],
                        'sharpe_ratio': results.get('sharpe_ratio', 0),
                        'weights': weights
                    })
            except Exception as e:
                print(f"Warning: Failed to optimize for target return {target_ret:.4f}: {e}")
                continue
        
        # If no points were successfully computed, create a simple frontier with current portfolio
        if not frontier_points and self.optimization_result:
            current_result = self.optimization_result
            frontier_points.append({
                'target_return': current_result.get('expected_return', 0),
                'actual_return': current_result.get('expected_return', 0),
                'cvar': current_result.get('cvar', 0),
                'var': current_result.get('var', 0),
                'volatility': current_result.get('volatility', 0),
                'sharpe_ratio': current_result.get('sharpe_ratio', 0),
                'weights': current_result.get('weights', np.ones(self.n_assets)/self.n_assets)
            })
        
        return pd.DataFrame(frontier_points)