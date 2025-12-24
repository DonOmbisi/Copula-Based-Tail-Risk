"""
Copula Modeling Module
Implements Gaussian, t, and Vine copulas for dependence modeling
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional
import warnings

class CopulaModel:
    """
    Copula modeling for multivariate dependence.
    
    Key Formulas:
    1. Sklar's Theorem:
        F(x₁,...,xₙ) = C(F₁(x₁),...,Fₙ(xₙ))
        where C is the copula and F_i are marginal distributions
    
    2. Gaussian Copula:
        C(u) = Φ_Σ(Φ⁻¹(u₁),...,Φ⁻¹(uₙ))
    
    3. t-Copula:
        C(u) = t_ν,Σ(t_ν⁻¹(u₁),...,t_ν⁻¹(uₙ))
    
    4. Kendall's τ to correlation conversion (for elliptical copulas):
        ρ = sin(πτ/2)
    """
    
    def __init__(self, returns: pd.DataFrame, 
                 marginal_distributions: Optional[Dict] = None):
        """
        Initialize copula model.
        
        Parameters:
        -----------
        returns : pd.DataFrame
            Asset returns (n_samples x n_assets)
        marginal_distributions : dict, optional
            Pre-fitted marginal distributions for each asset
        """
        self.returns = returns
        self.n_assets = returns.shape[1]
        self.asset_names = returns.columns.tolist()
        self.marginals = marginal_distributions or {}
        self.copulas = {}
        self.results = {}
        
    def fit_marginals(self, method: str = 'empirical'):
        """
        Fit marginal distributions to each asset.
        
        Parameters:
        -----------
        method : str
            'empirical' for empirical CDF, 'parametric' for parametric fit
        """
        for asset in self.asset_names:
            data = self.returns[asset].dropna()
            
            if method == 'empirical':
                # Empirical CDF with linear interpolation
                sorted_data = np.sort(data)
                ecdf = np.arange(1, len(sorted_data) + 1) / (len(sorted_data) + 1)
                self.marginals[asset] = {
                    'type': 'empirical',
                    'sorted_data': sorted_data,
                    'ecdf': ecdf,
                    'cdf_func': lambda x, sd=sorted_data, ec=ecdf: np.interp(x, sd, ec, left=0, right=1)
                }
            
            elif method == 'parametric':
                # Fit Student's t distribution
                df, loc, scale = stats.t.fit(data)
                self.marginals[asset] = {
                    'type': 'student_t',
                    'params': {'df': df, 'loc': loc, 'scale': scale},
                    'cdf_func': lambda x, df=df, loc=loc, scale=scale: stats.t.cdf(x, df, loc, scale)
                }
    
    def transform_to_uniform(self) -> pd.DataFrame:
        """
        Transform returns to uniform margins using fitted marginals.
        
        Returns:
        --------
        pd.DataFrame with uniform [0,1] transformed data
        """
        uniform_data = pd.DataFrame(index=self.returns.index, columns=self.asset_names)
        
        for asset in self.asset_names:
            if asset in self.marginals:
                cdf_func = self.marginals[asset]['cdf_func']
                uniform_data[asset] = cdf_func(self.returns[asset])
            else:
                # Use empirical CDF as fallback
                data = self.returns[asset].dropna()
                uniform_data[asset] = stats.rankdata(data) / (len(data) + 1)
        
        return uniform_data.dropna()
    
    def fit_gaussian_copula(self) -> Dict:
        """Fit Gaussian copula using IFM method."""
        # Transform to uniform margins
        uniform_data = self.transform_to_uniform()
        
        # Transform to Gaussian margins
        gaussian_data = stats.norm.ppf(uniform_data)
        # Convert to DataFrame to handle infinities properly
        gaussian_data = pd.DataFrame(gaussian_data, 
                                   index=uniform_data.index, 
                                   columns=uniform_data.columns)
        gaussian_data = gaussian_data.replace([-np.inf, np.inf], np.nan).dropna()
        
        # Estimate correlation matrix
        corr_matrix = gaussian_data.corr().values
        
        # Store results
        self.copulas['gaussian'] = {
            'type': 'gaussian',
            'correlation': corr_matrix,
            'log_likelihood': self._gaussian_log_likelihood(gaussian_data.values, corr_matrix),
            'data': gaussian_data
        }
        
        return self.copulas['gaussian']
    
    def fit_t_copula(self, df_range: Tuple = (3, 50)) -> Dict:
        """
        Fit t-copula using MLE.
        
        Parameters:
        -----------
        df_range : tuple
            Range of degrees of freedom to search
        """
        # Transform to uniform margins
        uniform_data = self.transform_to_uniform()
        
        # Transform to t margins (initial with df=10)
        df_initial = 10
        t_data = stats.t.ppf(uniform_data, df_initial)
        # Convert to DataFrame to handle infinities properly
        t_data = pd.DataFrame(t_data, 
                            index=uniform_data.index, 
                            columns=uniform_data.columns)
        t_data = t_data.replace([-np.inf, np.inf], np.nan).dropna()
        
        # Negative log-likelihood for t-copula
        def neg_log_likelihood(params):
            df = params[0]
            if df <= 2:
                return 1e10
            
            # Estimate correlation from data with current df
            t_transformed = stats.t.ppf(uniform_data, df)
            # Convert to DataFrame to handle infinities properly
            t_transformed = pd.DataFrame(t_transformed, 
                                       index=uniform_data.index, 
                                       columns=uniform_data.columns)
            t_transformed = t_transformed.replace([-np.inf, np.inf], np.nan).dropna()
            corr_matrix = np.corrcoef(t_transformed, rowvar=False)
            
            # Ensure positive definiteness
            try:
                L = np.linalg.cholesky(corr_matrix)
            except np.linalg.LinAlgError:
                return 1e10
            
            # Calculate log-likelihood
            n, d = t_transformed.shape
            log_det = 2 * np.sum(np.log(np.diag(L)))
            
            # t-copula density
            # For simplicity, using approximation - in practice use full formula
            log_likelihood = -0.5 * n * log_det
            
            return -log_likelihood
        
        # Optimize degrees of freedom
        result = minimize(neg_log_likelihood, [10], 
                         bounds=[(df_range[0], df_range[1])],
                         method='L-BFGS-B')
        
        df_optimal = result.x[0]
        t_data_optimal = stats.t.ppf(uniform_data, df_optimal)
        # Convert to DataFrame to handle infinities properly
        t_data_optimal = pd.DataFrame(t_data_optimal, 
                                     index=uniform_data.index, 
                                     columns=uniform_data.columns)
        t_data_optimal = t_data_optimal.replace([-np.inf, np.inf], np.nan).dropna()
        corr_matrix = np.corrcoef(t_data_optimal, rowvar=False)
        
        self.copulas['t'] = {
            'type': 't',
            'correlation': corr_matrix,
            'df': df_optimal,
            'log_likelihood': -result.fun,
            'data': t_data_optimal
        }
        
        return self.copulas['t']
    
    def _gaussian_log_likelihood(self, data: np.ndarray, corr_matrix: np.ndarray) -> float:
        """Calculate Gaussian copula log-likelihood."""
        n, d = data.shape
        try:
            L = np.linalg.cholesky(corr_matrix)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            inv_corr = np.linalg.inv(corr_matrix)
        except np.linalg.LinAlgError:
            return -np.inf
        
        # Mahalanobis distance
        mahalanobis = np.sum(data @ inv_corr * data, axis=1)
        
        log_likelihood = -0.5 * n * log_det - 0.5 * np.sum(mahalanobis)
        return log_likelihood
    
    def generate_scenarios(self, copula_type: str, n_scenarios: int = 10000,
                          include_tails: bool = True) -> pd.DataFrame:
        """
        Generate synthetic scenarios from fitted copula.
        
        Parameters:
        -----------
        copula_type : str
            'gaussian' or 't'
        n_scenarios : int
            Number of scenarios to generate
        include_tails : bool
            Whether to include extreme tail scenarios
            
        Returns:
        --------
        pd.DataFrame of simulated returns
        """
        if copula_type not in self.copulas:
            raise ValueError(f"Copula {copula_type} not fitted")
        
        copula = self.copulas[copula_type]
        d = self.n_assets
        
        if copula_type == 'gaussian':
            # Generate from multivariate normal
            mean = np.zeros(d)
            cov = copula['correlation']  # Using correlation as covariance for standardized
            scenarios = np.random.multivariate_normal(mean, cov, n_scenarios)
            
        elif copula_type == 't':
            # Generate from multivariate t
            df = copula['df']
            cov = copula['correlation']
            
            # Generate multivariate t
            normal_samples = np.random.multivariate_normal(
                np.zeros(d), cov, n_scenarios
            )
            chi2_samples = np.random.chisquare(df, n_scenarios)
            scenarios = normal_samples / np.sqrt(chi2_samples / df)[:, np.newaxis]
        
        # Transform to uniform using Gaussian CDF
        uniform_scenarios = stats.norm.cdf(scenarios)
        
        # Apply inverse of empirical marginals to get returns
        return_scenarios = pd.DataFrame(index=range(n_scenarios), 
                                       columns=self.asset_names)
        
        for i, asset in enumerate(self.asset_names):
            if asset in self.marginals and self.marginals[asset]['type'] == 'empirical':
                # Inverse empirical CDF
                sorted_data = self.marginals[asset]['sorted_data']
                ecdf = self.marginals[asset]['ecdf']
                return_scenarios[asset] = np.interp(uniform_scenarios[:, i], ecdf, sorted_data)
            else:
                # Use normal distribution as fallback
                mu = self.returns[asset].mean()
                sigma = self.returns[asset].std()
                return_scenarios[asset] = stats.norm.ppf(uniform_scenarios[:, i], mu, sigma)
        
        # Add extreme scenarios if requested
        if include_tails:
            n_extreme = int(0.1 * n_scenarios)
            extreme_scenarios = self._generate_extreme_scenarios(n_extreme, copula_type)
            return_scenarios = pd.concat([return_scenarios, extreme_scenarios])
        
        return return_scenarios
    
    def _transform_uniform_to_returns(self, uniform_scenarios: np.ndarray) -> pd.DataFrame:
        """Transform uniform scenarios to returns using fitted marginals."""
        n_scenarios = uniform_scenarios.shape[0]
        return_scenarios = pd.DataFrame(index=range(n_scenarios), 
                                       columns=self.asset_names)
        
        for i, asset in enumerate(self.asset_names):
            if asset in self.marginals and self.marginals[asset]['type'] == 'empirical':
                # Inverse empirical CDF
                sorted_data = self.marginals[asset]['sorted_data']
                ecdf = self.marginals[asset]['ecdf']
                return_scenarios[asset] = np.interp(uniform_scenarios[:, i], ecdf, sorted_data)
            else:
                # Use normal distribution as fallback
                mu = self.returns[asset].mean()
                sigma = self.returns[asset].std()
                return_scenarios[asset] = stats.norm.ppf(uniform_scenarios[:, i], mu, sigma)
        
        return return_scenarios
    
    def _generate_extreme_scenarios(self, n_scenarios: int, copula_type: str) -> pd.DataFrame:
        """Generate extreme tail scenarios."""
        # This would be extended based on specific stress test requirements
        # For now, generate scenarios with increased correlations
        base_copula = self.copulas[copula_type]
        uniform_scenarios = None
        
        if copula_type == 'gaussian':
            # Increase correlations for stress scenarios
            stressed_corr = base_copula['correlation'] * 1.5
            stressed_corr = np.clip(stressed_corr, -0.99, 0.99)
            np.fill_diagonal(stressed_corr, 1.0)
            
            scenarios = np.random.multivariate_normal(
                np.zeros(self.n_assets), stressed_corr, n_scenarios
            )
            uniform_scenarios = stats.norm.cdf(scenarios)
        
        elif copula_type == 't':
            # For t-copula, also increase correlations
            stressed_corr = base_copula['correlation'] * 1.5
            stressed_corr = np.clip(stressed_corr, -0.99, 0.99)
            np.fill_diagonal(stressed_corr, 1.0)
            
            df = base_copula['df']
            normal_samples = np.random.multivariate_normal(
                np.zeros(self.n_assets), stressed_corr, n_scenarios
            )
            chi2_samples = np.random.chisquare(df, n_scenarios)
            scenarios = normal_samples / np.sqrt(chi2_samples / df)[:, np.newaxis]
            uniform_scenarios = stats.norm.cdf(scenarios)
        
        # Transform back to returns
        return self._transform_uniform_to_returns(uniform_scenarios)