# Technical Guide: Extreme Value & Copula-Based Tail Risk

## Mathematical Foundations

### 1. Extreme Value Theory (EVT)

#### Generalized Pareto Distribution (GPD)
The GPD is used to model exceedances over a threshold $u$:

$$
G(x; \xi, \sigma) = 
\begin{cases} 
1 - \left(1 + \xi\frac{x-u}{\sigma}\right)^{-1/\xi} & \text{if } \xi \neq 0 \\
1 - \exp\left(-\frac{x-u}{\sigma}\right) & \text{if } \xi = 0
\end{cases}
$$

where:
- $\xi$: shape parameter (tail index)
- $\sigma$: scale parameter
- $x > u$ when $\xi \geq 0$
- $u \leq x \leq u - \sigma/\xi$ when $\xi < 0$

#### Threshold Selection
Mean excess function:
$$
e(u) = \mathbb{E}[X - u | X > u]
$$

For GPD, $e(u) = \frac{\sigma + \xi u}{1 - \xi}$ for $\xi < 1$.

### 2. Copula Theory

#### Sklar's Theorem
Any multivariate distribution $F$ with marginals $F_1, \dots, F_d$ can be written as:
$$
F(x_1, \dots, x_d) = C(F_1(x_1), \dots, F_d(x_d))
$$
where $C$ is the copula.

#### Gaussian Copula
$$
C_{\Sigma}^{Ga}(u) = \Phi_{\Sigma}(\Phi^{-1}(u_1), \dots, \Phi^{-1}(u_d))
$$
where $\Phi_{\Sigma}$ is multivariate normal CDF with correlation matrix $\Sigma$.

#### t-Copula
$$
C_{\nu,\Sigma}^{t}(u) = t_{\nu,\Sigma}(t_{\nu}^{-1}(u_1), \dots, t_{\nu}^{-1}(u_d))
$$
where $t_{\nu,\Sigma}$ is multivariate t CDF with $\nu$ degrees of freedom.

### 3. CVaR Optimization (Rockafellar-Uryasev)

#### CVaR Definition
For loss $L$ and confidence level $\alpha$:
$$
\text{CVaR}_{\alpha}(L) = \mathbb{E}[L | L \geq \text{VaR}_{\alpha}(L)]
$$

#### Optimization Formulation
Minimization problem:
$$
\min_{w \in W} \text{CVaR}_{\alpha}(-w^\top R)
$$

Equivalent linear programming formulation:
$$
\begin{aligned}
\min_{w, \zeta, z} & \quad \zeta + \frac{1}{(1-\alpha)N} \sum_{i=1}^N z_i \\
\text{s.t.} & \quad z_i \geq -w^\top R_i - \zeta \\
& \quad z_i \geq 0 \\
& \quad w \in W
\end{aligned}
$$

### 4. Backtesting Tests

#### Kupiec Test (Unconditional Coverage)
Test statistic:
$$
LR_{uc} = -2\ln\left[\frac{(1-p)^{T-N}p^N}{(1-\hat{\pi})^{T-N}\hat{\pi}^N}\right] \sim \chi^2(1)
$$
where $\hat{\pi} = N/T$.

#### Christoffersen Test (Conditional Coverage)
Combines unconditional coverage and independence tests:
$$
LR_{cc} = LR_{uc} + LR_{ind} \sim \chi^2(2)
$$

## Implementation Details

### Key Design Choices

1. **Threshold Selection**: Multiple methods implemented (mean excess, stability plots)
2. **Parameter Estimation**: MLE for GPD with robust error estimation
3. **Copula Calibration**: IFM method for Gaussian/t-copulas
4. **Scenario Generation**: Includes both normal and stressed scenarios
5. **Optimization**: Rockafellar-Uryasev formulation with CVXPY

### Numerical Stability Considerations

1. **GPD Fitting**: Bounds on $\xi$ to avoid extreme values
2. **Correlation Matrices**: Regularization for positive definiteness
3. **Optimization**: Multiple fallback strategies for solver failures

## References

1. Embrechts, P., Klüppelberg, C., & Mikosch, T. (1997). Modelling Extremal Events.
2. Nelsen, R. B. (2006). An Introduction to Copulas.
3. Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk.
4. McNeil, A. J., Frey, R., & Embrechts, P. (2015). Quantitative Risk Management.