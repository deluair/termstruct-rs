# Mathematical Specification: `termstruct-rs`

**Affine Term Structure Models in Pure Base Rust**  
*Adrian–Crump–Moench (2013), Joslin–Singleton–Zhu (2011), Vasicek (1977), and Cox–Ingersoll–Ross (1985)*

---

## 1. Global Notation, Conventions, and Factor Extraction

### 1.1 Time Grid, Bond Prices, Yields, and Excess Returns

Let observations be sampled on a regular discrete grid $t \in \{0, 1, \dots, T\}$ ($T_{\text{obs}} = T + 1$ dates, $T$ one-step transitions) with fixed step size $\Delta t > 0$ measured in years (e.g., $\Delta t = 1/12$ for monthly data, $\Delta t = 1/252$ for daily data).

For any discrete maturity $n \in \{1, 2, \dots, N_{\max}\}$ measured in periods, the maturity in years is $\tau_n = n \Delta t$. Let $P_t^{(n)} > 0$ denote the time-$t$ price of a default-free zero-coupon bond paying $1$ at $t + n$, and $p_t^{(n)} = \ln P_t^{(n)}$ its log price.

- **Per-period continuously compounded yield:**
  $$\tilde{y}_t^{(n)} = -\frac{1}{n} p_t^{(n)}, \qquad p_t^{(n)} = -n \tilde{y}_t^{(n)}.$$
- **Annualized continuously compounded yield (decimal):**
  $$y_t^{(n)} = -\frac{1}{n \Delta t} p_t^{(n)} = \frac{1}{\Delta t} \tilde{y}_t^{(n)}, \qquad p_t^{(n)} = -\tau_n y_t^{(n)} = -n \Delta t \, y_t^{(n)}.$$
  When input datasets report yields in percentage points (e.g., NY Fed `fitted_yield_pct` or U.S. Treasury `yield_pct`), ingestion multiplies by $10^{-2}$ to convert to decimal annualized yields before estimation.
- **One-period risk-free log short rate:**
  $$r_t = -p_t^{(1)} = \tilde{y}_t^{(1)} = \Delta t \, y_t^{(1)}.$$
- **Excess one-period log holding-period return** on an $n$-period bond bought at $t$ and sold at $t+1$ (at remaining maturity $n - 1$, for $n \ge 2$):
  $$rx_{t+1}^{(n-1)} = p_{t+1}^{(n-1)} - p_t^{(n)} - r_t = p_{t+1}^{(n-1)} - p_t^{(n)} + p_t^{(1)}.$$
  Expressed in annualized yields:
  $$rx_{t+1}^{(n-1)} = -(n-1)\Delta t \, y_{t+1}^{(n-1)} + n\Delta t \, y_t^{(n)} - \Delta t \, y_t^{(1)}.$$
  At $n = 1$, $p_{t+1}^{(0)} \equiv 0$, so $rx_{t+1}^{(0)} \equiv 0$.

**Coarse-maturity panels (e.g., annual maturities $12, 24, \dots, 120$ months on a monthly grid):** When the observed yield panel contains a full monthly zero curve $n \in \{1, 2, \dots, 120\}$, $p_{t+1}^{(n-1)}$ is read directly without interpolation. When only coarse maturities (such as $1, 2, \dots, 10$ years in the public NY Fed monthly table) are observed, $y_{t+1}^{(n-1)}$ at maturity $n - 1$ months is reconstructed by natural cubic spline interpolation across the date-$(t+1)$ cross-section (and $y_t^{(1)}$ by short-end extrapolation or an explicit 1-month short-rate series). The chosen construction mode is recorded explicitly in the estimator output.

### 1.2 Principal Component Analysis (PCA) for Observable Pricing Factors

Given an observed yield panel $Y \in \mathbb{R}^{T_{\text{obs}} \times M}$ across $M$ distinct maturities $\{m_1 < \dots < m_M\}$:

1. **Sample mean** via Kahan–Babuška–Neumaier compensated summation:
   $$\bar{y}_j = \frac{1}{T_{\text{obs}}} \sum_{t=0}^{T} Y_{t,j}, \qquad \tilde{Y}_{t,j} = Y_{t,j} - \bar{y}_j.$$
2. **Sample covariance matrix:**
   $$S_Y = \frac{1}{T_{\text{obs}} - d} \tilde{Y}^\top \tilde{Y} \in \mathbb{S}_+^M, \qquad d \in \{0, 1\},$$
   where $d = 0$ corresponds to `DofCorrection::Mle` and $d = 1$ to `DofCorrection::Unbiased`. Both produce identical orthonormal eigenvectors $Q = [q_1, \dots, q_M] \in O(M)$ ordered by descending eigenvalues $\mu_1 \ge \mu_2 \ge \dots \ge \mu_M \ge 0$.
3. **Deterministic sign normalization** (ensuring exact cross-language reproducibility):
   - $q_1$ (level): orient so $\sum_{i=1}^M q_{i,1} > 0$ (fallback: first entry with maximal $|q_{i,1}|$ positive).
   - $q_2$ (slope): orient so $q_{M,2} - q_{1,2} > 0$ (long minus short positive).
   - $q_3$ (curvature): orient so $q_{1,3} + q_{M,3} - 2 q_{\lfloor M/2 \rfloor, 3} > 0$ (wings minus belly positive; fallback: maximal-magnitude entry positive).
   - $q_k$ ($k \ge 4$): orient so the entry with largest absolute magnitude (tie-broken by smallest index) is positive.
4. **Extracted factors** ($K \le M$, with $K = 5$ standard in ACM and $K = 3$ standard in JSZ):
   - Let $Q_K = [q_1, \dots, q_K] \in \mathbb{R}^{M \times K}$ and $W = Q_K^\top \in \mathbb{R}^{K \times M}$ ($W W^\top = I_K$).
   - **Centered PCs:** $X_t = W (Y_t - \bar{y}) \in \mathbb{R}^K$ (or standardized $\tilde{X}_t = \operatorname{diag}(\mu_1^{-1/2}, \dots, \mu_K^{-1/2}) X_t$).
   - **Uncentered yield portfolios (JSZ):** $\mathcal{P}_t = W Y_t \in \mathbb{R}^K$.
   All fitted yields, risk-neutral yields, term premia, and log-likelihoods are invariant to any invertible affine transformation $Z_t = C X_t + c_0$ of the factor basis.

---

## 2. Adrian, Crump & Moench (2013) Three-Step Linear Regression ATSM

### 2.1 Structural Model and No-Arbitrage Bond Pricing

Let $X_t \in \mathbb{R}^K$ ($K \ge 1$, typically $K = 5$) be observable pricing factors evolving as a stationary Gaussian VAR(1) under the physical probability measure $\mathbb{P}$:
$$X_{t+1} = \mu + \Phi X_t + v_{t+1}, \qquad v_{t+1} \mid \mathcal{F}_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \Sigma),$$
where $\mu \in \mathbb{R}^K$, $\Phi \in \mathbb{R}^{K \times K}$ with spectral radius $\rho(\Phi) < 1$, and $\Sigma \in \mathbb{S}_{++}^K$.

The one-period log short rate is affine in $X_t$:
$$r_t = \delta_0 + \delta_1^\top X_t + \epsilon_t^{(1)}, \qquad \delta_0 \in \mathbb{R},\; \delta_1 \in \mathbb{R}^K.$$

The exponentially affine stochastic discount factor (SDF) is
$$M_{t+1} = \exp\!\left(-r_t - \frac{1}{2}\lambda_t^\top \lambda_t - \lambda_t^\top \Sigma^{-1/2} v_{t+1}\right),$$
with essentially affine market prices of risk (Duffee, 2002):
$$\lambda_t = \Sigma^{-1/2}(\lambda_0 + \lambda_1 X_t), \qquad \lambda_0 \in \mathbb{R}^K,\; \lambda_1 \in \mathbb{R}^{K \times K}.$$

Under the equivalent risk-neutral measure $\mathbb{Q}$, $v_{t+1}^{\mathbb{Q}} = v_{t+1} + \Sigma^{1/2}\lambda_t \sim \mathcal{N}(0, \Sigma)$, giving risk-neutral dynamics:
$$X_{t+1} = \mu^{\mathbb{Q}} + \Phi^{\mathbb{Q}} X_t + v_{t+1}^{\mathbb{Q}}, \qquad \mu^{\mathbb{Q}} = \mu - \lambda_0,\qquad \Phi^{\mathbb{Q}} = \Phi - \lambda_1.$$

Log zero-coupon bond prices satisfy $p_t^{(n)} = A_n + B_n^\top X_t + u_t^{(n)}$, where return pricing errors $e_{t+1}^{(n-1)}$ are i.i.d. $\mathcal{N}(0, \sigma^2)$ independent of $v_{t+1}$ (ACM 2013, Eq. (5)–(7)). Evaluating the Euler equation $P_t^{(n)} = \mathbb{E}_t^{\mathbb{P}}[M_{t+1} P_{t+1}^{(n-1)}]$ yields the exact excess log return equation:
$$rx_{t+1}^{(n-1)} = \beta^{(n-1)\top}(\lambda_0 + \lambda_1 X_t) - \frac{1}{2}\left(\beta^{(n-1)\top} \Sigma \beta^{(n-1)} + \sigma^2\right) + \beta^{(n-1)\top} v_{t+1} + e_{t+1}^{(n-1)},$$
where $\beta^{(n-1)} = B_{n-1} \in \mathbb{R}^K$.

### 2.2 Three-Step Closed-Form Estimator

Given $T$ time-series transitions $(t = 0, \dots, T-1)$ and $N$ excess-return maturities $\mathcal{N} = \{n_1, \dots, n_N\}$ with $N \ge K$ and $n_i \ge 2$:

#### Step 1: Physical VAR(1) and Short-Rate Regressions

Stack:
$$X_+ = [X_1, \dots, X_T] \in \mathbb{R}^{K \times T}, \qquad X_- = [X_0, \dots, X_{T-1}] \in \mathbb{R}^{K \times T}, \qquad \tilde{X}_- = \begin{bmatrix} \mathbf{1}_T^\top \\ X_- \end{bmatrix} \in \mathbb{R}^{(K+1) \times T}.$$
Estimate $\Psi = [\mu, \Phi] \in \mathbb{R}^{K \times (K+1)}$ via QR least squares:
$$\hat{\Psi} = [\hat{\mu}, \hat{\Phi}] = X_+ \tilde{X}_-^\top (\tilde{X}_- \tilde{X}_-^\top)^{-1}.$$
Compute innovation residuals $\hat{V} = X_+ - \hat{\Psi}\tilde{X}_- \in \mathbb{R}^{K \times T}$ and innovation covariance:
$$\hat{\Sigma} = \frac{1}{T - d_1} \hat{V}\hat{V}^\top \in \mathbb{S}_{++}^K,$$
where $d_1 = 0$ for `DofCorrection::Mle` (ACM 2013 baseline) and $d_1 = K + 1$ for `DofCorrection::Unbiased`.

Separately regress the one-period log short rate $r = [r_0, \dots, r_{T-1}]^\top \in \mathbb{R}^T$ (or all $T + 1$ dates when `short_rate_use_full_sample = true`) on $[1, X_t^\top]$:
$$[\hat{\delta}_0, \hat{\delta}_1^\top]^\top = (\tilde{X}_- \tilde{X}_-^\top)^{-1} \tilde{X}_- r, \qquad \hat{\sigma}_r^2 = \frac{1}{T - d_1}\|r - \tilde{X}_-^\top [\hat{\delta}_0, \hat{\delta}_1^\top]^\top\|_2^2.$$

#### Step 2: Time-Series Excess Return Regressions

Stack excess returns $RX \in \mathbb{R}^{N \times T}$ with entry $(i, t)$ equal to $rx_{t+1}^{(n_i - 1)}$ ($t = 0, \dots, T-1$). Form the $(2K + 1) \times T$ regressor matrix:
$$Z = \begin{bmatrix} \mathbf{1}_T^\top \\ \hat{V} \\ X_- \end{bmatrix} \in \mathbb{R}^{(2K+1) \times T}.$$
Estimate $[a, \beta^\top, c] \in \mathbb{R}^{N \times (2K+1)}$ via QR least squares:
$$RX = a \mathbf{1}_T^\top + \beta^\top \hat{V} + c X_- + E, \qquad [\hat{a}, \hat{\beta}^\top, \hat{c}] = RX \, Z^\top (Z Z^\top)^{-1},$$
where $\hat{a} \in \mathbb{R}^N$, $\hat{\beta} \in \mathbb{R}^{K \times N}$ (column $i$ is $\hat{\beta}^{(n_i - 1)}$), and $\hat{c} \in \mathbb{R}^{N \times K}$.

Note that by Step 1 orthogonality ($\hat{V} \tilde{X}_-^\top = 0$), the normal equations block-diagonalize into $\hat{\beta}^\top = RX \hat{V}^\top (\hat{V}\hat{V}^\top)^{-1}$ and $[\hat{a}, \hat{c}] = RX \tilde{X}_-^\top (\tilde{X}_- \tilde{X}_-^\top)^{-1}$. Both the joint QR solve and the orthogonalized block solve agree to machine precision; solving via Householder QR on $Z^\top$ directly preserves numerical conditioning even if $X_-$ is nearly collinear.

Compute return residuals $\hat{E} = RX - \hat{a}\mathbf{1}_T^\top - \hat{\beta}^\top \hat{V} - \hat{c} X_- \in \mathbb{R}^{N \times T}$ and homoskedastic return-error variance:
$$\hat{\sigma}^2 = \frac{\operatorname{tr}(\hat{E}\hat{E}^\top)}{N (T - d_2)},$$
with $d_2 = 0$ (`DofCorrection::Mle`, ACM 2013 baseline) or $d_2 = 2K + 1$ (`DofCorrection::Unbiased`). The unrestricted cross-sectional residual covariance is $\hat{\Omega}_E = \frac{1}{T - d_2} \hat{E}\hat{E}^\top \in \mathbb{S}_+^N$.

Construct $B^* \in \mathbb{R}^{N \times K^2}$ whose $i$-th row is $\operatorname{vec}\!\big(\hat{\beta}^{(n_i - 1)} \hat{\beta}^{(n_i - 1)\top}\big)^\top$, so that
$$(B^* \operatorname{vec}(\hat{\Sigma}))_i = \hat{\beta}^{(n_i - 1)\top} \hat{\Sigma} \hat{\beta}^{(n_i - 1)}.$$

#### Step 3: Cross-Sectional Regression for Market Prices of Risk

Define the convexity-adjusted intercept vector $\tilde{a} \in \mathbb{R}^N$:
$$\tilde{a} = \hat{a} + \frac{1}{2}\left(B^* \operatorname{vec}(\hat{\Sigma}) + \iota_{\sigma^2} \hat{\sigma}^2 \mathbf{1}_N\right),$$
where $\iota_{\sigma^2} = 1$ under `AcmConvexityMode::IncludeReturnErrorVariance` (ACM 2013 Eq. (11) & (14)) and $\iota_{\sigma^2} = 0$ under `AcmConvexityMode::PureFactorConvexity`.

Assuming $\operatorname{rank}(\hat{\beta}) = K$ ($N \ge K$), let $M_{\hat{\beta}} = (\hat{\beta} \hat{\beta}^\top)^{-1} \hat{\beta} \in \mathbb{R}^{K \times N}$ (computed via QR on $\hat{\beta}^\top$ without forming normal equations when possible):
$$\hat{\lambda}_0 = M_{\hat{\beta}} \tilde{a} \in \mathbb{R}^K, \qquad \hat{\lambda}_1 = M_{\hat{\beta}} \hat{c} \in \mathbb{R}^{K \times K}, \qquad \hat{\Lambda} = [\hat{\lambda}_0, \hat{\lambda}_1] \in \mathbb{R}^{K \times (K+1)}.$$

### 2.3 Affine Bond-Pricing Recursions, Risk-Neutral Yields, and Term Premia

Initialize at maturity $n = 0$ and $n = 1$:
$$A_0 = 0,\quad B_0 = \mathbf{0}_K,\qquad A_1 = -\hat{\delta}_0,\quad B_1 = -\hat{\delta}_1.$$
For maturities $n = 2, 3, \dots, N_{\max}$ (e.g., $N_{\max} = 120$ months):
$$B_n = (\hat{\Phi} - \hat{\lambda}_1)^\top B_{n-1} - \hat{\delta}_1,$$
$$A_n = A_{n-1} + B_{n-1}^\top (\hat{\mu} - \hat{\lambda}_0) + \frac{1}{2}\left(B_{n-1}^\top \hat{\Sigma} B_{n-1} + \iota_{\sigma^2} \hat{\sigma}^2\right) - \hat{\delta}_0.$$

Risk-neutral (zero risk-price, $\lambda_0 = 0, \lambda_1 = 0$) pricing loadings are obtained by the parallel recursion:
$$A_1^{\text{RF}} = -\hat{\delta}_0, \quad B_1^{\text{RF}} = -\hat{\delta}_1,$$
$$B_n^{\text{RF}} = \hat{\Phi}^\top B_{n-1}^{\text{RF}} - \hat{\delta}_1,$$
$$A_n^{\text{RF}} = A_{n-1}^{\text{RF}} + (B_{n-1}^{\text{RF}})^\top \hat{\mu} + \frac{1}{2}\left((B_{n-1}^{\text{RF}})^\top \hat{\Sigma} B_{n-1}^{\text{RF}} + \iota_{\sigma^2} \hat{\sigma}^2\right) - \hat{\delta}_0.$$

The annualized model-implied fitted yield, risk-neutral yield, and term premium at date $t$ and maturity $n$ are:
$$\hat{y}_t^{(n)} = -\frac{1}{n\Delta t}\left(A_n + B_n^\top X_t\right), \qquad y_t^{(n),\text{RF}} = -\frac{1}{n\Delta t}\left(A_n^{\text{RF}} + (B_n^{\text{RF}})^\top X_t\right), \qquad TP_t^{(n)} = \hat{y}_t^{(n)} - y_t^{(n),\text{RF}}.$$
By construction, $\hat{y}_t^{(n)} = y_t^{(n),\text{RF}} + TP_t^{(n)}$ holds identically to machine precision.

For comparison with the pure Expectations Hypothesis (excluding Jensen's inequality convexity), the pure expected average short rate is:
$$y_t^{(n),\text{EH}} = -\frac{1}{n\Delta t}\left(A_n^{\text{EH}} + (B_n^{\text{RF}})^\top X_t\right), \qquad A_n^{\text{EH}} = A_{n-1}^{\text{EH}} + (B_{n-1}^{\text{RF}})^\top \hat{\mu} - \hat{\delta}_0,\quad A_1^{\text{EH}} = -\hat{\delta}_0,$$
and the convexity adjustment is $y_t^{(n),\text{RF}} - y_t^{(n),\text{EH}} \le 0$.

### 2.4 Analytical Asymptotic Covariance Matrix (ACM 2013, Theorem 1 & Appendix A)

Let $\Lambda = [\lambda_0, \lambda_1] \in \mathbb{R}^{K \times (K+1)}$ and $\operatorname{vec}(\Lambda) = [\lambda_0^\top, \operatorname{vec}(\lambda_1)^\top]^\top \in \mathbb{R}^{K(K+1)}$. Define:
$$\hat{\Gamma}_X = \frac{1}{T} \tilde{X}_- \tilde{X}_-^\top \in \mathbb{S}_{++}^{K+1}, \qquad M_{\hat{\beta}} = (\hat{\beta}\hat{\beta}^\top)^{-1}\hat{\beta} \in \mathbb{R}^{K \times N}, \qquad e_1 = [1, 0, \dots, 0]^\top \in \mathbb{R}^{K+1}.$$

Substitute $V = \hat{V} + (\hat{\Psi} - \Psi)\tilde{X}_-$ into the excess-return equation. Because $\hat{V}\tilde{X}_-^\top = 0$ by Step 1 OLS, the first-order asymptotic expansion of $\hat{\Lambda} - \Lambda$ is:
$$\hat{\Lambda} - \Lambda = \underbrace{(\hat{\Psi} - \Psi)}_{\text{Step 1 VAR error}} + \underbrace{M_\beta E \tilde{X}_-^\top (\tilde{X}_- \tilde{X}_-^\top)^{-1}}_{\text{Step 2 } \tilde{X}_- \text{ error}} - \underbrace{M_\beta \Delta\beta^\top \Lambda}_{\text{Step 2 } \hat{\beta} \text{ error}} + \underbrace{\frac{1}{2} M_\beta (\hat{\gamma} - \gamma) e_1^\top}_{\text{convexity } (\hat{\beta}, \hat{\Sigma}, \hat{\sigma}^2) \text{ error}} + o_p(T^{-1/2}),$$
where $\Delta\beta = (\hat{V}\hat{V}^\top)^{-1}\hat{V}E^\top \in \mathbb{R}^{K \times N}$ and $\gamma_i = \beta_i^\top \Sigma \beta_i + \iota_{\sigma^2}\sigma^2$, so
$$\hat{\gamma}_i - \gamma_i = 2\beta_i^\top \Sigma \Delta\beta_i + B_i^* \operatorname{vec}(\hat{\Sigma} - \Sigma) + \iota_{\sigma^2}(\hat{\sigma}^2 - \sigma^2) + O_p(T^{-1}).$$

Under Gaussian $(v_t, e_t)$ with $v_t \perp e_t$, the asymptotic distribution is $\sqrt{T}\operatorname{vec}(\hat{\Lambda} - \Lambda) \xrightarrow{d} \mathcal{N}(0, \mathcal{V}_\Lambda)$, where the plug-in estimator $\hat{\mathcal{V}}_\Lambda \in \mathbb{S}_{++}^{K(K+1)}$ decomposes into five mutually uncorrelated variance blocks (evaluated using either homoskedastic $\Omega_E = \hat{\sigma}^2 I_N$ or unrestricted $\Omega_E = \hat{\Omega}_E$):

1. **Physical VAR(1) estimation variance:**
   $$\hat{\mathcal{V}}_{\text{VAR}} = \hat{\Gamma}_X^{-1} \otimes \hat{\Sigma}.$$
2. **Cross-sectional projection of Step 2 $\tilde{X}_-$ residual error:**
   $$\hat{\mathcal{V}}_{E,X} = \hat{\Gamma}_X^{-1} \otimes \left(M_{\hat{\beta}} \Omega_E M_{\hat{\beta}}^\top\right).$$
   (Under homoskedastic $\Omega_E = \hat{\sigma}^2 I_N$, $M_{\hat{\beta}} \Omega_E M_{\hat{\beta}}^\top = \hat{\sigma}^2 (\hat{\beta}\hat{\beta}^\top)^{-1}$.)
3. **Joint generated-loading ($\Delta\beta$) variance (combining $-M_\beta \Delta\beta^\top \Lambda$ and the $\Delta\beta$ derivative of convexity):**
   For each $k \in \{1, \dots, K\}$, define the $N \times N$ diagonal matrix
   $$G_k = \operatorname{diag}\!\left((\hat{\beta}^\top \hat{\Sigma})_{\cdot, k}\right) - \hat{\lambda}_{0,k} I_N \in \mathbb{R}^{N \times N},$$
   and stack the $K(K+1) \times NK$ Jacobian operator:
   $$J_\beta = \begin{bmatrix} M_{\hat{\beta}} G_1 & M_{\hat{\beta}} G_2 & \cdots & M_{\hat{\beta}} G_K \\ & -(\hat{\lambda}_1^\top \otimes M_{\hat{\beta}}) & \end{bmatrix} \in \mathbb{R}^{K(K+1) \times NK}.$$
   Since $\sqrt{T}\operatorname{vec}(\Delta\beta^\top) \xrightarrow{d} \mathcal{N}(0, \Gamma_V^{-1} \otimes \Omega_E)$ with $\hat{\Gamma}_V = \frac{1}{T}\hat{V}\hat{V}^\top$ (identical to $\hat{\Sigma}$ under `DofCorrection::Mle`, and avoiding finite-sample DoF inversion bias under `DofCorrection::Unbiased`),
   $$\hat{\mathcal{V}}_\beta = J_\beta (\hat{\Gamma}_V^{-1} \otimes \Omega_E) J_\beta^\top.$$
   *(Note: If the convexity derivative in $G_k$ is omitted, $G_k = -\hat{\lambda}_{0,k} I_N$, reducing $\hat{\mathcal{V}}_\beta$ to $(\hat{\Lambda}^\top \hat{\Gamma}_V^{-1} \hat{\Lambda}) \otimes (M_{\hat{\beta}} \Omega_E M_{\hat{\beta}}^\top)$, matching the simplified zero-convexity-gradient form. For the $\hat{\lambda}_1$ sub-block, both forms are algebraically identical.)*
4. **$\hat{\Sigma}$-convexity variance** (affects only the top-left $K \times K$ block for $\hat{\lambda}_0$):
   Under Gaussian $v_t$, $\operatorname{Avar}(\sqrt{T}\operatorname{vec}(\hat{\Sigma} - \Sigma)) = (I_{K^2} + K_{K,K})(\Sigma \otimes \Sigma)$, where $K_{K,K}$ is the $K^2 \times K^2$ commutation matrix satisfying $K_{K,K}\operatorname{vec}(A) = \operatorname{vec}(A^\top)$. Thus:
   $$\hat{\mathcal{V}}_{\Sigma} = \frac{1}{4}(e_1 e_1^\top) \otimes \left[M_{\hat{\beta}} B^* (I_{K^2} + K_{K,K})(\hat{\Sigma} \otimes \hat{\Sigma}) B^{*\top} M_{\hat{\beta}}^\top\right].$$
5. **$\hat{\sigma}^2$-convexity variance** (when $\iota_{\sigma^2} = 1$, affects only $\hat{\lambda}_0$):
   Under Gaussian $e_t \sim \mathcal{N}(0, \Omega_E)$, $\operatorname{Avar}(\sqrt{T}(\hat{\sigma}^2 - \sigma^2)) = 2\operatorname{tr}(\Omega_E^2) / N^2$ (reducing identically to $2\sigma^4 / N$ when $\Omega_E = \sigma^2 I_N$), giving:
   $$\hat{\mathcal{V}}_{\sigma^2} = \iota_{\sigma^2} \frac{\operatorname{tr}(\Omega_E^2)}{2 N^2} (e_1 e_1^\top) \otimes \left(M_{\hat{\beta}} \mathbf{1}_N \mathbf{1}_N^\top M_{\hat{\beta}}^\top\right).$$

The total finite-sample covariance matrix of $\operatorname{vec}(\hat{\Lambda})$ is $\widehat{\operatorname{Cov}}(\operatorname{vec}(\hat{\Lambda})) = \frac{1}{T}\hat{\mathcal{V}}_\Lambda = \frac{1}{T}(\hat{\mathcal{V}}_{\text{VAR}} + \hat{\mathcal{V}}_{E,X} + \hat{\mathcal{V}}_\beta + \hat{\mathcal{V}}_\Sigma + \hat{\mathcal{V}}_{\sigma^2})$.

**Wald test statistics** (evaluated via symmetric diagonal equilibration $C = D^{-1}\hat{\mathcal{V}}_\Lambda D^{-1}$ with $D_{ii} = \sqrt{(\hat{\mathcal{V}}_\Lambda)_{ii}}$ and Cholesky forward-solve $\|L_C^{-1} D^{-1} \operatorname{vec}(\hat{\Lambda})\|_2^2$, reducing $\kappa(\hat{\mathcal{V}}_\Lambda)$ from $\sim 10^{16}$ to $O(1)$):
- Joint significance of all prices of risk ($H_0: \Lambda = 0$, $\text{df} = K(K+1)$):
  $$W_\Lambda = T \, \operatorname{vec}(\hat{\Lambda})^\top \hat{\mathcal{V}}_\Lambda^{-1} \operatorname{vec}(\hat{\Lambda}) \xrightarrow{d} \chi^2_{K(K+1)}.$$
- Constant price of risk ($H_0: \lambda_0 = 0$, $\text{df} = K$): $W_{\lambda_0} = T \, \hat{\lambda}_0^\top (\hat{\mathcal{V}}_{\Lambda, 00})^{-1} \hat{\lambda}_0 \xrightarrow{d} \chi^2_K$.
- Time-varying price of risk ($H_0: \lambda_1 = 0$, $\text{df} = K^2$): $W_{\lambda_1} = T \, \operatorname{vec}(\hat{\lambda}_1)^\top (\hat{\mathcal{V}}_{\Lambda, 11})^{-1} \operatorname{vec}(\hat{\lambda}_1) \xrightarrow{d} \chi^2_{K^2}$.

---

## 3. Joslin, Singleton & Zhu (2011) Canonical Gaussian ATSM

### 3.1 Canonical Latent $\mathbb{Q}$-Representation (JSZ 2011, Proposition 1 & Theorem 1)

Consider a $K$-factor Gaussian ATSM (default $K = 3$) observed over $M > K$ zero-coupon maturities $\{m_1 < \dots < m_M\}$ in periods (e.g., $M = 10$ maturities $\{12, 24, \dots, 120\}$ months). Let $W \in \mathbb{R}^{K \times M}$ be the PCA weight matrix ($W W^\top = I_K$) defining the $K$ observable yield portfolios $\mathcal{P}_t = W Y_t \in \mathbb{R}^K$.

Under JSZ (2011) Theorem 1, every non-degenerate $K$-factor Gaussian ATSM with distinct real $\mathbb{Q}$-eigenvalues $\lambda^{\mathbb{Q}} = (\lambda_1^{\mathbb{Q}}, \dots, \lambda_K^{\mathbb{Q}})^\top$ ($1 > \lambda_1^{\mathbb{Q}} > \lambda_2^{\mathbb{Q}} > \dots > \lambda_K^{\mathbb{Q}} > 0$) is observationally equivalent to a unique canonical latent state $X_t \in \mathbb{R}^K$ satisfying:
$$X_{t+1} = K_{0X}^{\mathbb{Q}} + K_{1X}^{\mathbb{Q}} X_t + \Sigma_X \varepsilon_{t+1}^{\mathbb{Q}}, \qquad \varepsilon_{t+1}^{\mathbb{Q}} \sim \mathcal{N}(0, I_K),$$
$$K_{0X}^{\mathbb{Q}} = \begin{bmatrix} k_\infty^{\mathbb{Q}} \\ 0 \\ \vdots \\ 0 \end{bmatrix} \in \mathbb{R}^K, \qquad K_{1X}^{\mathbb{Q}} = \operatorname{diag}(\lambda_1^{\mathbb{Q}}, \dots, \lambda_K^{\mathbb{Q}}) \in \mathbb{R}^{K \times K},$$
with one-period log short rate:
$$r_t = \rho_{0X} + \rho_{1X}^\top X_t, \qquad \rho_{0X} = 0, \qquad \rho_{1X} = \mathbf{1}_K.$$
When $\lambda_1^{\mathbb{Q}} < 1$, the long-run risk-neutral short-rate mean is $r_\infty^{\mathbb{Q}} = k_\infty^{\mathbb{Q}} / (1 - \lambda_1^{\mathbb{Q}})$; keeping $k_\infty^{\mathbb{Q}}$ as the canonical parameter avoids any singularity as $\lambda_1^{\mathbb{Q}} \to 1^-$.

### 3.2 Exact Riccati Bond-Pricing Recursions and Rotation to $\mathcal{P}_t$

In latent space $X_t$, log bond prices $p_t^{(n)} = A_{X,n} + B_{X,n}^\top X_t$ satisfy the exact discrete-time Riccati recursion initialized at $A_{X,0} = 0$, $B_{X,0} = \mathbf{0}_K$:
$$B_{X,n} = (K_{1X}^{\mathbb{Q}})^\top B_{X,n-1} - \rho_{1X},$$
$$A_{X,n} = A_{X,n-1} + B_{X,n-1}^\top K_{0X}^{\mathbb{Q}} + \frac{1}{2} B_{X,n-1}^\top \Omega_X B_{X,n-1} - \rho_{0X}, \qquad n = 1, \dots, N_{\max},$$
where $\Omega_X = \Sigma_X \Sigma_X^\top \in \mathbb{S}_{++}^K$.

For diagonal $K_{1X}^{\mathbb{Q}} = \operatorname{diag}(\lambda_1^{\mathbb{Q}}, \dots, \lambda_K^{\mathbb{Q}})$ and $\rho_{1X} = \mathbf{1}_K$, the loading $B_{X,n}$ also satisfies the exact geometric-series closed form:
$$(B_{X,n})_k = -\frac{1 - (\lambda_k^{\mathbb{Q}})^n}{1 - \lambda_k^{\mathbb{Q}}} \quad (\lambda_k^{\mathbb{Q}} \ne 1), \qquad (B_{X,n})_k = -n \quad (\lambda_k^{\mathbb{Q}} = 1).$$

Annualized yield loadings are $a_{X,n} = -\frac{1}{n\Delta t} A_{X,n}$ and $b_{X,n} = -\frac{1}{n\Delta t} B_{X,n} \in \mathbb{R}^K$. Stack across the $M$ observed maturities $\{m_1, \dots, m_M\}$:
$$a_X = \begin{bmatrix} a_{X,m_1} \\ \vdots \\ a_{X,m_M} \end{bmatrix} \in \mathbb{R}^M, \qquad B_X = \begin{bmatrix} b_{X,m_1}^\top \\ \vdots \\ b_{X,m_M}^\top \end{bmatrix} \in \mathbb{R}^{M \times K}.$$

Because the portfolios $\mathcal{P}_t = W Y_t$ are assumed priced without measurement error, $\mathcal{P}_t = A_W + B_W X_t$ where:
$$A_W = W a_X \in \mathbb{R}^K, \qquad B_W = W B_X \in \mathbb{R}^{K \times K}.$$
Notice a crucial algebraic decoupling: **$B_X$ and $B_W$ depend ONLY on $\lambda^{\mathbb{Q}}$** (not on $k_\infty^{\mathbb{Q}}$ or $\Omega_{\mathcal{P}}$!). Given the observable-portfolio innovation covariance $\Omega_{\mathcal{P}} = \Sigma_{\mathcal{P}} \Sigma_{\mathcal{P}}^\top \in \mathbb{S}_{++}^K$, whenever $\det(B_W) \ne 0$:
$$\Omega_X = B_W^{-1} \Omega_{\mathcal{P}} (B_W^{-1})^\top.$$
This lets us evaluate $B_{X,n}$ and $B_W$ first, invert $B_W$, compute $\Omega_X$, and then compute $A_{X,n}$ and $A_W$ in a single forward pass with zero circularity!

Rotating back to observable portfolios $\mathcal{P}_t$ ($X_t = B_W^{-1}(\mathcal{P}_t - A_W)$):
- **Yield loadings for any maturity $n \in \{1, \dots, N_{\max}\}$:**
  $$b_{\mathcal{P}, n} = (B_W^{-1})^\top b_{X, n} \in \mathbb{R}^K, \qquad a_{\mathcal{P}, n} = a_{X, n} - b_{\mathcal{P}, n}^\top A_W \in \mathbb{R},$$
  $$y_t^{(n)} = a_{\mathcal{P}, n} + b_{\mathcal{P}, n}^\top \mathcal{P}_t.$$
- **Stacked observed-maturity loadings:**
  $$B_{\mathcal{P}} = B_X B_W^{-1} \in \mathbb{R}^{M \times K}, \qquad a_{\mathcal{P}} = (I_M - B_{\mathcal{P}} W) a_X \in \mathbb{R}^M.$$
  Verify $W B_{\mathcal{P}} = W B_X B_W^{-1} = I_K$ and $W a_{\mathcal{P}} = (W - I_K W) a_X = \mathbf{0}_K$, so $W(a_{\mathcal{P}} + B_{\mathcal{P}} \mathcal{P}_t) = \mathcal{P}_t$ holds identically.
- **Portfolio $\mathbb{Q}$-dynamics and short-rate equation:**
  $$K_{1\mathcal{P}}^{\mathbb{Q}} = B_W K_{1X}^{\mathbb{Q}} B_W^{-1}, \qquad K_{0\mathcal{P}}^{\mathbb{Q}} = B_W K_{0X}^{\mathbb{Q}} + (I_K - K_{1\mathcal{P}}^{\mathbb{Q}}) A_W,$$
  $$\rho_{1\mathcal{P}} = (B_W^{-1})^\top \mathbf{1}_K, \qquad \rho_{0\mathcal{P}} = -\rho_{1\mathcal{P}}^\top A_W, \qquad r_t = \rho_{0\mathcal{P}} + \rho_{1\mathcal{P}}^\top \mathcal{P}_t.$$

### 3.3 Exact Likelihood Factorization and Concentration (JSZ 2011, Proposition 2)

Under $\mathbb{P}$, the observable portfolios follow a Gaussian VAR(1):
$$\mathcal{P}_t = K_{0\mathcal{P}}^{\mathbb{P}} + K_{1\mathcal{P}}^{\mathbb{P}} \mathcal{P}_{t-1} + u_t, \qquad u_t \sim \mathcal{N}(0, \Omega_{\mathcal{P}}).$$
Yields not spanned by $W$ carry i.i.d. measurement errors $e_t^\perp \sim \mathcal{N}(0, \sigma_e^2 I_{M-K})$ in the $(M-K)$-dimensional orthogonal complement $W_\perp$ ($W_\perp W^\top = 0, W_\perp W_\perp^\top = I_{M-K}$). Because $W(Y_t - a_{\mathcal{P}} - B_{\mathcal{P}}\mathcal{P}_t) = 0$ and $[W; W_\perp] \in O(M)$ is orthogonal (unit Jacobian), $\|e_t^\perp\|_2^2 = \|Y_t - a_{\mathcal{P}} - B_{\mathcal{P}}\mathcal{P}_t\|_2^2$.

The exact conditional log-likelihood of $\{Y_1, \dots, Y_T\}$ given $Y_0$ factors cleanly:
$$\mathcal{L}(\Theta) = \mathcal{L}_{\mathbb{P}}(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}}, \Omega_{\mathcal{P}}) + \mathcal{L}_{\mathbb{Q}}(\lambda^{\mathbb{Q}}, k_\infty^{\mathbb{Q}}, \Omega_{\mathcal{P}}, \sigma_e^2),$$
where:
$$\mathcal{L}_{\mathbb{P}} = -\frac{T K}{2}\ln(2\pi) - \frac{T}{2}\ln|\Omega_{\mathcal{P}}| - \frac{1}{2}\sum_{t=1}^{T} u_t^\top \Omega_{\mathcal{P}}^{-1} u_t,$$
$$\mathcal{L}_{\mathbb{Q}} = -\frac{T d_e}{2}\ln(2\pi) - \frac{T d_e}{2}\ln(\sigma_e^2) - \frac{1}{2\sigma_e^2}\sum_{t=1}^{T} \|Y_t - a_{\mathcal{P}} - B_{\mathcal{P}} \mathcal{P}_t\|_2^2.$$
Here $d_e = M - K$ is the exact orthogonal-complement dimension (`JszLikelihoodConvention::ExactOrthogonalComplement`, JSZ 2011 Eq. (18)); the alternative convention $d_e = M$ (`JszLikelihoodConvention::FullCrossSection`) is also supported for cross-package comparison.

#### Exact Analytical Concentration

1. **$(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}})$:** Enter ONLY $\mathcal{L}_{\mathbb{P}}$. For every $\Omega_{\mathcal{P}} \succ 0$, the exact conditional MLE is the closed-form OLS VAR(1) estimate $(\hat{K}_{0\mathcal{P}}^{\text{OLS}}, \hat{K}_{1\mathcal{P}}^{\text{OLS}})$ with residual matrix $\hat{U} \in \mathbb{R}^{K \times T}$ and sample covariance $\hat{S}_{\mathcal{P}} = \frac{1}{T}\hat{U}\hat{U}^\top$. Substituting into $\mathcal{L}_{\mathbb{P}}$ gives:
   $$\mathcal{L}_{\mathbb{P}}^{\text{conc}}(\Omega_{\mathcal{P}}) = -\frac{TK}{2}\ln(2\pi) - \frac{T}{2}\ln|\Omega_{\mathcal{P}}| - \frac{T}{2}\operatorname{tr}\!\left(\Omega_{\mathcal{P}}^{-1} \hat{S}_{\mathcal{P}}\right).$$
2. **$\sigma_e^2$:** Enters ONLY $\mathcal{L}_{\mathbb{Q}}$. Maximizing over $\sigma_e^2 > 0$ gives:
   $$\hat{\sigma}_e^2(\lambda^{\mathbb{Q}}, k_\infty^{\mathbb{Q}}, \Omega_{\mathcal{P}}) = \frac{\text{SSR}(\lambda^{\mathbb{Q}}, k_\infty^{\mathbb{Q}}, \Omega_{\mathcal{P}})}{T d_e}, \qquad \text{SSR} = \sum_{t=1}^{T} \|Y_t - a_{\mathcal{P}} - B_{\mathcal{P}}\mathcal{P}_t\|_2^2,$$
   and concentrated $\mathbb{Q}$-likelihood:
   $$\mathcal{L}_{\mathbb{Q}}^{\text{conc}} = -\frac{T d_e}{2}\left[\ln(2\pi) + 1 + \ln \hat{\sigma}_e^2\right].$$
3. **$k_\infty^{\mathbb{Q}}$:** Enters $A_{X,n}$ linearly! Decompose $A_{X,n} = k_\infty^{\mathbb{Q}} c_{1,n} + c_{0,n}$ where:
   $$c_{1,n} = \sum_{j=0}^{n-1} (B_{X,j})_1, \qquad c_{0,n} = \frac{1}{2}\sum_{j=0}^{n-1} B_{X,j}^\top \Omega_X B_{X,j}.$$
   Let $\tilde{c}_{1,i} = -\frac{1}{m_i\Delta t} c_{1,m_i}$, $\tilde{c}_{0,i} = -\frac{1}{m_i\Delta t} c_{0,m_i}$, $g_1 = (I_M - B_{\mathcal{P}} W)\tilde{c}_1 \in \mathbb{R}^M$, and $g_0 = (I_M - B_{\mathcal{P}} W)\tilde{c}_0 \in \mathbb{R}^M$. Then $a_{\mathcal{P}} = k_\infty^{\mathbb{Q}} g_1 + g_0$, and minimizing $\text{SSR}$ over $k_\infty^{\mathbb{Q}}$ yields the closed-form solution:
   $$\hat{k}_\infty^{\mathbb{Q}}(\lambda^{\mathbb{Q}}, \Omega_{\mathcal{P}}) = \frac{g_1^\top (\bar{Y}_+ - B_{\mathcal{P}} \bar{\mathcal{P}}_+ - g_0)}{\|g_1\|_2^2},$$
   where $\bar{Y}_+ = \frac{1}{T}\sum_{t=1}^T Y_t$ and $\bar{\mathcal{P}}_+ = \frac{1}{T}\sum_{t=1}^T \mathcal{P}_t$.

### 3.4 Two-Stage BFGS MLE, Reparameterization, and Analytical Gradients

- **Unconstrained smooth parameter mapping** $\theta = (\eta_1, \dots, \eta_K, u_1, \dots, u_{K(K+1)/2}) \in \mathbb{R}^{K + K(K+1)/2}$ (9 unconstrained parameters for $K = 3$ when $k_\infty^{\mathbb{Q}}$ is concentrated, or 10 when $k_\infty^{\mathbb{Q}}$ is jointly optimized):
  - **Ordered distinct eigenvalues $0 < \lambda_K^{\mathbb{Q}} < \dots < \lambda_1^{\mathbb{Q}} < 1$** via stick-breaking logistic transform with minimum gap margin $\epsilon_\lambda > 0$:
    $$\lambda_1^{\mathbb{Q}} = (1 - \epsilon_\lambda)\,\sigma(\eta_1), \qquad \lambda_k^{\mathbb{Q}} = (\lambda_{k-1}^{\mathbb{Q}} - \epsilon_\lambda)\,\sigma(\eta_k) \quad (k = 2, \dots, K), \qquad \sigma(\eta) = \frac{1}{1 + e^{-\eta}}.$$
  - **Symmetric positive-definite $\Omega_{\mathcal{P}} = L_{\mathcal{P}} L_{\mathcal{P}}^\top$:** lower-triangular Cholesky factor $L_{\mathcal{P}}$ with strictly positive diagonal $(L_{\mathcal{P}})_{ii} = \exp(u_{ii})$ and unconstrained off-diagonal entries $(L_{\mathcal{P}})_{ij} = u_{ij}$ ($i > j$).
- **Stage A (3-D Warm Start):** Fix $\Omega_{\mathcal{P}} = \hat{S}_{\mathcal{P}}$ and concentrate $k_\infty^{\mathbb{Q}}, \sigma_e^2$; maximize $\mathcal{L}_{\mathbb{Q}}^{\text{conc}}(\lambda^{\mathbb{Q}})$ over $\eta \in \mathbb{R}^K$ via BFGS from a deterministic multi-start grid (parallelized with `std::thread::scope`).
- **Stage B (Joint MLE via BFGS):** Starting from Stage A's optimum $(\hat{\lambda}^{\mathbb{Q},(0)}, \hat{k}_\infty^{\mathbb{Q},(0)}, \operatorname{chol}(\hat{S}_{\mathcal{P}}))$, minimize $f(\theta) = -\mathcal{L}^{\text{conc}}(\theta)$ via BFGS with strong Wolfe line search ($c_1 = 10^{-4}$, $c_2 = 0.9$):
  $$p_k = -H_k \nabla f(\theta_k), \qquad H_{k+1} = (I - \rho_k s_k y_k^\top) H_k (I - \rho_k y_k s_k^\top) + \rho_k s_k s_k^\top, \qquad \rho_k = \frac{1}{y_k^\top s_k},$$
  with Powell/skip curvature guard $y_k^\top s_k > 10^{-12} \|s_k\|_2 \|y_k\|_2$, convergence criteria $\|\nabla f(\theta_k)\|_\infty \le \varepsilon_g$ and $|f(\theta_{k+1}) - f(\theta_k)| / \max(1, |f(\theta_k)|) \le \varepsilon_f$.
- **Exact Riccati Sensitivities (Forward-Mode Gradient):**
  Differentiating the Riccati recursion with respect to $\lambda_j^{\mathbb{Q}}$:
  $$\frac{\partial (B_{X,n})_k}{\partial \lambda_j^{\mathbb{Q}}} = \delta_{kj}\left(\lambda_j^{\mathbb{Q}} \frac{\partial (B_{X,n-1})_j}{\partial \lambda_j^{\mathbb{Q}}} + (B_{X,n-1})_j\right), \qquad \frac{\partial B_{X,0}}{\partial \lambda_j^{\mathbb{Q}}} = 0,$$
  $$\frac{\partial B_W^{-1}}{\partial \lambda_j^{\mathbb{Q}}} = -B_W^{-1}\left(W \frac{\partial B_X}{\partial \lambda_j^{\mathbb{Q}}}\right)B_W^{-1},$$
  $$\frac{\partial \Omega_X}{\partial \lambda_j^{\mathbb{Q}}} = \frac{\partial B_W^{-1}}{\partial \lambda_j^{\mathbb{Q}}} \Omega_{\mathcal{P}} (B_W^{-1})^\top + B_W^{-1} \Omega_{\mathcal{P}} \left(\frac{\partial B_W^{-1}}{\partial \lambda_j^{\mathbb{Q}}}\right)^\top,$$
  $$\frac{\partial A_{X,n}}{\partial \lambda_j^{\mathbb{Q}}} = \frac{\partial A_{X,n-1}}{\partial \lambda_j^{\mathbb{Q}}} + \left(\frac{\partial B_{X,n-1}}{\partial \lambda_j^{\mathbb{Q}}}\right)^\top (K_{0X}^{\mathbb{Q}} + \Omega_X B_{X,n-1}) + \frac{1}{2} B_{X,n-1}^\top \frac{\partial \Omega_X}{\partial \lambda_j^{\mathbb{Q}}} B_{X,n-1}.$$
  And for $\Omega_{\mathcal{P}} = L_{\mathcal{P}} L_{\mathcal{P}}^\top$, $\frac{\partial \mathcal{L}_{\mathbb{P}}}{\partial L_{\mathcal{P}}} = -T (L_{\mathcal{P}}^{-\top} - \Omega_{\mathcal{P}}^{-1} \hat{S}_{\mathcal{P}} \Omega_{\mathcal{P}}^{-1} L_{\mathcal{P}})$ (lower-triangular projection), coupled with the linear derivative of $A_{X,n}$ in $\Omega_X = B_W^{-1} L_{\mathcal{P}} L_{\mathcal{P}}^\top B_W^{-\top}$. Analytical gradients are cross-checked against 4-point central differences to $< 10^{-8}$.
- **JSZ Term Premia and Risk Prices:**
  Market prices of risk in portfolio space are $\lambda_{0\mathcal{P}} = \hat{K}_{0\mathcal{P}}^{\mathbb{P}} - \hat{K}_{0\mathcal{P}}^{\mathbb{Q}}$ and $\lambda_{1\mathcal{P}} = \hat{K}_{1\mathcal{P}}^{\mathbb{P}} - \hat{K}_{1\mathcal{P}}^{\mathbb{Q}}$. Running the Riccati recursion under $(\hat{K}_{0\mathcal{P}}^{\mathbb{P}}, \hat{K}_{1\mathcal{P}}^{\mathbb{P}}, \hat{\Omega}_{\mathcal{P}}, \hat{\rho}_{0\mathcal{P}}, \hat{\rho}_{1\mathcal{P}})$ yields risk-neutral loadings $(a_{\mathcal{P},n}^{\text{RF}}, b_{\mathcal{P},n}^{\text{RF}})$, risk-neutral yields $y_t^{(n),\text{RF}}$, and term premia $TP_t^{(n)} = \hat{y}_t^{(n)} - y_t^{(n),\text{RF}}$ for all $n = 1, \dots, N_{\max}$.
- **Asymptotic Standard Errors:** Computed from the inverse observed Fisher information matrix $\hat{\mathcal{I}}(\hat{\Theta})^{-1} = [-\nabla^2 \mathcal{L}(\hat{\Theta})]^{-1}$ via central-difference Hessian of the full log-likelihood in structural coordinates.

---

## 4. Vasicek (1977) and Cox–Ingersoll–Ross (1985) Short-Rate Models

### 4.1 Vasicek (1977) One-Factor Gaussian Model

#### Continuous-Time Dynamics
Under $\mathbb{P}$ and $\mathbb{Q}$ (with constant market price of risk $\lambda \in \mathbb{R}$, or affine $\lambda(r_t) = \lambda_0 + \lambda_1 r_t$):
$$dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\,dW_t^{\mathbb{P}}, \qquad dr_t = \kappa^{\mathbb{Q}}(\theta^{\mathbb{Q}} - r_t)\,dt + \sigma\,dW_t^{\mathbb{Q}},$$
where $\kappa^{\mathbb{P}} > 0$, $\sigma > 0$. In the classic Vasicek (1977) constant-$\lambda$ specification:
$$\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}}, \qquad \theta^{\mathbb{Q}} = \theta^{\mathbb{P}} - \frac{\lambda \sigma}{\kappa^{\mathbb{P}}}.$$
In the extended essentially-affine specification ($\lambda(r_t) = \lambda_0 + \lambda_1 r_t$):
$$\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} + \lambda_1 \sigma, \qquad \theta^{\mathbb{Q}} = \frac{\kappa^{\mathbb{P}}\theta^{\mathbb{P}} - \lambda_0 \sigma}{\kappa^{\mathbb{Q}}}.$$

#### Exact Closed-Form Bond Pricing
For any time-to-maturity $\tau > 0$ (in years), $P(r_t, \tau) = \exp(A(\tau) - B(\tau) r_t)$ and $y(r_t, \tau) = -\frac{A(\tau)}{\tau} + \frac{B(\tau)}{\tau} r_t$, with:
$$B(\tau) = \frac{1 - e^{-\kappa^{\mathbb{Q}}\tau}}{\kappa^{\mathbb{Q}}}, \qquad A(\tau) = \left(\theta^{\mathbb{Q}} - \frac{\sigma^2}{2(\kappa^{\mathbb{Q}})^2}\right)\left(B(\tau) - \tau\right) - \frac{\sigma^2}{4\kappa^{\mathbb{Q}}} B(\tau)^2.$$

**Small-$\kappa^{\mathbb{Q}}\tau$ numerical stability:** When $|x| = |\kappa^{\mathbb{Q}}\tau| < 0.1$, direct subtraction in $B(\tau) - \tau$ suffers catastrophic cancellation. We switch to exact 12-term analytical Maclaurin series (accurate to $< 10^{-15}$ across the branch boundary, including the Ho–Lee limit $\kappa^{\mathbb{Q}} = 0$):
$$B(\tau) = \tau \sum_{m=0}^{11} \frac{(-x)^m}{(m+1)!},$$
$$A(\tau) = -(\kappa^{\mathbb{Q}}\theta^{\mathbb{Q}})\tau^2 \sum_{m=0}^{11} \frac{(-x)^m}{(m+2)!} + \sigma^2 \tau^3 \sum_{m=0}^{11} \frac{(-x)^m (2^{m+1} - 1)}{(m+3)!}.$$
For $|x| \ge 0.1$, we compute $1 - e^{-x} = -\operatorname{expm1}(-x)$ to preserve full IEEE-754 precision.

#### Exact Discrete Transition and Linear-Gaussian Kalman Filter MLE
Under $\mathbb{P}$ over step $\Delta t$:
$$r_t = c + F r_{t-1} + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, Q),$$
$$F = e^{-\kappa^{\mathbb{P}}\Delta t}, \qquad c = \theta^{\mathbb{P}}(1 - F), \qquad Q = \frac{\sigma^2}{2\kappa^{\mathbb{P}}}(1 - F^2),$$
with exact stationary initial prior $\hat{r}_{0|0} = \theta^{\mathbb{P}}$, $P_{0|0} = \frac{\sigma^2}{2\kappa^{\mathbb{P}}}$.

For $M$ observed yields at maturities $\tau_1, \dots, \tau_M$, the measurement equation is:
$$y_t = d + H r_t + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0, R), \qquad d_i = -\frac{A(\tau_i)}{\tau_i},\quad H_i = \frac{B(\tau_i)}{\tau_i},$$
with diagonal measurement covariance $R = \operatorname{diag}(\sigma_{e,1}^2, \dots, \sigma_{e,M}^2)$ (homoskedastic $\sigma_{e,i} = \sigma_e$ or maturity-specific heteroskedastic).

At each date $t = 1, \dots, T$:
1. **Prediction:** $\hat{r}_{t|t-1} = c + F \hat{r}_{t-1|t-1}$, $P_{t|t-1} = F^2 P_{t-1|t-1} + Q$.
2. **Innovation:** $\nu_t = y_t - d - H \hat{r}_{t|t-1} \in \mathbb{R}^M$, $S_t = P_{t|t-1} H H^\top + R \in \mathbb{S}_{++}^M$.
3. **Exact cancellation-free $O(M)$ orthogonalized GLS Sherman–Morrison & Matrix Determinant Lemma:**
   Let $w_i = H_i / R_{ii}$, $h_2 = \sum_{i=1}^M H_i w_i > 0$, $\hat{r}_t^{\text{GLS}} = \frac{1}{h_2} w^\top (y_t - d)$, and $e_{\perp, t} = (y_t - d) - H \hat{r}_t^{\text{GLS}}$ (so $w^\top e_{\perp, t} = 0$). With $\alpha_t = 1 + P_{t|t-1} h_2 > 1$:
   $$\ln |S_t| = \sum_{i=1}^M \ln R_{ii} + \ln \alpha_t,$$
   $$\nu_t^\top S_t^{-1} \nu_t = \sum_{i=1}^M \frac{e_{\perp, t, i}^2}{R_{ii}} + \frac{h_2 (\hat{r}_t^{\text{GLS}} - \hat{r}_{t|t-1})^2}{\alpha_t},$$
   which is a sum of strictly non-negative squares with zero subtraction cancellation even as $\sigma_e \to 0^+$.
4. **Cancellation-free Kalman gain and variance update** (algebraically identical to Joseph form):
   $$\hat{r}_{t|t} = \hat{r}_{t|t-1} + \frac{P_{t|t-1} h_2}{\alpha_t}\left(\hat{r}_t^{\text{GLS}} - \hat{r}_{t|t-1}\right), \qquad P_{t|t} = \frac{P_{t|t-1}}{\alpha_t}.$$
5. **Exact log-likelihood:**
   $$\mathcal{L}_{\text{Vasicek}}(\Theta) = -\frac{1}{2}\sum_{t=1}^{T}\left(M\ln(2\pi) + \ln |S_t| + \nu_t^\top S_t^{-1} \nu_t\right).$$
6. **Rauch–Tung–Striebel (RTS) Smoother** ($t = T-1, \dots, 1$):
   $$J_t = \frac{F P_{t|t}}{P_{t+1|t}}, \qquad \hat{r}_{t|T} = \hat{r}_{t|t} + J_t(\hat{r}_{t+1|T} - \hat{r}_{t+1|t}), \qquad P_{t|T} = P_{t|t} + J_t^2(P_{t+1|T} - P_{t+1|t}).$$
7. **Vasicek Term Premia:** Evaluate risk-neutral yields $y^{\text{RF}}(\hat{r}_{t|T}, \tau)$ with $(\kappa^{\mathbb{P}}, \theta^{\mathbb{P}}, \sigma)$ ($\lambda = 0$) and set $TP_t(\tau) = y(\hat{r}_{t|T}, \tau) - y^{\text{RF}}(\hat{r}_{t|T}, \tau)$.

---

### 4.2 Cox, Ingersoll & Ross (1985) Square-Root Short-Rate Model

#### Continuous-Time Dynamics and Feller Condition
Under $\mathbb{P}$:
$$dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t^{\mathbb{P}}, \qquad \kappa^{\mathbb{P}} > 0,\; \theta^{\mathbb{P}} > 0,\; \sigma > 0.$$
The Feller boundary condition ensuring $P(r_t > 0\;\forall t) = 1$ is:
$$\phi_{\text{Feller}} = \frac{2 \kappa^{\mathbb{P}} \theta^{\mathbb{P}}}{\sigma^2} \ge 1.$$
With market price of risk $\Lambda(r_t) = \frac{\lambda}{\sigma}\sqrt{r_t}$ (CIR 1985, Eq. (22)), the risk-neutral dynamics are:
$$dr_t = \kappa^{\mathbb{Q}}(\theta^{\mathbb{Q}} - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t^{\mathbb{Q}}, \qquad \kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} + \lambda, \qquad \kappa^{\mathbb{Q}}\theta^{\mathbb{Q}} = \kappa^{\mathbb{P}}\theta^{\mathbb{P}}.$$
Note that $\kappa^{\mathbb{Q}}\theta^{\mathbb{Q}} = \kappa^{\mathbb{P}}\theta^{\mathbb{P}} > 0$ is invariant to $\lambda$, and $\gamma = \sqrt{(\kappa^{\mathbb{Q}})^2 + 2\sigma^2} > |\kappa^{\mathbb{Q}}|$ is strictly positive even if $\kappa^{\mathbb{Q}} \le 0$.

#### Exact Closed-Form Bond Pricing (Overflow-Free Log Form)
For any $\tau > 0$, $P(r_t, \tau) = \exp(A(\tau) - B(\tau) r_t)$ with $\gamma = \sqrt{(\kappa^{\mathbb{Q}})^2 + 2\sigma^2}$:
$$B(\tau) = \frac{2\left(1 - e^{-\gamma\tau}\right)}{(\gamma + \kappa^{\mathbb{Q}}) + (\gamma - \kappa^{\mathbb{Q}}) e^{-\gamma\tau}},$$
$$A(\tau) = \frac{2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}}{\sigma^2}\left[\frac{(\kappa^{\mathbb{Q}} - \gamma)\tau}{2} + \ln(2\gamma) - \ln\!\left((\gamma + \kappa^{\mathbb{Q}}) + (\gamma - \kappa^{\mathbb{Q}}) e^{-\gamma\tau}\right)\right].$$
Because $\gamma > |\kappa^{\mathbb{Q}}|$, using the rationalized identity $(\gamma + \kappa^{\mathbb{Q}})(\gamma - \kappa^{\mathbb{Q}}) = 2\sigma^2$ computes both strictly positive factors without cancellation even for arbitrarily large negative or positive $\kappa^{\mathbb{Q}}$, and $e^{-\gamma\tau} \in (0, 1]$ never overflows for arbitrarily large $\gamma\tau$. For $\gamma\tau < 0.05$, $A(\tau) = -\kappa^{\mathbb{P}}\theta^{\mathbb{P}}\int_0^\tau B(s)\,ds$ is evaluated via 5-point Gauss–Legendre quadrature to eliminate $O(\tau)$ log cancellation. Using $1 - e^{-\gamma\tau} = -\operatorname{expm1}(-\gamma\tau)$ preserves precision as $\tau \to 0^+$. The asymptotic infinite-maturity yield is $y(\infty) = \frac{2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}}{\gamma + \kappa^{\mathbb{Q}}}$.

#### Exact Transition Density and Quasi-Maximum Likelihood Kalman Filter (Duan & Simonato, 1999)
Under $\mathbb{P}$, the exact conditional distribution of $2 c_{\Delta} r_{t+\Delta t} \mid r_t$ is non-central chi-square $\chi'^2_{\nu}(\xi_t)$ where:
$$c_{\Delta} = \frac{2\kappa^{\mathbb{P}}}{\sigma^2(1 - e^{-\kappa^{\mathbb{P}}\Delta t})}, \qquad \nu = \frac{4\kappa^{\mathbb{P}}\theta^{\mathbb{P}}}{\sigma^2}, \qquad \xi_t = 2 c_{\Delta} r_t e^{-\kappa^{\mathbb{P}}\Delta t}.$$
The exact log transition density (used for single-rate exact MLE and parity checks) is:
$$\ln f(r_{t+\Delta t} \mid r_t) = \ln c_{\Delta} - u_t - v_t + \frac{q}{2}\ln\!\left(\frac{v_t}{u_t}\right) + \ln I_q\!\left(2\sqrt{u_t v_t}\right),$$
where $q = \frac{\nu}{2} - 1$, $u_t = c_{\Delta} r_t e^{-\kappa^{\mathbb{P}}\Delta t}$, $v_t = c_{\Delta} r_{t+\Delta t}$, and $\ln I_q(z) = z + \ln(e^{-z} I_q(z))$ is evaluated via scaled power series (small $z$) and Hankel/Debye asymptotic expansion (large $z$) without overflow.

Its exact conditional mean and variance are affine in $r_t$:
$$\mathbb{E}^{\mathbb{P}}[r_{t+\Delta t} \mid r_t] = c + F r_t, \qquad F = e^{-\kappa^{\mathbb{P}}\Delta t},\quad c = \theta^{\mathbb{P}}(1 - F),$$
$$\operatorname{Var}^{\mathbb{P}}(r_{t+\Delta t} \mid r_t) = q_0 + q_1 r_t, \qquad q_0 = \theta^{\mathbb{P}}\frac{\sigma^2}{2\kappa^{\mathbb{P}}}(1 - F)^2,\quad q_1 = \frac{\sigma^2}{\kappa^{\mathbb{P}}}(F - F^2).$$
The stationary Gamma distribution has mean $\theta^{\mathbb{P}}$ and variance $\frac{\theta^{\mathbb{P}}\sigma^2}{2\kappa^{\mathbb{P}}}$.

For a multi-maturity yield panel $y_t \in \mathbb{R}^M$, the Duan & Simonato (1999) QML Kalman filter matches these exact conditional first and second moments:
- **State prediction:** $\hat{r}_{t|t-1} = c + F \hat{r}_{t-1|t-1}$, $Q_t = q_0 + q_1 \max(\hat{r}_{t-1|t-1}, \epsilon_r)$, $P_{t|t-1} = F^2 P_{t-1|t-1} + Q_t$.
- **Measurement update:** Identical $O(M)$ Sherman–Morrison innovation, log-determinant, Kalman gain, and Joseph covariance update using CIR loadings $d_i = -A(\tau_i)/\tau_i$, $H_i = B(\tau_i)/\tau_i$, with positivity projection $\hat{r}_{t|t} \leftarrow \max(\hat{r}_{t|t}, \epsilon_r)$ ($\epsilon_r = 10^{-8}$) per Duan & Simonato (1999) to preserve non-negative state variance.
- **Unconstrained BFGS MLE:** Parameterize $\kappa^{\mathbb{P}} = e^{\phi_1}$, $\theta^{\mathbb{P}} = e^{\phi_2}$, $\sigma = e^{\phi_3}$ (or enforce Feller via $\sigma = \sqrt{2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}} \cdot \operatorname{sigmoid}(\phi_3)$ when `enforce_feller = true`), $\lambda = \phi_4$, and $\sigma_{e,i} = e^{\psi_i}$.

---

## 5. Numerical Linear Algebra, Edge Cases, and Complexity

### 5.1 Zero-Dependency Linear Algebra Primitives (`termstruct_core::linalg`)

All matrix routines operate on contiguous row-major `Vec<f64>` buffers (`Matrix { rows, cols, data }`) with zero external dependencies and zero `unwrap()`/`expect()` calls:

- **Cholesky Factorization ($A = L L^\top$):** Unblocked left-looking Cholesky with explicit symmetry verification and strict pivot check $d_{ii} > \varepsilon_{\text{chol}} \|A\|_\infty$, returning `TermstructError::NotPositiveDefinite` otherwise.
- **LU Factorization with Partial Pivoting ($P A = L U$):** Scaled partial pivoting with singular-pivot detection ($|u_{ii}| \le \varepsilon_{\text{sing}} \|A\|_\infty \implies$ `TermstructError::SingularMatrix`). Used for $B_W^{-1}$ and general square solves.
- **Householder QR Factorization ($A = Q R$):** Numerically stable orthogonal reflections for all OLS regressions (ACM Steps 1–3, JSZ $\mathbb{P}$-VAR), avoiding condition-number squaring of $X^\top X$.
- **Symmetric Eigendecomposition ($A = Q \Lambda Q^\top$):** Cyclic Jacobi algorithm (with threshold sweeps and exact Givens rotations) producing orthogonality $\|Q^\top Q - I\|_F < 10^{-14}$ and eigenvalue accuracy $< 10^{-14}\|A\|_F$ for symmetric PCA covariance matrices ($M \le 120$) and Hessian diagnostics.
- **Compensated Arithmetic:** Kahan–Babuška–Neumaier summation (`KahanSum`) and Welford online mean/variance (`WelfordStats`) for PCA centering, log-likelihood accumulation, and long-horizon Monte Carlo / bootstrap verification.
- **Multi-Core Parallelism:** `std::thread::scope` for multi-start JSZ/Vasicek/CIR BFGS optimization and optional residual bootstrap standard errors.

### 5.2 Edge Cases and Failure Modes

| Condition | Detection | Handling |
|---|---|---|
| Rank-deficient regressors in ACM Steps 1–3 | QR diagonal $|R_{kk}| \le \varepsilon \|R\|_\infty$ | Return `TermstructError::SingularMatrix` |
| Fewer excess-return maturities than factors ($N < K$) | Input validation | Return `TermstructError::InvalidInput` |
| Non-positive-definite $\hat{\Sigma}$ or $\Omega_{\mathcal{P}}$ | Cholesky pivot $\le 0$ | Return `TermstructError::NotPositiveDefinite` |
| Explosive VAR or $\mathbb{Q}$-eigenvalues $\ge 1$ | Spectral check / stick-breaking transform | Report spectral radius; prevent divergence in JSZ via smooth reparameterization |
| Coincident JSZ eigenvalues ($\lambda_k^{\mathbb{Q}} \approx \lambda_{k+1}^{\mathbb{Q}}$) | Minimum gap $\epsilon_\lambda$ & $\det(B_W)$ check | Smooth barrier + `TermstructError::SingularMatrix` if $|\det(B_W)| < 10^{-14}$ |
| Small Vasicek mean reversion ($|\kappa^{\mathbb{Q}}\tau| < 0.1$) | Magnitude branch | Exact 12-term analytical Maclaurin series in `A(tau)` and `B(tau)` |
| Large CIR $\gamma\tau$ (e.g., $\tau = 30$ yr) | Always | Overflow-free negative-exponential log formulation |
| CIR Feller boundary violation ($2\kappa^{\mathbb{P}}\theta^{\mathbb{P}} < \sigma^2$) | Feller ratio diagnostic | Reported in `CirResult::feller_ratio`; optionally constrained via `enforce_feller` |
| Non-finite input (`NaN`, `±Inf`) or non-positive maturity | Upfront validation | Return `TermstructError::InvalidInput` / `InvalidMaturity` |

### 5.3 Algorithmic Complexity

Let $T$ be time-series transitions, $M$ observed maturities, $N$ excess-return maturities, $N_{\max}$ maximum output maturity (e.g., 120), $K$ pricing factors, and $I_{\text{BFGS}}$ optimizer iterations.

| Component | Time Complexity | Space Complexity |
|---|---|---|
| PCA covariance + Jacobi eigendecomposition | $O(T M^2 + M^3)$ | $O(M^2)$ |
| ACM Step 1 (VAR(1) + short rate QR) | $O(T K^2)$ | $O(T K)$ |
| ACM Step 2 (Excess return QR) | $O(T K^2 + T K N)$ | $O(T N + N K)$ |
| ACM Step 3 (Cross-sectional QR + $N_{\max}$ recursions) | $O(N K^2 + N_{\max} K^2)$ | $O(N_{\max} K)$ |
| ACM Analytical Asymptotic Covariance $\hat{\mathcal{V}}_\Lambda$ | $O(N K^4 + K^6)$ | $O(K^4 + N K^2)$ |
| JSZ Single Concentrated Log-Likelihood + Gradient Eval | $O(N_{\max} K^2 + T M K + M K^2 + K^3)$ | $O(N_{\max} K + M K)$ |
| JSZ Full BFGS MLE ($P = K + K(K+1)/2$ params) | $O(I_{\text{BFGS}} (N_{\max} K^2 + T M K + P^2))$ | $O(T M + P^2)$ |
| Vasicek / CIR Single Kalman Filter Pass (Sherman–Morrison) | $O(T M)$ | $O(T + M)$ |
| Vasicek / CIR BFGS MLE + Observed Fisher Hessian | $O((I_{\text{BFGS}} + P^2) T M)$ | $O(T + M + P^2)$ |

---

## 6. Academic References

1. **Adrian, T., Crump, R. K., & Moench, E. (2013).** Pricing the term structure with linear regressions. *Journal of Financial Economics*, 110(1), 110–138.
2. **Joslin, S., Singleton, K. J., & Zhu, H. (2011).** A new perspective on Gaussian dynamic term structure models. *The Review of Financial Studies*, 24(3), 926–970.
3. **Vasicek, O. (1977).** An equilibrium characterization of the term structure. *Journal of Financial Economics*, 5(2), 177–188.
4. **Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985).** A theory of the term structure of interest rates. *Econometrica*, 53(2), 385–407.
5. **Duffee, G. R. (2002).** Term premia and interest rate forecasts in affine models. *The Journal of Finance*, 57(1), 405–443.
6. **Chen, R.-R., & Scott, L. (1993).** Maximum likelihood estimation for a multifactor equilibrium model of the term structure of interest rates. *The Journal of Fixed Income*, 3(3), 14–31.
7. **Duan, J.-C., & Simonato, J.-G. (1999).** Estimating and testing exponential-affine term structure models by Kalman filter. *Review of Quantitative Finance and Accounting*, 13(2), 111–135.
8. **Geyer, A. L. J., & Pichler, S. (1999).** A state-space approach to estimate and test multifactor Cox–Ingersoll–Ross models of the term structure. *Journal of Financial Research*, 22(1), 107–130.
9. **Piazzesi, M. (2010).** Affine term structure models. In Y. Aït-Sahalia & L. P. Hansen (Eds.), *Handbook of Financial Econometrics: Tools and Techniques* (Vol. 1, pp. 691–766). North-Holland.
