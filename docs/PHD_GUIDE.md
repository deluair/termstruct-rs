# PhD Econometrics & Finance Guide to `termstruct-rs`

A rigorous methodological guide to estimating, diagnosing, simulating, and interpreting discrete-time and continuous-time affine term structure models (ATSMs) with `termstruct-rs`. All equations, API names, and empirical numbers match the live implementation in `crates/termstruct-core/` and the runnable script [`examples/phd_replication.rs`](../examples/phd_replication.rs).

---

## 1. Model Selection & Empirical Trade-offs

Choosing among the four implemented model families depends on whether the research question prioritizes cross-sectional yield fit, structural likelihood inference, latent short-rate interpretability, or runtime budget for Monte Carlo / bootstrap studies.

| Model | Factors ($K$) | Estimation Method | Primary Use Case | Cross-Sectional Fit (1961–2026) | Asymptotic Inference | Key Strength | Key Limitation |
|---|---:|---|---|---|---|---|---|
| **ACM (2013)** `termstruct_core::acm` | 5 (typical; any $K \le N$) | 3-step linear regression (Householder QR) | Policy term-premia decomposition, excess-return predictability, rapid large-scale bootstraps | **0.92 bps** RMSE | 5-block analytical $\hat{\mathcal{V}}_\Lambda$ (Homoskedastic, White/Heteroskedastic, Newey–West HAC, Clustered), residual bootstrap, permutation test | Closed-form, exact accounting identity, trivial parallel Monte Carlo (~2.3s for 3,200 fits) | Does not impose exact no-arbitrage pricing restrictions on observed yields simultaneously with VAR MLE |
| **JSZ (2011)** `termstruct_core::jsz` | 3 (typical; any $K < M$) | Two-stage concentrated BFGS MLE | Structural term-structure econometrics, likelihood-ratio tests, canonical $\mathbb{Q}$ eigenvalue analysis | **1.77 bps** RMSE | Observed Fisher information & Huber–White QMLE sandwich $H^{-1} J H^{-1}$ | Exact factorization $\mathcal{L} = \mathcal{L}_{\mathbb{P}} + \mathcal{L}_{\mathbb{Q}}$; $\mathbb{Q}$ parameters cleanly decoupled from $\mathbb{P}$ | Unconstrained BFGS can drift along flat likelihood valleys; requires multi-start checks |
| **Vasicek (1977)** `termstruct_core::vasicek` | 1 | Exact linear-Gaussian Kalman filter MLE + RTS smoother | Teaching, analytical benchmarks, short-rate filtering with exact negative-rate support | **36.95 bps** RMSE | Observed Fisher & Huber–White sandwich SEs | Exact closed-form $A(\tau), B(\tau)$ with 12-term Maclaurin branch as $\kappa^{\mathbb{Q}}\tau \to 0$; supports $\lambda_1$ extension | Single factor cannot fit curve twists/butterflies; allows unbounded negative rates |
| **CIR (1985)** `termstruct_core::cir` | 1 | Duan–Simonato (1999) QML Kalman filter MLE | Non-negative rate modeling, volatility-level dependence ($\sigma\sqrt{r_t}$), Feller-boundary studies | **37.60 bps** RMSE | Observed Fisher & Duan–Simonato QMLE sandwich SEs | Exact overflow-free log pricing, exact non-central $\chi'^2$ transition density, optional strict Feller enforcement | QML positivity truncation needed near the ZLB (`truncation_count = 15` on 1961–2026); 1-factor cross-sectional error |

**Rule of thumb for empirical papers:** Report **ACM-5** and **JSZ-3** side by side as robustness checks. On the balanced 1961–2026 NY Fed monthly panel (`786 × 10`), their 10-year term premia achieve a Pearson correlation of **`0.9960`** and end at **`+0.558%`** vs. **`+0.574%`**. Use **Vasicek-1** and **CIR-1** as pedagogical baselines, state-space filtering benchmarks, or analytical sensitivity checks on single-factor duration/convexity dynamics.

---

## 2. Exact Equations & Structural Decomposition

### 2.1 Common Notation, Bond Prices, and Excess Returns

On a regular discrete grid with step size $\Delta t$ years (e.g., $\Delta t = 1/12$ monthly, $\Delta t = 1/252$ daily), maturity $n$ periods corresponds to $\tau_n = n \Delta t$ years. Annualized continuously compounded zero-coupon yields $y_t^{(n)}$ (in **decimal**, e.g., `0.045` for `4.5%`) map to log bond prices and excess one-period log holding-period returns via:

$$p_t^{(n)} = -n \Delta t \, y_t^{(n)}, \qquad r_t = -p_t^{(1)} = \Delta t \, y_t^{(1)},$$

$$rx_{t+1}^{(n-1)} = p_{t+1}^{(n-1)} - p_t^{(n)} - r_t = p_{t+1}^{(n-1)} - p_t^{(n)} + p_t^{(1)}.$$

All models share the exact three-way yield decomposition exposed in `TermPremiaDecomposition`:

$$\hat{y}_t^{(n)} = \underbrace{y_t^{(n),\text{EH}}}_{\text{Expected avg. short rate}} + \underbrace{\left(y_t^{(n),\text{RF}} - y_t^{(n),\text{EH}}\right)}_{\text{Jensen's convexity} \;\le\; 0} + \underbrace{TP_t^{(n)}}_{\text{Term premium}},$$

so $\hat{y}_t^{(n)} = y_t^{(n),\text{RF}} + TP_t^{(n)}$ holds to machine precision (`6.939e-18` on `parity.csv` for both ACM-5 and JSZ-3).

### 2.2 Physical ($\mathbb{P}$) vs. Risk-Neutral ($\mathbb{Q}$) Dynamics & SDF

Under $\mathbb{P}$, pricing factors $X_t \in \mathbb{R}^K$ follow a Gaussian VAR(1), with affine one-period short rate and exponentially affine stochastic discount factor (SDF):

$$X_{t+1} = \mu + \Phi X_t + v_{t+1}, \qquad v_{t+1} \sim \mathcal{N}(0, \Sigma), \qquad r_t = \delta_0 + \delta_1^\top X_t + \epsilon_t^{(1)},$$

$$M_{t+1} = \exp\!\left(-r_t - \frac{1}{2}\lambda_t^\top \lambda_t - \lambda_t^\top \Sigma^{-1/2} v_{t+1}\right), \qquad \lambda_t = \Sigma^{-1/2}(\lambda_0 + \lambda_1 X_t).$$

Under $\mathbb{Q}$, the drift and persistence shift by the essentially affine market prices of risk (Duffee, 2002):

$$\mu^{\mathbb{Q}} = \mu - \lambda_0, \qquad \Phi^{\mathbb{Q}} = \Phi - \lambda_1.$$

### 2.3 Adrian, Crump & Moench (2013) Three-Step Estimator

1. **Step 1 (Time-series VAR & short rate):** Regress $X_{t+1}$ on $[1, X_t^\top]$ via Householder QR to obtain $(\hat{\mu}, \hat{\Phi})$, $\hat{V} = X_+ - \hat{\Psi}\tilde{X}_-$, and $\hat{\Sigma} = \frac{1}{T - d_1}\hat{V}\hat{V}^\top$. Separately regress $r_t$ on $[1, X_t^\top]$ for $(\hat{\delta}_0, \hat{\delta}_1)$.
2. **Step 2 (Time-series excess-return regressions):** Regress $rx_{t+1}^{(n_i - 1)}$ on $[1, \hat{v}_{t+1}^\top, X_t^\top]$ for $(\hat{a}, \hat{\beta}, \hat{c})$ and return pricing errors $\hat{E}$, with $\hat{\sigma}^2 = \operatorname{tr}(\hat{E}\hat{E}^\top)/[N(T - d_2)]$.
3. **Step 3 (Cross-sectional pricing projection):** With $M_{\hat{\beta}} = (\hat{\beta}\hat{\beta}^\top)^{-1}\hat{\beta}$ and convexity-adjusted intercept $\tilde{a} = \hat{a} + \frac{1}{2}(B^* \operatorname{vec}(\hat{\Sigma}) + \iota_{\sigma^2}\hat{\sigma}^2 \mathbf{1}_N)$:
   $$\hat{\lambda}_0 = M_{\hat{\beta}} \tilde{a}, \qquad \hat{\lambda}_1 = M_{\hat{\beta}} \hat{c}, \qquad \hat{\Lambda} = [\hat{\lambda}_0, \hat{\lambda}_1].$$
4. **Affine recursions ($n = 2 \dots N_{\max}$, initialized at $A_1 = -\hat{\delta}_0, B_1 = -\hat{\delta}_1$):**
   $$B_n = (\hat{\Phi} - \hat{\lambda}_1)^\top B_{n-1} - \hat{\delta}_1, \qquad A_n = A_{n-1} + B_{n-1}^\top(\hat{\mu} - \hat{\lambda}_0) + \frac{1}{2}\left(B_{n-1}^\top\hat{\Sigma}B_{n-1} + \iota_{\sigma^2}\hat{\sigma}^2\right) - \hat{\delta}_0.$$
   Setting $\lambda_0 = \lambda_1 = 0$ generates $(A_n^{\text{RF}}, B_n^{\text{RF}})$; omitting the convexity term yields $A_n^{\text{EH}}$.
5. **5-Block Analytical Asymptotic Covariance (ACM 2013, Theorem 1 & Appendix A):**
   $$\widehat{\operatorname{Cov}}(\operatorname{vec}(\hat{\Lambda})) = \frac{1}{T}\hat{\mathcal{V}}_\Lambda = \frac{1}{T}\left(\hat{\mathcal{V}}_{\text{VAR}} + \hat{\mathcal{V}}_{E,X} + \hat{\mathcal{V}}_\beta + \hat{\mathcal{V}}_\Sigma + \hat{\mathcal{V}}_{\sigma^2}\right).$$
   All four covariance modes (`Homoskedastic`, `Heteroskedastic`, `NeweyWest { lags }`, and `Clustered { cluster_size }`) are available via `AcmConfig::covariance_mode`. Wald statistics $W_\Lambda$ (`df = K(K+1)`), $W_{\lambda_0}$ (`df = K`), and $W_{\lambda_1}$ (`df = K^2`) use symmetric diagonal equilibration + Cholesky forward-solve to keep $\kappa(\hat{\mathcal{V}}_\Lambda) = O(1)$.

### 2.4 Joslin, Singleton & Zhu (2011) Canonical Gaussian ATSM

JSZ (2011) rotates any non-degenerate $K$-factor Gaussian ATSM with distinct real $\mathbb{Q}$-eigenvalues $1 > \lambda_1^{\mathbb{Q}} > \dots > \lambda_K^{\mathbb{Q}} > 0$ into a unique canonical latent state $X_t$ driven by $K_{0X}^{\mathbb{Q}} = [k_\infty^{\mathbb{Q}}, 0, \dots, 0]^\top$, $K_{1X}^{\mathbb{Q}} = \operatorname{diag}(\lambda_1^{\mathbb{Q}}, \dots, \lambda_K^{\mathbb{Q}})$, and $r_t = \mathbf{1}_K^\top X_t$. Rotating to observable PCA yield portfolios $\mathcal{P}_t = W Y_t$ ($W W^\top = I_K$):

$$B_{\mathcal{P}} = B_X B_W^{-1}, \qquad a_{\mathcal{P}} = (I_M - B_{\mathcal{P}} W) a_X, \qquad W B_{\mathcal{P}} = I_K, \qquad W a_{\mathcal{P}} = \mathbf{0}_K.$$

The conditional log-likelihood factors cleanly into physical and cross-sectional blocks with orthogonal-complement dimension $d_e = M - K$:

$$\mathcal{L}(\Theta) = \mathcal{L}_{\mathbb{P}}(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}}, \Omega_{\mathcal{P}}) + \mathcal{L}_{\mathbb{Q}}(\lambda^{\mathbb{Q}}, k_\infty^{\mathbb{Q}}, \Omega_{\mathcal{P}}, \sigma_e^2).$$

$(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}})$, $\sigma_e^2$, and (by default) $k_\infty^{\mathbb{Q}}$ are concentrated out analytically. Two-stage strong-Wolfe BFGS optimizes stick-breaking ordered $\lambda^{\mathbb{Q}}$ and log-diagonal Cholesky factors of $\Omega_{\mathcal{P}}$ using exact forward-mode Riccati gradients.

### 2.5 Vasicek (1977) & Cox–Ingersoll–Ross (1985) Short-Rate Models

- **Vasicek (1977):** $dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\,dW_t^{\mathbb{P}}$ with $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} + \lambda_1\sigma$ and $\kappa^{\mathbb{Q}}\theta^{\mathbb{Q}} = \kappa^{\mathbb{P}}\theta^{\mathbb{P}} - \lambda\sigma$ ($\lambda_1 = 0$ in classic specification). Exact $A(\tau), B(\tau)$ switch to a 12-term Maclaurin series when $|\kappa^{\mathbb{Q}}\tau| < 0.1$. Multi-maturity estimation runs an $O(M)$ cancellation-free orthogonalized GLS Sherman–Morrison Kalman filter and Rauch–Tung–Striebel smoother.
- **CIR (1985):** $dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t^{\mathbb{P}}$ with Feller ratio $\phi_{\text{Feller}} = 2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}/\sigma^2 \ge 1$, $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} + \lambda$, and $\gamma = \sqrt{(\kappa^{\mathbb{Q}})^2 + 2\sigma^2}$. Bond pricing uses overflow-free log form (5-point Gauss–Legendre quadrature for $\gamma\tau < 0.05$). Exact transition densities use non-central $\chi'^2$ (`CirModel::exact_log_transition_density`); multi-maturity panels use the Duan–Simonato (1999) QML Kalman filter matching exact conditional first and second moments with positivity floor $\max(\hat{r}_{t|t}, \epsilon_r)$.

See [`docs/MATH_SPEC.md`](MATH_SPEC.md) for full derivations and numerical edge cases.

---

## 3. Identification Assumptions & Normalizations

1. **Dai–Singleton (2000) affine invariance:** Any invertible affine rotation $Z_t = C X_t + c_0$ of the latent state leaves all fitted yields, risk-neutral yields, term premia, and log-likelihoods invariant. Parameters in arbitrary factor bases are only comparable after rotating to observable yield portfolios (or PCA-normalized factors).
2. **ACM (2013) spanning and cross-sectional rank:**
   - Pricing factors $X_t$ must span the yield curve (and, under the spanning hypothesis, all priced risk factors).
   - Step 3 requires **full row rank** $\operatorname{rank}(\hat{\beta}) = K$ and $N \ge K$ excess-return maturities. In practice, using $M = 10$ maturities for $K = 5$ leaves $N - K = 5$ over-identifying cross-sectional degrees of freedom.
   - Return pricing errors $e_{t+1}^{(n)}$ are assumed orthogonal to VAR innovations $v_{t+1}$ and lagged factors $X_t$ in the baseline derivation.
3. **JSZ (2011) canonical uniqueness:**
   - The $K$ linear portfolio combinations $\mathcal{P}_t = W Y_t$ are assumed to be observed **without measurement error** ($W B_{\mathcal{P}} = I_K$, $W a_{\mathcal{P}} = \mathbf{0}_K$).
   - The risk-neutral transition matrix $K_{1X}^{\mathbb{Q}}$ has **strictly ordered, distinct real eigenvalues** $1 > \lambda_1^{\mathbb{Q}} > \dots > \lambda_K^{\mathbb{Q}} > 0$. `termstruct-core` enforces separation with `min_eigenvalue_gap = 1e-4` via stick-breaking logistic transforms. Coincident eigenvalues make $B_W$ singular (handled via `TermstructError::SingularMatrix`).
4. **$\mathbb{P}$- vs. $\mathbb{Q}$-identification asymmetry:** Because cross-sectional bond prices carry 10–12 maturities per date while time-series transitions occur only once per period, **$\mathbb{Q}$-parameters ($\lambda^{\mathbb{Q}}, \sigma, B_n$) are tightly identified** by the cross section, whereas **$\mathbb{P}$-parameters ($\Phi, \kappa^{\mathbb{P}}, \theta^{\mathbb{P}}, \lambda_0, \lambda_1$) are imprecisely identified** by the time series (Bauer, Rudebusch & Wu, 2012). This explains why in Table 2 of our Monte Carlo and empirical runs, `lambda_1^Q` converges tightly near `0.9999` while bootstrap 95% CIs on 10Y ACM term premia remain ~3–7 percentage points wide.
5. **Short-rate risk-price identification:**
   - In classic Vasicek (`estimate_lambda_1: false`), $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}}$; slope curvature identifies $\kappa^{\mathbb{P}}$ and $\sigma$ tightly, while constant $\lambda$ and $\theta^{\mathbb{P}}$ shift the level-vs-slope wedge and exhibit larger standard errors.
   - In CIR, $\kappa^{\mathbb{Q}}\theta^{\mathbb{Q}} = \kappa^{\mathbb{P}}\theta^{\mathbb{P}}$ is invariant to $\lambda$. Strict positivity of $r_t$ requires the Feller condition $\phi_{\text{Feller}} \ge 1$ (`enforce_feller: true`).

---

## 4. Common Econometric Pitfalls & Practical Remedies

| Pitfall | Symptom | Root Cause | Remedy in `termstruct-rs` |
|---|---|---|---|
| **Small-sample persistence bias (Kendall / Stambaugh / BRW)** | Negative bias in $\hat{\lambda}_1$ diagonal (our MC: `-0.047` at `T=120`, shrinking to `-0.006` at `T=960`), occasional explosive $\rho(\hat{\Phi}) \ge 1$ draws, understated risk-neutral yields | Near-unit-root yields induce downward OLS bias in $\hat{\Phi}$ over short spans (`T <= 240` months), amplifying into 120-step recursions | Inspect `var_estimate.spectral_radius` and `phi_q` spectral radius; use residual bootstrap CIs (`AcmModel::bootstrap_panel`); avoid asymptotic-only conclusions when `T < 360` |
| **Covariance-matrix eigendecomposition losing PC4/PC5** | `PC4`/`PC5` loadings diverge from R/Python/Stata by `1e-6` to `1e-4` | Forming $\tilde{Y}^\top \tilde{Y}/(T-1)$ squares the condition number $\kappa(\tilde{Y})^2 \approx 10^{14}$ | `extract_pca` automatically uses Householder QR + one-sided Jacobi SVD (`svd_right_via_qr`) whenever $T_{\text{obs}} \ge M$ |
| **HAC/Clustered Wald over-rejection in small $T$** | In MC null `H_0` at `T=120`, `W_Lambda^{HAC}` rejects **25.0%** vs. nominal **5%** (drops to **5.8%** at `T=480` and **2.0%** at `T=960`) | Finite-sample variance of Bartlett-kernel autocovariance estimators inflates Wald statistics when $K(K+1)$ is large relative to $T / L$ | Pair HAC/Clustered Wald tests with the exact finite-sample permutation test (`AcmModel::permutation_test`) and residual bootstrap (`bootstrap_panel`) |
| **Serial correlation & misspecification in Fisher SEs** | On 1961–2026 Treasury data, Vasicek Huber–White sandwich SE on $\hat{\kappa}^{\mathbb{P}}$ (`0.0031`) is **2.8× larger** than naive Fisher SE (`0.0011`) | 1-factor pricing errors are strongly serially correlated across maturities and dates, violating the i.i.d. innovation assumption behind the information matrix equality | Always report `sandwich_standard_errors` (not just inverse Fisher `standard_errors`) for Vasicek, CIR, and JSZ |
| **Coarse-maturity excess return construction** | Slight differences vs. daily GSW curves when comparing annual panels (`1..10Y`) | Excess return $rx_{t+1}^{(n-1)}$ requires maturity $n-1$ months, which is unobserved in annual-only tables | Document the natural cubic spline reconstruction used by `termstruct-core`; for full monthly zero curves, supply columns `1M..120M` |
| **Flat BFGS likelihood valleys** | Cross-language JSZ $\hat{b}_{\mathcal{P}}$ differs by `~3e-7` even though log-likelihood matches to `~4e-10` | Nearly collinear PCs create elongated log-likelihood ridges | Keep `multi_starts >= 8` (default); compare log-likelihoods and `yield_rmse` rather than raw unconstrained coordinates |
| **CIR zero-lower-bound truncation** | `kalman.truncation_count > 0` during 2009–2015 and 2020–2022 ZLB periods | Gaussian QML prediction step can push $\hat{r}_{t|t}$ below zero when yields hover near 0% | Inspect `kalman.truncation_count` (`15` on 1961–2026); verify robustness with `enforce_feller: true` |
| **Yield unit & par-vs-zero confusion** | Term premia off by factor of `100x` or `12x`, or wrong coupon convexity | Mixing percentage points (`4.5`) with decimal (`0.045`), per-period vs. annualized yields, or par CMT yields with zero-coupon yields | Explicitly pass `YieldUnits::PercentAnnualized` or `YieldUnits::DecimalAnnualized` (CLI `--format nyfed|ust|wide` handles unit scaling automatically) |

---

## 5. Diagnostic Interpretation Cheat Sheet

| Model | Field / Output | Healthy Empirical Range | Red Flag | Action |
|---|---|---|---|---|
| **ACM** | `yield_rmse * 1e4` | `0.5 – 3.0 bps` (`K=5`) | `> 10 bps` | Check units, missing/duplicate maturities, or increase `n_factors` |
| **ACM** | `var_estimate.spectral_radius` | `< 0.995` (strictly `< 1.0`) | `>= 1.0` | Non-stationary VAR; 120-step `A_n, B_n` explode—truncate horizon or check sample regime break |
| **ACM** | `max |fitted - (rf + tp)|` | `< 1e-14` | `> 1e-10` | Numerical bug or mismatched loading arrays |
| **ACM** | `wald_tests` vs. `permutation_test` | Consistent significance conclusion | Asymptotic `p < 0.01` while `p_perm > 0.10` | Small-sample Wald size distortion; trust permutation/bootstrap p-value |
| **ACM** | `asymptotic_cov.se_lambda_0` vs. bootstrap | Ratio `0.5 – 2.0` | Ratio `> 3.0` | Finite-sample / non-Gaussian / serial-correlation distortion; report bootstrap CIs |
| **JSZ** | `status` | `OptimizationStatus::Converged` | `MaxIterations` / non-finite | Increase `multi_starts` or tighten/relax BFGS tolerances |
| **JSZ** | `canonical.lambda_q` | Strictly descending in `(0, 1)`, gap `> 1e-4` | Adjacent eigenvalues pinned at gap `1e-4` | Near-degenerate $\mathbb{Q}$ root; reduce `n_factors` (`K=3` → `K=2`) |
| **JSZ** | `yield_rmse * 1e4` | `1.0 – 5.0 bps` (`K=3`) | `> 15 bps` | Check if panel has par rates or outlier quotes |
| **JSZ** | `standard_errors` vs. `sandwich_standard_errors` | Ratio `0.7 – 1.8` | Ratio `> 2.5` | Cross-sectional / temporal misspecification; report Huber–White sandwich SEs |
| **Vasicek** | `params.kappa_p` | `0.02 – 0.50` p.a. | `< 1e-3` or `> 5.0` | Weak persistence identification or sample too short |
| **Vasicek** | `measurement_error_std` | `15 – 50 bps` (1-factor on 1–10Y) | `> 100 bps` | Check yield units (`PercentAnnualized` vs. `DecimalAnnualized`) |
| **CIR** | `feller_ratio` | `>= 1.0` (strict boundary satisfied) | `< 1.0` | Boundary hitting possible; re-run with `enforce_feller: true` and compare `log_lik` |
| **CIR** | `kalman.truncation_count` | `0 – 5%` of sample months | `> 20%` of sample | Severe ZLB incompatibility; prefer Gaussian ACM/JSZ or shadow-rate model |

---

## 6. Worked Monte Carlo & Empirical Replication Walkthrough

Run the complete deepening study (takes **`~2.6 seconds`** total in release mode on a 16-thread host):

```bash
cargo run --release --example phd_replication
```

The script executes three stages and prints both aligned console tables and copy-pasteable LaTeX (`booktabs` / `threeparttable`) tables. All figures below are verified verbatim from the live run of `examples/phd_replication.rs`.

### 6.1 Key Findings — Part I-A: ACM (2013) 3-Factor Monte Carlo (`R = 400` reps/cell, `2.33s`)

DGP: stationary 3-factor VAR ($\rho(\Phi) = 0.9475$, alternative $\rho(\Phi^{\mathbb{Q}}) = 0.9747$), return-error SD $\sigma_e = 5$ bps, 200-month burn-in, maturities `12..=120` months.

| Regime | $T$ | $W_\Lambda$ (5%) | $W_{\lambda_0}$ (5%) | $W_{\lambda_1}$ (5%) | $W_\Lambda^{\text{HAC}(6)}$ (5%) | Bias($\lambda_{0,1}$) | RMSE($\lambda_{0,1}$) | Cov$_{95}^{\text{Hom}}$ | Cov$_{95}^{\text{HAC}}$ | TP$_{10}$ RMSE (bps) | `nStat` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Null ($H_0$) | 120 | 2.0% | 8.5% | 3.2% | 25.0% | +0.000006 | 0.000547 | 87.2% | 84.8% | 46.17 | 330 |
| Null ($H_0$) | 240 | 3.5% | 7.0% | 5.0% | 11.8% | +0.000026 | 0.000338 | 86.2% | 87.2% | 35.41 | 329 |
| Null ($H_0$) | 480 | 2.2% | 5.0% | 2.2% | 5.8% | +0.000007 | 0.000175 | 92.2% | 92.8% | 24.49 | 319 |
| Null ($H_0$) | 960 | 1.5% | 4.5% | 1.5% | 2.0% | -0.000001 | 0.000112 | 93.2% | 93.0% | 16.61 | 334 |
| Alt ($H_1$) | 120 | 37.8% | 45.0% | 15.8% | 75.8% | +0.000006 | 0.000549 | 82.5% | 81.5% | 46.80 | 331 |
| Alt ($H_1$) | 240 | 77.0% | 73.8% | 19.0% | 87.8% | +0.000008 | 0.000308 | 88.2% | 88.0% | 36.53 | 323 |
| Alt ($H_1$) | 480 | 99.5% | 95.8% | 28.5% | 99.8% | -0.000009 | 0.000164 | 92.2% | 92.5% | 22.16 | 326 |
| Alt ($H_1$) | 960 | 100.0% | 99.5% | 64.5% | 100.0% | +0.000002 | 0.000114 | 92.8% | 93.0% | 16.79 | 347 |

**Three core PhD takeaways directly visible in this simulation:**
1. **Textbook $O(T^{-1/2})$ convergence:** Doubling $T$ reduces RMSE($\lambda_{0,1}$) by $\approx \sqrt{2}$ (`0.000547` → `0.000338` → `0.000175` → `0.000112`) and shrinks stationary $\overline{\text{TP}}_{10}$ RMSE from `46.17 bps` (`T=120`) to `16.61 bps` (`T=960`).
2. **Finite-sample persistence bias in $\hat{\lambda}_{1,11}$:** At `T=120`, downward VAR bias induces a `-0.04516` (`H_0`) / `-0.04713` (`H_1`) bias in $\hat{\lambda}_{1,11}$ and under-coverage (`85.0%` / `82.8%`). By `T=960`, bias collapses tenfold (`-0.00434` / `-0.00579`) and coverage converges to **`94.8%`** / **`93.5%`**.
3. **Why conditioning on stationarity matters for $\overline{\text{TP}}_{10}$:** Roughly `13–20%` of finite-sample draws produce $\rho(\hat{\Phi}) \ge 1$ or $\rho(\hat{\Phi}^{\mathbb{Q}}) \ge 1$ (see `nStat`), causing explosive 120-month recursions if unscreened. Always inspect spectral radii before aggregating term-premia moments in a Monte Carlo.

### 6.2 Key Findings — Part I-B: Vasicek (1977) Kalman MLE (`R = 40` reps/cell, `0.08s`)

True DGP: $\kappa^{\mathbb{P}} = 0.15, \theta^{\mathbb{P}} = 0.045, \sigma = 0.015, \lambda = -0.25, \sigma_e = 5$ bps across maturities `1, 2, 3, 5, 7, 10` years (`40/40` converged in both cells):

- At `T = 120`: `kappa_p` RMSE = `0.00154` (Fisher cov `100.0%`), `theta_p` bias = `-0.00798` / RMSE = `0.02147` (Fisher `95.0%`, sandwich `90.0%`), `sigma` RMSE = `0.00089` (`92.5%` / `90.0%`), `lambda` bias = `-0.08328` / RMSE = `0.21795` (`95.0%` / `95.0%`).
- At `T = 360`: every parameter RMSE shrinks substantially (`kappa_p`: `0.00077`, `theta_p`: `0.01593`, `sigma`: `0.00044`, `lambda`: `0.16063`), with coverage cleanly aligned near `90–95%`.

### 6.3 Key Findings — Part II: U.S. Treasury Policy Regimes (1961–2026, `0.20s`)

- **Cross-model agreement:** ACM-5 (`RMSE = 0.92 bps`, `Wald(Lambda=0) = 7462.19`, `p_perm = 0.0050`) and JSZ-3 (`RMSE = 1.77 bps`, `LogLik = 48851.76`, `lambda^Q = [0.999900, 0.961971, 0.953518]`) match identically on `fitted == rf + tp` (`6.939e-18`) and track each other at Pearson **`0.9960`**.
- **CIR Feller boundary:** Unconstrained and Feller-enforced CIR estimates are identical (`kappa_P = 0.082046`, `theta_P = 4.383%`, `sigma = 5.634%`, `lambda = -0.065893`, `Feller = 2.2660 >= 1`, `truncation_count = 15`).
- **Economic narrative across landmark dates (10Y yield, % p.a.):**
  - **Volcker tightening (`1981-09-30`) & disinflation peak (`1984-05-31`):** 10Y yields of `14.91%` and `13.60%` decomposed into massive positive term premia (`+4.25%` [+2.28, +9.63] and `+4.88%` [+3.08, +9.35] ACM; `+4.17%` and `+4.92%` JSZ) reflecting elevated inflation-risk compensation.
  - **Greenspan conundrum (`2005-06-30`) & QE2/Operation Twist (`2012-07-31`):** Term premia compressed near zero (`+0.29%` and `+0.09%` ACM; `+0.17%` and `-0.12%` JSZ).
  - **COVID-19 ZLB trough (`2020-07-31`):** 10Y yield (`0.54%`) fell *below* the risk-neutral path (`1.87%`), producing a statistically negative term premium of **`-1.33%`** (95% bootstrap CI `[-4.29%, -0.07%]`, JSZ `-1.36%`).
  - **Post-inflation bear steepening (`2023-10-31`) & latest (`2026-11-30`):** Term premia returned to modestly positive territory (`+0.33%` and `+0.56%` ACM; `+0.36%` and `+0.57%` JSZ), with a constant convexity wedge of `-0.181%`.

---

## 7. Migrating Existing Stata, R, and Python Replication Code

`termstruct-rs` requires **zero FFI crates** (no PyO3, extendr, or SSC packages). Build the binary once:

```bash
cargo build --release
export TERMSTRUCT_BIN="$PWD/target/release/termstruct"   # or let wrappers auto-discover
```

### 7.1 From Stata (Mata / `regress` / `pca`) → `wrappers/stata/termstruct.ado`

**Typical legacy Stata pattern** (slow manual loops for Kalman MLE, fragile `matrix symeigen` PCA):
```stata
* Legacy: manual PCA + loop over maturities + slow ml/optimize Kalman filter
pca y1-y10, covariance components(5)
predict pc1-pc5
// ... 200+ lines of Mata excess-return regressions, Riccati loops, and Hessian SEs ...
```

**Migrated to `termstruct-rs` (1 line, full `e()` and `r()` storage):**
```stata
adopath ++ "wrappers/stata"

* Option A: Direct CSV estimation (wide, nyfed, ust, or auto)
termstruct using "benchmarks/data/parity.csv", model(acm) format(wide) factors(5) boot(200)
display e(yield_rmse_bps) e(wald_joint) e(last_max_tp)
matrix list e(b)

* Option B: In-memory Stata variables (respects [if] [in] and units)
import delimited using "benchmarks/data/parity.csv", clear varnames(1) asdouble
termstruct v2-v11, model(cir) date(date) maturities(1 2 3 4 5 6 7 8 9 10) enforcefeller
display e(ll) e(feller_ratio) r(yield_rmse_bps)
```

### 7.2 From R (`vars` / `FKF` / `optim`) → `wrappers/r/termstruct.R`

**Typical legacy R pattern:**
```r
# Legacy: prcomp + manual VAR + R-loop Kalman filter inside optim(method = "BFGS")
pca <- prcomp(yields, center = TRUE, scale. = FALSE)
# ... slow R loop inside objective function (~3.4s per CIR run on 4,000x10) ...
```

**Migrated to `termstruct-rs` (tidy S3 `termstruct_fit` object):**
```r
source("wrappers/r/termstruct.R")

# CSV path or in-memory data.frame / data.table (marshaled via data.table::fwrite)
fit_acm <- termstruct_acm("benchmarks/data/parity.csv", factors = 5L)
print(fit_acm)
fit_acm$parameters
fit_acm$wald_tests
fit_acm$glance

# Full 4-model comparison table
panel <- data.table::fread("benchmarks/data/parity.csv")
fit_all <- termstruct_all(panel)
fit_all$summary_table
```

### 7.3 From Python (`numpy` / `scipy.optimize` / `statsmodels`) → `wrappers/python/termstruct_py.py`

**Typical legacy Python pattern:**
```python
# Legacy: custom SciPy minimize(BFGS) around pure-Python Kalman filter loop (~5–7s on 4,000x10)
from scipy.optimize import minimize
# ... manual Riccati recursions, Hessian finite differences, covariance blocks ...
```

**Migrated to `termstruct-rs` (NumPy `ndarray` attributes):**
```python
import sys, numpy as np
sys.path.insert(0, "wrappers/python")
import termstruct_py as ts

acm = ts.estimate_acm("benchmarks/data/parity.csv", factors=5, bootstrap=200)
print(acm.summary())
lam0 = acm.lambda_0        # shape (5,), float64 ndarray
phi  = acm.phi             # shape (5, 5), float64 ndarray

# In-memory NumPy array or pandas DataFrame
yields = np.loadtxt("benchmarks/data/parity.csv", delimiter=",", skiprows=1, usecols=range(1, 11))
jsz = ts.estimate_jsz(yields, maturities=range(1, 11), factors=3)
vas = ts.estimate_vasicek(yields, maturities=range(1, 11), compute_se=True)
cir = ts.estimate_cir(yields, maturities=range(1, 11), enforce_feller=True)
```

### 7.4 Direct CLI & Pure Rust Library Migration

For automated pipelines, batch jobs, or Monte Carlo simulations requiring zero interpreter overhead:

```bash
# CLI JSON dump with all 4 models, loadings, Wald tests, and SEs
termstruct parity -i benchmarks/data/parity.csv --format wide -o parity_out.json

# Run ACM with 200 parallel bootstrap draws on raw NY Fed CSV
termstruct estimate -i acm_term_premia_real.csv --format nyfed --model acm --bootstrap 200 --pretty

# Re-verify parity against the NumPy/SciPy reference script
python3 benchmarks/compare_parity.py
```

In Rust (`termstruct-core`), use `AcmModel::fit_panel` / `fit_from_factors`, `JszModel::fit_panel`, `VasicekModel::fit_panel`, and `CirModel::fit_panel` as demonstrated in [`examples/phd_replication.rs`](../examples/phd_replication.rs).

### 7.5 Migration Parity Checklist

Before replacing legacy replication tables with `termstruct-rs`:
1. **Confirm yield units & grid:** annualized decimal vs. percentage points; zero-coupon vs. par CMT yields; exact `Frequency` (`dt = 1/12` vs. `1/252`).
2. **Match PCA convention:** `DofCorrection::Unbiased` vs. `Mle`, deterministic sign rules (level sum > 0, slope long–short > 0, curvature wings–belly > 0).
3. **Match ACM convexity & DoF flags:** `AcmConvexityMode::IncludeReturnErrorVariance` vs. `PureFactorConvexity`; `DofCorrection::Mle` vs. `Unbiased`.
4. **Match JSZ likelihood convention:** `JszLikelihoodConvention::ExactOrthogonalComplement` ($d_e = M - K$) vs. `FullCrossSection` ($d_e = M$).
5. **Compare invariants, not arbitrary rotations:** verify `fitted_yields`, `risk_neutral_yields`, `term_premia`, `yield_rmse`, `total_log_lik`, and `wald_tests` to `< 1e-9`.

---

## 8. References

1. **Adrian, T., Crump, R. K., & Moench, E. (2013).** Pricing the term structure with linear regressions. *Journal of Financial Economics*, 110(1), 110–138.
2. **Bauer, M. D., Rudebusch, G. D., & Wu, J. C. (2012).** Correcting estimation bias in dynamic term structure models. *Journal of Business & Economic Statistics*, 30(3), 454–467.
3. **Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985).** A theory of the term structure of interest rates. *Econometrica*, 53(2), 385–407.
4. **Dai, Q., & Singleton, K. J. (2000).** Specification analysis of affine term structure models. *The Journal of Finance*, 55(5), 1943–1978.
5. **Duan, J.-C., & Simonato, J.-G. (1999).** Estimating and testing exponential-affine term structure models by Kalman filter. *Review of Quantitative Finance and Accounting*, 13(2), 111–135.
6. **Duffee, G. R. (2002).** Term premia and interest rate forecasts in affine models. *The Journal of Finance*, 57(1), 405–443.
7. **Joslin, S., Singleton, K. J., & Zhu, H. (2011).** A new perspective on Gaussian dynamic term structure models. *The Review of Financial Studies*, 24(3), 926–970.
8. **Newey, W. K., & West, K. D. (1987).** A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, 55(3), 703–708.
9. **Vasicek, O. (1977).** An equilibrium characterization of the term structure. *Journal of Financial Economics*, 5(2), 177–188.
