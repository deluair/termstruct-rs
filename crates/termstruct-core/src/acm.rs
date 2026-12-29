//! Adrian, Crump & Moench (2013, *JFE*) three-step linear regression affine term
//! structure estimator.
//!
//! Estimates physical VAR(1) dynamics, cross-sectional market prices of risk
//! `Lambda = [lambda_0, lambda_1]`, affine bond-pricing recursions `A_n, B_n`
//! (both actual and risk-neutral across maturities `1..=max_maturity_periods`),
//! exact term premia decompositions, and analytical asymptotic covariance matrices
//! with Wald hypothesis tests.

use std::collections::HashMap;

use crate::data::{
    extract_pca, DofCorrection, PcaConfig, PcaResult, TermPremiaDecomposition, YieldPanel,
};
use crate::error::{Result, TermstructError};
use crate::linalg::{
    axpy_unrolled, chi2_sf, dot_unrolled, fmadd, normal_sf, resolve_threads, spectral_radius,
    Cholesky, KahanSum, Matrix, NaturalCubicSplineBatch, Qr, QrWorkspace,
};
use crate::rng::Xoshiro256StarStar;

/// Cross-sectional and time-series covariance assumption used in the asymptotic
/// covariance matrix `V_Lambda` (ACM 2013, Theorem 1 & Appendix A; White / Newey-West / Clustered).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcmCovarianceMode {
    /// Homoskedastic i.i.d. return errors `Omega_E = sigma^2 I_N` (ACM 2013 baseline).
    Homoskedastic,
    /// Unrestricted cross-sectional return-error covariance `Omega_E = E E^T / T`.
    Heteroskedastic,
    /// Heteroskedasticity- and autocorrelation-consistent (HAC) Bartlett-kernel sandwich
    /// covariance with `lags` autocovariance lags (`lags = 0` gives White HC0 sandwich).
    NeweyWest {
        /// Number of Bartlett-kernel lags `L`.
        lags: usize,
    },
    /// Time-block cluster-robust sandwich covariance grouping consecutive transitions
    /// into clusters of `cluster_size` periods with `G / (G - 1)` finite-sample correction.
    Clustered {
        /// Number of consecutive time transitions per cluster (`>= 1`).
        cluster_size: usize,
    },
}

/// Treatment of the return-error variance `0.5 * sigma^2` convexity term in ACM Step 3
/// and the `A_n` bond-pricing recursion (ACM 2013, Eq. (11) and Eq. (14)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcmConvexityMode {
    /// Includes `+0.5 * sigma^2` in Step 3 excess-return convexity and `A_n` for `n >= 2`
    /// (ACM 2013 baseline specification).
    IncludeReturnErrorVariance,
    /// Includes only factor convexity `+0.5 * B_{n-1}^T Sigma B_{n-1}` (omits `0.5 * sigma^2`).
    PureFactorConvexity,
}

/// Configuration for the Adrian–Crump–Moench (2013) three-step estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmConfig {
    /// Number of pricing factors `K` (standard ACM specification uses `K = 5`).
    pub n_factors: usize,
    /// Maximum discrete maturity `N_max` in periods for output recursions (e.g., `120` months).
    pub max_maturity_periods: usize,
    /// Degrees-of-freedom adjustment for `Sigma` and `sigma^2`.
    pub dof: DofCorrection,
    /// Inclusion of `0.5 * sigma^2` in convexity adjustments.
    pub convexity_mode: AcmConvexityMode,
    /// Return-error covariance structure for analytical asymptotic standard errors.
    pub covariance_mode: AcmCovarianceMode,
    /// Whether to include the `Delta beta` derivative of convexity in `V_Lambda`
    /// (`G_k = diag((beta^T Sigma)_{.,k}) - lambda_{0,k} I_N`).
    pub include_convexity_beta_gradient: bool,
    /// Whether the short-rate regression uses all `T + 1` dates (false = `0..T` aligned to `X_-`).
    pub short_rate_use_full_sample: bool,
    /// Number of worker threads for `std::thread::scope` parallel routines (`0` queries
    /// `std::thread::available_parallelism`).
    pub n_threads: usize,
    /// PCA settings used when extracting pricing factors from a [`YieldPanel`].
    pub pca: PcaConfig,
}

impl Default for AcmConfig {
    fn default() -> Self {
        Self {
            n_factors: 5,
            max_maturity_periods: 120,
            dof: DofCorrection::Mle,
            convexity_mode: AcmConvexityMode::IncludeReturnErrorVariance,
            covariance_mode: AcmCovarianceMode::Homoskedastic,
            include_convexity_beta_gradient: true,
            short_rate_use_full_sample: false,
            n_threads: 0,
            pca: PcaConfig {
                n_factors: 5,
                ..PcaConfig::default()
            },
        }
    }
}

/// Step 1 outputs: physical VAR(1) dynamics `X_{t+1} = mu + Phi X_t + v_{t+1}` and
/// short-rate equation `r_t = delta_0 + delta_1^T X_t + eps_t`.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmVarEstimate {
    /// VAR intercept `mu` (`len == K`).
    pub mu: Vec<f64>,
    /// VAR autoregressive matrix `Phi` (`K x K`).
    pub phi: Matrix,
    /// VAR innovation covariance `Sigma` (`K x K`, symmetric positive-definite).
    pub sigma: Matrix,
    /// VAR innovation residuals `V_hat` (`K x T`).
    pub residuals: Matrix,
    /// Spectral radius `max_k |eig_k(Phi)|` (diagnostic for stationarity `< 1`).
    pub spectral_radius: f64,
    /// Short-rate intercept `delta_0` (per-period log short rate).
    pub delta_0: f64,
    /// Short-rate factor loadings `delta_1` (`len == K`).
    pub delta_1: Vec<f64>,
    /// Short-rate regression residual variance `sigma_r^2`.
    pub short_rate_variance: f64,
}

/// Step 2 outputs: time-series excess-return regression `RX = a 1^T + beta^T V_hat + c X_- + E`.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmExcessReturnEstimate {
    /// Excess-return maturities `n_i` in discrete periods (`len == N`, each `>= 2`).
    pub return_maturities_periods: Vec<usize>,
    /// Excess-return intercepts `a_hat` (`len == N`).
    pub intercept_a: Vec<f64>,
    /// Factor exposure matrix `beta_hat` (`K x N`, column `i` is `beta^{(n_i - 1)}`).
    pub beta: Matrix,
    /// Lagged-factor slope matrix `c_hat` (`N x K`).
    pub slope_c: Matrix,
    /// Return pricing error matrix `E_hat` (`N x T`).
    pub residuals: Matrix,
    /// Scalar homoskedastic return-error variance `sigma^2`.
    pub sigma_sq: f64,
    /// Unrestricted cross-sectional return-error covariance `Omega_E` (`N x N`).
    pub omega_e: Matrix,
    /// Equation-by-equation Step 2 coefficient of determination `R^2` (`len == N`).
    pub r_squared: Vec<f64>,
    /// Equation-by-equation Step 2 adjusted `R^2` (`len == N`).
    pub adj_r_squared: Vec<f64>,
}

/// Step 3 outputs: market prices of risk `lambda_0, lambda_1` and risk-neutral VAR dynamics.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmRiskPriceEstimate {
    /// Constant price of risk vector `lambda_0` (`len == K`).
    pub lambda_0: Vec<f64>,
    /// State-dependent price of risk matrix `lambda_1` (`K x K`).
    pub lambda_1: Matrix,
    /// Stacked parameter matrix `Lambda = [lambda_0, lambda_1]` (`K x (K + 1)`).
    pub lambda_stacked: Matrix,
    /// Risk-neutral VAR intercept `mu^Q = mu - lambda_0` (`len == K`).
    pub mu_q: Vec<f64>,
    /// Risk-neutral VAR transition matrix `Phi^Q = Phi - lambda_1` (`K x K`).
    pub phi_q: Matrix,
}

/// Affine log-bond-price loadings `p_t^{(n)} = A_n + B_n^T X_t` across maturities `1..=N_max`.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmLoadings {
    /// Discrete maturities `n = 1, 2, ..., N_max` (`len == N_max`).
    pub maturities_periods: Vec<usize>,
    /// Actual (`Q`) intercepts `A_n` (`len == N_max`, indexed by `n - 1`).
    pub a: Vec<f64>,
    /// Actual (`Q`) factor loadings `B_n` (`N_max x K`, row `n - 1` is `B_n^T`).
    pub b: Matrix,
    /// Risk-neutral (`lambda = 0`) intercepts `A_n^RF` (`len == N_max`).
    pub a_rf: Vec<f64>,
    /// Risk-neutral (`lambda = 0`) factor loadings `B_n^RF` (`N_max x K`).
    pub b_rf: Matrix,
    /// Pure expectations (zero convexity) intercepts `A_n^EH` (`len == N_max`).
    pub a_eh: Vec<f64>,
}

/// Analytical asymptotic covariance decomposition of `vec(Lambda_hat)` (ACM 2013, Theorem 1).
#[derive(Debug, Clone, PartialEq)]
pub struct AcmAsymptoticCovariance {
    /// Total asymptotic covariance `V_Lambda` (`K(K+1) x K(K+1)`), scaled by `T`
    /// so `Cov(vec(Lambda_hat)) = V_Lambda / T`.
    pub v_lambda: Matrix,
    /// Finite-sample covariance `V_Lambda / T` (`K(K+1) x K(K+1)`).
    pub cov_lambda: Matrix,
    /// Step 1 VAR component `Gamma_X^{-1} \otimes Sigma`.
    pub v_var: Matrix,
    /// Step 2 `X_-` projection component `Gamma_X^{-1} \otimes (M_beta Omega_E M_beta^T)`.
    pub v_ex: Matrix,
    /// Generated loading (`Delta beta`) + convexity-gradient component.
    pub v_beta: Matrix,
    /// `Sigma_hat` convexity variance component (non-zero only in `lambda_0` block).
    pub v_sigma: Matrix,
    /// `sigma^2` convexity variance component (non-zero only in `lambda_0` block).
    pub v_sigma_sq: Matrix,
    /// Standard errors for `lambda_0` (`len == K`).
    pub se_lambda_0: Vec<f64>,
    /// Standard errors for `lambda_1` (`K x K`).
    pub se_lambda_1: Matrix,
    /// Asymptotic z-statistics for `lambda_0` (`len == K`).
    pub z_lambda_0: Vec<f64>,
    /// Two-sided asymptotic normal p-values for `lambda_0` (`len == K`).
    pub p_lambda_0: Vec<f64>,
    /// Asymptotic z-statistics for `lambda_1` (`K x K`).
    pub z_lambda_1: Matrix,
    /// Two-sided asymptotic normal p-values for `lambda_1` (`K x K`).
    pub p_lambda_1: Matrix,
}

/// Configuration for residual bootstrap inference in the ACM (2013) model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcmBootstrapConfig {
    /// Number of bootstrap replications `B` (`>= 10`).
    pub n_replications: usize,
    /// Two-sided confidence level in `(0, 1)` (e.g., `0.95`).
    pub confidence_level: f64,
    /// Deterministic PRNG seed (`Xoshiro256StarStar`).
    pub seed: u64,
    /// Number of worker threads for `std::thread::scope` (`0` uses `available_parallelism`).
    pub n_threads: usize,
}

impl Default for AcmBootstrapConfig {
    fn default() -> Self {
        Self {
            n_replications: 200,
            confidence_level: 0.95,
            seed: 2013_0110,
            n_threads: 0,
        }
    }
}

/// Residual bootstrap standard errors and confidence bands for ACM risk prices and term premia.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmBootstrapResult {
    /// Number of valid converged bootstrap replications.
    pub n_valid: usize,
    /// Bootstrap standard errors for `lambda_0` (`len == K`).
    pub se_lambda_0: Vec<f64>,
    /// Lower confidence bound for `lambda_0` (`len == K`).
    pub ci_low_lambda_0: Vec<f64>,
    /// Upper confidence bound for `lambda_0` (`len == K`).
    pub ci_high_lambda_0: Vec<f64>,
    /// Bootstrap standard errors for `lambda_1` (`K x K`).
    pub se_lambda_1: Matrix,
    /// Bootstrap standard error of the maximum-maturity (`N_max`) term premium at each date (`len == T_obs`).
    pub max_maturity_tp_se: Vec<f64>,
    /// Lower confidence band of the maximum-maturity term premium (`len == T_obs`).
    pub max_maturity_tp_ci_low: Vec<f64>,
    /// Upper confidence band of the maximum-maturity term premium (`len == T_obs`).
    pub max_maturity_tp_ci_high: Vec<f64>,
}

/// Finite-sample permutation test output for excess-return predictability (`H_0: lambda_1 = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcmPermutationResult {
    /// Observed Wald statistic `W_{lambda_1}` on unpermuted data.
    pub observed_stat: f64,
    /// Exact finite-sample permutation p-value `(1 + #{W^(b) >= W_obs}) / (1 + B)`.
    pub p_value: f64,
    /// Number of random permutations evaluated.
    pub n_permutations: usize,
}

/// Asymptotic Wald chi-square hypothesis tests on market prices of risk.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmWaldTests {
    /// Joint Wald statistic for `H_0: Lambda = 0` (`df = K * (K + 1)`).
    pub joint_stat: f64,
    /// Degrees of freedom for `joint_stat`.
    pub joint_df: usize,
    /// Wald statistic for `H_0: lambda_0 = 0` (`df = K`).
    pub lambda_0_stat: f64,
    /// Degrees of freedom for `lambda_0_stat`.
    pub lambda_0_df: usize,
    /// Wald statistic for `H_0: lambda_1 = 0` (`df = K^2`).
    pub lambda_1_stat: f64,
    /// Degrees of freedom for `lambda_1_stat`.
    pub lambda_1_df: usize,
}

impl AcmWaldTests {
    /// Asymptotic chi-square p-value for the joint test `H_0: Lambda = 0`.
    pub fn joint_p_value(&self) -> Result<f64> {
        chi2_sf(self.joint_stat, self.joint_df as f64)
    }

    /// Asymptotic chi-square p-value for `H_0: lambda_0 = 0`.
    pub fn lambda_0_p_value(&self) -> Result<f64> {
        chi2_sf(self.lambda_0_stat, self.lambda_0_df as f64)
    }

    /// Asymptotic chi-square p-value for `H_0: lambda_1 = 0`.
    pub fn lambda_1_p_value(&self) -> Result<f64> {
        chi2_sf(self.lambda_1_stat, self.lambda_1_df as f64)
    }
}

/// Complete output of the Adrian–Crump–Moench (2013) three-step estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmResult {
    /// Configuration used for estimation.
    pub config: AcmConfig,
    /// Optional PCA factor extraction output (present when fitted from a [`YieldPanel`]).
    pub pca: Option<PcaResult>,
    /// Step 1 physical VAR(1) and short-rate regression estimates.
    pub var_estimate: AcmVarEstimate,
    /// Step 2 time-series excess-return regression estimates.
    pub excess_return_estimate: AcmExcessReturnEstimate,
    /// Step 3 market price of risk estimates.
    pub risk_prices: AcmRiskPriceEstimate,
    /// Exact affine pricing loadings across `1..=max_maturity_periods`.
    pub loadings: AcmLoadings,
    /// Analytical asymptotic covariance matrix and parameter standard errors.
    pub asymptotic_cov: AcmAsymptoticCovariance,
    /// Wald hypothesis tests on `lambda_0`, `lambda_1`, and joint `Lambda`.
    pub wald_tests: AcmWaldTests,
    /// Full panel decomposition into fitted yields, risk-neutral yields, and term premia.
    pub decomposition: TermPremiaDecomposition,
    /// Root-mean-square yield pricing error across observed maturities (decimal annualized).
    pub yield_rmse: f64,
}

/// Adrian, Crump & Moench (2013) three-step affine term structure estimator entry point.
#[derive(Debug, Clone, PartialEq)]
pub struct AcmModel {
    /// Estimator configuration.
    pub config: AcmConfig,
}

impl AcmModel {
    /// Creates an ACM estimator with the provided configuration after basic validation.
    pub fn new(config: AcmConfig) -> Result<Self> {
        if config.n_factors == 0 {
            return Err(TermstructError::InvalidInput(
                "ACM n_factors must be >= 1".into(),
            ));
        }
        if config.max_maturity_periods < 2 {
            return Err(TermstructError::InvalidInput(
                "ACM max_maturity_periods must be >= 2".into(),
            ));
        }
        if matches!(
            config.covariance_mode,
            AcmCovarianceMode::Clustered { cluster_size: 0 }
        ) {
            return Err(TermstructError::InvalidInput(
                "ACM Clustered covariance_mode requires cluster_size >= 1".into(),
            ));
        }
        Ok(Self { config })
    }

    /// Computes exact ACM affine bond-pricing recursions for given VAR, short-rate, and
    /// market-price-of-risk parameters across maturities `1..=max_maturity_periods`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_loadings(
        mu: &[f64],
        phi: &Matrix,
        sigma: &Matrix,
        delta_0: f64,
        delta_1: &[f64],
        lambda_0: &[f64],
        lambda_1: &Matrix,
        sigma_sq: f64,
        convexity_mode: AcmConvexityMode,
        max_maturity_periods: usize,
    ) -> Result<AcmLoadings> {
        let k = mu.len();
        if phi.rows() != k || phi.cols() != k || sigma.rows() != k || sigma.cols() != k {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::compute_loadings".into(),
                expected: format!("{k}x{k}"),
                actual: format!(
                    "phi={}x{}, sigma={}x{}",
                    phi.rows(),
                    phi.cols(),
                    sigma.rows(),
                    sigma.cols()
                ),
            });
        }
        if delta_1.len() != k || lambda_0.len() != k || lambda_1.rows() != k || lambda_1.cols() != k
        {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::compute_loadings (risk/short-rate)".into(),
                expected: format!("K={k}"),
                actual: format!(
                    "delta_1={}, lambda_0={}, lambda_1={}x{}",
                    delta_1.len(),
                    lambda_0.len(),
                    lambda_1.rows(),
                    lambda_1.cols()
                ),
            });
        }
        if max_maturity_periods < 1 {
            return Err(TermstructError::InvalidInput(
                "max_maturity_periods must be >= 1".into(),
            ));
        }
        if !delta_0.is_finite()
            || !sigma_sq.is_finite()
            || sigma_sq < 0.0
            || mu.iter().any(|v| !v.is_finite())
            || delta_1.iter().any(|v| !v.is_finite())
            || lambda_0.iter().any(|v| !v.is_finite())
        {
            return Err(TermstructError::InvalidInput(
                "ACM compute_loadings requires finite parameters and sigma_sq >= 0".into(),
            ));
        }

        let mu_q: Vec<f64> = mu
            .iter()
            .zip(lambda_0.iter())
            .map(|(&m, &l)| m - l)
            .collect();
        let phi_q = phi.sub(lambda_1)?;
        let phi_q_t = phi_q.transpose();
        let phi_t = phi.transpose();

        let iota_sig2 = match convexity_mode {
            AcmConvexityMode::IncludeReturnErrorVariance => 1.0,
            AcmConvexityMode::PureFactorConvexity => 0.0,
        };

        let mut maturities_periods = Vec::with_capacity(max_maturity_periods);
        let mut a = Vec::with_capacity(max_maturity_periods);
        let mut b_data = Vec::with_capacity(max_maturity_periods * k);
        let mut a_rf = Vec::with_capacity(max_maturity_periods);
        let mut b_rf_data = Vec::with_capacity(max_maturity_periods * k);
        let mut a_eh = Vec::with_capacity(max_maturity_periods);

        // n = 1 initialization: A_1 = -delta_0, B_1 = -delta_1
        let mut a_prev = -delta_0;
        let mut b_prev: Vec<f64> = delta_1.iter().map(|&d| -d).collect();
        let mut a_rf_prev = -delta_0;
        let mut b_rf_prev: Vec<f64> = b_prev.clone();
        let mut a_eh_prev = -delta_0;

        maturities_periods.push(1);
        a.push(a_prev);
        b_data.extend_from_slice(&b_prev);
        a_rf.push(a_rf_prev);
        b_rf_data.extend_from_slice(&b_rf_prev);
        a_eh.push(a_eh_prev);

        // Pre-allocated workspace buffers for zero-allocation recursion across 2..=N_max
        let mut sb = vec![0.0; k];
        let mut phi_b = vec![0.0; k];
        let mut b_cur = vec![0.0; k];
        let mut b_rf_cur = vec![0.0; k];

        for n in 2..=max_maturity_periods {
            // Actual (Q) recursion
            sigma.matvec_into(&b_prev, &mut sb)?;
            let quad = dot_unrolled(&b_prev, &sb);
            let a_cur = a_prev + dot_unrolled(&b_prev, &mu_q) + 0.5 * (quad + iota_sig2 * sigma_sq)
                - delta_0;
            phi_q_t.matvec_into(&b_prev, &mut phi_b)?;
            for j in 0..k {
                b_cur[j] = phi_b[j] - delta_1[j];
            }

            // Risk-neutral (P, lambda = 0) recursion
            sigma.matvec_into(&b_rf_prev, &mut sb)?;
            let quad_rf = dot_unrolled(&b_rf_prev, &sb);
            let b_rf_mu = dot_unrolled(&b_rf_prev, mu);
            let a_rf_cur = a_rf_prev + b_rf_mu + 0.5 * (quad_rf + iota_sig2 * sigma_sq) - delta_0;
            let a_eh_cur = a_eh_prev + b_rf_mu - delta_0;
            phi_t.matvec_into(&b_rf_prev, &mut phi_b)?;
            for j in 0..k {
                b_rf_cur[j] = phi_b[j] - delta_1[j];
            }

            maturities_periods.push(n);
            a.push(a_cur);
            b_data.extend_from_slice(&b_cur);
            a_rf.push(a_rf_cur);
            b_rf_data.extend_from_slice(&b_rf_cur);
            a_eh.push(a_eh_cur);

            a_prev = a_cur;
            b_prev.copy_from_slice(&b_cur);
            a_rf_prev = a_rf_cur;
            b_rf_prev.copy_from_slice(&b_rf_cur);
            a_eh_prev = a_eh_cur;
        }

        if a.iter().any(|v| !v.is_finite())
            || a_rf.iter().any(|v| !v.is_finite())
            || a_eh.iter().any(|v| !v.is_finite())
        {
            return Err(TermstructError::NumericalInstability(
                "non-finite intercept loading in AcmModel::compute_loadings".into(),
            ));
        }

        Ok(AcmLoadings {
            maturities_periods,
            a,
            b: Matrix::from_row_major(max_maturity_periods, k, b_data)?,
            a_rf,
            b_rf: Matrix::from_row_major(max_maturity_periods, k, b_rf_data)?,
            a_eh,
        })
    }

    /// Fits the ACM model directly from a [`YieldPanel`] (extracting `K` PCA factors,
    /// constructing excess returns, running Steps 1–3, affine recursions, and analytical
    /// asymptotic covariance).
    pub fn fit_panel(&self, panel: &YieldPanel) -> Result<AcmResult> {
        let dt = panel.frequency.dt_years()?;
        let mats = panel.maturities_periods.as_ref().ok_or_else(|| {
            TermstructError::InvalidMaturity(
                "ACM requires yield panel maturities on an integer multiple of the sampling period"
                    .into(),
            )
        })?;

        let mut pca_cfg = self.config.pca.clone();
        pca_cfg.n_factors = self.config.n_factors;
        let pca = extract_pca(panel, &pca_cfg)?;

        let t_obs = panel.n_obs();
        let t_trans = panel.n_transitions();
        let m = panel.n_maturities();

        let mat_to_col: HashMap<usize, usize> = mats
            .iter()
            .enumerate()
            .map(|(col, &per)| (per, col))
            .collect();

        // Build per-date natural cubic splines only if needed (missing 1-period rate or n-1 maturity)
        let mut return_maturities_periods = Vec::new();
        let mut return_col_indices = Vec::new();
        for (col, &per) in mats.iter().enumerate() {
            if per >= 2 {
                return_maturities_periods.push(per);
                return_col_indices.push(col);
            }
        }
        let n_ret = return_maturities_periods.len();
        if n_ret < self.config.n_factors {
            return Err(TermstructError::InvalidInput(format!(
                "ACM requires at least K={} excess-return maturities (n >= 2), found {n_ret}",
                self.config.n_factors
            )));
        }

        let y_slice = panel.yields.as_slice();
        // Collect unique spline query maturities once (fixed knots across all T_obs rows)
        let mut query_xs: Vec<f64> = Vec::new();
        let short_q_idx = if mat_to_col.contains_key(&1) {
            None
        } else {
            let idx = query_xs.len();
            query_xs.push(dt);
            Some(idx)
        };
        let mut ret_q_idx: Vec<Option<usize>> = Vec::with_capacity(n_ret);
        for &n_per in &return_maturities_periods {
            if mat_to_col.contains_key(&(n_per - 1)) {
                ret_q_idx.push(None);
            } else {
                let idx = query_xs.len();
                query_xs.push(((n_per - 1) as f64) * dt);
                ret_q_idx.push(Some(idx));
            }
        }
        let n_queries = query_xs.len();
        let mut spline_vals = vec![0.0_f64; t_obs * n_queries];
        if n_queries > 0 {
            let mut batch = NaturalCubicSplineBatch::build(&panel.maturities_years, &query_xs)?;
            for t in 0..t_obs {
                let row = &y_slice[t * m..(t + 1) * m];
                let out_row = &mut spline_vals[t * n_queries..(t + 1) * n_queries];
                batch.eval_row_into(row, out_row);
            }
        }

        // 1. One-period log short rate r_t = dt * y_t^{(1)}
        let mut short_rates = Vec::with_capacity(t_obs);
        if let Some(&c1) = mat_to_col.get(&1) {
            for t in 0..t_obs {
                short_rates.push(dt * y_slice[t * m + c1]);
            }
        } else if let Some(qi) = short_q_idx {
            for t in 0..t_obs {
                short_rates.push(dt * spline_vals[t * n_queries + qi]);
            }
        } else {
            return Err(TermstructError::InvalidInput(
                "unable to evaluate 1-period short rate".into(),
            ));
        }

        // 2. Excess log returns RX (N x T):
        // rx_{t+1}^{(n-1)} = p_{t+1}^{(n-1)} - p_t^{(n)} - r_t
        let mut rx_data = vec![0.0; n_ret * t_trans];
        for (i, (&n_per, &col_n)) in return_maturities_periods
            .iter()
            .zip(return_col_indices.iter())
            .enumerate()
        {
            let tau_n = (n_per as f64) * dt;
            let tau_nm1 = ((n_per - 1) as f64) * dt;
            let col_nm1 = mat_to_col.get(&(n_per - 1)).copied();
            let dst_row = &mut rx_data[i * t_trans..(i + 1) * t_trans];
            if let Some(c) = col_nm1 {
                for t in 0..t_trans {
                    let p_t_n = -tau_n * y_slice[t * m + col_n];
                    let p_tp1_nm1 = -tau_nm1 * y_slice[(t + 1) * m + c];
                    dst_row[t] = p_tp1_nm1 - p_t_n - short_rates[t];
                }
            } else if let Some(qi) = ret_q_idx[i] {
                for (t, dst_t) in dst_row.iter_mut().enumerate().take(t_trans) {
                    let p_t_n = -tau_n * y_slice[t * m + col_n];
                    let y_tp1_nm1 = spline_vals[(t + 1) * n_queries + qi];
                    *dst_t = (-tau_nm1 * y_tp1_nm1) - p_t_n - short_rates[t];
                }
            } else {
                return Err(TermstructError::InvalidInput(
                    "missing spline for coarse-maturity excess return".into(),
                ));
            }
        }
        let excess_returns = Matrix::from_row_major(n_ret, t_trans, rx_data)?;

        let mut result = self.fit_from_factors(
            &panel.dates,
            &pca.factors,
            &short_rates,
            &excess_returns,
            &return_maturities_periods,
            dt,
        )?;
        result.pca = Some(pca);

        // Compute observed yield RMSE across panel maturities that lie within 1..=max_maturity_periods
        let fit_slice = result.decomposition.fitted_yields.as_slice();
        let n_out = result.decomposition.fitted_yields.cols();
        let mut sq_err = KahanSum::new();
        let mut count = 0usize;
        for (j, &n_per) in mats.iter().enumerate().take(m) {
            if n_per >= 1 && n_per <= self.config.max_maturity_periods {
                let col_out = n_per - 1;
                for t in 0..t_obs {
                    let diff = y_slice[t * m + j] - fit_slice[t * n_out + col_out];
                    sq_err.add(diff * diff);
                    count += 1;
                }
            }
        }
        result.yield_rmse = if count > 0 {
            (sq_err.value() / (count as f64)).sqrt()
        } else {
            0.0
        };

        Ok(result)
    }

    /// Fits the ACM model directly from pre-extracted pricing factors `X` (`T_obs x K`),
    /// per-period log short rates `r` (`len == T_obs`), and excess log returns `RX` (`N x T`)
    /// at discrete maturities `return_maturities_periods` (`len == N`).
    pub fn fit_from_factors(
        &self,
        dates: &[String],
        factors: &Matrix,
        short_rates: &[f64],
        excess_returns: &Matrix,
        return_maturities_periods: &[usize],
        dt_years: f64,
    ) -> Result<AcmResult> {
        let t_obs = factors.rows();
        let k = factors.cols();
        let n_ret = excess_returns.rows();
        let t_trans = excess_returns.cols();

        if k != self.config.n_factors {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::fit_from_factors (factors cols)".into(),
                expected: format!("K={}", self.config.n_factors),
                actual: format!("{k}"),
            });
        }
        if t_obs < 2 || t_trans + 1 != t_obs {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::fit_from_factors (time transitions)".into(),
                expected: format!("T_obs = T + 1 ({} transitions)", t_obs.saturating_sub(1)),
                actual: format!("T_obs={t_obs}, RX cols={t_trans}"),
            });
        }
        if dates.len() != t_obs || short_rates.len() != t_obs {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::fit_from_factors (dates / short_rates)".into(),
                expected: format!("length {t_obs}"),
                actual: format!("dates={}, short_rates={}", dates.len(), short_rates.len()),
            });
        }
        if return_maturities_periods.len() != n_ret {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::fit_from_factors (return_maturities_periods)".into(),
                expected: format!("length {n_ret}"),
                actual: format!("{}", return_maturities_periods.len()),
            });
        }
        if n_ret < k {
            return Err(TermstructError::InvalidInput(format!(
                "ACM requires N >= K excess-return maturities (got N={n_ret}, K={k})"
            )));
        }
        if return_maturities_periods.iter().any(|&n| n < 2) {
            return Err(TermstructError::InvalidMaturity(
                "all ACM excess-return maturities must be >= 2 periods".into(),
            ));
        }
        if !dt_years.is_finite() || dt_years <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "dt_years must be strictly positive and finite, got {dt_years}"
            )));
        }
        if short_rates.iter().any(|v| !v.is_finite()) {
            return Err(TermstructError::InvalidInput(
                "short_rates contains non-finite values".into(),
            ));
        }
        if t_trans <= 2 * k + 1 {
            return Err(TermstructError::InvalidInput(format!(
                "insufficient time transitions T={t_trans} for 2K+1={} Step 2 regressors",
                2 * k + 1
            )));
        }

        // ====================================================================
        // Step 1: Physical VAR(1) X_{t+1} = mu + Phi X_t + v_{t+1}
        // ====================================================================
        let mut x_minus_aug_data = Vec::with_capacity(t_trans * (k + 1));
        let mut x_plus_data = Vec::with_capacity(t_trans * k);
        let f_slice = factors.as_slice();
        for t in 0..t_trans {
            x_minus_aug_data.push(1.0);
            x_minus_aug_data.extend_from_slice(&f_slice[t * k..(t + 1) * k]);
            x_plus_data.extend_from_slice(&f_slice[(t + 1) * k..(t + 2) * k]);
        }
        // X_minus_aug_t is T x (K + 1); X_plus_t is T x K
        let x_minus_aug_t = Matrix::from_row_major(t_trans, k + 1, x_minus_aug_data)?;
        let x_plus_t = Matrix::from_row_major(t_trans, k, x_plus_data)?;

        // Solve Step 1 VAR(1) via workspace QR without materializing thin Q
        let mut qr1_ws = QrWorkspace::new(t_trans, k + 1, k);
        qr1_ws.factorize_row_major(x_minus_aug_t.as_slice())?;
        let mut psi_t_data = vec![0.0; (k + 1) * k];
        qr1_ws.solve_row_major_into(x_plus_t.as_slice(), k, &mut psi_t_data)?;
        let psi_t = Matrix::from_row_major(k + 1, k, psi_t_data)?;

        let mut mu = Vec::with_capacity(k);
        for j in 0..k {
            mu.push(psi_t.as_slice()[j]);
        }
        let mut phi_data = vec![0.0; k * k];
        for r in 0..k {
            for c in 0..k {
                phi_data[r * k + c] = psi_t.as_slice()[(1 + c) * k + r];
            }
        }
        let phi = Matrix::from_row_major(k, k, phi_data)?;

        // Residuals V_hat (K x T) = (X_plus_t - X_minus_aug_t * psi_t)^T
        let fitted_x_plus = x_minus_aug_t.matmul(&psi_t)?;
        let v_hat_t = x_plus_t.sub(&fitted_x_plus)?;
        let v_hat = v_hat_t.transpose();

        let d1 = match self.config.dof {
            DofCorrection::Mle => 0usize,
            DofCorrection::Unbiased => k + 1,
        };
        let denom1 = (t_trans - d1) as f64;
        let sigma = v_hat.matmul(&v_hat_t)?.scale(1.0 / denom1)?.symmetrize()?;
        let spec_rad = spectral_radius(&phi)?;

        // Short-rate regression: r_t = delta_0 + delta_1^T X_t + eps_t
        let (delta_0, delta_1, short_rate_variance) = if self.config.short_rate_use_full_sample {
            let mut x_all_aug = Vec::with_capacity(t_obs * (k + 1));
            for t in 0..t_obs {
                x_all_aug.push(1.0);
                x_all_aug.extend_from_slice(&f_slice[t * k..(t + 1) * k]);
            }
            let x_all_mat = Matrix::from_row_major(t_obs, k + 1, x_all_aug)?;
            let mut qr_sr = QrWorkspace::new(t_obs, k + 1, 1);
            qr_sr.factorize_row_major(x_all_mat.as_slice())?;
            let mut coef = vec![0.0; k + 1];
            qr_sr.solve_row_major_into(short_rates, 1, &mut coef)?;
            let fitted = x_all_mat.matvec(&coef)?;
            let mut ssr = KahanSum::new();
            for t in 0..t_obs {
                let e = short_rates[t] - fitted[t];
                ssr.add(e * e);
            }
            let denom_sr = match self.config.dof {
                DofCorrection::Mle => t_obs as f64,
                DofCorrection::Unbiased => (t_obs - (k + 1)) as f64,
            };
            (coef[0], coef[1..].to_vec(), ssr.value() / denom_sr)
        } else {
            let r_sub = &short_rates[0..t_trans];
            let mut coef = vec![0.0; k + 1];
            qr1_ws.solve_row_major_into(r_sub, 1, &mut coef)?;
            let fitted = x_minus_aug_t.matvec(&coef)?;
            let mut ssr = KahanSum::new();
            for t in 0..t_trans {
                let e = r_sub[t] - fitted[t];
                ssr.add(e * e);
            }
            (coef[0], coef[1..].to_vec(), ssr.value() / denom1)
        };

        let var_estimate = AcmVarEstimate {
            mu: mu.clone(),
            phi: phi.clone(),
            sigma: sigma.clone(),
            residuals: v_hat.clone(),
            spectral_radius: spec_rad,
            delta_0,
            delta_1: delta_1.clone(),
            short_rate_variance,
        };

        // ====================================================================
        // Step 2: Time-Series Excess Return Regressions
        // RX = a 1^T + beta^T V_hat + c X_- + E
        // ====================================================================
        let p_step2 = 2 * k + 1;
        let mut z_t_data = Vec::with_capacity(t_trans * p_step2);
        let v_t_slice = v_hat_t.as_slice();
        for t in 0..t_trans {
            z_t_data.push(1.0);
            z_t_data.extend_from_slice(&v_t_slice[t * k..(t + 1) * k]);
            z_t_data.extend_from_slice(&f_slice[t * k..(t + 1) * k]);
        }
        let z_t = Matrix::from_row_major(t_trans, p_step2, z_t_data)?;
        let rx_t = excess_returns.transpose(); // T x N

        // Solve Step 2 excess-return regressions via workspace QR without forming thin Q
        let mut qr2_ws = QrWorkspace::new(t_trans, p_step2, n_ret);
        qr2_ws.factorize_row_major(z_t.as_slice())?;
        let mut w_step2_data = vec![0.0; p_step2 * n_ret];
        qr2_ws.solve_row_major_into(rx_t.as_slice(), n_ret, &mut w_step2_data)?;
        let w_step2 = Matrix::from_row_major(p_step2, n_ret, w_step2_data)?;

        let mut intercept_a = Vec::with_capacity(n_ret);
        for i in 0..n_ret {
            intercept_a.push(w_step2.get(0, i)?);
        }
        let beta = w_step2.submatrix(1, k, 0, n_ret)?; // K x N
        let slope_c = w_step2.submatrix(1 + k, k, 0, n_ret)?.transpose(); // N x K

        let fitted_rx_t = z_t.matmul(&w_step2)?;
        let e_hat_t = rx_t.sub(&fitted_rx_t)?;
        let e_hat = e_hat_t.transpose(); // N x T

        let d2 = match self.config.dof {
            DofCorrection::Mle => 0usize,
            DofCorrection::Unbiased => p_step2,
        };
        let denom2 = (t_trans - d2) as f64;
        let e_et = e_hat.matmul(&e_hat_t)?;
        let omega_e_unrestricted = e_et.scale(1.0 / denom2)?.symmetrize()?;
        let sigma_sq = e_et.trace()? / ((n_ret as f64) * denom2);

        // Equation-by-equation R^2 and adjusted R^2 diagnostics over contiguous row slices
        let mut r_squared = Vec::with_capacity(n_ret);
        let mut adj_r_squared = Vec::with_capacity(n_ret);
        let adj_ratio = ((t_trans - 1) as f64) / ((t_trans - p_step2) as f64);
        let rx_slice = excess_returns.as_slice();
        let e_slice = e_hat.as_slice();
        for i in 0..n_ret {
            let rx_row = &rx_slice[i * t_trans..(i + 1) * t_trans];
            let e_row = &e_slice[i * t_trans..(i + 1) * t_trans];
            let mut mean_rx = KahanSum::new();
            for &v in rx_row {
                mean_rx.add(v);
            }
            let mu_rx = mean_rx.value() / (t_trans as f64);
            let mut tss = KahanSum::new();
            for &v in rx_row {
                let dy = v - mu_rx;
                tss.add(dy * dy);
            }
            let rss_val = dot_unrolled(e_row, e_row);
            let r2 = if tss.value() > 1e-30 {
                (1.0 - rss_val / tss.value()).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let adj_r2 = 1.0 - (1.0 - r2) * adj_ratio;
            r_squared.push(r2);
            adj_r_squared.push(adj_r2);
        }

        let excess_return_estimate = AcmExcessReturnEstimate {
            return_maturities_periods: return_maturities_periods.to_vec(),
            intercept_a: intercept_a.clone(),
            beta: beta.clone(),
            slope_c: slope_c.clone(),
            residuals: e_hat.clone(),
            sigma_sq,
            omega_e: omega_e_unrestricted.clone(),
            r_squared,
            adj_r_squared,
        };

        // ====================================================================
        // Step 3: Cross-Sectional Regression for Market Prices of Risk
        // ====================================================================
        let iota_sig2 = match self.config.convexity_mode {
            AcmConvexityMode::IncludeReturnErrorVariance => 1.0,
            AcmConvexityMode::PureFactorConvexity => 0.0,
        };

        // Compute convexity-adjusted intercept a_tilde (len N) using contiguous rows of beta^T
        let beta_t = beta.transpose(); // N x K
        let beta_t_slice = beta_t.as_slice();
        let mut a_tilde = Vec::with_capacity(n_ret);
        let mut sb_buf = vec![0.0; k];
        for (i, &a_i) in intercept_a.iter().enumerate().take(n_ret) {
            let b_i = &beta_t_slice[i * k..(i + 1) * k];
            sigma.matvec_into(b_i, &mut sb_buf)?;
            let b_sig_b = dot_unrolled(b_i, &sb_buf);
            a_tilde.push(a_i + 0.5 * (b_sig_b + iota_sig2 * sigma_sq));
        }

        // Compute M_beta = (beta beta^T)^{-1} beta via Householder QR on beta^T (N x K)
        let qr_beta = Qr::decompose(&beta_t)?;
        let m_beta = qr_beta.solve_ls_mat(&Matrix::identity(n_ret)?)?; // K x N

        let lambda_0 = qr_beta.solve_ls_vec(&a_tilde)?;
        let lambda_1 = qr_beta.solve_ls_mat(&slope_c)?; // K x K

        // Stacked Lambda = [lambda_0, lambda_1] (K x (K + 1))
        let mut lambda_stacked = Matrix::zeros(k, k + 1)?;
        for (r, &l0_r) in lambda_0.iter().enumerate().take(k) {
            lambda_stacked.set(r, 0, l0_r)?;
            for c in 0..k {
                lambda_stacked.set(r, 1 + c, lambda_1.get(r, c)?)?;
            }
        }

        let mu_q: Vec<f64> = mu
            .iter()
            .zip(lambda_0.iter())
            .map(|(&m, &l)| m - l)
            .collect();
        let phi_q = phi.sub(&lambda_1)?;

        let risk_prices = AcmRiskPriceEstimate {
            lambda_0: lambda_0.clone(),
            lambda_1: lambda_1.clone(),
            lambda_stacked: lambda_stacked.clone(),
            mu_q,
            phi_q,
        };

        // ====================================================================
        // Affine Bond-Pricing Recursions (n = 1..=max_maturity_periods)
        // ====================================================================
        let loadings = Self::compute_loadings(
            &mu,
            &phi,
            &sigma,
            delta_0,
            &delta_1,
            &lambda_0,
            &lambda_1,
            sigma_sq,
            self.config.convexity_mode,
            self.config.max_maturity_periods,
        )?;

        // ====================================================================
        // Analytical / Sandwich / Clustered Asymptotic Covariance
        // ====================================================================
        let omega_e_cov = match self.config.covariance_mode {
            AcmCovarianceMode::Homoskedastic => Matrix::identity(n_ret)?.scale(sigma_sq)?,
            AcmCovarianceMode::Heteroskedastic
            | AcmCovarianceMode::NeweyWest { .. }
            | AcmCovarianceMode::Clustered { .. } => omega_e_unrestricted,
        };

        let asymptotic_cov = compute_asymptotic_covariance(
            &x_minus_aug_t,
            &v_hat,
            &e_hat,
            &sigma,
            &beta,
            &m_beta,
            &omega_e_cov,
            sigma_sq,
            &lambda_0,
            &lambda_1,
            iota_sig2,
            self.config.include_convexity_beta_gradient,
            self.config.covariance_mode,
            t_trans,
        )?;

        // ====================================================================
        // Wald Hypothesis Tests
        // ====================================================================
        let wald_tests =
            compute_wald_tests(&lambda_0, &lambda_1, &asymptotic_cov.v_lambda, t_trans)?;

        // ====================================================================
        // Yield Curve & Term Premia Decomposition across 1..=N_max
        // ====================================================================
        let n_out = self.config.max_maturity_periods;
        let maturities_years: Vec<f64> = loadings
            .maturities_periods
            .iter()
            .map(|&n| (n as f64) * dt_years)
            .collect();

        let mut fitted_data = vec![0.0; t_obs * n_out];
        let mut rf_data = vec![0.0; t_obs * n_out];
        let mut tp_data = vec![0.0; t_obs * n_out];
        let mut eh_data = vec![0.0; t_obs * n_out];

        let b_slice = loadings.b.as_slice();
        let b_rf_slice = loadings.b_rf.as_slice();
        // Pre-scale A and B by -1/tau once (eliminates 3 * T_obs * N_max multiplications)
        let mut a_sc = vec![0.0; n_out];
        let mut a_rf_sc = vec![0.0; n_out];
        let mut a_eh_sc = vec![0.0; n_out];
        let mut b_sc = vec![0.0; n_out * k];
        let mut b_rf_sc = vec![0.0; n_out * k];
        for idx in 0..n_out {
            let inv_tau = -1.0 / maturities_years[idx];
            a_sc[idx] = inv_tau * loadings.a[idx];
            a_rf_sc[idx] = inv_tau * loadings.a_rf[idx];
            a_eh_sc[idx] = inv_tau * loadings.a_eh[idx];
            for j in 0..k {
                b_sc[idx * k + j] = inv_tau * b_slice[idx * k + j];
                b_rf_sc[idx * k + j] = inv_tau * b_rf_slice[idx * k + j];
            }
        }
        let decomp_workers = if t_obs >= 1024 {
            resolve_threads(self.config.n_threads, (t_obs / 256).max(1))
        } else {
            1
        };

        let fill_decomp_chunk = |f_chunk: &[f64],
                                 n_rows: usize,
                                 fit_ch: &mut [f64],
                                 rf_ch: &mut [f64],
                                 tp_ch: &mut [f64],
                                 eh_ch: &mut [f64]| {
            if k == 5 {
                for local_t in 0..n_rows {
                    let xt = &f_chunk[local_t * 5..(local_t + 1) * 5];
                    let x0 = xt[0];
                    let x1 = xt[1];
                    let x2 = xt[2];
                    let x3 = xt[3];
                    let x4 = xt[4];
                    let base = local_t * n_out;
                    for idx in 0..n_out {
                        let bo = idx * 5;
                        let y_fit = fmadd(
                            b_sc[bo + 4],
                            x4,
                            fmadd(
                                b_sc[bo + 3],
                                x3,
                                fmadd(
                                    b_sc[bo + 2],
                                    x2,
                                    fmadd(b_sc[bo + 1], x1, fmadd(b_sc[bo], x0, a_sc[idx])),
                                ),
                            ),
                        );
                        let b_rf_x = fmadd(
                            b_rf_sc[bo + 4],
                            x4,
                            fmadd(
                                b_rf_sc[bo + 3],
                                x3,
                                fmadd(
                                    b_rf_sc[bo + 2],
                                    x2,
                                    fmadd(b_rf_sc[bo + 1], x1, b_rf_sc[bo] * x0),
                                ),
                            ),
                        );
                        let y_rf = a_rf_sc[idx] + b_rf_x;
                        let y_eh = a_eh_sc[idx] + b_rf_x;
                        let pos = base + idx;
                        fit_ch[pos] = y_fit;
                        rf_ch[pos] = y_rf;
                        tp_ch[pos] = y_fit - y_rf;
                        eh_ch[pos] = y_eh;
                    }
                }
            } else {
                for local_t in 0..n_rows {
                    let x_t = &f_chunk[local_t * k..(local_t + 1) * k];
                    let base = local_t * n_out;
                    for idx in 0..n_out {
                        let b_row = &b_sc[idx * k..(idx + 1) * k];
                        let b_rf_row = &b_rf_sc[idx * k..(idx + 1) * k];
                        let y_fit = a_sc[idx] + dot_unrolled(b_row, x_t);
                        let b_rf_x = dot_unrolled(b_rf_row, x_t);
                        let y_rf = a_rf_sc[idx] + b_rf_x;
                        let y_eh = a_eh_sc[idx] + b_rf_x;
                        let pos = base + idx;
                        fit_ch[pos] = y_fit;
                        rf_ch[pos] = y_rf;
                        tp_ch[pos] = y_fit - y_rf;
                        eh_ch[pos] = y_eh;
                    }
                }
            }
        };

        if decomp_workers <= 1 {
            fill_decomp_chunk(
                f_slice,
                t_obs,
                &mut fitted_data,
                &mut rf_data,
                &mut tp_data,
                &mut eh_data,
            );
        } else {
            let rows_per_worker = t_obs.div_ceil(decomp_workers);
            let elems_per_worker = rows_per_worker * n_out;
            std::thread::scope(|s| {
                let mut row_start = 0usize;
                for (((fit_ch, rf_ch), tp_ch), eh_ch) in fitted_data
                    .chunks_mut(elems_per_worker)
                    .zip(rf_data.chunks_mut(elems_per_worker))
                    .zip(tp_data.chunks_mut(elems_per_worker))
                    .zip(eh_data.chunks_mut(elems_per_worker))
                {
                    let n_rows = fit_ch.len() / n_out;
                    let f_chunk = &f_slice[row_start * k..(row_start + n_rows) * k];
                    s.spawn(move || {
                        fill_decomp_chunk(f_chunk, n_rows, fit_ch, rf_ch, tp_ch, eh_ch);
                    });
                    row_start += n_rows;
                }
            });
        }

        let decomposition = TermPremiaDecomposition {
            dates: dates.to_vec(),
            maturities_periods: loadings.maturities_periods.clone(),
            maturities_years,
            fitted_yields: Matrix::from_row_major(t_obs, n_out, fitted_data)?,
            risk_neutral_yields: Matrix::from_row_major(t_obs, n_out, rf_data)?,
            term_premia: Matrix::from_row_major(t_obs, n_out, tp_data)?,
            pure_expectations_yields: Some(Matrix::from_row_major(t_obs, n_out, eh_data)?),
        };

        Ok(AcmResult {
            config: self.config.clone(),
            pca: None,
            var_estimate,
            excess_return_estimate,
            risk_prices,
            loadings,
            asymptotic_cov,
            wald_tests,
            decomposition,
            yield_rmse: 0.0,
        })
    }

    /// Runs a multi-core residual bootstrap on a fitted ACM panel result to obtain
    /// finite-sample bootstrap standard errors and percentile confidence intervals
    /// for market prices of risk `(lambda_0, lambda_1)` and maximum-maturity term premia.
    pub fn bootstrap_panel(
        &self,
        panel: &YieldPanel,
        fitted: &AcmResult,
        boot_cfg: &AcmBootstrapConfig,
    ) -> Result<AcmBootstrapResult> {
        if boot_cfg.n_replications < 4 {
            return Err(TermstructError::InvalidInput(
                "AcmBootstrapConfig::n_replications must be >= 4".into(),
            ));
        }
        if !boot_cfg.confidence_level.is_finite()
            || boot_cfg.confidence_level <= 0.0
            || boot_cfg.confidence_level >= 1.0
        {
            return Err(TermstructError::InvalidInput(
                "AcmBootstrapConfig::confidence_level must lie in (0, 1)".into(),
            ));
        }
        let pca = fitted.pca.as_ref().ok_or_else(|| {
            TermstructError::InvalidInput(
                "bootstrap_panel requires an AcmResult fitted via fit_panel".into(),
            )
        })?;
        let dt = panel.frequency.dt_years()?;
        let t_obs = pca.factors.rows();
        let t_trans = t_obs - 1;
        let k = self.config.n_factors;
        let ret_mats = &fitted.excess_return_estimate.return_maturities_periods;
        let n_ret = ret_mats.len();
        let max_ret = ret_mats.iter().copied().max().unwrap_or(0);
        if max_ret < 2 || max_ret > fitted.loadings.a.len() {
            return Err(TermstructError::InvalidInput(format!(
                "bootstrap_panel requires fitted loadings covering max return maturity {max_ret} (have {})",
                fitted.loadings.a.len()
            )));
        }
        let x0 = pca.factors.row(0)?;

        let n_workers = resolve_threads(boot_cfg.n_threads, boot_cfg.n_replications);

        let mut seeds = Vec::with_capacity(n_workers);
        let mut master_rng = Xoshiro256StarStar::seed_from_u64(boot_cfg.seed);
        for _ in 0..n_workers {
            seeds.push(master_rng.clone());
            master_rng.jump();
        }

        let base_chunk = boot_cfg.n_replications / n_workers;
        let remainder = boot_cfg.n_replications % n_workers;

        // Pre-transpose residual matrices once into contiguous row-major (T x K and T x N)
        let v_res_t = fitted.var_estimate.residuals.transpose();
        let e_res_t = fitted.excess_return_estimate.residuals.transpose();
        let v_res_slice = v_res_t.as_slice();
        let e_res_slice = e_res_t.as_slice();
        let phi_ref_slice = fitted.var_estimate.phi.as_slice();
        let mu_ref = &fitted.var_estimate.mu;
        let d0_ref = fitted.var_estimate.delta_0;
        let d1_ref = &fitted.var_estimate.delta_1;
        let load_a = &fitted.loadings.a;
        let load_b_slice = fitted.loadings.b.as_slice();
        let pca_f_slice = pca.factors.as_slice();
        let n_out = self.config.max_maturity_periods;
        let inv_tau_last = -1.0 / ((n_out as f64) * dt);
        let p_step2 = 2 * k + 1;
        let d1_dof = match self.config.dof {
            DofCorrection::Mle => 0usize,
            DofCorrection::Unbiased => k + 1,
        };
        let d2_dof = match self.config.dof {
            DofCorrection::Mle => 0usize,
            DofCorrection::Unbiased => p_step2,
        };
        let denom1 = (t_trans - d1_dof) as f64;
        let denom2 = (t_trans - d2_dof) as f64;
        let iota_sig2 = match self.config.convexity_mode {
            AcmConvexityMode::IncludeReturnErrorVariance => 1.0,
            AcmConvexityMode::PureFactorConvexity => 0.0,
        };
        let sr_full = self.config.short_rate_use_full_sample;

        type BootDraw = (Vec<f64>, Vec<f64>, Vec<f64>); // (lambda_0, vec(lambda_1), max_mat_tp)

        let worker_draws: Vec<Vec<BootDraw>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for (w_idx, mut rng) in seeds.into_iter().enumerate() {
                let count = base_chunk + usize::from(w_idx < remainder);
                let x0_ref = &x0;
                handles.push(s.spawn(move || -> Vec<BootDraw> {
                    let mut local = Vec::with_capacity(count);
                    // Per-worker pre-allocated scratch buffers (zero inner-loop allocations)
                    let mut draw_idx = vec![0usize; t_trans];
                    let mut x_sim = vec![0.0; t_obs * k];
                    let mut r_sim = vec![0.0; t_obs];
                    let mut x_lag = vec![0.0; t_trans * (k + 1)];
                    let mut x_all_aug = vec![0.0; t_obs * (k + 1)];
                    let mut x_plus = vec![0.0; t_trans * k];
                    let mut psi_t = vec![0.0; (k + 1) * k];
                    let mut sr_coef = vec![0.0; k + 1];
                    let mut v_hat_t = vec![0.0; t_trans * k];
                    let mut mu_b = vec![0.0; k];
                    let mut phi_b = vec![0.0; k * k];
                    let mut sigma_b = vec![0.0; k * k];
                    let mut z_t = vec![0.0; t_trans * p_step2];
                    let mut rx_t = vec![0.0; t_trans * n_ret];
                    let mut w2 = vec![0.0; p_step2 * n_ret];
                    let mut beta_t = vec![0.0; n_ret * k];
                    let mut rhs3 = vec![0.0; n_ret * (k + 1)];
                    let mut lam_stacked = vec![0.0; k * (k + 1)];
                    let mut mu_q = vec![0.0; k];
                    let mut phi_q = vec![0.0; k * k];
                    let mut sb_buf = vec![0.0; k];
                    let mut b_prev = vec![0.0; k];
                    let mut b_cur = vec![0.0; k];
                    let mut b_rf_prev = vec![0.0; k];
                    let mut b_rf_cur = vec![0.0; k];
                    let mut b_diff = vec![0.0; k];
                    let mut qr1 = QrWorkspace::new(t_trans, k + 1, k);
                    let mut qr_sr_full = if sr_full {
                        Some(QrWorkspace::new(t_obs, k + 1, 1))
                    } else {
                        None
                    };
                    let mut qr2 = QrWorkspace::new(t_trans, p_step2, n_ret);
                    let mut qr3 = QrWorkspace::new(n_ret, k, k + 1);

                    'draw_loop: for _ in 0..count {
                        // 1. Simulate factor path & short rates with resampled joint residuals
                        x_sim[0..k].copy_from_slice(x0_ref);
                        for t in 0..t_trans {
                            let Ok(idx) = rng.next_usize(t_trans) else {
                                continue 'draw_loop;
                            };
                            draw_idx[t] = idx;
                            let v_row = &v_res_slice[idx * k..(idx + 1) * k];
                            let (prev_part, next_part) = x_sim.split_at_mut((t + 1) * k);
                            let x_prev = &prev_part[t * k..(t + 1) * k];
                            let x_next = &mut next_part[0..k];
                            for j in 0..k {
                                let phi_row = &phi_ref_slice[j * k..(j + 1) * k];
                                let px = dot_unrolled(phi_row, x_prev);
                                x_next[j] = mu_ref[j] + px + v_row[j];
                            }
                        }
                        for t in 0..t_obs {
                            let xt = &x_sim[t * k..(t + 1) * k];
                            r_sim[t] = d0_ref + dot_unrolled(d1_ref, xt);
                        }

                        // 2. Build simulated excess returns directly in T x N row-major layout
                        for t in 0..t_trans {
                            let xt = &x_sim[t * k..(t + 1) * k];
                            let xtp1 = &x_sim[(t + 1) * k..(t + 2) * k];
                            let e_row =
                                &e_res_slice[draw_idx[t] * n_ret..(draw_idx[t] + 1) * n_ret];
                            let rt = r_sim[t];
                            let dst_row = &mut rx_t[t * n_ret..(t + 1) * n_ret];
                            for (i, &n_per) in ret_mats.iter().enumerate() {
                                let bn = &load_b_slice[(n_per - 1) * k..n_per * k];
                                let bnm1 = &load_b_slice[(n_per - 2) * k..(n_per - 1) * k];
                                let p_t_n = load_a[n_per - 1] + dot_unrolled(bn, xt);
                                let p_tp1_nm1 = load_a[n_per - 2] + dot_unrolled(bnm1, xtp1);
                                dst_row[i] = (p_tp1_nm1 - p_t_n - rt) + e_row[i];
                            }
                        }

                        // 3. Step 1: VAR(1) & short-rate regression via workspace QR
                        for t in 0..t_trans {
                            let dst = &mut x_lag[t * (k + 1)..(t + 1) * (k + 1)];
                            dst[0] = 1.0;
                            dst[1..].copy_from_slice(&x_sim[t * k..(t + 1) * k]);
                            x_plus[t * k..(t + 1) * k]
                                .copy_from_slice(&x_sim[(t + 1) * k..(t + 2) * k]);
                        }
                        if qr1.factorize_row_major(&x_lag).is_err() {
                            continue 'draw_loop;
                        }
                        if qr1.solve_row_major_into(&x_plus, k, &mut psi_t).is_err() {
                            continue 'draw_loop;
                        }
                        mu_b.copy_from_slice(&psi_t[0..k]);
                        for r in 0..k {
                            for c in 0..k {
                                phi_b[r * k + c] = psi_t[(1 + c) * k + r];
                            }
                        }
                        // Compute V_hat_t = X_plus - X_lag * psi_t and Sigma = V^T V / denom1
                        sigma_b.fill(0.0);
                        for t in 0..t_trans {
                            let x_row = &x_lag[t * (k + 1)..(t + 1) * (k + 1)];
                            let xp_row = &x_plus[t * k..(t + 1) * k];
                            let vh_row = &mut v_hat_t[t * k..(t + 1) * k];
                            vh_row.copy_from_slice(xp_row);
                            for p in 0..(k + 1) {
                                let xp = x_row[p];
                                if xp != 0.0 {
                                    axpy_unrolled(-xp, &psi_t[p * k..(p + 1) * k], vh_row);
                                }
                            }
                            for r in 0..k {
                                let vr = vh_row[r];
                                if vr != 0.0 {
                                    axpy_unrolled(
                                        vr,
                                        &vh_row[r..k],
                                        &mut sigma_b[r * k + r..(r + 1) * k],
                                    );
                                }
                            }
                        }
                        let inv_d1 = 1.0 / denom1;
                        for r in 0..k {
                            sigma_b[r * k + r] *= inv_d1;
                            for c in (r + 1)..k {
                                let val = sigma_b[r * k + c] * inv_d1;
                                sigma_b[r * k + c] = val;
                                sigma_b[c * k + r] = val;
                            }
                        }

                        if let Some(ref mut qr_full) = qr_sr_full {
                            for t in 0..t_obs {
                                let dst = &mut x_all_aug[t * (k + 1)..(t + 1) * (k + 1)];
                                dst[0] = 1.0;
                                dst[1..].copy_from_slice(&x_sim[t * k..(t + 1) * k]);
                            }
                            if qr_full.factorize_row_major(&x_all_aug).is_err()
                                || qr_full
                                    .solve_row_major_into(&r_sim, 1, &mut sr_coef)
                                    .is_err()
                            {
                                continue 'draw_loop;
                            }
                        } else if qr1
                            .solve_row_major_into(&r_sim[0..t_trans], 1, &mut sr_coef)
                            .is_err()
                        {
                            continue 'draw_loop;
                        }
                        let delta_0_b = sr_coef[0];
                        let delta_1_b = &sr_coef[1..=k];

                        // 4. Step 2: Excess return regression Z_t -> RX_t
                        for t in 0..t_trans {
                            let dst = &mut z_t[t * p_step2..(t + 1) * p_step2];
                            dst[0] = 1.0;
                            dst[1..=k].copy_from_slice(&v_hat_t[t * k..(t + 1) * k]);
                            dst[(1 + k)..].copy_from_slice(&x_sim[t * k..(t + 1) * k]);
                        }
                        if qr2.factorize_row_major(&z_t).is_err()
                            || qr2.solve_row_major_into(&rx_t, n_ret, &mut w2).is_err()
                        {
                            continue 'draw_loop;
                        }

                        // Compute scalar sigma_sq = ||RX_t - Z_t * w2||_F^2 / (N * denom2)
                        let mut rss_total = KahanSum::new();
                        for t in 0..t_trans {
                            let z_row = &z_t[t * p_step2..(t + 1) * p_step2];
                            let rx_row = &rx_t[t * n_ret..(t + 1) * n_ret];
                            for i in 0..n_ret {
                                let mut fit_ti = 0.0_f64;
                                for p in 0..p_step2 {
                                    fit_ti += z_row[p] * w2[p * n_ret + i];
                                }
                                let err = rx_row[i] - fit_ti;
                                rss_total.add(err * err);
                            }
                        }
                        let sigma_sq_b = rss_total.value() / ((n_ret as f64) * denom2);

                        // 5. Step 3: Cross-sectional regression for [lambda_0, lambda_1]
                        for i in 0..n_ret {
                            let b_row = &mut beta_t[i * k..(i + 1) * k];
                            for r in 0..k {
                                b_row[r] = w2[(1 + r) * n_ret + i];
                            }
                            for r in 0..k {
                                sb_buf[r] = dot_unrolled(&sigma_b[r * k..(r + 1) * k], b_row);
                            }
                            let quad = dot_unrolled(b_row, &sb_buf);
                            let rhs_row = &mut rhs3[i * (k + 1)..(i + 1) * (k + 1)];
                            rhs_row[0] = w2[i] + 0.5 * (quad + iota_sig2 * sigma_sq_b);
                            for c in 0..k {
                                rhs_row[1 + c] = w2[(1 + k + c) * n_ret + i];
                            }
                        }
                        if qr3.factorize_row_major(&beta_t).is_err()
                            || qr3
                                .solve_row_major_into(&rhs3, k + 1, &mut lam_stacked)
                                .is_err()
                        {
                            continue 'draw_loop;
                        }
                        if lam_stacked.iter().any(|v| !v.is_finite()) {
                            continue 'draw_loop;
                        }

                        let mut l0_vec = Vec::with_capacity(k);
                        for r in 0..k {
                            let l0r = lam_stacked[r * (k + 1)];
                            l0_vec.push(l0r);
                            mu_q[r] = mu_b[r] - l0r;
                            for c in 0..k {
                                phi_q[r * k + c] =
                                    phi_b[r * k + c] - lam_stacked[r * (k + 1) + 1 + c];
                            }
                        }

                        // 6. Affine recursion to n_out in-place (zero allocations)
                        let mut a_prev = -delta_0_b;
                        let mut a_rf_prev = -delta_0_b;
                        for j in 0..k {
                            let d = -delta_1_b[j];
                            b_prev[j] = d;
                            b_rf_prev[j] = d;
                        }
                        for _ in 2..=n_out {
                            for r in 0..k {
                                sb_buf[r] = dot_unrolled(&sigma_b[r * k..(r + 1) * k], &b_prev);
                            }
                            let quad = dot_unrolled(&b_prev, &sb_buf);
                            a_prev = a_prev
                                + dot_unrolled(&b_prev, &mu_q)
                                + 0.5 * (quad + iota_sig2 * sigma_sq_b)
                                - delta_0_b;
                            for j in 0..k {
                                let mut s = 0.0_f64;
                                for r in 0..k {
                                    s += phi_q[r * k + j] * b_prev[r];
                                }
                                b_cur[j] = s - delta_1_b[j];
                            }
                            b_prev.copy_from_slice(&b_cur);

                            for r in 0..k {
                                sb_buf[r] = dot_unrolled(&sigma_b[r * k..(r + 1) * k], &b_rf_prev);
                            }
                            let quad_rf = dot_unrolled(&b_rf_prev, &sb_buf);
                            a_rf_prev = a_rf_prev
                                + dot_unrolled(&b_rf_prev, &mu_b)
                                + 0.5 * (quad_rf + iota_sig2 * sigma_sq_b)
                                - delta_0_b;
                            for j in 0..k {
                                let mut s = 0.0_f64;
                                for r in 0..k {
                                    s += phi_b[r * k + j] * b_rf_prev[r];
                                }
                                b_rf_cur[j] = s - delta_1_b[j];
                            }
                            b_rf_prev.copy_from_slice(&b_rf_cur);
                        }

                        let a_diff = a_prev - a_rf_prev;
                        if !a_diff.is_finite()
                            || a_diff.abs() > 1e4
                            || b_prev.iter().any(|v| !v.is_finite() || v.abs() > 1e4)
                            || b_rf_prev.iter().any(|v| !v.is_finite() || v.abs() > 1e4)
                        {
                            continue 'draw_loop;
                        }
                        for j in 0..k {
                            b_diff[j] = b_prev[j] - b_rf_prev[j];
                        }
                        let mut tp_hist = Vec::with_capacity(t_obs);
                        for t in 0..t_obs {
                            let xt_obs = &pca_f_slice[t * k..(t + 1) * k];
                            tp_hist.push(inv_tau_last * (a_diff + dot_unrolled(&b_diff, xt_obs)));
                        }
                        // Column-major vec(lambda_1)
                        let mut l1_vec = Vec::with_capacity(k * k);
                        for c in 0..k {
                            for r in 0..k {
                                l1_vec.push(lam_stacked[r * (k + 1) + 1 + c]);
                            }
                        }
                        local.push((l0_vec, l1_vec, tp_hist));
                    }
                    local
                }));
            }
            let mut out = Vec::with_capacity(n_workers);
            for h in handles {
                if let Ok(v) = h.join() {
                    out.push(v);
                }
            }
            out
        });

        let mut draws: Vec<BootDraw> = Vec::new();
        for chunk in worker_draws {
            draws.extend(chunk);
        }
        let n_valid = draws.len();
        if n_valid < 2 {
            return Err(TermstructError::ConvergenceFailure {
                algorithm: "AcmModel::bootstrap_panel".into(),
                iterations: boot_cfg.n_replications,
                detail: "fewer than 2 valid bootstrap draws completed".into(),
            });
        }

        let alpha = 1.0 - boot_cfg.confidence_level;
        let q_lo = 0.5 * alpha;
        let q_hi = 1.0 - 0.5 * alpha;

        let summarize = |vals: &mut [f64]| -> (f64, f64, f64) {
            let n = vals.len();
            let mut mean = KahanSum::new();
            for &v in vals.iter() {
                mean.add(v);
            }
            let mu = mean.value() / (n as f64);
            let mut ssq = KahanSum::new();
            for &v in vals.iter() {
                let d = v - mu;
                ssq.add(d * d);
            }
            let se = (ssq.value() / ((n - 1) as f64)).sqrt();
            vals.sort_by(|a, b| a.total_cmp(b));
            let lo_idx = ((q_lo * ((n - 1) as f64)).floor() as usize).min(n - 1);
            let hi_idx = ((q_hi * ((n - 1) as f64)).ceil() as usize).min(n - 1);
            (se, vals[lo_idx], vals[hi_idx])
        };

        let mut se_lambda_0 = Vec::with_capacity(k);
        let mut ci_low_lambda_0 = Vec::with_capacity(k);
        let mut ci_high_lambda_0 = Vec::with_capacity(k);
        for j in 0..k {
            let mut buf: Vec<f64> = draws.iter().map(|d| d.0[j]).collect();
            let (se, lo, hi) = summarize(&mut buf);
            se_lambda_0.push(se);
            ci_low_lambda_0.push(lo);
            ci_high_lambda_0.push(hi);
        }

        let mut se_lambda_1 = Matrix::zeros(k, k)?;
        for c in 0..k {
            for r in 0..k {
                let idx = c * k + r;
                let mut buf: Vec<f64> = draws.iter().map(|d| d.1[idx]).collect();
                let (se, _, _) = summarize(&mut buf);
                se_lambda_1.set(r, c, se)?;
            }
        }

        let mut max_maturity_tp_se = Vec::with_capacity(t_obs);
        let mut max_maturity_tp_ci_low = Vec::with_capacity(t_obs);
        let mut max_maturity_tp_ci_high = Vec::with_capacity(t_obs);
        for t in 0..t_obs {
            let mut buf: Vec<f64> = draws.iter().map(|d| d.2[t]).collect();
            let (se, lo, hi) = summarize(&mut buf);
            max_maturity_tp_se.push(se);
            max_maturity_tp_ci_low.push(lo);
            max_maturity_tp_ci_high.push(hi);
        }

        Ok(AcmBootstrapResult {
            n_valid,
            se_lambda_0,
            ci_low_lambda_0,
            ci_high_lambda_0,
            se_lambda_1,
            max_maturity_tp_se,
            max_maturity_tp_ci_low,
            max_maturity_tp_ci_high,
        })
    }

    /// Runs a parallel permutation test of excess-return predictability (`H_0: lambda_1 = 0`),
    /// permuting lagged predictor dates `X_-` relative to `(RX, V_hat)` to obtain an exact
    /// finite-sample permutation p-value (using `self.config.n_threads`).
    pub fn permutation_test(
        &self,
        fitted: &AcmResult,
        factors: &Matrix,
        excess_returns: &Matrix,
        n_permutations: usize,
        seed: u64,
    ) -> Result<AcmPermutationResult> {
        self.permutation_test_with_threads(
            fitted,
            factors,
            excess_returns,
            n_permutations,
            seed,
            self.config.n_threads,
        )
    }

    /// Runs a multi-core permutation test of `H_0: lambda_1 = 0` with an explicit worker
    /// thread count (`0` queries `std::thread::available_parallelism`) and zero inner-loop
    /// heap allocations.
    pub fn permutation_test_with_threads(
        &self,
        fitted: &AcmResult,
        factors: &Matrix,
        excess_returns: &Matrix,
        n_permutations: usize,
        seed: u64,
        n_threads: usize,
    ) -> Result<AcmPermutationResult> {
        if n_permutations == 0 {
            return Err(TermstructError::InvalidInput(
                "permutation_test requires n_permutations >= 1".into(),
            ));
        }
        let k = self.config.n_factors;
        let t_trans = excess_returns.cols();
        let n_ret = excess_returns.rows();
        if factors.cols() != k || factors.rows() != t_trans + 1 {
            return Err(TermstructError::DimensionMismatch {
                context: "AcmModel::permutation_test".into(),
                expected: format!("factors {}x{k}", t_trans + 1),
                actual: format!("factors {}x{}", factors.rows(), factors.cols()),
            });
        }

        let observed_stat = fitted.wald_tests.lambda_1_stat;
        let v11 = fitted
            .asymptotic_cov
            .v_lambda
            .submatrix(k, k * k, k, k * k)?;
        let (chol_11, inv_d11) = equilibrated_cholesky_and_scale(&v11)?;
        let beta_t = fitted.excess_return_estimate.beta.transpose();
        // Precompute M_beta = (beta beta^T)^{-1} beta (K x N) once so each permutation does a single K x N * N x K matmul!
        let m_beta = Qr::decompose(&beta_t)?.solve_ls_mat(&Matrix::identity(n_ret)?)?;
        let m_beta_slice = m_beta.as_slice();

        let v_hat_t = fitted.var_estimate.residuals.transpose(); // T x K
        let rx_t = excess_returns.transpose(); // T x N
        let rx_t_slice = rx_t.as_slice();

        let n_workers = resolve_threads(n_threads, n_permutations);

        let mut seeds = Vec::with_capacity(n_workers);
        let mut master_rng = Xoshiro256StarStar::seed_from_u64(seed);
        for _ in 0..n_workers {
            seeds.push(master_rng.clone());
            master_rng.jump();
        }
        let base_chunk = n_permutations / n_workers;
        let remainder = n_permutations % n_workers;

        let exceed_counts: Vec<usize> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_workers);
            for (w_idx, mut rng) in seeds.into_iter().enumerate() {
                let count = base_chunk + usize::from(w_idx < remainder);
                let f_slice = factors.as_slice();
                let vt_slice = v_hat_t.as_slice();
                let chol_ref = &chol_11;
                let inv_d_ref = &inv_d11;
                handles.push(s.spawn(move || -> usize {
                    let mut exceed = 0usize;
                    let mut perm: Vec<usize> = (0..t_trans).collect();
                    let p_step2 = 2 * k + 1;
                    let mut z_data = vec![0.0; t_trans * p_step2];
                    let mut w2_buf = vec![0.0; p_step2 * n_ret];
                    let mut vec_l1 = vec![0.0; k * k];
                    let mut y_work = vec![0.0; k * k];
                    let mut qr2 = QrWorkspace::new(t_trans, p_step2, n_ret);

                    for _ in 0..count {
                        rng.shuffle(&mut perm);
                        for (t, &pt) in perm.iter().enumerate() {
                            let dst = &mut z_data[t * p_step2..(t + 1) * p_step2];
                            dst[0] = 1.0;
                            dst[1..=k].copy_from_slice(&vt_slice[t * k..(t + 1) * k]);
                            dst[(1 + k)..].copy_from_slice(&f_slice[pt * k..(pt + 1) * k]);
                        }
                        if qr2.factorize_row_major(&z_data).is_err()
                            || qr2
                                .solve_row_major_into(rx_t_slice, n_ret, &mut w2_buf)
                                .is_err()
                        {
                            continue;
                        }
                        // lambda_1_perm = M_beta (K x N) * slope_c_perm (N x K)
                        // where slope_c_perm[i, c] = w2_buf[(1 + k + c) * n_ret + i]
                        // Store equilibrated z = D^{-1} vec(lambda_1_perm) directly
                        for c in 0..k {
                            let w_row = &w2_buf[(1 + k + c) * n_ret..(2 + k + c) * n_ret];
                            for r in 0..k {
                                let m_row = &m_beta_slice[r * n_ret..(r + 1) * n_ret];
                                let idx = c * k + r;
                                vec_l1[idx] = dot_unrolled(m_row, w_row) * inv_d_ref[idx];
                            }
                        }
                        if equilibrated_solve_lower_into(chol_ref, &vec_l1, &mut y_work).is_ok() {
                            let stat = (t_trans as f64) * dot_unrolled(&y_work, &y_work);
                            if stat >= observed_stat {
                                exceed += 1;
                            }
                        }
                    }
                    exceed
                }));
            }
            let mut out = Vec::with_capacity(n_workers);
            for h in handles {
                if let Ok(c) = h.join() {
                    out.push(c);
                }
            }
            out
        });

        let total_exceed: usize = exceed_counts.into_iter().sum();
        let p_value = ((1 + total_exceed) as f64) / ((1 + n_permutations) as f64);

        Ok(AcmPermutationResult {
            observed_stat,
            p_value,
            n_permutations,
        })
    }
}

/// Computes Bartlett-kernel HAC or time-block clustered long-run covariance `(1/T) sum g_t g_t^T + ...`
/// for a `T x D` zero-mean score matrix `scores`.
fn score_long_run_covariance(scores: &Matrix, mode: AcmCovarianceMode) -> Result<Matrix> {
    let t_trans = scores.rows();
    let d = scores.cols();
    let t_f = t_trans as f64;

    match mode {
        AcmCovarianceMode::NeweyWest { lags } => {
            let max_lag = lags.min(t_trans.saturating_sub(1));
            let mut s = scores.transpose().matmul(scores)?.scale(1.0 / t_f)?;
            let sc = scores.as_slice();
            let mut gamma_ell = vec![0.0; d * d];
            for ell in 1..=max_lag {
                let weight = 1.0 - (ell as f64) / ((max_lag + 1) as f64);
                gamma_ell.fill(0.0);
                for t in ell..t_trans {
                    let row_t = &sc[t * d..(t + 1) * d];
                    let row_lag = &sc[(t - ell) * d..(t - ell + 1) * d];
                    for i in 0..d {
                        let dst = &mut gamma_ell[i * d..(i + 1) * d];
                        axpy_unrolled(row_t[i], row_lag, dst);
                        axpy_unrolled(row_lag[i], row_t, dst);
                    }
                }
                let scale = weight / t_f;
                let s_mut = s.as_mut_slice();
                axpy_unrolled(scale, &gamma_ell, s_mut);
            }
            s.symmetrize()
        }
        AcmCovarianceMode::Clustered { cluster_size } => {
            let c_size = cluster_size.max(1);
            let n_clusters = t_trans.div_ceil(c_size);
            let dof_scale = if n_clusters > 1 {
                (n_clusters as f64) / ((n_clusters - 1) as f64)
            } else {
                1.0
            };
            let sc = scores.as_slice();
            let mut acc = vec![0.0; d * d];
            let mut c_sum = vec![0.0; d];
            for g in 0..n_clusters {
                let start = g * c_size;
                let end = ((g + 1) * c_size).min(t_trans);
                c_sum.fill(0.0);
                for t in start..end {
                    let row = &sc[t * d..(t + 1) * d];
                    axpy_unrolled(1.0, row, &mut c_sum);
                }
                for i in 0..d {
                    axpy_unrolled(c_sum[i], &c_sum, &mut acc[i * d..(i + 1) * d]);
                }
            }
            Matrix::from_row_major(d, d, acc)?
                .scale(dof_scale / t_f)?
                .symmetrize()
        }
        AcmCovarianceMode::Homoskedastic | AcmCovarianceMode::Heteroskedastic => scores
            .transpose()
            .matmul(scores)?
            .scale(1.0 / t_f)?
            .symmetrize(),
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_asymptotic_covariance(
    x_minus_aug_t: &Matrix,
    v_hat: &Matrix,
    e_hat: &Matrix,
    sigma: &Matrix,
    beta: &Matrix,
    m_beta: &Matrix,
    omega_e: &Matrix,
    sigma_sq: f64,
    lambda_0: &[f64],
    lambda_1: &Matrix,
    iota_sig2: f64,
    include_convexity_beta_gradient: bool,
    cov_mode: AcmCovarianceMode,
    t_trans: usize,
) -> Result<AcmAsymptoticCovariance> {
    let k = sigma.rows();
    let n_ret = beta.cols();
    let d_total = k * (k + 1);
    let t_f = t_trans as f64;

    // Gamma_X = (1/T) X_tilde_- X_tilde_-^T ((K+1) x (K+1))
    // Gamma_V = (1/T) V_hat V_hat^T (K x K) — Step 2 OLS regressor Gram matrix
    // (equals Sigma under DofCorrection::Mle; prevents finite-sample DoF inversion bias under Unbiased)
    let gamma_x = x_minus_aug_t
        .transpose()
        .matmul(x_minus_aug_t)?
        .scale(1.0 / t_f)?
        .symmetrize()?;
    let gamma_x_inv = Cholesky::decompose(&gamma_x)?.inverse()?;
    let gamma_v = v_hat
        .matmul(&v_hat.transpose())?
        .scale(1.0 / t_f)?
        .symmetrize()?;
    let gamma_v_inv = Cholesky::decompose(&gamma_v)?.inverse()?;

    // Build J_beta (K(K+1) x NK)
    let beta_t_sigma = beta.transpose().matmul(sigma)?; // N x K
    let mut j_beta = Matrix::zeros(d_total, n_ret * k)?;
    for (factor_idx, &l0_f) in lambda_0.iter().enumerate().take(k) {
        let mut g_diag = vec![0.0; n_ret];
        for (i, gd_i) in g_diag.iter_mut().enumerate().take(n_ret) {
            let conv_term = if include_convexity_beta_gradient {
                beta_t_sigma.get(i, factor_idx)?
            } else {
                0.0
            };
            *gd_i = conv_term - l0_f;
        }
        let col_offset = factor_idx * n_ret;
        for r in 0..k {
            for (i, &gd_i) in g_diag.iter().enumerate().take(n_ret) {
                j_beta.set(r, col_offset + i, m_beta.get(r, i)? * gd_i)?;
            }
        }
    }
    let neg_l1t_kron_m = lambda_1.transpose().kronecker(m_beta)?.scale(-1.0)?;
    for r in 0..(k * k) {
        for c in 0..(n_ret * k) {
            j_beta.set(k + r, c, neg_l1t_kron_m.get(r, c)?)?;
        }
    }

    let is_sandwich = matches!(
        cov_mode,
        AcmCovarianceMode::NeweyWest { .. } | AcmCovarianceMode::Clustered { .. }
    );

    let (v_var, v_ex, v_beta) = if is_sandwich {
        // Sandwich / HAC / Clustered blocks from per-period score outer products
        let eye_k = Matrix::identity(k)?;
        let eye_n = Matrix::identity(n_ret)?;
        let bread_x = gamma_x_inv.kronecker(&eye_k)?; // K(K+1) x K(K+1)
        let bread_v = gamma_v_inv.kronecker(&eye_n)?; // KN x KN
        let m_e = m_beta.matmul(e_hat)?; // K x T

        let mut scores_var = Vec::with_capacity(t_trans * d_total);
        let mut scores_ex = Vec::with_capacity(t_trans * d_total);
        let mut scores_beta = Vec::with_capacity(t_trans * k * n_ret);

        for t in 0..t_trans {
            let xt = x_minus_aug_t.row(t)?; // len K + 1
            for &xj in &xt {
                for r in 0..k {
                    scores_var.push(xj * v_hat.get(r, t)?);
                    scores_ex.push(xj * m_e.get(r, t)?);
                }
            }
            for r in 0..k {
                let vr = v_hat.get(r, t)?;
                for i in 0..n_ret {
                    scores_beta.push(vr * e_hat.get(i, t)?);
                }
            }
        }

        let s_var = score_long_run_covariance(
            &Matrix::from_row_major(t_trans, d_total, scores_var)?,
            cov_mode,
        )?;
        let s_ex = score_long_run_covariance(
            &Matrix::from_row_major(t_trans, d_total, scores_ex)?,
            cov_mode,
        )?;
        let s_beta = score_long_run_covariance(
            &Matrix::from_row_major(t_trans, k * n_ret, scores_beta)?,
            cov_mode,
        )?;

        let vv = bread_x
            .matmul(&s_var)?
            .matmul(&bread_x.transpose())?
            .symmetrize()?;
        let vex = bread_x
            .matmul(&s_ex)?
            .matmul(&bread_x.transpose())?
            .symmetrize()?;
        let jb_bread = j_beta.matmul(&bread_v)?;
        let vb = jb_bread
            .matmul(&s_beta)?
            .matmul(&jb_bread.transpose())?
            .symmetrize()?;
        (vv, vex, vb)
    } else {
        // Analytical Gaussian ACM (2013) Theorem 1 blocks
        let vv = gamma_x_inv.kronecker(sigma)?.symmetrize()?;
        let m_omega_mt = m_beta
            .matmul(omega_e)?
            .matmul(&m_beta.transpose())?
            .symmetrize()?;
        let vex = gamma_x_inv.kronecker(&m_omega_mt)?.symmetrize()?;
        let sig_inv_kron_omega = gamma_v_inv.kronecker(omega_e)?;
        let vb = j_beta
            .matmul(&sig_inv_kron_omega)?
            .matmul(&j_beta.transpose())?
            .symmetrize()?;
        (vv, vex, vb)
    };

    // Block 4: V_Sigma (top-left K x K block only)
    // Using exact identity: (1/4) B* (I + K_{K,K}) (Sigma \otimes Sigma) B*^T has (i,j) = 0.5 * (beta_i^T Sigma beta_j)^2
    let mut b_sig_b_sq = Matrix::zeros(n_ret, n_ret)?;
    let b_t_sig_b = beta_t_sigma.matmul(beta)?; // N x N, (i,j) = beta_i^T Sigma beta_j
    for i in 0..n_ret {
        for j in 0..n_ret {
            let val = b_t_sig_b.get(i, j)?;
            b_sig_b_sq.set(i, j, 0.5 * val * val)?;
        }
    }
    let v_sigma_00 = m_beta
        .matmul(&b_sig_b_sq)?
        .matmul(&m_beta.transpose())?
        .symmetrize()?;
    let mut v_sigma = Matrix::zeros(d_total, d_total)?;
    for r in 0..k {
        for c in 0..k {
            v_sigma.set(r, c, v_sigma_00.get(r, c)?)?;
        }
    }

    // Block 5: V_{sigma^2} (top-left K x K block only, when iota_sig2 == 1)
    // Exact Gaussian variance of tr(E E^T)/(N T) under e_t ~ N(0, Omega_E) is 2*tr(Omega_E^2)/(N^2 T),
    // giving (1/4)*2*tr(Omega_E^2)/N^2 = ||Omega_E||_F^2 / (2 N^2).
    // Reduces identically to sigma^4 / (2 N) under homoskedastic Omega_E = sigma^2 I_N.
    let mut v_sigma_sq = Matrix::zeros(d_total, d_total)?;
    if iota_sig2 > 0.0 {
        let ones = vec![1.0; n_ret];
        let m_ones = m_beta.matvec(&ones)?; // len K
        let n_f = n_ret as f64;
        let factor = if matches!(cov_mode, AcmCovarianceMode::Homoskedastic) {
            iota_sig2 * sigma_sq * sigma_sq / (2.0 * n_f)
        } else {
            let tr_omega_sq = omega_e.frobenius_norm().powi(2);
            iota_sig2 * tr_omega_sq / (2.0 * n_f * n_f)
        };
        for r in 0..k {
            for c in 0..k {
                v_sigma_sq.set(r, c, factor * m_ones[r] * m_ones[c])?;
            }
        }
    }

    let v_lambda = v_var
        .add(&v_ex)?
        .add(&v_beta)?
        .add(&v_sigma)?
        .add(&v_sigma_sq)?
        .symmetrize()?;
    let cov_lambda = v_lambda.scale(1.0 / t_f)?;

    let mut se_lambda_0 = Vec::with_capacity(k);
    let mut z_lambda_0 = Vec::with_capacity(k);
    let mut p_lambda_0 = Vec::with_capacity(k);
    for (r, &l0_r) in lambda_0.iter().enumerate().take(k) {
        let se = cov_lambda.get(r, r)?.max(0.0).sqrt();
        let z = if se > 1e-30 { l0_r / se } else { 0.0 };
        let pv = (2.0 * normal_sf(z.abs())).clamp(0.0, 1.0);
        se_lambda_0.push(se);
        z_lambda_0.push(z);
        p_lambda_0.push(pv);
    }
    let mut se_lambda_1 = Matrix::zeros(k, k)?;
    let mut z_lambda_1 = Matrix::zeros(k, k)?;
    let mut p_lambda_1 = Matrix::zeros(k, k)?;
    for c in 0..k {
        for r in 0..k {
            let idx = k + c * k + r;
            let se = cov_lambda.get(idx, idx)?.max(0.0).sqrt();
            let val = lambda_1.get(r, c)?;
            let z = if se > 1e-30 { val / se } else { 0.0 };
            let pv = (2.0 * normal_sf(z.abs())).clamp(0.0, 1.0);
            se_lambda_1.set(r, c, se)?;
            z_lambda_1.set(r, c, z)?;
            p_lambda_1.set(r, c, pv)?;
        }
    }

    Ok(AcmAsymptoticCovariance {
        v_lambda,
        cov_lambda,
        v_var,
        v_ex,
        v_beta,
        v_sigma,
        v_sigma_sq,
        se_lambda_0,
        se_lambda_1,
        z_lambda_0,
        p_lambda_0,
        z_lambda_1,
        p_lambda_1,
    })
}

/// Symmetrically diagonally equilibrates SPD matrix `V` into correlation-scaled
/// `C = D^{-1} V D^{-1}` (`D_ii = sqrt(V_ii)`) and computes its Cholesky factor `L`,
/// reducing condition numbers from ~`1e16` down to `O(1)` for Wald statistics.
fn equilibrated_cholesky_and_scale(v: &Matrix) -> Result<(Cholesky, Vec<f64>)> {
    let n = v.rows();
    if v.cols() != n || n == 0 {
        return Err(TermstructError::DimensionMismatch {
            context: "acm::equilibrated_cholesky_and_scale".into(),
            expected: "non-empty square matrix".into(),
            actual: format!("{}x{}", v.rows(), v.cols()),
        });
    }
    let mut inv_d = Vec::with_capacity(n);
    for i in 0..n {
        let diag = v.get(i, i)?;
        if !diag.is_finite() || diag <= 0.0 {
            return Err(TermstructError::NotPositiveDefinite {
                context: "acm::equilibrated_cholesky_and_scale".into(),
                index: i,
                value: diag,
            });
        }
        inv_d.push(1.0 / diag.sqrt());
    }
    let v_slice = v.as_slice();
    let mut corr = vec![0.0; n * n];
    for i in 0..n {
        let di = inv_d[i];
        corr[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let val = 0.5 * (v_slice[i * n + j] + v_slice[j * n + i]) * di * inv_d[j];
            corr[i * n + j] = val;
            corr[j * n + i] = val;
        }
    }
    let c_mat = Matrix::from_row_major(n, n, corr)?;
    let chol = Cholesky::decompose(&c_mat)?;
    Ok((chol, inv_d))
}

#[inline]
fn equilibrated_solve_lower_into(chol: &Cholesky, z: &[f64], y_out: &mut [f64]) -> Result<()> {
    let n = chol.lower.rows();
    let l = chol.lower.as_slice();
    for i in 0..n {
        let row_off = i * n;
        let s = dot_unrolled(&l[row_off..row_off + i], &y_out[..i]);
        y_out[i] = (z[i] - s) / l[row_off + i];
    }
    Ok(())
}

/// Evaluates `x^T V^{-1} x = ||L^{-1} (D^{-1} x)||_2^2` via symmetric diagonal equilibration.
fn equilibrated_quad_form_inv(v: &Matrix, x: &[f64]) -> Result<f64> {
    let (chol, inv_d) = equilibrated_cholesky_and_scale(v)?;
    let z: Vec<f64> = x
        .iter()
        .zip(inv_d.iter())
        .map(|(&xi, &di)| xi * di)
        .collect();
    let y = chol.solve_lower_vec(&z)?;
    Ok(dot_unrolled(&y, &y).max(0.0))
}

fn compute_wald_tests(
    lambda_0: &[f64],
    lambda_1: &Matrix,
    v_lambda: &Matrix,
    t_trans: usize,
) -> Result<AcmWaldTests> {
    let k = lambda_0.len();
    let t_f = t_trans as f64;

    let mut vec_lambda = Vec::with_capacity(k * (k + 1));
    vec_lambda.extend_from_slice(lambda_0);
    let vec_l1 = lambda_1.vec_col_major();
    vec_lambda.extend_from_slice(&vec_l1);

    let joint_stat = (t_f * equilibrated_quad_form_inv(v_lambda, &vec_lambda)?).max(0.0);

    let v00 = v_lambda.submatrix(0, k, 0, k)?;
    let lambda_0_stat = (t_f * equilibrated_quad_form_inv(&v00, lambda_0)?).max(0.0);

    let v11 = v_lambda.submatrix(k, k * k, k, k * k)?;
    let lambda_1_stat = (t_f * equilibrated_quad_form_inv(&v11, &vec_l1)?).max(0.0);

    Ok(AcmWaldTests {
        joint_stat,
        joint_df: k * (k + 1),
        lambda_0_stat,
        lambda_0_df: k,
        lambda_1_stat,
        lambda_1_df: k * k,
    })
}
