//! Joslin, Singleton & Zhu (2011, *RFS*) canonical Gaussian affine term structure model.
//!
//! Implements the exact JSZ canonical latent `Q`-representation (`k_inf^Q`, ordered real
//! eigenvalues `lambda^Q`), exact discrete-time Riccati bond-pricing recursions, exact
//! rotation to observable yield portfolios `P_t = W Y_t`, exact `P`/`Q` log-likelihood
//! factorization with closed-form concentration of `(K_0P^P, K_1P^P, k_inf^Q, sigma_e^2)`,
//! and two-stage unconstrained BFGS maximum likelihood estimation with exact analytical
//! forward-mode gradients.

use std::f64::consts::PI;

use crate::data::{extract_pca, PcaConfig, PcaResult, TermPremiaDecomposition, YieldPanel};
use crate::error::{Result, TermstructError};
use crate::linalg::{
    axpy_unrolled, dot, dot_blocked_compensated, dot_unrolled, fmadd, invert_lower_triangular_into,
    matmul_3x3_into, matvec_3x3, normal_sf, resolve_threads, Cholesky, KahanSum, Lu, LuWorkspace,
    Matrix, Qr,
};
use crate::optim::{minimize_bfgs_into, BfgsConfig, NumericalHessianConfig, OptimizationStatus};

/// Cross-sectional measurement-error degree-of-freedom convention in `L_Q`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JszLikelihoodConvention {
    /// Exact JSZ (2011) Eq. (18) orthogonal-complement dimension `d_e = M - K`
    /// (since `K` portfolios `P_t = W Y_t` are priced without error).
    ExactOrthogonalComplement,
    /// Full cross-sectional dimension `d_e = M` (for parity with implementations that treat
    /// all `M` yields as noisy measurements).
    FullCrossSection,
}

/// Configuration for the Joslin–Singleton–Zhu (2011) canonical Gaussian ATSM MLE.
#[derive(Debug, Clone, PartialEq)]
pub struct JszConfig {
    /// Number of pricing factors `K` (canonical JSZ uses `K = 3`).
    pub n_factors: usize,
    /// Maximum discrete maturity `N_max` in periods for Riccati evaluation (e.g., `120` months).
    pub max_maturity_periods: usize,
    /// Cross-sectional likelihood dimension convention (`M - K` vs `M`).
    pub likelihood_convention: JszLikelihoodConvention,
    /// Minimum enforced gap between adjacent `lambda^Q` eigenvalues to prevent singular `B_W`.
    pub min_eigenvalue_gap: f64,
    /// Whether to analytically concentrate `k_inf^Q` inside the BFGS objective.
    pub concentrate_k_inf_q: bool,
    /// Number of multi-start initializations in Stage A (`std::thread::scope` parallelized).
    pub multi_starts: usize,
    /// Number of worker threads for `std::thread::scope` multi-start and Hessian evaluation
    /// (`0` queries `std::thread::available_parallelism`).
    pub n_threads: usize,
    /// Whether to compute observed Fisher standard errors via numerical Hessian at the MLE.
    pub compute_standard_errors: bool,
    /// PCA settings for constructing the `K x M` portfolio weight matrix `W`.
    pub pca: PcaConfig,
    /// BFGS optimizer configuration.
    pub bfgs: BfgsConfig,
    /// Numerical Hessian settings for observed Fisher standard errors.
    pub hessian: NumericalHessianConfig,
}

impl Default for JszConfig {
    fn default() -> Self {
        Self {
            n_factors: 3,
            max_maturity_periods: 120,
            likelihood_convention: JszLikelihoodConvention::ExactOrthogonalComplement,
            min_eigenvalue_gap: 1e-4,
            concentrate_k_inf_q: true,
            multi_starts: 8,
            n_threads: 0,
            compute_standard_errors: true,
            pca: PcaConfig {
                n_factors: 3,
                ..PcaConfig::default()
            },
            bfgs: BfgsConfig::default(),
            hessian: NumericalHessianConfig::default(),
        }
    }
}

/// Canonical JSZ latent `Q`-space parameters `(k_inf^Q, lambda^Q, Omega_P, sigma_e)`.
#[derive(Debug, Clone, PartialEq)]
pub struct JszCanonicalParams {
    /// Strictly ordered real risk-neutral eigenvalues `1 > lambda_1^Q > ... > lambda_K^Q > 0`.
    pub lambda_q: Vec<f64>,
    /// Canonical `Q` drift scalar `k_inf^Q` (entry 0 of `K_{0X}^Q`).
    pub k_inf_q: f64,
    /// Implied long-run `Q` one-period short rate `r_inf^Q = k_inf^Q / (1 - lambda_1^Q)`.
    pub r_inf_q: f64,
    /// Lower-triangular Cholesky factor `L_P` of observable portfolio innovation covariance
    /// `Omega_P = L_P L_P^T` (`K x K`).
    pub chol_omega_p: Matrix,
    /// Observable portfolio innovation covariance `Omega_P = L_P L_P^T` (`K x K`).
    pub omega_p: Matrix,
    /// Implied latent-space innovation covariance `Omega_X = B_W^{-1} Omega_P B_W^{-T}` (`K x K`).
    pub omega_x: Matrix,
    /// Cross-sectional yield measurement-error standard deviation `sigma_e` (decimal annualized).
    pub sigma_e: f64,
}

/// Observable-portfolio (`P_t = W Y_t`) dynamics under both `P` and `Q`, plus market prices of risk.
#[derive(Debug, Clone, PartialEq)]
pub struct JszPortfolioParams {
    /// Physical VAR(1) intercept `K_{0P}^P` (`len == K`).
    pub k0_p: Vec<f64>,
    /// Physical VAR(1) persistence matrix `K_{1P}^P` (`K x K`).
    pub k1_p: Matrix,
    /// Risk-neutral VAR(1) intercept `K_{0P}^Q` (`len == K`).
    pub k0_q: Vec<f64>,
    /// Risk-neutral VAR(1) persistence matrix `K_{1P}^Q = B_W diag(lambda^Q) B_W^{-1}` (`K x K`).
    pub k1_q: Matrix,
    /// Constant market price of risk `lambda_{0P} = K_{0P}^P - K_{0P}^Q` (`len == K`).
    pub lambda_0p: Vec<f64>,
    /// State-dependent market price of risk `lambda_{1P} = K_{1P}^P - K_{1P}^Q` (`K x K`).
    pub lambda_1p: Matrix,
    /// Short-rate intercept in portfolio coordinates `rho_{0P}`.
    pub rho_0p: f64,
    /// Short-rate loading vector in portfolio coordinates `rho_{1P}` (`len == K`).
    pub rho_1p: Vec<f64>,
    /// Rotation intercept `A_W = W a_X` (`len == K`).
    pub a_w: Vec<f64>,
    /// Rotation matrix `B_W = W B_X` (`K x K`).
    pub b_w: Matrix,
}

/// Exact Riccati yield loadings in latent `X_t` and observable portfolio `P_t` coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct JszRiccatiLoadings {
    /// Output maturities `1..=N_max` in periods.
    pub maturities_periods: Vec<usize>,
    /// Latent log-price intercepts `A_{X,n}` (`len == N_max`).
    pub a_x_price: Vec<f64>,
    /// Latent log-price loadings `B_{X,n}` (`N_max x K`).
    pub b_x_price: Matrix,
    /// Observable portfolio annualized yield intercepts `a_{P,n}` (`len == N_max`).
    pub a_p_yield: Vec<f64>,
    /// Observable portfolio annualized yield loadings `b_{P,n}` (`N_max x K`).
    pub b_p_yield: Matrix,
    /// Risk-neutral (`P`-measure) annualized yield intercepts `a_{P,n}^RF` (`len == N_max`).
    pub a_p_yield_rf: Vec<f64>,
    /// Risk-neutral (`P`-measure) annualized yield loadings `b_{P,n}^RF` (`N_max x K`).
    pub b_p_yield_rf: Matrix,
}

/// Factored JSZ log-likelihood breakdown and information criteria.
#[derive(Debug, Clone, PartialEq)]
pub struct JszLikelihoodComponents {
    /// Total conditional log-likelihood `L = L_P + L_Q`.
    pub total_log_lik: f64,
    /// Physical portfolio VAR(1) log-likelihood `L_P`.
    pub log_lik_p: f64,
    /// Cross-sectional yield pricing-error log-likelihood `L_Q`.
    pub log_lik_q: f64,
    /// Total estimated parameter count (for AIC/BIC).
    pub n_params: usize,
    /// Akaike Information Criterion `2 * n_params - 2 * total_log_lik`.
    pub aic: f64,
    /// Bayesian Information Criterion `n_params * ln(T) - 2 * total_log_lik`.
    pub bic: f64,
}

/// Complete output of Joslin–Singleton–Zhu (2011) canonical Gaussian ATSM estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct JszResult {
    /// Configuration used for estimation.
    pub config: JszConfig,
    /// PCA extraction producing portfolio weight matrix `W` and portfolios `P_t`.
    pub pca: PcaResult,
    /// Canonical `Q` and covariance MLE parameters.
    pub canonical: JszCanonicalParams,
    /// Rotated observable-portfolio `P` and `Q` dynamics and risk prices.
    pub portfolio: JszPortfolioParams,
    /// Exact Riccati loadings across `1..=max_maturity_periods`.
    pub loadings: JszRiccatiLoadings,
    /// Factored log-likelihood components and AIC/BIC.
    pub likelihood: JszLikelihoodComponents,
    /// Full panel decomposition into fitted yields, risk-neutral yields, and term premia.
    pub decomposition: TermPremiaDecomposition,
    /// Root-mean-square yield pricing error across observed maturities (decimal annualized).
    pub yield_rmse: f64,
    /// Observed Fisher information covariance of canonical parameters (when enabled).
    pub fisher_covariance: Option<Matrix>,
    /// Huber–White QMLE sandwich covariance `H^{-1} J H^{-1}` of canonical parameters.
    pub sandwich_covariance: Option<Matrix>,
    /// Asymptotic standard errors of canonical parameters `[lambda_q, k_inf_q, vech(L_P), sigma_e]`
    /// from the inverse observed Fisher matrix.
    pub standard_errors: Option<Vec<f64>>,
    /// QMLE Huber–White sandwich standard errors of canonical parameters.
    pub sandwich_standard_errors: Option<Vec<f64>>,
    /// Two-sided asymptotic normal p-values of canonical parameters (using sandwich SEs when available).
    pub p_values: Option<Vec<f64>>,
    /// Outer BFGS iterations executed in Stage B.
    pub iterations: usize,
    /// Final Stage B optimizer status.
    pub status: OptimizationStatus,
}

/// Joslin, Singleton & Zhu (2011) canonical Gaussian ATSM estimator entry point.
#[derive(Debug, Clone, PartialEq)]
pub struct JszModel {
    /// Estimator configuration.
    pub config: JszConfig,
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn logit(p: f64) -> f64 {
    let clamped = p.clamp(1e-12, 1.0 - 1e-12);
    (clamped / (1.0 - clamped)).ln()
}

/// Smooth bijection from unconstrained `eta` (len K) to strictly ordered eigenvalues
/// `1 - eps > lambda_0 > lambda_1 > ... > lambda_{K-1} > eps` with gap `> eps`.
fn eta_to_lambda(eta: &[f64], eps: f64) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let k = eta.len();
    let headroom = 1.0 - ((k + 1) as f64) * eps;
    if headroom <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "JSZ min_eigenvalue_gap={eps} is too large for K={k} factors"
        )));
    }
    let mut sigs = Vec::with_capacity(k);
    let mut slacks = Vec::with_capacity(k);
    let mut lambda = Vec::with_capacity(k);
    let mut cur = headroom;
    for (idx, &e) in eta.iter().enumerate() {
        let s = sigmoid(e);
        cur *= s;
        sigs.push(s);
        slacks.push(cur);
        lambda.push(cur + ((k - idx) as f64) * eps);
    }
    Ok((lambda, slacks, sigs))
}

/// Inverse of [`eta_to_lambda`] for initializing unconstrained `eta` from valid `lambda`.
fn lambda_to_eta(lambda: &[f64], eps: f64) -> Result<Vec<f64>> {
    let k = lambda.len();
    let headroom = 1.0 - ((k + 1) as f64) * eps;
    if headroom <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "JSZ min_eigenvalue_gap={eps} is too large for K={k} factors"
        )));
    }
    let mut eta = Vec::with_capacity(k);
    let mut prev_slack = headroom;
    for (idx, &lam) in lambda.iter().enumerate() {
        let slack = (lam - ((k - idx) as f64) * eps).clamp(1e-10, prev_slack - 1e-10);
        let ratio = (slack / prev_slack).clamp(1e-10, 1.0 - 1e-10);
        eta.push(logit(ratio));
        prev_slack = slack;
    }
    Ok(eta)
}

/// Unpacks lower-triangular Cholesky factor `L_P` from unconstrained vector `u` (len K*(K+1)/2).
/// Diagonal entries are `exp(u_ii)`, strictly lower entries are `u_ij`.
fn unpack_cholesky(u: &[f64], k: usize) -> Result<Matrix> {
    let expected = k * (k + 1) / 2;
    if u.len() != expected {
        return Err(TermstructError::DimensionMismatch {
            context: "jsz::unpack_cholesky".into(),
            expected: format!("{expected}"),
            actual: format!("{}", u.len()),
        });
    }
    let mut l = Matrix::zeros(k, k)?;
    let mut idx = 0usize;
    for i in 0..k {
        for j in 0..=i {
            let val = if i == j {
                if u[idx] > 40.0 || u[idx] < -40.0 {
                    return Err(TermstructError::NumericalInstability(
                        "JSZ Cholesky log-diagonal out of safe exponent range".into(),
                    ));
                }
                u[idx].exp()
            } else {
                u[idx]
            };
            l.set(i, j, val)?;
            idx += 1;
        }
    }
    Ok(l)
}

/// Packs lower-triangular Cholesky factor `L_P` into unconstrained vector `u`.
fn pack_cholesky(l: &Matrix) -> Result<Vec<f64>> {
    let k = l.rows();
    let mut u = Vec::with_capacity(k * (k + 1) / 2);
    for i in 0..k {
        for j in 0..=i {
            let v = l.get(i, j)?;
            if i == j {
                if v <= 0.0 || !v.is_finite() {
                    return Err(TermstructError::NotPositiveDefinite {
                        context: "jsz::pack_cholesky".into(),
                        index: i,
                        value: v,
                    });
                }
                u.push(v.ln());
            } else {
                u.push(v);
            }
        }
    }
    Ok(u)
}

/// Core JSZ Riccati evaluation for observed maturities and full maturity grid `1..=n_max`.
/// Uses a single contiguous flat `(n_max + 1) * K` buffer for `b_x_all` (zero `Vec<Vec<f64>>`).
struct RiccatiCore {
    b_x_all: Vec<f64>, // flat (n_max + 1) x K, row n is b_x_all[n*K..(n+1)*K]
    a_x_all: Vec<f64>, // len n_max + 1, indexed 0..=n_max (A_{X,0} = 0)
    b_w: Matrix,       // K x K
    b_w_inv: Matrix,   // K x K
    a_w: Vec<f64>,     // K
    omega_x: Matrix,   // K x K = B_W^{-1} Omega_P B_W^{-T}
}

#[allow(clippy::too_many_arguments)]
fn evaluate_riccati_core(
    lambda_q: &[f64],
    k_inf_q_override: Option<f64>,
    omega_p: &Matrix,
    weights: &Matrix,
    obs_mats: &[usize],
    n_max: usize,
    dt_years: f64,
    y_bar_plus: Option<&[f64]>,
    p_bar_plus: Option<&[f64]>,
) -> Result<RiccatiCore> {
    let k = lambda_q.len();
    let m = obs_mats.len();

    // 1. B_{X,n} recursion in flat contiguous (n_max + 1) x K buffer (depends ONLY on lambda_q)
    let mut b_x_all = vec![0.0; (n_max + 1) * k];
    for n in 1..=n_max {
        let prev_off = (n - 1) * k;
        let cur_off = n * k;
        for j in 0..k {
            b_x_all[cur_off + j] = lambda_q[j] * b_x_all[prev_off + j] - 1.0;
        }
    }

    // 2. Stack observed B_X (M x K), compute B_W = W B_X and invert via LU
    let mut bx_obs_data = Vec::with_capacity(m * k);
    for &n_per in obs_mats {
        let scale = -1.0 / ((n_per as f64) * dt_years);
        let row = &b_x_all[n_per * k..(n_per + 1) * k];
        for &bx_val in row {
            bx_obs_data.push(scale * bx_val);
        }
    }
    let b_x_obs = Matrix::from_row_major(m, k, bx_obs_data)?;
    let b_w = weights.matmul(&b_x_obs)?;
    let lu_bw = Lu::decompose(&b_w)?;
    let det_bw = lu_bw.det()?;
    if !det_bw.is_finite() || det_bw.abs() < 1e-14 {
        return Err(TermstructError::SingularMatrix {
            context: "jsz::evaluate_riccati_core (B_W)".into(),
            pivot: det_bw,
        });
    }
    let b_w_inv = lu_bw.inverse()?;
    let b_p_obs = b_x_obs.matmul(&b_w_inv)?;

    // 3. Latent innovation covariance Omega_X = B_W^{-1} Omega_P B_W^{-T}
    let omega_x = b_w_inv
        .matmul(omega_p)?
        .matmul(&b_w_inv.transpose())?
        .symmetrize()?;

    // 4. Decompose A_{X,n} = k_inf^Q * c1_n + c0_n using flat slice + scratch ox_b
    let mut c1_all = vec![0.0; n_max + 1];
    let mut c0_all = vec![0.0; n_max + 1];
    let mut ox_b = vec![0.0; k];
    for n in 1..=n_max {
        let b_prev = &b_x_all[(n - 1) * k..n * k];
        c1_all[n] = c1_all[n - 1] + b_prev[0];
        omega_x.matvec_into(b_prev, &mut ox_b)?;
        c0_all[n] = c0_all[n - 1] + 0.5 * dot_unrolled(b_prev, &ox_b);
    }

    let mut c1_tilde = Vec::with_capacity(m);
    let mut c0_tilde = Vec::with_capacity(m);
    for &n_per in obs_mats {
        let scale = -1.0 / ((n_per as f64) * dt_years);
        c1_tilde.push(scale * c1_all[n_per]);
        c0_tilde.push(scale * c0_all[n_per]);
    }

    // Projection (I_M - B_P W) applied to c1_tilde and c0_tilde
    let mut wv = vec![0.0; k];
    let mut bp_wv = vec![0.0; m];
    weights.matvec_into(&c1_tilde, &mut wv)?;
    b_p_obs.matvec_into(&wv, &mut bp_wv)?;
    let g1: Vec<f64> = c1_tilde
        .iter()
        .zip(bp_wv.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    weights.matvec_into(&c0_tilde, &mut wv)?;
    b_p_obs.matvec_into(&wv, &mut bp_wv)?;
    let g0: Vec<f64> = c0_tilde
        .iter()
        .zip(bp_wv.iter())
        .map(|(&a, &b)| a - b)
        .collect();

    // 5. Either use supplied k_inf_q or analytically concentrate k_inf_q
    let k_inf_q_used = match k_inf_q_override {
        Some(v) => v,
        None => {
            let (yb, pb) = match (y_bar_plus, p_bar_plus) {
                (Some(y), Some(p)) => (y, p),
                _ => {
                    return Err(TermstructError::InvalidInput(
                        "concentrated k_inf_q requires sample means".into(),
                    ));
                }
            };
            b_p_obs.matvec_into(pb, &mut bp_wv)?;
            let mut num = 0.0_f64;
            for i in 0..m {
                num += g1[i] * (yb[i] - bp_wv[i] - g0[i]);
            }
            let g1_norm_sq = dot_unrolled(&g1, &g1);
            if g1_norm_sq <= 1e-24 {
                0.0
            } else {
                num / g1_norm_sq
            }
        }
    };

    let mut a_x_all = Vec::with_capacity(n_max + 1);
    for n in 0..=n_max {
        a_x_all.push(k_inf_q_used * c1_all[n] + c0_all[n]);
    }
    let mut a_x_obs = Vec::with_capacity(m);
    for &n_per in obs_mats {
        let scale = -1.0 / ((n_per as f64) * dt_years);
        a_x_obs.push(scale * a_x_all[n_per]);
    }
    let a_w = weights.matvec(&a_x_obs)?;

    Ok(RiccatiCore {
        b_x_all,
        a_x_all,
        b_w,
        b_w_inv,
        a_w,
        omega_x,
    })
}

/// Reusable pre-allocated workspace for zero-allocation JSZ BFGS likelihood & exact gradient loops.
struct JszEvalWorkspace {
    b_x_all: Vec<f64>,       // (n_max + 1) * k
    c1_all: Vec<f64>,        // n_max + 1
    c0_all: Vec<f64>,        // n_max + 1
    a_x_all: Vec<f64>,       // n_max + 1
    db_j: Vec<f64>,          // n_max + 1
    da_x_all: Vec<f64>,      // n_max + 1
    mat_weights: Vec<f64>,   // n_max + 1
    c1_tilde: Vec<f64>,      // m
    c0_tilde: Vec<f64>,      // m
    g1: Vec<f64>,            // m
    g0: Vec<f64>,            // m
    a_x_obs: Vec<f64>,       // m
    a_p_obs: Vec<f64>,       // m
    d_neg_lq_da_p: Vec<f64>, // m
    d_a: Vec<f64>,           // m
    da_x_obs: Vec<f64>,      // m
    da_p: Vec<f64>,          // m
    q_tilde: Vec<f64>,       // m
    m_buf: Vec<f64>,         // m
    a_w: Vec<f64>,           // k
    k_buf1: Vec<f64>,        // k
    k_buf2: Vec<f64>,        // k
    c_cum: Vec<f64>,         // k * k
    d_ox_buf: Vec<f64>,      // k * k
    b_x_obs: Matrix,         // m x k
    b_w: Matrix,             // k x k
    b_w_inv: Matrix,         // k x k
    b_p_obs: Matrix,         // m x k
    bp_t: Matrix,            // k x m
    d_b: Matrix,             // m x k
    d_b_spp: Matrix,         // m x k
    d_neg_lq_db_p: Matrix,   // m x k
    omega_p: Matrix,         // k x k
    l_p_t: Matrix,           // k x k
    lp_inv: Matrix,          // k x k
    lp_inv_t: Matrix,        // k x k
    op_inv: Matrix,          // k x k
    bw_inv_t: Matrix,        // k x k
    tmp_kk: Matrix,          // k x k
    tmp_kk2: Matrix,         // k x k
    d_ox_mat: Matrix,        // k x k
    d_lq_dl: Matrix,         // k x k
    sandwich_l: Matrix,      // k x k
    omega_x: Matrix,         // k x k
    db_x_obs: Matrix,        // m x k
    db_w: Matrix,            // k x k
    db_w_inv: Matrix,        // k x k
    db_p: Matrix,            // m x k
    tmp_mk: Matrix,          // m x k
    d_omega_x: Matrix,       // k x k
    grad_lambda: Vec<f64>,   // k
    grad_l_p: Matrix,        // k x k
    lu_ws: LuWorkspace,      // reusable LU / 3x3 cofactor solver
}

impl JszEvalWorkspace {
    fn new(k: usize, m: usize, n_max: usize) -> Result<Self> {
        Ok(Self {
            b_x_all: vec![0.0; (n_max + 1) * k],
            c1_all: vec![0.0; n_max + 1],
            c0_all: vec![0.0; n_max + 1],
            a_x_all: vec![0.0; n_max + 1],
            db_j: vec![0.0; n_max + 1],
            da_x_all: vec![0.0; n_max + 1],
            mat_weights: vec![0.0; n_max + 1],
            c1_tilde: vec![0.0; m],
            c0_tilde: vec![0.0; m],
            g1: vec![0.0; m],
            g0: vec![0.0; m],
            a_x_obs: vec![0.0; m],
            a_p_obs: vec![0.0; m],
            d_neg_lq_da_p: vec![0.0; m],
            d_a: vec![0.0; m],
            da_x_obs: vec![0.0; m],
            da_p: vec![0.0; m],
            q_tilde: vec![0.0; m],
            m_buf: vec![0.0; m],
            a_w: vec![0.0; k],
            k_buf1: vec![0.0; k],
            k_buf2: vec![0.0; k],
            c_cum: vec![0.0; k * k],
            d_ox_buf: vec![0.0; k * k],
            b_x_obs: Matrix::zeros(m, k)?,
            b_w: Matrix::zeros(k, k)?,
            b_w_inv: Matrix::zeros(k, k)?,
            b_p_obs: Matrix::zeros(m, k)?,
            bp_t: Matrix::zeros(k, m)?,
            d_b: Matrix::zeros(m, k)?,
            d_b_spp: Matrix::zeros(m, k)?,
            d_neg_lq_db_p: Matrix::zeros(m, k)?,
            omega_p: Matrix::zeros(k, k)?,
            l_p_t: Matrix::zeros(k, k)?,
            lp_inv: Matrix::zeros(k, k)?,
            lp_inv_t: Matrix::zeros(k, k)?,
            op_inv: Matrix::zeros(k, k)?,
            bw_inv_t: Matrix::zeros(k, k)?,
            tmp_kk: Matrix::zeros(k, k)?,
            tmp_kk2: Matrix::zeros(k, k)?,
            d_ox_mat: Matrix::zeros(k, k)?,
            d_lq_dl: Matrix::zeros(k, k)?,
            sandwich_l: Matrix::zeros(k, k)?,
            omega_x: Matrix::zeros(k, k)?,
            db_x_obs: Matrix::zeros(m, k)?,
            db_w: Matrix::zeros(k, k)?,
            db_w_inv: Matrix::zeros(k, k)?,
            db_p: Matrix::zeros(m, k)?,
            tmp_mk: Matrix::zeros(m, k)?,
            d_omega_x: Matrix::zeros(k, k)?,
            grad_lambda: vec![0.0; k],
            grad_l_p: Matrix::zeros(k, k)?,
            lu_ws: LuWorkspace::new(k),
        })
    }
}

/// Precomputed panel data and exact Pythagorean sufficient statistics for O(M K^2)
/// JSZ likelihood, exact analytical gradient, and observed Fisher Hessian evaluation.
struct JszLikelihoodContext {
    k: usize,
    m: usize,
    t_trans: usize,
    d_e: f64,
    n_max: usize,
    eps_gap: f64,
    obs_mats: Vec<usize>,
    obs_scales: Vec<f64>, // precomputed -1.0 / (obs_mats[i] * dt_years)
    weights: Matrix,      // K x M
    weights_t: Matrix,    // M x K (precomputed transpose)
    y_plus: Matrix,       // T x M (rows 1..=T; used only for sandwich scores)
    p_plus: Matrix,       // T x K (rows 1..=T; used only for sandwich scores)
    y_bar_plus: Vec<f64>,
    p_bar_plus: Vec<f64>,
    s_p_hat: Matrix, // K x K = (1/T) U_hat U_hat^T
    #[allow(dead_code)]
    chol_s_p: Matrix, // K x K lower Cholesky factor of s_p_hat
    // Exact Pythagorean sufficient stats:
    // SSR(a_p, B_p) = rss_perp + T * ||y_bar - a_p - B_p p_bar||^2 + tr((B_hat - B_p) S_pp (B_hat - B_p)^T)
    b_hat: Matrix, // M x K OLS slopes of Y_+ on [1, P_+]
    s_pp: Matrix,  // K x K centered Gram matrix P_c^T P_c
    rss_perp: f64, // ||Y_c - P_c B_hat^T||_F^2 (exact cancellation-free baseline)
}

impl JszLikelihoodContext {
    #[allow(clippy::too_many_arguments)]
    fn from_panel_data(
        k: usize,
        m: usize,
        t_trans: usize,
        d_e: f64,
        n_max: usize,
        dt_years: f64,
        eps_gap: f64,
        obs_mats: Vec<usize>,
        weights: Matrix,
        y_plus: Matrix,
        p_plus: Matrix,
        y_bar_plus: Vec<f64>,
        p_bar_plus: Vec<f64>,
        s_p_hat: Matrix,
        chol_s_p: Matrix,
    ) -> Result<Self> {
        let obs_scales: Vec<f64> = obs_mats
            .iter()
            .map(|&n_per| -1.0 / ((n_per as f64) * dt_years))
            .collect();
        let weights_t = weights.transpose();

        // Build centered design P_c (T x K) and centered yields Y_c (T x M)
        let p_s = p_plus.as_slice();
        let y_s = y_plus.as_slice();
        let mut p_c_data = vec![0.0; t_trans * k];
        let mut y_c_data = vec![0.0; t_trans * m];
        for t in 0..t_trans {
            let p_src = &p_s[t * k..(t + 1) * k];
            let p_dst = &mut p_c_data[t * k..(t + 1) * k];
            for j in 0..k {
                p_dst[j] = p_src[j] - p_bar_plus[j];
            }
            let y_src = &y_s[t * m..(t + 1) * m];
            let y_dst = &mut y_c_data[t * m..(t + 1) * m];
            for i in 0..m {
                y_dst[i] = y_src[i] - y_bar_plus[i];
            }
        }
        let p_c = Matrix::from_row_major(t_trans, k, p_c_data)?;
        let y_c = Matrix::from_row_major(t_trans, m, y_c_data)?;

        // Exact Householder QR OLS slopes B_hat^T (K x M) -> B_hat (M x K)
        let qr_pc = Qr::decompose(&p_c)?;
        let b_hat_t = qr_pc.solve_ls_mat(&y_c)?;
        let b_hat = b_hat_t.transpose();

        // Centered Gram matrix S_pp = P_c^T P_c (K x K)
        let s_pp = p_c.transpose().matmul(&p_c)?.symmetrize()?;

        // Exact cancellation-free residual sum of squares rss_perp = ||Y_c - P_c B_hat^T||_F^2
        let y_fit_c = p_c.matmul(&b_hat_t)?;
        let yc_s = y_c.as_slice();
        let yf_s = y_fit_c.as_slice();
        let mut rss_acc = KahanSum::new();
        for (&yv, &fv) in yc_s.iter().zip(yf_s.iter()) {
            let r = yv - fv;
            rss_acc.add(r * r);
        }
        let rss_perp = rss_acc.value();

        Ok(Self {
            k,
            m,
            t_trans,
            d_e,
            n_max,
            eps_gap,
            obs_mats,
            obs_scales,
            weights,
            weights_t,
            y_plus,
            p_plus,
            y_bar_plus,
            p_bar_plus,
            s_p_hat,
            chol_s_p,
            b_hat,
            s_pp,
            rss_perp,
        })
    }
}

struct JszEvalScalars {
    neg_log_lik: f64,
    log_lik_p: f64,
    log_lik_q: f64,
    sigma_e_sq: f64,
    k_inf_q: f64,
    grad_k_inf_q: f64,
}

#[inline]
fn transpose_into(src: &Matrix, dst: &mut Matrix) {
    src.transpose_into_slice(dst.as_mut_slice());
}

#[inline]
fn symmetrize_in_place(mat: &mut Matrix) {
    let n = mat.rows();
    let d = mat.as_mut_slice();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (d[i * n + j] + d[j * n + i]);
            d[i * n + j] = avg;
            d[j * n + i] = avg;
        }
    }
}

impl JszLikelihoodContext {
    fn eval_structural_ws(
        &self,
        lambda_q: &[f64],
        k_inf_q_override: Option<f64>,
        l_p: &Matrix,
        include_p_lik: bool,
        compute_grad: bool,
        ws: &mut JszEvalWorkspace,
    ) -> Result<JszEvalScalars> {
        let k = self.k;
        let m = self.m;
        let n_max = self.n_max;
        let t_f = self.t_trans as f64;

        // Omega_P = L_P * L_P^T in-place
        transpose_into(l_p, &mut ws.l_p_t);
        l_p.matmul_into(&ws.l_p_t, &mut ws.omega_p)?;
        symmetrize_in_place(&mut ws.omega_p);

        // 1. Flat B_{X,n} recursion
        ws.b_x_all[0..k].fill(0.0);
        for n in 1..=n_max {
            let prev_off = (n - 1) * k;
            let cur_off = n * k;
            for (j, &lam_j) in lambda_q.iter().enumerate().take(k) {
                ws.b_x_all[cur_off + j] = lam_j * ws.b_x_all[prev_off + j] - 1.0;
            }
        }

        // 2. Stack observed B_X (M x K), B_W = W B_X, invert B_W via zero-alloc LU / 3x3 cofactor
        {
            let bx_dst = ws.b_x_obs.as_mut_slice();
            for (i, (&n_per, &scale)) in
                self.obs_mats.iter().zip(self.obs_scales.iter()).enumerate()
            {
                let src_row = &ws.b_x_all[n_per * k..(n_per + 1) * k];
                let dst_row = &mut bx_dst[i * k..(i + 1) * k];
                for j in 0..k {
                    dst_row[j] = scale * src_row[j];
                }
            }
        }
        self.weights.matmul_into(&ws.b_x_obs, &mut ws.b_w)?;
        let det_bw = ws.lu_ws.det_and_inverse_into(
            &ws.b_w,
            &mut ws.b_w_inv,
            "jsz::eval_structural_ws (B_W)",
        )?;
        if !det_bw.is_finite() || det_bw.abs() < 1e-14 {
            return Err(TermstructError::SingularMatrix {
                context: "jsz::eval_structural_ws (B_W)".into(),
                pivot: det_bw,
            });
        }
        ws.b_x_obs.matmul_into(&ws.b_w_inv, &mut ws.b_p_obs)?;

        // 3. Omega_X = B_W^{-1} Omega_P B_W^{-T}
        transpose_into(&ws.b_w_inv, &mut ws.bw_inv_t);
        if k == 3 {
            matmul_3x3_into(
                ws.b_w_inv.as_slice(),
                ws.omega_p.as_slice(),
                ws.tmp_kk.as_mut_slice(),
            );
            matmul_3x3_into(
                ws.tmp_kk.as_slice(),
                ws.bw_inv_t.as_slice(),
                ws.omega_x.as_mut_slice(),
            );
        } else {
            ws.b_w_inv.matmul_into(&ws.omega_p, &mut ws.tmp_kk)?;
            ws.tmp_kk.matmul_into(&ws.bw_inv_t, &mut ws.omega_x)?;
        }
        symmetrize_in_place(&mut ws.omega_x);

        // 4. A_{X,n} = k_inf^Q * c1_n + c0_n
        ws.c1_all[0] = 0.0;
        ws.c0_all[0] = 0.0;
        if k == 3 {
            let ox = ws.omega_x.as_slice();
            let (o00, o01, o02) = (ox[0], ox[1], ox[2]);
            let (o11, o12, o22) = (ox[4], ox[5], ox[8]);
            for n in 1..=n_max {
                let b_prev = &ws.b_x_all[(n - 1) * 3..n * 3];
                let (b0, b1, b2) = (b_prev[0], b_prev[1], b_prev[2]);
                ws.c1_all[n] = ws.c1_all[n - 1] + b0;
                let quad = b0 * (o00 * b0 + 2.0 * (o01 * b1 + o02 * b2))
                    + b1 * (o11 * b1 + 2.0 * o12 * b2)
                    + o22 * b2 * b2;
                ws.c0_all[n] = ws.c0_all[n - 1] + 0.5 * quad;
            }
        } else {
            for n in 1..=n_max {
                let b_prev = &ws.b_x_all[(n - 1) * k..n * k];
                ws.c1_all[n] = ws.c1_all[n - 1] + b_prev[0];
                ws.omega_x.matvec_into(b_prev, &mut ws.k_buf1)?;
                ws.c0_all[n] = ws.c0_all[n - 1] + 0.5 * dot_unrolled(b_prev, &ws.k_buf1);
            }
        }
        for (i, (&n_per, &scale)) in self.obs_mats.iter().zip(self.obs_scales.iter()).enumerate() {
            ws.c1_tilde[i] = scale * ws.c1_all[n_per];
            ws.c0_tilde[i] = scale * ws.c0_all[n_per];
        }
        self.weights.matvec_into(&ws.c1_tilde, &mut ws.k_buf1)?;
        ws.b_p_obs.matvec_into(&ws.k_buf1, &mut ws.m_buf)?;
        for i in 0..m {
            ws.g1[i] = ws.c1_tilde[i] - ws.m_buf[i];
        }
        self.weights.matvec_into(&ws.c0_tilde, &mut ws.k_buf1)?;
        ws.b_p_obs.matvec_into(&ws.k_buf1, &mut ws.m_buf)?;
        for i in 0..m {
            ws.g0[i] = ws.c0_tilde[i] - ws.m_buf[i];
        }

        // 5. Concentrated or explicit k_inf_q
        let k_inf_q_used = match k_inf_q_override {
            Some(v) => v,
            None => {
                ws.b_p_obs.matvec_into(&self.p_bar_plus, &mut ws.m_buf)?;
                let mut num = 0.0_f64;
                for i in 0..m {
                    num = fmadd(ws.g1[i], self.y_bar_plus[i] - ws.m_buf[i] - ws.g0[i], num);
                }
                let g1_norm_sq = dot_unrolled(&ws.g1, &ws.g1);
                if g1_norm_sq <= 1e-24 {
                    0.0
                } else {
                    num / g1_norm_sq
                }
            }
        };
        for n in 0..=n_max {
            ws.a_x_all[n] = fmadd(k_inf_q_used, ws.c1_all[n], ws.c0_all[n]);
        }
        for (i, (&n_per, &scale)) in self.obs_mats.iter().zip(self.obs_scales.iter()).enumerate() {
            ws.a_x_obs[i] = scale * ws.a_x_all[n_per];
        }
        self.weights.matvec_into(&ws.a_x_obs, &mut ws.a_w)?;
        for i in 0..m {
            ws.a_p_obs[i] = fmadd(k_inf_q_used, ws.g1[i], ws.g0[i]);
        }

        // 6. Exact O(M K^2) Pythagorean sufficient statistics for SSR, sum_t E_t, and E^T P_+
        //    (replaces O(T M K) full-panel pass with zero loss of accuracy!)
        ws.b_p_obs.matvec_into(&self.p_bar_plus, &mut ws.m_buf)?;
        for i in 0..m {
            ws.d_a[i] = self.y_bar_plus[i] - (ws.a_p_obs[i] + ws.m_buf[i]);
        }
        {
            let bh_s = self.b_hat.as_slice();
            let bp_s = ws.b_p_obs.as_slice();
            let db_s = ws.d_b.as_mut_slice();
            for ((dst, &bh), &bp) in db_s.iter_mut().zip(bh_s.iter()).zip(bp_s.iter()) {
                *dst = bh - bp;
            }
        }
        ws.d_b.matmul_into(&self.s_pp, &mut ws.d_b_spp)?;
        let ssr_mean = t_f * dot_unrolled(&ws.d_a, &ws.d_a);
        let ssr_slope = dot_blocked_compensated(ws.d_b.as_slice(), ws.d_b_spp.as_slice());
        let ssr = (self.rss_perp + ssr_mean + ssr_slope).max(1e-30);
        let sigma_e_sq = ssr / (t_f * self.d_e);
        let log_lik_q = -0.5 * t_f * self.d_e * ((2.0 * PI).ln() + 1.0 + sigma_e_sq.ln());

        if compute_grad {
            for i in 0..m {
                ws.d_neg_lq_da_p[i] = t_f * ws.d_a[i];
            }
            let dbp_s = ws.d_neg_lq_db_p.as_mut_slice();
            let dbspp_s = ws.d_b_spp.as_slice();
            for i in 0..m {
                let scale_da = t_f * ws.d_a[i];
                let dst_row = &mut dbp_s[i * k..(i + 1) * k];
                let spp_row = &dbspp_s[i * k..(i + 1) * k];
                for j in 0..k {
                    dst_row[j] = fmadd(scale_da, self.p_bar_plus[j], spp_row[j]);
                }
            }
        }

        // Physical log-likelihood L_P(Omega_P) with zero heap allocations
        let log_lik_p = if include_p_lik {
            let lp_s = l_p.as_slice();
            let mut log_det_acc = KahanSum::new();
            for i in 0..k {
                let d = lp_s[i * k + i];
                if d <= 0.0 || !d.is_finite() {
                    return Err(TermstructError::NotPositiveDefinite {
                        context: "jsz::eval_structural_ws (L_P)".into(),
                        index: i,
                        value: d,
                    });
                }
                log_det_acc.add(d.ln());
            }
            let log_det = 2.0 * log_det_acc.value();
            invert_lower_triangular_into(l_p, &mut ws.lp_inv)?;
            transpose_into(&ws.lp_inv, &mut ws.lp_inv_t);
            ws.lp_inv_t.matmul_into(&ws.lp_inv, &mut ws.op_inv)?;
            ws.op_inv.matmul_into(&self.s_p_hat, &mut ws.tmp_kk)?;
            let tr_term = ws.tmp_kk.trace()?;
            -0.5 * t_f * ((k as f64) * (2.0 * PI).ln() + log_det + tr_term)
        } else {
            0.0
        };

        let neg_log_lik = -(log_lik_p + log_lik_q);
        if !compute_grad {
            return Ok(JszEvalScalars {
                neg_log_lik,
                log_lik_p,
                log_lik_q,
                sigma_e_sq,
                k_inf_q: k_inf_q_used,
                grad_k_inf_q: 0.0,
            });
        }

        let neg_inv_sig2 = -1.0 / sigma_e_sq;
        for v in &mut ws.d_neg_lq_da_p {
            *v *= neg_inv_sig2;
        }
        for v in ws.d_neg_lq_db_p.as_mut_slice() {
            *v *= neg_inv_sig2;
        }
        let grad_k_inf_q = dot_unrolled(&ws.d_neg_lq_da_p, &ws.g1);

        // 1. Exact forward-mode gradient w.r.t. each lambda_q[j] (zero allocations)
        for j in 0..k {
            ws.db_j[0] = 0.0;
            for n in 1..=n_max {
                ws.db_j[n] = fmadd(lambda_q[j], ws.db_j[n - 1], ws.b_x_all[(n - 1) * k + j]);
            }
            ws.db_x_obs.fill_zeros();
            {
                let dbx = ws.db_x_obs.as_mut_slice();
                for (i, (&n_per, &scale)) in
                    self.obs_mats.iter().zip(self.obs_scales.iter()).enumerate()
                {
                    dbx[i * k + j] = scale * ws.db_j[n_per];
                }
            }
            // d(B_W) = W d(B_X), d(B_W^{-1}) = -B_W^{-1} d(B_W) B_W^{-1}
            self.weights.matmul_into(&ws.db_x_obs, &mut ws.db_w)?;
            if k == 3 {
                matmul_3x3_into(
                    ws.b_w_inv.as_slice(),
                    ws.db_w.as_slice(),
                    ws.tmp_kk.as_mut_slice(),
                );
                matmul_3x3_into(
                    ws.tmp_kk.as_slice(),
                    ws.b_w_inv.as_slice(),
                    ws.db_w_inv.as_mut_slice(),
                );
            } else {
                ws.b_w_inv.matmul_into(&ws.db_w, &mut ws.tmp_kk)?;
                ws.tmp_kk.matmul_into(&ws.b_w_inv, &mut ws.db_w_inv)?;
            }
            for v in ws.db_w_inv.as_mut_slice() {
                *v = -*v;
            }
            // d(B_P) = d(B_X) B_W^{-1} + B_X d(B_W^{-1})
            ws.db_x_obs.matmul_into(&ws.b_w_inv, &mut ws.db_p)?;
            ws.b_x_obs.matmul_into(&ws.db_w_inv, &mut ws.tmp_mk)?;
            for (dst, &src) in ws
                .db_p
                .as_mut_slice()
                .iter_mut()
                .zip(ws.tmp_mk.as_slice().iter())
            {
                *dst += src;
            }
            // d(Omega_X) = term1 + term1^T where term1 = d(B_W^{-1}) Omega_P B_W^{-T}
            if k == 3 {
                matmul_3x3_into(
                    ws.db_w_inv.as_slice(),
                    ws.omega_p.as_slice(),
                    ws.tmp_kk.as_mut_slice(),
                );
                matmul_3x3_into(
                    ws.tmp_kk.as_slice(),
                    ws.bw_inv_t.as_slice(),
                    ws.d_omega_x.as_mut_slice(),
                );
            } else {
                ws.db_w_inv.matmul_into(&ws.omega_p, &mut ws.tmp_kk)?;
                ws.tmp_kk.matmul_into(&ws.bw_inv_t, &mut ws.d_omega_x)?;
            }
            {
                let dox = ws.d_omega_x.as_mut_slice();
                for r in 0..k {
                    dox[r * k + r] *= 2.0;
                    for c in (r + 1)..k {
                        let s = dox[r * k + c] + dox[c * k + r];
                        dox[r * k + c] = s;
                        dox[c * k + r] = s;
                    }
                }
            }
            // d(A_{X,n}) / d(lambda_j)
            ws.da_x_all[0] = 0.0;
            let k0_j = if j == 0 { k_inf_q_used } else { 0.0 };
            if k == 3 {
                let ox = ws.omega_x.as_slice();
                let dox = ws.d_omega_x.as_slice();
                for n in 1..=n_max {
                    let b_prev = &ws.b_x_all[(n - 1) * 3..n * 3];
                    let ob = matvec_3x3(ox, b_prev);
                    let dob = matvec_3x3(dox, b_prev);
                    let term_db = ws.db_j[n - 1] * (k0_j + ob[j]);
                    let term_dox =
                        0.5 * (b_prev[0] * dob[0] + b_prev[1] * dob[1] + b_prev[2] * dob[2]);
                    ws.da_x_all[n] = ws.da_x_all[n - 1] + term_db + term_dox;
                }
            } else {
                for n in 1..=n_max {
                    let b_prev = &ws.b_x_all[(n - 1) * k..n * k];
                    ws.omega_x.matvec_into(b_prev, &mut ws.k_buf1)?;
                    ws.d_omega_x.matvec_into(b_prev, &mut ws.k_buf2)?;
                    let term_db = ws.db_j[n - 1] * (k0_j + ws.k_buf1[j]);
                    let term_dox = 0.5 * dot_unrolled(b_prev, &ws.k_buf2);
                    ws.da_x_all[n] = ws.da_x_all[n - 1] + term_db + term_dox;
                }
            }
            for (i, (&n_per, &scale)) in
                self.obs_mats.iter().zip(self.obs_scales.iter()).enumerate()
            {
                ws.da_x_obs[i] = scale * ws.da_x_all[n_per];
            }
            // d(a_P) = (I_M - B_P W) d(a_X) - d(B_P) A_W
            self.weights.matvec_into(&ws.da_x_obs, &mut ws.k_buf1)?;
            ws.b_p_obs.matvec_into(&ws.k_buf1, &mut ws.m_buf)?;
            ws.db_p.matvec_into(&ws.a_w, &mut ws.da_p)?;
            for i in 0..m {
                ws.da_p[i] = (ws.da_x_obs[i] - ws.m_buf[i]) - ws.da_p[i];
            }
            ws.grad_lambda[j] = dot_unrolled(&ws.d_neg_lq_da_p, &ws.da_p)
                + dot_blocked_compensated(ws.d_neg_lq_db_p.as_slice(), ws.db_p.as_slice());
        }

        // 2. Exact gradient w.r.t. L_P (lower-triangular, zero heap allocations)
        ws.grad_l_p.fill_zeros();
        if include_p_lik {
            transpose_into(&ws.b_p_obs, &mut ws.bp_t);
            ws.bp_t.matvec_into(&ws.d_neg_lq_da_p, &mut ws.k_buf1)?;
            self.weights_t.matvec_into(&ws.k_buf1, &mut ws.m_buf)?;
            for i in 0..m {
                ws.q_tilde[i] = ws.d_neg_lq_da_p[i] - ws.m_buf[i];
            }

            ws.c_cum.fill(0.0);
            ws.d_ox_buf.fill(0.0);
            ws.mat_weights.fill(0.0);
            for (i, (&n_per, &scale)) in
                self.obs_mats.iter().zip(self.obs_scales.iter()).enumerate()
            {
                ws.mat_weights[n_per] += 0.5 * ws.q_tilde[i] * scale;
            }
            for n in 1..=n_max {
                let b_prev = &ws.b_x_all[(n - 1) * k..n * k];
                for r in 0..k {
                    axpy_unrolled(b_prev[r], b_prev, &mut ws.c_cum[r * k..(r + 1) * k]);
                }
                let wn = ws.mat_weights[n];
                if wn != 0.0 {
                    axpy_unrolled(wn, &ws.c_cum, &mut ws.d_ox_buf);
                }
            }
            ws.d_ox_mat.as_mut_slice().copy_from_slice(&ws.d_ox_buf);
            // d(-L_Q)/d(L_P) = 2 * B_W^{-T} (d(-L_Q)/d(Omega_X)) B_W^{-1} L_P
            ws.bw_inv_t.matmul_into(&ws.d_ox_mat, &mut ws.tmp_kk)?;
            ws.tmp_kk.matmul_into(&ws.b_w_inv, &mut ws.tmp_kk2)?;
            ws.tmp_kk2.matmul_into(l_p, &mut ws.d_lq_dl)?;
            for v in ws.d_lq_dl.as_mut_slice() {
                *v *= 2.0;
            }

            // Note: ws.tmp_kk already holds op_inv * s_p_hat from physical log-likelihood above
            ws.op_inv.matmul_into(&self.s_p_hat, &mut ws.tmp_kk)?;
            ws.tmp_kk.matmul_into(&ws.op_inv, &mut ws.tmp_kk2)?;
            ws.tmp_kk2.matmul_into(l_p, &mut ws.sandwich_l)?;
            let d_lq_s = ws.d_lq_dl.as_slice();
            let lp_t_s = ws.lp_inv_t.as_slice();
            let sand_s = ws.sandwich_l.as_slice();
            let glp = ws.grad_l_p.as_mut_slice();
            for i in 0..k {
                for j in 0..=i {
                    let idx = i * k + j;
                    glp[idx] = d_lq_s[idx] + t_f * (lp_t_s[idx] - sand_s[idx]);
                }
            }
        }

        Ok(JszEvalScalars {
            neg_log_lik,
            log_lik_p,
            log_lik_q,
            sigma_e_sq,
            k_inf_q: k_inf_q_used,
            grad_k_inf_q,
        })
    }

    /// Evaluates Stage A objective + exact gradient w.r.t. `eta` into `grad_out` reusing `ws`.
    fn eval_stage_a_ws(
        &self,
        eta: &[f64],
        l_p_fixed: &Matrix,
        ws: &mut JszEvalWorkspace,
        grad_out: &mut [f64],
    ) -> Result<f64> {
        let (lambda_q, slacks, sigs) = eta_to_lambda(eta, self.eps_gap)?;
        let res = self.eval_structural_ws(&lambda_q, None, l_p_fixed, false, true, ws)?;
        chain_grad_lambda_to_eta_into(&ws.grad_lambda, &slacks, &sigs, grad_out);
        Ok(res.neg_log_lik)
    }

    /// Evaluates Stage B joint objective + exact gradient w.r.t. `theta` into `grad_out` reusing `ws`.
    fn eval_stage_b_ws(
        &self,
        theta: &[f64],
        concentrate_k_inf_q: bool,
        ws: &mut JszEvalWorkspace,
        grad_out: &mut [f64],
    ) -> Result<f64> {
        let k = self.k;
        let n_chol = k * (k + 1) / 2;
        let eta = &theta[0..k];
        let u_chol = &theta[k..(k + n_chol)];
        let k_inf_override = if concentrate_k_inf_q {
            None
        } else {
            Some(theta[k + n_chol])
        };

        let (lambda_q, slacks, sigs) = eta_to_lambda(eta, self.eps_gap)?;
        let l_p = unpack_cholesky(u_chol, k)?;
        let res = self.eval_structural_ws(&lambda_q, k_inf_override, &l_p, true, true, ws)?;

        chain_grad_lambda_to_eta_into(&ws.grad_lambda, &slacks, &sigs, &mut grad_out[0..k]);
        let mut idx = k;
        let glp_s = ws.grad_l_p.as_slice();
        let lp_s = l_p.as_slice();
        for i in 0..k {
            for j in 0..=i {
                let g_ij = glp_s[i * k + j];
                grad_out[idx] = if i == j { g_ij * lp_s[i * k + i] } else { g_ij };
                idx += 1;
            }
        }
        if !concentrate_k_inf_q {
            grad_out[idx] = res.grad_k_inf_q;
        }
        Ok(res.neg_log_lik)
    }
}

/// Applies the lower-triangular Jacobian `d(lambda_m)/d(eta_j) = s_m * (1 - sig_j)` for `j <= m`
/// into pre-allocated `grad_eta`.
#[inline]
fn chain_grad_lambda_to_eta_into(
    grad_lambda: &[f64],
    slacks: &[f64],
    sigs: &[f64],
    grad_eta: &mut [f64],
) {
    let k = grad_lambda.len();
    let mut suffix_sum = 0.0;
    for j in (0..k).rev() {
        suffix_sum += grad_lambda[j] * slacks[j];
        grad_eta[j] = suffix_sum * (1.0 - sigs[j]);
    }
}

/// Deterministic multi-start grid of well-separated ordered `lambda^Q` vectors in `(0, 1)`.
fn stage_a_initial_lambdas(k: usize, multi_starts: usize, eps: f64) -> Vec<Vec<f64>> {
    let presets_3: [[f64; 3]; 8] = [
        [0.995, 0.94, 0.78],
        [0.998, 0.96, 0.85],
        [0.990, 0.92, 0.70],
        [0.997, 0.90, 0.60],
        [0.985, 0.88, 0.55],
        [0.999, 0.97, 0.90],
        [0.975, 0.82, 0.45],
        [0.992, 0.95, 0.88],
    ];

    let n_starts = multi_starts.max(1);
    let mut starts = Vec::with_capacity(n_starts);
    for s in 0..n_starts {
        if k == 3 && s < presets_3.len() {
            starts.push(presets_3[s].to_vec());
        } else {
            let mut v = Vec::with_capacity(k);
            let top = (0.996 - 0.008 * ((s % 5) as f64)).clamp(0.5, 1.0 - 2.0 * eps);
            let span = 0.05 + 0.04 * ((s / 5 + 1) as f64);
            for j in 0..k {
                let frac = if k == 1 {
                    0.0
                } else {
                    (j as f64) / ((k - 1) as f64)
                };
                let lam = (top - span * (k as f64) * frac * 0.25).clamp(
                    ((k - j) as f64) * 2.0 * eps,
                    1.0 - ((j + 1) as f64) * 2.0 * eps,
                );
                v.push(lam);
            }
            // Enforce strict descending separation
            for j in 1..k {
                if v[j] >= v[j - 1] - 2.0 * eps {
                    v[j] = (v[j - 1] - 3.0 * eps).max(((k - j) as f64) * 2.0 * eps);
                }
            }
            starts.push(v);
        }
    }
    starts
}

impl JszModel {
    /// Constructs a JSZ estimator after validating configuration invariants.
    pub fn new(config: JszConfig) -> Result<Self> {
        if config.n_factors == 0 {
            return Err(TermstructError::InvalidInput(
                "JSZ n_factors must be >= 1".into(),
            ));
        }
        if config.max_maturity_periods < 2 {
            return Err(TermstructError::InvalidInput(
                "JSZ max_maturity_periods must be >= 2".into(),
            ));
        }
        if !config.min_eigenvalue_gap.is_finite() || config.min_eigenvalue_gap <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "JSZ min_eigenvalue_gap must be finite and > 0".into(),
            ));
        }
        Ok(Self { config })
    }

    /// Evaluates exact latent and rotated Riccati bond-pricing loadings for candidate
    /// canonical parameters `(lambda_q, k_inf_q, omega_p)` and portfolio weight matrix `W`.
    pub fn riccati_loadings(
        &self,
        lambda_q: &[f64],
        k_inf_q: f64,
        omega_p: &Matrix,
        weights: &Matrix,
        observed_maturities_periods: &[usize],
        dt_years: f64,
    ) -> Result<JszRiccatiLoadings> {
        let k = self.config.n_factors;
        let m = observed_maturities_periods.len();
        if lambda_q.len() != k {
            return Err(TermstructError::DimensionMismatch {
                context: "JszModel::riccati_loadings (lambda_q)".into(),
                expected: format!("length {k}"),
                actual: format!("{}", lambda_q.len()),
            });
        }
        if omega_p.rows() != k || omega_p.cols() != k {
            return Err(TermstructError::DimensionMismatch {
                context: "JszModel::riccati_loadings (omega_p)".into(),
                expected: format!("{k}x{k}"),
                actual: format!("{}x{}", omega_p.rows(), omega_p.cols()),
            });
        }
        if weights.rows() != k || weights.cols() != m {
            return Err(TermstructError::DimensionMismatch {
                context: "JszModel::riccati_loadings (weights)".into(),
                expected: format!("{k}x{m}"),
                actual: format!("{}x{}", weights.rows(), weights.cols()),
            });
        }
        if m < k {
            return Err(TermstructError::InvalidInput(format!(
                "JSZ riccati_loadings requires at least K={k} observed maturities, got {m}"
            )));
        }
        if observed_maturities_periods.contains(&0) {
            return Err(TermstructError::InvalidMaturity(
                "JSZ observed_maturities_periods must all be >= 1".into(),
            ));
        }
        if lambda_q.iter().any(|v| !v.is_finite()) {
            return Err(TermstructError::InvalidInput(
                "JSZ lambda_q must contain only finite values".into(),
            ));
        }
        if !k_inf_q.is_finite() || !dt_years.is_finite() || dt_years <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "k_inf_q and dt_years must be finite (dt_years > 0)".into(),
            ));
        }
        let max_obs = observed_maturities_periods
            .iter()
            .copied()
            .fold(1usize, usize::max);
        let n_max = self.config.max_maturity_periods.max(max_obs);

        let core = evaluate_riccati_core(
            lambda_q,
            Some(k_inf_q),
            omega_p,
            weights,
            observed_maturities_periods,
            n_max,
            dt_years,
            None,
            None,
        )?;

        build_riccati_loadings_struct(&core, None, None, omega_p, dt_years, n_max)
    }

    /// Fits the JSZ canonical Gaussian ATSM via two-stage concentrated BFGS MLE.
    pub fn fit_panel(&self, panel: &YieldPanel) -> Result<JszResult> {
        let k = self.config.n_factors;
        let m = panel.n_maturities();
        if m <= k {
            return Err(TermstructError::InvalidInput(format!(
                "JSZ requires strictly more observed maturities ({m}) than factors ({k})"
            )));
        }
        let dt = panel.frequency.dt_years()?;
        let obs_mats = panel.maturities_periods.as_ref().ok_or_else(|| {
            TermstructError::InvalidMaturity(
                "JSZ requires observed maturities on integer multiples of the sampling period"
                    .into(),
            )
        })?;
        let max_obs = obs_mats.iter().copied().fold(1usize, usize::max);
        let n_max = self.config.max_maturity_periods.max(max_obs);

        // 1. PCA to construct orthonormal portfolio weights W (K x M) and P_t = W Y_t
        let mut pca_cfg = self.config.pca.clone();
        pca_cfg.n_factors = k;
        pca_cfg.standardize_factors = false;
        let pca = extract_pca(panel, &pca_cfg)?;

        let t_obs = panel.n_obs();
        let t_trans = panel.n_transitions();
        if t_trans <= k + 1 {
            return Err(TermstructError::InvalidInput(format!(
                "insufficient transitions T={t_trans} for {k}-factor JSZ VAR(1)"
            )));
        }

        // 2. Closed-form OLS MLE for physical portfolio VAR(1): P_t = K_0P^P + K_1P^P P_{t-1} + u_t
        let p_slice = pca.portfolios.as_slice();
        let mut p_lag_aug_data = Vec::with_capacity(t_trans * (k + 1));
        let mut p_plus_data = Vec::with_capacity(t_trans * k);
        for t in 0..t_trans {
            p_lag_aug_data.push(1.0);
            p_lag_aug_data.extend_from_slice(&p_slice[t * k..(t + 1) * k]);
            p_plus_data.extend_from_slice(&p_slice[(t + 1) * k..(t + 2) * k]);
        }
        let p_lag_aug_t = Matrix::from_row_major(t_trans, k + 1, p_lag_aug_data)?;
        let p_plus = Matrix::from_row_major(t_trans, k, p_plus_data)?;
        let qr_var = Qr::decompose(&p_lag_aug_t)?;
        let psi_p_t = qr_var.solve_ls_mat(&p_plus)?; // (K+1) x K

        let mut k0_p = Vec::with_capacity(k);
        for j in 0..k {
            k0_p.push(psi_p_t.get(0, j)?);
        }
        let mut k1_p_data = vec![0.0; k * k];
        for r in 0..k {
            for c in 0..k {
                k1_p_data[r * k + c] = psi_p_t.get(1 + c, r)?;
            }
        }
        let k1_p = Matrix::from_row_major(k, k, k1_p_data)?;

        let u_hat_t = p_plus.sub(&p_lag_aug_t.matmul(&psi_p_t)?)?; // T x K
        let s_p_hat = u_hat_t
            .transpose()
            .matmul(&u_hat_t)?
            .scale(1.0 / (t_trans as f64))?
            .symmetrize()?;
        let chol_sp = Cholesky::decompose(&s_p_hat)?;

        // Prepare Y_+ (rows 1..=T) and sample means
        let y_plus = panel.yields.submatrix(1, t_trans, 0, m)?;
        let mut y_bar_plus = vec![0.0; m];
        for (j, yb_j) in y_bar_plus.iter_mut().enumerate().take(m) {
            let mut acc = KahanSum::new();
            for t in 0..t_trans {
                acc.add(y_plus.get(t, j)?);
            }
            *yb_j = acc.value() / (t_trans as f64);
        }
        let mut p_bar_plus = vec![0.0; k];
        for (j, pb_j) in p_bar_plus.iter_mut().enumerate().take(k) {
            let mut acc = KahanSum::new();
            for t in 0..t_trans {
                acc.add(p_plus.get(t, j)?);
            }
            *pb_j = acc.value() / (t_trans as f64);
        }

        let d_e = match self.config.likelihood_convention {
            JszLikelihoodConvention::ExactOrthogonalComplement => (m - k) as f64,
            JszLikelihoodConvention::FullCrossSection => m as f64,
        };

        let ctx = JszLikelihoodContext::from_panel_data(
            k,
            m,
            t_trans,
            d_e,
            n_max,
            dt,
            self.config.min_eigenvalue_gap,
            obs_mats.clone(),
            pca.weights.clone(),
            y_plus,
            p_plus,
            y_bar_plus,
            p_bar_plus,
            s_p_hat.clone(),
            chol_sp.lower.clone(),
        )?;

        // 3. Stage A: Multi-start 3-D warm start over eta (fixed Omega_P = S_P_hat),
        // parallelized via std::thread::scope respecting self.config.n_threads with workspace reuse
        let starts =
            stage_a_initial_lambdas(k, self.config.multi_starts, self.config.min_eigenvalue_gap);
        let mut stage_a_cfg = self.config.bfgs.clone();
        stage_a_cfg.max_iterations = stage_a_cfg.max_iterations.min(150);

        let n_starts = starts.len();
        let workers = resolve_threads(self.config.n_threads, n_starts);
        let chunk_size = n_starts.div_ceil(workers);
        let mut stage_a_results: Vec<Option<(f64, Vec<f64>)>> = vec![None; n_starts];

        std::thread::scope(|s| {
            for (st_chunk, out_chunk) in starts
                .chunks(chunk_size)
                .zip(stage_a_results.chunks_mut(chunk_size))
            {
                let ctx_ref = &ctx;
                let l_fixed = &chol_sp.lower;
                let cfg_ref = &stage_a_cfg;
                s.spawn(move || {
                    let Ok(mut ws) = JszEvalWorkspace::new(ctx_ref.k, ctx_ref.m, ctx_ref.n_max)
                    else {
                        return;
                    };
                    for (lam0, slot) in st_chunk.iter().zip(out_chunk.iter_mut()) {
                        let Ok(eta0) = lambda_to_eta(lam0, ctx_ref.eps_gap) else {
                            continue;
                        };
                        if let Ok(opt) = minimize_bfgs_into(&eta0, cfg_ref, |e, grad_out| {
                            ctx_ref.eval_stage_a_ws(e, l_fixed, &mut ws, grad_out)
                        }) {
                            if opt.value.is_finite() {
                                *slot = Some((opt.value, opt.x));
                            }
                        }
                    }
                });
            }
        });

        let best_eta = stage_a_results
            .into_iter()
            .flatten()
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, e)| e)
            .ok_or_else(|| TermstructError::ConvergenceFailure {
                algorithm: "JszModel Stage A multi-start BFGS".into(),
                iterations: 0,
                detail: "all multi-start initializations failed to evaluate".into(),
            })?;

        // 4. Stage B: Full joint BFGS MLE over (eta, u_chol[, k_inf_q]) with reusable workspace
        let mut ws_b = JszEvalWorkspace::new(k, m, n_max)?;
        let u_chol_0 = pack_cholesky(&chol_sp.lower)?;
        let (lam_a, _, _) = eta_to_lambda(&best_eta, self.config.min_eigenvalue_gap)?;
        let eval_a =
            ctx.eval_structural_ws(&lam_a, None, &chol_sp.lower, true, false, &mut ws_b)?;

        let mut theta0 = Vec::new();
        theta0.extend_from_slice(&best_eta);
        theta0.extend_from_slice(&u_chol_0);
        if !self.config.concentrate_k_inf_q {
            theta0.push(eval_a.k_inf_q);
        }

        let conc = self.config.concentrate_k_inf_q;
        let n_chol = k * (k + 1) / 2;
        // Diagonal preconditioning: scale off-diagonal L_ij entries by their row diagonal L_ii_0
        // so all BFGS variables are O(1), preventing 10^8 Hessian conditioning blow-up.
        let mut pscale = Vec::with_capacity(theta0.len());
        pscale.extend(std::iter::repeat_n(1.0_f64, k));
        for i in 0..k {
            let lii = chol_sp.lower.get(i, i)?.abs().max(1e-8);
            for j in 0..=i {
                pscale.push(if i == j { 1.0 } else { lii });
            }
        }
        if !conc {
            pscale.push(eval_a.k_inf_q.abs().max(1e-4));
        }
        let z0: Vec<f64> = theta0
            .iter()
            .zip(pscale.iter())
            .map(|(&t, &s)| t / s)
            .collect();
        let mut th_buf = vec![0.0_f64; theta0.len()];
        let mut stage_b_cfg = self.config.bfgs.clone();
        stage_b_cfg.rel_f_tol = stage_b_cfg.rel_f_tol.min(1e-14);
        let bfgs_z = minimize_bfgs_into(&z0, &stage_b_cfg, |z, grad_out| {
            for ((dst, &zi), &si) in th_buf.iter_mut().zip(z.iter()).zip(pscale.iter()) {
                *dst = zi * si;
            }
            let val = ctx.eval_stage_b_ws(&th_buf, conc, &mut ws_b, grad_out)?;
            for (gi, &si) in grad_out.iter_mut().zip(pscale.iter()) {
                *gi *= si;
            }
            Ok(val)
        })?;
        let mut bfgs_res = bfgs_z;
        for (xi, &si) in bfgs_res.x.iter_mut().zip(pscale.iter()) {
            *xi *= si;
        }

        let final_eta = &bfgs_res.x[0..k];
        let final_u_chol = &bfgs_res.x[k..(k + n_chol)];
        let (final_lambda_q, _, _) = eta_to_lambda(final_eta, self.config.min_eigenvalue_gap)?;
        let final_l_p = unpack_cholesky(final_u_chol, k)?;
        let final_omega_p = final_l_p.matmul(&final_l_p.transpose())?.symmetrize()?;
        let final_k_override = if conc {
            None
        } else {
            Some(bfgs_res.x[k + n_chol])
        };

        let final_eval = ctx.eval_structural_ws(
            &final_lambda_q,
            final_k_override,
            &final_l_p,
            true,
            false,
            &mut ws_b,
        )?;
        let final_k_inf_q = final_eval.k_inf_q;
        let final_sigma_e = final_eval.sigma_e_sq.max(0.0).sqrt();

        let core = evaluate_riccati_core(
            &final_lambda_q,
            Some(final_k_inf_q),
            &final_omega_p,
            &pca.weights,
            obs_mats,
            n_max,
            dt,
            None,
            None,
        )?;

        // 5. Portfolio-space Q dynamics & market prices of risk
        let mut diag_lam = Matrix::zeros(k, k)?;
        for (j, &lam_j) in final_lambda_q.iter().enumerate().take(k) {
            diag_lam.set(j, j, lam_j)?;
        }
        let k1_q = core.b_w.matmul(&diag_lam)?.matmul(&core.b_w_inv)?;
        let mut k0x_q = vec![0.0; k];
        k0x_q[0] = final_k_inf_q;
        let bw_k0x = core.b_w.matvec(&k0x_q)?;
        let eye_minus_k1q = Matrix::identity(k)?.sub(&k1_q)?;
        let shift_aw = eye_minus_k1q.matvec(&core.a_w)?;
        let k0_q: Vec<f64> = bw_k0x
            .iter()
            .zip(shift_aw.iter())
            .map(|(&a, &b)| a + b)
            .collect();

        let ones_k = vec![1.0; k];
        let rho_1p = core.b_w_inv.transpose().matvec(&ones_k)?;
        let rho_0p = -dot(&rho_1p, &core.a_w)?;

        let lambda_0p: Vec<f64> = k0_p.iter().zip(k0_q.iter()).map(|(&p, &q)| p - q).collect();
        let lambda_1p = k1_p.sub(&k1_q)?;

        // 6. Full Riccati loadings (actual Q and risk-neutral P) across 1..=n_max
        let loadings = build_riccati_loadings_struct(
            &core,
            Some((&k0_p, &k1_p, rho_0p, &rho_1p)),
            None,
            &final_omega_p,
            dt,
            n_max,
        )?;

        // 7. Decomposition across all T_obs dates and 1..=n_max maturities (parallel + K=3 fast path)
        let mut fitted_data = vec![0.0; t_obs * n_max];
        let mut rf_data = vec![0.0; t_obs * n_max];
        let mut tp_data = vec![0.0; t_obs * n_max];
        let bp_slice = loadings.b_p_yield.as_slice();
        let bp_rf_slice = loadings.b_p_yield_rf.as_slice();
        let a_p_ref = &loadings.a_p_yield;
        let a_rf_ref = &loadings.a_p_yield_rf;
        let decomp_workers = if t_obs >= 1024 {
            resolve_threads(self.config.n_threads, t_obs / 256)
        } else {
            1
        };
        let fill_jsz_chunk = |p_chunk: &[f64],
                              n_rows: usize,
                              fit_ch: &mut [f64],
                              rf_ch: &mut [f64],
                              tp_ch: &mut [f64]| {
            if k == 3 {
                for local_t in 0..n_rows {
                    let pt = &p_chunk[local_t * 3..(local_t + 1) * 3];
                    let p0 = pt[0];
                    let p1 = pt[1];
                    let p2 = pt[2];
                    let base = local_t * n_max;
                    for idx in 0..n_max {
                        let bo = idx * 3;
                        let y_fit = fmadd(
                            bp_slice[bo + 2],
                            p2,
                            fmadd(bp_slice[bo + 1], p1, fmadd(bp_slice[bo], p0, a_p_ref[idx])),
                        );
                        let y_rf = fmadd(
                            bp_rf_slice[bo + 2],
                            p2,
                            fmadd(
                                bp_rf_slice[bo + 1],
                                p1,
                                fmadd(bp_rf_slice[bo], p0, a_rf_ref[idx]),
                            ),
                        );
                        let pos = base + idx;
                        fit_ch[pos] = y_fit;
                        rf_ch[pos] = y_rf;
                        tp_ch[pos] = y_fit - y_rf;
                    }
                }
            } else {
                for local_t in 0..n_rows {
                    let pt = &p_chunk[local_t * k..(local_t + 1) * k];
                    let base = local_t * n_max;
                    for idx in 0..n_max {
                        let y_fit =
                            a_p_ref[idx] + dot_unrolled(&bp_slice[idx * k..(idx + 1) * k], pt);
                        let y_rf =
                            a_rf_ref[idx] + dot_unrolled(&bp_rf_slice[idx * k..(idx + 1) * k], pt);
                        let pos = base + idx;
                        fit_ch[pos] = y_fit;
                        rf_ch[pos] = y_rf;
                        tp_ch[pos] = y_fit - y_rf;
                    }
                }
            }
        };
        if decomp_workers <= 1 {
            fill_jsz_chunk(p_slice, t_obs, &mut fitted_data, &mut rf_data, &mut tp_data);
        } else {
            let rows_per_worker = t_obs.div_ceil(decomp_workers);
            let elems_per_worker = rows_per_worker * n_max;
            std::thread::scope(|s| {
                let mut row_start = 0usize;
                for ((fit_ch, rf_ch), tp_ch) in fitted_data
                    .chunks_mut(elems_per_worker)
                    .zip(rf_data.chunks_mut(elems_per_worker))
                    .zip(tp_data.chunks_mut(elems_per_worker))
                {
                    let n_rows = fit_ch.len() / n_max;
                    let p_chunk = &p_slice[row_start * k..(row_start + n_rows) * k];
                    s.spawn(move || {
                        fill_jsz_chunk(p_chunk, n_rows, fit_ch, rf_ch, tp_ch);
                    });
                    row_start += n_rows;
                }
            });
        }

        let maturities_years: Vec<f64> = loadings
            .maturities_periods
            .iter()
            .map(|&n| (n as f64) * dt)
            .collect();

        let decomposition = TermPremiaDecomposition {
            dates: panel.dates.clone(),
            maturities_periods: loadings.maturities_periods.clone(),
            maturities_years,
            fitted_yields: Matrix::from_row_major(t_obs, n_max, fitted_data)?,
            risk_neutral_yields: Matrix::from_row_major(t_obs, n_max, rf_data)?,
            term_premia: Matrix::from_row_major(t_obs, n_max, tp_data)?,
            pure_expectations_yields: None,
        };

        // 8. Observed yield RMSE across all T_obs dates and M observed maturities
        let mut sq_err = KahanSum::new();
        for t in 0..t_obs {
            for (j, &n_per) in obs_mats.iter().enumerate() {
                let diff =
                    panel.yields.get(t, j)? - decomposition.fitted_yields.get(t, n_per - 1)?;
                sq_err.add(diff * diff);
            }
        }
        let yield_rmse = (sq_err.value() / ((t_obs * m) as f64)).sqrt();

        // 9. Likelihood summary & AIC/BIC
        let total_log_lik = final_eval.log_lik_p + final_eval.log_lik_q;
        let n_params = k + k * k + n_chol + k + 2;
        let aic = 2.0 * (n_params as f64) - 2.0 * total_log_lik;
        let bic = (n_params as f64) * (t_trans as f64).ln() - 2.0 * total_log_lik;
        let likelihood = JszLikelihoodComponents {
            total_log_lik,
            log_lik_p: final_eval.log_lik_p,
            log_lik_q: final_eval.log_lik_q,
            n_params,
            aic,
            bic,
        };

        // 10. Observed Fisher & QMLE Huber-White Sandwich covariance in structural coordinates
        // [lambda_q (K), k_inf_q (1), vech(L_P) (K(K+1)/2), sigma_e (1)]
        let (
            fisher_covariance,
            sandwich_covariance,
            standard_errors,
            sandwich_standard_errors,
            p_values,
        ) = if self.config.compute_standard_errors {
            let mut struct_x = Vec::with_capacity(k + 1 + n_chol + 1);
            struct_x.extend_from_slice(&final_lambda_q);
            struct_x.push(final_k_inf_q);
            for i in 0..k {
                for j in 0..=i {
                    struct_x.push(final_l_p.get(i, j)?);
                }
            }
            struct_x.push(final_sigma_e.max(1e-7));

            // Helper returning per-transition negative log-likelihoods for BOTH exact
            // cancellation-free Hessian and Huber-White sandwich scores (reusing workspace buffers!)
            let eval_step_nll_ws = |s: &[f64],
                                    lp_mat: &mut Matrix,
                                    ws: &mut JszEvalWorkspace,
                                    y_work: &mut [f64],
                                    out: &mut [f64]|
             -> Result<()> {
                let lam = &s[0..k];
                let kinf = s[k];
                lp_mat.fill_zeros();
                let lp_s = lp_mat.as_mut_slice();
                let mut idx = k + 1;
                for i in 0..k {
                    for j in 0..=i {
                        lp_s[i * k + j] = s[idx];
                        idx += 1;
                    }
                }
                let sig_e = s[k + 1 + n_chol];
                if sig_e <= 0.0 || !sig_e.is_finite() {
                    return Err(TermstructError::InvalidInput("non-positive sigma_e".into()));
                }
                transpose_into(lp_mat, &mut ws.l_p_t);
                lp_mat.matmul_into(&ws.l_p_t, &mut ws.omega_p)?;
                symmetrize_in_place(&mut ws.omega_p);

                ws.b_x_all[0..k].fill(0.0);
                for n in 1..=ctx.n_max {
                    let prev_off = (n - 1) * k;
                    let cur_off = n * k;
                    for (j, &lam_j) in lam.iter().enumerate().take(k) {
                        ws.b_x_all[cur_off + j] = fmadd(lam_j, ws.b_x_all[prev_off + j], -1.0);
                    }
                }
                {
                    let bx_dst = ws.b_x_obs.as_mut_slice();
                    for (i, (&n_per, &scale)) in
                        ctx.obs_mats.iter().zip(ctx.obs_scales.iter()).enumerate()
                    {
                        let src_row = &ws.b_x_all[n_per * k..(n_per + 1) * k];
                        let dst_row = &mut bx_dst[i * k..(i + 1) * k];
                        for j in 0..k {
                            dst_row[j] = scale * src_row[j];
                        }
                    }
                }
                ctx.weights.matmul_into(&ws.b_x_obs, &mut ws.b_w)?;
                let det_bw = ws.lu_ws.det_and_inverse_into(
                    &ws.b_w,
                    &mut ws.b_w_inv,
                    "jsz::eval_step_nll_ws (B_W)",
                )?;
                if !det_bw.is_finite() || det_bw.abs() < 1e-14 {
                    return Err(TermstructError::SingularMatrix {
                        context: "jsz::eval_step_nll_ws (B_W)".into(),
                        pivot: det_bw,
                    });
                }
                ws.b_x_obs.matmul_into(&ws.b_w_inv, &mut ws.b_p_obs)?;
                transpose_into(&ws.b_w_inv, &mut ws.bw_inv_t);
                ws.b_w_inv.matmul_into(&ws.omega_p, &mut ws.tmp_kk)?;
                ws.tmp_kk.matmul_into(&ws.bw_inv_t, &mut ws.omega_x)?;
                symmetrize_in_place(&mut ws.omega_x);

                ws.c1_all[0] = 0.0;
                ws.c0_all[0] = 0.0;
                if k == 3 {
                    let ox = ws.omega_x.as_slice();
                    let (o00, o01, o02) = (ox[0], ox[1], ox[2]);
                    let (o11, o12, o22) = (ox[4], ox[5], ox[8]);
                    for n in 1..=ctx.n_max {
                        let b_prev = &ws.b_x_all[(n - 1) * 3..n * 3];
                        let (b0, b1, b2) = (b_prev[0], b_prev[1], b_prev[2]);
                        ws.c1_all[n] = ws.c1_all[n - 1] + b0;
                        let quad = b0 * (o00 * b0 + 2.0 * (o01 * b1 + o02 * b2))
                            + b1 * (o11 * b1 + 2.0 * o12 * b2)
                            + o22 * b2 * b2;
                        ws.c0_all[n] = ws.c0_all[n - 1] + 0.5 * quad;
                    }
                } else {
                    for n in 1..=ctx.n_max {
                        let b_prev = &ws.b_x_all[(n - 1) * k..n * k];
                        ws.c1_all[n] = ws.c1_all[n - 1] + b_prev[0];
                        ws.omega_x.matvec_into(b_prev, &mut ws.k_buf1)?;
                        ws.c0_all[n] = ws.c0_all[n - 1] + 0.5 * dot_unrolled(b_prev, &ws.k_buf1);
                    }
                }
                for (i, (&n_per, &scale)) in
                    ctx.obs_mats.iter().zip(ctx.obs_scales.iter()).enumerate()
                {
                    ws.a_x_obs[i] = scale * fmadd(kinf, ws.c1_all[n_per], ws.c0_all[n_per]);
                }
                ctx.weights.matvec_into(&ws.a_x_obs, &mut ws.k_buf1)?;
                ws.b_p_obs.matvec_into(&ws.k_buf1, &mut ws.m_buf)?;
                for i in 0..ctx.m {
                    ws.a_p_obs[i] = ws.a_x_obs[i] - ws.m_buf[i];
                }

                let mut log_det_acc = KahanSum::new();
                for i in 0..k {
                    let d = lp_mat.as_slice()[i * k + i];
                    if d <= 0.0 || !d.is_finite() {
                        return Err(TermstructError::NotPositiveDefinite {
                            context: "jsz::eval_step_nll_ws (L_P)".into(),
                            index: i,
                            value: d,
                        });
                    }
                    log_det_acc.add(d.ln());
                }
                let log_det = 2.0 * log_det_acc.value();
                let sig2 = sig_e * sig_e;
                let inv_2sig2 = 0.5 / sig2;
                let const_term = 0.5 * ((k as f64) * (2.0 * PI).ln() + log_det)
                    + 0.5 * ctx.d_e * ((2.0 * PI).ln() + sig2.ln());

                // Fused single-pass SSR + triangular forward solve (zero fitted_s buffer)
                let y_s = ctx.y_plus.as_slice();
                let p_s = ctx.p_plus.as_slice();
                let bp_s = ws.b_p_obs.as_slice();
                let u_s = u_hat_t.as_slice();
                let lp_data = lp_mat.as_slice();
                if k == 3 {
                    let inv_l00 = 1.0 / lp_data[0];
                    let inv_l11 = 1.0 / lp_data[4];
                    let inv_l22 = 1.0 / lp_data[8];
                    let (l10, l20, l21) = (lp_data[3], lp_data[6], lp_data[7]);
                    for (t, out_t) in out.iter_mut().enumerate().take(ctx.t_trans) {
                        let p_row = &p_s[t * 3..(t + 1) * 3];
                        let (p0, p1, p2) = (p_row[0], p_row[1], p_row[2]);
                        let y_row = &y_s[t * ctx.m..(t + 1) * ctx.m];
                        let mut ssr_t = 0.0_f64;
                        for (i, &yi) in y_row.iter().enumerate().take(ctx.m) {
                            let bo = i * 3;
                            let fit_i = fmadd(
                                bp_s[bo + 2],
                                p2,
                                fmadd(bp_s[bo + 1], p1, fmadd(bp_s[bo], p0, ws.a_p_obs[i])),
                            );
                            let e = yi - fit_i;
                            ssr_t = fmadd(e, e, ssr_t);
                        }
                        let u_t = &u_s[t * 3..(t + 1) * 3];
                        let y0 = u_t[0] * inv_l00;
                        let y1 = fmadd(-l10, y0, u_t[1]) * inv_l11;
                        let y2 = fmadd(-l21, y1, fmadd(-l20, y0, u_t[2])) * inv_l22;
                        let quad_p = fmadd(y2, y2, fmadd(y1, y1, y0 * y0));
                        *out_t = const_term + 0.5 * quad_p + ssr_t * inv_2sig2;
                    }
                } else {
                    for (t, out_t) in out.iter_mut().enumerate().take(ctx.t_trans) {
                        let p_row = &p_s[t * k..(t + 1) * k];
                        let y_row = &y_s[t * ctx.m..(t + 1) * ctx.m];
                        let mut ssr_t = 0.0_f64;
                        for i in 0..ctx.m {
                            let fit_i =
                                ws.a_p_obs[i] + dot_unrolled(&bp_s[i * k..(i + 1) * k], p_row);
                            let e = y_row[i] - fit_i;
                            ssr_t = fmadd(e, e, ssr_t);
                        }
                        let u_t = &u_s[t * k..(t + 1) * k];
                        let mut quad_p = 0.0_f64;
                        for i in 0..k {
                            let mut acc = 0.0_f64;
                            let l_row = i * k;
                            for j in 0..i {
                                acc = fmadd(lp_data[l_row + j], y_work[j], acc);
                            }
                            let yi = (u_t[i] - acc) / lp_data[l_row + i];
                            y_work[i] = yi;
                            quad_p = fmadd(yi, yi, quad_p);
                        }
                        *out_t = const_term + 0.5 * quad_p + ssr_t * inv_2sig2;
                    }
                }
                Ok(())
            };

            // Multi-core per-observation cancellation-free Hessian with reusable workspace per worker
            let p_dim = struct_x.len();
            let hess_res = (|| -> Result<Matrix> {
                let t_len = ctx.t_trans;
                let mut s0 = vec![0.0_f64; t_len];
                let mut ws0 = JszEvalWorkspace::new(k, m, n_max)?;
                let mut lp0 = Matrix::zeros(k, k)?;
                let mut yw0 = vec![0.0_f64; k];
                eval_step_nll_ws(&struct_x, &mut lp0, &mut ws0, &mut yw0, &mut s0)?;
                let steps: Vec<f64> = struct_x
                    .iter()
                    .map(|&xi| {
                        let ax = xi.abs();
                        if ax > 1e-12 {
                            (self.config.hessian.rel_step * ax)
                                .max(self.config.hessian.min_step.min(0.1 * ax))
                        } else {
                            self.config.hessian.min_step.max(1e-10)
                        }
                    })
                    .collect();
                let n_pairs = p_dim * (p_dim + 1) / 2;
                let mut pairs = Vec::with_capacity(n_pairs);
                for i in 0..p_dim {
                    for j in i..p_dim {
                        pairs.push((i, j));
                    }
                }
                let workers = resolve_threads(self.config.n_threads, n_pairs);
                let chunk_size = n_pairs.div_ceil(workers);
                let mut pair_vals = vec![0.0_f64; n_pairs];
                let ok_flag = std::sync::atomic::AtomicBool::new(true);
                std::thread::scope(|s| {
                    let mut start = 0usize;
                    for out_chunk in pair_vals.chunks_mut(chunk_size) {
                        let len = out_chunk.len();
                        let pair_slice = &pairs[start..start + len];
                        let sx_ref = &struct_x;
                        let s0_ref = &s0;
                        let steps_ref = &steps;
                        let eval_ref = &eval_step_nll_ws;
                        let ok_ref = &ok_flag;
                        s.spawn(move || {
                            let Ok(mut ws) = JszEvalWorkspace::new(k, m, n_max) else {
                                ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                return;
                            };
                            let Ok(mut lp_mat) = Matrix::zeros(k, k) else {
                                ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                return;
                            };
                            let mut y_work = vec![0.0_f64; k];
                            let mut work = sx_ref.to_vec();
                            let mut sp = vec![0.0_f64; t_len];
                            let mut sm = vec![0.0_f64; t_len];
                            let mut spp = vec![0.0_f64; t_len];
                            let mut spm = vec![0.0_f64; t_len];
                            let mut smp = vec![0.0_f64; t_len];
                            let mut smm = vec![0.0_f64; t_len];
                            for (dst, &(i, j)) in out_chunk.iter_mut().zip(pair_slice.iter()) {
                                let hi = steps_ref[i];
                                if i == j {
                                    work[i] = sx_ref[i] + hi;
                                    let r1 =
                                        eval_ref(&work, &mut lp_mat, &mut ws, &mut y_work, &mut sp);
                                    work[i] = sx_ref[i] - hi;
                                    let r2 =
                                        eval_ref(&work, &mut lp_mat, &mut ws, &mut y_work, &mut sm);
                                    work[i] = sx_ref[i];
                                    if r1.is_err() || r2.is_err() {
                                        ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                    let mut acc = KahanSum::new();
                                    for ((&vp, &v0), &vm) in
                                        sp.iter().zip(s0_ref.iter()).zip(sm.iter())
                                    {
                                        acc.add((vp - v0) + (vm - v0));
                                    }
                                    *dst = acc.value() / (hi * hi);
                                } else {
                                    let hj = steps_ref[j];
                                    work[i] = sx_ref[i] + hi;
                                    work[j] = sx_ref[j] + hj;
                                    let r1 = eval_ref(
                                        &work,
                                        &mut lp_mat,
                                        &mut ws,
                                        &mut y_work,
                                        &mut spp,
                                    );
                                    work[j] = sx_ref[j] - hj;
                                    let r2 = eval_ref(
                                        &work,
                                        &mut lp_mat,
                                        &mut ws,
                                        &mut y_work,
                                        &mut spm,
                                    );
                                    work[i] = sx_ref[i] - hi;
                                    let r3 = eval_ref(
                                        &work,
                                        &mut lp_mat,
                                        &mut ws,
                                        &mut y_work,
                                        &mut smm,
                                    );
                                    work[j] = sx_ref[j] + hj;
                                    let r4 = eval_ref(
                                        &work,
                                        &mut lp_mat,
                                        &mut ws,
                                        &mut y_work,
                                        &mut smp,
                                    );
                                    work[i] = sx_ref[i];
                                    work[j] = sx_ref[j];
                                    if r1.is_err() || r2.is_err() || r3.is_err() || r4.is_err() {
                                        ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                    let mut acc = KahanSum::new();
                                    for (((&vpp, &vpm), &vmp), &vmm) in
                                        spp.iter().zip(spm.iter()).zip(smp.iter()).zip(smm.iter())
                                    {
                                        acc.add((vpp - vpm) - (vmp - vmm));
                                    }
                                    *dst = acc.value() / (4.0 * hi * hj);
                                }
                            }
                        });
                        start += len;
                    }
                });
                if !ok_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(TermstructError::NumericalInstability(
                        "JSZ parallel Hessian evaluation failed".into(),
                    ));
                }
                let mut hess_data = vec![0.0_f64; p_dim * p_dim];
                for (&(i, j), &v) in pairs.iter().zip(pair_vals.iter()) {
                    if !v.is_finite() {
                        return Err(TermstructError::NumericalInstability(
                            "non-finite JSZ Hessian entry".into(),
                        ));
                    }
                    hess_data[i * p_dim + j] = v;
                    hess_data[j * p_dim + i] = v;
                }
                Matrix::from_row_major(p_dim, p_dim, hess_data)
            })();

            let fisher_opt = match hess_res {
                Ok(h) => {
                    // Symmetrically equilibrate H -> D^{-1} H D^{-1} before inversion (cond 3e10 -> O(10))
                    let mut inv_d = Vec::with_capacity(p_dim);
                    let mut ok_d = true;
                    for i in 0..p_dim {
                        let di = h.get(i, i).unwrap_or(0.0);
                        if !di.is_finite() || di <= 0.0 {
                            ok_d = false;
                            break;
                        }
                        inv_d.push(1.0 / di.sqrt());
                    }
                    if ok_d {
                        let mut c_data = vec![0.0_f64; p_dim * p_dim];
                        let hs = h.as_slice();
                        for i in 0..p_dim {
                            for j in 0..p_dim {
                                c_data[i * p_dim + j] = hs[i * p_dim + j] * inv_d[i] * inv_d[j];
                            }
                        }
                        Matrix::from_row_major(p_dim, p_dim, c_data)
                            .and_then(|c| {
                                Cholesky::decompose(&c)
                                    .and_then(|ch| ch.inverse())
                                    .or_else(|_| Lu::decompose(&c).and_then(|lu| lu.inverse()))
                            })
                            .and_then(|mut cinv| {
                                let cs = cinv.as_mut_slice();
                                for i in 0..p_dim {
                                    for j in 0..p_dim {
                                        cs[i * p_dim + j] *= inv_d[i] * inv_d[j];
                                    }
                                }
                                cinv.symmetrize()
                            })
                            .ok()
                    } else {
                        Cholesky::decompose(&h)
                            .and_then(|c| c.inverse())
                            .or_else(|_| Lu::decompose(&h).and_then(|lu| lu.inverse()))
                            .ok()
                    }
                }
                Err(_) => None,
            };

            if let Some(ref h_inv) = fisher_opt {
                let mut se_f = Vec::with_capacity(p_dim);
                for i in 0..p_dim {
                    se_f.push(h_inv.get(i, i)?.max(0.0).sqrt());
                }

                // Multi-core per-observation score matrix G^T (p_dim x t_trans) reusing workspace
                let mut g_cols_flat = vec![0.0; p_dim * ctx.t_trans];
                let score_workers = resolve_threads(self.config.n_threads, p_dim);
                let col_chunk = p_dim.div_ceil(score_workers);
                let ok_flag = std::sync::atomic::AtomicBool::new(true);

                std::thread::scope(|s| {
                    let mut col_start = 0usize;
                    for out_slice in g_cols_flat.chunks_mut(col_chunk * ctx.t_trans) {
                        let n_cols = out_slice.len() / ctx.t_trans;
                        let sx_ref = &struct_x;
                        let ok_ref = &ok_flag;
                        let eval_ref = &eval_step_nll_ws;
                        let t_len = ctx.t_trans;
                        s.spawn(move || {
                            let Ok(mut ws) = JszEvalWorkspace::new(k, m, n_max) else {
                                ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                return;
                            };
                            let Ok(mut lp_mat) = Matrix::zeros(k, k) else {
                                ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                return;
                            };
                            let mut y_work = vec![0.0; k];
                            let mut vp = vec![0.0; t_len];
                            let mut vm = vec![0.0; t_len];
                            let mut work = sx_ref.to_vec();
                            for local_j in 0..n_cols {
                                let j = col_start + local_j;
                                let ax = sx_ref[j].abs();
                                let h_step = if ax > 1e-12 {
                                    (1e-5 * ax).max(1e-7_f64.min(0.1 * ax))
                                } else {
                                    1e-7
                                };
                                work[j] = sx_ref[j] + h_step;
                                let rp =
                                    eval_ref(&work, &mut lp_mat, &mut ws, &mut y_work, &mut vp);
                                work[j] = sx_ref[j] - h_step;
                                let rm =
                                    eval_ref(&work, &mut lp_mat, &mut ws, &mut y_work, &mut vm);
                                work[j] = sx_ref[j];
                                match (rp, rm) {
                                    (Ok(()), Ok(())) => {
                                        let dst =
                                            &mut out_slice[local_j * t_len..(local_j + 1) * t_len];
                                        let inv_2h = 1.0 / (2.0 * h_step);
                                        for ((d, &a), &b) in
                                            dst.iter_mut().zip(vp.iter()).zip(vm.iter())
                                        {
                                            *d = (a - b) * inv_2h;
                                        }
                                    }
                                    _ => {
                                        ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                }
                            }
                        });
                        col_start += n_cols;
                    }
                });

                if ok_flag.load(std::sync::atomic::Ordering::Relaxed) {
                    let mut j_data = vec![0.0; p_dim * p_dim];
                    for a in 0..p_dim {
                        let col_a = &g_cols_flat[a * ctx.t_trans..(a + 1) * ctx.t_trans];
                        for b in a..p_dim {
                            let col_b = &g_cols_flat[b * ctx.t_trans..(b + 1) * ctx.t_trans];
                            let val = dot_blocked_compensated(col_a, col_b);
                            j_data[a * p_dim + b] = val;
                            j_data[b * p_dim + a] = val;
                        }
                    }
                    let j_mat = Matrix::from_row_major(p_dim, p_dim, j_data)?;
                    let sand = h_inv.matmul(&j_mat)?.matmul(h_inv)?.symmetrize()?;
                    let mut se_s = Vec::with_capacity(p_dim);
                    let mut pvals = Vec::with_capacity(p_dim);
                    for (i, &sx_i) in struct_x.iter().enumerate().take(p_dim) {
                        let s_i = sand.get(i, i)?.max(0.0).sqrt();
                        let z = if s_i > 1e-30 { sx_i / s_i } else { 0.0 };
                        se_s.push(s_i);
                        pvals.push((2.0 * normal_sf(z.abs())).clamp(0.0, 1.0));
                    }
                    (fisher_opt, Some(sand), Some(se_f), Some(se_s), Some(pvals))
                } else {
                    let mut pvals = Vec::with_capacity(p_dim);
                    for (i, &sx_i) in struct_x.iter().enumerate().take(p_dim) {
                        let z = if se_f[i] > 1e-30 { sx_i / se_f[i] } else { 0.0 };
                        pvals.push((2.0 * normal_sf(z.abs())).clamp(0.0, 1.0));
                    }
                    (fisher_opt, None, Some(se_f), None, Some(pvals))
                }
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        let r_inf_q = final_k_inf_q / (1.0 - final_lambda_q[0]);
        let canonical = JszCanonicalParams {
            lambda_q: final_lambda_q,
            k_inf_q: final_k_inf_q,
            r_inf_q,
            chol_omega_p: final_l_p,
            omega_p: final_omega_p,
            omega_x: core.omega_x,
            sigma_e: final_sigma_e,
        };

        let portfolio = JszPortfolioParams {
            k0_p,
            k1_p,
            k0_q,
            k1_q,
            lambda_0p,
            lambda_1p,
            rho_0p,
            rho_1p,
            a_w: core.a_w,
            b_w: core.b_w,
        };

        Ok(JszResult {
            config: self.config.clone(),
            pca,
            canonical,
            portfolio,
            loadings,
            likelihood,
            decomposition,
            yield_rmse,
            fisher_covariance,
            sandwich_covariance,
            standard_errors,
            sandwich_standard_errors,
            p_values,
            iterations: bfgs_res.iterations,
            status: bfgs_res.status,
        })
    }
}

fn build_riccati_loadings_struct(
    core: &RiccatiCore,
    p_measure: Option<(&[f64], &Matrix, f64, &[f64])>,
    _unused: Option<()>,
    omega_p: &Matrix,
    dt_years: f64,
    n_max: usize,
) -> Result<JszRiccatiLoadings> {
    let k = core.b_w.rows();
    let bw_inv_t = core.b_w_inv.transpose();

    let mut maturities_periods = Vec::with_capacity(n_max);
    let mut a_x_price = Vec::with_capacity(n_max);
    let mut b_x_price_data = Vec::with_capacity(n_max * k);
    let mut a_p_yield = Vec::with_capacity(n_max);
    let mut b_p_yield_data = Vec::with_capacity(n_max * k);

    let mut b_xn = vec![0.0; k];
    let mut b_pn = vec![0.0; k];
    for n in 1..=n_max {
        maturities_periods.push(n);
        a_x_price.push(core.a_x_all[n]);
        let bx_row = &core.b_x_all[n * k..(n + 1) * k];
        b_x_price_data.extend_from_slice(bx_row);

        let inv_tau = -1.0 / ((n as f64) * dt_years);
        let a_xn = inv_tau * core.a_x_all[n];
        for j in 0..k {
            b_xn[j] = inv_tau * bx_row[j];
        }
        bw_inv_t.matvec_into(&b_xn, &mut b_pn)?;
        let a_pn = a_xn - dot_unrolled(&b_pn, &core.a_w);
        a_p_yield.push(a_pn);
        b_p_yield_data.extend_from_slice(&b_pn);
    }

    let (a_p_yield_rf, b_p_yield_rf_data) = if let Some((k0_p, k1_p, rho_0p, rho_1p)) = p_measure {
        let k1_p_t = k1_p.transpose();
        let mut a_rf_vec = Vec::with_capacity(n_max);
        let mut b_rf_data = Vec::with_capacity(n_max * k);
        let mut a_prev = 0.0;
        let mut b_prev = vec![0.0; k];
        let mut op_b = vec![0.0; k];
        let mut k1t_b = vec![0.0; k];
        let mut b_cur = vec![0.0; k];
        for n in 1..=n_max {
            omega_p.matvec_into(&b_prev, &mut op_b)?;
            let a_cur =
                a_prev + dot_unrolled(&b_prev, k0_p) + 0.5 * dot_unrolled(&b_prev, &op_b) - rho_0p;
            k1_p_t.matvec_into(&b_prev, &mut k1t_b)?;
            for j in 0..k {
                b_cur[j] = k1t_b[j] - rho_1p[j];
            }

            let inv_tau = -1.0 / ((n as f64) * dt_years);
            a_rf_vec.push(inv_tau * a_cur);
            for &bv in &b_cur {
                b_rf_data.push(inv_tau * bv);
            }
            a_prev = a_cur;
            b_prev.copy_from_slice(&b_cur);
        }
        (a_rf_vec, b_rf_data)
    } else {
        (a_p_yield.clone(), b_p_yield_data.clone())
    };

    Ok(JszRiccatiLoadings {
        maturities_periods,
        a_x_price,
        b_x_price: Matrix::from_row_major(n_max, k, b_x_price_data)?,
        a_p_yield,
        b_p_yield: Matrix::from_row_major(n_max, k, b_p_yield_data)?,
        a_p_yield_rf,
        b_p_yield_rf: Matrix::from_row_major(n_max, k, b_p_yield_rf_data)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::Frequency;
    use crate::optim::numerical_gradient_4pt;
    use crate::rng::Xoshiro256PlusPlus;

    #[test]
    fn test_jsz_analytical_gradients_match_4pt_central_differences() -> Result<()> {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(777);
        let t_obs = 40usize;
        let m = 6usize;
        let k = 3usize;
        let obs_mats = vec![12, 24, 36, 60, 84, 120];
        let dt = 1.0 / 12.0;

        // Synthetic smooth yield panel
        let mut y_data = Vec::with_capacity(t_obs * m);
        let mut dates = Vec::with_capacity(t_obs);
        let mut l = 0.045;
        let mut s = -0.01;
        let mut c = 0.005;
        for t in 0..t_obs {
            dates.push(format!("D{t:03}"));
            l = 0.045 + 0.95 * (l - 0.045) + 0.002 * rng.next_standard_normal();
            s = -0.01 + 0.9 * (s + 0.01) + 0.0015 * rng.next_standard_normal();
            c = 0.005 + 0.8 * (c - 0.005) + 0.001 * rng.next_standard_normal();
            for &n_per in &obs_mats {
                let tau = (n_per as f64) * dt;
                let f1 = (1.0 - (-0.4 * tau).exp()) / (0.4 * tau);
                let f2 = f1 - (-0.4 * tau).exp();
                let y = l + s * f1 + c * f2 + 0.0005 * rng.next_standard_normal();
                y_data.push(y);
            }
        }
        let mat_years: Vec<f64> = obs_mats.iter().map(|&n| (n as f64) * dt).collect();
        let panel = YieldPanel::new(
            dates,
            mat_years,
            Matrix::from_row_major(t_obs, m, y_data)?,
            Frequency::Monthly,
        )?;
        let pca = extract_pca(
            &panel,
            &PcaConfig {
                n_factors: k,
                ..PcaConfig::default()
            },
        )?;

        let t_trans = t_obs - 1;
        let y_plus = panel.yields.submatrix(1, t_trans, 0, m)?;
        let p_plus = pca.portfolios.submatrix(1, t_trans, 0, k)?;
        let mut y_bar_plus = vec![0.0; m];
        for (j, yb_j) in y_bar_plus.iter_mut().enumerate().take(m) {
            for t in 0..t_trans {
                *yb_j += y_plus.get(t, j)?;
            }
            *yb_j /= t_trans as f64;
        }
        let mut p_bar_plus = vec![0.0; k];
        for (j, pb_j) in p_bar_plus.iter_mut().enumerate().take(k) {
            for t in 0..t_trans {
                *pb_j += p_plus.get(t, j)?;
            }
            *pb_j /= t_trans as f64;
        }
        let s_p_hat = Matrix::identity(k)?.scale(1e-5)?;
        let l_p_fixed = Cholesky::decompose(&s_p_hat)?.lower;

        let ctx = JszLikelihoodContext::from_panel_data(
            k,
            m,
            t_trans,
            (m - k) as f64,
            120,
            dt,
            1e-4,
            obs_mats,
            pca.weights,
            y_plus,
            p_plus,
            y_bar_plus,
            p_bar_plus,
            s_p_hat.clone(),
            Cholesky::decompose(&s_p_hat)?.lower,
        )?;
        let mut ws = JszEvalWorkspace::new(k, m, 120)?;

        // 1. Stage A analytical gradient vs 4-point central diff
        let eta0 = lambda_to_eta(&[0.985, 0.91, 0.72], 1e-4)?;
        let mut g_a = vec![0.0; k];
        ctx.eval_stage_a_ws(&eta0, &l_p_fixed, &mut ws, &mut g_a)?;
        let g_a_num = numerical_gradient_4pt(&eta0, 1e-5, |e| {
            let (lam, _, _) = eta_to_lambda(e, 1e-4)?;
            Ok(ctx
                .eval_structural_ws(&lam, None, &l_p_fixed, false, false, &mut ws)?
                .neg_log_lik)
        })?;
        for j in 0..k {
            let rel = (g_a[j] - g_a_num[j]).abs() / g_a_num[j].abs().max(1.0);
            assert!(
                rel < 1e-7,
                "Stage A grad[{j}] mismatch: analytic={} numeric={} rel={rel:.3e}",
                g_a[j],
                g_a_num[j]
            );
        }

        // 2. Stage B analytical gradient (concentrated k_inf_q) vs 4-point central diff
        let mut theta_conc = eta0.clone();
        theta_conc.extend(pack_cholesky(&l_p_fixed)?);
        let mut g_b = vec![0.0; theta_conc.len()];
        ctx.eval_stage_b_ws(&theta_conc, true, &mut ws, &mut g_b)?;
        let g_b_num = numerical_gradient_4pt(&theta_conc, 1e-5, |th| {
            let (lam, _, _) = eta_to_lambda(&th[0..k], 1e-4)?;
            let lp = unpack_cholesky(&th[k..], k)?;
            Ok(ctx
                .eval_structural_ws(&lam, None, &lp, true, false, &mut ws)?
                .neg_log_lik)
        })?;
        for j in 0..theta_conc.len() {
            let rel = (g_b[j] - g_b_num[j]).abs() / g_b_num[j].abs().max(1.0);
            assert!(
                rel < 1e-7,
                "Stage B (conc) grad[{j}] mismatch: analytic={} numeric={} rel={rel:.3e}",
                g_b[j],
                g_b_num[j]
            );
        }

        // 3. Stage B analytical gradient (unconcentrated explicit k_inf_q) vs 4-point central diff
        let mut theta_full = theta_conc;
        theta_full.push(0.0002);
        let mut g_f = vec![0.0; theta_full.len()];
        ctx.eval_stage_b_ws(&theta_full, false, &mut ws, &mut g_f)?;
        let g_f_num = numerical_gradient_4pt(&theta_full, 1e-5, |th| {
            let n_c = k * (k + 1) / 2;
            let (lam, _, _) = eta_to_lambda(&th[0..k], 1e-4)?;
            let lp = unpack_cholesky(&th[k..(k + n_c)], k)?;
            let kinf = th[k + n_c];
            Ok(ctx
                .eval_structural_ws(&lam, Some(kinf), &lp, true, false, &mut ws)?
                .neg_log_lik)
        })?;
        for j in 0..theta_full.len() {
            let rel = (g_f[j] - g_f_num[j]).abs() / g_f_num[j].abs().max(1.0);
            assert!(
                rel < 1e-7,
                "Stage B (full) grad[{j}] mismatch: analytic={} numeric={} rel={rel:.3e}",
                g_f[j],
                g_f_num[j]
            );
        }

        Ok(())
    }
}
