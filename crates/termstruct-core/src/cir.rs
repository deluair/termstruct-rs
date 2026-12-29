//! Cox, Ingersoll & Ross (1985, *Econometrica*) square-root short-rate model:
//! exact overflow-free closed-form bond pricing, exact non-central chi-square transition
//! density, and Duan–Simonato (1999) quasi-maximum likelihood Kalman filter estimator.

use std::f64::consts::PI;

use crate::data::{TermPremiaDecomposition, YieldPanel};
use crate::error::{Result, TermstructError};
use crate::linalg::{
    dot_blocked_compensated, dot_unrolled, ln_bessel_i_scaled, normal_sf, resolve_threads,
    Cholesky, KahanSum, Lu, Matrix,
};
use crate::optim::{
    minimize_bfgs_into, numerical_gradient_into, numerical_hessian_sum_parallel, BfgsConfig,
    BfgsResult, NumericalHessianConfig, OptimizationStatus,
};

/// Structural parameters of the Cox–Ingersoll–Ross (1985) square-root model.
///
/// Under `P`: `dr_t = kappa_p * (theta_p - r_t) dt + sigma * sqrt(r_t) dW_t^P`.
/// Under `Q`: `kappa_q = kappa_p + lambda`, `kappa_q * theta_q = kappa_p * theta_p`.
#[derive(Debug, Clone, PartialEq)]
pub struct CirParams {
    /// Physical mean-reversion speed `kappa^P > 0` (annualized).
    pub kappa_p: f64,
    /// Physical long-run short-rate mean `theta^P > 0` (decimal annualized).
    pub theta_p: f64,
    /// Square-root diffusion volatility `sigma > 0` (annualized).
    pub sigma: f64,
    /// Market price of risk parameter `lambda` (`kappa^Q = kappa^P + lambda`).
    pub lambda: f64,
}

impl CirParams {
    /// Validates strict positivity and finiteness of CIR parameters (and optionally enforces
    /// the Feller condition `2 * kappa_p * theta_p >= sigma^2`).
    pub fn validate(&self, enforce_feller: bool) -> Result<()> {
        if !self.kappa_p.is_finite() || self.kappa_p <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "CIR kappa_p must be finite and > 0, got {}",
                self.kappa_p
            )));
        }
        if !self.theta_p.is_finite() || self.theta_p <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "CIR theta_p must be finite and > 0, got {}",
                self.theta_p
            )));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "CIR sigma must be finite and > 0, got {}",
                self.sigma
            )));
        }
        if !self.lambda.is_finite() {
            return Err(TermstructError::InvalidInput(
                "CIR lambda must be finite".into(),
            ));
        }
        let ratio = self.feller_ratio();
        if enforce_feller && ratio < 1.0 {
            return Err(TermstructError::FellerViolation {
                kappa: self.kappa_p,
                theta: self.theta_p,
                sigma: self.sigma,
                feller_ratio: ratio,
            });
        }
        Ok(())
    }

    /// Computes the Feller ratio `2 * kappa^P * theta^P / sigma^2` (`>= 1.0` guarantees `r_t > 0`).
    #[inline]
    pub fn feller_ratio(&self) -> f64 {
        (2.0 * self.kappa_p * self.theta_p) / (self.sigma * self.sigma)
    }

    /// Risk-neutral mean-reversion parameter `kappa^Q = kappa^P + lambda`.
    #[inline]
    pub fn kappa_q(&self) -> f64 {
        self.kappa_p + self.lambda
    }

    /// Strictly positive characteristic root `gamma = sqrt((kappa^Q)^2 + 2 * sigma^2)`.
    #[inline]
    pub fn gamma(&self) -> f64 {
        let kq = self.kappa_q();
        (kq * kq + 2.0 * self.sigma * self.sigma).sqrt()
    }
}

/// Exact overflow-free CIR bond-pricing coefficients `P(r, tau) = exp(A(tau) - B(tau) * r)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CirBondPricing {
    /// Maturity in years `tau > 0`.
    pub maturity_years: f64,
    /// Characteristic root `gamma = sqrt((kappa^Q)^2 + 2 * sigma^2)`.
    pub gamma: f64,
    /// Log affine intercept `A(tau) = ln(cal_A(tau))`.
    pub a: f64,
    /// Affine short-rate loading `B(tau)`.
    pub b: f64,
    /// Yield intercept `d(tau) = -A(tau) / tau`.
    pub yield_intercept: f64,
    /// Yield short-rate loading `H(tau) = B(tau) / tau`.
    pub yield_loading: f64,
}

/// Configuration for CIR QML Kalman-filter maximum likelihood estimation (Duan & Simonato, 1999).
#[derive(Debug, Clone, PartialEq)]
pub struct CirKalmanConfig {
    /// Whether to constrain `2 * kappa^P * theta^P >= sigma^2` during BFGS optimization.
    pub enforce_feller: bool,
    /// Positive floor applied to filtered state `max(r_{t|t}, state_floor)` for `Q_t > 0`.
    pub state_floor: f64,
    /// If `true`, estimates maturity-specific measurement error standard deviations.
    pub heteroskedastic_measurement_error: bool,
    /// Optional user-supplied initial parameter guess.
    pub initial_params: Option<CirParams>,
    /// Whether to compute observed Fisher standard errors at the MLE.
    pub compute_standard_errors: bool,
    /// Number of worker threads for `std::thread::scope` multi-start and Hessian evaluation
    /// (`0` queries `std::thread::available_parallelism`).
    pub n_threads: usize,
    /// BFGS optimizer configuration.
    pub bfgs: BfgsConfig,
    /// Numerical Hessian settings.
    pub hessian: NumericalHessianConfig,
}

impl Default for CirKalmanConfig {
    fn default() -> Self {
        Self {
            enforce_feller: false,
            state_floor: 1e-8,
            heteroskedastic_measurement_error: false,
            initial_params: None,
            compute_standard_errors: true,
            n_threads: 0,
            bfgs: BfgsConfig::default(),
            hessian: NumericalHessianConfig::default(),
        }
    }
}

/// Output of the Duan–Simonato (1999) state-dependent QML Kalman filter for CIR.
#[derive(Debug, Clone, PartialEq)]
pub struct CirKalmanOutput {
    /// Quasi-maximum log-likelihood across the yield panel.
    pub log_lik: f64,
    /// Per-date QML log-likelihood contributions (`len == T_obs`).
    pub step_log_lik: Vec<f64>,
    /// Filtered short-rate path `r_{t|t}` (`len == T_obs`).
    pub filtered_short_rate: Vec<f64>,
    /// Filtered state variances `P_{t|t}` (`len == T_obs`).
    pub filtered_variance: Vec<f64>,
    /// Smoothed short-rate path `r_{t|T}` (`len == T_obs`).
    pub smoothed_short_rate: Vec<f64>,
    /// Smoothed state variances `P_{t|T}` (`len == T_obs`).
    pub smoothed_variance: Vec<f64>,
    /// Innovation matrix (`T_obs x M`).
    pub innovations: Matrix,
    /// Number of time steps where state positivity truncation `r_{t|t} < state_floor` triggered.
    pub truncation_count: usize,
}

/// Complete output of Cox–Ingersoll–Ross (1985) QML Kalman MLE.
#[derive(Debug, Clone, PartialEq)]
pub struct CirResult {
    /// Configuration used for estimation.
    pub config: CirKalmanConfig,
    /// Estimated structural parameters.
    pub params: CirParams,
    /// Observed Feller ratio `2 * kappa^P * theta^P / sigma^2`.
    pub feller_ratio: f64,
    /// Estimated measurement-error standard deviations (`len == M`, decimal annualized).
    pub measurement_error_std: Vec<f64>,
    /// Filtered/smoothed state trajectories and QML log-likelihood.
    pub kalman: CirKalmanOutput,
    /// Model-implied yields, risk-neutral yields, and term premia across observed maturities.
    pub decomposition: TermPremiaDecomposition,
    /// Root-mean-square yield pricing error across observed maturities (decimal annualized).
    pub yield_rmse: f64,
    /// Akaike Information Criterion.
    pub aic: f64,
    /// Bayesian Information Criterion.
    pub bic: f64,
    /// Observed Fisher covariance matrix (when enabled).
    pub fisher_covariance: Option<Matrix>,
    /// Duan–Simonato (1999) QMLE Huber–White sandwich covariance `H^{-1} J H^{-1}`.
    pub sandwich_covariance: Option<Matrix>,
    /// Inverse observed Fisher standard errors for `[kappa_p, theta_p, sigma, lambda, sigma_e...]`.
    pub standard_errors: Option<Vec<f64>>,
    /// Consistent QMLE Huber–White sandwich standard errors.
    pub sandwich_standard_errors: Option<Vec<f64>>,
    /// Two-sided asymptotic normal p-values (using QMLE sandwich SEs when available).
    pub p_values: Option<Vec<f64>>,
    /// Outer BFGS iterations executed.
    pub iterations: usize,
    /// Optimizer termination status.
    pub status: OptimizationStatus,
}

/// Cox, Ingersoll & Ross (1985) short-rate model pricing and Kalman MLE entry point.
#[derive(Debug, Clone, PartialEq)]
pub struct CirModel {
    /// QML Kalman MLE configuration.
    pub config: CirKalmanConfig,
}

impl CirModel {
    /// Creates a CIR model estimator with the supplied configuration.
    pub fn new(config: CirKalmanConfig) -> Result<Self> {
        if !config.state_floor.is_finite() || config.state_floor <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "CIR state_floor must be finite and > 0".into(),
            ));
        }
        Ok(Self { config })
    }

    /// Evaluates exact overflow-free and cancellation-free CIR bond-pricing coefficients
    /// `A(tau)` and `B(tau)`.
    pub fn bond_pricing(params: &CirParams, maturity_years: f64) -> Result<CirBondPricing> {
        params.validate(false)?;
        if !maturity_years.is_finite() || maturity_years <= 0.0 {
            return Err(TermstructError::InvalidMaturity(format!(
                "CIR maturity_years must be finite and > 0, got {maturity_years}"
            )));
        }
        let tau = maturity_years;
        let kq = params.kappa_q();
        let sig2 = params.sigma * params.sigma;
        let gamma = params.gamma();
        let g_tau = gamma * tau;

        // Exact rationalized identity (gamma + kq) * (gamma - kq) = 2 * sigma^2
        // eliminates catastrophic cancellation for arbitrarily large negative or positive kq.
        let (g_plus_kq, g_minus_kq) = if kq >= 0.0 {
            let gp = gamma + kq;
            (gp, (2.0 * sig2) / gp)
        } else {
            let gm = gamma - kq;
            ((2.0 * sig2) / gm, gm)
        };

        let eval_b = |s: f64| -> Result<f64> {
            let gs = gamma * s;
            let one_minus_exp = -(-gs).exp_m1();
            let denom = g_plus_kq + g_minus_kq * (-gs).exp();
            if !denom.is_finite() || denom <= 0.0 {
                return Err(TermstructError::NumericalInstability(
                    "invalid CIR bond pricing denominator".into(),
                ));
            }
            Ok((2.0 * one_minus_exp) / denom)
        };

        let b = eval_b(tau)?;
        let a = if g_tau < 0.05 {
            // Exact Riccati relation A(tau) = -kappa_p * theta_p * \int_0^tau B(s) ds
            // evaluated via 5-point Gauss-Legendre quadrature (exact to < 1e-15 without O(tau) log cancellation)
            const GL5_X: [f64; 5] = [
                -0.906_179_845_938_664,
                -0.538_469_310_105_683_1,
                0.0,
                0.538_469_310_105_683_1,
                0.906_179_845_938_664,
            ];
            const GL5_W: [f64; 5] = [
                0.236_926_885_056_189_08,
                0.478_628_670_499_366_47,
                0.568_888_888_888_888_9,
                0.478_628_670_499_366_47,
                0.236_926_885_056_189_08,
            ];
            let half_tau = 0.5 * tau;
            let mut quad = 0.0_f64;
            for (&xi, &wi) in GL5_X.iter().zip(GL5_W.iter()) {
                let s = half_tau * (1.0 + xi);
                quad += wi * eval_b(s)?;
            }
            -params.kappa_p * params.theta_p * half_tau * quad
        } else {
            let feller_exp = (2.0 * params.kappa_p * params.theta_p) / sig2;
            let denom = g_plus_kq + g_minus_kq * (-g_tau).exp();
            if !denom.is_finite() || denom <= 0.0 {
                return Err(TermstructError::NumericalInstability(
                    "invalid CIR log denominator".into(),
                ));
            }
            feller_exp * (-0.5 * g_minus_kq * tau - (denom / (2.0 * gamma)).ln())
        };

        if !a.is_finite() || !b.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite CIR bond pricing coefficients".into(),
            ));
        }

        Ok(CirBondPricing {
            maturity_years: tau,
            gamma,
            a,
            b,
            yield_intercept: -a / tau,
            yield_loading: b / tau,
        })
    }

    /// Evaluates exact CIR zero-coupon bond price `P(r_t, tau)` and continuously compounded yield.
    pub fn price_and_yield(
        params: &CirParams,
        short_rate: f64,
        maturity_years: f64,
    ) -> Result<(f64, f64)> {
        if !short_rate.is_finite() || short_rate < 0.0 {
            return Err(TermstructError::InvalidInput(
                "CIR short_rate must be finite and >= 0".into(),
            ));
        }
        let coef = Self::bond_pricing(params, maturity_years)?;
        let log_p = coef.a - coef.b * short_rate;
        Ok((log_p.exp(), -log_p / maturity_years))
    }

    /// Evaluates the exact CIR non-central chi-square log transition density `ln f(r_next | r_curr)`.
    pub fn exact_log_transition_density(
        params: &CirParams,
        r_curr: f64,
        r_next: f64,
        dt_years: f64,
    ) -> Result<f64> {
        params.validate(false)?;
        if !r_curr.is_finite() || r_curr <= 0.0 || !r_next.is_finite() || r_next <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "CIR transition density requires strictly positive finite short rates".into(),
            ));
        }
        if !dt_years.is_finite() || dt_years <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "dt_years must be strictly positive and finite".into(),
            ));
        }
        let kp_dt = params.kappa_p * dt_years;
        let f_exp = (-kp_dt).exp();
        let one_minus_f = -(-kp_dt).exp_m1();
        let sig2 = params.sigma * params.sigma;

        let c_delta = (2.0 * params.kappa_p) / (sig2 * one_minus_f);
        let q = (2.0 * params.kappa_p * params.theta_p) / sig2 - 1.0;
        let u = c_delta * r_curr * f_exp;
        let v = c_delta * r_next;
        let z = 2.0 * (u * v).sqrt();
        let diff_sqrt = u.sqrt() - v.sqrt();

        // Cancellation-free: -u - v + ln I_q(2 sqrt(u v)) == -(sqrt(u) - sqrt(v))^2 + ln(e^{-z} I_q(z))
        let ln_i_scaled = ln_bessel_i_scaled(q, z)?;
        let log_pdf = c_delta.ln() - diff_sqrt * diff_sqrt + 0.5 * q * (v / u).ln() + ln_i_scaled;
        if !log_pdf.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite CIR exact log transition density".into(),
            ));
        }
        Ok(log_pdf)
    }

    /// Runs the Duan–Simonato (1999) state-dependent QML Kalman filter on a yield panel.
    pub fn kalman_filter(
        params: &CirParams,
        measurement_error_std: &[f64],
        state_floor: f64,
        panel: &YieldPanel,
    ) -> Result<CirKalmanOutput> {
        params.validate(false)?;
        if !state_floor.is_finite() || state_floor <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "CIR state_floor must be finite and > 0".into(),
            ));
        }
        let m = panel.n_maturities();
        let t_obs = panel.n_obs();
        if measurement_error_std.len() != m {
            return Err(TermstructError::DimensionMismatch {
                context: "CirModel::kalman_filter (measurement_error_std)".into(),
                expected: format!("length {m}"),
                actual: format!("{}", measurement_error_std.len()),
            });
        }

        let mut r_diag = Vec::with_capacity(m);
        let mut ln_det_r = KahanSum::new();
        for &se in measurement_error_std {
            if !se.is_finite() || se <= 0.0 {
                return Err(TermstructError::InvalidInput(format!(
                    "measurement_error_std must be strictly positive and finite, got {se}"
                )));
            }
            let v = se * se;
            r_diag.push(v);
            ln_det_r.add(v.ln());
        }
        let ln_det_r_val = ln_det_r.value();

        let dt = panel.frequency.dt_years()?;
        let kp_dt = params.kappa_p * dt;
        let f_mat = (-kp_dt).exp();
        let one_minus_f = -(-kp_dt).exp_m1();
        let c_state = params.theta_p * one_minus_f;
        let sig2 = params.sigma * params.sigma;
        let q0 = params.theta_p * (sig2 / (2.0 * params.kappa_p)) * one_minus_f * one_minus_f;
        let q1 = (sig2 / params.kappa_p) * f_mat * one_minus_f;
        let stat_var = (params.theta_p * sig2) / (2.0 * params.kappa_p);

        let mut d_vec = Vec::with_capacity(m);
        let mut h_vec = Vec::with_capacity(m);
        let mut w_vec = Vec::with_capacity(m);
        let mut inv_r_diag = Vec::with_capacity(m);
        let mut h_rinv_h = 0.0_f64;
        for (j, &tau) in panel.maturities_years.iter().enumerate() {
            let bp = Self::bond_pricing(params, tau)?;
            d_vec.push(bp.yield_intercept);
            h_vec.push(bp.yield_loading);
            let inv_rj = 1.0 / r_diag[j];
            inv_r_diag.push(inv_rj);
            let wj = bp.yield_loading * inv_rj;
            w_vec.push(wj);
            h_rinv_h += bp.yield_loading * wj;
        }
        if !h_rinv_h.is_finite() || h_rinv_h <= 0.0 {
            return Err(TermstructError::NumericalInstability(
                "invalid H^T R^{-1} H in CIR Kalman filter".into(),
            ));
        }
        let inv_h_rinv_h = 1.0 / h_rinv_h;

        let mut pred_r = vec![0.0_f64; t_obs];
        let mut pred_p = vec![0.0_f64; t_obs];
        let mut filt_r = vec![0.0_f64; t_obs];
        let mut filt_p = vec![0.0_f64; t_obs];
        let mut step_log_lik = Vec::with_capacity(t_obs);
        let mut innov_data = vec![0.0; t_obs * m];
        let mut y_shift_buf = vec![0.0; m];
        let mut truncation_count = 0usize;
        let mut var_ll_acc = KahanSum::new();
        let const_term = (m as f64) * (2.0 * PI).ln() + ln_det_r_val;
        let y_slice = panel.yields.as_slice();

        for t in 0..t_obs {
            let (r_pred, p_pred) = if t == 0 {
                (params.theta_p, stat_var)
            } else {
                let r_prev = filt_r[t - 1].max(state_floor);
                let q_t = q0 + q1 * r_prev;
                (
                    c_state + f_mat * filt_r[t - 1],
                    f_mat * f_mat * filt_p[t - 1] + q_t,
                )
            };
            pred_r[t] = r_pred;
            pred_p[t] = p_pred;

            // Exact cancellation-free R^{-1}-orthogonal GLS projection
            let row_off = t * m;
            let mut w_dot_yshift = 0.0_f64;
            for j in 0..m {
                let ys = y_slice[row_off + j] - d_vec[j];
                y_shift_buf[j] = ys;
                innov_data[row_off + j] = ys - h_vec[j] * r_pred;
                w_dot_yshift += w_vec[j] * ys;
            }
            let r_hat = w_dot_yshift * inv_h_rinv_h;
            let mut ssr_perp = 0.0_f64;
            for j in 0..m {
                let ep = y_shift_buf[j] - h_vec[j] * r_hat;
                ssr_perp += ep * ep * inv_r_diag[j];
            }

            let diff = r_hat - r_pred;
            let p_h = p_pred * h_rinv_h;
            let alpha = 1.0 + p_h;
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(TermstructError::NumericalInstability(
                    "invalid Sherman-Morrison denominator in CIR Kalman filter".into(),
                ));
            }
            let inv_alpha = 1.0 / alpha;
            let quad = ssr_perp + (h_rinv_h * diff * diff) * inv_alpha;
            let var_t = alpha.ln() + quad;
            step_log_lik.push(-0.5 * (const_term + var_t));
            var_ll_acc.add(var_t);

            let mut r_filt = r_pred + (p_h * inv_alpha) * diff;
            if r_filt < state_floor {
                r_filt = state_floor;
                truncation_count += 1;
            }
            let p_filt = p_pred * inv_alpha;

            filt_r[t] = r_filt;
            filt_p[t] = p_filt;
        }

        // RTS smoother (positivity-floored for CIR short-rate consistency)
        let mut smooth_r = filt_r.clone();
        let mut smooth_p = filt_p.clone();
        if t_obs >= 2 {
            for t in (0..(t_obs - 1)).rev() {
                let p_next_pred = pred_p[t + 1];
                let j_gain = if p_next_pred > 1e-30 {
                    (f_mat * filt_p[t]) / p_next_pred
                } else {
                    0.0
                };
                smooth_r[t] =
                    (filt_r[t] + j_gain * (smooth_r[t + 1] - pred_r[t + 1])).max(state_floor);
                smooth_p[t] =
                    (filt_p[t] + j_gain * j_gain * (smooth_p[t + 1] - p_next_pred)).max(0.0);
            }
        }

        let log_lik = -0.5 * ((t_obs as f64) * const_term + var_ll_acc.value());
        if !log_lik.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite CIR QML Kalman log-likelihood".into(),
            ));
        }

        Ok(CirKalmanOutput {
            log_lik,
            step_log_lik,
            filtered_short_rate: filt_r,
            filtered_variance: filt_p,
            smoothed_short_rate: smooth_r,
            smoothed_variance: smooth_p,
            innovations: Matrix::from_row_major(t_obs, m, innov_data)?,
            truncation_count,
        })
    }

    /// Fits the CIR (1985) model to a yield panel via Duan–Simonato QML Kalman BFGS MLE.
    pub fn fit_panel(&self, panel: &YieldPanel) -> Result<CirResult> {
        let m = panel.n_maturities();
        let t_obs = panel.n_obs();
        let dt = panel.frequency.dt_years()?;
        let y_slice = panel.yields.as_slice();

        // Data-driven positive short-rate baseline
        let mut mean_short = KahanSum::new();
        for t in 0..t_obs {
            mean_short.add(y_slice[t * m].max(1e-4));
        }
        let theta0 = (mean_short.value() / (t_obs as f64)).clamp(0.005, 0.25);

        let enforce_feller = self.config.enforce_feller;
        let state_floor = self.config.state_floor;
        let hetero = self.config.heteroskedastic_measurement_error;
        let n_se = if hetero { m } else { 1 };

        let unpack_into = |u: &[f64], se_out: &mut [f64]| -> Result<CirParams> {
            let kappa_p = clamp_exp(u[0])?;
            let theta_p = clamp_exp(u[1])?;
            let sigma = if enforce_feller {
                let bound = (2.0 * kappa_p * theta_p).sqrt();
                bound * sigmoid(u[2]).clamp(1e-6, 1.0 - 1e-12)
            } else {
                clamp_exp(u[2])?
            };
            let lambda = u[3];
            let params = CirParams {
                kappa_p,
                theta_p,
                sigma,
                lambda,
            };
            if hetero {
                for (j, dst) in se_out.iter_mut().enumerate().take(m) {
                    *dst = clamp_exp(u[4 + j])?;
                }
            } else {
                let s = clamp_exp(u[4])?;
                se_out.fill(s);
            }
            Ok(params)
        };

        let pack = |p: &CirParams, se: &[f64]| -> Vec<f64> {
            let phi2 = if enforce_feller {
                let bound = (2.0 * p.kappa_p * p.theta_p).sqrt();
                let frac = (p.sigma / bound).clamp(1e-4, 1.0 - 1e-4);
                (frac / (1.0 - frac)).ln()
            } else {
                p.sigma.ln()
            };
            let mut u = vec![p.kappa_p.ln(), p.theta_p.ln(), phi2, p.lambda];
            if hetero {
                for &s in se {
                    u.push(s.ln());
                }
            } else {
                u.push(se[0].ln());
            }
            u
        };

        let starts: Vec<CirParams> = if let Some(ref init) = self.config.initial_params {
            init.validate(enforce_feller)?;
            vec![init.clone()]
        } else {
            let make_start = |kp: f64, th: f64, sig: f64, lam: f64| -> CirParams {
                let adj_sig = if enforce_feller {
                    sig.min(0.85 * (2.0 * kp * th).sqrt())
                } else {
                    sig
                };
                CirParams {
                    kappa_p: kp,
                    theta_p: th,
                    sigma: adj_sig.max(1e-3),
                    lambda: lam,
                }
            };
            vec![
                make_start(0.20, theta0, 0.08, -0.05),
                make_start(0.50, theta0, 0.12, -0.10),
                make_start(0.08, theta0, 0.05, -0.02),
            ]
        };

        let init_se = vec![0.003; m];
        let bfgs_cfg = &self.config.bfgs;
        let n_starts = starts.len();
        let workers = resolve_threads(self.config.n_threads, n_starts);
        let chunk_size = n_starts.div_ceil(workers);
        let mut candidates: Vec<Option<BfgsResult>> = vec![None; n_starts];

        std::thread::scope(|s| {
            for (st_chunk, out_chunk) in starts
                .chunks(chunk_size)
                .zip(candidates.chunks_mut(chunk_size))
            {
                let init_se_ref = &init_se;
                s.spawn(move || {
                    let mut kf_ws = CirKalmanWorkspace::new(m);
                    for (st, slot) in st_chunk.iter().zip(out_chunk.iter_mut()) {
                        let u0 = pack(st, init_se_ref);
                        let mut u_work = vec![0.0; u0.len()];
                        *slot = minimize_bfgs_into(&u0, bfgs_cfg, |u, grad_out| {
                            let p = unpack_into(u, &mut kf_ws.se_buf)?;
                            let nll =
                                -cir_kalman_log_lik_ws(&p, state_floor, panel, dt, &mut kf_ws)?;
                            numerical_gradient_into(u, &mut u_work, grad_out, 1e-6, |z| {
                                let pz = unpack_into(z, &mut kf_ws.se_buf)?;
                                Ok(-cir_kalman_log_lik_ws(
                                    &pz,
                                    state_floor,
                                    panel,
                                    dt,
                                    &mut kf_ws,
                                )?)
                            })?;
                            Ok(nll)
                        })
                        .ok();
                    }
                });
            }
        });

        let best = candidates
            .into_iter()
            .flatten()
            .filter(|r| r.value.is_finite())
            .min_by(|a, b| a.value.total_cmp(&b.value))
            .ok_or_else(|| TermstructError::ConvergenceFailure {
                algorithm: "CirModel::fit_panel (BFGS)".into(),
                iterations: 0,
                detail: "all initializations failed during CIR QML Kalman MLE".into(),
            })?;

        let mut measurement_error_std = vec![0.0; m];
        let params = unpack_into(&best.x, &mut measurement_error_std)?;
        let feller_ratio = params.feller_ratio();
        let kalman = Self::kalman_filter(&params, &measurement_error_std, state_floor, panel)?;

        // Model-implied yields, risk-neutral yields (lambda = 0), and term premia
        let rf_params = CirParams {
            kappa_p: params.kappa_p,
            theta_p: params.theta_p,
            sigma: params.sigma,
            lambda: 0.0,
        };
        let mut q_coefs = Vec::with_capacity(m);
        let mut rf_coefs = Vec::with_capacity(m);
        for &tau in &panel.maturities_years {
            q_coefs.push(Self::bond_pricing(&params, tau)?);
            rf_coefs.push(Self::bond_pricing(&rf_params, tau)?);
        }

        let mut fitted_data = vec![0.0; t_obs * m];
        let mut rf_data = vec![0.0; t_obs * m];
        let mut tp_data = vec![0.0; t_obs * m];
        let mut sq_err = KahanSum::new();
        for t in 0..t_obs {
            let r_t = kalman.smoothed_short_rate[t];
            let row_off = t * m;
            for j in 0..m {
                let y_fit = q_coefs[j].yield_intercept + q_coefs[j].yield_loading * r_t;
                let y_rf = rf_coefs[j].yield_intercept + rf_coefs[j].yield_loading * r_t;
                let pos = row_off + j;
                fitted_data[pos] = y_fit;
                rf_data[pos] = y_rf;
                tp_data[pos] = y_fit - y_rf;
                let diff = y_slice[pos] - y_fit;
                sq_err.add(diff * diff);
            }
        }
        let yield_rmse = (sq_err.value() / ((t_obs * m) as f64)).sqrt();

        let maturities_periods = match &panel.maturities_periods {
            Some(mp) => mp.clone(),
            None => panel
                .maturities_years
                .iter()
                .map(|&tau| (tau / dt).round().max(1.0) as usize)
                .collect(),
        };

        let decomposition = TermPremiaDecomposition {
            dates: panel.dates.clone(),
            maturities_periods,
            maturities_years: panel.maturities_years.clone(),
            fitted_yields: Matrix::from_row_major(t_obs, m, fitted_data)?,
            risk_neutral_yields: Matrix::from_row_major(t_obs, m, rf_data)?,
            term_premia: Matrix::from_row_major(t_obs, m, tp_data)?,
            pure_expectations_yields: None,
        };

        let n_params = 4 + n_se;
        let aic = 2.0 * (n_params as f64) - 2.0 * kalman.log_lik;
        let bic = (n_params as f64) * (t_obs as f64).ln() - 2.0 * kalman.log_lik;

        let (
            fisher_covariance,
            sandwich_covariance,
            standard_errors,
            sandwich_standard_errors,
            p_values,
        ) = if self.config.compute_standard_errors {
            let mut struct_x = vec![params.kappa_p, params.theta_p, params.sigma, params.lambda];
            if hetero {
                struct_x.extend_from_slice(&measurement_error_std);
            } else {
                struct_x.push(measurement_error_std[0]);
            }
            let eval_step_ll =
                |s: &[f64], ws: &mut CirKalmanWorkspace, out: &mut [f64]| -> Result<()> {
                    let p_s = CirParams {
                        kappa_p: s[0],
                        theta_p: s[1],
                        sigma: s[2],
                        lambda: s[3],
                    };
                    if hetero {
                        ws.se_buf.copy_from_slice(&s[4..(4 + m)]);
                    } else {
                        ws.se_buf.fill(s[4]);
                    }
                    let _ = cir_kalman_forward_ws(&p_s, state_floor, panel, dt, ws, Some(out))?;
                    Ok(())
                };

            let hess_res = numerical_hessian_sum_parallel(
                &struct_x,
                &self.config.hessian,
                self.config.n_threads,
                |s| {
                    let mut ws = CirKalmanWorkspace::new(m);
                    let mut out = vec![0.0; t_obs];
                    eval_step_ll(s, &mut ws, &mut out)?;
                    for v in &mut out {
                        *v = -*v;
                    }
                    Ok(out)
                },
            );
            let fisher_opt = match hess_res {
                Ok(h) => Cholesky::decompose(&h)
                    .and_then(|c| c.inverse())
                    .or_else(|_| Lu::decompose(&h).and_then(|lu| lu.inverse()))
                    .ok(),
                Err(_) => None,
            };

            if let Some(ref h_inv) = fisher_opt {
                let p_dim = struct_x.len();
                let mut se_f = Vec::with_capacity(p_dim);
                for i in 0..p_dim {
                    se_f.push(h_inv.get(i, i)?.max(0.0).sqrt());
                }
                // Contiguous flat score matrix G^T (p_dim x t_obs), zero Vec<Vec<f64>>
                let mut g_cols_flat = vec![0.0; p_dim * t_obs];
                let score_workers = resolve_threads(self.config.n_threads, p_dim);
                let col_chunk = p_dim.div_ceil(score_workers);
                let ok_flag = std::sync::atomic::AtomicBool::new(true);

                std::thread::scope(|s| {
                    let mut col_start = 0usize;
                    for out_slice in g_cols_flat.chunks_mut(col_chunk * t_obs) {
                        let n_cols = out_slice.len() / t_obs;
                        let sx_ref = &struct_x;
                        let ok_ref = &ok_flag;
                        let eval_ref = &eval_step_ll;
                        s.spawn(move || {
                            let mut work = sx_ref.to_vec();
                            let mut ws = CirKalmanWorkspace::new(m);
                            let mut ll_p = vec![0.0; t_obs];
                            let mut ll_m = vec![0.0; t_obs];
                            for local_j in 0..n_cols {
                                let j = col_start + local_j;
                                let ax = sx_ref[j].abs();
                                let h_step = if ax > 1e-12 {
                                    (1e-5 * ax).max(1e-7_f64.min(0.1 * ax))
                                } else {
                                    1e-7
                                };
                                work[j] = sx_ref[j] + h_step;
                                let rp = eval_ref(&work, &mut ws, &mut ll_p);
                                work[j] = sx_ref[j] - h_step;
                                let rm = eval_ref(&work, &mut ws, &mut ll_m);
                                work[j] = sx_ref[j];
                                match (rp, rm) {
                                    (Ok(()), Ok(())) => {
                                        let dst =
                                            &mut out_slice[local_j * t_obs..(local_j + 1) * t_obs];
                                        let inv_2h = 1.0 / (2.0 * h_step);
                                        for ((d, &lp), &lm) in
                                            dst.iter_mut().zip(ll_p.iter()).zip(ll_m.iter())
                                        {
                                            *d = (-lp - (-lm)) * inv_2h;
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
                        let col_a = &g_cols_flat[a * t_obs..(a + 1) * t_obs];
                        for b in a..p_dim {
                            let col_b = &g_cols_flat[b * t_obs..(b + 1) * t_obs];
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
                    (fisher_opt, None, Some(se_f), None, None)
                }
            } else {
                (None, None, None, None, None)
            }
        } else {
            (None, None, None, None, None)
        };

        Ok(CirResult {
            config: self.config.clone(),
            params,
            feller_ratio,
            measurement_error_std,
            kalman,
            decomposition,
            yield_rmse,
            aic,
            bic,
            fisher_covariance,
            sandwich_covariance,
            standard_errors,
            sandwich_standard_errors,
            p_values,
            iterations: best.iterations,
            status: best.status,
        })
    }
}

/// Pre-allocated scratch buffers for zero-allocation CIR QML Kalman likelihood evaluation.
struct CirKalmanWorkspace {
    se_buf: Vec<f64>,
    r_diag: Vec<f64>,
    inv_r_diag: Vec<f64>,
    d_vec: Vec<f64>,
    h_vec: Vec<f64>,
    w_vec: Vec<f64>,
    nu_buf: Vec<f64>,
}

impl CirKalmanWorkspace {
    fn new(m: usize) -> Self {
        Self {
            se_buf: vec![0.0; m],
            r_diag: vec![0.0; m],
            inv_r_diag: vec![0.0; m],
            d_vec: vec![0.0; m],
            h_vec: vec![0.0; m],
            w_vec: vec![0.0; m],
            nu_buf: vec![0.0; m],
        }
    }
}

/// Zero-allocation exact cancellation-free orthogonalized Duan–Simonato QML Kalman
/// log-likelihood for BFGS/Hessian/score inner loops. Reads `measurement_error_std` from `ws.se_buf`.
fn cir_kalman_log_lik_ws(
    params: &CirParams,
    state_floor: f64,
    panel: &YieldPanel,
    dt: f64,
    ws: &mut CirKalmanWorkspace,
) -> Result<f64> {
    cir_kalman_forward_ws(params, state_floor, panel, dt, ws, None)
}

fn cir_kalman_forward_ws(
    params: &CirParams,
    state_floor: f64,
    panel: &YieldPanel,
    dt: f64,
    ws: &mut CirKalmanWorkspace,
    mut step_out: Option<&mut [f64]>,
) -> Result<f64> {
    params.validate(false)?;
    let m = panel.n_maturities();
    let t_obs = panel.n_obs();

    let mut ln_det_r = KahanSum::new();
    for j in 0..m {
        let se = ws.se_buf[j];
        if !se.is_finite() || se <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "measurement_error_std must be strictly positive and finite, got {se}"
            )));
        }
        let v = se * se;
        ws.r_diag[j] = v;
        ws.inv_r_diag[j] = 1.0 / v;
        ln_det_r.add(v.ln());
    }
    let ln_det_r_val = ln_det_r.value();

    let kp_dt = params.kappa_p * dt;
    let f_mat = (-kp_dt).exp();
    let f_sq = f_mat * f_mat;
    let one_minus_f = -(-kp_dt).exp_m1();
    let c_state = params.theta_p * one_minus_f;
    let sig2 = params.sigma * params.sigma;
    let q0 = params.theta_p * (sig2 / (2.0 * params.kappa_p)) * one_minus_f * one_minus_f;
    let q1 = (sig2 / params.kappa_p) * f_mat * one_minus_f;
    let stat_var = (params.theta_p * sig2) / (2.0 * params.kappa_p);

    let mut h_rinv_h = 0.0_f64;
    for (j, &tau) in panel.maturities_years.iter().enumerate() {
        let bp = CirModel::bond_pricing(params, tau)?;
        ws.d_vec[j] = bp.yield_intercept;
        ws.h_vec[j] = bp.yield_loading;
        let wj = bp.yield_loading * ws.inv_r_diag[j];
        ws.w_vec[j] = wj;
        h_rinv_h += bp.yield_loading * wj;
    }
    if !h_rinv_h.is_finite() || h_rinv_h <= 0.0 {
        return Err(TermstructError::NumericalInstability(
            "invalid H^T R^{-1} H in CIR Kalman filter".into(),
        ));
    }
    let inv_h_rinv_h = 1.0 / h_rinv_h;

    let mut filt_r = 0.0_f64;
    let mut filt_p = 0.0_f64;
    let mut var_ll_acc = KahanSum::new();
    let const_term = (m as f64) * (2.0 * PI).ln() + ln_det_r_val;
    let y_slice = panel.yields.as_slice();
    let d_vec = &ws.d_vec[..m];
    let h_vec = &ws.h_vec[..m];
    let w_vec = &ws.w_vec[..m];
    let inv_r = &ws.inv_r_diag[..m];
    let ys_buf = &mut ws.nu_buf[..m];

    for t in 0..t_obs {
        let (r_pred, p_pred) = if t == 0 {
            (params.theta_p, stat_var)
        } else {
            let r_prev = filt_r.max(state_floor);
            let q_t = q0 + q1 * r_prev;
            (c_state + f_mat * filt_r, f_sq * filt_p + q_t)
        };

        let y_row = &y_slice[t * m..(t + 1) * m];
        for j in 0..m {
            ys_buf[j] = y_row[j] - d_vec[j];
        }
        let r_hat = dot_unrolled(w_vec, ys_buf) * inv_h_rinv_h;

        // 4x-unrolled orthogonal residual norm sum_j (ys_j - h_j * r_hat)^2 * inv_r_j
        let mut s0 = 0.0_f64;
        let mut s1 = 0.0_f64;
        let mut s2 = 0.0_f64;
        let mut s3 = 0.0_f64;
        let mut ysc = ys_buf.chunks_exact(4);
        let mut hc = h_vec.chunks_exact(4);
        let mut rc = inv_r.chunks_exact(4);
        for ((ys4, h4), ir4) in (&mut ysc).zip(&mut hc).zip(&mut rc) {
            let e0 = ys4[0] - h4[0] * r_hat;
            let e1 = ys4[1] - h4[1] * r_hat;
            let e2 = ys4[2] - h4[2] * r_hat;
            let e3 = ys4[3] - h4[3] * r_hat;
            s0 += (e0 * e0) * ir4[0];
            s1 += (e1 * e1) * ir4[1];
            s2 += (e2 * e2) * ir4[2];
            s3 += (e3 * e3) * ir4[3];
        }
        let mut s_rem = 0.0_f64;
        for ((&ys, &hj), &ir) in ysc
            .remainder()
            .iter()
            .zip(hc.remainder().iter())
            .zip(rc.remainder().iter())
        {
            let e = ys - hj * r_hat;
            s_rem += (e * e) * ir;
        }
        let ssr_perp = ((s0 + s1) + (s2 + s3)) + s_rem;

        let diff = r_hat - r_pred;
        let p_h = p_pred * h_rinv_h;
        let alpha = 1.0 + p_h;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(TermstructError::NumericalInstability(
                "invalid Sherman-Morrison denominator in CIR Kalman filter".into(),
            ));
        }
        let inv_alpha = 1.0 / alpha;
        let quad = ssr_perp + (h_rinv_h * diff * diff) * inv_alpha;
        let var_t = alpha.ln() + quad;
        if let Some(ref mut out) = step_out {
            out[t] = -0.5 * (const_term + var_t);
        }
        var_ll_acc.add(var_t);

        filt_r = (r_pred + (p_h * inv_alpha) * diff).max(state_floor);
        filt_p = p_pred * inv_alpha;
    }

    let log_lik = -0.5 * ((t_obs as f64) * const_term + var_ll_acc.value());
    if !log_lik.is_finite() {
        return Err(TermstructError::NumericalInstability(
            "non-finite CIR QML Kalman log-likelihood".into(),
        ));
    }
    Ok(log_lik)
}

#[inline]
fn clamp_exp(x: f64) -> Result<f64> {
    if !x.is_finite() || !(-35.0..=35.0).contains(&x) {
        return Err(TermstructError::NumericalInstability(format!(
            "log-parameter {x} out of safe exponential range"
        )));
    }
    Ok(x.exp())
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
