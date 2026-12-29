//! Cox, Ingersoll & Ross (1985, *Econometrica*) square-root short-rate model:
//! exact overflow-free closed-form bond pricing, exact non-central chi-square transition
//! density, and Duan–Simonato (1999) quasi-maximum likelihood Kalman filter estimator.

use std::f64::consts::PI;

use crate::data::{TermPremiaDecomposition, YieldPanel};
use crate::error::{Result, TermstructError};
use crate::linalg::{
    dot_blocked_compensated, dot_unrolled, fmadd, ln_bessel_i_scaled, normal_sf, resolve_threads,
    Cholesky, KahanSum, Lu, Matrix, Qr,
};
use crate::optim::{
    minimize_bfgs_into, BfgsConfig, BfgsResult, NumericalHessianConfig, OptimizationStatus,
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
        let qr_stats = CirPanelStats::build(panel)?;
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
                let stats_ref = qr_stats.as_ref();
                s.spawn(move || {
                    let mut kf_ws = CirKalmanWorkspace::new(m);
                    for (st, slot) in st_chunk.iter().zip(out_chunk.iter_mut()) {
                        let u0 = pack(st, init_se_ref);
                        let mut grad_ws = CirGradWorkspace::new(u0.len(), m);
                        *slot = minimize_bfgs_into(&u0, bfgs_cfg, |u, grad_out| {
                            let p = unpack_into(u, &mut kf_ws.se_buf)?;
                            if let Some(st_qr) = stats_ref {
                                cir_kalman_nll_and_grad_qr(
                                    &p,
                                    u[2],
                                    enforce_feller,
                                    hetero,
                                    state_floor,
                                    panel,
                                    dt,
                                    st_qr,
                                    &mut kf_ws,
                                    &mut grad_ws,
                                    grad_out,
                                )
                            } else {
                                let nll = -cir_kalman_forward_ws(
                                    &p,
                                    state_floor,
                                    panel,
                                    dt,
                                    &mut kf_ws,
                                    None,
                                )?;
                                crate::optim::numerical_gradient_into(
                                    u,
                                    &mut grad_ws.u_work,
                                    grad_out,
                                    1e-6,
                                    |z| {
                                        let pz = unpack_into(z, &mut kf_ws.se_buf)?;
                                        Ok(-cir_kalman_forward_ws(
                                            &pz,
                                            state_floor,
                                            panel,
                                            dt,
                                            &mut kf_ws,
                                            None,
                                        )?)
                                    },
                                )?;
                                Ok(nll)
                            }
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

            let hess_res = (|| -> Result<Matrix> {
                let mut ws0 = CirKalmanWorkspace::new(m);
                let mut s0 = vec![0.0_f64; t_obs];
                eval_step_ll(&struct_x, &mut ws0, &mut s0)?;
                for v in &mut s0 {
                    *v = -*v;
                }
                let p_dim = struct_x.len();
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
                        let eval_ref = &eval_step_ll;
                        let ok_ref = &ok_flag;
                        s.spawn(move || {
                            let mut ws = CirKalmanWorkspace::new(m);
                            let mut work = sx_ref.to_vec();
                            let mut sp = vec![0.0_f64; t_obs];
                            let mut sm = vec![0.0_f64; t_obs];
                            let mut spp = vec![0.0_f64; t_obs];
                            let mut spm = vec![0.0_f64; t_obs];
                            let mut smp = vec![0.0_f64; t_obs];
                            let mut smm = vec![0.0_f64; t_obs];
                            for (dst, &(i, j)) in out_chunk.iter_mut().zip(pair_slice.iter()) {
                                let hi = steps_ref[i];
                                if i == j {
                                    work[i] = sx_ref[i] + hi;
                                    let r1 = eval_ref(&work, &mut ws, &mut sp);
                                    work[i] = sx_ref[i] - hi;
                                    let r2 = eval_ref(&work, &mut ws, &mut sm);
                                    work[i] = sx_ref[i];
                                    if r1.is_err() || r2.is_err() {
                                        ok_ref.store(false, std::sync::atomic::Ordering::Relaxed);
                                        return;
                                    }
                                    let mut acc = KahanSum::new();
                                    for ((&vp, &v0), &vm) in
                                        sp.iter().zip(s0_ref.iter()).zip(sm.iter())
                                    {
                                        acc.add((-vp - v0) + (-vm - v0));
                                    }
                                    *dst = acc.value() / (hi * hi);
                                } else {
                                    let hj = steps_ref[j];
                                    work[i] = sx_ref[i] + hi;
                                    work[j] = sx_ref[j] + hj;
                                    let r1 = eval_ref(&work, &mut ws, &mut spp);
                                    work[j] = sx_ref[j] - hj;
                                    let r2 = eval_ref(&work, &mut ws, &mut spm);
                                    work[i] = sx_ref[i] - hi;
                                    let r3 = eval_ref(&work, &mut ws, &mut smm);
                                    work[j] = sx_ref[j] + hj;
                                    let r4 = eval_ref(&work, &mut ws, &mut smp);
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
                                        acc.add((-vpp - (-vpm)) - (-vmp - (-vmm)));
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
                        "CIR parallel Hessian evaluation failed".into(),
                    ));
                }
                let mut hess_data = vec![0.0_f64; p_dim * p_dim];
                for (&(i, j), &v) in pairs.iter().zip(pair_vals.iter()) {
                    if !v.is_finite() {
                        return Err(TermstructError::NumericalInstability(
                            "non-finite CIR Hessian entry".into(),
                        ));
                    }
                    hess_data[i * p_dim + j] = v;
                    hess_data[j * p_dim + i] = v;
                }
                Matrix::from_row_major(p_dim, p_dim, hess_data)
            })();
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

/// Exact QR-based panel sufficient statistics `(y_bar, R_y)` for cancellation-free
/// `O(M^2)` orthogonalized `sum_t ssr_perp[t]` evaluation (valid when `T >= M`).
struct CirPanelStats {
    y_bar: Vec<f64>,
    r_y: Matrix, // M x M upper-triangular factor of centered Y_c = Q_y R_y
}

impl CirPanelStats {
    fn build(panel: &YieldPanel) -> Result<Option<Self>> {
        let t_obs = panel.n_obs();
        let m = panel.n_maturities();
        if t_obs < m {
            return Ok(None);
        }
        let y_slice = panel.yields.as_slice();
        let mut sums = vec![KahanSum::new(); m];
        for t in 0..t_obs {
            let row = &y_slice[t * m..(t + 1) * m];
            for (acc, &v) in sums.iter_mut().zip(row.iter()) {
                acc.add(v);
            }
        }
        let inv_t = 1.0 / (t_obs as f64);
        let y_bar: Vec<f64> = sums.iter().map(|s| s.value() * inv_t).collect();
        let mut yc_data = vec![0.0; t_obs * m];
        for t in 0..t_obs {
            let src = &y_slice[t * m..(t + 1) * m];
            let dst = &mut yc_data[t * m..(t + 1) * m];
            for ((d, &s), &mu) in dst.iter_mut().zip(src.iter()).zip(y_bar.iter()) {
                *d = s - mu;
            }
        }
        let yc = Matrix::from_row_major(t_obs, m, yc_data)?;
        let qr = Qr::decompose(&yc)?;
        Ok(Some(Self { y_bar, r_y: qr.r }))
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
    v_vec: Vec<f64>,
    nu_buf: Vec<f64>,
    r_hat_block: [f64; 64],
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
            v_vec: vec![0.0; m],
            nu_buf: vec![0.0; m],
            r_hat_block: [0.0; 64],
        }
    }
}

/// Reusable workspace for exact forward-mode tangent differentiation of CIR QML Kalman MLE.
struct CirGradWorkspace {
    u_work: Vec<f64>,
    dd: Vec<f64>,
    dh: Vec<f64>,
    dv: Vec<f64>,
    dinv_r: Vec<f64>,
    d_r_hat_blk: Vec<f64>,
    d_const: Vec<f64>,
    d_f: Vec<f64>,
    d_f_sq: Vec<f64>,
    d_c: Vec<f64>,
    d_q0: Vec<f64>,
    d_q1: Vec<f64>,
    d_stat_var: Vec<f64>,
    d_hrinvh: Vec<f64>,
    dc_d: Vec<f64>,
    d_ssr_perp: Vec<f64>,
    d_filt_r: Vec<f64>,
    d_filt_p: Vec<f64>,
    d_var_ll: Vec<f64>,
    d_blk_quad: Vec<f64>,
    has_dv: Vec<bool>,
    active_rhat: Vec<usize>,
}

impl CirGradWorkspace {
    fn new(p_dim: usize, m: usize) -> Self {
        Self {
            u_work: vec![0.0; p_dim],
            dd: vec![0.0; p_dim * m],
            dh: vec![0.0; p_dim * m],
            dv: vec![0.0; p_dim * m],
            dinv_r: vec![0.0; p_dim * m],
            d_r_hat_blk: vec![0.0; p_dim * 64],
            d_const: vec![0.0; p_dim],
            d_f: vec![0.0; p_dim],
            d_f_sq: vec![0.0; p_dim],
            d_c: vec![0.0; p_dim],
            d_q0: vec![0.0; p_dim],
            d_q1: vec![0.0; p_dim],
            d_stat_var: vec![0.0; p_dim],
            d_hrinvh: vec![0.0; p_dim],
            dc_d: vec![0.0; p_dim],
            d_ssr_perp: vec![0.0; p_dim],
            d_filt_r: vec![0.0; p_dim],
            d_filt_p: vec![0.0; p_dim],
            d_var_ll: vec![0.0; p_dim],
            d_blk_quad: vec![0.0; p_dim],
            has_dv: vec![false; p_dim],
            active_rhat: Vec::with_capacity(p_dim),
        }
    }
}

/// Evaluates CIR yield intercept/loading `(d, h)` and exact tangent `(dd, dh)` for a given
/// structural directional derivative `(dkq, dsig2, d_kp_th)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn cir_b_and_db(
    gamma: f64,
    g_plus: f64,
    g_minus: f64,
    d_gamma: f64,
    d_gp: f64,
    d_gm: f64,
    s: f64,
) -> (f64, f64) {
    let gs = gamma * s;
    let e = (-gs).exp();
    let one_minus_e = -(-gs).exp_m1();
    let u = g_plus + g_minus * e;
    let b = (2.0 * one_minus_e) / u;
    let de = -s * e * d_gamma;
    let du = d_gp + d_gm * e + g_minus * de;
    let db = (-2.0 * de - b * du) / u;
    (b, db)
}

/// Exact analytical negative log-likelihood AND gradient w.r.t. unconstrained BFGS parameters `u`
/// for the Duan–Simonato (1999) CIR QML Kalman filter in a **single** 64-row tiled pass.
#[allow(clippy::too_many_arguments)]
fn cir_kalman_nll_and_grad_qr(
    params: &CirParams,
    u2_raw: f64,
    enforce_feller: bool,
    hetero: bool,
    state_floor: f64,
    panel: &YieldPanel,
    dt: f64,
    stats: &CirPanelStats,
    ws: &mut CirKalmanWorkspace,
    gws: &mut CirGradWorkspace,
    grad_out: &mut [f64],
) -> Result<f64> {
    params.validate(false)?;
    let m = panel.n_maturities();
    let t_obs = panel.n_obs();
    let p_dim = grad_out.len();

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

    let kp = params.kappa_p;
    let th = params.theta_p;
    let sig = params.sigma;
    let sig2 = sig * sig;
    let kq = params.kappa_q();
    let gamma = params.gamma();
    let kp_th = kp * th;

    // Exact directional derivatives of (kp, th, sig) w.r.t. unconstrained u[0..4]
    let (dsig_d0, dsig_d1, dsig_d2) = if enforce_feller {
        let s_raw = sigmoid(u2_raw);
        let ds_du2 = if s_raw > 1e-6 && s_raw < 1.0 - 1e-12 {
            s_raw * (1.0 - s_raw)
        } else {
            0.0
        };
        let bound = (2.0 * kp_th).sqrt();
        // sigma = sqrt(2 * kp * th) * frac -> dsigma/d(ln kp) = 0.5*sigma, dsigma/d(ln th) = 0.5*sigma
        (0.5 * sig, 0.5 * sig, bound * ds_du2)
    } else {
        (0.0, 0.0, sig)
    };
    let dkp_u = [kp, 0.0, 0.0, 0.0];
    let dth_u = [0.0, th, 0.0, 0.0];
    let dsig_u = [dsig_d0, dsig_d1, dsig_d2, 0.0];
    let dlam_u = [0.0, 0.0, 0.0, 1.0];

    let kp_dt = kp * dt;
    let f_mat = (-kp_dt).exp();
    let f_sq = f_mat * f_mat;
    let one_minus_f = -(-kp_dt).exp_m1();
    let c_state = th * one_minus_f;
    let s2_over_kp = sig2 / kp;
    let q0 = 0.5 * th * s2_over_kp * one_minus_f * one_minus_f;
    let q1 = s2_over_kp * f_mat * one_minus_f;
    let stat_var = 0.5 * th * s2_over_kp;

    gws.d_const.fill(0.0);
    gws.d_f.fill(0.0);
    gws.d_f_sq.fill(0.0);
    gws.d_c.fill(0.0);
    gws.d_q0.fill(0.0);
    gws.d_q1.fill(0.0);
    gws.d_stat_var.fill(0.0);

    for q in 0..4usize {
        let dkp = dkp_u[q];
        let dth = dth_u[q];
        let dsig2 = 2.0 * sig * dsig_u[q];
        let df = -dt * dkp * f_mat;
        gws.d_f[q] = df;
        gws.d_f_sq[q] = 2.0 * f_mat * df;
        gws.d_c[q] = dth * one_minus_f - th * df;
        let d_s2_kp = (dsig2 - s2_over_kp * dkp) / kp;
        gws.d_stat_var[q] = 0.5 * (dth * s2_over_kp + th * d_s2_kp);
        gws.d_q0[q] = 0.5
            * ((dth * s2_over_kp + th * d_s2_kp) * one_minus_f * one_minus_f
                + th * s2_over_kp * 2.0 * one_minus_f * (-df));
        gws.d_q1[q] = d_s2_kp * f_mat * one_minus_f + s2_over_kp * (df * one_minus_f - f_mat * df);
    }
    if hetero {
        for j in 0..m {
            gws.d_const[4 + j] = 2.0;
        }
    } else {
        gws.d_const[4] = 2.0 * (m as f64);
    }

    // Rationalized (gamma + kq) * (gamma - kq) = 2 * sig2
    let (g_plus, g_minus) = if kq >= 0.0 {
        let gp = gamma + kq;
        (gp, (2.0 * sig2) / gp)
    } else {
        let gm = gamma - kq;
        ((2.0 * sig2) / gm, gm)
    };
    let feller = (2.0 * kp_th) / sig2;

    gws.dd.fill(0.0);
    gws.dh.fill(0.0);
    gws.dinv_r.fill(0.0);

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

    let mut d_gamma_u = [0.0_f64; 4];
    let mut d_gp_u = [0.0_f64; 4];
    let mut d_gm_u = [0.0_f64; 4];
    let mut d_kp_th_u = [0.0_f64; 4];
    let mut d_feller_u = [0.0_f64; 4];
    for q in 0..4usize {
        let dkq = dkp_u[q] + dlam_u[q];
        let dsig2 = 2.0 * sig * dsig_u[q];
        let dgam = (kq * dkq + dsig2) / gamma;
        let (dgp, dgm) = if kq >= 0.0 {
            let gp_d = dgam + dkq;
            (gp_d, (2.0 * dsig2 - g_minus * gp_d) / g_plus)
        } else {
            let gm_d = dgam - dkq;
            ((2.0 * dsig2 - g_plus * gm_d) / g_minus, gm_d)
        };
        let dkt = dkp_u[q] * th + kp * dth_u[q];
        d_gamma_u[q] = dgam;
        d_gp_u[q] = dgp;
        d_gm_u[q] = dgm;
        d_kp_th_u[q] = dkt;
        d_feller_u[q] = (2.0 * dkt - feller * dsig2) / sig2;
    }

    let mut h_rinv_h = 0.0_f64;
    for (j, &tau) in panel.maturities_years.iter().enumerate() {
        let inv_tau = 1.0 / tau;
        let gs = gamma * tau;
        let e = (-gs).exp();
        let u = g_plus + g_minus * e;
        let b = (2.0 * (-(-gs).exp_m1())) / u;
        let a = if gs < 0.05 {
            let half_tau = 0.5 * tau;
            let mut quad = 0.0_f64;
            for (&xi, &wi) in GL5_X.iter().zip(GL5_W.iter()) {
                let s = half_tau * (1.0 + xi);
                let gsi = gamma * s;
                quad += wi * ((2.0 * (-(-gsi).exp_m1())) / (g_plus + g_minus * (-gsi).exp()));
            }
            -kp_th * half_tau * quad
        } else {
            feller * (-0.5 * g_minus * tau - (u / (2.0 * gamma)).ln())
        };
        ws.d_vec[j] = -a * inv_tau;
        ws.h_vec[j] = b * inv_tau;
        let wj = ws.h_vec[j] * ws.inv_r_diag[j];
        ws.w_vec[j] = wj;
        h_rinv_h = fmadd(ws.h_vec[j], wj, h_rinv_h);

        for q in 0..4usize {
            let (_, db) = cir_b_and_db(
                gamma,
                g_plus,
                g_minus,
                d_gamma_u[q],
                d_gp_u[q],
                d_gm_u[q],
                tau,
            );
            let da = if gs < 0.05 {
                let half_tau = 0.5 * tau;
                let mut quad = 0.0_f64;
                let mut dquad = 0.0_f64;
                for (&xi, &wi) in GL5_X.iter().zip(GL5_W.iter()) {
                    let s = half_tau * (1.0 + xi);
                    let (bi, dbi) = cir_b_and_db(
                        gamma,
                        g_plus,
                        g_minus,
                        d_gamma_u[q],
                        d_gp_u[q],
                        d_gm_u[q],
                        s,
                    );
                    quad += wi * bi;
                    dquad += wi * dbi;
                }
                -half_tau * (d_kp_th_u[q] * quad + kp_th * dquad)
            } else {
                let de = -tau * e * d_gamma_u[q];
                let du = d_gp_u[q] + d_gm_u[q] * e + g_minus * de;
                let phi = -0.5 * g_minus * tau - (u / (2.0 * gamma)).ln();
                let dphi = -0.5 * d_gm_u[q] * tau - du / u + d_gamma_u[q] / gamma;
                d_feller_u[q] * phi + feller * dphi
            };
            gws.dd[q * m + j] = -da * inv_tau;
            gws.dh[q * m + j] = db * inv_tau;
        }
    }
    if hetero {
        for j in 0..m {
            gws.dinv_r[(4 + j) * m + j] = -2.0 * ws.inv_r_diag[j];
        }
    } else {
        for j in 0..m {
            gws.dinv_r[4 * m + j] = -2.0 * ws.inv_r_diag[j];
        }
    }

    if !h_rinv_h.is_finite() || h_rinv_h <= 0.0 {
        return Err(TermstructError::NumericalInstability(
            "invalid H^T R^{-1} H in CIR Kalman filter".into(),
        ));
    }
    let inv_h_rinv_h = 1.0 / h_rinv_h;
    for j in 0..m {
        ws.v_vec[j] = ws.w_vec[j] * inv_h_rinv_h;
    }
    let c_d = dot_unrolled(&ws.v_vec[..m], &ws.d_vec[..m]);

    gws.active_rhat.clear();
    for q in 0..p_dim {
        let dh_q = &gws.dh[q * m..(q + 1) * m];
        let dir_q = &gws.dinv_r[q * m..(q + 1) * m];
        let dd_q = &gws.dd[q * m..(q + 1) * m];
        let mut dh_rh = 0.0_f64;
        for j in 0..m {
            let hj = ws.h_vec[j];
            let ir = ws.inv_r_diag[j];
            dh_rh += (2.0 * hj * dh_q[j]) * ir + (hj * hj) * dir_q[j];
        }
        gws.d_hrinvh[q] = dh_rh;
        let dv_q = &mut gws.dv[q * m..(q + 1) * m];
        let mut any_dv = false;
        for j in 0..m {
            let hj = ws.h_vec[j];
            let ir = ws.inv_r_diag[j];
            let dw_j = dh_q[j] * ir + hj * dir_q[j];
            let dv_j = (dw_j - ws.v_vec[j] * dh_rh) * inv_h_rinv_h;
            dv_q[j] = dv_j;
            if dv_j != 0.0 {
                any_dv = true;
            }
        }
        gws.has_dv[q] = any_dv;
        if any_dv {
            gws.active_rhat.push(q);
        }
        gws.dc_d[q] = dot_unrolled(dv_q, &ws.d_vec[..m]) + dot_unrolled(&ws.v_vec[..m], dd_q);
    }

    // Exact O(M^2) ssr_perp_total and its analytical gradient
    let mut ssr_perp_total = KahanSum::new();
    gws.d_ssr_perp.fill(0.0);
    {
        let mut r_bar = 0.0_f64;
        for j in 0..m {
            let ys = stats.y_bar[j] - ws.d_vec[j];
            ws.nu_buf[j] = ys;
            r_bar = fmadd(ws.v_vec[j], ys, r_bar);
        }
        let mut mean_perp = 0.0_f64;
        for j in 0..m {
            let ep = ws.nu_buf[j] - ws.h_vec[j] * r_bar;
            mean_perp = fmadd(ep * ep, ws.inv_r_diag[j], mean_perp);
        }
        ssr_perp_total.add((t_obs as f64) * mean_perp);

        for q in 0..p_dim {
            let dd_q = &gws.dd[q * m..(q + 1) * m];
            let dh_q = &gws.dh[q * m..(q + 1) * m];
            let dv_q = &gws.dv[q * m..(q + 1) * m];
            let dir_q = &gws.dinv_r[q * m..(q + 1) * m];
            let mut dr_bar = 0.0_f64;
            for j in 0..m {
                dr_bar += dv_q[j] * ws.nu_buf[j] - ws.v_vec[j] * dd_q[j];
            }
            let mut d_mean_perp = 0.0_f64;
            for j in 0..m {
                let ep = ws.nu_buf[j] - ws.h_vec[j] * r_bar;
                let dep = -dd_q[j] - dh_q[j] * r_bar - ws.h_vec[j] * dr_bar;
                d_mean_perp += (2.0 * ep * dep) * ws.inv_r_diag[j] + (ep * ep) * dir_q[j];
            }
            gws.d_ssr_perp[q] = (t_obs as f64) * d_mean_perp;
        }

        let ry_slice = stats.r_y.as_slice();
        for i in 0..m {
            let row = &ry_slice[i * m..(i + 1) * m];
            let alpha_i = dot_unrolled(&row[i..m], &ws.v_vec[i..m]);
            let mut row_ss = 0.0_f64;
            for j in 0..i {
                let ep = -alpha_i * ws.h_vec[j];
                row_ss = fmadd(ep * ep, ws.inv_r_diag[j], row_ss);
            }
            for (j, &rj) in row.iter().enumerate().take(m).skip(i) {
                let ep = rj - alpha_i * ws.h_vec[j];
                row_ss = fmadd(ep * ep, ws.inv_r_diag[j], row_ss);
            }
            ssr_perp_total.add(row_ss);

            for q in 0..p_dim {
                let dh_q = &gws.dh[q * m..(q + 1) * m];
                let dv_q = &gws.dv[q * m..(q + 1) * m];
                let dir_q = &gws.dinv_r[q * m..(q + 1) * m];
                if dir_q.iter().all(|&x| x == 0.0) && dh_q.iter().all(|&x| x == 0.0) {
                    continue;
                }
                let d_alpha_i = dot_unrolled(&row[i..m], &dv_q[i..m]);
                let mut d_row_ss = 0.0_f64;
                for j in 0..i {
                    let ep = -alpha_i * ws.h_vec[j];
                    let dep = -d_alpha_i * ws.h_vec[j] - alpha_i * dh_q[j];
                    d_row_ss += (2.0 * ep * dep) * ws.inv_r_diag[j] + (ep * ep) * dir_q[j];
                }
                for j in i..m {
                    let ep = row[j] - alpha_i * ws.h_vec[j];
                    let dep = -d_alpha_i * ws.h_vec[j] - alpha_i * dh_q[j];
                    d_row_ss += (2.0 * ep * dep) * ws.inv_r_diag[j] + (ep * ep) * dir_q[j];
                }
                gws.d_ssr_perp[q] += d_row_ss;
            }
        }
    }

    // Single 64-row tiled forward pass computing QML NLL & exact tangent gradient
    let y_slice = panel.yields.as_slice();
    let v_vec = &ws.v_vec[..m];
    let mut filt_r = 0.0_f64;
    let mut filt_p = 0.0_f64;
    let mut var_ll_acc = ssr_perp_total;
    let mut alpha_prod = 1.0_f64;

    if !enforce_feller && !hetero && p_dim == 5 {
        // Register-resident 5-lane specialization for canonical homoskedastic CIR:
        // u[0], u[2], u[3] have dv != 0; u[1] is pure shift in d; u[4] only scales R^{-1}.
        let dv0 = &gws.dv[0..m];
        let dv2 = &gws.dv[2 * m..3 * m];
        let dv3 = &gws.dv[3 * m..4 * m];
        let df0 = gws.d_f[0];
        let df_sq0 = gws.d_f_sq[0];
        let dc0 = gws.d_c[0];
        let dc1 = gws.d_c[1];
        let dq0_0 = gws.d_q0[0];
        let dq0_1 = gws.d_q0[1];
        let dq0_2 = gws.d_q0[2];
        let dq1_0 = gws.d_q1[0];
        let dq1_2 = gws.d_q1[2];
        let dsv0 = gws.d_stat_var[0];
        let dsv1 = gws.d_stat_var[1];
        let dsv2 = gws.d_stat_var[2];
        let dh0 = gws.d_hrinvh[0];
        let dh2 = gws.d_hrinvh[2];
        let dh3 = gws.d_hrinvh[3];
        let dh4 = gws.d_hrinvh[4];
        let neg_dcd0 = -gws.dc_d[0];
        let neg_dcd1 = -gws.dc_d[1];
        let neg_dcd2 = -gws.dc_d[2];
        let neg_dcd3 = -gws.dc_d[3];

        let mut fr0 = 0.0_f64;
        let mut fr1 = 0.0_f64;
        let mut fr2 = 0.0_f64;
        let mut fr3 = 0.0_f64;
        let mut fr4 = 0.0_f64;
        let mut fp0 = 0.0_f64;
        let mut fp1 = 0.0_f64;
        let mut fp2 = 0.0_f64;
        let mut fp3 = 0.0_f64;
        let mut fp4 = 0.0_f64;
        let mut vl0 = gws.d_ssr_perp[0];
        let mut vl1 = gws.d_ssr_perp[1];
        let mut vl2 = gws.d_ssr_perp[2];
        let mut vl3 = gws.d_ssr_perp[3];
        let mut vl4 = gws.d_ssr_perp[4];

        let (dr0_all, rest_dr) = gws.d_r_hat_blk.split_at_mut(64);
        let (dr2_all, dr3_all) = rest_dr.split_at_mut(64);

        let mut t0 = 0usize;
        while t0 < t_obs {
            let blk = (t_obs - t0).min(64);
            // Single pass over y_row for r_hat and active dr_hat[0, 2, 3]
            for i in 0..blk {
                let t = t0 + i;
                let y_row = &y_slice[t * m..(t + 1) * m];
                let mut r_acc = 0.0_f64;
                let mut d0_acc = 0.0_f64;
                let mut d2_acc = 0.0_f64;
                let mut d3_acc = 0.0_f64;
                for j in 0..m {
                    let yj = y_row[j];
                    r_acc = fmadd(v_vec[j], yj, r_acc);
                    d0_acc = fmadd(dv0[j], yj, d0_acc);
                    d2_acc = fmadd(dv2[j], yj, d2_acc);
                    d3_acc = fmadd(dv3[j], yj, d3_acc);
                }
                ws.r_hat_block[i] = r_acc - c_d;
                dr0_all[i] = d0_acc + neg_dcd0;
                dr2_all[i] = d2_acc + neg_dcd2;
                dr3_all[i] = d3_acc + neg_dcd3;
            }
            let mut blk_quad = 0.0_f64;
            let (mut bq0, mut bq1, mut bq2, mut bq3, mut bq4) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..blk {
                let t = t0 + i;
                let r_hat = ws.r_hat_block[i];
                let (r_pred, p_pred, r_prev) = if t == 0 {
                    (th, stat_var, state_floor)
                } else {
                    let rp = filt_r.max(state_floor);
                    let q_t = fmadd(q1, rp, q0);
                    (fmadd(f_mat, filt_r, c_state), fmadd(f_sq, filt_p, q_t), rp)
                };
                let diff = r_hat - r_pred;
                let diff2 = diff * diff;
                let p_h = p_pred * h_rinv_h;
                let alpha = 1.0 + p_h;
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(TermstructError::NumericalInstability(
                        "invalid Sherman-Morrison denominator in CIR Kalman filter".into(),
                    ));
                }
                let inv_alpha = 1.0 / alpha;
                let inv_alpha2 = inv_alpha * inv_alpha;
                let k_gain = p_h * inv_alpha;
                let h_diff = h_rinv_h * diff;
                let h_diff2 = h_diff * diff;
                let two_h_diff_ia = 2.0 * h_diff * inv_alpha;
                let hd2_ia2 = h_diff2 * inv_alpha2;

                blk_quad = fmadd(h_diff2, inv_alpha, blk_quad);
                alpha_prod *= alpha;
                if !(1e-100..=1e100).contains(&alpha_prod) {
                    var_ll_acc.add(alpha_prod.ln());
                    alpha_prod = 1.0;
                }

                let raw_filt_r = fmadd(k_gain, diff, r_pred);
                let clamped = raw_filt_r < state_floor;
                let new_filt_r = if clamped { state_floor } else { raw_filt_r };
                let new_filt_p = p_pred * inv_alpha;

                let (drp0, dpp0, drp1, dpp1, drp2, dpp2, drp3, dpp3, drp4, dpp4) = if t == 0 {
                    (0.0, dsv0, th, dsv1, 0.0, dsv2, 0.0, 0.0, 0.0, 0.0)
                } else {
                    (
                        dc0 + df0 * filt_r + f_mat * fr0,
                        df_sq0 * filt_p + f_sq * fp0 + (dq0_0 + dq1_0 * r_prev + q1 * fr0),
                        dc1 + f_mat * fr1,
                        f_sq * fp1 + (dq0_1 + q1 * fr1),
                        f_mat * fr2,
                        f_sq * fp2 + (dq0_2 + dq1_2 * r_prev + q1 * fr2),
                        f_mat * fr3,
                        f_sq * fp3 + q1 * fr3,
                        f_mat * fr4,
                        f_sq * fp4 + q1 * fr4,
                    )
                };

                // Lane 0 (ln kappa_p)
                let dd0 = dr0_all[i] - drp0;
                let da0 = dpp0 * h_rinv_h + p_pred * dh0;
                bq0 += da0 * inv_alpha + (dh0 * diff2) * inv_alpha + two_h_diff_ia * dd0
                    - hd2_ia2 * da0;
                fr0 = if clamped {
                    0.0
                } else {
                    drp0 + ((da0 - k_gain * da0) * inv_alpha) * diff + k_gain * dd0
                };
                fp0 = (dpp0 - new_filt_p * da0) * inv_alpha;

                // Lane 1 (ln theta_p): dv == 0, dh == 0
                let dd1 = neg_dcd1 - drp1;
                let da1 = dpp1 * h_rinv_h;
                bq1 += da1 * inv_alpha + two_h_diff_ia * dd1 - hd2_ia2 * da1;
                fr1 = if clamped {
                    0.0
                } else {
                    drp1 + ((da1 - k_gain * da1) * inv_alpha) * diff + k_gain * dd1
                };
                fp1 = (dpp1 - new_filt_p * da1) * inv_alpha;

                // Lane 2 (ln sigma)
                let dd2 = dr2_all[i] - drp2;
                let da2 = dpp2 * h_rinv_h + p_pred * dh2;
                bq2 += da2 * inv_alpha + (dh2 * diff2) * inv_alpha + two_h_diff_ia * dd2
                    - hd2_ia2 * da2;
                fr2 = if clamped {
                    0.0
                } else {
                    drp2 + ((da2 - k_gain * da2) * inv_alpha) * diff + k_gain * dd2
                };
                fp2 = (dpp2 - new_filt_p * da2) * inv_alpha;

                // Lane 3 (lambda)
                let dd3 = dr3_all[i] - drp3;
                let da3 = dpp3 * h_rinv_h + p_pred * dh3;
                bq3 += da3 * inv_alpha + (dh3 * diff2) * inv_alpha + two_h_diff_ia * dd3
                    - hd2_ia2 * da3;
                fr3 = if clamped {
                    0.0
                } else {
                    drp3 + ((da3 - k_gain * da3) * inv_alpha) * diff + k_gain * dd3
                };
                fp3 = (dpp3 - new_filt_p * da3) * inv_alpha;

                // Lane 4 (ln sigma_e): dr_hat == 0
                let dd4 = -drp4;
                let da4 = dpp4 * h_rinv_h + p_pred * dh4;
                bq4 += da4 * inv_alpha + (dh4 * diff2) * inv_alpha + two_h_diff_ia * dd4
                    - hd2_ia2 * da4;
                fr4 = if clamped {
                    0.0
                } else {
                    drp4 + ((da4 - k_gain * da4) * inv_alpha) * diff + k_gain * dd4
                };
                fp4 = (dpp4 - new_filt_p * da4) * inv_alpha;

                filt_r = new_filt_r;
                filt_p = new_filt_p;
            }
            var_ll_acc.add(blk_quad);
            vl0 += bq0;
            vl1 += bq1;
            vl2 += bq2;
            vl3 += bq3;
            vl4 += bq4;
            t0 += blk;
        }
        gws.d_var_ll[0] = vl0;
        gws.d_var_ll[1] = vl1;
        gws.d_var_ll[2] = vl2;
        gws.d_var_ll[3] = vl3;
        gws.d_var_ll[4] = vl4;
    } else {
        gws.d_filt_r.fill(0.0);
        gws.d_filt_p.fill(0.0);
        for q in 0..p_dim {
            gws.d_var_ll[q] = gws.d_ssr_perp[q];
        }

        let mut t0 = 0usize;
        while t0 < t_obs {
            let blk = (t_obs - t0).min(64);
            for i in 0..blk {
                let t = t0 + i;
                let y_row = &y_slice[t * m..(t + 1) * m];
                ws.r_hat_block[i] = dot_unrolled(v_vec, y_row) - c_d;
                for &q in &gws.active_rhat {
                    gws.d_r_hat_blk[q * 64 + i] =
                        dot_unrolled(&gws.dv[q * m..(q + 1) * m], y_row) - gws.dc_d[q];
                }
            }
            let mut blk_quad = 0.0_f64;
            gws.d_blk_quad.fill(0.0);
            for i in 0..blk {
                let t = t0 + i;
                let r_hat = ws.r_hat_block[i];
                let (r_pred, p_pred, r_prev) = if t == 0 {
                    (th, stat_var, state_floor)
                } else {
                    let rp = filt_r.max(state_floor);
                    let q_t = fmadd(q1, rp, q0);
                    (fmadd(f_mat, filt_r, c_state), fmadd(f_sq, filt_p, q_t), rp)
                };
                let diff = r_hat - r_pred;
                let p_h = p_pred * h_rinv_h;
                let alpha = 1.0 + p_h;
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(TermstructError::NumericalInstability(
                        "invalid Sherman-Morrison denominator in CIR Kalman filter".into(),
                    ));
                }
                let inv_alpha = 1.0 / alpha;
                let inv_alpha2 = inv_alpha * inv_alpha;
                let k_gain = p_h * inv_alpha;
                let h_diff = h_rinv_h * diff;
                let h_diff2 = h_diff * diff;

                blk_quad = fmadd(h_diff2, inv_alpha, blk_quad);
                alpha_prod *= alpha;
                if !(1e-100..=1e100).contains(&alpha_prod) {
                    var_ll_acc.add(alpha_prod.ln());
                    alpha_prod = 1.0;
                }

                let raw_filt_r = fmadd(k_gain, diff, r_pred);
                let clamped = raw_filt_r < state_floor;
                let new_filt_r = if clamped { state_floor } else { raw_filt_r };
                let new_filt_p = p_pred * inv_alpha;

                for q in 0..p_dim {
                    let (dr_pred, dp_pred) = if t == 0 {
                        (dth_u.get(q).copied().unwrap_or(0.0), gws.d_stat_var[q])
                    } else {
                        let dq_t = gws.d_q0[q] + gws.d_q1[q] * r_prev + q1 * gws.d_filt_r[q];
                        (
                            gws.d_c[q] + gws.d_f[q] * filt_r + f_mat * gws.d_filt_r[q],
                            gws.d_f_sq[q] * filt_p + f_sq * gws.d_filt_p[q] + dq_t,
                        )
                    };
                    let dr_hat = if gws.has_dv[q] {
                        gws.d_r_hat_blk[q * 64 + i]
                    } else {
                        -gws.dc_d[q]
                    };
                    let d_diff = dr_hat - dr_pred;
                    let dh_rh = gws.d_hrinvh[q];
                    let dp_h = dp_pred * h_rinv_h + p_pred * dh_rh;
                    let d_alpha = dp_h;
                    let d_quad = (dh_rh * diff * diff + 2.0 * h_diff * d_diff) * inv_alpha
                        - h_diff2 * inv_alpha2 * d_alpha;
                    gws.d_blk_quad[q] += d_alpha * inv_alpha + d_quad;
                    let dk_gain = (dp_h - k_gain * d_alpha) * inv_alpha;
                    gws.d_filt_r[q] = if clamped {
                        0.0
                    } else {
                        dr_pred + dk_gain * diff + k_gain * d_diff
                    };
                    gws.d_filt_p[q] = (dp_pred - new_filt_p * d_alpha) * inv_alpha;
                }

                filt_r = new_filt_r;
                filt_p = new_filt_p;
            }
            var_ll_acc.add(blk_quad);
            for q in 0..p_dim {
                gws.d_var_ll[q] += gws.d_blk_quad[q];
            }
            t0 += blk;
        }
    }
    if alpha_prod != 1.0 {
        var_ll_acc.add(alpha_prod.ln());
    }

    let const_term = (m as f64) * (2.0 * PI).ln() + ln_det_r_val;
    let nll = 0.5 * ((t_obs as f64) * const_term + var_ll_acc.value());
    if !nll.is_finite() {
        return Err(TermstructError::NumericalInstability(
            "non-finite CIR QML Kalman log-likelihood".into(),
        ));
    }
    for (q, grad_q) in grad_out.iter_mut().enumerate().take(p_dim) {
        let g = 0.5 * ((t_obs as f64) * gws.d_const[q] + gws.d_var_ll[q]);
        if !g.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite analytical CIR gradient".into(),
            ));
        }
        *grad_q = g;
    }
    Ok(nll)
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
    let mut alpha_prod = 1.0_f64;
    let const_term = (m as f64) * (2.0 * PI).ln() + ln_det_r_val;
    let y_slice = panel.yields.as_slice();
    let d_vec = &ws.d_vec[..m];
    let h_vec = &ws.h_vec[..m];
    let w_vec = &ws.w_vec[..m];
    let inv_r = &ws.inv_r_diag[..m];
    let ys_buf = &mut ws.nu_buf[..m];

    let mut blk_quad = 0.0_f64;
    for t in 0..t_obs {
        let (r_pred, p_pred) = if t == 0 {
            (params.theta_p, stat_var)
        } else {
            let r_prev = filt_r.max(state_floor);
            let q_t = fmadd(q1, r_prev, q0);
            (fmadd(f_mat, filt_r, c_state), fmadd(f_sq, filt_p, q_t))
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
            let e0 = fmadd(-h4[0], r_hat, ys4[0]);
            let e1 = fmadd(-h4[1], r_hat, ys4[1]);
            let e2 = fmadd(-h4[2], r_hat, ys4[2]);
            let e3 = fmadd(-h4[3], r_hat, ys4[3]);
            s0 = fmadd(e0 * e0, ir4[0], s0);
            s1 = fmadd(e1 * e1, ir4[1], s1);
            s2 = fmadd(e2 * e2, ir4[2], s2);
            s3 = fmadd(e3 * e3, ir4[3], s3);
        }
        let mut s_rem = 0.0_f64;
        for ((&ys, &hj), &ir) in ysc
            .remainder()
            .iter()
            .zip(hc.remainder().iter())
            .zip(rc.remainder().iter())
        {
            let e = fmadd(-hj, r_hat, ys);
            s_rem = fmadd(e * e, ir, s_rem);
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
        let quad = fmadd(h_rinv_h * diff * diff, inv_alpha, ssr_perp);
        if let Some(ref mut out) = step_out {
            out[t] = -0.5 * (const_term + alpha.ln() + quad);
        } else {
            alpha_prod *= alpha;
            if !(1e-100..=1e100).contains(&alpha_prod) {
                var_ll_acc.add(alpha_prod.ln());
                alpha_prod = 1.0;
            }
            blk_quad += quad;
            if (t & 63) == 63 {
                var_ll_acc.add(blk_quad);
                blk_quad = 0.0;
            }
        }

        filt_r = fmadd(p_h * inv_alpha, diff, r_pred).max(state_floor);
        filt_p = p_pred * inv_alpha;
    }

    if step_out.is_some() {
        return Ok(0.0);
    }
    var_ll_acc.add(blk_quad);
    if alpha_prod != 1.0 {
        var_ll_acc.add(alpha_prod.ln());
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
