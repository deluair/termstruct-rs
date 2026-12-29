//! Vasicek (1977, *JFE*) one-factor Gaussian short-rate model: exact closed-form bond
//! pricing and linear-Gaussian Kalman filter / RTS smoother maximum likelihood estimator.

use std::f64::consts::PI;

use crate::data::{TermPremiaDecomposition, YieldPanel};
use crate::error::{Result, TermstructError};
use crate::linalg::{
    dot_blocked_compensated, dot_unrolled, normal_sf, resolve_threads, Cholesky, KahanSum, Lu,
    Matrix,
};
use crate::optim::{
    minimize_bfgs_into, numerical_gradient_into, numerical_hessian_sum_parallel, BfgsConfig,
    BfgsResult, NumericalHessianConfig, OptimizationStatus,
};

/// Structural parameters of the Vasicek (1977) short-rate model.
///
/// Under `P`: `dr_t = kappa_p * (theta_p - r_t) dt + sigma dW_t^P`.
/// Under `Q` (constant market price of risk `lambda`):
/// `kappa_q = kappa_p`, `theta_q = theta_p - lambda * sigma / kappa_p`.
#[derive(Debug, Clone, PartialEq)]
pub struct VasicekParams {
    /// Physical mean-reversion speed `kappa^P > 0` (annualized).
    pub kappa_p: f64,
    /// Physical long-run short-rate mean `theta^P` (decimal annualized).
    pub theta_p: f64,
    /// Instantaneous short-rate volatility `sigma > 0` (annualized).
    pub sigma: f64,
    /// Constant market price of interest rate risk `lambda` (negative implies positive term premia).
    pub lambda: f64,
    /// Optional state-dependent risk-price slope `lambda_1` (`0.0` for classic Vasicek 1977).
    pub lambda_1: f64,
}

impl VasicekParams {
    /// Validates positivity and finiteness of structural parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.kappa_p.is_finite() || self.kappa_p <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "Vasicek kappa_p must be finite and > 0, got {}",
                self.kappa_p
            )));
        }
        if !self.theta_p.is_finite() {
            return Err(TermstructError::InvalidInput(
                "Vasicek theta_p must be finite".into(),
            ));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "Vasicek sigma must be finite and > 0, got {}",
                self.sigma
            )));
        }
        if !self.lambda.is_finite() || !self.lambda_1.is_finite() {
            return Err(TermstructError::InvalidInput(
                "Vasicek risk-price parameters must be finite".into(),
            ));
        }
        Ok(())
    }

    /// Risk-neutral mean-reversion speed `kappa^Q = kappa^P + lambda_1 * sigma`.
    #[inline]
    pub fn kappa_q(&self) -> f64 {
        self.kappa_p + self.lambda_1 * self.sigma
    }

    /// Risk-neutral drift product `kappa^Q * theta^Q = kappa^P * theta^P - lambda * sigma`.
    #[inline]
    pub fn kappa_theta_q(&self) -> f64 {
        self.kappa_p * self.theta_p - self.lambda * self.sigma
    }

    /// Risk-neutral long-run mean `theta^Q = (kappa^P * theta^P - lambda * sigma) / kappa^Q`.
    #[inline]
    pub fn theta_q(&self) -> f64 {
        let kq = self.kappa_q();
        self.kappa_theta_q() / kq
    }
}

/// Exact closed-form Vasicek bond-pricing coefficients `P(r, tau) = exp(A(tau) - B(tau) * r)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VasicekBondPricing {
    /// Maturity in years `tau > 0`.
    pub maturity_years: f64,
    /// Affine log-price intercept `A(tau)`.
    pub a: f64,
    /// Affine short-rate loading `B(tau)`.
    pub b: f64,
    /// Yield intercept `d(tau) = -A(tau) / tau`.
    pub yield_intercept: f64,
    /// Yield short-rate loading `H(tau) = B(tau) / tau`.
    pub yield_loading: f64,
}

/// Configuration for Vasicek Kalman-filter maximum likelihood estimation.
#[derive(Debug, Clone, PartialEq)]
pub struct VasicekKalmanConfig {
    /// If `true`, estimates maturity-specific measurement error standard deviations
    /// `sigma_{e,1}, ..., sigma_{e,M}`; if `false`, shares a single homoskedastic `sigma_e`.
    pub heteroskedastic_measurement_error: bool,
    /// If `true`, estimates the affine slope `lambda_1` in addition to constant `lambda`.
    pub estimate_lambda_1: bool,
    /// Optional user-supplied initial parameter guess.
    pub initial_params: Option<VasicekParams>,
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

impl Default for VasicekKalmanConfig {
    fn default() -> Self {
        Self {
            heteroskedastic_measurement_error: false,
            estimate_lambda_1: false,
            initial_params: None,
            compute_standard_errors: true,
            n_threads: 0,
            bfgs: BfgsConfig::default(),
            hessian: NumericalHessianConfig::default(),
        }
    }
}

/// Filtered and RTS-smoothed latent short-rate trajectory and exact Kalman log-likelihood.
#[derive(Debug, Clone, PartialEq)]
pub struct VasicekKalmanOutput {
    /// Exact prediction-error decomposition log-likelihood.
    pub log_lik: f64,
    /// Per-date Gaussian prediction-error log-likelihood contributions (`len == T_obs`).
    pub step_log_lik: Vec<f64>,
    /// Filtered short-rate estimates `r_{t|t}` (`len == T_obs`).
    pub filtered_short_rate: Vec<f64>,
    /// Filtered state variances `P_{t|t}` (`len == T_obs`).
    pub filtered_variance: Vec<f64>,
    /// RTS-smoothed short-rate estimates `r_{t|T}` (`len == T_obs`).
    pub smoothed_short_rate: Vec<f64>,
    /// RTS-smoothed state variances `P_{t|T}` (`len == T_obs`).
    pub smoothed_variance: Vec<f64>,
    /// Innovation matrix `nu_t = y_t - d - H r_{t|t-1}` (`T_obs x M`).
    pub innovations: Matrix,
}

/// Complete output of Vasicek (1977) Kalman-filter MLE.
#[derive(Debug, Clone, PartialEq)]
pub struct VasicekResult {
    /// Configuration used for estimation.
    pub config: VasicekKalmanConfig,
    /// Estimated structural parameters.
    pub params: VasicekParams,
    /// Estimated measurement-error standard deviations (`len == M`, decimal annualized).
    pub measurement_error_std: Vec<f64>,
    /// Filtered/smoothed state trajectories and exact Kalman log-likelihood.
    pub kalman: VasicekKalmanOutput,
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
    /// Huber–White QMLE sandwich covariance `H^{-1} J H^{-1}` (when enabled).
    pub sandwich_covariance: Option<Matrix>,
    /// Inverse observed Fisher standard errors for `[kappa_p, theta_p, sigma, lambda(, lambda_1), sigma_e...]`.
    pub standard_errors: Option<Vec<f64>>,
    /// QMLE sandwich standard errors.
    pub sandwich_standard_errors: Option<Vec<f64>>,
    /// Two-sided asymptotic normal p-values.
    pub p_values: Option<Vec<f64>>,
    /// Outer BFGS iterations executed.
    pub iterations: usize,
    /// Optimizer termination status.
    pub status: OptimizationStatus,
}

/// Vasicek (1977) short-rate model pricing and Kalman MLE entry point.
#[derive(Debug, Clone, PartialEq)]
pub struct VasicekModel {
    /// Kalman MLE configuration.
    pub config: VasicekKalmanConfig,
}

impl VasicekModel {
    /// Creates a Vasicek model estimator with the supplied configuration.
    pub fn new(config: VasicekKalmanConfig) -> Self {
        Self { config }
    }

    /// Evaluates exact closed-form Vasicek bond-pricing coefficients `A(tau)` and `B(tau)`
    /// using the exact 12-term analytical series for `|kappa^Q * tau| < 0.1` to prevent
    /// subtraction cancellation down to `< 1e-15` across all `kappa^Q` (including `kappa^Q == 0`).
    pub fn bond_pricing(params: &VasicekParams, maturity_years: f64) -> Result<VasicekBondPricing> {
        params.validate()?;
        if !maturity_years.is_finite() || maturity_years <= 0.0 {
            return Err(TermstructError::InvalidMaturity(format!(
                "Vasicek maturity_years must be finite and > 0, got {maturity_years}"
            )));
        }
        let tau = maturity_years;
        let kq = params.kappa_q();
        let kq_theta_q = params.kappa_theta_q();
        let sig2 = params.sigma * params.sigma;
        let x = kq * tau;

        let (a, b) = if x.abs() < 0.1 {
            // Exact power series:
            // B(tau) = tau * sum_{m=0}^{11} (-x)^m / (m + 1)!
            // A_drift(tau) = -(kq * theta_q) * tau^2 * sum_{m=0}^{11} (-x)^m / (m + 2)!
            // A_conv(tau) = sigma^2 * tau^3 * sum_{m=0}^{11} (-x)^m * (2^{m+1} - 1) / (m + 3)!
            let mut sum_b = 0.0_f64;
            let mut sum_drift = 0.0_f64;
            let mut sum_conv = 0.0_f64;
            let mut neg_x_pow = 1.0_f64;
            let mut fact_mp1 = 1.0_f64; // (m + 1)!
            let mut pow2_mp1 = 2.0_f64; // 2^{m + 1}
            for m in 0..12usize {
                let mf = m as f64;
                fact_mp1 *= mf + 1.0;
                let fact_mp2 = fact_mp1 * (mf + 2.0);
                let fact_mp3 = fact_mp2 * (mf + 3.0);
                sum_b += neg_x_pow / fact_mp1;
                sum_drift += neg_x_pow / fact_mp2;
                sum_conv += neg_x_pow * (pow2_mp1 - 1.0) / fact_mp3;
                neg_x_pow *= -x;
                pow2_mp1 *= 2.0;
            }
            let b_val = tau * sum_b;
            let a_val = -kq_theta_q * tau * tau * sum_drift + sig2 * tau * tau * tau * sum_conv;
            (a_val, b_val)
        } else {
            let one_minus_exp = -(-x).exp_m1();
            let b_val = one_minus_exp / kq;
            let theta_q = kq_theta_q / kq;
            let a_val = (theta_q - 0.5 * sig2 / (kq * kq)) * (b_val - tau)
                - 0.25 * sig2 * b_val * b_val / kq;
            (a_val, b_val)
        };

        if !a.is_finite() || !b.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite Vasicek bond pricing coefficients".into(),
            ));
        }

        Ok(VasicekBondPricing {
            maturity_years: tau,
            a,
            b,
            yield_intercept: -a / tau,
            yield_loading: b / tau,
        })
    }

    /// Evaluates exact zero-coupon bond price `P(r_t, tau)` and continuously compounded yield.
    pub fn price_and_yield(
        params: &VasicekParams,
        short_rate: f64,
        maturity_years: f64,
    ) -> Result<(f64, f64)> {
        if !short_rate.is_finite() {
            return Err(TermstructError::InvalidInput(
                "short_rate must be finite".into(),
            ));
        }
        let coef = Self::bond_pricing(params, maturity_years)?;
        let log_p = coef.a - coef.b * short_rate;
        Ok((log_p.exp(), -log_p / maturity_years))
    }

    /// Runs the exact `O(T * M)` Sherman–Morrison Kalman filter and RTS smoother on a yield panel.
    pub fn kalman_filter(
        params: &VasicekParams,
        measurement_error_std: &[f64],
        panel: &YieldPanel,
    ) -> Result<VasicekKalmanOutput> {
        params.validate()?;
        let m = panel.n_maturities();
        let t_obs = panel.n_obs();
        if measurement_error_std.len() != m {
            return Err(TermstructError::DimensionMismatch {
                context: "VasicekModel::kalman_filter (measurement_error_std)".into(),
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
        let one_minus_f2 = -(-2.0 * kp_dt).exp_m1();
        let c_state = params.theta_p * one_minus_f;
        let q_var = (params.sigma * params.sigma / (2.0 * params.kappa_p)) * one_minus_f2;
        let stat_var = params.sigma * params.sigma / (2.0 * params.kappa_p);

        // Precompute measurement vectors d, H, w_i = H_i / R_ii, and H^T R^{-1} H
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
                "invalid H^T R^{-1} H in Vasicek Kalman filter".into(),
            ));
        }
        let inv_h_rinv_h = 1.0 / h_rinv_h;

        let mut pred_r = vec![0.0; t_obs];
        let mut pred_p = vec![0.0; t_obs];
        let mut filt_r = vec![0.0; t_obs];
        let mut filt_p = vec![0.0; t_obs];
        let mut step_log_lik = Vec::with_capacity(t_obs);
        let mut innov_data = vec![0.0; t_obs * m];
        let mut y_shift_buf = vec![0.0; m];
        let mut var_ll_acc = KahanSum::new();
        let m_ln_2pi = (m as f64) * (2.0 * PI).ln();
        let const_term = m_ln_2pi + ln_det_r_val;
        let y_slice = panel.yields.as_slice();

        for t in 0..t_obs {
            let (r_pred, p_pred) = if t == 0 {
                (params.theta_p, stat_var)
            } else {
                (
                    c_state + f_mat * filt_r[t - 1],
                    f_mat * f_mat * filt_p[t - 1] + q_var,
                )
            };
            pred_r[t] = r_pred;
            pred_p[t] = p_pred;

            // Exact cancellation-free R^{-1}-orthogonal GLS projection:
            // nu^T S_t^{-1} nu = e_perp^T R^{-1} e_perp + (H^T R^{-1} H) * (r_hat - r_pred)^2 / alpha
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
                    "invalid Sherman-Morrison denominator in Vasicek Kalman filter".into(),
                ));
            }
            let inv_alpha = 1.0 / alpha;
            let quad = ssr_perp + (h_rinv_h * diff * diff) * inv_alpha;
            let var_t = alpha.ln() + quad;
            step_log_lik.push(-0.5 * (const_term + var_t));
            var_ll_acc.add(var_t);

            // Exact cancellation-free state & variance update (identically equals Joseph form)
            let r_filt = r_pred + (p_h * inv_alpha) * diff;
            let p_filt = p_pred * inv_alpha;

            filt_r[t] = r_filt;
            filt_p[t] = p_filt;
        }

        // Rauch-Tung-Striebel (RTS) backward smoother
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
                smooth_r[t] = filt_r[t] + j_gain * (smooth_r[t + 1] - pred_r[t + 1]);
                smooth_p[t] =
                    (filt_p[t] + j_gain * j_gain * (smooth_p[t + 1] - p_next_pred)).max(0.0);
            }
        }

        let log_lik = -0.5 * ((t_obs as f64) * const_term + var_ll_acc.value());
        if !log_lik.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite Vasicek Kalman log-likelihood".into(),
            ));
        }

        Ok(VasicekKalmanOutput {
            log_lik,
            step_log_lik,
            filtered_short_rate: filt_r,
            filtered_variance: filt_p,
            smoothed_short_rate: smooth_r,
            smoothed_variance: smooth_p,
            innovations: Matrix::from_row_major(t_obs, m, innov_data)?,
        })
    }

    /// Fits the Vasicek (1977) model to a yield panel via Kalman-filter BFGS MLE.
    pub fn fit_panel(&self, panel: &YieldPanel) -> Result<VasicekResult> {
        let m = panel.n_maturities();
        let t_obs = panel.n_obs();
        let dt = panel.frequency.dt_years()?;
        let y_slice = panel.yields.as_slice();

        // Compute data-driven baseline scale from shortest maturity column
        let mut mean_short = KahanSum::new();
        for t in 0..t_obs {
            mean_short.add(y_slice[t * m]);
        }
        let y0_mean = mean_short.value() / (t_obs as f64);
        let mut diff_sq = KahanSum::new();
        for t in 1..t_obs {
            let d = y_slice[t * m] - y_slice[(t - 1) * m];
            diff_sq.add(d * d);
        }
        let est_sigma = ((diff_sq.value() / ((t_obs - 1) as f64)) / dt)
            .sqrt()
            .clamp(0.003, 0.15);

        let est_l1 = self.config.estimate_lambda_1;
        let hetero = self.config.heteroskedastic_measurement_error;
        let n_se = if hetero { m } else { 1 };

        let unpack_into = |u: &[f64], se_out: &mut [f64]| -> Result<VasicekParams> {
            let kp = clamp_exp(u[0])?;
            let theta_p = u[1];
            let sigma = clamp_exp(u[2])?;
            let lambda = u[3];
            let (lambda_1, se_start) = if est_l1 { (u[4], 5) } else { (0.0, 4) };
            let params = VasicekParams {
                kappa_p: kp,
                theta_p,
                sigma,
                lambda,
                lambda_1,
            };
            if hetero {
                for (j, dst) in se_out.iter_mut().enumerate().take(m) {
                    *dst = clamp_exp(u[se_start + j])?;
                }
            } else {
                let s = clamp_exp(u[se_start])?;
                se_out.fill(s);
            }
            Ok(params)
        };

        let pack = |p: &VasicekParams, se: &[f64]| -> Vec<f64> {
            let mut u = vec![p.kappa_p.ln(), p.theta_p, p.sigma.ln(), p.lambda];
            if est_l1 {
                u.push(p.lambda_1);
            }
            if hetero {
                for &s in se {
                    u.push(s.ln());
                }
            } else {
                u.push(se[0].ln());
            }
            u
        };

        let starts: Vec<VasicekParams> = if let Some(ref init) = self.config.initial_params {
            init.validate()?;
            vec![init.clone()]
        } else {
            vec![
                VasicekParams {
                    kappa_p: 0.15,
                    theta_p: y0_mean,
                    sigma: est_sigma,
                    lambda: -0.15,
                    lambda_1: 0.0,
                },
                VasicekParams {
                    kappa_p: 0.45,
                    theta_p: y0_mean,
                    sigma: est_sigma * 1.2,
                    lambda: -0.3,
                    lambda_1: 0.0,
                },
                VasicekParams {
                    kappa_p: 0.05,
                    theta_p: y0_mean,
                    sigma: est_sigma * 0.8,
                    lambda: -0.05,
                    lambda_1: 0.0,
                },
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
                    let mut kf_ws = VasicekKalmanWorkspace::new(m);
                    for (st, slot) in st_chunk.iter().zip(out_chunk.iter_mut()) {
                        let u0 = pack(st, init_se_ref);
                        let mut u_work = vec![0.0; u0.len()];
                        *slot = minimize_bfgs_into(&u0, bfgs_cfg, |u, grad_out| {
                            let p = unpack_into(u, &mut kf_ws.se_buf)?;
                            let nll = -vasicek_kalman_log_lik_ws(&p, panel, dt, &mut kf_ws)?;
                            numerical_gradient_into(u, &mut u_work, grad_out, 1e-6, |z| {
                                let pz = unpack_into(z, &mut kf_ws.se_buf)?;
                                Ok(-vasicek_kalman_log_lik_ws(&pz, panel, dt, &mut kf_ws)?)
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
                algorithm: "VasicekModel::fit_panel (BFGS)".into(),
                iterations: 0,
                detail: "all initializations failed during Vasicek Kalman MLE".into(),
            })?;

        let mut measurement_error_std = vec![0.0; m];
        let params = unpack_into(&best.x, &mut measurement_error_std)?;
        let kalman = Self::kalman_filter(&params, &measurement_error_std, panel)?;

        // Compute model-implied yields, risk-neutral yields (lambda=lambda_1=0), and term premia
        let rf_params = VasicekParams {
            kappa_p: params.kappa_p,
            theta_p: params.theta_p,
            sigma: params.sigma,
            lambda: 0.0,
            lambda_1: 0.0,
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

        let n_params = 4 + usize::from(est_l1) + n_se;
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
            if est_l1 {
                struct_x.push(params.lambda_1);
            }
            if hetero {
                struct_x.extend_from_slice(&measurement_error_std);
            } else {
                struct_x.push(measurement_error_std[0]);
            }
            let eval_step_ll =
                |s: &[f64], ws: &mut VasicekKalmanWorkspace, out: &mut [f64]| -> Result<()> {
                    let (l1, idx_se) = if est_l1 { (s[4], 5) } else { (0.0, 4) };
                    let p_s = VasicekParams {
                        kappa_p: s[0],
                        theta_p: s[1],
                        sigma: s[2],
                        lambda: s[3],
                        lambda_1: l1,
                    };
                    if hetero {
                        ws.se_buf.copy_from_slice(&s[idx_se..(idx_se + m)]);
                    } else {
                        ws.se_buf.fill(s[idx_se]);
                    }
                    let _ = vasicek_kalman_forward_ws(&p_s, panel, dt, ws, Some(out))?;
                    Ok(())
                };

            let hess_res = numerical_hessian_sum_parallel(
                &struct_x,
                &self.config.hessian,
                self.config.n_threads,
                |s| {
                    let mut ws = VasicekKalmanWorkspace::new(m);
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
                            let mut ws = VasicekKalmanWorkspace::new(m);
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

        Ok(VasicekResult {
            config: self.config.clone(),
            params,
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

/// Pre-allocated scratch buffers for zero-allocation Vasicek Kalman likelihood evaluation.
struct VasicekKalmanWorkspace {
    se_buf: Vec<f64>,
    r_diag: Vec<f64>,
    inv_r_diag: Vec<f64>,
    d_vec: Vec<f64>,
    h_vec: Vec<f64>,
    w_vec: Vec<f64>,
    nu_buf: Vec<f64>,
}

impl VasicekKalmanWorkspace {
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

/// Zero-allocation exact cancellation-free orthogonalized Sherman–Morrison Kalman
/// log-likelihood for BFGS/Hessian/score inner loops. Reads `measurement_error_std` from `ws.se_buf`.
fn vasicek_kalman_log_lik_ws(
    params: &VasicekParams,
    panel: &YieldPanel,
    dt: f64,
    ws: &mut VasicekKalmanWorkspace,
) -> Result<f64> {
    vasicek_kalman_forward_ws(params, panel, dt, ws, None)
}

fn vasicek_kalman_forward_ws(
    params: &VasicekParams,
    panel: &YieldPanel,
    dt: f64,
    ws: &mut VasicekKalmanWorkspace,
    mut step_out: Option<&mut [f64]>,
) -> Result<f64> {
    params.validate()?;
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
    let one_minus_f2 = -(-2.0 * kp_dt).exp_m1();
    let c_state = params.theta_p * one_minus_f;
    let q_var = (params.sigma * params.sigma / (2.0 * params.kappa_p)) * one_minus_f2;
    let stat_var = params.sigma * params.sigma / (2.0 * params.kappa_p);

    let mut h_rinv_h = 0.0_f64;
    for (j, &tau) in panel.maturities_years.iter().enumerate() {
        let bp = VasicekModel::bond_pricing(params, tau)?;
        ws.d_vec[j] = bp.yield_intercept;
        ws.h_vec[j] = bp.yield_loading;
        let wj = bp.yield_loading * ws.inv_r_diag[j];
        ws.w_vec[j] = wj;
        h_rinv_h += bp.yield_loading * wj;
    }
    if !h_rinv_h.is_finite() || h_rinv_h <= 0.0 {
        return Err(TermstructError::NumericalInstability(
            "invalid H^T R^{-1} H in Vasicek Kalman filter".into(),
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
            (c_state + f_mat * filt_r, f_sq * filt_p + q_var)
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
                "invalid Sherman-Morrison denominator in Vasicek Kalman filter".into(),
            ));
        }
        let inv_alpha = 1.0 / alpha;
        let quad = ssr_perp + (h_rinv_h * diff * diff) * inv_alpha;
        let var_t = alpha.ln() + quad;
        if let Some(ref mut out) = step_out {
            out[t] = -0.5 * (const_term + var_t);
        }
        var_ll_acc.add(var_t);

        filt_r = r_pred + (p_h * inv_alpha) * diff;
        filt_p = p_pred * inv_alpha;
    }

    let log_lik = -0.5 * ((t_obs as f64) * const_term + var_ll_acc.value());
    if !log_lik.is_finite() {
        return Err(TermstructError::NumericalInstability(
            "non-finite Vasicek Kalman log-likelihood".into(),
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
