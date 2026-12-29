//! Vasicek (1977, *JFE*) one-factor Gaussian short-rate model: exact closed-form bond
//! pricing and linear-Gaussian Kalman filter / RTS smoother maximum likelihood estimator.

use std::f64::consts::PI;

use crate::data::{TermPremiaDecomposition, YieldPanel};
use crate::error::{Result, TermstructError};
use crate::linalg::{
    dot_blocked_compensated, dot_unrolled, fmadd, normal_sf, resolve_threads, Cholesky, KahanSum,
    Lu, Matrix, Qr,
};
use crate::optim::{
    minimize_bfgs_into, BfgsConfig, BfgsResult, NumericalHessianConfig, OptimizationStatus,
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
        let qr_stats = VasicekPanelStats::build(panel)?;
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
                    let mut kf_ws = VasicekKalmanWorkspace::new(m);
                    for (st, slot) in st_chunk.iter().zip(out_chunk.iter_mut()) {
                        let u0 = pack(st, init_se_ref);
                        let mut grad_ws = VasicekGradWorkspace::new(u0.len(), m);
                        *slot = minimize_bfgs_into(&u0, bfgs_cfg, |u, grad_out| {
                            let p = unpack_into(u, &mut kf_ws.se_buf)?;
                            if let Some(st_qr) = stats_ref {
                                vasicek_kalman_nll_and_grad_qr(
                                    &p,
                                    est_l1,
                                    hetero,
                                    panel,
                                    dt,
                                    st_qr,
                                    &mut kf_ws,
                                    &mut grad_ws,
                                    grad_out,
                                )
                            } else {
                                let nll =
                                    -vasicek_kalman_forward_ws(&p, panel, dt, &mut kf_ws, None)?;
                                crate::optim::numerical_gradient_into(
                                    u,
                                    &mut grad_ws.u_work,
                                    grad_out,
                                    1e-6,
                                    |z| {
                                        let pz = unpack_into(z, &mut kf_ws.se_buf)?;
                                        Ok(-vasicek_kalman_forward_ws(
                                            &pz, panel, dt, &mut kf_ws, None,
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

            let hess_res = (|| -> Result<Matrix> {
                let mut ws0 = VasicekKalmanWorkspace::new(m);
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
                            let mut ws = VasicekKalmanWorkspace::new(m);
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
                        "Vasicek parallel Hessian evaluation failed".into(),
                    ));
                }
                let mut hess_data = vec![0.0_f64; p_dim * p_dim];
                for (&(i, j), &v) in pairs.iter().zip(pair_vals.iter()) {
                    if !v.is_finite() {
                        return Err(TermstructError::NumericalInstability(
                            "non-finite Vasicek Hessian entry".into(),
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

/// Exact QR-based panel sufficient statistics `(y_bar, R_y)` for cancellation-free
/// `O(M^2)` orthogonalized `sum_t ssr_perp[t]` evaluation (valid when `T >= M`).
struct VasicekPanelStats {
    y_bar: Vec<f64>,
    r_y: Matrix, // M x M upper-triangular factor of centered Y_c = Q_y R_y
}

impl VasicekPanelStats {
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

/// Pre-allocated scratch buffers for zero-allocation Vasicek Kalman likelihood evaluation.
struct VasicekKalmanWorkspace {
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

impl VasicekKalmanWorkspace {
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

/// Reusable workspace for exact forward-mode tangent differentiation of Vasicek Kalman MLE.
struct VasicekGradWorkspace {
    u_work: Vec<f64>,
    dd_dkq: Vec<f64>,
    dd_dc: Vec<f64>,
    dd_dsig2: Vec<f64>,
    dh_dkq: Vec<f64>,
    dd: Vec<f64>,          // p_dim * m
    dh: Vec<f64>,          // p_dim * m
    dv: Vec<f64>,          // p_dim * m
    dinv_r: Vec<f64>,      // p_dim * m
    d_r_hat_blk: Vec<f64>, // p_dim * 64
    d_const: Vec<f64>,
    d_f: Vec<f64>,
    d_f_sq: Vec<f64>,
    d_c: Vec<f64>,
    d_q: Vec<f64>,
    d_stat_var: Vec<f64>,
    d_hrinvh: Vec<f64>,
    dc_d: Vec<f64>,
    d_ssr_perp: Vec<f64>,
    d_filt_r: Vec<f64>,
    d_filt_p: Vec<f64>,
    d_var_ll: Vec<f64>,
    d_blk_quad: Vec<f64>,
    has_dv: Vec<bool>,
    active_rhat: Vec<usize>, // indices of parameters with non-zero d(r_hat)
}

impl VasicekGradWorkspace {
    fn new(p_dim: usize, m: usize) -> Self {
        Self {
            u_work: vec![0.0; p_dim],
            dd_dkq: vec![0.0; m],
            dd_dc: vec![0.0; m],
            dd_dsig2: vec![0.0; m],
            dh_dkq: vec![0.0; m],
            dd: vec![0.0; p_dim * m],
            dh: vec![0.0; p_dim * m],
            dv: vec![0.0; p_dim * m],
            dinv_r: vec![0.0; p_dim * m],
            d_r_hat_blk: vec![0.0; p_dim * 64],
            d_const: vec![0.0; p_dim],
            d_f: vec![0.0; p_dim],
            d_f_sq: vec![0.0; p_dim],
            d_c: vec![0.0; p_dim],
            d_q: vec![0.0; p_dim],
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

/// Exact analytical yield-intercept / loading derivatives w.r.t. `(kq, c = kq*theta_q, sig2)`.
#[inline]
fn vasicek_bond_pricing_derivs(
    kq: f64,
    c: f64,
    sig2: f64,
    tau: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    // Returns (d, h, dd_dkq, dd_dc, dd_dsig2, dh_dkq)
    let x = kq * tau;
    if x.abs() < 0.1 {
        let mut sum_b = 0.0_f64;
        let mut sum_db = 0.0_f64;
        let mut sum_d = 0.0_f64;
        let mut sum_dd = 0.0_f64;
        let mut sum_c = 0.0_f64;
        let mut sum_dc = 0.0_f64;
        let mut neg_x_pow = 1.0_f64;
        let mut prev_pow = 0.0_f64;
        let mut fact_mp1 = 1.0_f64;
        let mut pow2_mp1 = 2.0_f64;
        for m_idx in 0..12usize {
            let mf = m_idx as f64;
            fact_mp1 *= mf + 1.0;
            let fact_mp2 = fact_mp1 * (mf + 2.0);
            let fact_mp3 = fact_mp2 * (mf + 3.0);
            let w_c = pow2_mp1 - 1.0;
            sum_b += neg_x_pow / fact_mp1;
            sum_d += neg_x_pow / fact_mp2;
            sum_c += neg_x_pow * w_c / fact_mp3;
            if m_idx >= 1 {
                let d_pow = -mf * prev_pow;
                sum_db += d_pow / fact_mp1;
                sum_dd += d_pow / fact_mp2;
                sum_dc += d_pow * w_c / fact_mp3;
            }
            prev_pow = neg_x_pow;
            neg_x_pow *= -x;
            pow2_mp1 *= 2.0;
        }
        let b = tau * sum_b;
        let db_dkq = tau * tau * sum_db;
        let a = -c * tau * tau * sum_d + sig2 * tau * tau * tau * sum_c;
        let da_dc = -tau * tau * sum_d;
        let da_dsig2 = tau * tau * tau * sum_c;
        let da_dkq = (-c * tau * tau * sum_dd + sig2 * tau * tau * tau * sum_dc) * tau;
        let inv_tau = 1.0 / tau;
        (
            -a * inv_tau,
            b * inv_tau,
            -da_dkq * inv_tau,
            -da_dc * inv_tau,
            -da_dsig2 * inv_tau,
            db_dkq * inv_tau,
        )
    } else {
        let e = (-x).exp();
        let one_minus_e = -(-x).exp_m1();
        let inv_kq = 1.0 / kq;
        let inv_kq2 = inv_kq * inv_kq;
        let b = one_minus_e * inv_kq;
        let db_dkq = (tau * e - b) * inv_kq;
        let k_coef = c * inv_kq - 0.5 * sig2 * inv_kq2;
        let dk_dkq = -c * inv_kq2 + sig2 * inv_kq2 * inv_kq;
        let bt = b - tau;
        let a = k_coef * bt - 0.25 * sig2 * b * b * inv_kq;
        let da_dc = bt * inv_kq;
        let da_dsig2 = -0.5 * bt * inv_kq2 - 0.25 * b * b * inv_kq;
        let da_dkq = dk_dkq * bt + k_coef * db_dkq
            - 0.25 * sig2 * (2.0 * b * db_dkq * inv_kq - b * b * inv_kq2);
        let inv_tau = 1.0 / tau;
        (
            -a * inv_tau,
            b * inv_tau,
            -da_dkq * inv_tau,
            -da_dc * inv_tau,
            -da_dsig2 * inv_tau,
            db_dkq * inv_tau,
        )
    }
}

/// Computes exact negative log-likelihood AND exact analytical gradient w.r.t. unconstrained
/// BFGS parameters `u` in a **single** 64-row tiled pass over the panel (replaces 11 passes!).
#[allow(clippy::too_many_arguments)]
fn vasicek_kalman_nll_and_grad_qr(
    params: &VasicekParams,
    est_l1: bool,
    hetero: bool,
    panel: &YieldPanel,
    dt: f64,
    stats: &VasicekPanelStats,
    ws: &mut VasicekKalmanWorkspace,
    gws: &mut VasicekGradWorkspace,
    grad_out: &mut [f64],
) -> Result<f64> {
    params.validate()?;
    let m = panel.n_maturities();
    let t_obs = panel.n_obs();
    let p_dim = grad_out.len();
    let se_start = if est_l1 { 5 } else { 4 };

    // 1. Measurement variances & exact log det R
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

    // 2. State transition scalars & derivatives in unconstrained coords u
    let kp = params.kappa_p;
    let th = params.theta_p;
    let sig = params.sigma;
    let sig2 = sig * sig;
    let lam = params.lambda;
    let l1 = params.lambda_1;
    let kq = params.kappa_q();
    let c_q = params.kappa_theta_q();

    let kp_dt = kp * dt;
    let f_mat = (-kp_dt).exp();
    let f_sq = f_mat * f_mat;
    let one_minus_f = -(-kp_dt).exp_m1();
    let one_minus_f2 = -(-2.0 * kp_dt).exp_m1();
    let c_state = th * one_minus_f;
    let stat_var = sig2 / (2.0 * kp);
    let q_var = stat_var * one_minus_f2;

    gws.d_const.fill(0.0);
    gws.d_f.fill(0.0);
    gws.d_f_sq.fill(0.0);
    gws.d_c.fill(0.0);
    gws.d_q.fill(0.0);
    gws.d_stat_var.fill(0.0);

    // u[0] = ln(kappa_p) -> dkp = kp
    gws.d_f[0] = -kp_dt * f_mat;
    gws.d_f_sq[0] = 2.0 * f_mat * gws.d_f[0];
    gws.d_c[0] = -th * gws.d_f[0];
    gws.d_stat_var[0] = -stat_var; // d(sig2/(2kp))/d(ln kp) = -sig2/(2kp)
    let two_kp_dt_f2 = 2.0 * kp_dt * f_sq;
    gws.d_q[0] = -stat_var * one_minus_f2 + stat_var * two_kp_dt_f2;
    // u[1] = theta_p -> dth = 1
    gws.d_c[1] = one_minus_f;
    // u[2] = ln(sigma) -> dsig2 = 2 * sig2
    gws.d_stat_var[2] = 2.0 * stat_var;
    gws.d_q[2] = 2.0 * q_var;
    // u[se_start..] = ln(sigma_e) -> d(ln R_jj) = 2, d(inv_r_jj) = -2 * inv_r_jj
    if hetero {
        for j in 0..m {
            gws.d_const[se_start + j] = 2.0;
        }
    } else {
        gws.d_const[se_start] = 2.0 * (m as f64);
    }

    // 3. Bond pricing & exact sensitivities
    let mut h_rinv_h = 0.0_f64;
    for (j, &tau) in panel.maturities_years.iter().enumerate() {
        let (dj, hj, dd_dkq, dd_dc, dd_dsig2, dh_dkq) =
            vasicek_bond_pricing_derivs(kq, c_q, sig2, tau);
        ws.d_vec[j] = dj;
        ws.h_vec[j] = hj;
        gws.dd_dkq[j] = dd_dkq;
        gws.dd_dc[j] = dd_dc;
        gws.dd_dsig2[j] = dd_dsig2;
        gws.dh_dkq[j] = dh_dkq;
        let wj = hj * ws.inv_r_diag[j];
        ws.w_vec[j] = wj;
        h_rinv_h = fmadd(hj, wj, h_rinv_h);
    }
    if !h_rinv_h.is_finite() || h_rinv_h <= 0.0 {
        return Err(TermstructError::NumericalInstability(
            "invalid H^T R^{-1} H in Vasicek Kalman filter".into(),
        ));
    }
    let inv_h_rinv_h = 1.0 / h_rinv_h;
    for j in 0..m {
        ws.v_vec[j] = ws.w_vec[j] * inv_h_rinv_h;
    }
    let c_d = dot_unrolled(&ws.v_vec[..m], &ws.d_vec[..m]);

    // Populate dd, dh, dinv_r for all p_dim parameters
    gws.dd.fill(0.0);
    gws.dh.fill(0.0);
    gws.dinv_r.fill(0.0);
    // u[0] = ln(kp): dkq = kp, dc = kp*th, dsig2 = 0
    for j in 0..m {
        gws.dd[j] = kp * gws.dd_dkq[j] + (kp * th) * gws.dd_dc[j];
        gws.dh[j] = kp * gws.dh_dkq[j];
    }
    // u[1] = th: dkq = 0, dc = kp, dsig2 = 0
    for j in 0..m {
        gws.dd[m + j] = kp * gws.dd_dc[j];
    }
    // u[2] = ln(sig): dkq = l1*sig, dc = -lam*sig, dsig2 = 2*sig2
    for j in 0..m {
        gws.dd[2 * m + j] = (l1 * sig) * gws.dd_dkq[j]
            + (-lam * sig) * gws.dd_dc[j]
            + (2.0 * sig2) * gws.dd_dsig2[j];
        gws.dh[2 * m + j] = (l1 * sig) * gws.dh_dkq[j];
    }
    // u[3] = lam: dkq = 0, dc = -sig, dsig2 = 0
    for j in 0..m {
        gws.dd[3 * m + j] = -sig * gws.dd_dc[j];
    }
    // u[4] = l1 (optional): dkq = sig, dc = 0, dsig2 = 0
    if est_l1 {
        for j in 0..m {
            gws.dd[4 * m + j] = sig * gws.dd_dkq[j];
            gws.dh[4 * m + j] = sig * gws.dh_dkq[j];
        }
    }
    if hetero {
        for j in 0..m {
            gws.dinv_r[(se_start + j) * m + j] = -2.0 * ws.inv_r_diag[j];
        }
    } else {
        for j in 0..m {
            gws.dinv_r[se_start * m + j] = -2.0 * ws.inv_r_diag[j];
        }
    }

    // 4. Derivatives of h_rinv_h, v_vec, c_d, and list parameters whose r_hat changes with y_row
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

    // 5. Exact O(M^2) ssr_perp_total and its analytical gradient d_ssr_perp[0..p_dim]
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

        let ry_slice = stats.r_y.as_slice();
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

    // 6. Single 64-row tiled forward pass computing log-likelihood & exact tangent derivatives
    let y_slice = panel.yields.as_slice();
    let v_vec = &ws.v_vec[..m];
    let mut filt_r = 0.0_f64;
    let mut filt_p = 0.0_f64;
    let mut var_ll_acc = ssr_perp_total;
    let mut alpha_prod = 1.0_f64;

    if !est_l1 && !hetero && p_dim == 5 {
        // Register-resident 5-lane specialization for canonical homoskedastic Vasicek:
        // only u[0] has dv != 0; u[1], u[3] are pure shift params; u[4] only scales R^{-1}.
        let dv0 = &gws.dv[0..m];
        let df0 = gws.d_f[0];
        let df_sq0 = gws.d_f_sq[0];
        let dc0 = gws.d_c[0];
        let dc1 = gws.d_c[1];
        let dq0 = gws.d_q[0];
        let dq2 = gws.d_q[2];
        let dsv0 = gws.d_stat_var[0];
        let dsv2 = gws.d_stat_var[2];
        let dh0 = gws.d_hrinvh[0];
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
        let mut fp2 = 0.0_f64;
        let mut fp4 = 0.0_f64;
        let mut vl0 = gws.d_ssr_perp[0];
        let mut vl1 = gws.d_ssr_perp[1];
        let mut vl2 = gws.d_ssr_perp[2];
        let mut vl3 = gws.d_ssr_perp[3];
        let mut vl4 = gws.d_ssr_perp[4];

        let mut t0 = 0usize;
        while t0 < t_obs {
            let blk = (t_obs - t0).min(64);
            let dr0_blk = &mut gws.d_r_hat_blk[0..blk];
            for (i, dr0_i) in dr0_blk.iter_mut().enumerate().take(blk) {
                let t = t0 + i;
                let y_row = &y_slice[t * m..(t + 1) * m];
                // Single pass over y_row for both r_hat and dr_hat[0]
                let mut r_acc = 0.0_f64;
                let mut dr0_acc = 0.0_f64;
                let mut yc = y_row.chunks_exact(4);
                let mut vc = v_vec.chunks_exact(4);
                let mut dvc = dv0.chunks_exact(4);
                for ((y4, v4), dv4) in (&mut yc).zip(&mut vc).zip(&mut dvc) {
                    r_acc = fmadd(v4[0], y4[0], r_acc);
                    r_acc = fmadd(v4[1], y4[1], r_acc);
                    r_acc = fmadd(v4[2], y4[2], r_acc);
                    r_acc = fmadd(v4[3], y4[3], r_acc);
                    dr0_acc = fmadd(dv4[0], y4[0], dr0_acc);
                    dr0_acc = fmadd(dv4[1], y4[1], dr0_acc);
                    dr0_acc = fmadd(dv4[2], y4[2], dr0_acc);
                    dr0_acc = fmadd(dv4[3], y4[3], dr0_acc);
                }
                for ((&yv, &vv), &dvv) in yc
                    .remainder()
                    .iter()
                    .zip(vc.remainder().iter())
                    .zip(dvc.remainder().iter())
                {
                    r_acc = fmadd(vv, yv, r_acc);
                    dr0_acc = fmadd(dvv, yv, dr0_acc);
                }
                ws.r_hat_block[i] = r_acc - c_d;
                *dr0_i = dr0_acc + neg_dcd0;
            }
            let mut blk_quad = 0.0_f64;
            let (mut bq0, mut bq1, mut bq2, mut bq3, mut bq4) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (i, &dr0_val) in dr0_blk.iter().enumerate().take(blk) {
                let t = t0 + i;
                let r_hat = ws.r_hat_block[i];
                let (r_pred, p_pred) = if t == 0 {
                    (th, stat_var)
                } else {
                    (fmadd(f_mat, filt_r, c_state), fmadd(f_sq, filt_p, q_var))
                };
                let diff = r_hat - r_pred;
                let diff2 = diff * diff;
                let p_h = p_pred * h_rinv_h;
                let alpha = 1.0 + p_h;
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(TermstructError::NumericalInstability(
                        "invalid Sherman-Morrison denominator in Vasicek Kalman filter".into(),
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
                let new_filt_p = p_pred * inv_alpha;
                let new_filt_r = fmadd(k_gain, diff, r_pred);

                let (drp0, dpp0, drp1, drp2, dpp2, drp3, drp4, dpp4) = if t == 0 {
                    (0.0, dsv0, 1.0, 0.0, dsv2, 0.0, 0.0, 0.0)
                } else {
                    (
                        dc0 + df0 * filt_r + f_mat * fr0,
                        df_sq0 * filt_p + f_sq * fp0 + dq0,
                        dc1 + f_mat * fr1,
                        f_mat * fr2,
                        f_sq * fp2 + dq2,
                        f_mat * fr3,
                        f_mat * fr4,
                        f_sq * fp4,
                    )
                };

                // Lane 0 (ln kappa_p)
                let dd0 = dr0_val - drp0;
                let da0 = dpp0 * h_rinv_h + p_pred * dh0;
                bq0 += da0 * inv_alpha + (dh0 * diff2) * inv_alpha + two_h_diff_ia * dd0
                    - hd2_ia2 * da0;
                fr0 = drp0 + ((da0 - k_gain * da0) * inv_alpha) * diff + k_gain * dd0;
                fp0 = (dpp0 - new_filt_p * da0) * inv_alpha;

                // Lane 1 (theta_p): d_alpha == 0, d_filt_p == 0
                let dd1 = neg_dcd1 - drp1;
                bq1 += two_h_diff_ia * dd1;
                fr1 = drp1 + k_gain * dd1;

                // Lane 2 (ln sigma): d_hrinvh == 0 (when l1 == 0)
                let dd2 = neg_dcd2 - drp2;
                let da2 = dpp2 * h_rinv_h;
                bq2 += da2 * inv_alpha + two_h_diff_ia * dd2 - hd2_ia2 * da2;
                fr2 = drp2 + ((da2 - k_gain * da2) * inv_alpha) * diff + k_gain * dd2;
                fp2 = (dpp2 - new_filt_p * da2) * inv_alpha;

                // Lane 3 (lambda): d_alpha == 0, d_filt_p == 0
                let dd3 = neg_dcd3 - drp3;
                bq3 += two_h_diff_ia * dd3;
                fr3 = drp3 + k_gain * dd3;

                // Lane 4 (ln sigma_e): dr_hat == 0
                let dd4 = -drp4;
                let da4 = dpp4 * h_rinv_h + p_pred * dh4;
                bq4 += da4 * inv_alpha + (dh4 * diff2) * inv_alpha + two_h_diff_ia * dd4
                    - hd2_ia2 * da4;
                fr4 = drp4 + ((da4 - k_gain * da4) * inv_alpha) * diff + k_gain * dd4;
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
            // Phase 1: single pass over y_row for r_hat and active d(r_hat)
            for i in 0..blk {
                let t = t0 + i;
                let y_row = &y_slice[t * m..(t + 1) * m];
                ws.r_hat_block[i] = dot_unrolled(v_vec, y_row) - c_d;
                for &q in &gws.active_rhat {
                    gws.d_r_hat_blk[q * 64 + i] =
                        dot_unrolled(&gws.dv[q * m..(q + 1) * m], y_row) - gws.dc_d[q];
                }
            }
            // Phase 2: scalar Kalman update + exact tangent propagation
            let mut blk_quad = 0.0_f64;
            gws.d_blk_quad.fill(0.0);
            for i in 0..blk {
                let t = t0 + i;
                let r_hat = ws.r_hat_block[i];
                let (r_pred, p_pred) = if t == 0 {
                    (th, stat_var)
                } else {
                    (fmadd(f_mat, filt_r, c_state), fmadd(f_sq, filt_p, q_var))
                };
                let diff = r_hat - r_pred;
                let p_h = p_pred * h_rinv_h;
                let alpha = 1.0 + p_h;
                if !alpha.is_finite() || alpha <= 0.0 {
                    return Err(TermstructError::NumericalInstability(
                        "invalid Sherman-Morrison denominator in Vasicek Kalman filter".into(),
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

                let new_filt_p = p_pred * inv_alpha;
                let new_filt_r = fmadd(k_gain, diff, r_pred);

                for q in 0..p_dim {
                    let (dr_pred, dp_pred) = if t == 0 {
                        (if q == 1 { 1.0 } else { 0.0 }, gws.d_stat_var[q])
                    } else {
                        (
                            gws.d_c[q] + gws.d_f[q] * filt_r + f_mat * gws.d_filt_r[q],
                            gws.d_f_sq[q] * filt_p + f_sq * gws.d_filt_p[q] + gws.d_q[q],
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
                    gws.d_filt_r[q] = dr_pred + dk_gain * diff + k_gain * d_diff;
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
            "non-finite Vasicek Kalman log-likelihood".into(),
        ));
    }
    for (q, grad_q) in grad_out.iter_mut().enumerate().take(p_dim) {
        let g = 0.5 * ((t_obs as f64) * gws.d_const[q] + gws.d_var_ll[q]);
        if !g.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite analytical Vasicek gradient".into(),
            ));
        }
        *grad_q = g;
    }
    Ok(nll)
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
            (fmadd(f_mat, filt_r, c_state), fmadd(f_sq, filt_p, q_var))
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
                "invalid Sherman-Morrison denominator in Vasicek Kalman filter".into(),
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

        filt_r = fmadd(p_h * inv_alpha, diff, r_pred);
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
