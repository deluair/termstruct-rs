//! Deepening Pass 3 — Worked PhD Empirical Replication & Monte Carlo Power Study.
//!
//! Run with:
//! ```bash
//! cargo run --release --example phd_replication
//! ```
//!
//! Contents:
//! - Part I: Monte Carlo finite-sample size, power, bias, RMSE, and 95% CI empirical
//!   coverage for ACM (2013) 3-factor ATSM (Homoskedastic & Newey-West HAC-6)
//!   and Vasicek (1977) Kalman-filter MLE (Fisher & Huber-White sandwich SEs).
//! - Part II: Worked empirical policy/research replication on the real monthly NY Fed
//!   ACM zero-coupon yield panel (`benchmarks/data/parity.csv`, 1961-06-30 to
//!   2026-11-30, 786 x 10), comparing ACM-5 (all 4 covariance modes + residual
//!   bootstrap + permutation test), JSZ-3, Vasicek-1, and CIR-1 (unconstrained
//!   and strict Feller-enforced).
//! - Part III: Dynamically generated publication-ready LaTeX tables (`booktabs` /
//!   `threeparttable`).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Instant;

use termstruct_core::io::load_wide_yield_csv;
use termstruct_core::linalg::{normal_inv_cdf, resolve_threads, spectral_radius, WelfordStats};
use termstruct_core::{
    AcmBootstrapConfig, AcmConfig, AcmConvexityMode, AcmCovarianceMode, AcmModel, AcmResult,
    CirKalmanConfig, CirModel, DofCorrection, Frequency, JszConfig, JszModel, Matrix, Result,
    TermstructError, VasicekKalmanConfig, VasicekModel, VasicekParams, Xoshiro256PlusPlus,
    YieldPanel, YieldUnits,
};

// ============================================================================
// Helper Statistics & DGP Simulators
// ============================================================================

fn max_decomp_identity_err(fitted: &Matrix, rf: &Matrix, tp: &Matrix) -> Result<f64> {
    let mut max_err = 0.0_f64;
    for ((&f, &r), &p) in fitted
        .as_slice()
        .iter()
        .zip(rf.as_slice().iter())
        .zip(tp.as_slice().iter())
    {
        let e = (f - (r + p)).abs();
        if e > max_err {
            max_err = e;
        }
    }
    Ok(max_err)
}

fn pearson_corr(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(TermstructError::InvalidInput(
            "pearson_corr requires equal-length slices of length >= 2".into(),
        ));
    }
    let mut sx = WelfordStats::new();
    let mut sy = WelfordStats::new();
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        sx.update(xi);
        sy.update(yi);
    }
    let mx = sx.mean();
    let my = sy.mean();
    let mut num = 0.0_f64;
    let mut dx2 = 0.0_f64;
    let mut dy2 = 0.0_f64;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let dx = xi - mx;
        let dy = yi - my;
        num += dx * dy;
        dx2 += dx * dx;
        dy2 += dy * dy;
    }
    let denom = (dx2 * dy2).sqrt();
    if denom <= 0.0 {
        return Err(TermstructError::NumericalInstability(
            "zero variance in pearson_corr".into(),
        ));
    }
    Ok(num / denom)
}

fn locate_parity_csv() -> Result<PathBuf> {
    let candidates = [
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/parity.csv"),
        PathBuf::from("benchmarks/data/parity.csv"),
    ];
    for c in &candidates {
        if c.exists() {
            return Ok(c.clone());
        }
    }
    Err(TermstructError::InvalidInput(
        "could not locate benchmarks/data/parity.csv".into(),
    ))
}

fn find_date_prefix(dates: &[String], prefix: &str) -> Result<usize> {
    dates
        .iter()
        .position(|d| d.starts_with(prefix))
        .ok_or_else(|| {
            TermstructError::InvalidInput(format!("date prefix '{prefix}' not found in panel"))
        })
}

fn cov_mode_label(mode: AcmCovarianceMode) -> &'static str {
    match mode {
        AcmCovarianceMode::Homoskedastic => "Homoskedastic",
        AcmCovarianceMode::Heteroskedastic => "Heteroskedastic",
        AcmCovarianceMode::NeweyWest { lags: 12 } => "Newey-West HAC(12)",
        AcmCovarianceMode::NeweyWest { .. } => "Newey-West HAC",
        AcmCovarianceMode::Clustered { cluster_size: 12 } => "Clustered (12 mo)",
        AcmCovarianceMode::Clustered { .. } => "Clustered",
    }
}

#[derive(Debug, Clone)]
struct AcmDgp {
    mu: Vec<f64>,
    phi: Matrix,
    chol_sig: Matrix,
    delta_0: f64,
    delta_1: Vec<f64>,
    lambda_0: Vec<f64>,
    lambda_1: Matrix,
    ret_mats: Vec<usize>,
    sigma_e: f64,
    burn_in: usize,
    loadings: termstruct_core::AcmLoadings,
    avg_10y_tp_bps_coeff: Vec<f64>,
    avg_10y_tp_bps_const: f64,
}

impl AcmDgp {
    fn build(lambda_0: Vec<f64>, lambda_1: Matrix) -> Result<Self> {
        let mu = vec![0.0, 0.0, 0.0];
        let phi = Matrix::from_row_major(
            3,
            3,
            vec![
                0.95, 0.015, 0.0, //
                -0.008, 0.90, 0.012, //
                0.0, 0.0, 0.80,
            ],
        )?;
        let rho_p = spectral_radius(&phi)?;
        let phi_q = phi.sub(&lambda_1)?;
        let rho_q = spectral_radius(&phi_q)?;
        if rho_p >= 1.0 || rho_q >= 1.0 {
            return Err(TermstructError::InvalidInput(format!(
                "ACM DGP must be stationary under P and Q (rho_P={rho_p:.4}, rho_Q={rho_q:.4})"
            )));
        }
        let chol_sig = Matrix::from_row_major(
            3,
            3,
            vec![
                0.0030, 0.0, 0.0, //
                -0.0005, 0.0020, 0.0, //
                0.0002, -0.0002, 0.0012,
            ],
        )?;
        let sigma = chol_sig.matmul(&chol_sig.transpose())?;
        let delta_0 = 0.04 / 12.0;
        let delta_1 = vec![0.08, -0.05, 0.02];
        let ret_mats = vec![12, 24, 36, 48, 60, 72, 84, 96, 108, 120];
        let sigma_e = 5e-4;
        let max_mat = 120;
        let loadings = AcmModel::compute_loadings(
            &mu,
            &phi,
            &sigma,
            delta_0,
            &delta_1,
            &lambda_0,
            &lambda_1,
            sigma_e * sigma_e,
            AcmConvexityMode::IncludeReturnErrorVariance,
            max_mat,
        )?;
        let tau_10y = (max_mat as f64) / 12.0;
        let a_diff = loadings.a_rf[max_mat - 1] - loadings.a[max_mat - 1];
        let avg_10y_tp_bps_const = (a_diff / tau_10y) * 1e4;
        let b_row = loadings.b.row(max_mat - 1)?;
        let brf_row = loadings.b_rf.row(max_mat - 1)?;
        let avg_10y_tp_bps_coeff: Vec<f64> = brf_row
            .iter()
            .zip(b_row.iter())
            .map(|(&br, &b)| ((br - b) / tau_10y) * 1e4)
            .collect();

        Ok(Self {
            mu,
            phi,
            chol_sig,
            delta_0,
            delta_1,
            lambda_0,
            lambda_1,
            ret_mats,
            sigma_e,
            burn_in: 200,
            loadings,
            avg_10y_tp_bps_coeff,
            avg_10y_tp_bps_const,
        })
    }

    /// Simulates `(factors, short_rates, excess_returns, true_mean_10y_tp_bps)`.
    fn simulate(
        &self,
        rng: &mut Xoshiro256PlusPlus,
        t_trans: usize,
    ) -> Result<(Matrix, Vec<f64>, Matrix, f64)> {
        let k = 3usize;
        let t_obs = t_trans + 1;
        let mut x_cur = [0.0_f64; 3];
        let mut z = [0.0_f64; 3];
        let mut v = [0.0_f64; 3];
        let mut px = [0.0_f64; 3];

        let total_steps = self.burn_in + t_obs;
        let mut x_data = vec![0.0_f64; t_obs * k];
        let mut short_rates = vec![0.0_f64; t_obs];

        for step in 0..total_steps {
            if step >= self.burn_in {
                let t = step - self.burn_in;
                for j in 0..k {
                    x_data[t * k + j] = x_cur[j];
                }
                short_rates[t] = self.delta_0
                    + self.delta_1[0] * x_cur[0]
                    + self.delta_1[1] * x_cur[1]
                    + self.delta_1[2] * x_cur[2];
            }
            if step + 1 == total_steps {
                break;
            }
            self.phi.matvec_into(&x_cur, &mut px)?;
            for zi in &mut z {
                *zi = rng.next_standard_normal();
            }
            self.chol_sig.matvec_into(&z, &mut v)?;
            for j in 0..k {
                x_cur[j] = self.mu[j] + px[j] + v[j];
            }
        }

        let factors = Matrix::from_row_major(t_obs, k, x_data)?;
        let n_ret = self.ret_mats.len();
        let mut rx_data = vec![0.0_f64; n_ret * t_trans];
        for (i, &n_per) in self.ret_mats.iter().enumerate() {
            let a_n = self.loadings.a[n_per - 1];
            let b_n = self.loadings.b.row_slice(n_per - 1)?;
            let a_nm1 = self.loadings.a[n_per - 2];
            let b_nm1 = self.loadings.b.row_slice(n_per - 2)?;
            for t in 0..t_trans {
                let xt = factors.row_slice(t)?;
                let xtp1 = factors.row_slice(t + 1)?;
                let p_t_n = a_n + b_n[0] * xt[0] + b_n[1] * xt[1] + b_n[2] * xt[2];
                let p_tp1_nm1 =
                    a_nm1 + b_nm1[0] * xtp1[0] + b_nm1[1] * xtp1[1] + b_nm1[2] * xtp1[2];
                let noise = self.sigma_e * rng.next_standard_normal();
                rx_data[i * t_trans + t] = p_tp1_nm1 - p_t_n - short_rates[t] + noise;
            }
        }
        let rx = Matrix::from_row_major(n_ret, t_trans, rx_data)?;

        let mut tp_sum = 0.0_f64;
        for t in 0..t_obs {
            let xt = factors.row_slice(t)?;
            tp_sum += self.avg_10y_tp_bps_const
                + self.avg_10y_tp_bps_coeff[0] * xt[0]
                + self.avg_10y_tp_bps_coeff[1] * xt[1]
                + self.avg_10y_tp_bps_coeff[2] * xt[2];
        }
        let true_mean_10y_tp_bps = tp_sum / (t_obs as f64);

        Ok((factors, short_rates, rx, true_mean_10y_tp_bps))
    }
}

#[derive(Debug, Clone)]
struct AcmMcStats {
    regime: &'static str,
    t_trans: usize,
    n_reps: usize,
    // Rejection rates at 5% significance
    rej_joint_homo: f64,
    rej_l0_homo: f64,
    rej_l1_homo: f64,
    rej_joint_hac: f64,
    rej_l0_hac: f64,
    rej_l1_hac: f64,
    // Estimation bias, RMSE, SE, MC SD, and 95% CI coverage
    l0_0_bias: f64,
    l0_0_rmse: f64,
    l0_0_mc_sd: f64,
    l0_0_mean_se_homo: f64,
    l0_0_cov_homo: f64,
    l0_0_cov_hac: f64,
    l1_00_bias: f64,
    l1_00_rmse: f64,
    l1_00_mc_sd: f64,
    l1_00_mean_se_homo: f64,
    l1_00_cov_homo: f64,
    l1_00_cov_hac: f64,
    l1_11_bias: f64,
    l1_11_rmse: f64,
    l1_11_cov_homo: f64,
    l1_11_cov_hac: f64,
    // Average 10Y term premium bias & RMSE in bps
    tp10_bias_bps: f64,
    tp10_rmse_bps: f64,
    tp10_n_valid: usize,
}

#[derive(Default)]
struct AcmWorkerAccum {
    n_ok: usize,
    rej_joint_homo: usize,
    rej_l0_homo: usize,
    rej_l1_homo: usize,
    rej_joint_hac: usize,
    rej_l0_hac: usize,
    rej_l1_hac: usize,
    l0_0_est: WelfordStats,
    l0_0_err_sq: f64,
    l0_0_se_homo_sum: f64,
    l0_0_cov_homo: usize,
    l0_0_cov_hac: usize,
    l1_00_est: WelfordStats,
    l1_00_err_sq: f64,
    l1_00_se_homo_sum: f64,
    l1_00_cov_homo: usize,
    l1_00_cov_hac: usize,
    l1_11_est: WelfordStats,
    l1_11_err_sq: f64,
    l1_11_cov_homo: usize,
    l1_11_cov_hac: usize,
    tp10_err_sum: f64,
    tp10_err_sq: f64,
    tp10_n_stat: usize,
}

impl AcmWorkerAccum {
    fn merge(&mut self, other: &Self) {
        self.n_ok += other.n_ok;
        self.rej_joint_homo += other.rej_joint_homo;
        self.rej_l0_homo += other.rej_l0_homo;
        self.rej_l1_homo += other.rej_l1_homo;
        self.rej_joint_hac += other.rej_joint_hac;
        self.rej_l0_hac += other.rej_l0_hac;
        self.rej_l1_hac += other.rej_l1_hac;
        self.l0_0_err_sq += other.l0_0_err_sq;
        self.l0_0_se_homo_sum += other.l0_0_se_homo_sum;
        self.l0_0_cov_homo += other.l0_0_cov_homo;
        self.l0_0_cov_hac += other.l0_0_cov_hac;
        self.l1_00_err_sq += other.l1_00_err_sq;
        self.l1_00_se_homo_sum += other.l1_00_se_homo_sum;
        self.l1_00_cov_homo += other.l1_00_cov_homo;
        self.l1_00_cov_hac += other.l1_00_cov_hac;
        self.l1_11_err_sq += other.l1_11_err_sq;
        self.l1_11_cov_homo += other.l1_11_cov_homo;
        self.l1_11_cov_hac += other.l1_11_cov_hac;
        self.tp10_err_sum += other.tp10_err_sum;
        self.tp10_err_sq += other.tp10_err_sq;
        self.tp10_n_stat += other.tp10_n_stat;
    }
}

fn run_acm_mc_cell(
    regime: &'static str,
    dgp: &AcmDgp,
    t_trans: usize,
    n_reps: usize,
    base_seed: u64,
    z_975: f64,
) -> Result<AcmMcStats> {
    let dt = 1.0 / 12.0;
    let dates: Vec<String> = (0..=t_trans).map(|t| format!("T{t:04}")).collect();
    let model_homo = AcmModel::new(AcmConfig {
        n_factors: 3,
        max_maturity_periods: 120,
        dof: DofCorrection::Mle,
        convexity_mode: AcmConvexityMode::IncludeReturnErrorVariance,
        covariance_mode: AcmCovarianceMode::Homoskedastic,
        include_convexity_beta_gradient: true,
        short_rate_use_full_sample: false,
        n_threads: 1,
        pca: termstruct_core::PcaConfig {
            n_factors: 3,
            ..termstruct_core::PcaConfig::default()
        },
    })?;
    let model_hac = AcmModel::new(AcmConfig {
        covariance_mode: AcmCovarianceMode::NeweyWest { lags: 6 },
        ..model_homo.config.clone()
    })?;

    let true_l0_0 = dgp.lambda_0[0];
    let true_l1_00 = dgp.lambda_1.get(0, 0)?;
    let true_l1_11 = dgp.lambda_1.get(1, 1)?;

    let n_workers = resolve_threads(0, n_reps);
    let mut seeds = Vec::with_capacity(n_workers);
    let mut master_rng = Xoshiro256PlusPlus::seed_from_u64(base_seed);
    for _ in 0..n_workers {
        seeds.push(master_rng.clone());
        master_rng.jump();
    }

    let chunk_size = n_reps.div_ceil(n_workers);
    type AcmWorkerOut = (AcmWorkerAccum, Vec<f64>, Vec<f64>, Vec<f64>);
    let mut worker_results: Vec<Result<AcmWorkerOut>> = Vec::with_capacity(n_workers);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_workers);
        for (w, mut rng) in seeds.into_iter().enumerate() {
            let start = w * chunk_size;
            let end = (start + chunk_size).min(n_reps);
            let m_homo = &model_homo;
            let m_hac = &model_hac;
            let dates_ref = &dates;
            handles.push(s.spawn(move || -> Result<AcmWorkerOut> {
                let mut acc = AcmWorkerAccum::default();
                let mut l0_0_vals = Vec::with_capacity(end.saturating_sub(start));
                let mut l1_00_vals = Vec::with_capacity(end.saturating_sub(start));
                let mut l1_11_vals = Vec::with_capacity(end.saturating_sub(start));

                for _ in start..end {
                    let (factors, short_rates, rx, true_tp10_bps) =
                        dgp.simulate(&mut rng, t_trans)?;
                    let fit_homo = m_homo.fit_from_factors(
                        dates_ref,
                        &factors,
                        &short_rates,
                        &rx,
                        &dgp.ret_mats,
                        dt,
                    )?;
                    let fit_hac = m_hac.fit_from_factors(
                        dates_ref,
                        &factors,
                        &short_rates,
                        &rx,
                        &dgp.ret_mats,
                        dt,
                    )?;

                    acc.n_ok += 1;
                    if fit_homo.wald_tests.joint_p_value()? < 0.05 {
                        acc.rej_joint_homo += 1;
                    }
                    if fit_homo.wald_tests.lambda_0_p_value()? < 0.05 {
                        acc.rej_l0_homo += 1;
                    }
                    if fit_homo.wald_tests.lambda_1_p_value()? < 0.05 {
                        acc.rej_l1_homo += 1;
                    }
                    if fit_hac.wald_tests.joint_p_value()? < 0.05 {
                        acc.rej_joint_hac += 1;
                    }
                    if fit_hac.wald_tests.lambda_0_p_value()? < 0.05 {
                        acc.rej_l0_hac += 1;
                    }
                    if fit_hac.wald_tests.lambda_1_p_value()? < 0.05 {
                        acc.rej_l1_hac += 1;
                    }

                    let est_l0_0 = fit_homo.risk_prices.lambda_0[0];
                    let se_l0_0_homo = fit_homo.asymptotic_cov.se_lambda_0[0];
                    let se_l0_0_hac = fit_hac.asymptotic_cov.se_lambda_0[0];
                    let err_l0_0 = est_l0_0 - true_l0_0;
                    acc.l0_0_err_sq += err_l0_0 * err_l0_0;
                    acc.l0_0_se_homo_sum += se_l0_0_homo;
                    if err_l0_0.abs() <= z_975 * se_l0_0_homo {
                        acc.l0_0_cov_homo += 1;
                    }
                    if err_l0_0.abs() <= z_975 * se_l0_0_hac {
                        acc.l0_0_cov_hac += 1;
                    }
                    l0_0_vals.push(est_l0_0);

                    let est_l1_00 = fit_homo.risk_prices.lambda_1.get(0, 0)?;
                    let se_l1_00_homo = fit_homo.asymptotic_cov.se_lambda_1.get(0, 0)?;
                    let se_l1_00_hac = fit_hac.asymptotic_cov.se_lambda_1.get(0, 0)?;
                    let err_l1_00 = est_l1_00 - true_l1_00;
                    acc.l1_00_err_sq += err_l1_00 * err_l1_00;
                    acc.l1_00_se_homo_sum += se_l1_00_homo;
                    if err_l1_00.abs() <= z_975 * se_l1_00_homo {
                        acc.l1_00_cov_homo += 1;
                    }
                    if err_l1_00.abs() <= z_975 * se_l1_00_hac {
                        acc.l1_00_cov_hac += 1;
                    }
                    l1_00_vals.push(est_l1_00);

                    let est_l1_11 = fit_homo.risk_prices.lambda_1.get(1, 1)?;
                    let se_l1_11_homo = fit_homo.asymptotic_cov.se_lambda_1.get(1, 1)?;
                    let se_l1_11_hac = fit_hac.asymptotic_cov.se_lambda_1.get(1, 1)?;
                    let err_l1_11 = est_l1_11 - true_l1_11;
                    acc.l1_11_err_sq += err_l1_11 * err_l1_11;
                    if err_l1_11.abs() <= z_975 * se_l1_11_homo {
                        acc.l1_11_cov_homo += 1;
                    }
                    if err_l1_11.abs() <= z_975 * se_l1_11_hac {
                        acc.l1_11_cov_hac += 1;
                    }
                    l1_11_vals.push(est_l1_11);

                    let mut est_tp10_sum = 0.0_f64;
                    let t_obs = t_trans + 1;
                    for t in 0..t_obs {
                        est_tp10_sum += fit_homo.decomposition.term_premia.get(t, 119)? * 1e4;
                    }
                    let est_tp10_bps = est_tp10_sum / (t_obs as f64);
                    let phi_q_est = fit_homo
                        .var_estimate
                        .phi
                        .sub(&fit_homo.risk_prices.lambda_1)?;
                    let rho_p_est = fit_homo.var_estimate.spectral_radius;
                    let rho_q_est = spectral_radius(&phi_q_est)?;
                    if rho_p_est < 1.0 && rho_q_est < 1.0 && est_tp10_bps.is_finite() {
                        let tp_err = est_tp10_bps - true_tp10_bps;
                        acc.tp10_err_sum += tp_err;
                        acc.tp10_err_sq += tp_err * tp_err;
                        acc.tp10_n_stat += 1;
                    }
                }
                Ok((acc, l0_0_vals, l1_00_vals, l1_11_vals))
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => worker_results.push(res),
                Err(_) => worker_results.push(Err(TermstructError::NumericalInstability(
                    "ACM Monte Carlo worker thread panicked".into(),
                ))),
            }
        }
    });

    let mut total = AcmWorkerAccum::default();
    for res in worker_results {
        let (acc, v0, v1, v2) = res?;
        total.merge(&acc);
        for v in v0 {
            total.l0_0_est.update(v);
        }
        for v in v1 {
            total.l1_00_est.update(v);
        }
        for v in v2 {
            total.l1_11_est.update(v);
        }
    }

    let n = total.n_ok as f64;
    Ok(AcmMcStats {
        regime,
        t_trans,
        n_reps: total.n_ok,
        rej_joint_homo: (total.rej_joint_homo as f64) / n,
        rej_l0_homo: (total.rej_l0_homo as f64) / n,
        rej_l1_homo: (total.rej_l1_homo as f64) / n,
        rej_joint_hac: (total.rej_joint_hac as f64) / n,
        rej_l0_hac: (total.rej_l0_hac as f64) / n,
        rej_l1_hac: (total.rej_l1_hac as f64) / n,
        l0_0_bias: total.l0_0_est.mean() - true_l0_0,
        l0_0_rmse: (total.l0_0_err_sq / n).sqrt(),
        l0_0_mc_sd: total.l0_0_est.variance_unbiased().unwrap_or(0.0).sqrt(),
        l0_0_mean_se_homo: total.l0_0_se_homo_sum / n,
        l0_0_cov_homo: (total.l0_0_cov_homo as f64) / n,
        l0_0_cov_hac: (total.l0_0_cov_hac as f64) / n,
        l1_00_bias: total.l1_00_est.mean() - true_l1_00,
        l1_00_rmse: (total.l1_00_err_sq / n).sqrt(),
        l1_00_mc_sd: total.l1_00_est.variance_unbiased().unwrap_or(0.0).sqrt(),
        l1_00_mean_se_homo: total.l1_00_se_homo_sum / n,
        l1_00_cov_homo: (total.l1_00_cov_homo as f64) / n,
        l1_00_cov_hac: (total.l1_00_cov_hac as f64) / n,
        l1_11_bias: total.l1_11_est.mean() - true_l1_11,
        l1_11_rmse: (total.l1_11_err_sq / n).sqrt(),
        l1_11_cov_homo: (total.l1_11_cov_homo as f64) / n,
        l1_11_cov_hac: (total.l1_11_cov_hac as f64) / n,
        tp10_bias_bps: if total.tp10_n_stat > 0 {
            total.tp10_err_sum / (total.tp10_n_stat as f64)
        } else {
            f64::NAN
        },
        tp10_rmse_bps: if total.tp10_n_stat > 0 {
            (total.tp10_err_sq / (total.tp10_n_stat as f64)).sqrt()
        } else {
            f64::NAN
        },
        tp10_n_valid: total.tp10_n_stat,
    })
}

#[derive(Debug, Clone)]
struct VasicekParamMcSummary {
    name: &'static str,
    true_val: f64,
    bias: f64,
    rmse: f64,
    fisher_cov: f64,
    sandwich_cov: f64,
}

#[derive(Debug, Clone)]
struct VasicekMcCell {
    t_obs: usize,
    n_ok: usize,
    n_attempted: usize,
    params: [VasicekParamMcSummary; 4],
}

fn simulate_vasicek_panel(
    rng: &mut Xoshiro256PlusPlus,
    params: &VasicekParams,
    t_obs: usize,
    maturities: &[f64],
    sigma_e: f64,
) -> Result<YieldPanel> {
    let dt = 1.0 / 12.0;
    let f = (-params.kappa_p * dt).exp();
    let c = params.theta_p * (1.0 - f);
    let stat_var = (params.sigma * params.sigma) / (2.0 * params.kappa_p);
    let q_std = (stat_var * (1.0 - f * f)).sqrt();
    let stat_std = stat_var.sqrt();

    let mut d = Vec::with_capacity(maturities.len());
    let mut h = Vec::with_capacity(maturities.len());
    for &tau in maturities {
        let bp = VasicekModel::bond_pricing(params, tau)?;
        d.push(bp.yield_intercept);
        h.push(bp.yield_loading);
    }

    let mut r = params.theta_p + stat_std * rng.next_standard_normal();
    let m = maturities.len();
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("T{t:04}"));
        for j in 0..m {
            y_data.push(d[j] + h[j] * r + sigma_e * rng.next_standard_normal());
        }
        r = c + f * r + q_std * rng.next_standard_normal();
    }
    let yields = Matrix::from_row_major(t_obs, m, y_data)?;
    YieldPanel::new(dates, maturities.to_vec(), yields, Frequency::Monthly)
}

fn run_vasicek_mc_cell(
    true_params: &VasicekParams,
    t_obs: usize,
    n_reps: usize,
    base_seed: u64,
    z_975: f64,
) -> Result<VasicekMcCell> {
    let maturities = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0];
    let sigma_e = 5e-4;
    let true_vec = [
        true_params.kappa_p,
        true_params.theta_p,
        true_params.sigma,
        true_params.lambda,
    ];
    let names = ["kappa_p", "theta_p", "sigma", "lambda"];

    let cfg = VasicekKalmanConfig {
        heteroskedastic_measurement_error: false,
        estimate_lambda_1: false,
        initial_params: Some(true_params.clone()),
        compute_standard_errors: true,
        n_threads: 1,
        ..VasicekKalmanConfig::default()
    };
    let model = VasicekModel::new(cfg);

    let n_workers = resolve_threads(0, n_reps);
    let mut seeds = Vec::with_capacity(n_workers);
    let mut master_rng = Xoshiro256PlusPlus::seed_from_u64(base_seed);
    for _ in 0..n_workers {
        seeds.push(master_rng.clone());
        master_rng.jump();
    }

    let chunk_size = n_reps.div_ceil(n_workers);
    type WorkerOut = (usize, [f64; 4], [f64; 4], [usize; 4], [usize; 4]);
    let mut outputs: Vec<Result<WorkerOut>> = Vec::with_capacity(n_workers);

    thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_workers);
        for (w, mut rng) in seeds.into_iter().enumerate() {
            let start = w * chunk_size;
            let end = (start + chunk_size).min(n_reps);
            let m_ref = &model;
            handles.push(s.spawn(move || -> Result<WorkerOut> {
                let mut ok = 0usize;
                let mut err_sum = [0.0_f64; 4];
                let mut err_sq = [0.0_f64; 4];
                let mut f_cov = [0usize; 4];
                let mut s_cov = [0usize; 4];
                for _ in start..end {
                    let panel =
                        simulate_vasicek_panel(&mut rng, true_params, t_obs, &maturities, sigma_e)?;
                    if let Ok(res) = m_ref.fit_panel(&panel) {
                        if let (Some(f_se), Some(s_se)) = (
                            res.standard_errors.as_ref(),
                            res.sandwich_standard_errors.as_ref(),
                        ) {
                            let est = [
                                res.params.kappa_p,
                                res.params.theta_p,
                                res.params.sigma,
                                res.params.lambda,
                            ];
                            let finite_ok = (0..4).all(|i| {
                                est[i].is_finite()
                                    && f_se[i].is_finite()
                                    && f_se[i] > 0.0
                                    && s_se[i].is_finite()
                                    && s_se[i] > 0.0
                            });
                            if finite_ok {
                                ok += 1;
                                for i in 0..4 {
                                    let e = est[i] - true_vec[i];
                                    err_sum[i] += e;
                                    err_sq[i] += e * e;
                                    if e.abs() <= z_975 * f_se[i] {
                                        f_cov[i] += 1;
                                    }
                                    if e.abs() <= z_975 * s_se[i] {
                                        s_cov[i] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                Ok((ok, err_sum, err_sq, f_cov, s_cov))
            }));
        }
        for h in handles {
            match h.join() {
                Ok(r) => outputs.push(r),
                Err(_) => outputs.push(Err(TermstructError::NumericalInstability(
                    "Vasicek Monte Carlo worker thread panicked".into(),
                ))),
            }
        }
    });

    let mut total_ok = 0usize;
    let mut err_sum = [0.0_f64; 4];
    let mut err_sq = [0.0_f64; 4];
    let mut f_cov = [0usize; 4];
    let mut s_cov = [0usize; 4];
    for r in outputs {
        let (ok, es, esq, fc, sc) = r?;
        total_ok += ok;
        for i in 0..4 {
            err_sum[i] += es[i];
            err_sq[i] += esq[i];
            f_cov[i] += fc[i];
            s_cov[i] += sc[i];
        }
    }
    if total_ok == 0 {
        return Err(TermstructError::NumericalInstability(format!(
            "no valid Vasicek MC replications at T={t_obs}"
        )));
    }
    let nf = total_ok as f64;
    let params = [0, 1, 2, 3].map(|i| VasicekParamMcSummary {
        name: names[i],
        true_val: true_vec[i],
        bias: err_sum[i] / nf,
        rmse: (err_sq[i] / nf).sqrt(),
        fisher_cov: (f_cov[i] as f64) / nf,
        sandwich_cov: (s_cov[i] as f64) / nf,
    });

    Ok(VasicekMcCell {
        t_obs,
        n_ok: total_ok,
        n_attempted: n_reps,
        params,
    })
}

/// Reconstructs exact Step-2 `(factors, short_rates, rx)` inputs from a fitted `AcmResult`
/// so `AcmModel::permutation_test` runs on the exact same sample matrices as `fit_panel`.
fn reconstruct_acm_step2_inputs(fitted: &AcmResult) -> Result<(Matrix, Vec<f64>, Matrix)> {
    let pca = fitted.pca.as_ref().ok_or_else(|| {
        TermstructError::InvalidInput("reconstruct_acm_step2_inputs requires PCA factors".into())
    })?;
    let factors = pca.factors.clone();
    let t_obs = factors.rows();
    let t_trans = t_obs - 1;
    let k = factors.cols();

    let mut short_rates = vec![0.0_f64; t_obs];
    let delta_0 = fitted.var_estimate.delta_0;
    let delta_1 = &fitted.var_estimate.delta_1;
    for (t, sr) in short_rates.iter_mut().enumerate().take(t_obs) {
        let xt = factors.row_slice(t)?;
        let mut s = delta_0;
        for j in 0..k {
            s += delta_1[j] * xt[j];
        }
        *sr = s;
    }

    let er = &fitted.excess_return_estimate;
    let n_ret = er.return_maturities_periods.len();
    let v_hat = &fitted.var_estimate.residuals; // K x T
    let beta = &er.beta; // K x N
    let c_mat = &er.slope_c; // N x K
    let e_hat = &er.residuals; // N x T
    let mut rx_data = vec![0.0_f64; n_ret * t_trans];
    for i in 0..n_ret {
        let ai = er.intercept_a[i];
        let c_row = c_mat.row_slice(i)?;
        for t in 0..t_trans {
            let xt = factors.row_slice(t)?;
            let mut val = ai + e_hat.get(i, t)?;
            for j in 0..k {
                val += beta.get(j, i)? * v_hat.get(j, t)?;
                val += c_row[j] * xt[j];
            }
            rx_data[i * t_trans + t] = val;
        }
    }
    let rx = Matrix::from_row_major(n_ret, t_trans, rx_data)?;
    Ok((factors, short_rates, rx))
}

// ============================================================================
// Main Entry Point
// ============================================================================

fn run() -> Result<()> {
    let t_total = Instant::now();
    let z_975 = normal_inv_cdf(0.975)?;

    println!("================================================================================");
    println!(" termstruct-rs — Deepening Pass 3: PhD Replication & Monte Carlo Power Study");
    println!("================================================================================");
    println!("  Threads available: {}", resolve_threads(0, 1024));
    println!("  Critical z_0.975 : {z_975:.6}");
    println!();

    // ------------------------------------------------------------------------
    // Part I-A: ACM (2013) 3-Factor Monte Carlo Size, Power & Coverage
    // ------------------------------------------------------------------------
    let t_mc_acm = Instant::now();
    let sample_sizes = [120usize, 240, 480, 960];
    let n_reps_acm = 400usize;

    let dgp_null = AcmDgp::build(vec![0.0, 0.0, 0.0], Matrix::zeros(3, 3)?)?;
    let dgp_alt = AcmDgp::build(
        vec![-0.0006, 0.0003, -0.0001],
        Matrix::from_row_major(
            3,
            3,
            vec![
                -0.025, 0.010, 0.0, //
                -0.005, -0.030, 0.008, //
                0.0, 0.0, -0.020,
            ],
        )?,
    )?;

    let mut acm_mc_rows = Vec::with_capacity(sample_sizes.len() * 2);
    for (idx, &t_trans) in sample_sizes.iter().enumerate() {
        let seed = 2026_1229_0000 + (idx as u64) * 1000;
        acm_mc_rows.push(run_acm_mc_cell(
            "Null (H0)",
            &dgp_null,
            t_trans,
            n_reps_acm,
            seed,
            z_975,
        )?);
    }
    for (idx, &t_trans) in sample_sizes.iter().enumerate() {
        let seed = 2026_1229_5000 + (idx as u64) * 1000;
        acm_mc_rows.push(run_acm_mc_cell(
            "Alt (H1)", &dgp_alt, t_trans, n_reps_acm, seed, z_975,
        )?);
    }
    let acm_mc_elapsed = t_mc_acm.elapsed().as_secs_f64();

    println!(
        "[Part I-A] ACM (2013) 3-Factor Monte Carlo Study (R={n_reps_acm} reps/cell, {:.2}s)",
        acm_mc_elapsed
    );
    println!(
        "  DGP Phi rho_P={:.4} | Alt Phi_Q rho_Q={:.4} | sigma_e=5.0 bps | burn-in=200",
        spectral_radius(&dgp_null.phi)?,
        spectral_radius(&dgp_alt.phi.sub(&dgp_alt.lambda_1)?)?
    );
    println!(
        "  {:<10} {:>5} | {:>6} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>9} {:>9} {:>6} {:>6} | {:>8} {:>8} {:>5}",
        "Regime",
        "T",
        "W_all",
        "W_l0",
        "W_l1",
        "HACall",
        "HACl0",
        "HACl1",
        "l0[0]Bias",
        "l0[0]RMSE",
        "CovHom",
        "CovHAC",
        "TPBiasbp",
        "TPRMSEbp",
        "nStat"
    );
    for r in &acm_mc_rows {
        println!(
            "  {:<10} {:>5} | {:>5.1}% {:>5.1}% {:>5.1}% | {:>5.1}% {:>5.1}% {:>5.1}% | {:>+9.6} {:>9.6} {:>5.1}% {:>5.1}% | {:>+8.2} {:>8.2} {:>5}",
            r.regime,
            r.t_trans,
            r.rej_joint_homo * 100.0,
            r.rej_l0_homo * 100.0,
            r.rej_l1_homo * 100.0,
            r.rej_joint_hac * 100.0,
            r.rej_l0_hac * 100.0,
            r.rej_l1_hac * 100.0,
            r.l0_0_bias,
            r.l0_0_rmse,
            r.l0_0_cov_homo * 100.0,
            r.l0_0_cov_hac * 100.0,
            r.tp10_bias_bps,
            r.tp10_rmse_bps,
            r.tp10_n_valid
        );
    }
    println!();
    println!("  Detailed Lambda_1[0,0] & Lambda_1[1,1] Finite-Sample Calibration:");
    println!(
        "  {:<10} {:>5} {:>4} | {:>9} {:>9} | {:>9} {:>9} {:>8} {:>8} {:>6} {:>6} | {:>9} {:>9} {:>6} {:>6}",
        "Regime",
        "T",
        "R",
        "l0[0]SD",
        "l0[0]SE",
        "l1[00]B",
        "l1[00]RMS",
        "l1[00]SD",
        "l1[00]SE",
        "CovH",
        "CovNW",
        "l1[11]B",
        "l1[11]RMS",
        "Cov1H",
        "Cov1NW"
    );
    for r in &acm_mc_rows {
        println!(
            "  {:<10} {:>5} {:>4} | {:>9.6} {:>9.6} | {:>+9.5} {:>9.5} {:>8.5} {:>8.5} {:>5.1}% {:>5.1}% | {:>+9.5} {:>9.5} {:>5.1}% {:>5.1}%",
            r.regime,
            r.t_trans,
            r.n_reps,
            r.l0_0_mc_sd,
            r.l0_0_mean_se_homo,
            r.l1_00_bias,
            r.l1_00_rmse,
            r.l1_00_mc_sd,
            r.l1_00_mean_se_homo,
            r.l1_00_cov_homo * 100.0,
            r.l1_00_cov_hac * 100.0,
            r.l1_11_bias,
            r.l1_11_rmse,
            r.l1_11_cov_homo * 100.0,
            r.l1_11_cov_hac * 100.0
        );
    }
    println!();

    // ------------------------------------------------------------------------
    // Part I-B: Vasicek (1977) Kalman Filter MLE Monte Carlo Bias & Coverage
    // ------------------------------------------------------------------------
    let t_mc_vas = Instant::now();
    let vas_true = VasicekParams {
        kappa_p: 0.15,
        theta_p: 0.045,
        sigma: 0.015,
        lambda: -0.25,
        lambda_1: 0.0,
    };
    let vas_sizes = [120usize, 360];
    let n_reps_vas = 40usize;
    let mut vas_mc_cells = Vec::with_capacity(vas_sizes.len());
    for (idx, &t_obs) in vas_sizes.iter().enumerate() {
        vas_mc_cells.push(run_vasicek_mc_cell(
            &vas_true,
            t_obs,
            n_reps_vas,
            2026_1229_9000 + (idx as u64) * 500,
            z_975,
        )?);
    }
    let vas_mc_elapsed = t_mc_vas.elapsed().as_secs_f64();

    println!(
        "[Part I-B] Vasicek (1977) Kalman MLE Monte Carlo Study (R={n_reps_vas} reps/cell, {:.2}s)",
        vas_mc_elapsed
    );
    println!(
        "  {:<5} {:>6} {:<8} {:>9} {:>10} {:>10} {:>9} {:>9}",
        "T", "Valid", "Param", "True", "Bias", "RMSE", "FishCov", "SandCov"
    );
    for cell in &vas_mc_cells {
        for p in &cell.params {
            println!(
                "  {:<5} {:>3}/{:<2} {:<8} {:>9.4} {:>+10.5} {:>10.5} {:>8.1}% {:>8.1}%",
                cell.t_obs,
                cell.n_ok,
                cell.n_attempted,
                p.name,
                p.true_val,
                p.bias,
                p.rmse,
                p.fisher_cov * 100.0,
                p.sandwich_cov * 100.0
            );
        }
    }
    println!();

    // ------------------------------------------------------------------------
    // Part II: Worked Empirical Replication on Real NY Fed ACM Monthly Panel
    // ------------------------------------------------------------------------
    let t_emp = Instant::now();
    let csv_path = locate_parity_csv()?;
    let panel = load_wide_yield_csv(&csv_path, Frequency::Monthly, YieldUnits::DecimalAnnualized)?;
    let t_obs = panel.n_obs();
    let m_obs = panel.n_maturities();

    println!(
        "[Part II] Real Empirical Replication — NY Fed ACM Zero-Coupon Panel ({} x {})",
        t_obs, m_obs
    );
    println!(
        "  Source: {} | Span: {} to {}",
        csv_path.display(),
        panel.dates[0],
        panel.dates[t_obs - 1]
    );

    // 1. ACM (K=5) under all 4 covariance modes
    let cov_modes = [
        AcmCovarianceMode::Homoskedastic,
        AcmCovarianceMode::Heteroskedastic,
        AcmCovarianceMode::NeweyWest { lags: 12 },
        AcmCovarianceMode::Clustered { cluster_size: 12 },
    ];
    let mut acm_fits: Vec<AcmResult> = Vec::with_capacity(cov_modes.len());
    for &mode in &cov_modes {
        let model = AcmModel::new(AcmConfig {
            covariance_mode: mode,
            ..AcmConfig::default()
        })?;
        acm_fits.push(model.fit_panel(&panel)?);
    }
    let acm_homo = &acm_fits[0];
    let acm_id_err = max_decomp_identity_err(
        &acm_homo.decomposition.fitted_yields,
        &acm_homo.decomposition.risk_neutral_yields,
        &acm_homo.decomposition.term_premia,
    )?;

    // Residual bootstrap (200 parallel draws)
    let acm_model = AcmModel::new(AcmConfig::default())?;
    let boot = acm_model.bootstrap_panel(
        &panel,
        acm_homo,
        &AcmBootstrapConfig {
            n_replications: 200,
            confidence_level: 0.95,
            seed: 2026_1229,
            n_threads: 0,
        },
    )?;

    // Exact reconstruction check + parallel permutation test (H_0: lambda_1 = 0)
    let (factors_rec, sr_rec, rx_rec) = reconstruct_acm_step2_inputs(acm_homo)?;
    let acm_recheck = acm_model.fit_from_factors(
        &panel.dates,
        &factors_rec,
        &sr_rec,
        &rx_rec,
        &acm_homo.excess_return_estimate.return_maturities_periods,
        1.0 / 12.0,
    )?;
    let rec_diff = acm_recheck
        .risk_prices
        .lambda_stacked
        .sub(&acm_homo.risk_prices.lambda_stacked)?
        .max_abs();
    let perm = acm_model.permutation_test(acm_homo, &factors_rec, &rx_rec, 200, 2026_1229)?;

    // 2. JSZ (K=3) canonical MLE
    let jsz_fit = JszModel::new(JszConfig::default())?.fit_panel(&panel)?;
    let jsz_id_err = max_decomp_identity_err(
        &jsz_fit.decomposition.fitted_yields,
        &jsz_fit.decomposition.risk_neutral_yields,
        &jsz_fit.decomposition.term_premia,
    )?;

    // 3. Vasicek (1977) Kalman MLE
    let vas_fit = VasicekModel::new(VasicekKalmanConfig::default()).fit_panel(&panel)?;

    // 4. CIR (1985) Duan-Simonato QML Kalman MLE (unconstrained + Feller-enforced)
    let cir_fit = CirModel::new(CirKalmanConfig::default())?.fit_panel(&panel)?;
    let cir_feller_fit = CirModel::new(CirKalmanConfig {
        enforce_feller: true,
        ..CirKalmanConfig::default()
    })?
    .fit_panel(&panel)?;

    let acm_tp10: Vec<f64> = (0..t_obs)
        .map(|t| Ok(acm_homo.decomposition.term_premia.get(t, 119)? * 100.0))
        .collect::<Result<Vec<_>>>()?;
    let jsz_tp10: Vec<f64> = (0..t_obs)
        .map(|t| Ok(jsz_fit.decomposition.term_premia.get(t, 119)? * 100.0))
        .collect::<Result<Vec<_>>>()?;
    let tp_corr = pearson_corr(&acm_tp10, &jsz_tp10)?;

    let emp_elapsed = t_emp.elapsed().as_secs_f64();
    println!("  Empirical estimation elapsed: {emp_elapsed:.2}s");
    println!(
        "  ACM-5 identity err: {acm_id_err:.3e} | JSZ-3 identity err: {jsz_id_err:.3e} | Step-2 rec diff: {rec_diff:.3e}"
    );
    println!("  ACM-5 vs JSZ-3 10Y TP Pearson correlation (n={t_obs}): {tp_corr:.4}");
    println!(
        "  ACM-5 permutation test (H0: lambda_1=0, B={}): W_obs={:.2}, p_perm={:.4}",
        perm.n_permutations, perm.observed_stat, perm.p_value
    );
    println!(
        "  ACM-5 bootstrap (B_valid={}/200): SE(lam0[0])={:.6}, last 10Y TP 95% CI=[{:+.3}%, {:+.3}%]",
        boot.n_valid,
        boot.se_lambda_0[0],
        boot.max_maturity_tp_ci_low[t_obs - 1] * 100.0,
        boot.max_maturity_tp_ci_high[t_obs - 1] * 100.0
    );
    println!();

    println!("  Cross-Model Summary (1961-06-30 to 2026-11-30):");
    println!(
        "  - ACM-5  : RMSE={:.2} bps | rho(Phi)={:.5} | Wald(Lam=0)={:.2} (p={:.2e}) | last 10Y={:.3}% (RF={:.3}%, TP={:+.3}%)",
        acm_homo.yield_rmse * 1e4,
        acm_homo.var_estimate.spectral_radius,
        acm_homo.wald_tests.joint_stat,
        acm_homo.wald_tests.joint_p_value()?,
        acm_homo.decomposition.fitted_yields.get(t_obs - 1, 119)? * 100.0,
        acm_homo.decomposition.risk_neutral_yields.get(t_obs - 1, 119)? * 100.0,
        acm_homo.decomposition.term_premia.get(t_obs - 1, 119)? * 100.0,
    );
    println!(
        "  - JSZ-3  : RMSE={:.2} bps | LogLik={:.2} (L_P={:.2}, L_Q={:.2}) | lam^Q={:?} | last 10Y TP={:+.3}%",
        jsz_fit.yield_rmse * 1e4,
        jsz_fit.likelihood.total_log_lik,
        jsz_fit.likelihood.log_lik_p,
        jsz_fit.likelihood.log_lik_q,
        jsz_fit
            .canonical
            .lambda_q
            .iter()
            .map(|v| (v * 1e6).round() / 1e6)
            .collect::<Vec<_>>(),
        jsz_fit.decomposition.term_premia.get(t_obs - 1, 119)? * 100.0,
    );
    println!(
        "  - Vas-1  : RMSE={:.2} bps | LogLik={:.2} | kappa_P={:.6}, theta_P={:.3}%, sigma={:.3}%, lambda={:.6}",
        vas_fit.yield_rmse * 1e4,
        vas_fit.kalman.log_lik,
        vas_fit.params.kappa_p,
        vas_fit.params.theta_p * 100.0,
        vas_fit.params.sigma * 100.0,
        vas_fit.params.lambda,
    );
    println!(
        "  - CIR-1  : RMSE={:.2} bps | LogLik={:.2} | kappa_P={:.6}, theta_P={:.3}%, sigma={:.3}%, lambda={:.6} | Feller={:.4} | trunc={}",
        cir_fit.yield_rmse * 1e4,
        cir_fit.kalman.log_lik,
        cir_fit.params.kappa_p,
        cir_fit.params.theta_p * 100.0,
        cir_fit.params.sigma * 100.0,
        cir_fit.params.lambda,
        cir_fit.feller_ratio,
        cir_fit.kalman.truncation_count,
    );
    println!(
        "  - CIR-1F : RMSE={:.2} bps | LogLik={:.2} | kappa_P={:.6}, theta_P={:.3}%, sigma={:.3}%, lambda={:.6} | Feller={:.4} | trunc={}",
        cir_feller_fit.yield_rmse * 1e4,
        cir_feller_fit.kalman.log_lik,
        cir_feller_fit.params.kappa_p,
        cir_feller_fit.params.theta_p * 100.0,
        cir_feller_fit.params.sigma * 100.0,
        cir_feller_fit.params.lambda,
        cir_feller_fit.feller_ratio,
        cir_feller_fit.kalman.truncation_count,
    );
    println!();

    // ACM Covariance Mode Robustness Table
    println!("  ACM-5 Risk-Price Inference Robustness Across Covariance Estimators:");
    println!(
        "  {:<20} | {:>9} {:>9} {:>9} | {:>10} {:>10} {:>10}",
        "Covariance Mode", "SE(l0[0])", "SE(l0[1])", "SE(l1[00])", "W(Lam=0)", "W(l0=0)", "W(l1=0)"
    );
    for (mode, fit) in cov_modes.iter().zip(acm_fits.iter()) {
        println!(
            "  {:<20} | {:>9.6} {:>9.6} {:>9.5} | {:>10.2} {:>10.2} {:>10.2}",
            cov_mode_label(*mode),
            fit.asymptotic_cov.se_lambda_0[0],
            fit.asymptotic_cov.se_lambda_0[1],
            fit.asymptotic_cov.se_lambda_1.get(0, 0)?,
            fit.wald_tests.joint_stat,
            fit.wald_tests.lambda_0_stat,
            fit.wald_tests.lambda_1_stat,
        );
    }
    println!(
        "  {:<20} | {:>9.6} {:>9.6} {:>9.5} | {:>10} {:>10} {:>10}",
        "Bootstrap (B=200)",
        boot.se_lambda_0[0],
        boot.se_lambda_0[1],
        boot.se_lambda_1.get(0, 0)?,
        "---",
        "---",
        "---",
    );
    println!();

    // Landmark Policy Regime Table
    let landmarks = [
        ("1981-09", "Volcker peak tightening"),
        ("1984-05", "Disinflation term-premium peak"),
        ("2005-06", "Greenspan conundrum"),
        ("2012-07", "QE2 / Operation Twist trough"),
        ("2020-07", "COVID-19 ZLB trough"),
        ("2023-10", "Post-inflation bear steepening"),
        ("2026-11", "Latest sample observation"),
    ];

    let mut regime_rows = Vec::with_capacity(landmarks.len());
    println!("  Landmark U.S. Monetary Policy Regimes — 10-Year Yield Decomposition (% p.a.):");
    println!(
        "  {:<10} {:<30} | {:>6} {:>6} {:>6} {:>6} {:>7} {:>17} {:>7}",
        "Date", "Regime", "Fit", "RF", "EH", "Conv", "ACM TP", "ACM 95% Boot CI", "JSZ TP"
    );
    for &(prefix, label) in &landmarks {
        let idx = find_date_prefix(&panel.dates, prefix)?;
        let date = panel.dates[idx].clone();
        let fit_y = acm_homo.decomposition.fitted_yields.get(idx, 119)? * 100.0;
        let rf_y = acm_homo.decomposition.risk_neutral_yields.get(idx, 119)? * 100.0;
        let eh_y = match acm_homo.decomposition.pure_expectations_yields.as_ref() {
            Some(eh) => eh.get(idx, 119)? * 100.0,
            None => rf_y,
        };
        let conv = rf_y - eh_y;
        let acm_tp = acm_homo.decomposition.term_premia.get(idx, 119)? * 100.0;
        let ci_lo = boot.max_maturity_tp_ci_low[idx] * 100.0;
        let ci_hi = boot.max_maturity_tp_ci_high[idx] * 100.0;
        let jsz_tp = jsz_fit.decomposition.term_premia.get(idx, 119)? * 100.0;
        println!(
            "  {:<10} {:<30} | {:>6.3} {:>6.3} {:>6.3} {:>+6.3} {:>+7.3} [{:>+6.3}, {:>+6.3}] {:>+7.3}",
            date, label, fit_y, rf_y, eh_y, conv, acm_tp, ci_lo, ci_hi, jsz_tp
        );
        regime_rows.push((
            date, label, fit_y, rf_y, eh_y, conv, acm_tp, ci_lo, ci_hi, jsz_tp,
        ));
    }
    println!();

    // ------------------------------------------------------------------------
    // Part III: Publication-Ready LaTeX Tables
    // ------------------------------------------------------------------------
    println!("================================================================================");
    println!(" [Part III] Publication-Ready LaTeX Tables (booktabs / threeparttable)");
    println!("================================================================================");
    println!();

    // Table 1: Monte Carlo Finite-Sample Size, Power, Bias, RMSE & Coverage
    println!("% Table 1: ACM (2013) 3-Factor Monte Carlo Finite-Sample Study");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{ACM (2013) 3-Factor Monte Carlo Finite-Sample Size, Power, and Coverage ($R={n_reps_acm}$ replications/cell)}}");
    println!("\\label{{tab:acm_mc}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lrrrrrrrrrr}}");
    println!("\\toprule");
    println!("Regime & $T$ & $W_\\Lambda$ & $W_{{\\lambda_0}}$ & $W_{{\\lambda_1}}$ & $W_\\Lambda^{{\\text{{HAC}}}}$ & Bias($\\lambda_{{0,1}}$) & RMSE($\\lambda_{{0,1}}$) & Cov$_{{95}}^{{\\text{{Hom}}}}$ & Cov$_{{95}}^{{\\text{{HAC}}}}$ & RMSE($\\overline{{\\text{{TP}}}}_{{10}}$) \\\\");
    println!("\\midrule");
    for r in &acm_mc_rows {
        let reg_tex = if r.regime.starts_with("Null") {
            "Null ($H_0$)"
        } else {
            "Alt ($H_1$)"
        };
        println!(
            "{} & {} & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:.1}\\% & {:+.5} & {:.5} & {:.1}\\% & {:.1}\\% & {:.2} \\\\",
            reg_tex,
            r.t_trans,
            r.rej_joint_homo * 100.0,
            r.rej_l0_homo * 100.0,
            r.rej_l1_homo * 100.0,
            r.rej_joint_hac * 100.0,
            r.l0_0_bias,
            r.l0_0_rmse,
            r.l0_0_cov_homo * 100.0,
            r.l0_0_cov_hac * 100.0,
            r.tp10_rmse_bps,
        );
    }
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}\\footnotesize");
    println!("\\item Notes: Rejection rates are evaluated at the nominal 5\\% significance level ($W_\\Lambda \\sim \\chi^2_{{12}}$, $W_{{\\lambda_0}} \\sim \\chi^2_3$, $W_{{\\lambda_1}} \\sim \\chi^2_9$). HAC denotes Bartlett-kernel Newey--West with 6 lags. $\\overline{{\\text{{TP}}}}_{{10}}$ RMSE (bps) conditions on jointly stationary $\\rho(\\hat{{\\Phi}}) < 1$ and $\\rho(\\hat{{\\Phi}}^{{\\mathbb{{Q}}}}) < 1$ draws (eliminating explosive finite-sample 120-step recursion outliers). Burn-in is 200 months; return-error SD is $\\sigma_e = 5$ bps.");
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!();

    // Table 2: Cross-Model Empirical Fit & Diagnostics (1961-2026)
    let vas_f_se = vas_fit.standard_errors.as_deref().unwrap_or(&[]);
    let vas_s_se = vas_fit.sandwich_standard_errors.as_deref().unwrap_or(&[]);
    let cir_s_se = cir_fit.sandwich_standard_errors.as_deref().unwrap_or(&[]);
    println!("% Table 2: Cross-Model Empirical Fit on NY Fed Monthly Zero-Coupon Panel");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{Affine Term Structure Model Comparison on U.S. Treasury Yields (1961--2026, $T_{{\\text{{obs}}}}={t_obs}$, $M={m_obs}$)}}");
    println!("\\label{{tab:empirical_models}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{lrrrrrr}}");
    println!("\\toprule");
    println!("Model & $K$ & RMSE (bps) & Log-Lik & Key Persistence & Key Risk / Fit Metric & Last 10Y TP (\\%) \\\\");
    println!("\\midrule");
    println!(
        "ACM (2013) & 5 & {:.2} & --- & $\\rho(\\hat{{\\Phi}})={:.4}$ & $W_\\Lambda={:.2}$ ($p_{{\\text{{perm}}}}={:.4}$) & {:+.3} \\\\",
        acm_homo.yield_rmse * 1e4,
        acm_homo.var_estimate.spectral_radius,
        acm_homo.wald_tests.joint_stat,
        perm.p_value,
        acm_homo.decomposition.term_premia.get(t_obs - 1, 119)? * 100.0,
    );
    println!(
        "JSZ (2011) & 3 & {:.2} & {:.2} & $\\lambda_1^{{\\mathbb{{Q}}}}={:.4}$ & $\\mathcal{{L}}_{{\\mathbb{{P}}}}={:.1}$, $\\mathcal{{L}}_{{\\mathbb{{Q}}}}={:.1}$ & {:+.3} \\\\",
        jsz_fit.yield_rmse * 1e4,
        jsz_fit.likelihood.total_log_lik,
        jsz_fit.canonical.lambda_q[0],
        jsz_fit.likelihood.log_lik_p,
        jsz_fit.likelihood.log_lik_q,
        jsz_fit.decomposition.term_premia.get(t_obs - 1, 119)? * 100.0,
    );
    println!(
        "Vasicek (1977) & 1 & {:.2} & {:.2} & $\\hat{{\\kappa}}^{{\\mathbb{{P}}}}={:.4}$ ({:.4}) & $\\hat{{\\lambda}}={:.4}$ ({:.4}) & {:+.3} \\\\",
        vas_fit.yield_rmse * 1e4,
        vas_fit.kalman.log_lik,
        vas_fit.params.kappa_p,
        vas_s_se.first().copied().unwrap_or(f64::NAN),
        vas_fit.params.lambda,
        vas_s_se.get(3).copied().unwrap_or(f64::NAN),
        vas_fit.decomposition.term_premia.get(t_obs - 1, m_obs - 1)? * 100.0,
    );
    println!(
        "CIR (1985) & 1 & {:.2} & {:.2} & $\\hat{{\\kappa}}^{{\\mathbb{{P}}}}={:.4}$ ({:.4}) & Feller $={:.3}$, trunc $={}$ & {:+.3} \\\\",
        cir_fit.yield_rmse * 1e4,
        cir_fit.kalman.log_lik,
        cir_fit.params.kappa_p,
        cir_s_se.first().copied().unwrap_or(f64::NAN),
        cir_fit.feller_ratio,
        cir_fit.kalman.truncation_count,
        cir_fit.decomposition.term_premia.get(t_obs - 1, m_obs - 1)? * 100.0,
    );
    println!(
        "CIR Feller-enforced & 1 & {:.2} & {:.2} & $\\hat{{\\kappa}}^{{\\mathbb{{P}}}}={:.4}$ & Feller $={:.3}$, trunc $={}$ & {:+.3} \\\\",
        cir_feller_fit.yield_rmse * 1e4,
        cir_feller_fit.kalman.log_lik,
        cir_feller_fit.params.kappa_p,
        cir_feller_fit.feller_ratio,
        cir_feller_fit.kalman.truncation_count,
        cir_feller_fit.decomposition.term_premia.get(t_obs - 1, m_obs - 1)? * 100.0,
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}\\footnotesize");
    println!(
        "\\item Notes: Sample covers {} to {} across maturities 1--10 years. Parentheses report Huber--White QMLE sandwich SEs (Vasicek Fisher SE on $\\hat{{\\kappa}}^{{\\mathbb{{P}}}}$ is {:.4}). ACM-5 and JSZ-3 10-year term premia have Pearson correlation $\\rho = {:.4}$.",
        panel.dates[0],
        panel.dates[t_obs - 1],
        vas_f_se.first().copied().unwrap_or(f64::NAN),
        tp_corr
    );
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!();

    // Table 3: Policy Regime Decomposition + Risk-Price Inference Robustness
    println!("% Table 3: Landmark Monetary Policy Regimes & ACM-5 Inference Robustness");
    println!("\\begin{{table}}[htbp]");
    println!("\\centering");
    println!("\\begin{{threeparttable}}");
    println!("\\caption{{U.S. 10-Year Yield Decomposition Across Policy Regimes and ACM-5 Covariance Robustness}}");
    println!("\\label{{tab:regimes_robustness}}");
    println!("\\small");
    println!("\\begin{{tabular}}{{llrrrrrr}}");
    println!("\\toprule");
    println!("\\multicolumn{{8}}{{l}}{{\\textit{{Panel A: 10-Year Zero-Coupon Yield Decomposition (\\% p.a.)}}}} \\\\");
    println!("Date & Policy Regime & Fitted & RF & EH & Conv. & ACM TP [95\\% CI] & JSZ TP \\\\");
    println!("\\midrule");
    for (date, label, fit_y, rf_y, eh_y, conv, acm_tp, ci_lo, ci_hi, jsz_tp) in &regime_rows {
        println!(
            "{} & {} & {:.2} & {:.2} & {:.2} & {:+.2} & {:+.2} [{:+.2}, {:+.2}] & {:+.2} \\\\",
            date, label, fit_y, rf_y, eh_y, conv, acm_tp, ci_lo, ci_hi, jsz_tp
        );
    }
    println!("\\midrule");
    println!("\\multicolumn{{8}}{{l}}{{\\textit{{Panel B: ACM-5 Risk-Price SEs and Wald Tests Across Covariance Estimators}}}} \\\\");
    println!("Estimator & & SE($\\lambda_{{0,1}}$) & SE($\\lambda_{{0,2}}$) & SE($\\lambda_{{1,11}}$) & $W_\\Lambda$ & $W_{{\\lambda_0}}$ & $W_{{\\lambda_1}}$ \\\\");
    println!("\\midrule");
    for (mode, fit) in cov_modes.iter().zip(acm_fits.iter()) {
        println!(
            "{} & & {:.5} & {:.5} & {:.4} & {:.2} & {:.2} & {:.2} \\\\",
            cov_mode_label(*mode),
            fit.asymptotic_cov.se_lambda_0[0],
            fit.asymptotic_cov.se_lambda_0[1],
            fit.asymptotic_cov.se_lambda_1.get(0, 0)?,
            fit.wald_tests.joint_stat,
            fit.wald_tests.lambda_0_stat,
            fit.wald_tests.lambda_1_stat,
        );
    }
    println!(
        "Residual bootstrap ($B={}$) & & {:.5} & {:.5} & {:.4} & --- & --- & --- \\\\",
        boot.n_valid,
        boot.se_lambda_0[0],
        boot.se_lambda_0[1],
        boot.se_lambda_1.get(0, 0)?,
    );
    println!("\\bottomrule");
    println!("\\end{{tabular}}");
    println!("\\begin{{tablenotes}}\\footnotesize");
    println!("\\item Notes: Panel A verifies $\\text{{Fitted}} = \\text{{RF}} + \\text{{ACM TP}} = \\text{{EH}} + \\text{{Conv.}} + \\text{{ACM TP}}$ to machine precision ($\\max|\\text{{err}}| = {:.2e}$). Brackets show 95\\% percentile residual bootstrap intervals ($B_{{\\text{{valid}}}}={}$). Panel B compares 5-block analytical asymptotic SEs under four covariance modes against parallel residual bootstrap SEs.", acm_id_err, boot.n_valid);
    println!("\\end{{tablenotes}}");
    println!("\\end{{threeparttable}}");
    println!("\\end{{table}}");
    println!();

    println!(
        "Total elapsed: {:.2}s (ACM MC: {:.2}s | Vasicek MC: {:.2}s | Empirical: {:.2}s)",
        t_total.elapsed().as_secs_f64(),
        acm_mc_elapsed,
        vas_mc_elapsed,
        emp_elapsed
    );

    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("phd_replication error: {err}");
            ExitCode::FAILURE
        }
    }
}
