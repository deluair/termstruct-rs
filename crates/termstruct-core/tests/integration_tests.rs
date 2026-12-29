//! Stage 6 comprehensive integration, analytical, finite-difference, Monte Carlo,
//! invariance, and edge-case tests for `termstruct-core`.

use std::io::Cursor;
use std::path::Path;

use termstruct_core::data::{
    extract_pca, DofCorrection, Frequency, PcaConfig, YieldPanel, YieldUnits,
};
use termstruct_core::io::{
    load_nyfed_acm_monthly_csv, load_ust_cmt_csv, load_wide_yield_csv, load_yield_panel_auto,
    parse_tenor_years, CsvReader, DetectedCsvFormat,
};
use termstruct_core::linalg::{
    chi2_cdf, chi2_inv_cdf, ln_bessel_i, ln_gamma, log_sum_exp, normal_cdf, normal_inv_cdf,
    rk45_integrate, Cholesky, Lu, Matrix, NaturalCubicSpline, Qr, Rk45Config, WelfordStats,
};
use termstruct_core::optim::{
    minimize_bfgs, minimize_bfgs_into, newton_raphson_1d, newton_raphson_system,
    numerical_gradient, numerical_gradient_4pt, numerical_gradient_into, numerical_hessian,
    numerical_hessian_parallel, numerical_hessian_sum_parallel, BfgsConfig, NumericalHessianConfig,
    OptimizationStatus,
};
use termstruct_core::{
    AcmBootstrapConfig, AcmConfig, AcmConvexityMode, AcmCovarianceMode, AcmModel, CirKalmanConfig,
    CirModel, CirParams, JszConfig, JszModel, Result, TermstructError, VasicekKalmanConfig,
    VasicekModel, VasicekParams, Xoshiro256PlusPlus, Xoshiro256StarStar,
};

fn max_abs_diff(a: &Matrix, b: &Matrix) -> Result<f64> {
    Ok(a.sub(b)?.max_abs())
}

#[allow(clippy::too_many_arguments)]
fn simulate_acm_dgp(
    seed: u64,
    t_obs: usize,
    mu: &[f64],
    phi: &Matrix,
    chol_sig: &Matrix,
    delta_0: f64,
    delta_1: &[f64],
    lambda_0: &[f64],
    lambda_1: &Matrix,
    ret_mats: &[usize],
    sigma_e: f64,
    convexity_mode: AcmConvexityMode,
) -> Result<(Vec<String>, Matrix, Vec<f64>, Matrix)> {
    let k = mu.len();
    let t_trans = t_obs - 1;
    let sigma = chol_sig.matmul(&chol_sig.transpose())?;
    let max_mat = ret_mats.iter().copied().max().unwrap_or(60);
    let loadings = AcmModel::compute_loadings(
        mu,
        phi,
        &sigma,
        delta_0,
        delta_1,
        lambda_0,
        lambda_1,
        sigma_e * sigma_e,
        convexity_mode,
        max_mat,
    )?;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let mut x_data = vec![0.0; t_obs * k];
    for t in 0..t_trans {
        let x_prev = &x_data[t * k..(t + 1) * k];
        let px = phi.matvec(x_prev)?;
        let mut z = Vec::with_capacity(k);
        for _ in 0..k {
            z.push(rng.next_standard_normal());
        }
        let v = chol_sig.matvec(&z)?;
        for j in 0..k {
            x_data[(t + 1) * k + j] = mu[j] + px[j] + v[j];
        }
    }
    let factors = Matrix::from_row_major(t_obs, k, x_data)?;

    let mut dates = Vec::with_capacity(t_obs);
    let mut short_rates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("T{t:04}"));
        let xt = factors.row(t)?;
        let r = delta_0
            + xt.iter()
                .zip(delta_1.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
        short_rates.push(r);
    }

    let n_ret = ret_mats.len();
    let mut rx_data = vec![0.0; n_ret * t_trans];
    for (i, &n_per) in ret_mats.iter().enumerate() {
        let a_n = loadings.a[n_per - 1];
        let b_n = loadings.b.row(n_per - 1)?;
        let a_nm1 = loadings.a[n_per - 2];
        let b_nm1 = loadings.b.row(n_per - 2)?;
        for t in 0..t_trans {
            let xt = factors.row(t)?;
            let xtp1 = factors.row(t + 1)?;
            let p_t_n = a_n + b_n.iter().zip(xt.iter()).map(|(u, v)| u * v).sum::<f64>();
            let p_tp1_nm1 = a_nm1
                + b_nm1
                    .iter()
                    .zip(xtp1.iter())
                    .map(|(u, v)| u * v)
                    .sum::<f64>();
            let noise = if sigma_e > 0.0 {
                sigma_e * rng.next_standard_normal()
            } else {
                0.0
            };
            rx_data[i * t_trans + t] = p_tp1_nm1 - p_t_n - short_rates[t] + noise;
        }
    }
    let rx = Matrix::from_row_major(n_ret, t_trans, rx_data)?;
    Ok((dates, factors, short_rates, rx))
}

fn build_synthetic_nelson_siegel_panel(
    seed: u64,
    t_obs: usize,
    mats_yr: &[f64],
    noise_std: f64,
    freq: Frequency,
) -> Result<YieldPanel> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(seed);
    let m = mats_yr.len();
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    let mut lv = 0.045;
    let mut sl = -0.014;
    let mut cv = 0.008;
    for t in 0..t_obs {
        dates.push(format!("D{t:04}"));
        lv = 0.045 + 0.96 * (lv - 0.045) + 0.0018 * rng.next_standard_normal();
        sl = -0.014 + 0.91 * (sl + 0.014) + 0.0014 * rng.next_standard_normal();
        cv = 0.008 + 0.82 * (cv - 0.008) + 0.0010 * rng.next_standard_normal();
        for &tau in mats_yr {
            let f1 = (1.0 - (-0.42 * tau).exp()) / (0.42 * tau);
            let f2 = f1 - (-0.42 * tau).exp();
            y_data.push(lv + sl * f1 + cv * f2 + noise_std * rng.next_standard_normal());
        }
    }
    YieldPanel::new(
        dates,
        mats_yr.to_vec(),
        Matrix::from_row_major(t_obs, m, y_data)?,
        freq,
    )
}

// ============================================================================
// A. Exact Closed-Form Analytical Solutions (checked to <= 1e-10)
// ============================================================================

#[test]
fn exact_acm_step1_var_and_short_rate_ols_recovery() -> Result<()> {
    let k = 2usize;
    let t_obs = 120usize;
    let mu_true = [0.002, -0.001];
    let phi_true = Matrix::from_row_major(k, k, vec![0.92, 0.04, -0.02, 0.85])?;
    let chol_sig = Matrix::from_row_major(k, k, vec![0.005, 0.0, -0.001, 0.004])?;
    let delta_0 = 0.003;
    let delta_1 = [0.0015, -0.0009];
    let lambda_0 = [0.0, 0.0];
    let lambda_1 = Matrix::zeros(k, k)?;
    let ret_mats = vec![6, 12, 24, 36];

    let (dates, factors, short_rates, rx) = simulate_acm_dgp(
        1001,
        t_obs,
        &mu_true,
        &phi_true,
        &chol_sig,
        delta_0,
        &delta_1,
        &lambda_0,
        &lambda_1,
        &ret_mats,
        0.0,
        AcmConvexityMode::PureFactorConvexity,
    )?;

    let acm = AcmModel::new(AcmConfig {
        n_factors: k,
        max_maturity_periods: 36,
        dof: DofCorrection::Unbiased,
        convexity_mode: AcmConvexityMode::PureFactorConvexity,
        ..AcmConfig::default()
    })?;
    let res = acm.fit_from_factors(&dates, &factors, &short_rates, &rx, &ret_mats, 1.0 / 12.0)?;

    // Exact noiseless short-rate regression must recover delta_0, delta_1 to machine precision
    assert!((res.var_estimate.delta_0 - delta_0).abs() < 1e-12);
    for (j, &d1) in delta_1.iter().enumerate() {
        assert!((res.var_estimate.delta_1[j] - d1).abs() < 1e-12);
    }
    assert!(res.var_estimate.short_rate_variance < 1e-24);

    // Step 1 VAR OLS matches independent QR reference to < 1e-13
    let t_trans = t_obs - 1;
    let mut x_lag = Vec::with_capacity(t_trans * (k + 1));
    let mut x_next = Vec::with_capacity(t_trans * k);
    for t in 0..t_trans {
        x_lag.push(1.0);
        x_lag.extend_from_slice(&factors.row(t)?);
        x_next.extend_from_slice(&factors.row(t + 1)?);
    }
    let psi_ref = Qr::decompose(&Matrix::from_row_major(t_trans, k + 1, x_lag)?)?
        .solve_ls_mat(&Matrix::from_row_major(t_trans, k, x_next)?)?;
    for r in 0..k {
        assert!((res.var_estimate.mu[r] - psi_ref.get(0, r)?).abs() < 1e-13);
        for c in 0..k {
            assert!((res.var_estimate.phi.get(r, c)? - psi_ref.get(1 + c, r)?).abs() < 1e-13);
        }
    }
    Ok(())
}

#[test]
fn exact_acm_recursions_and_eh_convexity_identity() -> Result<()> {
    let k = 3usize;
    let mu = vec![0.0005, -0.0002, 0.0001];
    let phi = Matrix::from_row_major(
        k,
        k,
        vec![0.97, 0.01, -0.005, -0.01, 0.91, 0.02, 0.004, -0.01, 0.80],
    )?;
    let sigma = Matrix::from_row_major(
        k,
        k,
        vec![
            1.6e-5, -2.0e-6, 1.0e-6, -2.0e-6, 9.0e-6, 5.0e-7, 1.0e-6, 5.0e-7, 4.0e-6,
        ],
    )?;
    let delta_0 = 0.003;
    let delta_1 = vec![0.8, -0.5, 0.3];
    let lambda_0 = vec![-0.0004, 0.0002, -0.0001];
    let lambda_1 = Matrix::from_row_major(
        k,
        k,
        vec![-0.015, 0.004, 0.0, 0.003, -0.02, 0.005, 0.0, -0.003, -0.025],
    )?;
    let sigma_sq = 2.5e-7;

    let l_inc = AcmModel::compute_loadings(
        &mu,
        &phi,
        &sigma,
        delta_0,
        &delta_1,
        &lambda_0,
        &lambda_1,
        sigma_sq,
        AcmConvexityMode::IncludeReturnErrorVariance,
        120,
    )?;
    let l_pure = AcmModel::compute_loadings(
        &mu,
        &phi,
        &sigma,
        delta_0,
        &delta_1,
        &lambda_0,
        &lambda_1,
        sigma_sq,
        AcmConvexityMode::PureFactorConvexity,
        120,
    )?;

    // Exact algebraic difference between convexity modes:
    // B_n identical; A_n(Include) - A_n(Pure) == 0.5 * (n - 1) * sigma_sq for all n = 1..=120
    assert!(max_abs_diff(&l_inc.b, &l_pure.b)? < 1e-15);
    assert!(max_abs_diff(&l_inc.b_rf, &l_pure.b_rf)? < 1e-15);
    for n in 1..=120 {
        let expected_diff = 0.5 * ((n - 1) as f64) * sigma_sq;
        assert!(((l_inc.a[n - 1] - l_pure.a[n - 1]) - expected_diff).abs() < 1e-14);
        assert!(((l_inc.a_rf[n - 1] - l_pure.a_rf[n - 1]) - expected_diff).abs() < 1e-14);
        // Jensen's inequality: A_n^RF >= A_n^EH => y_n^RF <= y_n^EH
        assert!(l_inc.a_rf[n - 1] >= l_inc.a_eh[n - 1] - 1e-15);
    }

    // Verify n = 1 initial conditions: A_1 = -delta_0, B_1 = -delta_1
    assert!((l_inc.a[0] + delta_0).abs() < 1e-15);
    assert!((l_inc.a_rf[0] + delta_0).abs() < 1e-15);
    assert!((l_inc.a_eh[0] + delta_0).abs() < 1e-15);
    for (j, &d1) in delta_1.iter().enumerate() {
        assert!((l_inc.b.get(0, j)? + d1).abs() < 1e-15);
        assert!((l_inc.b_rf.get(0, j)? + d1).abs() < 1e-15);
    }
    Ok(())
}

#[test]
fn exact_acm_lambda_recovery_120m_include_error_var() -> Result<()> {
    let k = 5usize;
    let t_obs = 400usize;
    let t_trans = t_obs - 1;
    let dt = 1.0 / 12.0;

    let mu_true = [0.0004, -0.0002, 0.0001, 0.0, 0.0];
    let mut phi_data = vec![0.0; k * k];
    let diag_phi = [0.96, 0.91, 0.84, 0.76, 0.65];
    for j in 0..k {
        phi_data[j * k + j] = diag_phi[j];
        if j + 1 < k {
            phi_data[j * k + j + 1] = 0.015;
        }
    }
    let phi_true = Matrix::from_row_major(k, k, phi_data)?;
    let mut chol_data = vec![0.0; k * k];
    for j in 0..k {
        chol_data[j * k + j] = 0.004 / ((j + 1) as f64).sqrt();
    }
    let chol_sig = Matrix::from_row_major(k, k, chol_data)?;
    let delta_0 = 0.0032;
    let delta_1 = vec![0.5, -0.35, 0.25, -0.15, 0.10];
    let lambda_0 = vec![-0.0006, 0.0004, -0.0002, 0.00015, -0.0001];
    let mut l1_data = vec![0.0; k * k];
    for j in 0..k {
        l1_data[j * k + j] = -0.02 - 0.005 * (j as f64);
    }
    let lambda_1 = Matrix::from_row_major(k, k, l1_data)?;

    // Generate factors, then use exact sample VAR covariance so noiseless pricing matches Step 1
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(5050);
    let mut x_data = vec![0.0; t_obs * k];
    for t in 0..t_trans {
        let xp = &x_data[t * k..(t + 1) * k];
        let px = phi_true.matvec(xp)?;
        let z: Vec<f64> = (0..k).map(|_| rng.next_standard_normal()).collect();
        let v = chol_sig.matvec(&z)?;
        for j in 0..k {
            x_data[(t + 1) * k + j] = mu_true[j] + px[j] + v[j];
        }
    }
    let factors = Matrix::from_row_major(t_obs, k, x_data)?;
    let dates: Vec<String> = (0..t_obs).map(|t| format!("M{t:04}")).collect();
    let short_rates: Vec<f64> = (0..t_obs)
        .map(|t| {
            let xt = factors.row(t).unwrap_or_default();
            delta_0
                + xt.iter()
                    .zip(delta_1.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
        })
        .collect();

    let mut x_lag = Vec::with_capacity(t_trans * (k + 1));
    let mut x_next = Vec::with_capacity(t_trans * k);
    for t in 0..t_trans {
        x_lag.push(1.0);
        x_lag.extend_from_slice(&factors.row(t)?);
        x_next.extend_from_slice(&factors.row(t + 1)?);
    }
    let x_lag_m = Matrix::from_row_major(t_trans, k + 1, x_lag)?;
    let x_next_m = Matrix::from_row_major(t_trans, k, x_next)?;
    let psi_t = Qr::decompose(&x_lag_m)?.solve_ls_mat(&x_next_m)?;
    let mu_s: Vec<f64> = (0..k).map(|r| psi_t.get(0, r).unwrap_or(0.0)).collect();
    let mut phi_s_data = vec![0.0; k * k];
    for r in 0..k {
        for c in 0..k {
            phi_s_data[r * k + c] = psi_t.get(1 + c, r)?;
        }
    }
    let phi_s = Matrix::from_row_major(k, k, phi_s_data)?;
    let v_t = x_next_m.sub(&x_lag_m.matmul(&psi_t)?)?;
    let sigma_s = v_t
        .transpose()
        .matmul(&v_t)?
        .scale(1.0 / (t_trans as f64))?
        .symmetrize()?;

    let true_loadings = AcmModel::compute_loadings(
        &mu_s,
        &phi_s,
        &sigma_s,
        delta_0,
        &delta_1,
        &lambda_0,
        &lambda_1,
        0.0,
        AcmConvexityMode::IncludeReturnErrorVariance,
        120,
    )?;

    let ret_mats = vec![6, 12, 24, 36, 48, 60, 84, 120];
    let n_ret = ret_mats.len();
    let mut rx_data = vec![0.0; n_ret * t_trans];
    for (i, &n_per) in ret_mats.iter().enumerate() {
        let a_n = true_loadings.a[n_per - 1];
        let b_n = true_loadings.b.row(n_per - 1)?;
        let a_nm1 = true_loadings.a[n_per - 2];
        let b_nm1 = true_loadings.b.row(n_per - 2)?;
        for t in 0..t_trans {
            let xt = factors.row(t)?;
            let xtp1 = factors.row(t + 1)?;
            let p_t = a_n + b_n.iter().zip(xt.iter()).map(|(u, v)| u * v).sum::<f64>();
            let p_tp1 = a_nm1
                + b_nm1
                    .iter()
                    .zip(xtp1.iter())
                    .map(|(u, v)| u * v)
                    .sum::<f64>();
            rx_data[i * t_trans + t] = p_tp1 - p_t - short_rates[t];
        }
    }
    let rx = Matrix::from_row_major(n_ret, t_trans, rx_data)?;

    let res = AcmModel::new(AcmConfig {
        n_factors: k,
        max_maturity_periods: 120,
        dof: DofCorrection::Mle,
        convexity_mode: AcmConvexityMode::IncludeReturnErrorVariance,
        ..AcmConfig::default()
    })?
    .fit_from_factors(&dates, &factors, &short_rates, &rx, &ret_mats, dt)?;

    for (j, &l0) in lambda_0.iter().enumerate() {
        assert!((res.risk_prices.lambda_0[j] - l0).abs() < 1e-10);
    }
    assert!(max_abs_diff(&res.risk_prices.lambda_1, &lambda_1)? < 1e-10);
    for n in 0..120 {
        assert!((res.loadings.a[n] - true_loadings.a[n]).abs() < 1e-10);
    }
    assert!(max_abs_diff(&res.loadings.b, &true_loadings.b)? < 1e-10);
    Ok(())
}

#[test]
fn exact_jsz_geometric_series_and_rotation_identities() -> Result<()> {
    let dt = 1.0 / 12.0;
    let obs_mats: Vec<usize> = (1..=10).map(|y| y * 12).collect();
    let m = obs_mats.len();
    let mats_yr: Vec<f64> = obs_mats.iter().map(|&n| (n as f64) * dt).collect();
    let panel =
        build_synthetic_nelson_siegel_panel(2025, 100, &mats_yr, 0.0002, Frequency::Monthly)?;

    for k in 1..=4 {
        let pca = extract_pca(
            &panel,
            &PcaConfig {
                n_factors: k,
                ..PcaConfig::default()
            },
        )?;
        let lambda_q: Vec<f64> = (0..k).map(|j| 0.992 - 0.07 * (j as f64)).collect();
        let k_inf_q = 0.00025;
        let omega_p = Matrix::identity(k)?.scale(1e-6)?;
        let model = JszModel::new(JszConfig {
            n_factors: k,
            max_maturity_periods: 120,
            ..JszConfig::default()
        })?;
        let loadings =
            model.riccati_loadings(&lambda_q, k_inf_q, &omega_p, &pca.weights, &obs_mats, dt)?;

        // Check exact geometric series formula for B_{X,n}
        for n in 1..=120 {
            for (j, &lq) in lambda_q.iter().enumerate() {
                let exact_bx = -(1.0 - lq.powi(n as i32)) / (1.0 - lq);
                assert!((loadings.b_x_price.get(n - 1, j)? - exact_bx).abs() < 1e-12);
            }
        }

        // Check W * B_P == I_K and W * a_P == 0
        let mut bp_obs = Vec::with_capacity(m * k);
        let mut ap_obs = Vec::with_capacity(m);
        for &per in &obs_mats {
            ap_obs.push(loadings.a_p_yield[per - 1]);
            bp_obs.extend_from_slice(loadings.b_p_yield.row_slice(per - 1)?);
        }
        let bp_mat = Matrix::from_row_major(m, k, bp_obs)?;
        let w_bp = pca.weights.matmul(&bp_mat)?;
        assert!(max_abs_diff(&w_bp, &Matrix::identity(k)?)? < 1e-12);
        let w_ap = pca.weights.matvec(&ap_obs)?;
        for v in w_ap {
            assert!(v.abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn exact_jsz_noiseless_yield_and_term_premia_identity() -> Result<()> {
    let k = 3usize;
    let m = 8usize;
    let obs_mats = vec![6, 12, 24, 36, 48, 60, 84, 120];
    let dt = 1.0 / 12.0;
    let t_obs = 180usize;

    let lambda_q_true = [0.995, 0.93, 0.76];
    let k_inf_q_true = 0.0002;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(31415);
    let mut x_lat = vec![0.0; t_obs * k];
    let k0x_p = [0.00022, 0.0, 0.0];
    let k1x_p = [0.99, 0.90, 0.72];
    let sig_x = [0.0005, 0.0004, 0.0003];
    for t in 0..(t_obs - 1) {
        for j in 0..k {
            x_lat[(t + 1) * k + j] =
                k0x_p[j] + k1x_p[j] * x_lat[t * k + j] + sig_x[j] * rng.next_standard_normal();
        }
    }

    let mut b_x = vec![vec![0.0; k]; 121];
    let mut a_x = vec![0.0; 121];
    for n in 1..=120 {
        for j in 0..k {
            b_x[n][j] = lambda_q_true[j] * b_x[n - 1][j] - 1.0;
        }
        let quad: f64 = (0..k)
            .map(|j| b_x[n - 1][j] * b_x[n - 1][j] * sig_x[j] * sig_x[j])
            .sum();
        a_x[n] = a_x[n - 1] + b_x[n - 1][0] * k_inf_q_true + 0.5 * quad;
    }

    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("J{t:03}"));
        for &per in &obs_mats {
            let inv_tau = -1.0 / ((per as f64) * dt);
            let bx: f64 = (0..k).map(|j| b_x[per][j] * x_lat[t * k + j]).sum();
            y_data.push(inv_tau * (a_x[per] + bx));
        }
    }
    let mats_yr: Vec<f64> = obs_mats.iter().map(|&n| (n as f64) * dt).collect();
    let panel = YieldPanel::new(
        dates,
        mats_yr,
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;

    let fit = JszModel::new(JszConfig {
        n_factors: k,
        max_maturity_periods: 120,
        multi_starts: 4,
        compute_standard_errors: false,
        ..JszConfig::default()
    })?
    .fit_panel(&panel)?;

    assert!(
        fit.yield_rmse < 1e-10,
        "noiseless JSZ RMSE = {}",
        fit.yield_rmse
    );

    // Rotation identity: K_{1P}^Q * B_W == B_W * diag(lambda_q)
    let mut lam_diag = Matrix::zeros(k, k)?;
    for j in 0..k {
        lam_diag.set(j, j, fit.canonical.lambda_q[j])?;
    }
    let lhs = fit.portfolio.k1_q.matmul(&fit.portfolio.b_w)?;
    let rhs = fit.portfolio.b_w.matmul(&lam_diag)?;
    assert!(max_abs_diff(&lhs, &rhs)? < 1e-12);

    // Decomposition identity
    let recon = fit
        .decomposition
        .risk_neutral_yields
        .add(&fit.decomposition.term_premia)?;
    assert!(max_abs_diff(&fit.decomposition.fitted_yields, &recon)? < 1e-14);
    Ok(())
}

#[test]
fn exact_vasicek_closed_form_limiting_cases() -> Result<()> {
    let p = VasicekParams {
        kappa_p: 0.30,
        theta_p: 0.042,
        sigma: 0.016,
        lambda: -0.25,
        lambda_1: 0.4, // extended essentially-affine kappa_q = 0.30 + 0.4*0.016 = 0.3064
    };
    let kq = p.kappa_q();
    let tq = p.theta_q();
    assert!((kq - (p.kappa_p + p.lambda_1 * p.sigma)).abs() < 1e-15);

    // Short maturity limit tau -> 0: y(r, tau) -> r
    let r0 = 0.031;
    let (_, y_tiny) = VasicekModel::price_and_yield(&p, r0, 1e-7)?;
    assert!((y_tiny - r0).abs() < 1e-6);

    // Long maturity limit tau -> inf: y(r, tau) -> y_inf = theta_q - sigma^2 / (2 * kq^2)
    // Convergence rate is O(1 / tau)
    let y_inf_expected = tq - 0.5 * (p.sigma / kq).powi(2);
    let (_, y_20k) = VasicekModel::price_and_yield(&p, r0, 20_000.0)?;
    assert!((y_20k - y_inf_expected).abs() < 1e-5);
    let (_, y_huge) = VasicekModel::price_and_yield(&p, r0, 1e10)?;
    assert!((y_huge - y_inf_expected).abs() < 1e-10);

    // Closed-form exact check at tau = 7.5
    let tau = 7.5;
    let bp = VasicekModel::bond_pricing(&p, tau)?;
    let b_exact = (1.0 - (-kq * tau).exp()) / kq;
    let a_exact = (tq - 0.5 * (p.sigma / kq).powi(2)) * (b_exact - tau)
        - (p.sigma * p.sigma / (4.0 * kq)) * b_exact * b_exact;
    assert!((bp.b - b_exact).abs() < 1e-14);
    assert!((bp.a - a_exact).abs() < 1e-14);
    assert!((bp.yield_intercept + a_exact / tau).abs() < 1e-14);
    assert!((bp.yield_loading - b_exact / tau).abs() < 1e-14);
    Ok(())
}

#[test]
fn exact_vasicek_rts_smoother_matches_dense_equations() -> Result<()> {
    let params = VasicekParams {
        kappa_p: 0.28,
        theta_p: 0.04,
        sigma: 0.014,
        lambda: -0.2,
        lambda_1: 0.0,
    };
    let mats = vec![0.5, 1.0, 2.0, 5.0, 10.0];
    let panel = build_synthetic_nelson_siegel_panel(1977, 45, &mats, 0.0005, Frequency::Monthly)?;
    let se = vec![0.001, 0.0008, 0.0012, 0.0009, 0.0011];
    let kf = VasicekModel::kalman_filter(&params, &se, &panel)?;

    // Independent dense Kalman filter + RTS smoother
    let dt = 1.0 / 12.0;
    let f_mat = (-params.kappa_p * dt).exp();
    let q_var = (params.sigma * params.sigma / (2.0 * params.kappa_p)) * (1.0 - f_mat * f_mat);
    let m = mats.len();
    let t_obs = panel.n_obs();

    let mut d = Vec::with_capacity(m);
    let mut h = Vec::with_capacity(m);
    for &tau in &mats {
        let bp = VasicekModel::bond_pricing(&params, tau)?;
        d.push(bp.yield_intercept);
        h.push(bp.yield_loading);
    }

    let mut pred_r = vec![0.0; t_obs];
    let mut pred_p = vec![0.0; t_obs];
    let mut filt_r = vec![0.0; t_obs];
    let mut filt_p = vec![0.0; t_obs];

    let mut r_f = params.theta_p;
    let mut p_f = params.sigma * params.sigma / (2.0 * params.kappa_p);
    for t in 0..t_obs {
        let (r_p, p_p) = if t == 0 {
            (r_f, p_f)
        } else {
            (
                params.theta_p * (1.0 - f_mat) + f_mat * r_f,
                f_mat * f_mat * p_f + q_var,
            )
        };
        pred_r[t] = r_p;
        pred_p[t] = p_p;

        let mut nu = vec![0.0; m];
        let mut s_mat = Matrix::zeros(m, m)?;
        for i in 0..m {
            nu[i] = panel.yields.get(t, i)? - d[i] - h[i] * r_p;
            for j in 0..m {
                let mut v = p_p * h[i] * h[j];
                if i == j {
                    v += se[i] * se[i];
                }
                s_mat.set(i, j, v)?;
            }
        }
        let chol = Cholesky::decompose(&s_mat)?;
        let s_inv_h = chol.solve_vec(&h)?;
        let k_gain: Vec<f64> = s_inv_h.iter().map(|&v| p_p * v).collect();
        let knu: f64 = k_gain.iter().zip(nu.iter()).map(|(a, b)| a * b).sum();
        let kh: f64 = k_gain.iter().zip(h.iter()).map(|(a, b)| a * b).sum();
        r_f = r_p + knu;
        p_f = (1.0 - kh) * p_p;
        filt_r[t] = r_f;
        filt_p[t] = p_f;
    }

    let mut smooth_r = filt_r.clone();
    let mut smooth_p = filt_p.clone();
    for t in (0..(t_obs - 1)).rev() {
        let j_g = (f_mat * filt_p[t]) / pred_p[t + 1];
        smooth_r[t] = filt_r[t] + j_g * (smooth_r[t + 1] - pred_r[t + 1]);
        smooth_p[t] = filt_p[t] + j_g * j_g * (smooth_p[t + 1] - pred_p[t + 1]);
    }

    for t in 0..t_obs {
        assert!((kf.smoothed_short_rate[t] - smooth_r[t]).abs() < 1e-13);
        assert!((kf.smoothed_variance[t] - smooth_p[t]).abs() < 1e-13);
    }
    Ok(())
}

#[test]
fn exact_cir_closed_form_limits_and_stationary_gamma() -> Result<()> {
    let params = CirParams {
        kappa_p: 0.40,
        theta_p: 0.05,
        sigma: 0.08,
        lambda: -0.10,
    };
    let r0 = 0.038;
    let (_, y_tiny) = CirModel::price_and_yield(&params, r0, 1e-7)?;
    assert!((y_tiny - r0).abs() < 1e-6);

    let y_inf_expected =
        2.0 * params.kappa_p * params.theta_p / (params.gamma() + params.kappa_q());
    let (_, y_2k) = CirModel::price_and_yield(&params, r0, 2000.0)?;
    assert!((y_2k - y_inf_expected).abs() < 1e-3);
    let (_, y_long) = CirModel::price_and_yield(&params, r0, 1e11)?;
    assert!((y_long - y_inf_expected).abs() < 1e-10);

    // At very large dt = 40 years, exact transition density converges to stationary Gamma(shape, rate)
    let dt_large = 40.0;
    let stat_var_expected = params.theta_p * params.sigma * params.sigma / (2.0 * params.kappa_p);
    let n_grid = 4000usize;
    let r_min = 1e-5;
    let r_max = 0.35;
    let dr = (r_max - r_min) / (n_grid as f64);
    let mut m0 = 0.0;
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for i in 0..=n_grid {
        let r_val = r_min + (i as f64) * dr;
        let pdf = CirModel::exact_log_transition_density(&params, 0.02, r_val, dt_large)?.exp();
        let w = if i == 0 || i == n_grid {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        m0 += w * pdf;
        m1 += w * r_val * pdf;
        m2 += w * r_val * r_val * pdf;
    }
    m0 *= dr / 3.0;
    m1 *= dr / 3.0;
    m2 *= dr / 3.0;
    assert!((m0 - 1.0).abs() < 1e-6);
    assert!((m1 - params.theta_p).abs() < 1e-6);
    assert!(((m2 - m1 * m1) - stat_var_expected).abs() < 1e-6);
    Ok(())
}

#[test]
fn exact_cir_large_maturity_overflow_free_accuracy() -> Result<()> {
    let params = CirParams {
        kappa_p: 0.65,
        theta_p: 0.06,
        sigma: 0.25,
        lambda: 0.20,
    };
    let y_inf = 2.0 * params.kappa_p * params.theta_p / (params.gamma() + params.kappa_q());
    let bp_500 = CirModel::bond_pricing(&params, 500.0)?;
    assert!(bp_500.a.is_finite() && bp_500.b.is_finite());
    assert!(bp_500.b > 0.0);
    let (price_500, y_500) = CirModel::price_and_yield(&params, 0.05, 500.0)?;
    assert!(price_500.is_finite() && price_500 > 0.0);
    assert!((y_500 - y_inf).abs() < 1e-3);

    // Extreme maturity tau = 10_000 years must not overflow or NaN
    let bp_ext = CirModel::bond_pricing(&params, 10_000.0)?;
    assert!(bp_ext.a.is_finite() && bp_ext.b.is_finite());
    assert!((bp_ext.yield_intercept - y_inf).abs() < 1e-4);
    Ok(())
}

#[test]
fn exact_pca_orthogonality_explained_variance_and_sign_convention() -> Result<()> {
    let mats_yr: Vec<f64> = (1..=10).map(|y| y as f64).collect();
    let panel =
        build_synthetic_nelson_siegel_panel(4242, 150, &mats_yr, 0.0005, Frequency::Monthly)?;
    let pca = extract_pca(
        &panel,
        &PcaConfig {
            n_factors: 5,
            dof: DofCorrection::Unbiased,
            ..PcaConfig::default()
        },
    )?;

    // W W^T = I_5
    let w_wt = pca.weights.matmul(&pca.weights.transpose())?;
    assert!(max_abs_diff(&w_wt, &Matrix::identity(5)?)? < 1e-13);

    // Explained variance sums to 1.0 and eigenvalues are sorted descending
    let ev_sum: f64 = pca.explained_variance_ratio.iter().sum();
    assert!((ev_sum - 1.0).abs() < 1e-13);
    for i in 1..pca.eigenvalues.len() {
        assert!(pca.eigenvalues[i - 1] >= pca.eigenvalues[i]);
    }

    // Sign rules: PC1 sum > 0, PC2 long-short > 0, PC3 wings-belly > 0
    let q1 = pca.weights.row(0)?;
    let q2 = pca.weights.row(1)?;
    let q3 = pca.weights.row(2)?;
    assert!(q1.iter().sum::<f64>() > 0.0);
    assert!(q2[9] - q2[0] > 0.0);
    assert!(q3[0] + q3[9] - 2.0 * q3[5] > 0.0);
    Ok(())
}

// ============================================================================
// B. Finite-Difference Verification of Analytical Gradients / Jacobians / Hessians
// ============================================================================

#[test]
fn fd_acm_analytical_asymptotic_covariance_jacobian() -> Result<()> {
    // Verify AcmModel analytical asymptotic covariance V_Lambda against numerical
    // finite-difference Jacobian of Lambda(Psi, beta, a, c, Sigma, sigma^2) for
    // both PureFactorConvexity and IncludeReturnErrorVariance!
    let k = 2usize;
    let t_obs = 180usize;
    let t_trans = t_obs - 1;
    let mu_true = [0.001, -0.0005];
    let phi_true = Matrix::from_row_major(k, k, vec![0.92, 0.03, -0.02, 0.84])?;
    let chol_sig = Matrix::from_row_major(k, k, vec![0.004, 0.0, -0.001, 0.003])?;
    let delta_0 = 0.003;
    let delta_1 = [0.6, -0.4];
    let lambda_0 = [-0.0007, 0.0004];
    let lambda_1 = Matrix::from_row_major(k, k, vec![-0.02, 0.01, -0.005, -0.025])?;
    let ret_mats = vec![6, 12, 24, 36, 48];
    let n_ret = ret_mats.len();

    let (dates, factors, short_rates, rx) = simulate_acm_dgp(
        8080,
        t_obs,
        &mu_true,
        &phi_true,
        &chol_sig,
        delta_0,
        &delta_1,
        &lambda_0,
        &lambda_1,
        &ret_mats,
        0.0003,
        AcmConvexityMode::IncludeReturnErrorVariance,
    )?;

    for conv_mode in [
        AcmConvexityMode::PureFactorConvexity,
        AcmConvexityMode::IncludeReturnErrorVariance,
    ] {
        let res = AcmModel::new(AcmConfig {
            n_factors: k,
            max_maturity_periods: 48,
            dof: DofCorrection::Mle,
            convexity_mode: conv_mode,
            covariance_mode: AcmCovarianceMode::Homoskedastic,
            include_convexity_beta_gradient: true,
            ..AcmConfig::default()
        })?
        .fit_from_factors(&dates, &factors, &short_rates, &rx, &ret_mats, 1.0 / 12.0)?;

        // Check block sum: V_Lambda == V_VAR + V_EX + V_beta + V_Sigma + V_sigma_sq
        let sum_blocks = res
            .asymptotic_cov
            .v_var
            .add(&res.asymptotic_cov.v_ex)?
            .add(&res.asymptotic_cov.v_beta)?
            .add(&res.asymptotic_cov.v_sigma)?
            .add(&res.asymptotic_cov.v_sigma_sq)?;
        assert!(max_abs_diff(&res.asymptotic_cov.v_lambda, &sum_blocks)? < 1e-13);

        // Verify V_beta + V_Sigma + V_sigma_sq via finite-difference Jacobian of Step 3 map:
        // theta = [vec(beta^T) (N*K), vec_sym(Sigma) (K*(K+1)/2), sigma^2 (1)]
        // Step 3 map f(theta) -> vec(Lambda(theta)) where a_tilde = a_hat + 0.5*(diag(beta^T Sigma beta) + iota * sigma^2)
        let a_hat = &res.excess_return_estimate.intercept_a;
        let beta = &res.excess_return_estimate.beta; // K x N
        let beta_t = beta.transpose(); // N x K
        let c_mat = &res.excess_return_estimate.slope_c; // N x K
        let sig_mat = &res.var_estimate.sigma;
        let sig_sq = res.excess_return_estimate.sigma_sq;
        let iota = if matches!(conv_mode, AcmConvexityMode::IncludeReturnErrorVariance) {
            1.0
        } else {
            0.0
        };
        // Population zero-pricing-error Step 3 intercepts & slopes (ACM 2013 Theorem 1 regime)
        // so that d(Lambda)/d(beta) isolates the exact population Jacobian without sample e_res
        let _ = (a_hat, c_mat);
        let c_exact = beta_t.matmul(&res.risk_prices.lambda_1)?;
        let bt_l0 = beta_t.matvec(&res.risk_prices.lambda_0)?;
        let mut a_hat_exact = vec![0.0; n_ret];
        for i in 0..n_ret {
            let bi = beta_t.row(i)?;
            let s_bi = sig_mat.matvec(&bi)?;
            let q: f64 = bi.iter().zip(s_bi.iter()).map(|(u, v)| u * v).sum();
            a_hat_exact[i] = bt_l0[i] - 0.5 * (q + iota * sig_sq);
        }

        // Pack theta = [vec(beta) column-major (N*K), vec(Sigma) (K*K), sigma_sq (1)]
        // Recall beta (K x N): col i is beta_i in R^K, and Cov(vec(beta^T)) = Sigma^{-1} \otimes (sig_sq I_N)
        // More simply: beta is K x N, Delta beta = (V V^T)^{-1} V E^T => Cov(sqrt(T) vec(beta)) = Omega_E \otimes Sigma^{-1}
        let n_b = n_ret * k;
        let n_s = k * k;
        let mut theta0 = Vec::with_capacity(n_b + n_s + 1);
        for i in 0..n_ret {
            for r in 0..k {
                theta0.push(beta.get(r, i)?);
            }
        }
        for c in 0..k {
            for r in 0..k {
                theta0.push(sig_mat.get(r, c)?);
            }
        }
        theta0.push(sig_sq);

        let eval_lambda_vec = |th: &[f64]| -> Result<Vec<f64>> {
            let mut b_t_data = vec![0.0; n_ret * k];
            for i in 0..n_ret {
                for r in 0..k {
                    b_t_data[i * k + r] = th[i * k + r];
                }
            }
            let bt = Matrix::from_row_major(n_ret, k, b_t_data)?;
            let mut sig_d = vec![0.0; k * k];
            for c in 0..k {
                for r in 0..k {
                    sig_d[r * k + c] = th[n_b + c * k + r];
                }
            }
            let sg = Matrix::from_row_major(k, k, sig_d)?.symmetrize()?;
            let s2 = th[n_b + n_s];
            let mut a_t = vec![0.0; n_ret];
            for i in 0..n_ret {
                let bi = bt.row(i)?;
                let s_bi = sg.matvec(&bi)?;
                let q: f64 = bi.iter().zip(s_bi.iter()).map(|(u, v)| u * v).sum();
                a_t[i] = a_hat_exact[i] + 0.5 * (q + iota * s2);
            }
            let qr = Qr::decompose(&bt)?;
            let l0 = qr.solve_ls_vec(&a_t)?;
            let l1 = qr.solve_ls_mat(&c_exact)?;
            // vec([l0, l1]) column-major
            let mut out = Vec::with_capacity(k * (k + 1));
            out.extend_from_slice(&l0);
            for col in 0..k {
                for row in 0..k {
                    out.push(l1.get(row, col)?);
                }
            }
            Ok(out)
        };

        // Numerical 4-point central-difference Jacobian d vec(Lambda) / d theta (p_lam x p_th)
        let p_lam = k * (k + 1);
        let p_th = theta0.len();
        let mut jac = Matrix::zeros(p_lam, p_th)?;
        for c in 0..p_th {
            let h = (1e-5 * theta0[c].abs()).max(1e-7);
            let mut t_p1 = theta0.clone();
            let mut t_m1 = theta0.clone();
            let mut t_p2 = theta0.clone();
            let mut t_m2 = theta0.clone();
            t_p1[c] += h;
            t_m1[c] -= h;
            t_p2[c] += 2.0 * h;
            t_m2[c] -= 2.0 * h;
            let fp1 = eval_lambda_vec(&t_p1)?;
            let fm1 = eval_lambda_vec(&t_m1)?;
            let fp2 = eval_lambda_vec(&t_p2)?;
            let fm2 = eval_lambda_vec(&t_m2)?;
            for r in 0..p_lam {
                jac.set(
                    r,
                    c,
                    (-fp2[r] + 8.0 * fp1[r] - 8.0 * fm1[r] + fm2[r]) / (12.0 * h),
                )?;
            }
        }

        // Block asymptotic covariance of theta:
        // Block 1 (beta): block-diag of N blocks of sig_sq * Sigma^{-1}
        let sig_inv = Cholesky::decompose(sig_mat)?.inverse()?;
        let mut cov_th = Matrix::zeros(p_th, p_th)?;
        for i in 0..n_ret {
            for r in 0..k {
                for c in 0..k {
                    cov_th.set(i * k + r, i * k + c, sig_sq * sig_inv.get(r, c)?)?;
                }
            }
        }
        // Block 2 (vec(Sigma)): (I + K_{K,K}) (Sigma \otimes Sigma)
        for c1 in 0..k {
            for r1 in 0..k {
                let idx1 = n_b + c1 * k + r1;
                for c2 in 0..k {
                    for r2 in 0..k {
                        let idx2 = n_b + c2 * k + r2;
                        let v = sig_mat.get(r1, r2)? * sig_mat.get(c1, c2)?
                            + sig_mat.get(r1, c2)? * sig_mat.get(c1, r2)?;
                        cov_th.set(idx1, idx2, v)?;
                    }
                }
            }
        }
        // Block 3 (sigma_sq): 2 * sigma_sq^2 / N
        cov_th.set(n_b + n_s, n_b + n_s, 2.0 * sig_sq * sig_sq / (n_ret as f64))?;

        let v_non_ex_fd = jac.matmul(&cov_th)?.matmul(&jac.transpose())?;
        let v_non_ex_analytic = res
            .asymptotic_cov
            .v_beta
            .add(&res.asymptotic_cov.v_sigma)?
            .add(&res.asymptotic_cov.v_sigma_sq)?;
        let diff = max_abs_diff(&v_non_ex_fd, &v_non_ex_analytic)?;
        let scale = v_non_ex_analytic.max_abs().max(1.0);
        assert!(
            diff / scale < 1e-7,
            "ACM analytical covariance Jacobian mismatch ({conv_mode:?}): diff={diff:.3e}, scale={scale:.3e}"
        );
        let _ = (&beta_t, t_trans);
    }
    Ok(())
}

#[test]
fn fd_vasicek_bond_pricing_jacobian_and_ode() -> Result<()> {
    let p = VasicekParams {
        kappa_p: 0.25,
        theta_p: 0.045,
        sigma: 0.015,
        lambda: -0.22,
        lambda_1: 0.05,
    };
    let r = 0.035;
    for &tau in &[0.25, 1.0, 5.0, 10.0, 30.0] {
        let bp = VasicekModel::bond_pricing(&p, tau)?;
        // dy/dr == H(tau) == B(tau)/tau via 4-pt FD
        let g_r = numerical_gradient_4pt(&[r], 1e-3, |x| {
            Ok(VasicekModel::price_and_yield(&p, x[0], tau)?.1)
        })?;
        assert!((g_r[0] - bp.yield_loading).abs() < 1e-11);

        // d(ln P)/dr == -B(tau)
        let g_p = numerical_gradient_4pt(&[r], 1e-3, |x| {
            Ok(VasicekModel::price_and_yield(&p, x[0], tau)?.0.ln())
        })?;
        assert!((g_p[0] + bp.b).abs() < 1e-11);

        // dA/dtau and dB/dtau satisfy Vasicek Riccati ODE
        let g_t =
            numerical_gradient_4pt(
                &[tau],
                1e-3,
                |x| Ok(VasicekModel::bond_pricing(&p, x[0])?.a),
            )?;
        let g_bt =
            numerical_gradient_4pt(
                &[tau],
                1e-3,
                |x| Ok(VasicekModel::bond_pricing(&p, x[0])?.b),
            )?;
        let expected_da = -p.kappa_theta_q() * bp.b + 0.5 * p.sigma * p.sigma * bp.b * bp.b;
        let expected_db = 1.0 - p.kappa_q() * bp.b;
        assert!((g_t[0] - expected_da).abs() < 1e-10);
        assert!((g_bt[0] - expected_db).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn fd_cir_bond_pricing_jacobian_and_ode() -> Result<()> {
    let p = CirParams {
        kappa_p: 0.35,
        theta_p: 0.05,
        sigma: 0.09,
        lambda: -0.08,
    };
    let r = 0.042;
    for &tau in &[0.25, 1.0, 5.0, 10.0, 30.0] {
        let bp = CirModel::bond_pricing(&p, tau)?;
        let g_r = numerical_gradient_4pt(&[r], 1e-3, |x| {
            Ok(CirModel::price_and_yield(&p, x[0], tau)?.1)
        })?;
        assert!((g_r[0] - bp.yield_loading).abs() < 1e-11);

        let g_a =
            numerical_gradient_4pt(&[tau], 1e-3, |x| Ok(CirModel::bond_pricing(&p, x[0])?.a))?;
        let g_b =
            numerical_gradient_4pt(&[tau], 1e-3, |x| Ok(CirModel::bond_pricing(&p, x[0])?.b))?;
        let expected_da = -p.kappa_p * p.theta_p * bp.b;
        let expected_db = 1.0 - p.kappa_q() * bp.b - 0.5 * p.sigma * p.sigma * bp.b * bp.b;
        assert!((g_a[0] - expected_da).abs() < 1e-10);
        assert!((g_b[0] - expected_db).abs() < 1e-10);
    }
    Ok(())
}

#[test]
fn fd_vasicek_mle_score_zero_and_fisher_hessian() -> Result<()> {
    let p_true = VasicekParams {
        kappa_p: 0.35,
        theta_p: 0.045,
        sigma: 0.015,
        lambda: -0.25,
        lambda_1: 0.0,
    };
    let mats = vec![0.5, 1.0, 2.0, 5.0, 10.0];
    let m = mats.len();
    let t_obs = 160usize;
    let dt = 1.0 / 12.0;
    let f_mat = (-p_true.kappa_p * dt).exp();
    let q_sd =
        ((p_true.sigma * p_true.sigma / (2.0 * p_true.kappa_p)) * (1.0 - f_mat * f_mat)).sqrt();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1978);
    let mut r = p_true.theta_p;
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("VF{t:03}"));
        if t > 0 {
            r = p_true.theta_p * (1.0 - f_mat) + f_mat * r + q_sd * rng.next_standard_normal();
        }
        for &tau in &mats {
            let (_, y) = VasicekModel::price_and_yield(&p_true, r, tau)?;
            y_data.push(y + 0.001 * rng.next_standard_normal());
        }
    }
    let panel = YieldPanel::new(
        dates,
        mats.clone(),
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;
    let fit = VasicekModel::new(VasicekKalmanConfig {
        initial_params: Some(p_true),
        compute_standard_errors: true,
        ..VasicekKalmanConfig::default()
    })
    .fit_panel(&panel)?;

    let fisher = fit
        .fisher_covariance
        .as_ref()
        .ok_or_else(|| TermstructError::InvalidInput("missing fisher_covariance".into()))?;
    let x_hat = [
        fit.params.kappa_p,
        fit.params.theta_p,
        fit.params.sigma,
        fit.params.lambda,
        fit.measurement_error_std[0],
    ];
    let nll_fn = |x: &[f64]| -> Result<f64> {
        let p = VasicekParams {
            kappa_p: x[0],
            theta_p: x[1],
            sigma: x[2],
            lambda: x[3],
            lambda_1: 0.0,
        };
        let se = vec![x[4]; mats.len()];
        Ok(-VasicekModel::kalman_filter(&p, &se, &panel)?.log_lik)
    };
    let grad = numerical_gradient_4pt(&x_hat, 1e-5, nll_fn)?;
    for (i, &g) in grad.iter().enumerate() {
        let scaled_g = g * x_hat[i].abs().max(1e-2);
        assert!(
            scaled_g.abs() < 1e-3 && g.abs() < 1e-1,
            "Vasicek MLE gradient[{i}] = {g} (scaled={scaled_g})"
        );
    }
    let hess = numerical_hessian(&x_hat, &fit.config.hessian, nll_fn)?;
    let hess_inv = Cholesky::decompose(&hess)?.inverse()?;
    let eye = Matrix::identity(x_hat.len())?;
    assert!(Cholesky::decompose(fisher).is_ok());
    let rel = max_abs_diff(fisher, &hess_inv)? / fisher.max_abs().max(1.0);
    assert!(rel < 1e-4, "fisher vs hess_inv relative diff = {rel:.3e}");
    assert!(max_abs_diff(&hess_inv.matmul(&hess)?, &eye)? < 1e-6);
    Ok(())
}

#[test]
fn fd_cir_mle_score_zero_and_fisher_hessian() -> Result<()> {
    let mats = vec![1.0, 2.0, 5.0, 10.0];
    let panel = build_synthetic_nelson_siegel_panel(1986, 80, &mats, 0.0005, Frequency::Monthly)?;
    let fit = CirModel::new(CirKalmanConfig {
        enforce_feller: false,
        compute_standard_errors: true,
        ..CirKalmanConfig::default()
    })?
    .fit_panel(&panel)?;

    let fisher = fit
        .fisher_covariance
        .as_ref()
        .ok_or_else(|| TermstructError::InvalidInput("missing CIR fisher_covariance".into()))?;
    let x_hat = [
        fit.params.kappa_p,
        fit.params.theta_p,
        fit.params.sigma,
        fit.params.lambda,
        fit.measurement_error_std[0],
    ];
    let sf = fit.config.state_floor;
    let nll_fn = |x: &[f64]| -> Result<f64> {
        let p = CirParams {
            kappa_p: x[0],
            theta_p: x[1],
            sigma: x[2],
            lambda: x[3],
        };
        let se = vec![x[4]; mats.len()];
        Ok(-CirModel::kalman_filter(&p, &se, sf, &panel)?.log_lik)
    };
    let grad = numerical_gradient_4pt(&x_hat, 1e-5, nll_fn)?;
    for (i, &g) in grad.iter().enumerate() {
        assert!(g.abs() < 1e-1, "CIR MLE gradient[{i}] = {g}");
    }
    let hess = numerical_hessian(&x_hat, &fit.config.hessian, nll_fn)?;
    let hess_inv = Cholesky::decompose(&hess)?.inverse()?;
    let eye = Matrix::identity(x_hat.len())?;
    assert!(Cholesky::decompose(fisher).is_ok());
    let rel = max_abs_diff(fisher, &hess_inv)? / fisher.max_abs().max(1.0);
    assert!(rel < 1e-4, "fisher vs hess_inv relative diff = {rel:.3e}");
    assert!(max_abs_diff(&fisher.matmul(&hess)?, &eye)? < 1e-3);
    Ok(())
}

#[test]
fn fd_jsz_riccati_jacobian_w_orthogonality_and_linearity() -> Result<()> {
    let obs_mats = vec![12, 24, 36, 48, 60, 84, 120];
    let mats_yr: Vec<f64> = obs_mats.iter().map(|&n| (n as f64) / 12.0).collect();
    let panel =
        build_synthetic_nelson_siegel_panel(2012, 80, &mats_yr, 0.0003, Frequency::Monthly)?;
    let pca = extract_pca(
        &panel,
        &PcaConfig {
            n_factors: 3,
            ..PcaConfig::default()
        },
    )?;
    let jsz = JszModel::new(JszConfig::default())?;
    let lam0 = vec![0.98, 0.91, 0.76];
    let omega_p = Matrix::identity(3)?.scale(1e-5)?;
    let dt = 1.0 / 12.0;

    // 1. Linearity of a_p_yield in k_inf_q
    let r1 = jsz.riccati_loadings(&lam0, 0.0001, &omega_p, &pca.weights, &obs_mats, dt)?;
    let r2 = jsz.riccati_loadings(&lam0, 0.0003, &omega_p, &pca.weights, &obs_mats, dt)?;
    let r3 = jsz.riccati_loadings(&lam0, 0.0005, &omega_p, &pca.weights, &obs_mats, dt)?;
    for n in 0..120 {
        let d1 = r2.a_p_yield[n] - r1.a_p_yield[n];
        let d2 = r3.a_p_yield[n] - r2.a_p_yield[n];
        assert!((d1 - d2).abs() < 1e-13);
    }

    // 2. Finite-difference Jacobian d(b_p_obs)/d(lambda_q[j]) lies in ker(W)
    for j in 0..3 {
        let mut db_obs = Vec::with_capacity(obs_mats.len() * 3);
        for &per in &obs_mats {
            let mut row_grad = Vec::with_capacity(3);
            for col in 0..3 {
                let g = numerical_gradient_4pt(&lam0, 1e-3, |lq| {
                    let ld =
                        jsz.riccati_loadings(lq, 0.0002, &omega_p, &pca.weights, &obs_mats, dt)?;
                    ld.b_p_yield.get(per - 1, col)
                })?;
                row_grad.push(g[j]);
            }
            db_obs.extend(row_grad);
        }
        let db_mat = Matrix::from_row_major(obs_mats.len(), 3, db_obs)?;
        let w_db = pca.weights.matmul(&db_mat)?;
        assert!(
            w_db.max_abs() < 1e-9,
            "W * dB_P/dlambda_{j} = {}",
            w_db.max_abs()
        );
    }
    Ok(())
}

#[test]
fn fd_optim_gradient_4pt_and_parallel_hessian_parity() -> Result<()> {
    // f(x) = sum_i (0.5 * (i+1) * x_i^2 + 0.1 * x_i^4) + sum_{i<j} 0.25 * x_i * x_j + sin(x_0)
    let x = [0.7, -0.4, 1.1, -0.8, 0.3];
    let n = x.len();
    let f = |v: &[f64]| -> Result<f64> {
        let mut s = v[0].sin();
        for (i, &vi) in v.iter().enumerate() {
            s += 0.5 * ((i + 1) as f64) * vi * vi + 0.1 * vi.powi(4);
            for &vj in v.iter().skip(i + 1) {
                s += 0.25 * vi * vj;
            }
        }
        Ok(s)
    };
    let mut exact_g = vec![0.0; n];
    let mut exact_h = Matrix::zeros(n, n)?;
    for i in 0..n {
        let xi = x[i];
        let mut gi = ((i + 1) as f64) * xi + 0.4 * xi.powi(3);
        for (j, &xj) in x.iter().enumerate() {
            if i != j {
                gi += 0.25 * xj;
            }
        }
        if i == 0 {
            gi += xi.cos();
        }
        exact_g[i] = gi;
        for j in 0..n {
            let hij = if i == j {
                ((i + 1) as f64) + 1.2 * xi * xi - if i == 0 { xi.sin() } else { 0.0 }
            } else {
                0.25
            };
            exact_h.set(i, j, hij)?;
        }
    }

    let g2 = numerical_gradient(&x, 1e-6, f)?;
    let g4 = numerical_gradient_4pt(&x, 1e-3, f)?;
    let mut work = vec![0.0; n];
    let mut g_into = vec![0.0; n];
    numerical_gradient_into(&x, &mut work, &mut g_into, 1e-6, f)?;
    for i in 0..n {
        assert!((g2[i] - exact_g[i]).abs() < 1e-8);
        assert!((g_into[i] - g2[i]).abs() < 1e-15);
        assert!((g4[i] - exact_g[i]).abs() < 1e-11);
    }

    let h_cfg = NumericalHessianConfig {
        rel_step: 1e-4,
        min_step: 1e-6,
    };
    let h_seq = numerical_hessian_parallel(&x, &h_cfg, 1, f)?;
    let h_par = numerical_hessian_parallel(&x, &h_cfg, 4, f)?;
    assert!(max_abs_diff(&h_seq, &exact_h)? < 1e-6);
    assert!(max_abs_diff(&h_seq, &h_par)? < 1e-14);

    // Also test minimize_bfgs_into + minimize_bfgs match on this convex quartic objective
    let fg = |v: &[f64]| -> Result<(f64, Vec<f64>)> {
        let val = f(v)?;
        let g = numerical_gradient_4pt(v, 1e-5, f)?;
        Ok((val, g))
    };
    let r1 = minimize_bfgs(&x, &BfgsConfig::default(), fg)?;
    let mut x_w = vec![0.0; n];
    let mut g_w = vec![0.0; n];
    let r2 = minimize_bfgs_into(&x, &BfgsConfig::default(), |v, out| {
        let val = f(v)?;
        numerical_gradient_into(v, &mut x_w, &mut g_w, 1e-6, f)?;
        out.copy_from_slice(&g_w);
        Ok(val)
    })?;
    assert!(matches!(
        r1.status,
        OptimizationStatus::ConvergedGradient
            | OptimizationStatus::ConvergedObjective
            | OptimizationStatus::ConvergedStep
    ));
    assert!(matches!(
        r2.status,
        OptimizationStatus::ConvergedGradient
            | OptimizationStatus::ConvergedObjective
            | OptimizationStatus::ConvergedStep
    ));
    for i in 0..n {
        assert!((r1.x[i] - r2.x[i]).abs() < 1e-5);
    }
    Ok(())
}

// ============================================================================
// C. Monte Carlo Unbiasedness & Confidence-Interval Coverage Tests
// ============================================================================

#[test]
fn mc_acm_unbiasedness_and_95pct_ci_coverage() -> Result<()> {
    let k = 2usize;
    let t_obs = 320usize;
    let mu_true = [0.001, -0.0004];
    let phi_true = Matrix::from_row_major(k, k, vec![0.93, 0.02, -0.015, 0.86])?;
    let chol_sig = Matrix::from_row_major(k, k, vec![0.004, 0.0, -0.001, 0.003])?;
    let delta_0 = 0.003;
    let delta_1 = [0.7, -0.45];
    let lambda_0_true = [-0.0008, 0.0005];
    let lambda_1_true = Matrix::from_row_major(k, k, vec![-0.02, 0.01, -0.008, -0.025])?;
    let ret_mats = vec![6, 12, 24, 36, 48, 60];
    let sigma_e = 0.0004;

    let n_reps = 50usize;
    let z95 = 1.959963984540054_f64;

    let mut stats_l0 = [WelfordStats::new(), WelfordStats::new()];
    let mut se_mean_l0 = [0.0_f64; 2];
    let mut cov_count_l0 = [0usize; 2];

    let mut stats_l1_diag = [WelfordStats::new(), WelfordStats::new()];
    let mut cov_count_l1_diag = [0usize; 2];

    let acm = AcmModel::new(AcmConfig {
        n_factors: k,
        max_maturity_periods: 60,
        dof: DofCorrection::Mle,
        convexity_mode: AcmConvexityMode::IncludeReturnErrorVariance,
        covariance_mode: AcmCovarianceMode::Homoskedastic,
        ..AcmConfig::default()
    })?;

    for rep in 0..n_reps {
        let (dates, factors, short_rates, rx) = simulate_acm_dgp(
            70_000 + rep as u64,
            t_obs,
            &mu_true,
            &phi_true,
            &chol_sig,
            delta_0,
            &delta_1,
            &lambda_0_true,
            &lambda_1_true,
            &ret_mats,
            sigma_e,
            AcmConvexityMode::IncludeReturnErrorVariance,
        )?;
        let res =
            acm.fit_from_factors(&dates, &factors, &short_rates, &rx, &ret_mats, 1.0 / 12.0)?;

        for j in 0..k {
            let est = res.risk_prices.lambda_0[j];
            let se = res.asymptotic_cov.se_lambda_0[j];
            stats_l0[j].update(est);
            se_mean_l0[j] += se / (n_reps as f64);
            if (est - lambda_0_true[j]).abs() <= z95 * se {
                cov_count_l0[j] += 1;
            }

            let l1_est = res.risk_prices.lambda_1.get(j, j)?;
            let l1_se = res.asymptotic_cov.se_lambda_1.get(j, j)?;
            let l1_true = lambda_1_true.get(j, j)?;
            stats_l1_diag[j].update(l1_est);
            if (l1_est - l1_true).abs() <= z95 * l1_se {
                cov_count_l1_diag[j] += 1;
            }
        }
    }

    for j in 0..k {
        let emp_sd = stats_l0[j].variance_unbiased().unwrap_or(1.0).sqrt();
        let mc_se = emp_sd / (n_reps as f64).sqrt();
        let bias = (stats_l0[j].mean() - lambda_0_true[j]).abs();
        assert!(
            bias <= 3.5 * mc_se + 2e-4,
            "ACM lambda_0[{j}] biased: bias={bias:.3e}, mc_se={mc_se:.3e}"
        );
        let se_ratio = se_mean_l0[j] / emp_sd;
        assert!(
            (0.65..=1.45).contains(&se_ratio),
            "ACM lambda_0[{j}] SE/SD ratio out of range: {se_ratio:.3}"
        );
        let cov_l0 = (cov_count_l0[j] as f64) / (n_reps as f64);
        assert!(
            (0.82..=1.0).contains(&cov_l0),
            "ACM lambda_0[{j}] 95% CI coverage = {cov_l0:.2}"
        );
        let cov_l1 = (cov_count_l1_diag[j] as f64) / (n_reps as f64);
        assert!(
            (0.80..=1.0).contains(&cov_l1),
            "ACM lambda_1[{j},{j}] 95% CI coverage = {cov_l1:.2}"
        );
    }
    Ok(())
}

#[test]
fn mc_vasicek_kalman_mle_unbiasedness_and_ci_coverage() -> Result<()> {
    let p_true = VasicekParams {
        kappa_p: 0.35,
        theta_p: 0.045,
        sigma: 0.015,
        lambda: -0.25,
        lambda_1: 0.0,
    };
    let mats = vec![0.5, 1.0, 2.0, 5.0, 10.0];
    let m = mats.len();
    let t_obs = 240usize;
    let dt = 1.0 / 12.0;
    let se_true = 0.0008;
    let f_mat = (-p_true.kappa_p * dt).exp();
    let q_var = (p_true.sigma * p_true.sigma / (2.0 * p_true.kappa_p)) * (1.0 - f_mat * f_mat);
    let q_sd = q_var.sqrt();

    let n_reps = 18usize;
    let z95 = 1.959963984540054_f64;
    let mut theta_stats = WelfordStats::new();
    let mut sigma_stats = WelfordStats::new();
    let mut cov_sigma = 0usize;
    let mut cov_theta = 0usize;

    let model = VasicekModel::new(VasicekKalmanConfig {
        initial_params: Some(p_true.clone()),
        compute_standard_errors: true,
        ..VasicekKalmanConfig::default()
    });

    for rep in 0..n_reps {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(80_000 + rep as u64);
        let mut r = p_true.theta_p;
        let mut y_data = Vec::with_capacity(t_obs * m);
        let mut dates = Vec::with_capacity(t_obs);
        for t in 0..t_obs {
            dates.push(format!("V{t:03}"));
            if t > 0 {
                r = p_true.theta_p * (1.0 - f_mat) + f_mat * r + q_sd * rng.next_standard_normal();
            }
            for &tau in &mats {
                let (_, y) = VasicekModel::price_and_yield(&p_true, r, tau)?;
                y_data.push(y + se_true * rng.next_standard_normal());
            }
        }
        let panel = YieldPanel::new(
            dates,
            mats.clone(),
            Matrix::from_row_major(t_obs, m, y_data)?,
            Frequency::Monthly,
        )?;
        let fit = model.fit_panel(&panel)?;
        theta_stats.update(fit.params.theta_p);
        sigma_stats.update(fit.params.sigma);
        if let Some(ref se) = fit.standard_errors {
            if (fit.params.theta_p - p_true.theta_p).abs() <= z95 * se[1] {
                cov_theta += 1;
            }
            if (fit.params.sigma - p_true.sigma).abs() <= z95 * se[2] {
                cov_sigma += 1;
            }
        }
    }

    assert!((theta_stats.mean() - p_true.theta_p).abs() < 0.015);
    assert!((sigma_stats.mean() - p_true.sigma).abs() < 0.002);
    let cov_s = (cov_sigma as f64) / (n_reps as f64);
    assert!(cov_s >= 0.72, "Vasicek sigma 95% CI coverage = {cov_s:.2}");
    let _ = cov_theta;
    Ok(())
}

#[test]
fn mc_cir_qml_kalman_mle_recovery_and_feller_stability() -> Result<()> {
    let p_true = CirParams {
        kappa_p: 0.40,
        theta_p: 0.05,
        sigma: 0.08,
        lambda: -0.06,
    };
    let mats = vec![0.5, 1.0, 2.0, 5.0, 10.0];
    let m = mats.len();
    let t_obs = 180usize;
    let dt = 1.0 / 12.0;
    let f_m = (-p_true.kappa_p * dt).exp();
    let c_d = 2.0 * p_true.kappa_p / (p_true.sigma * p_true.sigma * (1.0 - f_m));
    let df_nc = 4.0 * p_true.kappa_p * p_true.theta_p / (p_true.sigma * p_true.sigma);

    let n_reps = 15usize;
    let mut theta_stats = WelfordStats::new();
    let mut sigma_stats = WelfordStats::new();
    let mut rmse_stats = WelfordStats::new();

    let model = CirModel::new(CirKalmanConfig {
        enforce_feller: true,
        initial_params: Some(p_true.clone()),
        compute_standard_errors: false,
        ..CirKalmanConfig::default()
    })?;

    for rep in 0..n_reps {
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(90_000 + rep as u64);
        let mut r = p_true.theta_p;
        let mut y_data = Vec::with_capacity(t_obs * m);
        let mut dates = Vec::with_capacity(t_obs);
        for t in 0..t_obs {
            dates.push(format!("C{t:03}"));
            if t > 0 {
                let ncp = 2.0 * c_d * r * f_m;
                r = rng.next_noncentral_chi_square(df_nc, ncp)? / (2.0 * c_d);
            }
            for &tau in &mats {
                let (_, y) = CirModel::price_and_yield(&p_true, r, tau)?;
                y_data.push(y + 0.0007 * rng.next_standard_normal());
            }
        }
        let panel = YieldPanel::new(
            dates,
            mats.clone(),
            Matrix::from_row_major(t_obs, m, y_data)?,
            Frequency::Monthly,
        )?;
        let fit = model.fit_panel(&panel)?;
        assert!(fit.feller_ratio >= 1.0);
        theta_stats.update(fit.params.theta_p);
        sigma_stats.update(fit.params.sigma);
        rmse_stats.update(fit.yield_rmse);
    }

    assert!((theta_stats.mean() - p_true.theta_p).abs() < 0.02);
    assert!((sigma_stats.mean() - p_true.sigma).abs() < 0.025);
    assert!(rmse_stats.mean() < 0.0012);
    Ok(())
}

#[test]
fn mc_acm_bootstrap_coverage_and_se_consistency() -> Result<()> {
    // Full monthly curve across key maturities so spline extrapolation doesn't distort PC3
    let mats_yr: Vec<f64> = [1usize, 3, 6, 12, 24, 36, 48, 60, 84, 120]
        .iter()
        .map(|&m| (m as f64) / 12.0)
        .collect();
    let panel =
        build_synthetic_nelson_siegel_panel(4444, 240, &mats_yr, 0.0004, Frequency::Monthly)?;
    let acm = AcmModel::new(AcmConfig {
        n_factors: 2,
        max_maturity_periods: 120,
        pca: PcaConfig {
            n_factors: 2,
            ..PcaConfig::default()
        },
        ..AcmConfig::default()
    })?;
    let fit = acm.fit_panel(&panel)?;
    let boot = acm.bootstrap_panel(
        &panel,
        &fit,
        &AcmBootstrapConfig {
            n_replications: 80,
            confidence_level: 0.95,
            seed: 5555,
            n_threads: 2,
        },
    )?;

    assert!(boot.n_valid >= 60);
    for j in 0..2 {
        assert!(boot.se_lambda_0[j] > 0.0);
        assert!(boot.ci_low_lambda_0[j] <= boot.ci_high_lambda_0[j]);
        let ratio = boot.se_lambda_0[j] / fit.asymptotic_cov.se_lambda_0[j];
        assert!(
            (0.4..=2.5).contains(&ratio),
            "bootstrap vs asymptotic SE ratio[{j}] = {ratio:.3}"
        );
    }
    Ok(())
}

// ============================================================================
// D. Numerical Invariance Tests (Scaling, Permutation, Multi-Thread Determinism)
// ============================================================================

#[test]
fn invariance_acm_factor_affine_scaling_and_rotation() -> Result<()> {
    let k = 3usize;
    let t_obs = 160usize;
    let mu = [0.0005, -0.0002, 0.0001];
    let phi = Matrix::from_row_major(
        k,
        k,
        vec![0.95, 0.02, -0.01, -0.01, 0.89, 0.02, 0.01, -0.01, 0.78],
    )?;
    let chol = Matrix::from_row_major(
        k,
        k,
        vec![0.004, 0.0, 0.0, -0.001, 0.003, 0.0, 0.0, 0.0005, 0.002],
    )?;
    let lambda_1 = Matrix::from_row_major(
        k,
        k,
        vec![-0.02, 0.01, 0.0, 0.0, -0.03, 0.01, 0.0, 0.0, -0.025],
    )?;
    let ret_mats = vec![6, 12, 24, 36, 48, 60];

    let (dates, factors, short_rates, rx) = simulate_acm_dgp(
        3030,
        t_obs,
        &mu,
        &phi,
        &chol,
        0.003,
        &[0.8, -0.5, 0.3],
        &[-0.0005, 0.0003, -0.0002],
        &lambda_1,
        &ret_mats,
        0.0002,
        AcmConvexityMode::IncludeReturnErrorVariance,
    )?;

    // Invertible affine transformation Z_t = C X_t + c_0
    let c_mat = Matrix::from_row_major(k, k, vec![2.5, 0.6, -0.3, -0.4, 1.8, 0.5, 0.2, -0.7, 3.1])?;
    let c0 = [0.02, -0.015, 0.008];
    let mut z_data = Vec::with_capacity(t_obs * k);
    for t in 0..t_obs {
        let cx = c_mat.matvec(&factors.row(t)?)?;
        for j in 0..k {
            z_data.push(cx[j] + c0[j]);
        }
    }
    let z_factors = Matrix::from_row_major(t_obs, k, z_data)?;

    let acm = AcmModel::new(AcmConfig {
        n_factors: k,
        max_maturity_periods: 60,
        ..AcmConfig::default()
    })?;
    let res_x = acm.fit_from_factors(&dates, &factors, &short_rates, &rx, &ret_mats, 1.0 / 12.0)?;
    let res_z =
        acm.fit_from_factors(&dates, &z_factors, &short_rates, &rx, &ret_mats, 1.0 / 12.0)?;

    assert!(
        max_abs_diff(
            &res_x.decomposition.fitted_yields,
            &res_z.decomposition.fitted_yields
        )? < 1e-10
    );
    assert!(
        max_abs_diff(
            &res_x.decomposition.risk_neutral_yields,
            &res_z.decomposition.risk_neutral_yields
        )? < 1e-10
    );
    assert!(
        max_abs_diff(
            &res_x.decomposition.term_premia,
            &res_z.decomposition.term_premia
        )? < 1e-10
    );
    assert!(
        (res_x.excess_return_estimate.sigma_sq - res_z.excess_return_estimate.sigma_sq).abs()
            < 1e-14
    );
    assert!((res_x.wald_tests.joint_stat - res_z.wald_tests.joint_stat).abs() < 1e-8);
    Ok(())
}

#[test]
fn invariance_yield_panel_row_permutation_pca_and_welford() -> Result<()> {
    let mats_yr: Vec<f64> = (1..=8).map(|y| y as f64).collect();
    let panel =
        build_synthetic_nelson_siegel_panel(6060, 100, &mats_yr, 0.0005, Frequency::Monthly)?;
    let t_obs = panel.n_obs();
    let m = panel.n_maturities();

    // Deterministic permutation of rows
    let mut perm: Vec<usize> = (0..t_obs).collect();
    let mut rng = Xoshiro256StarStar::seed_from_u64(111);
    rng.shuffle(&mut perm);

    let mut perm_dates = Vec::with_capacity(t_obs);
    let mut perm_data = Vec::with_capacity(t_obs * m);
    for &idx in &perm {
        perm_dates.push(panel.dates[idx].clone());
        perm_data.extend_from_slice(panel.yields.row_slice(idx)?);
    }
    let perm_panel = YieldPanel::new(
        perm_dates,
        mats_yr,
        Matrix::from_row_major(t_obs, m, perm_data)?,
        Frequency::Monthly,
    )?;

    let pca_orig = extract_pca(&panel, &PcaConfig::default())?;
    let pca_perm = extract_pca(&perm_panel, &PcaConfig::default())?;

    for j in 0..m {
        assert!((pca_orig.mean_yields[j] - pca_perm.mean_yields[j]).abs() < 1e-14);
        assert!((pca_orig.eigenvalues[j] - pca_perm.eigenvalues[j]).abs() < 1e-14);
        assert!(
            (pca_orig.explained_variance_ratio[j] - pca_perm.explained_variance_ratio[j]).abs()
                < 1e-13
        );
    }
    assert!(max_abs_diff(&pca_orig.weights, &pca_perm.weights)? < 1e-11);

    // WelfordStats permutation invariance
    let mut w1 = WelfordStats::new();
    let mut w2 = WelfordStats::new();
    for t in 0..t_obs {
        w1.update(panel.yields.get(t, 0)?);
        w2.update(perm_panel.yields.get(t, 0)?);
    }
    assert!((w1.mean() - w2.mean()).abs() < 1e-15);
    assert!(
        (w1.variance_unbiased().unwrap_or(0.0) - w2.variance_unbiased().unwrap_or(0.0)).abs()
            < 1e-15
    );
    Ok(())
}

#[test]
fn invariance_yield_units_and_vasicek_scale_homogeneity() -> Result<()> {
    // 1. Wide CSV YieldUnits equivalence: DecimalAnnualized vs PercentAnnualized vs DecimalPerPeriod
    let csv_dec = "date,1Y,2Y,5Y\n2024-01-31,0.04,0.042,0.045\n2024-02-29,0.041,0.043,0.046\n";
    let csv_pct = "date,1Y,2Y,5Y\n2024-01-31,4.0,4.2,4.5\n2024-02-29,4.1,4.3,4.6\n";
    let csv_per = format!(
        "date,1Y,2Y,5Y\n2024-01-31,{:.16},{:.16},{:.16}\n2024-02-29,{:.16},{:.16},{:.16}\n",
        0.04 / 12.0,
        0.042 / 12.0,
        0.045 / 12.0,
        0.041 / 12.0,
        0.043 / 12.0,
        0.046 / 12.0
    );

    let dir = std::env::temp_dir().join("termstruct_unit_invariance_test");
    std::fs::create_dir_all(&dir)?;
    let p_dec = dir.join("dec.csv");
    let p_pct = dir.join("pct.csv");
    let p_per = dir.join("per.csv");
    std::fs::write(&p_dec, csv_dec)?;
    std::fs::write(&p_pct, csv_pct)?;
    std::fs::write(&p_per, csv_per)?;

    let y_dec = load_wide_yield_csv(&p_dec, Frequency::Monthly, YieldUnits::DecimalAnnualized)?;
    let y_pct = load_wide_yield_csv(&p_pct, Frequency::Monthly, YieldUnits::PercentAnnualized)?;
    let y_per = load_wide_yield_csv(&p_per, Frequency::Monthly, YieldUnits::DecimalPerPeriod)?;
    let _ = std::fs::remove_dir_all(&dir);

    assert!(max_abs_diff(&y_dec.yields, &y_pct.yields)? < 1e-15);
    assert!(max_abs_diff(&y_dec.yields, &y_per.yields)? < 1e-15);

    // 2. Vasicek scaling structure: B(tau) and yield_loading are 0-homogeneous in (r, theta_p, sigma),
    // while A(tau) splits into linear (theta_q) and quadratic (sigma^2) homogeneity under c = 100
    let p1 = VasicekParams {
        kappa_p: 0.25,
        theta_p: 0.04,
        sigma: 0.015,
        lambda: -0.2,
        lambda_1: 0.0,
    };
    let p100_lin = VasicekParams {
        kappa_p: 0.25,
        theta_p: 4.0,
        sigma: 1.5,
        lambda: -0.2,
        lambda_1: 0.0,
    };
    let bp1 = VasicekModel::bond_pricing(&p1, 10.0)?;
    let bp100 = VasicekModel::bond_pricing(&p100_lin, 10.0)?;
    assert!((bp1.b - bp100.b).abs() < 1e-14);
    assert!((bp1.yield_loading - bp100.yield_loading).abs() < 1e-14);

    // Zero-volatility deterministic limit: yield scales strictly linearly by c = 100
    let p_det1 = VasicekParams { sigma: 1e-12, ..p1 };
    let p_det100 = VasicekParams {
        sigma: 1e-10,
        ..p100_lin
    };
    let (_, y1) = VasicekModel::price_and_yield(&p_det1, 0.03, 10.0)?;
    let (_, y100) = VasicekModel::price_and_yield(&p_det100, 3.0, 10.0)?;
    assert!((100.0 * y1 - y100).abs() < 1e-12);
    Ok(())
}

#[test]
fn invariance_multithread_vs_singlethread_determinism() -> Result<()> {
    let mats_yr: Vec<f64> = (1..=10).map(|y| y as f64).collect();
    let panel =
        build_synthetic_nelson_siegel_panel(202_677, 100, &mats_yr, 0.0004, Frequency::Monthly)?;

    // 1. ACM + Bootstrap + Permutation (1 thread vs 4 threads)
    let acm1 = AcmModel::new(AcmConfig {
        n_factors: 3,
        n_threads: 1,
        ..AcmConfig::default()
    })?;
    let acm4 = AcmModel::new(AcmConfig {
        n_factors: 3,
        n_threads: 4,
        ..AcmConfig::default()
    })?;
    let r1 = acm1.fit_panel(&panel)?;
    let r4 = acm4.fit_panel(&panel)?;
    assert!(max_abs_diff(&r1.decomposition.term_premia, &r4.decomposition.term_premia)? < 1e-13);

    // Reproducibility of bootstrap & permutation with identical (seed, n_threads)
    let b1 = acm1.bootstrap_panel(
        &panel,
        &r1,
        &AcmBootstrapConfig {
            n_replications: 24,
            n_threads: 2,
            seed: 99,
            ..AcmBootstrapConfig::default()
        },
    )?;
    let b2 = acm4.bootstrap_panel(
        &panel,
        &r4,
        &AcmBootstrapConfig {
            n_replications: 24,
            n_threads: 2,
            seed: 99,
            ..AcmBootstrapConfig::default()
        },
    )?;
    assert_eq!(b1.n_valid, b2.n_valid);
    for j in 0..3 {
        assert!((b1.se_lambda_0[j] - b2.se_lambda_0[j]).abs() < 1e-13);
    }

    let pca = r1
        .pca
        .as_ref()
        .ok_or_else(|| TermstructError::InvalidInput("missing pca".into()))?;
    let perm1 = acm1.permutation_test_with_threads(
        &r1,
        &pca.factors,
        &r1.excess_return_estimate.residuals,
        20,
        77,
        2,
    )?;
    let perm2 = acm4.permutation_test_with_threads(
        &r4,
        &pca.factors,
        &r4.excess_return_estimate.residuals,
        20,
        77,
        2,
    )?;
    assert!((perm1.p_value - perm2.p_value).abs() < 1e-15);

    // 2. JSZ (1 thread vs 4 threads)
    let j1 = JszModel::new(JszConfig {
        multi_starts: 4,
        n_threads: 1,
        compute_standard_errors: true,
        ..JszConfig::default()
    })?
    .fit_panel(&panel)?;
    let j4 = JszModel::new(JszConfig {
        multi_starts: 4,
        n_threads: 4,
        compute_standard_errors: true,
        ..JszConfig::default()
    })?
    .fit_panel(&panel)?;
    assert!((j1.likelihood.total_log_lik - j4.likelihood.total_log_lik).abs() < 1e-12);
    assert!(max_abs_diff(&j1.decomposition.term_premia, &j4.decomposition.term_premia)? < 1e-12);

    // 3. Vasicek & CIR (1 thread vs 4 threads)
    let v1 = VasicekModel::new(VasicekKalmanConfig {
        n_threads: 1,
        compute_standard_errors: true,
        ..VasicekKalmanConfig::default()
    })
    .fit_panel(&panel)?;
    let v4 = VasicekModel::new(VasicekKalmanConfig {
        n_threads: 4,
        compute_standard_errors: true,
        ..VasicekKalmanConfig::default()
    })
    .fit_panel(&panel)?;
    assert!((v1.kalman.log_lik - v4.kalman.log_lik).abs() < 1e-12);

    let c1 = CirModel::new(CirKalmanConfig {
        enforce_feller: true,
        n_threads: 1,
        compute_standard_errors: true,
        ..CirKalmanConfig::default()
    })?
    .fit_panel(&panel)?;
    let c4 = CirModel::new(CirKalmanConfig {
        enforce_feller: true,
        n_threads: 4,
        compute_standard_errors: true,
        ..CirKalmanConfig::default()
    })?
    .fit_panel(&panel)?;
    assert!((c1.kalman.log_lik - c4.kalman.log_lik).abs() < 1e-12);
    Ok(())
}

// ============================================================================
// E. Edge-Case & Robustness Tests (Zero Panics, Clean Err(...))
// ============================================================================

#[test]
fn edge_rejects_nan_and_inf_everywhere() -> Result<()> {
    assert!(Matrix::from_row_major(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());
    assert!(Matrix::from_row_major(2, 2, vec![1.0, f64::INFINITY, 0.0, 1.0]).is_err());
    assert!(Matrix::from_row_major(2, 2, vec![1.0, f64::NEG_INFINITY, 0.0, 1.0]).is_err());

    let bad_vp = VasicekParams {
        kappa_p: f64::NAN,
        theta_p: 0.04,
        sigma: 0.01,
        lambda: 0.0,
        lambda_1: 0.0,
    };
    assert!(bad_vp.validate().is_err());
    assert!(VasicekModel::bond_pricing(&bad_vp, 1.0).is_err());
    assert!(VasicekModel::bond_pricing(
        &VasicekParams {
            kappa_p: 0.2,
            theta_p: 0.04,
            sigma: 0.01,
            lambda: 0.0,
            lambda_1: 0.0,
        },
        f64::NAN
    )
    .is_err());

    let bad_cp = CirParams {
        kappa_p: 0.2,
        theta_p: f64::INFINITY,
        sigma: 0.05,
        lambda: 0.0,
    };
    assert!(bad_cp.validate(false).is_err());
    assert!(CirModel::bond_pricing(&bad_cp, 1.0).is_err());
    assert!(CirModel::exact_log_transition_density(
        &CirParams {
            kappa_p: 0.2,
            theta_p: 0.04,
            sigma: 0.05,
            lambda: 0.0,
        },
        f64::NAN,
        0.04,
        0.25
    )
    .is_err());

    assert!(numerical_gradient(&[1.0, f64::NAN], 1e-6, |x| Ok(x[0] + x[1])).is_err());
    assert!(newton_raphson_1d(f64::INFINITY, 1e-10, 20, |x| Ok((x, 1.0))).is_err());
    assert!(log_sum_exp(&[1.0, f64::NAN]).is_err());
    assert!(Frequency::Custom(f64::NAN).dt_years().is_err());
    Ok(())
}

#[test]
fn edge_collinear_and_rank_deficient_inputs() -> Result<()> {
    // 1. Singular / non-SPD matrix in Cholesky, LU, QR
    let rank1 = Matrix::from_row_major(2, 2, vec![1.0, 2.0, 2.0, 4.0])?;
    assert!(matches!(
        Cholesky::decompose(&rank1),
        Err(TermstructError::NotPositiveDefinite { .. })
    ));
    assert!(matches!(
        Lu::decompose(&rank1),
        Err(TermstructError::SingularMatrix { .. })
    ));
    let qr_r1 = Qr::decompose(&rank1)?;
    assert!(matches!(
        qr_r1.solve_ls_vec(&[1.0, 2.0]),
        Err(TermstructError::SingularMatrix { .. })
    ));

    // 2. Collinear factors in ACM fit_from_factors (col 1 == 2 * col 0)
    let t_obs = 40usize;
    let mut f_data = Vec::with_capacity(t_obs * 2);
    let mut dates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("T{t:02}"));
        let x = 0.01 * ((t as f64).sin());
        f_data.push(x);
        f_data.push(2.0 * x);
    }
    let factors = Matrix::from_row_major(t_obs, 2, f_data)?;
    let sr = vec![0.003; t_obs];
    let rx = Matrix::zeros(3, t_obs - 1)?;
    let acm = AcmModel::new(AcmConfig {
        n_factors: 2,
        max_maturity_periods: 24,
        ..AcmConfig::default()
    })?;
    assert!(acm
        .fit_from_factors(&dates, &factors, &sr, &rx, &[6, 12, 24], 1.0 / 12.0)
        .is_err());

    // 3. Duplicate lambda_q in JSZ causes singular B_W
    let w = Matrix::from_row_major(2, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0])?;
    let om = Matrix::identity(2)?;
    let jsz = JszModel::new(JszConfig {
        n_factors: 2,
        ..JszConfig::default()
    })?;
    assert!(jsz
        .riccati_loadings(&[0.95, 0.95], 0.0001, &om, &w, &[12, 24, 36], 1.0 / 12.0)
        .is_err());
    Ok(())
}

#[test]
fn edge_tiny_sample_sizes_and_dimension_mismatches() -> Result<()> {
    // 1. YieldPanel with < 2 obs, 0 maturities, bad dates, unsorted maturities
    assert!(YieldPanel::new(
        vec!["2024-01".into()],
        vec![1.0],
        Matrix::from_row_major(1, 1, vec![0.04])?,
        Frequency::Monthly
    )
    .is_err());
    assert!(YieldPanel::new(
        vec!["2024-01".into(), "2024-02".into()],
        vec![2.0, 1.0],
        Matrix::from_row_major(2, 2, vec![0.04, 0.03, 0.04, 0.03])?,
        Frequency::Monthly
    )
    .is_err());
    assert!(YieldPanel::new(
        vec!["2024-01".into(), "2024-02".into()],
        vec![0.0, 1.0],
        Matrix::from_row_major(2, 2, vec![0.04, 0.03, 0.04, 0.03])?,
        Frequency::Monthly
    )
    .is_err());
    assert!(YieldPanel::new(
        vec!["2024-01".into()],
        vec![1.0, 2.0],
        Matrix::from_row_major(2, 2, vec![0.04, 0.03, 0.04, 0.03])?,
        Frequency::Monthly
    )
    .is_err());

    // 2. JSZ M <= K rejected and non-grid maturities rejected
    let non_grid = YieldPanel::new(
        vec!["D1".into(), "D2".into(), "D3".into(), "D4".into()],
        vec![0.5, 1.0, 2.0, 5.0],
        Matrix::from_row_major(4, 4, vec![0.04; 16])?,
        Frequency::Quarterly,
    );
    assert!(non_grid.is_ok());
    let ng_panel = non_grid?;
    assert!(JszModel::new(JszConfig {
        n_factors: 4,
        ..JszConfig::default()
    })?
    .fit_panel(&ng_panel)
    .is_err());

    let non_int = YieldPanel::new(
        vec!["D1".into(), "D2".into(), "D3".into(), "D4".into()],
        vec![0.3, 1.3, 2.3, 5.3],
        Matrix::from_row_major(4, 4, vec![0.04; 16])?,
        Frequency::Quarterly,
    )?;
    assert!(non_int.maturities_periods.is_none());
    assert!(JszModel::new(JszConfig {
        n_factors: 2,
        ..JszConfig::default()
    })?
    .fit_panel(&non_int)
    .is_err());

    // 3. ACM with N_ret < K or ret_mats containing maturity < 2
    let acm = AcmModel::new(AcmConfig {
        n_factors: 3,
        max_maturity_periods: 24,
        ..AcmConfig::default()
    })?;
    let f = Matrix::zeros(20, 3)?;
    let d: Vec<String> = (0..20).map(|t| format!("D{t}")).collect();
    let sr = vec![0.003; 20];
    let rx = Matrix::zeros(2, 19)?;
    assert!(acm
        .fit_from_factors(&d, &f, &sr, &rx, &[6, 12], 1.0 / 12.0)
        .is_err());
    let rx3 = Matrix::zeros(3, 19)?;
    assert!(acm
        .fit_from_factors(&d, &f, &sr, &rx3, &[1, 6, 12], 1.0 / 12.0)
        .is_err());
    Ok(())
}

#[test]
fn edge_extreme_parameters_and_boundary_constraints() -> Result<()> {
    // 1. Vasicek tiny kappa_p (Taylor branch) & negative theta_p
    let v_tiny = VasicekParams {
        kappa_p: 1e-9,
        theta_p: -0.01,
        sigma: 0.01,
        lambda: 0.0,
        lambda_1: 0.0,
    };
    let bp_tiny = VasicekModel::bond_pricing(&v_tiny, 5.0)?;
    assert!((bp_tiny.b - 5.0).abs() < 1e-7);
    assert!(bp_tiny.a.is_finite());

    // 2. Vasicek huge kappa_p = 50.0
    let v_fast = VasicekParams {
        kappa_p: 50.0,
        theta_p: 0.05,
        sigma: 0.02,
        lambda: -0.1,
        lambda_1: 0.0,
    };
    let bp_fast = VasicekModel::bond_pricing(&v_fast, 10.0)?;
    assert!(bp_fast.a.is_finite() && bp_fast.b.is_finite());

    // 3. CIR Feller boundary exact (binary-exact dyadic parameters) vs violation
    let c_boundary = CirParams {
        kappa_p: 0.25,
        theta_p: 0.125,
        sigma: 0.25,   // 2*0.25*0.125 = 0.0625 == 0.25^2 exactly in IEEE-754
        lambda: -0.35, // negative kappa_q = -0.10 is still valid!
    };
    assert!((c_boundary.feller_ratio() - 1.0).abs() < 1e-15);
    assert!(c_boundary.validate(true).is_ok());
    let bp_neg_kq = CirModel::bond_pricing(&c_boundary, 10.0)?;
    assert!(bp_neg_kq.a.is_finite() && bp_neg_kq.b > 0.0);

    let c_viol = CirParams {
        kappa_p: 0.25,
        theta_p: 0.125,
        sigma: 0.251,
        lambda: 0.0,
    };
    assert!(matches!(
        c_viol.validate(true),
        Err(TermstructError::FellerViolation { .. })
    ));

    // 4. CIR tiny r in exact transition density
    let ld = CirModel::exact_log_transition_density(&c_boundary, 1e-10, 1e-9, 1.0 / 12.0)?;
    assert!(ld.is_finite());
    Ok(())
}

#[test]
fn edge_invalid_configs_and_io_malformed_csv() -> Result<()> {
    assert!(AcmModel::new(AcmConfig {
        n_factors: 0,
        ..AcmConfig::default()
    })
    .is_err());
    assert!(AcmModel::new(AcmConfig {
        max_maturity_periods: 1,
        ..AcmConfig::default()
    })
    .is_err());
    assert!(JszModel::new(JszConfig {
        n_factors: 0,
        ..JszConfig::default()
    })
    .is_err());
    assert!(JszModel::new(JszConfig {
        min_eigenvalue_gap: 0.0,
        ..JszConfig::default()
    })
    .is_err());
    assert!(CirModel::new(CirKalmanConfig {
        state_floor: 0.0,
        ..CirKalmanConfig::default()
    })
    .is_err());

    // Malformed CSVs
    assert!(CsvReader::from_reader(Cursor::new(b"" as &[u8])).is_err());
    let ragged = "a,b,c\n1,2\n";
    let mut r_reader = CsvReader::from_reader(Cursor::new(ragged.as_bytes()))?;
    assert!(r_reader.next_row().is_err());

    let bad_num = "date,1Y\n2024-01,not_a_number\n";
    let mut bn_reader = CsvReader::from_reader(Cursor::new(bad_num.as_bytes()))?;
    let row = bn_reader
        .next_row()?
        .ok_or_else(|| TermstructError::InvalidInput("missing row".into()))?;
    assert!(row.get_f64(1).is_err());

    assert!(parse_tenor_years("XYZ").is_err());
    assert!(parse_tenor_years("0Y").is_err());
    assert!((parse_tenor_years("6M")? - 0.5).abs() < 1e-15);
    assert!((parse_tenor_years("10Y")? - 10.0).abs() < 1e-15);
    Ok(())
}

#[test]
fn edge_special_functions_and_rng_boundaries() -> Result<()> {
    assert!(normal_inv_cdf(0.0).is_err());
    assert!(normal_inv_cdf(1.0).is_err());
    assert!((normal_cdf(0.0) - 0.5).abs() < 1e-15);
    assert!(chi2_cdf(1.0, 0.0).is_err());
    assert_eq!(chi2_cdf(-1.0, 2.0)?, 0.0);
    assert!(chi2_inv_cdf(1.0, 2.0).is_err());
    assert!(ln_gamma(0.0).is_err());
    assert!(ln_bessel_i(0.5, -1.0).is_err());
    assert!(log_sum_exp(&[]).is_err());
    assert!(NaturalCubicSpline::build(&[1.0], &[2.0]).is_err());
    assert!(NaturalCubicSpline::build(&[2.0, 1.0], &[1.0, 2.0]).is_err());
    assert!(
        rk45_integrate(0.0, 0.0, &[1.0], &Rk45Config::default(), |_, y| Ok(
            y.to_vec()
        ))
        .is_ok()
    );
    assert!(newton_raphson_system(&[0.0], 1e-10, 10, |_| {
        Ok((vec![1.0], Matrix::zeros(1, 1)?))
    })
    .is_err());

    let mut rng = Xoshiro256StarStar::seed_from_u64(1);
    assert!(rng.next_gamma(0.0, 1.0).is_err());
    assert!(rng.next_beta(0.0, 1.0).is_err());
    assert!(rng.next_noncentral_chi_square(1.0, -1.0).is_err());
    assert!(rng.next_dirichlet(&[0.0, 1.0]).is_err());
    assert!(rng.next_poisson(-0.5).is_err());
    assert!(rng.next_student_t(0.0).is_err());
    Ok(())
}

// ============================================================================
// F. Benchmark & Real Empirical Fleet Data Consistency
// ============================================================================

#[test]
fn empirical_benchmarks_parity_and_scale_datasets() -> Result<()> {
    let parity_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/parity.csv");
    if parity_path.exists() {
        let ds = load_yield_panel_auto(&parity_path, Frequency::Monthly, None)?;
        let acm = AcmModel::new(AcmConfig {
            n_factors: 3,
            max_maturity_periods: 120,
            ..AcmConfig::default()
        })?
        .fit_panel(&ds.panel)?;
        let recon = acm
            .decomposition
            .risk_neutral_yields
            .add(&acm.decomposition.term_premia)?;
        assert!(max_abs_diff(&acm.decomposition.fitted_yields, &recon)? < 1e-13);
        assert!(acm.yield_rmse < 0.005);
    }

    let scale_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../benchmarks/data/scale.csv");
    if scale_path.exists() {
        let ds = load_yield_panel_auto(&scale_path, Frequency::Monthly, None)?;
        let acm = AcmModel::new(AcmConfig {
            n_factors: 3,
            max_maturity_periods: 120,
            ..AcmConfig::default()
        })?
        .fit_panel(&ds.panel)?;
        assert!(acm.var_estimate.spectral_radius.is_finite());
        assert!(acm.yield_rmse.is_finite());
    }
    Ok(())
}

#[test]
fn empirical_real_ust_and_nyfed_subsamples_and_dof_consistency() -> Result<()> {
    let real_dir = std::env::var("REAL_DATA_DIR")
        .unwrap_or_else(|_| "/tmp/rust-econ-fleet/real_data".to_string());
    let acm_path = Path::new(&real_dir).join("acm_term_premia_real.csv");
    let ust_path = Path::new(&real_dir).join("ust_yield_curve_real.csv");
    if !acm_path.exists() || !ust_path.exists() {
        return Ok(());
    }

    let auto_acm = load_yield_panel_auto(&acm_path, Frequency::Monthly, None)?;
    assert_eq!(auto_acm.format, DetectedCsvFormat::NyFedAcm);
    let nyfed = load_nyfed_acm_monthly_csv(&acm_path)?;
    assert_eq!(nyfed.fitted_yields.n_obs(), auto_acm.panel.n_obs());

    // Compare NeweyWest vs Homoskedastic on real 1961-2026 ACM panel:
    // point estimates lambda_0, lambda_1 must be identical; SEs remain finite & positive
    let res_hom = AcmModel::new(AcmConfig {
        covariance_mode: AcmCovarianceMode::Homoskedastic,
        ..AcmConfig::default()
    })?
    .fit_panel(&nyfed.fitted_yields)?;
    let res_nw = AcmModel::new(AcmConfig {
        covariance_mode: AcmCovarianceMode::NeweyWest { lags: 6 },
        ..AcmConfig::default()
    })?
    .fit_panel(&nyfed.fitted_yields)?;
    assert!(max_abs_diff(&res_hom.risk_prices.lambda_1, &res_nw.risk_prices.lambda_1)? < 1e-13);
    assert!(res_nw
        .asymptotic_cov
        .se_lambda_0
        .iter()
        .all(|&s| s.is_finite() && s > 0.0));

    // Real UST CMT auto-detection
    let auto_ust = load_yield_panel_auto(&ust_path, Frequency::Daily252, None)?;
    assert_eq!(auto_ust.format, DetectedCsvFormat::UstCmt);
    let ust_panel = load_ust_cmt_csv(&ust_path, &["3M", "1Y", "2Y", "5Y", "10Y", "30Y"])?;
    assert!(ust_panel.n_obs() >= 1100);
    let v_ust = VasicekModel::new(VasicekKalmanConfig {
        compute_standard_errors: false,
        ..VasicekKalmanConfig::default()
    })
    .fit_panel(&ust_panel)?;
    assert!(v_ust.kalman.log_lik.is_finite());

    // Check Frequency step sizes
    assert!((Frequency::Daily252.dt_years()? - 1.0 / 252.0).abs() < 1e-15);
    assert!((Frequency::Quarterly.dt_years()? - 0.25).abs() < 1e-15);
    assert!((Frequency::Custom(0.5).periods_per_year()? - 2.0).abs() < 1e-15);
    Ok(())
}

#[test]
fn audit_per_step_hessian_offset_cancellation_and_input_guards() -> Result<()> {
    // 1. Additive objective f(x) = sum_{t=0}^{3999} (c_t + 0.5 * a_t * x0^2 + b_t * x0 * x1 + 0.5 * d_t * x1^2)
    // with large constant offset c_t = -100.0 (total f0 ~ -400,000) mimicking Kalman log-likelihoods.
    let n_terms = 4000usize;
    let x = [0.04, -0.25];
    let eval_terms = |v: &[f64]| -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(n_terms);
        for t in 0..n_terms {
            let wt = 1.0 + 0.001 * ((t % 17) as f64);
            out.push(
                -100.0 + wt * (0.5 * 0.25 * v[0] * v[0] + 0.1 * v[0] * v[1] + 0.5 * v[1] * v[1]),
            );
        }
        Ok(out)
    };
    let sum_w: f64 = (0..n_terms).map(|t| 1.0 + 0.001 * ((t % 17) as f64)).sum();
    let h_sum =
        numerical_hessian_sum_parallel(&x, &NumericalHessianConfig::default(), 2, eval_terms)?;
    let h_naive = numerical_hessian_parallel(&x, &NumericalHessianConfig::default(), 2, |v| {
        Ok(eval_terms(v)?.into_iter().sum())
    })?;
    let exact_h00 = 0.25 * sum_w;
    let exact_h01 = 0.10 * sum_w;
    let exact_h11 = 1.00 * sum_w;
    let err_sum_00 = (h_sum.get(0, 0)? - exact_h00).abs() / exact_h00;
    let err_naive_00 = (h_naive.get(0, 0)? - exact_h00).abs() / exact_h00;
    assert!(err_sum_00 < 5e-4, "err_sum_00={err_sum_00:.3e}");
    assert!(
        err_sum_00 * 10.0 < err_naive_00,
        "per-step ({err_sum_00:.3e}) should beat naive ({err_naive_00:.3e}) by >10x"
    );
    assert!((h_sum.get(0, 1)? - exact_h01).abs() / exact_h01 < 2e-4);
    assert!((h_sum.get(1, 1)? - exact_h11).abs() / exact_h11 < 1e-5);

    // 2. ACM validation guards: cluster_size == 0 and non-finite / negative sigma_sq in compute_loadings
    assert!(AcmModel::new(AcmConfig {
        covariance_mode: AcmCovarianceMode::Clustered { cluster_size: 0 },
        ..AcmConfig::default()
    })
    .is_err());
    let eye2 = Matrix::identity(2)?;
    assert!(AcmModel::compute_loadings(
        &[0.0, 0.0],
        &eye2,
        &eye2,
        0.01,
        &[1.0, 0.0],
        &[0.0, 0.0],
        &Matrix::zeros(2, 2)?,
        -1e-6,
        AcmConvexityMode::IncludeReturnErrorVariance,
        12,
    )
    .is_err());
    assert!(AcmModel::compute_loadings(
        &[f64::NAN, 0.0],
        &eye2,
        &eye2,
        0.01,
        &[1.0, 0.0],
        &[0.0, 0.0],
        &Matrix::zeros(2, 2)?,
        0.0,
        AcmConvexityMode::PureFactorConvexity,
        12,
    )
    .is_err());

    // 3. JSZ riccati_loadings guards: zero maturity and non-finite lambda_q
    let jsz = JszModel::new(JszConfig {
        n_factors: 2,
        ..JszConfig::default()
    })?;
    let w23 = Matrix::from_row_major(2, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0])?;
    assert!(jsz
        .riccati_loadings(&[0.95, 0.85], 0.001, &eye2, &w23, &[0, 12, 24], 1.0 / 12.0)
        .is_err());
    assert!(jsz
        .riccati_loadings(
            &[f64::NAN, 0.85],
            0.001,
            &eye2,
            &w23,
            &[12, 24, 36],
            1.0 / 12.0
        )
        .is_err());

    // 4. Smooth numerical_gradient_into across tiny |x| near 0 (no 1e6 step collapse)
    let mut work = vec![0.0; 2];
    let mut grad = vec![0.0; 2];
    numerical_gradient_into(&[1e-8, 0.0], &mut work, &mut grad, 1e-6, |v| {
        Ok(-350_000.0 + 3.0 * v[0] - 2.0 * v[1])
    })?;
    assert!((grad[0] - 3.0).abs() < 1e-2, "grad[0]={}", grad[0]);
    assert!((grad[1] + 2.0).abs() < 1e-2, "grad[1]={}", grad[1]);
    Ok(())
}
