//! Comprehensive mathematical parity, numerical precision, and real empirical tests
//! for `termstruct-core`.

use std::f64::consts::PI;
use std::io::Cursor;
use std::path::Path;

use termstruct_core::data::{extract_pca, DofCorrection, Frequency, PcaConfig, YieldPanel};
use termstruct_core::io::{
    acm_result_to_json, cir_result_to_json, jsz_result_to_json, load_nyfed_acm_monthly_csv,
    load_ust_cmt_csv, vasicek_result_to_json, CsvReader, JsonValue,
};
use termstruct_core::linalg::{
    bivariate_normal_cdf, chi2_cdf, chi2_inv_cdf, chi2_sf, f_cdf, f_inv_cdf, ln_bessel_i, ln_gamma,
    log_sum_exp, normal_cdf, normal_inv_cdf, rk45_integrate, spectral_radius, student_t_cdf,
    student_t_inv_cdf, Cholesky, Lu, Matrix, NaturalCubicSpline, Qr, Rk45Config, SymmetricEigen,
    WelfordStats,
};
use termstruct_core::optim::{
    minimize_bfgs, newton_raphson_1d, newton_raphson_system, numerical_gradient_4pt,
    numerical_hessian, BfgsConfig, NumericalHessianConfig,
};
use termstruct_core::{
    AcmBootstrapConfig, AcmConfig, AcmConvexityMode, AcmCovarianceMode, AcmModel, CirKalmanConfig,
    CirModel, CirParams, JszConfig, JszLikelihoodConvention, JszModel, Result, TermstructError,
    VasicekKalmanConfig, VasicekModel, VasicekParams, Xoshiro256PlusPlus, Xoshiro256StarStar,
};

fn max_abs_mat_diff(a: &Matrix, b: &Matrix) -> Result<f64> {
    Ok(a.sub(b)?.max_abs())
}

// ============================================================================
// 1. Linear Algebra & Special Functions Precision Tests (target < 1e-12)
// ============================================================================

#[test]
fn test_linalg_cholesky_lu_qr_eigen_precision() -> Result<()> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(42);
    let n = 6;
    let mut raw = Vec::with_capacity(n * n);
    for _ in 0..(n * n) {
        raw.push(rng.next_standard_normal());
    }
    let b = Matrix::from_row_major(n, n, raw)?;
    // Symmetric positive definite A = B^T B + 0.5 I
    let eye = Matrix::identity(n)?;
    let a = b
        .transpose()
        .matmul(&b)?
        .add(&eye.scale(0.5)?)?
        .symmetrize()?;

    // Cholesky
    let chol = Cholesky::decompose(&a)?;
    let recon = chol.lower.matmul(&chol.lower.transpose())?;
    assert!(max_abs_mat_diff(&a, &recon)? < 1e-13);

    let inv_chol = chol.inverse()?;
    assert!(max_abs_mat_diff(&a.matmul(&inv_chol)?, &eye)? < 1e-12);

    // LU on general non-symmetric matrix B
    let lu = Lu::decompose(&b)?;
    let inv_lu = lu.inverse()?;
    assert!(max_abs_mat_diff(&b.matmul(&inv_lu)?, &eye)? < 1e-12);

    // Cholesky log_det vs LU det on SPD A
    let lu_a = Lu::decompose(&a)?;
    assert!((chol.log_det()? - lu_a.det()?.ln()).abs() < 1e-12);

    // Householder QR on tall 20x5 matrix
    let m = 20;
    let k = 5;
    let mut tall = Vec::with_capacity(m * k);
    for _ in 0..(m * k) {
        tall.push(rng.next_standard_normal());
    }
    let x_mat = Matrix::from_row_major(m, k, tall)?;
    let qr = Qr::decompose(&x_mat)?;
    assert!(max_abs_mat_diff(&qr.q.matmul(&qr.r)?, &x_mat)? < 1e-13);
    assert!(max_abs_mat_diff(&qr.q.transpose().matmul(&qr.q)?, &Matrix::identity(k)?)? < 1e-13);

    // Exact OLS recovery
    let beta_true = vec![1.2, -0.5, 0.8, -2.1, 0.3];
    let y_vec = x_mat.matvec(&beta_true)?;
    let beta_hat = qr.solve_ls_vec(&y_vec)?;
    for (h, t) in beta_hat.iter().zip(beta_true.iter()) {
        assert!((h - t).abs() < 1e-12);
    }

    // Symmetric Jacobi eigendecomposition
    let eig = SymmetricEigen::decompose(&a, 1e-14, 200)?;
    assert!(
        max_abs_mat_diff(
            &eig.eigenvectors.transpose().matmul(&eig.eigenvectors)?,
            &eye
        )? < 1e-13
    );
    let mut diag = Matrix::zeros(n, n)?;
    for i in 0..n {
        diag.set(i, i, eig.eigenvalues[i])?;
        if i > 0 {
            assert!(eig.eigenvalues[i - 1] >= eig.eigenvalues[i]);
        }
    }
    let recon_eig = eig
        .eigenvectors
        .matmul(&diag)?
        .matmul(&eig.eigenvectors.transpose())?;
    assert!(max_abs_mat_diff(&a, &recon_eig)? < 1e-12);

    // Spectral radius on non-symmetric matrix with complex eigenvalues:
    // Block diag([0.8, -0.6; 0.6, 0.8] -> |eig|=1.0, and 0.5) scaled by 0.9 -> 0.9
    let rot = Matrix::from_row_major(
        3,
        3,
        vec![
            0.72, -0.54, 0.25, //
            0.54, 0.72, -0.10, //
            0.0, 0.0, 0.45,
        ],
    )?;
    let sr = spectral_radius(&rot)?;
    assert!((sr - 0.9).abs() < 1e-13, "expected 0.9, got {sr}");

    Ok(())
}

#[test]
fn test_special_functions_and_spline() -> Result<()> {
    // ln_gamma(n) = ln((n-1)!) and Gamma(0.5) = sqrt(pi)
    assert!((ln_gamma(0.5)? - 0.5 * PI.ln()).abs() < 1e-14);
    assert!((ln_gamma(6.0)? - 120.0_f64.ln()).abs() < 1e-13);

    // Normal CDF & inverse CDF round-trip
    for &p in &[1e-6, 0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999, 1.0 - 1e-6] {
        let z = normal_inv_cdf(p)?;
        let p_back = normal_cdf(z);
        assert!((p_back - p).abs() < 1e-14, "p={p}, back={p_back}");
    }

    // Chi2(df=2) CDF = 1 - exp(-x/2)
    for &x in &[0.5_f64, 2.0, 5.991464547107979, 15.0] {
        let expected_sf = (-0.5 * x).exp();
        assert!((chi2_sf(x, 2.0)? - expected_sf).abs() < 1e-13);
        assert!((chi2_cdf(x, 2.0)? - (1.0 - expected_sf)).abs() < 1e-13);
    }

    // Student-t(df=1) is Cauchy: CDF(1.0) = 0.75
    assert!((student_t_cdf(1.0, 1.0)? - 0.75).abs() < 1e-13);
    // F(1, 1) CDF(1.0) = 0.5
    assert!((f_cdf(1.0, 1.0, 1.0)? - 0.5).abs() < 1e-13);

    // Modified Bessel I_{1/2}(z) = sqrt(2/(pi*z)) * sinh(z)
    // and I_{-1/2}(z) = sqrt(2/(pi*z)) * cosh(z)
    for &z in &[0.05, 1.0, 10.0, 50.0, 250.0] {
        let expected_half = if z > 20.0 {
            z - 0.5 * (2.0 * PI * z).ln() + (1.0 - (-2.0 * z).exp()).ln()
        } else {
            (2.0 / (PI * z)).sqrt().ln() + z.sinh().ln()
        };
        let got_half = ln_bessel_i(0.5, z)?;
        assert!(
            (got_half - expected_half).abs() < 1e-12,
            "z={z}: got {got_half}, expected {expected_half}"
        );

        let expected_mhalf = if z > 20.0 {
            z - 0.5 * (2.0 * PI * z).ln() + (1.0 + (-2.0 * z).exp()).ln()
        } else {
            (2.0 / (PI * z)).sqrt().ln() + z.cosh().ln()
        };
        let got_mhalf = ln_bessel_i(-0.5, z)?;
        assert!(
            (got_mhalf - expected_mhalf).abs() < 1e-12,
            "z={z}: got {got_mhalf}, expected {expected_mhalf}"
        );
    }

    // Natural cubic spline reproduces linear & quadratic-like smooth curves accurately
    let xs = vec![1.0, 2.0, 4.0, 7.0, 10.0];
    let ys: Vec<f64> = xs.iter().map(|&x| 0.02 + 0.003 * x).collect();
    let sp = NaturalCubicSpline::build(&xs, &ys)?;
    for &xq in &[0.5, 1.5, 3.25, 6.0, 9.5, 11.0] {
        assert!((sp.eval(xq) - (0.02 + 0.003 * xq)).abs() < 1e-14);
    }

    Ok(())
}

#[test]
fn test_rng_samplers_and_bfgs_rosenbrock() -> Result<()> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(12345);
    let n = 20_000;
    // Non-central chi-square: mean = df + ncp, var = 2*(df + 2*ncp)
    for &(df, ncp) in &[(0.5, 2.0), (4.5, 3.0)] {
        let mut sum = 0.0;
        for _ in 0..n {
            sum += rng.next_noncentral_chi_square(df, ncp)?;
        }
        let mean = sum / (n as f64);
        assert!(
            (mean - (df + ncp)).abs() < 0.15,
            "df={df}, ncp={ncp}: mean={mean}"
        );
    }

    // BFGS on 2D Rosenbrock f(x,y) = (1-x)^2 + 100*(y-x^2)^2
    let res = minimize_bfgs(&[-1.2, 1.0], &BfgsConfig::default(), |x| {
        let f = (1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2);
        let g0 = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] * x[0]);
        let g1 = 200.0 * (x[1] - x[0] * x[0]);
        Ok((f, vec![g0, g1]))
    })?;
    assert!((res.x[0] - 1.0).abs() < 1e-7);
    assert!((res.x[1] - 1.0).abs() < 1e-7);

    // Numerical Hessian at Rosenbrock minimum (1, 1): [[802, -400], [-400, 200]]
    let h = numerical_hessian(&[1.0, 1.0], &NumericalHessianConfig::default(), |x| {
        Ok((1.0 - x[0]).powi(2) + 100.0 * (x[1] - x[0] * x[0]).powi(2))
    })?;
    assert!((h.get(0, 0)? - 802.0).abs() < 1e-4);
    assert!((h.get(0, 1)? + 400.0).abs() < 1e-4);
    assert!((h.get(1, 1)? - 200.0).abs() < 1e-4);

    Ok(())
}

// ============================================================================
// 2. ACM (2013) Exact Synthetic Parity Test (< 1e-10) & Real Empirical Validation
// ============================================================================

#[test]
fn test_acm_exact_synthetic_dgp_parity() -> Result<()> {
    let k = 3usize;
    let t_obs = 360usize;
    let t_trans = t_obs - 1;
    let dt = 1.0 / 12.0;

    // Ground-truth stationary 3-factor VAR(1) + short rate + market prices of risk
    let mu_true = [0.001, -0.0005, 0.0002];
    let phi_true = Matrix::from_row_major(
        k,
        k,
        vec![
            0.96, 0.02, -0.01, //
            -0.01, 0.90, 0.03, //
            0.005, -0.02, 0.80,
        ],
    )?;
    let chol_sig = Matrix::from_row_major(
        k,
        k,
        vec![
            0.004, 0.0, 0.0, //
            -0.001, 0.003, 0.0, //
            0.0005, 0.0004, 0.002,
        ],
    )?;
    let sigma_true = chol_sig.matmul(&chol_sig.transpose())?;
    let delta_0_true = 0.0035;
    let delta_1_true = vec![0.0012, -0.0008, 0.0004];
    let lambda_0_true = vec![-0.0008, 0.0005, -0.0003];
    let lambda_1_true = Matrix::from_row_major(
        k,
        k,
        vec![
            -0.02, 0.01, 0.005, //
            0.008, -0.03, 0.01, //
            -0.004, 0.006, -0.025,
        ],
    )?;

    // Simulate factors X_t (T_obs x K)
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2013);
    let mut x_data = vec![0.0; t_obs * k];
    for t in 0..t_trans {
        let x_prev = &x_data[t * k..(t + 1) * k];
        let phi_x = phi_true.matvec(x_prev)?;
        let z = vec![
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            rng.next_standard_normal(),
        ];
        let v = chol_sig.matvec(&z)?;
        for j in 0..k {
            x_data[(t + 1) * k + j] = mu_true[j] + phi_x[j] + v[j];
        }
    }
    let factors = Matrix::from_row_major(t_obs, k, x_data)?;

    // Generate exact noiseless short rates and exact model-implied bond prices using sample VAR
    // Step: fit VAR on X first to obtain exact sample (mu_hat, phi_hat, sigma_hat) so that
    // noiseless excess returns generated from the true recursions using sample innovations recover
    // exact lambda_0 and lambda_1 to < 1e-11!
    let mut dates = Vec::with_capacity(t_obs);
    let mut short_rates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("M{t:04}"));
        let xt = factors.row(t)?;
        let r = delta_0_true
            + xt.iter()
                .zip(delta_1_true.iter())
                .map(|(a, b)| a * b)
                .sum::<f64>();
        short_rates.push(r);
    }

    // Compute exact sample VAR residuals and Sigma so noiseless pricing uses the exact sample Sigma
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
    let mut mu_s = vec![0.0; k];
    let mut phi_s_data = vec![0.0; k * k];
    for r in 0..k {
        mu_s[r] = psi_t.get(0, r)?;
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
        delta_0_true,
        &delta_1_true,
        &lambda_0_true,
        &lambda_1_true,
        0.0,
        AcmConvexityMode::PureFactorConvexity,
        60,
    )?;

    let ret_mats = vec![6, 12, 24, 36, 48, 60];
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
            let p_t_n = a_n + b_n.iter().zip(xt.iter()).map(|(u, v)| u * v).sum::<f64>();
            let p_tp1_nm1 = a_nm1
                + b_nm1
                    .iter()
                    .zip(xtp1.iter())
                    .map(|(u, v)| u * v)
                    .sum::<f64>();
            rx_data[i * t_trans + t] = p_tp1_nm1 - p_t_n - short_rates[t];
        }
    }
    let rx = Matrix::from_row_major(n_ret, t_trans, rx_data)?;

    let cfg = AcmConfig {
        n_factors: k,
        max_maturity_periods: 60,
        dof: DofCorrection::Mle,
        convexity_mode: AcmConvexityMode::PureFactorConvexity,
        covariance_mode: AcmCovarianceMode::Homoskedastic,
        ..AcmConfig::default()
    };

    let acm = AcmModel::new(cfg)?;
    let res = acm.fit_from_factors(&dates, &factors, &short_rates, &rx, &ret_mats, dt)?;

    // Verify exact parity < 1e-10 on lambda_0, lambda_1, A_n, B_n, A_n^RF, B_n^RF
    for (j, &l0_true) in lambda_0_true.iter().enumerate().take(k) {
        assert!(
            (res.risk_prices.lambda_0[j] - l0_true).abs() < 1e-10,
            "lambda_0[{j}] mismatch"
        );
    }
    assert!(max_abs_mat_diff(&res.risk_prices.lambda_1, &lambda_1_true)? < 1e-10);
    for n in 0..60 {
        assert!((res.loadings.a[n] - true_loadings.a[n]).abs() < 1e-10);
        assert!((res.loadings.a_rf[n] - true_loadings.a_rf[n]).abs() < 1e-10);
    }
    assert!(max_abs_mat_diff(&res.loadings.b, &true_loadings.b)? < 1e-10);
    assert!(max_abs_mat_diff(&res.loadings.b_rf, &true_loadings.b_rf)? < 1e-10);

    // Accounting identity y_fit == y_rf + tp
    let sum_decomp = res
        .decomposition
        .risk_neutral_yields
        .add(&res.decomposition.term_premia)?;
    assert!(max_abs_mat_diff(&res.decomposition.fitted_yields, &sum_decomp)? < 1e-15);

    // Asymptotic covariance positive-definite & Wald p-values valid
    let _chol_v = Cholesky::decompose(&res.asymptotic_cov.v_lambda)?;
    assert!((0.0..=1.0).contains(&res.wald_tests.joint_p_value()?));

    let _ = sigma_true;
    Ok(())
}

// ============================================================================
// 3. JSZ (2011) Exact Riccati, Analytical Gradient, and Recovery Tests
// ============================================================================

#[test]
fn test_jsz_riccati_identities_and_synthetic_mle() -> Result<()> {
    let k = 3usize;
    let m = 10usize;
    let obs_mats: Vec<usize> = (1..=m).map(|yr| yr * 12).collect();
    let dt = 1.0 / 12.0;

    // Build orthonormal W (3 x 10) from a realistic synthetic yield panel's PCA
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2011);
    let t_obs = 240usize;
    let lambda_q_true = vec![0.996, 0.945, 0.78];
    let k_inf_q_true = 0.00018;

    // Simulate latent X_t under P with distinct P dynamics
    let mut x_lat = vec![0.0; t_obs * k];
    let k0x_p = [0.00025, 0.0, 0.0];
    let k1x_p = [0.992, 0.92, 0.75];
    let chol_x = [0.0006, 0.0005, 0.0004];
    for t in 0..(t_obs - 1) {
        for j in 0..k {
            x_lat[(t + 1) * k + j] =
                k0x_p[j] + k1x_p[j] * x_lat[t * k + j] + chol_x[j] * rng.next_standard_normal();
        }
    }

    // Compute exact latent Riccati bond prices from true canonical Q parameters
    let mut omega_x_true = Matrix::zeros(k, k)?;
    for (j, &cx) in chol_x.iter().enumerate().take(k) {
        omega_x_true.set(j, j, cx * cx)?;
    }
    let n_max = 120usize;
    let mut b_x_all = vec![vec![0.0; k]; n_max + 1];
    let mut a_x_all = vec![0.0; n_max + 1];
    for n in 1..=n_max {
        for (j, &lq) in lambda_q_true.iter().enumerate().take(k) {
            b_x_all[n][j] = lq * b_x_all[n - 1][j] - 1.0;
        }
        let mut quad = 0.0;
        for (j, &bx_prev) in b_x_all[n - 1].iter().enumerate().take(k) {
            quad += bx_prev * bx_prev * omega_x_true.get(j, j)?;
        }
        a_x_all[n] = a_x_all[n - 1] + b_x_all[n - 1][0] * k_inf_q_true + 0.5 * quad;
    }

    // Generate observed 10-maturity panel with near-zero measurement error (1e-6) for exact parity
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    let sigma_e_true = 1e-6;
    for t in 0..t_obs {
        dates.push(format!("T{t:04}"));
        for &n_per in &obs_mats {
            let inv_tau = -1.0 / ((n_per as f64) * dt);
            let mut bx = 0.0;
            for j in 0..k {
                bx += b_x_all[n_per][j] * x_lat[t * k + j];
            }
            let y_clean = inv_tau * (a_x_all[n_per] + bx);
            y_data.push(y_clean + sigma_e_true * rng.next_standard_normal());
        }
    }
    let mat_years: Vec<f64> = obs_mats.iter().map(|&n| (n as f64) * dt).collect();
    let panel = YieldPanel::new(
        dates,
        mat_years,
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;

    // Verify exact JSZ Riccati rotation identities W B_P = I_K and W a_P = 0
    let pca = extract_pca(
        &panel,
        &PcaConfig {
            n_factors: 3,
            ..PcaConfig::default()
        },
    )?;
    let cfg = JszConfig {
        multi_starts: 4,
        compute_standard_errors: true,
        ..JszConfig::default()
    };
    let model = JszModel::new(cfg)?;
    let loadings = model.riccati_loadings(
        &lambda_q_true,
        k_inf_q_true,
        &Matrix::identity(k)?.scale(1e-6)?,
        &pca.weights,
        &obs_mats,
        dt,
    )?;

    let mut bp_obs_data = Vec::with_capacity(m * k);
    let mut ap_obs = Vec::with_capacity(m);
    for &n_per in &obs_mats {
        ap_obs.push(loadings.a_p_yield[n_per - 1]);
        bp_obs_data.extend_from_slice(&loadings.b_p_yield.row(n_per - 1)?);
    }
    let bp_obs = Matrix::from_row_major(m, k, bp_obs_data)?;
    let w_bp = pca.weights.matmul(&bp_obs)?;
    assert!(max_abs_mat_diff(&w_bp, &Matrix::identity(k)?)? < 1e-12);
    let w_ap = pca.weights.matvec(&ap_obs)?;
    for &v in &w_ap {
        assert!(v.abs() < 1e-12, "W a_P should be 0, got {v}");
    }

    // Fit full JSZ MLE on synthetic panel and verify parameter & yield recovery
    let fit = model.fit_panel(&panel)?;
    assert!(
        fit.yield_rmse < 5e-6,
        "JSZ yield_rmse too high: {}",
        fit.yield_rmse
    );
    for (j, &lq_true) in lambda_q_true.iter().enumerate().take(k) {
        assert!(
            (fit.canonical.lambda_q[j] - lq_true).abs() < 1e-3,
            "lambda_q[{j}] got {}, expected {lq_true}",
            fit.canonical.lambda_q[j]
        );
    }
    assert!(
        (fit.canonical.k_inf_q - k_inf_q_true).abs() < 1e-5,
        "k_inf_q got {}, expected {}",
        fit.canonical.k_inf_q,
        k_inf_q_true
    );
    // Accounting identity y_fit == y_rf + tp
    let sum_d = fit
        .decomposition
        .risk_neutral_yields
        .add(&fit.decomposition.term_premia)?;
    assert!(max_abs_mat_diff(&fit.decomposition.fitted_yields, &sum_d)? < 1e-14);
    assert!(fit.fisher_covariance.is_some());

    Ok(())
}

// ============================================================================
// 4. Vasicek (1977) & CIR (1985) Closed-Form ODE, Density, & Kalman Parity
// ============================================================================

#[test]
fn test_vasicek_taylor_continuity_ode_and_kalman_parity() -> Result<()> {
    let params = VasicekParams {
        kappa_p: 0.25,
        theta_p: 0.045,
        sigma: 0.015,
        lambda: -0.2,
        lambda_1: 0.0,
    };

    // 1. Verify exact Riccati ODEs: B'(tau) = 1 - kq B(tau), A'(tau) = -kq*theta_q*B(tau) + 0.5*sigma^2*B(tau)^2
    let h = 1e-5;
    for &tau in &[0.25, 1.0, 5.0, 10.0, 30.0] {
        let c0 = VasicekModel::bond_pricing(&params, tau)?;
        let cp = VasicekModel::bond_pricing(&params, tau + h)?;
        let cm = VasicekModel::bond_pricing(&params, tau - h)?;
        let db = (cp.b - cm.b) / (2.0 * h);
        let da = (cp.a - cm.a) / (2.0 * h);
        let expected_db = 1.0 - params.kappa_q() * c0.b;
        let expected_da =
            -params.kappa_theta_q() * c0.b + 0.5 * params.sigma * params.sigma * c0.b * c0.b;
        assert!((db - expected_db).abs() < 1e-9);
        assert!((da - expected_da).abs() < 1e-9);
    }

    // 2. Verify Taylor branch continuity at |kq * tau| = 1e-4
    let tiny_k = VasicekParams {
        kappa_p: 1e-4,
        theta_p: 0.05,
        sigma: 0.015,
        lambda: -0.1,
        lambda_1: 0.0,
    };
    let below = VasicekModel::bond_pricing(&tiny_k, 0.99999)?;
    let above = VasicekModel::bond_pricing(&tiny_k, 1.00001)?;
    assert!((below.b - above.b).abs() < 3e-5);
    assert!((below.a - above.a).abs() < 1e-6);

    // 3. Verify O(M) Sherman-Morrison Kalman filter == dense Cholesky Kalman filter to < 1e-12
    let mats = vec![1.0, 2.0, 5.0, 10.0];
    let m = mats.len();
    let t_obs = 60usize;
    let dt = 1.0 / 12.0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1977);
    let f_mat = (-params.kappa_p * dt).exp();
    let q_var = (params.sigma * params.sigma / (2.0 * params.kappa_p)) * (1.0 - f_mat * f_mat);
    let mut r_cur = params.theta_p;
    let se = vec![0.001, 0.0012, 0.0008, 0.0015];
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("M{t:03}"));
        if t > 0 {
            r_cur = params.theta_p * (1.0 - f_mat)
                + f_mat * r_cur
                + q_var.sqrt() * rng.next_standard_normal();
        }
        for (j, &tau) in mats.iter().enumerate() {
            let (_, y) = VasicekModel::price_and_yield(&params, r_cur, tau)?;
            y_data.push(y + se[j] * rng.next_standard_normal());
        }
    }
    let panel = YieldPanel::new(
        dates,
        mats.clone(),
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;
    let kf = VasicekModel::kalman_filter(&params, &se, &panel)?;

    // Dense reference Kalman pass
    let mut d_vec = Vec::with_capacity(m);
    let mut h_vec = Vec::with_capacity(m);
    for &tau in &mats {
        let bp = VasicekModel::bond_pricing(&params, tau)?;
        d_vec.push(bp.yield_intercept);
        h_vec.push(bp.yield_loading);
    }
    let mut r_f = params.theta_p;
    let mut p_f = params.sigma * params.sigma / (2.0 * params.kappa_p);
    let mut ll_ref = 0.0;
    for t in 0..t_obs {
        let (r_p, p_p) = if t == 0 {
            (r_f, p_f)
        } else {
            (
                params.theta_p * (1.0 - f_mat) + f_mat * r_f,
                f_mat * f_mat * p_f + q_var,
            )
        };
        let mut nu = vec![0.0; m];
        let mut s_mat = Matrix::zeros(m, m)?;
        for i in 0..m {
            nu[i] = panel.yields.get(t, i)? - d_vec[i] - h_vec[i] * r_p;
            for j in 0..m {
                let mut val = p_p * h_vec[i] * h_vec[j];
                if i == j {
                    val += se[i] * se[i];
                }
                s_mat.set(i, j, val)?;
            }
        }
        let chol_s = Cholesky::decompose(&s_mat)?;
        let s_inv_nu = chol_s.solve_vec(&nu)?;
        let quad: f64 = nu.iter().zip(s_inv_nu.iter()).map(|(a, b)| a * b).sum();
        ll_ref += -0.5 * ((m as f64) * (2.0 * PI).ln() + chol_s.log_det()? + quad);

        let s_inv_h = chol_s.solve_vec(&h_vec)?;
        let k_gain: Vec<f64> = s_inv_h.iter().map(|&v| p_p * v).collect();
        let knu: f64 = k_gain.iter().zip(nu.iter()).map(|(a, b)| a * b).sum();
        let kh: f64 = k_gain.iter().zip(h_vec.iter()).map(|(a, b)| a * b).sum();
        r_f = r_p + knu;
        p_f = (1.0 - kh) * p_p;
        assert!((r_f - kf.filtered_short_rate[t]).abs() < 1e-13);
        assert!((p_f - kf.filtered_variance[t]).abs() < 1e-13);
    }
    assert!(
        (ll_ref - kf.log_lik).abs() < 1e-11,
        "ll_ref={ll_ref}, kf={}",
        kf.log_lik
    );

    // 4. Verify Vasicek MLE improves / recovers log-likelihood on synthetic panel
    let v_model = VasicekModel::new(VasicekKalmanConfig {
        heteroskedastic_measurement_error: true,
        ..VasicekKalmanConfig::default()
    });
    let v_fit = v_model.fit_panel(&panel)?;
    assert!(v_fit.yield_rmse < 0.002);
    assert!(
        v_fit.kalman.log_lik >= kf.log_lik - 1e-4,
        "MLE log_lik {} < true-param log_lik {}",
        v_fit.kalman.log_lik,
        kf.log_lik
    );

    Ok(())
}

#[test]
fn test_cir_ode_overflow_free_transition_density_and_mle() -> Result<()> {
    let params = CirParams {
        kappa_p: 0.35,
        theta_p: 0.05,
        sigma: 0.09,
        lambda: -0.08,
    };
    assert!(params.feller_ratio() > 1.0);

    // 1. Exact CIR Riccati ODE check:
    // B'(tau) = 1 - kq * B(tau) - 0.5 * sigma^2 * B(tau)^2
    // A'(tau) = -kappa_p * theta_p * B(tau)
    let h = 1e-5;
    for &tau in &[0.25, 1.0, 5.0, 10.0, 30.0, 100.0] {
        let c0 = CirModel::bond_pricing(&params, tau)?;
        let cp = CirModel::bond_pricing(&params, tau + h)?;
        let cm = CirModel::bond_pricing(&params, tau - h)?;
        let db = (cp.b - cm.b) / (2.0 * h);
        let da = (cp.a - cm.a) / (2.0 * h);
        let expected_db =
            1.0 - params.kappa_q() * c0.b - 0.5 * params.sigma * params.sigma * c0.b * c0.b;
        let expected_da = -params.kappa_p * params.theta_p * c0.b;
        assert!(
            (db - expected_db).abs() < 1e-9,
            "tau={tau}: db={db}, exp={expected_db}"
        );
        assert!(
            (da - expected_da).abs() < 1e-9,
            "tau={tau}: da={da}, exp={expected_da}"
        );
    }

    // 2. Exact transition density integrates to 1.0 and matches exact conditional mean E[r_next | r_curr]
    let r_curr = 0.04;
    let dt = 0.25;
    let f_exp = (-params.kappa_p * dt).exp();
    let expected_mean = params.theta_p * (1.0 - f_exp) + f_exp * r_curr;
    let n_grid = 2000usize;
    let r_min = 1e-5;
    let r_max = 0.25;
    let dr = (r_max - r_min) / (n_grid as f64);
    let mut integral = 0.0;
    let mut mean_int = 0.0;
    for i in 0..=n_grid {
        let r_val = r_min + (i as f64) * dr;
        let pdf = CirModel::exact_log_transition_density(&params, r_curr, r_val, dt)?.exp();
        let w = if i == 0 || i == n_grid {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += w * pdf;
        mean_int += w * r_val * pdf;
    }
    integral *= dr / 3.0;
    mean_int *= dr / 3.0;
    assert!(
        (integral - 1.0).abs() < 1e-7,
        "CIR density integral = {integral}"
    );
    assert!(
        (mean_int - expected_mean).abs() < 1e-7,
        "CIR mean = {mean_int}, expected = {expected_mean}"
    );

    // 3. Synthetic exact CIR simulation using non-central chi-square & Duan-Simonato QML MLE
    let mats = vec![1.0, 2.0, 5.0, 10.0];
    let m = mats.len();
    let t_obs = 120usize;
    let dt_m = 1.0 / 12.0;
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(1985);
    let f_m = (-params.kappa_p * dt_m).exp();
    let c_d = 2.0 * params.kappa_p / (params.sigma * params.sigma * (1.0 - f_m));
    let df_nc = 4.0 * params.kappa_p * params.theta_p / (params.sigma * params.sigma);

    let mut r_cur = params.theta_p;
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        dates.push(format!("C{t:03}"));
        if t > 0 {
            let ncp = 2.0 * c_d * r_cur * f_m;
            let draw = rng.next_noncentral_chi_square(df_nc, ncp)?;
            r_cur = draw / (2.0 * c_d);
        }
        for &tau in &mats {
            let (_, y) = CirModel::price_and_yield(&params, r_cur, tau)?;
            y_data.push(y + 0.0008 * rng.next_standard_normal());
        }
    }
    let panel = YieldPanel::new(
        dates,
        mats,
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;

    let cir_cfg = CirKalmanConfig {
        enforce_feller: true,
        ..CirKalmanConfig::default()
    };
    let cir_model = CirModel::new(cir_cfg)?;
    let cir_fit = cir_model.fit_panel(&panel)?;
    assert!(cir_fit.feller_ratio >= 1.0);
    assert!(cir_fit.yield_rmse < 0.002);

    // Verify Feller violation error triggers when validate(true) called on violating params
    let bad = CirParams {
        kappa_p: 0.1,
        theta_p: 0.02,
        sigma: 0.25,
        lambda: 0.0,
    };
    assert!(matches!(
        bad.validate(true),
        Err(TermstructError::FellerViolation { .. })
    ));

    Ok(())
}

// ============================================================================
// 5. Real Empirical Fleet Data Validation (NY Fed ACM 1961-2026 & UST CMT)
// ============================================================================

#[test]
fn test_real_nyfed_acm_and_ust_empirical_validation() -> Result<()> {
    let real_dir = std::env::var("REAL_DATA_DIR")
        .unwrap_or_else(|_| "/tmp/rust-econ-fleet/real_data".to_string());
    let acm_path = Path::new(&real_dir).join("acm_term_premia_real.csv");
    let ust_path = Path::new(&real_dir).join("ust_yield_curve_real.csv");

    if !acm_path.exists() || !ust_path.exists() {
        return Ok(());
    }

    // 1. Load real NY Fed ACM monthly 10-maturity panel (786 months, 1961-2026)
    let nyfed = load_nyfed_acm_monthly_csv(&acm_path)?;
    assert_eq!(nyfed.fitted_yields.n_obs(), 786);
    assert_eq!(nyfed.fitted_yields.n_maturities(), 10);

    // 2. Run 5-factor ACM estimation on real 1961-2026 panel
    let acm_model = AcmModel::new(AcmConfig::default())?;
    let acm_res = acm_model.fit_panel(&nyfed.fitted_yields)?;
    assert!(acm_res.var_estimate.spectral_radius < 1.05);
    assert!(
        acm_res.yield_rmse < 0.0025,
        "ACM empirical RMSE={}",
        acm_res.yield_rmse
    );

    // Check correlation between our estimated 10Y term premium (col 119) and published NY Fed 10Y TP (col 9)
    let t_obs = nyfed.fitted_yields.n_obs();
    let mut est_tp10 = Vec::with_capacity(t_obs);
    let mut pub_tp10 = Vec::with_capacity(t_obs);
    for t in 0..t_obs {
        est_tp10.push(acm_res.decomposition.term_premia.get(t, 119)?);
        pub_tp10.push(nyfed.published_term_premia.yields.get(t, 9)?);
    }
    let corr = pearson_corr(&est_tp10, &pub_tp10);
    assert!(
        corr > 0.90,
        "expected strong empirical correlation with published NY Fed 10Y term premium, got {corr:.4}"
    );

    // 3. Run 3-factor JSZ canonical MLE on real 1961-2026 panel
    let jsz_cfg = JszConfig {
        multi_starts: 4,
        ..JszConfig::default()
    };
    let jsz_model = JszModel::new(jsz_cfg)?;
    let jsz_res = jsz_model.fit_panel(&nyfed.fitted_yields)?;
    assert!(
        jsz_res.yield_rmse < 0.002,
        "JSZ empirical RMSE={}",
        jsz_res.yield_rmse
    );
    assert!(jsz_res.likelihood.total_log_lik.is_finite());

    // 4. Run Vasicek & CIR Kalman MLE on real daily US Treasury CMT yield curve (2022-2026)
    let ust_tenors = [
        "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y",
    ];
    let ust_panel = load_ust_cmt_csv(&ust_path, &ust_tenors)?;
    assert!(ust_panel.n_obs() >= 1100);
    assert_eq!(ust_panel.n_maturities(), 10);

    let v_res = VasicekModel::new(VasicekKalmanConfig {
        compute_standard_errors: false,
        ..VasicekKalmanConfig::default()
    })
    .fit_panel(&ust_panel)?;
    assert!(v_res.kalman.log_lik.is_finite());
    assert!(v_res.yield_rmse < 0.015);

    let c_res = CirModel::new(CirKalmanConfig {
        enforce_feller: true,
        compute_standard_errors: false,
        ..CirKalmanConfig::default()
    })?
    .fit_panel(&ust_panel)?;
    assert!(c_res.kalman.log_lik.is_finite());
    assert!(c_res.feller_ratio >= 1.0);
    assert!(c_res.yield_rmse < 0.015);

    // Verify numerical 4-point gradient helper compiles and works cleanly
    let g4 = numerical_gradient_4pt(&[1.0, 2.0], 1e-5, |v| Ok(v[0].powi(3) + v[1].powi(2)))?;
    assert!((g4[0] - 3.0).abs() < 1e-10);
    assert!((g4[1] - 4.0).abs() < 1e-10);

    Ok(())
}

fn pearson_corr(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for (&a, &b) in x.iter().zip(y.iter()) {
        let da = a - mx;
        let db = b - my;
        num += da * db;
        vx += da * da;
        vy += db * db;
    }
    num / (vx * vy).sqrt()
}

// ============================================================================
// 6. Extended Coverage: Inverse CDFs, Bivariate Normal, RK45, Newton, RNG,
//    ACM Inference Modes (HAC/Cluster/Bootstrap/Permutation), & Streaming IO
// ============================================================================

#[test]
fn test_inverse_cdfs_bivariate_normal_rk45_and_newton() -> Result<()> {
    // 1. Chi2 inverse CDF round-trip to < 1e-12
    for &df in &[1.0, 2.0, 5.0, 25.0] {
        for &p in &[0.01, 0.1, 0.5, 0.9, 0.99] {
            let x = chi2_inv_cdf(p, df)?;
            let p_back = chi2_cdf(x, df)?;
            assert!(
                (p_back - p).abs() < 1e-12,
                "chi2 df={df} p={p} back={p_back}"
            );
        }
    }

    // 2. Student-t inverse CDF round-trip to < 1e-12
    for &df in &[1.0, 2.0, 5.0, 30.0] {
        for &p in &[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99] {
            let t = student_t_inv_cdf(p, df)?;
            let p_back = student_t_cdf(t, df)?;
            assert!((p_back - p).abs() < 1e-12, "t df={df} p={p} back={p_back}");
        }
    }

    // 3. F inverse CDF round-trip to < 1e-12
    for &(d1, d2) in &[(1.0, 1.0), (3.0, 10.0), (10.0, 40.0)] {
        for &p in &[0.05, 0.5, 0.95] {
            let f = f_inv_cdf(p, d1, d2)?;
            let p_back = f_cdf(f, d1, d2)?;
            assert!(
                (p_back - p).abs() < 1e-12,
                "F({d1},{d2}) p={p} back={p_back}"
            );
        }
    }

    // 4. Bivariate normal CDF exact identities:
    // Phi_2(0, 0; rho) = 0.25 + asin(rho) / (2*pi)
    for &rho in &[-0.95_f64, -0.5, 0.0, 0.5, 0.95] {
        let exact = 0.25 + rho.asin() / (2.0 * PI);
        let got = bivariate_normal_cdf(0.0, 0.0, rho)?;
        assert!(
            (got - exact).abs() < 1e-13,
            "rho={rho}: got={got}, exact={exact}"
        );
    }
    assert!((bivariate_normal_cdf(1.0, -0.5, 1.0)? - normal_cdf(-0.5)).abs() < 1e-14);
    assert!(
        (bivariate_normal_cdf(1.0, 0.5, -1.0)? - (normal_cdf(1.0) - normal_cdf(-0.5))).abs()
            < 1e-14
    );

    // 5. log_sum_exp & WelfordStats
    let lse = log_sum_exp(&[1000.0, 1000.0, 1000.0])?;
    assert!((lse - (1000.0 + 3.0_f64.ln())).abs() < 1e-12);
    let mut w = WelfordStats::new();
    for &v in &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
        w.update(v);
    }
    assert_eq!(w.count(), 8);
    assert!((w.mean() - 5.0).abs() < 1e-14);
    assert!((w.variance_mle().unwrap_or(0.0) - 4.0).abs() < 1e-14);
    assert!((w.variance_unbiased().unwrap_or(0.0) - (32.0 / 7.0)).abs() < 1e-14);

    // 6. Dormand-Prince RK45 vs exact Vasicek & CIR continuous-time Riccati ODEs (< 1e-12)
    let vp = VasicekParams {
        kappa_p: 0.22,
        theta_p: 0.045,
        sigma: 0.014,
        lambda: -0.18,
        lambda_1: 0.05,
    };
    let v_ode = rk45_integrate(0.0, 10.0, &[0.0, 0.0], &Rk45Config::default(), |_t, y| {
        let b = y[1];
        let da = -vp.kappa_theta_q() * b + 0.5 * vp.sigma * vp.sigma * b * b;
        let db = 1.0 - vp.kappa_q() * b;
        Ok(vec![da, db])
    })?;
    let v_exact = VasicekModel::bond_pricing(&vp, 10.0)?;
    assert!((v_ode[0] - v_exact.a).abs() < 1e-12);
    assert!((v_ode[1] - v_exact.b).abs() < 1e-12);

    let cp = CirParams {
        kappa_p: 0.30,
        theta_p: 0.048,
        sigma: 0.085,
        lambda: -0.06,
    };
    let c_ode = rk45_integrate(0.0, 15.0, &[0.0, 0.0], &Rk45Config::default(), |_t, y| {
        let b = y[1];
        let da = -cp.kappa_p * cp.theta_p * b;
        let db = 1.0 - cp.kappa_q() * b - 0.5 * cp.sigma * cp.sigma * b * b;
        Ok(vec![da, db])
    })?;
    let c_exact = CirModel::bond_pricing(&cp, 15.0)?;
    assert!((c_ode[0] - c_exact.a).abs() < 1e-12);
    assert!((c_ode[1] - c_exact.b).abs() < 1e-12);

    // 7. Exact branch continuity across Vasicek |kq*tau|=0.1 and CIR gamma*tau=0.05
    let v_sw = VasicekParams {
        kappa_p: 0.1,
        theta_p: 0.05,
        sigma: 0.015,
        lambda: -0.1,
        lambda_1: 0.0,
    };
    let v_lo = VasicekModel::bond_pricing(&v_sw, 0.999999)?;
    let v_hi = VasicekModel::bond_pricing(&v_sw, 1.000001)?;
    assert!((v_lo.a - v_hi.a).abs() < 1e-7);
    assert!((v_lo.b - v_hi.b).abs() < 3e-6);

    let tau_cir_sw = 0.05 / cp.gamma();
    let c_lo = CirModel::bond_pricing(&cp, tau_cir_sw - 1e-7)?;
    let c_hi = CirModel::bond_pricing(&cp, tau_cir_sw + 1e-7)?;
    assert!((c_lo.a - c_hi.a).abs() < 1e-8);
    assert!((c_lo.b - c_hi.b).abs() < 1e-6);

    // 8. 1D & Multivariate Newton-Raphson
    let root = newton_raphson_1d(1.5, 1e-13, 50, |x| Ok((x * x - 2.0, 2.0 * x)))?;
    assert!((root - 2.0_f64.sqrt()).abs() < 1e-13);

    let sys_sol = newton_raphson_system(&[0.8, 0.8], 1e-12, 50, |x| {
        let f = vec![x[0] * x[0] + x[1] * x[1] - 1.0, x[0] - x[1]];
        let j = Matrix::from_row_major(2, 2, vec![2.0 * x[0], 2.0 * x[1], 1.0, -1.0])?;
        Ok((f, j))
    })?;
    let inv_s2 = 1.0 / 2.0_f64.sqrt();
    assert!((sys_sol[0] - inv_s2).abs() < 1e-12);
    assert!((sys_sol[1] - inv_s2).abs() < 1e-12);

    Ok(())
}

#[test]
fn test_rng_xoshiro256starstar_distributions_and_jump() -> Result<()> {
    let mut rng = Xoshiro256StarStar::seed_from_u64(98765);
    let mut rng_jumped = rng.clone();
    rng_jumped.jump();
    assert_ne!(rng.next_u64(), rng_jumped.next_u64());

    let n = 15_000;
    // Gamma(shape=0.5, scale=2.0) => mean = 1.0
    let mut g_small = 0.0;
    let mut g_large = 0.0;
    let mut beta_sum = 0.0;
    let mut pois_small = 0.0;
    let mut pois_large = 0.0;
    let mut t_mean = 0.0;
    for _ in 0..n {
        g_small += rng.next_gamma(0.5, 2.0)?;
        g_large += rng.next_gamma(3.5, 1.5)?;
        beta_sum += rng.next_beta(2.0, 5.0)?;
        pois_small += rng.next_poisson(4.5)? as f64;
        pois_large += rng.next_poisson(55.0)? as f64;
        t_mean += rng.next_student_t(10.0)?;
    }
    let nf = n as f64;
    assert!((g_small / nf - 1.0).abs() < 0.06);
    assert!((g_large / nf - 5.25).abs() < 0.10);
    assert!((beta_sum / nf - (2.0 / 7.0)).abs() < 0.01);
    assert!((pois_small / nf - 4.5).abs() < 0.08);
    assert!((pois_large / nf - 55.0).abs() < 0.35);
    assert!((t_mean / nf).abs() < 0.05);

    let dir = rng.next_dirichlet(&[1.0, 2.0, 3.0])?;
    assert_eq!(dir.len(), 3);
    assert!((dir.iter().sum::<f64>() - 1.0).abs() < 1e-14);

    let cov = Matrix::from_row_major(2, 2, vec![1.0, 0.5, 0.5, 1.0])?;
    let chol = Cholesky::decompose(&cov)?;
    let mvn = rng.next_multivariate_normal(&[1.0, -2.0], &chol)?;
    assert_eq!(mvn.len(), 2);
    assert!(mvn.iter().all(|v| v.is_finite()));

    let mut perm = vec![0usize, 1, 2, 3, 4, 5, 6, 7];
    rng.shuffle(&mut perm);
    perm.sort();
    assert_eq!(perm, vec![0, 1, 2, 3, 4, 5, 6, 7]);

    Ok(())
}

#[test]
fn test_acm_hac_clustered_bootstrap_permutation_and_io_json() -> Result<()> {
    // 1. Streaming CsvReader with UTF-8 BOM, quoted/escaped fields, typed accessors, & missing values
    let csv_bytes = "\u{feff}date,id,label,rate,opt\n\
                     2025-01-31,101,\"US \"\"10Y\"\", Par\",4.25,NA\n\
                     2025-02-28,102,UST-2Y,4.10,3.95\n";
    let mut reader = CsvReader::from_reader(Cursor::new(csv_bytes.as_bytes()))?;
    assert_eq!(reader.headers(), &["date", "id", "label", "rate", "opt"]);

    let row1 = reader
        .next_row()?
        .ok_or_else(|| TermstructError::InvalidInput("missing row1".into()))?;
    assert_eq!(row1.get_str_by_name("date")?, "2025-01-31");
    assert_eq!(row1.get_i64_by_name("id")?, 101);
    assert_eq!(row1.get_str_by_name("label")?, "US \"10Y\", Par");
    assert!((row1.get_f64_by_name("rate")? - 4.25).abs() < 1e-15);
    assert_eq!(row1.get_optional_f64(4)?, None);

    let row2 = reader
        .next_row()?
        .ok_or_else(|| TermstructError::InvalidInput("missing row2".into()))?;
    assert_eq!(row2.get_i64(1)?, 102);
    assert_eq!(row2.get_optional_f64(4)?, Some(3.95));
    assert!(reader.next_row()?.is_none());

    // 2. JsonValue compact & pretty serialization
    let jv = JsonValue::Object(vec![
        ("name".into(), JsonValue::Str("termstruct".into())),
        ("ok".into(), JsonValue::Bool(true)),
        ("count".into(), JsonValue::Int(4)),
        ("vals".into(), JsonValue::from_f64_slice(&[1.0, f64::NAN])),
        ("empty".into(), JsonValue::Null),
    ]);
    let compact = jv.to_json_string();
    assert!(compact.contains("\"name\":\"termstruct\""));
    assert!(compact.contains("null"));
    assert!(jv.to_json_pretty().contains('\n'));

    // 3. Synthetic 10-maturity monthly panel for ACM HAC / Clustered / Bootstrap / Permutation & JSZ FullCrossSection
    let mut rng = Xoshiro256StarStar::seed_from_u64(2026);
    let t_obs = 120usize;
    let m = 10usize;
    let mats_yr: Vec<f64> = (1..=m).map(|y| y as f64).collect();
    let mut y_data = Vec::with_capacity(t_obs * m);
    let mut dates = Vec::with_capacity(t_obs);
    let mut lv = 0.045;
    let mut sl = -0.012;
    let mut cv = 0.006;
    for t in 0..t_obs {
        dates.push(format!("2015-{:03}", t + 1));
        lv = 0.045 + 0.96 * (lv - 0.045) + 0.002 * rng.next_standard_normal();
        sl = -0.012 + 0.92 * (sl + 0.012) + 0.0015 * rng.next_standard_normal();
        cv = 0.006 + 0.82 * (cv - 0.006) + 0.001 * rng.next_standard_normal();
        for &tau in &mats_yr {
            let f1 = (1.0 - (-0.45 * tau).exp()) / (0.45 * tau);
            let f2 = f1 - (-0.45 * tau).exp();
            y_data.push(lv + sl * f1 + cv * f2 + 0.0004 * rng.next_standard_normal());
        }
    }
    let panel = YieldPanel::new(
        dates,
        mats_yr,
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;

    for cov_mode in [
        AcmCovarianceMode::Homoskedastic,
        AcmCovarianceMode::Heteroskedastic,
        AcmCovarianceMode::NeweyWest { lags: 4 },
        AcmCovarianceMode::Clustered { cluster_size: 12 },
    ] {
        let model = AcmModel::new(AcmConfig {
            n_factors: 3,
            max_maturity_periods: 120,
            dof: DofCorrection::Unbiased,
            covariance_mode: cov_mode,
            ..AcmConfig::default()
        })?;
        let res = model.fit_panel(&panel)?;
        assert!(res
            .asymptotic_cov
            .se_lambda_0
            .iter()
            .all(|&s| s.is_finite() && s > 0.0));
        assert!(res
            .asymptotic_cov
            .p_lambda_0
            .iter()
            .all(|&p| (0.0..=1.0).contains(&p)));
        assert!(acm_result_to_json(&res)?
            .to_json_string()
            .contains("\"model\":\"acm\""));
    }

    // Bootstrap & Permutation tests on ACM
    let acm_m = AcmModel::new(AcmConfig {
        n_factors: 3,
        max_maturity_periods: 120,
        ..AcmConfig::default()
    })?;
    let acm_fit = acm_m.fit_panel(&panel)?;
    let boot = acm_m.bootstrap_panel(
        &panel,
        &acm_fit,
        &AcmBootstrapConfig {
            n_replications: 16,
            confidence_level: 0.90,
            seed: 42,
            n_threads: 2,
        },
    )?;
    assert!(boot.n_valid >= 10);
    assert_eq!(boot.se_lambda_0.len(), 3);
    assert_eq!(boot.max_maturity_tp_se.len(), t_obs);
    assert!(boot
        .max_maturity_tp_se
        .iter()
        .all(|&s| s.is_finite() && s >= 0.0));

    let pca = acm_fit
        .pca
        .as_ref()
        .ok_or_else(|| TermstructError::InvalidInput("missing pca".into()))?;
    // Build excess returns matrix matching fitted maturities for permutation test
    let perm_res = acm_m.permutation_test(
        &acm_fit,
        &pca.factors,
        &acm_fit.excess_return_estimate.residuals,
        16,
        99,
    )?;
    assert!((0.0..=1.0).contains(&perm_res.p_value));
    assert_eq!(perm_res.n_permutations, 16);

    // JSZ FullCrossSection & unconcentrated k_inf_q + JSON serializer
    let jsz_m = JszModel::new(JszConfig {
        n_factors: 3,
        max_maturity_periods: 120,
        likelihood_convention: JszLikelihoodConvention::FullCrossSection,
        concentrate_k_inf_q: false,
        multi_starts: 2,
        compute_standard_errors: false,
        ..JszConfig::default()
    })?;
    let jsz_fit = jsz_m.fit_panel(&panel)?;
    assert!(jsz_fit.likelihood.total_log_lik.is_finite());
    assert!(jsz_result_to_json(&jsz_fit)
        .to_json_string()
        .contains("\"model\":\"jsz\""));

    // Vasicek extended lambda_1 + CIR JSON serializer
    let v_fit = VasicekModel::new(VasicekKalmanConfig {
        estimate_lambda_1: true,
        compute_standard_errors: true,
        ..VasicekKalmanConfig::default()
    })
    .fit_panel(&panel)?;
    assert!(v_fit.sandwich_standard_errors.is_some());
    assert!(v_fit.p_values.is_some());
    assert!(vasicek_result_to_json(&v_fit)
        .to_json_string()
        .contains("\"model\":\"vasicek\""));

    let c_fit = CirModel::new(CirKalmanConfig {
        enforce_feller: true,
        compute_standard_errors: true,
        ..CirKalmanConfig::default()
    })?
    .fit_panel(&panel)?;
    assert!(c_fit.sandwich_standard_errors.is_some());
    assert!(cir_result_to_json(&c_fit)
        .to_json_string()
        .contains("\"model\":\"cir\""));

    // Validation error checks (no panics on invalid inputs)
    assert!(AcmModel::new(AcmConfig {
        n_factors: 0,
        ..AcmConfig::default()
    })
    .is_err());
    assert!(Matrix::from_row_major(2, 2, vec![1.0, f64::NAN, 0.0, 1.0]).is_err());

    Ok(())
}
