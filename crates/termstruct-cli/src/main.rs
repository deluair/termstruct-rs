//! Zero-dependency production command-line interface for `termstruct-rs`.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use termstruct_core::io::{
    load_nyfed_acm_monthly_csv, load_ust_cmt_csv, load_wide_yield_csv, load_yield_panel_auto,
    DetectedCsvFormat, JsonValue, LoadedYieldDataset,
};
use termstruct_core::{
    resolve_threads, AcmBootstrapConfig, AcmConfig, AcmConvexityMode, AcmModel, AcmResult,
    CirKalmanConfig, CirModel, CirParams, CirResult, Frequency, JszConfig, JszModel, JszResult,
    KahanSum, Matrix, TermstructError, VasicekKalmanConfig, VasicekModel, VasicekParams,
    VasicekResult, Xoshiro256PlusPlus, YieldPanel, YieldUnits,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_usage() {
    println!("termstruct {VERSION} — Affine Term Structure Models in Pure Base Rust");
    println!();
    println!("USAGE:");
    println!("  termstruct <COMMAND> [OPTIONS]");
    println!();
    println!("COMMANDS:");
    println!("  estimate  Run estimator on CSV data and output JSON with estimates + elapsed_ms");
    println!("  parity    Run exact parity suite (ACM, JSZ, Vasicek, CIR) and write full JSON");
    println!("  bench     Run cold + warm end-to-end timing benchmark and output median_ms JSON");
    println!("  demo      Run self-contained synthetic affine yield curve demo with summary");
    println!("  acm       Alias for `estimate --model acm`");
    println!("  jsz       Alias for `estimate --model jsz`");
    println!("  vasicek   Alias for `estimate --model vasicek`");
    println!("  cir       Alias for `estimate --model cir`");
    println!("  info      Print default model configurations and crate metadata");
    println!();
    println!("OPTIONS:");
    println!("  --input, -i <PATH>      Input CSV path (required for estimate/parity/bench)");
    println!("  --output, -o <PATH>     Optional JSON output file path (also prints to stdout)");
    println!("  --model, -m <MODEL>     acm | jsz | vasicek | cir | all (default: acm)");
    println!("  --format, -f <FMT>      auto | nyfed | ust | wide (default: auto)");
    println!("  --threads, -t <N>       Worker thread count (0 = available_parallelism)");
    println!("  --runs, -r <R>          Warm benchmark iterations for `bench` (default: 3)");
    println!("  --factors, -k <K>       Number of pricing factors (default: 5 for acm, 3 for jsz)");
    println!("  --max-maturity <N>      Max output maturity in periods (default: 120)");
    println!("  --bootstrap <B>         Optional ACM residual bootstrap replications");
    println!("  --enforce-feller        Enforce CIR Feller condition 2*kappa*theta >= sigma^2");
    println!(
        "  --heteroskedastic       Use maturity-specific measurement error stds (vasicek/cir)"
    );
    println!("  --no-se                 Skip numerical Hessian SEs for faster JSZ/Vasicek/CIR");
    println!("  --pretty                Pretty-print JSON output");
    println!("  -h, --help              Print help information");
    println!("  -V, --version           Print version information");
}

#[derive(Debug, Clone)]
struct CliOpts {
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    model: String,
    format: String,
    threads: usize,
    runs: usize,
    factors: Option<usize>,
    max_maturity: usize,
    bootstrap: Option<usize>,
    enforce_feller: bool,
    heteroskedastic: bool,
    no_se: bool,
    pretty: bool,
}

impl Default for CliOpts {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            model: "acm".to_string(),
            format: "auto".to_string(),
            threads: 0,
            runs: 3,
            factors: None,
            max_maturity: 120,
            bootstrap: None,
            enforce_feller: false,
            heteroskedastic: false,
            no_se: false,
            pretty: false,
        }
    }
}

fn parse_opts(args: &[String], default_model: &str) -> Result<CliOpts, TermstructError> {
    let mut opts = CliOpts {
        model: default_model.to_string(),
        ..CliOpts::default()
    };

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (arg, None),
        };

        let mut next_val = |name: &str| -> Result<String, TermstructError> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| TermstructError::InvalidInput(format!("{name} requires a value")))
        };

        match flag {
            "--input" | "-i" => opts.input = Some(PathBuf::from(next_val(flag)?)),
            "--output" | "-o" => opts.output = Some(PathBuf::from(next_val(flag)?)),
            "--model" | "-m" => opts.model = next_val(flag)?.to_ascii_lowercase(),
            "--format" | "-f" => opts.format = next_val(flag)?.to_ascii_lowercase(),
            "--threads" | "-t" => {
                let raw = next_val(flag)?;
                opts.threads = raw.parse().map_err(|_| {
                    TermstructError::InvalidInput(format!("invalid --threads '{raw}'"))
                })?;
            }
            "--runs" | "-r" => {
                let raw = next_val(flag)?;
                let r: usize = raw.parse().map_err(|_| {
                    TermstructError::InvalidInput(format!("invalid --runs '{raw}'"))
                })?;
                if r == 0 {
                    return Err(TermstructError::InvalidInput("--runs must be >= 1".into()));
                }
                opts.runs = r;
            }
            "--factors" | "-k" => {
                let raw = next_val(flag)?;
                let k: usize = raw.parse().map_err(|_| {
                    TermstructError::InvalidInput(format!("invalid --factors '{raw}'"))
                })?;
                opts.factors = Some(k);
            }
            "--max-maturity" => {
                let raw = next_val(flag)?;
                opts.max_maturity = raw.parse().map_err(|_| {
                    TermstructError::InvalidInput(format!("invalid --max-maturity '{raw}'"))
                })?;
            }
            "--bootstrap" => {
                let raw = next_val(flag)?;
                let b: usize = raw.parse().map_err(|_| {
                    TermstructError::InvalidInput(format!("invalid --bootstrap '{raw}'"))
                })?;
                opts.bootstrap = Some(b);
            }
            "--enforce-feller" => opts.enforce_feller = true,
            "--heteroskedastic" => opts.heteroskedastic = true,
            "--no-se" => opts.no_se = true,
            "--pretty" => opts.pretty = true,
            other => {
                return Err(TermstructError::InvalidInput(format!(
                    "unrecognized option '{other}'"
                )));
            }
        }
        i += 1;
    }

    Ok(opts)
}

fn load_dataset(opts: &CliOpts) -> Result<LoadedYieldDataset, TermstructError> {
    let path = opts.input.as_ref().ok_or_else(|| {
        TermstructError::InvalidInput("missing required --input <PATH> argument".into())
    })?;
    match opts.format.as_str() {
        "auto" => load_yield_panel_auto(path, Frequency::Monthly, None),
        "nyfed" => {
            let ds = load_nyfed_acm_monthly_csv(path)?;
            let panel = ds.fitted_yields.clone();
            Ok(LoadedYieldDataset {
                format: DetectedCsvFormat::NyFedAcm,
                panel,
                nyfed_reference: Some(ds),
            })
        }
        "ust" => {
            let tenors = [
                "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y",
            ];
            let panel = load_ust_cmt_csv(path, &tenors)?;
            Ok(LoadedYieldDataset {
                format: DetectedCsvFormat::UstCmt,
                panel,
                nyfed_reference: None,
            })
        }
        "wide" => {
            let panel =
                load_wide_yield_csv(path, Frequency::Monthly, YieldUnits::DecimalAnnualized)?;
            Ok(LoadedYieldDataset {
                format: DetectedCsvFormat::WideYield,
                panel,
                nyfed_reference: None,
            })
        }
        other => Err(TermstructError::InvalidInput(format!(
            "unsupported --format '{other}' (expected auto, nyfed, ust, or wide)"
        ))),
    }
}

fn write_and_print_json(
    value: &JsonValue,
    output_path: Option<&Path>,
    pretty: bool,
) -> Result<(), TermstructError> {
    let text = if pretty {
        value.to_json_pretty()
    } else {
        value.to_json_string()
    };
    if let Some(path) = output_path {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, format!("{text}\n"))?;
    }
    println!("{text}");
    Ok(())
}

fn effective_acm_factors(panel: &YieldPanel, requested: Option<usize>) -> usize {
    let m = panel.n_maturities();
    match requested {
        Some(k) => k,
        None => 5.min(m.saturating_sub(1)).max(1),
    }
}

fn effective_jsz_factors(panel: &YieldPanel, requested: Option<usize>) -> usize {
    let m = panel.n_maturities();
    match requested {
        Some(k) => k,
        None => 3.min(m.saturating_sub(1)).max(1),
    }
}

fn effective_max_maturity(panel: &YieldPanel, requested: usize) -> usize {
    let max_obs = panel
        .maturities_periods
        .as_ref()
        .and_then(|v| v.iter().copied().max())
        .unwrap_or(120);
    requested.max(max_obs)
}

fn col_summary_json(mat: &Matrix, col: usize) -> Result<JsonValue, TermstructError> {
    let n = mat.rows();
    let mut sum = KahanSum::new();
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for t in 0..n {
        let v = mat.get(t, col)?;
        sum.add(v);
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let mean = sum.value() / (n as f64);
    let mut ssq = KahanSum::new();
    for t in 0..n {
        let d = mat.get(t, col)? - mean;
        ssq.add(d * d);
    }
    let std = if n > 1 {
        (ssq.value() / ((n - 1) as f64)).sqrt()
    } else {
        0.0
    };
    Ok(JsonValue::Object(vec![
        ("first".into(), JsonValue::Float(mat.get(0, col)?)),
        ("last".into(), JsonValue::Float(mat.get(n - 1, col)?)),
        ("mean".into(), JsonValue::Float(mean)),
        ("std".into(), JsonValue::Float(std)),
        ("min".into(), JsonValue::Float(min_v)),
        ("max".into(), JsonValue::Float(max_v)),
    ]))
}

fn pearson_corr_and_rmse(a: &[f64], b: &[f64]) -> (f64, f64) {
    let n = a.len().min(b.len());
    if n < 2 {
        return (0.0, 0.0);
    }
    let mut sa = KahanSum::new();
    let mut sb = KahanSum::new();
    for i in 0..n {
        sa.add(a[i]);
        sb.add(b[i]);
    }
    let ma = sa.value() / (n as f64);
    let mb = sb.value() / (n as f64);
    let mut cov = KahanSum::new();
    let mut va = KahanSum::new();
    let mut vb = KahanSum::new();
    let mut sq_err = KahanSum::new();
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        cov.add(da * db);
        va.add(da * da);
        vb.add(db * db);
        let diff = a[i] - b[i];
        sq_err.add(diff * diff);
    }
    let denom = (va.value() * vb.value()).sqrt();
    let corr = if denom > 1e-30 {
        cov.value() / denom
    } else {
        0.0
    };
    let rmse = (sq_err.value() / (n as f64)).sqrt();
    (corr, rmse)
}

fn acm_to_detailed_json(
    panel: &YieldPanel,
    res: &AcmResult,
    include_full_loadings: bool,
    nyfed_ref: Option<&termstruct_core::io::NyFedAcmDataset>,
) -> Result<JsonValue, TermstructError> {
    let last = res.decomposition.dates.len() - 1;
    let n_out = res.decomposition.maturities_periods.len();
    let last_col = n_out - 1;

    let mut fields = vec![
        ("model".into(), JsonValue::Str("acm".into())),
        ("n_obs".into(), JsonValue::Int(panel.n_obs() as i64)),
        (
            "n_maturities".into(),
            JsonValue::Int(panel.n_maturities() as i64),
        ),
        (
            "n_factors".into(),
            JsonValue::Int(res.config.n_factors as i64),
        ),
        (
            "max_maturity_periods".into(),
            JsonValue::Int(res.config.max_maturity_periods as i64),
        ),
        ("mu".into(), JsonValue::from_f64_slice(&res.var_estimate.mu)),
        ("phi".into(), JsonValue::from_matrix(&res.var_estimate.phi)),
        (
            "sigma".into(),
            JsonValue::from_matrix(&res.var_estimate.sigma),
        ),
        (
            "spectral_radius".into(),
            JsonValue::Float(res.var_estimate.spectral_radius),
        ),
        ("delta_0".into(), JsonValue::Float(res.var_estimate.delta_0)),
        (
            "delta_1".into(),
            JsonValue::from_f64_slice(&res.var_estimate.delta_1),
        ),
        (
            "short_rate_variance".into(),
            JsonValue::Float(res.var_estimate.short_rate_variance),
        ),
        (
            "return_maturities_periods".into(),
            JsonValue::Array(
                res.excess_return_estimate
                    .return_maturities_periods
                    .iter()
                    .map(|&m| JsonValue::Int(m as i64))
                    .collect(),
            ),
        ),
        (
            "intercept_a".into(),
            JsonValue::from_f64_slice(&res.excess_return_estimate.intercept_a),
        ),
        (
            "beta".into(),
            JsonValue::from_matrix(&res.excess_return_estimate.beta),
        ),
        (
            "slope_c".into(),
            JsonValue::from_matrix(&res.excess_return_estimate.slope_c),
        ),
        (
            "sigma_sq".into(),
            JsonValue::Float(res.excess_return_estimate.sigma_sq),
        ),
        (
            "step2_r_squared".into(),
            JsonValue::from_f64_slice(&res.excess_return_estimate.r_squared),
        ),
        (
            "lambda_0".into(),
            JsonValue::from_f64_slice(&res.risk_prices.lambda_0),
        ),
        (
            "lambda_1".into(),
            JsonValue::from_matrix(&res.risk_prices.lambda_1),
        ),
        (
            "mu_q".into(),
            JsonValue::from_f64_slice(&res.risk_prices.mu_q),
        ),
        (
            "phi_q".into(),
            JsonValue::from_matrix(&res.risk_prices.phi_q),
        ),
        (
            "se_lambda_0".into(),
            JsonValue::from_f64_slice(&res.asymptotic_cov.se_lambda_0),
        ),
        (
            "se_lambda_1".into(),
            JsonValue::from_matrix(&res.asymptotic_cov.se_lambda_1),
        ),
        (
            "z_lambda_0".into(),
            JsonValue::from_f64_slice(&res.asymptotic_cov.z_lambda_0),
        ),
        (
            "p_lambda_0".into(),
            JsonValue::from_f64_slice(&res.asymptotic_cov.p_lambda_0),
        ),
        (
            "wald_joint".into(),
            JsonValue::Float(res.wald_tests.joint_stat),
        ),
        (
            "wald_joint_p".into(),
            JsonValue::Float(res.wald_tests.joint_p_value()?),
        ),
        (
            "wald_lambda_0".into(),
            JsonValue::Float(res.wald_tests.lambda_0_stat),
        ),
        (
            "wald_lambda_0_p".into(),
            JsonValue::Float(res.wald_tests.lambda_0_p_value()?),
        ),
        (
            "wald_lambda_1".into(),
            JsonValue::Float(res.wald_tests.lambda_1_stat),
        ),
        (
            "wald_lambda_1_p".into(),
            JsonValue::Float(res.wald_tests.lambda_1_p_value()?),
        ),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
        (
            "first_date".into(),
            JsonValue::Str(res.decomposition.dates[0].clone()),
        ),
        (
            "last_date".into(),
            JsonValue::Str(res.decomposition.dates[last].clone()),
        ),
        (
            "last_max_mat_yield".into(),
            JsonValue::Float(res.decomposition.fitted_yields.get(last, last_col)?),
        ),
        (
            "last_max_mat_rf".into(),
            JsonValue::Float(res.decomposition.risk_neutral_yields.get(last, last_col)?),
        ),
        (
            "last_max_mat_tp".into(),
            JsonValue::Float(res.decomposition.term_premia.get(last, last_col)?),
        ),
        (
            "max_mat_fitted_summary".into(),
            col_summary_json(&res.decomposition.fitted_yields, last_col)?,
        ),
        (
            "max_mat_rf_summary".into(),
            col_summary_json(&res.decomposition.risk_neutral_yields, last_col)?,
        ),
        (
            "max_mat_tp_summary".into(),
            col_summary_json(&res.decomposition.term_premia, last_col)?,
        ),
    ];

    if include_full_loadings {
        fields.push(("a_n".into(), JsonValue::from_f64_slice(&res.loadings.a)));
        fields.push(("b_n".into(), JsonValue::from_matrix(&res.loadings.b)));
        fields.push((
            "a_n_rf".into(),
            JsonValue::from_f64_slice(&res.loadings.a_rf),
        ));
        fields.push(("b_n_rf".into(), JsonValue::from_matrix(&res.loadings.b_rf)));
        fields.push((
            "a_n_eh".into(),
            JsonValue::from_f64_slice(&res.loadings.a_eh),
        ));
        fields.push((
            "cov_lambda".into(),
            JsonValue::from_matrix(&res.asymptotic_cov.cov_lambda),
        ));

        if let Some(obs_mats) = &panel.maturities_periods {
            let mut obs_last_y = Vec::with_capacity(obs_mats.len());
            let mut obs_last_rf = Vec::with_capacity(obs_mats.len());
            let mut obs_last_tp = Vec::with_capacity(obs_mats.len());
            let mut obs_first_tp = Vec::with_capacity(obs_mats.len());
            for &per in obs_mats {
                if per >= 1 && per <= n_out {
                    obs_last_y.push(res.decomposition.fitted_yields.get(last, per - 1)?);
                    obs_last_rf.push(res.decomposition.risk_neutral_yields.get(last, per - 1)?);
                    obs_last_tp.push(res.decomposition.term_premia.get(last, per - 1)?);
                    obs_first_tp.push(res.decomposition.term_premia.get(0, per - 1)?);
                }
            }
            fields.push((
                "obs_last_fitted_yields".into(),
                JsonValue::from_f64_slice(&obs_last_y),
            ));
            fields.push((
                "obs_last_risk_neutral_yields".into(),
                JsonValue::from_f64_slice(&obs_last_rf),
            ));
            fields.push((
                "obs_first_term_premia".into(),
                JsonValue::from_f64_slice(&obs_first_tp),
            ));
            fields.push((
                "obs_last_term_premia".into(),
                JsonValue::from_f64_slice(&obs_last_tp),
            ));
        }
    }

    if let Some(ds) = nyfed_ref {
        if let Some(obs_mats) = &panel.maturities_periods {
            let mut tp_corrs = Vec::with_capacity(obs_mats.len());
            let mut tp_rmses = Vec::with_capacity(obs_mats.len());
            let mut rf_corrs = Vec::with_capacity(obs_mats.len());
            let mut rf_rmses = Vec::with_capacity(obs_mats.len());
            let t_obs = panel.n_obs();
            for (j, &per) in obs_mats.iter().enumerate() {
                if per >= 1 && per <= n_out {
                    let mut est_tp = Vec::with_capacity(t_obs);
                    let mut pub_tp = Vec::with_capacity(t_obs);
                    let mut est_rf = Vec::with_capacity(t_obs);
                    let mut pub_rf = Vec::with_capacity(t_obs);
                    for t in 0..t_obs {
                        est_tp.push(res.decomposition.term_premia.get(t, per - 1)?);
                        pub_tp.push(ds.published_term_premia.yields.get(t, j)?);
                        est_rf.push(res.decomposition.risk_neutral_yields.get(t, per - 1)?);
                        pub_rf.push(ds.published_exp_short_rates.yields.get(t, j)?);
                    }
                    let (tc, tr) = pearson_corr_and_rmse(&est_tp, &pub_tp);
                    let (rc, rr) = pearson_corr_and_rmse(&est_rf, &pub_rf);
                    tp_corrs.push(tc);
                    tp_rmses.push(tr);
                    rf_corrs.push(rc);
                    rf_rmses.push(rr);
                }
            }
            fields.push((
                "nyfed_comparison".into(),
                JsonValue::Object(vec![
                    (
                        "tp_corr_by_maturity".into(),
                        JsonValue::from_f64_slice(&tp_corrs),
                    ),
                    (
                        "tp_rmse_by_maturity".into(),
                        JsonValue::from_f64_slice(&tp_rmses),
                    ),
                    (
                        "rf_corr_by_maturity".into(),
                        JsonValue::from_f64_slice(&rf_corrs),
                    ),
                    (
                        "rf_rmse_by_maturity".into(),
                        JsonValue::from_f64_slice(&rf_rmses),
                    ),
                ]),
            ));
        }
    }

    Ok(JsonValue::Object(fields))
}

fn jsz_to_detailed_json(
    panel: &YieldPanel,
    res: &JszResult,
    include_loadings: bool,
) -> Result<JsonValue, TermstructError> {
    let last = res.decomposition.dates.len() - 1;
    let last_col = res.decomposition.maturities_periods.len() - 1;
    let mut fields = vec![
        ("model".into(), JsonValue::Str("jsz".into())),
        ("n_obs".into(), JsonValue::Int(panel.n_obs() as i64)),
        (
            "n_maturities".into(),
            JsonValue::Int(panel.n_maturities() as i64),
        ),
        (
            "n_factors".into(),
            JsonValue::Int(res.config.n_factors as i64),
        ),
        (
            "lambda_q".into(),
            JsonValue::from_f64_slice(&res.canonical.lambda_q),
        ),
        ("k_inf_q".into(), JsonValue::Float(res.canonical.k_inf_q)),
        ("r_inf_q".into(), JsonValue::Float(res.canonical.r_inf_q)),
        ("sigma_e".into(), JsonValue::Float(res.canonical.sigma_e)),
        (
            "omega_p".into(),
            JsonValue::from_matrix(&res.canonical.omega_p),
        ),
        (
            "k0_p".into(),
            JsonValue::from_f64_slice(&res.portfolio.k0_p),
        ),
        ("k1_p".into(), JsonValue::from_matrix(&res.portfolio.k1_p)),
        (
            "k0_q".into(),
            JsonValue::from_f64_slice(&res.portfolio.k0_q),
        ),
        ("k1_q".into(), JsonValue::from_matrix(&res.portfolio.k1_q)),
        (
            "lambda_0p".into(),
            JsonValue::from_f64_slice(&res.portfolio.lambda_0p),
        ),
        (
            "lambda_1p".into(),
            JsonValue::from_matrix(&res.portfolio.lambda_1p),
        ),
        ("rho_0p".into(), JsonValue::Float(res.portfolio.rho_0p)),
        (
            "rho_1p".into(),
            JsonValue::from_f64_slice(&res.portfolio.rho_1p),
        ),
        (
            "total_log_lik".into(),
            JsonValue::Float(res.likelihood.total_log_lik),
        ),
        (
            "log_lik_p".into(),
            JsonValue::Float(res.likelihood.log_lik_p),
        ),
        (
            "log_lik_q".into(),
            JsonValue::Float(res.likelihood.log_lik_q),
        ),
        ("aic".into(), JsonValue::Float(res.likelihood.aic)),
        ("bic".into(), JsonValue::Float(res.likelihood.bic)),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
        ("iterations".into(), JsonValue::Int(res.iterations as i64)),
        ("status".into(), JsonValue::Str(format!("{:?}", res.status))),
        (
            "last_max_mat_yield".into(),
            JsonValue::Float(res.decomposition.fitted_yields.get(last, last_col)?),
        ),
        (
            "last_max_mat_rf".into(),
            JsonValue::Float(res.decomposition.risk_neutral_yields.get(last, last_col)?),
        ),
        (
            "last_max_mat_tp".into(),
            JsonValue::Float(res.decomposition.term_premia.get(last, last_col)?),
        ),
    ];

    if let Some(ref se) = res.standard_errors {
        fields.push(("standard_errors".into(), JsonValue::from_f64_slice(se)));
    }
    if let Some(ref sse) = res.sandwich_standard_errors {
        fields.push((
            "sandwich_standard_errors".into(),
            JsonValue::from_f64_slice(sse),
        ));
    }
    if let Some(ref pv) = res.p_values {
        fields.push(("p_values".into(), JsonValue::from_f64_slice(pv)));
    }
    if include_loadings {
        if let Some(obs_mats) = &panel.maturities_periods {
            let k = res.config.n_factors;
            let mut ap_obs = Vec::with_capacity(obs_mats.len());
            let mut ap_rf_obs = Vec::with_capacity(obs_mats.len());
            let mut bp_obs_data = Vec::with_capacity(obs_mats.len() * k);
            let mut bp_rf_obs_data = Vec::with_capacity(obs_mats.len() * k);
            for &per in obs_mats {
                let idx = per - 1;
                ap_obs.push(res.loadings.a_p_yield[idx]);
                ap_rf_obs.push(res.loadings.a_p_yield_rf[idx]);
                bp_obs_data.extend_from_slice(res.loadings.b_p_yield.row_slice(idx)?);
                bp_rf_obs_data.extend_from_slice(res.loadings.b_p_yield_rf.row_slice(idx)?);
            }
            fields.push(("a_p_obs".into(), JsonValue::from_f64_slice(&ap_obs)));
            fields.push((
                "b_p_obs".into(),
                JsonValue::from_matrix(&Matrix::from_row_major(obs_mats.len(), k, bp_obs_data)?),
            ));
            fields.push(("a_p_rf_obs".into(), JsonValue::from_f64_slice(&ap_rf_obs)));
            fields.push((
                "b_p_rf_obs".into(),
                JsonValue::from_matrix(&Matrix::from_row_major(obs_mats.len(), k, bp_rf_obs_data)?),
            ));
        }
    }

    Ok(JsonValue::Object(fields))
}

fn vasicek_to_detailed_json(
    panel: &YieldPanel,
    res: &VasicekResult,
    include_bond_pricing: bool,
) -> Result<JsonValue, TermstructError> {
    let mut fields = vec![
        ("model".into(), JsonValue::Str("vasicek".into())),
        ("n_obs".into(), JsonValue::Int(panel.n_obs() as i64)),
        (
            "n_maturities".into(),
            JsonValue::Int(panel.n_maturities() as i64),
        ),
        ("kappa_p".into(), JsonValue::Float(res.params.kappa_p)),
        ("theta_p".into(), JsonValue::Float(res.params.theta_p)),
        ("sigma".into(), JsonValue::Float(res.params.sigma)),
        ("lambda".into(), JsonValue::Float(res.params.lambda)),
        (
            "measurement_error_std".into(),
            JsonValue::from_f64_slice(&res.measurement_error_std),
        ),
        ("log_lik".into(), JsonValue::Float(res.kalman.log_lik)),
        ("aic".into(), JsonValue::Float(res.aic)),
        ("bic".into(), JsonValue::Float(res.bic)),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
        ("iterations".into(), JsonValue::Int(res.iterations as i64)),
        ("status".into(), JsonValue::Str(format!("{:?}", res.status))),
    ];
    if let Some(ref se) = res.standard_errors {
        fields.push(("standard_errors".into(), JsonValue::from_f64_slice(se)));
    }
    if let Some(ref sse) = res.sandwich_standard_errors {
        fields.push((
            "sandwich_standard_errors".into(),
            JsonValue::from_f64_slice(sse),
        ));
    }
    if let Some(ref pv) = res.p_values {
        fields.push(("p_values".into(), JsonValue::from_f64_slice(pv)));
    }
    if include_bond_pricing {
        let mut a_vals = Vec::with_capacity(panel.maturities_years.len());
        let mut b_vals = Vec::with_capacity(panel.maturities_years.len());
        for &tau in &panel.maturities_years {
            let bp = VasicekModel::bond_pricing(&res.params, tau)?;
            a_vals.push(bp.a);
            b_vals.push(bp.b);
        }
        fields.push(("bond_a".into(), JsonValue::from_f64_slice(&a_vals)));
        fields.push(("bond_b".into(), JsonValue::from_f64_slice(&b_vals)));
    }
    Ok(JsonValue::Object(fields))
}

fn cir_to_detailed_json(
    panel: &YieldPanel,
    res: &CirResult,
    include_bond_pricing: bool,
) -> Result<JsonValue, TermstructError> {
    let mut fields = vec![
        ("model".into(), JsonValue::Str("cir".into())),
        ("n_obs".into(), JsonValue::Int(panel.n_obs() as i64)),
        (
            "n_maturities".into(),
            JsonValue::Int(panel.n_maturities() as i64),
        ),
        ("kappa_p".into(), JsonValue::Float(res.params.kappa_p)),
        ("theta_p".into(), JsonValue::Float(res.params.theta_p)),
        ("sigma".into(), JsonValue::Float(res.params.sigma)),
        ("lambda".into(), JsonValue::Float(res.params.lambda)),
        ("feller_ratio".into(), JsonValue::Float(res.feller_ratio)),
        (
            "measurement_error_std".into(),
            JsonValue::from_f64_slice(&res.measurement_error_std),
        ),
        ("log_lik".into(), JsonValue::Float(res.kalman.log_lik)),
        ("aic".into(), JsonValue::Float(res.aic)),
        ("bic".into(), JsonValue::Float(res.bic)),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
        (
            "truncation_count".into(),
            JsonValue::Int(res.kalman.truncation_count as i64),
        ),
        ("iterations".into(), JsonValue::Int(res.iterations as i64)),
        ("status".into(), JsonValue::Str(format!("{:?}", res.status))),
    ];
    if let Some(ref se) = res.standard_errors {
        fields.push(("standard_errors".into(), JsonValue::from_f64_slice(se)));
    }
    if let Some(ref sse) = res.sandwich_standard_errors {
        fields.push((
            "sandwich_standard_errors".into(),
            JsonValue::from_f64_slice(sse),
        ));
    }
    if let Some(ref pv) = res.p_values {
        fields.push(("p_values".into(), JsonValue::from_f64_slice(pv)));
    }
    if include_bond_pricing {
        let mut a_vals = Vec::with_capacity(panel.maturities_years.len());
        let mut b_vals = Vec::with_capacity(panel.maturities_years.len());
        for &tau in &panel.maturities_years {
            let bp = CirModel::bond_pricing(&res.params, tau)?;
            a_vals.push(bp.a);
            b_vals.push(bp.b);
        }
        fields.push(("bond_a".into(), JsonValue::from_f64_slice(&a_vals)));
        fields.push(("bond_b".into(), JsonValue::from_f64_slice(&b_vals)));
    }
    Ok(JsonValue::Object(fields))
}

fn fit_acm_with_opts(panel: &YieldPanel, opts: &CliOpts) -> Result<AcmResult, TermstructError> {
    let k = effective_acm_factors(panel, opts.factors);
    let mut cfg = AcmConfig {
        n_factors: k,
        max_maturity_periods: effective_max_maturity(panel, opts.max_maturity),
        n_threads: opts.threads,
        ..AcmConfig::default()
    };
    cfg.pca.n_factors = k;
    AcmModel::new(cfg)?.fit_panel(panel)
}

fn fit_jsz_with_opts(panel: &YieldPanel, opts: &CliOpts) -> Result<JszResult, TermstructError> {
    let k = effective_jsz_factors(panel, opts.factors);
    let mut cfg = JszConfig {
        n_factors: k,
        max_maturity_periods: effective_max_maturity(panel, opts.max_maturity),
        compute_standard_errors: !opts.no_se,
        n_threads: opts.threads,
        ..JszConfig::default()
    };
    cfg.pca.n_factors = k;
    JszModel::new(cfg)?.fit_panel(panel)
}

fn fit_vasicek_with_opts(
    panel: &YieldPanel,
    opts: &CliOpts,
) -> Result<VasicekResult, TermstructError> {
    let cfg = VasicekKalmanConfig {
        heteroskedastic_measurement_error: opts.heteroskedastic,
        compute_standard_errors: !opts.no_se,
        n_threads: opts.threads,
        ..VasicekKalmanConfig::default()
    };
    VasicekModel::new(cfg).fit_panel(panel)
}

fn fit_cir_with_opts(panel: &YieldPanel, opts: &CliOpts) -> Result<CirResult, TermstructError> {
    let cfg = CirKalmanConfig {
        enforce_feller: opts.enforce_feller,
        heteroskedastic_measurement_error: opts.heteroskedastic,
        compute_standard_errors: !opts.no_se,
        n_threads: opts.threads,
        ..CirKalmanConfig::default()
    };
    CirModel::new(cfg)?.fit_panel(panel)
}

fn run_estimate(opts: &CliOpts) -> Result<(), TermstructError> {
    let t_total = Instant::now();
    let ds = load_dataset(opts)?;
    let panel = &ds.panel;
    let threads_effective = resolve_threads(opts.threads, 1024);

    let t_fit = Instant::now();
    let mut payload_fields: Vec<(String, JsonValue)> = vec![
        ("command".into(), JsonValue::Str("estimate".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        (
            "detected_format".into(),
            JsonValue::Str(ds.format.as_str().into()),
        ),
        ("threads".into(), JsonValue::Int(threads_effective as i64)),
    ];

    match opts.model.as_str() {
        "acm" => {
            let res = fit_acm_with_opts(panel, opts)?;
            let mut acm_json =
                acm_to_detailed_json(panel, &res, false, ds.nyfed_reference.as_ref())?;
            if let Some(b_reps) = opts.bootstrap {
                let b_cfg = AcmBootstrapConfig {
                    n_replications: b_reps,
                    n_threads: opts.threads,
                    ..AcmBootstrapConfig::default()
                };
                let model = AcmModel::new(res.config.clone())?;
                let boot = model.bootstrap_panel(panel, &res, &b_cfg)?;
                if let JsonValue::Object(ref mut obj) = acm_json {
                    obj.push((
                        "bootstrap".into(),
                        JsonValue::Object(vec![
                            ("n_valid".into(), JsonValue::Int(boot.n_valid as i64)),
                            (
                                "se_lambda_0".into(),
                                JsonValue::from_f64_slice(&boot.se_lambda_0),
                            ),
                            (
                                "ci_low_lambda_0".into(),
                                JsonValue::from_f64_slice(&boot.ci_low_lambda_0),
                            ),
                            (
                                "ci_high_lambda_0".into(),
                                JsonValue::from_f64_slice(&boot.ci_high_lambda_0),
                            ),
                            (
                                "se_lambda_1".into(),
                                JsonValue::from_matrix(&boot.se_lambda_1),
                            ),
                        ]),
                    ));
                }
            }
            if let JsonValue::Object(entries) = acm_json {
                payload_fields.extend(entries);
            }
        }
        "jsz" => {
            let res = fit_jsz_with_opts(panel, opts)?;
            if let JsonValue::Object(entries) = jsz_to_detailed_json(panel, &res, false)? {
                payload_fields.extend(entries);
            }
        }
        "vasicek" => {
            let res = fit_vasicek_with_opts(panel, opts)?;
            if let JsonValue::Object(entries) = vasicek_to_detailed_json(panel, &res, false)? {
                payload_fields.extend(entries);
            }
        }
        "cir" => {
            let res = fit_cir_with_opts(panel, opts)?;
            if let JsonValue::Object(entries) = cir_to_detailed_json(panel, &res, false)? {
                payload_fields.extend(entries);
            }
        }
        "all" => {
            let acm_res = fit_acm_with_opts(panel, opts)?;
            let acm_json =
                acm_to_detailed_json(panel, &acm_res, false, ds.nyfed_reference.as_ref())?;
            payload_fields.push(("acm".into(), acm_json));
            if panel.maturities_periods.is_some()
                && panel.n_maturities() > effective_jsz_factors(panel, opts.factors)
            {
                let jsz_res = fit_jsz_with_opts(panel, opts)?;
                payload_fields.push(("jsz".into(), jsz_to_detailed_json(panel, &jsz_res, false)?));
            }
            let vas_res = fit_vasicek_with_opts(panel, opts)?;
            payload_fields.push((
                "vasicek".into(),
                vasicek_to_detailed_json(panel, &vas_res, false)?,
            ));
            let cir_res = fit_cir_with_opts(panel, opts)?;
            payload_fields.push(("cir".into(), cir_to_detailed_json(panel, &cir_res, false)?));
        }
        other => {
            return Err(TermstructError::InvalidInput(format!(
                "unsupported --model '{other}' (expected acm, jsz, vasicek, cir, or all)"
            )));
        }
    }

    let fit_ms = t_fit.elapsed().as_secs_f64() * 1000.0;
    let elapsed_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    payload_fields.push(("fit_ms".into(), JsonValue::Float(fit_ms)));
    payload_fields.push(("elapsed_ms".into(), JsonValue::Float(elapsed_ms)));

    write_and_print_json(
        &JsonValue::Object(payload_fields),
        opts.output.as_deref(),
        opts.pretty,
    )
}

fn run_parity(opts: &CliOpts) -> Result<(), TermstructError> {
    let t0 = Instant::now();
    let ds = load_dataset(opts)?;
    let panel = &ds.panel;
    let threads_effective = resolve_threads(opts.threads, 1024);

    let mut fields: Vec<(String, JsonValue)> = vec![
        ("command".into(), JsonValue::Str("parity".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        (
            "detected_format".into(),
            JsonValue::Str(ds.format.as_str().into()),
        ),
        ("n_obs".into(), JsonValue::Int(panel.n_obs() as i64)),
        (
            "n_maturities".into(),
            JsonValue::Int(panel.n_maturities() as i64),
        ),
        (
            "maturities_years".into(),
            JsonValue::from_f64_slice(&panel.maturities_years),
        ),
        ("threads".into(), JsonValue::Int(threads_effective as i64)),
    ];

    if panel.maturities_periods.is_some() {
        let mut acm_opts = opts.clone();
        acm_opts.factors = opts.factors;
        let acm_res = fit_acm_with_opts(panel, &acm_opts)?;
        fields.push((
            "acm".into(),
            acm_to_detailed_json(panel, &acm_res, true, ds.nyfed_reference.as_ref())?,
        ));

        let jsz_k = effective_jsz_factors(panel, None);
        if panel.n_maturities() > jsz_k {
            let mut jsz_opts = opts.clone();
            jsz_opts.factors = Some(jsz_k);
            let jsz_res = fit_jsz_with_opts(panel, &jsz_opts)?;
            fields.push(("jsz".into(), jsz_to_detailed_json(panel, &jsz_res, true)?));
        }
    }

    let vas_res = fit_vasicek_with_opts(panel, opts)?;
    fields.push((
        "vasicek".into(),
        vasicek_to_detailed_json(panel, &vas_res, true)?,
    ));

    let cir_res = fit_cir_with_opts(panel, opts)?;
    fields.push(("cir".into(), cir_to_detailed_json(panel, &cir_res, true)?));

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fields.push(("elapsed_ms".into(), JsonValue::Float(elapsed_ms)));

    write_and_print_json(
        &JsonValue::Object(fields),
        opts.output.as_deref(),
        opts.pretty,
    )
}

fn compute_median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

fn run_bench_once(
    panel: &YieldPanel,
    opts: &CliOpts,
    nyfed_ref: Option<&termstruct_core::io::NyFedAcmDataset>,
) -> Result<(JsonValue, Option<[f64; 4]>), TermstructError> {
    match opts.model.as_str() {
        "acm" => {
            let res = fit_acm_with_opts(panel, opts)?;
            let mut json = acm_to_detailed_json(panel, &res, false, nyfed_ref)?;
            if let Some(b_reps) = opts.bootstrap {
                let b_cfg = AcmBootstrapConfig {
                    n_replications: b_reps,
                    n_threads: opts.threads,
                    ..AcmBootstrapConfig::default()
                };
                let boot =
                    AcmModel::new(res.config.clone())?.bootstrap_panel(panel, &res, &b_cfg)?;
                if let JsonValue::Object(ref mut obj) = json {
                    obj.push((
                        "bootstrap_n_valid".into(),
                        JsonValue::Int(boot.n_valid as i64),
                    ));
                    obj.push((
                        "bootstrap_se_lambda_0".into(),
                        JsonValue::from_f64_slice(&boot.se_lambda_0),
                    ));
                }
            }
            Ok((json, None))
        }
        "jsz" => {
            let res = fit_jsz_with_opts(panel, opts)?;
            Ok((jsz_to_detailed_json(panel, &res, false)?, None))
        }
        "vasicek" => {
            let res = fit_vasicek_with_opts(panel, opts)?;
            Ok((vasicek_to_detailed_json(panel, &res, false)?, None))
        }
        "cir" => {
            let res = fit_cir_with_opts(panel, opts)?;
            Ok((cir_to_detailed_json(panel, &res, false)?, None))
        }
        "all" => {
            let t_acm = Instant::now();
            let acm_res = fit_acm_with_opts(panel, opts)?;
            let acm_ms = t_acm.elapsed().as_secs_f64() * 1000.0;

            let t_jsz = Instant::now();
            let jsz_res = fit_jsz_with_opts(panel, opts)?;
            let jsz_ms = t_jsz.elapsed().as_secs_f64() * 1000.0;

            let t_vas = Instant::now();
            let vas_res = fit_vasicek_with_opts(panel, opts)?;
            let vas_ms = t_vas.elapsed().as_secs_f64() * 1000.0;

            let t_cir = Instant::now();
            let cir_res = fit_cir_with_opts(panel, opts)?;
            let cir_ms = t_cir.elapsed().as_secs_f64() * 1000.0;

            Ok((
                JsonValue::Object(vec![
                    (
                        "acm_yield_rmse".into(),
                        JsonValue::Float(acm_res.yield_rmse),
                    ),
                    (
                        "jsz_total_log_lik".into(),
                        JsonValue::Float(jsz_res.likelihood.total_log_lik),
                    ),
                    (
                        "vasicek_log_lik".into(),
                        JsonValue::Float(vas_res.kalman.log_lik),
                    ),
                    (
                        "cir_log_lik".into(),
                        JsonValue::Float(cir_res.kalman.log_lik),
                    ),
                ]),
                Some([acm_ms, jsz_ms, vas_ms, cir_ms]),
            ))
        }
        other => Err(TermstructError::InvalidInput(format!(
            "unsupported --model '{other}' (expected acm, jsz, vasicek, cir, or all)"
        ))),
    }
}

fn run_bench_warm_median(
    panel: &YieldPanel,
    opts: &CliOpts,
    nyfed_ref: Option<&termstruct_core::io::NyFedAcmDataset>,
) -> Result<f64, TermstructError> {
    // Discard one cold warmup pass inside the alternate thread count measurement
    let _ = run_bench_once(panel, opts, nyfed_ref)?;
    let mut warm_runs_ms = Vec::with_capacity(opts.runs);
    for _ in 0..opts.runs {
        let t_w = Instant::now();
        let _ = run_bench_once(panel, opts, nyfed_ref)?;
        warm_runs_ms.push(t_w.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(compute_median(&warm_runs_ms))
}

fn run_bench(opts: &CliOpts) -> Result<(), TermstructError> {
    let t_load = Instant::now();
    let ds = load_dataset(opts)?;
    let cold_load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let panel = &ds.panel;
    let threads_effective = resolve_threads(opts.threads, 1024);

    // Cold estimation run
    let t_cold = Instant::now();
    let (mut last_estimates, _) = run_bench_once(panel, opts, ds.nyfed_reference.as_ref())?;
    let cold_fit_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let cold_e2e_ms = cold_load_ms + cold_fit_ms;

    // Warm runs for requested thread count
    let mut warm_runs_ms = Vec::with_capacity(opts.runs);
    let mut model_ms: [Vec<f64>; 4] = [
        Vec::with_capacity(opts.runs),
        Vec::with_capacity(opts.runs),
        Vec::with_capacity(opts.runs),
        Vec::with_capacity(opts.runs),
    ];
    let mut saw_per_model = false;
    for _ in 0..opts.runs {
        let t_w = Instant::now();
        let (est, pm_opt) = run_bench_once(panel, opts, ds.nyfed_reference.as_ref())?;
        warm_runs_ms.push(t_w.elapsed().as_secs_f64() * 1000.0);
        if let Some(pm) = pm_opt {
            saw_per_model = true;
            for (acc, v) in model_ms.iter_mut().zip(pm.iter()) {
                acc.push(*v);
            }
        }
        last_estimates = est;
    }

    let median_ms = compute_median(&warm_runs_ms);
    let min_ms = warm_runs_ms.iter().copied().fold(f64::INFINITY, f64::min);
    let max_ms = warm_runs_ms
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mean_ms = warm_runs_ms.iter().sum::<f64>() / (warm_runs_ms.len() as f64);

    // Thread scaling comparison: 1 thread vs N threads
    let n_threads_avail = resolve_threads(0, 1024);
    let (threads_1_ms, threads_n, threads_n_ms) = if threads_effective == 1 && n_threads_avail > 1 {
        let mut opts_tn = opts.clone();
        opts_tn.threads = n_threads_avail;
        let tn_med = run_bench_warm_median(panel, &opts_tn, ds.nyfed_reference.as_ref())?;
        (median_ms, n_threads_avail, tn_med)
    } else if threads_effective > 1 {
        let mut opts_t1 = opts.clone();
        opts_t1.threads = 1;
        let t1_med = run_bench_warm_median(panel, &opts_t1, ds.nyfed_reference.as_ref())?;
        (t1_med, threads_effective, median_ms)
    } else {
        (median_ms, 1, median_ms)
    };
    let scaling_speedup = if threads_n_ms > 0.0 {
        threads_1_ms / threads_n_ms
    } else {
        1.0
    };

    let mut fields = vec![
        ("command".into(), JsonValue::Str("bench".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        ("model".into(), JsonValue::Str(opts.model.clone())),
        (
            "detected_format".into(),
            JsonValue::Str(ds.format.as_str().into()),
        ),
        ("n_obs".into(), JsonValue::Int(panel.n_obs() as i64)),
        (
            "n_maturities".into(),
            JsonValue::Int(panel.n_maturities() as i64),
        ),
        ("runs".into(), JsonValue::Int(opts.runs as i64)),
        (
            "threads_requested".into(),
            JsonValue::Int(opts.threads as i64),
        ),
        (
            "threads_effective".into(),
            JsonValue::Int(threads_effective as i64),
        ),
        ("cold_load_ms".into(), JsonValue::Float(cold_load_ms)),
        ("cold_fit_ms".into(), JsonValue::Float(cold_fit_ms)),
        ("cold_e2e_ms".into(), JsonValue::Float(cold_e2e_ms)),
        (
            "warm_runs_ms".into(),
            JsonValue::from_f64_slice(&warm_runs_ms),
        ),
        ("median_ms".into(), JsonValue::Float(median_ms)),
        ("scale_ms_median".into(), JsonValue::Float(median_ms)),
        ("min_ms".into(), JsonValue::Float(min_ms)),
        ("max_ms".into(), JsonValue::Float(max_ms)),
        ("mean_ms".into(), JsonValue::Float(mean_ms)),
        (
            "threads_scaling".into(),
            JsonValue::Object(vec![
                ("threads_1_ms".into(), JsonValue::Float(threads_1_ms)),
                ("threads_n".into(), JsonValue::Int(threads_n as i64)),
                ("threads_n_ms".into(), JsonValue::Float(threads_n_ms)),
                ("speedup_x".into(), JsonValue::Float(scaling_speedup)),
            ]),
        ),
    ];

    if saw_per_model {
        fields.push((
            "per_model_median_ms".into(),
            JsonValue::Object(vec![
                ("acm".into(), JsonValue::Float(compute_median(&model_ms[0]))),
                ("jsz".into(), JsonValue::Float(compute_median(&model_ms[1]))),
                (
                    "vasicek".into(),
                    JsonValue::Float(compute_median(&model_ms[2])),
                ),
                ("cir".into(), JsonValue::Float(compute_median(&model_ms[3]))),
            ]),
        ));
    }

    fields.push(("estimates".into(), last_estimates));

    write_and_print_json(
        &JsonValue::Object(fields),
        opts.output.as_deref(),
        opts.pretty,
    )
}

fn simulate_demo_panel() -> Result<YieldPanel, TermstructError> {
    let k = 3usize;
    let t_obs = 240usize;
    let mats_periods: Vec<usize> = vec![12, 24, 36, 48, 60, 72, 84, 96, 108, 120];
    let mats_years: Vec<f64> = mats_periods.iter().map(|&n| (n as f64) / 12.0).collect();
    let dt = 1.0 / 12.0;

    let mu = vec![0.0, 0.0, 0.0];
    let phi = Matrix::from_row_major(
        k,
        k,
        vec![
            0.965, 0.008, -0.004, //
            -0.006, 0.910, 0.012, //
            0.003, -0.008, 0.780,
        ],
    )?;
    let chol_sigma = Matrix::from_row_major(
        k,
        k,
        vec![
            0.00048, 0.0, 0.0, //
            -0.00010, 0.00038, 0.0, //
            0.00004, -0.00006, 0.00028,
        ],
    )?;
    let sigma = chol_sigma.matmul(&chol_sigma.transpose())?.symmetrize()?;
    let delta_0 = 0.038 / 12.0; // 3.80% annualized steady-state short rate
    let delta_1 = vec![1.00, -0.75, 0.55];
    let lambda_0 = vec![-0.00005, 0.00003, -0.00002];
    let lambda_1 = Matrix::from_row_major(
        k,
        k,
        vec![
            -0.012, 0.004, 0.000, //
            0.003, -0.025, 0.005, //
            0.000, -0.004, -0.030,
        ],
    )?;
    let sigma_sq = 1e-10;
    let loadings = AcmModel::compute_loadings(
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

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(2026_0110);
    let mut x_curr = vec![0.0; k];
    let mut yields_data = Vec::with_capacity(t_obs * mats_periods.len());
    let mut dates = Vec::with_capacity(t_obs);

    for t in 0..t_obs {
        let yr = 2006 + (t / 12);
        let mo = (t % 12) + 1;
        dates.push(format!("{yr:04}-{mo:02}-28"));
        for &n_per in &mats_periods {
            let tau = (n_per as f64) * dt;
            let b_row = loadings.b.row_slice(n_per - 1)?;
            let mut bx = 0.0;
            for j in 0..k {
                bx += b_row[j] * x_curr[j];
            }
            let y_exact = -(loadings.a[n_per - 1] + bx) / tau;
            let noise = 0.00005 * rng.next_standard_normal(); // 0.5 bps measurement noise
            yields_data.push((y_exact + noise).max(0.001));
        }
        let z = [
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            rng.next_standard_normal(),
        ];
        let v = chol_sigma.matvec(&z)?;
        let px = phi.matvec(&x_curr)?;
        for j in 0..k {
            x_curr[j] = mu[j] + px[j] + v[j];
        }
    }

    YieldPanel::new(
        dates,
        mats_years,
        Matrix::from_row_major(t_obs, mats_periods.len(), yields_data)?,
        Frequency::Monthly,
    )
}

fn run_demo(opts: &CliOpts) -> Result<(), TermstructError> {
    let t_all = Instant::now();
    let threads = resolve_threads(opts.threads, 1024);
    let panel = simulate_demo_panel()?;

    // 1. ACM (2013) 3-factor estimator + parallel residual bootstrap
    let t_acm = Instant::now();
    let mut acm_cfg = AcmConfig {
        n_factors: 3,
        max_maturity_periods: 120,
        n_threads: opts.threads,
        ..AcmConfig::default()
    };
    acm_cfg.pca.n_factors = 3;
    let acm_model = AcmModel::new(acm_cfg)?;
    let acm_res = acm_model.fit_panel(&panel)?;
    let acm_ms = t_acm.elapsed().as_secs_f64() * 1000.0;

    let t_boot = Instant::now();
    let boot_cfg = AcmBootstrapConfig {
        n_replications: 100,
        n_threads: opts.threads,
        ..AcmBootstrapConfig::default()
    };
    let boot_res = acm_model.bootstrap_panel(&panel, &acm_res, &boot_cfg)?;
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    // 2. JSZ (2011) 3-factor canonical Gaussian MLE
    let t_jsz = Instant::now();
    let mut jsz_cfg = JszConfig {
        n_factors: 3,
        n_threads: opts.threads,
        ..JszConfig::default()
    };
    jsz_cfg.pca.n_factors = 3;
    let jsz_res = JszModel::new(jsz_cfg)?.fit_panel(&panel)?;
    let jsz_ms = t_jsz.elapsed().as_secs_f64() * 1000.0;

    // 3. Vasicek (1977) closed-form + Kalman MLE
    let t_vas = Instant::now();
    let vas_cfg = VasicekKalmanConfig {
        n_threads: opts.threads,
        ..VasicekKalmanConfig::default()
    };
    let vas_res = VasicekModel::new(vas_cfg).fit_panel(&panel)?;
    let vas_ms = t_vas.elapsed().as_secs_f64() * 1000.0;
    let vas_10y = VasicekModel::bond_pricing(
        &VasicekParams {
            kappa_p: vas_res.params.kappa_p,
            theta_p: vas_res.params.theta_p,
            sigma: vas_res.params.sigma,
            lambda: vas_res.params.lambda,
            lambda_1: vas_res.params.lambda_1,
        },
        10.0,
    )?;

    // 4. CIR (1985) closed-form + Duan-Simonato QML Kalman MLE
    let t_cir = Instant::now();
    let cir_cfg = CirKalmanConfig {
        enforce_feller: opts.enforce_feller,
        n_threads: opts.threads,
        ..CirKalmanConfig::default()
    };
    let cir_res = CirModel::new(cir_cfg)?.fit_panel(&panel)?;
    let cir_ms = t_cir.elapsed().as_secs_f64() * 1000.0;
    let cir_10y = CirModel::bond_pricing(
        &CirParams {
            kappa_p: cir_res.params.kappa_p,
            theta_p: cir_res.params.theta_p,
            sigma: cir_res.params.sigma,
            lambda: cir_res.params.lambda,
        },
        10.0,
    )?;

    let last = panel.n_obs() - 1;
    let total_ms = t_all.elapsed().as_secs_f64() * 1000.0;

    println!("=========================================================================");
    println!(" termstruct-rs {VERSION} — Synthetic Affine Term Structure Demo");
    println!(
        " Panel: {} monthly obs x {} maturities (1Y..10Y) | Threads: {}",
        panel.n_obs(),
        panel.n_maturities(),
        threads
    );
    println!("=========================================================================");
    println!();
    println!("[1] Adrian-Crump-Moench (2013) 3-Step Linear Regression ATSM (K=3)");
    println!(
        "    Spectral radius(Phi) : {:.6}",
        acm_res.var_estimate.spectral_radius
    );
    println!(
        "    Yield pricing RMSE   : {:.2} bps",
        acm_res.yield_rmse * 1e4
    );
    println!(
        "    Wald H0: Lambda = 0  : chi2 = {:.2} (p = {:.4e})",
        acm_res.wald_tests.joint_stat,
        acm_res.wald_tests.joint_p_value()?
    );
    println!(
        "    Last 10Y decomposition: yield = {:.3}%, risk-neutral = {:.3}%, term premium = {:+.3}%",
        acm_res.decomposition.fitted_yields.get(last, 119)? * 100.0,
        acm_res.decomposition.risk_neutral_yields.get(last, 119)? * 100.0,
        acm_res.decomposition.term_premia.get(last, 119)? * 100.0,
    );
    println!(
        "    Bootstrap (B={})   : max-mat last TP SE = {:.2} bps ({:.2} ms)",
        boot_res.n_valid,
        boot_res.max_maturity_tp_se[last] * 1e4,
        boot_ms
    );
    println!("    ACM fit elapsed      : {:.2} ms", acm_ms);
    println!();
    println!("[2] Joslin-Singleton-Zhu (2011) Canonical 3-Factor Gaussian ATSM MLE");
    println!(
        "    lambda^Q             : [{:.5}, {:.5}, {:.5}]",
        jsz_res.canonical.lambda_q[0], jsz_res.canonical.lambda_q[1], jsz_res.canonical.lambda_q[2]
    );
    println!(
        "    k_inf^Q / r_inf^Q    : {:.6e} / {:.3}% (ann.)",
        jsz_res.canonical.k_inf_q,
        jsz_res.canonical.r_inf_q * 1200.0
    );
    println!(
        "    Log-likelihood       : {:.2} (L_P={:.2}, L_Q={:.2}) | RMSE = {:.2} bps",
        jsz_res.likelihood.total_log_lik,
        jsz_res.likelihood.log_lik_p,
        jsz_res.likelihood.log_lik_q,
        jsz_res.yield_rmse * 1e4
    );
    println!(
        "    JSZ fit elapsed      : {:.2} ms ({} BFGS iters, {:?})",
        jsz_ms, jsz_res.iterations, jsz_res.status
    );
    println!();
    println!("[3] Vasicek (1977) Closed-Form Pricing & Kalman MLE");
    println!(
        "    Params               : kappa={:.4}, theta={:.3}%, sigma={:.3}%, lambda={:.4}",
        vas_res.params.kappa_p,
        vas_res.params.theta_p * 100.0,
        vas_res.params.sigma * 100.0,
        vas_res.params.lambda
    );
    println!(
        "    10Y exact (A, B)     : A={:.6}, B={:.6} | LogLik = {:.2} | RMSE = {:.2} bps ({:.2} ms)",
        vas_10y.a,
        vas_10y.b,
        vas_res.kalman.log_lik,
        vas_res.yield_rmse * 1e4,
        vas_ms
    );
    println!();
    println!("[4] Cox-Ingersoll-Ross (1985) Closed-Form Pricing & QML Kalman MLE");
    println!(
        "    Params               : kappa={:.4}, theta={:.3}%, sigma={:.3}%, lambda={:.4}, Feller={:.2}",
        cir_res.params.kappa_p,
        cir_res.params.theta_p * 100.0,
        cir_res.params.sigma * 100.0,
        cir_res.params.lambda,
        cir_res.feller_ratio
    );
    println!(
        "    10Y exact (A, B)     : A={:.6}, B={:.6} | LogLik = {:.2} | RMSE = {:.2} bps ({:.2} ms)",
        cir_10y.a,
        cir_10y.b,
        cir_res.kalman.log_lik,
        cir_res.yield_rmse * 1e4,
        cir_ms
    );
    println!();
    println!("Total demo elapsed: {:.2} ms", total_ms);
    Ok(())
}

fn print_info() -> Result<(), TermstructError> {
    let acm = AcmModel::new(AcmConfig::default())?;
    let jsz = JszModel::new(JszConfig::default())?;
    let vasicek = VasicekModel::new(VasicekKalmanConfig::default());
    let cir = CirModel::new(CirKalmanConfig::default())?;
    let threads = resolve_threads(0, 1024);

    let out = JsonValue::Object(vec![
        ("crate".into(), JsonValue::Str("termstruct-cli".into())),
        ("version".into(), JsonValue::Str(VERSION.into())),
        ("available_threads".into(), JsonValue::Int(threads as i64)),
        (
            "acm_default_factors".into(),
            JsonValue::Int(acm.config.n_factors as i64),
        ),
        (
            "acm_max_maturity_periods".into(),
            JsonValue::Int(acm.config.max_maturity_periods as i64),
        ),
        (
            "jsz_default_factors".into(),
            JsonValue::Int(jsz.config.n_factors as i64),
        ),
        (
            "jsz_max_maturity_periods".into(),
            JsonValue::Int(jsz.config.max_maturity_periods as i64),
        ),
        (
            "vasicek_heteroskedastic".into(),
            JsonValue::Bool(vasicek.config.heteroskedastic_measurement_error),
        ),
        (
            "cir_enforce_feller".into(),
            JsonValue::Bool(cir.config.enforce_feller),
        ),
    ]);
    println!("{}", out.to_json_string());
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let result = match args[0].as_str() {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("termstruct {VERSION}");
            Ok(())
        }
        "info" => print_info(),
        "estimate" => parse_opts(&args[1..], "acm").and_then(|o| run_estimate(&o)),
        "parity" => parse_opts(&args[1..], "all").and_then(|o| run_parity(&o)),
        "bench" => parse_opts(&args[1..], "acm").and_then(|o| run_bench(&o)),
        "demo" => parse_opts(&args[1..], "all").and_then(|o| run_demo(&o)),
        "acm" => parse_opts(&args[1..], "acm").and_then(|o| run_estimate(&o)),
        "jsz" => parse_opts(&args[1..], "jsz").and_then(|o| run_estimate(&o)),
        "vasicek" => parse_opts(&args[1..], "vasicek").and_then(|o| run_estimate(&o)),
        "cir" => parse_opts(&args[1..], "cir").and_then(|o| run_estimate(&o)),
        other => Err(TermstructError::InvalidInput(format!(
            "unrecognized command '{other}' (run `termstruct --help`)"
        ))),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
