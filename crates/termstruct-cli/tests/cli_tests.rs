//! Zero-dependency CLI integration tests for `termstruct`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use termstruct_core::{
    AcmConfig, AcmConvexityMode, AcmModel, Matrix, Result, TermstructError, Xoshiro256PlusPlus,
};

const BIN: &str = env!("CARGO_BIN_EXE_termstruct");

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Result<Self> {
        let dir = std::env::temp_dir().join(format!(
            "termstruct_cli_test_{}_{}_{}",
            tag,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_synthetic_wide_csv(path: &Path) -> Result<()> {
    let k = 3usize;
    let t_obs = 180usize;
    let mats_periods = [12usize, 24, 36, 48, 60, 84, 120];
    let dt = 1.0 / 12.0;

    let mu = [0.0, 0.0, 0.0];
    let phi = Matrix::from_row_major(
        k,
        k,
        vec![
            0.96, 0.01, -0.005, //
            -0.005, 0.90, 0.01, //
            0.003, -0.008, 0.78,
        ],
    )?;
    let chol = Matrix::from_row_major(
        k,
        k,
        vec![
            0.00045, 0.0, 0.0, //
            -0.0001, 0.00035, 0.0, //
            0.00004, -0.00005, 0.00025,
        ],
    )?;
    let sigma = chol.matmul(&chol.transpose())?.symmetrize()?;
    let delta_0 = 0.036 / 12.0;
    let delta_1 = [1.0, -0.7, 0.5];
    let lambda_0 = [-0.00004, 0.00002, -0.00001];
    let lambda_1 = Matrix::from_row_major(
        k,
        k,
        vec![
            -0.01, 0.004, 0.0, //
            0.002, -0.02, 0.004, //
            0.0, -0.003, -0.025,
        ],
    )?;

    let loadings = AcmModel::compute_loadings(
        &mu,
        &phi,
        &sigma,
        delta_0,
        &delta_1,
        &lambda_0,
        &lambda_1,
        1e-10,
        AcmConvexityMode::IncludeReturnErrorVariance,
        120,
    )?;
    let _ = AcmModel::new(AcmConfig::default())?;

    let mut rng = Xoshiro256PlusPlus::seed_from_u64(424242);
    let mut x = vec![0.0; k];
    let mut csv = String::from("date,1Y,2Y,3Y,4Y,5Y,7Y,10Y\n");
    for t in 0..t_obs {
        let yr = 2015 + (t / 12);
        let mo = (t % 12) + 1;
        csv.push_str(&format!("{yr:04}-{mo:02}-28"));
        for &n_per in &mats_periods {
            let tau = (n_per as f64) * dt;
            let b_row = loadings.b.row_slice(n_per - 1)?;
            let bx: f64 = b_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let y = (-(loadings.a[n_per - 1] + bx) / tau + 0.00005 * rng.next_standard_normal())
                .max(0.001);
            csv.push_str(&format!(",{y:.10}"));
        }
        csv.push('\n');
        let z = [
            rng.next_standard_normal(),
            rng.next_standard_normal(),
            rng.next_standard_normal(),
        ];
        let v = chol.matvec(&z)?;
        let px = phi.matvec(&x)?;
        for j in 0..k {
            x[j] = mu[j] + px[j] + v[j];
        }
    }
    fs::write(path, csv)?;
    Ok(())
}

fn run_cli(args: &[&str]) -> Result<(i32, String, String)> {
    let output = Command::new(BIN)
        .args(args)
        .output()
        .map_err(|e| TermstructError::IoError(e.to_string()))?;
    let code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    Ok((code, stdout, stderr))
}

#[test]
fn cli_help_version_and_info() -> Result<()> {
    let (c_help, out_help, _) = run_cli(&["--help"])?;
    assert_eq!(c_help, 0);
    assert!(out_help.contains("USAGE:"));
    assert!(out_help.contains("estimate"));
    assert!(out_help.contains("parity"));
    assert!(out_help.contains("bench"));
    assert!(out_help.contains("demo"));

    let (c_ver, out_ver, _) = run_cli(&["--version"])?;
    assert_eq!(c_ver, 0);
    assert!(out_ver.starts_with("termstruct "));

    let (c_info, out_info, _) = run_cli(&["info"])?;
    assert_eq!(c_info, 0);
    assert!(out_info.contains("\"crate\":\"termstruct-cli\""));
    assert!(out_info.contains("\"acm_default_factors\":5"));
    assert!(out_info.contains("\"jsz_default_factors\":3"));
    Ok(())
}

#[test]
fn cli_demo_command_succeeds() -> Result<()> {
    let (code, stdout, stderr) = run_cli(&["demo", "--threads", "2"])?;
    assert_eq!(code, 0, "demo stderr: {stderr}");
    assert!(stdout.contains("Adrian-Crump-Moench (2013)"));
    assert!(stdout.contains("Joslin-Singleton-Zhu (2011)"));
    assert!(stdout.contains("Vasicek (1977)"));
    assert!(stdout.contains("Cox-Ingersoll-Ross (1985)"));
    assert!(stdout.contains("Total demo elapsed:"));
    Ok(())
}

#[test]
fn cli_estimate_all_models_and_aliases() -> Result<()> {
    let dir = TempDirGuard::new("estimate")?;
    let csv_path = dir.path().join("synthetic.csv");
    write_synthetic_wide_csv(&csv_path)?;
    let csv_str = csv_path
        .to_str()
        .ok_or_else(|| TermstructError::InvalidInput("non-utf8 path".into()))?;

    // ACM with bootstrap & output file
    let out_acm = dir.path().join("acm.json");
    let out_acm_str = out_acm
        .to_str()
        .ok_or_else(|| TermstructError::InvalidInput("non-utf8 path".into()))?;
    let (code, stdout, stderr) = run_cli(&[
        "estimate",
        "--input",
        csv_str,
        "--model",
        "acm",
        "--factors",
        "3",
        "--bootstrap",
        "10",
        "--threads",
        "2",
        "--output",
        out_acm_str,
        "--pretty",
    ])?;
    assert_eq!(code, 0, "acm stderr: {stderr}");
    assert!(stdout.contains("\"command\": \"estimate\""));
    assert!(stdout.contains("\"model\": \"acm\""));
    assert!(stdout.contains("\"bootstrap\""));
    assert!(stdout.contains("\"elapsed_ms\""));
    assert!(out_acm.exists());
    let file_contents = fs::read_to_string(&out_acm)?;
    assert!(file_contents.contains("\"wald_joint\""));

    // JSZ alias
    let (c_jsz, out_jsz, err_jsz) =
        run_cli(&["jsz", "-i", csv_str, "-k", "3", "--no-se", "-t", "2"])?;
    assert_eq!(c_jsz, 0, "jsz stderr: {err_jsz}");
    assert!(out_jsz.contains("\"model\":\"jsz\""));
    assert!(out_jsz.contains("\"total_log_lik\""));

    // Vasicek alias with heteroskedastic flag
    let (c_vas, out_vas, err_vas) = run_cli(&[
        "vasicek",
        "--input",
        csv_str,
        "--heteroskedastic",
        "--no-se",
        "-t",
        "2",
    ])?;
    assert_eq!(c_vas, 0, "vasicek stderr: {err_vas}");
    assert!(out_vas.contains("\"model\":\"vasicek\""));
    assert!(out_vas.contains("\"log_lik\""));

    // CIR alias with enforce-feller flag
    let (c_cir, out_cir, err_cir) = run_cli(&[
        "cir",
        "--input",
        csv_str,
        "--enforce-feller",
        "--no-se",
        "-t",
        "2",
    ])?;
    assert_eq!(c_cir, 0, "cir stderr: {err_cir}");
    assert!(out_cir.contains("\"model\":\"cir\""));
    assert!(out_cir.contains("\"feller_ratio\""));

    // Estimate --model all
    let (c_all, out_all, err_all) =
        run_cli(&["estimate", "-i", csv_str, "-m", "all", "--no-se", "-t", "2"])?;
    assert_eq!(c_all, 0, "all stderr: {err_all}");
    assert!(out_all.contains("\"acm\""));
    assert!(out_all.contains("\"jsz\""));
    assert!(out_all.contains("\"vasicek\""));
    assert!(out_all.contains("\"cir\""));
    Ok(())
}

#[test]
fn cli_parity_command_writes_full_json() -> Result<()> {
    let dir = TempDirGuard::new("parity")?;
    let csv_path = dir.path().join("parity_in.csv");
    let out_path = dir.path().join("parity_out.json");
    write_synthetic_wide_csv(&csv_path)?;
    let csv_str = csv_path
        .to_str()
        .ok_or_else(|| TermstructError::InvalidInput("non-utf8 path".into()))?;
    let out_str = out_path
        .to_str()
        .ok_or_else(|| TermstructError::InvalidInput("non-utf8 path".into()))?;

    let (code, stdout, stderr) = run_cli(&[
        "parity",
        "--input",
        csv_str,
        "--factors",
        "3",
        "--no-se",
        "--threads",
        "2",
        "--output",
        out_str,
    ])?;
    assert_eq!(code, 0, "parity stderr: {stderr}");
    assert!(stdout.contains("\"command\":\"parity\""));
    assert!(stdout.contains("\"a_n\""));
    assert!(stdout.contains("\"b_n\""));
    assert!(stdout.contains("\"a_p_obs\""));
    assert!(stdout.contains("\"bond_a\""));
    assert!(stdout.contains("\"elapsed_ms\""));
    assert!(out_path.exists());
    Ok(())
}

#[test]
fn cli_bench_command_outputs_cold_and_warm_timings() -> Result<()> {
    let dir = TempDirGuard::new("bench")?;
    let csv_path = dir.path().join("bench_in.csv");
    write_synthetic_wide_csv(&csv_path)?;
    let csv_str = csv_path
        .to_str()
        .ok_or_else(|| TermstructError::InvalidInput("non-utf8 path".into()))?;

    let (code, stdout, stderr) = run_cli(&[
        "bench",
        "--input",
        csv_str,
        "--model",
        "acm",
        "--factors",
        "3",
        "--runs",
        "3",
        "--threads",
        "2",
    ])?;
    assert_eq!(code, 0, "bench stderr: {stderr}");
    assert!(stdout.contains("\"command\":\"bench\""));
    assert!(stdout.contains("\"runs\":3"));
    assert!(stdout.contains("\"cold_load_ms\""));
    assert!(stdout.contains("\"cold_fit_ms\""));
    assert!(stdout.contains("\"cold_e2e_ms\""));
    assert!(stdout.contains("\"warm_runs_ms\""));
    assert!(stdout.contains("\"median_ms\""));
    assert!(stdout.contains("\"scale_ms_median\""));
    assert!(stdout.contains("\"threads_scaling\""));
    assert!(stdout.contains("\"threads_1_ms\""));
    assert!(stdout.contains("\"threads_n_ms\""));
    assert!(stdout.contains("\"min_ms\""));
    assert!(stdout.contains("\"max_ms\""));
    assert!(stdout.contains("\"mean_ms\""));
    Ok(())
}

#[test]
fn cli_invalid_arguments_return_nonzero_exit_codes() -> Result<()> {
    let dir = TempDirGuard::new("invalid")?;
    let csv_path = dir.path().join("valid.csv");
    write_synthetic_wide_csv(&csv_path)?;
    let csv_str = csv_path
        .to_str()
        .ok_or_else(|| TermstructError::InvalidInput("non-utf8 path".into()))?;

    let invalid_cases: Vec<Vec<&str>> = vec![
        vec!["unknown-subcommand"],
        vec!["estimate"],
        vec!["estimate", "--input", "/nonexistent/path/missing.csv"],
        vec!["estimate", "--input", csv_str, "--model", "nonexistent"],
        vec!["estimate", "--input", csv_str, "--format", "bogus"],
        vec!["bench", "--input", csv_str, "--runs", "0"],
        vec!["estimate", "--input", csv_str, "--threads", "not_a_number"],
        vec!["estimate", "--input", csv_str, "--unknown-flag"],
        vec!["estimate", "--input"],
        vec!["parity", "--input", csv_str, "--factors", "0"],
    ];

    for args in invalid_cases {
        let (code, _, stderr) = run_cli(&args)?;
        assert_ne!(code, 0, "expected non-zero exit for args: {args:?}");
        assert!(
            stderr.contains("error:"),
            "expected error message on stderr for args {args:?}, got: {stderr}"
        );
    }
    Ok(())
}
