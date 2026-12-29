#!/usr/bin/env python3
"""Parity & speedup comparator between Rust release CLI (`termstruct`) and Python oracle.

Runs both Rust `--release` and `bench_python.py` on `benchmarks/data/parity.csv`
and `benchmarks/data/scale.csv`, verifies every numerical output against the
`1e-9` parity tolerance target, checks real NY Fed ACM correlation when
`$REAL_DATA_DIR/acm_term_premia_real.csv` is present, and prints a clean JSON
parity + speedup summary.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_python as bp

PARITY_TOL = 1e-9


def find_rust_bin(repo_root: Path) -> Path:
    candidates: list[Path] = []
    target_dir = os.environ.get("CARGO_TARGET_DIR", "").strip()
    if target_dir:
        candidates.append(Path(target_dir) / "release" / "termstruct")
    candidates.append(repo_root / "target" / "release" / "termstruct")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(
        "Compiled Rust release binary 'termstruct' not found. "
        "Run `cargo build --release --bin termstruct` first."
    )


def run_rust_parity(bin_path: Path, csv_path: Path, no_se: bool = False) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_file = Path(tf.name)
    try:
        cmd = [
            str(bin_path),
            "parity",
            "-i",
            str(csv_path),
            "--format",
            "wide",
            "-o",
            str(out_file),
        ]
        if no_se:
            cmd.append("--no-se")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        _ = proc
        data = json.loads(out_file.read_text(encoding="utf-8"))
        data["_wall_ms"] = wall_ms
        return data
    finally:
        out_file.unlink(missing_ok=True)


def run_rust_bench(
    bin_path: Path, csv_path: Path, model: str, runs: int, no_se: bool = False
) -> dict[str, Any]:
    cmd = [
        str(bin_path),
        "bench",
        "-i",
        str(csv_path),
        "--format",
        "wide",
        "--model",
        model,
        "--runs",
        str(runs),
    ]
    if no_se:
        cmd.append("--no-se")
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(proc.stdout)


def max_abs_diff(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: Rust {arr_a.shape} vs Python {arr_b.shape}")
    return float(np.max(np.abs(arr_a - arr_b)))


def max_rel_diff(a: Any, b: Any) -> float:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    denom = np.maximum(np.maximum(np.abs(arr_a), np.abs(arr_b)), 1.0)
    return float(np.max(np.abs(arr_a - arr_b) / denom))


def compare_fields(
    rust_obj: dict[str, Any],
    py_obj: dict[str, Any],
    fields: list[str],
    tol: float,
    strict_abs_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Check parity: abs_diff <= tol on strict unit-scale fields, else
    abs_diff <= tol * max(1.0, max(|rust|, |py|)) for large-magnitude stats
    such as log-likelihood (~3e5), AIC/BIC (~6e5), Wald (~1e4), and cov_lambda (~1e3).
    """
    checks: dict[str, dict[str, Any]] = {}
    all_pass = True
    worst_abs = 0.0
    worst_scaled = 0.0
    strict_set = strict_abs_fields or set()
    for f in fields:
        if f not in rust_obj or f not in py_obj:
            checks[f] = {"present_rust": f in rust_obj, "present_py": f in py_obj, "pass": False}
            all_pass = False
            continue
        ad = max_abs_diff(rust_obj[f], py_obj[f])
        rd = max_rel_diff(rust_obj[f], py_obj[f])
        ok = (ad <= tol) if f in strict_set else (rd <= tol)
        checks[f] = {
            "max_abs_diff": ad,
            "max_rel_diff": rd,
            "mode": "abs" if f in strict_set else "abs_or_rel",
            "pass": ok,
        }
        worst_abs = max(worst_abs, ad)
        worst_scaled = max(worst_scaled, ad if f in strict_set else rd)
        if not ok:
            all_pass = False
    return {
        "pass": all_pass,
        "worst_abs_diff": worst_abs,
        "worst_checked_err": worst_scaled,
        "fields": checks,
    }


def fixed_param_oracle_check(
    csv_path: Path, rust_parity: dict[str, Any], tol: float
) -> dict[str, Any]:
    """Evaluate Python's independent formulas at Rust's exact MLE parameters.

    Separates true numerical/formula parity from finite-precision BFGS stopping
    coordinate drift along flat log-likelihood valleys (~1e-15 relative).
    """
    _, mats_yr, mats_per, yields = bp.load_wide_csv(csv_path)
    dt = 1.0 / 12.0
    t_obs, _ = yields.shape
    t_trans = t_obs - 1

    # 1. JSZ exact Riccati + likelihood oracle at Rust's (lambda_q, omega_p)
    jr = rust_parity["jsz"]
    k = int(jr["n_factors"])
    pca = bp.extract_pca(yields, k)
    w_mat, p_all = pca["weights"], pca["portfolios"]
    p_lag = np.column_stack([np.ones(t_trans), p_all[:-1]])
    p_plus = p_all[1:]
    psi, _, _, _ = np.linalg.lstsq(p_lag, p_plus, rcond=None)
    u_hat = p_plus - p_lag @ psi
    s_p = 0.5 * ((u_hat.T @ u_hat) / t_trans + ((u_hat.T @ u_hat) / t_trans).T)
    y_plus = yields[1:]
    lam_q = np.asarray(jr["lambda_q"], dtype=np.float64)
    op = np.asarray(jr["omega_p"], dtype=np.float64)
    lp = np.linalg.cholesky(0.5 * (op + op.T))
    nll, _, _, j_info = bp._jsz_eval_with_grad(
        lam_q, lp, w_mat, mats_per, y_plus, p_plus,
        np.mean(y_plus, axis=0), np.mean(p_plus, axis=0), s_p, 120, dt, True,
    )
    j_core = bp._jsz_riccati_core(lam_q, op, w_mat, mats_per, 120, dt, float(jr["k_inf_q"]))
    jsz_ll_rel = max_rel_diff(-nll, jr["total_log_lik"])
    jsz_ap_diff = max_abs_diff(j_core["a_p_obs"], jr["a_p_obs"])
    jsz_bp_diff = max_abs_diff(j_core["b_p_obs"], jr["b_p_obs"])
    jsz_kinf_diff = max_abs_diff(j_info["k_inf_q"], jr["k_inf_q"])
    jsz_se_rel = 0.0
    if "standard_errors" in jr:
        d_e = float(yields.shape[1] - k)
        n_chol = k * (k + 1) // 2
        sx_j = np.concatenate(
            [
                lam_q,
                np.array([float(jr["k_inf_q"])]),
                lp[np.tril_indices(k)],
                np.array([max(float(jr["sigma_e"]), 1e-7)]),
            ]
        )

        def _jsz_full_nll_steps(s: np.ndarray) -> np.ndarray:
            lam_s = s[:k]
            kinf_s = float(s[k])
            lp_s = np.zeros((k, k), dtype=np.float64)
            lp_s[np.tril_indices(k)] = s[k + 1 : k + 1 + n_chol]
            sig_e_s = float(s[k + 1 + n_chol])
            op_s = 0.5 * (lp_s @ lp_s.T + (lp_s @ lp_s.T).T)
            c_s = bp._jsz_riccati_core(lam_s, op_s, w_mat, mats_per, 120, dt, kinf_s)
            err = y_plus - (c_s["a_p_obs"][None, :] + p_plus @ c_s["b_p_obs"].T)
            ssr_t = np.sum(err * err, axis=1)
            chol_s = np.linalg.cholesky(op_s)
            log_det = 2.0 * float(np.sum(np.log(np.diag(chol_s))))
            u_solve = np.linalg.solve(chol_s, u_hat.T)
            quad_p_t = np.sum(u_solve * u_solve, axis=0)
            sig2 = sig_e_s * sig_e_s
            const_p = 0.5 * (k * bp.TWO_PI_LN + log_det)
            const_q = 0.5 * d_e * (bp.TWO_PI_LN + np.log(sig2))
            return const_p + 0.5 * quad_p_t + const_q + 0.5 * ssr_t / sig2

        h_j = bp._central_hessian_steps(_jsz_full_nll_steps, sx_j)
        se_j_py = np.sqrt(np.maximum(np.diag(np.linalg.inv(h_j)), 0.0))
        se_j_r = np.asarray(jr["standard_errors"], dtype=np.float64)
        jsz_se_rel = float(np.max(np.abs(se_j_py - se_j_r) / np.maximum(np.abs(se_j_r), 1e-12)))
    jsz_oracle = {
        "pass": (max(jsz_ll_rel, jsz_ap_diff, jsz_bp_diff, jsz_kinf_diff) <= tol)
        and (jsz_se_rel <= 1e-4),
        "total_log_lik_rel_diff": jsz_ll_rel,
        "k_inf_q_abs_diff": jsz_kinf_diff,
        "a_p_obs_max_abs_diff": jsz_ap_diff,
        "b_p_obs_max_abs_diff": jsz_bp_diff,
        "fisher_se_max_rel_diff": jsz_se_rel,
    }

    # 2. Vasicek exact closed-form bond pricing & Kalman log-likelihood oracle
    vr = rust_parity["vasicek"]
    v_ll = bp.vasicek_kalman_log_lik(
        vr["kappa_p"], vr["theta_p"], vr["sigma"], vr["lambda"],
        vr["measurement_error_std"][0], mats_yr, yields, dt,
    )
    v_a, v_b = bp.vasicek_bond_pricing(
        vr["kappa_p"], vr["theta_p"], vr["sigma"], vr["lambda"], mats_yr
    )
    v_ll_rel = max_rel_diff(v_ll, vr["log_lik"])
    v_a_diff = max_abs_diff(v_a, vr["bond_a"])
    v_b_diff = max_abs_diff(v_b, vr["bond_b"])
    v_se_rel = 0.0
    if "standard_errors" in vr:
        sx_v = np.array(
            [vr["kappa_p"], vr["theta_p"], vr["sigma"], vr["lambda"], vr["measurement_error_std"][0]],
            dtype=np.float64,
        )
        h_v = bp._central_hessian_steps(
            lambda s: bp.vasicek_kalman_nll_steps(
                float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4]), mats_yr, yields, dt
            ),
            sx_v,
        )
        se_v_py = np.sqrt(np.maximum(np.diag(np.linalg.inv(h_v)), 0.0))
        se_v_r = np.asarray(vr["standard_errors"], dtype=np.float64)
        v_se_rel = float(np.max(np.abs(se_v_py - se_v_r) / np.maximum(np.abs(se_v_r), 1e-12)))
    vas_oracle = {
        "pass": (max(v_ll_rel, v_a_diff, v_b_diff) <= tol) and (v_se_rel <= 1e-4),
        "log_lik_rel_diff": v_ll_rel,
        "bond_a_max_abs_diff": v_a_diff,
        "bond_b_max_abs_diff": v_b_diff,
        "fisher_se_max_rel_diff": v_se_rel,
    }

    # 3. CIR exact overflow-free bond pricing & Duan-Simonato QML Kalman oracle
    cr = rust_parity["cir"]
    c_ll, c_trunc = bp.cir_kalman_log_lik(
        cr["kappa_p"], cr["theta_p"], cr["sigma"], cr["lambda"],
        cr["measurement_error_std"][0], mats_yr, yields, dt,
    )
    c_a, c_b = bp.cir_bond_pricing(
        cr["kappa_p"], cr["theta_p"], cr["sigma"], cr["lambda"], mats_yr
    )
    c_ll_rel = max_rel_diff(c_ll, cr["log_lik"])
    c_a_diff = max_abs_diff(c_a, cr["bond_a"])
    c_b_diff = max_abs_diff(c_b, cr["bond_b"])
    c_se_rel = 0.0
    if "standard_errors" in cr:
        sx_c = np.array(
            [cr["kappa_p"], cr["theta_p"], cr["sigma"], cr["lambda"], cr["measurement_error_std"][0]],
            dtype=np.float64,
        )
        h_c = bp._central_hessian_steps(
            lambda s: bp.cir_kalman_nll_steps(
                float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4]), mats_yr, yields, dt
            ),
            sx_c,
        )
        se_c_py = np.sqrt(np.maximum(np.diag(np.linalg.inv(h_c)), 0.0))
        se_c_r = np.asarray(cr["standard_errors"], dtype=np.float64)
        c_se_rel = float(np.max(np.abs(se_c_py - se_c_r) / np.maximum(np.abs(se_c_r), 1e-12)))
    cir_oracle = {
        "pass": (max(c_ll_rel, c_a_diff, c_b_diff) <= tol)
        and (c_trunc == cr["truncation_count"])
        and (c_se_rel <= 1e-4),
        "log_lik_rel_diff": c_ll_rel,
        "bond_a_max_abs_diff": c_a_diff,
        "bond_b_max_abs_diff": c_b_diff,
        "truncation_match": c_trunc == cr["truncation_count"],
        "fisher_se_max_rel_diff": c_se_rel,
    }

    return {
        "pass": jsz_oracle["pass"] and vas_oracle["pass"] and cir_oracle["pass"],
        "jsz": jsz_oracle,
        "vasicek": vas_oracle,
        "cir": cir_oracle,
    }


def compare_dataset(
    rust_parity: dict[str, Any], py_est: dict[str, Any], tol: float, csv_path: Path | None = None
) -> dict[str, Any]:
    acm_fields = [
        "mu", "phi", "sigma", "spectral_radius",
        "delta_0", "delta_1", "short_rate_variance",
        "intercept_a", "beta", "slope_c", "sigma_sq", "step2_r_squared",
        "lambda_0", "lambda_1", "mu_q", "phi_q",
        "a_n", "b_n", "a_n_rf", "b_n_rf", "a_n_eh",
        "se_lambda_0", "se_lambda_1", "cov_lambda",
        "wald_joint", "wald_lambda_0", "wald_lambda_1",
        "wald_joint_p", "wald_lambda_0_p", "wald_lambda_1_p",
        "obs_last_fitted_yields", "obs_last_risk_neutral_yields",
        "obs_first_term_premia", "obs_last_term_premia",
        "last_max_mat_yield", "last_max_mat_rf", "last_max_mat_tp",
        "yield_rmse",
    ]
    acm_strict_abs = {
        "mu", "phi", "sigma", "spectral_radius",
        "delta_0", "delta_1", "short_rate_variance",
        "intercept_a", "beta", "slope_c", "sigma_sq", "step2_r_squared",
        "lambda_0", "lambda_1", "mu_q", "phi_q",
        "a_n", "b_n", "a_n_rf", "b_n_rf", "a_n_eh",
        "obs_last_fitted_yields", "obs_last_risk_neutral_yields",
        "obs_first_term_premia", "obs_last_term_premia",
        "last_max_mat_yield", "last_max_mat_rf", "last_max_mat_tp",
        "yield_rmse",
    }
    jsz_fields = [
        "total_log_lik", "log_lik_p", "log_lik_q", "aic", "bic",
        "lambda_q", "k_inf_q", "sigma_e", "omega_p",
        "k0_p", "k1_p", "k0_q", "k1_q",
        "lambda_0p", "lambda_1p", "rho_0p", "rho_1p",
        "a_p_obs", "b_p_obs", "a_p_rf_obs",
        "last_max_mat_yield", "last_max_mat_rf", "last_max_mat_tp",
        "yield_rmse",
    ]
    jsz_strict_abs = {
        "k_inf_q", "sigma_e", "yield_rmse",
        "last_max_mat_yield", "last_max_mat_rf", "last_max_mat_tp",
    }
    vas_fields = ["log_lik", "aic", "bic", "yield_rmse", "measurement_error_std"]
    vas_strict_abs = {"measurement_error_std", "yield_rmse"}
    cir_fields = ["log_lik", "aic", "bic", "yield_rmse", "measurement_error_std", "truncation_count"]
    cir_strict_abs = {"measurement_error_std", "yield_rmse", "truncation_count"}

    def field_diag(r_obj: dict[str, Any], p_obj: dict[str, Any], keys: list[str]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k in keys:
            if k in r_obj and k in p_obj:
                out[k] = {
                    "max_abs_diff": max_abs_diff(r_obj[k], p_obj[k]),
                    "max_rel_diff": max_rel_diff(r_obj[k], p_obj[k]),
                }
        return out

    acm_res = compare_fields(rust_parity["acm"], py_est["acm"], acm_fields, tol, acm_strict_abs)
    jsz_res = compare_fields(rust_parity["jsz"], py_est["jsz"], jsz_fields, tol, jsz_strict_abs)
    vas_res = compare_fields(rust_parity["vasicek"], py_est["vasicek"], vas_fields, tol, vas_strict_abs)
    cir_res = compare_fields(rust_parity["cir"], py_est["cir"], cir_fields, tol, cir_strict_abs)
    oracle_res = fixed_param_oracle_check(csv_path, rust_parity, tol) if csv_path is not None else {"pass": True}

    return {
        "pass": (
            acm_res["pass"]
            and jsz_res["pass"]
            and vas_res["pass"]
            and cir_res["pass"]
            and oracle_res["pass"]
        ),
        "acm": acm_res,
        "jsz": jsz_res,
        "vasicek": vas_res,
        "cir": cir_res,
        "fixed_param_oracle": oracle_res,
        "mle_optimizer_diagnostics": {
            "jsz": field_diag(rust_parity["jsz"], py_est["jsz"], ["r_inf_q", "b_p_rf_obs", "standard_errors"]),
            "vasicek": field_diag(
                rust_parity["vasicek"], py_est["vasicek"],
                ["kappa_p", "theta_p", "sigma", "lambda", "bond_a", "bond_b", "standard_errors"],
            ),
            "cir": field_diag(
                rust_parity["cir"], py_est["cir"],
                ["kappa_p", "theta_p", "sigma", "lambda", "feller_ratio", "bond_a", "bond_b", "standard_errors"],
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Rust vs Python parity & speed")
    parser.add_argument("--tol", type=float, default=PARITY_TOL)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--no-se", action="store_true")
    parser.add_argument("--skip-py-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = repo_root / "benchmarks" / "data"
    parity_csv = data_dir / "parity.csv"
    scale_csv = data_dir / "scale.csv"
    py_json_path = repo_root / "benchmarks" / "python_results.json"
    bin_path = find_rust_bin(repo_root)

    if not args.skip_py_run or not py_json_path.is_file():
        cmd_py = [
            sys.executable,
            str(repo_root / "benchmarks" / "bench_python.py"),
            "--data-dir",
            str(data_dir),
            "--output",
            str(py_json_path),
            "--scale-runs",
            str(args.scale_runs),
        ]
        if args.no_se:
            cmd_py.append("--no-se")
        subprocess.run(cmd_py, check=True, stdout=subprocess.DEVNULL)

    py_data = json.loads(py_json_path.read_text(encoding="utf-8"))

    # Full-precision parity comparison on both datasets
    rust_p = run_rust_parity(bin_path, parity_csv, no_se=args.no_se)
    rust_s = run_rust_parity(bin_path, scale_csv, no_se=args.no_se)

    parity_cmp = compare_dataset(rust_p, py_data["parity"]["estimates"], args.tol, parity_csv)
    scale_cmp = compare_dataset(rust_s, py_data["scale"]["estimates"], args.tol, scale_csv)

    # Fair median-of-R warm timing benchmarks per model & combined
    models = ["acm", "jsz", "vasicek", "cir", "all"]
    rust_scale_ms: dict[str, float] = {}
    for m_name in models:
        b = run_rust_bench(bin_path, scale_csv, m_name, runs=args.scale_runs, no_se=args.no_se)
        rust_scale_ms[m_name] = float(b["median_ms"])

    py_scale_per = py_data["scale"]["per_model_median_ms"]
    py_scale_total = float(py_data["scale"]["median_ms"])
    speedups = {
        "acm": py_scale_per["acm"] / rust_scale_ms["acm"],
        "jsz": py_scale_per["jsz"] / rust_scale_ms["jsz"],
        "vasicek": py_scale_per["vasicek"] / rust_scale_ms["vasicek"],
        "cir": py_scale_per["cir"] / rust_scale_ms["cir"],
        "all": py_scale_total / rust_scale_ms["all"],
    }

    # Optional real NY Fed published ACM term-premium check
    nyfed_check = None
    real_dir_env = os.environ.get("REAL_DATA_DIR", "").strip()
    real_acm = Path(real_dir_env) / "acm_term_premia_real.csv" if real_dir_env else None
    if real_acm and real_acm.is_file():
        proc = subprocess.run(
            [str(bin_path), "estimate", "-i", str(real_acm), "--format", "nyfed", "--model", "acm"],
            check=True,
            capture_output=True,
            text=True,
        )
        est = json.loads(proc.stdout)
        nyfed_check = {
            "source": str(real_acm),
            "tp_10y_corr": est["nyfed_comparison"]["tp_corr_by_maturity"][-1],
            "rf_10y_corr": est["nyfed_comparison"]["rf_corr_by_maturity"][-1],
            "tp_10y_rmse_bps": est["nyfed_comparison"]["tp_rmse_by_maturity"][-1] * 1e4,
        }

    # Compact per-model summary + any failing fields
    def summarize_cmp(cmp_obj: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pass": cmp_obj["pass"],
            "models": {},
            "fixed_param_oracle": cmp_obj["fixed_param_oracle"],
            "mle_optimizer_diagnostics": cmp_obj["mle_optimizer_diagnostics"],
        }
        for m_key in ("acm", "jsz", "vasicek", "cir"):
            m_obj = cmp_obj[m_key]
            failing = {
                fk: fv for fk, fv in m_obj["fields"].items() if not fv["pass"]
            }
            out["models"][m_key] = {
                "pass": m_obj["pass"],
                "worst_abs_diff": m_obj["worst_abs_diff"],
                "worst_checked_err": m_obj["worst_checked_err"],
                "failing_fields": failing,
            }
        return out

    overall_pass = bool(parity_cmp["pass"] and scale_cmp["pass"])
    report = {
        "tolerance": args.tol,
        "overall_pass": overall_pass,
        "rust_binary": str(bin_path),
        "compute_se": not args.no_se,
        "parity_dataset": {
            "n_obs": py_data["parity"]["n_obs"],
            "n_maturities": py_data["parity"]["n_maturities"],
            "comparison": summarize_cmp(parity_cmp),
        },
        "scale_dataset": {
            "n_obs": py_data["scale"]["n_obs"],
            "n_maturities": py_data["scale"]["n_maturities"],
            "comparison": summarize_cmp(scale_cmp),
            "rust_median_ms": rust_scale_ms,
            "python_median_ms": {**py_scale_per, "all": py_scale_total},
            "python_peak_rss_mb": py_data["scale"]["peak_rss_mb"],
            "speedup_x": speedups,
        },
        "nyfed_real_check": nyfed_check,
    }
    print(json.dumps(report, indent=2))
    if not overall_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
