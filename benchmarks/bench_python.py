#!/usr/bin/env python3
"""Independent NumPy/SciPy reference oracle & benchmark for termstruct-rs.

Implements vectorized independent reference estimators matching exact textbook
and MATH_SPEC conventions:
  1. Adrian-Crump-Moench (2013, JFE) 3-step linear regression ATSM (K=5) with
     analytical asymptotic covariance (Theorem 1 & Appendix A) and Wald tests.
  2. Joslin-Singleton-Zhu (2011, RFS) canonical 3-factor Gaussian ATSM MLE via
     two-stage BFGS (`scipy.optimize.minimize`) with exact Riccati recursions,
     analytical forward-mode gradients, and observed Fisher Hessian SEs.
  3. Vasicek (1977, JFE) exact closed-form bond pricing + Sherman-Morrison
     Kalman filter & RTS smoother MLE via multi-start BFGS.
  4. Cox-Ingersoll-Ross (1985, Econometrica) exact overflow-free bond pricing +
     Duan-Simonato (1999) QML Kalman filter & RTS smoother MLE via multi-start
     BFGS.

Runs both `benchmarks/data/parity.csv` and `benchmarks/data/scale.csv` (median
of 3 warm runs for scale) and writes `benchmarks/python_results.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats

DT_MONTHLY = 1.0 / 12.0
TWO_PI_LN = math.log(2.0 * math.pi)

# Exact 5-point Gauss-Legendre nodes/weights on [-1, 1] for small-tau CIR A(tau)
_GL5_X = np.array(
    [
        -0.906179845938664,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.906179845938664,
    ],
    dtype=np.float64,
)
_GL5_W = np.array(
    [
        0.23692688505618908,
        0.47862867049936647,
        0.5688888888888889,
        0.47862867049936647,
        0.23692688505618908,
    ],
    dtype=np.float64,
)


def parse_maturity_years(col: str) -> float:
    tok = col.strip().upper().removesuffix("_PCT")
    if tok.endswith("Y"):
        return float(tok[:-1])
    if tok.endswith("M"):
        return float(tok[:-1]) / 12.0
    if tok.startswith("M"):
        return float(tok[1:].lstrip("_")) / 12.0
    return float(tok)


def load_wide_csv(path: Path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load wide-format annualized decimal yield panel CSV."""
    df = pd.read_csv(path)
    dates = df.iloc[:, 0].astype(str).tolist()
    raw_cols = list(df.columns[1:])
    mats_yr = np.array([parse_maturity_years(c) for c in raw_cols], dtype=np.float64)
    order = np.argsort(mats_yr)
    mats_yr = mats_yr[order]
    yields = df.iloc[:, 1:].to_numpy(dtype=np.float64)[:, order]
    if all(c.strip().upper().endswith("_PCT") for c in raw_cols):
        yields = yields * 0.01
    mats_per = np.rint(mats_yr / DT_MONTHLY).astype(np.int64)
    return dates, mats_yr, mats_per, yields


def peak_rss_mb() -> float:
    # Linux getrusage().ru_maxrss is in kilobytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _eigenvector_sign(q: np.ndarray, k_idx: int) -> float:
    eps = 1e-12
    m = q.shape[0]
    if k_idx == 0:
        s = float(np.sum(q))
        if abs(s) > eps:
            return -1.0 if s < 0.0 else 1.0
    elif k_idx == 1 and m >= 2:
        d = float(q[-1] - q[0])
        if abs(d) > eps:
            return -1.0 if d < 0.0 else 1.0
    elif k_idx == 2 and m >= 3:
        c = float(q[0] + q[-1] - 2.0 * q[m // 2])
        if abs(c) > eps:
            return -1.0 if c < 0.0 else 1.0
    best_idx = int(np.argmax(np.abs(q)))
    return -1.0 if q[best_idx] < 0.0 else 1.0


def extract_pca(yields: np.ndarray, n_factors: int) -> dict[str, np.ndarray]:
    """Sign-normalized unbiased PCA via economy SVD (avoids squaring condition number)."""
    t_obs, _ = yields.shape
    mean_y = np.mean(yields, axis=0)
    y_tilde = yields - mean_y
    _, sing_vals, vt = np.linalg.svd(y_tilde, full_matrices=False)
    evals = (sing_vals * sing_vals) / float(t_obs - 1)
    evecs = vt.T

    weights = np.empty((n_factors, yields.shape[1]), dtype=np.float64)
    for f in range(n_factors):
        q = evecs[:, f]
        weights[f] = _eigenvector_sign(q, f) * q

    factors = y_tilde @ weights.T
    portfolios = yields @ weights.T
    return {
        "mean_yields": mean_y,
        "eigenvalues": evals,
        "weights": weights,
        "factors": factors,
        "portfolios": portfolios,
    }


def natural_cubic_spline_eval_batch(
    xs: np.ndarray, ys: np.ndarray, x_queries: np.ndarray
) -> np.ndarray:
    """Vectorized natural cubic spline with linear boundary extrapolation.

    Parameters
    ----------
    xs : (M,) strictly increasing knots
    ys : (T, M) values at knots for all T dates
    x_queries : (Q,) query points

    Returns
    -------
    (T, Q) interpolated/extrapolated values
    """
    t_obs, n = ys.shape
    m2 = np.zeros((t_obs, n), dtype=np.float64)
    if n >= 3:
        h = np.diff(xs)
        k = n - 2
        a_mat = np.zeros((k, k), dtype=np.float64)
        rhs = np.empty((k, t_obs), dtype=np.float64)
        for i in range(k):
            h_prev = h[i]
            h_next = h[i + 1]
            if i > 0:
                a_mat[i, i - 1] = h_prev
            a_mat[i, i] = 2.0 * (h_prev + h_next)
            if i + 1 < k:
                a_mat[i, i + 1] = h_next
            rhs[i] = 6.0 * (
                (ys[:, i + 2] - ys[:, i + 1]) / h_next
                - (ys[:, i + 1] - ys[:, i]) / h_prev
            )
        m2[:, 1:-1] = np.linalg.solve(a_mat, rhs).T

    out = np.empty((t_obs, len(x_queries)), dtype=np.float64)
    h0 = xs[1] - xs[0]
    hn = xs[-1] - xs[-2]
    slope_left = (ys[:, 1] - ys[:, 0]) / h0 - (h0 / 6.0) * m2[:, 1]
    slope_right = (ys[:, -1] - ys[:, -2]) / hn + (hn / 6.0) * m2[:, -2]

    for q_idx, xq in enumerate(x_queries):
        if xq <= xs[0]:
            out[:, q_idx] = ys[:, 0] + slope_left * (xq - xs[0])
        elif xq >= xs[-1]:
            out[:, q_idx] = ys[:, -1] + slope_right * (xq - xs[-1])
        else:
            pos = int(np.searchsorted(xs, xq))
            if pos < n and xs[pos] == xq:
                out[:, q_idx] = ys[:, pos]
            else:
                i = pos - 1
                hi = xs[i + 1] - xs[i]
                a_w = (xs[i + 1] - xq) / hi
                b_w = (xq - xs[i]) / hi
                out[:, q_idx] = (
                    a_w * ys[:, i]
                    + b_w * ys[:, i + 1]
                    + (
                        (a_w**3 - a_w) * m2[:, i]
                        + (b_w**3 - b_w) * m2[:, i + 1]
                    )
                    * (hi * hi)
                    / 6.0
                )
    return out


def compute_acm_loadings(
    mu: np.ndarray,
    phi: np.ndarray,
    sigma: np.ndarray,
    delta_0: float,
    delta_1: np.ndarray,
    lambda_0: np.ndarray,
    lambda_1: np.ndarray,
    sigma_sq: float,
    max_maturity_periods: int,
) -> dict[str, np.ndarray]:
    k = mu.shape[0]
    mu_q = mu - lambda_0
    phi_q_t = (phi - lambda_1).T
    phi_t = phi.T

    a = np.empty(max_maturity_periods, dtype=np.float64)
    b = np.empty((max_maturity_periods, k), dtype=np.float64)
    a_rf = np.empty(max_maturity_periods, dtype=np.float64)
    b_rf = np.empty((max_maturity_periods, k), dtype=np.float64)
    a_eh = np.empty(max_maturity_periods, dtype=np.float64)

    a[0] = -delta_0
    b[0] = -delta_1
    a_rf[0] = -delta_0
    b_rf[0] = -delta_1
    a_eh[0] = -delta_0

    for n in range(1, max_maturity_periods):
        bp = b[n - 1]
        a[n] = (
            a[n - 1]
            + float(bp @ mu_q)
            + 0.5 * (float(bp @ sigma @ bp) + sigma_sq)
            - delta_0
        )
        b[n] = phi_q_t @ bp - delta_1

        brp = b_rf[n - 1]
        b_rf_mu = float(brp @ mu)
        a_rf[n] = (
            a_rf[n - 1]
            + b_rf_mu
            + 0.5 * (float(brp @ sigma @ brp) + sigma_sq)
            - delta_0
        )
        a_eh[n] = a_eh[n - 1] + b_rf_mu - delta_0
        b_rf[n] = phi_t @ brp - delta_1

    return {"a_n": a, "b_n": b, "a_n_rf": a_rf, "b_n_rf": b_rf, "a_n_eh": a_eh}


def fit_acm(
    dates: list[str],
    mats_yr: np.ndarray,
    mats_per: np.ndarray,
    yields: np.ndarray,
    n_factors: int = 5,
    max_mat: int = 120,
    dt: float = DT_MONTHLY,
) -> dict[str, Any]:
    """Independent ACM (2013) 3-step estimator with analytical asymptotic covariance."""
    t_obs, m = yields.shape
    t_trans = t_obs - 1
    k = min(n_factors, max(1, m - 1))
    n_out = max(max_mat, int(np.max(mats_per)))

    pca = extract_pca(yields, k)
    x = pca["factors"]

    mat_to_col = {int(p): j for j, p in enumerate(mats_per)}
    ret_mats = [int(p) for p in mats_per if int(p) >= 2]
    ret_cols = [mat_to_col[p] for p in ret_mats]
    n_ret = len(ret_mats)

    # Interpolate missing 1-period and (n-1)-period yields with natural cubic spline
    needed_queries: list[float] = []
    if 1 not in mat_to_col:
        needed_queries.append(dt)
    for n_p in ret_mats:
        if (n_p - 1) not in mat_to_col:
            needed_queries.append((n_p - 1) * dt)

    spline_map: dict[float, np.ndarray] = {}
    if needed_queries:
        uniq_q = sorted(set(needed_queries))
        interp_vals = natural_cubic_spline_eval_batch(
            mats_yr, yields, np.array(uniq_q, dtype=np.float64)
        )
        for i, qv in enumerate(uniq_q):
            spline_map[qv] = interp_vals[:, i]

    if 1 in mat_to_col:
        short_rates = dt * yields[:, mat_to_col[1]]
    else:
        short_rates = dt * spline_map[dt]

    # Excess log returns RX (N x T)
    rx = np.empty((n_ret, t_trans), dtype=np.float64)
    for i, (n_p, col_n) in enumerate(zip(ret_mats, ret_cols)):
        tau_n = n_p * dt
        tau_nm1 = (n_p - 1) * dt
        p_t_n = -tau_n * yields[:-1, col_n]
        if (n_p - 1) in mat_to_col:
            y_tp1 = yields[1:, mat_to_col[n_p - 1]]
        else:
            y_tp1 = spline_map[tau_nm1][1:]
        rx[i] = (-tau_nm1 * y_tp1) - p_t_n - short_rates[:-1]

    # Step 1: VAR(1) and short-rate regression
    x_minus_aug = np.column_stack([np.ones(t_trans), x[:-1]])
    x_plus = x[1:]
    psi_t, _, _, _ = np.linalg.lstsq(x_minus_aug, x_plus, rcond=None)
    mu = psi_t[0]
    phi = psi_t[1:].T
    v_hat_t = x_plus - x_minus_aug @ psi_t
    v_hat = v_hat_t.T
    sigma = (v_hat @ v_hat_t) / float(t_trans)
    sigma = 0.5 * (sigma + sigma.T)
    spec_rad = float(np.max(np.abs(np.linalg.eigvals(phi))))

    sr_coef, _, _, _ = np.linalg.lstsq(x_minus_aug, short_rates[:-1], rcond=None)
    delta_0 = float(sr_coef[0])
    delta_1 = sr_coef[1:]
    sr_resid = short_rates[:-1] - x_minus_aug @ sr_coef
    short_rate_var = float(sr_resid @ sr_resid) / float(t_trans)

    # Step 2: Time-series excess return regression
    z_t = np.column_stack([np.ones(t_trans), v_hat_t, x[:-1]])
    w2, _, _, _ = np.linalg.lstsq(z_t, rx.T, rcond=None)
    intercept_a = w2[0]
    beta = w2[1 : 1 + k]  # K x N
    slope_c = w2[1 + k :].T  # N x K
    e_hat_t = rx.T - z_t @ w2
    e_hat = e_hat_t.T
    sigma_sq = float(np.sum(e_hat * e_hat)) / float(n_ret * t_trans)

    # Step 2 R^2
    rx_centered = rx - np.mean(rx, axis=1, keepdims=True)
    tss = np.sum(rx_centered * rx_centered, axis=1)
    rss = np.sum(e_hat * e_hat, axis=1)
    r2 = np.where(tss > 1e-30, np.clip(1.0 - rss / np.maximum(tss, 1e-30), 0.0, 1.0), 1.0)

    # Step 3: Cross-sectional regression for market prices of risk
    b_sig_b = np.einsum("ki,kl,li->i", beta, sigma, beta)
    a_tilde = intercept_a + 0.5 * (b_sig_b + sigma_sq)
    m_beta, _, _, _ = np.linalg.lstsq(beta.T, np.eye(n_ret), rcond=None)  # K x N
    lambda_0 = m_beta @ a_tilde
    lambda_1 = m_beta @ slope_c

    mu_q = mu - lambda_0
    phi_q = phi - lambda_1

    load = compute_acm_loadings(
        mu, phi, sigma, delta_0, delta_1, lambda_0, lambda_1, sigma_sq, n_out
    )

    # Analytical asymptotic covariance (Theorem 1 & Appendix A, homoskedastic)
    gamma_x = (x_minus_aug.T @ x_minus_aug) / float(t_trans)
    gamma_x = 0.5 * (gamma_x + gamma_x.T)
    gamma_x_inv = np.linalg.inv(gamma_x)
    sigma_inv = np.linalg.inv(sigma)
    omega_e = sigma_sq * np.eye(n_ret)

    v_var = np.kron(gamma_x_inv, sigma)
    m_om_mt = m_beta @ omega_e @ m_beta.T
    v_ex = np.kron(gamma_x_inv, m_om_mt)

    beta_t_sigma = beta.T @ sigma  # N x K
    j_beta = np.zeros((k * (k + 1), n_ret * k), dtype=np.float64)
    for f_idx in range(k):
        g_diag = beta_t_sigma[:, f_idx] - lambda_0[f_idx]
        j_beta[:k, f_idx * n_ret : (f_idx + 1) * n_ret] = m_beta * g_diag[None, :]
    j_beta[k:, :] = -np.kron(lambda_1.T, m_beta)

    sig_inv_kron_om = np.kron(sigma_inv, omega_e)
    v_beta = j_beta @ sig_inv_kron_om @ j_beta.T

    b_t_sig_b = beta_t_sigma @ beta
    v_sigma = np.zeros((k * (k + 1), k * (k + 1)), dtype=np.float64)
    v_sigma[:k, :k] = m_beta @ (0.5 * b_t_sig_b * b_t_sig_b) @ m_beta.T

    v_sigma_sq = np.zeros((k * (k + 1), k * (k + 1)), dtype=np.float64)
    m_ones = np.sum(m_beta, axis=1)
    v_sigma_sq[:k, :k] = (sigma_sq * sigma_sq / (2.0 * n_ret)) * np.outer(m_ones, m_ones)

    v_lambda = v_var + v_ex + v_beta + v_sigma + v_sigma_sq
    v_lambda = 0.5 * (v_lambda + v_lambda.T)
    cov_lambda = v_lambda / float(t_trans)

    diag_se = np.sqrt(np.maximum(np.diag(cov_lambda), 0.0))
    se_lambda_0 = diag_se[:k]
    se_lambda_1 = diag_se[k:].reshape((k, k), order="F")
    z_lambda_0 = np.where(se_lambda_0 > 1e-30, lambda_0 / np.maximum(se_lambda_0, 1e-30), 0.0)
    p_lambda_0 = np.clip(2.0 * stats.norm.sf(np.abs(z_lambda_0)), 0.0, 1.0)

    # Wald chi-square tests via symmetric diagonal equilibration (drops cond from ~1e16 to O(1))
    def _quad_form_inv(v_mat: np.ndarray, vec: np.ndarray) -> float:
        d = np.sqrt(np.maximum(np.diag(v_mat), 1e-30))
        inv_d = 1.0 / d
        c_mat = v_mat * np.outer(inv_d, inv_d)
        c_mat = 0.5 * (c_mat + c_mat.T)
        z = vec * inv_d
        chol = np.linalg.cholesky(c_mat)
        y = np.linalg.solve(chol, z)
        return float(max(0.0, float(y @ y)))

    vec_l1 = lambda_1.reshape(-1, order="F")
    vec_lam = np.concatenate([lambda_0, vec_l1])
    wald_joint = float(max(0.0, t_trans * _quad_form_inv(v_lambda, vec_lam)))
    wald_l0 = float(max(0.0, t_trans * _quad_form_inv(v_lambda[:k, :k], lambda_0)))
    wald_l1 = float(max(0.0, t_trans * _quad_form_inv(v_lambda[k:, k:], vec_l1)))

    # Full decomposition (T_obs x n_out)
    inv_taus = -1.0 / (np.arange(1, n_out + 1, dtype=np.float64) * dt)
    fitted_y = (load["a_n"][None, :] + x @ load["b_n"].T) * inv_taus[None, :]
    rf_y = (load["a_n_rf"][None, :] + x @ load["b_n_rf"].T) * inv_taus[None, :]
    tp = fitted_y - rf_y

    # Observed yield RMSE
    obs_cols = np.array([int(p) - 1 for p in mats_per if 1 <= int(p) <= n_out], dtype=np.int64)
    obs_y_idx = np.array([j for j, p in enumerate(mats_per) if 1 <= int(p) <= n_out], dtype=np.int64)
    diff = yields[:, obs_y_idx] - fitted_y[:, obs_cols]
    yield_rmse = float(np.sqrt(np.mean(diff * diff)))

    return {
        "model": "acm",
        "n_obs": t_obs,
        "n_maturities": m,
        "n_factors": k,
        "max_maturity_periods": n_out,
        "mu": mu.tolist(),
        "phi": phi.tolist(),
        "sigma": sigma.tolist(),
        "spectral_radius": spec_rad,
        "delta_0": delta_0,
        "delta_1": delta_1.tolist(),
        "short_rate_variance": short_rate_var,
        "return_maturities_periods": ret_mats,
        "intercept_a": intercept_a.tolist(),
        "beta": beta.tolist(),
        "slope_c": slope_c.tolist(),
        "sigma_sq": sigma_sq,
        "step2_r_squared": r2.tolist(),
        "lambda_0": lambda_0.tolist(),
        "lambda_1": lambda_1.tolist(),
        "mu_q": mu_q.tolist(),
        "phi_q": phi_q.tolist(),
        "se_lambda_0": se_lambda_0.tolist(),
        "se_lambda_1": se_lambda_1.tolist(),
        "z_lambda_0": z_lambda_0.tolist(),
        "p_lambda_0": p_lambda_0.tolist(),
        "cov_lambda": cov_lambda.tolist(),
        "wald_joint": wald_joint,
        "wald_joint_p": float(stats.chi2.sf(wald_joint, k * (k + 1))),
        "wald_lambda_0": wald_l0,
        "wald_lambda_0_p": float(stats.chi2.sf(wald_l0, k)),
        "wald_lambda_1": wald_l1,
        "wald_lambda_1_p": float(stats.chi2.sf(wald_l1, k * k)),
        "yield_rmse": yield_rmse,
        "first_date": dates[0],
        "last_date": dates[-1],
        "last_max_mat_yield": float(fitted_y[-1, -1]),
        "last_max_mat_rf": float(rf_y[-1, -1]),
        "last_max_mat_tp": float(tp[-1, -1]),
        "a_n": load["a_n"].tolist(),
        "b_n": load["b_n"].tolist(),
        "a_n_rf": load["a_n_rf"].tolist(),
        "b_n_rf": load["b_n_rf"].tolist(),
        "a_n_eh": load["a_n_eh"].tolist(),
        "obs_last_fitted_yields": fitted_y[-1, obs_cols].tolist(),
        "obs_last_risk_neutral_yields": rf_y[-1, obs_cols].tolist(),
        "obs_first_term_premia": tp[0, obs_cols].tolist(),
        "obs_last_term_premia": tp[-1, obs_cols].tolist(),
    }


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


def _logit(p: float) -> float:
    c = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(c / (1.0 - c))


def _eta_to_lambda(eta: np.ndarray, eps: float = 1e-4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = eta.shape[0]
    headroom = 1.0 - (k + 1) * eps
    sigs = np.empty(k, dtype=np.float64)
    slacks = np.empty(k, dtype=np.float64)
    lam = np.empty(k, dtype=np.float64)
    cur = headroom
    for i in range(k):
        s = _sigmoid(float(eta[i]))
        cur *= s
        sigs[i] = s
        slacks[i] = cur
        lam[i] = cur + (k - i) * eps
    return lam, slacks, sigs


def _lambda_to_eta(lam: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    k = lam.shape[0]
    headroom = 1.0 - (k + 1) * eps
    eta = np.empty(k, dtype=np.float64)
    prev = headroom
    for i in range(k):
        slack = min(max(float(lam[i]) - (k - i) * eps, 1e-10), prev - 1e-10)
        ratio = min(max(slack / prev, 1e-10), 1.0 - 1e-10)
        eta[i] = _logit(ratio)
        prev = slack
    return eta


def _unpack_chol(u: np.ndarray, k: int) -> np.ndarray:
    l = np.zeros((k, k), dtype=np.float64)
    idx = 0
    for i in range(k):
        for j in range(i + 1):
            val = float(u[idx])
            l[i, j] = math.exp(val) if i == j else val
            idx += 1
    return l


def _pack_chol(l: np.ndarray) -> np.ndarray:
    k = l.shape[0]
    out = []
    for i in range(k):
        for j in range(i + 1):
            out.append(math.log(float(l[i, j])) if i == j else float(l[i, j]))
    return np.array(out, dtype=np.float64)


def _central_hessian(
    func: Any, x: np.ndarray, rel_step: float = 1e-4, min_step: float = 1e-9
) -> np.ndarray:
    """Central finite-difference Hessian matching termstruct-core::optim (eps^(1/4) scale-safe step)."""
    n = x.shape[0]
    h_vec = np.array(
        [
            max(rel_step * abs(float(xi)), min(min_step, 0.1 * abs(float(xi))))
            if abs(float(xi)) > 1e-12
            else max(min_step, 1e-10)
            for xi in x
        ],
        dtype=np.float64,
    )
    hess = np.zeros((n, n), dtype=np.float64)
    f0 = float(func(x))
    for i in range(n):
        hi = h_vec[i]
        xp = x.copy()
        xm = x.copy()
        xp[i] += hi
        xm[i] -= hi
        hess[i, i] = (float(func(xp)) - 2.0 * f0 + float(func(xm))) / (hi * hi)
        for j in range(i + 1, n):
            hj = h_vec[j]
            xpp = x.copy()
            xpm = x.copy()
            xmp = x.copy()
            xmm = x.copy()
            xpp[i] += hi
            xpp[j] += hj
            xpm[i] += hi
            xpm[j] -= hj
            xmp[i] -= hi
            xmp[j] += hj
            xmm[i] -= hi
            xmm[j] -= hj
            hij = (
                float(func(xpp)) - float(func(xpm)) - float(func(xmp)) + float(func(xmm))
            ) / (4.0 * hi * hj)
            hess[i, j] = hij
            hess[j, i] = hij
    return 0.5 * (hess + hess.T)


def _central_hessian_steps(
    step_func: Any, x: np.ndarray, rel_step: float = 1e-4, min_step: float = 1e-9
) -> np.ndarray:
    """Cancellation-free per-observation central-difference Hessian matching
    termstruct-core::optim::numerical_hessian_sum_parallel (eliminates O(T) offset cancellation).
    """
    n = x.shape[0]
    h_vec = np.array(
        [
            max(rel_step * abs(float(xi)), min(min_step, 0.1 * abs(float(xi))))
            if abs(float(xi)) > 1e-12
            else max(min_step, 1e-10)
            for xi in x
        ],
        dtype=np.float64,
    )
    hess = np.zeros((n, n), dtype=np.float64)
    s0 = np.asarray(step_func(x), dtype=np.float64)
    for i in range(n):
        hi = h_vec[i]
        xp = x.copy()
        xm = x.copy()
        xp[i] += hi
        xm[i] -= hi
        sp = np.asarray(step_func(xp), dtype=np.float64)
        sm = np.asarray(step_func(xm), dtype=np.float64)
        hess[i, i] = math.fsum(((sp - s0) + (sm - s0)).tolist()) / (hi * hi)
        for j in range(i + 1, n):
            hj = h_vec[j]
            xpp = x.copy()
            xpm = x.copy()
            xmp = x.copy()
            xmm = x.copy()
            xpp[i] += hi
            xpp[j] += hj
            xpm[i] += hi
            xpm[j] -= hj
            xmp[i] -= hi
            xmp[j] += hj
            xmm[i] -= hi
            xmm[j] -= hj
            spp = np.asarray(step_func(xpp), dtype=np.float64)
            spm = np.asarray(step_func(xpm), dtype=np.float64)
            smp = np.asarray(step_func(xmp), dtype=np.float64)
            smm = np.asarray(step_func(xmm), dtype=np.float64)
            hij = math.fsum(((spp - spm) - (smp - smm)).tolist()) / (4.0 * hi * hj)
            hess[i, j] = hij
            hess[j, i] = hij
    return 0.5 * (hess + hess.T)


def _jsz_riccati_core(
    lambda_q: np.ndarray,
    omega_p: np.ndarray,
    weights: np.ndarray,
    obs_mats: np.ndarray,
    n_max: int,
    dt: float,
    k_inf_override: float | None = None,
    y_bar_plus: np.ndarray | None = None,
    p_bar_plus: np.ndarray | None = None,
) -> dict[str, Any]:
    # Exact discrete Riccati recursion (division-free and cancellation-free even at lambda_q == 1.0)
    k = lambda_q.shape[0]
    b_x_all = np.zeros((n_max + 1, k), dtype=np.float64)
    for n in range(1, n_max + 1):
        b_x_all[n] = lambda_q * b_x_all[n - 1] - 1.0

    scales = -1.0 / (obs_mats.astype(np.float64) * dt)
    b_x_obs = b_x_all[obs_mats] * scales[:, None]
    b_w = weights @ b_x_obs
    det_bw = float(np.linalg.det(b_w))
    if not math.isfinite(det_bw) or abs(det_bw) < 1e-14:
        raise np.linalg.LinAlgError("Singular B_W")
    b_w_inv = np.linalg.inv(b_w)
    b_p_obs = b_x_obs @ b_w_inv
    omega_x = b_w_inv @ omega_p @ b_w_inv.T
    omega_x = 0.5 * (omega_x + omega_x.T)

    # Vectorized A_{X,n} = k_inf^Q * c1_n + c0_n
    b_prev = b_x_all[:-1]
    c1_all = np.zeros(n_max + 1, dtype=np.float64)
    c1_all[1:] = np.cumsum(b_prev[:, 0])
    quad_all = 0.5 * np.einsum("ni,ij,nj->n", b_prev, omega_x, b_prev)
    c0_all = np.zeros(n_max + 1, dtype=np.float64)
    c0_all[1:] = np.cumsum(quad_all)

    c1_tilde = c1_all[obs_mats] * scales
    c0_tilde = c0_all[obs_mats] * scales
    g1 = c1_tilde - b_p_obs @ (weights @ c1_tilde)
    g0 = c0_tilde - b_p_obs @ (weights @ c0_tilde)

    if k_inf_override is None:
        assert y_bar_plus is not None and p_bar_plus is not None
        g1_norm_sq = float(g1 @ g1)
        if g1_norm_sq <= 1e-24:
            k_inf_q = 0.0
        else:
            k_inf_q = float(g1 @ (y_bar_plus - b_p_obs @ p_bar_plus - g0)) / g1_norm_sq
    else:
        k_inf_q = float(k_inf_override)

    a_x_all = k_inf_q * c1_all + c0_all
    a_x_obs = a_x_all[obs_mats] * scales
    a_w = weights @ a_x_obs
    a_p_obs = k_inf_q * g1 + g0

    return {
        "b_x_all": b_x_all,
        "a_x_all": a_x_all,
        "b_x_obs": b_x_obs,
        "b_w": b_w,
        "b_w_inv": b_w_inv,
        "a_w": a_w,
        "b_p_obs": b_p_obs,
        "a_p_obs": a_p_obs,
        "omega_x": omega_x,
        "g1": g1,
        "g0": g0,
        "k_inf_q": k_inf_q,
    }


def _jsz_eval_with_grad(
    lambda_q: np.ndarray,
    l_p: np.ndarray,
    weights: np.ndarray,
    obs_mats: np.ndarray,
    y_plus: np.ndarray,
    p_plus: np.ndarray,
    y_bar_plus: np.ndarray,
    p_bar_plus: np.ndarray,
    s_p_hat: np.ndarray,
    n_max: int,
    dt: float,
    include_p_lik: bool,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    """Exact concentrated JSZ negative log-likelihood & analytical forward-mode gradient."""
    k = lambda_q.shape[0]
    m = obs_mats.shape[0]
    t_trans = float(y_plus.shape[0])
    d_e = float(m - k)

    omega_p = l_p @ l_p.T
    omega_p = 0.5 * (omega_p + omega_p.T)
    core = _jsz_riccati_core(
        lambda_q, omega_p, weights, obs_mats, n_max, dt, None, y_bar_plus, p_bar_plus
    )
    b_x_all = core["b_x_all"]
    b_x_obs = core["b_x_obs"]
    b_w_inv = core["b_w_inv"]
    a_w = core["a_w"]
    b_p_obs = core["b_p_obs"]
    a_p_obs = core["a_p_obs"]
    omega_x = core["omega_x"]
    k_inf_q = core["k_inf_q"]

    resid = y_plus - (a_p_obs[None, :] + p_plus @ b_p_obs.T)
    ssr = max(float(np.sum(resid * resid)), 1e-30)
    sigma_e_sq = ssr / (t_trans * d_e)
    log_lik_q = -0.5 * t_trans * d_e * (TWO_PI_LN + 1.0 + math.log(sigma_e_sq))

    if include_p_lik:
        log_det = 2.0 * float(np.sum(np.log(np.diag(l_p))))
        op_inv = np.linalg.inv(omega_p)
        tr_term = float(np.trace(op_inv @ s_p_hat))
        log_lik_p = -0.5 * t_trans * (k * TWO_PI_LN + log_det + tr_term)
    else:
        op_inv = None
        log_lik_p = 0.0

    neg_ll = -(log_lik_p + log_lik_q)

    # Gradients w.r.t. a_p_obs and b_p_obs
    inv_sig2 = 1.0 / sigma_e_sq
    d_neg_lq_da = -inv_sig2 * np.sum(resid, axis=0)
    d_neg_lq_db = -inv_sig2 * (resid.T @ p_plus)

    scales = -1.0 / (obs_mats.astype(np.float64) * dt)
    bw_inv_t = b_w_inv.T
    ox_b_all = b_x_all[:-1] @ omega_x.T  # (n_max, k)

    grad_lam = np.empty(k, dtype=np.float64)
    for j in range(k):
        db_j = np.zeros(n_max + 1, dtype=np.float64)
        lam_j = float(lambda_q[j])
        # Vectorized via geometric derivative: d(B_j(n))/d(lam_j) = sum_{s=0}^{n-1} lam_j^s * B_j(n-1-s)
        # Sequential recurrence on length n_max+1 (120) takes microseconds
        for n in range(1, n_max + 1):
            db_j[n] = lam_j * db_j[n - 1] + b_x_all[n - 1, j]

        db_x_obs = np.zeros((m, k), dtype=np.float64)
        db_x_obs[:, j] = scales * db_j[obs_mats]
        db_w = weights @ db_x_obs
        db_w_inv = -(b_w_inv @ db_w @ b_w_inv)
        db_p = db_x_obs @ b_w_inv + b_x_obs @ db_w_inv

        term1 = db_w_inv @ omega_p @ bw_inv_t
        d_ox = term1 + term1.T
        k0_j = k_inf_q if j == 0 else 0.0
        b_prev = b_x_all[:-1]
        da_inc = db_j[:-1] * (k0_j + ox_b_all[:, j]) + 0.5 * np.einsum(
            "ni,ij,nj->n", b_prev, d_ox, b_prev
        )
        da_x_all = np.zeros(n_max + 1, dtype=np.float64)
        da_x_all[1:] = np.cumsum(da_inc)
        da_x_obs = scales * da_x_all[obs_mats]
        da_p = (da_x_obs - b_p_obs @ (weights @ da_x_obs)) - db_p @ a_w

        grad_lam[j] = float(d_neg_lq_da @ da_p + np.sum(d_neg_lq_db * db_p))

    grad_lp = np.zeros((k, k), dtype=np.float64)
    if include_p_lik and op_inv is not None:
        q_tilde = d_neg_lq_da - weights.T @ (b_p_obs.T @ d_neg_lq_da)
        mat_w = np.zeros(n_max + 1, dtype=np.float64)
        for i, n_p in enumerate(obs_mats):
            mat_w[int(n_p)] += -float(q_tilde[i]) / (2.0 * float(n_p) * dt)
        b_prev = b_x_all[:-1]
        c_outer = np.einsum("ni,nj->nij", b_prev, b_prev)
        c_cum = np.cumsum(c_outer, axis=0)
        d_ox_mat = np.tensordot(mat_w[1:], c_cum, axes=(0, 0))

        d_lq_dlp = 2.0 * (bw_inv_t @ d_ox_mat @ b_w_inv @ l_p)
        lp_inv_t = np.linalg.inv(l_p).T
        sand_l = op_inv @ s_p_hat @ op_inv @ l_p
        for i in range(k):
            for j in range(i + 1):
                grad_lp[i, j] = d_lq_dlp[i, j] + t_trans * (lp_inv_t[i, j] - sand_l[i, j])

    return (
        neg_ll,
        grad_lam,
        grad_lp,
        {
            "log_lik_p": log_lik_p,
            "log_lik_q": log_lik_q,
            "sigma_e_sq": sigma_e_sq,
            "k_inf_q": k_inf_q,
        },
    )


def _chain_lam_to_eta(grad_lam: np.ndarray, slacks: np.ndarray, sigs: np.ndarray) -> np.ndarray:
    k = grad_lam.shape[0]
    grad_eta = np.empty(k, dtype=np.float64)
    suffix = 0.0
    for j in range(k - 1, -1, -1):
        suffix += float(grad_lam[j] * slacks[j])
        grad_eta[j] = suffix * (1.0 - float(sigs[j]))
    return grad_eta


def fit_jsz(
    mats_per: np.ndarray,
    yields: np.ndarray,
    n_factors: int = 3,
    max_mat: int = 120,
    dt: float = DT_MONTHLY,
    compute_se: bool = True,
) -> dict[str, Any]:
    """Independent JSZ (2011) canonical 3-factor Gaussian ATSM MLE via BFGS."""
    t_obs, m = yields.shape
    t_trans = t_obs - 1
    k = min(n_factors, m - 1)
    n_max = max(max_mat, int(np.max(mats_per)))
    eps = 1e-4

    pca = extract_pca(yields, k)
    weights = pca["weights"]
    p_all = pca["portfolios"]

    # OLS VAR(1) for physical portfolio dynamics
    p_lag_aug = np.column_stack([np.ones(t_trans), p_all[:-1]])
    p_plus = p_all[1:]
    psi_p_t, _, _, _ = np.linalg.lstsq(p_lag_aug, p_plus, rcond=None)
    k0_p = psi_p_t[0]
    k1_p = psi_p_t[1:].T
    u_hat = p_plus - p_lag_aug @ psi_p_t
    s_p_hat = (u_hat.T @ u_hat) / float(t_trans)
    s_p_hat = 0.5 * (s_p_hat + s_p_hat.T)
    l_p_fixed = np.linalg.cholesky(s_p_hat)

    y_plus = yields[1:]
    y_bar_plus = np.mean(y_plus, axis=0)
    p_bar_plus = np.mean(p_plus, axis=0)

    # Same 8 deterministic multi-start presets as termstruct-core::jsz
    presets = [
        [0.995, 0.94, 0.78],
        [0.998, 0.96, 0.85],
        [0.990, 0.92, 0.70],
        [0.997, 0.90, 0.60],
        [0.985, 0.88, 0.55],
        [0.999, 0.97, 0.90],
        [0.975, 0.82, 0.45],
        [0.992, 0.95, 0.88],
    ]

    def stage_a_obj(eta: np.ndarray) -> tuple[float, np.ndarray]:
        lam, slacks, sigs = _eta_to_lambda(eta, eps)
        try:
            nll, gl, _, _ = _jsz_eval_with_grad(
                lam, l_p_fixed, weights, mats_per, y_plus, p_plus,
                y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, False
            )
            return nll, _chain_lam_to_eta(gl, slacks, sigs)
        except (np.linalg.LinAlgError, ValueError, OverflowError):
            return 1e30, np.zeros_like(eta)

    best_a_val = float("inf")
    best_eta = _lambda_to_eta(np.array(presets[0], dtype=np.float64), eps)
    for preset in presets:
        eta0 = _lambda_to_eta(np.array(preset[:k], dtype=np.float64), eps)
        res_a = optimize.minimize(
            stage_a_obj, eta0, method="BFGS", jac=True,
            options={"gtol": 1e-8, "maxiter": 150},
        )
        if math.isfinite(res_a.fun) and res_a.fun < best_a_val:
            best_a_val = float(res_a.fun)
            best_eta = res_a.x.copy()

    # Stage B joint optimization over diagonally preconditioned (eta, u_chol)
    n_chol = k * (k + 1) // 2
    theta0 = np.concatenate([best_eta, _pack_chol(l_p_fixed)])
    scales = [1.0] * k
    for i in range(k):
        lii = max(abs(float(l_p_fixed[i, i])), 1e-8)
        for j in range(i + 1):
            scales.append(1.0 if i == j else lii)
    scales_arr = np.array(scales, dtype=np.float64)
    z0 = theta0 / scales_arr

    def stage_b_obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        theta = z * scales_arr
        lam, slacks, sigs = _eta_to_lambda(theta[:k], eps)
        try:
            l_p = _unpack_chol(theta[k : k + n_chol], k)
            if np.any(np.abs(theta[k : k + n_chol]) > 40.0):
                return 1e30, np.zeros_like(z)
            nll, gl, glp, _ = _jsz_eval_with_grad(
                lam, l_p, weights, mats_per, y_plus, p_plus,
                y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, True
            )
            g_eta = _chain_lam_to_eta(gl, slacks, sigs)
            g_u = np.empty(n_chol, dtype=np.float64)
            idx = 0
            for i in range(k):
                for j in range(i + 1):
                    g_u[idx] = glp[i, j] * l_p[i, i] if i == j else glp[i, j]
                    idx += 1
            return nll, np.concatenate([g_eta, g_u]) * scales_arr
        except (np.linalg.LinAlgError, ValueError, OverflowError):
            return 1e30, np.zeros_like(z)

    res_b = optimize.minimize(
        stage_b_obj, z0, method="BFGS", jac=True,
        options={"gtol": 1e-8, "maxiter": 500},
    )
    theta_opt = res_b.x * scales_arr

    final_lam, _, _ = _eta_to_lambda(theta_opt[:k], eps)
    final_lp = _unpack_chol(theta_opt[k : k + n_chol], k)
    final_omega_p = 0.5 * (final_lp @ final_lp.T + (final_lp @ final_lp.T).T)
    _, _, _, info = _jsz_eval_with_grad(
        final_lam, final_lp, weights, mats_per, y_plus, p_plus,
        y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, True
    )
    k_inf_q = float(info["k_inf_q"])
    sigma_e = math.sqrt(max(float(info["sigma_e_sq"]), 0.0))
    log_lik_p = float(info["log_lik_p"])
    log_lik_q = float(info["log_lik_q"])
    total_ll = log_lik_p + log_lik_q

    core = _jsz_riccati_core(
        final_lam, final_omega_p, weights, mats_per, n_max, dt, k_inf_q
    )
    b_w = core["b_w"]
    b_w_inv = core["b_w_inv"]
    a_w = core["a_w"]

    k1_q = b_w @ np.diag(final_lam) @ b_w_inv
    k0x_q = np.zeros(k, dtype=np.float64)
    k0x_q[0] = k_inf_q
    k0_q = b_w @ k0x_q + (np.eye(k) - k1_q) @ a_w
    rho_1p = b_w_inv.T @ np.ones(k)
    rho_0p = float(-(rho_1p @ a_w))
    lambda_0p = k0_p - k0_q
    lambda_1p = k1_p - k1_q

    # Full maturity grid Riccati loadings (1..n_max)
    n_grid = np.arange(1, n_max + 1, dtype=np.float64)
    inv_tau = -1.0 / (n_grid * dt)
    a_x_n = core["a_x_all"][1:] * inv_tau
    b_x_n = core["b_x_all"][1:] * inv_tau[:, None]
    b_p_yield = b_x_n @ b_w_inv
    a_p_yield = a_x_n - b_p_yield @ a_w

    # Risk-neutral P-measure Riccati recursion
    a_rf = np.empty(n_max, dtype=np.float64)
    b_rf = np.empty((n_max, k), dtype=np.float64)
    a_prev = 0.0
    b_prev = np.zeros(k, dtype=np.float64)
    k1_p_t = k1_p.T
    for n in range(n_max):
        a_cur = a_prev + float(b_prev @ k0_p) + 0.5 * float(b_prev @ final_omega_p @ b_prev) - rho_0p
        b_cur = k1_p_t @ b_prev - rho_1p
        a_rf[n] = inv_tau[n] * a_cur
        b_rf[n] = inv_tau[n] * b_cur
        a_prev = a_cur
        b_prev = b_cur

    fitted_y = a_p_yield[None, :] + p_all @ b_p_yield.T
    rf_y = a_rf[None, :] + p_all @ b_rf.T
    tp = fitted_y - rf_y
    obs_idx = mats_per - 1
    diff = yields - fitted_y[:, obs_idx]
    yield_rmse = float(np.sqrt(np.mean(diff * diff)))

    n_params = k + k * k + n_chol + k + 2
    aic = 2.0 * n_params - 2.0 * total_ll
    bic = n_params * math.log(t_trans) - 2.0 * total_ll

    out: dict[str, Any] = {
        "model": "jsz",
        "n_obs": t_obs,
        "n_maturities": m,
        "n_factors": k,
        "lambda_q": final_lam.tolist(),
        "k_inf_q": k_inf_q,
        "r_inf_q": k_inf_q / (1.0 - float(final_lam[0])),
        "sigma_e": sigma_e,
        "omega_p": final_omega_p.tolist(),
        "k0_p": k0_p.tolist(),
        "k1_p": k1_p.tolist(),
        "k0_q": k0_q.tolist(),
        "k1_q": k1_q.tolist(),
        "lambda_0p": lambda_0p.tolist(),
        "lambda_1p": lambda_1p.tolist(),
        "rho_0p": rho_0p,
        "rho_1p": rho_1p.tolist(),
        "total_log_lik": total_ll,
        "log_lik_p": log_lik_p,
        "log_lik_q": log_lik_q,
        "aic": aic,
        "bic": bic,
        "yield_rmse": yield_rmse,
        "iterations": int(res_b.nit),
        "status": "Converged" if res_b.success else str(res_b.message),
        "last_max_mat_yield": float(fitted_y[-1, -1]),
        "last_max_mat_rf": float(rf_y[-1, -1]),
        "last_max_mat_tp": float(tp[-1, -1]),
        "a_p_obs": a_p_yield[obs_idx].tolist(),
        "b_p_obs": b_p_yield[obs_idx].tolist(),
        "a_p_rf_obs": a_rf[obs_idx].tolist(),
        "b_p_rf_obs": b_rf[obs_idx].tolist(),
    }

    if compute_se:
        struct_x = np.concatenate([
            final_lam,
            np.array([k_inf_q]),
            final_lp[np.tril_indices(k)],
            np.array([max(sigma_e, 1e-7)]),
        ])
        d_e = float(m - k)

        def full_nll_steps(s: np.ndarray) -> np.ndarray:
            lam_s = s[:k]
            kinf_s = float(s[k])
            lp_s = np.zeros((k, k), dtype=np.float64)
            lp_s[np.tril_indices(k)] = s[k + 1 : k + 1 + n_chol]
            sig_e_s = float(s[k + 1 + n_chol])
            op_s = lp_s @ lp_s.T
            op_s = 0.5 * (op_s + op_s.T)
            c_s = _jsz_riccati_core(lam_s, op_s, weights, mats_per, n_max, dt, kinf_s)
            err = y_plus - (c_s["a_p_obs"][None, :] + p_plus @ c_s["b_p_obs"].T)
            ssr_t = np.sum(err * err, axis=1)
            chol_s = np.linalg.cholesky(op_s)
            log_det = 2.0 * float(np.sum(np.log(np.diag(chol_s))))
            u_solve = np.linalg.solve(chol_s, u_hat.T)
            quad_p_t = np.sum(u_solve * u_solve, axis=0)
            sig2 = sig_e_s * sig_e_s
            const_p = 0.5 * (k * TWO_PI_LN + log_det)
            const_q = 0.5 * d_e * (TWO_PI_LN + math.log(sig2))
            return const_p + 0.5 * quad_p_t + const_q + 0.5 * ssr_t / sig2

        try:
            hess = _central_hessian_steps(full_nll_steps, struct_x)
            h_inv = np.linalg.inv(hess)
            out["standard_errors"] = np.sqrt(np.maximum(np.diag(h_inv), 0.0)).tolist()
        except np.linalg.LinAlgError:
            pass

    return out


def vasicek_bond_pricing(
    kappa_p: float, theta_p: float, sigma: float, lam: float, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form Vasicek (1977) bond pricing matching MATH_SPEC Section 4.1."""
    kq = kappa_p
    kq_theta_q = kappa_p * theta_p - lam * sigma
    sig2 = sigma * sigma
    a = np.empty_like(taus, dtype=np.float64)
    b = np.empty_like(taus, dtype=np.float64)
    for i, tau_v in enumerate(taus):
        tau = float(tau_v)
        x = kq * tau
        if abs(x) < 0.1:
            sum_b = 0.0
            sum_d = 0.0
            sum_c = 0.0
            neg_x_pow = 1.0
            fact_mp1 = 1.0
            pow2_mp1 = 2.0
            for m_idx in range(12):
                fact_mp1 *= m_idx + 1.0
                fact_mp2 = fact_mp1 * (m_idx + 2.0)
                fact_mp3 = fact_mp2 * (m_idx + 3.0)
                sum_b += neg_x_pow / fact_mp1
                sum_d += neg_x_pow / fact_mp2
                sum_c += neg_x_pow * (pow2_mp1 - 1.0) / fact_mp3
                neg_x_pow *= -x
                pow2_mp1 *= 2.0
            b[i] = tau * sum_b
            a[i] = -kq_theta_q * tau * tau * sum_d + sig2 * (tau**3) * sum_c
        else:
            b_val = -math.expm1(-x) / kq
            theta_q = kq_theta_q / kq
            a[i] = (theta_q - 0.5 * sig2 / (kq * kq)) * (b_val - tau) - 0.25 * sig2 * b_val * b_val / kq
            b[i] = b_val
    return a, b


def _central_grad(func: Any, x: np.ndarray, step: float = 1e-6) -> np.ndarray:
    """Central finite-difference gradient matching termstruct-core::optim."""
    n = x.shape[0]
    g = np.empty(n, dtype=np.float64)
    for i in range(n):
        h = step * max(1.0, abs(float(x[i])))
        xp = x.copy()
        xm = x.copy()
        xp[i] += h
        xm[i] -= h
        g[i] = (float(func(xp)) - float(func(xm))) / (2.0 * h)
    return g


def vasicek_kalman_log_lik(
    kappa_p: float,
    theta_p: float,
    sigma: float,
    lam: float,
    sigma_e: float,
    taus: np.ndarray,
    yields: np.ndarray,
    dt: float,
) -> float:
    """Exact O(T*M) zero-cancellation orthogonalized Sherman-Morrison Kalman log-likelihood."""
    t_obs, m = yields.shape
    a, b = vasicek_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
    d = -a / taus
    h = b / taus
    r_var = sigma_e * sigma_e
    inv_r = 1.0 / r_var
    h_rinv_h = float(h @ h) * inv_r
    ln_det_r = m * math.log(r_var)
    const_term = m * TWO_PI_LN + ln_det_r

    # Exact R^{-1}-orthogonal GLS projection removes M-vector work from the time loop
    # without subtraction cancellation: nu^T R^{-1} nu = ssr_perp + h_rinv_h * (r_hat - r_pred)^2.
    y_shift = yields - d
    r_hat_arr = (y_shift @ h) * (inv_r / h_rinv_h)
    e_perp = y_shift - np.outer(r_hat_arr, h)
    ssr_perp_list = (np.einsum("ij,ij->i", e_perp, e_perp) * inv_r).tolist()
    r_hat_list = r_hat_arr.tolist()

    kp_dt = kappa_p * dt
    f_mat = math.exp(-kp_dt)
    f_sq = f_mat * f_mat
    c_state = theta_p * (-math.expm1(-kp_dt))
    stat_var = (sigma * sigma) / (2.0 * kappa_p)
    q_var = stat_var * (-math.expm1(-2.0 * kp_dt))

    log = math.log
    r_filt = theta_p
    p_filt = stat_var
    var_ll = 0.0
    for t in range(t_obs):
        if t == 0:
            r_pred = theta_p
            p_pred = stat_var
        else:
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + q_var
        diff = r_hat_list[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        quad = ssr_perp_list[t] + (h_rinv_h * diff * diff) * inv_alpha
        var_ll += log(alpha) + quad
        r_filt = r_pred + (p_h * inv_alpha) * diff
        p_filt = p_pred * inv_alpha
    return -0.5 * (t_obs * const_term + var_ll)


def vasicek_kalman_nll_steps(
    kappa_p: float,
    theta_p: float,
    sigma: float,
    lam: float,
    sigma_e: float,
    taus: np.ndarray,
    yields: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Per-observation Vasicek negative log-likelihood vector for cancellation-free Hessian."""
    t_obs, m = yields.shape
    a, b = vasicek_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
    d = -a / taus
    h = b / taus
    r_var = sigma_e * sigma_e
    inv_r = 1.0 / r_var
    h_rinv_h = float(h @ h) * inv_r
    const_term = m * TWO_PI_LN + m * math.log(r_var)

    y_shift = yields - d
    r_hat_arr = (y_shift @ h) * (inv_r / h_rinv_h)
    e_perp = y_shift - np.outer(r_hat_arr, h)
    ssr_perp_list = (np.einsum("ij,ij->i", e_perp, e_perp) * inv_r).tolist()
    r_hat_list = r_hat_arr.tolist()

    kp_dt = kappa_p * dt
    f_mat = math.exp(-kp_dt)
    f_sq = f_mat * f_mat
    c_state = theta_p * (-math.expm1(-kp_dt))
    stat_var = (sigma * sigma) / (2.0 * kappa_p)
    q_var = stat_var * (-math.expm1(-2.0 * kp_dt))

    log = math.log
    r_filt = theta_p
    p_filt = stat_var
    out = np.empty(t_obs, dtype=np.float64)
    for t in range(t_obs):
        if t == 0:
            r_pred = theta_p
            p_pred = stat_var
        else:
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + q_var
        diff = r_hat_list[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        quad = ssr_perp_list[t] + (h_rinv_h * diff * diff) * inv_alpha
        out[t] = 0.5 * (const_term + log(alpha) + quad)
        r_filt = r_pred + (p_h * inv_alpha) * diff
        p_filt = p_pred * inv_alpha
    return out


def fit_vasicek(
    mats_yr: np.ndarray, yields: np.ndarray, dt: float = DT_MONTHLY, compute_se: bool = True
) -> dict[str, Any]:
    t_obs, m = yields.shape
    y0_mean = float(np.mean(yields[:, 0]))
    dy0 = np.diff(yields[:, 0])
    est_sigma = float(np.clip(math.sqrt(float(np.mean(dy0 * dy0)) / dt), 0.003, 0.15))

    starts = [
        (0.15, y0_mean, est_sigma, -0.15),
        (0.45, y0_mean, est_sigma * 1.2, -0.30),
        (0.05, y0_mean, est_sigma * 0.8, -0.05),
    ]

    def _safe_exp(v: float) -> float:
        return math.exp(min(max(v, -30.0), 30.0))

    def obj(u: np.ndarray) -> float:
        kp = _safe_exp(float(u[0]))
        th = float(u[1])
        sig = _safe_exp(float(u[2]))
        lam = float(u[3])
        se = _safe_exp(float(u[4]))
        try:
            ll = vasicek_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
            return -ll if math.isfinite(ll) else 1e30
        except (np.linalg.LinAlgError, ValueError, OverflowError):
            return 1e30

    def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        return obj(u), _central_grad(obj, u, 1e-6)

    best_res = None
    for kp, th, sig, lam in starts:
        u0 = np.array([math.log(kp), th, math.log(sig), lam, math.log(0.003)], dtype=np.float64)
        res = optimize.minimize(
            obj_and_grad, u0, method="BFGS", jac=True, options={"gtol": 1e-8, "maxiter": 500}
        )
        if best_res is None or (math.isfinite(res.fun) and res.fun < best_res.fun):
            best_res = res

    assert best_res is not None
    kp = _safe_exp(float(best_res.x[0]))
    th = float(best_res.x[1])
    sig = _safe_exp(float(best_res.x[2]))
    lam = float(best_res.x[3])
    se = _safe_exp(float(best_res.x[4]))
    log_lik = vasicek_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
    bond_a, bond_b = vasicek_bond_pricing(kp, th, sig, lam, mats_yr)

    # RTS smoothed path for RMSE
    d = -bond_a / mats_yr
    h = bond_b / mats_yr
    r_var = se * se
    w = h / r_var
    h_rinv_h = float(h @ w)
    kp_dt = kp * dt
    f_mat = math.exp(-kp_dt)
    c_state = th * (-math.expm1(-kp_dt))
    stat_var = (sig * sig) / (2.0 * kp)
    q_var = stat_var * (-math.expm1(-2.0 * kp_dt))
    pred_r = np.empty(t_obs, dtype=np.float64)
    pred_p = np.empty(t_obs, dtype=np.float64)
    filt_r = np.empty(t_obs, dtype=np.float64)
    filt_p = np.empty(t_obs, dtype=np.float64)
    for t in range(t_obs):
        rp = th if t == 0 else c_state + f_mat * filt_r[t - 1]
        pp = stat_var if t == 0 else f_mat * f_mat * filt_p[t - 1] + q_var
        pred_r[t], pred_p[t] = rp, pp
        nu = yields[t] - d - h * rp
        alpha = 1.0 + pp * h_rinv_h
        g = pp / alpha
        filt_r[t] = rp + g * float(w @ nu)
        filt_p[t] = g
    smooth_r = filt_r.copy()
    for t in range(t_obs - 2, -1, -1):
        j_gain = (f_mat * filt_p[t]) / pred_p[t + 1] if pred_p[t + 1] > 1e-30 else 0.0
        smooth_r[t] = filt_r[t] + j_gain * (smooth_r[t + 1] - pred_r[t + 1])

    fitted_y = d[None, :] + smooth_r[:, None] * h[None, :]
    yield_rmse = float(np.sqrt(np.mean((yields - fitted_y) ** 2)))
    n_params = 5
    out: dict[str, Any] = {
        "model": "vasicek",
        "n_obs": t_obs,
        "n_maturities": m,
        "kappa_p": kp,
        "theta_p": th,
        "sigma": sig,
        "lambda": lam,
        "measurement_error_std": [se] * m,
        "log_lik": log_lik,
        "aic": 2.0 * n_params - 2.0 * log_lik,
        "bic": n_params * math.log(t_obs) - 2.0 * log_lik,
        "yield_rmse": yield_rmse,
        "iterations": int(best_res.nit),
        "status": "Converged" if best_res.success else str(best_res.message),
        "bond_a": bond_a.tolist(),
        "bond_b": bond_b.tolist(),
    }
    if compute_se:
        sx = np.array([kp, th, sig, lam, se], dtype=np.float64)
        try:
            hess = _central_hessian_steps(
                lambda s: vasicek_kalman_nll_steps(
                    float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4]),
                    mats_yr, yields, dt
                ),
                sx,
            )
            h_inv = np.linalg.inv(hess)
            out["standard_errors"] = np.sqrt(np.maximum(np.diag(h_inv), 0.0)).tolist()
        except np.linalg.LinAlgError:
            pass
    return out


def cir_bond_pricing(
    kappa_p: float, theta_p: float, sigma: float, lam: float, taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact overflow-free & cancellation-free CIR (1985) bond pricing matching MATH_SPEC Section 4.2."""
    kq = kappa_p + lam
    sig2 = sigma * sigma
    gamma = math.sqrt(kq * kq + 2.0 * sig2)
    feller_exp = (2.0 * kappa_p * theta_p) / sig2

    # Rationalized identity (gamma + kq) * (gamma - kq) = 2 * sigma^2
    if kq >= 0.0:
        g_plus_kq = gamma + kq
        g_minus_kq = (2.0 * sig2) / g_plus_kq
    else:
        g_minus_kq = gamma - kq
        g_plus_kq = (2.0 * sig2) / g_minus_kq

    def _eval_b(s: float) -> float:
        gs = gamma * s
        return (-2.0 * math.expm1(-gs)) / (g_plus_kq + g_minus_kq * math.exp(-gs))

    a = np.empty_like(taus, dtype=np.float64)
    b = np.empty_like(taus, dtype=np.float64)
    for i, tau_v in enumerate(taus):
        tau = float(tau_v)
        g_tau = gamma * tau
        b[i] = _eval_b(tau)
        if g_tau < 0.05:
            half_tau = 0.5 * tau
            quad = 0.0
            for xi, wi in zip(_GL5_X, _GL5_W):
                quad += float(wi) * _eval_b(half_tau * (1.0 + float(xi)))
            a[i] = -kappa_p * theta_p * half_tau * quad
        else:
            denom = g_plus_kq + g_minus_kq * math.exp(-g_tau)
            a[i] = feller_exp * (-0.5 * g_minus_kq * tau - math.log(denom / (2.0 * gamma)))
    return a, b


def cir_kalman_log_lik(
    kappa_p: float,
    theta_p: float,
    sigma: float,
    lam: float,
    sigma_e: float,
    taus: np.ndarray,
    yields: np.ndarray,
    dt: float,
    state_floor: float = 1e-8,
) -> tuple[float, int]:
    """Duan-Simonato (1999) zero-cancellation orthogonalized QML Kalman log-likelihood."""
    t_obs, m = yields.shape
    a, b = cir_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
    d = -a / taus
    h = b / taus
    r_var = sigma_e * sigma_e
    inv_r = 1.0 / r_var
    h_rinv_h = float(h @ h) * inv_r
    ln_det_r = m * math.log(r_var)
    const_term = m * TWO_PI_LN + ln_det_r

    y_shift = yields - d
    r_hat_arr = (y_shift @ h) * (inv_r / h_rinv_h)
    e_perp = y_shift - np.outer(r_hat_arr, h)
    ssr_perp_list = (np.einsum("ij,ij->i", e_perp, e_perp) * inv_r).tolist()
    r_hat_list = r_hat_arr.tolist()

    kp_dt = kappa_p * dt
    f_mat = math.exp(-kp_dt)
    f_sq = f_mat * f_mat
    one_minus_f = -math.expm1(-kp_dt)
    c_state = theta_p * one_minus_f
    sig2 = sigma * sigma
    q0 = theta_p * (sig2 / (2.0 * kappa_p)) * one_minus_f * one_minus_f
    q1 = (sig2 / kappa_p) * f_mat * one_minus_f
    stat_var = (theta_p * sig2) / (2.0 * kappa_p)

    log = math.log
    r_filt = theta_p
    p_filt = stat_var
    var_ll = 0.0
    trunc_count = 0
    for t in range(t_obs):
        if t == 0:
            r_pred = theta_p
            p_pred = stat_var
        else:
            r_prev = max(state_floor, r_filt)
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + (q0 + q1 * r_prev)
        diff = r_hat_list[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        quad = ssr_perp_list[t] + (h_rinv_h * diff * diff) * inv_alpha
        var_ll += log(alpha) + quad
        r_filt = r_pred + (p_h * inv_alpha) * diff
        if r_filt < state_floor:
            r_filt = state_floor
            trunc_count += 1
        p_filt = p_pred * inv_alpha
    return -0.5 * (t_obs * const_term + var_ll), trunc_count


def cir_kalman_nll_steps(
    kappa_p: float,
    theta_p: float,
    sigma: float,
    lam: float,
    sigma_e: float,
    taus: np.ndarray,
    yields: np.ndarray,
    dt: float,
    state_floor: float = 1e-8,
) -> np.ndarray:
    """Per-observation CIR negative QML log-likelihood vector for cancellation-free Hessian."""
    t_obs, m = yields.shape
    a, b = cir_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
    d = -a / taus
    h = b / taus
    r_var = sigma_e * sigma_e
    inv_r = 1.0 / r_var
    h_rinv_h = float(h @ h) * inv_r
    const_term = m * TWO_PI_LN + m * math.log(r_var)

    y_shift = yields - d
    r_hat_arr = (y_shift @ h) * (inv_r / h_rinv_h)
    e_perp = y_shift - np.outer(r_hat_arr, h)
    ssr_perp_list = (np.einsum("ij,ij->i", e_perp, e_perp) * inv_r).tolist()
    r_hat_list = r_hat_arr.tolist()

    kp_dt = kappa_p * dt
    f_mat = math.exp(-kp_dt)
    f_sq = f_mat * f_mat
    one_minus_f = -math.expm1(-kp_dt)
    c_state = theta_p * one_minus_f
    sig2 = sigma * sigma
    q0 = theta_p * (sig2 / (2.0 * kappa_p)) * one_minus_f * one_minus_f
    q1 = (sig2 / kappa_p) * f_mat * one_minus_f
    stat_var = (theta_p * sig2) / (2.0 * kappa_p)

    log = math.log
    r_filt = theta_p
    p_filt = stat_var
    out = np.empty(t_obs, dtype=np.float64)
    for t in range(t_obs):
        if t == 0:
            r_pred = theta_p
            p_pred = stat_var
        else:
            r_prev = max(state_floor, r_filt)
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + (q0 + q1 * r_prev)
        diff = r_hat_list[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        quad = ssr_perp_list[t] + (h_rinv_h * diff * diff) * inv_alpha
        out[t] = 0.5 * (const_term + log(alpha) + quad)
        r_filt = max(r_pred + (p_h * inv_alpha) * diff, state_floor)
        p_filt = p_pred * inv_alpha
    return out


def fit_cir(
    mats_yr: np.ndarray, yields: np.ndarray, dt: float = DT_MONTHLY, compute_se: bool = True
) -> dict[str, Any]:
    t_obs, m = yields.shape
    theta0 = float(np.clip(np.mean(np.maximum(yields[:, 0], 1e-4)), 0.005, 0.25))
    starts = [
        (0.20, theta0, 0.08, -0.05),
        (0.50, theta0, 0.12, -0.10),
        (0.08, theta0, 0.05, -0.02),
    ]

    def _safe_exp(v: float) -> float:
        return math.exp(min(max(v, -30.0), 30.0))

    def obj(u: np.ndarray) -> float:
        kp = _safe_exp(float(u[0]))
        th = _safe_exp(float(u[1]))
        sig = _safe_exp(float(u[2]))
        lam = float(u[3])
        se = _safe_exp(float(u[4]))
        try:
            ll, _ = cir_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
            return -ll if math.isfinite(ll) else 1e30
        except (np.linalg.LinAlgError, ValueError, OverflowError):
            return 1e30

    def obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
        return obj(u), _central_grad(obj, u, 1e-6)

    best_res = None
    for kp, th, sig, lam in starts:
        u0 = np.array(
            [math.log(kp), math.log(th), math.log(sig), lam, math.log(0.003)],
            dtype=np.float64,
        )
        res = optimize.minimize(
            obj_and_grad, u0, method="BFGS", jac=True, options={"gtol": 1e-8, "maxiter": 500}
        )
        if best_res is None or (math.isfinite(res.fun) and res.fun < best_res.fun):
            best_res = res

    assert best_res is not None
    kp = _safe_exp(float(best_res.x[0]))
    th = _safe_exp(float(best_res.x[1]))
    sig = _safe_exp(float(best_res.x[2]))
    lam = float(best_res.x[3])
    se = _safe_exp(float(best_res.x[4]))
    log_lik, trunc_count = cir_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
    bond_a, bond_b = cir_bond_pricing(kp, th, sig, lam, mats_yr)

    # RTS smoothed path for RMSE
    state_floor = 1e-8
    d = -bond_a / mats_yr
    h = bond_b / mats_yr
    r_var = se * se
    w = h / r_var
    h_rinv_h = float(h @ w)
    kp_dt = kp * dt
    f_mat = math.exp(-kp_dt)
    one_minus_f = -math.expm1(-kp_dt)
    c_state = th * one_minus_f
    sig2 = sig * sig
    q0 = th * (sig2 / (2.0 * kp)) * one_minus_f * one_minus_f
    q1 = (sig2 / kp) * f_mat * one_minus_f
    stat_var = (th * sig2) / (2.0 * kp)
    pred_r = np.empty(t_obs, dtype=np.float64)
    pred_p = np.empty(t_obs, dtype=np.float64)
    filt_r = np.empty(t_obs, dtype=np.float64)
    filt_p = np.empty(t_obs, dtype=np.float64)
    for t in range(t_obs):
        if t == 0:
            rp, pp = th, stat_var
        else:
            r_prev = max(filt_r[t - 1], state_floor)
            rp = c_state + f_mat * filt_r[t - 1]
            pp = f_mat * f_mat * filt_p[t - 1] + (q0 + q1 * r_prev)
        pred_r[t], pred_p[t] = rp, pp
        nu = yields[t] - d - h * rp
        alpha = 1.0 + pp * h_rinv_h
        g = pp / alpha
        filt_r[t] = max(rp + g * float(w @ nu), state_floor)
        filt_p[t] = g
    smooth_r = filt_r.copy()
    for t in range(t_obs - 2, -1, -1):
        j_gain = (f_mat * filt_p[t]) / pred_p[t + 1] if pred_p[t + 1] > 1e-30 else 0.0
        smooth_r[t] = max(filt_r[t] + j_gain * (smooth_r[t + 1] - pred_r[t + 1]), state_floor)

    fitted_y = d[None, :] + smooth_r[:, None] * h[None, :]
    yield_rmse = float(np.sqrt(np.mean((yields - fitted_y) ** 2)))
    n_params = 5
    out: dict[str, Any] = {
        "model": "cir",
        "n_obs": t_obs,
        "n_maturities": m,
        "kappa_p": kp,
        "theta_p": th,
        "sigma": sig,
        "lambda": lam,
        "feller_ratio": (2.0 * kp * th) / (sig * sig),
        "measurement_error_std": [se] * m,
        "log_lik": log_lik,
        "aic": 2.0 * n_params - 2.0 * log_lik,
        "bic": n_params * math.log(t_obs) - 2.0 * log_lik,
        "yield_rmse": yield_rmse,
        "truncation_count": int(trunc_count),
        "iterations": int(best_res.nit),
        "status": "Converged" if best_res.success else str(best_res.message),
        "bond_a": bond_a.tolist(),
        "bond_b": bond_b.tolist(),
    }
    if compute_se:
        sx = np.array([kp, th, sig, lam, se], dtype=np.float64)
        try:
            hess = _central_hessian_steps(
                lambda s: cir_kalman_nll_steps(
                    float(s[0]), float(s[1]), float(s[2]), float(s[3]), float(s[4]),
                    mats_yr, yields, dt
                ),
                sx,
            )
            h_inv = np.linalg.inv(hess)
            out["standard_errors"] = np.sqrt(np.maximum(np.diag(h_inv), 0.0)).tolist()
        except np.linalg.LinAlgError:
            pass
    return out


def run_suite(path: Path, runs: int, compute_se: bool = True) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    dates, mats_yr, mats_per, yields = load_wide_csv(path)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    per_model_ms: dict[str, list[float]] = {
        "acm": [],
        "jsz": [],
        "vasicek": [],
        "cir": [],
    }
    total_ms_runs: list[float] = []
    last_outputs: dict[str, Any] = {}

    for _ in range(runs):
        t_all0 = time.perf_counter()

        t0 = time.perf_counter()
        acm_out = fit_acm(dates, mats_yr, mats_per, yields)
        per_model_ms["acm"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        jsz_out = fit_jsz(mats_per, yields, compute_se=compute_se)
        per_model_ms["jsz"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        vas_out = fit_vasicek(mats_yr, yields, compute_se=compute_se)
        per_model_ms["vasicek"].append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        cir_out = fit_cir(mats_yr, yields, compute_se=compute_se)
        per_model_ms["cir"].append((time.perf_counter() - t0) * 1000.0)

        total_ms_runs.append((time.perf_counter() - t_all0) * 1000.0)
        last_outputs = {
            "acm": acm_out,
            "jsz": jsz_out,
            "vasicek": vas_out,
            "cir": cir_out,
        }

    return {
        "input": str(path),
        "n_obs": int(yields.shape[0]),
        "n_maturities": int(yields.shape[1]),
        "maturities_years": mats_yr.tolist(),
        "runs": runs,
        "load_ms": load_ms,
        "per_model_median_ms": {
            k: float(np.median(v)) for k, v in per_model_ms.items()
        },
        "total_runs_ms": total_ms_runs,
        "median_ms": float(np.median(total_ms_runs)),
        "min_ms": float(np.min(total_ms_runs)),
        "max_ms": float(np.max(total_ms_runs)),
        "peak_rss_mb": peak_rss_mb(),
        "estimates": last_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent Python oracle for termstruct-rs")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--scale-runs", type=int, default=3)
    parser.add_argument("--no-se", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = args.data_dir or (repo_root / "benchmarks" / "data")
    out_path = args.output or (repo_root / "benchmarks" / "python_results.json")

    parity_csv = data_dir / "parity.csv"
    scale_csv = data_dir / "scale.csv"

    parity_suite = run_suite(parity_csv, runs=1, compute_se=not args.no_se)
    scale_suite = run_suite(scale_csv, runs=args.scale_runs, compute_se=not args.no_se)

    results = {
        "engine": "python",
        "numpy_version": np.__version__,
        "scipy_version": __import__("scipy").__version__,
        "pandas_version": pd.__version__,
        "compute_se": not args.no_se,
        "scale_ms_median": float(scale_suite["median_ms"]),
        "parity": parity_suite,
        "scale": scale_suite,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    brief = {
        "output": str(out_path),
        "parity_median_ms": results["parity"]["median_ms"],
        "parity_per_model_ms": results["parity"]["per_model_median_ms"],
        "scale_median_ms": results["scale"]["median_ms"],
        "scale_per_model_ms": results["scale"]["per_model_median_ms"],
        "peak_rss_mb": results["scale"]["peak_rss_mb"],
    }
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
