*! bench_stata.do — Independent StataNow 19.5 SE reference oracle & benchmark for termstruct-rs.
*!
*! Uses ONLY built-in Stata commands (import delimited, regress, pca, timer, file)
*! and compiled Mata (zero external SSC packages).
*!
*! Implements the exact mathematical specification in docs/MATH_SPEC.md and
*! benchmarks/bench_python.py:
*!   1. Adrian-Crump-Moench (2013, JFE) 3-step linear regression ATSM (K=5) with
*!      SVD-based PCA, natural cubic spline interpolation, affine loadings (1..120m),
*!      5-block analytical asymptotic covariance (Theorem 1 & Appendix A), Wald tests,
*!      and Stata built-in `regress` / `pca` cross-verification.
*!   2. Joslin-Singleton-Zhu (2011, RFS) canonical 3-factor Gaussian ATSM MLE via
*!      two-stage Strong-Wolfe BFGS with exact Riccati recursions, analytical
*!      forward-mode gradients, and observed Fisher Hessian standard errors.
*!   3. Vasicek (1977, JFE) exact closed-form bond pricing + orthogonalized
*!      Sherman-Morrison Kalman filter & RTS smoother MLE via 3-start BFGS.
*!   4. Cox-Ingersoll-Ross (1985, Econometrica) overflow-free bond pricing +
*!      Duan-Simonato (1999) QML Kalman filter & RTS smoother MLE via 3-start BFGS.
*!
*! Outputs clean valid JSON to benchmarks/stata_results.json matching the exact
*! metric keys in benchmarks/python_results.json.

clear all
set more off
set seed 42
set type double
timer clear

* ---------------------------------------------------------------------------
* 1. Mata Numerical & Term-Structure Reference Library
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

struct PanelData {
    string colvector dates
    real rowvector mats_yr
    real rowvector mats_per
    real matrix yields
    real scalar t_obs
    real scalar m
    real scalar dt
}

struct PcaOut {
    real rowvector mean_yields
    real colvector eigenvalues
    real matrix weights
    real matrix factors
    real matrix portfolios
}

struct AcmOut {
    real scalar n_obs
    real scalar n_maturities
    real scalar n_factors
    real scalar max_maturity_periods
    real colvector mu
    real matrix phi
    real matrix sigma
    real scalar spectral_radius
    real scalar delta_0
    real colvector delta_1
    real scalar short_rate_variance
    real rowvector return_maturities_periods
    real colvector intercept_a
    real matrix beta
    real matrix slope_c
    real scalar sigma_sq
    real colvector step2_r_squared
    real colvector lambda_0
    real matrix lambda_1
    real colvector mu_q
    real matrix phi_q
    real colvector se_lambda_0
    real matrix se_lambda_1
    real colvector z_lambda_0
    real colvector p_lambda_0
    real matrix cov_lambda
    real scalar wald_joint
    real scalar wald_joint_p
    real scalar wald_lambda_0
    real scalar wald_lambda_0_p
    real scalar wald_lambda_1
    real scalar wald_lambda_1_p
    real scalar yield_rmse
    string scalar first_date
    string scalar last_date
    real scalar last_max_mat_yield
    real scalar last_max_mat_rf
    real scalar last_max_mat_tp
    real colvector a_n
    real matrix b_n
    real colvector a_n_rf
    real matrix b_n_rf
    real colvector a_n_eh
    real rowvector obs_last_fitted_yields
    real rowvector obs_last_risk_neutral_yields
    real rowvector obs_first_term_premia
    real rowvector obs_last_term_premia
    /* Intermediate arrays for built-in Stata `regress` / `pca` cross-check */
    real matrix x_factors
    real colvector short_rates
    real matrix rx
    real matrix v_hat_t
    real colvector a_tilde
}

struct JszRiccati {
    real matrix b_x_all
    real colvector a_x_all
    real matrix b_x_obs
    real matrix b_w
    real matrix b_w_inv
    real colvector a_w
    real matrix b_p_obs
    real colvector a_p_obs
    real matrix omega_x
    real colvector g1
    real colvector g0
    real scalar k_inf_q
    real scalar ok
}

struct JszCtx {
    real scalar k
    real scalar m
    real scalar t_trans
    real scalar d_e
    real scalar n_max
    real scalar dt
    real scalar eps_gap
    real rowvector obs_mats
    real matrix weights
    real matrix y_plus
    real matrix p_plus
    real rowvector y_bar_plus
    real rowvector p_bar_plus
    real matrix s_p_hat
    real matrix u_hat
    real matrix l_p_fixed
    real scalar include_p_lik
    real colvector scales_arr
    /* Output diagnostics populated on evaluation */
    real scalar last_log_lik_p
    real scalar last_log_lik_q
    real scalar last_sigma_e_sq
    real scalar last_k_inf_q
}

struct JszOut {
    real scalar n_obs
    real scalar n_maturities
    real scalar n_factors
    real colvector lambda_q
    real scalar k_inf_q
    real scalar r_inf_q
    real scalar sigma_e
    real matrix omega_p
    real colvector k0_p
    real matrix k1_p
    real colvector k0_q
    real matrix k1_q
    real colvector lambda_0p
    real matrix lambda_1p
    real scalar rho_0p
    real colvector rho_1p
    real scalar total_log_lik
    real scalar log_lik_p
    real scalar log_lik_q
    real scalar aic
    real scalar bic
    real scalar yield_rmse
    real scalar iterations
    string scalar status
    real scalar last_max_mat_yield
    real scalar last_max_mat_rf
    real scalar last_max_mat_tp
    real colvector a_p_obs
    real matrix b_p_obs
    real colvector a_p_rf_obs
    real matrix b_p_rf_obs
    real colvector standard_errors
    real scalar has_se
}

struct ShortRateCtx {
    real rowvector taus
    real matrix yields
    real scalar dt
    real scalar state_floor
    real scalar is_cir
    real scalar last_trunc
}

struct VasicekOut {
    real scalar n_obs
    real scalar n_maturities
    real scalar kappa_p
    real scalar theta_p
    real scalar sigma
    real scalar lambda
    real rowvector measurement_error_std
    real scalar log_lik
    real scalar aic
    real scalar bic
    real scalar yield_rmse
    real scalar iterations
    string scalar status
    real rowvector bond_a
    real rowvector bond_b
    real colvector standard_errors
    real scalar has_se
}

struct CirOut {
    real scalar n_obs
    real scalar n_maturities
    real scalar kappa_p
    real scalar theta_p
    real scalar sigma
    real scalar lambda
    real scalar feller_ratio
    real rowvector measurement_error_std
    real scalar log_lik
    real scalar aic
    real scalar bic
    real scalar yield_rmse
    real scalar truncation_count
    real scalar iterations
    string scalar status
    real rowvector bond_a
    real rowvector bond_b
    real colvector standard_errors
    real scalar has_se
}

struct BfgsOut {
    real colvector x
    real scalar value
    real colvector gradient
    real scalar iterations
    real scalar converged
    string scalar status
}

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

/* -------------------------------------------------------------------------
 * JSON Buffer Helpers
 * ------------------------------------------------------------------------- */
void ts_jb_init(struct JsonBuf scalar jb)
{
    jb.cap = 1024
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
}

void ts_jb_add(struct JsonBuf scalar jb, string scalar line)
{
    string colvector grown
    if (jb.n >= jb.cap) {
        grown = J(jb.cap * 2, 1, "")
        grown[1::jb.cap] = jb.lines
        jb.lines = grown
        jb.cap = jb.cap * 2
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar ts_json_num(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(sprintf("%27.17e", x)))
}

string scalar ts_json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(sprintf("%22.0f", round(x))))
}

string scalar ts_json_str(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    return(`"""' + out + `"""')
}

void ts_jb_write_vec(struct JsonBuf scalar jb, string scalar indent, string scalar key, real rowvector v, string scalar comma)
{
    real scalar n, i, chunk, j, lim
    string scalar line, prefix
    n = cols(v)
    prefix = indent + ts_json_str(key) + ": ["
    if (n == 0) {
        ts_jb_add(jb, prefix + "]" + comma)
        return
    }
    if (n <= 10) {
        line = prefix
        for (i = 1; i <= n; i++) {
            line = line + ts_json_num(v[i]) + (i < n ? ", " : "")
        }
        ts_jb_add(jb, line + "]" + comma)
        return
    }
    ts_jb_add(jb, prefix)
    chunk = 8
    for (i = 1; i <= n; i = i + chunk) {
        lim = min((i + chunk - 1, n))
        line = indent + "  "
        for (j = i; j <= lim; j++) {
            line = line + ts_json_num(v[j]) + (j < n ? ", " : "")
        }
        ts_jb_add(jb, line)
    }
    ts_jb_add(jb, indent + "]" + comma)
}

void ts_jb_write_int_vec(struct JsonBuf scalar jb, string scalar indent, string scalar key, real rowvector v, string scalar comma)
{
    real scalar n, i
    string scalar line
    n = cols(v)
    line = indent + ts_json_str(key) + ": ["
    for (i = 1; i <= n; i++) {
        line = line + ts_json_int(v[i]) + (i < n ? ", " : "")
    }
    ts_jb_add(jb, line + "]" + comma)
}

void ts_jb_write_mat(struct JsonBuf scalar jb, string scalar indent, string scalar key, real matrix M, string scalar comma)
{
    real scalar r, c, i, j, k, lim, chunk
    string scalar line, r_tail
    r = rows(M)
    c = cols(M)
    ts_jb_add(jb, indent + ts_json_str(key) + ": [")
    for (i = 1; i <= r; i++) {
        r_tail = (i < r ? "," : "")
        if (c <= 10) {
            line = indent + "  ["
            for (j = 1; j <= c; j++) {
                line = line + ts_json_num(M[i, j]) + (j < c ? ", " : "")
            }
            ts_jb_add(jb, line + "]" + r_tail)
        }
        else {
            ts_jb_add(jb, indent + "  [")
            chunk = 8
            for (j = 1; j <= c; j = j + chunk) {
                lim = min((j + chunk - 1, c))
                line = indent + "    "
                for (k = j; k <= lim; k++) {
                    line = line + ts_json_num(M[i, k]) + (k < c ? ", " : "")
                }
                ts_jb_add(jb, line)
            }
            ts_jb_add(jb, indent + "  ]" + r_tail)
        }
    }
    ts_jb_add(jb, indent + "]" + comma)
}

/* -------------------------------------------------------------------------
 * Panel Parsing & PCA (SVD with Deterministic Sign Normalization)
 * ------------------------------------------------------------------------- */
real scalar ts_parse_maturity_years(string scalar raw_col)
{
    string scalar tok
    real scalar nlen
    tok = strupper(strtrim(raw_col))
    nlen = strlen(tok)
    if (nlen > 4 && substr(tok, nlen - 3, 4) == "_PCT") {
        tok = substr(tok, 1, nlen - 4)
        nlen = strlen(tok)
    }
    if (nlen >= 2 && substr(tok, nlen, 1) == "Y") {
        return(strtoreal(substr(tok, 1, nlen - 1)))
    }
    if (nlen >= 2 && substr(tok, nlen, 1) == "M") {
        return(strtoreal(substr(tok, 1, nlen - 1)) / 12.0)
    }
    if (nlen >= 2 && substr(tok, 1, 1) == "M") {
        tok = substr(tok, 2, nlen - 1)
        if (substr(tok, 1, 1) == "_") tok = substr(tok, 2, strlen(tok) - 1)
        return(strtoreal(tok) / 12.0)
    }
    return(strtoreal(tok))
}

struct PanelData scalar ts_load_panel_from_stata(string scalar date_var, string rowvector yvars, string rowvector ylabels)
{
    struct PanelData scalar p
    real scalar m, j, all_pct
    real rowvector raw_mats
    real colvector ord
    real matrix raw_y
    string scalar tok

    m = cols(yvars)
    raw_mats = J(1, m, .)
    all_pct = 1
    for (j = 1; j <= m; j++) {
        raw_mats[j] = ts_parse_maturity_years(ylabels[j])
        tok = strupper(strtrim(ylabels[j]))
        if (strlen(tok) <= 4 || substr(tok, strlen(tok) - 3, 4) != "_PCT") {
            all_pct = 0
        }
    }
    ord = order(raw_mats', 1)
    p.dt = 1.0 / 12.0
    p.mats_yr = raw_mats[ord]
    p.mats_per = round(p.mats_yr :/ p.dt)
    p.dates = st_sdata(., date_var)
    raw_y = st_data(., yvars)
    p.yields = raw_y[., ord]
    if (all_pct) {
        p.yields = p.yields :* 0.01
    }
    p.t_obs = rows(p.yields)
    p.m = m
    return(p)
}

real scalar ts_eigenvector_sign(real colvector q, real scalar k_idx)
{
    real scalar eps, m, s, d, c, best_idx, best_val, i, av
    eps = 1e-12
    m = rows(q)
    if (k_idx == 1) {
        s = quadsum(q)
        if (abs(s) > eps) return(s < 0.0 ? -1.0 : 1.0)
    }
    else if (k_idx == 2 && m >= 2) {
        d = q[m] - q[1]
        if (abs(d) > eps) return(d < 0.0 ? -1.0 : 1.0)
    }
    else if (k_idx == 3 && m >= 3) {
        /* Exact match to 0-indexed Python/Rust q[m // 2] -> 1-indexed floor(m / 2) + 1 */
        c = q[1] + q[m] - 2.0 * q[floor(m / 2) + 1]
        if (abs(c) > eps) return(c < 0.0 ? -1.0 : 1.0)
    }
    best_idx = 1
    best_val = abs(q[1])
    for (i = 2; i <= m; i++) {
        av = abs(q[i])
        if (av > best_val) {
            best_val = av
            best_idx = i
        }
    }
    return(q[best_idx] < 0.0 ? -1.0 : 1.0)
}

struct PcaOut scalar ts_extract_pca(real matrix yields, real scalar n_factors)
{
    struct PcaOut scalar out
    real scalar t_obs, m, f
    real matrix y_tilde, U, Vt, evecs, cov
    real colvector s, evals, q
    real rowvector evals_row
    real colvector ord

    t_obs = rows(yields)
    m = cols(yields)
    out.mean_yields = mean(yields)
    y_tilde = yields :- out.mean_yields

    if (t_obs >= m) {
        U = .
        s = .
        Vt = .
        svd(y_tilde, U, s, Vt)
        evals = (s :* s) :/ (t_obs - 1.0)
        evecs = Vt'
        ord = order(-evals, 1)
        evals = evals[ord]
        evecs = evecs[., ord]
    }
    else {
        cov = (y_tilde' * y_tilde) :/ (t_obs - 1.0)
        cov = 0.5 * (cov + cov')
        evecs = .
        evals_row = .
        symeigensystem(cov, evecs, evals_row)
        evals = evals_row'
        ord = order(-evals, 1)
        evals = evals[ord]
        evecs = evecs[., ord]
    }

    out.eigenvalues = evals
    out.weights = J(n_factors, m, 0.0)
    for (f = 1; f <= n_factors; f++) {
        q = evecs[., f]
        out.weights[f, .] = (ts_eigenvector_sign(q, f) * q)'
    }
    out.factors = y_tilde * out.weights'
    out.portfolios = yields * out.weights'
    return(out)
}

/* -------------------------------------------------------------------------
 * Natural Cubic Spline with Linear Boundary Extrapolation
 * ------------------------------------------------------------------------- */
real matrix ts_natural_cubic_spline_batch(real rowvector xs, real matrix ys, real rowvector xq_vec)
{
    real scalar t_obs, n, k, i, q_idx, nq, xq, pos, hi, a_w, b_w, h0, hn
    real rowvector h
    real matrix m2, a_mat, rhs, out
    real colvector slope_left, slope_right

    t_obs = rows(ys)
    n = cols(ys)
    m2 = J(t_obs, n, 0.0)
    if (n >= 3) {
        h = xs[2::n] - xs[1::(n - 1)]
        k = n - 2
        a_mat = J(k, k, 0.0)
        rhs = J(k, t_obs, 0.0)
        for (i = 1; i <= k; i++) {
            if (i > 1) a_mat[i, i - 1] = h[i]
            a_mat[i, i] = 2.0 * (h[i] + h[i + 1])
            if (i < k) a_mat[i, i + 1] = h[i + 1]
            rhs[i, .] = 6.0 * ((ys[., i + 2] - ys[., i + 1]) :/ h[i + 1] - (ys[., i + 1] - ys[., i]) :/ h[i])'
        }
        m2[., 2::(n - 1)] = lusolve(a_mat, rhs)'
    }

    nq = cols(xq_vec)
    out = J(t_obs, nq, 0.0)
    h0 = xs[2] - xs[1]
    hn = xs[n] - xs[n - 1]
    slope_left = (ys[., 2] - ys[., 1]) :/ h0 :- (h0 / 6.0) * m2[., 2]
    slope_right = (ys[., n] - ys[., n - 1]) :/ hn :+ (hn / 6.0) * m2[., n - 1]

    for (q_idx = 1; q_idx <= nq; q_idx++) {
        xq = xq_vec[q_idx]
        if (xq <= xs[1]) {
            out[., q_idx] = ys[., 1] :+ slope_left :* (xq - xs[1])
        }
        else if (xq >= xs[n]) {
            out[., q_idx] = ys[., n] :+ slope_right :* (xq - xs[n])
        }
        else {
            pos = 1
            while (pos < n && xs[pos + 1] < xq) {
                pos = pos + 1
            }
            if (xs[pos + 1] == xq) {
                out[., q_idx] = ys[., pos + 1]
            }
            else {
                i = pos
                hi = xs[i + 1] - xs[i]
                a_w = (xs[i + 1] - xq) / hi
                b_w = (xq - xs[i]) / hi
                out[., q_idx] = a_w * ys[., i] + b_w * ys[., i + 1] + ((a_w^3 - a_w) * m2[., i] + (b_w^3 - b_w) * m2[., i + 1]) * ((hi * hi) / 6.0)
            }
        }
    }
    return(out)
}

real scalar ts_quad_form_inv(real matrix V, real colvector x)
{
    real scalar n
    real colvector d, z, sol
    real matrix C
    n = rows(V)
    d = sqrt(rowmax((diagonal(V), J(n, 1, 1e-30))))
    C = V :/ (d * d')
    C = 0.5 * (C + C')
    z = x :/ d
    sol = lusolve(C, z)
    if (hasmissing(sol)) {
        sol = qrsolve(C, z)
    }
    if (hasmissing(sol)) return(.)
    return(quadcross(z, sol))
}

/* -------------------------------------------------------------------------
 * 1. Adrian-Crump-Moench (2013) 3-Step Estimator & Analytical Covariance
 * ------------------------------------------------------------------------- */
struct AcmOut scalar ts_fit_acm(struct PanelData scalar p, real scalar n_factors, real scalar max_mat)
{
    struct AcmOut scalar res
    struct PcaOut scalar pca
    real scalar t_obs, t_trans, m, k, n_out, n_ret, i, j, p_per, idx, n_need, found
    real scalar f_idx, r, c, obs_cnt, col_out
    real rowvector ret_mats, ret_cols, need_q, uq_q, inv_taus, sidx
    real matrix x, interp, spline_vals, rx, x_minus_aug, x_plus, psi_t, v_hat_t, v_hat
    real matrix sigma, phi, z_t, w2, beta, slope_c, e_hat_t, e_hat, m_beta
    real matrix gamma_x, gamma_x_inv, sigma_inv, omega_e, v_var, v_ex, beta_t_sigma
    real matrix j_beta, sig_inv_kron_om, v_beta, b_t_sig_b, v_sigma, v_sigma_sq, v_lambda, cov_lambda
    real matrix fitted_y, rf_y, tp, diff_mat, a_n_mat, b_n_mat, a_rf_mat, b_rf_mat, a_eh_mat
    real colvector short_rates, sr_coef, sr_resid, intercept_a, tss, rss, r2
    real colvector b_sig_b, a_tilde, lambda_0, diag_se, vec_l1, vec_lam, m_ones, rx_mean
    real rowvector g_diag
    real matrix rx_c, lambda_1
    complex matrix ev_vecs
    complex rowvector ev_vals

    t_obs = p.t_obs
    t_trans = t_obs - 1
    m = p.m
    k = min((n_factors, max((1, m - 1))))
    n_out = max((max_mat, max(p.mats_per)))

    pca = ts_extract_pca(p.yields, k)
    x = pca.factors

    /* Identify excess-return maturities >= 2 periods */
    ret_mats = J(1, 0, 0)
    ret_cols = J(1, 0, 0)
    for (j = 1; j <= m; j++) {
        if (p.mats_per[j] >= 2) {
            ret_mats = (ret_mats, p.mats_per[j])
            ret_cols = (ret_cols, j)
        }
    }
    n_ret = cols(ret_mats)

    /* Collect unique missing maturities needed for 1-period short rate and (n-1) returns */
    need_q = J(1, 0, 0.0)
    if (sum(p.mats_per :== 1) == 0) {
        need_q = (need_q, p.dt)
    }
    for (i = 1; i <= n_ret; i++) {
        p_per = ret_mats[i] - 1
        if (sum(p.mats_per :== p_per) == 0) {
            need_q = (need_q, p_per * p.dt)
        }
    }
    uq_q = J(1, 0, 0.0)
    if (cols(need_q) > 0) {
        uq_q = uniqrows(need_q')'
        spline_vals = ts_natural_cubic_spline_batch(p.mats_yr, p.yields, uq_q)
    }
    else {
        spline_vals = J(t_obs, 0, 0.0)
    }

    if (sum(p.mats_per :== 1) > 0) {
        sidx = selectindex(p.mats_per :== 1)
        idx = sidx[1]
        short_rates = p.dt * p.yields[., idx]
    }
    else {
        sidx = selectindex(uq_q :== p.dt)
        idx = sidx[1]
        short_rates = p.dt * spline_vals[., idx]
    }

    /* Excess log returns RX (n_ret x T_trans) */
    rx = J(n_ret, t_trans, 0.0)
    for (i = 1; i <= n_ret; i++) {
        p_per = ret_mats[i]
        j = ret_cols[i]
        if (sum(p.mats_per :== (p_per - 1)) > 0) {
            sidx = selectindex(p.mats_per :== (p_per - 1))
            idx = sidx[1]
            rx[i, .] = (-((p_per - 1) * p.dt) * p.yields[2::t_obs, idx] + (p_per * p.dt) * p.yields[1::t_trans, j] - short_rates[1::t_trans])'
        }
        else {
            sidx = selectindex(abs(uq_q :- ((p_per - 1) * p.dt)) :< 1e-13)
            idx = sidx[1]
            rx[i, .] = (-((p_per - 1) * p.dt) * spline_vals[2::t_obs, idx] + (p_per * p.dt) * p.yields[1::t_trans, j] - short_rates[1::t_trans])'
        }
    }

    /* Step 1: VAR(1) and short-rate regression via QR */
    x_minus_aug = (J(t_trans, 1, 1.0), x[1::t_trans, .])
    x_plus = x[2::t_obs, .]
    psi_t = qrsolve(x_minus_aug, x_plus)
    res.mu = psi_t[1, .]'
    phi = psi_t[2::(k + 1), .]'
    res.phi = phi
    v_hat_t = x_plus - x_minus_aug * psi_t
    v_hat = v_hat_t'
    sigma = (v_hat * v_hat_t) :/ t_trans
    sigma = 0.5 * (sigma + sigma')
    res.sigma = sigma

    ev_vecs = .
    ev_vals = .
    eigensystem(phi, ev_vecs, ev_vals)
    res.spectral_radius = max(abs(ev_vals))

    sr_coef = qrsolve(x_minus_aug, short_rates[1::t_trans])
    res.delta_0 = sr_coef[1]
    res.delta_1 = sr_coef[2::(k + 1)]
    sr_resid = short_rates[1::t_trans] - x_minus_aug * sr_coef
    res.short_rate_variance = quadcross(sr_resid, sr_resid) / t_trans

    /* Step 2: Time-series excess return regression */
    z_t = (J(t_trans, 1, 1.0), v_hat_t, x[1::t_trans, .])
    w2 = qrsolve(z_t, rx')
    intercept_a = w2[1, .]'
    beta = w2[2::(1 + k), .]
    slope_c = w2[(2 + k)::(1 + 2 * k), .]'
    e_hat_t = rx' - z_t * w2
    e_hat = e_hat_t'
    res.sigma_sq = sum(e_hat_t :* e_hat_t) / (n_ret * t_trans)

    rx_mean = rowsum(rx) :/ t_trans
    rx_c = rx :- rx_mean
    tss = rowsum(rx_c :* rx_c)
    rss = rowsum(e_hat :* e_hat)
    r2 = J(n_ret, 1, 1.0)
    for (i = 1; i <= n_ret; i++) {
        if (tss[i] > 1e-30) {
            r2[i] = min((1.0, max((0.0, 1.0 - rss[i] / max((tss[i], 1e-30))))))
        }
    }

    /* Step 3: Cross-sectional regression for market prices of risk */
    b_sig_b = J(n_ret, 1, 0.0)
    for (i = 1; i <= n_ret; i++) {
        b_sig_b[i] = quadcross(beta[., i], sigma * beta[., i])
    }
    a_tilde = intercept_a :+ 0.5 * (b_sig_b :+ res.sigma_sq)
    m_beta = qrsolve(beta', I(n_ret))
    lambda_0 = m_beta * a_tilde
    lambda_1 = m_beta * slope_c

    res.mu_q = res.mu - lambda_0
    res.phi_q = phi - lambda_1

    /* Affine bond-pricing recursions n = 1..n_out */
    a_n_mat = J(n_out, 1, 0.0)
    b_n_mat = J(n_out, k, 0.0)
    a_rf_mat = J(n_out, 1, 0.0)
    b_rf_mat = J(n_out, k, 0.0)
    a_eh_mat = J(n_out, 1, 0.0)

    a_n_mat[1] = -res.delta_0
    b_n_mat[1, .] = -res.delta_1'
    a_rf_mat[1] = -res.delta_0
    b_rf_mat[1, .] = -res.delta_1'
    a_eh_mat[1] = -res.delta_0

    for (i = 2; i <= n_out; i++) {
        a_n_mat[i] = a_n_mat[i - 1] + b_n_mat[i - 1, .] * res.mu_q + 0.5 * (b_n_mat[i - 1, .] * sigma * b_n_mat[i - 1, .]' + res.sigma_sq) - res.delta_0
        b_n_mat[i, .] = (res.phi_q' * b_n_mat[i - 1, .]' - res.delta_1)'

        a_rf_mat[i] = a_rf_mat[i - 1] + b_rf_mat[i - 1, .] * res.mu + 0.5 * (b_rf_mat[i - 1, .] * sigma * b_rf_mat[i - 1, .]' + res.sigma_sq) - res.delta_0
        a_eh_mat[i] = a_eh_mat[i - 1] + b_rf_mat[i - 1, .] * res.mu - res.delta_0
        b_rf_mat[i, .] = (phi' * b_rf_mat[i - 1, .]' - res.delta_1)'
    }

    /* Analytical asymptotic covariance (Theorem 1 & Appendix A) */
    gamma_x = (x_minus_aug' * x_minus_aug) :/ t_trans
    gamma_x = 0.5 * (gamma_x + gamma_x')
    gamma_x_inv = cholinv(gamma_x)
    sigma_inv = cholinv(sigma)
    omega_e = res.sigma_sq * I(n_ret)

    v_var = gamma_x_inv # sigma
    v_ex = gamma_x_inv # (m_beta * omega_e * m_beta')

    beta_t_sigma = beta' * sigma
    j_beta = J(k * (k + 1), n_ret * k, 0.0)
    for (f_idx = 1; f_idx <= k; f_idx++) {
        g_diag = (beta_t_sigma[., f_idx] :- lambda_0[f_idx])'
        j_beta[1::k, ((f_idx - 1) * n_ret + 1)::(f_idx * n_ret)] = m_beta :* g_diag
    }
    j_beta[(k + 1)::(k * (k + 1)), .] = -(lambda_1' # m_beta)

    sig_inv_kron_om = sigma_inv # omega_e
    v_beta = j_beta * sig_inv_kron_om * j_beta'

    b_t_sig_b = beta_t_sigma * beta
    v_sigma = J(k * (k + 1), k * (k + 1), 0.0)
    v_sigma[1::k, 1::k] = m_beta * (0.5 * (b_t_sig_b :* b_t_sig_b)) * m_beta'

    v_sigma_sq = J(k * (k + 1), k * (k + 1), 0.0)
    m_ones = rowsum(m_beta)
    v_sigma_sq[1::k, 1::k] = ((res.sigma_sq * res.sigma_sq) / (2.0 * n_ret)) * (m_ones * m_ones')

    v_lambda = v_var + v_ex + v_beta + v_sigma + v_sigma_sq
    v_lambda = 0.5 * (v_lambda + v_lambda')
    cov_lambda = v_lambda :/ t_trans

    diag_se = sqrt(rowmax((diagonal(cov_lambda), J(rows(cov_lambda), 1, 0.0))))
    res.se_lambda_0 = diag_se[1::k]
    res.se_lambda_1 = J(k, k, 0.0)
    for (c = 1; c <= k; c++) {
        for (r = 1; r <= k; r++) {
            res.se_lambda_1[r, c] = diag_se[k + (c - 1) * k + r]
        }
    }
    res.z_lambda_0 = J(k, 1, 0.0)
    res.p_lambda_0 = J(k, 1, 0.0)
    for (i = 1; i <= k; i++) {
        if (res.se_lambda_0[i] > 1e-30) {
            res.z_lambda_0[i] = lambda_0[i] / res.se_lambda_0[i]
        }
        res.p_lambda_0[i] = min((1.0, max((0.0, 2.0 * normal(-abs(res.z_lambda_0[i]))))))
    }

    vec_l1 = vec(lambda_1)
    vec_lam = (lambda_0 \ vec_l1)
    res.wald_joint = max((0.0, t_trans * ts_quad_form_inv(v_lambda, vec_lam)))
    res.wald_lambda_0 = max((0.0, t_trans * ts_quad_form_inv(v_lambda[1::k, 1::k], lambda_0)))
    res.wald_lambda_1 = max((0.0, t_trans * ts_quad_form_inv(v_lambda[(k + 1)::(k * (k + 1)), (k + 1)::(k * (k + 1))], vec_l1)))
    res.wald_joint_p = chi2tail(k * (k + 1), res.wald_joint)
    res.wald_lambda_0_p = chi2tail(k, res.wald_lambda_0)
    res.wald_lambda_1_p = chi2tail(k * k, res.wald_lambda_1)

    /* Full panel decomposition (T_obs x n_out) */
    inv_taus = -1.0 :/ ((1::n_out)' * p.dt)
    fitted_y = (J(t_obs, 1, a_n_mat') + x * b_n_mat') :* inv_taus
    rf_y = (J(t_obs, 1, a_rf_mat') + x * b_rf_mat') :* inv_taus
    tp = fitted_y - rf_y

    diff_mat = p.yields - fitted_y[., p.mats_per]
    res.yield_rmse = sqrt(sum(diff_mat :* diff_mat) / (t_obs * m))

    res.n_obs = t_obs
    res.n_maturities = m
    res.n_factors = k
    res.max_maturity_periods = n_out
    res.return_maturities_periods = ret_mats
    res.intercept_a = intercept_a
    res.beta = beta
    res.slope_c = slope_c
    res.step2_r_squared = r2
    res.lambda_0 = lambda_0
    res.lambda_1 = lambda_1
    res.cov_lambda = cov_lambda
    res.first_date = p.dates[1]
    res.last_date = p.dates[t_obs]
    res.last_max_mat_yield = fitted_y[t_obs, n_out]
    res.last_max_mat_rf = rf_y[t_obs, n_out]
    res.last_max_mat_tp = tp[t_obs, n_out]
    res.a_n = a_n_mat
    res.b_n = b_n_mat
    res.a_n_rf = a_rf_mat
    res.b_n_rf = b_rf_mat
    res.a_n_eh = a_eh_mat
    res.obs_last_fitted_yields = fitted_y[t_obs, p.mats_per]
    res.obs_last_risk_neutral_yields = rf_y[t_obs, p.mats_per]
    res.obs_first_term_premia = tp[1, p.mats_per]
    res.obs_last_term_premia = tp[t_obs, p.mats_per]

    res.x_factors = x
    res.short_rates = short_rates
    res.rx = rx
    res.v_hat_t = v_hat_t
    res.a_tilde = a_tilde

    return(res)
}

/* -------------------------------------------------------------------------
 * Nocedal & Wright Strong-Wolfe BFGS Minimizer (Matching optim.rs & SciPy)
 * ------------------------------------------------------------------------- */
real scalar ts_eval_safe(pointer(real scalar function) scalar fn_eval, real colvector x, real colvector g, transmorphic ctx)
{
    real scalar val
    if (hasmissing(x)) return(.)
    val = (*fn_eval)(x, g, ctx)
    if (missing(val) || hasmissing(g)) return(.)
    return(val)
}

struct BfgsOut scalar ts_bfgs_minimize(
    pointer(real scalar function) scalar fn_eval,
    real colvector x0,
    transmorphic ctx,
    real scalar max_iter,
    real scalar grad_tol
)
{
    struct BfgsOut scalar out
    real scalar n, f_val, f_try, dphi0, dphi_cur, phi_cur, alpha, alpha_prev
    real scalar phi_prev, dphi_prev, has_best, best_alpha, best_f, evals_used
    real scalar a_lo, a_hi, phi_lo, dphi_lo, phi_hi, a_trial, da, denom, cand, lo_b, hi_b, margin
    real scalar phij, dphij, c1, c2, max_step, max_ls_evals, step_tol, rel_f_tol, curv_tol
    real scalar iter, found_first, accept_step, sy, s_norm, y_norm, yy, gamma, rho, yhy, coeff
    real scalar df, rel_df, step_inf, grad_inf, scaled_initial_h, h_is_identity, k
    real scalar has_bracket, ls_iter, exact_hit
    real colvector x, g, p, g_try, x_try, x_cur, g_cur, x_best, g_best, s, y, hy
    real matrix H

    c1 = 1e-4
    c2 = 0.9
    max_step = 1e6
    max_ls_evals = 40
    step_tol = 1e-12
    rel_f_tol = 1e-12
    curv_tol = 1e-12

    n = rows(x0)
    x = x0
    g = J(n, 1, 0.0)
    g_try = J(n, 1, 0.0)
    x_best = x
    g_best = J(n, 1, 0.0)
    x_cur = x
    g_cur = J(n, 1, 0.0)

    f_val = ts_eval_safe(fn_eval, x, g, ctx)
    if (missing(f_val)) {
        out.x = x
        out.value = .
        out.gradient = g
        out.iterations = 0
        out.converged = 0
        out.status = "Initial evaluation failed"
        return(out)
    }

    H = I(n)
    if (max(abs(g)) <= grad_tol) {
        out.x = x
        out.value = f_val
        out.gradient = g
        out.iterations = 0
        out.converged = 1
        out.status = "Converged"
        return(out)
    }

    scaled_initial_h = 0
    h_is_identity = 1
    out.iterations = 0
    out.converged = 0
    out.status = "Maximum iterations possibly not exceeded"

    for (iter = 1; iter <= max_iter; iter++) {
        out.iterations = iter
        p = -(H * g)
        dphi0 = quadcross(g, p)
        if (missing(dphi0) || dphi0 >= -1e-16 * norm(g, 2) * norm(p, 2)) {
            H = I(n)
            h_is_identity = 1
            p = -g
            dphi0 = quadcross(g, p)
        }

        /* Line search (retry once with steepest descent if H was non-identity) */
        accept_step = 0
        for (k = 1; k <= 2; k++) {
            evals_used = 0
            has_best = 0
            best_alpha = 0.0
            best_f = f_val
            alpha_prev = 0.0
            phi_prev = f_val
            dphi_prev = dphi0
            alpha = 1.0

            found_first = 0
            while (evals_used < 16 && !found_first) {
                x_try = x + alpha * p
                evals_used = evals_used + 1
                f_try = ts_eval_safe(fn_eval, x_try, g_try, ctx)
                if (!missing(f_try)) {
                    phi_cur = f_try
                    dphi_cur = quadcross(g_try, p)
                    if (!missing(dphi_cur)) {
                        found_first = 1
                        break
                    }
                }
                alpha = alpha * 0.25
                if (alpha < 1e-16) break
            }

            if (found_first) {
                x_cur = x_try
                g_cur = g_try
                if (phi_cur < f_val) {
                    has_best = 1
                    best_alpha = alpha
                    best_f = phi_cur
                    x_best = x_cur
                    g_best = g_cur
                }

                a_lo = 0.0
                a_hi = 0.0
                phi_lo = 0.0
                dphi_lo = 0.0
                phi_hi = 0.0
                has_bracket = 0
                exact_hit = 0
                ls_iter = 0

                while (1) {
                    if (phi_cur > f_val + c1 * alpha * dphi0 || (ls_iter > 0 && phi_cur >= phi_prev)) {
                        a_lo = alpha_prev ; a_hi = alpha
                        phi_lo = phi_prev ; dphi_lo = dphi_prev ; phi_hi = phi_cur
                        has_bracket = 1
                        break
                    }
                    if (abs(dphi_cur) <= -c2 * dphi0) {
                        x_best = x_cur
                        g_best = g_cur
                        best_f = phi_cur
                        has_best = 1
                        exact_hit = 1
                        break
                    }
                    if (dphi_cur >= 0.0) {
                        a_lo = alpha ; a_hi = alpha_prev
                        phi_lo = phi_cur ; dphi_lo = dphi_cur ; phi_hi = phi_prev
                        has_bracket = 1
                        break
                    }
                    alpha_prev = alpha
                    phi_prev = phi_cur
                    dphi_prev = dphi_cur
                    alpha = min((alpha * 2.0, max_step))
                    if (alpha <= alpha_prev || evals_used >= max_ls_evals) break

                    x_try = x + alpha * p
                    evals_used = evals_used + 1
                    f_try = ts_eval_safe(fn_eval, x_try, g_try, ctx)
                    if (missing(f_try)) {
                        a_lo = alpha_prev ; a_hi = alpha
                        phi_lo = phi_prev ; dphi_lo = dphi_prev ; phi_hi = .
                        has_bracket = 1
                        break
                    }
                    dphi_cur = quadcross(g_try, p)
                    if (missing(dphi_cur)) {
                        a_lo = alpha_prev ; a_hi = alpha
                        phi_lo = phi_prev ; dphi_lo = dphi_prev ; phi_hi = .
                        has_bracket = 1
                        break
                    }
                    x_cur = x_try
                    g_cur = g_try
                    phi_cur = f_try
                    if (phi_cur < best_f) {
                        has_best = 1
                        best_alpha = alpha
                        best_f = phi_cur
                        x_best = x_cur
                        g_best = g_cur
                    }
                    ls_iter = ls_iter + 1
                }

                if (!exact_hit && has_bracket) {
                    while (evals_used < max_ls_evals && abs(a_hi - a_lo) > 1e-16 * max((abs(a_hi), 1.0))) {
                        if (!missing(phi_hi)) {
                            da = a_hi - a_lo
                            denom = 2.0 * (phi_hi - phi_lo - dphi_lo * da)
                            if (!missing(denom) && abs(denom) > 1e-30) {
                                cand = a_lo - (dphi_lo * da * da) / denom
                                lo_b = min((a_lo, a_hi))
                                hi_b = max((a_lo, a_hi))
                                margin = 0.1 * (hi_b - lo_b)
                                if (cand > lo_b + margin && cand < hi_b - margin) a_trial = cand
                                else a_trial = 0.5 * (a_lo + a_hi)
                            }
                            else {
                                a_trial = 0.5 * (a_lo + a_hi)
                            }
                        }
                        else {
                            a_trial = 0.5 * (a_lo + a_hi)
                        }

                        x_try = x + a_trial * p
                        evals_used = evals_used + 1
                        phij = ts_eval_safe(fn_eval, x_try, g_try, ctx)
                        if (missing(phij)) {
                            a_hi = a_trial
                            phi_hi = .
                            continue
                        }
                        dphij = quadcross(g_try, p)
                        if (missing(dphij)) {
                            a_hi = a_trial
                            phi_hi = .
                            continue
                        }
                        if (phij < best_f) {
                            has_best = 1
                            best_alpha = a_trial
                            best_f = phij
                            x_best = x_try
                            g_best = g_try
                        }
                        if (phij > f_val + c1 * a_trial * dphi0 || phij >= phi_lo) {
                            a_hi = a_trial
                            phi_hi = phij
                        }
                        else {
                            if (abs(dphij) <= -c2 * dphi0) {
                                x_best = x_try
                                g_best = g_try
                                best_f = phij
                                has_best = 1
                                break
                            }
                            if (dphij * (a_hi - a_lo) >= 0.0) {
                                a_hi = a_lo
                                phi_hi = phi_lo
                            }
                            a_lo = a_trial
                            phi_lo = phij
                            dphi_lo = dphij
                        }
                    }
                }
            }

            if (has_best && best_f < f_val) {
                accept_step = 1
                break
            }
            if (!h_is_identity) {
                H = I(n)
                h_is_identity = 1
                p = -g
                dphi0 = quadcross(g, p)
            }
            else {
                break
            }
        }

        if (!accept_step) {
            out.status = "Desired error not necessarily achieved due to precision loss."
            break
        }

        s = x_best - x
        y = g_best - g
        df = abs(f_val - best_f)
        rel_df = df / max((abs(f_val), 1.0))
        step_inf = max(abs(s))
        grad_inf = max(abs(g_best))

        x = x_best
        f_val = best_f
        g = g_best

        sy = quadcross(s, y)
        s_norm = norm(s, 2)
        y_norm = norm(y, 2)
        if (sy > curv_tol * s_norm * y_norm) {
            rho = 1.0 / sy
            if (!scaled_initial_h) {
                yy = y_norm * y_norm
                if (yy > 0.0) {
                    gamma = sy / yy
                    if (!missing(gamma) && gamma > 1e-12 && gamma < 1e12) {
                        H = gamma * I(n)
                    }
                }
                scaled_initial_h = 1
            }
            hy = H * y
            yhy = quadcross(y, hy)
            coeff = (1.0 + rho * yhy) * rho
            H = H + coeff * (s * s') - rho * (s * hy' + hy * s')
            H = 0.5 * (H + H')
            h_is_identity = 0
        }

        if (grad_inf <= grad_tol) {
            out.converged = 1
            out.status = "Converged"
            break
        }
        if (step_inf <= step_tol) {
            if (grad_inf > 1e-4 && !h_is_identity) {
                H = I(n)
                h_is_identity = 1
                scaled_initial_h = 0
                continue
            }
            out.converged = 1
            out.status = "Converged"
            break
        }
        if (rel_df <= rel_f_tol && grad_inf <= 1e-4) {
            out.converged = 1
            out.status = "Converged"
            break
        }
    }

    out.x = x
    out.value = f_val
    out.gradient = g
    return(out)
}

real matrix ts_central_hessian(pointer(real scalar function) scalar fn_only, real colvector x, transmorphic ctx)
{
    real scalar n, f0, i, j, hi, hj, fpp, fpm, fmp, fmm, fp, fm, hij, ax
    real colvector h_vec, xp, xm, xpp, xpm, xmp, xmm
    real matrix H

    n = rows(x)
    h_vec = J(n, 1, 0.0)
    for (i = 1; i <= n; i++) {
        ax = abs(x[i])
        if (ax > 1e-12) {
            h_vec[i] = max((1e-4 * ax, min((1e-9, 0.1 * ax))))
        }
        else {
            h_vec[i] = 1e-9
        }
    }
    H = J(n, n, 0.0)
    f0 = (*fn_only)(x, ctx)
    if (missing(f0)) return(J(n, n, .))

    for (i = 1; i <= n; i++) {
        hi = h_vec[i]
        xp = x ; xm = x
        xp[i] = xp[i] + hi
        xm[i] = xm[i] - hi
        fp = (*fn_only)(xp, ctx)
        fm = (*fn_only)(xm, ctx)
        if (missing(fp) || missing(fm)) return(J(n, n, .))
        H[i, i] = (fp - 2.0 * f0 + fm) / (hi * hi)
        for (j = i + 1; j <= n; j++) {
            hj = h_vec[j]
            xpp = x ; xpm = x ; xmp = x ; xmm = x
            xpp[i] = xpp[i] + hi ; xpp[j] = xpp[j] + hj
            xpm[i] = xpm[i] + hi ; xpm[j] = xpm[j] - hj
            xmp[i] = xmp[i] - hi ; xmp[j] = xmp[j] + hj
            xmm[i] = xmm[i] - hi ; xmm[j] = xmm[j] - hj
            fpp = (*fn_only)(xpp, ctx)
            fpm = (*fn_only)(xpm, ctx)
            fmp = (*fn_only)(xmp, ctx)
            fmm = (*fn_only)(xmm, ctx)
            if (missing(fpp) || missing(fpm) || missing(fmp) || missing(fmm)) return(J(n, n, .))
            hij = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj)
            H[i, j] = hij
            H[j, i] = hij
        }
    }
    return(0.5 * (H + H'))
}

real matrix ts_central_hessian_steps(pointer(real colvector function) scalar fn_steps, real colvector x, transmorphic ctx)
{
    real scalar n, i, j, hi, hj, hij, ax
    real colvector h_vec, s0, sp, sm, spp, spm, smp, smm, xp, xm, xpp, xpm, xmp, xmm
    real matrix H

    n = rows(x)
    h_vec = J(n, 1, 0.0)
    for (i = 1; i <= n; i++) {
        ax = abs(x[i])
        if (ax > 1e-12) {
            h_vec[i] = max((1e-4 * ax, min((1e-9, 0.1 * ax))))
        }
        else {
            h_vec[i] = 1e-9
        }
    }
    H = J(n, n, 0.0)
    s0 = (*fn_steps)(x, ctx)
    if (rows(s0) == 0 || hasmissing(s0)) return(J(n, n, .))

    for (i = 1; i <= n; i++) {
        hi = h_vec[i]
        xp = x ; xm = x
        xp[i] = xp[i] + hi
        xm[i] = xm[i] - hi
        sp = (*fn_steps)(xp, ctx)
        sm = (*fn_steps)(xm, ctx)
        if (hasmissing(sp) || hasmissing(sm)) return(J(n, n, .))
        H[i, i] = quadsum((sp - s0) + (sm - s0)) / (hi * hi)
        for (j = i + 1; j <= n; j++) {
            hj = h_vec[j]
            xpp = x ; xpm = x ; xmp = x ; xmm = x
            xpp[i] = xpp[i] + hi ; xpp[j] = xpp[j] + hj
            xpm[i] = xpm[i] + hi ; xpm[j] = xpm[j] - hj
            xmp[i] = xmp[i] - hi ; xmp[j] = xmp[j] + hj
            xmm[i] = xmm[i] - hi ; xmm[j] = xmm[j] - hj
            spp = (*fn_steps)(xpp, ctx)
            spm = (*fn_steps)(xpm, ctx)
            smp = (*fn_steps)(xmp, ctx)
            smm = (*fn_steps)(xmm, ctx)
            if (hasmissing(spp) || hasmissing(spm) || hasmissing(smp) || hasmissing(smm)) return(J(n, n, .))
            hij = quadsum((spp - spm) - (smp - smm)) / (4.0 * hi * hj)
            H[i, j] = hij
            H[j, i] = hij
        }
    }
    return(0.5 * (H + H'))
}

/* -------------------------------------------------------------------------
 * 2. Joslin-Singleton-Zhu (2011) Canonical 3-Factor Gaussian ATSM MLE
 * ------------------------------------------------------------------------- */
real scalar ts_sigmoid(real scalar x)
{
    if (x >= 0.0) return(1.0 / (1.0 + exp(-x)))
    return(exp(x) / (1.0 + exp(x)))
}

real scalar ts_logit(real scalar p)
{
    real scalar c
    c = min((max((p, 1e-12)), 1.0 - 1e-12))
    return(ln(c / (1.0 - c)))
}

void ts_eta_to_lambda(real colvector eta, real scalar eps, real colvector lam, real colvector slacks, real colvector sigs)
{
    real scalar k, headroom, cur, i, s
    k = rows(eta)
    headroom = 1.0 - (k + 1) * eps
    sigs = J(k, 1, 0.0)
    slacks = J(k, 1, 0.0)
    lam = J(k, 1, 0.0)
    cur = headroom
    for (i = 1; i <= k; i++) {
        s = ts_sigmoid(eta[i])
        cur = cur * s
        sigs[i] = s
        slacks[i] = cur
        lam[i] = cur + (k - i + 1) * eps
    }
}

real colvector ts_lambda_to_eta(real colvector lam, real scalar eps)
{
    real scalar k, headroom, prev, i, slack, ratio
    real colvector eta
    k = rows(lam)
    headroom = 1.0 - (k + 1) * eps
    eta = J(k, 1, 0.0)
    prev = headroom
    for (i = 1; i <= k; i++) {
        slack = min((max((lam[i] - (k - i + 1) * eps, 1e-10)), prev - 1e-10))
        ratio = min((max((slack / prev, 1e-10)), 1.0 - 1e-10))
        eta[i] = ts_logit(ratio)
        prev = slack
    }
    return(eta)
}

real matrix ts_unpack_chol(real colvector u, real scalar k)
{
    real matrix L
    real scalar idx, i, j, val
    L = J(k, k, 0.0)
    idx = 1
    for (i = 1; i <= k; i++) {
        for (j = 1; j <= i; j++) {
            val = u[idx]
            if (i == j) {
                if (abs(val) > 40.0) return(J(k, k, .))
                L[i, j] = exp(val)
            }
            else {
                L[i, j] = val
            }
            idx = idx + 1
        }
    }
    return(L)
}

real colvector ts_pack_chol(real matrix L)
{
    real scalar k, i, j, idx
    real colvector u
    k = rows(L)
    u = J(k * (k + 1) / 2, 1, 0.0)
    idx = 1
    for (i = 1; i <= k; i++) {
        for (j = 1; j <= i; j++) {
            u[idx] = (i == j ? ln(L[i, j]) : L[i, j])
            idx = idx + 1
        }
    }
    return(u)
}

real colvector ts_chain_lam_to_eta(real colvector grad_lam, real colvector slacks, real colvector sigs)
{
    real scalar k, j, suffix
    real colvector grad_eta
    k = rows(grad_lam)
    grad_eta = J(k, 1, 0.0)
    suffix = 0.0
    for (j = k; j >= 1; j--) {
        suffix = suffix + grad_lam[j] * slacks[j]
        grad_eta[j] = suffix * (1.0 - sigs[j])
    }
    return(grad_eta)
}

struct JszRiccati scalar ts_jsz_riccati_core(
    real colvector lambda_q,
    real matrix omega_p,
    real matrix weights,
    real rowvector obs_mats,
    real scalar n_max,
    real scalar dt,
    real scalar has_kinf,
    real scalar k_inf_override,
    real rowvector y_bar_plus,
    real rowvector p_bar_plus
)
{
    struct JszRiccati scalar c
    real scalar k, m, n, j, det_bw, g1_norm_sq, k_inf_q
    real matrix b_x_all, b_x_obs, b_w, b_w_inv, b_p_obs, omega_x, b_prev
    real colvector scales, c1_all, c0_all, quad_all, c1_tilde, c0_tilde, g1, g0, a_x_all, a_x_obs
    real colvector ox_b

    k = rows(lambda_q)
    m = cols(obs_mats)
    c.ok = 0

    b_x_all = J(n_max + 1, k, 0.0)
    for (n = 1; n <= n_max; n++) {
        for (j = 1; j <= k; j++) {
            b_x_all[n + 1, j] = lambda_q[j] * b_x_all[n, j] - 1.0
        }
    }

    scales = -1.0 :/ (obs_mats' * dt)
    b_x_obs = b_x_all[obs_mats :+ 1, .] :* scales
    b_w = weights * b_x_obs
    det_bw = det(b_w)
    if (missing(det_bw) || abs(det_bw) < 1e-14) return(c)
    b_w_inv = luinv(b_w)
    if (hasmissing(b_w_inv)) return(c)

    b_p_obs = b_x_obs * b_w_inv
    omega_x = b_w_inv * omega_p * b_w_inv'
    omega_x = 0.5 * (omega_x + omega_x')

    b_prev = b_x_all[1::n_max, .]
    c1_all = J(n_max + 1, 1, 0.0)
    c1_all[2::(n_max + 1)] = runningsum(b_prev[., 1])

    c0_all = J(n_max + 1, 1, 0.0)
    quad_all = J(n_max, 1, 0.0)
    for (n = 1; n <= n_max; n++) {
        ox_b = omega_x * b_prev[n, .]'
        quad_all[n] = 0.5 * quadcross(b_prev[n, .]', ox_b)
    }
    c0_all[2::(n_max + 1)] = runningsum(quad_all)

    c1_tilde = c1_all[obs_mats :+ 1] :* scales
    c0_tilde = c0_all[obs_mats :+ 1] :* scales
    g1 = c1_tilde - b_p_obs * (weights * c1_tilde)
    g0 = c0_tilde - b_p_obs * (weights * c0_tilde)

    if (!has_kinf) {
        g1_norm_sq = quadcross(g1, g1)
        if (g1_norm_sq <= 1e-24) {
            k_inf_q = 0.0
        }
        else {
            k_inf_q = quadcross(g1, (y_bar_plus' - b_p_obs * p_bar_plus' - g0)) / g1_norm_sq
        }
    }
    else {
        k_inf_q = k_inf_override
    }

    a_x_all = k_inf_q * c1_all + c0_all
    a_x_obs = a_x_all[obs_mats :+ 1] :* scales

    c.b_x_all = b_x_all
    c.a_x_all = a_x_all
    c.b_x_obs = b_x_obs
    c.b_w = b_w
    c.b_w_inv = b_w_inv
    c.a_w = weights * a_x_obs
    c.b_p_obs = b_p_obs
    c.a_p_obs = k_inf_q * g1 + g0
    c.omega_x = omega_x
    c.g1 = g1
    c.g0 = g0
    c.k_inf_q = k_inf_q
    c.ok = 1
    return(c)
}

real scalar ts_jsz_eval_with_grad(
    real colvector lambda_q,
    real matrix l_p,
    struct JszCtx scalar ctx,
    real scalar compute_grad,
    real colvector grad_lam,
    real matrix grad_lp
)
{
    struct JszRiccati scalar core
    real scalar k, m, t_trans, d_e, two_pi_ln, ssr, sigma_e_sq, log_lik_q, log_lik_p
    real scalar log_det, tr_term, neg_ll, inv_sig2, j, n, lam_j, k0_j, i, wn
    real matrix omega_p, resid, op_inv, bw_inv_t, ox_b_all, b_prev, db_x_obs, db_w
    real matrix db_w_inv, db_p, term1, d_ox, d_neg_lq_db, c_cum, d_ox_mat, d_lq_dlp
    real matrix lp_inv_t, sand_l
    real colvector scales, d_neg_lq_da, db_j, da_inc, da_x_all, da_x_obs, da_p, q_tilde, mat_w
    real rowvector b_p_row

    k = ctx.k
    m = ctx.m
    t_trans = ctx.t_trans
    d_e = ctx.d_e
    two_pi_ln = ln(2.0 * pi())

    omega_p = l_p * l_p'
    omega_p = 0.5 * (omega_p + omega_p')
    core = ts_jsz_riccati_core(lambda_q, omega_p, ctx.weights, ctx.obs_mats, ctx.n_max, ctx.dt, 0, 0.0, ctx.y_bar_plus, ctx.p_bar_plus)
    if (!core.ok) return(.)

    resid = ctx.y_plus - (J(t_trans, 1, core.a_p_obs') + ctx.p_plus * core.b_p_obs')
    ssr = max((sum(resid :* resid), 1e-30))
    sigma_e_sq = ssr / (t_trans * d_e)
    log_lik_q = -0.5 * t_trans * d_e * (two_pi_ln + 1.0 + ln(sigma_e_sq))

    if (ctx.include_p_lik) {
        if (min(diagonal(l_p)) <= 0.0) return(.)
        log_det = 2.0 * quadsum(ln(diagonal(l_p)))
        op_inv = cholinv(omega_p)
        if (hasmissing(op_inv)) return(.)
        tr_term = trace(op_inv * ctx.s_p_hat)
        log_lik_p = -0.5 * t_trans * (k * two_pi_ln + log_det + tr_term)
    }
    else {
        op_inv = J(k, k, 0.0)
        log_lik_p = 0.0
    }

    neg_ll = -(log_lik_p + log_lik_q)
    ctx.last_log_lik_p = log_lik_p
    ctx.last_log_lik_q = log_lik_q
    ctx.last_sigma_e_sq = sigma_e_sq
    ctx.last_k_inf_q = core.k_inf_q

    if (!compute_grad) return(neg_ll)

    inv_sig2 = 1.0 / sigma_e_sq
    d_neg_lq_da = -inv_sig2 * colsum(resid)'
    d_neg_lq_db = -inv_sig2 * (resid' * ctx.p_plus)

    scales = -1.0 :/ (ctx.obs_mats' * ctx.dt)
    bw_inv_t = core.b_w_inv'
    b_prev = core.b_x_all[1::ctx.n_max, .]
    ox_b_all = b_prev * core.omega_x'

    grad_lam = J(k, 1, 0.0)
    for (j = 1; j <= k; j++) {
        db_j = J(ctx.n_max + 1, 1, 0.0)
        lam_j = lambda_q[j]
        for (n = 1; n <= ctx.n_max; n++) {
            db_j[n + 1] = lam_j * db_j[n] + core.b_x_all[n, j]
        }
        db_x_obs = J(m, k, 0.0)
        db_x_obs[., j] = scales :* db_j[ctx.obs_mats :+ 1]
        db_w = ctx.weights * db_x_obs
        db_w_inv = -(core.b_w_inv * db_w * core.b_w_inv)
        db_p = db_x_obs * core.b_w_inv + core.b_x_obs * db_w_inv

        term1 = db_w_inv * omega_p * bw_inv_t
        d_ox = term1 + term1'
        k0_j = (j == 1 ? core.k_inf_q : 0.0)
        da_inc = db_j[1::ctx.n_max] :* (k0_j :+ ox_b_all[., j]) :+ 0.5 * rowsum((b_prev * d_ox) :* b_prev)
        da_x_all = J(ctx.n_max + 1, 1, 0.0)
        da_x_all[2::(ctx.n_max + 1)] = runningsum(da_inc)
        da_x_obs = scales :* da_x_all[ctx.obs_mats :+ 1]
        da_p = (da_x_obs - core.b_p_obs * (ctx.weights * da_x_obs)) - db_p * core.a_w

        grad_lam[j] = quadcross(d_neg_lq_da, da_p) + sum(d_neg_lq_db :* db_p)
    }

    grad_lp = J(k, k, 0.0)
    if (ctx.include_p_lik) {
        q_tilde = d_neg_lq_da - ctx.weights' * (core.b_p_obs' * d_neg_lq_da)
        mat_w = J(ctx.n_max + 1, 1, 0.0)
        for (i = 1; i <= m; i++) {
            mat_w[ctx.obs_mats[i] + 1] = mat_w[ctx.obs_mats[i] + 1] - q_tilde[i] / (2.0 * ctx.obs_mats[i] * ctx.dt)
        }
        c_cum = J(k, k, 0.0)
        d_ox_mat = J(k, k, 0.0)
        for (n = 1; n <= ctx.n_max; n++) {
            b_p_row = b_prev[n, .]
            c_cum = c_cum + b_p_row' * b_p_row
            wn = mat_w[n + 1]
            if (wn != 0.0) {
                d_ox_mat = d_ox_mat + wn * c_cum
            }
        }
        d_lq_dlp = 2.0 * (bw_inv_t * d_ox_mat * core.b_w_inv * l_p)
        lp_inv_t = luinv(l_p)'
        sand_l = op_inv * ctx.s_p_hat * op_inv * l_p
        for (i = 1; i <= k; i++) {
            for (j = 1; j <= i; j++) {
                grad_lp[i, j] = d_lq_dlp[i, j] + t_trans * (lp_inv_t[i, j] - sand_l[i, j])
            }
        }
    }

    return(neg_ll)
}

real scalar ts_jsz_stage_a_obj(real colvector eta, real colvector grad_out, struct JszCtx scalar ctx)
{
    real colvector lam, slacks, sigs, gl
    real matrix glp
    real scalar nll
    ts_eta_to_lambda(eta, ctx.eps_gap, lam = ., slacks = ., sigs = .)
    gl = . ; glp = .
    nll = ts_jsz_eval_with_grad(lam, ctx.l_p_fixed, ctx, 1, gl, glp)
    if (missing(nll)) {
        grad_out = J(rows(eta), 1, 0.0)
        return(.)
    }
    grad_out = ts_chain_lam_to_eta(gl, slacks, sigs)
    return(nll)
}

real scalar ts_jsz_stage_b_obj(real colvector z, real colvector grad_out, struct JszCtx scalar ctx)
{
    real scalar k, n_chol, nll, i, j, idx
    real colvector theta, lam, slacks, sigs, gl, g_eta, g_u
    real matrix l_p, glp

    k = ctx.k
    n_chol = k * (k + 1) / 2
    theta = z :* ctx.scales_arr
    if (max(abs(theta[(k + 1)::(k + n_chol)])) > 40.0) {
        grad_out = J(rows(z), 1, 0.0)
        return(.)
    }
    ts_eta_to_lambda(theta[1::k], ctx.eps_gap, lam = ., slacks = ., sigs = .)
    l_p = ts_unpack_chol(theta[(k + 1)::(k + n_chol)], k)
    if (hasmissing(l_p)) {
        grad_out = J(rows(z), 1, 0.0)
        return(.)
    }
    gl = . ; glp = .
    nll = ts_jsz_eval_with_grad(lam, l_p, ctx, 1, gl, glp)
    if (missing(nll)) {
        grad_out = J(rows(z), 1, 0.0)
        return(.)
    }
    g_eta = ts_chain_lam_to_eta(gl, slacks, sigs)
    g_u = J(n_chol, 1, 0.0)
    idx = 1
    for (i = 1; i <= k; i++) {
        for (j = 1; j <= i; j++) {
            g_u[idx] = (i == j ? glp[i, j] * l_p[i, i] : glp[i, j])
            idx = idx + 1
        }
    }
    grad_out = (g_eta \ g_u) :* ctx.scales_arr
    return(nll)
}

real colvector ts_jsz_full_nll_steps(real colvector s, struct JszCtx scalar ctx)
{
    real scalar k, n_chol, kinf_s, sig_e_s, idx, i, j, log_det, sig2, two_pi_ln, const_p, const_q
    real colvector lam_s, ssr_t, quad_p_t
    real matrix lp_s, op_s, err, chol_s, u_solve
    struct JszRiccati scalar c_s

    k = ctx.k
    n_chol = k * (k + 1) / 2
    lam_s = s[1::k]
    kinf_s = s[k + 1]
    lp_s = J(k, k, 0.0)
    idx = k + 2
    for (i = 1; i <= k; i++) {
        for (j = 1; j <= i; j++) {
            lp_s[i, j] = s[idx]
            idx = idx + 1
        }
    }
    sig_e_s = s[k + 1 + n_chol + 1]
    if (sig_e_s <= 0.0) return(J(0, 1, .))
    op_s = lp_s * lp_s'
    op_s = 0.5 * (op_s + op_s')
    c_s = ts_jsz_riccati_core(lam_s, op_s, ctx.weights, ctx.obs_mats, ctx.n_max, ctx.dt, 1, kinf_s, ctx.y_bar_plus, ctx.p_bar_plus)
    if (!c_s.ok) return(J(0, 1, .))
    err = ctx.y_plus - (J(ctx.t_trans, 1, c_s.a_p_obs') + ctx.p_plus * c_s.b_p_obs')
    ssr_t = rowsum(err :* err)
    chol_s = cholesky(op_s)
    if (hasmissing(chol_s)) return(J(0, 1, .))
    log_det = 2.0 * quadsum(ln(diagonal(chol_s)))
    u_solve = solvelower(chol_s, ctx.u_hat')
    quad_p_t = colsum(u_solve :* u_solve)'
    sig2 = sig_e_s * sig_e_s
    two_pi_ln = ln(2.0 * pi())
    const_p = 0.5 * (k * two_pi_ln + log_det)
    const_q = 0.5 * ctx.d_e * (two_pi_ln + ln(sig2))
    return(const_p :+ 0.5 * quad_p_t :+ const_q :+ 0.5 * ssr_t :/ sig2)
}

struct JszOut scalar ts_fit_jsz(struct PanelData scalar p, real scalar n_factors, real scalar max_mat, real scalar compute_se)
{
    struct JszOut scalar res
    struct PcaOut scalar pca
    struct JszCtx scalar ctx
    struct JszRiccati scalar core
    struct BfgsOut scalar opt_a, best_b
    real scalar t_obs, t_trans, m, k, n_max, eps, s_idx, best_a_val, n_chol, i, j, idx, n_params
    real matrix p_all, p_lag_aug, p_plus, psi_p_t, u_hat, s_p_hat, l_p_fixed, presets, final_lp, final_omega_p
    real matrix k1_p, k1_q, k1_p_t, a_rf, b_rf, b_x_n, b_p_yield, b_rf_t, fitted_y, rf_y, tp, diff_mat, H, h_inv
    real colvector k0_p, k0_q, k0x_q, rho_1p, eta0, best_eta, scales, theta0, z0, theta_opt, final_lam, slacks, sigs
    real colvector inv_tau, a_x_n, a_p_yield, b_prev, b_cur, struct_x, gl, diag_h
    real matrix glp
    real scalar a_prev, a_cur, k_inf_q, sigma_e, log_lik_p, log_lik_q, total_ll, rho_0p

    t_obs = p.t_obs
    t_trans = t_obs - 1
    m = p.m
    k = min((n_factors, m - 1))
    n_max = max((max_mat, max(p.mats_per)))
    eps = 1e-4

    pca = ts_extract_pca(p.yields, k)
    p_all = pca.portfolios

    p_lag_aug = (J(t_trans, 1, 1.0), p_all[1::t_trans, .])
    p_plus = p_all[2::t_obs, .]
    psi_p_t = qrsolve(p_lag_aug, p_plus)
    k0_p = psi_p_t[1, .]'
    k1_p = psi_p_t[2::(k + 1), .]'
    u_hat = p_plus - p_lag_aug * psi_p_t
    s_p_hat = (u_hat' * u_hat) :/ t_trans
    s_p_hat = 0.5 * (s_p_hat + s_p_hat')
    l_p_fixed = cholesky(s_p_hat)

    ctx.k = k
    ctx.m = m
    ctx.t_trans = t_trans
    ctx.d_e = m - k
    ctx.n_max = n_max
    ctx.dt = p.dt
    ctx.eps_gap = eps
    ctx.obs_mats = p.mats_per
    ctx.weights = pca.weights
    ctx.y_plus = p.yields[2::t_obs, .]
    ctx.p_plus = p_plus
    ctx.y_bar_plus = mean(ctx.y_plus)
    ctx.p_bar_plus = mean(p_plus)
    ctx.s_p_hat = s_p_hat
    ctx.u_hat = u_hat
    ctx.l_p_fixed = l_p_fixed
    ctx.include_p_lik = 0

    presets = (
        0.995, 0.94, 0.78 \
        0.998, 0.96, 0.85 \
        0.990, 0.92, 0.70 \
        0.997, 0.90, 0.60 \
        0.985, 0.88, 0.55 \
        0.999, 0.97, 0.90 \
        0.975, 0.82, 0.45 \
        0.992, 0.95, 0.88
    )

    best_a_val = .
    best_eta = ts_lambda_to_eta(presets[1, 1::k]', eps)
    for (s_idx = 1; s_idx <= rows(presets); s_idx++) {
        eta0 = ts_lambda_to_eta(presets[s_idx, 1::k]', eps)
        opt_a = ts_bfgs_minimize(&ts_jsz_stage_a_obj(), eta0, ctx, 150, 1e-8)
        if (!missing(opt_a.value) && (missing(best_a_val) || opt_a.value < best_a_val)) {
            best_a_val = opt_a.value
            best_eta = opt_a.x
        }
    }

    n_chol = k * (k + 1) / 2
    theta0 = (best_eta \ ts_pack_chol(l_p_fixed))
    scales = J(k + n_chol, 1, 1.0)
    idx = k + 1
    for (i = 1; i <= k; i++) {
        for (j = 1; j <= i; j++) {
            scales[idx] = (i == j ? 1.0 : max((abs(l_p_fixed[i, i]), 1e-8)))
            idx = idx + 1
        }
    }
    ctx.scales_arr = scales
    ctx.include_p_lik = 1
    z0 = theta0 :/ scales

    best_b = ts_bfgs_minimize(&ts_jsz_stage_b_obj(), z0, ctx, 500, 1e-8)
    theta_opt = best_b.x :* scales

    ts_eta_to_lambda(theta_opt[1::k], eps, final_lam = ., slacks = ., sigs = .)
    final_lp = ts_unpack_chol(theta_opt[(k + 1)::(k + n_chol)], k)
    final_omega_p = final_lp * final_lp'
    final_omega_p = 0.5 * (final_omega_p + final_omega_p')

    gl = . ; glp = .
    (void) ts_jsz_eval_with_grad(final_lam, final_lp, ctx, 0, gl, glp)
    k_inf_q = ctx.last_k_inf_q
    sigma_e = sqrt(max((ctx.last_sigma_e_sq, 0.0)))
    log_lik_p = ctx.last_log_lik_p
    log_lik_q = ctx.last_log_lik_q
    total_ll = log_lik_p + log_lik_q

    core = ts_jsz_riccati_core(final_lam, final_omega_p, pca.weights, p.mats_per, n_max, p.dt, 1, k_inf_q, ctx.y_bar_plus, ctx.p_bar_plus)

    k1_q = core.b_w * diag(final_lam) * core.b_w_inv
    k0x_q = J(k, 1, 0.0)
    k0x_q[1] = k_inf_q
    k0_q = core.b_w * k0x_q + (I(k) - k1_q) * core.a_w
    rho_1p = core.b_w_inv' * J(k, 1, 1.0)
    rho_0p = -quadcross(rho_1p, core.a_w)

    inv_tau = -1.0 :/ ((1::n_max) * p.dt)
    a_x_n = core.a_x_all[2::(n_max + 1)] :* inv_tau
    b_x_n = core.b_x_all[2::(n_max + 1), .] :* inv_tau
    b_p_yield = b_x_n * core.b_w_inv
    a_p_yield = a_x_n - b_p_yield * core.a_w

    a_rf = J(n_max, 1, 0.0)
    b_rf = J(n_max, k, 0.0)
    a_prev = 0.0
    b_prev = J(k, 1, 0.0)
    k1_p_t = k1_p'
    for (i = 1; i <= n_max; i++) {
        a_cur = a_prev + quadcross(b_prev, k0_p) + 0.5 * quadcross(b_prev, final_omega_p * b_prev) - rho_0p
        b_cur = k1_p_t * b_prev - rho_1p
        a_rf[i] = inv_tau[i] * a_cur
        b_rf[i, .] = (inv_tau[i] * b_cur)'
        a_prev = a_cur
        b_prev = b_cur
    }

    fitted_y = J(t_obs, 1, a_p_yield') + p_all * b_p_yield'
    rf_y = J(t_obs, 1, a_rf') + p_all * b_rf'
    tp = fitted_y - rf_y
    diff_mat = p.yields - fitted_y[., p.mats_per]

    n_params = k + k * k + n_chol + k + 2
    res.n_obs = t_obs
    res.n_maturities = m
    res.n_factors = k
    res.lambda_q = final_lam
    res.k_inf_q = k_inf_q
    res.r_inf_q = k_inf_q / (1.0 - final_lam[1])
    res.sigma_e = sigma_e
    res.omega_p = final_omega_p
    res.k0_p = k0_p
    res.k1_p = k1_p
    res.k0_q = k0_q
    res.k1_q = k1_q
    res.lambda_0p = k0_p - k0_q
    res.lambda_1p = k1_p - k1_q
    res.rho_0p = rho_0p
    res.rho_1p = rho_1p
    res.total_log_lik = total_ll
    res.log_lik_p = log_lik_p
    res.log_lik_q = log_lik_q
    res.aic = 2.0 * n_params - 2.0 * total_ll
    res.bic = n_params * ln(t_trans) - 2.0 * total_ll
    res.yield_rmse = sqrt(sum(diff_mat :* diff_mat) / (t_obs * m))
    res.iterations = best_b.iterations
    res.status = best_b.status
    res.last_max_mat_yield = fitted_y[t_obs, n_max]
    res.last_max_mat_rf = rf_y[t_obs, n_max]
    res.last_max_mat_tp = tp[t_obs, n_max]
    res.a_p_obs = a_p_yield[p.mats_per]
    res.b_p_obs = b_p_yield[p.mats_per, .]
    res.a_p_rf_obs = a_rf[p.mats_per]
    res.b_p_rf_obs = b_rf[p.mats_per, .]

    res.has_se = 0
    res.standard_errors = J(0, 1, 0.0)
    if (compute_se) {
        struct_x = (final_lam \ k_inf_q \ J(n_chol, 1, 0.0) \ max((sigma_e, 1e-7)))
        idx = k + 2
        for (i = 1; i <= k; i++) {
            for (j = 1; j <= i; j++) {
                struct_x[idx] = final_lp[i, j]
                idx = idx + 1
            }
        }
        H = ts_central_hessian_steps(&ts_jsz_full_nll_steps(), struct_x, ctx)
        if (!hasmissing(H)) {
            h_inv = luinv(H)
            if (!hasmissing(h_inv)) {
                diag_h = diagonal(h_inv)
                res.standard_errors = sqrt(rowmax((diag_h, J(rows(diag_h), 1, 0.0))))
                res.has_se = 1
            }
        }
    }
    return(res)
}

/* -------------------------------------------------------------------------
 * 3. Vasicek (1977) & 4. CIR (1985) Short-Rate Bond Pricing & Kalman MLE
 * ------------------------------------------------------------------------- */
real scalar ts_safe_exp(real scalar v)
{
    return(exp(min((max((v, -30.0)), 30.0))))
}

void ts_vasicek_bond_pricing(
    real scalar kp,
    real scalar th,
    real scalar sig,
    real scalar lam,
    real rowvector taus,
    real rowvector a_out,
    real rowvector b_out
)
{
    real scalar kq, kq_theta_q, sig2, m, i, tau, x, sum_b, sum_d, sum_c
    real scalar neg_x_pow, fact_mp1, fact_mp2, fact_mp3, pow2_mp1, m_idx, b_val, theta_q

    kq = kp
    kq_theta_q = kp * th - lam * sig
    sig2 = sig * sig
    m = cols(taus)
    a_out = J(1, m, 0.0)
    b_out = J(1, m, 0.0)
    for (i = 1; i <= m; i++) {
        tau = taus[i]
        x = kq * tau
        if (abs(x) < 0.1) {
            sum_b = 0.0 ; sum_d = 0.0 ; sum_c = 0.0
            neg_x_pow = 1.0 ; fact_mp1 = 1.0 ; pow2_mp1 = 2.0
            for (m_idx = 0; m_idx < 12; m_idx++) {
                fact_mp1 = fact_mp1 * (m_idx + 1.0)
                fact_mp2 = fact_mp1 * (m_idx + 2.0)
                fact_mp3 = fact_mp2 * (m_idx + 3.0)
                sum_b = sum_b + neg_x_pow / fact_mp1
                sum_d = sum_d + neg_x_pow / fact_mp2
                sum_c = sum_c + neg_x_pow * (pow2_mp1 - 1.0) / fact_mp3
                neg_x_pow = neg_x_pow * (-x)
                pow2_mp1 = pow2_mp1 * 2.0
            }
            b_out[i] = tau * sum_b
            a_out[i] = -kq_theta_q * tau * tau * sum_d + sig2 * (tau^3) * sum_c
        }
        else {
            b_val = -expm1(-x) / kq
            theta_q = kq_theta_q / kq
            a_out[i] = (theta_q - 0.5 * sig2 / (kq * kq)) * (b_val - tau) - 0.25 * sig2 * b_val * b_val / kq
            b_out[i] = b_val
        }
    }
}

real scalar ts_vasicek_kalman_ll(
    real scalar kp,
    real scalar th,
    real scalar sig,
    real scalar lam,
    real scalar se,
    real rowvector taus,
    real matrix yields,
    real scalar dt
)
{
    real scalar t_obs, m, r_var, inv_r, h_rinv_h, ln_det_r, const_term
    real scalar kp_dt, f_mat, f_sq, c_state, stat_var, q_var
    real scalar r_filt, p_filt, r_pred, p_pred, diff, p_h, alpha, inv_alpha, q_val, ll, t
    real rowvector a, b, d, h
    real matrix y_shift, e_perp
    real colvector r_hat, ssr_perp

    if (kp <= 0.0 || sig <= 0.0 || se <= 0.0) return(.)
    t_obs = rows(yields)
    m = cols(yields)
    ts_vasicek_bond_pricing(kp, th, sig, lam, taus, a = ., b = .)
    d = -a :/ taus
    h = b :/ taus
    r_var = se * se
    inv_r = 1.0 / r_var
    h_rinv_h = quadcross(h', h') * inv_r
    if (h_rinv_h <= 0.0) return(.)
    ln_det_r = m * ln(r_var)
    const_term = m * ln(2.0 * pi()) + ln_det_r

    y_shift = yields :- d
    r_hat = (y_shift * h') :* (inv_r / h_rinv_h)
    e_perp = y_shift - r_hat * h
    ssr_perp = rowsum(e_perp :* e_perp) :* inv_r

    kp_dt = kp * dt
    f_mat = exp(-kp_dt)
    f_sq = f_mat * f_mat
    c_state = th * (-expm1(-kp_dt))
    stat_var = (sig * sig) / (2.0 * kp)
    q_var = stat_var * (-expm1(-2.0 * kp_dt))

    r_filt = th
    p_filt = stat_var
    ll = 0.0
    for (t = 1; t <= t_obs; t++) {
        if (t == 1) {
            r_pred = th
            p_pred = stat_var
        }
        else {
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + q_var
        }
        diff = r_hat[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        q_val = ssr_perp[t] + (h_rinv_h * diff * diff) * inv_alpha
        ll = ll + ln(alpha) + q_val
        r_filt = r_pred + (p_h * inv_alpha) * diff
        p_filt = p_pred * inv_alpha
    }
    return(-0.5 * (t_obs * const_term + ll))
}

real colvector ts_vasicek_kalman_nll_steps(
    real scalar kp,
    real scalar th,
    real scalar sig,
    real scalar lam,
    real scalar se,
    real rowvector taus,
    real matrix yields,
    real scalar dt
)
{
    real scalar t_obs, m, r_var, inv_r, h_rinv_h, ln_det_r, const_term
    real scalar kp_dt, f_mat, f_sq, c_state, stat_var, q_var
    real scalar r_filt, p_filt, r_pred, p_pred, diff, p_h, alpha, inv_alpha, q_val, t
    real rowvector a, b, d, h
    real matrix y_shift, e_perp
    real colvector r_hat, ssr_perp, out

    if (kp <= 0.0 || sig <= 0.0 || se <= 0.0) return(J(0, 1, .))
    t_obs = rows(yields)
    m = cols(yields)
    ts_vasicek_bond_pricing(kp, th, sig, lam, taus, a = ., b = .)
    d = -a :/ taus
    h = b :/ taus
    r_var = se * se
    inv_r = 1.0 / r_var
    h_rinv_h = quadcross(h', h') * inv_r
    if (h_rinv_h <= 0.0) return(J(0, 1, .))
    ln_det_r = m * ln(r_var)
    const_term = m * ln(2.0 * pi()) + ln_det_r

    y_shift = yields :- d
    r_hat = (y_shift * h') :* (inv_r / h_rinv_h)
    e_perp = y_shift - r_hat * h
    ssr_perp = rowsum(e_perp :* e_perp) :* inv_r

    kp_dt = kp * dt
    f_mat = exp(-kp_dt)
    f_sq = f_mat * f_mat
    c_state = th * (-expm1(-kp_dt))
    stat_var = (sig * sig) / (2.0 * kp)
    q_var = stat_var * (-expm1(-2.0 * kp_dt))

    r_filt = th
    p_filt = stat_var
    out = J(t_obs, 1, 0.0)
    for (t = 1; t <= t_obs; t++) {
        if (t == 1) {
            r_pred = th
            p_pred = stat_var
        }
        else {
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + q_var
        }
        diff = r_hat[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        q_val = ssr_perp[t] + (h_rinv_h * diff * diff) * inv_alpha
        out[t] = 0.5 * (const_term + ln(alpha) + q_val)
        r_filt = r_pred + (p_h * inv_alpha) * diff
        p_filt = p_pred * inv_alpha
    }
    return(out)
}

real scalar ts_cir_eval_b(real scalar s, real scalar gamma, real scalar g_plus_kq, real scalar g_minus_kq)
{
    real scalar gs
    gs = gamma * s
    return((-2.0 * expm1(-gs)) / (g_plus_kq + g_minus_kq * exp(-gs)))
}

void ts_cir_bond_pricing(
    real scalar kp,
    real scalar th,
    real scalar sig,
    real scalar lam,
    real rowvector taus,
    real rowvector a_out,
    real rowvector b_out
)
{
    real scalar kq, sig2, gamma, feller_exp, g_plus_kq, g_minus_kq, m, i, tau, g_tau, half_tau, q_val, denom, j
    real rowvector gl5_x, gl5_w

    gl5_x = (-0.906179845938664, -0.5384693101056831, 0.0, 0.5384693101056831, 0.906179845938664)
    gl5_w = (0.23692688505618908, 0.47862867049936647, 0.5688888888888889, 0.47862867049936647, 0.23692688505618908)

    kq = kp + lam
    sig2 = sig * sig
    gamma = sqrt(kq * kq + 2.0 * sig2)
    feller_exp = (2.0 * kp * th) / sig2
    if (kq >= 0.0) {
        g_plus_kq = gamma + kq
        g_minus_kq = (2.0 * sig2) / g_plus_kq
    }
    else {
        g_minus_kq = gamma - kq
        g_plus_kq = (2.0 * sig2) / g_minus_kq
    }
    m = cols(taus)
    a_out = J(1, m, 0.0)
    b_out = J(1, m, 0.0)
    for (i = 1; i <= m; i++) {
        tau = taus[i]
        g_tau = gamma * tau
        b_out[i] = ts_cir_eval_b(tau, gamma, g_plus_kq, g_minus_kq)
        if (g_tau < 0.05) {
            half_tau = 0.5 * tau
            q_val = 0.0
            for (j = 1; j <= 5; j++) {
                q_val = q_val + gl5_w[j] * ts_cir_eval_b(half_tau * (1.0 + gl5_x[j]), gamma, g_plus_kq, g_minus_kq)
            }
            a_out[i] = -kp * th * half_tau * q_val
        }
        else {
            denom = g_plus_kq + g_minus_kq * exp(-g_tau)
            a_out[i] = feller_exp * (-0.5 * g_minus_kq * tau - ln(denom / (2.0 * gamma)))
        }
    }
}

real scalar ts_cir_kalman_ll(
    real scalar kp,
    real scalar th,
    real scalar sig,
    real scalar lam,
    real scalar se,
    real rowvector taus,
    real matrix yields,
    real scalar dt,
    real scalar state_floor,
    real scalar trunc_out
)
{
    real scalar t_obs, m, r_var, inv_r, h_rinv_h, ln_det_r, const_term
    real scalar kp_dt, f_mat, f_sq, one_minus_f, c_state, sig2, q0, q1, stat_var
    real scalar r_filt, p_filt, r_pred, p_pred, r_prev, diff, p_h, alpha, inv_alpha, q_val, ll, t
    real rowvector a, b, d, h
    real matrix y_shift, e_perp
    real colvector r_hat, ssr_perp

    trunc_out = 0
    if (kp <= 0.0 || th <= 0.0 || sig <= 0.0 || se <= 0.0) return(.)
    t_obs = rows(yields)
    m = cols(yields)
    ts_cir_bond_pricing(kp, th, sig, lam, taus, a = ., b = .)
    d = -a :/ taus
    h = b :/ taus
    r_var = se * se
    inv_r = 1.0 / r_var
    h_rinv_h = quadcross(h', h') * inv_r
    if (h_rinv_h <= 0.0) return(.)
    ln_det_r = m * ln(r_var)
    const_term = m * ln(2.0 * pi()) + ln_det_r

    y_shift = yields :- d
    r_hat = (y_shift * h') :* (inv_r / h_rinv_h)
    e_perp = y_shift - r_hat * h
    ssr_perp = rowsum(e_perp :* e_perp) :* inv_r

    kp_dt = kp * dt
    f_mat = exp(-kp_dt)
    f_sq = f_mat * f_mat
    one_minus_f = -expm1(-kp_dt)
    c_state = th * one_minus_f
    sig2 = sig * sig
    q0 = th * (sig2 / (2.0 * kp)) * one_minus_f * one_minus_f
    q1 = (sig2 / kp) * f_mat * one_minus_f
    stat_var = (th * sig2) / (2.0 * kp)

    r_filt = th
    p_filt = stat_var
    ll = 0.0
    for (t = 1; t <= t_obs; t++) {
        if (t == 1) {
            r_pred = th
            p_pred = stat_var
        }
        else {
            r_prev = max((state_floor, r_filt))
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + (q0 + q1 * r_prev)
        }
        diff = r_hat[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        q_val = ssr_perp[t] + (h_rinv_h * diff * diff) * inv_alpha
        ll = ll + ln(alpha) + q_val
        r_filt = r_pred + (p_h * inv_alpha) * diff
        if (r_filt < state_floor) {
            r_filt = state_floor
            trunc_out = trunc_out + 1
        }
        p_filt = p_pred * inv_alpha
    }
    return(-0.5 * (t_obs * const_term + ll))
}

real colvector ts_cir_kalman_nll_steps(
    real scalar kp,
    real scalar th,
    real scalar sig,
    real scalar lam,
    real scalar se,
    real rowvector taus,
    real matrix yields,
    real scalar dt,
    real scalar state_floor
)
{
    real scalar t_obs, m, r_var, inv_r, h_rinv_h, ln_det_r, const_term
    real scalar kp_dt, f_mat, f_sq, one_minus_f, c_state, sig2, q0, q1, stat_var
    real scalar r_filt, p_filt, r_pred, p_pred, r_prev, diff, p_h, alpha, inv_alpha, q_val, t
    real rowvector a, b, d, h
    real matrix y_shift, e_perp
    real colvector r_hat, ssr_perp, out

    if (kp <= 0.0 || th <= 0.0 || sig <= 0.0 || se <= 0.0) return(J(0, 1, .))
    t_obs = rows(yields)
    m = cols(yields)
    ts_cir_bond_pricing(kp, th, sig, lam, taus, a = ., b = .)
    d = -a :/ taus
    h = b :/ taus
    r_var = se * se
    inv_r = 1.0 / r_var
    h_rinv_h = quadcross(h', h') * inv_r
    if (h_rinv_h <= 0.0) return(J(0, 1, .))
    ln_det_r = m * ln(r_var)
    const_term = m * ln(2.0 * pi()) + ln_det_r

    y_shift = yields :- d
    r_hat = (y_shift * h') :* (inv_r / h_rinv_h)
    e_perp = y_shift - r_hat * h
    ssr_perp = rowsum(e_perp :* e_perp) :* inv_r

    kp_dt = kp * dt
    f_mat = exp(-kp_dt)
    f_sq = f_mat * f_mat
    one_minus_f = -expm1(-kp_dt)
    c_state = th * one_minus_f
    sig2 = sig * sig
    q0 = th * (sig2 / (2.0 * kp)) * one_minus_f * one_minus_f
    q1 = (sig2 / kp) * f_mat * one_minus_f
    stat_var = (th * sig2) / (2.0 * kp)

    r_filt = th
    p_filt = stat_var
    out = J(t_obs, 1, 0.0)
    for (t = 1; t <= t_obs; t++) {
        if (t == 1) {
            r_pred = th
            p_pred = stat_var
        }
        else {
            r_prev = max((state_floor, r_filt))
            r_pred = c_state + f_mat * r_filt
            p_pred = f_sq * p_filt + (q0 + q1 * r_prev)
        }
        diff = r_hat[t] - r_pred
        p_h = p_pred * h_rinv_h
        alpha = 1.0 + p_h
        inv_alpha = 1.0 / alpha
        q_val = ssr_perp[t] + (h_rinv_h * diff * diff) * inv_alpha
        out[t] = 0.5 * (const_term + ln(alpha) + q_val)
        r_filt = max((r_pred + (p_h * inv_alpha) * diff, state_floor))
        p_filt = p_pred * inv_alpha
    }
    return(out)
}

real scalar ts_shortrate_nll_u(real colvector u, struct ShortRateCtx scalar ctx)
{
    real scalar kp, th, sig, lam, se, ll, n_trunc
    kp = ts_safe_exp(u[1])
    th = (ctx.is_cir ? ts_safe_exp(u[2]) : u[2])
    sig = ts_safe_exp(u[3])
    lam = u[4]
    se = ts_safe_exp(u[5])
    if (ctx.is_cir) {
        n_trunc = 0
        ll = ts_cir_kalman_ll(kp, th, sig, lam, se, ctx.taus, ctx.yields, ctx.dt, ctx.state_floor, n_trunc)
        ctx.last_trunc = n_trunc
    }
    else {
        ll = ts_vasicek_kalman_ll(kp, th, sig, lam, se, ctx.taus, ctx.yields, ctx.dt)
    }
    if (missing(ll)) return(.)
    return(-ll)
}

real scalar ts_shortrate_obj_grad(real colvector u, real colvector grad_out, struct ShortRateCtx scalar ctx)
{
    real scalar f0, i, h, fp, fm
    real colvector up, um
    f0 = ts_shortrate_nll_u(u, ctx)
    if (missing(f0)) {
        grad_out = J(5, 1, 0.0)
        return(.)
    }
    grad_out = J(5, 1, 0.0)
    for (i = 1; i <= 5; i++) {
        h = 1e-6 * max((1.0, abs(u[i])))
        up = u ; um = u
        up[i] = up[i] + h
        um[i] = um[i] - h
        fp = ts_shortrate_nll_u(up, ctx)
        fm = ts_shortrate_nll_u(um, ctx)
        if (missing(fp) || missing(fm)) return(.)
        grad_out[i] = (fp - fm) / (2.0 * h)
    }
    return(f0)
}

real colvector ts_shortrate_struct_nll_steps(real colvector s, struct ShortRateCtx scalar ctx)
{
    if (ctx.is_cir) {
        return(ts_cir_kalman_nll_steps(s[1], s[2], s[3], s[4], s[5], ctx.taus, ctx.yields, ctx.dt, ctx.state_floor))
    }
    return(ts_vasicek_kalman_nll_steps(s[1], s[2], s[3], s[4], s[5], ctx.taus, ctx.yields, ctx.dt))
}

struct VasicekOut scalar ts_fit_vasicek(struct PanelData scalar p, real scalar compute_se)
{
    struct VasicekOut scalar res
    struct ShortRateCtx scalar ctx
    struct BfgsOut scalar opt, best_opt
    real scalar t_obs, m, y0_mean, est_sigma, s_idx, kp, th, sig, lam, se
    real scalar kp_dt, f_mat, c_state, stat_var, q_var, r_var, h_rinv_h, t, rp, pp, alpha, g, j_gain
    real matrix starts, fitted_y, H, h_inv
    real colvector dy0, u0, pred_r, pred_p, filt_r, filt_p, smooth_r, nu, sx, diag_h
    real rowvector bond_a, bond_b, d, h, w

    t_obs = p.t_obs
    m = p.m
    y0_mean = mean(p.yields[., 1])
    dy0 = p.yields[2::t_obs, 1] - p.yields[1::(t_obs - 1), 1]
    est_sigma = min((0.15, max((0.003, sqrt(mean(dy0 :* dy0) / p.dt)))))

    starts = (
        0.15, y0_mean, est_sigma, -0.15 \
        0.45, y0_mean, est_sigma * 1.2, -0.30 \
        0.05, y0_mean, est_sigma * 0.8, -0.05
    )

    ctx.taus = p.mats_yr
    ctx.yields = p.yields
    ctx.dt = p.dt
    ctx.state_floor = 1e-8
    ctx.is_cir = 0
    ctx.last_trunc = 0

    best_opt.value = .
    for (s_idx = 1; s_idx <= rows(starts); s_idx++) {
        u0 = (ln(starts[s_idx, 1]) \ starts[s_idx, 2] \ ln(starts[s_idx, 3]) \ starts[s_idx, 4] \ ln(0.003))
        opt = ts_bfgs_minimize(&ts_shortrate_obj_grad(), u0, ctx, 500, 1e-8)
        if (!missing(opt.value) && (missing(best_opt.value) || opt.value < best_opt.value)) {
            best_opt = opt
        }
    }

    kp = ts_safe_exp(best_opt.x[1])
    th = best_opt.x[2]
    sig = ts_safe_exp(best_opt.x[3])
    lam = best_opt.x[4]
    se = ts_safe_exp(best_opt.x[5])

    res.log_lik = ts_vasicek_kalman_ll(kp, th, sig, lam, se, p.mats_yr, p.yields, p.dt)
    ts_vasicek_bond_pricing(kp, th, sig, lam, p.mats_yr, bond_a = ., bond_b = .)

    /* RTS smoother for yield_rmse */
    d = -bond_a :/ p.mats_yr
    h = bond_b :/ p.mats_yr
    r_var = se * se
    w = h :/ r_var
    h_rinv_h = quadcross(h', w')
    kp_dt = kp * p.dt
    f_mat = exp(-kp_dt)
    c_state = th * (-expm1(-kp_dt))
    stat_var = (sig * sig) / (2.0 * kp)
    q_var = stat_var * (-expm1(-2.0 * kp_dt))

    pred_r = J(t_obs, 1, 0.0)
    pred_p = J(t_obs, 1, 0.0)
    filt_r = J(t_obs, 1, 0.0)
    filt_p = J(t_obs, 1, 0.0)
    for (t = 1; t <= t_obs; t++) {
        rp = (t == 1 ? th : c_state + f_mat * filt_r[t - 1])
        pp = (t == 1 ? stat_var : f_mat * f_mat * filt_p[t - 1] + q_var)
        pred_r[t] = rp
        pred_p[t] = pp
        nu = p.yields[t, .]' - d' - h' * rp
        alpha = 1.0 + pp * h_rinv_h
        g = pp / alpha
        filt_r[t] = rp + g * quadcross(w', nu)
        filt_p[t] = g
    }
    smooth_r = filt_r
    for (t = t_obs - 1; t >= 1; t--) {
        j_gain = (pred_p[t + 1] > 1e-30 ? (f_mat * filt_p[t]) / pred_p[t + 1] : 0.0)
        smooth_r[t] = filt_r[t] + j_gain * (smooth_r[t + 1] - pred_r[t + 1])
    }
    fitted_y = J(t_obs, 1, d) + smooth_r * h

    res.n_obs = t_obs
    res.n_maturities = m
    res.kappa_p = kp
    res.theta_p = th
    res.sigma = sig
    res.lambda = lam
    res.measurement_error_std = J(1, m, se)
    res.aic = 10.0 - 2.0 * res.log_lik
    res.bic = 5.0 * ln(t_obs) - 2.0 * res.log_lik
    res.yield_rmse = sqrt(sum((p.yields - fitted_y) :* (p.yields - fitted_y)) / (t_obs * m))
    res.iterations = best_opt.iterations
    res.status = best_opt.status
    res.bond_a = bond_a
    res.bond_b = bond_b

    res.has_se = 0
    res.standard_errors = J(0, 1, 0.0)
    if (compute_se) {
        sx = (kp \ th \ sig \ lam \ se)
        H = ts_central_hessian_steps(&ts_shortrate_struct_nll_steps(), sx, ctx)
        if (!hasmissing(H)) {
            h_inv = luinv(H)
            if (!hasmissing(h_inv)) {
                diag_h = diagonal(h_inv)
                res.standard_errors = sqrt(rowmax((diag_h, J(rows(diag_h), 1, 0.0))))
                res.has_se = 1
            }
        }
    }
    return(res)
}

struct CirOut scalar ts_fit_cir(struct PanelData scalar p, real scalar compute_se)
{
    struct CirOut scalar res
    struct ShortRateCtx scalar ctx
    struct BfgsOut scalar opt, best_opt
    real scalar t_obs, m, theta0, s_idx, kp, th, sig, lam, se, trunc_count, state_floor
    real scalar kp_dt, f_mat, one_minus_f, c_state, sig2, q0, q1, stat_var, r_var, h_rinv_h
    real scalar t, rp, pp, r_prev, alpha, g, j_gain
    real matrix starts, fitted_y, H, h_inv
    real colvector u0, pred_r, pred_p, filt_r, filt_p, smooth_r, nu, sx, diag_h
    real rowvector bond_a, bond_b, d, h, w

    t_obs = p.t_obs
    m = p.m
    state_floor = 1e-8
    theta0 = min((0.25, max((0.005, mean(rowmax((p.yields[., 1], J(t_obs, 1, 1e-4))))))))

    starts = (
        0.20, theta0, 0.08, -0.05 \
        0.50, theta0, 0.12, -0.10 \
        0.08, theta0, 0.05, -0.02
    )

    ctx.taus = p.mats_yr
    ctx.yields = p.yields
    ctx.dt = p.dt
    ctx.state_floor = state_floor
    ctx.is_cir = 1
    ctx.last_trunc = 0

    best_opt.value = .
    for (s_idx = 1; s_idx <= rows(starts); s_idx++) {
        u0 = (ln(starts[s_idx, 1]) \ ln(starts[s_idx, 2]) \ ln(starts[s_idx, 3]) \ starts[s_idx, 4] \ ln(0.003))
        opt = ts_bfgs_minimize(&ts_shortrate_obj_grad(), u0, ctx, 500, 1e-8)
        if (!missing(opt.value) && (missing(best_opt.value) || opt.value < best_opt.value)) {
            best_opt = opt
        }
    }

    kp = ts_safe_exp(best_opt.x[1])
    th = ts_safe_exp(best_opt.x[2])
    sig = ts_safe_exp(best_opt.x[3])
    lam = best_opt.x[4]
    se = ts_safe_exp(best_opt.x[5])

    trunc_count = 0
    res.log_lik = ts_cir_kalman_ll(kp, th, sig, lam, se, p.mats_yr, p.yields, p.dt, state_floor, trunc_count)
    ts_cir_bond_pricing(kp, th, sig, lam, p.mats_yr, bond_a = ., bond_b = .)

    /* RTS smoother for yield_rmse */
    d = -bond_a :/ p.mats_yr
    h = bond_b :/ p.mats_yr
    r_var = se * se
    w = h :/ r_var
    h_rinv_h = quadcross(h', w')
    kp_dt = kp * p.dt
    f_mat = exp(-kp_dt)
    one_minus_f = -expm1(-kp_dt)
    c_state = th * one_minus_f
    sig2 = sig * sig
    q0 = th * (sig2 / (2.0 * kp)) * one_minus_f * one_minus_f
    q1 = (sig2 / kp) * f_mat * one_minus_f
    stat_var = (th * sig2) / (2.0 * kp)

    pred_r = J(t_obs, 1, 0.0)
    pred_p = J(t_obs, 1, 0.0)
    filt_r = J(t_obs, 1, 0.0)
    filt_p = J(t_obs, 1, 0.0)
    for (t = 1; t <= t_obs; t++) {
        if (t == 1) {
            rp = th
            pp = stat_var
        }
        else {
            r_prev = max((filt_r[t - 1], state_floor))
            rp = c_state + f_mat * filt_r[t - 1]
            pp = f_mat * f_mat * filt_p[t - 1] + (q0 + q1 * r_prev)
        }
        pred_r[t] = rp
        pred_p[t] = pp
        nu = p.yields[t, .]' - d' - h' * rp
        alpha = 1.0 + pp * h_rinv_h
        g = pp / alpha
        filt_r[t] = max((rp + g * quadcross(w', nu), state_floor))
        filt_p[t] = g
    }
    smooth_r = filt_r
    for (t = t_obs - 1; t >= 1; t--) {
        j_gain = (pred_p[t + 1] > 1e-30 ? (f_mat * filt_p[t]) / pred_p[t + 1] : 0.0)
        smooth_r[t] = max((filt_r[t] + j_gain * (smooth_r[t + 1] - pred_r[t + 1]), state_floor))
    }
    fitted_y = J(t_obs, 1, d) + smooth_r * h

    res.n_obs = t_obs
    res.n_maturities = m
    res.kappa_p = kp
    res.theta_p = th
    res.sigma = sig
    res.lambda = lam
    res.feller_ratio = (2.0 * kp * th) / (sig * sig)
    res.measurement_error_std = J(1, m, se)
    res.aic = 10.0 - 2.0 * res.log_lik
    res.bic = 5.0 * ln(t_obs) - 2.0 * res.log_lik
    res.yield_rmse = sqrt(sum((p.yields - fitted_y) :* (p.yields - fitted_y)) / (t_obs * m))
    res.truncation_count = trunc_count
    res.iterations = best_opt.iterations
    res.status = best_opt.status
    res.bond_a = bond_a
    res.bond_b = bond_b

    res.has_se = 0
    res.standard_errors = J(0, 1, 0.0)
    if (compute_se) {
        sx = (kp \ th \ sig \ lam \ se)
        H = ts_central_hessian_steps(&ts_shortrate_struct_nll_steps(), sx, ctx)
        if (!hasmissing(H)) {
            h_inv = luinv(H)
            if (!hasmissing(h_inv)) {
                diag_h = diagonal(h_inv)
                res.standard_errors = sqrt(rowmax((diag_h, J(rows(diag_h), 1, 0.0))))
                res.has_se = 1
            }
        }
    }
    return(res)
}

/* -------------------------------------------------------------------------
 * JSON Emission for ACM, JSZ, Vasicek, CIR
 * ------------------------------------------------------------------------- */
void ts_jb_write_acm(struct JsonBuf scalar jb, string scalar indent, string scalar key, struct AcmOut scalar a, string scalar comma)
{
    string scalar sub
    sub = indent + "  "
    ts_jb_add(jb, indent + ts_json_str(key) + ": {")
    ts_jb_add(jb, sub + ts_json_str("model") + ": " + ts_json_str("acm") + ",")
    ts_jb_add(jb, sub + ts_json_str("n_obs") + ": " + ts_json_int(a.n_obs) + ",")
    ts_jb_add(jb, sub + ts_json_str("n_maturities") + ": " + ts_json_int(a.n_maturities) + ",")
    ts_jb_add(jb, sub + ts_json_str("n_factors") + ": " + ts_json_int(a.n_factors) + ",")
    ts_jb_add(jb, sub + ts_json_str("max_maturity_periods") + ": " + ts_json_int(a.max_maturity_periods) + ",")
    ts_jb_write_vec(jb, sub, "mu", a.mu', ",")
    ts_jb_write_mat(jb, sub, "phi", a.phi, ",")
    ts_jb_write_mat(jb, sub, "sigma", a.sigma, ",")
    ts_jb_add(jb, sub + ts_json_str("spectral_radius") + ": " + ts_json_num(a.spectral_radius) + ",")
    ts_jb_add(jb, sub + ts_json_str("delta_0") + ": " + ts_json_num(a.delta_0) + ",")
    ts_jb_write_vec(jb, sub, "delta_1", a.delta_1', ",")
    ts_jb_add(jb, sub + ts_json_str("short_rate_variance") + ": " + ts_json_num(a.short_rate_variance) + ",")
    ts_jb_write_int_vec(jb, sub, "return_maturities_periods", a.return_maturities_periods, ",")
    ts_jb_write_vec(jb, sub, "intercept_a", a.intercept_a', ",")
    ts_jb_write_mat(jb, sub, "beta", a.beta, ",")
    ts_jb_write_mat(jb, sub, "slope_c", a.slope_c, ",")
    ts_jb_add(jb, sub + ts_json_str("sigma_sq") + ": " + ts_json_num(a.sigma_sq) + ",")
    ts_jb_write_vec(jb, sub, "step2_r_squared", a.step2_r_squared', ",")
    ts_jb_write_vec(jb, sub, "lambda_0", a.lambda_0', ",")
    ts_jb_write_mat(jb, sub, "lambda_1", a.lambda_1, ",")
    ts_jb_write_vec(jb, sub, "mu_q", a.mu_q', ",")
    ts_jb_write_mat(jb, sub, "phi_q", a.phi_q, ",")
    ts_jb_write_vec(jb, sub, "se_lambda_0", a.se_lambda_0', ",")
    ts_jb_write_mat(jb, sub, "se_lambda_1", a.se_lambda_1, ",")
    ts_jb_write_vec(jb, sub, "z_lambda_0", a.z_lambda_0', ",")
    ts_jb_write_vec(jb, sub, "p_lambda_0", a.p_lambda_0', ",")
    ts_jb_write_mat(jb, sub, "cov_lambda", a.cov_lambda, ",")
    ts_jb_add(jb, sub + ts_json_str("wald_joint") + ": " + ts_json_num(a.wald_joint) + ",")
    ts_jb_add(jb, sub + ts_json_str("wald_joint_p") + ": " + ts_json_num(a.wald_joint_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("wald_lambda_0") + ": " + ts_json_num(a.wald_lambda_0) + ",")
    ts_jb_add(jb, sub + ts_json_str("wald_lambda_0_p") + ": " + ts_json_num(a.wald_lambda_0_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("wald_lambda_1") + ": " + ts_json_num(a.wald_lambda_1) + ",")
    ts_jb_add(jb, sub + ts_json_str("wald_lambda_1_p") + ": " + ts_json_num(a.wald_lambda_1_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("yield_rmse") + ": " + ts_json_num(a.yield_rmse) + ",")
    ts_jb_add(jb, sub + ts_json_str("first_date") + ": " + ts_json_str(a.first_date) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_date") + ": " + ts_json_str(a.last_date) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_max_mat_yield") + ": " + ts_json_num(a.last_max_mat_yield) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_max_mat_rf") + ": " + ts_json_num(a.last_max_mat_rf) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_max_mat_tp") + ": " + ts_json_num(a.last_max_mat_tp) + ",")
    ts_jb_write_vec(jb, sub, "a_n", a.a_n', ",")
    ts_jb_write_mat(jb, sub, "b_n", a.b_n, ",")
    ts_jb_write_vec(jb, sub, "a_n_rf", a.a_n_rf', ",")
    ts_jb_write_mat(jb, sub, "b_n_rf", a.b_n_rf, ",")
    ts_jb_write_vec(jb, sub, "a_n_eh", a.a_n_eh', ",")
    ts_jb_write_vec(jb, sub, "obs_last_fitted_yields", a.obs_last_fitted_yields, ",")
    ts_jb_write_vec(jb, sub, "obs_last_risk_neutral_yields", a.obs_last_risk_neutral_yields, ",")
    ts_jb_write_vec(jb, sub, "obs_first_term_premia", a.obs_first_term_premia, ",")
    ts_jb_write_vec(jb, sub, "obs_last_term_premia", a.obs_last_term_premia, "")
    ts_jb_add(jb, indent + "}" + comma)
}

void ts_jb_write_jsz(struct JsonBuf scalar jb, string scalar indent, string scalar key, struct JszOut scalar j, string scalar comma)
{
    string scalar sub, tail
    sub = indent + "  "
    ts_jb_add(jb, indent + ts_json_str(key) + ": {")
    ts_jb_add(jb, sub + ts_json_str("model") + ": " + ts_json_str("jsz") + ",")
    ts_jb_add(jb, sub + ts_json_str("n_obs") + ": " + ts_json_int(j.n_obs) + ",")
    ts_jb_add(jb, sub + ts_json_str("n_maturities") + ": " + ts_json_int(j.n_maturities) + ",")
    ts_jb_add(jb, sub + ts_json_str("n_factors") + ": " + ts_json_int(j.n_factors) + ",")
    ts_jb_write_vec(jb, sub, "lambda_q", j.lambda_q', ",")
    ts_jb_add(jb, sub + ts_json_str("k_inf_q") + ": " + ts_json_num(j.k_inf_q) + ",")
    ts_jb_add(jb, sub + ts_json_str("r_inf_q") + ": " + ts_json_num(j.r_inf_q) + ",")
    ts_jb_add(jb, sub + ts_json_str("sigma_e") + ": " + ts_json_num(j.sigma_e) + ",")
    ts_jb_write_mat(jb, sub, "omega_p", j.omega_p, ",")
    ts_jb_write_vec(jb, sub, "k0_p", j.k0_p', ",")
    ts_jb_write_mat(jb, sub, "k1_p", j.k1_p, ",")
    ts_jb_write_vec(jb, sub, "k0_q", j.k0_q', ",")
    ts_jb_write_mat(jb, sub, "k1_q", j.k1_q, ",")
    ts_jb_write_vec(jb, sub, "lambda_0p", j.lambda_0p', ",")
    ts_jb_write_mat(jb, sub, "lambda_1p", j.lambda_1p, ",")
    ts_jb_add(jb, sub + ts_json_str("rho_0p") + ": " + ts_json_num(j.rho_0p) + ",")
    ts_jb_write_vec(jb, sub, "rho_1p", j.rho_1p', ",")
    ts_jb_add(jb, sub + ts_json_str("total_log_lik") + ": " + ts_json_num(j.total_log_lik) + ",")
    ts_jb_add(jb, sub + ts_json_str("log_lik_p") + ": " + ts_json_num(j.log_lik_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("log_lik_q") + ": " + ts_json_num(j.log_lik_q) + ",")
    ts_jb_add(jb, sub + ts_json_str("aic") + ": " + ts_json_num(j.aic) + ",")
    ts_jb_add(jb, sub + ts_json_str("bic") + ": " + ts_json_num(j.bic) + ",")
    ts_jb_add(jb, sub + ts_json_str("yield_rmse") + ": " + ts_json_num(j.yield_rmse) + ",")
    ts_jb_add(jb, sub + ts_json_str("iterations") + ": " + ts_json_int(j.iterations) + ",")
    ts_jb_add(jb, sub + ts_json_str("status") + ": " + ts_json_str(j.status) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_max_mat_yield") + ": " + ts_json_num(j.last_max_mat_yield) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_max_mat_rf") + ": " + ts_json_num(j.last_max_mat_rf) + ",")
    ts_jb_add(jb, sub + ts_json_str("last_max_mat_tp") + ": " + ts_json_num(j.last_max_mat_tp) + ",")
    ts_jb_write_vec(jb, sub, "a_p_obs", j.a_p_obs', ",")
    ts_jb_write_mat(jb, sub, "b_p_obs", j.b_p_obs, ",")
    ts_jb_write_vec(jb, sub, "a_p_rf_obs", j.a_p_rf_obs', ",")
    tail = (j.has_se ? "," : "")
    ts_jb_write_mat(jb, sub, "b_p_rf_obs", j.b_p_rf_obs, tail)
    if (j.has_se) {
        ts_jb_write_vec(jb, sub, "standard_errors", j.standard_errors', "")
    }
    ts_jb_add(jb, indent + "}" + comma)
}

void ts_jb_write_vasicek(struct JsonBuf scalar jb, string scalar indent, string scalar key, struct VasicekOut scalar v, string scalar comma)
{
    string scalar sub, tail
    sub = indent + "  "
    ts_jb_add(jb, indent + ts_json_str(key) + ": {")
    ts_jb_add(jb, sub + ts_json_str("model") + ": " + ts_json_str("vasicek") + ",")
    ts_jb_add(jb, sub + ts_json_str("n_obs") + ": " + ts_json_int(v.n_obs) + ",")
    ts_jb_add(jb, sub + ts_json_str("n_maturities") + ": " + ts_json_int(v.n_maturities) + ",")
    ts_jb_add(jb, sub + ts_json_str("kappa_p") + ": " + ts_json_num(v.kappa_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("theta_p") + ": " + ts_json_num(v.theta_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("sigma") + ": " + ts_json_num(v.sigma) + ",")
    ts_jb_add(jb, sub + ts_json_str("lambda") + ": " + ts_json_num(v.lambda) + ",")
    ts_jb_write_vec(jb, sub, "measurement_error_std", v.measurement_error_std, ",")
    ts_jb_add(jb, sub + ts_json_str("log_lik") + ": " + ts_json_num(v.log_lik) + ",")
    ts_jb_add(jb, sub + ts_json_str("aic") + ": " + ts_json_num(v.aic) + ",")
    ts_jb_add(jb, sub + ts_json_str("bic") + ": " + ts_json_num(v.bic) + ",")
    ts_jb_add(jb, sub + ts_json_str("yield_rmse") + ": " + ts_json_num(v.yield_rmse) + ",")
    ts_jb_add(jb, sub + ts_json_str("iterations") + ": " + ts_json_int(v.iterations) + ",")
    ts_jb_add(jb, sub + ts_json_str("status") + ": " + ts_json_str(v.status) + ",")
    ts_jb_write_vec(jb, sub, "bond_a", v.bond_a, ",")
    tail = (v.has_se ? "," : "")
    ts_jb_write_vec(jb, sub, "bond_b", v.bond_b, tail)
    if (v.has_se) {
        ts_jb_write_vec(jb, sub, "standard_errors", v.standard_errors', "")
    }
    ts_jb_add(jb, indent + "}" + comma)
}

void ts_jb_write_cir(struct JsonBuf scalar jb, string scalar indent, string scalar key, struct CirOut scalar c, string scalar comma)
{
    string scalar sub, tail
    sub = indent + "  "
    ts_jb_add(jb, indent + ts_json_str(key) + ": {")
    ts_jb_add(jb, sub + ts_json_str("model") + ": " + ts_json_str("cir") + ",")
    ts_jb_add(jb, sub + ts_json_str("n_obs") + ": " + ts_json_int(c.n_obs) + ",")
    ts_jb_add(jb, sub + ts_json_str("n_maturities") + ": " + ts_json_int(c.n_maturities) + ",")
    ts_jb_add(jb, sub + ts_json_str("kappa_p") + ": " + ts_json_num(c.kappa_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("theta_p") + ": " + ts_json_num(c.theta_p) + ",")
    ts_jb_add(jb, sub + ts_json_str("sigma") + ": " + ts_json_num(c.sigma) + ",")
    ts_jb_add(jb, sub + ts_json_str("lambda") + ": " + ts_json_num(c.lambda) + ",")
    ts_jb_add(jb, sub + ts_json_str("feller_ratio") + ": " + ts_json_num(c.feller_ratio) + ",")
    ts_jb_write_vec(jb, sub, "measurement_error_std", c.measurement_error_std, ",")
    ts_jb_add(jb, sub + ts_json_str("log_lik") + ": " + ts_json_num(c.log_lik) + ",")
    ts_jb_add(jb, sub + ts_json_str("aic") + ": " + ts_json_num(c.aic) + ",")
    ts_jb_add(jb, sub + ts_json_str("bic") + ": " + ts_json_num(c.bic) + ",")
    ts_jb_add(jb, sub + ts_json_str("yield_rmse") + ": " + ts_json_num(c.yield_rmse) + ",")
    ts_jb_add(jb, sub + ts_json_str("truncation_count") + ": " + ts_json_int(c.truncation_count) + ",")
    ts_jb_add(jb, sub + ts_json_str("iterations") + ": " + ts_json_int(c.iterations) + ",")
    ts_jb_add(jb, sub + ts_json_str("status") + ": " + ts_json_str(c.status) + ",")
    ts_jb_write_vec(jb, sub, "bond_a", c.bond_a, ",")
    tail = (c.has_se ? "," : "")
    ts_jb_write_vec(jb, sub, "bond_b", c.bond_b, tail)
    if (c.has_se) {
        ts_jb_write_vec(jb, sub, "standard_errors", c.standard_errors', "")
    }
    ts_jb_add(jb, indent + "}" + comma)
}

real scalar ts_median_row(real rowvector v)
{
    real colvector sv
    real scalar n
    n = cols(v)
    sv = sort(v', 1)
    if (mod(n, 2) == 1) return(sv[(n + 1) / 2])
    return(0.5 * (sv[n / 2] + sv[n / 2 + 1]))
}

void ts_prepare_builtin_acm_vars(struct AcmOut scalar a)
{
    real scalar t_trans, n_ret, k, i, j
    t_trans = a.n_obs - 1
    n_ret = cols(a.return_maturities_periods)
    k = a.n_factors

    for (j = 1; j <= k; j++) {
        st_store((1::t_trans), st_addvar("double", "_ts_fplus" + strofreal(j)), a.x_factors[2::a.n_obs, j])
    }
    for (j = 1; j <= k; j++) {
        st_store((1::t_trans), st_addvar("double", "_ts_flag" + strofreal(j)), a.x_factors[1::t_trans, j])
    }
    for (j = 1; j <= k; j++) {
        st_store((1::t_trans), st_addvar("double", "_ts_v" + strofreal(j)), a.v_hat_t[., j])
    }
    st_store((1::t_trans), st_addvar("double", "_ts_r"), a.short_rates[1::t_trans])
    for (i = 1; i <= n_ret; i++) {
        st_store((1::t_trans), st_addvar("double", "_ts_rx" + strofreal(i)), a.rx[i, .]')
    }
}

void ts_append_scale_run(
    real rowvector tot,
    real rowvector acm,
    real rowvector jsz,
    real rowvector vas,
    real rowvector cir
)
{
    tot = (tot, st_numscalar("_r_tot"))
    acm = (acm, st_numscalar("_r_acm"))
    jsz = (jsz, st_numscalar("_r_jsz"))
    vas = (vas, st_numscalar("_r_vas"))
    cir = (cir, st_numscalar("_r_cir"))
}

void ts_prepare_builtin_step3_vars(struct AcmOut scalar a)
{
    real scalar k, j
    k = a.n_factors
    for (j = 1; j <= k; j++) {
        st_store(., st_addvar("double", "_ts_b" + strofreal(j)), a.beta[j, .]')
    }
    for (j = 1; j <= k; j++) {
        st_store(., st_addvar("double", "_ts_c" + strofreal(j)), a.slope_c[., j])
    }
    st_store(., st_addvar("double", "_ts_atilde"), a.a_tilde)
}

end

* ---------------------------------------------------------------------------
* 2. Stata Helper Programs (Dataset Loading & Built-in `regress`/`pca` Check)
* ---------------------------------------------------------------------------
program define ts_load_current_panel
    args panel_sym
    local date_v ""
    local yvars ""
    local ylabels ""
    local ny = 0
    foreach v of varlist _all {
        local ty : type `v'
        if substr("`ty'", 1, 3) == "str" & "`date_v'" == "" {
            local date_v "`v'"
        }
        else {
            local lbl : variable label `v'
            if `"`lbl'"' == "" {
                local lbl "`v'"
            }
            local yvars "`yvars' `v'"
            local ++ny
            mata: st_local("_unused", "")
        }
    }
    mata: _ts_yvars = tokens(st_local("yvars"))
    mata: _ts_ylabels = J(1, `ny', "")
    local idx = 0
    foreach v of local yvars {
        local ++idx
        local lbl : variable label `v'
        if `"`lbl'"' == "" {
            local lbl "`v'"
        }
        mata: _ts_ylabels[`idx'] = st_local("lbl")
    }
    mata: `panel_sym' = ts_load_panel_from_stata(st_local("date_v"), _ts_yvars, _ts_ylabels)
end

program define ts_verify_builtin_acm_regress
    args acm_sym
    preserve
    clear
    mata: st_local("_n_obs", strofreal(`acm_sym'.n_obs))
    mata: st_local("_k", strofreal(`acm_sym'.n_factors))
    mata: st_local("_n_ret", strofreal(cols(`acm_sym'.return_maturities_periods)))
    local t_trans = `_n_obs' - 1
    quietly set obs `t_trans'
    mata: ts_prepare_builtin_acm_vars(`acm_sym')

    local max_step1 = 0.0
    forvalues j = 1/`_k' {
        quietly regress _ts_fplus`j' _ts_flag1-_ts_flag`_k'
        mata: _ts_eb = st_matrix("e(b)")
        mata: _ts_ref = (`acm_sym'.phi[`j', .], `acm_sym'.mu[`j'])
        mata: st_numscalar("_d1", max(abs(_ts_eb - _ts_ref)))
        if scalar(_d1) > `max_step1' local max_step1 = scalar(_d1)
    }

    quietly regress _ts_r _ts_flag1-_ts_flag`_k'
    mata: _ts_eb = st_matrix("e(b)")
    mata: _ts_ref = (`acm_sym'.delta_1', `acm_sym'.delta_0)
    mata: st_numscalar("_d_sr", max(abs(_ts_eb - _ts_ref)))
    if scalar(_d_sr) > `max_step1' local max_step1 = scalar(_d_sr)

    local max_step2 = 0.0
    forvalues i = 1/`_n_ret' {
        quietly regress _ts_rx`i' _ts_v1-_ts_v`_k' _ts_flag1-_ts_flag`_k'
        mata: _ts_eb = st_matrix("e(b)")
        mata: _ts_ref = (`acm_sym'.beta[., `i']', `acm_sym'.slope_c[`i', .], `acm_sym'.intercept_a[`i'])
        mata: st_numscalar("_d2", max(abs(_ts_eb - _ts_ref)))
        if scalar(_d2) > `max_step2' local max_step2 = scalar(_d2)
    }

    * Step 3 cross-sectional OLS via built-in Stata `regress`
    clear
    quietly set obs `_n_ret'
    mata: ts_prepare_builtin_step3_vars(`acm_sym')
    local max_step3 = 0.0
    quietly regress _ts_atilde _ts_b1-_ts_b`_k', noconstant
    mata: _ts_eb = st_matrix("e(b)")'
    mata: st_numscalar("_d3_0", max(abs(_ts_eb - `acm_sym'.lambda_0)))
    if scalar(_d3_0) > `max_step3' local max_step3 = scalar(_d3_0)
    forvalues j = 1/`_k' {
        quietly regress _ts_c`j' _ts_b1-_ts_b`_k', noconstant
        mata: _ts_eb = st_matrix("e(b)")'
        mata: st_numscalar("_d3_c", max(abs(_ts_eb - `acm_sym'.lambda_1[., `j'])))
        if scalar(_d3_c) > `max_step3' local max_step3 = scalar(_d3_c)
    }

    scalar _chk_step1_diff = `max_step1'
    scalar _chk_step2_diff = `max_step2'
    scalar _chk_step3_diff = `max_step3'
    restore
end

* ---------------------------------------------------------------------------
* 3. Run Parity Suite on benchmarks/data/parity.csv
* ---------------------------------------------------------------------------
timer on 91
import delimited using "benchmarks/data/parity.csv", clear varnames(1) asdouble case(preserve)
ts_load_current_panel _par_panel
timer off 91
quietly timer list 91
scalar _par_load_ms = r(t91) * 1000.0

* Built-in Stata `pca` covariance sanity check outside timing
quietly ds, has(type numeric)
quietly pca `r(varlist)', covariance components(5)
mata:
_ev_st = st_matrix("e(Ev)")
_pca_tmp = ts_extract_pca(_par_panel.yields, 5)
_par_pca_ev_diff = max(abs(_ev_st[1, 1::5]' - _pca_tmp.eigenvalues[1::5]))
st_numscalar("_chk_pca_ev_diff", _par_pca_ev_diff)
end

timer on 1
timer on 11
mata: _par_acm = ts_fit_acm(_par_panel, 5, 120)
timer off 11

timer on 12
mata: _par_jsz = ts_fit_jsz(_par_panel, 3, 120, 1)
timer off 12

timer on 13
mata: _par_vas = ts_fit_vasicek(_par_panel, 1)
timer off 13

timer on 14
mata: _par_cir = ts_fit_cir(_par_panel, 1)
timer off 14
timer off 1

* Built-in `regress` verification on parity panel (outside timing loop for fairness)
ts_verify_builtin_acm_regress _par_acm

quietly timer list 1
scalar _par_ms = r(t1) * 1000.0
quietly timer list 11
scalar _par_acm_ms = r(t11) * 1000.0
quietly timer list 12
scalar _par_jsz_ms = r(t12) * 1000.0
quietly timer list 13
scalar _par_vas_ms = r(t13) * 1000.0
quietly timer list 14
scalar _par_cir_ms = r(t14) * 1000.0

scalar _par_step1_diff = scalar(_chk_step1_diff)
scalar _par_step2_diff = scalar(_chk_step2_diff)
scalar _par_step3_diff = scalar(_chk_step3_diff)
scalar _par_pca_diff = scalar(_chk_pca_ev_diff)

* ---------------------------------------------------------------------------
* 4. Run Scale Suite on benchmarks/data/scale.csv
* ---------------------------------------------------------------------------
timer on 92
import delimited using "benchmarks/data/scale.csv", clear varnames(1) asdouble case(preserve)
ts_load_current_panel _scl_panel
timer off 92
quietly timer list 92
scalar _scl_load_ms = r(t92) * 1000.0

mata:
_scl_runs_tot = J(1, 0, 0.0)
_scl_runs_acm = J(1, 0, 0.0)
_scl_runs_jsz = J(1, 0, 0.0)
_scl_runs_vas = J(1, 0, 0.0)
_scl_runs_cir = J(1, 0, 0.0)
end

local _scale_note "Full uncapped 4,000x10 scale panel, 3 iterations"
timer on 99
forvalues rep = 1/3 {
    timer clear 2
    timer clear 21
    timer clear 22
    timer clear 23
    timer clear 24

    timer on 2
    timer on 21
    mata: _scl_acm = ts_fit_acm(_scl_panel, 5, 120)
    timer off 21

    timer on 22
    mata: _scl_jsz = ts_fit_jsz(_scl_panel, 3, 120, 1)
    timer off 22

    timer on 23
    mata: _scl_vas = ts_fit_vasicek(_scl_panel, 1)
    timer off 23

    timer on 24
    mata: _scl_cir = ts_fit_cir(_scl_panel, 1)
    timer off 24
    timer off 2

    quietly timer list 2
    scalar _r_tot = r(t2) * 1000.0
    quietly timer list 21
    scalar _r_acm = r(t21) * 1000.0
    quietly timer list 22
    scalar _r_jsz = r(t22) * 1000.0
    quietly timer list 23
    scalar _r_vas = r(t23) * 1000.0
    quietly timer list 24
    scalar _r_cir = r(t24) * 1000.0

    mata: ts_append_scale_run(_scl_runs_tot, _scl_runs_acm, _scl_runs_jsz, _scl_runs_vas, _scl_runs_cir)

    timer off 99
    quietly timer list 99
    local _elap_s = r(t99)
    timer on 99
    if `rep' == 1 & scalar(_r_tot) > 15000.0 {
        local _scale_note "Capped at 1 scale iteration (single run exceeded 15s threshold to stay within 60s budget)"
        continue, break
    }
    if `rep' == 2 & `_elap_s' > 35.0 {
        local _scale_note "Capped at 2 scale iterations (cumulative scale elapsed exceeded 35s threshold)"
        continue, break
    }
}

* Built-in `regress` verification on scale panel (outside warm timing loop)
ts_verify_builtin_acm_regress _scl_acm
scalar _scl_step1_diff = scalar(_chk_step1_diff)
scalar _scl_step2_diff = scalar(_chk_step2_diff)
scalar _scl_step3_diff = scalar(_chk_step3_diff)

mata:
st_numscalar("_scl_ms_median", ts_median_row(_scl_runs_tot))
st_numscalar("_scl_acm_med", ts_median_row(_scl_runs_acm))
st_numscalar("_scl_jsz_med", ts_median_row(_scl_runs_jsz))
st_numscalar("_scl_vas_med", ts_median_row(_scl_runs_vas))
st_numscalar("_scl_cir_med", ts_median_row(_scl_runs_cir))
end

* ---------------------------------------------------------------------------
* 5. Assemble Valid JSON & Write to benchmarks/stata_results.json
* ---------------------------------------------------------------------------
local _st_ver = strtrim(string(c(stata_version), "%9.1f"))
local _st_ed "`c(edition_real)'"

mata:
_jb = JsonBuf()
ts_jb_init(_jb)
ts_jb_add(_jb, "{")
ts_jb_add(_jb, "  " + ts_json_str("engine") + ": " + ts_json_str("StataNow 19.5 SE") + ",")
ts_jb_add(_jb, "  " + ts_json_str("stata_version") + ": " + ts_json_str(st_local("_st_ver")) + ",")
ts_jb_add(_jb, "  " + ts_json_str("stata_edition") + ": " + ts_json_str(st_local("_st_ed")) + ",")
ts_jb_add(_jb, "  " + ts_json_str("compute_se") + ": true,")
ts_jb_add(_jb, "  " + ts_json_str("parity_ms") + ": " + ts_json_num(st_numscalar("_par_ms")) + ",")
ts_jb_add(_jb, "  " + ts_json_str("parity_load_ms") + ": " + ts_json_num(st_numscalar("_par_load_ms")) + ",")
ts_jb_add(_jb, "  " + ts_json_str("parity_per_model_ms") + ": {")
ts_jb_add(_jb, "    " + ts_json_str("acm") + ": " + ts_json_num(st_numscalar("_par_acm_ms")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("jsz") + ": " + ts_json_num(st_numscalar("_par_jsz_ms")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("vasicek") + ": " + ts_json_num(st_numscalar("_par_vas_ms")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("cir") + ": " + ts_json_num(st_numscalar("_par_cir_ms")))
ts_jb_add(_jb, "  },")
ts_jb_add(_jb, "  " + ts_json_str("scale_ms_median") + ": " + ts_json_num(st_numscalar("_scl_ms_median")) + ",")
ts_jb_add(_jb, "  " + ts_json_str("scale_load_ms") + ": " + ts_json_num(st_numscalar("_scl_load_ms")) + ",")
ts_jb_write_vec(_jb, "  ", "scale_runs_ms", _scl_runs_tot, ",")
ts_jb_add(_jb, "  " + ts_json_str("scale_per_model_ms") + ": {")
ts_jb_add(_jb, "    " + ts_json_str("acm") + ": " + ts_json_num(st_numscalar("_scl_acm_med")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("jsz") + ": " + ts_json_num(st_numscalar("_scl_jsz_med")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("vasicek") + ": " + ts_json_num(st_numscalar("_scl_vas_med")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("cir") + ": " + ts_json_num(st_numscalar("_scl_cir_med")))
ts_jb_add(_jb, "  },")
ts_jb_add(_jb, "  " + ts_json_str("scale_n") + ": " + ts_json_int(_scl_panel.t_obs) + ",")
ts_jb_add(_jb, "  " + ts_json_str("scale_m") + ": " + ts_json_int(_scl_panel.m) + ",")
ts_jb_add(_jb, "  " + ts_json_str("scale_note") + ": " + ts_json_str(st_local("_scale_note")) + ",")

ts_jb_add(_jb, "  " + ts_json_str("parity_metrics") + ": {")
ts_jb_write_acm(_jb, "    ", "acm", _par_acm, ",")
ts_jb_write_jsz(_jb, "    ", "jsz", _par_jsz, ",")
ts_jb_write_vasicek(_jb, "    ", "vasicek", _par_vas, ",")
ts_jb_write_cir(_jb, "    ", "cir", _par_cir, "")
ts_jb_add(_jb, "  },")

ts_jb_add(_jb, "  " + ts_json_str("scale_metrics") + ": {")
ts_jb_write_acm(_jb, "    ", "acm", _scl_acm, ",")
ts_jb_write_jsz(_jb, "    ", "jsz", _scl_jsz, ",")
ts_jb_write_vasicek(_jb, "    ", "vasicek", _scl_vas, ",")
ts_jb_write_cir(_jb, "    ", "cir", _scl_cir, "")
ts_jb_add(_jb, "  },")

ts_jb_add(_jb, "  " + ts_json_str("stata_builtin_checks") + ": {")
ts_jb_add(_jb, "    " + ts_json_str("parity_acm_step1_regress_max_diff") + ": " + ts_json_num(st_numscalar("_par_step1_diff")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("parity_acm_step2_regress_max_diff") + ": " + ts_json_num(st_numscalar("_par_step2_diff")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("parity_acm_step3_regress_max_diff") + ": " + ts_json_num(st_numscalar("_par_step3_diff")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("parity_pca_eigenvalues_max_diff") + ": " + ts_json_num(st_numscalar("_par_pca_diff")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("scale_acm_step1_regress_max_diff") + ": " + ts_json_num(st_numscalar("_scl_step1_diff")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("scale_acm_step2_regress_max_diff") + ": " + ts_json_num(st_numscalar("_scl_step2_diff")) + ",")
ts_jb_add(_jb, "    " + ts_json_str("scale_acm_step3_regress_max_diff") + ": " + ts_json_num(st_numscalar("_scl_step3_diff")))
ts_jb_add(_jb, "  }")
ts_jb_add(_jb, "}")
st_numscalar("_json_nlines", _jb.n)
end

capture file close fh
file open fh using "benchmarks/stata_results.json", write replace
local _n_jlines = scalar(_json_nlines)
forvalues _jl = 1/`_n_jlines' {
    mata: st_local("_jline", _jb.lines[`_jl'])
    file write fh `"`macval(_jline)'"' _n
}
file close fh

display as text "STATA_BENCH_COMPLETE parity_ms=" %9.3f scalar(_par_ms) " scale_ms_median=" %9.3f scalar(_scl_ms_median)
exit, clear
