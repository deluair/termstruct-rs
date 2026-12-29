#!/usr/bin/env Rscript
# Independent R 4.6.2 reference oracle & benchmark for termstruct-rs.
#
# Uses ONLY preinstalled packages:
#   base, stats, utils, data.table, Matrix (no install.packages(), no jsonlite).
#
# Implements exact reference estimators matching docs/MATH_SPEC.md and
# benchmarks/bench_python.py:
#   1. Adrian-Crump-Moench (2013, JFE) 3-step linear regression ATSM (K = 5)
#      with analytical asymptotic covariance (Theorem 1 & Appendix A) and
#      Wald chi-square tests.
#   2. Joslin-Singleton-Zhu (2011, RFS) canonical 3-factor Gaussian ATSM MLE
#      via two-stage BFGS (`stats::optim`) with exact Riccati recursions,
#      analytical forward-mode gradients, and observed Fisher Hessian SEs.
#   3. Vasicek (1977, JFE) exact closed-form bond pricing + orthogonalized
#      Sherman-Morrison Kalman filter & RTS smoother MLE via multi-start BFGS.
#   4. Cox-Ingersoll-Ross (1985, Econometrica) exact overflow-free bond pricing
#      + Duan-Simonato (1999) QML Kalman filter & RTS smoother MLE via
#      multi-start BFGS.
#
# Writes clean valid JSON to benchmarks/r_results.json.

suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
})

DT_MONTHLY <- 1.0 / 12.0
TWO_PI_LN <- log(2.0 * pi)

# Exact 5-point Gauss-Legendre nodes/weights on [-1, 1] for small-tau CIR A(tau)
GL5_X <- c(
  -0.906179845938664,
  -0.5384693101056831,
  0.0,
  0.5384693101056831,
  0.906179845938664
)
GL5_W <- c(
  0.23692688505618908,
  0.47862867049936647,
  0.5688888888888889,
  0.47862867049936647,
  0.23692688505618908
)

# ------------------------------------------------------------------------------
# Paths & minimal zero-dependency JSON serializer (base R only)
# ------------------------------------------------------------------------------

get_repo_root <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_arg) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE)
    return(dirname(dirname(script_path)))
  }
  getwd()
}

j_escape_str <- function(s) {
  s <- as.character(s)[1L]
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  s
}

j_str <- function(s) {
  if (is.null(s) || length(s) == 0L || is.na(s[1L])) {
    return("null")
  }
  paste0("\"", j_escape_str(s), "\"")
}

j_num <- function(x) {
  v <- as.numeric(x)[1L]
  if (is.na(v) || !is.finite(v)) {
    return("null")
  }
  if (v == 0.0) {
    v <- 0.0
  }
  sprintf("%.17g", v)
}

j_int <- function(x) {
  v <- as.numeric(x)[1L]
  if (is.na(v) || !is.finite(v)) {
    return("null")
  }
  sprintf("%.0f", round(v))
}

j_vec <- function(v) {
  vals <- as.numeric(v)
  if (length(vals) == 0L) {
    return("[]")
  }
  bad <- is.na(vals) | !is.finite(vals)
  vals[vals == 0.0 & !bad] <- 0.0
  out <- sprintf("%.17g", vals)
  out[bad] <- "null"
  paste0("[", paste(out, collapse = ", "), "]")
}

j_int_vec <- function(v) {
  vals <- as.numeric(v)
  if (length(vals) == 0L) {
    return("[]")
  }
  bad <- is.na(vals) | !is.finite(vals)
  out <- sprintf("%.0f", round(vals))
  out[bad] <- "null"
  paste0("[", paste(out, collapse = ", "), "]")
}

j_mat <- function(m) {
  mat <- as.matrix(m)
  nr <- nrow(mat)
  if (nr == 0L) {
    return("[]")
  }
  rows <- character(nr)
  for (i in seq_len(nr)) {
    rows[i] <- j_vec(mat[i, ])
  }
  paste0("[", paste(rows, collapse = ", "), "]")
}

j_obj <- function(fields) {
  nms <- names(fields)
  parts <- character(length(fields))
  for (i in seq_along(fields)) {
    parts[i] <- paste0("\"", j_escape_str(nms[i]), "\": ", fields[[i]])
  }
  paste0("{", paste(parts, collapse = ", "), "}")
}

# ------------------------------------------------------------------------------
# Data loading, PCA, and natural cubic spline interpolation
# ------------------------------------------------------------------------------

parse_maturity_years <- function(col_name) {
  tok <- toupper(trimws(col_name))
  tok <- sub("_PCT$", "", tok)
  if (grepl("Y$", tok)) {
    return(as.numeric(sub("Y$", "", tok)))
  }
  if (grepl("M$", tok)) {
    return(as.numeric(sub("M$", "", tok)) / 12.0)
  }
  if (grepl("^M", tok)) {
    return(as.numeric(sub("^M_*", "", tok)) / 12.0)
  }
  as.numeric(tok)
}

load_wide_csv <- function(path) {
  df <- data.table::fread(path, data.table = FALSE, check.names = FALSE, showProgress = FALSE)
  dates <- as.character(df[[1L]])
  raw_cols <- colnames(df)[-1L]
  mats_yr <- vapply(raw_cols, parse_maturity_years, numeric(1L), USE.NAMES = FALSE)
  ord <- order(mats_yr)
  mats_yr <- mats_yr[ord]
  y_df <- df[, -1L, drop = FALSE]
  yields <- as.matrix(y_df[, ord, drop = FALSE])
  storage.mode(yields) <- "double"
  if (all(grepl("_PCT$", toupper(trimws(raw_cols))))) {
    yields <- yields * 0.01
  }
  mats_per <- as.integer(round(mats_yr / DT_MONTHLY))
  list(
    dates = dates,
    mats_yr = mats_yr,
    mats_per = mats_per,
    yields = yields
  )
}

eigenvector_sign <- function(q, f_idx) {
  eps <- 1e-12
  m <- length(q)
  if (f_idx == 1L) {
    s <- sum(q)
    if (abs(s) > eps) {
      return(if (s < 0.0) -1.0 else 1.0)
    }
  } else if (f_idx == 2L && m >= 2L) {
    d <- q[m] - q[1L]
    if (abs(d) > eps) {
      return(if (d < 0.0) -1.0 else 1.0)
    }
  } else if (f_idx == 3L && m >= 3L) {
    mid <- as.integer(floor(m / 2.0)) + 1L
    c_val <- q[1L] + q[m] - 2.0 * q[mid]
    if (abs(c_val) > eps) {
      return(if (c_val < 0.0) -1.0 else 1.0)
    }
  }
  best_idx <- which.max(abs(q))
  if (q[best_idx] < 0.0) -1.0 else 1.0
}

extract_pca <- function(yields, n_factors) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  mean_y <- colMeans(yields)
  y_tilde <- sweep(yields, 2L, mean_y, "-")
  sv <- svd(y_tilde, nu = 0L, nv = min(t_obs, m))
  evals <- (sv$d * sv$d) / (t_obs - 1.0)
  evecs <- sv$v
  weights <- matrix(0.0, nrow = n_factors, ncol = m)
  for (f in seq_len(n_factors)) {
    q <- evecs[, f]
    weights[f, ] <- eigenvector_sign(q, f) * q
  }
  factors <- y_tilde %*% t(weights)
  portfolios <- yields %*% t(weights)
  list(
    mean_yields = mean_y,
    eigenvalues = evals,
    weights = weights,
    factors = factors,
    portfolios = portfolios
  )
}

natural_cubic_spline_eval_batch <- function(xs, ys, x_queries) {
  t_obs <- nrow(ys)
  n <- ncol(ys)
  m2 <- matrix(0.0, nrow = t_obs, ncol = n)
  if (n >= 3L) {
    h <- diff(xs)
    k <- n - 2L
    a_mat <- matrix(0.0, nrow = k, ncol = k)
    rhs <- matrix(0.0, nrow = k, ncol = t_obs)
    for (i in seq_len(k)) {
      h_prev <- h[i]
      h_next <- h[i + 1L]
      if (i > 1L) {
        a_mat[i, i - 1L] <- h_prev
      }
      a_mat[i, i] <- 2.0 * (h_prev + h_next)
      if (i < k) {
        a_mat[i, i + 1L] <- h_next
      }
      rhs[i, ] <- 6.0 * (
        (ys[, i + 2L] - ys[, i + 1L]) / h_next -
          (ys[, i + 1L] - ys[, i]) / h_prev
      )
    }
    m2[, 2L:(n - 1L)] <- t(solve(a_mat, rhs))
  }

  nq <- length(x_queries)
  out <- matrix(0.0, nrow = t_obs, ncol = nq)
  h0 <- xs[2L] - xs[1L]
  hn <- xs[n] - xs[n - 1L]
  slope_left <- (ys[, 2L] - ys[, 1L]) / h0 - (h0 / 6.0) * m2[, 2L]
  slope_right <- (ys[, n] - ys[, n - 1L]) / hn + (hn / 6.0) * m2[, n - 1L]

  for (q_idx in seq_len(nq)) {
    xq <- x_queries[q_idx]
    if (xq <= xs[1L]) {
      out[, q_idx] <- ys[, 1L] + slope_left * (xq - xs[1L])
    } else if (xq >= xs[n]) {
      out[, q_idx] <- ys[, n] + slope_right * (xq - xs[n])
    } else {
      exact_pos <- match(xq, xs)
      if (!is.na(exact_pos)) {
        out[, q_idx] <- ys[, exact_pos]
      } else {
        i <- findInterval(xq, xs)
        hi <- xs[i + 1L] - xs[i]
        a_w <- (xs[i + 1L] - xq) / hi
        b_w <- (xq - xs[i]) / hi
        out[, q_idx] <- a_w * ys[, i] +
          b_w * ys[, i + 1L] +
          ((a_w^3 - a_w) * m2[, i] + (b_w^3 - b_w) * m2[, i + 1L]) *
          (hi * hi) / 6.0
      }
    }
  }
  out
}

# ------------------------------------------------------------------------------
# 1. Adrian-Crump-Moench (2013) 3-step estimator + analytical asymptotic cov
# ------------------------------------------------------------------------------

compute_acm_loadings <- function(
  mu, phi, sigma, delta_0, delta_1, lambda_0, lambda_1, sigma_sq, max_mat
) {
  k <- length(mu)
  mu_q <- mu - lambda_0
  phi_q_t <- t(phi - lambda_1)
  phi_t <- t(phi)

  a <- numeric(max_mat)
  b <- matrix(0.0, nrow = max_mat, ncol = k)
  a_rf <- numeric(max_mat)
  b_rf <- matrix(0.0, nrow = max_mat, ncol = k)
  a_eh <- numeric(max_mat)

  a[1L] <- -delta_0
  b[1L, ] <- -delta_1
  a_rf[1L] <- -delta_0
  b_rf[1L, ] <- -delta_1
  a_eh[1L] <- -delta_0

  if (max_mat >= 2L) {
    for (n in 2L:max_mat) {
      bp <- b[n - 1L, ]
      a[n] <- a[n - 1L] + sum(bp * mu_q) +
        0.5 * (as.numeric(crossprod(bp, sigma %*% bp)) + sigma_sq) - delta_0
      b[n, ] <- as.numeric(phi_q_t %*% bp) - delta_1

      brp <- b_rf[n - 1L, ]
      b_rf_mu <- sum(brp * mu)
      a_rf[n] <- a_rf[n - 1L] + b_rf_mu +
        0.5 * (as.numeric(crossprod(brp, sigma %*% brp)) + sigma_sq) - delta_0
      a_eh[n] <- a_eh[n - 1L] + b_rf_mu - delta_0
      b_rf[n, ] <- as.numeric(phi_t %*% brp) - delta_1
    }
  }
  list(a_n = a, b_n = b, a_n_rf = a_rf, b_n_rf = b_rf, a_n_eh = a_eh)
}

fit_acm <- function(dates, mats_yr, mats_per, yields, n_factors = 5L, max_mat = 120L, dt = DT_MONTHLY) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  t_trans <- t_obs - 1L
  k <- min(as.integer(n_factors), max(1L, m - 1L))
  n_out <- max(as.integer(max_mat), max(mats_per))

  pca <- extract_pca(yields, k)
  x <- pca$factors

  ret_mask <- mats_per >= 2L
  ret_mats <- mats_per[ret_mask]
  ret_cols <- which(ret_mask)
  n_ret <- length(ret_mats)

  needed_q <- numeric(0L)
  if (!(1L %in% mats_per)) {
    needed_q <- c(needed_q, dt)
  }
  for (n_p in ret_mats) {
    if (!((n_p - 1L) %in% mats_per)) {
      needed_q <- c(needed_q, (n_p - 1L) * dt)
    }
  }
  uniq_q <- if (length(needed_q) > 0L) sort(unique(needed_q)) else numeric(0L)
  interp_mat <- if (length(uniq_q) > 0L) {
    natural_cubic_spline_eval_batch(mats_yr, yields, uniq_q)
  } else {
    matrix(0.0, nrow = t_obs, ncol = 0L)
  }

  lookup_spline <- function(qv) {
    idx <- which.min(abs(uniq_q - qv))
    interp_mat[, idx]
  }

  short_col <- match(1L, mats_per)
  short_rates <- if (!is.na(short_col)) {
    dt * yields[, short_col]
  } else {
    dt * lookup_spline(dt)
  }

  rx <- matrix(0.0, nrow = n_ret, ncol = t_trans)
  for (i in seq_len(n_ret)) {
    n_p <- ret_mats[i]
    col_n <- ret_cols[i]
    tau_n <- n_p * dt
    tau_nm1 <- (n_p - 1L) * dt
    p_t_n <- -tau_n * yields[-t_obs, col_n]
    nm1_col <- match(n_p - 1L, mats_per)
    y_tp1 <- if (!is.na(nm1_col)) {
      yields[-1L, nm1_col]
    } else {
      lookup_spline(tau_nm1)[-1L]
    }
    rx[i, ] <- (-tau_nm1 * y_tp1) - p_t_n - short_rates[-t_obs]
  }

  # Step 1: VAR(1) and short-rate regression (QR least squares)
  x_lag <- x[-t_obs, , drop = FALSE]
  x_plus <- x[-1L, , drop = FALSE]
  x_minus_aug <- cbind(1.0, x_lag)
  qr_x <- qr(x_minus_aug)
  psi_t <- qr.coef(qr_x, x_plus)
  if (!is.matrix(psi_t)) {
    psi_t <- matrix(psi_t, nrow = k + 1L, ncol = k)
  }
  mu <- as.numeric(psi_t[1L, ])
  phi <- t(psi_t[-1L, , drop = FALSE])
  v_hat_t <- x_plus - x_minus_aug %*% psi_t
  v_hat <- t(v_hat_t)
  sigma <- crossprod(v_hat_t) / t_trans
  sigma <- 0.5 * (sigma + t(sigma))
  spec_rad <- max(Mod(eigen(phi, only.values = TRUE)$values))

  sr_coef <- as.numeric(qr.coef(qr_x, short_rates[-t_obs]))
  delta_0 <- sr_coef[1L]
  delta_1 <- sr_coef[-1L]
  sr_resid <- short_rates[-t_obs] - as.numeric(x_minus_aug %*% sr_coef)
  short_rate_var <- sum(sr_resid * sr_resid) / t_trans

  # Step 2: Time-series excess return regression (QR least squares)
  z_t <- cbind(1.0, v_hat_t, x_lag)
  rx_t <- t(rx)
  w2 <- qr.coef(qr(z_t), rx_t)
  intercept_a <- as.numeric(w2[1L, ])
  beta <- w2[2L:(1L + k), , drop = FALSE]
  slope_c <- t(w2[(2L + k):(1L + 2L * k), , drop = FALSE])
  e_hat_t <- rx_t - z_t %*% w2
  sigma_sq <- sum(e_hat_t * e_hat_t) / (n_ret * t_trans)

  rx_centered <- sweep(rx, 1L, rowMeans(rx), "-")
  tss <- rowSums(rx_centered * rx_centered)
  rss <- colSums(e_hat_t * e_hat_t)
  r2 <- ifelse(tss > 1e-30, pmin(pmax(1.0 - rss / pmax(tss, 1e-30), 0.0), 1.0), 1.0)

  # Step 3: Cross-sectional regression for market prices of risk
  b_sig_b <- colSums(beta * (sigma %*% beta))
  a_tilde <- intercept_a + 0.5 * (b_sig_b + sigma_sq)
  m_beta <- qr.solve(t(beta), diag(n_ret))
  lambda_0 <- as.numeric(m_beta %*% a_tilde)
  lambda_1 <- m_beta %*% slope_c

  mu_q <- mu - lambda_0
  phi_q <- phi - lambda_1

  load <- compute_acm_loadings(
    mu, phi, sigma, delta_0, delta_1, lambda_0, lambda_1, sigma_sq, n_out
  )

  # Analytical asymptotic covariance (Theorem 1 & Appendix A, homoskedastic)
  gamma_x <- crossprod(x_minus_aug) / t_trans
  gamma_x <- 0.5 * (gamma_x + t(gamma_x))
  gamma_x_inv <- solve(gamma_x)
  sigma_inv <- solve(sigma)
  omega_e <- sigma_sq * diag(n_ret)

  v_var <- kronecker(gamma_x_inv, sigma)
  m_om_mt <- m_beta %*% omega_e %*% t(m_beta)
  v_ex <- kronecker(gamma_x_inv, m_om_mt)

  beta_t_sigma <- t(beta) %*% sigma
  j_beta <- matrix(0.0, nrow = k * (k + 1L), ncol = n_ret * k)
  for (f_idx in seq_len(k)) {
    g_diag <- beta_t_sigma[, f_idx] - lambda_0[f_idx]
    c_start <- (f_idx - 1L) * n_ret + 1L
    c_end <- f_idx * n_ret
    j_beta[1L:k, c_start:c_end] <- sweep(m_beta, 2L, g_diag, "*")
  }
  j_beta[(k + 1L):(k * (k + 1L)), ] <- -kronecker(t(lambda_1), m_beta)

  sig_inv_kron_om <- kronecker(sigma_inv, omega_e)
  v_beta <- j_beta %*% sig_inv_kron_om %*% t(j_beta)

  b_t_sig_b <- beta_t_sigma %*% beta
  v_sigma <- matrix(0.0, nrow = k * (k + 1L), ncol = k * (k + 1L))
  v_sigma[1L:k, 1L:k] <- m_beta %*% (0.5 * b_t_sig_b * b_t_sig_b) %*% t(m_beta)

  v_sigma_sq <- matrix(0.0, nrow = k * (k + 1L), ncol = k * (k + 1L))
  m_ones <- rowSums(m_beta)
  v_sigma_sq[1L:k, 1L:k] <- (sigma_sq * sigma_sq / (2.0 * n_ret)) * tcrossprod(m_ones)

  v_lambda <- v_var + v_ex + v_beta + v_sigma + v_sigma_sq
  v_lambda <- 0.5 * (v_lambda + t(v_lambda))
  cov_lambda <- v_lambda / t_trans

  diag_se <- sqrt(pmax(diag(cov_lambda), 0.0))
  se_lambda_0 <- diag_se[1L:k]
  se_lambda_1 <- matrix(diag_se[(k + 1L):(k * (k + 1L))], nrow = k, ncol = k)
  z_lambda_0 <- ifelse(se_lambda_0 > 1e-30, lambda_0 / pmax(se_lambda_0, 1e-30), 0.0)
  p_lambda_0 <- pmin(pmax(2.0 * pnorm(abs(z_lambda_0), lower.tail = FALSE), 0.0), 1.0)

  # Wald chi-square tests via symmetric diagonal equilibration (drops cond from ~1e16 to O(1))
  quad_form_inv <- function(v_mat, vec) {
    d <- sqrt(pmax(diag(v_mat), 1e-30))
    inv_d <- 1.0 / d
    c_mat <- v_mat * tcrossprod(inv_d)
    c_mat <- 0.5 * (c_mat + t(c_mat))
    z <- vec * inv_d
    chol_l <- t(chol(c_mat))
    y <- forwardsolve(chol_l, z)
    max(0.0, sum(y * y))
  }
  vec_l1 <- as.vector(lambda_1)
  vec_lam <- c(lambda_0, vec_l1)
  wald_joint <- max(0.0, t_trans * quad_form_inv(v_lambda, vec_lam))
  wald_l0 <- max(0.0, t_trans * quad_form_inv(v_lambda[1L:k, 1L:k, drop = FALSE], lambda_0))
  idx_l1 <- (k + 1L):(k * (k + 1L))
  wald_l1 <- max(0.0, t_trans * quad_form_inv(v_lambda[idx_l1, idx_l1, drop = FALSE], vec_l1))

  # Full decomposition (T_obs x n_out)
  inv_taus <- -1.0 / (seq_len(n_out) * dt)
  fitted_y <- sweep(sweep(x %*% t(load$b_n), 2L, load$a_n, "+"), 2L, inv_taus, "*")
  rf_y <- sweep(sweep(x %*% t(load$b_n_rf), 2L, load$a_n_rf, "+"), 2L, inv_taus, "*")
  tp <- fitted_y - rf_y

  in_range <- mats_per >= 1L & mats_per <= n_out
  obs_cols <- mats_per[in_range]
  diff_y <- yields[, in_range, drop = FALSE] - fitted_y[, obs_cols, drop = FALSE]
  yield_rmse <- sqrt(mean(diff_y * diff_y))

  list(
    model = "acm",
    n_obs = t_obs,
    n_maturities = m,
    n_factors = k,
    max_maturity_periods = n_out,
    mu = mu,
    phi = phi,
    sigma = sigma,
    spectral_radius = spec_rad,
    delta_0 = delta_0,
    delta_1 = delta_1,
    short_rate_variance = short_rate_var,
    return_maturities_periods = ret_mats,
    intercept_a = intercept_a,
    beta = beta,
    slope_c = slope_c,
    sigma_sq = sigma_sq,
    step2_r_squared = r2,
    lambda_0 = lambda_0,
    lambda_1 = lambda_1,
    mu_q = mu_q,
    phi_q = phi_q,
    se_lambda_0 = se_lambda_0,
    se_lambda_1 = se_lambda_1,
    z_lambda_0 = z_lambda_0,
    p_lambda_0 = p_lambda_0,
    cov_lambda = cov_lambda,
    wald_joint = wald_joint,
    wald_joint_p = pchisq(wald_joint, df = k * (k + 1L), lower.tail = FALSE),
    wald_lambda_0 = wald_l0,
    wald_lambda_0_p = pchisq(wald_l0, df = k, lower.tail = FALSE),
    wald_lambda_1 = wald_l1,
    wald_lambda_1_p = pchisq(wald_l1, df = k * k, lower.tail = FALSE),
    yield_rmse = yield_rmse,
    first_date = dates[1L],
    last_date = dates[t_obs],
    last_max_mat_yield = fitted_y[t_obs, n_out],
    last_max_mat_rf = rf_y[t_obs, n_out],
    last_max_mat_tp = tp[t_obs, n_out],
    a_n = load$a_n,
    b_n = load$b_n,
    a_n_rf = load$a_n_rf,
    b_n_rf = load$b_n_rf,
    a_n_eh = load$a_n_eh,
    obs_last_fitted_yields = as.numeric(fitted_y[t_obs, obs_cols]),
    obs_last_risk_neutral_yields = as.numeric(rf_y[t_obs, obs_cols]),
    obs_first_term_premia = as.numeric(tp[1L, obs_cols]),
    obs_last_term_premia = as.numeric(tp[t_obs, obs_cols])
  )
}

# ------------------------------------------------------------------------------
# Shared optimization & differentiation helpers
# ------------------------------------------------------------------------------

sigmoid_s <- function(x) {
  if (x >= 0.0) {
    e <- exp(-x)
    return(1.0 / (1.0 + e))
  }
  e <- exp(x)
  e / (1.0 + e)
}

logit_s <- function(p) {
  c_val <- min(max(p, 1e-12), 1.0 - 1e-12)
  log(c_val / (1.0 - c_val))
}

safe_exp <- function(v) {
  exp(min(max(v, -30.0), 30.0))
}

eta_to_lambda <- function(eta, eps = 1e-4) {
  k <- length(eta)
  headroom <- 1.0 - (k + 1.0) * eps
  sigs <- numeric(k)
  slacks <- numeric(k)
  lam <- numeric(k)
  cur <- headroom
  for (i in seq_len(k)) {
    s <- sigmoid_s(eta[i])
    cur <- cur * s
    sigs[i] <- s
    slacks[i] <- cur
    lam[i] <- cur + (k - i + 1L) * eps
  }
  list(lam = lam, slacks = slacks, sigs = sigs)
}

lambda_to_eta <- function(lam, eps = 1e-4) {
  k <- length(lam)
  headroom <- 1.0 - (k + 1.0) * eps
  eta <- numeric(k)
  prev <- headroom
  for (i in seq_len(k)) {
    slack <- min(max(lam[i] - (k - i + 1L) * eps, 1e-10), prev - 1e-10)
    ratio <- min(max(slack / prev, 1e-10), 1.0 - 1e-10)
    eta[i] <- logit_s(ratio)
    prev <- slack
  }
  eta
}

chain_lam_to_eta <- function(grad_lam, slacks, sigs) {
  k <- length(grad_lam)
  grad_eta <- numeric(k)
  suffix <- 0.0
  for (j in seq(k, 1L, by = -1L)) {
    suffix <- suffix + grad_lam[j] * slacks[j]
    grad_eta[j] <- suffix * (1.0 - sigs[j])
  }
  grad_eta
}

# Row-major lower-triangular packing/unpacking matching Python & Rust exactly
unpack_chol <- function(u, k) {
  l_mat <- matrix(0.0, nrow = k, ncol = k)
  idx <- 1L
  for (i in seq_len(k)) {
    for (j in seq_len(i)) {
      val <- u[idx]
      l_mat[i, j] <- if (i == j) exp(val) else val
      idx <- idx + 1L
    }
  }
  l_mat
}

pack_chol <- function(l_mat) {
  k <- nrow(l_mat)
  out <- numeric(k * (k + 1L) / 2L)
  idx <- 1L
  for (i in seq_len(k)) {
    for (j in seq_len(i)) {
      out[idx] <- if (i == j) log(l_mat[i, j]) else l_mat[i, j]
      idx <- idx + 1L
    }
  }
  out
}

unpack_chol_raw <- function(s, k) {
  l_mat <- matrix(0.0, nrow = k, ncol = k)
  idx <- 1L
  for (i in seq_len(k)) {
    for (j in seq_len(i)) {
      l_mat[i, j] <- s[idx]
      idx <- idx + 1L
    }
  }
  l_mat
}

pack_chol_raw <- function(l_mat) {
  k <- nrow(l_mat)
  out <- numeric(k * (k + 1L) / 2L)
  idx <- 1L
  for (i in seq_len(k)) {
    for (j in seq_len(i)) {
      out[idx] <- l_mat[i, j]
      idx <- idx + 1L
    }
  }
  out
}

central_grad <- function(func, x, step = 1e-6) {
  n <- length(x)
  g <- numeric(n)
  for (i in seq_len(n)) {
    h <- step * max(1.0, abs(x[i]))
    xp <- x
    xm <- x
    xp[i] <- xp[i] + h
    xm[i] <- xm[i] - h
    g[i] <- (func(xp) - func(xm)) / (2.0 * h)
  }
  g
}

central_hessian <- function(func, x, rel_step = 1e-4, min_step = 1e-9) {
  n <- length(x)
  ax <- abs(x)
  h_vec <- ifelse(ax > 1e-12, pmax(rel_step * ax, pmin(min_step, 0.1 * ax)), max(min_step, 1e-10))
  hess <- matrix(0.0, nrow = n, ncol = n)
  f0 <- func(x)
  for (i in seq_len(n)) {
    hi <- h_vec[i]
    xp <- x
    xm <- x
    xp[i] <- xp[i] + hi
    xm[i] <- xm[i] - hi
    hess[i, i] <- (func(xp) - 2.0 * f0 + func(xm)) / (hi * hi)
    if (i < n) {
      for (j in (i + 1L):n) {
        hj <- h_vec[j]
        xpp <- x; xpp[i] <- xpp[i] + hi; xpp[j] <- xpp[j] + hj
        xpm <- x; xpm[i] <- xpm[i] + hi; xpm[j] <- xpm[j] - hj
        xmp <- x; xmp[i] <- xmp[i] - hi; xmp[j] <- xmp[j] + hj
        xmm <- x; xmm[i] <- xmm[i] - hi; xmm[j] <- xmm[j] - hj
        hij <- (func(xpp) - func(xpm) - func(xmp) + func(xmm)) / (4.0 * hi * hj)
        hess[i, j] <- hij
        hess[j, i] <- hij
      }
    }
  }
  0.5 * (hess + t(hess))
}

central_hessian_steps <- function(step_func, x, rel_step = 1e-4, min_step = 1e-9) {
  n <- length(x)
  ax <- abs(x)
  h_vec <- ifelse(ax > 1e-12, pmax(rel_step * ax, pmin(min_step, 0.1 * ax)), max(min_step, 1e-10))
  hess <- matrix(0.0, nrow = n, ncol = n)
  s0 <- step_func(x)
  for (i in seq_len(n)) {
    hi <- h_vec[i]
    xp <- x
    xm <- x
    xp[i] <- xp[i] + hi
    xm[i] <- xm[i] - hi
    sp <- step_func(xp)
    sm <- step_func(xm)
    hess[i, i] <- sum((sp - s0) + (sm - s0)) / (hi * hi)
    if (i < n) {
      for (j in (i + 1L):n) {
        hj <- h_vec[j]
        xpp <- x; xpp[i] <- xpp[i] + hi; xpp[j] <- xpp[j] + hj
        xpm <- x; xpm[i] <- xpm[i] + hi; xpm[j] <- xpm[j] - hj
        xmp <- x; xmp[i] <- xmp[i] - hi; xmp[j] <- xmp[j] + hj
        xmm <- x; xmm[i] <- xmm[i] - hi; xmm[j] <- xmm[j] - hj
        hij <- sum((step_func(xpp) - step_func(xpm)) - (step_func(xmp) - step_func(xmm))) / (4.0 * hi * hj)
        hess[i, j] <- hij
        hess[j, i] <- hij
      }
    }
  }
  0.5 * (hess + t(hess))
}

# ------------------------------------------------------------------------------
# 2. Joslin-Singleton-Zhu (2011) canonical 3-factor Gaussian ATSM MLE via BFGS
# ------------------------------------------------------------------------------

jsz_riccati_core <- function(
  lambda_q, omega_p, weights, obs_mats, n_max, dt,
  k_inf_override = NULL, y_bar_plus = NULL, p_bar_plus = NULL
) {
  k <- length(lambda_q)
  b_x_all <- matrix(0.0, nrow = n_max + 1L, ncol = k)
  for (n in seq_len(n_max)) {
    b_x_all[n + 1L, ] <- lambda_q * b_x_all[n, ] - 1.0
  }

  scales <- -1.0 / (as.numeric(obs_mats) * dt)
  b_x_obs <- b_x_all[obs_mats + 1L, , drop = FALSE] * scales
  b_w <- weights %*% b_x_obs
  det_bw <- det(b_w)
  if (!is.finite(det_bw) || abs(det_bw) < 1e-14) {
    stop("Singular B_W")
  }
  b_w_inv <- solve(b_w)
  b_p_obs <- b_x_obs %*% b_w_inv
  omega_x <- b_w_inv %*% omega_p %*% t(b_w_inv)
  omega_x <- 0.5 * (omega_x + t(omega_x))

  b_prev <- b_x_all[1L:n_max, , drop = FALSE]
  c1_all <- c(0.0, cumsum(b_prev[, 1L]))
  quad_all <- 0.5 * rowSums((b_prev %*% omega_x) * b_prev)
  c0_all <- c(0.0, cumsum(quad_all))

  c1_tilde <- c1_all[obs_mats + 1L] * scales
  c0_tilde <- c0_all[obs_mats + 1L] * scales
  g1 <- c1_tilde - as.numeric(b_p_obs %*% as.numeric(weights %*% c1_tilde))
  g0 <- c0_tilde - as.numeric(b_p_obs %*% as.numeric(weights %*% c0_tilde))

  if (is.null(k_inf_override)) {
    g1_norm_sq <- sum(g1 * g1)
    if (g1_norm_sq <= 1e-24) {
      k_inf_q <- 0.0
    } else {
      k_inf_q <- sum(g1 * (y_bar_plus - as.numeric(b_p_obs %*% p_bar_plus) - g0)) / g1_norm_sq
    }
  } else {
    k_inf_q <- as.numeric(k_inf_override)
  }

  a_x_all <- k_inf_q * c1_all + c0_all
  a_x_obs <- a_x_all[obs_mats + 1L] * scales
  a_w <- as.numeric(weights %*% a_x_obs)
  a_p_obs <- k_inf_q * g1 + g0

  list(
    b_x_all = b_x_all,
    a_x_all = a_x_all,
    b_x_obs = b_x_obs,
    b_w = b_w,
    b_w_inv = b_w_inv,
    a_w = a_w,
    b_p_obs = b_p_obs,
    a_p_obs = a_p_obs,
    omega_x = omega_x,
    g1 = g1,
    g0 = g0,
    k_inf_q = k_inf_q
  )
}

jsz_eval_with_grad <- function(
  lambda_q, l_p, weights, obs_mats, y_plus, p_plus,
  y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, include_p_lik
) {
  k <- length(lambda_q)
  m <- length(obs_mats)
  t_trans <- nrow(y_plus)
  d_e <- m - k

  omega_p <- tcrossprod(l_p)
  omega_p <- 0.5 * (omega_p + t(omega_p))
  core <- jsz_riccati_core(
    lambda_q, omega_p, weights, obs_mats, n_max, dt,
    k_inf_override = NULL, y_bar_plus = y_bar_plus, p_bar_plus = p_bar_plus
  )

  b_x_all <- core$b_x_all
  b_x_obs <- core$b_x_obs
  b_w_inv <- core$b_w_inv
  a_w <- core$a_w
  b_p_obs <- core$b_p_obs
  a_p_obs <- core$a_p_obs
  omega_x <- core$omega_x
  k_inf_q <- core$k_inf_q

  fitted <- sweep(p_plus %*% t(b_p_obs), 2L, a_p_obs, "+")
  resid <- y_plus - fitted
  ssr <- max(sum(resid * resid), 1e-30)
  sigma_e_sq <- ssr / (t_trans * d_e)
  log_lik_q <- -0.5 * t_trans * d_e * (TWO_PI_LN + 1.0 + log(sigma_e_sq))

  if (include_p_lik) {
    log_det <- 2.0 * sum(log(diag(l_p)))
    op_inv <- solve(omega_p)
    tr_term <- sum(op_inv * t(s_p_hat))
    log_lik_p <- -0.5 * t_trans * (k * TWO_PI_LN + log_det + tr_term)
  } else {
    op_inv <- NULL
    log_lik_p <- 0.0
  }
  neg_ll <- -(log_lik_p + log_lik_q)

  inv_sig2 <- 1.0 / sigma_e_sq
  d_neg_lq_da <- -inv_sig2 * colSums(resid)
  d_neg_lq_db <- -inv_sig2 * crossprod(resid, p_plus)

  scales <- -1.0 / (as.numeric(obs_mats) * dt)
  bw_inv_t <- t(b_w_inv)
  b_prev <- b_x_all[1L:n_max, , drop = FALSE]
  ox_b_all <- b_prev %*% omega_x

  grad_lam <- numeric(k)
  for (j in seq_len(k)) {
    db_j <- numeric(n_max + 1L)
    lam_j <- lambda_q[j]
    bx_j <- b_x_all[, j]
    for (r in 2L:(n_max + 1L)) {
      db_j[r] <- lam_j * db_j[r - 1L] + bx_j[r - 1L]
    }
    db_x_obs <- matrix(0.0, nrow = m, ncol = k)
    db_x_obs[, j] <- scales * db_j[obs_mats + 1L]
    db_w <- weights %*% db_x_obs
    db_w_inv <- -(b_w_inv %*% db_w %*% b_w_inv)
    db_p <- db_x_obs %*% b_w_inv + b_x_obs %*% db_w_inv

    term1 <- db_w_inv %*% omega_p %*% bw_inv_t
    d_ox <- term1 + t(term1)
    k0_j <- if (j == 1L) k_inf_q else 0.0
    da_inc <- db_j[1L:n_max] * (k0_j + ox_b_all[, j]) +
      0.5 * rowSums((b_prev %*% d_ox) * b_prev)
    da_x_all <- c(0.0, cumsum(da_inc))
    da_x_obs <- scales * da_x_all[obs_mats + 1L]
    da_p <- (da_x_obs - as.numeric(b_p_obs %*% as.numeric(weights %*% da_x_obs))) -
      as.numeric(db_p %*% a_w)

    grad_lam[j] <- sum(d_neg_lq_da * da_p) + sum(d_neg_lq_db * db_p)
  }

  grad_lp <- matrix(0.0, nrow = k, ncol = k)
  if (include_p_lik && !is.null(op_inv)) {
    q_tilde <- d_neg_lq_da - as.numeric(crossprod(weights, as.numeric(crossprod(b_p_obs, d_neg_lq_da))))
    mat_w <- numeric(n_max)
    for (i in seq_len(m)) {
      n_p <- obs_mats[i]
      mat_w[n_p] <- mat_w[n_p] + (-q_tilde[i]) / (2.0 * as.numeric(n_p) * dt)
    }
    # Summation by parts: sum_n w_n sum_{j=0}^{n-1} b_j b_j' = sum_j (sum_{n>j} w_n) b_j b_j'
    s_w <- rev(cumsum(rev(mat_w)))
    d_ox_mat <- crossprod(b_prev * s_w, b_prev)

    d_lq_dlp <- 2.0 * (bw_inv_t %*% d_ox_mat %*% b_w_inv %*% l_p)
    lp_inv_t <- t(solve(l_p))
    sand_l <- op_inv %*% s_p_hat %*% op_inv %*% l_p
    for (i in seq_len(k)) {
      for (j in seq_len(i)) {
        grad_lp[i, j] <- d_lq_dlp[i, j] + t_trans * (lp_inv_t[i, j] - sand_l[i, j])
      }
    }
  }

  list(
    neg_ll = neg_ll,
    grad_lam = grad_lam,
    grad_lp = grad_lp,
    log_lik_p = log_lik_p,
    log_lik_q = log_lik_q,
    sigma_e_sq = sigma_e_sq,
    k_inf_q = k_inf_q
  )
}

fit_jsz <- function(mats_per, yields, n_factors = 3L, max_mat = 120L, dt = DT_MONTHLY, compute_se = TRUE) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  t_trans <- t_obs - 1L
  k <- min(as.integer(n_factors), m - 1L)
  n_max <- max(as.integer(max_mat), max(mats_per))
  eps <- 1e-4

  pca <- extract_pca(yields, k)
  weights <- pca$weights
  p_all <- pca$portfolios

  # OLS VAR(1) for physical portfolio dynamics
  p_lag_aug <- cbind(1.0, p_all[-t_obs, , drop = FALSE])
  p_plus <- p_all[-1L, , drop = FALSE]
  psi_p_t <- qr.coef(qr(p_lag_aug), p_plus)
  k0_p <- as.numeric(psi_p_t[1L, ])
  k1_p <- t(psi_p_t[-1L, , drop = FALSE])
  u_hat <- p_plus - p_lag_aug %*% psi_p_t
  s_p_hat <- crossprod(u_hat) / t_trans
  s_p_hat <- 0.5 * (s_p_hat + t(s_p_hat))
  l_p_fixed <- t(chol(s_p_hat))

  y_plus <- yields[-1L, , drop = FALSE]
  y_bar_plus <- colMeans(y_plus)
  p_bar_plus <- colMeans(p_plus)

  presets <- list(
    c(0.995, 0.94, 0.78),
    c(0.998, 0.96, 0.85),
    c(0.990, 0.92, 0.70),
    c(0.997, 0.90, 0.60),
    c(0.985, 0.88, 0.55),
    c(0.999, 0.97, 0.90),
    c(0.975, 0.82, 0.45),
    c(0.992, 0.95, 0.88)
  )

  # Stage A cache to avoid recomputing value & gradient separately
  cache_a <- new.env(parent = emptyenv())
  cache_a$key <- NULL
  cache_a$res <- NULL

  eval_a <- function(eta) {
    if (!is.null(cache_a$key) && identical(cache_a$key, eta)) {
      return(cache_a$res)
    }
    res <- tryCatch({
      tr <- eta_to_lambda(eta, eps)
      ev <- jsz_eval_with_grad(
        tr$lam, l_p_fixed, weights, mats_per, y_plus, p_plus,
        y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, FALSE
      )
      g_eta <- chain_lam_to_eta(ev$grad_lam, tr$slacks, tr$sigs)
      if (!is.finite(ev$neg_ll) || any(!is.finite(g_eta))) {
        list(val = 1e30, grad = numeric(k))
      } else {
        list(val = ev$neg_ll, grad = g_eta)
      }
    }, error = function(e) list(val = 1e30, grad = numeric(k)))
    cache_a$key <- eta
    cache_a$res <- res
    res
  }

  best_a_val <- Inf
  best_eta <- lambda_to_eta(presets[[1L]][seq_len(k)], eps)
  for (preset in presets) {
    eta0 <- lambda_to_eta(preset[seq_len(k)], eps)
    cache_a$key <- NULL
    res_a <- optim(
      par = eta0,
      fn = function(e) eval_a(e)$val,
      gr = function(e) eval_a(e)$grad,
      method = "BFGS",
      control = list(maxit = 150L, reltol = 1e-13, abstol = -Inf)
    )
    if (is.finite(res_a$value) && res_a$value < best_a_val) {
      best_a_val <- res_a$value
      best_eta <- res_a$par
    }
  }

  # Stage B joint optimization over diagonally preconditioned (eta, u_chol)
  n_chol <- as.integer(k * (k + 1L) / 2L)
  theta0 <- c(best_eta, pack_chol(l_p_fixed))
  scales <- rep(1.0, k)
  for (i in seq_len(k)) {
    lii <- max(abs(l_p_fixed[i, i]), 1e-8)
    for (j in seq_len(i)) {
      scales <- c(scales, if (i == j) 1.0 else lii)
    }
  }
  z0 <- theta0 / scales

  cache_b <- new.env(parent = emptyenv())
  cache_b$key <- NULL
  cache_b$res <- NULL

  eval_b <- function(z) {
    if (!is.null(cache_b$key) && identical(cache_b$key, z)) {
      return(cache_b$res)
    }
    res <- tryCatch({
      theta <- z * scales
      u_chol <- theta[(k + 1L):(k + n_chol)]
      if (any(!is.finite(theta)) || any(abs(u_chol) > 40.0)) {
        return(list(val = 1e30, grad = numeric(length(z))))
      }
      tr <- eta_to_lambda(theta[seq_len(k)], eps)
      l_p <- unpack_chol(u_chol, k)
      ev <- jsz_eval_with_grad(
        tr$lam, l_p, weights, mats_per, y_plus, p_plus,
        y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, TRUE
      )
      g_eta <- chain_lam_to_eta(ev$grad_lam, tr$slacks, tr$sigs)
      g_u <- numeric(n_chol)
      idx <- 1L
      for (i in seq_len(k)) {
        for (j in seq_len(i)) {
          g_u[idx] <- if (i == j) ev$grad_lp[i, j] * l_p[i, i] else ev$grad_lp[i, j]
          idx <- idx + 1L
        }
      }
      g_z <- c(g_eta, g_u) * scales
      if (!is.finite(ev$neg_ll) || any(!is.finite(g_z))) {
        list(val = 1e30, grad = numeric(length(z)))
      } else {
        list(val = ev$neg_ll, grad = g_z)
      }
    }, error = function(e) list(val = 1e30, grad = numeric(length(z))))
    cache_b$key <- z
    cache_b$res <- res
    res
  }

  res_b <- optim(
    par = z0,
    fn = function(z) eval_b(z)$val,
    gr = function(z) eval_b(z)$grad,
    method = "BFGS",
    control = list(maxit = 500L, reltol = 1e-13, abstol = -Inf)
  )
  theta_opt <- res_b$par * scales
  final_lam <- eta_to_lambda(theta_opt[seq_len(k)], eps)$lam
  final_lp <- unpack_chol(theta_opt[(k + 1L):(k + n_chol)], k)
  final_omega_p <- tcrossprod(final_lp)
  final_omega_p <- 0.5 * (final_omega_p + t(final_omega_p))

  ev_final <- jsz_eval_with_grad(
    final_lam, final_lp, weights, mats_per, y_plus, p_plus,
    y_bar_plus, p_bar_plus, s_p_hat, n_max, dt, TRUE
  )
  k_inf_q <- ev_final$k_inf_q
  sigma_e <- sqrt(max(ev_final$sigma_e_sq, 0.0))
  log_lik_p <- ev_final$log_lik_p
  log_lik_q <- ev_final$log_lik_q
  total_ll <- log_lik_p + log_lik_q

  core <- jsz_riccati_core(
    final_lam, final_omega_p, weights, mats_per, n_max, dt,
    k_inf_override = k_inf_q
  )
  b_w <- core$b_w
  b_w_inv <- core$b_w_inv
  a_w <- core$a_w

  k1_q <- b_w %*% diag(final_lam, nrow = k, ncol = k) %*% b_w_inv
  k0x_q <- numeric(k)
  k0x_q[1L] <- k_inf_q
  k0_q <- as.numeric(b_w %*% k0x_q + (diag(k) - k1_q) %*% a_w)
  rho_1p <- as.numeric(crossprod(b_w_inv, rep(1.0, k)))
  rho_0p <- -sum(rho_1p * a_w)
  lambda_0p <- k0_p - k0_q
  lambda_1p <- k1_p - k1_q

  n_grid <- seq_len(n_max)
  inv_tau <- -1.0 / (n_grid * dt)
  a_x_n <- core$a_x_all[2L:(n_max + 1L)] * inv_tau
  b_x_n <- core$b_x_all[2L:(n_max + 1L), , drop = FALSE] * inv_tau
  b_p_yield <- b_x_n %*% b_w_inv
  a_p_yield <- a_x_n - as.numeric(b_p_yield %*% a_w)

  # Risk-neutral P-measure Riccati recursion
  a_rf <- numeric(n_max)
  b_rf <- matrix(0.0, nrow = n_max, ncol = k)
  a_prev <- 0.0
  b_prev_vec <- numeric(k)
  k1_p_t <- t(k1_p)
  for (n in seq_len(n_max)) {
    a_cur <- a_prev + sum(b_prev_vec * k0_p) +
      0.5 * as.numeric(crossprod(b_prev_vec, final_omega_p %*% b_prev_vec)) - rho_0p
    b_cur <- as.numeric(k1_p_t %*% b_prev_vec) - rho_1p
    a_rf[n] <- inv_tau[n] * a_cur
    b_rf[n, ] <- inv_tau[n] * b_cur
    a_prev <- a_cur
    b_prev_vec <- b_cur
  }

  fitted_y <- sweep(p_all %*% t(b_p_yield), 2L, a_p_yield, "+")
  rf_y <- sweep(p_all %*% t(b_rf), 2L, a_rf, "+")
  tp <- fitted_y - rf_y
  diff_y <- yields - fitted_y[, mats_per, drop = FALSE]
  yield_rmse <- sqrt(mean(diff_y * diff_y))

  n_params <- k + k * k + n_chol + k + 2L
  aic <- 2.0 * n_params - 2.0 * total_ll
  bic <- n_params * log(t_trans) - 2.0 * total_ll

  status_str <- if (res_b$convergence == 0L) {
    "Converged"
  } else {
    msg <- if (!is.null(res_b$message)) paste0(": ", res_b$message) else ""
    paste0("convergence=", res_b$convergence, msg)
  }

  out <- list(
    model = "jsz",
    n_obs = t_obs,
    n_maturities = m,
    n_factors = k,
    lambda_q = final_lam,
    k_inf_q = k_inf_q,
    r_inf_q = k_inf_q / (1.0 - final_lam[1L]),
    sigma_e = sigma_e,
    omega_p = final_omega_p,
    k0_p = k0_p,
    k1_p = k1_p,
    k0_q = k0_q,
    k1_q = k1_q,
    lambda_0p = lambda_0p,
    lambda_1p = lambda_1p,
    rho_0p = rho_0p,
    rho_1p = rho_1p,
    total_log_lik = total_ll,
    log_lik_p = log_lik_p,
    log_lik_q = log_lik_q,
    aic = aic,
    bic = bic,
    yield_rmse = yield_rmse,
    iterations = as.integer(res_b$counts[["gradient"]]),
    status = status_str,
    last_max_mat_yield = fitted_y[t_obs, n_max],
    last_max_mat_rf = rf_y[t_obs, n_max],
    last_max_mat_tp = tp[t_obs, n_max],
    a_p_obs = as.numeric(a_p_yield[mats_per]),
    b_p_obs = b_p_yield[mats_per, , drop = FALSE],
    a_p_rf_obs = as.numeric(a_rf[mats_per]),
    b_p_rf_obs = b_rf[mats_per, , drop = FALSE],
    standard_errors = NULL
  )

  if (compute_se) {
    struct_x <- c(final_lam, k_inf_q, pack_chol_raw(final_lp), max(sigma_e, 1e-7))
    d_e <- m - k
    u_hat_t <- t(u_hat)
    full_nll_steps <- function(s) {
      lam_s <- s[seq_len(k)]
      kinf_s <- s[k + 1L]
      lp_s <- unpack_chol_raw(s[(k + 2L):(k + 1L + n_chol)], k)
      sig_e_s <- s[k + 2L + n_chol]
      op_s <- tcrossprod(lp_s)
      op_s <- 0.5 * (op_s + t(op_s))
      c_s <- jsz_riccati_core(lam_s, op_s, weights, mats_per, n_max, dt, k_inf_override = kinf_s)
      err <- y_plus - sweep(p_plus %*% t(c_s$b_p_obs), 2L, c_s$a_p_obs, "+")
      ssr_t <- rowSums(err * err)
      chol_s <- t(chol(op_s))
      log_det <- 2.0 * sum(log(diag(chol_s)))
      u_solve <- forwardsolve(chol_s, u_hat_t)
      quad_p_t <- colSums(u_solve * u_solve)
      sig2 <- sig_e_s * sig_e_s
      const_p <- 0.5 * (k * TWO_PI_LN + log_det)
      const_q <- 0.5 * d_e * (TWO_PI_LN + log(sig2))
      const_p + 0.5 * quad_p_t + const_q + 0.5 * ssr_t / sig2
    }
    se_vec <- tryCatch({
      hess <- central_hessian_steps(full_nll_steps, struct_x)
      h_inv <- solve(hess)
      sqrt(pmax(diag(h_inv), 0.0))
    }, error = function(e) NULL)
    out$standard_errors <- se_vec
  }

  out
}

# ------------------------------------------------------------------------------
# 3. Vasicek (1977) exact bond pricing + Sherman-Morrison Kalman MLE
# ------------------------------------------------------------------------------

vasicek_bond_pricing <- function(kappa_p, theta_p, sigma, lam, taus) {
  kq <- kappa_p
  kq_theta_q <- kappa_p * theta_p - lam * sigma
  sig2 <- sigma * sigma
  n <- length(taus)
  a <- numeric(n)
  b <- numeric(n)
  for (i in seq_len(n)) {
    tau <- taus[i]
    x <- kq * tau
    if (abs(x) < 0.1) {
      sum_b <- 0.0
      sum_d <- 0.0
      sum_c <- 0.0
      neg_x_pow <- 1.0
      fact_mp1 <- 1.0
      pow2_mp1 <- 2.0
      for (m_idx in 0L:11L) {
        fact_mp1 <- fact_mp1 * (m_idx + 1.0)
        fact_mp2 <- fact_mp1 * (m_idx + 2.0)
        fact_mp3 <- fact_mp2 * (m_idx + 3.0)
        sum_b <- sum_b + neg_x_pow / fact_mp1
        sum_d <- sum_d + neg_x_pow / fact_mp2
        sum_c <- sum_c + neg_x_pow * (pow2_mp1 - 1.0) / fact_mp3
        neg_x_pow <- neg_x_pow * (-x)
        pow2_mp1 <- pow2_mp1 * 2.0
      }
      b[i] <- tau * sum_b
      a[i] <- -kq_theta_q * tau * tau * sum_d + sig2 * (tau^3) * sum_c
    } else {
      b_val <- -expm1(-x) / kq
      theta_q <- kq_theta_q / kq
      a[i] <- (theta_q - 0.5 * sig2 / (kq * kq)) * (b_val - tau) -
        0.25 * sig2 * b_val * b_val / kq
      b[i] <- b_val
    }
  }
  list(a = a, b = b)
}

vasicek_kalman_log_lik <- function(kappa_p, theta_p, sigma, lam, sigma_e, taus, yields, dt) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  bp <- vasicek_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
  d <- -bp$a / taus
  h <- bp$b / taus
  r_var <- sigma_e * sigma_e
  inv_r <- 1.0 / r_var
  h_rinv_h <- sum(h * h) * inv_r
  const_term <- m * TWO_PI_LN + m * log(r_var)

  y_shift <- sweep(yields, 2L, d, "-")
  r_hat <- as.numeric(y_shift %*% h) * (inv_r / h_rinv_h)
  e_perp <- y_shift - tcrossprod(r_hat, h)
  ssr_perp <- rowSums(e_perp * e_perp) * inv_r

  kp_dt <- kappa_p * dt
  f_mat <- exp(-kp_dt)
  f_sq <- f_mat * f_mat
  c_state <- theta_p * (-expm1(-kp_dt))
  stat_var <- (sigma * sigma) / (2.0 * kappa_p)
  q_var <- stat_var * (-expm1(-2.0 * kp_dt))

  r_filt <- theta_p
  p_filt <- stat_var
  var_ll <- 0.0
  for (t in seq_len(t_obs)) {
    if (t == 1L) {
      r_pred <- theta_p
      p_pred <- stat_var
    } else {
      r_pred <- c_state + f_mat * r_filt
      p_pred <- f_sq * p_filt + q_var
    }
    diff_t <- r_hat[t] - r_pred
    p_h <- p_pred * h_rinv_h
    alpha <- 1.0 + p_h
    inv_alpha <- 1.0 / alpha
    quad <- ssr_perp[t] + (h_rinv_h * diff_t * diff_t) * inv_alpha
    var_ll <- var_ll + log(alpha) + quad
    r_filt <- r_pred + (p_h * inv_alpha) * diff_t
    p_filt <- p_pred * inv_alpha
  }
  -0.5 * (t_obs * const_term + var_ll)
}

vasicek_kalman_nll_steps <- function(kappa_p, theta_p, sigma, lam, sigma_e, taus, yields, dt) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  bp <- vasicek_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
  d <- -bp$a / taus
  h <- bp$b / taus
  r_var <- sigma_e * sigma_e
  inv_r <- 1.0 / r_var
  h_rinv_h <- sum(h * h) * inv_r
  const_term <- m * TWO_PI_LN + m * log(r_var)

  y_shift <- sweep(yields, 2L, d, "-")
  r_hat <- as.numeric(y_shift %*% h) * (inv_r / h_rinv_h)
  e_perp <- y_shift - tcrossprod(r_hat, h)
  ssr_perp <- rowSums(e_perp * e_perp) * inv_r

  kp_dt <- kappa_p * dt
  f_mat <- exp(-kp_dt)
  f_sq <- f_mat * f_mat
  c_state <- theta_p * (-expm1(-kp_dt))
  stat_var <- (sigma * sigma) / (2.0 * kappa_p)
  q_var <- stat_var * (-expm1(-2.0 * kp_dt))

  r_filt <- theta_p
  p_filt <- stat_var
  out <- numeric(t_obs)
  for (t in seq_len(t_obs)) {
    if (t == 1L) {
      r_pred <- theta_p
      p_pred <- stat_var
    } else {
      r_pred <- c_state + f_mat * r_filt
      p_pred <- f_sq * p_filt + q_var
    }
    diff_t <- r_hat[t] - r_pred
    p_h <- p_pred * h_rinv_h
    alpha <- 1.0 + p_h
    inv_alpha <- 1.0 / alpha
    quad <- ssr_perp[t] + (h_rinv_h * diff_t * diff_t) * inv_alpha
    out[t] <- 0.5 * (const_term + log(alpha) + quad)
    r_filt <- r_pred + (p_h * inv_alpha) * diff_t
    p_filt <- p_pred * inv_alpha
  }
  out
}

fit_vasicek <- function(mats_yr, yields, dt = DT_MONTHLY, compute_se = TRUE) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  y0_mean <- mean(yields[, 1L])
  dy0 <- diff(yields[, 1L])
  est_sigma <- min(max(sqrt(mean(dy0 * dy0) / dt), 0.003), 0.15)

  starts <- list(
    c(0.15, y0_mean, est_sigma, -0.15),
    c(0.45, y0_mean, est_sigma * 1.2, -0.30),
    c(0.05, y0_mean, est_sigma * 0.8, -0.05)
  )

  obj <- function(u) {
    tryCatch({
      kp <- safe_exp(u[1L])
      th <- u[2L]
      sig <- safe_exp(u[3L])
      lam <- u[4L]
      se <- safe_exp(u[5L])
      ll <- vasicek_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
      if (is.finite(ll)) -ll else 1e30
    }, error = function(e) 1e30)
  }

  obj_grad <- function(u) central_grad(obj, u, 1e-6)

  best_res <- NULL
  for (st in starts) {
    u0 <- c(log(st[1L]), st[2L], log(st[3L]), st[4L], log(0.003))
    res <- optim(
      par = u0,
      fn = obj,
      gr = obj_grad,
      method = "BFGS",
      control = list(maxit = 500L, reltol = 1e-13, abstol = -Inf)
    )
    if (is.null(best_res) || (is.finite(res$value) && res$value < best_res$value)) {
      best_res <- res
    }
  }

  kp <- safe_exp(best_res$par[1L])
  th <- best_res$par[2L]
  sig <- safe_exp(best_res$par[3L])
  lam <- best_res$par[4L]
  se <- safe_exp(best_res$par[5L])
  log_lik <- vasicek_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
  bp <- vasicek_bond_pricing(kp, th, sig, lam, mats_yr)
  bond_a <- bp$a
  bond_b <- bp$b

  # RTS smoother for RMSE
  d <- -bond_a / mats_yr
  h <- bond_b / mats_yr
  r_var <- se * se
  w <- h / r_var
  h_rinv_h <- sum(h * w)
  kp_dt <- kp * dt
  f_mat <- exp(-kp_dt)
  c_state <- th * (-expm1(-kp_dt))
  stat_var <- (sig * sig) / (2.0 * kp)
  q_var <- stat_var * (-expm1(-2.0 * kp_dt))
  pred_r <- numeric(t_obs)
  pred_p <- numeric(t_obs)
  filt_r <- numeric(t_obs)
  filt_p <- numeric(t_obs)
  for (t in seq_len(t_obs)) {
    rp <- if (t == 1L) th else c_state + f_mat * filt_r[t - 1L]
    pp <- if (t == 1L) stat_var else f_mat * f_mat * filt_p[t - 1L] + q_var
    pred_r[t] <- rp
    pred_p[t] <- pp
    nu <- yields[t, ] - d - h * rp
    alpha <- 1.0 + pp * h_rinv_h
    g <- pp / alpha
    filt_r[t] <- rp + g * sum(w * nu)
    filt_p[t] <- g
  }
  smooth_r <- filt_r
  if (t_obs >= 2L) {
    for (t in seq(t_obs - 1L, 1L, by = -1L)) {
      j_gain <- if (pred_p[t + 1L] > 1e-30) (f_mat * filt_p[t]) / pred_p[t + 1L] else 0.0
      smooth_r[t] <- filt_r[t] + j_gain * (smooth_r[t + 1L] - pred_r[t + 1L])
    }
  }
  fitted_y <- sweep(tcrossprod(smooth_r, h), 2L, d, "+")
  yield_rmse <- sqrt(mean((yields - fitted_y)^2))
  n_params <- 5L

  status_str <- if (best_res$convergence == 0L) {
    "Converged"
  } else {
    msg <- if (!is.null(best_res$message)) paste0(": ", best_res$message) else ""
    paste0("convergence=", best_res$convergence, msg)
  }

  out <- list(
    model = "vasicek",
    n_obs = t_obs,
    n_maturities = m,
    kappa_p = kp,
    theta_p = th,
    sigma = sig,
    lambda = lam,
    measurement_error_std = rep(se, m),
    log_lik = log_lik,
    aic = 2.0 * n_params - 2.0 * log_lik,
    bic = n_params * log(t_obs) - 2.0 * log_lik,
    yield_rmse = yield_rmse,
    iterations = as.integer(best_res$counts[["gradient"]]),
    status = status_str,
    bond_a = bond_a,
    bond_b = bond_b,
    standard_errors = NULL
  )

  if (compute_se) {
    sx <- c(kp, th, sig, lam, se)
    se_vec <- tryCatch({
      hess <- central_hessian_steps(
        function(s) vasicek_kalman_nll_steps(s[1L], s[2L], s[3L], s[4L], s[5L], mats_yr, yields, dt),
        sx
      )
      sqrt(pmax(diag(solve(hess)), 0.0))
    }, error = function(e) NULL)
    out$standard_errors <- se_vec
  }
  out
}

# ------------------------------------------------------------------------------
# 4. Cox-Ingersoll-Ross (1985) bond pricing + Duan-Simonato (1999) QML MLE
# ------------------------------------------------------------------------------

cir_bond_pricing <- function(kappa_p, theta_p, sigma, lam, taus) {
  kq <- kappa_p + lam
  sig2 <- sigma * sigma
  gamma <- sqrt(kq * kq + 2.0 * sig2)
  feller_exp <- (2.0 * kappa_p * theta_p) / sig2

  if (kq >= 0.0) {
    g_plus_kq <- gamma + kq
    g_minus_kq <- (2.0 * sig2) / g_plus_kq
  } else {
    g_minus_kq <- gamma - kq
    g_plus_kq <- (2.0 * sig2) / g_minus_kq
  }

  eval_b <- function(s) {
    gs <- gamma * s
    (-2.0 * expm1(-gs)) / (g_plus_kq + g_minus_kq * exp(-gs))
  }

  n <- length(taus)
  a <- numeric(n)
  b <- numeric(n)
  for (i in seq_len(n)) {
    tau <- taus[i]
    g_tau <- gamma * tau
    b[i] <- eval_b(tau)
    if (g_tau < 0.05) {
      half_tau <- 0.5 * tau
      quad <- 0.0
      for (g_idx in seq_along(GL5_X)) {
        quad <- quad + GL5_W[g_idx] * eval_b(half_tau * (1.0 + GL5_X[g_idx]))
      }
      a[i] <- -kappa_p * theta_p * half_tau * quad
    } else {
      denom <- g_plus_kq + g_minus_kq * exp(-g_tau)
      a[i] <- feller_exp * (-0.5 * g_minus_kq * tau - log(denom / (2.0 * gamma)))
    }
  }
  list(a = a, b = b)
}

cir_kalman_log_lik <- function(
  kappa_p, theta_p, sigma, lam, sigma_e, taus, yields, dt, state_floor = 1e-8
) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  bp <- cir_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
  d <- -bp$a / taus
  h <- bp$b / taus
  r_var <- sigma_e * sigma_e
  inv_r <- 1.0 / r_var
  h_rinv_h <- sum(h * h) * inv_r
  const_term <- m * TWO_PI_LN + m * log(r_var)

  y_shift <- sweep(yields, 2L, d, "-")
  r_hat <- as.numeric(y_shift %*% h) * (inv_r / h_rinv_h)
  e_perp <- y_shift - tcrossprod(r_hat, h)
  ssr_perp <- rowSums(e_perp * e_perp) * inv_r

  kp_dt <- kappa_p * dt
  f_mat <- exp(-kp_dt)
  f_sq <- f_mat * f_mat
  one_minus_f <- -expm1(-kp_dt)
  c_state <- theta_p * one_minus_f
  sig2 <- sigma * sigma
  q0 <- theta_p * (sig2 / (2.0 * kappa_p)) * one_minus_f * one_minus_f
  q1 <- (sig2 / kappa_p) * f_mat * one_minus_f
  stat_var <- (theta_p * sig2) / (2.0 * kappa_p)

  r_filt <- theta_p
  p_filt <- stat_var
  var_ll <- 0.0
  trunc_count <- 0L
  for (t in seq_len(t_obs)) {
    if (t == 1L) {
      r_pred <- theta_p
      p_pred <- stat_var
    } else {
      r_prev <- if (r_filt < state_floor) state_floor else r_filt
      r_pred <- c_state + f_mat * r_filt
      p_pred <- f_sq * p_filt + (q0 + q1 * r_prev)
    }
    diff_t <- r_hat[t] - r_pred
    p_h <- p_pred * h_rinv_h
    alpha <- 1.0 + p_h
    inv_alpha <- 1.0 / alpha
    quad <- ssr_perp[t] + (h_rinv_h * diff_t * diff_t) * inv_alpha
    var_ll <- var_ll + log(alpha) + quad
    r_filt <- r_pred + (p_h * inv_alpha) * diff_t
    if (r_filt < state_floor) {
      r_filt <- state_floor
      trunc_count <- trunc_count + 1L
    }
    p_filt <- p_pred * inv_alpha
  }
  list(log_lik = -0.5 * (t_obs * const_term + var_ll), trunc_count = trunc_count)
}

cir_kalman_nll_steps <- function(
  kappa_p, theta_p, sigma, lam, sigma_e, taus, yields, dt, state_floor = 1e-8
) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  bp <- cir_bond_pricing(kappa_p, theta_p, sigma, lam, taus)
  d <- -bp$a / taus
  h <- bp$b / taus
  r_var <- sigma_e * sigma_e
  inv_r <- 1.0 / r_var
  h_rinv_h <- sum(h * h) * inv_r
  const_term <- m * TWO_PI_LN + m * log(r_var)

  y_shift <- sweep(yields, 2L, d, "-")
  r_hat <- as.numeric(y_shift %*% h) * (inv_r / h_rinv_h)
  e_perp <- y_shift - tcrossprod(r_hat, h)
  ssr_perp <- rowSums(e_perp * e_perp) * inv_r

  kp_dt <- kappa_p * dt
  f_mat <- exp(-kp_dt)
  f_sq <- f_mat * f_mat
  one_minus_f <- -expm1(-kp_dt)
  c_state <- theta_p * one_minus_f
  sig2 <- sigma * sigma
  q0 <- theta_p * (sig2 / (2.0 * kappa_p)) * one_minus_f * one_minus_f
  q1 <- (sig2 / kappa_p) * f_mat * one_minus_f
  stat_var <- (theta_p * sig2) / (2.0 * kappa_p)

  r_filt <- theta_p
  p_filt <- stat_var
  out <- numeric(t_obs)
  for (t in seq_len(t_obs)) {
    if (t == 1L) {
      r_pred <- theta_p
      p_pred <- stat_var
    } else {
      r_prev <- if (r_filt < state_floor) state_floor else r_filt
      r_pred <- c_state + f_mat * r_filt
      p_pred <- f_sq * p_filt + (q0 + q1 * r_prev)
    }
    diff_t <- r_hat[t] - r_pred
    p_h <- p_pred * h_rinv_h
    alpha <- 1.0 + p_h
    inv_alpha <- 1.0 / alpha
    quad <- ssr_perp[t] + (h_rinv_h * diff_t * diff_t) * inv_alpha
    out[t] <- 0.5 * (const_term + log(alpha) + quad)
    r_filt <- r_pred + (p_h * inv_alpha) * diff_t
    if (r_filt < state_floor) {
      r_filt <- state_floor
    }
    p_filt <- p_pred * inv_alpha
  }
  out
}

fit_cir <- function(mats_yr, yields, dt = DT_MONTHLY, compute_se = TRUE) {
  t_obs <- nrow(yields)
  m <- ncol(yields)
  theta0 <- min(max(mean(pmax(yields[, 1L], 1e-4)), 0.005), 0.25)
  starts <- list(
    c(0.20, theta0, 0.08, -0.05),
    c(0.50, theta0, 0.12, -0.10),
    c(0.08, theta0, 0.05, -0.02)
  )

  obj <- function(u) {
    tryCatch({
      kp <- safe_exp(u[1L])
      th <- safe_exp(u[2L])
      sig <- safe_exp(u[3L])
      lam <- u[4L]
      se <- safe_exp(u[5L])
      ll <- cir_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)$log_lik
      if (is.finite(ll)) -ll else 1e30
    }, error = function(e) 1e30)
  }

  obj_grad <- function(u) central_grad(obj, u, 1e-6)

  best_res <- NULL
  for (st in starts) {
    u0 <- c(log(st[1L]), log(st[2L]), log(st[3L]), st[4L], log(0.003))
    res <- optim(
      par = u0,
      fn = obj,
      gr = obj_grad,
      method = "BFGS",
      control = list(maxit = 500L, reltol = 1e-13, abstol = -Inf)
    )
    if (is.null(best_res) || (is.finite(res$value) && res$value < best_res$value)) {
      best_res <- res
    }
  }

  kp <- safe_exp(best_res$par[1L])
  th <- safe_exp(best_res$par[2L])
  sig <- safe_exp(best_res$par[3L])
  lam <- best_res$par[4L]
  se <- safe_exp(best_res$par[5L])
  kf <- cir_kalman_log_lik(kp, th, sig, lam, se, mats_yr, yields, dt)
  log_lik <- kf$log_lik
  trunc_count <- kf$trunc_count
  bp <- cir_bond_pricing(kp, th, sig, lam, mats_yr)
  bond_a <- bp$a
  bond_b <- bp$b

  # RTS smoother for RMSE
  state_floor <- 1e-8
  d <- -bond_a / mats_yr
  h <- bond_b / mats_yr
  r_var <- se * se
  w <- h / r_var
  h_rinv_h <- sum(h * w)
  kp_dt <- kp * dt
  f_mat <- exp(-kp_dt)
  one_minus_f <- -expm1(-kp_dt)
  c_state <- th * one_minus_f
  sig2 <- sig * sig
  q0 <- th * (sig2 / (2.0 * kp)) * one_minus_f * one_minus_f
  q1 <- (sig2 / kp) * f_mat * one_minus_f
  stat_var <- (th * sig2) / (2.0 * kp)
  pred_r <- numeric(t_obs)
  pred_p <- numeric(t_obs)
  filt_r <- numeric(t_obs)
  filt_p <- numeric(t_obs)
  for (t in seq_len(t_obs)) {
    if (t == 1L) {
      rp <- th
      pp <- stat_var
    } else {
      r_prev <- max(filt_r[t - 1L], state_floor)
      rp <- c_state + f_mat * filt_r[t - 1L]
      pp <- f_mat * f_mat * filt_p[t - 1L] + (q0 + q1 * r_prev)
    }
    pred_r[t] <- rp
    pred_p[t] <- pp
    nu <- yields[t, ] - d - h * rp
    alpha <- 1.0 + pp * h_rinv_h
    g <- pp / alpha
    filt_r[t] <- max(rp + g * sum(w * nu), state_floor)
    filt_p[t] <- g
  }
  smooth_r <- filt_r
  if (t_obs >= 2L) {
    for (t in seq(t_obs - 1L, 1L, by = -1L)) {
      j_gain <- if (pred_p[t + 1L] > 1e-30) (f_mat * filt_p[t]) / pred_p[t + 1L] else 0.0
      smooth_r[t] <- max(filt_r[t] + j_gain * (smooth_r[t + 1L] - pred_r[t + 1L]), state_floor)
    }
  }
  fitted_y <- sweep(tcrossprod(smooth_r, h), 2L, d, "+")
  yield_rmse <- sqrt(mean((yields - fitted_y)^2))
  n_params <- 5L

  status_str <- if (best_res$convergence == 0L) {
    "Converged"
  } else {
    msg <- if (!is.null(best_res$message)) paste0(": ", best_res$message) else ""
    paste0("convergence=", best_res$convergence, msg)
  }

  out <- list(
    model = "cir",
    n_obs = t_obs,
    n_maturities = m,
    kappa_p = kp,
    theta_p = th,
    sigma = sig,
    lambda = lam,
    feller_ratio = (2.0 * kp * th) / (sig * sig),
    measurement_error_std = rep(se, m),
    log_lik = log_lik,
    aic = 2.0 * n_params - 2.0 * log_lik,
    bic = n_params * log(t_obs) - 2.0 * log_lik,
    yield_rmse = yield_rmse,
    truncation_count = as.integer(trunc_count),
    iterations = as.integer(best_res$counts[["gradient"]]),
    status = status_str,
    bond_a = bond_a,
    bond_b = bond_b,
    standard_errors = NULL
  )

  if (compute_se) {
    sx <- c(kp, th, sig, lam, se)
    se_vec <- tryCatch({
      hess <- central_hessian_steps(
        function(s) cir_kalman_nll_steps(s[1L], s[2L], s[3L], s[4L], s[5L], mats_yr, yields, dt),
        sx
      )
      sqrt(pmax(diag(solve(hess)), 0.0))
    }, error = function(e) NULL)
    out$standard_errors <- se_vec
  }
  out
}

# ------------------------------------------------------------------------------
# JSON serialization of model estimates (exact same keys as python_results.json)
# ------------------------------------------------------------------------------

serialize_acm <- function(x) {
  j_obj(list(
    model = j_str(x$model),
    n_obs = j_int(x$n_obs),
    n_maturities = j_int(x$n_maturities),
    n_factors = j_int(x$n_factors),
    max_maturity_periods = j_int(x$max_maturity_periods),
    mu = j_vec(x$mu),
    phi = j_mat(x$phi),
    sigma = j_mat(x$sigma),
    spectral_radius = j_num(x$spectral_radius),
    delta_0 = j_num(x$delta_0),
    delta_1 = j_vec(x$delta_1),
    short_rate_variance = j_num(x$short_rate_variance),
    return_maturities_periods = j_int_vec(x$return_maturities_periods),
    intercept_a = j_vec(x$intercept_a),
    beta = j_mat(x$beta),
    slope_c = j_mat(x$slope_c),
    sigma_sq = j_num(x$sigma_sq),
    step2_r_squared = j_vec(x$step2_r_squared),
    lambda_0 = j_vec(x$lambda_0),
    lambda_1 = j_mat(x$lambda_1),
    mu_q = j_vec(x$mu_q),
    phi_q = j_mat(x$phi_q),
    se_lambda_0 = j_vec(x$se_lambda_0),
    se_lambda_1 = j_mat(x$se_lambda_1),
    z_lambda_0 = j_vec(x$z_lambda_0),
    p_lambda_0 = j_vec(x$p_lambda_0),
    cov_lambda = j_mat(x$cov_lambda),
    wald_joint = j_num(x$wald_joint),
    wald_joint_p = j_num(x$wald_joint_p),
    wald_lambda_0 = j_num(x$wald_lambda_0),
    wald_lambda_0_p = j_num(x$wald_lambda_0_p),
    wald_lambda_1 = j_num(x$wald_lambda_1),
    wald_lambda_1_p = j_num(x$wald_lambda_1_p),
    yield_rmse = j_num(x$yield_rmse),
    first_date = j_str(x$first_date),
    last_date = j_str(x$last_date),
    last_max_mat_yield = j_num(x$last_max_mat_yield),
    last_max_mat_rf = j_num(x$last_max_mat_rf),
    last_max_mat_tp = j_num(x$last_max_mat_tp),
    a_n = j_vec(x$a_n),
    b_n = j_mat(x$b_n),
    a_n_rf = j_vec(x$a_n_rf),
    b_n_rf = j_mat(x$b_n_rf),
    a_n_eh = j_vec(x$a_n_eh),
    obs_last_fitted_yields = j_vec(x$obs_last_fitted_yields),
    obs_last_risk_neutral_yields = j_vec(x$obs_last_risk_neutral_yields),
    obs_first_term_premia = j_vec(x$obs_first_term_premia),
    obs_last_term_premia = j_vec(x$obs_last_term_premia)
  ))
}

serialize_jsz <- function(x) {
  fields <- list(
    model = j_str(x$model),
    n_obs = j_int(x$n_obs),
    n_maturities = j_int(x$n_maturities),
    n_factors = j_int(x$n_factors),
    lambda_q = j_vec(x$lambda_q),
    k_inf_q = j_num(x$k_inf_q),
    r_inf_q = j_num(x$r_inf_q),
    sigma_e = j_num(x$sigma_e),
    omega_p = j_mat(x$omega_p),
    k0_p = j_vec(x$k0_p),
    k1_p = j_mat(x$k1_p),
    k0_q = j_vec(x$k0_q),
    k1_q = j_mat(x$k1_q),
    lambda_0p = j_vec(x$lambda_0p),
    lambda_1p = j_mat(x$lambda_1p),
    rho_0p = j_num(x$rho_0p),
    rho_1p = j_vec(x$rho_1p),
    total_log_lik = j_num(x$total_log_lik),
    log_lik_p = j_num(x$log_lik_p),
    log_lik_q = j_num(x$log_lik_q),
    aic = j_num(x$aic),
    bic = j_num(x$bic),
    yield_rmse = j_num(x$yield_rmse),
    iterations = j_int(x$iterations),
    status = j_str(x$status),
    last_max_mat_yield = j_num(x$last_max_mat_yield),
    last_max_mat_rf = j_num(x$last_max_mat_rf),
    last_max_mat_tp = j_num(x$last_max_mat_tp),
    a_p_obs = j_vec(x$a_p_obs),
    b_p_obs = j_mat(x$b_p_obs),
    a_p_rf_obs = j_vec(x$a_p_rf_obs),
    b_p_rf_obs = j_mat(x$b_p_rf_obs)
  )
  if (!is.null(x$standard_errors)) {
    fields$standard_errors <- j_vec(x$standard_errors)
  }
  j_obj(fields)
}

serialize_vasicek <- function(x) {
  fields <- list(
    model = j_str(x$model),
    n_obs = j_int(x$n_obs),
    n_maturities = j_int(x$n_maturities),
    kappa_p = j_num(x$kappa_p),
    theta_p = j_num(x$theta_p),
    sigma = j_num(x$sigma),
    lambda = j_num(x$lambda),
    measurement_error_std = j_vec(x$measurement_error_std),
    log_lik = j_num(x$log_lik),
    aic = j_num(x$aic),
    bic = j_num(x$bic),
    yield_rmse = j_num(x$yield_rmse),
    iterations = j_int(x$iterations),
    status = j_str(x$status),
    bond_a = j_vec(x$bond_a),
    bond_b = j_vec(x$bond_b)
  )
  if (!is.null(x$standard_errors)) {
    fields$standard_errors <- j_vec(x$standard_errors)
  }
  j_obj(fields)
}

serialize_cir <- function(x) {
  fields <- list(
    model = j_str(x$model),
    n_obs = j_int(x$n_obs),
    n_maturities = j_int(x$n_maturities),
    kappa_p = j_num(x$kappa_p),
    theta_p = j_num(x$theta_p),
    sigma = j_num(x$sigma),
    lambda = j_num(x$lambda),
    feller_ratio = j_num(x$feller_ratio),
    measurement_error_std = j_vec(x$measurement_error_std),
    log_lik = j_num(x$log_lik),
    aic = j_num(x$aic),
    bic = j_num(x$bic),
    yield_rmse = j_num(x$yield_rmse),
    truncation_count = j_int(x$truncation_count),
    iterations = j_int(x$iterations),
    status = j_str(x$status),
    bond_a = j_vec(x$bond_a),
    bond_b = j_vec(x$bond_b)
  )
  if (!is.null(x$standard_errors)) {
    fields$standard_errors <- j_vec(x$standard_errors)
  }
  j_obj(fields)
}

# ------------------------------------------------------------------------------
# Execution & timing harness
# ------------------------------------------------------------------------------

run_once <- function(ds, compute_se = TRUE) {
  t_all0 <- proc.time()[["elapsed"]]

  t0 <- proc.time()[["elapsed"]]
  acm_out <- fit_acm(ds$dates, ds$mats_yr, ds$mats_per, ds$yields)
  t_acm <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  jsz_out <- fit_jsz(ds$mats_per, ds$yields, compute_se = compute_se)
  t_jsz <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  vas_out <- fit_vasicek(ds$mats_yr, ds$yields, compute_se = compute_se)
  t_vas <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t0 <- proc.time()[["elapsed"]]
  cir_out <- fit_cir(ds$mats_yr, ds$yields, compute_se = compute_se)
  t_cir <- (proc.time()[["elapsed"]] - t0) * 1000.0

  t_total <- (proc.time()[["elapsed"]] - t_all0) * 1000.0

  list(
    total_ms = t_total,
    per_model_ms = c(acm = t_acm, jsz = t_jsz, vasicek = t_vas, cir = t_cir),
    estimates = list(
      acm = acm_out,
      jsz = jsz_out,
      vasicek = vas_out,
      cir = cir_out
    )
  )
}

main <- function() {
  repo_root <- get_repo_root()
  data_dir <- file.path(repo_root, "benchmarks", "data")
  parity_csv <- file.path(data_dir, "parity.csv")
  scale_csv <- file.path(data_dir, "scale.csv")
  out_path <- file.path(repo_root, "benchmarks", "r_results.json")

  if (!file.exists(parity_csv)) {
    stop(paste0("Missing parity dataset: ", parity_csv))
  }
  if (!file.exists(scale_csv)) {
    stop(paste0("Missing scale dataset: ", scale_csv))
  }

  # 1. Parity run on parity.csv
  parity_ds <- load_wide_csv(parity_csv)
  parity_run <- run_once(parity_ds, compute_se = TRUE)

  # 2. Scale runs on scale.csv (3 runs, or stop early if >15s/run or total >45s)
  scale_ds <- load_wide_csv(scale_csv)
  scale_n <- nrow(scale_ds$yields)
  scale_runs_ms <- numeric(0L)
  scale_per_acm <- numeric(0L)
  scale_per_jsz <- numeric(0L)
  scale_per_vas <- numeric(0L)
  scale_per_cir <- numeric(0L)

  max_scale_runs <- 3L
  scale_wall_start <- proc.time()[["elapsed"]]
  for (r_idx in seq_len(max_scale_runs)) {
    sr <- run_once(scale_ds, compute_se = TRUE)
    scale_runs_ms <- c(scale_runs_ms, sr$total_ms)
    scale_per_acm <- c(scale_per_acm, sr$per_model_ms[["acm"]])
    scale_per_jsz <- c(scale_per_jsz, sr$per_model_ms[["jsz"]])
    scale_per_vas <- c(scale_per_vas, sr$per_model_ms[["vasicek"]])
    scale_per_cir <- c(scale_per_cir, sr$per_model_ms[["cir"]])

    elapsed_scale_s <- proc.time()[["elapsed"]] - scale_wall_start
    if (r_idx == 1L && sr$total_ms > 15000.0) {
      break
    }
    if (elapsed_scale_s + (sr$total_ms / 1000.0) > 55.0) {
      break
    }
  }

  scale_ms_median <- as.numeric(median(scale_runs_ms))

  parity_metrics_json <- j_obj(list(
    acm = serialize_acm(parity_run$estimates$acm),
    jsz = serialize_jsz(parity_run$estimates$jsz),
    vasicek = serialize_vasicek(parity_run$estimates$vasicek),
    cir = serialize_cir(parity_run$estimates$cir)
  ))

  parity_per_model_json <- j_obj(list(
    acm = j_num(parity_run$per_model_ms[["acm"]]),
    jsz = j_num(parity_run$per_model_ms[["jsz"]]),
    vasicek = j_num(parity_run$per_model_ms[["vasicek"]]),
    cir = j_num(parity_run$per_model_ms[["cir"]])
  ))

  scale_per_model_json <- j_obj(list(
    acm = j_num(median(scale_per_acm)),
    jsz = j_num(median(scale_per_jsz)),
    vasicek = j_num(median(scale_per_vas)),
    cir = j_num(median(scale_per_cir))
  ))

  result_json <- j_obj(list(
    engine = j_str("R"),
    r_version = j_str(R.version.string),
    parity_metrics = parity_metrics_json,
    parity_ms = j_num(parity_run$total_ms),
    parity_per_model_ms = parity_per_model_json,
    scale_ms_median = j_num(scale_ms_median),
    scale_runs_ms = j_vec(scale_runs_ms),
    scale_per_model_ms = scale_per_model_json,
    scale_n = j_int(scale_n)
  ))

  dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
  writeLines(result_json, con = out_path, useBytes = TRUE)

  summary_json <- j_obj(list(
    output = j_str(out_path),
    r_version = j_str(R.version.string),
    parity_ms = j_num(parity_run$total_ms),
    parity_per_model_ms = parity_per_model_json,
    scale_n = j_int(scale_n),
    scale_runs = j_int(length(scale_runs_ms)),
    scale_ms_median = j_num(scale_ms_median),
    scale_per_model_ms = scale_per_model_json
  ))
  cat(summary_json, "\n", sep = "")
}

main()
