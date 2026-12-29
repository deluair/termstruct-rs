# Zero-dependency R wrapper for the compiled Rust `termstruct` CLI (`termstruct-cli`).
#
# Uses `data.table::fwrite` for high-speed temporary CSV marshaling and returns
# a tidy S3 `termstruct_fit` list with structured `data.frame` parameter tables
# (`$parameters`, `$glance`, `$wald_tests`, `$summary_table`) alongside full
# double-precision vectors and matrices.
#
# Zero external Rust crates (no extendr/Rcpp) and zero extra R packages beyond
# `data.table` (includes a self-contained base-R RFC-8259 JSON parser fallback
# when `jsonlite` is not installed).
#
# Quick example:
#   source("wrappers/r/termstruct.R")
#   fit <- termstruct_acm("benchmarks/data/parity.csv", factors = 5L)
#   print(fit)
#   fit$parameters
#   fit$glance

.termstruct_env <- new.env(parent = emptyenv())
.termstruct_env$script_dir <- tryCatch(
  {
    cmd_args <- commandArgs(trailingOnly = FALSE)
    file_arg <- grep("^--file=", cmd_args, value = TRUE)
    if (length(file_arg) > 0L) {
      dirname(normalizePath(sub("^--file=", "", file_arg[1L]), mustWork = FALSE))
    } else {
      frames <- sys.frames()
      ofile <- NULL
      for (i in rev(seq_along(frames))) {
        cand <- frames[[i]]$ofile
        if (!is.null(cand) && nzchar(cand)) {
          ofile <- cand
          break
        }
      }
      if (!is.null(ofile)) dirname(normalizePath(ofile, mustWork = FALSE)) else NULL
    }
  },
  error = function(e) NULL
)

# ------------------------------------------------------------------------------
# Binary discovery
# ------------------------------------------------------------------------------

#' Locate the compiled Rust `termstruct` executable (`termstruct-cli` crate).
#'
#' Search order: explicit `binary`, `TERMSTRUCT_BIN`, `$CARGO_TARGET_DIR`,
#' repository-local `target/{release,debug}`, `~/.cargo/bin`, and `PATH`.
#'
#' @param binary Optional explicit path to the compiled binary.
#' @return Normalized path to the executable.
termstruct_find_binary <- function(binary = NULL) {
  is_win <- identical(.Platform$OS.type, "windows")
  suffix <- if (is_win) ".exe" else ""
  bin_names <- c(paste0("termstruct", suffix), paste0("termstruct-cli", suffix))

  is_exec <- function(p) {
    if (is.null(p) || !nzchar(p) || !file.exists(p) || dir.exists(p)) {
      return(FALSE)
    }
    if (is_win) TRUE else (file.access(p, 1L) == 0L)
  }

  if (!is.null(binary) && nzchar(binary)) {
    exp_p <- path.expand(as.character(binary)[1L])
    if (is_exec(exp_p)) {
      return(normalizePath(exp_p, mustWork = TRUE))
    }
    wh <- Sys.which(exp_p)
    if (nzchar(wh)) {
      return(normalizePath(unname(wh), mustWork = TRUE))
    }
    stop("Specified termstruct binary is not executable: ", binary, call. = FALSE)
  }

  env_bin <- Sys.getenv("TERMSTRUCT_BIN", unset = "")
  if (nzchar(env_bin)) {
    exp_p <- path.expand(env_bin)
    if (is_exec(exp_p)) {
      return(normalizePath(exp_p, mustWork = TRUE))
    }
    stop("TERMSTRUCT_BIN points to a non-executable path: ", env_bin, call. = FALSE)
  }

  candidates <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    ct <- path.expand(cargo_target)
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(ct, prof, nm))
      }
    }
  }

  roots <- character(0L)
  if (!is.null(.termstruct_env$script_dir)) {
    roots <- c(roots, normalizePath(file.path(.termstruct_env$script_dir, "..", ".."), mustWork = FALSE))
  }
  roots <- unique(c(roots, getwd()))
  for (rt in roots) {
    for (prof in c("release", "debug")) {
      for (nm in bin_names) {
        candidates <- c(candidates, file.path(rt, "target", prof, nm))
      }
    }
  }

  cargo_home <- Sys.getenv("CARGO_HOME", unset = file.path(path.expand("~"), ".cargo"))
  for (nm in bin_names) {
    candidates <- c(candidates, file.path(cargo_home, "bin", nm))
  }

  for (cand in candidates) {
    if (is_exec(cand)) {
      return(normalizePath(cand, mustWork = TRUE))
    }
  }

  for (nm in c("termstruct", "termstruct-cli")) {
    wh <- Sys.which(nm)
    if (nzchar(wh)) {
      return(normalizePath(unname(wh), mustWork = TRUE))
    }
  }

  stop(
    "Could not find compiled `termstruct` binary. Build it from the repo root with:\n",
    "    cargo build --release\n",
    "or pass `binary = '/path/to/termstruct'` / set `TERMSTRUCT_BIN`.",
    call. = FALSE
  )
}

# ------------------------------------------------------------------------------
# Self-contained base-R RFC-8259 JSON parser (zero external package dependency)
# ------------------------------------------------------------------------------

.ts_simplify_array <- function(elems) {
  n <- length(elems)
  if (n == 0L) {
    return(numeric(0L))
  }
  if (all(vapply(elems, function(x) is.numeric(x) && length(x) == 1L, logical(1L)))) {
    return(as.numeric(unlist(elems, use.names = FALSE)))
  }
  if (all(vapply(elems, function(x) is.character(x) && length(x) == 1L, logical(1L)))) {
    return(as.character(unlist(elems, use.names = FALSE)))
  }
  if (all(vapply(elems, function(x) is.logical(x) && length(x) == 1L, logical(1L)))) {
    return(as.logical(unlist(elems, use.names = FALSE)))
  }
  if (all(vapply(elems, function(x) is.numeric(x) && is.null(dim(x)), logical(1L)))) {
    lens <- vapply(elems, length, integer(1L))
    if (length(unique(lens)) == 1L && lens[1L] > 0L) {
      return(matrix(
        as.numeric(unlist(elems, use.names = FALSE)),
        nrow = n,
        ncol = lens[1L],
        byrow = TRUE
      ))
    }
  }
  elems
}

.ts_parse_json_base <- function(text) {
  raw_buf <- charToRaw(enc2utf8(text))
  buf <- as.integer(raw_buf)
  n <- length(buf)
  pos <- 1L

  skip_ws <- function() {
    while (pos <= n) {
      b <- buf[pos]
      if (b == 32L || b == 9L || b == 10L || b == 13L) {
        pos <<- pos + 1L
      } else {
        break
      }
    }
  }

  parse_string <- function() {
    pos <<- pos + 1L # consume opening '"'
    start <- pos
    has_escape <- FALSE
    closed <- FALSE
    while (pos <= n) {
      b <- buf[pos]
      if (b == 34L) { # '"'
        end <- pos - 1L
        pos <<- pos + 1L
        closed <- TRUE
        if (!has_escape) {
          if (end < start) {
            return("")
          }
          return(rawToChar(raw_buf[start:end]))
        }
        break
      }
      if (b == 92L) { # '\\'
        has_escape <- TRUE
        pos <<- pos + 2L
      } else {
        pos <<- pos + 1L
      }
    }
    if (!closed) {
      stop("Unterminated JSON string", call. = FALSE)
    }
    # Slow path: decode RFC-8259 backslash escapes into UTF-8 raw bytes
    out_raw <- raw(0L)
    i <- start
    limit <- pos - 2L
    while (i <= limit) {
      if (buf[i] == 92L && i < limit) {
        nxt <- buf[i + 1L]
        if (nxt == 34L) { # '\"'
          out_raw <- c(out_raw, as.raw(34L)); i <- i + 2L
        } else if (nxt == 92L) { # '\\'
          out_raw <- c(out_raw, as.raw(92L)); i <- i + 2L
        } else if (nxt == 47L) { # '\/'
          out_raw <- c(out_raw, as.raw(47L)); i <- i + 2L
        } else if (nxt == 98L) { # '\b'
          out_raw <- c(out_raw, as.raw(8L)); i <- i + 2L
        } else if (nxt == 102L) { # '\f'
          out_raw <- c(out_raw, as.raw(12L)); i <- i + 2L
        } else if (nxt == 110L) { # '\n'
          out_raw <- c(out_raw, as.raw(10L)); i <- i + 2L
        } else if (nxt == 114L) { # '\r'
          out_raw <- c(out_raw, as.raw(13L)); i <- i + 2L
        } else if (nxt == 116L) { # '\t'
          out_raw <- c(out_raw, as.raw(9L)); i <- i + 2L
        } else if (nxt == 117L && (i + 5L) <= limit) { # '\uXXXX'
          hex <- rawToChar(raw_buf[(i + 2L):(i + 5L)])
          out_raw <- c(out_raw, charToRaw(enc2utf8(intToUtf8(strtoi(hex, 16L)))))
          i <- i + 6L
        } else {
          out_raw <- c(out_raw, raw_buf[i + 1L]); i <- i + 2L
        }
      } else {
        out_raw <- c(out_raw, raw_buf[i])
        i <- i + 1L
      }
    }
    rawToChar(out_raw)
  }

  parse_number <- function() {
    start <- pos
    while (pos <= n) {
      b <- buf[pos]
      is_num <- (b >= 48L && b <= 57L) ||
        b == 45L || b == 43L || b == 46L || b == 101L || b == 69L
      if (is_num) {
        pos <<- pos + 1L
      } else {
        break
      }
    }
    tok <- rawToChar(raw_buf[start:(pos - 1L)])
    val <- suppressWarnings(as.numeric(tok))
    if (is.na(val)) {
      stop("Invalid JSON number token: ", tok, call. = FALSE)
    }
    val
  }

  parse_value <- NULL

  parse_array <- function() {
    pos <<- pos + 1L # consume '['
    skip_ws()
    if (pos <= n && buf[pos] == 93L) { # ']'
      pos <<- pos + 1L
      return(numeric(0L))
    }
    elems <- list()
    idx <- 0L
    repeat {
      skip_ws()
      idx <- idx + 1L
      elems[[idx]] <- parse_value()
      skip_ws()
      if (pos > n) {
        stop("Unterminated JSON array", call. = FALSE)
      }
      if (buf[pos] == 44L) { # ','
        pos <<- pos + 1L
      } else if (buf[pos] == 93L) { # ']'
        pos <<- pos + 1L
        break
      } else {
        stop("Expected ',' or ']' in JSON array at byte ", pos, call. = FALSE)
      }
    }
    .ts_simplify_array(elems)
  }

  parse_object <- function() {
    pos <<- pos + 1L # consume '{'
    skip_ws()
    if (pos <= n && buf[pos] == 125L) { # '}'
      pos <<- pos + 1L
      return(list())
    }
    keys <- character(0L)
    vals <- list()
    idx <- 0L
    repeat {
      skip_ws()
      if (pos > n || buf[pos] != 34L) { # '"'
        stop("Expected JSON object key string at byte ", pos, call. = FALSE)
      }
      key <- parse_string()
      skip_ws()
      if (pos > n || buf[pos] != 58L) { # ':'
        stop("Expected ':' after JSON object key at byte ", pos, call. = FALSE)
      }
      pos <<- pos + 1L
      skip_ws()
      idx <- idx + 1L
      keys[idx] <- key
      vals[[idx]] <- parse_value()
      skip_ws()
      if (pos > n) {
        stop("Unterminated JSON object", call. = FALSE)
      }
      if (buf[pos] == 44L) { # ','
        pos <<- pos + 1L
      } else if (buf[pos] == 125L) { # '}'
        pos <<- pos + 1L
        break
      } else {
        stop("Expected ',' or '}' in JSON object at byte ", pos, call. = FALSE)
      }
    }
    names(vals) <- keys
    vals
  }

  parse_value <- function() {
    skip_ws()
    if (pos > n) {
      stop("Unexpected end of JSON input", call. = FALSE)
    }
    b <- buf[pos]
    if (b == 123L) { # '{'
      return(parse_object())
    }
    if (b == 91L) { # '['
      return(parse_array())
    }
    if (b == 34L) { # '"'
      return(parse_string())
    }
    if (b == 116L) { # 't'
      if ((pos + 3L) <= n && identical(rawToChar(raw_buf[pos:(pos + 3L)]), "true")) {
        pos <<- pos + 4L
        return(TRUE)
      }
      stop("Invalid JSON literal at byte ", pos, call. = FALSE)
    }
    if (b == 102L) { # 'f'
      if ((pos + 4L) <= n && identical(rawToChar(raw_buf[pos:(pos + 4L)]), "false")) {
        pos <<- pos + 5L
        return(FALSE)
      }
      stop("Invalid JSON literal at byte ", pos, call. = FALSE)
    }
    if (b == 110L) { # 'n'
      if ((pos + 3L) <= n && identical(rawToChar(raw_buf[pos:(pos + 3L)]), "null")) {
        pos <<- pos + 4L
        return(NULL)
      }
      stop("Invalid JSON literal at byte ", pos, call. = FALSE)
    }
    if (b == 45L || (b >= 48L && b <= 57L)) {
      return(parse_number())
    }
    stop("Unexpected JSON token at byte ", pos, call. = FALSE)
  }

  parse_value()
}

.ts_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(
      text,
      simplifyVector = TRUE,
      simplifyMatrix = TRUE,
      simplifyDataFrame = FALSE
    ))
  }
  .ts_parse_json_base(text)
}

# ------------------------------------------------------------------------------
# CSV marshaling via data.table::fwrite
# ------------------------------------------------------------------------------

.ts_default_monthly_dates <- function(n_obs) {
  idx <- seq.int(0L, n_obs - 1L)
  yr <- 2000L + (idx %/% 12L)
  mo <- (idx %% 12L) + 1L
  sprintf("%04d-%02d-28", yr, mo)
}

.ts_format_maturity_headers <- function(maturities) {
  if (is.character(maturities)) {
    hdr <- trimws(maturities)
    if (any(!nzchar(hdr))) {
      stop("Maturity header strings cannot be empty.", call. = FALSE)
    }
    return(hdr)
  }
  vals <- as.numeric(maturities)
  if (any(is.na(vals)) || any(!is.finite(vals)) || any(vals <= 0.0)) {
    stop("Numeric maturities must be finite and strictly positive.", call. = FALSE)
  }
  sprintf("%.12g", vals)
}

.ts_prepare_input_csv <- function(data, maturities = NULL, dates = NULL,
                                  units = c("decimal", "percent"),
                                  format = c("auto", "nyfed", "ust", "wide")) {
  units <- match.arg(units)
  format <- match.arg(format)

  if (is.character(data) && length(data) == 1L) {
    path <- path.expand(data)
    if (!file.exists(path)) {
      stop("Input CSV file not found: ", path, call. = FALSE)
    }
    if (identical(units, "percent") && identical(format, "wide")) {
      if (!requireNamespace("data.table", quietly = TRUE)) {
        stop("Package 'data.table' is required to rescale wide percent CSV inputs.", call. = FALSE)
      }
      dt <- data.table::fread(path, data.table = FALSE, check.names = FALSE, showProgress = FALSE)
      return(.ts_prepare_input_csv(dt, maturities = maturities, dates = dates,
                                   units = "percent", format = "wide"))
    }
    return(list(path = normalizePath(path, mustWork = TRUE), format = format, cleanup = FALSE))
  }

  if (!requireNamespace("data.table", quietly = TRUE)) {
    stop(
      "Package 'data.table' is required for in-memory CSV marshaling (`data.table::fwrite`).",
      call. = FALSE
    )
  }

  if (is.data.frame(data)) {
    df <- as.data.frame(data, stringsAsFactors = FALSE, check.names = FALSE)
    nms <- colnames(df)
    date_idx <- which(tolower(trimws(nms)) == "date")
    if (length(date_idx) >= 1L) {
      d_col <- date_idx[1L]
      date_vec <- as.character(df[[d_col]])
      y_df <- df[, -d_col, drop = FALSE]
    } else if (inherits(df[[1L]], c("Date", "POSIXt", "character", "factor"))) {
      date_vec <- as.character(df[[1L]])
      y_df <- df[, -1L, drop = FALSE]
    } else {
      date_vec <- if (!is.null(dates)) as.character(dates) else .ts_default_monthly_dates(nrow(df))
      y_df <- df
    }
    if (!is.null(dates)) {
      date_vec <- as.character(dates)
    }
    y_mat <- as.matrix(y_df)
    storage.mode(y_mat) <- "double"
    headers <- if (!is.null(maturities)) {
      .ts_format_maturity_headers(maturities)
    } else {
      colnames(y_df)
    }
  } else if (is.matrix(data)) {
    y_mat <- data
    storage.mode(y_mat) <- "double"
    if (is.null(maturities)) {
      if (!is.null(colnames(y_mat))) {
        headers <- colnames(y_mat)
      } else {
        stop(
          "`maturities` (e.g., 1:10 or c('1Y', '2Y', ...)) is required for unnamed matrix inputs.",
          call. = FALSE
        )
      }
    } else {
      headers <- .ts_format_maturity_headers(maturities)
    }
    date_vec <- if (!is.null(dates)) {
      as.character(dates)
    } else if (!is.null(rownames(y_mat))) {
      rownames(y_mat)
    } else {
      .ts_default_monthly_dates(nrow(y_mat))
    }
  } else {
    stop("`data` must be a CSV path, data.frame/data.table, or numeric matrix.", call. = FALSE)
  }

  if (nrow(y_mat) < 2L || ncol(y_mat) < 1L) {
    stop("Yield panel requires at least 2 rows and 1 maturity column.", call. = FALSE)
  }
  if (length(date_vec) != nrow(y_mat)) {
    stop("Length of `dates` must match number of rows in yield panel.", call. = FALSE)
  }
  if (length(headers) != ncol(y_mat)) {
    stop("Length of `maturities` must match number of yield columns.", call. = FALSE)
  }
  if (any(!is.finite(y_mat))) {
    stop("Yield panel contains NA, NaN, or infinite values.", call. = FALSE)
  }

  if (identical(units, "percent")) {
    y_mat <- y_mat * 0.01
  }

  out_dt <- data.table::as.data.table(y_mat)
  data.table::setnames(out_dt, headers)
  out_dt <- cbind(data.table::data.table(date = date_vec), out_dt)

  tmp_csv <- tempfile(pattern = "termstruct_in_", fileext = ".csv")
  data.table::fwrite(
    out_dt,
    file = tmp_csv,
    sep = ",",
    col.names = TRUE,
    row.names = FALSE,
    dateTimeAs = "ISO",
    showProgress = FALSE
  )
  list(path = tmp_csv, format = "wide", cleanup = TRUE)
}

# ------------------------------------------------------------------------------
# Tidy result builders (data.frames + labeled matrices)
# ------------------------------------------------------------------------------

.ts_name_square_factors <- function(mat, k) {
  if (is.matrix(mat) && nrow(mat) == k && ncol(mat) == k) {
    nms <- paste0("PC", seq_len(k))
    dimnames(mat) <- list(nms, nms)
  }
  mat
}

.ts_tidy_acm <- function(res) {
  k <- as.integer(res$n_factors)
  f_names <- paste0("PC", seq_len(k))
  if (is.numeric(res$mu) && length(res$mu) == k) names(res$mu) <- f_names
  if (is.numeric(res$delta_1) && length(res$delta_1) == k) names(res$delta_1) <- f_names
  if (is.numeric(res$lambda_0) && length(res$lambda_0) == k) names(res$lambda_0) <- f_names
  if (is.numeric(res$mu_q) && length(res$mu_q) == k) names(res$mu_q) <- f_names
  if (is.numeric(res$se_lambda_0) && length(res$se_lambda_0) == k) names(res$se_lambda_0) <- f_names
  res$phi <- .ts_name_square_factors(res$phi, k)
  res$sigma <- .ts_name_square_factors(res$sigma, k)
  res$lambda_1 <- .ts_name_square_factors(res$lambda_1, k)
  res$phi_q <- .ts_name_square_factors(res$phi_q, k)
  res$se_lambda_1 <- .ts_name_square_factors(res$se_lambda_1, k)

  res$parameters <- data.frame(
    parameter = paste0("lambda_0[", f_names, "]"),
    estimate = as.numeric(res$lambda_0),
    std_error = as.numeric(res$se_lambda_0),
    z_stat = as.numeric(res$z_lambda_0),
    p_value = as.numeric(res$p_lambda_0),
    stringsAsFactors = FALSE
  )
  if (!is.null(res$bootstrap)) {
    res$parameters$boot_se <- as.numeric(res$bootstrap$se_lambda_0)
    res$parameters$boot_ci_low <- as.numeric(res$bootstrap$ci_low_lambda_0)
    res$parameters$boot_ci_high <- as.numeric(res$bootstrap$ci_high_lambda_0)
    res$bootstrap$se_lambda_1 <- .ts_name_square_factors(res$bootstrap$se_lambda_1, k)
  }

  res$wald_tests <- data.frame(
    hypothesis = c("H0: Lambda = 0 (joint)", "H0: lambda_0 = 0", "H0: lambda_1 = 0"),
    chi2 = c(res$wald_joint, res$wald_lambda_0, res$wald_lambda_1),
    p_value = c(res$wald_joint_p, res$wald_lambda_0_p, res$wald_lambda_1_p),
    stringsAsFactors = FALSE
  )

  res$glance <- data.frame(
    model = "acm",
    n_obs = as.integer(res$n_obs),
    n_maturities = as.integer(res$n_maturities),
    n_factors = k,
    yield_rmse = as.numeric(res$yield_rmse),
    yield_rmse_bps = as.numeric(res$yield_rmse) * 1e4,
    spectral_radius = as.numeric(res$spectral_radius),
    wald_joint = as.numeric(res$wald_joint),
    wald_joint_p = as.numeric(res$wald_joint_p),
    last_max_mat_tp = as.numeric(res$last_max_mat_tp),
    fit_ms = if (!is.null(res$fit_ms)) as.numeric(res$fit_ms) else NA_real_,
    elapsed_ms = if (!is.null(res$elapsed_ms)) as.numeric(res$elapsed_ms) else NA_real_,
    stringsAsFactors = FALSE
  )
  res
}

.ts_tidy_jsz <- function(res) {
  k <- as.integer(res$n_factors)
  f_names <- paste0("PC", seq_len(k))
  res$omega_p <- .ts_name_square_factors(res$omega_p, k)
  res$k1_p <- .ts_name_square_factors(res$k1_p, k)
  res$k1_q <- .ts_name_square_factors(res$k1_q, k)
  res$lambda_1p <- .ts_name_square_factors(res$lambda_1p, k)

  # Structural SE order matches crates/termstruct-core/src/jsz.rs:
  # [lambda_q (K), k_inf_q (1), vech(L_P) (K(K+1)/2), sigma_e (1)]
  p_names <- c(paste0("lambda_q[", seq_len(k), "]"), "k_inf_q")
  ests <- c(as.numeric(res$lambda_q), as.numeric(res$k_inf_q))
  omega_mat <- matrix(as.numeric(res$omega_p), nrow = k, ncol = k)
  chol_lp <- tryCatch(t(chol(omega_mat)), error = function(e) matrix(NA_real_, k, k))
  for (i in seq_len(k)) {
    for (j in seq_len(i)) {
      p_names <- c(p_names, sprintf("L_P[%d,%d]", i, j))
      ests <- c(ests, chol_lp[i, j])
    }
  }
  p_names <- c(p_names, "sigma_e")
  ests <- c(ests, as.numeric(res$sigma_e))

  n_p <- length(p_names)
  se_vec <- if (!is.null(res$standard_errors) && length(res$standard_errors) == n_p) {
    as.numeric(res$standard_errors)
  } else {
    rep(NA_real_, n_p)
  }
  sse_vec <- if (!is.null(res$sandwich_standard_errors) && length(res$sandwich_standard_errors) == n_p) {
    as.numeric(res$sandwich_standard_errors)
  } else {
    rep(NA_real_, n_p)
  }
  pv_vec <- if (!is.null(res$p_values) && length(res$p_values) == n_p) {
    as.numeric(res$p_values)
  } else {
    rep(NA_real_, n_p)
  }

  res$parameters <- data.frame(
    parameter = p_names,
    estimate = ests,
    std_error = se_vec,
    sandwich_se = sse_vec,
    p_value = pv_vec,
    stringsAsFactors = FALSE
  )

  res$glance <- data.frame(
    model = "jsz",
    n_obs = as.integer(res$n_obs),
    n_maturities = as.integer(res$n_maturities),
    n_factors = k,
    yield_rmse = as.numeric(res$yield_rmse),
    yield_rmse_bps = as.numeric(res$yield_rmse) * 1e4,
    total_log_lik = as.numeric(res$total_log_lik),
    log_lik_p = as.numeric(res$log_lik_p),
    log_lik_q = as.numeric(res$log_lik_q),
    aic = as.numeric(res$aic),
    bic = as.numeric(res$bic),
    iterations = as.integer(res$iterations),
    status = as.character(res$status),
    fit_ms = if (!is.null(res$fit_ms)) as.numeric(res$fit_ms) else NA_real_,
    elapsed_ms = if (!is.null(res$elapsed_ms)) as.numeric(res$elapsed_ms) else NA_real_,
    stringsAsFactors = FALSE
  )
  res
}

.ts_tidy_short_rate <- function(res, model_name) {
  me <- as.numeric(res$measurement_error_std)
  m <- length(me)
  se_len <- if (!is.null(res$standard_errors)) length(res$standard_errors) else 0L
  is_hetero <- (se_len == (4L + m)) || (m > 1L && max(abs(me - me[1L])) > 1e-14)

  if (is_hetero) {
    p_names <- c("kappa_p", "theta_p", "sigma", "lambda", paste0("sigma_e[", seq_len(m), "]"))
    ests <- c(res$kappa_p, res$theta_p, res$sigma, res$lambda, me)
  } else {
    p_names <- c("kappa_p", "theta_p", "sigma", "lambda", "sigma_e")
    ests <- c(res$kappa_p, res$theta_p, res$sigma, res$lambda, me[1L])
  }

  n_p <- length(p_names)
  se_vec <- if (!is.null(res$standard_errors) && length(res$standard_errors) == n_p) {
    as.numeric(res$standard_errors)
  } else {
    rep(NA_real_, n_p)
  }
  sse_vec <- if (!is.null(res$sandwich_standard_errors) && length(res$sandwich_standard_errors) == n_p) {
    as.numeric(res$sandwich_standard_errors)
  } else {
    rep(NA_real_, n_p)
  }
  pv_vec <- if (!is.null(res$p_values) && length(res$p_values) == n_p) {
    as.numeric(res$p_values)
  } else {
    rep(NA_real_, n_p)
  }

  res$parameters <- data.frame(
    parameter = p_names,
    estimate = as.numeric(ests),
    std_error = se_vec,
    sandwich_se = sse_vec,
    p_value = pv_vec,
    stringsAsFactors = FALSE
  )

  glance <- data.frame(
    model = model_name,
    n_obs = as.integer(res$n_obs),
    n_maturities = as.integer(res$n_maturities),
    n_factors = 1L,
    yield_rmse = as.numeric(res$yield_rmse),
    yield_rmse_bps = as.numeric(res$yield_rmse) * 1e4,
    log_lik = as.numeric(res$log_lik),
    aic = as.numeric(res$aic),
    bic = as.numeric(res$bic),
    iterations = as.integer(res$iterations),
    status = as.character(res$status),
    fit_ms = if (!is.null(res$fit_ms)) as.numeric(res$fit_ms) else NA_real_,
    elapsed_ms = if (!is.null(res$elapsed_ms)) as.numeric(res$elapsed_ms) else NA_real_,
    stringsAsFactors = FALSE
  )
  if (identical(model_name, "cir")) {
    glance$feller_ratio <- as.numeric(res$feller_ratio)
    glance$truncation_count <- as.integer(res$truncation_count)
  }
  res$glance <- glance
  res
}

.ts_tidy_result <- function(raw) {
  if (!is.null(raw$model)) {
    m <- tolower(as.character(raw$model))
    out <- switch(
      m,
      acm = .ts_tidy_acm(raw),
      jsz = .ts_tidy_jsz(raw),
      vasicek = .ts_tidy_short_rate(raw, "vasicek"),
      cir = .ts_tidy_short_rate(raw, "cir"),
      raw
    )
    return(structure(out, class = c("termstruct_fit", "list")))
  }

  # Multi-model payload (`estimate --model all` or `parity`)
  rows <- list()
  if (!is.null(raw$acm)) {
    raw$acm <- structure(.ts_tidy_acm(raw$acm), class = c("termstruct_fit", "list"))
    rows[[length(rows) + 1L]] <- data.frame(
      model = "acm",
      n_obs = as.integer(raw$acm$n_obs),
      n_maturities = as.integer(raw$acm$n_maturities),
      n_factors = as.integer(raw$acm$n_factors),
      yield_rmse_bps = as.numeric(raw$acm$yield_rmse) * 1e4,
      log_lik = NA_real_,
      aic = NA_real_,
      bic = NA_real_,
      stringsAsFactors = FALSE
    )
  }
  if (!is.null(raw$jsz)) {
    raw$jsz <- structure(.ts_tidy_jsz(raw$jsz), class = c("termstruct_fit", "list"))
    rows[[length(rows) + 1L]] <- data.frame(
      model = "jsz",
      n_obs = as.integer(raw$jsz$n_obs),
      n_maturities = as.integer(raw$jsz$n_maturities),
      n_factors = as.integer(raw$jsz$n_factors),
      yield_rmse_bps = as.numeric(raw$jsz$yield_rmse) * 1e4,
      log_lik = as.numeric(raw$jsz$total_log_lik),
      aic = as.numeric(raw$jsz$aic),
      bic = as.numeric(raw$jsz$bic),
      stringsAsFactors = FALSE
    )
  }
  if (!is.null(raw$vasicek)) {
    raw$vasicek <- structure(.ts_tidy_short_rate(raw$vasicek, "vasicek"), class = c("termstruct_fit", "list"))
    rows[[length(rows) + 1L]] <- data.frame(
      model = "vasicek",
      n_obs = as.integer(raw$vasicek$n_obs),
      n_maturities = as.integer(raw$vasicek$n_maturities),
      n_factors = 1L,
      yield_rmse_bps = as.numeric(raw$vasicek$yield_rmse) * 1e4,
      log_lik = as.numeric(raw$vasicek$log_lik),
      aic = as.numeric(raw$vasicek$aic),
      bic = as.numeric(raw$vasicek$bic),
      stringsAsFactors = FALSE
    )
  }
  if (!is.null(raw$cir)) {
    raw$cir <- structure(.ts_tidy_short_rate(raw$cir, "cir"), class = c("termstruct_fit", "list"))
    rows[[length(rows) + 1L]] <- data.frame(
      model = "cir",
      n_obs = as.integer(raw$cir$n_obs),
      n_maturities = as.integer(raw$cir$n_maturities),
      n_factors = 1L,
      yield_rmse_bps = as.numeric(raw$cir$yield_rmse) * 1e4,
      log_lik = as.numeric(raw$cir$log_lik),
      aic = as.numeric(raw$cir$aic),
      bic = as.numeric(raw$cir$bic),
      stringsAsFactors = FALSE
    )
  }
  if (length(rows) > 0L) {
    raw$summary_table <- do.call(rbind, rows)
    rownames(raw$summary_table) <- NULL
  }
  structure(raw, class = c("termstruct_fit", "list"))
}

# ------------------------------------------------------------------------------
# CLI runner & public API
# ------------------------------------------------------------------------------

.ts_run_cli <- function(cli_args, binary = NULL, use_output_file = TRUE) {
  bin_path <- termstruct_find_binary(binary)
  err_file <- tempfile(pattern = "termstruct_err_", fileext = ".log")
  on.exit(unlink(err_file), add = TRUE)

  if (use_output_file) {
    out_json <- tempfile(pattern = "termstruct_out_", fileext = ".json")
    on.exit(unlink(out_json), add = TRUE)
    full_args <- c(cli_args, "--output", shQuote(out_json))
    status <- system2(bin_path, args = full_args, stdout = FALSE, stderr = err_file)
    if (!identical(as.integer(status), 0L) || !file.exists(out_json)) {
      err_txt <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
      stop(sprintf("termstruct failed (exit %s): %s", status, err_txt), call. = FALSE)
    }
    sz <- file.info(out_json)$size
    if (is.na(sz) || sz <= 0L) {
      stop("termstruct produced an empty JSON output file.", call. = FALSE)
    }
    json_text <- readChar(out_json, nchars = sz, useBytes = TRUE)
  } else {
    out_lines <- suppressWarnings(system2(bin_path, args = cli_args, stdout = TRUE, stderr = err_file))
    status <- attr(out_lines, "status")
    if (!is.null(status) && !identical(as.integer(status), 0L)) {
      err_txt <- if (file.exists(err_file)) paste(readLines(err_file, warn = FALSE), collapse = "\n") else ""
      stop(sprintf("termstruct failed (exit %s): %s", status, err_txt), call. = FALSE)
    }
    json_text <- paste(out_lines, collapse = "\n")
  }

  .ts_parse_json(json_text)
}

#' Query compiled `termstruct` crate metadata and default configurations.
termstruct_info <- function(binary = NULL) {
  .ts_run_cli("info", binary = binary, use_output_file = FALSE)
}

#' Estimate an affine term structure model via the compiled Rust `termstruct` CLI.
#'
#' @param data CSV file path, `data.frame`/`data.table`, or numeric matrix `(T x M)`.
#' @param model One of `"acm"`, `"jsz"`, `"vasicek"`, `"cir"`, or `"all"`.
#' @param maturities Optional vector of maturities in years or tenor labels (`"1Y"`, `"10Y"`).
#' @param dates Optional character/Date vector of length `T`.
#' @param units `"decimal"` (0.045 = 4.5%) or `"percent"` (4.5 = 4.5%).
#' @param format CSV schema hint for file inputs: `"auto"`, `"nyfed"`, `"ust"`, `"wide"`.
#' @param factors Optional integer number of pricing factors `K`.
#' @param max_maturity Maximum output maturity in periods (default `120L`).
#' @param bootstrap Optional integer ACM residual bootstrap replications `B`.
#' @param enforce_feller Logical; enforce CIR Feller condition.
#' @param heteroskedastic Logical; maturity-specific measurement error stds (Vasicek/CIR).
#' @param compute_se Logical; compute observed Fisher & sandwich SEs (`FALSE` passes `--no-se`).
#' @param threads Worker thread count (`0L` = hardware parallelism).
#' @param binary Optional explicit path to the compiled `termstruct` binary.
#' @return A tidy S3 `termstruct_fit` list with `$parameters` and `$glance` data.frames.
termstruct_estimate <- function(data,
                                model = c("acm", "jsz", "vasicek", "cir", "all"),
                                maturities = NULL,
                                dates = NULL,
                                units = c("decimal", "percent"),
                                format = c("auto", "nyfed", "ust", "wide"),
                                factors = NULL,
                                max_maturity = 120L,
                                bootstrap = NULL,
                                enforce_feller = FALSE,
                                heteroskedastic = FALSE,
                                compute_se = TRUE,
                                threads = 0L,
                                binary = NULL) {
  model <- match.arg(model)
  units <- match.arg(units)
  format <- match.arg(format)

  prep <- .ts_prepare_input_csv(
    data,
    maturities = maturities,
    dates = dates,
    units = units,
    format = format
  )
  if (isTRUE(prep$cleanup)) {
    on.exit(unlink(prep$path), add = TRUE)
  }

  cli_args <- c(
    "estimate",
    "--input", shQuote(prep$path),
    "--model", model,
    "--format", prep$format,
    "--max-maturity", as.character(as.integer(max_maturity)),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(factors)) {
    cli_args <- c(cli_args, "--factors", as.character(as.integer(factors)))
  }
  if (!is.null(bootstrap)) {
    cli_args <- c(cli_args, "--bootstrap", as.character(as.integer(bootstrap)))
  }
  if (isTRUE(enforce_feller)) {
    cli_args <- c(cli_args, "--enforce-feller")
  }
  if (isTRUE(heteroskedastic)) {
    cli_args <- c(cli_args, "--heteroskedastic")
  }
  if (!isTRUE(compute_se)) {
    cli_args <- c(cli_args, "--no-se")
  }

  raw <- .ts_run_cli(cli_args, binary = binary, use_output_file = TRUE)
  .ts_tidy_result(raw)
}

termstruct_acm <- function(data, ...) {
  termstruct_estimate(data, model = "acm", ...)
}

termstruct_jsz <- function(data, ...) {
  termstruct_estimate(data, model = "jsz", ...)
}

termstruct_vasicek <- function(data, ...) {
  termstruct_estimate(data, model = "vasicek", ...)
}

termstruct_cir <- function(data, ...) {
  termstruct_estimate(data, model = "cir", ...)
}

termstruct_all <- function(data, ...) {
  termstruct_estimate(data, model = "all", ...)
}

#' Run full 4-model parity estimation including affine loadings (`a_n`, `b_n`, `bond_a`).
termstruct_parity <- function(data,
                              maturities = NULL,
                              dates = NULL,
                              units = c("decimal", "percent"),
                              format = c("auto", "nyfed", "ust", "wide"),
                              factors = NULL,
                              max_maturity = 120L,
                              enforce_feller = FALSE,
                              heteroskedastic = FALSE,
                              compute_se = TRUE,
                              threads = 0L,
                              binary = NULL) {
  units <- match.arg(units)
  format <- match.arg(format)
  prep <- .ts_prepare_input_csv(
    data,
    maturities = maturities,
    dates = dates,
    units = units,
    format = format
  )
  if (isTRUE(prep$cleanup)) {
    on.exit(unlink(prep$path), add = TRUE)
  }

  cli_args <- c(
    "parity",
    "--input", shQuote(prep$path),
    "--format", prep$format,
    "--max-maturity", as.character(as.integer(max_maturity)),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(factors)) {
    cli_args <- c(cli_args, "--factors", as.character(as.integer(factors)))
  }
  if (isTRUE(enforce_feller)) {
    cli_args <- c(cli_args, "--enforce-feller")
  }
  if (isTRUE(heteroskedastic)) {
    cli_args <- c(cli_args, "--heteroskedastic")
  }
  if (!isTRUE(compute_se)) {
    cli_args <- c(cli_args, "--no-se")
  }

  raw <- .ts_run_cli(cli_args, binary = binary, use_output_file = TRUE)
  .ts_tidy_result(raw)
}

#' Run cold + warm end-to-end timing benchmark via `termstruct bench`.
termstruct_bench <- function(data,
                             model = c("acm", "jsz", "vasicek", "cir", "all"),
                             runs = 3L,
                             maturities = NULL,
                             dates = NULL,
                             units = c("decimal", "percent"),
                             format = c("auto", "nyfed", "ust", "wide"),
                             factors = NULL,
                             max_maturity = 120L,
                             bootstrap = NULL,
                             enforce_feller = FALSE,
                             heteroskedastic = FALSE,
                             compute_se = TRUE,
                             threads = 0L,
                             binary = NULL) {
  model <- match.arg(model)
  units <- match.arg(units)
  format <- match.arg(format)
  prep <- .ts_prepare_input_csv(
    data,
    maturities = maturities,
    dates = dates,
    units = units,
    format = format
  )
  if (isTRUE(prep$cleanup)) {
    on.exit(unlink(prep$path), add = TRUE)
  }

  cli_args <- c(
    "bench",
    "--input", shQuote(prep$path),
    "--model", model,
    "--format", prep$format,
    "--runs", as.character(as.integer(runs)),
    "--max-maturity", as.character(as.integer(max_maturity)),
    "--threads", as.character(as.integer(threads))
  )
  if (!is.null(factors)) {
    cli_args <- c(cli_args, "--factors", as.character(as.integer(factors)))
  }
  if (!is.null(bootstrap)) {
    cli_args <- c(cli_args, "--bootstrap", as.character(as.integer(bootstrap)))
  }
  if (isTRUE(enforce_feller)) {
    cli_args <- c(cli_args, "--enforce-feller")
  }
  if (isTRUE(heteroskedastic)) {
    cli_args <- c(cli_args, "--heteroskedastic")
  }
  if (!isTRUE(compute_se)) {
    cli_args <- c(cli_args, "--no-se")
  }

  .ts_run_cli(cli_args, binary = binary, use_output_file = TRUE)
}

# ------------------------------------------------------------------------------
# S3 print / summary / as.data.frame methods
# ------------------------------------------------------------------------------

print.termstruct_fit <- function(x, ...) {
  if (!is.null(x$summary_table)) {
    cat(sprintf(
      "termstruct (%s, elapsed = %.2f ms)\n\n",
      if (!is.null(x$command)) x$command else "all",
      if (!is.null(x$elapsed_ms)) x$elapsed_ms else NA_real_
    ))
    print(x$summary_table, row.names = FALSE)
    return(invisible(x))
  }
  if (!is.null(x$glance)) {
    cat(sprintf(
      "termstruct [%s] | N = %d, M = %d | RMSE = %.2f bps\n\n",
      toupper(x$model),
      x$n_obs,
      x$n_maturities,
      x$yield_rmse * 1e4
    ))
  }
  if (!is.null(x$parameters)) {
    print(x$parameters, row.names = FALSE)
  }
  if (!is.null(x$wald_tests)) {
    cat("\nWald tests:\n")
    print(x$wald_tests, row.names = FALSE)
  }
  invisible(x)
}

summary.termstruct_fit <- function(object, ...) {
  print.termstruct_fit(object, ...)
  if (!is.null(object$glance)) {
    cat("\nModel summary:\n")
    print(object$glance, row.names = FALSE)
  }
  invisible(object)
}

as.data.frame.termstruct_fit <- function(x, row.names = NULL, optional = FALSE, ...) {
  if (!is.null(x$parameters)) {
    return(x$parameters)
  }
  if (!is.null(x$summary_table)) {
    return(x$summary_table)
  }
  if (!is.null(x$glance)) {
    return(x$glance)
  }
  stop("No tabular summary available on this termstruct_fit object.", call. = FALSE)
}

# ------------------------------------------------------------------------------
# Runnable CLI example when invoked directly via `Rscript wrappers/r/termstruct.R`
# ------------------------------------------------------------------------------

if (sys.nframe() == 0L) {
  repo_root <- if (!is.null(.termstruct_env$script_dir)) {
    normalizePath(file.path(.termstruct_env$script_dir, "..", ".."), mustWork = FALSE)
  } else {
    getwd()
  }
  sample_csv <- file.path(repo_root, "benchmarks", "data", "parity.csv")
  cat("Binary:", termstruct_find_binary(), "\n")
  if (file.exists(sample_csv)) {
    all_fit <- termstruct_all(sample_csv, format = "wide")
    print(all_fit)
    cat("\nACM parameters:\n")
    print(all_fit$acm)

    if (requireNamespace("data.table", quietly = TRUE)) {
      df <- data.table::fread(sample_csv, data.table = FALSE, check.names = FALSE, showProgress = FALSE)
      acm_df <- termstruct_acm(df, factors = 5L)
      max_diff <- max(abs(acm_df$lambda_0 - all_fit$acm$lambda_0))
      cat(sprintf("\ndata.table::fwrite round-trip max |lambda_0 diff| = %.3e\n", max_diff))
    }
  } else {
    cat("Sample CSV not found at:", sample_csv, "\n")
  }
}
