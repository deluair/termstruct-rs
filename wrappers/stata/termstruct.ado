*! version 0.1.0  29dec2026
*! termstruct.ado — Zero-dependency Stata wrapper for the Rust `termstruct` CLI
*!
*! Calls the compiled pure-Rust `termstruct` binary (`termstruct-cli` crate) via
*! temporary CSV marshaling and `shell`, parses the returned JSON in pure Mata
*! (zero external SSC packages), and stores results in both `e()` and `r()`.
*!
*! Syntax:
*!   termstruct varlist [if] [in] [, Model(acm|jsz|vasicek|cir|all)
*!       Date(varname) MATurities(string) Factors(int) MAXmaturity(int 120)
*!       Boot(int) ENFORCEfeller HETeroskedastic NOSe Percent Threads(int 0)
*!       Binary(string) NOHeader]
*!
*!   termstruct using filename [, Model(acm|jsz|vasicek|cir|all)
*!       Format(auto|nyfed|ust|wide) Factors(int) MAXmaturity(int 120)
*!       Boot(int) ENFORCEfeller HETeroskedastic NOSe Threads(int 0)
*!       Binary(string) NOHeader]
*!
*! Examples:
*!   adopath ++ "wrappers/stata"
*!   termstruct using "benchmarks/data/parity.csv", model(acm) format(wide)
*!   ereturn list
*!   display e(yield_rmse_bps) e(wald_joint) e(last_max_tp)
*!   display r(yield_rmse_bps) r(wald_joint)
*!
*!   import delimited using "benchmarks/data/parity.csv", clear varnames(1) asdouble
*!   termstruct v2-v11, model(jsz) date(date) ///
*!       maturities(1 2 3 4 5 6 7 8 9 10) factors(3)
*!   display e(ll) e(aic) e(bic)

program define termstruct, eclass
    version 14.0

    local cmdline `"termstruct `0'"'

    syntax [varlist(numeric default=none)] [if] [in] [using/] ///
        [, Model(string) Date(varname) MATurities(string) ///
           Format(string) Factors(integer 0) MAXmaturity(integer 120) ///
           Boot(integer 0) ENFORCEfeller HETeroskedastic NOSe ///
           Percent Threads(integer 0) Binary(string) NOHeader]

    // -------------------------------------------------------------------------
    // 1. Validate inputs and options
    // -------------------------------------------------------------------------
    local has_vars = ("`varlist'" != "")
    local has_using = (`"`using'"' != "")
    if (!`has_vars' & !`has_using') {
        display as error "must specify either a yield varlist or using filename"
        exit 198
    }
    if (`has_vars' & `has_using') {
        display as error "cannot specify both a varlist and using filename"
        exit 198
    }

    if ("`model'" == "") {
        local model "acm"
    }
    local model = lower(strtrim("`model'"))
    if !inlist("`model'", "acm", "jsz", "vasicek", "cir", "all") {
        display as error `"invalid model(`model'): expected acm, jsz, vasicek, cir, or all"'
        exit 198
    }

    if ("`format'" == "") {
        local format "auto"
    }
    local format = lower(strtrim("`format'"))
    if !inlist("`format'", "auto", "nyfed", "ust", "wide") {
        display as error `"invalid format(`format'): expected auto, nyfed, ust, or wide"'
        exit 198
    }
    if (`factors' < 0) {
        display as error "factors() must be a positive integer"
        exit 198
    }
    if (`maxmaturity' < 1) {
        display as error "maxmaturity() must be >= 1"
        exit 198
    }
    if (`boot' < 0) {
        display as error "boot() must be >= 0"
        exit 198
    }
    if (`threads' < 0) {
        display as error "threads() must be >= 0"
        exit 198
    }

    // -------------------------------------------------------------------------
    // 2. Locate compiled Rust `termstruct` binary (`termstruct-cli` crate)
    // -------------------------------------------------------------------------
    _termstruct_find_binary, binary(`"`binary'"')
    local bin `"`r(bin)'"'

    // -------------------------------------------------------------------------
    // 3. Prepare input CSV (direct `using` file or temp CSV from Stata memory)
    // -------------------------------------------------------------------------
    tempfile csv_in json_out err_log
    local use_esample 0

    if (`has_using') {
        capture confirm file `"`using'"'
        if (_rc != 0) {
            display as error `"input CSV file not found: `using'"'
            exit 601
        }
        local csv_path `"`using'"'
        local cli_fmt "`format'"
    }
    else {
        marksample touse
        if ("`date'" != "") {
            markout `touse' `date', strok
        }
        quietly count if `touse'
        if (r(N) < 2) {
            display as error "insufficient non-missing observations (need at least 2)"
            exit 2000
        }

        local date_str_var ""
        if ("`date'" != "") {
            capture confirm string variable `date'
            if (_rc == 0) {
                local date_str_var "`date'"
            }
            else {
                tempvar dtmp
                local dfmt : format `date'
                quietly generate str48 `dtmp' = string(`date', "`dfmt'") if `touse'
                local date_str_var "`dtmp'"
            }
        }

        local scale = cond("`percent'" != "", 0.01, 1.0)
        mata: _ts_write_csv(`"`csv_in'"', `"`varlist'"', `"`touse'"', `"`date_str_var'"', `"`maturities'"', `scale')
        local csv_path `"`csv_in'"'
        local cli_fmt "wide"
        local use_esample 1
    }

    // -------------------------------------------------------------------------
    // 4. Invoke compiled Rust CLI via `shell`
    // -------------------------------------------------------------------------
    local cli_args `"estimate --input "`csv_path'" --model `model' --format `cli_fmt' --max-maturity `maxmaturity' --threads `threads' --pretty --output "`json_out'""'
    if (`factors' > 0) {
        local cli_args `"`cli_args' --factors `factors'"'
    }
    if (`boot' > 0) {
        local cli_args `"`cli_args' --bootstrap `boot'"'
    }
    if ("`enforcefeller'" != "") {
        local cli_args `"`cli_args' --enforce-feller"'
    }
    if ("`heteroskedastic'" != "") {
        local cli_args `"`cli_args' --heteroskedastic"'
    }
    if ("`nose'" != "") {
        local cli_args `"`cli_args' --no-se"'
    }

    if ("`c(os)'" == "Windows") {
        quietly shell ""`bin'" `cli_args' > nul 2> "`err_log'""
    }
    else {
        quietly shell "`bin'" `cli_args' > /dev/null 2> "`err_log'"
    }

    capture confirm file `"`json_out'"'
    if (_rc != 0) {
        display as error "termstruct binary failed to produce JSON output."
        capture confirm file `"`err_log'"'
        if (_rc == 0) {
            mata: _ts_show_error_file(`"`err_log'"')
        }
        exit 198
    }

    // -------------------------------------------------------------------------
    // 5. Parse JSON in pure Mata and populate `e()` estimation results
    // -------------------------------------------------------------------------
    tempname b_init
    local n_obs_out ""
    local has_b_out "0"
    mata: _ts_prepare_b(`"`json_out'"', "`model'", "`b_init'")

    if ("`has_b_out'" == "1") {
        if (`use_esample' == 1) {
            ereturn post `b_init', obs(`n_obs_out') esample(`touse')
        }
        else {
            ereturn post `b_init', obs(`n_obs_out')
        }
    }
    else {
        ereturn clear
    }

    mata: _ts_post_json_to_e(`"`json_out'"')

    ereturn local model "`model'"
    ereturn local cmdline `"`cmdline'"'
    ereturn local binary `"`bin'"'
    ereturn local cmd "termstruct"

    // -------------------------------------------------------------------------
    // 6. Display concise estimation summary
    // -------------------------------------------------------------------------
    if ("`noheader'" == "") {
        _termstruct_display, model("`model'")
    }

    // -------------------------------------------------------------------------
    // 7. Mirror `e()` scalars, macros, and matrices into `r()` as final step
    // -------------------------------------------------------------------------
    _termstruct_copy_e_to_r
end


// =============================================================================
// Helper subroutines
// =============================================================================

program define _termstruct_find_binary, rclass
    version 14.0
    syntax [, Binary(string)]

    local is_win = ("`c(os)'" == "Windows")
    local ext = cond(`is_win', ".exe", "")
    local sep = cond(`is_win', "\", "/")

    if (`"`binary'"' != "") {
        capture confirm file `"`binary'"'
        if (_rc == 0) {
            return local bin `"`binary'"'
            exit
        }
        // Allow explicit executable name on PATH
        return local bin `"`binary'"'
        exit
    }

    local env_bin : env TERMSTRUCT_BIN
    if (`"`env_bin'"' != "") {
        capture confirm file `"`env_bin'"'
        if (_rc == 0) {
            return local bin `"`env_bin'"'
            exit
        }
        display as error `"TERMSTRUCT_BIN points to missing file: `env_bin'"'
        exit 601
    }

    local cargo_target : env CARGO_TARGET_DIR
    if (`"`cargo_target'"' != "") {
        foreach prof in release debug {
            foreach nm in termstruct termstruct-cli {
                local cand `"`cargo_target'`sep'`prof'`sep'`nm'`ext'"'
                capture confirm file `"`cand'"'
                if (_rc == 0) {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    // Relative to this .ado file (wrappers/stata/termstruct.ado -> repo root)
    capture quietly findfile termstruct.ado
    if (_rc == 0) {
        local ado_path `"`r(fn)'"'
        local repo_root ""
        mata: _ts_dirname_up2(`"`ado_path'"')
        if (`"`repo_root'"' != "") {
            foreach prof in release debug {
                foreach nm in termstruct termstruct-cli {
                    local cand `"`repo_root'`sep'target`sep'`prof'`sep'`nm'`ext'"'
                    capture confirm file `"`cand'"'
                    if (_rc == 0) {
                        return local bin `"`cand'"'
                        exit
                    }
                }
            }
        }
    }

    // Current working directory target/{release,debug}
    local cwd `"`c(pwd)'"'
    foreach prof in release debug {
        foreach nm in termstruct termstruct-cli {
            local cand `"`cwd'`sep'target`sep'`prof'`sep'`nm'`ext'"'
            capture confirm file `"`cand'"'
            if (_rc == 0) {
                return local bin `"`cand'"'
                exit
            }
        }
    }

    // ~/.cargo/bin
    local home_dir : env HOME
    if (`"`home_dir'"' == "") {
        local home_dir : env USERPROFILE
    }
    if (`"`home_dir'"' != "") {
        foreach nm in termstruct termstruct-cli {
            local cand `"`home_dir'`sep'.cargo`sep'bin`sep'`nm'`ext'"'
            capture confirm file `"`cand'"'
            if (_rc == 0) {
                return local bin `"`cand'"'
                exit
            }
        }
    }

    // Final fallback: resolve `termstruct` on system PATH
    return local bin `"termstruct`ext'"'
end


program define _termstruct_display
    version 14.0
    syntax, Model(string)

    display as text ""
    display as text "{hline 72}"
    display as text "termstruct-rs (Rust CLI)" _col(48) "Model: " as result upper("`model'")
    display as text "{hline 72}"

    if ("`model'" == "acm") {
        display as text "Observations (N)" _col(28) "= " as result %12.0fc e(N) ///
            _col(46) as text "Maturities (M)" _col(64) "= " as result %6.0f e(n_maturities)
        display as text "Pricing factors (K)" _col(28) "= " as result %12.0f e(n_factors) ///
            _col(46) as text "Yield RMSE (bps)" _col(64) "= " as result %6.2f e(yield_rmse_bps)
        display as text "Wald H0: Lambda = 0" _col(28) "= " as result %12.2f e(wald_joint) ///
            _col(46) as text "Prob > chi2" _col(64) "= " as result %6.4f e(wald_joint_p)
        display as text "Last max-mat yield (%)" _col(28) "= " as result %12.3f (100 * e(last_max_yield)) ///
            _col(46) as text "Last term prem (%)" _col(64) "= " as result %6.3f (100 * e(last_max_tp))
        display as text "Elapsed (ms)" _col(28) "= " as result %12.2f e(elapsed_ms)
    }
    else if ("`model'" == "jsz") {
        display as text "Observations (N)" _col(28) "= " as result %12.0fc e(N) ///
            _col(46) as text "Factors (K)" _col(64) "= " as result %6.0f e(n_factors)
        display as text "Total Log-Likelihood" _col(28) "= " as result %12.2f e(ll) ///
            _col(46) as text "Yield RMSE (bps)" _col(64) "= " as result %6.2f e(yield_rmse_bps)
        display as text "AIC / BIC" _col(28) "= " as result %12.2f e(aic) ///
            as text " / " as result %12.2f e(bic)
        display as text "Status / Elapsed (ms)" _col(28) "= " as result "`e(status)'" ///
            as text " (" as result %6.2f e(elapsed_ms) as text " ms)"
    }
    else if ("`model'" == "vasicek" | "`model'" == "cir") {
        display as text "Observations (N)" _col(28) "= " as result %12.0fc e(N) ///
            _col(46) as text "Maturities (M)" _col(64) "= " as result %6.0f e(n_maturities)
        display as text "kappa_p / theta_p (%)" _col(28) "= " as result %10.6f e(kappa_p) ///
            as text " / " as result %7.3f (100 * e(theta_p))
        display as text "sigma (%) / lambda" _col(28) "= " as result %10.3f (100 * e(sigma)) ///
            as text " / " as result %10.6f e(lambda)
        if ("`model'" == "cir") {
            display as text "Feller ratio / Truncs" _col(28) "= " as result %10.4f e(feller_ratio) ///
                as text " / " as result %6.0f e(truncation_count)
        }
        display as text "Log-Likelihood / RMSE(bps)" _col(28) "= " as result %10.2f e(ll) ///
            as text " / " as result %6.2f e(yield_rmse_bps)
        display as text "Status / Elapsed (ms)" _col(28) "= " as result "`e(status)'" ///
            as text " (" as result %6.2f e(elapsed_ms) as text " ms)"
    }
    else {
        display as text "ACM     RMSE (bps)" _col(28) "= " as result %10.2f e(acm_yield_rmse_bps) ///
            _col(46) as text "Wald chi2" _col(60) "= " as result %10.2f e(acm_wald_joint)
        if !missing(e(jsz_total_log_lik)) {
            display as text "JSZ     RMSE (bps)" _col(28) "= " as result %10.2f e(jsz_yield_rmse_bps) ///
                _col(46) as text "Log-Lik" _col(60) "= " as result %10.2f e(jsz_total_log_lik)
        }
        display as text "Vasicek RMSE (bps)" _col(28) "= " as result %10.2f e(vas_yield_rmse_bps) ///
            _col(46) as text "Log-Lik" _col(60) "= " as result %10.2f e(vas_log_lik)
        display as text "CIR     RMSE (bps)" _col(28) "= " as result %10.2f e(cir_yield_rmse_bps) ///
            _col(46) as text "Log-Lik" _col(60) "= " as result %10.2f e(cir_log_lik)
        display as text "Total elapsed (ms)" _col(28) "= " as result %10.2f e(elapsed_ms)
    }

    display as text "{hline 72}"
end


program define _termstruct_copy_e_to_r, rclass
    version 14.0

    local scalars : e(scalars)
    foreach s of local scalars {
        return scalar `s' = e(`s')
    }

    local macros : e(macros)
    foreach m of local macros {
        return local `m' `"`e(`m')'"'
    }

    local mats : e(matrices)
    foreach mat of local mats {
        tempname M
        matrix `M' = e(`mat')
        return matrix `mat' = `M'
    }
end


// =============================================================================
// Pure-Mata CSV serializer & RFC-8259 JSON parser (zero external packages)
// =============================================================================

mata:
version 14.0
mata set matastrict on

struct _TsJsonCursor {
    string scalar text
    real rowvector bytes
    real scalar pos
    real scalar len
}

void _ts_dirname_up2(string scalar file_path)
{
    string scalar d1, f1, d2, f2, d3, f3
    d1 = ""; f1 = ""; d2 = ""; f2 = ""; d3 = ""; f3 = ""
    pathsplit(file_path, d1, f1)
    if (strlen(d1) > 1 & (substr(d1, strlen(d1), 1) == "/" | substr(d1, strlen(d1), 1) == "\")) {
        d1 = substr(d1, 1, strlen(d1) - 1)
    }
    pathsplit(d1, d2, f2)
    if (strlen(d2) > 1 & (substr(d2, strlen(d2), 1) == "/" | substr(d2, strlen(d2), 1) == "\")) {
        d2 = substr(d2, 1, strlen(d2) - 1)
    }
    pathsplit(d2, d3, f3)
    if (strlen(d3) > 1 & (substr(d3, strlen(d3), 1) == "/" | substr(d3, strlen(d3), 1) == "\")) {
        d3 = substr(d3, 1, strlen(d3) - 1)
    }
    st_local("repo_root", d3)
}

void _ts_show_error_file(string scalar err_path)
{
    string colvector lines
    real scalar i
    lines = cat(err_path)
    for (i = 1; i <= rows(lines); i++) {
        errprintf("%s\n", lines[i])
    }
}

void _ts_write_csv(
    string scalar csv_path,
    string scalar varlist_str,
    string scalar touse_var,
    string scalar date_str_var,
    string scalar mats_str,
    real scalar scale)
{
    string rowvector vars, hdr
    real matrix Y
    string colvector dates
    real scalar t_obs, m, t, j, fh, yr, mo
    string scalar line, d_clean

    vars = tokens(varlist_str)
    Y = st_data(., vars, touse_var)
    t_obs = rows(Y)
    m = cols(Y)
    if (t_obs < 2 | m < 1) {
        _error(3300, "yield panel requires at least 2 observations and 1 maturity column")
    }
    if (missing(Y) > 0) {
        _error(3300, "yield panel contains missing values after sample restriction")
    }

    if (strtrim(mats_str) != "") {
        hdr = tokens(mats_str)
        if (cols(hdr) != m) {
            _error(3200, "maturities() count must equal number of variables in varlist")
        }
    }
    else {
        hdr = vars
    }

    if (strtrim(date_str_var) != "") {
        dates = st_sdata(., date_str_var, touse_var)
    }
    else {
        dates = J(t_obs, 1, "")
        for (t = 1; t <= t_obs; t++) {
            yr = 2000 + floor((t - 1) / 12)
            mo = mod(t - 1, 12) + 1
            dates[t] = sprintf("%04.0f-%02.0f-28", yr, mo)
        }
    }

    fh = fopen(csv_path, "w")
    fput(fh, "date," + invtokens(hdr, ","))
    for (t = 1; t <= t_obs; t++) {
        d_clean = subinstr(strtrim(dates[t]), ",", " ", .)
        if (d_clean == "") {
            d_clean = sprintf("obs_%g", t)
        }
        line = d_clean
        for (j = 1; j <= m; j++) {
            line = line + sprintf(",%.17g", Y[t, j] * scale)
        }
        fput(fh, line)
    }
    fclose(fh)
}

struct _TsJsonCursor scalar _ts_json_open(string scalar json_path)
{
    struct _TsJsonCursor scalar c
    string colvector lines
    lines = cat(json_path)
    if (rows(lines) == 0) {
        _error(3300, "termstruct produced an empty JSON file")
    }
    c.text = invtokens(lines', " ")
    c.bytes = ascii(c.text)
    c.pos = 1
    c.len = cols(c.bytes)
    return(c)
}

void _ts_skip_ws(struct _TsJsonCursor scalar c)
{
    real scalar b
    while (c.pos <= c.len) {
        b = c.bytes[c.pos]
        if (b == 32 | b == 9 | b == 10 | b == 13) {
            c.pos = c.pos + 1
        }
        else {
            return
        }
    }
}

string scalar _ts_parse_string(struct _TsJsonCursor scalar c)
{
    real scalar start, has_esc, b, i, lim, nxt
    string scalar out

    _ts_skip_ws(c)
    if (c.pos > c.len | c.bytes[c.pos] != 34) {
        _error(3300, "expected JSON string")
    }
    c.pos = c.pos + 1
    start = c.pos
    has_esc = 0
    while (c.pos <= c.len) {
        b = c.bytes[c.pos]
        if (b == 34) {
            lim = c.pos - 1
            c.pos = c.pos + 1
            if (!has_esc) {
                if (lim < start) {
                    return("")
                }
                return(substr(c.text, start, lim - start + 1))
            }
            out = ""
            i = start
            while (i <= lim) {
                if (c.bytes[i] == 92 & i < lim) {
                    nxt = c.bytes[i + 1]
                    if (nxt == 34) out = out + char(34)
                    else if (nxt == 92) out = out + char(92)
                    else if (nxt == 47) out = out + "/"
                    else if (nxt == 98) out = out + char(8)
                    else if (nxt == 102) out = out + char(12)
                    else if (nxt == 110) out = out + char(10)
                    else if (nxt == 114) out = out + char(13)
                    else if (nxt == 116) out = out + char(9)
                    else out = out + char(nxt)
                    i = i + 2
                }
                else {
                    out = out + substr(c.text, i, 1)
                    i = i + 1
                }
            }
            return(out)
        }
        if (b == 92) {
            has_esc = 1
            c.pos = c.pos + 2
        }
        else {
            c.pos = c.pos + 1
        }
    }
    _error(3300, "unterminated JSON string")
    return("")
}

real scalar _ts_parse_number(struct _TsJsonCursor scalar c)
{
    real scalar start, b, val
    string scalar tok

    _ts_skip_ws(c)
    start = c.pos
    while (c.pos <= c.len) {
        b = c.bytes[c.pos]
        if ((b >= 48 & b <= 57) | b == 45 | b == 43 | b == 46 | b == 101 | b == 69) {
            c.pos = c.pos + 1
        }
        else {
            break
        }
    }
    tok = substr(c.text, start, c.pos - start)
    val = strtoreal(tok)
    if (missing(val)) {
        _error(3300, "invalid JSON number: " + tok)
    }
    return(val)
}

real rowvector _ts_parse_num_vec(struct _TsJsonCursor scalar c)
{
    real rowvector buf
    real scalar cap, n, b

    _ts_skip_ws(c)
    if (c.pos > c.len | c.bytes[c.pos] != 91) {
        _error(3300, "expected '[' for JSON numeric vector")
    }
    c.pos = c.pos + 1
    _ts_skip_ws(c)
    if (c.pos <= c.len & c.bytes[c.pos] == 93) {
        c.pos = c.pos + 1
        return(J(1, 0, .))
    }

    cap = 16
    buf = J(1, cap, .)
    n = 0
    while (1) {
        _ts_skip_ws(c)
        n = n + 1
        if (n > cap) {
            cap = cap * 2
            buf = buf, J(1, cap - cols(buf), .)
        }
        buf[n] = _ts_parse_number(c)
        _ts_skip_ws(c)
        if (c.pos > c.len) {
            _error(3300, "unterminated JSON array")
        }
        b = c.bytes[c.pos]
        if (b == 44) {
            c.pos = c.pos + 1
        }
        else if (b == 93) {
            c.pos = c.pos + 1
            break
        }
        else {
            _error(3300, "expected ',' or ']' in JSON numeric vector")
        }
    }
    return(buf[1, 1..n])
}

real matrix _ts_parse_num_mat(struct _TsJsonCursor scalar c)
{
    real matrix M
    real rowvector row
    real scalar first, b

    _ts_skip_ws(c)
    if (c.pos > c.len | c.bytes[c.pos] != 91) {
        _error(3300, "expected '[' for JSON matrix")
    }
    c.pos = c.pos + 1
    _ts_skip_ws(c)
    if (c.pos <= c.len & c.bytes[c.pos] == 93) {
        c.pos = c.pos + 1
        return(J(0, 0, .))
    }

    first = 1
    M = J(0, 0, .)
    while (1) {
        _ts_skip_ws(c)
        row = _ts_parse_num_vec(c)
        if (first) {
            M = row
            first = 0
        }
        else {
            M = M \ row
        }
        _ts_skip_ws(c)
        if (c.pos > c.len) {
            _error(3300, "unterminated JSON matrix")
        }
        b = c.bytes[c.pos]
        if (b == 44) {
            c.pos = c.pos + 1
        }
        else if (b == 93) {
            c.pos = c.pos + 1
            break
        }
        else {
            _error(3300, "expected ',' or ']' in JSON matrix")
        }
    }
    return(M)
}

void _ts_skip_value(struct _TsJsonCursor scalar c)
{
    real scalar b, depth

    _ts_skip_ws(c)
    if (c.pos > c.len) {
        _error(3300, "unexpected EOF in JSON")
    }
    b = c.bytes[c.pos]
    if (b == 34) {
        (void) _ts_parse_string(c)
        return
    }
    if (b == 45 | (b >= 48 & b <= 57)) {
        (void) _ts_parse_number(c)
        return
    }
    if (b == 116 | b == 110) {
        c.pos = c.pos + 4
        return
    }
    if (b == 102) {
        c.pos = c.pos + 5
        return
    }
    if (b == 123 | b == 91) {
        depth = 0
        while (c.pos <= c.len) {
            b = c.bytes[c.pos]
            if (b == 34) {
                (void) _ts_parse_string(c)
                continue
            }
            if (b == 123 | b == 91) {
                depth = depth + 1
            }
            else if (b == 125 | b == 93) {
                depth = depth - 1
                if (depth == 0) {
                    c.pos = c.pos + 1
                    return
                }
            }
            c.pos = c.pos + 1
        }
        _error(3300, "unterminated JSON container")
    }
    _error(3300, "unexpected JSON token")
}

string scalar _ts_stata_key(string scalar prefix, string scalar raw_key)
{
    string scalar k, full

    if (raw_key == "sandwich_standard_errors") k = "sandwich_se"
    else if (raw_key == "standard_errors") k = "se"
    else if (raw_key == "measurement_error_std") k = "meas_err_std"
    else if (raw_key == "return_maturities_periods") k = "ret_mat_periods"
    else if (raw_key == "max_maturity_periods") k = "max_mat_periods"
    else if (raw_key == "short_rate_variance") k = "short_rate_var"
    else if (raw_key == "last_max_mat_yield") k = "last_max_yield"
    else if (raw_key == "last_max_mat_rf") k = "last_max_rf"
    else if (raw_key == "last_max_mat_tp") k = "last_max_tp"
    else if (raw_key == "ci_low_lambda_0") k = "ci_low_l0"
    else if (raw_key == "ci_high_lambda_0") k = "ci_high_l0"
    else k = raw_key

    full = prefix + k
    if (strlen(full) > 32) {
        full = substr(full, 1, 32)
    }
    return(full)
}

void _ts_prepare_b(string scalar json_path, string scalar model, string scalar b_mat_name)
{
    struct _TsJsonCursor scalar c
    string scalar key
    real scalar n_obs, k_inf_q, sigma_e, kappa_p, theta_p, sigma_v, lambda_v, b, i
    real rowvector lambda_0, lambda_q, b_vec
    string colvector col_names
    string matrix stripe

    if (model == "all") {
        st_local("has_b_out", "0")
        return
    }

    c = _ts_json_open(json_path)
    _ts_skip_ws(c)
    if (c.pos > c.len | c.bytes[c.pos] != 123) {
        _error(3300, "expected top-level JSON object")
    }
    c.pos = c.pos + 1

    n_obs = .
    k_inf_q = .
    sigma_e = .
    kappa_p = .
    theta_p = .
    sigma_v = .
    lambda_v = .
    lambda_0 = J(1, 0, .)
    lambda_q = J(1, 0, .)

    _ts_skip_ws(c)
    if (c.pos <= c.len & c.bytes[c.pos] != 125) {
        while (1) {
            key = _ts_parse_string(c)
            _ts_skip_ws(c)
            if (c.pos > c.len | c.bytes[c.pos] != 58) _error(3300, "expected ':'")
            c.pos = c.pos + 1
            _ts_skip_ws(c)
            if (c.pos > c.len) _error(3300, "unexpected EOF in JSON object")

            if (key == "n_obs") n_obs = _ts_parse_number(c)
            else if (key == "lambda_0") lambda_0 = _ts_parse_num_vec(c)
            else if (key == "lambda_q") lambda_q = _ts_parse_num_vec(c)
            else if (key == "k_inf_q") k_inf_q = _ts_parse_number(c)
            else if (key == "sigma_e") sigma_e = _ts_parse_number(c)
            else if (key == "kappa_p") kappa_p = _ts_parse_number(c)
            else if (key == "theta_p") theta_p = _ts_parse_number(c)
            else if (key == "sigma" & (model == "vasicek" | model == "cir")) sigma_v = _ts_parse_number(c)
            else if (key == "lambda") lambda_v = _ts_parse_number(c)
            else _ts_skip_value(c)

            _ts_skip_ws(c)
            if (c.pos > c.len) _error(3300, "unterminated JSON object")
            b = c.bytes[c.pos]
            if (b == 44) c.pos = c.pos + 1
            else if (b == 125) {
                c.pos = c.pos + 1
                break
            }
            else _error(3300, "expected ',' or '}'")
        }
    }

    if (missing(n_obs)) {
        st_local("has_b_out", "0")
        return
    }

    if (model == "acm" & cols(lambda_0) > 0) {
        b_vec = lambda_0
        col_names = J(cols(b_vec), 1, "")
        for (i = 1; i <= cols(b_vec); i++) {
            col_names[i] = sprintf("lambda0_%g", i)
        }
    }
    else if (model == "jsz" & cols(lambda_q) > 0) {
        b_vec = lambda_q, k_inf_q, sigma_e
        col_names = J(cols(b_vec), 1, "")
        for (i = 1; i <= cols(lambda_q); i++) {
            col_names[i] = sprintf("lambdaq_%g", i)
        }
        col_names[cols(lambda_q) + 1] = "k_inf_q"
        col_names[cols(lambda_q) + 2] = "sigma_e"
    }
    else if ((model == "vasicek" | model == "cir") & !missing(kappa_p)) {
        b_vec = (kappa_p, theta_p, sigma_v, lambda_v)
        col_names = ("kappa_p" \ "theta_p" \ "sigma" \ "lambda")
    }
    else {
        st_local("has_b_out", "0")
        return
    }

    stripe = J(rows(col_names), 1, ""), col_names
    st_matrix(b_mat_name, b_vec)
    st_matrixcolstripe(b_mat_name, stripe)
    st_local("n_obs_out", sprintf("%.0f", n_obs))
    st_local("has_b_out", "1")
}

void _ts_post_object_to_e(struct _TsJsonCursor scalar c, string scalar prefix)
{
    string scalar key, sname, sval, sub_prefix
    real scalar b, peek_pos, peek_b, val
    real rowvector vec
    real matrix mat

    _ts_skip_ws(c)
    if (c.pos > c.len | c.bytes[c.pos] != 123) {
        _error(3300, "expected '{' for JSON object")
    }
    c.pos = c.pos + 1
    _ts_skip_ws(c)
    if (c.pos <= c.len & c.bytes[c.pos] == 125) {
        c.pos = c.pos + 1
        return
    }

    while (1) {
        key = _ts_parse_string(c)
        _ts_skip_ws(c)
        if (c.pos > c.len | c.bytes[c.pos] != 58) _error(3300, "expected ':'")
        c.pos = c.pos + 1
        _ts_skip_ws(c)
        if (c.pos > c.len) _error(3300, "unexpected EOF in JSON object")

        b = c.bytes[c.pos]
        if (b == 123) {
            // Nested object: recurse with compact prefix for known blocks
            sub_prefix = ""
            if (prefix == "" & key == "acm") sub_prefix = "acm_"
            else if (prefix == "" & key == "jsz") sub_prefix = "jsz_"
            else if (prefix == "" & key == "vasicek") sub_prefix = "vas_"
            else if (prefix == "" & key == "cir") sub_prefix = "cir_"
            else if (key == "bootstrap") sub_prefix = prefix + "boot_"
            else if (key == "max_mat_tp_summary") sub_prefix = prefix + "tp_"

            if (sub_prefix != "") {
                _ts_post_object_to_e(c, sub_prefix)
            }
            else {
                _ts_skip_value(c)
            }
        }
        else if (b == 91) {
            // Array: distinguish empty, 1D numeric vector, or 2D numeric matrix
            peek_pos = c.pos + 1
            while (peek_pos <= c.len & (c.bytes[peek_pos] == 32 | c.bytes[peek_pos] == 9 | c.bytes[peek_pos] == 10 | c.bytes[peek_pos] == 13)) {
                peek_pos = peek_pos + 1
            }
            peek_b = (peek_pos <= c.len ? c.bytes[peek_pos] : 0)
            if (peek_b == 93) {
                c.pos = peek_pos + 1
            }
            else if (peek_b == 91) {
                mat = _ts_parse_num_mat(c)
                if (rows(mat) > 0 & cols(mat) > 0) {
                    sname = _ts_stata_key(prefix, key)
                    st_matrix("e(" + sname + ")", mat)
                }
            }
            else if (peek_b == 45 | (peek_b >= 48 & peek_b <= 57)) {
                vec = _ts_parse_num_vec(c)
                if (cols(vec) > 0) {
                    sname = _ts_stata_key(prefix, key)
                    st_matrix("e(" + sname + ")", vec)
                }
            }
            else {
                _ts_skip_value(c)
            }
        }
        else if (b == 34) {
            sval = _ts_parse_string(c)
            sname = _ts_stata_key(prefix, key)
            if (sname != "cmd" & sname != "model") {
                st_global("e(" + sname + ")", sval)
            }
        }
        else if (b == 45 | (b >= 48 & b <= 57)) {
            val = _ts_parse_number(c)
            sname = _ts_stata_key(prefix, key)
            st_numscalar("e(" + sname + ")", val)
            if ((prefix == "" | prefix == "acm_") & key == "n_obs") {
                st_numscalar("e(N)", val)
            }
            if (key == "yield_rmse") {
                st_numscalar("e(" + prefix + "yield_rmse_bps)", val * 10000)
            }
            if (prefix == "" & (key == "total_log_lik" | key == "log_lik")) {
                st_numscalar("e(ll)", val)
            }
        }
        else if (b == 116) {
            c.pos = c.pos + 4
            sname = _ts_stata_key(prefix, key)
            st_numscalar("e(" + sname + ")", 1)
        }
        else if (b == 102) {
            c.pos = c.pos + 5
            sname = _ts_stata_key(prefix, key)
            st_numscalar("e(" + sname + ")", 0)
        }
        else if (b == 110) {
            c.pos = c.pos + 4
        }
        else {
            _error(3300, "unexpected token while posting JSON to e()")
        }

        _ts_skip_ws(c)
        if (c.pos > c.len) _error(3300, "unterminated JSON object")
        b = c.bytes[c.pos]
        if (b == 44) {
            c.pos = c.pos + 1
        }
        else if (b == 125) {
            c.pos = c.pos + 1
            return
        }
        else {
            _error(3300, "expected ',' or '}' in JSON object")
        }
    }
}

void _ts_post_json_to_e(string scalar json_path)
{
    struct _TsJsonCursor scalar c
    c = _ts_json_open(json_path)
    _ts_post_object_to_e(c, "")
}

end
