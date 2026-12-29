//! Zero-dependency numerical optimization (BFGS with strong Wolfe line search)
//! and central-difference observed Fisher Hessian computation.

use crate::error::{Result, TermstructError};
use crate::linalg::{dot_unrolled, norm2, norm_inf, resolve_threads, KahanSum, Matrix};

/// Strong Wolfe line-search hyperparameters.
#[derive(Debug, Clone, PartialEq)]
pub struct LineSearchConfig {
    /// Armijo sufficient-decrease constant `c1` (`0 < c1 < c2 < 1`, default `1e-4`).
    pub c1: f64,
    /// Strong Wolfe curvature constant `c2` (`c1 < c2 < 1`, default `0.9`).
    pub c2: f64,
    /// Initial trial step length (`1.0` for Newton / quasi-Newton).
    pub initial_step: f64,
    /// Maximum trial step length during bracketing.
    pub max_step: f64,
    /// Maximum function/gradient evaluations inside a single line search.
    pub max_evals: usize,
}

impl Default for LineSearchConfig {
    fn default() -> Self {
        Self {
            c1: 1e-4,
            c2: 0.9,
            initial_step: 1.0,
            max_step: 1e6,
            max_evals: 40,
        }
    }
}

/// Configuration for the unconstrained BFGS quasi-Newton minimizer.
#[derive(Debug, Clone, PartialEq)]
pub struct BfgsConfig {
    /// Maximum outer BFGS iterations.
    pub max_iterations: usize,
    /// Gradient infinity-norm convergence tolerance `||grad||_inf <= grad_tol`.
    pub grad_tol: f64,
    /// Relative objective change tolerance `|df| / max(1, |f|) <= rel_f_tol`.
    pub rel_f_tol: f64,
    /// Parameter step infinity-norm tolerance `||dx||_inf <= step_tol`.
    pub step_tol: f64,
    /// Curvature safeguard threshold `y^T s > curvature_tol * ||s|| * ||y||`.
    pub curvature_tol: f64,
    /// Strong Wolfe line-search settings.
    pub line_search: LineSearchConfig,
}

impl Default for BfgsConfig {
    fn default() -> Self {
        Self {
            max_iterations: 500,
            grad_tol: 1e-8,
            rel_f_tol: 1e-12,
            step_tol: 1e-12,
            curvature_tol: 1e-12,
            line_search: LineSearchConfig::default(),
        }
    }
}

/// Termination reason reported by [`minimize_bfgs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationStatus {
    /// Gradient infinity norm fell below `grad_tol`.
    ConvergedGradient,
    /// Relative objective change fell below `rel_f_tol` with small step.
    ConvergedObjective,
    /// Parameter step norm fell below `step_tol`.
    ConvergedStep,
    /// Reached `max_iterations` prior to satisfying strict tolerances.
    MaxIterationsReached,
    /// Line search could not find a strictly decreasing Wolfe step.
    LineSearchStalled,
}

/// Output of an unconstrained BFGS minimization run.
#[derive(Debug, Clone, PartialEq)]
pub struct BfgsResult {
    /// Minimizing parameter vector `x*`.
    pub x: Vec<f64>,
    /// Objective value `f(x*)`.
    pub value: f64,
    /// Objective gradient `grad f(x*)`.
    pub gradient: Vec<f64>,
    /// Final inverse Hessian approximation `H_k`.
    pub inverse_hessian: Matrix,
    /// Outer BFGS iterations executed.
    pub iterations: usize,
    /// Total objective evaluations performed.
    pub func_evals: usize,
    /// Total gradient evaluations performed.
    pub grad_evals: usize,
    /// Termination status.
    pub status: OptimizationStatus,
}

/// Configuration for central finite-difference Hessian / observed Fisher information matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct NumericalHessianConfig {
    /// Relative finite-difference step scale `rel_step` (~`eps^(1/4) ~ 1e-4` optimal for
    /// 2nd-order central differences): `h_i = max(rel_step * |x_i|, min(min_step, 0.1 * |x_i|))`
    /// for `|x_i| > 1e-12`, and `h_i = max(min_step, 1e-10)` near zero.
    pub rel_step: f64,
    /// Minimum absolute step floor applied near zero (clamped to `<= 0.1 * |x_i|` for tiny non-zero `x_i`).
    pub min_step: f64,
}

impl Default for NumericalHessianConfig {
    fn default() -> Self {
        Self {
            rel_step: 1e-4,
            min_step: 1e-9,
        }
    }
}

#[inline]
fn hessian_step_size(xi: f64, config: &NumericalHessianConfig) -> f64 {
    let ax = xi.abs();
    if ax > 1e-12 {
        (config.rel_step * ax).max(config.min_step.min(0.1 * ax))
    } else {
        config.min_step.max(1e-10)
    }
}

/// Reusable pre-allocated buffers for zero-allocation BFGS and strong Wolfe line search.
struct BfgsWorkspace {
    hg: Vec<f64>,
    p: Vec<f64>,
    s: Vec<f64>,
    y: Vec<f64>,
    hy: Vec<f64>,
    x_try: Vec<f64>,
    g_try: Vec<f64>,
    x_cur: Vec<f64>,
    g_cur: Vec<f64>,
    x_best: Vec<f64>,
    g_best: Vec<f64>,
}

impl BfgsWorkspace {
    fn new(n: usize) -> Self {
        Self {
            hg: vec![0.0; n],
            p: vec![0.0; n],
            s: vec![0.0; n],
            y: vec![0.0; n],
            hy: vec![0.0; n],
            x_try: vec![0.0; n],
            g_try: vec![0.0; n],
            x_cur: vec![0.0; n],
            g_cur: vec![0.0; n],
            x_best: vec![0.0; n],
            g_best: vec![0.0; n],
        }
    }
}

/// Result of a strong Wolfe line search writing accepted `(x, g)` into `ws.x_best` / `ws.g_best`.
struct LineSearchOutcome {
    alpha: f64,
    f: f64,
}

/// Strong Wolfe line search (Nocedal & Wright, Algorithms 3.5 & 3.6) with workspace reuse
/// (zero inner-loop heap allocations).
#[allow(clippy::too_many_arguments)]
fn strong_wolfe_line_search_ws<F>(
    x0: &[f64],
    f0: f64,
    dphi0: f64,
    ls: &LineSearchConfig,
    ws: &mut BfgsWorkspace,
    eval_into: &mut F,
    func_evals: &mut usize,
    grad_evals: &mut usize,
) -> Result<Option<LineSearchOutcome>>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64>,
{
    let mut evals_used = 0usize;

    let try_step = |alpha: f64,
                    ws: &mut BfgsWorkspace,
                    eval_into: &mut F,
                    func_evals: &mut usize,
                    grad_evals: &mut usize,
                    evals_used: &mut usize|
     -> Option<(f64, f64)> {
        if !alpha.is_finite() || alpha <= 0.0 || *evals_used >= ls.max_evals {
            return None;
        }
        for ((dst, &x0i), &pi) in ws.x_try.iter_mut().zip(x0.iter()).zip(ws.p.iter()) {
            let v = x0i + alpha * pi;
            if !v.is_finite() {
                return None;
            }
            *dst = v;
        }
        *evals_used += 1;
        *func_evals += 1;
        *grad_evals += 1;
        match eval_into(&ws.x_try, &mut ws.g_try) {
            Ok(f_val) if f_val.is_finite() && ws.g_try.iter().all(|v| v.is_finite()) => {
                let dphi = dot_unrolled(&ws.g_try, &ws.p);
                if dphi.is_finite() {
                    Some((f_val, dphi))
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    let mut has_best = false;
    let mut best_alpha = 0.0_f64;
    let mut best_f = f0;

    let mut alpha_prev = 0.0_f64;
    let mut phi_prev = f0;
    let mut dphi_prev = dphi0;
    let mut alpha = ls.initial_step.min(ls.max_step);

    // Backtrack geometrically if initial trial step lands outside valid parameter domain
    let mut first_eval = None;
    for _ in 0..16 {
        if let Some(res) = try_step(
            alpha,
            ws,
            eval_into,
            func_evals,
            grad_evals,
            &mut evals_used,
        ) {
            first_eval = Some(res);
            break;
        }
        alpha *= 0.25;
        if alpha < 1e-16 {
            return Ok(None);
        }
    }
    let Some((mut phi_cur, mut dphi_cur)) = first_eval else {
        return Ok(None);
    };
    ws.x_cur.copy_from_slice(&ws.x_try);
    ws.g_cur.copy_from_slice(&ws.g_try);

    if phi_cur < f0 {
        has_best = true;
        best_alpha = alpha;
        best_f = phi_cur;
        ws.x_best.copy_from_slice(&ws.x_cur);
        ws.g_best.copy_from_slice(&ws.g_cur);
    }

    let mut iter = 0usize;
    let mut bracket: Option<(f64, f64, f64, f64, f64)> = None;

    loop {
        if phi_cur > f0 + ls.c1 * alpha * dphi0 || (iter > 0 && phi_cur >= phi_prev) {
            bracket = Some((alpha_prev, alpha, phi_prev, dphi_prev, phi_cur));
            break;
        }
        if dphi_cur.abs() <= -ls.c2 * dphi0 {
            ws.x_best.copy_from_slice(&ws.x_cur);
            ws.g_best.copy_from_slice(&ws.g_cur);
            return Ok(Some(LineSearchOutcome { alpha, f: phi_cur }));
        }
        if dphi_cur >= 0.0 {
            bracket = Some((alpha, alpha_prev, phi_cur, dphi_cur, phi_prev));
            break;
        }

        alpha_prev = alpha;
        phi_prev = phi_cur;
        dphi_prev = dphi_cur;
        alpha = (alpha * 2.0).min(ls.max_step);
        if alpha <= alpha_prev || evals_used >= ls.max_evals {
            break;
        }
        match try_step(
            alpha,
            ws,
            eval_into,
            func_evals,
            grad_evals,
            &mut evals_used,
        ) {
            Some((pn, dn)) => {
                ws.x_cur.copy_from_slice(&ws.x_try);
                ws.g_cur.copy_from_slice(&ws.g_try);
                if pn < best_f {
                    has_best = true;
                    best_alpha = alpha;
                    best_f = pn;
                    ws.x_best.copy_from_slice(&ws.x_cur);
                    ws.g_best.copy_from_slice(&ws.g_cur);
                }
                phi_cur = pn;
                dphi_cur = dn;
            }
            None => {
                bracket = Some((alpha_prev, alpha, phi_prev, dphi_prev, f64::INFINITY));
                break;
            }
        }
        iter += 1;
    }

    if let Some((mut a_lo, mut a_hi, mut phi_lo, mut dphi_lo, mut phi_hi)) = bracket {
        while evals_used < ls.max_evals && (a_hi - a_lo).abs() > 1e-16 * a_hi.abs().max(1.0) {
            let a_trial = if phi_hi.is_finite() {
                let da = a_hi - a_lo;
                let denom = 2.0 * (phi_hi - phi_lo - dphi_lo * da);
                if denom.is_finite() && denom.abs() > 1e-30 {
                    let cand = a_lo - (dphi_lo * da * da) / denom;
                    let lo_b = a_lo.min(a_hi);
                    let hi_b = a_lo.max(a_hi);
                    let margin = 0.1 * (hi_b - lo_b);
                    if cand > lo_b + margin && cand < hi_b - margin {
                        cand
                    } else {
                        0.5 * (a_lo + a_hi)
                    }
                } else {
                    0.5 * (a_lo + a_hi)
                }
            } else {
                0.5 * (a_lo + a_hi)
            };

            let Some((phij, dphij)) = try_step(
                a_trial,
                ws,
                eval_into,
                func_evals,
                grad_evals,
                &mut evals_used,
            ) else {
                a_hi = a_trial;
                phi_hi = f64::INFINITY;
                continue;
            };

            if phij < best_f {
                has_best = true;
                best_alpha = a_trial;
                best_f = phij;
                ws.x_best.copy_from_slice(&ws.x_try);
                ws.g_best.copy_from_slice(&ws.g_try);
            }

            if phij > f0 + ls.c1 * a_trial * dphi0 || phij >= phi_lo {
                a_hi = a_trial;
                phi_hi = phij;
            } else {
                if dphij.abs() <= -ls.c2 * dphi0 {
                    ws.x_best.copy_from_slice(&ws.x_try);
                    ws.g_best.copy_from_slice(&ws.g_try);
                    return Ok(Some(LineSearchOutcome {
                        alpha: a_trial,
                        f: phij,
                    }));
                }
                if dphij * (a_hi - a_lo) >= 0.0 {
                    a_hi = a_lo;
                    phi_hi = phi_lo;
                }
                a_lo = a_trial;
                phi_lo = phij;
                dphi_lo = dphij;
            }
        }
    }

    if has_best && best_f < f0 {
        return Ok(Some(LineSearchOutcome {
            alpha: best_alpha,
            f: best_f,
        }));
    }
    Ok(None)
}

/// Zero-allocation inner BFGS minimizer taking an in-place gradient callback
/// `eval_into(x, grad_out) -> Result<f(x)>`.
pub fn minimize_bfgs_into<F>(
    x0: &[f64],
    config: &BfgsConfig,
    mut eval_into: F,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<f64>,
{
    let n = x0.len();
    if n == 0 {
        return Err(TermstructError::InvalidInput(
            "BFGS initial parameter vector must be non-empty".into(),
        ));
    }
    if x0.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "BFGS initial parameter vector contains non-finite values".into(),
        ));
    }

    let mut x = x0.to_vec();
    let mut g = vec![0.0; n];
    let mut f_val = eval_into(&x, &mut g)?;
    let mut func_evals = 1usize;
    let mut grad_evals = 1usize;

    if !f_val.is_finite() || g.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::NumericalInstability(
            "BFGS initial objective or gradient is non-finite".into(),
        ));
    }

    let mut h_inv = Matrix::identity(n)?;
    if norm_inf(&g) <= config.grad_tol {
        return Ok(BfgsResult {
            x,
            value: f_val,
            gradient: g,
            inverse_hessian: h_inv,
            iterations: 0,
            func_evals,
            grad_evals,
            status: OptimizationStatus::ConvergedGradient,
        });
    }

    let mut ws = BfgsWorkspace::new(n);
    let mut iterations = 0usize;
    let mut status = OptimizationStatus::MaxIterationsReached;
    let mut scaled_initial_h = false;
    let mut h_is_identity = true;

    let reset_identity = |h: &mut Matrix| {
        let s = h.as_mut_slice();
        s.fill(0.0);
        for i in 0..n {
            s[i * n + i] = 1.0;
        }
    };

    for iter in 1..=config.max_iterations {
        iterations = iter;

        // Search direction p = -H_k g_k (in-place workspace)
        h_inv.matvec_into(&g, &mut ws.hg)?;
        for i in 0..n {
            ws.p[i] = -ws.hg[i];
        }
        let mut dphi0 = dot_unrolled(&g, &ws.p);

        if !dphi0.is_finite() || dphi0 >= -1e-16 * norm2(&g) * norm2(&ws.p) {
            reset_identity(&mut h_inv);
            h_is_identity = true;
            for (dst, &gi) in ws.p.iter_mut().zip(g.iter()) {
                *dst = -gi;
            }
            dphi0 = dot_unrolled(&g, &ws.p);
        }

        let step_opt = strong_wolfe_line_search_ws(
            &x,
            f_val,
            dphi0,
            &config.line_search,
            &mut ws,
            &mut eval_into,
            &mut func_evals,
            &mut grad_evals,
        )?;

        let step = match step_opt {
            Some(st) => st,
            None => {
                if !h_is_identity {
                    reset_identity(&mut h_inv);
                    h_is_identity = true;
                    for (dst, &gi) in ws.p.iter_mut().zip(g.iter()) {
                        *dst = -gi;
                    }
                    let dphi_sd = dot_unrolled(&g, &ws.p);
                    match strong_wolfe_line_search_ws(
                        &x,
                        f_val,
                        dphi_sd,
                        &config.line_search,
                        &mut ws,
                        &mut eval_into,
                        &mut func_evals,
                        &mut grad_evals,
                    )? {
                        Some(st2) => st2,
                        None => {
                            status = OptimizationStatus::LineSearchStalled;
                            break;
                        }
                    }
                } else {
                    status = OptimizationStatus::LineSearchStalled;
                    break;
                }
            }
        };

        let _ = step.alpha;
        for i in 0..n {
            ws.s[i] = ws.x_best[i] - x[i];
            ws.y[i] = ws.g_best[i] - g[i];
        }
        let df = (f_val - step.f).abs();
        let rel_df = df / f_val.abs().max(1.0);
        let step_inf = norm_inf(&ws.s);
        let grad_inf = norm_inf(&ws.g_best);

        x.copy_from_slice(&ws.x_best);
        f_val = step.f;
        g.copy_from_slice(&ws.g_best);

        let sy = dot_unrolled(&ws.s, &ws.y);
        let s_norm = norm2(&ws.s);
        let y_norm = norm2(&ws.y);
        if sy > config.curvature_tol * s_norm * y_norm {
            let rho = 1.0 / sy;
            if !scaled_initial_h {
                let yy = y_norm * y_norm;
                if yy > 0.0 {
                    let gamma = sy / yy;
                    if gamma.is_finite() && gamma > 1e-12 && gamma < 1e12 {
                        let hd = h_inv.as_mut_slice();
                        hd.fill(0.0);
                        for i in 0..n {
                            hd[i * n + i] = gamma;
                        }
                    }
                }
                scaled_initial_h = true;
            }
            h_inv.matvec_into(&ws.y, &mut ws.hy)?;
            let yhy = dot_unrolled(&ws.y, &ws.hy);
            let coeff = (1.0 + rho * yhy) * rho;
            let h_data = h_inv.as_mut_slice();
            for i in 0..n {
                let si = ws.s[i];
                let hyi = ws.hy[i];
                let row_off = i * n;
                for j in 0..n {
                    h_data[row_off + j] +=
                        coeff * si * ws.s[j] - rho * (si * ws.hy[j] + hyi * ws.s[j]);
                }
            }
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (h_data[i * n + j] + h_data[j * n + i]);
                    h_data[i * n + j] = avg;
                    h_data[j * n + i] = avg;
                }
            }
            h_is_identity = false;
        }

        if grad_inf <= config.grad_tol {
            status = OptimizationStatus::ConvergedGradient;
            break;
        }
        if step_inf <= config.step_tol {
            if grad_inf > 1e-4 && !h_is_identity {
                // Stale/ill-conditioned inverse Hessian produced a tiny step far from optimum:
                // reset H_k = I and retry rather than falsely reporting convergence.
                reset_identity(&mut h_inv);
                h_is_identity = true;
                scaled_initial_h = false;
                continue;
            }
            status = OptimizationStatus::ConvergedStep;
            break;
        }
        if rel_df <= config.rel_f_tol && grad_inf <= 1e-4 {
            status = OptimizationStatus::ConvergedObjective;
            break;
        }
    }

    Ok(BfgsResult {
        x,
        value: f_val,
        gradient: g,
        inverse_hessian: h_inv,
        iterations,
        func_evals,
        grad_evals,
        status,
    })
}

/// Minimizes a smooth scalar objective `f(x)` with analytical or numerical gradient via BFGS.
///
/// The closure `eval` returns `(f(x), grad_f(x))` for any finite parameter vector `x`.
pub fn minimize_bfgs<F>(x0: &[f64], config: &BfgsConfig, mut eval: F) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    minimize_bfgs_into(x0, config, |x, grad_out| {
        let (f_val, g_vec) = eval(x)?;
        if g_vec.len() != grad_out.len() {
            return Err(TermstructError::DimensionMismatch {
                context: "minimize_bfgs gradient".into(),
                expected: format!("length {}", grad_out.len()),
                actual: format!("length {}", g_vec.len()),
            });
        }
        grad_out.copy_from_slice(&g_vec);
        Ok(f_val)
    })
}

/// Computes a central finite-difference gradient `grad f(x)` into pre-allocated `work` and
/// `grad_out` slices with zero heap allocations.
pub fn numerical_gradient_into<F>(
    x: &[f64],
    work: &mut [f64],
    grad_out: &mut [f64],
    rel_step: f64,
    mut f: F,
) -> Result<()>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let n = x.len();
    if n == 0 || work.len() != n || grad_out.len() != n {
        return Err(TermstructError::InvalidInput(
            "numerical_gradient_into requires matching non-empty slices".into(),
        ));
    }
    if !rel_step.is_finite() || rel_step <= 0.0 || x.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "numerical_gradient_into requires finite x and rel_step > 0".into(),
        ));
    }
    work.copy_from_slice(x);
    for i in 0..n {
        let ax = x[i].abs();
        let h = if ax > 1e-12 {
            (rel_step * ax).max(rel_step.min(0.1 * ax))
        } else {
            rel_step
        };
        work[i] = x[i] + h;
        let fp = f(work)?;
        work[i] = x[i] - h;
        let fm = f(work)?;
        work[i] = x[i];
        let g_i = (fp - fm) / (2.0 * h);
        if !g_i.is_finite() {
            return Err(TermstructError::NumericalInstability(format!(
                "non-finite central difference gradient at index {i}"
            )));
        }
        grad_out[i] = g_i;
    }
    Ok(())
}

/// Computes a central finite-difference gradient `grad f(x)` using scale-aware step `h_i`.
pub fn numerical_gradient<F>(x: &[f64], rel_step: f64, f: F) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let n = x.len();
    if n == 0 {
        return Err(TermstructError::InvalidInput(
            "numerical_gradient requires a non-empty parameter vector".into(),
        ));
    }
    let mut grad = vec![0.0; n];
    let mut work = vec![0.0; n];
    numerical_gradient_into(x, &mut work, &mut grad, rel_step, f)?;
    Ok(grad)
}

/// Computes a 4-point Richardson central-difference gradient (O(h^4) accuracy) for verification.
pub fn numerical_gradient_4pt<F>(x: &[f64], rel_step: f64, mut f: F) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let n = x.len();
    if n == 0 {
        return Err(TermstructError::InvalidInput(
            "numerical_gradient_4pt requires a non-empty parameter vector".into(),
        ));
    }
    if !rel_step.is_finite() || rel_step <= 0.0 || x.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "numerical_gradient_4pt requires finite x and rel_step > 0".into(),
        ));
    }
    let mut grad = vec![0.0; n];
    let mut work = x.to_vec();
    for i in 0..n {
        let ax = x[i].abs();
        let h = if ax > 1e-12 {
            (rel_step * ax).max((rel_step * 1e-4).min(0.05 * ax))
        } else {
            rel_step
        };
        work[i] = x[i] + h;
        let fp1 = f(&work)?;
        work[i] = x[i] - h;
        let fm1 = f(&work)?;
        work[i] = x[i] + 2.0 * h;
        let fp2 = f(&work)?;
        work[i] = x[i] - 2.0 * h;
        let fm2 = f(&work)?;
        work[i] = x[i];
        grad[i] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h);
    }
    Ok(grad)
}

/// Computes a symmetric central-difference Hessian `H_ij = d^2 f / (dx_i dx_j)` at `x`.
pub fn numerical_hessian<F>(x: &[f64], config: &NumericalHessianConfig, mut f: F) -> Result<Matrix>
where
    F: FnMut(&[f64]) -> Result<f64>,
{
    let n = x.len();
    if n == 0 {
        return Err(TermstructError::InvalidInput(
            "numerical_hessian requires a non-empty parameter vector".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "numerical_hessian parameter vector contains non-finite values".into(),
        ));
    }

    let f0 = f(x)?;
    if !f0.is_finite() {
        return Err(TermstructError::NumericalInstability(
            "objective is non-finite at Hessian evaluation point".into(),
        ));
    }

    let steps: Vec<f64> = x.iter().map(|&xi| hessian_step_size(xi, config)).collect();

    let mut hess = Matrix::zeros(n, n)?;
    let mut work = x.to_vec();

    // Diagonal entries: (f(x+h_i e_i) - 2 f(x) + f(x-h_i e_i)) / h_i^2
    for i in 0..n {
        let hi = steps[i];
        work[i] = x[i] + hi;
        let fp = f(&work)?;
        work[i] = x[i] - hi;
        let fm = f(&work)?;
        work[i] = x[i];
        let d2 = (fp - 2.0 * f0 + fm) / (hi * hi);
        hess.set(i, i, d2)?;
    }

    // Off-diagonal entries: (f++ - f+- - f-+ + f--) / (4 h_i h_j)
    for i in 0..n {
        let hi = steps[i];
        for j in (i + 1)..n {
            let hj = steps[j];
            work[i] = x[i] + hi;
            work[j] = x[j] + hj;
            let fpp = f(&work)?;

            work[j] = x[j] - hj;
            let fpm = f(&work)?;

            work[i] = x[i] - hi;
            let fmm = f(&work)?;

            work[j] = x[j] + hj;
            let fmp = f(&work)?;

            work[i] = x[i];
            work[j] = x[j];

            let mixed = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
            hess.set(i, j, mixed)?;
            hess.set(j, i, mixed)?;
        }
    }

    Ok(hess)
}

/// Multi-core central-difference Hessian `H_ij = d^2 f / (dx_i dx_j)` at `x` using
/// `std::thread::scope` (`n_threads == 0` queries `available_parallelism`).
pub fn numerical_hessian_parallel<F>(
    x: &[f64],
    config: &NumericalHessianConfig,
    n_threads: usize,
    f: F,
) -> Result<Matrix>
where
    F: Fn(&[f64]) -> Result<f64> + Sync,
{
    let n = x.len();
    if n == 0 {
        return Err(TermstructError::InvalidInput(
            "numerical_hessian_parallel requires a non-empty parameter vector".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "numerical_hessian_parallel parameter vector contains non-finite values".into(),
        ));
    }

    let f0 = f(x)?;
    if !f0.is_finite() {
        return Err(TermstructError::NumericalInstability(
            "objective is non-finite at Hessian evaluation point".into(),
        ));
    }

    let steps: Vec<f64> = x.iter().map(|&xi| hessian_step_size(xi, config)).collect();

    // Build flat upper-triangular index pairs (i <= j), len = n*(n+1)/2
    let n_pairs = n * (n + 1) / 2;
    let mut pairs = Vec::with_capacity(n_pairs);
    for i in 0..n {
        for j in i..n {
            pairs.push((i, j));
        }
    }

    let workers = resolve_threads(n_threads, n_pairs);
    let mut pair_vals = vec![0.0_f64; n_pairs];

    if workers == 1 {
        let mut work = x.to_vec();
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let hi = steps[i];
            if i == j {
                work[i] = x[i] + hi;
                let fp = f(&work)?;
                work[i] = x[i] - hi;
                let fm = f(&work)?;
                work[i] = x[i];
                pair_vals[idx] = (fp - 2.0 * f0 + fm) / (hi * hi);
            } else {
                let hj = steps[j];
                work[i] = x[i] + hi;
                work[j] = x[j] + hj;
                let fpp = f(&work)?;
                work[j] = x[j] - hj;
                let fpm = f(&work)?;
                work[i] = x[i] - hi;
                let fmm = f(&work)?;
                work[j] = x[j] + hj;
                let fmp = f(&work)?;
                work[i] = x[i];
                work[j] = x[j];
                pair_vals[idx] = (fpp - fpm - fmp + fmm) / (4.0 * hi * hj);
            }
        }
    } else {
        let chunk_size = n_pairs.div_ceil(workers);
        let err_slot: std::sync::Mutex<Option<TermstructError>> = std::sync::Mutex::new(None);
        std::thread::scope(|s| {
            let mut start = 0usize;
            for out_chunk in pair_vals.chunks_mut(chunk_size) {
                let len = out_chunk.len();
                let pair_slice = &pairs[start..start + len];
                let steps_ref = &steps;
                let f_ref = &f;
                let err_ref = &err_slot;
                s.spawn(move || {
                    let mut work = x.to_vec();
                    for (dst, &(i, j)) in out_chunk.iter_mut().zip(pair_slice.iter()) {
                        let hi = steps_ref[i];
                        let res = if i == j {
                            work[i] = x[i] + hi;
                            let r1 = f_ref(&work);
                            work[i] = x[i] - hi;
                            let r2 = f_ref(&work);
                            work[i] = x[i];
                            match (r1, r2) {
                                (Ok(fp), Ok(fm)) => Ok((fp - 2.0 * f0 + fm) / (hi * hi)),
                                (Err(e), _) | (_, Err(e)) => Err(e),
                            }
                        } else {
                            let hj = steps_ref[j];
                            work[i] = x[i] + hi;
                            work[j] = x[j] + hj;
                            let r1 = f_ref(&work);
                            work[j] = x[j] - hj;
                            let r2 = f_ref(&work);
                            work[i] = x[i] - hi;
                            let r3 = f_ref(&work);
                            work[j] = x[j] + hj;
                            let r4 = f_ref(&work);
                            work[i] = x[i];
                            work[j] = x[j];
                            match (r1, r2, r3, r4) {
                                (Ok(fpp), Ok(fpm), Ok(fmm), Ok(fmp)) => {
                                    Ok((fpp - fpm - fmp + fmm) / (4.0 * hi * hj))
                                }
                                (Err(e), _, _, _)
                                | (_, Err(e), _, _)
                                | (_, _, Err(e), _)
                                | (_, _, _, Err(e)) => Err(e),
                            }
                        };
                        match res {
                            Ok(v) => *dst = v,
                            Err(e) => {
                                if let Ok(mut guard) = err_ref.lock() {
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                }
                                return;
                            }
                        }
                    }
                });
                start += len;
            }
        });
        let err_opt = err_slot.lock().ok().and_then(|mut guard| guard.take());
        if let Some(e) = err_opt {
            return Err(e);
        }
    }

    let mut hess_data = vec![0.0_f64; n * n];
    for (&(i, j), &v) in pairs.iter().zip(pair_vals.iter()) {
        if !v.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite entry in numerical_hessian_parallel".into(),
            ));
        }
        hess_data[i * n + j] = v;
        hess_data[j * n + i] = v;
    }
    Matrix::from_row_major(n, n, hess_data)
}

/// Multi-core cancellation-free central-difference Hessian for additive objectives
/// `f(x) = sum_{t=0}^{T-1} f_t(x)` (such as log-likelihoods), differencing each
/// per-observation term `f_t` *before* compensated summation over `t` to eliminate
/// `O(T)` constant-offset floating-point cancellation.
pub fn numerical_hessian_sum_parallel<F>(
    x: &[f64],
    config: &NumericalHessianConfig,
    n_threads: usize,
    eval_terms: F,
) -> Result<Matrix>
where
    F: Fn(&[f64]) -> Result<Vec<f64>> + Sync,
{
    let n = x.len();
    if n == 0 {
        return Err(TermstructError::InvalidInput(
            "numerical_hessian_sum_parallel requires a non-empty parameter vector".into(),
        ));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "numerical_hessian_sum_parallel parameter vector contains non-finite values".into(),
        ));
    }

    let s0 = eval_terms(x)?;
    let n_terms = s0.len();
    if n_terms == 0 || s0.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::NumericalInstability(
            "non-finite or empty term vector at Hessian evaluation point".into(),
        ));
    }

    let steps: Vec<f64> = x.iter().map(|&xi| hessian_step_size(xi, config)).collect();
    let n_pairs = n * (n + 1) / 2;
    let mut pairs = Vec::with_capacity(n_pairs);
    for i in 0..n {
        for j in i..n {
            pairs.push((i, j));
        }
    }

    let diff2_sum = |sp: &[f64], sm: &[f64], s0_ref: &[f64]| -> Result<f64> {
        if sp.len() != s0_ref.len() || sm.len() != s0_ref.len() {
            return Err(TermstructError::DimensionMismatch {
                context: "numerical_hessian_sum_parallel".into(),
                expected: format!("{} terms", s0_ref.len()),
                actual: format!("sp={}, sm={}", sp.len(), sm.len()),
            });
        }
        let mut acc = KahanSum::new();
        for ((&vp, &v0), &vm) in sp.iter().zip(s0_ref.iter()).zip(sm.iter()) {
            acc.add((vp - v0) + (vm - v0));
        }
        Ok(acc.value())
    };

    let diff4_sum = |spp: &[f64], spm: &[f64], smp: &[f64], smm: &[f64]| -> Result<f64> {
        if spp.len() != n_terms
            || spm.len() != n_terms
            || smp.len() != n_terms
            || smm.len() != n_terms
        {
            return Err(TermstructError::DimensionMismatch {
                context: "numerical_hessian_sum_parallel".into(),
                expected: format!("{n_terms} terms"),
                actual: format!(
                    "spp={}, spm={}, smp={}, smm={}",
                    spp.len(),
                    spm.len(),
                    smp.len(),
                    smm.len()
                ),
            });
        }
        let mut acc = KahanSum::new();
        for (((&vpp, &vpm), &vmp), &vmm) in
            spp.iter().zip(spm.iter()).zip(smp.iter()).zip(smm.iter())
        {
            acc.add((vpp - vpm) - (vmp - vmm));
        }
        Ok(acc.value())
    };

    let workers = resolve_threads(n_threads, n_pairs);
    let mut pair_vals = vec![0.0_f64; n_pairs];

    if workers == 1 {
        let mut work = x.to_vec();
        for (idx, &(i, j)) in pairs.iter().enumerate() {
            let hi = steps[i];
            if i == j {
                work[i] = x[i] + hi;
                let sp = eval_terms(&work)?;
                work[i] = x[i] - hi;
                let sm = eval_terms(&work)?;
                work[i] = x[i];
                pair_vals[idx] = diff2_sum(&sp, &sm, &s0)? / (hi * hi);
            } else {
                let hj = steps[j];
                work[i] = x[i] + hi;
                work[j] = x[j] + hj;
                let spp = eval_terms(&work)?;
                work[j] = x[j] - hj;
                let spm = eval_terms(&work)?;
                work[i] = x[i] - hi;
                let smm = eval_terms(&work)?;
                work[j] = x[j] + hj;
                let smp = eval_terms(&work)?;
                work[i] = x[i];
                work[j] = x[j];
                pair_vals[idx] = diff4_sum(&spp, &spm, &smp, &smm)? / (4.0 * hi * hj);
            }
        }
    } else {
        let chunk_size = n_pairs.div_ceil(workers);
        let err_slot: std::sync::Mutex<Option<TermstructError>> = std::sync::Mutex::new(None);
        std::thread::scope(|s| {
            let mut start = 0usize;
            for out_chunk in pair_vals.chunks_mut(chunk_size) {
                let len = out_chunk.len();
                let pair_slice = &pairs[start..start + len];
                let steps_ref = &steps;
                let s0_ref = &s0;
                let eval_ref = &eval_terms;
                let err_ref = &err_slot;
                s.spawn(move || {
                    let mut work = x.to_vec();
                    for (dst, &(i, j)) in out_chunk.iter_mut().zip(pair_slice.iter()) {
                        let hi = steps_ref[i];
                        let res = if i == j {
                            work[i] = x[i] + hi;
                            let r1 = eval_ref(&work);
                            work[i] = x[i] - hi;
                            let r2 = eval_ref(&work);
                            work[i] = x[i];
                            match (r1, r2) {
                                (Ok(sp), Ok(sm)) => {
                                    diff2_sum(&sp, &sm, s0_ref).map(|v| v / (hi * hi))
                                }
                                (Err(e), _) | (_, Err(e)) => Err(e),
                            }
                        } else {
                            let hj = steps_ref[j];
                            work[i] = x[i] + hi;
                            work[j] = x[j] + hj;
                            let r1 = eval_ref(&work);
                            work[j] = x[j] - hj;
                            let r2 = eval_ref(&work);
                            work[i] = x[i] - hi;
                            let r3 = eval_ref(&work);
                            work[j] = x[j] + hj;
                            let r4 = eval_ref(&work);
                            work[i] = x[i];
                            work[j] = x[j];
                            match (r1, r2, r3, r4) {
                                (Ok(spp), Ok(spm), Ok(smm), Ok(smp)) => {
                                    diff4_sum(&spp, &spm, &smp, &smm).map(|v| v / (4.0 * hi * hj))
                                }
                                (Err(e), _, _, _)
                                | (_, Err(e), _, _)
                                | (_, _, Err(e), _)
                                | (_, _, _, Err(e)) => Err(e),
                            }
                        };
                        match res {
                            Ok(v) => *dst = v,
                            Err(e) => {
                                if let Ok(mut guard) = err_ref.lock() {
                                    if guard.is_none() {
                                        *guard = Some(e);
                                    }
                                }
                                return;
                            }
                        }
                    }
                });
                start += len;
            }
        });
        let err_opt = err_slot.lock().ok().and_then(|mut guard| guard.take());
        if let Some(e) = err_opt {
            return Err(e);
        }
    }

    let mut hess_data = vec![0.0_f64; n * n];
    for (&(i, j), &v) in pairs.iter().zip(pair_vals.iter()) {
        if !v.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite entry in numerical_hessian_sum_parallel".into(),
            ));
        }
        hess_data[i * n + j] = v;
        hess_data[j * n + i] = v;
    }
    Matrix::from_row_major(n, n, hess_data)
}
/// Safeguarded 1-D Newton–Raphson root finder solving `f(x) = 0` given `(f(x), f'(x))`.
pub fn newton_raphson_1d<F>(
    x0: f64,
    tol: f64,
    max_iterations: usize,
    mut eval_f_and_df: F,
) -> Result<f64>
where
    F: FnMut(f64) -> Result<(f64, f64)>,
{
    if !x0.is_finite() || !tol.is_finite() || tol <= 0.0 || max_iterations == 0 {
        return Err(TermstructError::InvalidInput(
            "newton_raphson_1d requires finite x0, tol > 0, and max_iterations > 0".into(),
        ));
    }
    let mut x = x0;
    for iter in 0..max_iterations {
        let (fx, dfx) = eval_f_and_df(x)?;
        if !fx.is_finite() || !dfx.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite value in newton_raphson_1d".into(),
            ));
        }
        if fx.abs() <= tol {
            return Ok(x);
        }
        if dfx.abs() <= 1e-30 {
            return Err(TermstructError::SingularMatrix {
                context: "newton_raphson_1d derivative".into(),
                pivot: dfx,
            });
        }
        let step = fx / dfx;
        x -= step;
        if step.abs() <= tol * x.abs().max(1.0) {
            let (fx_check, _) = eval_f_and_df(x)?;
            if fx_check.abs() <= 10.0 * tol {
                return Ok(x);
            }
        }
        let _ = iter;
    }
    Err(TermstructError::ConvergenceFailure {
        algorithm: "newton_raphson_1d".into(),
        iterations: max_iterations,
        detail: "failed to reach residual tolerance".into(),
    })
}

/// Damped multivariate Newton–Raphson solver for nonlinear system `F(x) = 0` (`R^n -> R^n`).
pub fn newton_raphson_system<F>(
    x0: &[f64],
    tol: f64,
    max_iterations: usize,
    mut eval_f_and_jac: F,
) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<(Vec<f64>, Matrix)>,
{
    let n = x0.len();
    if n == 0 || x0.iter().any(|v| !v.is_finite()) || !tol.is_finite() || tol <= 0.0 {
        return Err(TermstructError::InvalidInput(
            "newton_raphson_system requires non-empty finite x0 and tol > 0".into(),
        ));
    }
    let mut x = x0.to_vec();
    let mut x_try = vec![0.0; n];
    for _ in 0..max_iterations {
        let (fx, jac) = eval_f_and_jac(&x)?;
        if fx.len() != n || jac.rows() != n || jac.cols() != n {
            return Err(TermstructError::DimensionMismatch {
                context: "newton_raphson_system".into(),
                expected: format!("{n}-vector and {n}x{n} Jacobian"),
                actual: format!(
                    "{}-vector and {}x{} Jacobian",
                    fx.len(),
                    jac.rows(),
                    jac.cols()
                ),
            });
        }
        let res_norm = norm2(&fx);
        if norm_inf(&fx) <= tol {
            return Ok(x);
        }
        let delta = crate::linalg::Lu::decompose(&jac)?.solve_vec(&fx)?;
        // Backtracking line search on ||F(x - alpha * delta)||_2 reusing x_try
        let mut alpha = 1.0_f64;
        let mut accepted = false;
        for _ in 0..16 {
            for i in 0..n {
                x_try[i] = x[i] - alpha * delta[i];
            }
            if let Ok((f_try, _)) = eval_f_and_jac(&x_try) {
                let try_norm = norm2(&f_try);
                if try_norm.is_finite() && try_norm < (1.0 - 1e-4 * alpha) * res_norm {
                    x.copy_from_slice(&x_try);
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !accepted {
            for (xi, &di) in x.iter_mut().zip(delta.iter()) {
                *xi -= alpha * di;
            }
        }
    }
    let (fx_end, _) = eval_f_and_jac(&x)?;
    if norm_inf(&fx_end) <= tol {
        Ok(x)
    } else {
        Err(TermstructError::ConvergenceFailure {
            algorithm: "newton_raphson_system".into(),
            iterations: max_iterations,
            detail: format!(
                "final residual inf-norm {:.3e} > tol {tol:.3e}",
                norm_inf(&fx_end)
            ),
        })
    }
}
