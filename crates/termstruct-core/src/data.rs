//! Core yield-curve data containers, frequency/unit conventions, and PCA factor extraction.

use crate::error::{Result, TermstructError};
use crate::linalg::{axpy_unrolled, svd_right_via_qr, KahanSum, Matrix, SymmetricEigen};

/// Sampling frequency governing discrete step size `dt` in years.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Frequency {
    /// Monthly sampling (`dt = 1.0 / 12.0`).
    Monthly,
    /// Quarterly sampling (`dt = 1.0 / 4.0`).
    Quarterly,
    /// Business-daily sampling (`dt = 1.0 / 252.0`).
    Daily252,
    /// Calendar-daily sampling (`dt = 1.0 / 365.0`).
    Daily365,
    /// Arbitrary positive step size in years.
    Custom(f64),
}

impl Frequency {
    /// Returns the discrete time step `dt` in years, validating positivity and finiteness.
    pub fn dt_years(self) -> Result<f64> {
        let dt = match self {
            Self::Monthly => 1.0 / 12.0,
            Self::Quarterly => 0.25,
            Self::Daily252 => 1.0 / 252.0,
            Self::Daily365 => 1.0 / 365.0,
            Self::Custom(v) => v,
        };
        if !dt.is_finite() || dt <= 0.0 {
            return Err(TermstructError::InvalidInput(format!(
                "sampling step dt must be strictly positive and finite, got {dt}"
            )));
        }
        Ok(dt)
    }

    /// Number of discrete sampling periods per year (`1.0 / dt`).
    pub fn periods_per_year(self) -> Result<f64> {
        Ok(1.0 / self.dt_years()?)
    }
}

/// Units in which raw input yields are supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldUnits {
    /// Annualized decimal continuously compounded yields (e.g., `0.045` for `4.5%`).
    DecimalAnnualized,
    /// Annualized percentage points (e.g., `4.5` for `4.5%`; divided by `100.0`).
    PercentAnnualized,
    /// Per-period decimal yields (e.g., monthly `r_t = dt * y_t`; divided by `dt`).
    DecimalPerPeriod,
}

/// Degrees-of-freedom convention for variance and covariance matrix estimators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DofCorrection {
    /// Maximum-likelihood denominator `T` (matches baseline ACM 2013 and JSZ 2011 MLE).
    Mle,
    /// Finite-sample unbiased denominator `T - p` where `p` is the regressor count.
    Unbiased,
}

/// Balanced time-series panel of annualized decimal zero-coupon yields.
///
/// Rows correspond to dates `t = 0..T_obs` (`T_obs = T + 1` dates, `T` transitions);
/// columns correspond to strictly increasing maturities in years.
#[derive(Debug, Clone, PartialEq)]
pub struct YieldPanel {
    /// Observation date labels (`len == yields.rows()`).
    pub dates: Vec<String>,
    /// Strictly increasing maturities in years (`len == yields.cols()`).
    pub maturities_years: Vec<f64>,
    /// Optional integer maturities in discrete sampling periods (`n_j = tau_j / dt`),
    /// when all maturities lie on the discrete period grid.
    pub maturities_periods: Option<Vec<usize>>,
    /// `T_obs x M` matrix of annualized decimal zero-coupon yields.
    pub yields: Matrix,
    /// Sampling frequency of the time axis.
    pub frequency: Frequency,
}

impl YieldPanel {
    /// Constructs and validates a balanced yield panel.
    pub fn new(
        dates: Vec<String>,
        maturities_years: Vec<f64>,
        yields: Matrix,
        frequency: Frequency,
    ) -> Result<Self> {
        let dt = frequency.dt_years()?;
        if yields.rows() < 2 {
            return Err(TermstructError::InvalidInput(
                "yield panel requires at least 2 time observations".into(),
            ));
        }
        if yields.cols() == 0 {
            return Err(TermstructError::InvalidInput(
                "yield panel requires at least 1 maturity column".into(),
            ));
        }
        if dates.len() != yields.rows() {
            return Err(TermstructError::DimensionMismatch {
                context: "YieldPanel::new (dates)".into(),
                expected: format!("{} dates", yields.rows()),
                actual: format!("{} dates", dates.len()),
            });
        }
        if maturities_years.len() != yields.cols() {
            return Err(TermstructError::DimensionMismatch {
                context: "YieldPanel::new (maturities)".into(),
                expected: format!("{} maturities", yields.cols()),
                actual: format!("{} maturities", maturities_years.len()),
            });
        }
        let mut prev = 0.0;
        let mut periods = Vec::with_capacity(maturities_years.len());
        let mut all_integer_periods = true;
        for &tau in &maturities_years {
            if !tau.is_finite() || tau <= prev {
                return Err(TermstructError::InvalidMaturity(format!(
                    "maturities must be finite, positive, and strictly increasing (saw {tau} after {prev})"
                )));
            }
            prev = tau;
            let n_float = tau / dt;
            let n_round = n_float.round();
            if n_round >= 1.0 && (n_float - n_round).abs() < 1e-6 {
                periods.push(n_round as usize);
            } else {
                all_integer_periods = false;
            }
        }
        Ok(Self {
            dates,
            maturities_years,
            maturities_periods: if all_integer_periods {
                Some(periods)
            } else {
                None
            },
            yields,
            frequency,
        })
    }

    /// Number of time observations `T_obs = T + 1`.
    #[inline]
    pub fn n_obs(&self) -> usize {
        self.yields.rows()
    }

    /// Number of one-step time transitions `T = T_obs - 1`.
    #[inline]
    pub fn n_transitions(&self) -> usize {
        self.yields.rows().saturating_sub(1)
    }

    /// Number of observed maturities `M`.
    #[inline]
    pub fn n_maturities(&self) -> usize {
        self.yields.cols()
    }

    /// Converts annualized yields to log zero-coupon bond prices `p_t^{(n)} = -tau_n * y_t^{(n)}`.
    pub fn log_bond_prices(&self) -> Result<Matrix> {
        let mut data = Vec::with_capacity(self.yields.as_slice().len());
        let m = self.yields.cols();
        for t in 0..self.yields.rows() {
            for j in 0..m {
                let y = self.yields.get(t, j)?;
                data.push(-self.maturities_years[j] * y);
            }
        }
        Matrix::from_row_major(self.yields.rows(), m, data)
    }
}

/// Configuration for yield-panel Principal Component Analysis (PCA).
#[derive(Debug, Clone, PartialEq)]
pub struct PcaConfig {
    /// Number of principal components `K` to extract (`1 <= K <= M`).
    pub n_factors: usize,
    /// Whether to divide extracted PCs by `sqrt(eigenvalue_k)` so factors have unit variance.
    pub standardize_factors: bool,
    /// Covariance matrix denominator convention.
    pub dof: DofCorrection,
    /// Jacobi convergence tolerance for symmetric eigendecomposition.
    pub eigen_tol: f64,
    /// Maximum Jacobi sweeps.
    pub max_sweeps: usize,
}

impl Default for PcaConfig {
    fn default() -> Self {
        Self {
            n_factors: 5,
            standardize_factors: false,
            dof: DofCorrection::Unbiased,
            eigen_tol: 1e-14,
            max_sweeps: 200,
        }
    }
}

/// Result of yield-panel PCA factor extraction with deterministic eigenvector sign orientation.
#[derive(Debug, Clone, PartialEq)]
pub struct PcaResult {
    /// Cross-sectional sample mean yields `y_bar` (`len == M`).
    pub mean_yields: Vec<f64>,
    /// All `M` covariance eigenvalues sorted descending.
    pub eigenvalues: Vec<f64>,
    /// Fraction of total cross-sectional yield variance explained by each PC (`len == M`).
    pub explained_variance_ratio: Vec<f64>,
    /// `K x M` orthonormal portfolio weight matrix `W = Q_K^T` (`W W^T = I_K`).
    pub weights: Matrix,
    /// `T_obs x K` matrix of centered principal component scores `X_t = W (Y_t - y_bar)`.
    pub factors: Matrix,
    /// `T_obs x K` matrix of uncentered yield portfolios `P_t = W Y_t` (used by JSZ).
    pub portfolios: Matrix,
}

/// Deterministic sign orientation for eigenvector `k` (0-indexed) per MATH_SPEC Section 1.2.
fn eigenvector_sign(q: &[f64], k: usize) -> f64 {
    let m = q.len();
    let max_abs_sign = || -> f64 {
        let mut best_idx = 0usize;
        let mut best_abs = -1.0_f64;
        for (i, &val) in q.iter().enumerate() {
            let av = val.abs();
            if av > best_abs {
                best_abs = av;
                best_idx = i;
            }
        }
        if q[best_idx] < 0.0 {
            -1.0
        } else {
            1.0
        }
    };

    const EPS: f64 = 1e-12;
    match k {
        0 => {
            // Level: sum(q_1) > 0
            let mut s = KahanSum::new();
            for &v in q {
                s.add(v);
            }
            let total = s.value();
            if total.abs() > EPS {
                if total < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            } else {
                max_abs_sign()
            }
        }
        1 => {
            // Slope: q_{M,2} - q_{1,2} > 0
            if m >= 2 {
                let diff = q[m - 1] - q[0];
                if diff.abs() > EPS {
                    return if diff < 0.0 { -1.0 } else { 1.0 };
                }
            }
            max_abs_sign()
        }
        2 => {
            // Curvature: q_{1,3} + q_{M,3} - 2 * q_{floor(M/2), 3} > 0
            if m >= 3 {
                let curv = q[0] + q[m - 1] - 2.0 * q[m / 2];
                if curv.abs() > EPS {
                    return if curv < 0.0 { -1.0 } else { 1.0 };
                }
            }
            max_abs_sign()
        }
        _ => max_abs_sign(),
    }
}

/// Extracts `K` sign-normalized principal components from a [`YieldPanel`].
pub fn extract_pca(panel: &YieldPanel, config: &PcaConfig) -> Result<PcaResult> {
    let t_obs = panel.n_obs();
    let m = panel.n_maturities();
    let k = config.n_factors;

    if k == 0 || k > m {
        return Err(TermstructError::InvalidInput(format!(
            "n_factors ({k}) must lie in 1..={m}"
        )));
    }
    if t_obs < 2 {
        return Err(TermstructError::InvalidInput(
            "PCA requires at least 2 time observations".into(),
        ));
    }

    // 1. Sample mean per maturity with Kahan compensation over contiguous flat slice
    let y_slice = panel.yields.as_slice();
    let mut sums = vec![KahanSum::new(); m];
    for t in 0..t_obs {
        let row = &y_slice[t * m..(t + 1) * m];
        for (acc, &v) in sums.iter_mut().zip(row.iter()) {
            acc.add(v);
        }
    }
    let inv_t = 1.0 / (t_obs as f64);
    let mean_yields: Vec<f64> = sums.iter().map(|s| s.value() * inv_t).collect();

    // 2. Centered yield matrix Y_tilde (T_obs x M)
    let mut centered_data = vec![0.0; t_obs * m];
    for t in 0..t_obs {
        let src = &y_slice[t * m..(t + 1) * m];
        let dst = &mut centered_data[t * m..(t + 1) * m];
        for ((d, &s), &mu) in dst.iter_mut().zip(src.iter()).zip(mean_yields.iter()) {
            *d = s - mu;
        }
    }
    let y_tilde = Matrix::from_row_major(t_obs, m, centered_data)?;

    // 3. Extract principal directions via QR + one-sided Jacobi SVD when T >= M
    // (avoids squaring the condition number as in cov = Y_tilde^T Y_tilde / denom).
    // Fall back to covariance eigendecomposition when T < M.
    let denom = match config.dof {
        DofCorrection::Mle => t_obs as f64,
        DofCorrection::Unbiased => (t_obs - 1) as f64,
    };
    let inv_denom = 1.0 / denom;
    let (eigenvalues, eigenvectors) = if t_obs >= m {
        let (sing_vals, right_vecs) =
            svd_right_via_qr(&y_tilde, config.eigen_tol.min(1e-15), config.max_sweeps)?;
        let evals: Vec<f64> = sing_vals
            .into_iter()
            .map(|s| (s * s * inv_denom).max(0.0))
            .collect();
        (evals, right_vecs)
    } else {
        let mut cov_data = vec![0.0; m * m];
        let yt_slice = y_tilde.as_slice();
        for t in 0..t_obs {
            let row = &yt_slice[t * m..(t + 1) * m];
            for i in 0..m {
                let yi = row[i];
                if yi != 0.0 {
                    axpy_unrolled(yi, &row[i..m], &mut cov_data[i * m + i..i * m + m]);
                }
            }
        }
        for i in 0..m {
            cov_data[i * m + i] *= inv_denom;
            for j in (i + 1)..m {
                let v = cov_data[i * m + j] * inv_denom;
                cov_data[i * m + j] = v;
                cov_data[j * m + i] = v;
            }
        }
        let cov = Matrix::from_row_major(m, m, cov_data)?;
        let eig = SymmetricEigen::decompose(&cov, config.eigen_tol, config.max_sweeps)?;
        let evals: Vec<f64> = eig.eigenvalues.iter().map(|&v| v.max(0.0)).collect();
        (evals, eig.eigenvectors)
    };
    let mut total_var = KahanSum::new();
    for &ev in &eigenvalues {
        total_var.add(ev);
    }
    let total_var_val = total_var.value();
    let explained_variance_ratio: Vec<f64> = if total_var_val > 0.0 {
        eigenvalues.iter().map(|&ev| ev / total_var_val).collect()
    } else {
        vec![0.0; m]
    };

    // 4. Build sign-normalized weight matrix W = Q_K^T (K x M) reusing a single scratch column buffer
    let mut w_data = vec![0.0; k * m];
    let mut q_col = vec![0.0; m];
    let eig_slice = eigenvectors.as_slice();
    for f in 0..k {
        for j in 0..m {
            q_col[j] = eig_slice[j * m + f];
        }
        let sign = eigenvector_sign(&q_col, f);
        for j in 0..m {
            w_data[f * m + j] = sign * q_col[j];
        }
    }
    let weights = Matrix::from_row_major(k, m, w_data)?;

    // 6. Compute factors X = Y_tilde * W^T (optionally standardized) and portfolios P = Y * W^T
    let w_t = weights.transpose();
    let mut factors = y_tilde.matmul(&w_t)?;
    if config.standardize_factors {
        let mut inv_stds = Vec::with_capacity(k);
        for &ev in eigenvalues.iter().take(k) {
            if ev <= 1e-30 {
                return Err(TermstructError::SingularMatrix {
                    context: "extract_pca (standardize_factors)".into(),
                    pivot: ev,
                });
            }
            inv_stds.push(1.0 / ev.sqrt());
        }
        let f_slice = factors.as_mut_slice();
        for t in 0..t_obs {
            for f in 0..k {
                f_slice[t * k + f] *= inv_stds[f];
            }
        }
    }
    let portfolios = panel.yields.matmul(&w_t)?;

    Ok(PcaResult {
        mean_yields,
        eigenvalues,
        explained_variance_ratio,
        weights,
        factors,
        portfolios,
    })
}

/// Single-date fitted yield curve evaluated across a grid of maturities.
#[derive(Debug, Clone, PartialEq)]
pub struct TermStructureCurve {
    /// Maturities in years.
    pub maturities_years: Vec<f64>,
    /// Model-implied annualized zero-coupon yields (decimal).
    pub yields: Vec<f64>,
    /// Model-implied zero-coupon bond prices `P(tau) = exp(-tau * y(tau))`.
    pub bond_prices: Vec<f64>,
}

/// Full panel decomposition of model-implied yields into risk-neutral expectations and term premia.
///
/// Satisfies `fitted_yields == risk_neutral_yields + term_premia` identically at every `(t, n)`.
#[derive(Debug, Clone, PartialEq)]
pub struct TermPremiaDecomposition {
    /// Observation dates (`len == T_obs`).
    pub dates: Vec<String>,
    /// Output maturities in discrete periods (e.g., `1..=120` months).
    pub maturities_periods: Vec<usize>,
    /// Output maturities in years (`n * dt`).
    pub maturities_years: Vec<f64>,
    /// `T_obs x N_out` matrix of model-implied fitted annualized yields (decimal).
    pub fitted_yields: Matrix,
    /// `T_obs x N_out` matrix of risk-neutral (zero risk-price) annualized yields (decimal).
    pub risk_neutral_yields: Matrix,
    /// `T_obs x N_out` matrix of term premia `fitted_yields - risk_neutral_yields` (decimal).
    pub term_premia: Matrix,
    /// Optional `T_obs x N_out` matrix of pure expectations average short rates (excluding convexity).
    pub pure_expectations_yields: Option<Matrix>,
}
