//! Error types and fallible result alias for `termstruct-core`.

use std::fmt;

/// Convenience result alias used across all fallible library operations.
pub type Result<T> = std::result::Result<T, TermstructError>;

/// Structured error enumeration for `termstruct-core`.
///
/// Library code never panics via `unwrap()` or `expect()`; all invalid inputs,
/// numerical failures, and I/O issues surface as explicit `TermstructError` variants.
#[derive(Debug, Clone, PartialEq)]
pub enum TermstructError {
    /// Input arguments violated a domain precondition (e.g., empty panel, `NaN`, or `N < K`).
    InvalidInput(String),
    /// Matrix or vector dimensions did not match the mathematical operation.
    DimensionMismatch {
        /// Human-readable operation context.
        context: String,
        /// Expected dimensions description.
        expected: String,
        /// Observed dimensions description.
        actual: String,
    },
    /// Linear system or matrix inversion encountered a singular or rank-deficient matrix.
    SingularMatrix {
        /// Operation where singularity occurred.
        context: String,
        /// Smallest pivot magnitude observed.
        pivot: f64,
    },
    /// Symmetric matrix failed strict positive-definiteness (e.g., Cholesky decomposition).
    NotPositiveDefinite {
        /// Operation where the check failed.
        context: String,
        /// Zero-based diagonal index where the non-positive pivot occurred.
        index: usize,
        /// Diagonal pivot value encountered.
        value: f64,
    },
    /// Iterative numerical algorithm (BFGS, Jacobi, line search) failed to converge.
    ConvergenceFailure {
        /// Algorithm identifier.
        algorithm: String,
        /// Number of iterations executed before termination.
        iterations: usize,
        /// Diagnostic message describing the failure condition.
        detail: String,
    },
    /// Floating-point overflow, underflow, or `NaN` emerged during computation.
    NumericalInstability(String),
    /// Cox–Ingersoll–Ross parameters violated the Feller non-negativity condition
    /// (`2 * kappa * theta < sigma^2`) when strict enforcement was requested.
    FellerViolation {
        /// Mean-reversion speed `kappa`.
        kappa: f64,
        /// Long-run mean `theta`.
        theta: f64,
        /// Volatility parameter `sigma`.
        sigma: f64,
        /// Observed ratio `2 * kappa * theta / sigma^2`.
        feller_ratio: f64,
    },
    /// Maturity value was non-positive, non-finite, or unsorted where strict ordering is required.
    InvalidMaturity(String),
    /// CSV, tenor, or numeric parsing failure.
    ParseError {
        /// One-based line number when applicable (`0` if not line-scoped).
        line: usize,
        /// Diagnostic parse message.
        message: String,
    },
    /// Filesystem or stream I/O error captured as a deterministic string message.
    IoError(String),
    /// Placeholder error for scaffolded methods pending algorithmic implementation.
    NotImplemented(&'static str),
}

impl fmt::Display for TermstructError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::DimensionMismatch {
                context,
                expected,
                actual,
            } => write!(
                f,
                "dimension mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::SingularMatrix { context, pivot } => {
                write!(f, "singular matrix in {context} (pivot={pivot:.3e})")
            }
            Self::NotPositiveDefinite {
                context,
                index,
                value,
            } => write!(
                f,
                "matrix is not positive definite in {context} at diagonal {index} (value={value:.3e})"
            ),
            Self::ConvergenceFailure {
                algorithm,
                iterations,
                detail,
            } => write!(
                f,
                "{algorithm} failed to converge after {iterations} iterations: {detail}"
            ),
            Self::NumericalInstability(msg) => write!(f, "numerical instability: {msg}"),
            Self::FellerViolation {
                kappa,
                theta,
                sigma,
                feller_ratio,
            } => write!(
                f,
                "CIR Feller condition violated: 2*kappa*theta/sigma^2 = {feller_ratio:.6} < 1 \
                 (kappa={kappa}, theta={theta}, sigma={sigma})"
            ),
            Self::InvalidMaturity(msg) => write!(f, "invalid maturity: {msg}"),
            Self::ParseError { line, message } => {
                if *line == 0 {
                    write!(f, "parse error: {message}")
                } else {
                    write!(f, "parse error at line {line}: {message}")
                }
            }
            Self::IoError(msg) => write!(f, "I/O error: {msg}"),
            Self::NotImplemented(item) => write!(f, "not yet implemented: {item}"),
        }
    }
}

impl std::error::Error for TermstructError {}

impl From<std::io::Error> for TermstructError {
    fn from(err: std::io::Error) -> Self {
        Self::IoError(err.to_string())
    }
}
