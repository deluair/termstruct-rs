//! # `termstruct-core`
//!
//! Pure base-Rust affine term structure models with zero external dependencies.
//!
//! ## Implemented Model Families
//!
//! - [`acm`]: Adrian, Crump & Moench (2013, *JFE*) three-step linear regression affine
//!   term structure estimator extracting exact risk-neutral yields, term premia across
//!   maturities `1..=N_max`, and analytical asymptotic covariance matrices.
//! - [`jsz`]: Joslin, Singleton & Zhu (2011, *RFS*) canonical Gaussian affine term
//!   structure model estimated via two-stage concentrated BFGS maximum likelihood with
//!   exact Riccati bond-pricing recursions.
//! - [`vasicek`]: Vasicek (1977, *JFE*) exact closed-form bond pricing and linear-Gaussian
//!   Kalman filter / RTS smoother maximum likelihood estimator.
//! - [`cir`]: Cox, Ingersoll & Ross (1985, *Econometrica*) exact overflow-free closed-form
//!   bond pricing, exact non-central chi-square transition density, and Duan–Simonato (1999)
//!   quasi-maximum likelihood Kalman filter estimator.
//!
//! ## Supporting Primitives
//!
//! - [`linalg`]: Dense row-major `f64` matrices, Cholesky, pivoted LU, Householder QR,
//!   cyclic Jacobi symmetric eigendecomposition, and Kahan/Welford compensated statistics.
//! - [`optim`]: Unconstrained BFGS quasi-Newton optimizer with strong Wolfe line search
//!   and numerical observed Fisher Hessian estimation.
//! - [`data`]: Yield curve panel containers, maturity/frequency conventions, PCA factor
//!   extraction, and term-premia decomposition containers.
//! - [`io`]: Zero-dependency CSV/JSON readers and writers for empirical Treasury and NY Fed
//!   ACM datasets.
//! - [`rng`]: Deterministic `Xoshiro256PlusPlus` pseudorandom number generator and Gaussian /
//!   chi-square samplers for Monte Carlo verification and bootstrap inference.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod acm;
pub mod cir;
pub mod data;
pub mod error;
pub mod io;
pub mod jsz;
pub mod linalg;
pub mod optim;
pub mod rng;
pub mod vasicek;

pub use acm::{
    AcmAsymptoticCovariance, AcmBootstrapConfig, AcmBootstrapResult, AcmConfig, AcmConvexityMode,
    AcmCovarianceMode, AcmExcessReturnEstimate, AcmLoadings, AcmModel, AcmPermutationResult,
    AcmResult, AcmRiskPriceEstimate, AcmVarEstimate, AcmWaldTests,
};
pub use cir::{CirBondPricing, CirKalmanConfig, CirKalmanOutput, CirModel, CirParams, CirResult};
pub use data::{
    DofCorrection, Frequency, PcaConfig, PcaResult, TermPremiaDecomposition, TermStructureCurve,
    YieldPanel, YieldUnits,
};
pub use error::{Result, TermstructError};
pub use io::{
    load_yield_panel_auto, CsvReader, CsvRow, DetectedCsvFormat, JsonValue, LoadedYieldDataset,
};
pub use jsz::{
    JszCanonicalParams, JszConfig, JszLikelihoodComponents, JszLikelihoodConvention, JszModel,
    JszPortfolioParams, JszResult, JszRiccatiLoadings,
};
pub use linalg::{
    dot_unrolled, resolve_threads, Cholesky, KahanSum, Lu, Matrix, Qr, Rk45Config, SymmetricEigen,
    WelfordStats,
};
pub use optim::{
    minimize_bfgs_into, numerical_gradient_into, numerical_hessian_parallel,
    numerical_hessian_sum_parallel, BfgsConfig, BfgsResult, LineSearchConfig,
    NumericalHessianConfig, OptimizationStatus,
};
pub use rng::{Xoshiro256PlusPlus, Xoshiro256StarStar};
pub use vasicek::{
    VasicekBondPricing, VasicekKalmanConfig, VasicekKalmanOutput, VasicekModel, VasicekParams,
    VasicekResult,
};
