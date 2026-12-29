//! Deterministic zero-dependency pseudorandom number generation and distribution samplers.
//!
//! Provides both `Xoshiro256StarStar` (`xoshiro256**`) and `Xoshiro256PlusPlus` (`xoshiro256++`)
//! (Blackman & Vigna, 2021) seeded via `SplitMix64`, alongside exact Box–Muller / Marsaglia–Tsang
//! Normal, Multivariate Normal, Gamma, Beta, Dirichlet, Chi-Square, Student-t, Poisson,
//! Non-Central Chi-Square, and Fisher–Yates permutation samplers for reproducible Monte Carlo,
//! residual bootstrap, and permutation inference.

use crate::error::{Result, TermstructError};
use crate::linalg::Cholesky;

fn splitmix64_seed(seed: u64) -> [u64; 4] {
    let mut z = seed;
    let mut next_splitmix = || -> u64 {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    };
    [
        next_splitmix(),
        next_splitmix(),
        next_splitmix(),
        next_splitmix(),
    ]
}

macro_rules! impl_rng_samplers {
    ($name:ident, $doc_title:expr, $scrambler:expr) => {
        #[doc = $doc_title]
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            state: [u64; 4],
            spare_normal: Option<f64>,
        }

        impl $name {
            /// Seeds a generator deterministically from a 64-bit integer using SplitMix64.
            pub fn seed_from_u64(seed: u64) -> Self {
                Self {
                    state: splitmix64_seed(seed),
                    spare_normal: None,
                }
            }

            /// Generates the next 64-bit unsigned integer.
            #[inline]
            pub fn next_u64(&mut self) -> u64 {
                let scrambler_fn: fn(&[u64; 4]) -> u64 = $scrambler;
                let result = scrambler_fn(&self.state);
                let t = self.state[1] << 17;

                self.state[2] ^= self.state[0];
                self.state[3] ^= self.state[1];
                self.state[1] ^= self.state[2];
                self.state[0] ^= self.state[3];

                self.state[2] ^= t;
                self.state[3] = self.state[3].rotate_left(45);

                result
            }

            /// Generates a uniform floating-point variate in `[0.0, 1.0)` with 53-bit precision.
            #[inline]
            pub fn next_f64(&mut self) -> f64 {
                const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
                ((self.next_u64() >> 11) as f64) * SCALE
            }

            /// Generates an unbiased uniform index in `0..upper` via Lemire/zone rejection.
            pub fn next_usize(&mut self, upper: usize) -> Result<usize> {
                if upper == 0 {
                    return Err(TermstructError::InvalidInput(
                        "next_usize requires upper > 0".into(),
                    ));
                }
                let bound = upper as u64;
                let threshold = bound.wrapping_neg() % bound;
                loop {
                    let r = self.next_u64();
                    if r >= threshold {
                        return Ok((r % bound) as usize);
                    }
                }
            }

            /// Performs an in-place unbiased Fisher–Yates shuffle on `slice`.
            pub fn shuffle<T>(&mut self, slice: &mut [T]) {
                let n = slice.len();
                if n <= 1 {
                    return;
                }
                for i in (1..n).rev() {
                    if let Ok(j) = self.next_usize(i + 1) {
                        slice.swap(i, j);
                    }
                }
            }

            /// Generates a strictly positive uniform variate in `(0.0, 1.0)`.
            #[inline]
            fn next_open_unit(&mut self) -> f64 {
                loop {
                    let u = self.next_f64();
                    if u > 0.0 && u < 1.0 {
                        return u;
                    }
                }
            }

            /// Generates an i.i.d. standard normal `N(0, 1)` variate via Marsaglia polar Box–Muller.
            pub fn next_standard_normal(&mut self) -> f64 {
                if let Some(z) = self.spare_normal.take() {
                    return z;
                }
                loop {
                    let u1 = 2.0 * self.next_f64() - 1.0;
                    let u2 = 2.0 * self.next_f64() - 1.0;
                    let s = u1 * u1 + u2 * u2;
                    if s > 0.0 && s < 1.0 {
                        let factor = (-2.0 * s.ln() / s).sqrt();
                        self.spare_normal = Some(u2 * factor);
                        return u1 * factor;
                    }
                }
            }

            /// Generates a Gaussian `N(mean, std_dev^2)` variate.
            pub fn next_normal(&mut self, mean: f64, std_dev: f64) -> Result<f64> {
                if !mean.is_finite() || !std_dev.is_finite() || std_dev < 0.0 {
                    return Err(TermstructError::InvalidInput(
                        "next_normal requires finite mean and std_dev >= 0".into(),
                    ));
                }
                Ok(mean + std_dev * self.next_standard_normal())
            }

            /// Generates a multivariate normal `N(mean, L L^T)` draw given lower Cholesky factor.
            pub fn next_multivariate_normal(
                &mut self,
                mean: &[f64],
                chol: &Cholesky,
            ) -> Result<Vec<f64>> {
                let d = mean.len();
                if chol.lower.rows() != d || chol.lower.cols() != d {
                    return Err(TermstructError::DimensionMismatch {
                        context: "next_multivariate_normal".into(),
                        expected: format!("{d}x{d} Cholesky factor"),
                        actual: format!("{}x{}", chol.lower.rows(), chol.lower.cols()),
                    });
                }
                if mean.iter().any(|v| !v.is_finite()) {
                    return Err(TermstructError::InvalidInput(
                        "next_multivariate_normal mean contains non-finite values".into(),
                    ));
                }
                let mut z = Vec::with_capacity(d);
                for _ in 0..d {
                    z.push(self.next_standard_normal());
                }
                let lz = chol.lower.matvec(&z)?;
                Ok(mean.iter().zip(lz.iter()).map(|(&m, &v)| m + v).collect())
            }

            /// Generates a Gamma(`shape`, `scale`) variate using the Marsaglia–Tsang (2000) method
            /// with the exact `shape + 1` boost for `shape < 1`.
            pub fn next_gamma(&mut self, shape: f64, scale: f64) -> Result<f64> {
                if !shape.is_finite() || shape <= 0.0 || !scale.is_finite() || scale <= 0.0 {
                    return Err(TermstructError::InvalidInput(
                        "gamma shape and scale must be strictly positive and finite".into(),
                    ));
                }
                if shape < 1.0 {
                    let g = self.next_gamma(shape + 1.0, 1.0)?;
                    let u = self.next_open_unit();
                    return Ok(g * u.powf(1.0 / shape) * scale);
                }

                let d = shape - 1.0 / 3.0;
                let c = 1.0 / (9.0 * d).sqrt();
                loop {
                    let x = self.next_standard_normal();
                    let v_root = 1.0 + c * x;
                    if v_root <= 0.0 {
                        continue;
                    }
                    let v = v_root * v_root * v_root;
                    let u = self.next_open_unit();
                    let x2 = x * x;
                    if u < 1.0 - 0.0331 * x2 * x2 {
                        return Ok(d * v * scale);
                    }
                    if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                        return Ok(d * v * scale);
                    }
                }
            }

            /// Generates a Beta(`alpha`, `beta`) variate via independent Gamma draws.
            pub fn next_beta(&mut self, alpha: f64, beta: f64) -> Result<f64> {
                let g1 = self.next_gamma(alpha, 1.0)?;
                let g2 = self.next_gamma(beta, 1.0)?;
                Ok(g1 / (g1 + g2))
            }

            /// Generates a Dirichlet(`alphas`) probability vector.
            pub fn next_dirichlet(&mut self, alphas: &[f64]) -> Result<Vec<f64>> {
                if alphas.is_empty() {
                    return Err(TermstructError::InvalidInput(
                        "Dirichlet alphas must be non-empty".into(),
                    ));
                }
                let mut draws = Vec::with_capacity(alphas.len());
                let mut total = 0.0;
                for &a in alphas {
                    let g = self.next_gamma(a, 1.0)?;
                    draws.push(g);
                    total += g;
                }
                for d in &mut draws {
                    *d /= total;
                }
                Ok(draws)
            }

            /// Generates a central chi-square variate with `df > 0` degrees of freedom.
            pub fn next_chi_square(&mut self, df: f64) -> Result<f64> {
                self.next_gamma(0.5 * df, 2.0)
            }

            /// Generates a Student-t variate with `df > 0` degrees of freedom.
            pub fn next_student_t(&mut self, df: f64) -> Result<f64> {
                let z = self.next_standard_normal();
                let chi2 = self.next_chi_square(df)?;
                Ok(z / (chi2 / df).sqrt())
            }

            /// Generates a Poisson(`lambda`) integer variate (Knuth for small `lambda`, PTRS for large).
            pub fn next_poisson(&mut self, lambda: f64) -> Result<u64> {
                if !lambda.is_finite() || lambda < 0.0 {
                    return Err(TermstructError::InvalidInput(format!(
                        "Poisson rate lambda must be finite and >= 0, got {lambda}"
                    )));
                }
                if lambda == 0.0 {
                    return Ok(0);
                }
                if lambda < 30.0 {
                    let l = (-lambda).exp();
                    let mut k = 0u64;
                    let mut p = 1.0_f64;
                    loop {
                        k += 1;
                        p *= self.next_open_unit();
                        if p <= l {
                            return Ok(k - 1);
                        }
                    }
                }
                // Hörmann (1993) PTRS transformed rejection algorithm for lambda >= 30
                let smu = lambda.sqrt();
                let b = 0.931 + 2.53 * smu;
                let a = -0.059 + 0.02483 * b;
                let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
                let v_r = 0.9277 - 3.6224 / (b - 2.0);
                let ln_lambda = lambda.ln();
                loop {
                    let u = self.next_f64() - 0.5;
                    let v = self.next_open_unit();
                    let us = 0.5 - u.abs();
                    let k_f = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
                    if k_f < 0.0 {
                        continue;
                    }
                    let k = k_f as u64;
                    if us >= 0.07 && v <= v_r {
                        return Ok(k);
                    }
                    if k < 10 && us < 0.013 && v > us {
                        continue;
                    }
                    let lhs = (v * inv_alpha / (a / (us * us) + b)).ln();
                    let rhs = -lambda + k_f * ln_lambda - crate::linalg::ln_gamma(k_f + 1.0)?;
                    if lhs <= rhs {
                        return Ok(k);
                    }
                }
            }

            /// Generates an exact non-central chi-square variate with `df > 0` degrees of freedom
            /// and non-centrality parameter `ncp >= 0` (used for exact CIR simulation).
            pub fn next_noncentral_chi_square(&mut self, df: f64, ncp: f64) -> Result<f64> {
                if !df.is_finite() || df <= 0.0 || !ncp.is_finite() || ncp < 0.0 {
                    return Err(TermstructError::InvalidInput(
                        "noncentral chi-square requires df > 0 and ncp >= 0".into(),
                    ));
                }
                if ncp == 0.0 {
                    return self.next_chi_square(df);
                }
                if df > 1.0 {
                    let z = self.next_standard_normal() + ncp.sqrt();
                    let rest = self.next_chi_square(df - 1.0)?;
                    Ok(z * z + rest)
                } else {
                    let n = self.next_poisson(0.5 * ncp)?;
                    self.next_chi_square(df + 2.0 * (n as f64))
                }
            }

            /// Advances the generator state by `2^128` steps for independent parallel worker streams.
            pub fn jump(&mut self) {
                const JUMP: [u64; 4] = [
                    0x180e_c6d3_3cfd_0aba,
                    0xd5a6_1266_f0c9_392c,
                    0xa958_2618_e03f_c9aa,
                    0x39ab_dc45_29b1_661c,
                ];
                let mut s = [0u64; 4];
                for j in JUMP {
                    for b in 0..64 {
                        if (j & (1u64 << b)) != 0 {
                            for (acc, &st) in s.iter_mut().zip(self.state.iter()) {
                                *acc ^= st;
                            }
                        }
                        let _ = self.next_u64();
                    }
                }
                self.state = s;
                self.spare_normal = None;
            }
        }
    };
}

impl_rng_samplers!(
    Xoshiro256StarStar,
    "Deterministic `xoshiro256**` 64-bit pseudorandom number generator (Blackman & Vigna, 2021).",
    |s: &[u64; 4]| s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9)
);

impl_rng_samplers!(
    Xoshiro256PlusPlus,
    "Deterministic `xoshiro256++` 64-bit pseudorandom number generator (Blackman & Vigna, 2021).",
    |s: &[u64; 4]| s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0])
);
