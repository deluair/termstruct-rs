//! Zero-dependency dense linear algebra, special functions, and compensated floating-point primitives.
//!
//! Provides contiguous row-major `f64` [`Matrix`] operations, Cholesky factorization
//! ([`Cholesky`]), pivoted LU factorization ([`Lu`]), Householder QR least squares ([`Qr`]),
//! cyclic Jacobi symmetric eigendecomposition ([`SymmetricEigen`]), real Schur spectral
//! radius computation, natural cubic spline interpolation, special/statistical functions
//! (log-gamma, incomplete gamma/beta, chi-square/normal/t/F CDFs, scaled modified Bessel
//! `ln I_nu(z)`), Kahan–Babuška–Neumaier compensated summation ([`KahanSum`]), and
//! Welford online moments ([`WelfordStats`]).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use crate::error::{Result, TermstructError};

/// Dense row-major `f64` matrix backed by a single contiguous `Vec<f64>`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a `rows x cols` zero-filled matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        let len = rows.checked_mul(cols).ok_or_else(|| {
            TermstructError::InvalidInput("matrix dimensions overflow usize".into())
        })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut mat = Self::zeros(n, n)?;
        for i in 0..n {
            mat.data[i * n + i] = 1.0;
        }
        Ok(mat)
    }

    /// Constructs a matrix from a row-major flat buffer, verifying exact length and finiteness.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows.checked_mul(cols).ok_or_else(|| {
            TermstructError::InvalidInput("matrix dimensions overflow usize".into())
        })?;
        if data.len() != expected {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::from_row_major".into(),
                expected: format!("{rows}x{cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        if data.iter().any(|x| !x.is_finite()) {
            return Err(TermstructError::InvalidInput(
                "matrix contains non-finite f64 values".into(),
            ));
        }
        Ok(Self { rows, cols, data })
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Read-only view of the underlying row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Mutable view of the underlying row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Checked element lookup at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::get".into(),
                expected: format!("row < {} and col < {}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Checked element mutation at `(row, col)`.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::set".into(),
                expected: format!("row < {} and col < {}", self.rows, self.cols),
                actual: format!("({row}, {col})"),
            });
        }
        if !value.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "attempted to store non-finite value in Matrix".into(),
            ));
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Read-only view of row `r` without allocation.
    #[inline]
    pub fn row_slice(&self, r: usize) -> Result<&[f64]> {
        if r >= self.rows {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::row_slice".into(),
                expected: format!("row < {}", self.rows),
                actual: format!("{r}"),
            });
        }
        let start = r * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Resets all entries to `0.0` without reallocating.
    #[inline]
    pub fn fill_zeros(&mut self) {
        self.data.fill(0.0);
    }

    /// Extracts row `r` as a newly allocated `Vec<f64>`.
    pub fn row(&self, r: usize) -> Result<Vec<f64>> {
        Ok(self.row_slice(r)?.to_vec())
    }

    /// Extracts column `c` as a newly allocated `Vec<f64>`.
    pub fn col(&self, c: usize) -> Result<Vec<f64>> {
        if c >= self.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::col".into(),
                expected: format!("col < {}", self.cols),
                actual: format!("{c}"),
            });
        }
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            out.push(self.data[r * self.cols + c]);
        }
        Ok(out)
    }

    /// Returns the transpose `self^T` using cache-blocked 32x32 tiling.
    pub fn transpose(&self) -> Self {
        let mut out = vec![0.0; self.data.len()];
        self.transpose_into_slice(&mut out);
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }

    /// Writes `self^T` into pre-allocated row-major slice `dst` (`len == rows * cols`)
    /// using cache-blocked 32x32 tiling to avoid strided write misses.
    #[inline]
    pub(crate) fn transpose_into_slice(&self, dst: &mut [f64]) {
        const BLOCK: usize = 32;
        let rows = self.rows;
        let cols = self.cols;
        if rows <= BLOCK && cols <= BLOCK {
            for r in 0..rows {
                let row_offset = r * cols;
                for c in 0..cols {
                    dst[c * rows + r] = self.data[row_offset + c];
                }
            }
            return;
        }
        let mut r0 = 0usize;
        while r0 < rows {
            let r_end = (r0 + BLOCK).min(rows);
            let mut c0 = 0usize;
            while c0 < cols {
                let c_end = (c0 + BLOCK).min(cols);
                for r in r0..r_end {
                    let row_offset = r * cols;
                    for c in c0..c_end {
                        dst[c * rows + r] = self.data[row_offset + c];
                    }
                }
                c0 = c_end;
            }
            r0 = r_end;
        }
    }

    /// Elementwise addition `self + rhs`.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::add".into(),
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", rhs.rows, rhs.cols),
            });
        }
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Self::from_row_major(self.rows, self.cols, data)
    }

    /// Elementwise subtraction `self - rhs`.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::sub".into(),
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", rhs.rows, rhs.cols),
            });
        }
        let data: Vec<f64> = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Self::from_row_major(self.rows, self.cols, data)
    }

    /// Scalar multiplication `scalar * self`.
    pub fn scale(&self, scalar: f64) -> Result<Self> {
        if !scalar.is_finite() {
            return Err(TermstructError::InvalidInput(
                "Matrix::scale scalar must be finite".into(),
            ));
        }
        let data: Vec<f64> = self.data.iter().map(|&a| a * scalar).collect();
        Self::from_row_major(self.rows, self.cols, data)
    }

    /// Computes matrix-matrix product `self * rhs` into pre-allocated `out` (`self.rows x rhs.cols`).
    pub fn matmul_into(&self, rhs: &Self, out: &mut Self) -> Result<()> {
        if self.cols != rhs.rows {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::matmul_into".into(),
                expected: format!("({}x{}) * ({}x*)", self.rows, self.cols, self.cols),
                actual: format!(
                    "({}x{}) * ({}x{})",
                    self.rows, self.cols, rhs.rows, rhs.cols
                ),
            });
        }
        if out.rows != self.rows || out.cols != rhs.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::matmul_into (out)".into(),
                expected: format!("{}x{}", self.rows, rhs.cols),
                actual: format!("{}x{}", out.rows, out.cols),
            });
        }
        let m = self.rows;
        let k_dim = self.cols;
        let n = rhs.cols;
        out.data.fill(0.0);
        // Use fast unblocked i-k-j for small matrices that fit entirely in L1d, and
        // cache-blocked (64x64x64) 4x4 register-tiled FMA-friendly micro-kernel for larger panels.
        if m * k_dim + k_dim * n + m * n <= 4096 || m < 4 || n < 4 {
            for i in 0..m {
                let a_row = i * k_dim;
                let c_row = i * n;
                let out_slice = &mut out.data[c_row..c_row + n];
                for k in 0..k_dim {
                    let aik = self.data[a_row + k];
                    if aik == 0.0 {
                        continue;
                    }
                    let b_row = k * n;
                    axpy_unrolled(aik, &rhs.data[b_row..b_row + n], out_slice);
                }
            }
        } else {
            matmul_blocked_kernel(m, k_dim, n, &self.data, &rhs.data, &mut out.data);
        }
        if out.data.iter().any(|v| !v.is_finite()) {
            return Err(TermstructError::NumericalInstability(
                "non-finite value in Matrix::matmul_into".into(),
            ));
        }
        Ok(())
    }

    /// Computes matrix-matrix product `self * rhs`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::matmul".into(),
                expected: format!("({}x{}) * ({}x*)", self.rows, self.cols, self.cols),
                actual: format!(
                    "({}x{}) * ({}x{})",
                    self.rows, self.cols, rhs.rows, rhs.cols
                ),
            });
        }
        let mut out = Self::zeros(self.rows, rhs.cols)?;
        self.matmul_into(rhs, &mut out)?;
        Ok(out)
    }

    /// Computes matrix-vector product `self * x` into pre-allocated `out` (`len == self.rows`).
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if self.cols != x.len() {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::matvec_into (x)".into(),
                expected: format!("vector of length {}", self.cols),
                actual: format!("vector of length {}", x.len()),
            });
        }
        if self.rows != out.len() {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::matvec_into (out)".into(),
                expected: format!("vector of length {}", self.rows),
                actual: format!("vector of length {}", out.len()),
            });
        }
        for (r, out_r) in out.iter_mut().enumerate().take(self.rows) {
            let row_offset = r * self.cols;
            let row_slice = &self.data[row_offset..row_offset + self.cols];
            let val = dot_blocked_compensated(row_slice, x);
            if !val.is_finite() {
                return Err(TermstructError::NumericalInstability(
                    "non-finite value in Matrix::matvec_into".into(),
                ));
            }
            *out_r = val;
        }
        Ok(())
    }

    /// Computes matrix-vector product `self * x`.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes Kronecker product `self \otimes rhs`.
    pub fn kronecker(&self, rhs: &Self) -> Result<Self> {
        let out_rows = self.rows.checked_mul(rhs.rows).ok_or_else(|| {
            TermstructError::InvalidInput("Kronecker product row dimension overflow".into())
        })?;
        let out_cols = self.cols.checked_mul(rhs.cols).ok_or_else(|| {
            TermstructError::InvalidInput("Kronecker product col dimension overflow".into())
        })?;
        let mut out = Self::zeros(out_rows, out_cols)?;
        for i in 0..self.rows {
            for j in 0..self.cols {
                let aij = self.data[i * self.cols + j];
                if aij == 0.0 {
                    continue;
                }
                let r_base = i * rhs.rows;
                let c_base = j * rhs.cols;
                for p in 0..rhs.rows {
                    let dst_row = (r_base + p) * out_cols + c_base;
                    let src_row = p * rhs.cols;
                    for q in 0..rhs.cols {
                        out.data[dst_row + q] = aij * rhs.data[src_row + q];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Column-major vectorization `vec(self)` stacking columns top-to-bottom.
    pub fn vec_col_major(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.data.len());
        for c in 0..self.cols {
            for r in 0..self.rows {
                out.push(self.data[r * self.cols + c]);
            }
        }
        out
    }

    /// Trace of a square matrix.
    pub fn trace(&self) -> Result<f64> {
        if self.rows != self.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::trace".into(),
                expected: "square matrix".into(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        let mut sum = KahanSum::new();
        for i in 0..self.rows {
            sum.add(self.data[i * self.cols + i]);
        }
        Ok(sum.value())
    }

    /// Frobenius norm `sqrt(sum_ij a_ij^2)`.
    pub fn frobenius_norm(&self) -> f64 {
        norm2(&self.data)
    }

    /// Infinity norm `max_i sum_j |a_ij|`.
    pub fn inf_norm(&self) -> f64 {
        let mut max_row = 0.0_f64;
        for r in 0..self.rows {
            let row_off = r * self.cols;
            let row = &self.data[row_off..row_off + self.cols];
            let mut c0 = 0.0_f64;
            let mut c1 = 0.0_f64;
            let mut c2 = 0.0_f64;
            let mut c3 = 0.0_f64;
            let mut chunks = row.chunks_exact(4);
            for ch in &mut chunks {
                c0 += ch[0].abs();
                c1 += ch[1].abs();
                c2 += ch[2].abs();
                c3 += ch[3].abs();
            }
            let mut rem = 0.0_f64;
            for &v in chunks.remainder() {
                rem += v.abs();
            }
            let s = ((c0 + c1) + (c2 + c3)) + rem;
            if s > max_row {
                max_row = s;
            }
        }
        max_row
    }

    /// Maximum absolute entry `max_{i,j} |a_ij|`.
    pub fn max_abs(&self) -> f64 {
        norm_inf(&self.data)
    }

    /// Symmetrizes a square matrix as `0.5 * (A + A^T)`.
    pub fn symmetrize(&self) -> Result<Self> {
        if self.rows != self.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::symmetrize".into(),
                expected: "square matrix".into(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        let n = self.rows;
        let mut out = self.clone();
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                out.data[i * n + j] = avg;
                out.data[j * n + i] = avg;
            }
        }
        Ok(out)
    }

    /// Extracts a contiguous submatrix `[row_start..row_start+nrows, col_start..col_start+ncols]`.
    pub fn submatrix(
        &self,
        row_start: usize,
        nrows: usize,
        col_start: usize,
        ncols: usize,
    ) -> Result<Self> {
        if row_start + nrows > self.rows || col_start + ncols > self.cols {
            return Err(TermstructError::DimensionMismatch {
                context: "Matrix::submatrix".into(),
                expected: format!("within {}x{}", self.rows, self.cols),
                actual: format!(
                    "[{row_start}..{}, {col_start}..{}]",
                    row_start + nrows,
                    col_start + ncols
                ),
            });
        }
        let mut data = Vec::with_capacity(nrows * ncols);
        for r in row_start..(row_start + nrows) {
            let off = r * self.cols + col_start;
            data.extend_from_slice(&self.data[off..off + ncols]);
        }
        Self::from_row_major(nrows, ncols, data)
    }
}

/// Resolves an active thread count (`0` queries `std::thread::available_parallelism`),
/// clamped to `1..=max(1, work_items)`.
#[inline]
pub fn resolve_threads(requested: usize, work_items: usize) -> usize {
    let cap = if work_items == 0 { 1 } else { work_items };
    let avail = if requested > 0 {
        requested
    } else {
        match std::thread::available_parallelism() {
            Ok(nz) => nz.get(),
            Err(_) => 1,
        }
    };
    avail.min(cap).max(1)
}

/// Fast FMA-friendly multiply-add helper: emits hardware `fma` when the target guarantees it
/// (`-C target-feature=+fma` / `-C target-cpu=native`), and avoids slow software libm `fma()`
/// on generic x86_64 baselines while preserving LLVM contraction opportunities.
#[inline(always)]
pub(crate) fn fmadd(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

/// Cache-blocked (BM=64, BK=64, BN=64) dense GEMM kernel with 4x4 register-tiled micro-kernel.
/// Strictly IEEE-754 finite-preserving with zero external dependencies and zero unsafe code.
fn matmul_blocked_kernel(m: usize, k_dim: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    const BM: usize = 64;
    const BK: usize = 64;
    const BN: usize = 64;

    let mut i0 = 0usize;
    while i0 < m {
        let i_end = (i0 + BM).min(m);
        let mut k0 = 0usize;
        while k0 < k_dim {
            let k_end = (k0 + BK).min(k_dim);
            let mut j0 = 0usize;
            while j0 < n {
                let j_end = (j0 + BN).min(n);

                let mut i = i0;
                while i + 4 <= i_end {
                    let a_r0 = i * k_dim;
                    let a_r1 = (i + 1) * k_dim;
                    let a_r2 = (i + 2) * k_dim;
                    let a_r3 = (i + 3) * k_dim;
                    let c_r0 = i * n;
                    let c_r1 = (i + 1) * n;
                    let c_r2 = (i + 2) * n;
                    let c_r3 = (i + 3) * n;

                    let mut j = j0;
                    while j + 4 <= j_end {
                        let mut c00 = c[c_r0 + j];
                        let mut c01 = c[c_r0 + j + 1];
                        let mut c02 = c[c_r0 + j + 2];
                        let mut c03 = c[c_r0 + j + 3];
                        let mut c10 = c[c_r1 + j];
                        let mut c11 = c[c_r1 + j + 1];
                        let mut c12 = c[c_r1 + j + 2];
                        let mut c13 = c[c_r1 + j + 3];
                        let mut c20 = c[c_r2 + j];
                        let mut c21 = c[c_r2 + j + 1];
                        let mut c22 = c[c_r2 + j + 2];
                        let mut c23 = c[c_r2 + j + 3];
                        let mut c30 = c[c_r3 + j];
                        let mut c31 = c[c_r3 + j + 1];
                        let mut c32 = c[c_r3 + j + 2];
                        let mut c33 = c[c_r3 + j + 3];

                        for k in k0..k_end {
                            let b_off = k * n + j;
                            let b0 = b[b_off];
                            let b1 = b[b_off + 1];
                            let b2 = b[b_off + 2];
                            let b3 = b[b_off + 3];

                            let a0 = a[a_r0 + k];
                            c00 = fmadd(a0, b0, c00);
                            c01 = fmadd(a0, b1, c01);
                            c02 = fmadd(a0, b2, c02);
                            c03 = fmadd(a0, b3, c03);

                            let a1 = a[a_r1 + k];
                            c10 = fmadd(a1, b0, c10);
                            c11 = fmadd(a1, b1, c11);
                            c12 = fmadd(a1, b2, c12);
                            c13 = fmadd(a1, b3, c13);

                            let a2 = a[a_r2 + k];
                            c20 = fmadd(a2, b0, c20);
                            c21 = fmadd(a2, b1, c21);
                            c22 = fmadd(a2, b2, c22);
                            c23 = fmadd(a2, b3, c23);

                            let a3 = a[a_r3 + k];
                            c30 = fmadd(a3, b0, c30);
                            c31 = fmadd(a3, b1, c31);
                            c32 = fmadd(a3, b2, c32);
                            c33 = fmadd(a3, b3, c33);
                        }

                        c[c_r0 + j] = c00;
                        c[c_r0 + j + 1] = c01;
                        c[c_r0 + j + 2] = c02;
                        c[c_r0 + j + 3] = c03;
                        c[c_r1 + j] = c10;
                        c[c_r1 + j + 1] = c11;
                        c[c_r1 + j + 2] = c12;
                        c[c_r1 + j + 3] = c13;
                        c[c_r2 + j] = c20;
                        c[c_r2 + j + 1] = c21;
                        c[c_r2 + j + 2] = c22;
                        c[c_r2 + j + 3] = c23;
                        c[c_r3 + j] = c30;
                        c[c_r3 + j + 1] = c31;
                        c[c_r3 + j + 2] = c32;
                        c[c_r3 + j + 3] = c33;

                        j += 4;
                    }
                    // Remaining columns (< 4) for this 4-row strip
                    for ir in i..(i + 4) {
                        let a_row = ir * k_dim;
                        let c_row = ir * n;
                        for k in k0..k_end {
                            let aik = a[a_row + k];
                            if aik == 0.0 {
                                continue;
                            }
                            let b_row = k * n;
                            for jj in j..j_end {
                                c[c_row + jj] = fmadd(aik, b[b_row + jj], c[c_row + jj]);
                            }
                        }
                    }
                    i += 4;
                }
                // Remaining rows (< 4)
                for ir in i..i_end {
                    let a_row = ir * k_dim;
                    let c_row = ir * n;
                    let out_tile = &mut c[c_row + j0..c_row + j_end];
                    for k in k0..k_end {
                        let aik = a[a_row + k];
                        if aik == 0.0 {
                            continue;
                        }
                        let b_row = k * n;
                        axpy_unrolled(aik, &b[b_row + j0..b_row + j_end], out_tile);
                    }
                }
                j0 = j_end;
            }
            k0 = k_end;
        }
        i0 = i_end;
    }
}

/// Fast 4x-unrolled inner product `x^T y` over equal-length slices, structured so LLVM
/// auto-vectorizes into dual-issue AVX2 / Apple Silicon NEON FMA instructions.
#[inline]
pub fn dot_unrolled(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let mut xc = x[..n].chunks_exact(4);
    let mut yc = y[..n].chunks_exact(4);
    let mut acc0 = 0.0_f64;
    let mut acc1 = 0.0_f64;
    let mut acc2 = 0.0_f64;
    let mut acc3 = 0.0_f64;
    for (a, b) in (&mut xc).zip(&mut yc) {
        acc0 = fmadd(a[0], b[0], acc0);
        acc1 = fmadd(a[1], b[1], acc1);
        acc2 = fmadd(a[2], b[2], acc2);
        acc3 = fmadd(a[3], b[3], acc3);
    }
    let mut rem = 0.0_f64;
    for (&a, &b) in xc.remainder().iter().zip(yc.remainder().iter()) {
        rem = fmadd(a, b, rem);
    }
    ((acc0 + acc1) + (acc2 + acc3)) + rem
}

/// Fast 4x-unrolled `y[i] += alpha * x[i]` over equal-length slices for SIMD vectorization.
#[inline]
pub(crate) fn axpy_unrolled(alpha: f64, x: &[f64], y: &mut [f64]) {
    let n = x.len().min(y.len());
    let mut xc = x[..n].chunks_exact(4);
    let mut yc = y[..n].chunks_exact_mut(4);
    for (a, b) in (&mut xc).zip(&mut yc) {
        b[0] = fmadd(alpha, a[0], b[0]);
        b[1] = fmadd(alpha, a[1], b[1]);
        b[2] = fmadd(alpha, a[2], b[2]);
        b[3] = fmadd(alpha, a[3], b[3]);
    }
    for (&a, b) in xc.remainder().iter().zip(yc.into_remainder().iter_mut()) {
        *b = fmadd(alpha, a, *b);
    }
}

/// Block-compensated 4x-unrolled inner product combining full SIMD vectorization inside
/// 64-element blocks with Kahan–Babuška–Neumaier inter-block compensation for long vectors.
#[inline]
pub(crate) fn dot_blocked_compensated(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    if n <= 64 {
        return dot_unrolled(&x[..n], &y[..n]);
    }
    let mut acc = KahanSum::new();
    let mut offset = 0usize;
    while offset < n {
        let end = (offset + 64).min(n);
        acc.add(dot_unrolled(&x[offset..end], &y[offset..end]));
        offset = end;
    }
    acc.value()
}

/// Inner product `x^T y` with 4x-unrolled SIMD accumulation and block Kahan compensation.
pub fn dot(x: &[f64], y: &[f64]) -> Result<f64> {
    if x.len() != y.len() {
        return Err(TermstructError::DimensionMismatch {
            context: "linalg::dot".into(),
            expected: format!("equal lengths ({})", x.len()),
            actual: format!("{} vs {}", x.len(), y.len()),
        });
    }
    Ok(dot_blocked_compensated(x, y))
}

/// Euclidean 2-norm `||x||_2` using overflow-safe scaling and 4x-unrolled SIMD reduction.
pub fn norm2(x: &[f64]) -> f64 {
    let max_a = norm_inf(x);
    if max_a == 0.0 || !max_a.is_finite() {
        return max_a;
    }
    if (1e-140..=1e140).contains(&max_a) {
        return dot_blocked_compensated(x, x).sqrt();
    }
    let inv = 1.0 / max_a;
    let mut chunks = x.chunks_exact(4);
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    for c in &mut chunks {
        let a0 = c[0] * inv;
        let a1 = c[1] * inv;
        let a2 = c[2] * inv;
        let a3 = c[3] * inv;
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
    }
    let mut rem = 0.0_f64;
    for &v in chunks.remainder() {
        let a = v * inv;
        rem += a * a;
    }
    max_a * (((s0 + s1) + (s2 + s3)) + rem).sqrt()
}

/// Infinity norm `max_i |x_i|` using 4x-unrolled reduction.
pub fn norm_inf(x: &[f64]) -> f64 {
    let mut chunks = x.chunks_exact(4);
    let mut m0 = 0.0_f64;
    let mut m1 = 0.0_f64;
    let mut m2 = 0.0_f64;
    let mut m3 = 0.0_f64;
    for c in &mut chunks {
        m0 = m0.max(c[0].abs());
        m1 = m1.max(c[1].abs());
        m2 = m2.max(c[2].abs());
        m3 = m3.max(c[3].abs());
    }
    let mut mr = m0.max(m1).max(m2.max(m3));
    for &v in chunks.remainder() {
        mr = mr.max(v.abs());
    }
    mr
}

/// Lower-triangular Cholesky factorization `A = L L^T` of a symmetric positive-definite matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Cholesky {
    /// Lower-triangular factor `L` with strictly positive diagonal.
    pub lower: Matrix,
}

impl Cholesky {
    /// Computes the Cholesky decomposition of symmetric positive-definite matrix `a`.
    pub fn decompose(a: &Matrix) -> Result<Self> {
        if a.rows != a.cols || a.rows == 0 {
            return Err(TermstructError::DimensionMismatch {
                context: "Cholesky::decompose".into(),
                expected: "non-empty square matrix".into(),
                actual: format!("{}x{}", a.rows, a.cols),
            });
        }
        let n = a.rows;
        let norm_a = a.inf_norm().max(1e-30);
        // Verify symmetry up to floating-point tolerance
        let sym_tol = 1e-8 * norm_a;
        for i in 0..n {
            for j in (i + 1)..n {
                let diff = (a.data[i * n + j] - a.data[j * n + i]).abs();
                if diff > sym_tol {
                    return Err(TermstructError::InvalidInput(format!(
                        "matrix is not symmetric in Cholesky::decompose (max asymmetry {diff:.3e})"
                    )));
                }
            }
        }

        let mut l = vec![0.0; n * n];
        for i in 0..n {
            let a_ii = a.data[i * n + i];
            if !a_ii.is_finite() || a_ii <= 0.0 {
                return Err(TermstructError::NotPositiveDefinite {
                    context: "Cholesky::decompose".into(),
                    index: i,
                    value: a_ii,
                });
            }
            let pivot_tol = 1e-15 * a_ii;
            for j in 0..=i {
                let s = if j > 0 {
                    dot_blocked_compensated(&l[i * n..i * n + j], &l[j * n..j * n + j])
                } else {
                    0.0
                };
                let aij = 0.5 * (a.data[i * n + j] + a.data[j * n + i]);
                if i == j {
                    let diag = aij - s;
                    if !diag.is_finite() || diag <= pivot_tol {
                        return Err(TermstructError::NotPositiveDefinite {
                            context: "Cholesky::decompose".into(),
                            index: i,
                            value: diag,
                        });
                    }
                    l[i * n + j] = diag.sqrt();
                } else {
                    l[i * n + j] = (aij - s) / l[j * n + j];
                }
            }
        }
        Ok(Self {
            lower: Matrix::from_row_major(n, n, l)?,
        })
    }

    /// Computes `ln(det(A)) = 2 * sum_i ln(L_ii)`.
    pub fn log_det(&self) -> Result<f64> {
        let n = self.lower.rows;
        let mut sum = KahanSum::new();
        for i in 0..n {
            let d = self.lower.data[i * n + i];
            if d <= 0.0 || !d.is_finite() {
                return Err(TermstructError::NotPositiveDefinite {
                    context: "Cholesky::log_det".into(),
                    index: i,
                    value: d,
                });
            }
            sum.add(d.ln());
        }
        Ok(2.0 * sum.value())
    }

    /// Solves lower-triangular system `L y = b` by forward substitution.
    pub fn solve_lower_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lower.rows;
        if b.len() != n {
            return Err(TermstructError::DimensionMismatch {
                context: "Cholesky::solve_lower_vec".into(),
                expected: format!("vector of length {n}"),
                actual: format!("vector of length {}", b.len()),
            });
        }
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = KahanSum::new();
            let row_off = i * n;
            for (&lik, &yk) in self.lower.data[row_off..row_off + i]
                .iter()
                .zip(y[..i].iter())
            {
                sum.add(lik * yk);
            }
            y[i] = (b[i] - sum.value()) / self.lower.data[row_off + i];
        }
        Ok(y)
    }

    /// Solves `A x = b` into pre-allocated `y_work` and `x_out` (`len == n`, zero allocations).
    pub fn solve_vec_into(&self, b: &[f64], y_work: &mut [f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.lower.rows;
        if b.len() != n || y_work.len() != n || x_out.len() != n {
            return Err(TermstructError::DimensionMismatch {
                context: "Cholesky::solve_vec_into".into(),
                expected: format!("vectors of length {n}"),
                actual: format!("b={}, y={}, x={}", b.len(), y_work.len(), x_out.len()),
            });
        }
        for i in 0..n {
            let row_off = i * n;
            let s = dot_unrolled(&self.lower.data[row_off..row_off + i], &y_work[..i]);
            y_work[i] = (b[i] - s) / self.lower.data[row_off + i];
        }
        for i in (0..n).rev() {
            let mut sum = 0.0_f64;
            for (k, &xk) in x_out.iter().enumerate().take(n).skip(i + 1) {
                sum += self.lower.data[k * n + i] * xk;
            }
            x_out[i] = (y_work[i] - sum) / self.lower.data[i * n + i];
        }
        Ok(())
    }

    /// Solves `A x = b` via forward (`L y = b`) and backward (`L^T x = y`) substitution.
    pub fn solve_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lower.rows;
        let mut y = vec![0.0; n];
        let mut x = vec![0.0; n];
        self.solve_vec_into(b, &mut y, &mut x)?;
        Ok(x)
    }

    /// Solves `A X = B` for multiple right-hand sides without per-column allocations.
    pub fn solve_mat(&self, b: &Matrix) -> Result<Matrix> {
        let n = self.lower.rows;
        if b.rows != n {
            return Err(TermstructError::DimensionMismatch {
                context: "Cholesky::solve_mat".into(),
                expected: format!("{n} rows"),
                actual: format!("{} rows", b.rows),
            });
        }
        let m = b.cols;
        let mut out = Matrix::zeros(n, m)?;
        // Forward substitution L Y = B row-by-row
        for i in 0..n {
            let l_ii = self.lower.data[i * n + i];
            let inv_lii = 1.0 / l_ii;
            let (prev_rows, cur_and_rest) = out.data.split_at_mut(i * m);
            let cur_row = &mut cur_and_rest[..m];
            cur_row.copy_from_slice(&b.data[i * m..(i + 1) * m]);
            for k in 0..i {
                let lik = self.lower.data[i * n + k];
                if lik != 0.0 {
                    axpy_unrolled(-lik, &prev_rows[k * m..(k + 1) * m], cur_row);
                }
            }
            for v in cur_row.iter_mut() {
                *v *= inv_lii;
            }
        }
        // Backward substitution L^T X = Y row-by-row
        for i in (0..n).rev() {
            let inv_lii = 1.0 / self.lower.data[i * n + i];
            let (up_to_ip1, after_i) = out.data.split_at_mut((i + 1) * m);
            let cur_row = &mut up_to_ip1[i * m..(i + 1) * m];
            for k in (i + 1)..n {
                let lki = self.lower.data[k * n + i];
                if lki != 0.0 {
                    let rel = k - (i + 1);
                    axpy_unrolled(-lki, &after_i[rel * m..(rel + 1) * m], cur_row);
                }
            }
            for v in cur_row.iter_mut() {
                *v *= inv_lii;
            }
        }
        Ok(out)
    }

    /// Computes the inverse `A^{-1}`.
    pub fn inverse(&self) -> Result<Matrix> {
        let eye = Matrix::identity(self.lower.rows)?;
        self.solve_mat(&eye)
    }
}

/// Reusable zero-allocation workspace for repeated square matrix LU inversion and determinant
/// evaluation (e.g. inside JSZ BFGS and Fisher Hessian loops).
pub(crate) struct LuWorkspace {
    n: usize,
    lu: Vec<f64>,
    piv: Vec<usize>,
    row_scale: Vec<f64>,
}

impl LuWorkspace {
    pub(crate) fn new(n: usize) -> Self {
        Self {
            n,
            lu: vec![0.0; n * n],
            piv: vec![0usize; n],
            row_scale: vec![0.0; n],
        }
    }

    /// Factorizes square row-major matrix `a` and writes `a^{-1}` into `inv_out`, returning
    /// `det(a)` with zero heap allocations.
    pub(crate) fn det_and_inverse_into(
        &mut self,
        a: &Matrix,
        inv_out: &mut Matrix,
        context: &'static str,
    ) -> Result<f64> {
        let n = self.n;
        if a.rows != n || a.cols != n || inv_out.rows != n || inv_out.cols != n {
            return Err(TermstructError::DimensionMismatch {
                context: context.into(),
                expected: format!("{n}x{n}"),
                actual: format!(
                    "a={}x{}, inv={}x{}",
                    a.rows, a.cols, inv_out.rows, inv_out.cols
                ),
            });
        }
        // Fast exact closed-form Cramer/cofactor path for 3x3 (canonical JSZ K = 3)
        if n == 3 {
            let d = &a.data;
            let c00 = d[4] * d[8] - d[5] * d[7];
            let c01 = -(d[3] * d[8] - d[5] * d[6]);
            let c02 = d[3] * d[7] - d[4] * d[6];
            let det = d[0] * c00 + d[1] * c01 + d[2] * c02;
            let norm_inf = (d[0].abs() + d[1].abs() + d[2].abs())
                .max(d[3].abs() + d[4].abs() + d[5].abs())
                .max(d[6].abs() + d[7].abs() + d[8].abs());
            if !det.is_finite()
                || norm_inf == 0.0
                || det.abs() < 1e-14 * norm_inf * norm_inf * norm_inf
            {
                return Err(TermstructError::SingularMatrix {
                    context: context.into(),
                    pivot: det,
                });
            }
            let inv_det = 1.0 / det;
            let o = &mut inv_out.data;
            o[0] = c00 * inv_det;
            o[1] = -(d[1] * d[8] - d[2] * d[7]) * inv_det;
            o[2] = (d[1] * d[5] - d[2] * d[4]) * inv_det;
            o[3] = c01 * inv_det;
            o[4] = (d[0] * d[8] - d[2] * d[6]) * inv_det;
            o[5] = -(d[0] * d[5] - d[2] * d[3]) * inv_det;
            o[6] = c02 * inv_det;
            o[7] = -(d[0] * d[7] - d[1] * d[6]) * inv_det;
            o[8] = (d[0] * d[4] - d[1] * d[3]) * inv_det;
            return Ok(det);
        }

        self.lu.copy_from_slice(&a.data);
        for i in 0..n {
            self.piv[i] = i;
            let mut rmax = 0.0_f64;
            let off = i * n;
            for j in 0..n {
                rmax = rmax.max(self.lu[off + j].abs());
            }
            if rmax == 0.0 {
                return Err(TermstructError::SingularMatrix {
                    context: context.into(),
                    pivot: 0.0,
                });
            }
            self.row_scale[i] = 1.0 / rmax;
        }
        let mut piv_sign = 1.0_f64;
        for k in 0..n {
            let mut p_row = k;
            let mut best_score = -1.0_f64;
            for i in k..n {
                let score = self.lu[i * n + k].abs() * self.row_scale[i];
                if score > best_score {
                    best_score = score;
                    p_row = i;
                }
            }
            if p_row != k {
                for j in 0..n {
                    self.lu.swap(k * n + j, p_row * n + j);
                }
                self.piv.swap(k, p_row);
                self.row_scale.swap(k, p_row);
                piv_sign = -piv_sign;
            }
            let pivot = self.lu[k * n + k];
            if !pivot.is_finite() || best_score <= 1e-14 || pivot == 0.0 {
                return Err(TermstructError::SingularMatrix {
                    context: context.into(),
                    pivot,
                });
            }
            for i in (k + 1)..n {
                let mult = self.lu[i * n + k] / pivot;
                self.lu[i * n + k] = mult;
                if mult != 0.0 && k + 1 < n {
                    let (top, bot) = self.lu.split_at_mut(i * n);
                    axpy_unrolled(
                        -mult,
                        &top[k * n + (k + 1)..k * n + n],
                        &mut bot[(k + 1)..n],
                    );
                }
            }
        }
        let mut det = piv_sign;
        for i in 0..n {
            det *= self.lu[i * n + i];
        }
        if !det.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "overflow in LuWorkspace::det_and_inverse_into".into(),
            ));
        }
        inv_out.data.fill(0.0);
        for i in 0..n {
            inv_out.data[i * n + self.piv[i]] = 1.0;
        }
        for i in 1..n {
            let (prev_rows, cur_and_rest) = inv_out.data.split_at_mut(i * n);
            let cur_row = &mut cur_and_rest[..n];
            let lu_row = i * n;
            for k in 0..i {
                let lik = self.lu[lu_row + k];
                if lik != 0.0 {
                    axpy_unrolled(-lik, &prev_rows[k * n..(k + 1) * n], cur_row);
                }
            }
        }
        let mut u_scale = 0.0_f64;
        for i in 0..n {
            u_scale = u_scale.max(self.lu[i * n + i].abs());
        }
        let u_tol = 1e-15 * u_scale;
        for i in (0..n).rev() {
            let diag = self.lu[i * n + i];
            if !diag.is_finite() || u_scale == 0.0 || diag.abs() <= u_tol {
                return Err(TermstructError::SingularMatrix {
                    context: context.into(),
                    pivot: diag,
                });
            }
            let (up_to_ip1, after_i) = inv_out.data.split_at_mut((i + 1) * n);
            let cur_row = &mut up_to_ip1[i * n..(i + 1) * n];
            for k in (i + 1)..n {
                let uik = self.lu[i * n + k];
                if uik != 0.0 {
                    let rel = k - (i + 1);
                    axpy_unrolled(-uik, &after_i[rel * n..(rel + 1) * n], cur_row);
                }
            }
            let inv_diag = 1.0 / diag;
            for v in cur_row.iter_mut() {
                *v *= inv_diag;
            }
        }
        Ok(det)
    }
}

/// Fast zero-check 3x3 row-major matrix multiply `dst = a * b` (exact left-to-right IEEE-754 order).
#[inline(always)]
pub(crate) fn matmul_3x3_into(a: &[f64], b: &[f64], dst: &mut [f64]) {
    let (a00, a01, a02) = (a[0], a[1], a[2]);
    let (a10, a11, a12) = (a[3], a[4], a[5]);
    let (a20, a21, a22) = (a[6], a[7], a[8]);
    let (b00, b01, b02) = (b[0], b[1], b[2]);
    let (b10, b11, b12) = (b[3], b[4], b[5]);
    let (b20, b21, b22) = (b[6], b[7], b[8]);
    dst[0] = (a00 * b00 + a01 * b10) + a02 * b20;
    dst[1] = (a00 * b01 + a01 * b11) + a02 * b21;
    dst[2] = (a00 * b02 + a01 * b12) + a02 * b22;
    dst[3] = (a10 * b00 + a11 * b10) + a12 * b20;
    dst[4] = (a10 * b01 + a11 * b11) + a12 * b21;
    dst[5] = (a10 * b02 + a11 * b12) + a12 * b22;
    dst[6] = (a20 * b00 + a21 * b10) + a22 * b20;
    dst[7] = (a20 * b01 + a21 * b11) + a22 * b21;
    dst[8] = (a20 * b02 + a21 * b12) + a22 * b22;
}

/// Fast zero-check 3x3 row-major matrix-vector multiply returning `[f64; 3]` (exact left-to-right order).
#[inline(always)]
pub(crate) fn matvec_3x3(a: &[f64], x: &[f64]) -> [f64; 3] {
    let (x0, x1, x2) = (x[0], x[1], x[2]);
    [
        (a[0] * x0 + a[1] * x1) + a[2] * x2,
        (a[3] * x0 + a[4] * x1) + a[5] * x2,
        (a[6] * x0 + a[7] * x1) + a[8] * x2,
    ]
}

/// Inverts a lower-triangular `n x n` matrix `L` into `out` (`n x n`) with zero allocations.
pub(crate) fn invert_lower_triangular_into(l: &Matrix, out: &mut Matrix) -> Result<()> {
    let n = l.rows;
    if l.cols != n || out.rows != n || out.cols != n {
        return Err(TermstructError::DimensionMismatch {
            context: "linalg::invert_lower_triangular_into".into(),
            expected: format!("{n}x{n}"),
            actual: format!("l={}x{}, out={}x{}", l.rows, l.cols, out.rows, out.cols),
        });
    }
    out.data.fill(0.0);
    for i in 0..n {
        let diag = l.data[i * n + i];
        if !diag.is_finite() || diag.abs() <= 1e-30 {
            return Err(TermstructError::SingularMatrix {
                context: "linalg::invert_lower_triangular_into".into(),
                pivot: diag,
            });
        }
        let inv_diag = 1.0 / diag;
        out.data[i * n + i] = inv_diag;
        for j in 0..i {
            let mut s = 0.0_f64;
            for k in j..i {
                s = fmadd(l.data[i * n + k], out.data[k * n + j], s);
            }
            out.data[i * n + j] = -s * inv_diag;
        }
    }
    Ok(())
}

/// LU factorization with partial pivoting (`P A = L U`) for general square matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct Lu {
    /// Combined unit-lower `L` and upper `U` factors stored in-place.
    pub lu: Matrix,
    /// Row permutation vector mapping factored row indices to original rows.
    pub piv: Vec<usize>,
    /// Sign of the row permutation (`+1.0` or `-1.0`).
    pub piv_sign: f64,
}

impl Lu {
    /// Computes LU factorization with scaled partial pivoting for square matrix `a`.
    pub fn decompose(a: &Matrix) -> Result<Self> {
        if a.rows != a.cols || a.rows == 0 {
            return Err(TermstructError::DimensionMismatch {
                context: "Lu::decompose".into(),
                expected: "non-empty square matrix".into(),
                actual: format!("{}x{}", a.rows, a.cols),
            });
        }
        let n = a.rows;
        let mut lu = a.data.clone();
        let mut piv: Vec<usize> = (0..n).collect();
        let mut piv_sign = 1.0_f64;

        // Row scaling factors for scaled partial pivoting
        let mut row_scale = vec![0.0_f64; n];
        for i in 0..n {
            let mut rmax = 0.0_f64;
            for j in 0..n {
                rmax = rmax.max(lu[i * n + j].abs());
            }
            if rmax == 0.0 {
                return Err(TermstructError::SingularMatrix {
                    context: "Lu::decompose".into(),
                    pivot: 0.0,
                });
            }
            row_scale[i] = 1.0 / rmax;
        }

        for k in 0..n {
            let mut p_row = k;
            let mut best_score = -1.0_f64;
            for i in k..n {
                let score = lu[i * n + k].abs() * row_scale[i];
                if score > best_score {
                    best_score = score;
                    p_row = i;
                }
            }
            if p_row != k {
                for j in 0..n {
                    lu.swap(k * n + j, p_row * n + j);
                }
                piv.swap(k, p_row);
                row_scale.swap(k, p_row);
                piv_sign = -piv_sign;
            }
            let pivot = lu[k * n + k];
            if !pivot.is_finite() || best_score <= 1e-14 || pivot == 0.0 {
                return Err(TermstructError::SingularMatrix {
                    context: "Lu::decompose".into(),
                    pivot,
                });
            }
            for i in (k + 1)..n {
                let mult = lu[i * n + k] / pivot;
                lu[i * n + k] = mult;
                if mult != 0.0 && k + 1 < n {
                    let (top, bot) = lu.split_at_mut(i * n);
                    let piv_tail = &top[k * n + (k + 1)..k * n + n];
                    let dst_tail = &mut bot[(k + 1)..n];
                    axpy_unrolled(-mult, piv_tail, dst_tail);
                }
            }
        }

        Ok(Self {
            lu: Matrix::from_row_major(n, n, lu)?,
            piv,
            piv_sign,
        })
    }

    /// Determinant `det(A)`.
    pub fn det(&self) -> Result<f64> {
        let n = self.lu.rows;
        let mut prod = self.piv_sign;
        for i in 0..n {
            prod *= self.lu.data[i * n + i];
        }
        if !prod.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "overflow in Lu::det".into(),
            ));
        }
        Ok(prod)
    }

    /// Solves `A x = b`.
    pub fn solve_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lu.rows;
        if b.len() != n {
            return Err(TermstructError::DimensionMismatch {
                context: "Lu::solve_vec".into(),
                expected: format!("vector of length {n}"),
                actual: format!("vector of length {}", b.len()),
            });
        }
        // Apply permutation P b
        let mut x = vec![0.0; n];
        for i in 0..n {
            x[i] = b[self.piv[i]];
        }
        // Forward substitution L y = P b (unit diagonal)
        for i in 0..n {
            if i > 0 {
                let row_off = i * n;
                x[i] -= dot_blocked_compensated(&self.lu.data[row_off..row_off + i], &x[..i]);
            }
        }
        // Backward substitution U x = y
        let mut u_scale = 0.0_f64;
        for i in 0..n {
            u_scale = u_scale.max(self.lu.data[i * n + i].abs());
        }
        let u_tol = 1e-15 * u_scale;
        for i in (0..n).rev() {
            let row_off = i * n;
            let s = if i + 1 < n {
                dot_blocked_compensated(
                    &self.lu.data[row_off + (i + 1)..row_off + n],
                    &x[(i + 1)..n],
                )
            } else {
                0.0
            };
            let diag = self.lu.data[row_off + i];
            if !diag.is_finite() || u_scale == 0.0 || diag.abs() <= u_tol {
                return Err(TermstructError::SingularMatrix {
                    context: "Lu::solve_vec".into(),
                    pivot: diag,
                });
            }
            x[i] = (x[i] - s) / diag;
        }
        Ok(x)
    }

    /// Solves `A X = B` in-place row-by-row with zero per-column allocations.
    pub fn solve_mat(&self, b: &Matrix) -> Result<Matrix> {
        let n = self.lu.rows;
        if b.rows != n {
            return Err(TermstructError::DimensionMismatch {
                context: "Lu::solve_mat".into(),
                expected: format!("{n} rows"),
                actual: format!("{} rows", b.rows),
            });
        }
        let m = b.cols;
        let mut out = Matrix::zeros(n, m)?;
        // Apply row permutation P B into out
        for i in 0..n {
            let src_row = self.piv[i];
            out.data[i * m..(i + 1) * m].copy_from_slice(&b.data[src_row * m..(src_row + 1) * m]);
        }
        // Forward substitution L Y = P B (unit diagonal)
        for i in 1..n {
            let (prev_rows, cur_and_rest) = out.data.split_at_mut(i * m);
            let cur_row = &mut cur_and_rest[..m];
            let lu_row = i * n;
            for k in 0..i {
                let lik = self.lu.data[lu_row + k];
                if lik != 0.0 {
                    axpy_unrolled(-lik, &prev_rows[k * m..(k + 1) * m], cur_row);
                }
            }
        }
        // Backward substitution U X = Y
        let mut u_scale = 0.0_f64;
        for i in 0..n {
            u_scale = u_scale.max(self.lu.data[i * n + i].abs());
        }
        let u_tol = 1e-15 * u_scale;
        for i in (0..n).rev() {
            let diag = self.lu.data[i * n + i];
            if !diag.is_finite() || u_scale == 0.0 || diag.abs() <= u_tol {
                return Err(TermstructError::SingularMatrix {
                    context: "Lu::solve_mat".into(),
                    pivot: diag,
                });
            }
            let (up_to_ip1, after_i) = out.data.split_at_mut((i + 1) * m);
            let cur_row = &mut up_to_ip1[i * m..(i + 1) * m];
            for k in (i + 1)..n {
                let uik = self.lu.data[i * n + k];
                if uik != 0.0 {
                    let rel = k - (i + 1);
                    axpy_unrolled(-uik, &after_i[rel * m..(rel + 1) * m], cur_row);
                }
            }
            for v in cur_row.iter_mut() {
                *v /= diag;
            }
        }
        Ok(out)
    }

    /// Computes the matrix inverse `A^{-1}`.
    pub fn inverse(&self) -> Result<Matrix> {
        let eye = Matrix::identity(self.lu.rows)?;
        self.solve_mat(&eye)
    }
}

/// Economy Householder QR factorization `A = Q R` for numerically stable least squares.
#[derive(Debug, Clone, PartialEq)]
pub struct Qr {
    /// Orthogonal factor `Q` (`m x n` for `m >= n`).
    pub q: Matrix,
    /// Upper-triangular factor `R` (`n x n`).
    pub r: Matrix,
}

impl Qr {
    /// Computes the thin Householder QR factorization of `a` (`rows >= cols > 0`).
    pub fn decompose(a: &Matrix) -> Result<Self> {
        let m = a.rows;
        let n = a.cols;
        if n == 0 || m < n {
            return Err(TermstructError::DimensionMismatch {
                context: "Qr::decompose".into(),
                expected: "rows >= cols > 0".into(),
                actual: format!("{m}x{n}"),
            });
        }

        // Use contiguous column-major flat buffers (n * m) so every reflector vector and
        // matrix column slice is unit-stride for 4x-unrolled SIMD dot/axpy (zero Vec<Vec<f64>>).
        let mut col_work = vec![0.0; n * m];
        for r in 0..m {
            let row_off = r * n;
            for c in 0..n {
                col_work[c * m + r] = a.data[row_off + c];
            }
        }
        let mut vs_flat = vec![0.0; n * m];
        let mut betas = vec![0.0; n];

        for k in 0..n {
            let col_k = &col_work[k * m + k..(k + 1) * m];
            let norm_x = norm2(col_k);
            if norm_x == 0.0 {
                betas[k] = 0.0;
                continue;
            }
            let sign = if col_k[0] >= 0.0 { 1.0 } else { -1.0 };
            let v_slice = &mut vs_flat[k * m + k..(k + 1) * m];
            v_slice.copy_from_slice(col_k);
            v_slice[0] += sign * norm_x;
            let v_norm_sq = dot_blocked_compensated(v_slice, v_slice);
            let beta = if v_norm_sq > 0.0 {
                2.0 / v_norm_sq
            } else {
                0.0
            };
            betas[k] = beta;

            // Apply reflector (I - beta v v^T) to remaining columns (k + 1)..n
            let v_ref = &vs_flat[k * m + k..(k + 1) * m];
            for j in (k + 1)..n {
                let col_j = &mut col_work[j * m + k..(j + 1) * m];
                let coeff = beta * dot_blocked_compensated(v_ref, col_j);
                if coeff != 0.0 {
                    axpy_unrolled(-coeff, v_ref, col_j);
                }
            }
            // Exact upper-triangular diagonal & zeros below diagonal in column k
            col_work[k * m + k] = -sign * norm_x;
            col_work[k * m + k + 1..(k + 1) * m].fill(0.0);
        }

        // Extract upper-triangular R (n x n, row-major)
        let mut r_data = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                r_data[i * n + j] = col_work[j * m + i];
            }
        }

        // Accumulate thin Q (m x n) in column-major order first, then transpose once to row-major
        let mut q_col = vec![0.0; n * m];
        for j in 0..n {
            q_col[j * m + j] = 1.0;
        }
        for k in (0..n).rev() {
            let beta = betas[k];
            if beta == 0.0 {
                continue;
            }
            let v_ref = &vs_flat[k * m + k..(k + 1) * m];
            for j in k..n {
                let qj = &mut q_col[j * m + k..(j + 1) * m];
                let coeff = beta * dot_blocked_compensated(v_ref, qj);
                if coeff != 0.0 {
                    axpy_unrolled(-coeff, v_ref, qj);
                }
            }
        }
        let mut q_data = vec![0.0; m * n];
        for j in 0..n {
            let src = &q_col[j * m..(j + 1) * m];
            for i in 0..m {
                q_data[i * n + j] = src[i];
            }
        }

        Ok(Self {
            q: Matrix::from_row_major(m, n, q_data)?,
            r: Matrix::from_row_major(n, n, r_data)?,
        })
    }

    /// Solves the linear least-squares problem `min_x ||A x - b||_2`.
    pub fn solve_ls_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        let m = self.q.rows;
        let n = self.q.cols;
        if b.len() != m {
            return Err(TermstructError::DimensionMismatch {
                context: "Qr::solve_ls_vec".into(),
                expected: format!("vector of length {m}"),
                actual: format!("vector of length {}", b.len()),
            });
        }
        // Compute c = Q^T b with row-wise accumulation (unit stride across n)
        let mut c = vec![0.0; n];
        for (i, &bi) in b.iter().enumerate().take(m) {
            if bi != 0.0 {
                axpy_unrolled(bi, &self.q.data[i * n..(i + 1) * n], &mut c);
            }
        }
        let r_scale = self.r.max_abs();
        if !r_scale.is_finite() || r_scale == 0.0 {
            return Err(TermstructError::SingularMatrix {
                context: "Qr::solve_ls_vec".into(),
                pivot: r_scale,
            });
        }
        let sing_tol = 1e-13 * r_scale;
        // Back-substitute R x = c
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let sum = if i + 1 < n {
                dot_unrolled(&self.r.data[i * n + (i + 1)..(i + 1) * n], &x[(i + 1)..n])
            } else {
                0.0
            };
            let diag = self.r.data[i * n + i];
            if !diag.is_finite() || diag.abs() <= sing_tol {
                return Err(TermstructError::SingularMatrix {
                    context: "Qr::solve_ls_vec".into(),
                    pivot: diag,
                });
            }
            x[i] = (c[i] - sum) / diag;
        }
        Ok(x)
    }

    /// Solves the multi-output linear least-squares problem `min_X ||A X - B||_F` without
    /// per-column allocations.
    pub fn solve_ls_mat(&self, b: &Matrix) -> Result<Matrix> {
        let m = self.q.rows;
        let n = self.q.cols;
        if b.rows != m {
            return Err(TermstructError::DimensionMismatch {
                context: "Qr::solve_ls_mat".into(),
                expected: format!("{m} rows"),
                actual: format!("{} rows", b.rows),
            });
        }
        let k_rhs = b.cols;
        // Compute C = Q^T B (n x k_rhs) directly into out
        let mut out = Matrix::zeros(n, k_rhs)?;
        for i in 0..m {
            let q_row = &self.q.data[i * n..(i + 1) * n];
            let b_row = &b.data[i * k_rhs..(i + 1) * k_rhs];
            for (j, &qij) in q_row.iter().enumerate() {
                if qij != 0.0 {
                    axpy_unrolled(qij, b_row, &mut out.data[j * k_rhs..(j + 1) * k_rhs]);
                }
            }
        }
        let r_scale = self.r.max_abs();
        if !r_scale.is_finite() || r_scale == 0.0 {
            return Err(TermstructError::SingularMatrix {
                context: "Qr::solve_ls_mat".into(),
                pivot: r_scale,
            });
        }
        let sing_tol = 1e-13 * r_scale;
        // Back-substitute R X = C row-by-row in place
        for i in (0..n).rev() {
            let diag = self.r.data[i * n + i];
            if !diag.is_finite() || diag.abs() <= sing_tol {
                return Err(TermstructError::SingularMatrix {
                    context: "Qr::solve_ls_mat".into(),
                    pivot: diag,
                });
            }
            let inv_diag = 1.0 / diag;
            let (up_to_ip1, after_i) = out.data.split_at_mut((i + 1) * k_rhs);
            let row_i = &mut up_to_ip1[i * k_rhs..(i + 1) * k_rhs];
            for k in (i + 1)..n {
                let rik = self.r.data[i * n + k];
                if rik != 0.0 {
                    let rel = k - (i + 1);
                    axpy_unrolled(-rik, &after_i[rel * k_rhs..(rel + 1) * k_rhs], row_i);
                }
            }
            for v in row_i.iter_mut() {
                *v *= inv_diag;
            }
        }
        if out.data.iter().any(|v| !v.is_finite()) {
            return Err(TermstructError::NumericalInstability(
                "non-finite value in Qr::solve_ls_mat".into(),
            ));
        }
        Ok(out)
    }
}

/// Reusable zero-allocation Householder QR workspace for repeated inner-loop least-squares solves
/// (used in multi-core bootstrap and permutation loops).
pub(crate) struct QrWorkspace {
    m: usize,
    n: usize,
    col_work: Vec<f64>,
    vs_flat: Vec<f64>,
    betas: Vec<f64>,
    rhs_col: Vec<f64>,
}

impl QrWorkspace {
    pub(crate) fn new(m: usize, n: usize, max_rhs_cols: usize) -> Self {
        Self {
            m,
            n,
            col_work: vec![0.0; n * m],
            vs_flat: vec![0.0; n * m],
            betas: vec![0.0; n],
            rhs_col: vec![0.0; max_rhs_cols.max(1) * m],
        }
    }

    /// Factorizes an `m x n` row-major slice `a_row_major` in-place using workspace buffers.
    pub(crate) fn factorize_row_major(&mut self, a_row_major: &[f64]) -> Result<()> {
        let m = self.m;
        let n = self.n;
        for r in 0..m {
            let row_off = r * n;
            for c in 0..n {
                self.col_work[c * m + r] = a_row_major[row_off + c];
            }
        }
        self.vs_flat.fill(0.0);
        self.betas.fill(0.0);

        for k in 0..n {
            let norm_x = norm2(&self.col_work[k * m + k..(k + 1) * m]);
            if norm_x == 0.0 {
                continue;
            }
            let x0 = self.col_work[k * m + k];
            let sign = if x0 >= 0.0 { 1.0 } else { -1.0 };
            self.vs_flat[k * m + k..(k + 1) * m]
                .copy_from_slice(&self.col_work[k * m + k..(k + 1) * m]);
            self.vs_flat[k * m + k] += sign * norm_x;
            let v_ref = &self.vs_flat[k * m + k..(k + 1) * m];
            let v_sq = dot_blocked_compensated(v_ref, v_ref);
            let beta = if v_sq > 0.0 { 2.0 / v_sq } else { 0.0 };
            self.betas[k] = beta;

            for j in (k + 1)..n {
                let col_j = &mut self.col_work[j * m + k..(j + 1) * m];
                let coeff = beta * dot_blocked_compensated(v_ref, col_j);
                if coeff != 0.0 {
                    axpy_unrolled(-coeff, v_ref, col_j);
                }
            }
            self.col_work[k * m + k] = -sign * norm_x;
            self.col_work[k * m + k + 1..(k + 1) * m].fill(0.0);
        }
        Ok(())
    }

    /// Solves `min_X ||A X - B||_F` for row-major `b_row_major` (`m x k_rhs`) into row-major
    /// `out_row_major` (`n x k_rhs`) with zero heap allocations.
    pub(crate) fn solve_row_major_into(
        &mut self,
        b_row_major: &[f64],
        k_rhs: usize,
        out_row_major: &mut [f64],
    ) -> Result<()> {
        let m = self.m;
        let n = self.n;
        // Transpose B (m x k_rhs) into contiguous columns in rhs_col[0..k_rhs * m]
        for r in 0..m {
            let off = r * k_rhs;
            for c in 0..k_rhs {
                self.rhs_col[c * m + r] = b_row_major[off + c];
            }
        }
        // Apply Q^T = H_{n-1} ... H_0 directly to each RHS column without forming Q
        for k in 0..n {
            let beta = self.betas[k];
            if beta == 0.0 {
                continue;
            }
            let v_ref = &self.vs_flat[k * m + k..(k + 1) * m];
            for c in 0..k_rhs {
                let bc = &mut self.rhs_col[c * m + k..(c + 1) * m];
                let coeff = beta * dot_blocked_compensated(v_ref, bc);
                if coeff != 0.0 {
                    axpy_unrolled(-coeff, v_ref, bc);
                }
            }
        }
        // Compute R scale (scale-invariant)
        let mut r_scale = 0.0_f64;
        for j in 0..n {
            for i in 0..=j {
                r_scale = r_scale.max(self.col_work[j * m + i].abs());
            }
        }
        if !r_scale.is_finite() || r_scale == 0.0 {
            return Err(TermstructError::SingularMatrix {
                context: "QrWorkspace::solve_row_major_into".into(),
                pivot: r_scale,
            });
        }
        let sing_tol = 1e-13 * r_scale;

        // Back-substitute column-by-column and write into row-major out_row_major (n x k_rhs)
        for c in 0..k_rhs {
            let bc = &mut self.rhs_col[c * m..c * m + n];
            for i in (0..n).rev() {
                let mut sum = 0.0_f64;
                for (k, &bck) in bc.iter().enumerate().take(n).skip(i + 1) {
                    sum += self.col_work[k * m + i] * bck;
                }
                let diag = self.col_work[i * m + i];
                if !diag.is_finite() || diag.abs() <= sing_tol {
                    return Err(TermstructError::SingularMatrix {
                        context: "QrWorkspace::solve_row_major_into".into(),
                        pivot: diag,
                    });
                }
                let x_ic = (bc[i] - sum) / diag;
                bc[i] = x_ic;
                out_row_major[i * k_rhs + c] = x_ic;
            }
        }
        Ok(())
    }
}

/// Symmetric eigendecomposition `A = Q diag(eigenvalues) Q^T` sorted descending.
#[derive(Debug, Clone, PartialEq)]
pub struct SymmetricEigen {
    /// Eigenvalues sorted in descending order `lambda_1 >= lambda_2 >= ... >= lambda_n`.
    pub eigenvalues: Vec<f64>,
    /// Matrix whose columns are the corresponding orthonormal eigenvectors.
    pub eigenvectors: Matrix,
    /// Number of Jacobi sweeps executed.
    pub sweeps: usize,
}

impl SymmetricEigen {
    /// Computes symmetric eigendecomposition via cyclic Jacobi rotations.
    pub fn decompose(a: &Matrix, tol: f64, max_sweeps: usize) -> Result<Self> {
        if a.rows != a.cols || a.rows == 0 {
            return Err(TermstructError::DimensionMismatch {
                context: "SymmetricEigen::decompose".into(),
                expected: "non-empty square matrix".into(),
                actual: format!("{}x{}", a.rows, a.cols),
            });
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(TermstructError::InvalidInput(
                "SymmetricEigen tolerance must be positive and finite".into(),
            ));
        }
        let n = a.rows;
        let sym = a.symmetrize()?;
        let norm_scale = sym.frobenius_norm().max(1e-30);
        let mut d = sym.data;
        let mut v = Matrix::identity(n)?.data;

        if n == 1 {
            return Ok(Self {
                eigenvalues: vec![d[0]],
                eigenvectors: Matrix::from_row_major(1, 1, v)?,
                sweeps: 0,
            });
        }

        let eff_tol = tol * norm_scale;
        let mut sweeps_done = 0usize;
        let mut converged = false;

        for sweep in 0..max_sweeps {
            sweeps_done = sweep + 1;
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    max_off = max_off.max(d[p * n + q].abs());
                }
            }
            if max_off <= eff_tol {
                converged = true;
                break;
            }
            // Threshold during first 3 sweeps to skip tiny rotations
            let thresh = if sweep < 3 {
                0.2 * max_off / ((n * n) as f64)
            } else {
                0.0
            };

            for p in 0..(n - 1) {
                for q in (p + 1)..n {
                    let apq = d[p * n + q];
                    if apq.abs() <= thresh || apq == 0.0 {
                        continue;
                    }
                    let app = d[p * n + p];
                    let aqq = d[q * n + q];
                    let diff = aqq - app;
                    let t = if apq.abs() < 1e-16 * diff.abs() {
                        apq / diff
                    } else {
                        let tau = diff / (2.0 * apq);
                        let denom = tau.abs() + (1.0 + tau * tau).sqrt();
                        if tau >= 0.0 {
                            1.0 / denom
                        } else {
                            -1.0 / denom
                        }
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;
                    let rho = s / (1.0 + c);

                    d[p * n + p] = app - t * apq;
                    d[q * n + q] = aqq + t * apq;
                    d[p * n + q] = 0.0;
                    d[q * n + p] = 0.0;

                    for k in 0..n {
                        if k == p || k == q {
                            continue;
                        }
                        let akp = d[k * n + p];
                        let akq = d[k * n + q];
                        let new_akp = akp - s * (akq + rho * akp);
                        let new_akq = akq + s * (akp - rho * akq);
                        d[k * n + p] = new_akp;
                        d[p * n + k] = new_akp;
                        d[k * n + q] = new_akq;
                        d[q * n + k] = new_akq;
                    }

                    for k in 0..n {
                        let vkp = v[k * n + p];
                        let vkq = v[k * n + q];
                        v[k * n + p] = vkp - s * (vkq + rho * vkp);
                        v[k * n + q] = vkq + s * (vkp - rho * vkq);
                    }
                }
            }
        }

        if !converged {
            let mut max_off = 0.0_f64;
            for p in 0..n {
                for q in (p + 1)..n {
                    max_off = max_off.max(d[p * n + q].abs());
                }
            }
            if max_off > 10.0 * eff_tol {
                return Err(TermstructError::ConvergenceFailure {
                    algorithm: "SymmetricEigen::decompose (Jacobi)".into(),
                    iterations: sweeps_done,
                    detail: format!("residual off-diagonal {max_off:.3e} > tol {eff_tol:.3e}"),
                });
            }
        }

        // Sort eigenvalues descending and permute eigenvector columns identically
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            let ei = d[i * n + i];
            let ej = d[j * n + j];
            ej.total_cmp(&ei)
        });

        let mut eigenvalues = Vec::with_capacity(n);
        let mut sorted_v = vec![0.0; n * n];
        for (new_col, &old_col) in order.iter().enumerate() {
            eigenvalues.push(d[old_col * n + old_col]);
            for r in 0..n {
                sorted_v[r * n + new_col] = v[r * n + old_col];
            }
        }

        Ok(Self {
            eigenvalues,
            eigenvectors: Matrix::from_row_major(n, n, sorted_v)?,
            sweeps: sweeps_done,
        })
    }
}

/// Computes economy-style singular values and right singular vectors `(S, V)` of `a`
/// (`rows >= cols > 0`) by Householder QR reduction to `R` (`cols x cols`, without forming `Q`)
/// followed by one-sided Jacobi SVD on `R`. Avoids squaring the condition number as in `A^T A`.
pub(crate) fn svd_right_via_qr(
    a: &Matrix,
    tol: f64,
    max_sweeps: usize,
) -> Result<(Vec<f64>, Matrix)> {
    let m = a.rows;
    let n = a.cols;
    if n == 0 || m < n {
        return Err(TermstructError::DimensionMismatch {
            context: "linalg::svd_right_via_qr".into(),
            expected: "rows >= cols > 0".into(),
            actual: format!("{m}x{n}"),
        });
    }

    // Householder reduction to upper-triangular R (stored column-major in r_col, n x n)
    let mut col_work = vec![0.0; n * m];
    for r in 0..m {
        let row_off = r * n;
        for c in 0..n {
            col_work[c * m + r] = a.data[row_off + c];
        }
    }
    let mut v_buf = vec![0.0; m];
    for k in 0..n {
        let col_k = &col_work[k * m + k..(k + 1) * m];
        let norm_x = norm2(col_k);
        if norm_x == 0.0 {
            continue;
        }
        let sign = if col_k[0] >= 0.0 { 1.0 } else { -1.0 };
        let len = m - k;
        let v_slice = &mut v_buf[..len];
        v_slice.copy_from_slice(col_k);
        v_slice[0] += sign * norm_x;
        let v_norm_sq = dot_blocked_compensated(v_slice, v_slice);
        let beta = if v_norm_sq > 0.0 {
            2.0 / v_norm_sq
        } else {
            0.0
        };
        if beta != 0.0 {
            for j in (k + 1)..n {
                let col_j = &mut col_work[j * m + k..(j + 1) * m];
                let coeff = beta * dot_blocked_compensated(v_slice, col_j);
                if coeff != 0.0 {
                    axpy_unrolled(-coeff, v_slice, col_j);
                }
            }
        }
        col_work[k * m + k] = -sign * norm_x;
        col_work[k * m + k + 1..(k + 1) * m].fill(0.0);
    }

    let mut r_col = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..=j {
            r_col[j * n + i] = col_work[j * m + i];
        }
    }

    // One-sided Jacobi SVD on n x n matrix R: orthogonalize columns of r_col
    let mut v_col = vec![0.0; n * n];
    for j in 0..n {
        v_col[j * n + j] = 1.0;
    }
    let eff_tol = tol.clamp(1e-16, 1e-12);
    let sweeps = max_sweeps.max(30);
    for _ in 0..sweeps {
        let mut converged = true;
        for p in 0..(n - 1) {
            for q in (p + 1)..n {
                let (alpha, beta, gamma) = {
                    let cp = &r_col[p * n..(p + 1) * n];
                    let cq = &r_col[q * n..(q + 1) * n];
                    (
                        dot_unrolled(cp, cp),
                        dot_unrolled(cq, cq),
                        dot_unrolled(cp, cq),
                    )
                };
                if alpha == 0.0 || beta == 0.0 {
                    continue;
                }
                if gamma.abs() <= eff_tol * (alpha * beta).sqrt() {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let sign_z = if zeta >= 0.0 { 1.0 } else { -1.0 };
                let t = sign_z / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;

                let p_off = p * n;
                let q_off = q * n;
                for r in 0..n {
                    let ap = r_col[p_off + r];
                    let aq = r_col[q_off + r];
                    r_col[p_off + r] = c * ap - s * aq;
                    r_col[q_off + r] = s * ap + c * aq;

                    let vp = v_col[p_off + r];
                    let vq = v_col[q_off + r];
                    v_col[p_off + r] = c * vp - s * vq;
                    v_col[q_off + r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let mut sig_raw = Vec::with_capacity(n);
    for j in 0..n {
        sig_raw.push(norm2(&r_col[j * n..(j + 1) * n]));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| sig_raw[j].total_cmp(&sig_raw[i]));

    let mut sing_vals = Vec::with_capacity(n);
    let mut v_row = vec![0.0; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        sing_vals.push(sig_raw[old_col]);
        for r in 0..n {
            v_row[r * n + new_col] = v_col[old_col * n + r];
        }
    }
    Ok((sing_vals, Matrix::from_row_major(n, n, v_row)?))
}

/// Computes the exact spectral radius `max_k |lambda_k(A)|` of a general real square matrix
/// via upper Hessenberg reduction followed by the shifted Francis QR algorithm (real Schur form).
pub fn spectral_radius(a: &Matrix) -> Result<f64> {
    if a.rows != a.cols || a.rows == 0 {
        return Err(TermstructError::DimensionMismatch {
            context: "linalg::spectral_radius".into(),
            expected: "non-empty square matrix".into(),
            actual: format!("{}x{}", a.rows, a.cols),
        });
    }
    let n = a.rows;
    if n == 1 {
        return Ok(a.data[0].abs());
    }

    // 1. Reduce A to upper Hessenberg form H via Householder similarity transforms (reusable buffers)
    let mut h = a.data.clone();
    let mut v_buf = vec![0.0_f64; n];
    for k in 0..(n.saturating_sub(2)) {
        let len = n - k - 1;
        let v = &mut v_buf[..len];
        for (i, dst) in v.iter_mut().enumerate() {
            *dst = h[(k + 1 + i) * n + k];
        }
        let norm_x = norm2(v);
        if norm_x == 0.0 {
            continue;
        }
        let sign = if v[0] >= 0.0 { 1.0 } else { -1.0 };
        v[0] += sign * norm_x;
        let v_sq = dot_unrolled(v, v);
        if v_sq == 0.0 {
            continue;
        }
        let beta = 2.0 / v_sq;
        // Left multiply: H[k+1..n, k..n] -= beta v (v^T H[k+1..n, k..n])
        for j in k..n {
            let mut s = 0.0;
            for (i, &vi) in v.iter().enumerate() {
                s = fmadd(vi, h[(k + 1 + i) * n + j], s);
            }
            let c = beta * s;
            for (i, &vi) in v.iter().enumerate() {
                h[(k + 1 + i) * n + j] = fmadd(-c, vi, h[(k + 1 + i) * n + j]);
            }
        }
        // Right multiply: H[0..n, k+1..n] -= beta (H[0..n, k+1..n] v) v^T
        for i in 0..n {
            let row_off = i * n + k + 1;
            let c = beta * dot_unrolled(&h[row_off..row_off + len], v);
            if c != 0.0 {
                axpy_unrolled(-c, v, &mut h[row_off..row_off + len]);
            }
        }
        for i in (k + 2)..n {
            h[i * n + k] = 0.0;
        }
    }

    // 2. Francis double-shift QR iteration to quasi-upper-triangular real Schur form
    let eps = f64::EPSILON;
    let mut norm_h = 0.0_f64;
    for i in 0..n {
        for j in i.saturating_sub(1)..n {
            norm_h += h[i * n + j].abs();
        }
    }
    if norm_h == 0.0 {
        return Ok(0.0);
    }

    let mut max_mod = 0.0_f64;
    let mut hi = n - 1;
    let mut iter = 0usize;
    let max_iter = 60 * n;

    while hi > 0 {
        // Find smallest active submatrix [lo..=hi]
        let mut lo = hi;
        while lo > 0 {
            let s = h[(lo - 1) * n + (lo - 1)].abs() + h[lo * n + lo].abs();
            let scale = if s == 0.0 { norm_h } else { s };
            if h[lo * n + (lo - 1)].abs() <= eps * scale {
                h[lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo -= 1;
        }

        if lo == hi {
            // 1x1 real eigenvalue
            max_mod = max_mod.max(h[hi * n + hi].abs());
            if hi == 0 {
                break;
            }
            hi -= 1;
            iter = 0;
            continue;
        }

        if lo + 1 == hi {
            // 2x2 block: either two real or conjugate complex eigenvalues
            let a11 = h[lo * n + lo];
            let a12 = h[lo * n + hi];
            let a21 = h[hi * n + lo];
            let a22 = h[hi * n + hi];
            let tr = 0.5 * (a11 + a22);
            let disc = 0.25 * (a11 - a22) * (a11 - a22) + a12 * a21;
            if disc >= 0.0 {
                let sd = disc.sqrt();
                max_mod = max_mod.max((tr + sd).abs()).max((tr - sd).abs());
            } else {
                let r_mod = (tr * tr - disc).sqrt();
                max_mod = max_mod.max(r_mod);
            }
            if lo == 0 {
                return Ok(max_mod);
            }
            hi = lo - 1;
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > max_iter {
            return Err(TermstructError::ConvergenceFailure {
                algorithm: "linalg::spectral_radius (Francis QR)".into(),
                iterations: iter,
                detail: "failed to deflate Hessenberg submatrix".into(),
            });
        }

        // Compute Wilkinson double shift (or exceptional ad-hoc shift every 10 iters)
        let (s_tr, t_det) = if iter.is_multiple_of(10) {
            let ex = h[hi * n + (hi - 1)].abs() + h[(hi - 1) * n + (hi - 2)].abs();
            (1.5 * ex, ex * ex)
        } else {
            let a11 = h[(hi - 1) * n + (hi - 1)];
            let a12 = h[(hi - 1) * n + hi];
            let a21 = h[hi * n + (hi - 1)];
            let a22 = h[hi * n + hi];
            (a11 + a22, a11 * a22 - a12 * a21)
        };

        // First column of M = H^2 - s H + t I at index lo
        let h00 = h[lo * n + lo];
        let h01 = h[lo * n + (lo + 1)];
        let h10 = h[(lo + 1) * n + lo];
        let h11 = h[(lo + 1) * n + (lo + 1)];
        let h21 = h[(lo + 2) * n + (lo + 1)];

        let mut p = h00 * h00 + h01 * h10 - s_tr * h00 + t_det;
        let mut q = h10 * (h00 + h11 - s_tr);
        let mut r = h10 * h21;

        // Bulge chasing down [lo..=hi] using stack array (zero inner-loop heap allocations)
        for k in lo..=(hi - 1) {
            let is_last = k == hi - 1;
            let v_len = if is_last { 2 } else { 3 };
            let mut v_arr = [p, q, if is_last { 0.0 } else { r }];
            let v = &mut v_arr[..v_len];
            let v_scale = norm_inf(v);
            if v_scale == 0.0 {
                break;
            }
            let inv_scale = 1.0 / v_scale;
            for elem in v.iter_mut() {
                *elem *= inv_scale;
            }
            let nv = norm2(v);
            let sign = if v[0] >= 0.0 { 1.0 } else { -1.0 };
            v[0] += sign * nv;
            let vsq = dot_unrolled(v, v);
            if vsq > 0.0 {
                let beta = 2.0 / vsq;
                let col_start = if k > lo { k - 1 } else { lo };
                // Left multiply rows k..k+v_len
                for j in col_start..=hi {
                    let mut acc = 0.0;
                    for (i, &vi) in v.iter().enumerate() {
                        acc = fmadd(vi, h[(k + i) * n + j], acc);
                    }
                    let c = beta * acc;
                    for (i, &vi) in v.iter().enumerate() {
                        h[(k + i) * n + j] = fmadd(-c, vi, h[(k + i) * n + j]);
                    }
                }
                // Right multiply cols k..k+v_len
                let row_end = (k + 3).min(hi);
                for i in lo..=row_end {
                    let mut acc = 0.0;
                    for (j, &vj) in v.iter().enumerate() {
                        acc = fmadd(h[i * n + (k + j)], vj, acc);
                    }
                    let c = beta * acc;
                    for (j, &vj) in v.iter().enumerate() {
                        h[i * n + (k + j)] = fmadd(-c, vj, h[i * n + (k + j)]);
                    }
                }
            }
            if k + 1 < hi {
                p = h[(k + 1) * n + k];
                q = h[(k + 2) * n + k];
                r = if k + 3 <= hi { h[(k + 3) * n + k] } else { 0.0 };
            }
        }
    }

    if hi == 0 {
        max_mod = max_mod.max(h[0].abs());
    }
    Ok(max_mod)
}

/// Kahan–Babuška–Neumaier compensated floating-point accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct KahanSum {
    sum: f64,
    comp: f64,
}

impl KahanSum {
    /// Creates an accumulator initialized to `0.0`.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a single `f64` value using Neumaier's improved Kahan compensation.
    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    /// Returns the compensated sum.
    #[inline]
    pub fn value(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Welford single-pass online mean and variance accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WelfordStats {
    count: u64,
    mean: f64,
    m2: f64,
}

impl WelfordStats {
    /// Creates an empty Welford accumulator.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Incorporates a new finite observation.
    #[inline]
    pub fn update(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Number of observations ingested.
    #[inline]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Sample mean (`0.0` if empty).
    #[inline]
    pub fn mean(&self) -> f64 {
        self.mean
    }

    /// Population variance (`M2 / n`), or `None` if `count == 0`.
    #[inline]
    pub fn variance_mle(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }

    /// Unbiased sample variance (`M2 / (n - 1)`), or `None` if `count < 2`.
    #[inline]
    pub fn variance_unbiased(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }
}

/// Numerically stable `log(sum_i exp(x_i))` using max-shift log-sum-exp.
pub fn log_sum_exp(xs: &[f64]) -> Result<f64> {
    if xs.is_empty() {
        return Err(TermstructError::InvalidInput(
            "log_sum_exp requires a non-empty slice".into(),
        ));
    }
    let mut max_val = f64::NEG_INFINITY;
    for &x in xs {
        if x.is_nan() {
            return Err(TermstructError::NumericalInstability(
                "NaN encountered in log_sum_exp".into(),
            ));
        }
        if x > max_val {
            max_val = x;
        }
    }
    if max_val.is_infinite() {
        return Ok(max_val);
    }
    let mut acc = KahanSum::new();
    for &x in xs {
        acc.add((x - max_val).exp());
    }
    Ok(max_val + acc.value().ln())
}

// ============================================================================
// Natural Cubic Spline Interpolation (for coarse-maturity yield curves)
// ============================================================================

/// Precomputed natural cubic spline over strictly increasing knots `x_0 < ... < x_{m-1}`.
#[derive(Debug, Clone, PartialEq)]
pub struct NaturalCubicSpline {
    xs: Vec<f64>,
    ys: Vec<f64>,
    /// Second derivatives `M_i = S''(x_i)` at each knot (with `M_0 = M_{m-1} = 0`).
    m2: Vec<f64>,
}

impl NaturalCubicSpline {
    /// Builds a natural cubic spline from strictly increasing knots `xs` and values `ys`.
    pub fn build(xs: &[f64], ys: &[f64]) -> Result<Self> {
        let n = xs.len();
        if n < 2 || n != ys.len() {
            return Err(TermstructError::InvalidInput(
                "NaturalCubicSpline requires at least 2 matching (x, y) knots".into(),
            ));
        }
        for i in 0..n {
            if !xs[i].is_finite() || !ys[i].is_finite() {
                return Err(TermstructError::InvalidInput(
                    "NaturalCubicSpline knots and values must be finite".into(),
                ));
            }
            if i > 0 && xs[i] <= xs[i - 1] {
                return Err(TermstructError::InvalidMaturity(
                    "NaturalCubicSpline knots must be strictly increasing".into(),
                ));
            }
        }
        if n == 2 {
            return Ok(Self {
                xs: xs.to_vec(),
                ys: ys.to_vec(),
                m2: vec![0.0, 0.0],
            });
        }

        // Solve tridiagonal system for interior second derivatives M_1..M_{n-2}
        let k = n - 2;
        let mut diag = vec![0.0; k];
        let mut lower = vec![0.0; k];
        let mut upper = vec![0.0; k];
        let mut rhs = vec![0.0; k];

        for i in 0..k {
            let h_prev = xs[i + 1] - xs[i];
            let h_next = xs[i + 2] - xs[i + 1];
            lower[i] = h_prev;
            diag[i] = 2.0 * (h_prev + h_next);
            upper[i] = h_next;
            rhs[i] = 6.0 * ((ys[i + 2] - ys[i + 1]) / h_next - (ys[i + 1] - ys[i]) / h_prev);
        }

        // Thomas algorithm (diagonally dominant, zero pivoting needed)
        for i in 1..k {
            let w = lower[i] / diag[i - 1];
            diag[i] -= w * upper[i - 1];
            rhs[i] -= w * rhs[i - 1];
        }
        let mut interior = vec![0.0; k];
        interior[k - 1] = rhs[k - 1] / diag[k - 1];
        for i in (0..(k - 1)).rev() {
            interior[i] = (rhs[i] - upper[i] * interior[i + 1]) / diag[i];
        }

        let mut m2 = vec![0.0; n];
        m2[1..(n - 1)].copy_from_slice(&interior);

        Ok(Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            m2,
        })
    }

    /// Evaluates the natural cubic spline at `x`, using linear natural-boundary extrapolation
    /// if `x` lies outside `[xs[0], xs[n-1]]`.
    pub fn eval(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            let h = self.xs[1] - self.xs[0];
            let slope = (self.ys[1] - self.ys[0]) / h - (h / 6.0) * self.m2[1];
            return self.ys[0] + slope * (x - self.xs[0]);
        }
        if x >= self.xs[n - 1] {
            let h = self.xs[n - 1] - self.xs[n - 2];
            let slope = (self.ys[n - 1] - self.ys[n - 2]) / h + (h / 6.0) * self.m2[n - 2];
            return self.ys[n - 1] + slope * (x - self.xs[n - 1]);
        }
        // Binary search for interval [xs[i], xs[i+1]]
        let idx = match self.xs.binary_search_by(|v| v.total_cmp(&x)) {
            Ok(exact) => return self.ys[exact],
            Err(ins) => ins - 1,
        };
        let h = self.xs[idx + 1] - self.xs[idx];
        let a = (self.xs[idx + 1] - x) / h;
        let b = (x - self.xs[idx]) / h;
        a * self.ys[idx]
            + b * self.ys[idx + 1]
            + ((a * a * a - a) * self.m2[idx] + (b * b * b - b) * self.m2[idx + 1]) * (h * h) / 6.0
    }
}

/// Precomputed query plan for [`NaturalCubicSplineBatch`].
#[derive(Debug, Clone, Copy)]
enum SplineQuery {
    Left {
        dx: f64,
        h: f64,
    },
    Right {
        dx: f64,
        h: f64,
    },
    Exact {
        idx: usize,
    },
    Interior {
        idx: usize,
        a: f64,
        b: f64,
        ca: f64,
        cb: f64,
    },
}

/// Fixed-knot batched natural cubic spline evaluator: factorizes the tridiagonal system
/// and resolves query intervals ONCE, then evaluates any number of rows with zero
/// per-row heap allocations.
pub(crate) struct NaturalCubicSplineBatch {
    n: usize,
    h: Vec<f64>,
    w_lu: Vec<f64>,
    eff_diag: Vec<f64>,
    upper: Vec<f64>,
    rhs_buf: Vec<f64>,
    m2_buf: Vec<f64>,
    queries: Vec<SplineQuery>,
}

impl NaturalCubicSplineBatch {
    /// Builds a batched spline evaluator for strictly increasing knots `xs` and query points `qs`.
    pub(crate) fn build(xs: &[f64], qs: &[f64]) -> Result<Self> {
        let n = xs.len();
        if n < 2 {
            return Err(TermstructError::InvalidInput(
                "NaturalCubicSplineBatch requires at least 2 knots".into(),
            ));
        }
        for i in 0..n {
            if !xs[i].is_finite() {
                return Err(TermstructError::InvalidInput(
                    "NaturalCubicSplineBatch knots must be finite".into(),
                ));
            }
            if i > 0 && xs[i] <= xs[i - 1] {
                return Err(TermstructError::InvalidMaturity(
                    "NaturalCubicSplineBatch knots must be strictly increasing".into(),
                ));
            }
        }
        let h: Vec<f64> = (0..(n - 1)).map(|i| xs[i + 1] - xs[i]).collect();
        let k = n.saturating_sub(2);
        let mut w_lu = vec![0.0; k];
        let mut eff_diag = vec![0.0; k];
        let mut upper = vec![0.0; k];
        if k > 0 {
            for i in 0..k {
                eff_diag[i] = 2.0 * (h[i] + h[i + 1]);
                upper[i] = h[i + 1];
            }
            for i in 1..k {
                let w = h[i] / eff_diag[i - 1];
                w_lu[i] = w;
                eff_diag[i] -= w * upper[i - 1];
            }
        }
        let mut queries = Vec::with_capacity(qs.len());
        for &x in qs {
            let q = if x <= xs[0] {
                SplineQuery::Left {
                    dx: x - xs[0],
                    h: h[0],
                }
            } else if x >= xs[n - 1] {
                SplineQuery::Right {
                    dx: x - xs[n - 1],
                    h: h[n - 2],
                }
            } else {
                match xs.binary_search_by(|v| v.total_cmp(&x)) {
                    Ok(exact) => SplineQuery::Exact { idx: exact },
                    Err(ins) => {
                        let idx = ins - 1;
                        let hi = h[idx];
                        let a = (xs[idx + 1] - x) / hi;
                        let b = (x - xs[idx]) / hi;
                        let scale = (hi * hi) / 6.0;
                        SplineQuery::Interior {
                            idx,
                            a,
                            b,
                            ca: (a * a * a - a) * scale,
                            cb: (b * b * b - b) * scale,
                        }
                    }
                }
            };
            queries.push(q);
        }
        Ok(Self {
            n,
            h,
            w_lu,
            eff_diag,
            upper,
            rhs_buf: vec![0.0; k],
            m2_buf: vec![0.0; n],
            queries,
        })
    }

    /// Evaluates all precomputed queries on row `ys` (`len == n`) into `out` (`len == queries.len()`).
    #[inline]
    pub(crate) fn eval_row_into(&mut self, ys: &[f64], out: &mut [f64]) {
        let n = self.n;
        let k = n.saturating_sub(2);
        if k > 0 {
            for i in 0..k {
                self.rhs_buf[i] = 6.0
                    * ((ys[i + 2] - ys[i + 1]) / self.h[i + 1] - (ys[i + 1] - ys[i]) / self.h[i]);
            }
            for i in 1..k {
                self.rhs_buf[i] -= self.w_lu[i] * self.rhs_buf[i - 1];
            }
            self.m2_buf[0] = 0.0;
            self.m2_buf[n - 1] = 0.0;
            self.m2_buf[n - 2] = self.rhs_buf[k - 1] / self.eff_diag[k - 1];
            for i in (0..(k - 1)).rev() {
                self.m2_buf[i + 1] =
                    (self.rhs_buf[i] - self.upper[i] * self.m2_buf[i + 2]) / self.eff_diag[i];
            }
        }
        for (dst, &q) in out.iter_mut().zip(self.queries.iter()) {
            *dst = match q {
                SplineQuery::Left { dx, h } => {
                    let slope = (ys[1] - ys[0]) / h - (h / 6.0) * self.m2_buf[1];
                    ys[0] + slope * dx
                }
                SplineQuery::Right { dx, h } => {
                    let slope = (ys[n - 1] - ys[n - 2]) / h + (h / 6.0) * self.m2_buf[n - 2];
                    ys[n - 1] + slope * dx
                }
                SplineQuery::Exact { idx } => ys[idx],
                SplineQuery::Interior { idx, a, b, ca, cb } => {
                    a * ys[idx]
                        + b * ys[idx + 1]
                        + (ca * self.m2_buf[idx] + cb * self.m2_buf[idx + 1])
                }
            };
        }
    }
}

// ============================================================================
// Special Functions & Statistical Distributions (1e-12+ IEEE-754 accuracy)
// ============================================================================

/// Log-Gamma function `ln Gamma(x)` for `x > 0` using Lanczos approximation (`g = 7, n = 9`).
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "ln_gamma requires x > 0, got {x}"
        )));
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut sum = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        sum += c / (z + i as f64);
    }
    let t = z + 7.5;
    Ok(0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + sum.ln())
}

/// Regularized lower incomplete gamma `P(a, x) = gamma(a, x) / Gamma(a)` for `a > 0, x >= 0`.
pub fn regularized_gamma_p(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "regularized_gamma_p requires a > 0 and x >= 0, got a={a}, x={x}"
        )));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        gamma_series(a, x)
    } else {
        Ok((1.0 - gamma_cf(a, x)?).clamp(0.0, 1.0))
    }
}

/// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)` for `a > 0, x >= 0`.
pub fn regularized_gamma_q(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "regularized_gamma_q requires a > 0 and x >= 0, got a={a}, x={x}"
        )));
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        Ok((1.0 - gamma_series(a, x)?).clamp(0.0, 1.0))
    } else {
        gamma_cf(a, x)
    }
}

fn gamma_series(a: f64, x: f64) -> Result<f64> {
    let gln = ln_gamma(a)?;
    let mut ap = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..5000 {
        ap += 1.0;
        term *= x / ap;
        sum += term;
        if term.abs() <= sum.abs() * 1e-15 {
            let log_val = -x + a * x.ln() - gln + sum.ln();
            return Ok(log_val.exp().clamp(0.0, 1.0));
        }
    }
    Err(TermstructError::ConvergenceFailure {
        algorithm: "gamma_series".into(),
        iterations: 5000,
        detail: format!("failed to converge for a={a}, x={x}"),
    })
}

fn gamma_cf(a: f64, x: f64) -> Result<f64> {
    let gln = ln_gamma(a)?;
    let tiny = 1e-300_f64;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / tiny;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=5000 {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < tiny {
            d = tiny;
        }
        c = b + an / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            let log_val = -x + a * x.ln() - gln + h.ln();
            return Ok(log_val.exp().clamp(0.0, 1.0));
        }
    }
    Err(TermstructError::ConvergenceFailure {
        algorithm: "gamma_cf".into(),
        iterations: 5000,
        detail: format!("failed to converge for a={a}, x={x}"),
    })
}

/// Chi-square cumulative distribution function `P(Chi^2_df <= x)`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 || !x.is_finite() {
        return Err(TermstructError::InvalidInput(format!(
            "chi2_cdf requires finite x and df > 0, got x={x}, df={df}"
        )));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_gamma_p(0.5 * df, 0.5 * x)
}

/// Chi-square upper-tail survival function (p-value) `P(Chi^2_df >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !df.is_finite() || df <= 0.0 || !x.is_finite() {
        return Err(TermstructError::InvalidInput(format!(
            "chi2_sf requires finite x and df > 0, got x={x}, df={df}"
        )));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_gamma_q(0.5 * df, 0.5 * x)
}

/// Standard normal CDF `Phi(x)` accurate to `< 1e-15` across all finite `x`.
pub fn normal_cdf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= -38.0 {
        return 0.0;
    }
    if x >= 38.0 {
        return 1.0;
    }
    0.5 * erfc_accurate(-x * FRAC_1_SQRT_2)
}

/// Standard normal upper-tail survival function `1 - Phi(x) = Phi(-x)`.
pub fn normal_sf(x: f64) -> f64 {
    normal_cdf(-x)
}

/// Complementary error function `erfc(x)` using exact incomplete gamma `Q(1/2, x^2)`.
fn erfc_accurate(x: f64) -> f64 {
    if x == 0.0 {
        return 1.0;
    }
    let ax = x.abs();
    let q = regularized_gamma_q(0.5, ax * ax).map_or(0.0, |v| v);
    if x > 0.0 {
        q
    } else {
        2.0 - q
    }
}

/// Inverse standard normal CDF `Phi^{-1}(p)` for `0 < p < 1` (Acklam rational approx + Halley).
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(TermstructError::InvalidInput(format!(
            "normal_inv_cdf requires 0 < p < 1, got {p}"
        )));
    }
    // Acklam's rational approximation
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps to reach full IEEE-754 f64 precision
    let inv_sqrt_2pi = 1.0 / (2.0 * PI).sqrt();
    for _ in 0..2 {
        let e = normal_cdf(x) - p;
        let pdf = inv_sqrt_2pi * (-0.5 * x * x).exp();
        if pdf == 0.0 {
            break;
        }
        let u = e / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    Ok(x)
}

/// Regularized incomplete beta function `I_x(a, b)` for `0 <= x <= 1, a > 0, b > 0`.
pub fn regularized_beta_i(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite()
        || !(0.0..=1.0).contains(&x)
        || !a.is_finite()
        || a <= 0.0
        || !b.is_finite()
        || b <= 0.0
    {
        return Err(TermstructError::InvalidInput(format!(
            "regularized_beta_i invalid inputs x={x}, a={a}, b={b}"
        )));
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * beta_cf(x, a, b)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * beta_cf(1.0 - x, b, a)? / b).clamp(0.0, 1.0))
    }
}

fn beta_cf(x: f64, a: f64, b: f64) -> Result<f64> {
    let tiny = 1e-300_f64;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..=300 {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa2 = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa2 * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa2 / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= 1e-15 {
            return Ok(h);
        }
    }
    Err(TermstructError::ConvergenceFailure {
        algorithm: "beta_cf".into(),
        iterations: 300,
        detail: format!("failed to converge for x={x}, a={a}, b={b}"),
    })
}

/// Log-Beta function `ln B(a, b) = ln Gamma(a) + ln Gamma(b) - ln Gamma(a + b)`.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Student's t cumulative distribution function `P(T_df <= t)`.
pub fn student_t_cdf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "student_t_cdf invalid inputs t={t}, df={df}"
        )));
    }
    let x = df / (df + t * t);
    let ib = regularized_beta_i(x, 0.5 * df, 0.5)?;
    if t >= 0.0 {
        Ok(1.0 - 0.5 * ib)
    } else {
        Ok(0.5 * ib)
    }
}

/// Student's t upper-tail survival function `P(T_df >= t)`.
pub fn student_t_sf(t: f64, df: f64) -> Result<f64> {
    if !t.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "student_t_sf invalid inputs t={t}, df={df}"
        )));
    }
    let x = df / (df + t * t);
    let ib = regularized_beta_i(x, 0.5 * df, 0.5)?;
    if t >= 0.0 {
        Ok(0.5 * ib)
    } else {
        Ok(1.0 - 0.5 * ib)
    }
}

/// Inverse Student's t CDF `F_T^{-1}(p; df)` for `0 < p < 1, df > 0`.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "student_t_inv_cdf requires 0 < p < 1 and df > 0, got p={p}, df={df}"
        )));
    }
    if (p - 0.5).abs() <= 1e-16 {
        return Ok(0.0);
    }
    //Exact closed forms for df = 1 (Cauchy) and df = 2
    if (df - 1.0).abs() <= 1e-15 {
        return Ok((PI * (p - 0.5)).tan());
    }
    if (df - 2.0).abs() <= 1e-15 {
        return Ok((2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt());
    }

    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let q_tail = p.min(1.0 - p); // upper tail probability in (0, 0.5)
                                 // Invert regularized_beta_i(u, 0.5 * df, 0.5) = 2 * q_tail for u = df / (df + t^2)
    let target_beta = (2.0 * q_tail).clamp(1e-300, 1.0 - 1e-16);
    let u = inv_regularized_beta_i(target_beta, 0.5 * df, 0.5)?;
    let t_abs = (df * (1.0 - u) / u.max(1e-300)).max(0.0).sqrt();
    let mut x = sign * t_abs;

    // Two Halley polish steps directly against student_t_cdf / student_t_sf
    let ln_c = ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * PI).ln();
    for _ in 0..3 {
        let err = if x >= 0.0 {
            (1.0 - p) - student_t_sf(x, df)?
        } else {
            student_t_cdf(x, df)? - p
        };
        // Note: if x >= 0, CDF(x) - p = (1 - SF(x)) - p = (1 - p) - SF(x)
        let pdf = (ln_c - 0.5 * (df + 1.0) * (1.0 + x * x / df).ln()).exp();
        if pdf <= 1e-300 {
            break;
        }
        let step = err / pdf;
        let dln_pdf = -(df + 1.0) * x / (df + x * x);
        let denom = 1.0 + 0.5 * step * dln_pdf;
        let dx = if denom.abs() > 0.1 {
            step / denom
        } else {
            step
        };
        x -= dx;
        if dx.abs() <= 1e-15 * x.abs().max(1.0) {
            break;
        }
    }
    Ok(x)
}

/// Inverse Regularized Incomplete Beta `I_x^{-1}(p; a, b)` for `0 < p < 1, a > 0, b > 0`
/// using bracketed Halley/Newton iteration accurate to `< 1e-13`.
pub fn inv_regularized_beta_i(p: f64, a: f64, b: f64) -> Result<f64> {
    if !p.is_finite()
        || p <= 0.0
        || p >= 1.0
        || !a.is_finite()
        || a <= 0.0
        || !b.is_finite()
        || b <= 0.0
    {
        return Err(TermstructError::InvalidInput(format!(
            "inv_regularized_beta_i requires 0 < p < 1, a > 0, b > 0 (got p={p}, a={a}, b={b})"
        )));
    }
    let lnb = ln_beta(a, b)?;

    // Initial approximation (Cran, Martin & Thomas AS 109 / power-law tail asymptotic)
    let mut x = if a >= 1.0 && b >= 1.0 {
        let pp = if p < 0.5 { p } else { 1.0 - p };
        let t = (-2.0 * pp.ln()).sqrt();
        let mut s = t - (2.30753 + 0.27061 * t) / (1.0 + (0.99229 + 0.04481 * t) * t);
        if p < 0.5 {
            s = -s;
        }
        let al = (s * s - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = (s * (al + h).sqrt() / h)
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnb_r = (b / (a + b)).ln();
        let t = (a * lna).exp() / a;
        let u = (b * lnb_r).exp() / b;
        let w = t + u;
        if p < t / w {
            (a * w * p).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    };
    x = x.clamp(1e-15, 1.0 - 1e-15);

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..64 {
        let fx = regularized_beta_i(x, a, b)? - p;
        if fx.abs() <= 1e-15 {
            break;
        }
        if fx < 0.0 {
            lo = lo.max(x);
        } else {
            hi = hi.min(x);
        }
        let log_pdf = (a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - lnb;
        let pdf = log_pdf.exp();
        let mut x_next = if pdf > 1e-300 && pdf.is_finite() {
            let u = fx / pdf;
            let dln = (a - 1.0) / x - (b - 1.0) / (1.0 - x);
            let denom = 1.0 + 0.5 * u * dln;
            let step = if denom.abs() > 0.2 { u / denom } else { u };
            x - step
        } else {
            0.5 * (lo + hi)
        };
        if !(x_next > lo && x_next < hi) {
            x_next = 0.5 * (lo + hi);
        }
        let dx = (x_next - x).abs();
        x = x_next;
        if dx <= 1e-15 * x.max(1e-12) {
            break;
        }
    }
    Ok(x)
}

/// Inverse chi-square CDF `F_{Chi^2}^{-1}(p; df)` for `0 < p < 1, df > 0`.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "chi2_inv_cdf requires 0 < p < 1 and df > 0, got p={p}, df={df}"
        )));
    }
    let a = 0.5 * df;
    let gln = ln_gamma(a)?;

    // Wilson-Hilferty initial guess (with overflow-free small-p power-law fallback)
    let mut y = if df > 2.0 || p > 1e-3 {
        let z = normal_inv_cdf(p)?;
        let wh = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
        if wh > 0.05 {
            0.5 * df * wh * wh * wh
        } else {
            (((p * a).ln() + gln) / a).exp()
        }
    } else {
        (((p * a).ln() + gln) / a).exp()
    };
    if !y.is_finite() || y <= 0.0 {
        y = a.max(1e-6);
    }

    // Establish guaranteed bracket [lo, hi] for regularized_gamma_p(a, y) = p
    let mut lo = 0.0_f64;
    let mut hi = (y * 2.0).max(a + 10.0);
    while regularized_gamma_p(a, hi)? < p {
        lo = hi;
        hi *= 2.0;
        if hi > 1e12 {
            break;
        }
    }
    y = y.clamp(1e-300, hi);

    for _ in 0..64 {
        let err = if p <= 0.5 {
            regularized_gamma_p(a, y)? - p
        } else {
            (1.0 - p) - regularized_gamma_q(a, y)?
        };
        if err.abs() <= 1e-15 {
            break;
        }
        if err < 0.0 {
            lo = lo.max(y);
        } else {
            hi = hi.min(y);
        }
        let pdf = (-y + (a - 1.0) * y.ln() - gln).exp();
        let mut y_next = if pdf > 1e-300 && pdf.is_finite() {
            let u = err / pdf;
            let dln = (a - 1.0) / y - 1.0;
            let denom = 1.0 + 0.5 * u * dln;
            let step = if denom.abs() > 0.2 { u / denom } else { u };
            y - step
        } else {
            0.5 * (lo + hi)
        };
        if !(y_next > lo && y_next < hi) {
            y_next = if lo > 0.0 {
                0.5 * (lo + hi)
            } else {
                0.5 * y.min(hi)
            };
        }
        let dy = (y_next - y).abs();
        y = y_next;
        if dy <= 1e-15 * y.max(1e-12) {
            break;
        }
    }
    Ok(2.0 * y)
}

/// Fisher-Snedecor F cumulative distribution function `P(F_{d1, d2} <= x)`.
pub fn f_cdf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    if !x.is_finite() || !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "f_cdf invalid inputs x={x}, d1={d1}, d2={d2}"
        )));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let z = (d1 * x) / (d1 * x + d2);
    regularized_beta_i(z, 0.5 * d1, 0.5 * d2)
}

/// Fisher-Snedecor F upper-tail survival function `P(F_{d1, d2} >= x)`.
pub fn f_sf(x: f64, d1: f64, d2: f64) -> Result<f64> {
    if !x.is_finite() || !d1.is_finite() || d1 <= 0.0 || !d2.is_finite() || d2 <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "f_sf invalid inputs x={x}, d1={d1}, d2={d2}"
        )));
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    let z = d2 / (d1 * x + d2);
    regularized_beta_i(z, 0.5 * d2, 0.5 * d1)
}

/// Inverse Fisher-Snedecor F CDF `F_{d1, d2}^{-1}(p)` for `0 < p < 1, d1 > 0, d2 > 0`.
pub fn f_inv_cdf(p: f64, d1: f64, d2: f64) -> Result<f64> {
    if !p.is_finite()
        || p <= 0.0
        || p >= 1.0
        || !d1.is_finite()
        || d1 <= 0.0
        || !d2.is_finite()
        || d2 <= 0.0
    {
        return Err(TermstructError::InvalidInput(format!(
            "f_inv_cdf requires 0 < p < 1, d1 > 0, d2 > 0 (got p={p}, d1={d1}, d2={d2})"
        )));
    }
    let u = inv_regularized_beta_i(p, 0.5 * d1, 0.5 * d2)?;
    Ok((d2 * u) / (d1 * (1.0 - u).max(1e-300)))
}

/// Standard bivariate normal CDF `P(X <= x, Y <= y)` with correlation `rho in [-1, 1]`
/// using Genz (2004) 20-point Gauss–Legendre quadrature accurate to `< 1e-14`.
pub fn bivariate_normal_cdf(x: f64, y: f64, rho: f64) -> Result<f64> {
    if !x.is_finite() || !y.is_finite() || !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
        return Err(TermstructError::InvalidInput(format!(
            "bivariate_normal_cdf requires finite (x, y) and rho in [-1, 1], got ({x}, {y}, {rho})"
        )));
    }
    if rho == 0.0 {
        return Ok(normal_cdf(x) * normal_cdf(y));
    }
    if rho == 1.0 {
        return Ok(normal_cdf(x.min(y)));
    }
    if rho == -1.0 {
        return Ok((normal_cdf(x) - normal_cdf(-y)).max(0.0));
    }

    // 10 positive abscissas and weights of the 20-point symmetric Gauss-Legendre rule on [-1, 1]
    const GL_X: [f64; 10] = [
        0.076_526_521_133_497_34,
        0.227_785_851_141_645_08,
        0.373_706_088_715_419_55,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_094_9,
    ];
    const GL_W: [f64; 10] = [
        0.152_753_387_130_725_85,
        0.149_172_986_472_603_74,
        0.142_096_109_318_382_05,
        0.131_688_638_449_176_63,
        0.118_194_531_961_518_42,
        0.101_930_119_817_240_44,
        0.083_276_741_576_704_75,
        0.062_672_048_334_109_07,
        0.040_601_429_800_386_94,
        0.017_614_007_139_152_118,
    ];

    let hk = x * y;
    let hs = 0.5 * (x * x + y * y);

    let bvn = if rho.abs() < 0.925 {
        let asr = rho.asin();
        let mut acc = KahanSum::new();
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            for sign in [-1.0_f64, 1.0_f64] {
                let sn = (0.5 * asr * (1.0 + sign * xi)).sin();
                acc.add(wi * ((sn * hk - hs) / (1.0 - sn * sn)).exp());
            }
        }
        normal_cdf(x) * normal_cdf(y) + (0.5 * asr / (2.0 * PI)) * acc.value()
    } else {
        let (y_adj, hk_adj) = if rho < 0.0 { (-y, -hk) } else { (y, hk) };
        let ass = (1.0 - rho) * (1.0 + rho);
        let a = ass.max(0.0).sqrt();
        let bs = (x - y_adj) * (x - y_adj);
        let c = (4.0 - hk_adj) / 8.0;
        let d = (12.0 - hk_adj) / 16.0;
        let asr = -0.5 * (bs / ass + hk_adj);
        let mut bvn_tail = if asr > -100.0 {
            a * asr.exp()
                * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0 + c * d * ass * ass / 5.0)
        } else {
            0.0
        };
        if -hk_adj < 100.0 {
            let b = bs.sqrt();
            bvn_tail -= (-0.5 * hk_adj).exp()
                * (2.0 * PI).sqrt()
                * normal_cdf(-b / a)
                * b
                * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
        }
        let half_a = 0.5 * a;
        let mut acc = KahanSum::new();
        for (&xi, &wi) in GL_X.iter().zip(GL_W.iter()) {
            for sign in [-1.0_f64, 1.0_f64] {
                let xs_val = half_a * (1.0 + sign * xi);
                let xs2 = xs_val * xs_val;
                let rs = (1.0 - xs2).sqrt();
                let asr_i = -0.5 * (bs / xs2 + hk_adj);
                if asr_i > -100.0 {
                    let sp = 1.0 + c * xs2 * (1.0 + d * xs2);
                    let ep = (-0.5 * hk_adj * (1.0 - rs) / (1.0 + rs)).exp() / rs;
                    acc.add(half_a * wi * asr_i.exp() * (ep - sp));
                }
            }
        }
        let total = -(bvn_tail + acc.value()) / (2.0 * PI);
        if rho > 0.0 {
            total + normal_cdf(x.min(y_adj))
        } else {
            (-total + (normal_cdf(x) - normal_cdf(y_adj)).max(0.0)).max(0.0)
        }
    };

    Ok(bvn.clamp(0.0, 1.0))
}

/// Logarithm of the exponentially scaled modified Bessel function of the first kind
/// `ln(e^{-z} I_nu(z)) = ln I_nu(z) - z` for `nu > -1, z > 0`.
///
/// Overflow-free and cancellation-free across the entire `(nu, z)` half-plane:
/// - Hankel asymptotic series for `z > max(40, 2*nu^2 + 30)`
/// - Olver's uniform asymptotic expansion (DLMF 10.41.3) for `nu >= 50`
/// - Peak-shifted log-sum-exp power series for moderate `(nu, z)`
pub fn ln_bessel_i_scaled(nu: f64, z: f64) -> Result<f64> {
    if !nu.is_finite() || nu <= -1.0 || !z.is_finite() || z <= 0.0 {
        return Err(TermstructError::InvalidInput(format!(
            "ln_bessel_i_scaled requires nu > -1 and z > 0, got nu={nu}, z={z}"
        )));
    }

    // Regime 1: Hankel asymptotic expansion when z >> nu^2
    let mu = 4.0 * nu * nu;
    if z > 40.0 && z > 2.0 * nu * nu + 30.0 {
        let mut sum = 1.0_f64;
        let mut term = 1.0_f64;
        let eight_z = 8.0 * z;
        for k in 1..=40 {
            let odd = 2.0 * (k as f64) - 1.0;
            let next_term = -term * (mu - odd * odd) / ((k as f64) * eight_z);
            if next_term.abs() > term.abs() && k > 2 {
                break;
            }
            term = next_term;
            sum += term;
            if term.abs() <= sum.abs() * 1e-15 {
                break;
            }
        }
        if sum > 0.0 {
            return Ok(-0.5 * (2.0 * PI * z).ln() + sum.ln());
        }
    }

    // Regime 2: Olver's uniform asymptotic expansion (DLMF 10.41.3) for large order nu >= 50
    if nu >= 50.0 {
        let x = z / nu;
        let s = (1.0 + x * x).sqrt();
        let p = 1.0 / s;
        let p2 = p * p;
        // Cancellation- and overflow-free evaluation of (eta - x):
        // (sqrt(1 + x^2) - x) + ln(x / (1 + sqrt(1 + x^2))) == 1/(s + x) + ln(x) - ln(1 + s)
        let eta_minus_x = 1.0 / (s + x) + x.ln() - (1.0 + s).ln();

        let u1 = p * (3.0 - 5.0 * p2) / 24.0;
        let u2 = p2 * (81.0 + p2 * (-462.0 + 385.0 * p2)) / 1_152.0;
        let u3 =
            p * p2 * (30_375.0 + p2 * (-369_603.0 + p2 * (765_765.0 - 425_425.0 * p2))) / 414_720.0;
        let u4 = p2
            * p2
            * (4_465_125.0
                + p2 * (-94_121_676.0
                    + p2 * (349_922_430.0 + p2 * (-446_185_740.0 + 185_910_725.0 * p2))))
            / 39_813_120.0;

        let inv_nu = 1.0 / nu;
        let poly = 1.0 + inv_nu * (u1 + inv_nu * (u2 + inv_nu * (u3 + inv_nu * u4)));
        return Ok(nu * eta_minus_x - 0.5 * (2.0 * PI * nu * s).ln() + poly.ln());
    }

    // Regime 3: Peak-shifted log-sum-exp power series (nu < 50, z <= 5030)
    let half_z_ln = (0.5 * z).ln();
    let k_star = (0.5 * ((nu * nu + z * z).sqrt() - nu)).floor().max(0.0) as usize;
    let log_term = |k: usize| -> Result<f64> {
        let kf = k as f64;
        Ok((2.0 * kf + nu) * half_z_ln - ln_gamma(kf + 1.0)? - ln_gamma(kf + nu + 1.0)?)
    };

    let peak = log_term(k_star)?;
    let mut sum = KahanSum::new();
    sum.add(1.0);

    let mut k = k_star + 1;
    let max_steps = 20_000usize;
    let mut steps = 0usize;
    while steps < max_steps {
        let lt = log_term(k)? - peak;
        let ratio = lt.exp();
        sum.add(ratio);
        if ratio < 1e-16 * sum.value() {
            break;
        }
        k += 1;
        steps += 1;
    }

    if k_star > 0 {
        let mut kd = k_star - 1;
        loop {
            let lt = log_term(kd)? - peak;
            let ratio = lt.exp();
            sum.add(ratio);
            if kd == 0 || ratio < 1e-16 * sum.value() {
                break;
            }
            kd -= 1;
        }
    }

    Ok((peak - z) + sum.value().ln())
}

/// Logarithm of the modified Bessel function of the first kind `ln I_nu(z)` for `nu > -1, z > 0`.
pub fn ln_bessel_i(nu: f64, z: f64) -> Result<f64> {
    Ok(z + ln_bessel_i_scaled(nu, z)?)
}

// ============================================================================
// Adaptive Dormand–Prince RK45 Continuous-Time ODE Integrator
// ============================================================================

/// Configuration for the adaptive Dormand–Prince 5(4) Runge–Kutta ODE integrator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rk45Config {
    /// Relative local truncation error tolerance (default `1e-13`).
    pub rtol: f64,
    /// Absolute local truncation error tolerance (default `1e-14`).
    pub atol: f64,
    /// Maximum accepted + rejected steps before returning `ConvergenceFailure`.
    pub max_steps: usize,
}

impl Default for Rk45Config {
    fn default() -> Self {
        Self {
            rtol: 1e-13,
            atol: 1e-14,
            max_steps: 50_000,
        }
    }
}

/// Integrates the ODE system `dy/dt = rhs(t, y)` from `t0` to `t1` using adaptive
/// Dormand–Prince RK45 (7-stage FSAL embedded 5th/4th-order pair).
pub fn rk45_integrate<F>(
    t0: f64,
    t1: f64,
    y0: &[f64],
    config: &Rk45Config,
    mut rhs: F,
) -> Result<Vec<f64>>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    if !t0.is_finite() || !t1.is_finite() {
        return Err(TermstructError::InvalidInput(
            "rk45_integrate requires finite t0 and t1".into(),
        ));
    }
    if y0.is_empty() || y0.iter().any(|v| !v.is_finite()) {
        return Err(TermstructError::InvalidInput(
            "rk45_integrate requires a non-empty finite initial state".into(),
        ));
    }
    if !config.rtol.is_finite()
        || config.rtol <= 0.0
        || !config.atol.is_finite()
        || config.atol <= 0.0
    {
        return Err(TermstructError::InvalidInput(
            "rk45_integrate tolerances must be positive and finite".into(),
        ));
    }
    let span = t1 - t0;
    if span == 0.0 {
        return Ok(y0.to_vec());
    }

    // Dormand-Prince (1980) Butcher tableau coefficients
    const C2: f64 = 1.0 / 5.0;
    const C3: f64 = 3.0 / 10.0;
    const C4: f64 = 4.0 / 5.0;
    const C5: f64 = 8.0 / 9.0;

    const A21: f64 = 1.0 / 5.0;
    const A31: f64 = 3.0 / 40.0;
    const A32: f64 = 9.0 / 40.0;
    const A41: f64 = 44.0 / 45.0;
    const A42: f64 = -56.0 / 15.0;
    const A43: f64 = 32.0 / 9.0;
    const A51: f64 = 19_372.0 / 6_561.0;
    const A52: f64 = -25_360.0 / 2_187.0;
    const A53: f64 = 64_448.0 / 6_561.0;
    const A54: f64 = -212.0 / 729.0;
    const A61: f64 = 9_017.0 / 3_168.0;
    const A62: f64 = -355.0 / 33.0;
    const A63: f64 = 46_732.0 / 5_247.0;
    const A64: f64 = 49.0 / 176.0;
    const A65: f64 = -5_103.0 / 18_656.0;

    // 5th-order solution weights (= row 7 of A)
    const B1: f64 = 35.0 / 384.0;
    const B3: f64 = 500.0 / 1_113.0;
    const B4: f64 = 125.0 / 192.0;
    const B5: f64 = -2_187.0 / 6_784.0;
    const B6: f64 = 11.0 / 84.0;

    // Error weights (b - b_hat)
    const E1: f64 = 71.0 / 57_600.0;
    const E3: f64 = -71.0 / 16_695.0;
    const E4: f64 = 71.0 / 1_920.0;
    const E5: f64 = -17_253.0 / 339_200.0;
    const E6: f64 = 22.0 / 525.0;
    const E7: f64 = -1.0 / 40.0;

    let d = y0.len();
    let dir = span.signum();
    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k1 = rhs(t, &y)?;
    let mut h = dir * (span.abs() / 32.0).max(1e-8);
    let mut work = vec![0.0; d];
    let mut y_next = vec![0.0; d];

    for step_idx in 0..config.max_steps {
        let rem = t1 - t;
        if rem.abs() <= 1e-15 * span.abs().max(1.0) {
            return Ok(y);
        }
        if (h * dir) > rem.abs() {
            h = rem;
        }

        for i in 0..d {
            work[i] = y[i] + h * A21 * k1[i];
        }
        let k2 = rhs(t + C2 * h, &work)?;

        for i in 0..d {
            work[i] = y[i] + h * (A31 * k1[i] + A32 * k2[i]);
        }
        let k3 = rhs(t + C3 * h, &work)?;

        for i in 0..d {
            work[i] = y[i] + h * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
        }
        let k4 = rhs(t + C4 * h, &work)?;

        for i in 0..d {
            work[i] = y[i] + h * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
        }
        let k5 = rhs(t + C5 * h, &work)?;

        for i in 0..d {
            work[i] =
                y[i] + h * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
        }
        let k6 = rhs(t + h, &work)?;

        for i in 0..d {
            y_next[i] = y[i] + h * (B1 * k1[i] + B3 * k3[i] + B4 * k4[i] + B5 * k5[i] + B6 * k6[i]);
        }
        let k7 = rhs(t + h, &y_next)?;

        let mut err_sq = 0.0_f64;
        for i in 0..d {
            let err_i =
                h * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
            let sc = config.atol + config.rtol * y[i].abs().max(y_next[i].abs());
            let ratio = err_i / sc;
            err_sq += ratio * ratio;
        }
        let err_norm = (err_sq / (d as f64)).sqrt();
        if !err_norm.is_finite() {
            return Err(TermstructError::NumericalInstability(
                "non-finite error estimate in rk45_integrate".into(),
            ));
        }

        if err_norm <= 1.0 {
            t += h;
            std::mem::swap(&mut y, &mut y_next);
            k1 = k7; // FSAL reuse
            let factor = if err_norm == 0.0 {
                5.0
            } else {
                (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
            };
            h *= factor;
        } else {
            let factor = (0.9 * err_norm.powf(-0.25)).clamp(0.1, 0.5);
            h *= factor;
            if h.abs() <= 1e-16 * t.abs().max(1.0) {
                return Err(TermstructError::ConvergenceFailure {
                    algorithm: "rk45_integrate".into(),
                    iterations: step_idx + 1,
                    detail: "step size collapsed below machine precision".into(),
                });
            }
        }
    }

    Err(TermstructError::ConvergenceFailure {
        algorithm: "rk45_integrate".into(),
        iterations: config.max_steps,
        detail: "exceeded max_steps".into(),
    })
}
