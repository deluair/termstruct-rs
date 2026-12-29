# termstruct-rs

**Affine Term Structure Models in Pure Base Rust — Zero External Dependencies**

*Adrian–Crump–Moench (2013), Joslin–Singleton–Zhu (2011), Vasicek (1977), and Cox–Ingersoll–Ross (1985)*

`termstruct-rs` estimates discrete-time and continuous-time affine term structure models (ATSMs) in pure Rust standard library code. `crates/termstruct-core/Cargo.toml` declares an empty `[dependencies]` table; `crates/termstruct-cli/Cargo.toml` depends only on `termstruct-core` (zero `clap`, `serde`, `rand`, BLAS, LAPACK, or OpenMP crates). Both crates enforce `#![forbid(unsafe_code)]`, return `Result<T, TermstructError>` with zero `unwrap()`/`expect()` calls in `src/`, and run CI strictly locally via [`scripts/verify.sh`](scripts/verify.sh) with zero `.github/workflows/` files.

---

## Why This Exists

Empirical term-structure research runs into two recurring bottlenecks:

1. **Numerical fragility across ecosystems.** Higher-order principal components (`PC4`, `PC5`) lose 8–9 digits when extracted by eigendecomposing the sample covariance matrix $\tilde{Y}^\top \tilde{Y}/(T-1)$ rather than taking the SVD of centered yields $\tilde{Y}$. Small mean-reversion parameters ($\kappa^{\mathbb{Q}}\tau \to 0$) in Vasicek suffer catastrophic cancellation, long-horizon CIR pricing overflows $e^{\gamma\tau}$, and unscaled Cholesky parameters stall BFGS optimization along flat log-likelihood valleys.
2. **Slow iterative state-space likelihoods and fragile environments.** Closed-form ACM regressions are fast in BLAS-backed NumPy or Mata, but multi-start JSZ canonical MLE, Vasicek/CIR Kalman filter passes over thousands of dates, observed Fisher Hessian standard errors, and residual bootstraps spend most of their wall-clock time in interpreter loops and dependency-heavy scientific stacks.

`termstruct-rs` packages the full matrix algebra stack (Householder QR, one-sided Jacobi SVD, Cholesky, pivoted LU, cyclic Jacobi symmetric eigendecomposition, Kahan/Welford compensated statistics), strong-Wolfe BFGS optimizer, CSV/JSON I/O, deterministic `Xoshiro256PlusPlus` RNG, and `std::thread::scope` parallelism into a single static binary (`~1.5 MB` release) that compiles identically anywhere `rustc` exists.

---

## Implemented Model Families

| Module | Method | Citation | Key Numerical Features |
|---|---|---|---|
| `acm` | 3-step linear regression ATSM, maturities `1..=N_max` | Adrian, Crump & Moench (2013, *JFE*) | Householder QR OLS, exact $(A_n, B_n)$ / $(A_n^{\text{RF}}, B_n^{\text{RF}})$ / $A_n^{\text{EH}}$ recursions, 5-block analytical asymptotic covariance $\hat{\mathcal{V}}_\Lambda$, diagonally equilibrated Cholesky Wald tests, parallel residual bootstrap |
| `jsz` | Canonical $K$-factor Gaussian ATSM MLE | Joslin, Singleton & Zhu (2011, *RFS*) | Exact Riccati recursions, observable-portfolio rotation ($W B_{\mathcal{P}} = I_K$, $W a_{\mathcal{P}} = 0$), analytical concentration of $(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}}, k_\infty^{\mathbb{Q}}, \sigma_e^2)$, two-stage BFGS with stick-breaking ordered $\lambda^{\mathbb{Q}}$, diagonally preconditioned Cholesky factors, forward-mode analytical gradients, observed Fisher SEs |
| `vasicek` | 1-factor Gaussian short-rate model | Vasicek (1977, *JFE*) | Exact closed-form $A(\tau), B(\tau)$ with 12-term Maclaurin branch for $|\kappa^{\mathbb{Q}}\tau| < 0.1$, $O(M)$ cancellation-free orthogonalized GLS Sherman–Morrison Kalman filter MLE, Rauch–Tung–Striebel smoother |
| `cir` | 1-factor square-root short-rate model | Cox, Ingersoll & Ross (1985, *Econometrica*) | Overflow-free log-form $A(\tau), B(\tau)$ with 5-point Gauss–Legendre quadrature for $\gamma\tau < 0.05$, Feller diagnostic & optional `--enforce-feller`, exact non-central $\chi'^2$ transition density, Duan–Simonato (1999) QML Kalman filter MLE |

Full derivations, edge cases, and complexity bounds are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

---

## Live Measured Benchmarks

All timings and empirical figures below are taken verbatim from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc = 2026-12-29T10:00:05Z`, primary host label `b1`: AMD Ryzen 7 6800H, 16 logical CPUs, x86_64 Linux). No figure is invented or extrapolated.

> **Provenance & Coverage Disclosures (`benchmarks/results.json`)**
> 1. `engines.rust_b1` and `engines.rust_parity` are `null`, and the top-level `cross_arch`, `parity`, and `speedups` maps are `{}`.
> 2. Across the four Apple Silicon fleet hosts (`ms5`, `m5`, `m4`, `mm4`), `results.json` records `termstruct bench --model acm` on `benchmarks/data/scale.csv` (`4,000 × 10`) only. Rust timings for `parity.csv` and for JSZ, Vasicek, and CIR are **not captured in `results.json`** and are marked accordingly below.
> 3. On `mm4`, StataNow 19.5 SE `scale.csv` was capped at 1 iteration (`scale_note`: `"Capped at 1 scale iteration (single run exceeded 15s threshold to stay within 60s budget)"`).
> 4. On `python_m4` (macOS), the raw `peak_rss_mb` field in `results.json` records `131824.0` / `150112.0` (macOS `ru_maxrss` reports bytes rather than Linux KB, so `ru_maxrss / 1024` is in KiB rather than MiB); only Linux `python_b1` peak RSS is reported below (`166.92 MB` parity, `180.94 MB` scale).
> 5. `docs/AUDIT_REPORT.md` is not present in this repository (Stage 7 audit timed out before writing it).

### Benchmark Datasets ([`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md))

- **`benchmarks/data/parity.csv`** (`786 × 10`, `169 KB`, maturities `1..10` years): Real monthly balanced NY Fed ACM zero-coupon yield panel (`1961-06-30` to `2026-11-30`), derived from `$REAL_DATA_DIR/acm_term_premia_real.csv` (Federal Reserve Bank of New York; 15,000 total rows across monthly/daily, 0 `NaN`s, accounting identity verified to `8.882e-16`).
- **`benchmarks/data/scale.csv`** (`4,000 × 10`, `859 KB`, maturities `1..10` years): Deterministic 5-factor Gaussian affine DGP (`seed = 42`, `0.5` bps measurement noise).
- Also supported natively via `--format ust`: `$REAL_DATA_DIR/ust_yield_curve_real.csv` (U.S. Treasury Daily CMT rates, `2022-06-10` to `2026-12-14`, 1,126 daily dates across 14 tenors).

### Table A — Scale Benchmark (`scale.csv`, `4,000 × 10`, ACM 5-Factor): Rust vs. Reference Engines

| Engine Key | Host / Hardware | Threads | Runs | Cold Load (ms) | Cold Fit (ms) | Cold E2E (ms) | Warm Median (ms) | Min–Max (ms) | Speedup vs. Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rust_ms5` | `ms5` (Apple Silicon) | 18 | 3 | 3.097 | 4.466 | 7.563 | **3.901** | 3.864–4.064 | `3.16x` vs. `python_b1` ACM (`12.328 ms`, cross-host) |
| `rust_m5` | `m5` (Apple M5) | 10 | 3 | 3.678 | 4.634 | 8.313 | **3.939** | 3.916–3.982 | **`8.89x`** vs. same-host `r_m5` R 4.6.2 ACM (`35.000 ms`) |
| `rust_m4` | `m4` (Apple M4) | 10 | 3 | 3.711 | 5.316 | 9.027 | **4.823** | 4.777–5.031 | **`1.39x`** vs. same-host `python_m4` ACM (`6.694 ms`) |
| `rust_mm4` | `mm4` (Mac Mini M4) | 10 | 3 | 4.025 | 6.145 | 10.171 | **8.783** | 8.647–9.350 | **`1.14x`** vs. same-host `stata_mm4` StataNow 19.5 SE ACM (`10.000 ms`) |
| `rust_b1` | `b1` (AMD Ryzen 7 6800H) | — | — | — | — | — | *null* | — | *Not captured in `results.json`* |

Exact warm-median values from `results.json`: `rust_ms5` `3.900667 ms`, `rust_m5` `3.938833 ms`, `rust_m4` `4.822916 ms`, `rust_mm4` `8.782958 ms`.

### Table B — Full 4-Model Suite Timings (`benchmarks/results.json`)

| Engine Key | Software Stack | Dataset | Runs | Load (ms) | ACM (ms) | JSZ (ms) | Vasicek (ms) | CIR (ms) | Total Median (ms) | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `python_b1` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `parity.csv` (`786×10`) | 1 | 4.85 | 5.15 | 521.65 | 404.85 | 910.86 | 1,842.52 | 166.92 MB |
| `python_b1` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `scale.csv` (`4,000×10`) | 3 | 4.43 | 12.33 | 484.43 | 5,177.15 | 6,823.04 | 12,496.94 | 180.94 MB |
| `python_m4` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `parity.csv` (`786×10`) | 1 | 1.12 | 2.20 | 232.30 | 245.88 | 361.57 | 841.95 | *(see note 4)* |
| `python_m4` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `scale.csv` (`4,000×10`) | 3 | 2.16 | 6.69 | 339.32 | 3,632.62 | 5,291.56 | 8,896.61 | *(see note 4)* |
| `r_m5` | R `4.6.2 (2026-10-29)` | `parity.csv` (`786×10`) | 1 | — | 87.00 | 329.00 | 311.00 | 603.00 | 1,330.00 | — |
| `r_m5` | R `4.6.2 (2026-10-29)` | `scale.csv` (`4,000×10`) | 3 | — | 35.00 | 443.00 | 2,855.00 | 3,361.00 | 6,784.00 | — |
| `stata_mm4` | StataNow `19.5 SE` (`compute_se=true`) | `parity.csv` (`786×10`) | 1 | 202.00 | 6.00 | 126.00 | 2,084.00 | 1,892.00 | 4,108.00 | — |
| `stata_mm4` | StataNow `19.5 SE` (`compute_se=true`) | `scale.csv` (`4,000×10`) | 1 | 42.00 | 10.00 | 725.00 | 20,441.00 | 24,186.00 | 45,362.00 | — |
| `rust_*` | `termstruct` `0.1.0` (`--release`, LTO fat) | `scale.csv` (`4,000×10`) | 3 | 3.10–4.03 | 3.90–8.78 | *not run* | *not run* | *not run* | *not run* | — |

Exact `r_m5` scale total runs: `[8450.0, 6651.0, 6784.0]` ms. Exact `python_b1` scale total runs: `[12822.14, 12496.94, 12392.50]` ms. Exact `python_m4` scale total runs: `[8077.44, 11726.06, 8896.61]` ms.

### Empirical Summary on Real NY Fed ACM Monthly Panel (`1961-06-30` to `2026-11-30`, `786 × 10`)

Reported identically by `python_b1` and `stata_mm4` (and `r_m5` to optimization precision) in `benchmarks/results.json`:

- **ACM (`K = 5`):** yield RMSE `9.24e-5` (`0.92 bps`); `2026-11-30` 10Y fitted yield `4.958%`, risk-neutral yield `4.400%`, term premium `+0.558%`; joint Wald $\chi^2(30) = 7{,}462.19$.
- **JSZ (`K = 3`):** total log-likelihood `48,851.758888` ($\mathcal{L}_{\mathbb{P}} = 10{,}159.275432$, $\mathcal{L}_{\mathbb{Q}} = 38{,}692.483456$); $\lambda^{\mathbb{Q}} = [0.999900, 0.961971, 0.953518]$; yield RMSE `1.77e-4` (`1.77 bps`).
- **Vasicek (1977):** log-likelihood `31,714.125664`; $\kappa^{\mathbb{P}} = 0.032648$, $\theta^{\mathbb{P}} = 4.081\%$, $\sigma = 1.203\%$, $\lambda = -0.265620$; yield RMSE `36.95 bps`.
- **CIR (1985):** QML log-likelihood `31,684.279416`; $\kappa^{\mathbb{P}} = 0.082046$, $\theta^{\mathbb{P}} = 4.383\%$, $\sigma = 5.634\%$, $\lambda = -0.065893$; Feller ratio `2.2660`; `truncation_count = 15`; yield RMSE `37.60 bps`.

---

## Mathematical Formulation

Let $Y \in \mathbb{R}^{T_{\text{obs}} \times M}$ be a balanced panel of annualized continuously compounded zero-coupon yields sampled at step $\Delta t$ years (e.g., $\Delta t = 1/12$). Log bond prices satisfy $p_t^{(n)} = -n\Delta t \, y_t^{(n)}$, and one-period excess log returns are $rx_{t+1}^{(n-1)} = p_{t+1}^{(n-1)} - p_t^{(n)} + p_t^{(1)}$.

### 1. Observable Factors via SVD-PCA

Center yields $\tilde{Y}_{t,j} = Y_{t,j} - \bar{y}_j$ using Kahan–Babuška–Neumaier compensated summation. Rather than eigendecomposing $\tilde{Y}^\top \tilde{Y}$ (which squares the condition number and corrupts `PC4`/`PC5`), `termstruct-core` computes right singular vectors via Householder QR followed by one-sided Jacobi SVD (`svd_right_via_qr`, with `SymmetricEigen` fallback when $T_{\text{obs}} < M$). Deterministic sign rules normalize level, slope, curvature, and higher eigenvectors.

### 2. Adrian, Crump & Moench (2013, *JFE*)

Observable factors $X_t \in \mathbb{R}^K$ follow a Gaussian VAR(1) under $\mathbb{P}$ with affine short rate:

$$X_{t+1} = \mu + \Phi X_t + v_{t+1}, \qquad v_{t+1} \sim \mathcal{N}(0, \Sigma), \qquad r_t = \delta_0 + \delta_1^\top X_t + \epsilon_t^{(1)}.$$

1. **Step 1:** Estimate $\hat{\Psi} = [\hat{\mu}, \hat{\Phi}]$, $\hat{\Sigma} = \frac{1}{T - d_1}\hat{V}\hat{V}^\top$, and $(\hat{\delta}_0, \hat{\delta}_1)$ via Householder QR least squares.
2. **Step 2:** Regress excess returns $rx_{t+1}^{(n_i - 1)}$ on $[1, \hat{v}_{t+1}^\top, X_t^\top]$ to obtain $\hat{a} \in \mathbb{R}^N$, $\hat{\beta} \in \mathbb{R}^{K \times N}$, $\hat{c} \in \mathbb{R}^{N \times K}$, and homoskedastic return-error variance $\hat{\sigma}^2 = \operatorname{tr}(\hat{E}\hat{E}^\top)/[N(T - d_2)]$.
3. **Step 3:** Cross-sectional projection onto $\hat{\beta}$ with $M_{\hat{\beta}} = (\hat{\beta}\hat{\beta}^\top)^{-1}\hat{\beta}$ and convexity adjustment $\tilde{a} = \hat{a} + \frac{1}{2}(B^*\operatorname{vec}(\hat{\Sigma}) + \iota_{\sigma^2}\hat{\sigma}^2\mathbf{1}_N)$:

$$\hat{\lambda}_0 = M_{\hat{\beta}} \tilde{a}, \qquad \hat{\lambda}_1 = M_{\hat{\beta}} \hat{c}, \qquad \hat{\mu}^{\mathbb{Q}} = \hat{\mu} - \hat{\lambda}_0, \qquad \hat{\Phi}^{\mathbb{Q}} = \hat{\Phi} - \hat{\lambda}_1.$$

Bond-pricing recursions initialized at $A_0 = 0, B_0 = 0, A_1 = -\hat{\delta}_0, B_1 = -\hat{\delta}_1$ run for $n = 2 \dots N_{\max}$:

$$B_n = (\hat{\Phi} - \hat{\lambda}_1)^\top B_{n-1} - \hat{\delta}_1, \qquad A_n = A_{n-1} + B_{n-1}^\top(\hat{\mu} - \hat{\lambda}_0) + \frac{1}{2}\!\left(B_{n-1}^\top \hat{\Sigma} B_{n-1} + \iota_{\sigma^2}\hat{\sigma}^2\right) - \hat{\delta}_0.$$

Setting $\lambda_0 = \lambda_1 = 0$ yields $(A_n^{\text{RF}}, B_n^{\text{RF}})$, giving fitted yields $\hat{y}_t^{(n)} = -(A_n + B_n^\top X_t)/(n\Delta t)$, risk-neutral yields $y_t^{(n),\text{RF}}$, and term premia $TP_t^{(n)} = \hat{y}_t^{(n)} - y_t^{(n),\text{RF}}$ (plus the convexity-free expectations-hypothesis baseline $A_n^{\text{EH}}$).

The asymptotic covariance of $\sqrt{T}\operatorname{vec}(\hat{\Lambda} - \Lambda)$ decomposes into five uncorrelated blocks (ACM 2013, Theorem 1 & Appendix A):

$$\hat{\mathcal{V}}_\Lambda = \hat{\mathcal{V}}_{\text{VAR}} + \hat{\mathcal{V}}_{E,X} + \hat{\mathcal{V}}_\beta + \hat{\mathcal{V}}_\Sigma + \hat{\mathcal{V}}_{\sigma^2}.$$

Wald tests for $H_0: \Lambda = 0$, $H_0: \lambda_0 = 0$, and $H_0: \lambda_1 = 0$ are evaluated via symmetric diagonal equilibration and Cholesky forward-solve to reduce $\kappa(\hat{\mathcal{V}}_\Lambda)$ from $\sim 10^{16}$ to $O(1)$.

### 3. Joslin, Singleton & Zhu (2011, *RFS*)

For observable yield portfolios $\mathcal{P}_t = W Y_t \in \mathbb{R}^K$ ($W W^\top = I_K$), every non-degenerate $K$-factor Gaussian ATSM with distinct real $\mathbb{Q}$-eigenvalues $1 > \lambda_1^{\mathbb{Q}} > \dots > \lambda_K^{\mathbb{Q}} > 0$ rotates uniquely to the canonical latent state:

$$X_{t+1} = K_{0X}^{\mathbb{Q}} + K_{1X}^{\mathbb{Q}} X_t + \Sigma_X \varepsilon_{t+1}^{\mathbb{Q}}, \qquad K_{0X}^{\mathbb{Q}} = [k_\infty^{\mathbb{Q}}, 0, \dots, 0]^\top, \qquad K_{1X}^{\mathbb{Q}} = \operatorname{diag}(\lambda_1^{\mathbb{Q}}, \dots, \lambda_K^{\mathbb{Q}}), \qquad r_t = \mathbf{1}_K^\top X_t.$$

Exact Riccati loadings satisfy $B_{X,n} = (K_{1X}^{\mathbb{Q}})^\top B_{X,n-1} - \mathbf{1}_K$ and $A_{X,n} = A_{X,n-1} + B_{X,n-1}^\top K_{0X}^{\mathbb{Q}} + \frac{1}{2} B_{X,n-1}^\top \Omega_X B_{X,n-1}$, with $\Omega_X = B_W^{-1}\Omega_{\mathcal{P}} B_W^{-\top}$. Rotating back to observable portfolios gives:

$$B_{\mathcal{P}} = B_X B_W^{-1}, \qquad a_{\mathcal{P}} = (I_M - B_{\mathcal{P}} W) a_X, \qquad W B_{\mathcal{P}} = I_K, \qquad W a_{\mathcal{P}} = \mathbf{0}_K.$$

The conditional log-likelihood factors cleanly as $\mathcal{L} = \mathcal{L}_{\mathbb{P}}(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}}, \Omega_{\mathcal{P}}) + \mathcal{L}_{\mathbb{Q}}(\lambda^{\mathbb{Q}}, k_\infty^{\mathbb{Q}}, \Omega_{\mathcal{P}}, \sigma_e^2)$ with exact orthogonal-complement dimension $d_e = M - K$. $(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}})$, $\sigma_e^2$, and $k_\infty^{\mathbb{Q}}$ are concentrated out analytically; a two-stage strong-Wolfe BFGS solver optimizes stick-breaking ordered eigenvalues $\lambda^{\mathbb{Q}}$ and diagonally preconditioned Cholesky entries of $\Omega_{\mathcal{P}}$ using exact forward-mode Riccati gradients.

### 4. Vasicek (1977, *JFE*)

Under $dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\,dW_t^{\mathbb{P}}$ and risk-neutral $(\kappa^{\mathbb{Q}}, \theta^{\mathbb{Q}})$, zero-coupon bond prices satisfy $P(r_t, \tau) = \exp(A(\tau) - B(\tau) r_t)$:

$$B(\tau) = \frac{1 - e^{-\kappa^{\mathbb{Q}}\tau}}{\kappa^{\mathbb{Q}}}, \qquad A(\tau) = \left(\theta^{\mathbb{Q}} - \frac{\sigma^2}{2(\kappa^{\mathbb{Q}})^2}\right)(B(\tau) - \tau) - \frac{\sigma^2}{4\kappa^{\mathbb{Q}}} B(\tau)^2.$$

For $|\kappa^{\mathbb{Q}}\tau| < 0.1$, `termstruct-core` switches to a 12-term analytical Maclaurin series (exact through $\kappa^{\mathbb{Q}} = 0$). Exact discrete transition dynamics feed an $O(M)$ orthogonalized-GLS Sherman–Morrison Kalman filter MLE and Rauch–Tung–Striebel smoother.

### 5. Cox, Ingersoll & Ross (1985, *Econometrica*)

Under $dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t^{\mathbb{P}}$ with Feller ratio $\phi_{\text{Feller}} = 2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}/\sigma^2 \ge 1$ and $\gamma = \sqrt{(\kappa^{\mathbb{Q}})^2 + 2\sigma^2}$ ($\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} + \lambda$, $\kappa^{\mathbb{Q}}\theta^{\mathbb{Q}} = \kappa^{\mathbb{P}}\theta^{\mathbb{P}}$):

$$B(\tau) = \frac{2(1 - e^{-\gamma\tau})}{(\gamma + \kappa^{\mathbb{Q}}) + (\gamma - \kappa^{\mathbb{Q}})e^{-\gamma\tau}}, \qquad A(\tau) = \frac{2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}}{\sigma^2}\!\left[\frac{(\kappa^{\mathbb{Q}} - \gamma)\tau}{2} + \ln(2\gamma) - \ln\!\big((\gamma + \kappa^{\mathbb{Q}}) + (\gamma - \kappa^{\mathbb{Q}})e^{-\gamma\tau}\big)\right].$$

For $\gamma\tau < 0.05$, $A(\tau) = -\kappa^{\mathbb{P}}\theta^{\mathbb{P}}\int_0^\tau B(s)\,ds$ is evaluated via 5-point Gauss–Legendre quadrature. Multi-maturity panels are estimated via the Duan & Simonato (1999) QML Kalman filter matching the exact non-central $\chi'^2$ first two conditional moments; single-rate exact log transition densities are exposed via `CirModel::exact_log_transition_density`.

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Binary: target/release/termstruct (or $CARGO_TARGET_DIR/release/termstruct)
```

### CLI Examples

```bash
# Self-contained synthetic 4-model demo (ACM + bootstrap, JSZ, Vasicek, CIR)
termstruct demo

# Estimate ACM (5 factors) on wide annualized decimal CSV
termstruct estimate -i benchmarks/data/parity.csv --format wide --model acm --pretty

# Estimate ACM on raw NY Fed monthly CSV with 200 parallel residual bootstrap draws
termstruct estimate -i "$REAL_DATA_DIR/acm_term_premia_real.csv" --format nyfed --model acm --bootstrap 200 --pretty

# Estimate JSZ canonical 3-factor Gaussian MLE
termstruct estimate -i benchmarks/data/parity.csv --format wide --model jsz --pretty

# Estimate CIR with strict Feller boundary enforcement
termstruct estimate -i benchmarks/data/parity.csv --format wide --model cir --enforce-feller --pretty

# Full 4-model parity JSON dump (includes loadings, bond pricing, Wald tests, SEs)
termstruct parity -i benchmarks/data/parity.csv --format wide -o parity_out.json

# Cold + warm median timing benchmark
termstruct bench -i benchmarks/data/scale.csv --format wide --model all --runs 3
```

Other flags: `--threads/-t <N>` (`0` = `available_parallelism`), `--factors/-k <K>`, `--max-maturity <N>`, `--heteroskedastic` (`vasicek`/`cir`), `--no-se`, `--output/-o <PATH>`, `--format auto|nyfed|ust|wide`.

### Rust Library API

```rust
use std::path::Path;
use termstruct_core::{
    load_wide_yield_csv, AcmConfig, AcmModel, CirKalmanConfig, CirModel, Frequency,
    JszConfig, JszModel, TermstructError, VasicekKalmanConfig, VasicekModel, YieldUnits,
};

fn main() -> Result<(), TermstructError> {
    let panel = load_wide_yield_csv(
        Path::new("benchmarks/data/parity.csv"),
        Frequency::Monthly,
        YieldUnits::DecimalAnnualized,
    )?;

    let acm = AcmModel::new(AcmConfig::default())?.fit_panel(&panel)?;
    let last = acm.decomposition.dates.len() - 1;
    let tp_10y = acm.decomposition.term_premia.get(last, 119)?;
    println!(
        "ACM RMSE={:.2} bps | Wald={:.2} | last 10Y TP={:+.3}%",
        acm.yield_rmse * 1e4,
        acm.wald_tests.joint_stat,
        tp_10y * 100.0
    );

    let jsz = JszModel::new(JszConfig::default())?.fit_panel(&panel)?;
    println!(
        "JSZ LogLik={:.2} | lambda^Q={:?}",
        jsz.likelihood.total_log_lik, jsz.canonical.lambda_q
    );

    let vas = VasicekModel::new(VasicekKalmanConfig::default()).fit_panel(&panel)?;
    let cir = CirModel::new(CirKalmanConfig::default())?.fit_panel(&panel)?;
    println!("Vasicek LogLik={:.2} | CIR LogLik={:.2}", vas.kalman.log_lik, cir.kalman.log_lik);
    Ok(())
}
```

---

## Python, R & Stata Wrappers (Zero Extra Crates)

Economics and finance researchers can call the compiled `termstruct` binary (`crates/termstruct-cli`) directly from Python, R, or Stata with zero FFI crates (no PyO3, extendr, or SSC packages). Build the binary once with `cargo build --release`; each wrapper auto-discovers `termstruct` via `TERMSTRUCT_BIN`, `$CARGO_TARGET_DIR/release`, `target/release`, `~/.cargo/bin`, or `PATH`.

| Language | Wrapper File | Input Marshaling | Return Object |
|---|---|---|---|
| **Python** | [`wrappers/python/termstruct_py.py`](wrappers/python/termstruct_py.py) | CSV path, 2D NumPy array, `pandas.DataFrame`, or `dict` -> temp CSV | `TermstructResult` (`dict` + attribute access) with NumPy `ndarray` fields |
| **R** | [`wrappers/r/termstruct.R`](wrappers/r/termstruct.R) | CSV path, `data.frame`/`data.table`, or matrix -> `data.table::fwrite` | Tidy S3 `termstruct_fit` list with `$parameters`, `$wald_tests`, `$glance`, `$summary_table` |
| **Stata** | [`wrappers/stata/termstruct.ado`](wrappers/stata/termstruct.ado) | `varlist [if] [in]` -> Mata temp CSV or `using file.csv` via `shell` | Full `e()` estimation results (`e(b)`, scalars, matrices) mirrored to `r()` |

### Python

```python
import sys, numpy as np
sys.path.insert(0, "wrappers/python")
import termstruct_py as ts

# Directly from CSV or in-memory NumPy array / pandas DataFrame
acm = ts.estimate_acm("benchmarks/data/parity.csv", factors=5, bootstrap=200)
print(acm.summary())
print(acm.lambda_0.shape, acm.phi.shape)  # (5,), (5, 5) NumPy ndarrays

yields = np.loadtxt("benchmarks/data/parity.csv", delimiter=",", skiprows=1, usecols=range(1, 11))
jsz = ts.estimate_jsz(yields, maturities=range(1, 11), factors=3)
```

Verify the embedded doctests and round-trip example:

```bash
python3 -m doctest -v wrappers/python/termstruct_py.py
python3 wrappers/python/termstruct_py.py
```

### R

```r
source("wrappers/r/termstruct.R")

# CSV path or in-memory data.frame / data.table (marshaled via data.table::fwrite)
fit_acm <- termstruct_acm("benchmarks/data/parity.csv", factors = 5L)
print(fit_acm)          # tidy parameters + Wald tests
fit_acm$glance          # 1-row fit summary data.frame

panel <- data.table::fread("benchmarks/data/parity.csv")
fit_all <- termstruct_all(panel)
fit_all$summary_table   # 4-model comparison data.frame
```

### Stata

```stata
adopath ++ "wrappers/stata"

* Option A: Estimate directly on a CSV file
termstruct using "benchmarks/data/parity.csv", model(acm) format(wide) factors(5)
display e(yield_rmse_bps) e(wald_joint) e(last_max_tp)
display r(yield_rmse_bps) r(wald_joint)

* Option B: Estimate on in-memory Stata variables (marshaled via temp CSV + shell)
import delimited using "benchmarks/data/parity.csv", clear varnames(1) asdouble
termstruct v2-v11, model(cir) date(date) ///
    maturities(1 2 3 4 5 6 7 8 9 10) enforcefeller
ereturn list
matrix list e(b)
display e(ll) e(feller_ratio) r(yield_rmse_bps)
```

---

## Numerical Parity & Verification

### Cross-Host & Cross-Engine ACM Parity on `scale.csv` (`4,000 × 10`, from `benchmarks/results.json`)

| Comparison | `lambda_0` | `lambda_1` | `phi` | `beta` | `se_lambda_0` | `yield_rmse` | Last 10Y TP | `wald_joint` (rel.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rust_m5` vs `rust_m4` / `rust_mm4` / `rust_ms5` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| Rust vs `python_m4` (same-host M4) | `1.126e-15` | `3.173e-11` | `3.330e-11` | `1.022e-11` | `6.912e-19` | `9.243e-17` | `1.464e-15` | `9.262e-13` |
| Rust vs `python_b1` (Linux Ryzen 7 6800H) | `1.120e-15` | `1.832e-11` | `2.216e-11` | `3.005e-11` | `7.047e-19` | `3.530e-16` | `3.622e-15` | `2.005e-13` |
| Rust vs `stata_mm4` (same-host Mac Mini M4) | `1.357e-16` | `2.689e-11` | `2.664e-11` | `1.550e-12` | `1.254e-19` | `3.455e-17` | `1.527e-16` | `7.798e-14` |

All four Apple Silicon Rust builds (`m5`, `ms5`, `m4`, `mm4`) produced bit-identical estimates (`0.000e+00` max difference across every reported ACM field).

### Multi-Engine Reference Cross-Parity on `parity.csv` (Real NY Fed ACM `786 × 10`, from `benchmarks/results.json`)

| Model | Metric | Python (`python_b1`) vs R `4.6.2` (`r_m5`) | Python (`python_b1`) vs StataNow `19.5 SE` (`stata_mm4`) |
|---|---|---:|---:|
| **ACM** | `a_n` max abs diff | `8.771e-15` | `7.438e-15` |
| **ACM** | `b_n` max abs diff | `1.936e-11` | `1.970e-11` |
| **ACM** | `lambda_0` / `lambda_1` max abs diff | `1.678e-15` / `1.804e-11` | `1.420e-15` / `2.268e-11` |
| **ACM** | Last 10Y term premium abs diff | `2.016e-14` | `2.037e-14` |
| **JSZ** | `total_log_lik` rel diff | `4.252e-10` | `2.979e-16` |
| **JSZ** | `a_p_obs` / `b_p_obs` max abs diff | `1.051e-09` / `2.992e-07` | `5.282e-12` / `9.339e-10` |
| **Vasicek** | `log_lik` rel diff | `1.606e-15` | `3.212e-15` |
| **Vasicek** | `bond_a` / `yield_rmse` max abs diff | `6.029e-09` / `3.547e-12` | `8.415e-10` / `1.199e-12` |
| **CIR** | `log_lik` rel diff | `2.296e-16` | `3.445e-16` |
| **CIR** | `bond_a` max abs diff | `1.415e-09` | `5.947e-10` |
| **CIR** | `truncation_count` (`15`) | Exact match | Exact match |

StataNow's built-in `regress` / `pca` cross-checks (`stata_builtin_checks`) agree to `<= 6.25e-13` on `parity.csv` (`5.20e-18` on PCA eigenvalues) and `<= 1.23e-12` on `scale.csv`. Note: the `2.992e-07` R `b_p_obs` difference on JSZ reflects unconstrained BFGS stopping drift along a flat likelihood valley (`yield_rmse` agrees to `2.620e-13`).

### Local Verification Gate

Run all four mandatory checks locally:

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` enforces:
1. Zero `.github/workflows` files (100% local CI).
2. `cargo fmt --all -- --check`.
3. `cargo clippy --workspace --all-targets -- -D warnings`.
4. `cargo test --workspace --release` (52 tests: 1 unit test in `termstruct-core/src/lib.rs`, 11 in `core_tests.rs`, 34 in `integration_tests.rs`, and 6 in `cli_tests.rs`).

To re-run the local Rust-vs-Python parity comparator (requires an environment with NumPy, SciPy, and pandas):

```bash
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins most — and where BLAS is already close.** Closed-form ACM estimation on `4,000 × 10` spends almost all its time in small dense QR/matrix multiplies where NumPy/OpenBLAS and Mata are already fast (`1.14x` vs StataNow on `mm4`, `1.39x` vs Python on `m4`, `8.89x` vs R on `m5`). The largest real-world runtime gap in the reference suites lives in iterative Kalman filter likelihood loops and multi-start BFGS optimization (`2.8–24.2 s` per Vasicek/CIR run on `scale.csv`), which Rust executes natively without interpreter overhead; those Rust timings still need to be added to `benchmarks/results.json` for a complete apples-to-apples table.
- **Single-core vs. multi-core scaling.** On single-shot ACM (`scale.csv`), `rust_ms5` (18 threads, `3.901 ms`) and `rust_m5` (10 threads, `3.939 ms`) show minimal thread-count difference because the problem is small enough to be latency-bound. `std::thread::scope` pays off on multi-start JSZ/Vasicek/CIR MLE, parallel observed Fisher Hessians, and `--bootstrap B`.
- **Flat-valley BFGS coordinate sensitivity.** Unconstrained MLE coordinates ($\lambda^{\mathbb{Q}}$, $\kappa^{\mathbb{P}}$, $\theta^{\mathbb{P}}$, $\lambda$) can drift slightly across optimizers (`~1e-7` to `1e-9`) while log-likelihoods and fitted yields agree to `1e-13–1e-16`. Use `benchmarks/compare_parity.py` fixed-parameter oracle checks to separate formula parity from stopping tolerance.
- **Coarse-maturity panels and ZLB truncation.** When only annual maturities (`1..10Y`) are observed instead of a full monthly zero curve (e.g., Gürkaynak–Sack–Wright), intermediate-month excess returns use natural cubic spline reconstruction. In CIR estimation over `1961–2026`, the Duan–Simonato QML filter applied `15` positivity truncations near the zero lower bound (matched exactly across Python, R, and StataNow).
- **Zero-dependency linear algebra scope.** Omitting vendor BLAS/LAPACK keeps builds hermetic and instant for typical term-structure dimensions ($K \le 10$, $M \le 120$). This crate is not intended for very high-dimensional ($K > 50$) factor models or dense GPU tensor workloads.
- **Repository hygiene.** Zero external runtime crates in `termstruct-core`, zero `unsafe` blocks (`#![forbid(unsafe_code)]`), zero `unwrap()`/`expect()` calls in library and CLI `src/`, and zero `.github/workflows` files.

---

## References

1. **Adrian, T., Crump, R. K., & Moench, E. (2013).** Pricing the term structure with linear regressions. *Journal of Financial Economics*, 110(1), 110–138.
2. **Joslin, S., Singleton, K. J., & Zhu, H. (2011).** A new perspective on Gaussian dynamic term structure models. *The Review of Financial Studies*, 24(3), 926–970.
3. **Vasicek, O. (1977).** An equilibrium characterization of the term structure. *Journal of Financial Economics*, 5(2), 177–188.
4. **Cox, J. C., Ingersoll, J. E., & Ross, S. A. (1985).** A theory of the term structure of interest rates. *Econometrica*, 53(2), 385–407.
5. **Duffee, G. R. (2002).** Term premia and interest rate forecasts in affine models. *The Journal of Finance*, 57(1), 405–443.
6. **Duan, J.-C., & Simonato, J.-G. (1999).** Estimating and testing exponential-affine term structure models by Kalman filter. *Review of Quantitative Finance and Accounting*, 13(2), 111–135.
7. **Chen, R.-R., & Scott, L. (1993).** Maximum likelihood estimation for a multifactor equilibrium model of the term structure of interest rates. *The Journal of Fixed Income*, 3(3), 14–31.
8. **Piazzesi, M. (2010).** Affine term structure models. In Y. Aït-Sahalia & L. P. Hansen (Eds.), *Handbook of Financial Econometrics: Tools and Techniques* (Vol. 1, pp. 691–766). North-Holland.

## License

MIT — see [`LICENSE`](LICENSE).
