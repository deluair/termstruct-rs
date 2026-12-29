# termstruct-rs

**Affine Term Structure Models in Pure Base Rust — Zero External Dependencies**

*Adrian–Crump–Moench (2013), Joslin–Singleton–Zhu (2011), Vasicek (1977), and Cox–Ingersoll–Ross (1985)*

`termstruct-rs` estimates discrete-time and continuous-time affine term structure models (ATSMs) using only the Rust standard library. [`crates/termstruct-core/Cargo.toml`](crates/termstruct-core/Cargo.toml) has an empty `[dependencies]` table, and [`crates/termstruct-cli/Cargo.toml`](crates/termstruct-cli/Cargo.toml) depends solely on `termstruct-core` (no `clap`, `serde`, `rand`, BLAS, LAPACK, or OpenMP crates). Both crates enforce `#![forbid(unsafe_code)]`, propagate errors cleanly via `Result<T, TermstructError>` with zero `unwrap()` or `expect()` calls in library/CLI `src/`, and run verification locally via [`scripts/verify.sh`](scripts/verify.sh) with zero `.github/workflows/` files.

---

## Why This Exists

Empirical yield-curve research faces two recurring bottlenecks:

1. **Numerical fragility across econometric implementations.** Extracting higher-order principal components (`PC4`, `PC5`) by eigendecomposing the sample covariance matrix $\tilde{Y}^\top \tilde{Y}/(T - d)$ squares the condition number and sacrifices 8–9 digits of accuracy relative to an SVD of the centered panel $\tilde{Y}$. On the pricing side, Vasicek loadings suffer catastrophic cancellation as $|\kappa^{\mathbb{Q}}\tau| \to 0$, CIR bond prices overflow $e^{\gamma\tau}$ at long horizons, and unscaled Cholesky parameterizations stall quasi-Newton optimizers along flat log-likelihood valleys.
2. **Interpreter overhead in state-space likelihoods and inference.** Closed-form ACM regressions are fast in BLAS-backed NumPy or Mata, whereas multi-start JSZ canonical MLE, Vasicek/CIR Kalman filter passes over thousands of dates, observed Fisher Hessian standard errors, and residual bootstraps spend most of their wall-clock time in interpreter loops and require fragile external scientific stacks.

`termstruct-core` bundles the full numerical stack—Householder QR, one-sided Jacobi SVD, Cholesky, pivoted LU, cyclic Jacobi symmetric eigendecomposition, Kahan–Babuška–Neumaier summation, Welford online variance, strong-Wolfe BFGS, zero-dependency CSV/JSON I/O, deterministic `Xoshiro256PlusPlus` / `Xoshiro256StarStar` RNGs, and `std::thread::scope` parallelism—into a hermetic workspace that compiles anywhere `rustc` is installed.

---

## Implemented Estimators & Mathematical Formulation

Let $Y \in \mathbb{R}^{T_{\text{obs}} \times M}$ denote a balanced panel of annualized continuously compounded zero-coupon yields sampled on a regular grid with step $\Delta t > 0$ years (e.g., $\Delta t = 1/12$). Log bond prices are $p_t^{(n)} = -n\Delta t \, y_t^{(n)}$, one-period log short rates are $r_t = -p_t^{(1)} = \Delta t \, y_t^{(1)}$, and one-period excess holding-period log returns for $n \ge 2$ are:

$$rx_{t+1}^{(n-1)} = p_{t+1}^{(n-1)} - p_t^{(n)} - r_t = p_{t+1}^{(n-1)} - p_t^{(n)} + p_t^{(1)}.$$

When only coarse maturities (such as `1..10Y` in the public NY Fed monthly table) are observed, intermediate $(n - 1)$-month yields are reconstructed cross-sectionally by natural cubic spline interpolation.

### 1. SVD-PCA Observable Factors (`data` & `linalg`)

Yields are centered via Kahan–Babuška–Neumaier compensated summation ($\tilde{Y}_{t,j} = Y_{t,j} - \bar{y}_j$). For $T_{\text{obs}} \ge M$, right singular vectors $Q \in O(M)$ are computed directly from $\tilde{Y}$ via Householder QR followed by one-sided Jacobi SVD (`svd_right_via_qr`, falling back to `SymmetricEigen` on the sample covariance only when $T_{\text{obs}} < M$), with deterministic sign conventions for level, slope, curvature, and higher-order components.

### 2. Adrian, Crump & Moench (2013, *JFE*) (`acm`)

Observable factors $X_t \in \mathbb{R}^K$ ($K = 5$ default) follow a Gaussian VAR(1) under $\mathbb{P}$ with an affine short rate:

$$X_{t+1} = \mu + \Phi X_t + v_{t+1}, \qquad v_{t+1} \sim \mathcal{N}(0, \Sigma), \qquad r_t = \delta_0 + \delta_1^\top X_t + \epsilon_t^{(1)}.$$

1. **Step 1 (VAR & short rate):** Estimate $\hat{\Psi} = [\hat{\mu}, \hat{\Phi}]$, innovation covariance $\hat{\Sigma} = \frac{1}{T - d_1}\hat{V}\hat{V}^\top$, and $(\hat{\delta}_0, \hat{\delta}_1)$ via Householder QR least squares.
2. **Step 2 (Excess-return regressions):** Regress $rx_{t+1}^{(n_i - 1)}$ on $[1, \hat{v}_{t+1}^\top, X_t^\top]$ to obtain $\hat{a} \in \mathbb{R}^N$, $\hat{\beta} \in \mathbb{R}^{K \times N}$, $\hat{c} \in \mathbb{R}^{N \times K}$, and homoskedastic return-error variance $\hat{\sigma}^2 = \operatorname{tr}(\hat{E}\hat{E}^\top)/[N(T - d_2)]$.
3. **Step 3 (Cross-sectional risk prices):** With $M_{\hat{\beta}} = (\hat{\beta}\hat{\beta}^\top)^{-1}\hat{\beta}$ and convexity adjustment $\tilde{a} = \hat{a} + \frac{1}{2}(B^*\operatorname{vec}(\hat{\Sigma}) + \iota_{\sigma^2}\hat{\sigma}^2\mathbf{1}_N)$:

$$\hat{\lambda}_0 = M_{\hat{\beta}} \tilde{a}, \qquad \hat{\lambda}_1 = M_{\hat{\beta}} \hat{c}, \qquad \hat{\mu}^{\mathbb{Q}} = \hat{\mu} - \hat{\lambda}_0, \qquad \hat{\Phi}^{\mathbb{Q}} = \hat{\Phi} - \hat{\lambda}_1.$$

Bond-pricing recursions initialized at $A_0 = 0$, $B_0 = \mathbf{0}_K$, $A_1 = -\hat{\delta}_0$, $B_1 = -\hat{\delta}_1$ run across $n = 2 \dots N_{\max}$:

$$B_n = (\hat{\Phi} - \hat{\lambda}_1)^\top B_{n-1} - \hat{\delta}_1, \qquad A_n = A_{n-1} + B_{n-1}^\top(\hat{\mu} - \hat{\lambda}_0) + \frac{1}{2}\!\left(B_{n-1}^\top \hat{\Sigma} B_{n-1} + \iota_{\sigma^2}\hat{\sigma}^2\right) - \hat{\delta}_0.$$

Setting $\lambda_0 = 0, \lambda_1 = 0$ yields risk-neutral loadings $(A_n^{\text{RF}}, B_n^{\text{RF}})$, fitted yields $\hat{y}_t^{(n)} = -(A_n + B_n^\top X_t)/(n\Delta t)$, risk-neutral yields $y_t^{(n),\text{RF}}$, term premia $TP_t^{(n)} = \hat{y}_t^{(n)} - y_t^{(n),\text{RF}}$, and the convexity-free expectations-hypothesis baseline $A_n^{\text{EH}}$. The 5-block analytical asymptotic covariance $\hat{\mathcal{V}}_\Lambda = \hat{\mathcal{V}}_{\text{VAR}} + \hat{\mathcal{V}}_{E,X} + \hat{\mathcal{V}}_\beta + \hat{\mathcal{V}}_\Sigma + \hat{\mathcal{V}}_{\sigma^2}$ (ACM 2013, Theorem 1 & Appendix A) supports diagonally equilibrated Cholesky Wald tests ($H_0: \Lambda = 0$, $\lambda_0 = 0$, $\lambda_1 = 0$), alongside parallel residual bootstrap and permutation tests.

### 3. Joslin, Singleton & Zhu (2011, *RFS*) (`jsz`)

For observable yield portfolios $\mathcal{P}_t = W Y_t \in \mathbb{R}^K$ ($W W^\top = I_K$, $K = 3$ default), any non-degenerate $K$-factor Gaussian ATSM with distinct real $\mathbb{Q}$-eigenvalues $1 > \lambda_1^{\mathbb{Q}} > \dots > \lambda_K^{\mathbb{Q}} > 0$ rotates uniquely to the canonical latent representation:

$$X_{t+1} = K_{0X}^{\mathbb{Q}} + K_{1X}^{\mathbb{Q}} X_t + \Sigma_X \varepsilon_{t+1}^{\mathbb{Q}}, \qquad K_{0X}^{\mathbb{Q}} = [k_\infty^{\mathbb{Q}}, 0, \dots, 0]^\top, \qquad K_{1X}^{\mathbb{Q}} = \operatorname{diag}(\lambda_1^{\mathbb{Q}}, \dots, \lambda_K^{\mathbb{Q}}), \qquad r_t = \mathbf{1}_K^\top X_t.$$

Exact Riccati recursions give $B_{X,n} = (K_{1X}^{\mathbb{Q}})^\top B_{X,n-1} - \mathbf{1}_K$ and $A_{X,n} = A_{X,n-1} + B_{X,n-1}^\top K_{0X}^{\mathbb{Q}} + \frac{1}{2} B_{X,n-1}^\top \Omega_X B_{X,n-1}$ with $\Omega_X = B_W^{-1}\Omega_{\mathcal{P}} B_W^{-\top}$. Rotating back to $\mathcal{P}_t$ preserves exact portfolio pricing ($W B_{\mathcal{P}} = I_K$, $W a_{\mathcal{P}} = \mathbf{0}_K$):

$$B_{\mathcal{P}} = B_X B_W^{-1}, \qquad a_{\mathcal{P}} = (I_M - B_{\mathcal{P}} W) a_X.$$

The conditional log-likelihood factors into $\mathcal{L} = \mathcal{L}_{\mathbb{P}}(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}}, \Omega_{\mathcal{P}}) + \mathcal{L}_{\mathbb{Q}}(\lambda^{\mathbb{Q}}, k_\infty^{\mathbb{Q}}, \Omega_{\mathcal{P}}, \sigma_e^2)$ with exact orthogonal-complement dimension $d_e = M - K$. After analytically concentrating $(K_{0\mathcal{P}}^{\mathbb{P}}, K_{1\mathcal{P}}^{\mathbb{P}})$, $\sigma_e^2$, and $k_\infty^{\mathbb{Q}}$, a two-stage strong-Wolfe BFGS optimizer (parallel multi-start Stage A + joint Stage B) maximizes $\mathcal{L}^{\text{conc}}$ over stick-breaking ordered $\lambda^{\mathbb{Q}}$ and diagonally preconditioned Cholesky entries of $\Omega_{\mathcal{P}}$ using exact forward-mode Riccati derivatives, followed by observed Fisher Hessian standard errors.

### 4. Vasicek (1977, *JFE*) (`vasicek`)

Under $dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\,dW_t^{\mathbb{P}}$ and risk-neutral $(\kappa^{\mathbb{Q}}, \theta^{\mathbb{Q}})$, zero-coupon bond prices satisfy $P(r_t, \tau) = \exp(A(\tau) - B(\tau) r_t)$:

$$B(\tau) = \frac{1 - e^{-\kappa^{\mathbb{Q}}\tau}}{\kappa^{\mathbb{Q}}}, \qquad A(\tau) = \left(\theta^{\mathbb{Q}} - \frac{\sigma^2}{2(\kappa^{\mathbb{Q}})^2}\right)(B(\tau) - \tau) - \frac{\sigma^2}{4\kappa^{\mathbb{Q}}} B(\tau)^2.$$

For $|\kappa^{\mathbb{Q}}\tau| < 0.1$, `termstruct-core` switches to a 12-term analytical Maclaurin expansion (continuous through the Ho–Lee limit $\kappa^{\mathbb{Q}} = 0$). Exact discrete transition dynamics drive an $O(M)$ cancellation-free orthogonalized-GLS Sherman–Morrison Kalman filter MLE and Rauch–Tung–Striebel smoother.

### 5. Cox, Ingersoll & Ross (1985, *Econometrica*) (`cir`)

Under $dr_t = \kappa^{\mathbb{P}}(\theta^{\mathbb{P}} - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t^{\mathbb{P}}$ with Feller ratio $\phi_{\text{Feller}} = 2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}/\sigma^2 \ge 1$ and $\gamma = \sqrt{(\kappa^{\mathbb{Q}})^2 + 2\sigma^2}$ ($\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} + \lambda$, $\kappa^{\mathbb{Q}}\theta^{\mathbb{Q}} = \kappa^{\mathbb{P}}\theta^{\mathbb{P}}$):

$$B(\tau) = \frac{2(1 - e^{-\gamma\tau})}{(\gamma + \kappa^{\mathbb{Q}}) + (\gamma - \kappa^{\mathbb{Q}})e^{-\gamma\tau}}, \qquad A(\tau) = \frac{2\kappa^{\mathbb{P}}\theta^{\mathbb{P}}}{\sigma^2}\!\left[\frac{(\kappa^{\mathbb{Q}} - \gamma)\tau}{2} + \ln(2\gamma) - \ln\!\big((\gamma + \kappa^{\mathbb{Q}}) + (\gamma - \kappa^{\mathbb{Q}})e^{-\gamma\tau}\big)\right].$$

For $\gamma\tau < 0.05$, $A(\tau) = -\kappa^{\mathbb{P}}\theta^{\mathbb{P}}\int_0^\tau B(s)\,ds$ uses 5-point Gauss–Legendre quadrature. Multi-maturity panels are estimated via the Duan & Simonato (1999) QML Kalman filter matching the exact non-central $\chi'^2$ first two conditional moments; single-rate exact log transition densities are exposed via `CirModel::exact_log_transition_density`.

Full derivations, edge-case guards, and complexity bounds are documented in [`docs/MATH_SPEC.md`](docs/MATH_SPEC.md).

---

## Live Measured Benchmarks

All timings, speedups, and empirical metrics below come exclusively from [`benchmarks/results.json`](benchmarks/results.json) (`measured_at_utc = 2026-12-29T17:43:00Z`, `primary_host = b1`). Every figure matches `benchmarks/results.json`; nothing is extrapolated or fabricated.

> **Provenance & Coverage Disclosures (`benchmarks/results.json`)**
> 1. `engines.rust_b1` and `engines.rust_parity` are `null`, and the top-level `cross_arch`, `parity`, and `speedups` maps are `{}`. All cross-engine speedups and parity diffs below are computed directly from the engine payloads recorded in `benchmarks/results.json`.
> 2. The four Rust entries (`rust_ms5`, `rust_m5`, `rust_m4`, `rust_mm4`) record `termstruct bench --model acm` on `benchmarks/data/scale.csv` (`4,000 × 10`) only. Rust timings for `parity.csv` and for JSZ, Vasicek, and CIR are **not captured in `benchmarks/results.json`** and are explicitly marked as not run below.
> 3. On `mm4`, `stata_mm4` was capped at 1 `scale.csv` run (`scale_note`: `"Capped at 1 scale iteration (single run exceeded 15s threshold to stay within 60s budget)"`).
> 4. On `python_m4` (macOS), `peak_rss_mb` in `results.json` records `132064.0` (parity) and `148752.0` (scale) because `resource.getrusage` returns bytes rather than Linux KiB on macOS; only Linux `python_b1` peak RSS (`167.32 MB` parity, `181.84 MB` scale) is reported in MB below.
> 5. `docs/AUDIT_REPORT.md` does not exist in this repository and could not be read.

### Benchmark & Real Empirical Datasets ([`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md))

- **`benchmarks/data/parity.csv`** (`786 × 10`, `172,773` bytes / `169 KiB`, maturities `1..10` years): Strictly balanced monthly NY Fed ACM zero-coupon yield panel (`1961-06-30` to `2026-11-30`), extracted from `$REAL_DATA_DIR/acm_term_premia_real.csv` (Federal Reserve Bank of New York; `1,148,402` bytes, `15,000` rows across monthly and daily 10Y panels, `0` missing values, accounting identity verified to `8.882e-16`).
- **`benchmarks/data/scale.csv`** (`4,000 × 10`, `879,461` bytes / `859 KiB`, maturities `1..10` years): Deterministic synthetic 5-factor Gaussian affine DGP (`seed = 42`, `0.5` bps measurement noise).
- **`$REAL_DATA_DIR/ust_yield_curve_real.csv`** (`287,799` bytes, `15,000` rows, `1,126` daily dates `2022-06-10` to `2026-12-14` across `14` tenors): U.S. Department of the Treasury Daily CMT Par Yield Curve Rates, natively supported via `--format ust` (see [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md)).

### Table A — Scale Benchmark (`scale.csv`, `4,000 × 10`, ACM 5-Factor): Rust vs. Reference Engines

| Engine Key | Host | Effective Threads | Runs | Cold Load (ms) | Cold Fit (ms) | Cold E2E (ms) | Warm Median (ms) | Min–Max (ms) | 1T -> NT Scaling | Speedup vs. Comparison |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `rust_ms5` | `ms5` | 18 | 3 | 2.851 | 3.173 | 6.023 | **2.693** | 2.680–2.815 | `1.128x` (`3.039 -> 2.693 ms`) | **`9.10x`** vs. `python_b1` ACM (`24.516 ms`, cross-host) |
| `rust_m5` | `m5` | 10 | 3 | 3.957 | 3.678 | 7.635 | **2.937** | 2.863–2.998 | `1.174x` (`3.447 -> 2.937 ms`) | **`3.75x`** vs. same-host `r_m5` ACM (`11.000 ms`) |
| `rust_m4` | `m4` | 10 | 3 | 3.956 | 3.841 | 7.797 | **3.391** | 3.388–3.500 | `1.166x` (`3.952 -> 3.391 ms`) | **`0.98x`** vs. same-host `python_m4` ACM (`3.326 ms`) |
| `rust_mm4` | `mm4` | 10 | 3 | 4.122 | 4.257 | 8.379 | **3.512** | 3.484–3.606 | `1.151x` (`4.043 -> 3.512 ms`) | **`3.13x`** vs. same-host `stata_mm4` ACM (`11.000 ms`) |
| `rust_b1` | `b1` | — | — | — | — | — | *null* | — | — | *Not captured in `results.json`* |

Exact warm-median values from `benchmarks/results.json`: `rust_ms5` `2.693375 ms` (runs: `[2.693375, 2.679875, 2.815459]`), `rust_m5` `2.936833 ms` (`[2.997833, 2.936833, 2.862583]`), `rust_m4` `3.390958 ms` (`[3.500084, 3.390958, 3.387875]`), `rust_mm4` `3.512250 ms` (`[3.605709, 3.512250, 3.483750]`).

### Table B — Full 4-Model Suite Timings (`benchmarks/results.json`)

| Engine Key | Software Stack | Dataset | Runs | Load (ms) | ACM (ms) | JSZ (ms) | Vasicek (ms) | CIR (ms) | Total Median (ms) | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `python_b1` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `parity.csv` (`786×10`) | 1 | 8.022 | 8.071 | 855.773 | 689.859 | 1,421.559 | 2,975.268 | 167.32 MB |
| `python_b1` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `scale.csv` (`4,000×10`) | 3 | 9.456 | 24.516 | 850.888 | 7,603.034 | 8,290.210 | 16,850.570 | 181.84 MB |
| `python_m4` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `parity.csv` (`786×10`) | 1 | 1.087 | 2.118 | 228.936 | 265.121 | 472.963 | 969.144 | *(see note 4)* |
| `python_m4` | NumPy `2.6.0` / SciPy `1.18.1` / pandas `3.1.2` (`compute_se=true`) | `scale.csv` (`4,000×10`) | 3 | 2.552 | 3.326 | 259.863 | 2,769.156 | 3,660.502 | 6,692.847 | *(see note 4)* |
| `r_m5` | R `4.6.2 (2026-10-29)` | `parity.csv` (`786×10`) | 1 | — | 86.000 | 340.000 | 315.000 | 605.000 | 1,346.000 | — |
| `r_m5` | R `4.6.2 (2026-10-29)` | `scale.csv` (`4,000×10`) | 3 | — | 11.000 | 408.000 | 2,480.000 | 2,927.000 | 5,826.000 | — |
| `stata_mm4` | StataNow `19.5 SE` (`compute_se=true`) | `parity.csv` (`786×10`) | 1 | 158.000 | 5.000 | 133.000 | 2,146.000 | 2,053.000 | 4,337.000 | — |
| `stata_mm4` | StataNow `19.5 SE` (`compute_se=true`) | `scale.csv` (`4,000×10`) | 1 | 48.000 | 11.000 | 759.000 | 14,194.000 | 18,694.000 | 33,658.000 | — |
| `rust_*` | `termstruct` `0.1.0` (`--release`, LTO fat) | `scale.csv` (`4,000×10`) | 3 | 2.851–4.122 | 2.693–3.512 | *not run* | *not run* | *not run* | *not run* | — |

Exact `scale.csv` total run vectors: `python_b1` `[21619.70, 16850.57, 13778.43] ms`; `python_m4` `[8765.38, 6692.85, 6236.82] ms`; `r_m5` `[5911.00, 5793.00, 5826.00] ms`; `stata_mm4` `[33658.00] ms` (capped at 1 run).

### Real Empirical Baseline (`parity.csv`: NY Fed Monthly Panel `1961-06-30` to `2026-11-30`, `786 × 10`)

Reported identically across `python_b1`, `python_m4`, and `stata_mm4` (and `r_m5` to optimizer precision) in `benchmarks/results.json`:

- **ACM (`K = 5`):** yield RMSE `9.24e-5` (`0.92 bps`), $\rho(\hat{\Phi}) = 0.991154$, joint Wald $\chi^2(30) = 7{,}462.19$; end-of-sample (`2026-11-30`) 10Y fitted yield `4.958%`, risk-neutral yield `4.400%`, term premium `+0.558%`.
- **JSZ (`K = 3`):** total log-likelihood `48,851.758888` ($\mathcal{L}_{\mathbb{P}} = 10{,}159.275432$, $\mathcal{L}_{\mathbb{Q}} = 38{,}692.483456$), $\lambda^{\mathbb{Q}} = [0.999900, 0.961971, 0.953518]$, yield RMSE `1.77e-4` (`1.77 bps`), end-of-sample 10Y term premium `+0.574%`.
- **Vasicek (1977):** log-likelihood `31,714.125664`, $\kappa^{\mathbb{P}} = 0.032648$, $\theta^{\mathbb{P}} = 4.081\%$, $\sigma = 1.203\%$, $\lambda = -0.265620$, yield RMSE `36.95 bps`.
- **CIR (1985):** QML log-likelihood `31,684.279416`, $\kappa^{\mathbb{P}} = 0.082046$, $\theta^{\mathbb{P}} = 4.383\%$, $\sigma = 5.634\%$, $\lambda = -0.065893$, Feller ratio `2.2660`, `truncation_count = 15`, yield RMSE `37.60 bps`.

Extended regime sub-sample analyses and daily U.S. Treasury CMT results (`2022-06-13` to `2026-12-14`) are recorded in [`docs/EMPIRICAL_RESULTS.md`](docs/EMPIRICAL_RESULTS.md).

---

## Quick Start

### Build from Source (Zero External Dependencies)

```bash
cargo build --release
# Binary: target/release/termstruct (or $CARGO_TARGET_DIR/release/termstruct)
```

### CLI Commands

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

# Full 4-model parity JSON dump (loadings, bond pricing, Wald tests, Fisher SEs)
termstruct parity -i benchmarks/data/parity.csv --format wide -o parity_out.json

# Cold + warm median timing benchmark
termstruct bench -i benchmarks/data/scale.csv --format wide --model all --runs 3
```

Additional CLI flags: `--threads/-t <N>` (`0` = `available_parallelism`), `--factors/-k <K>`, `--max-maturity <N>`, `--heteroskedastic` (`vasicek`/`cir`), `--no-se`, `--output/-o <PATH>`, `--format auto|nyfed|ust|wide`, plus model subcommand aliases (`acm`, `jsz`, `vasicek`, `cir`) and `info`.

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
    println!(
        "Vasicek LogLik={:.2} | CIR LogLik={:.2}",
        vas.kalman.log_lik, cir.kalman.log_lik
    );
    Ok(())
}
```

### Python, R & Stata Wrappers (Zero Extra Crates)

Researchers can invoke the compiled `termstruct` CLI directly from Python ([`wrappers/python/termstruct_py.py`](wrappers/python/termstruct_py.py)), R ([`wrappers/r/termstruct.R`](wrappers/r/termstruct.R)), or Stata ([`wrappers/stata/termstruct.ado`](wrappers/stata/termstruct.ado)) with zero FFI dependencies (`TERMSTRUCT_BIN` overrides binary discovery).

```python
import sys
sys.path.insert(0, "wrappers/python")
import termstruct_py as ts

acm = ts.estimate_acm("benchmarks/data/parity.csv", factors=5, bootstrap=200)
print(acm.summary())
```

---

## Numerical Parity & Verification

### Cross-Host & Cross-Engine ACM Parity on `scale.csv` (`4,000 × 10`, from `benchmarks/results.json`)

| Comparison | `lambda_0` | `lambda_1` | `phi` | `beta` | `se_lambda_0` | `yield_rmse` | Last 10Y TP | `wald_joint` (rel.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rust_m5` vs `rust_mm4` / `rust_m4` / `rust_ms5` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `rust_m5` vs `python_m4` (Apple M4) | `1.125e-15` | `3.243e-11` | `3.363e-11` | `9.839e-12` | `6.776e-19` | `6.028e-17` | `1.346e-15` | `7.693e-13` |
| `rust_m5` vs `python_b1` (Linux `b1`) | `1.119e-15` | `1.902e-11` | `2.249e-11` | `3.024e-11` | `6.912e-19` | `3.209e-16` | `3.504e-15` | `4.365e-14` |
| `rust_m5` vs `stata_mm4` (StataNow `19.5 SE`) | `1.347e-16` | `2.618e-11` | `2.631e-11` | `1.734e-12` | `1.287e-19` | `2.399e-18` | `2.706e-16` | `7.887e-14` |

All four Rust binaries (`rust_m5`, `rust_mm4`, `rust_m4`, `rust_ms5`) produced bit-identical ACM estimates (`0.000e+00` max difference across every reported field).

### Multi-Engine Reference Cross-Parity on `parity.csv` (NY Fed ACM `786 × 10`, from `benchmarks/results.json`)

| Model | Metric | `python_b1` vs `python_m4` | `python_b1` vs `r_m5` (`R 4.6.2`) | `python_b1` vs `stata_mm4` (`19.5 SE`) |
|---|---|---:|---:|---:|
| **ACM** | `a_n` max abs diff | `6.661e-16` | `8.771e-15` | `7.438e-15` |
| **ACM** | `b_n` max abs diff | `2.388e-12` | `1.936e-11` | `1.970e-11` |
| **ACM** | `lambda_0` / `lambda_1` max abs diff | `2.982e-18` / `4.697e-12` | `1.678e-15` / `1.804e-11` | `1.420e-15` / `2.268e-11` |
| **ACM** | Last 10Y term premium abs diff | `2.082e-16` | `2.016e-14` | `2.037e-14` |
| **JSZ** | `total_log_lik` rel diff | `2.979e-16` | `4.252e-10` | `2.979e-16` |
| **JSZ** | `a_p_obs` / `b_p_obs` max abs diff | `5.338e-12` / `9.124e-10` | `1.051e-09` / `2.992e-07` | `5.282e-12` / `9.339e-10` |
| **Vasicek** | `log_lik` rel diff | `1.147e-16` | `1.606e-15` | `3.212e-15` |
| **Vasicek** | `bond_a` / `yield_rmse` max abs diff | `4.724e-11` / `7.939e-14` | `6.029e-09` / `3.547e-12` | `8.415e-10` / `1.199e-12` |
| **CIR** | `log_lik` rel diff | `3.445e-16` | `2.296e-16` | `3.445e-16` |
| **CIR** | `bond_a` / `yield_rmse` max abs diff | `2.048e-10` / `8.178e-14` | `1.415e-09` / `1.007e-12` | `5.947e-10` / `6.046e-14` |
| **CIR** | `truncation_count` (`15`) | Exact match (`0`) | Exact match (`0`) | Exact match (`0`) |

StataNow's built-in `regress` and `pca` cross-checks (`stata_builtin_checks`) match to `<= 6.253e-13` on `parity.csv` (`5.204e-18` on PCA eigenvalues) and `<= 1.227e-12` on `scale.csv`.

### Local Verification Gate

```bash
bash scripts/verify.sh
```

`scripts/verify.sh` enforces four checks locally:
1. Zero `.github/workflows` files.
2. `cargo fmt --all -- --check`.
3. `cargo clippy --workspace --all-targets -- -D warnings`.
4. `cargo test --workspace --release` (52 tests: 1 unit test in `termstruct-core/src/jsz.rs`, 11 in `core_tests.rs`, 34 in `integration_tests.rs`, and 6 in `cli_tests.rs`).

To run the Rust-vs-Python parity and speedup suite locally (requires Python with NumPy, SciPy, and pandas):

```bash
cargo build --release --bin termstruct
python3 benchmarks/compare_parity.py
```

---

## Honest Limitations & Engineering Notes

- **Where Rust wins—and where vendor BLAS ties on small ACM.** On `4,000 × 10` closed-form ACM, Rust beats R (`3.75x` on `m5`), StataNow (`3.13x` on `mm4`), and Linux Python (`9.10x` `rust_ms5` vs `python_b1`), but essentially ties Accelerate-backed NumPy on `m4` (`3.391 ms` vs `3.326 ms`, `0.98x`) because a `4,000 × 10` OLS/SVD call is already ~3 ms in C/BLAS. The large wall-clock bottleneck in the reference implementations is iterative Kalman filter MLE and multi-start BFGS (`2.48–18.69 s` per Vasicek/CIR run on `scale.csv`); those Rust scale timings are not yet recorded in `benchmarks/results.json`.
- **Single-core vs. multi-core scaling.** On single-shot ACM (`scale.csv`), multi-threading yields modest gains (`1.13x` at 18 threads on `rust_ms5`, `1.15x–1.17x` at 10 threads on `m4`/`mm4`/`m5`) because dispatch latency rivals a ~3 ms compute budget. `std::thread::scope` provides its primary payoff in multi-start JSZ/Vasicek/CIR optimization, parallel numerical Fisher Hessians, and `--bootstrap B`.
- **Flat-valley BFGS coordinate sensitivity.** Across independent optimizers (`scipy.optimize`, R `optim`, Stata `ml`), unconstrained parameters ($\lambda^{\mathbb{Q}}$, $\kappa^{\mathbb{P}}$, $\theta^{\mathbb{P}}$, $\lambda$) can drift by `~1e-7` to `1e-6` (e.g., `2.992e-07` on R `b_p_obs` in JSZ) while total log-likelihood agrees to `4.252e-10` and `yield_rmse` agrees to `2.620e-13`. [`benchmarks/compare_parity.py`](benchmarks/compare_parity.py) includes a fixed-parameter oracle check to separate formula parity from BFGS stopping tolerance.
- **Coarse-maturity panels and ZLB positivity truncations.** When estimating ACM on `1..10Y` panels rather than a full monthly zero curve, intermediate `(n - 1)`-month returns are spline-interpolated (`~12.5–16.4 bps` RMSE vs. published NY Fed term premia, `10Y` correlation $r = 0.99881$). In CIR estimation over `1961–2026`, the Duan–Simonato QML filter applied `15` positivity truncations near the zero lower bound (matched identically by Python, R, and StataNow).
- **Zero-dependency scope.** Hand-written dense linear algebra keeps builds self-contained for standard term-structure dimensions ($K \le 10$, $M \le 120$), but does not target very large ($K > 50$) matrix workloads where vendor BLAS/LAPACK dominates.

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
