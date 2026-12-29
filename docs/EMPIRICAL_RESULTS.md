# Empirical Public-Data Replication & Provenance Report (`termstruct-rs`)

This report documents live empirical estimations produced by the compiled pure-Rust `termstruct` CLI binary (`termstruct-cli` v`0.1.0`, zero external dependencies) against authoritative U.S. government and central-bank yield curve datasets staged in `$REAL_DATA_DIR`. Every table entry, standard error, log-likelihood, and timing figure below was generated dynamically by [`examples/real_data_analysis.py`](../examples/real_data_analysis.py) on `2026-12-29T17:16:34Z` (`Linux x86_64`, `16` threads).

---

## 1. Authoritative Agency Provenance & Dataset Integrity Audit

Two public fixed-income datasets from the fleet's FinObservatory parquet mirror (`b1/finobservatory/data/parquet/`) are directly applicable to affine term structure estimation and are both natively parsed by `termstruct-cli` (`--format nyfed` and `--format ust`):

| Field | Dataset A: NY Fed ACM Term Premia | Dataset B: U.S. Treasury Daily CMT Curve |
|---|---|---|
| **Primary Agency** | Federal Reserve Bank of New York (Research & Statistics Group) | U.S. Department of the Treasury (Office of Debt Management) |
| **Official Release** | Treasury Term Premia (Adrian, Crump & Moench, 2013), `newyorkfed.org/research/data_indicators/term-premia-tabs` | Daily Treasury Par Yield Curve Rates (CMT), `home.treasury.gov/resource-center/data-chart-center/interest-rates` |
| **Upstream Fleet Mirror** | `b1/finobservatory/data/parquet/acm_term_premia.parquet` | `b1/finobservatory/data/parquet/ust_yield_curve.parquet` |
| **Staged CSV** | `$REAL_DATA_DIR/acm_term_premia_real.csv` | `$REAL_DATA_DIR/ust_yield_curve_real.csv` |
| **File Size & SHA-256** | `1,148,402` bytes (`78b474b7710178a1...`) | `287,799` bytes (`5b7695a8695a1d8e...`) |
| **Total Data Rows / Missing** | `15,000` rows (`0` missing/`NaN`) | `15,000` rows (`0` missing/`NaN`) |
| **Dataset Vintage / Span** | Monthly: `1961-06-30` to `2026-11-30` (`786` dates); Daily 10Y: `1998-06-05` to `2026-12-24` (`7,140` dates) | Daily: `2022-06-10` to `2026-12-14` (`1,126` dates across `14` tenors) |
| **Balanced Panel Estimated** | `786 × 10` (`1Y..10Y` zero-coupon yields, monthly $\Delta t = 1/12$) | `1,125 × 10` (`3M..30Y` core CMT tenors, `2022-06-13` to `2026-12-14`, daily $\Delta t = 1/252$) |
| **Integrity Check** | Balanced 1Y–10Y = `True`; $\max |y^{\text{fit}} - (TP + y^{\text{EH}})| = 8.882e-16$ | 100% complete core 10-tenor cross-section on `1,125/1,126` dates (`2022-06-10` lacks short bills) |

### 1.1 Descriptive Summary of Real U.S. Treasury Yields (NY Fed Monthly Zero-Coupon Panel, 1961–2026)

| Series (Percentage Points, Annualized) | Mean | Std. Dev. | Min (Date) | Max (Date) | End-of-Sample (`2026-11-30`) |
|---|---:|---:|---:|---:|---:|
| 1-Year Zero Yield (`1Y`) | 4.795% | 3.237% | +0.061% (`2021-05-28`) | +16.101% (`1981-08-31`) | +4.622% |
| 2-Year Zero Yield (`2Y`) | 4.987% | 3.198% | +0.106% (`2021-01-29`) | +15.794% (`1981-09-30`) | +4.637% |
| 5-Year Zero Yield (`5Y`) | 5.403% | 3.012% | +0.236% (`2020-07-31`) | +15.195% (`1981-09-30`) | +4.729% |
| 10-Year Zero Yield (`10Y`) | 5.822% | 2.814% | +0.541% (`2020-07-31`) | +14.908% (`1981-09-30`) | +4.957% |
| 10Y–1Y Curve Slope | 1.028% | 1.190% | -3.264% (`1980-03-31`) | +3.795% (`1992-09-30`) | +0.335% |
| 10Y–2Y Curve Slope | 0.835% | 0.957% | -2.113% (`1980-03-31`) | +3.524% (`2008-10-31`) | +0.320% |
| Published NY Fed 10Y Expected Short Rate | 4.400% | 1.871% | +1.034% (`2011-07-29`) | +10.438% (`1981-08-31`) | +4.327% |
| Published NY Fed 10Y Term Premium | 1.423% | 1.342% | -1.378% (`2020-07-31`) | +5.206% (`1984-05-31`) | +0.630% |

### 1.2 Historical Benchmark Dates in the Published NY Fed Series

| Month-End | Historical Episode | 1Y Yield | 10Y Yield | 10Y–1Y Slope | Pub. 10Y Exp. Short Rate | Pub. 10Y Term Premium |
|---|---|---:|---:|---:|---:|---:|
| `1981-09-30` | Volcker Tightening Peak | 15.689% | 14.908% | -0.781% | 10.279% | +4.629% |
| `1984-05-31` | Post-Volcker Term Premium Peak | 11.865% | 13.588% | +1.722% | 8.382% | +5.206% |
| `2008-12-31` | Global Financial Crisis Flight-to-Quality | 0.381% | 2.899% | +2.518% | 1.439% | +1.460% |
| `2020-07-31` | COVID-19 ZLB Trough | 0.135% | 0.541% | +0.406% | 1.919% | -1.378% |
| `2023-10-31` | Post-COVID Tightening Sell-Off | 5.328% | 4.953% | -0.375% | 4.555% | +0.398% |
| `2026-11-30` | Latest Available Month-End | 4.622% | 4.957% | +0.335% | 4.327% | +0.630% |

---

## 2. Full-Sample Four-Model Replication (NY Fed Monthly Panel, `1961-06-30` to `2026-11-30`)

Executed directly via `termstruct estimate --input acm_term_premia_real.csv --format nyfed --model all` (total wall-clock for all four models including observed Fisher & Huber–White sandwich standard errors: `118.21 ms`, fit `110.35 ms`).

### 2.1 Cross-Model Fit, Likelihood, and Structural Summary (`T = 786`, `M = 10`)

| Model Specification | Factors ($K$) | Yield RMSE (bps) | Log-Likelihood / Wald | AIC | BIC | Key Real-Data Estimates |
|---|---:|---:|---:|---:|---:|---|
| **ACM (2013) 5-Factor** | 5 | **0.92** | $W_\Lambda = 7,462.19$ ($p < 10^{-300}$) | — | — | $\rho(\hat{\Phi}) = 0.99115$; `2026-11-30` 10Y: yield `4.958%`, RF `4.400%`, TP `+0.558%` |
| **ACM (2013) 3-Factor** | 3 | 2.55 | $W_\Lambda = 47.35$ ($p = 4.05e-06$) | — | — | $\rho(\hat{\Phi}) = 0.99128$; `2026-11-30` 10Y: yield `4.955%`, RF `4.382%`, TP `+0.573%` |
| **JSZ (2011) 3-Factor MLE** | 3 | **1.77** | `48,851.76` ($\mathcal{L}_{\mathbb{P}} = 10,159.28$, $\mathcal{L}_{\mathbb{Q}} = 38,692.48$) | `-97,657.52` | `-97,550.21` | $\lambda^{\mathbb{Q}} = [0.999900, 0.961971, 0.953518]$; `2026-11-30` 10Y TP `+0.574%` (`ConvergedObjective`, `18` iters) |
| **Vasicek (1977) Kalman MLE** | 1 | 36.95 | `31,714.13` | `-63,418.25` | `-63,394.92` | $\kappa^{\mathbb{P}} = 0.032648$, $\theta^{\mathbb{P}} =$ `4.081%`, $\sigma =$ `1.203%`, $\lambda = -0.265620$ (`ConvergedObjective`) |
| **CIR (1985) QML Unconstrained** | 1 | 37.60 | `31,684.28` | `-63,358.56` | `-63,335.22` | $\kappa^{\mathbb{P}} = 0.082046$, $\theta^{\mathbb{P}} =$ `4.383%`, $\sigma =$ `5.634%`, $\lambda = -0.065893$, Feller `2.2660`, truncations `15` |
| **CIR (1985) QML Feller-Enforced** | 1 | 37.60 | `31,684.28` | `-63,358.56` | `-63,335.22` | $\kappa^{\mathbb{P}} = 0.082046$, $\theta^{\mathbb{P}} =$ `4.383%`, $\sigma =$ `5.634%`, Feller `2.2660`, truncations `15` |

### 2.2 Replication Accuracy Against Published NY Fed ACM Term Premia (`1Y`–`10Y`, `T = 786`)

The native `--format nyfed` loader validates `termstruct-rs` ACM-5 outputs directly against the official NY Fed published `term_premium_pct` and `exp_short_rate_pct` columns across all 786 months. Small residual discrepancies (`12.47`–`16.39` bps TP RMSE across `1Y`–`10Y`, with 10Y correlation $r = 0.99881$) reflect estimating on the 10 published integer-year maturities (`1Y..10Y`) with cubic-spline reconstruction of `n-1` monthly excess returns rather than the proprietary Gurkaynak–Sack–Wright (GSW) daily parametric curve parameters used internally by the NY Fed.

| Maturity | ACM-5 TP Corr ($r$) | ACM-5 TP RMSE (bps) | ACM-5 RF Corr ($r$) | ACM-5 RF RMSE (bps) | ACM-3 TP Corr ($r$) | ACM-3 TP RMSE (bps) |
|---|---:|---:|---:|---:|---:|---:|
| `1Y` | 0.94400 | 16.39 | 0.99887 | 18.49 | 0.90440 | 19.87 |
| `2Y` | 0.98693 | 15.77 | 0.99949 | 15.07 | 0.95945 | 22.46 |
| `3Y` | 0.99503 | 13.69 | 0.99968 | 14.07 | 0.98419 | 19.77 |
| `4Y` | 0.99646 | 13.20 | 0.99977 | 13.63 | 0.99296 | 17.11 |
| `5Y` | 0.99690 | 13.43 | 0.99982 | 13.38 | 0.99592 | 15.54 |
| `6Y` | 0.99739 | 13.53 | 0.99985 | 13.20 | 0.99694 | 14.90 |
| `7Y` | 0.99796 | 13.27 | 0.99987 | 13.04 | 0.99728 | 14.89 |
| `8Y` | 0.99841 | 12.86 | 0.99989 | 12.90 | 0.99737 | 15.23 |
| `9Y` | 0.99868 | 12.57 | 0.99990 | 12.77 | 0.99735 | 15.75 |
| `10Y` | 0.99881 | 12.47 | 0.99991 | 12.64 | 0.99728 | 16.35 |

### 2.3 ACM-5 Market Prices of Risk ($\lambda_0$), Asymptotic SEs, and Residual Bootstrap (`B = 200`)

Joint Wald test of constant & time-varying risk prices ($H_0: \Lambda = 0$): $\chi^2(30) = 7,462.19$ ($p < 10^{-300}$); $H_0: \lambda_0 = 0$: $\chi^2(5) = 38.84$ ($p = 2.56e-07$); $H_0: \lambda_1 = 0$: $\chi^2(25) = 7,423.34$ ($p < 10^{-300}$). Full ACM-5 fit plus `200` parallel residual bootstrap draws completed in `17.92 ms` (`26.52 ms` end-to-end).

| Factor | $\hat{\lambda}_{0,k}$ | Analytical SE | $z$-stat | $p$-value | Bootstrap SE | Bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---|
| PC1 | `-7.723848e-04` | `3.7247e-04` | -2.07 | 0.0381 | `6.5525e-04` | [`-2.2721e-03`, `+5.9179e-04`] |
| PC2 | `+1.090360e-04` | `1.0626e-04` | +1.03 | 0.3048 | `1.2480e-04` | [`-1.5522e-04`, `+3.4925e-04`] |
| PC3 | `+6.571259e-06` | `4.0070e-05` | +0.16 | 0.8697 | `5.2922e-05` | [`-7.7946e-05`, `+1.1681e-04`] |
| PC4 | `-5.529204e-06` | `1.3719e-05` | -0.40 | 0.6869 | `1.7310e-05` | [`-4.1561e-05`, `+3.4398e-05`] |
| PC5 | `-2.106666e-06` | `3.5785e-07` | -5.89 | 3.93e-09 | `5.5515e-07` | [`-3.1393e-06`, `-1.0400e-06`] |

### 2.4 Short-Rate Kalman MLE Parameter Inference (Fisher vs. Huber–White Sandwich SEs, 1961–2026)

Because 1-factor pricing errors are strongly serially correlated across maturities and dates, Huber–White QMLE sandwich standard errors are materially wider than naive observed-Fisher standard errors on curvature and volatility parameters (e.g., `2.87×` wider on Vasicek $\hat{\kappa}^{\mathbb{P}}$):

| Model | Parameter | Point Estimate | Fisher SE | Huber–White Sandwich SE | Ratio (Sandwich / Fisher) |
|---|---|---:|---:|---:|---:|
| Vasicek (1977) | $\kappa^{\mathbb{P}}$ | `+0.032648` | `0.001083` | `0.003113` | 2.87× |
| Vasicek (1977) | $\theta^{\mathbb{P}}$ | `+0.040813` | `0.032735` | `0.023105` | 0.71× |
| Vasicek (1977) | $\sigma$ | `+0.012028` | `0.000384` | `0.000733` | 1.91× |
| Vasicek (1977) | $\lambda$ | `-0.265620` | `0.089101` | `0.063731` | 0.72× |
| Vasicek (1977) | $\sigma_e$ | `+0.003851` | `0.000032` | `0.000078` | 2.41× |
| CIR (1985) | $\kappa^{\mathbb{P}}$ | `+0.082046` | `0.028061` | `0.026980` | 0.96× |
| CIR (1985) | $\theta^{\mathbb{P}}$ | `+0.043827` | `0.014990` | `0.014473` | 0.97× |
| CIR (1985) | $\sigma$ | `+0.056336` | `0.001896` | `0.002675` | 1.41× |
| CIR (1985) | $\lambda$ | `-0.065893` | `0.028133` | `0.027355` | 0.97× |
| CIR (1985) | $\sigma_e$ | `+0.003895` | `0.000032` | `0.000080` | 2.48× |

---

## 3. Structural Stability Across U.S. Monetary Policy Regimes (NY Fed Monthly Sub-Panels)

Clean disjoint sub-panels are sliced on the fly from `acm_term_premia_real.csv` into an ephemeral temporary directory and estimated across all four model families (`termstruct estimate --format nyfed --model all`):

| Monetary Policy Regime | Span ($T$ months) | ACM-5 RMSE (bps) | ACM-5 $\rho(\hat{\Phi})$ | ACM-5 10Y TP Mean | NY Fed 10Y TP $r$ | JSZ-3 RMSE (bps) | Vasicek $\hat{\kappa}^{\mathbb{P}}$ / $\hat{\theta}^{\mathbb{P}}$ | CIR Feller / Trunc. |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Great Inflation & Volcker** | `1961-06-30`..`1984-12-31` (`283`) | 1.13 | 0.9889 | -0.072% | 0.9856 | 1.98 | `0.0181` / `6.885%` | `1.71` / `0` |
| **Great Moderation** | `1985-01-31`..`2007-12-31` (`276`) | 0.81 | 0.9784 | +2.396% | 0.8986 | 1.32 | `0.0363` / `5.956%` | `4.09` / `0` |
| **Post-GFC, ZLB & Tightening** | `2008-01-31`..`2026-11-30` (`227`) | 0.75 | 0.9774 | +0.778% | 0.9943 | 1.59 | `0.1286` / `2.235%` | `1.26` / `24` |

**Key empirical takeaways across regimes:** (1) Five-factor ACM and three-factor JSZ maintain sub-2 bps cross-sectional accuracy across every monetary regime, with ACM-5 tracking published NY Fed 10Y term premia at $r = 0.9856$ (Volcker era) and $r = 0.9943$ (Post-GFC/ZLB/Tightening). (2) Single-factor Vasicek long-run equilibrium short rate $\hat{\theta}^{\mathbb{P}}$ falls monotonically from `6.885%` (1961–1984) to `5.956%` (1985–2007) and `2.235%` (2008–2026), mirroring the secular decline in $r^*$. (3) CIR QML positivity truncations occur exclusively in the 2008–2026 ZLB regime (`24` truncations vs. `0` in 1961–2007).

---

## 4. High-Frequency Daily U.S. Treasury CMT Yield Curve (`2022-06-13` to `2026-12-14`)

Estimated directly on `$REAL_DATA_DIR/ust_yield_curve_real.csv` via `termstruct estimate --format ust` over the `1,125` balanced trading days with complete coverage across the 10 core Treasury CMT tenors (`3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y`).

### 4.1 2022–2026 Tightening & Yield-Curve Inversion Diagnostics

| Treasury Benchmark | Mean | Std. Dev. | Min (Date) | Max (Date) | Last (`2026-12-14`) |
|---|---:|---:|---:|---:|---:|
| 3-Month Bill (`3M`) | +4.483% | 0.835% | +1.590% (`2022-06-16`) | +5.630% (`2023-10-06`) | +4.390% |
| 2-Year Note (`2Y`) | +4.175% | 0.510% | +2.820% (`2022-07-05`) | +5.190% (`2023-10-17`) | +4.720% |
| 10-Year Note (`10Y`) | +4.156% | 0.477% | +2.600% (`2022-08-01`) | +5.310% (`2026-10-05`) | +4.860% |
| 30-Year Bond (`30Y`) | +4.458% | 0.566% | +2.920% (`2022-08-01`) | +5.670% (`2026-10-07`) | +5.240% |
| 10Y–2Y Spread | -0.019% | 0.489% | -1.080% (`2023-07-03`) | +0.740% (`2026-01-30`) | +0.140% |
| 10Y–3M Spread | -0.327% | 0.851% | -1.890% (`2023-06-01`) | +1.700% (`2022-06-13`) | +0.470% |

Over this 4.5-year sample, the 10Y–2Y curve was inverted on **`539` of `1,125` trading days (`47.9%`)**, and the 10Y–3M curve was inverted on **`621` days (`55.2%`)**.

### 4.2 Daily Vasicek & CIR Kalman MLE Estimates (`T = 1,125`, `M = 10`, $\Delta t = 1/252$)

| Specification | Log-Likelihood | AIC | BIC | Yield RMSE (bps) | $\hat{\kappa}^{\mathbb{P}}$ (Sand. SE) | $\hat{\theta}^{\mathbb{P}}$ (Sand. SE) | $\hat{\sigma}$ (Sand. SE) | $\hat{\lambda}$ | Feller / Trunc. | Fit (ms) |
|---|---:|---:|---:|---:|---|---|---|---|---|---:|
| **Vasicek (Homoskedastic)** | `46,062.80` | `-92,115.60` | `-92,090.47` | 39.67 | `0.6111` (`0.1038`) | `3.964%` (`0.764%`) | `0.784%` (`0.040%`) | `-0.2084` | — | 49.2 |
| **Vasicek (Heteroskedastic)** | `48,831.12` | `-97,634.25` | `-97,563.89` | 42.89 | `0.7968` (`0.0257`) | `4.217%` (`0.793%`) | `1.140%` (`0.125%`) | `+0.1340` | — | 281.7 |
| **CIR (Homoskedastic)** | `46,058.17` | `-92,106.34` | `-92,081.21` | 39.67 | `0.5682` (`0.1034`) | `4.545%` (`0.216%`) | `3.885%` (`0.206%`) | `+0.0421` | `34.23` / `0` | 104.5 |
| **CIR (Feller-Enforced)** | `46,058.17` | `-92,106.34` | `-92,081.21` | 39.67 | `0.5682` (`0.1123`) | `4.545%` (`0.472%`) | `3.885%` (`0.208%`) | `+0.0421` | `34.23` / `0` | 108.9 |
| **CIR (Heteroskedastic)** | `48,829.88` | `-97,631.76` | `-97,561.41` | 42.87 | `0.7107` (`0.1029`) | `4.492%` (`0.623%`) | `5.225%` (`0.507%`) | `+0.0828` | `23.39` / `0` | 321.6 |

### 4.3 Maturity-Specific Measurement Error Profile (`--heteroskedastic`, Daily UST CMT)

Allowing maturity-specific measurement error standard deviations (`--heteroskedastic`) increases the daily log-likelihood by **`+2,768.32`** in Vasicek and **`+2,771.71`** in CIR ($\text{LR} \approx 5,536.6$ on 9 additional variance parameters). The single latent short-rate factor anchors tightly onto the `1Y` tenor (`1.7` bps Vasicek, `2.0` bps CIR), while concentrating cross-sectional pricing errors at the inverted `3M` front end (`37.5` bps) and the `20Y`–`30Y` long end (`70.9`–`70.8` bps):

| Tenor | `3M` | `6M` | `1Y` | `2Y` | `3Y` | `5Y` | `7Y` | `10Y` | `20Y` | `30Y` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Vasicek $\hat{\sigma}_{e,m}$ (bps)** | 37.5 | 19.9 | 1.7 | 22.2 | 30.5 | 36.9 | 39.7 | 47.0 | 70.9 | 70.8 |
| **CIR $\hat{\sigma}_{e,m}$ (bps)** | 37.4 | 19.9 | 2.0 | 22.2 | 30.5 | 36.9 | 39.7 | 47.0 | 70.9 | 70.8 |

*Note on daily optimizer status:* On the strongly inverted 2022–2026 daily CMT sample, BFGS reports `LineSearchStalled` once the step-size reaches machine precision along the flat single-factor $(\kappa^{\mathbb{P}}, \lambda)$ ridge, while achieving identical 12-digit log-likelihood agreement between unconstrained and Feller-enforced CIR (`46,058.17`, Feller ratio `34.23 >> 1`, zero ZLB truncations).

---

## 5. Native Rust CLI Performance on Live Empirical Datasets

Measured directly via `termstruct bench` on the raw staged agency CSV files:

| Benchmark Workload | Panel Size | Warm Runs | Cold Load (ms) | Cold Fit (ms) | Cold E2E (ms) | Warm Median (ms) | Min–Max (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| NY Fed ACM (`--format nyfed --model acm -k 5`) | `786 × 10` | 5 | 7.89 | 4.14 | 12.03 | **3.32** | 3.24–3.38 |
| U.S. Treasury CMT (`--format ust --model vasicek`) | `1,125 × 10` | 3 | 5.86 | 49.81 | 55.67 | **48.34** | 48.29–62.93 |

---

## 6. Reproducibility

```bash
# 1. Build the zero-dependency pure-Rust release binary
cargo build --release

# 2. Re-run the complete real-data empirical replication and regenerate this report
REAL_DATA_DIR=/tmp/rust-econ-fleet/real_data python3 examples/real_data_analysis.py

# 3. Run local CI verification (format, clippy -D warnings, release tests, zero GH Actions)
bash scripts/verify.sh
```
