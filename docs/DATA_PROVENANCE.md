# Empirical Data Provenance

This document records the authoritative public sources, schemas, sample spans, and integrity checks for the real empirical datasets used to validate and benchmark `termstruct-rs`.

All empirical CSVs are sourced from the FinObservatory public-data parquet mirror (`b1/finobservatory/data/parquet/`) staged in `$REAL_DATA_DIR` (`/tmp/rust-econ-fleet/real_data`). Raw data files in `benchmarks/data/*.csv` are gitignored so the repository stays compact (< 2 MB limit).

---

## 1. NY Fed ACM Term Premia & Fitted Zero-Coupon Yields

- **Staged File:** `$REAL_DATA_DIR/acm_term_premia_real.csv`
- **Upstream Parquet:** `b1/finobservatory/data/parquet/acm_term_premia.parquet`
- **Primary Agency Source:** Federal Reserve Bank of New York — Treasury Term Premia (Adrian, Crump, and Moench, 2013), published at `newyorkfed.org/research/data_indicators/term-premia-tabs`.
- **File Size:** 1,148,402 bytes
- **Total Data Rows:** 15,000 (0 empty or `NaN` cells)
- **Columns:** `freq, date, maturity_yr, fitted_yield_pct, term_premium_pct, exp_short_rate_pct`
- **Units:** Percentage points per annum (divide by `100.0` for decimal continuously compounded yields).
- **Sub-panels:**
  - `freq = "monthly"`: **7,860 rows** — strictly balanced panel of **786 monthly end-of-month dates** from `1961-06-30` to `2026-11-30` across **10 integer maturities** (`1, 2, 3, 4, 5, 6, 7, 8, 9, 10` years, i.e., `12, 24, ..., 120` months).
  - `freq = "daily"`: **7,140 rows** — daily observations from `1998-06-05` to `2026-12-24` at maturity `10` years.
- **Verified Accounting Identity:** Across all 15,000 rows,
  $$\max_i \left|\text{fitted\_yield\_pct}_i - \left(\text{term\_premium\_pct}_i + \text{exp\_short\_rate\_pct}_i\right)\right| = 8.882 \times 10^{-16}.$$

---

## 2. US Treasury Constant Maturity Yield Curve

- **Staged File:** `$REAL_DATA_DIR/ust_yield_curve_real.csv`
- **Upstream Parquet:** `b1/finobservatory/data/parquet/ust_yield_curve.parquet`
- **Primary Agency Source:** U.S. Department of the Treasury — Daily Treasury Par Yield Curve Rates (`home.treasury.gov/resource-center/data-chart-center/interest-rates`).
- **File Size:** 287,799 bytes
- **Total Data Rows:** 15,000 (0 empty or `NaN` cells)
- **Columns:** `date, tenor, yield_pct`
- **Units:** Percentage points per annum (divide by `100.0` for decimal rates).
- **Coverage:** **1,126 daily dates** from `2022-06-10` to `2026-12-14` across **14 tenors**:
  - Full 1,126-date coverage: `2Y`, `3Y`, `5Y`, `7Y`, `10Y`, `20Y`, `30Y`
  - 1,125-date coverage: `1M`, `2M`, `3M`, `6M`, `1Y`
  - Partial-span Treasury tenors (introduced mid-sample): `4M` (1,037 rows), `1.5M` (456 rows)

---

## 3. Usage in Benchmarks and Parity Suites

1. **Monthly 10-Maturity Empirical Panel (`acm_term_premia_real.csv`, `freq = monthly`):** Primary real-world validation panel (786 months × 10 maturities, 1961–2026) for ACM 3-step estimation, JSZ 3-factor canonical MLE, Vasicek Kalman MLE, and CIR QML Kalman MLE.
2. **Daily Treasury CMT Cross-Section (`ust_yield_curve_real.csv`):** Used for high-frequency short-end + long-end curve fitting (selecting the balanced core tenors `1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 20Y, 30Y` on dates with complete observations) and Vasicek/CIR daily Kalman filter tests.
3. **Deterministic Parity Fixtures:** Synthetic zero-noise and Gaussian-noise panels simulated from exact closed-form ACM, JSZ, Vasicek, and CIR data-generating processes using the crate's deterministic `Xoshiro256PlusPlus` generator so Rust vs. reference numerical parity can be verified to `< 1e-9` tolerance.
