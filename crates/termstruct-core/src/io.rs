//! Zero-dependency streaming CSV reader, empirical dataset loaders, and RFC-8259 JSON serializer.
//!
//! Supports:
//! - Fast streaming [`CsvReader`] with typed `f64`, `i64`, and `&str` column accessors
//! - Wide-format yield panel CSVs (`date, m1, m2, ...`)
//! - NY Fed ACM empirical CSVs (`freq, date, maturity_yr, fitted_yield_pct, term_premium_pct, exp_short_rate_pct`)
//! - U.S. Treasury CMT yield curve CSVs (`date, tenor, yield_pct`)
//! - Structured zero-dependency [`JsonValue`] tree and compact/pretty serializers

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::rc::Rc;

use crate::acm::AcmResult;
use crate::cir::CirResult;
use crate::data::{Frequency, YieldPanel, YieldUnits};
use crate::error::{Result, TermstructError};
use crate::jsz::JszResult;
use crate::linalg::Matrix;
use crate::vasicek::VasicekResult;

// ============================================================================
// Fast Streaming CSV Reader
// ============================================================================

/// Parsed CSV row yielded by [`CsvReader`], providing typed `str`, `f64`, and `i64` accessors.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvRow {
    line_no: usize,
    fields: Vec<String>,
    headers: Rc<Vec<String>>,
}

impl CsvRow {
    /// One-based source line number in the CSV stream.
    #[inline]
    pub fn line_number(&self) -> usize {
        self.line_no
    }

    /// Number of fields in this row.
    #[inline]
    pub fn len(&self) -> usize {
        self.fields.len()
    }

    /// Returns `true` if the row contains zero fields.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Read-only slice of all parsed field strings.
    #[inline]
    pub fn fields(&self) -> &[String] {
        &self.fields
    }

    /// Looks up a zero-based column index by header name (case-insensitive).
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| TermstructError::ParseError {
                line: self.line_no,
                message: format!("unknown CSV column '{name}'"),
            })
    }

    /// Returns the trimmed string value at zero-based column `col`.
    pub fn get_str(&self, col: usize) -> Result<&str> {
        self.fields
            .get(col)
            .map(String::as_str)
            .ok_or_else(|| TermstructError::ParseError {
                line: self.line_no,
                message: format!(
                    "column index {col} out of bounds for row with {} columns",
                    self.fields.len()
                ),
            })
    }

    /// Returns the string value for column `name` (case-insensitive).
    pub fn get_str_by_name(&self, name: &str) -> Result<&str> {
        let idx = self.column_index(name)?;
        self.get_str(idx)
    }

    /// Parses a finite `f64` value at zero-based column `col`.
    pub fn get_f64(&self, col: usize) -> Result<f64> {
        let raw = self.get_str(col)?;
        let val: f64 = raw.parse().map_err(|_| TermstructError::ParseError {
            line: self.line_no,
            message: format!("invalid f64 '{raw}' at column {col}"),
        })?;
        if !val.is_finite() {
            return Err(TermstructError::ParseError {
                line: self.line_no,
                message: format!("non-finite f64 '{raw}' at column {col}"),
            });
        }
        Ok(val)
    }

    /// Parses a finite `f64` value for column `name` (case-insensitive).
    pub fn get_f64_by_name(&self, name: &str) -> Result<f64> {
        let idx = self.column_index(name)?;
        self.get_f64(idx)
    }

    /// Parses an optional finite `f64`, returning `Ok(None)` for empty or missing-value sentinels
    /// (`""`, `"NA"`, `"N/A"`, `"NaN"`, `"null"`, `"."`).
    pub fn get_optional_f64(&self, col: usize) -> Result<Option<f64>> {
        let raw = self.get_str(col)?;
        if raw.is_empty()
            || raw == "."
            || raw.eq_ignore_ascii_case("na")
            || raw.eq_ignore_ascii_case("n/a")
            || raw.eq_ignore_ascii_case("nan")
            || raw.eq_ignore_ascii_case("null")
        {
            return Ok(None);
        }
        self.get_f64(col).map(Some)
    }

    /// Parses a 64-bit signed integer `i64` at zero-based column `col`.
    pub fn get_i64(&self, col: usize) -> Result<i64> {
        let raw = self.get_str(col)?;
        raw.parse::<i64>().map_err(|_| TermstructError::ParseError {
            line: self.line_no,
            message: format!("invalid i64 '{raw}' at column {col}"),
        })
    }

    /// Parses a 64-bit signed integer `i64` for column `name` (case-insensitive).
    pub fn get_i64_by_name(&self, name: &str) -> Result<i64> {
        let idx = self.column_index(name)?;
        self.get_i64(idx)
    }
}

/// Zero-dependency streaming RFC-4180 CSV reader over any buffered input stream.
#[derive(Debug)]
pub struct CsvReader<R: BufRead> {
    reader: R,
    headers: Rc<Vec<String>>,
    line_buf: String,
    line_no: usize,
    enforce_column_count: bool,
}

impl CsvReader<BufReader<File>> {
    /// Opens a CSV file at `path` and parses its header line.
    pub fn from_path(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        Self::from_reader(BufReader::new(file))
    }
}

impl<R: BufRead> CsvReader<R> {
    /// Creates a streaming CSV reader from any [`BufRead`], consuming the first non-empty line
    /// as the column header row.
    pub fn from_reader(mut reader: R) -> Result<Self> {
        let mut buf = String::new();
        let mut line_no = 0usize;
        loop {
            buf.clear();
            let bytes = reader.read_line(&mut buf)?;
            if bytes == 0 {
                return Err(TermstructError::ParseError {
                    line: 1,
                    message: "empty CSV stream (missing header row)".into(),
                });
            }
            line_no += 1;
            let trimmed = buf.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            // Strip optional UTF-8 BOM
            let clean = match trimmed.strip_prefix('\u{feff}') {
                Some(s) => s,
                None => trimmed,
            };
            let headers = parse_csv_line(clean);
            if headers.is_empty() || (headers.len() == 1 && headers[0].is_empty()) {
                return Err(TermstructError::ParseError {
                    line: line_no,
                    message: "empty CSV header row".into(),
                });
            }
            return Ok(Self {
                reader,
                headers: Rc::new(headers),
                line_buf: String::with_capacity(256),
                line_no,
                enforce_column_count: true,
            });
        }
    }

    /// Configures whether rows with a column count differing from the header trigger a `ParseError`.
    pub fn with_enforce_column_count(mut self, enforce: bool) -> Self {
        self.enforce_column_count = enforce;
        self
    }

    /// Parsed header column names.
    #[inline]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Finds the zero-based index of a header column (case-insensitive).
    pub fn column_index(&self, name: &str) -> Result<usize> {
        self.headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(name))
            .ok_or_else(|| TermstructError::ParseError {
                line: 1,
                message: format!("missing required CSV column '{name}'"),
            })
    }

    /// Streams and parses the next non-empty CSV data row, returning `Ok(None)` at EOF.
    pub fn next_row(&mut self) -> Result<Option<CsvRow>> {
        loop {
            self.line_buf.clear();
            let bytes = self.reader.read_line(&mut self.line_buf)?;
            if bytes == 0 {
                return Ok(None);
            }
            self.line_no += 1;
            let trimmed = self.line_buf.trim_end_matches(['\r', '\n']);
            if trimmed.trim().is_empty() {
                continue;
            }
            let fields = parse_csv_line(trimmed);
            if self.enforce_column_count && fields.len() != self.headers.len() {
                return Err(TermstructError::ParseError {
                    line: self.line_no,
                    message: format!(
                        "expected {} columns, got {}",
                        self.headers.len(),
                        fields.len()
                    ),
                });
            }
            return Ok(Some(CsvRow {
                line_no: self.line_no,
                fields,
                headers: Rc::clone(&self.headers),
            }));
        }
    }
}

impl<R: BufRead> Iterator for CsvReader<R> {
    type Item = Result<CsvRow>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.next_row() {
            Ok(Some(row)) => Some(Ok(row)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}

// ============================================================================
// Empirical Dataset Records & Loaders
// ============================================================================

/// Single row parsed from the NY Fed ACM empirical CSV dataset.
#[derive(Debug, Clone, PartialEq)]
pub struct NyFedAcmRecord {
    /// Sampling frequency label (`"monthly"` or `"daily"`).
    pub freq: String,
    /// ISO-8601 observation date (`YYYY-MM-DD`).
    pub date: String,
    /// Maturity in whole years (`1..=10`).
    pub maturity_yr: usize,
    /// Model-fitted zero-coupon yield (percentage points per annum).
    pub fitted_yield_pct: f64,
    /// Estimated term premium (percentage points per annum).
    pub term_premium_pct: f64,
    /// Expected average short rate / risk-neutral yield (percentage points per annum).
    pub exp_short_rate_pct: f64,
}

/// Parsed NY Fed ACM monthly empirical bundle containing both fitted yields and published
/// reference decompositions (term premia and expected short rates) for validation.
#[derive(Debug, Clone, PartialEq)]
pub struct NyFedAcmDataset {
    /// Balanced panel of fitted zero-coupon yields (converted to decimal annualized yields).
    pub fitted_yields: YieldPanel,
    /// Published NY Fed term premia aligned to `fitted_yields` (decimal annualized).
    pub published_term_premia: YieldPanel,
    /// Published NY Fed expected short rates aligned to `fitted_yields` (decimal annualized).
    pub published_exp_short_rates: YieldPanel,
}

/// Parses a single CSV line handling RFC-4180 double-quoted fields and escaped quotes.
pub fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' && current.trim().is_empty() {
            current.clear();
            in_quotes = true;
        } else if ch == ',' {
            fields.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(ch);
        }
    }
    fields.push(current.trim().to_string());
    fields
}

/// Parses a standard Treasury tenor token (e.g., `"1M"`, `"1.5M"`, `"6M"`, `"2Y"`, `"10Y"`, `"30Y"`)
/// into maturity measured in years (`f64`).
pub fn parse_tenor_years(token: &str) -> Result<f64> {
    let trimmed = token.trim().to_ascii_uppercase();
    if let Some(num) = trimmed.strip_suffix('M') {
        let months: f64 = num.parse().map_err(|_| TermstructError::ParseError {
            line: 0,
            message: format!("invalid month tenor '{token}'"),
        })?;
        if !months.is_finite() || months <= 0.0 {
            return Err(TermstructError::InvalidMaturity(format!(
                "non-positive tenor '{token}'"
            )));
        }
        return Ok(months / 12.0);
    }
    if let Some(num) = trimmed.strip_suffix('Y') {
        let years: f64 = num.parse().map_err(|_| TermstructError::ParseError {
            line: 0,
            message: format!("invalid year tenor '{token}'"),
        })?;
        if !years.is_finite() || years <= 0.0 {
            return Err(TermstructError::InvalidMaturity(format!(
                "non-positive tenor '{token}'"
            )));
        }
        return Ok(years);
    }
    Err(TermstructError::ParseError {
        line: 0,
        message: format!("unrecognized tenor format '{token}' (expected <n>M or <n>Y)"),
    })
}

/// Parses a wide-format CSV column header into a maturity in years.
fn parse_header_maturity_years(header: &str) -> Result<f64> {
    let h = header.trim();
    let upper_raw = h.to_ascii_uppercase();
    let upper = upper_raw.trim_end_matches("_PCT");

    if let Ok(yrs) = upper.parse::<f64>() {
        if yrs.is_finite() && yrs > 0.0 {
            return Ok(yrs);
        }
    }
    if let Ok(yrs) = parse_tenor_years(upper) {
        return Ok(yrs);
    }

    // Explicit month prefixes: M12, M_12, MO_12, MONTH_12, MONTHS_12
    for pfx in ["MONTHS_", "MONTH_", "MO_", "M_", "M"] {
        if let Some(rest) = upper.strip_prefix(pfx) {
            if let Ok(months) = rest.parse::<f64>() {
                if months.is_finite() && months > 0.0 {
                    return Ok(months / 12.0);
                }
            }
            if let Ok(yrs) = parse_tenor_years(rest) {
                return Ok(yrs);
            }
        }
    }

    // Explicit year / generic yield prefixes: YIELD_10Y, YIELD_10, Y_10, Y10, YR_10, TAU_10, MAT_10
    for pfx in [
        "YIELD_", "YEARS_", "YEAR_", "YRS_", "YR_", "MAT_", "TAU_", "Y_", "Y",
    ] {
        if let Some(rest) = upper.strip_prefix(pfx) {
            if let Ok(yrs) = parse_tenor_years(rest) {
                return Ok(yrs);
            }
            if let Some(m_rest) = rest.strip_prefix('M') {
                if let Ok(months) = m_rest.trim_start_matches('_').parse::<f64>() {
                    if months.is_finite() && months > 0.0 {
                        return Ok(months / 12.0);
                    }
                }
            }
            if let Ok(years) = rest.trim_start_matches('_').parse::<f64>() {
                if years.is_finite() && years > 0.0 {
                    return Ok(years);
                }
            }
        }
    }

    Err(TermstructError::ParseError {
        line: 1,
        message: format!("cannot interpret wide-CSV maturity header '{header}'"),
    })
}

/// Loads a wide-format CSV yield panel (`date` column followed by numeric maturity columns).
pub fn load_wide_yield_csv(
    path: &Path,
    frequency: Frequency,
    units: YieldUnits,
) -> Result<YieldPanel> {
    let dt = frequency.dt_years()?;
    let mut csv = CsvReader::from_path(path)?;
    let headers = csv.headers().to_vec();
    if headers.len() < 2 {
        return Err(TermstructError::ParseError {
            line: 1,
            message: "wide yield CSV requires at least 2 columns (date + >=1 maturity)".into(),
        });
    }

    let mut raw_mats = Vec::with_capacity(headers.len() - 1);
    for col in headers.iter().skip(1) {
        raw_mats.push(parse_header_maturity_years(col)?);
    }
    let m = raw_mats.len();

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| raw_mats[a].total_cmp(&raw_mats[b]));
    let maturities_years: Vec<f64> = order.iter().map(|&idx| raw_mats[idx]).collect();

    let scale = match units {
        YieldUnits::DecimalAnnualized => 1.0,
        YieldUnits::PercentAnnualized => 0.01,
        YieldUnits::DecimalPerPeriod => 1.0 / dt,
    };

    let mut dates = Vec::new();
    let mut data = Vec::new();
    while let Some(row) = csv.next_row()? {
        dates.push(row.get_str(0)?.to_string());
        let mut row_vals = vec![0.0; m];
        for (j, rv) in row_vals.iter_mut().enumerate().take(m) {
            *rv = row.get_f64(j + 1)? * scale;
        }
        for &col_idx in &order {
            data.push(row_vals[col_idx]);
        }
    }

    let t_obs = dates.len();
    let yields = Matrix::from_row_major(t_obs, m, data)?;
    YieldPanel::new(dates, maturities_years, yields, frequency)
}

/// Loads the monthly balanced 10-maturity panel from the NY Fed ACM CSV
/// (`acm_term_premia_real.csv`).
pub fn load_nyfed_acm_monthly_csv(path: &Path) -> Result<NyFedAcmDataset> {
    let mut csv = CsvReader::from_path(path)?.with_enforce_column_count(false);
    let idx_freq = csv.column_index("freq")?;
    let idx_date = csv.column_index("date")?;
    let idx_mat = csv.column_index("maturity_yr")?;
    let idx_yield = csv.column_index("fitted_yield_pct")?;
    let idx_tp = csv.column_index("term_premium_pct")?;
    let idx_esr = csv.column_index("exp_short_rate_pct")?;
    let req_cols = [idx_freq, idx_date, idx_mat, idx_yield, idx_tp, idx_esr]
        .into_iter()
        .fold(0usize, usize::max)
        + 1;

    let mut rows_by_date: BTreeMap<String, BTreeMap<usize, (f64, f64, f64)>> = BTreeMap::new();
    let mut all_mats: BTreeSet<usize> = BTreeSet::new();

    while let Some(row) = csv.next_row()? {
        if row.len() < req_cols {
            return Err(TermstructError::ParseError {
                line: row.line_number(),
                message: format!("expected at least {req_cols} columns, got {}", row.len()),
            });
        }
        if !row.get_str(idx_freq)?.eq_ignore_ascii_case("monthly") {
            continue;
        }
        let date = row.get_str(idx_date)?.to_string();
        let mat_i64 = row.get_i64(idx_mat)?;
        if mat_i64 <= 0 {
            return Err(TermstructError::InvalidMaturity(format!(
                "non-positive maturity_yr {mat_i64} at line {}",
                row.line_number()
            )));
        }
        let mat_yr = mat_i64 as usize;
        let fitted = row.get_f64(idx_yield)? * 0.01;
        let tp = row.get_f64(idx_tp)? * 0.01;
        let esr = row.get_f64(idx_esr)? * 0.01;

        all_mats.insert(mat_yr);
        rows_by_date
            .entry(date)
            .or_default()
            .insert(mat_yr, (fitted, tp, esr));
    }

    if rows_by_date.is_empty() || all_mats.is_empty() {
        return Err(TermstructError::InvalidInput(
            "no monthly observations found in NY Fed ACM CSV".into(),
        ));
    }

    let mat_list: Vec<usize> = all_mats.into_iter().collect();
    let maturities_years: Vec<f64> = mat_list.iter().map(|&yr| yr as f64).collect();
    let m = mat_list.len();

    let mut dates = Vec::new();
    let mut y_data = Vec::new();
    let mut tp_data = Vec::new();
    let mut esr_data = Vec::new();

    for (date, map) in rows_by_date {
        if map.len() != m {
            continue;
        }
        let mut complete = true;
        for &yr in &mat_list {
            if !map.contains_key(&yr) {
                complete = false;
                break;
            }
        }
        if !complete {
            continue;
        }
        dates.push(date);
        for &yr in &mat_list {
            if let Some(&(y, tp, esr)) = map.get(&yr) {
                y_data.push(y);
                tp_data.push(tp);
                esr_data.push(esr);
            }
        }
    }

    let t_obs = dates.len();
    let fitted_yields = YieldPanel::new(
        dates.clone(),
        maturities_years.clone(),
        Matrix::from_row_major(t_obs, m, y_data)?,
        Frequency::Monthly,
    )?;
    let published_term_premia = YieldPanel::new(
        dates.clone(),
        maturities_years.clone(),
        Matrix::from_row_major(t_obs, m, tp_data)?,
        Frequency::Monthly,
    )?;
    let published_exp_short_rates = YieldPanel::new(
        dates,
        maturities_years,
        Matrix::from_row_major(t_obs, m, esr_data)?,
        Frequency::Monthly,
    )?;

    Ok(NyFedAcmDataset {
        fitted_yields,
        published_term_premia,
        published_exp_short_rates,
    })
}

/// Loads a balanced cross-sectional yield panel from the long-format U.S. Treasury CMT CSV
/// (`ust_yield_curve_real.csv`), keeping dates where all `selected_tenors` are present.
pub fn load_ust_cmt_csv(path: &Path, selected_tenors: &[&str]) -> Result<YieldPanel> {
    if selected_tenors.is_empty() {
        return Err(TermstructError::InvalidInput(
            "selected_tenors must be non-empty".into(),
        ));
    }

    let mut tenor_pairs: Vec<(String, f64)> = Vec::with_capacity(selected_tenors.len());
    for &t in selected_tenors {
        let norm = t.trim().to_ascii_uppercase();
        let yrs = parse_tenor_years(&norm)?;
        tenor_pairs.push((norm, yrs));
    }
    tenor_pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
    for i in 1..tenor_pairs.len() {
        if (tenor_pairs[i].1 - tenor_pairs[i - 1].1).abs() < 1e-12 {
            return Err(TermstructError::InvalidMaturity(format!(
                "duplicate tenor maturity '{}' in selected_tenors",
                tenor_pairs[i].0
            )));
        }
    }

    let mut csv = CsvReader::from_path(path)?.with_enforce_column_count(false);
    let idx_date = csv.column_index("date")?;
    let idx_tenor = csv.column_index("tenor")?;
    let (idx_yield, yield_scale) = match csv.column_index("yield_pct") {
        Ok(idx) => (idx, 0.01),
        Err(_) => (csv.column_index("yield")?, 1.0),
    };
    let req_cols = idx_date.max(idx_tenor).max(idx_yield) + 1;

    let wanted: BTreeSet<&str> = tenor_pairs.iter().map(|(s, _)| s.as_str()).collect();
    let mut by_date: BTreeMap<String, BTreeMap<String, f64>> = BTreeMap::new();

    while let Some(row) = csv.next_row()? {
        if row.len() < req_cols {
            return Err(TermstructError::ParseError {
                line: row.line_number(),
                message: format!("expected at least {req_cols} columns, got {}", row.len()),
            });
        }
        let tenor_norm = row.get_str(idx_tenor)?.trim().to_ascii_uppercase();
        if !wanted.contains(tenor_norm.as_str()) {
            continue;
        }
        let y_raw = row.get_f64(idx_yield)?;
        by_date
            .entry(row.get_str(idx_date)?.to_string())
            .or_default()
            .insert(tenor_norm, y_raw * yield_scale);
    }

    let m = tenor_pairs.len();
    let mut dates = Vec::new();
    let mut data = Vec::new();
    for (date, map) in by_date {
        if map.len() != m {
            continue;
        }
        let mut all_present = true;
        for (tok, _) in &tenor_pairs {
            if !map.contains_key(tok) {
                all_present = false;
                break;
            }
        }
        if !all_present {
            continue;
        }
        dates.push(date);
        for (tok, _) in &tenor_pairs {
            if let Some(&v) = map.get(tok) {
                data.push(v);
            }
        }
    }

    if dates.len() < 2 {
        return Err(TermstructError::InvalidInput(
            "fewer than 2 complete dates matching selected_tenors in UST CMT CSV".into(),
        ));
    }

    let maturities_years: Vec<f64> = tenor_pairs.iter().map(|(_, yrs)| *yrs).collect();
    let yields = Matrix::from_row_major(dates.len(), m, data)?;
    YieldPanel::new(dates, maturities_years, yields, Frequency::Daily252)
}

/// Detected CSV schema variant when loading empirical or parity yield panels automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedCsvFormat {
    /// NY Fed ACM empirical CSV (`freq, date, maturity_yr, fitted_yield_pct, ...`).
    NyFedAcm,
    /// Long-format U.S. Treasury CMT CSV (`date, tenor, yield_pct`).
    UstCmt,
    /// Wide-format yield panel CSV (`date, m1, m2, ...`).
    WideYield,
}

impl DetectedCsvFormat {
    /// Short lowercase identifier for JSON output.
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NyFedAcm => "nyfed",
            Self::UstCmt => "ust",
            Self::WideYield => "wide",
        }
    }
}

/// Auto-loaded yield dataset bundle containing the primary [`YieldPanel`], detected schema,
/// and optional NY Fed published reference decompositions when present.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedYieldDataset {
    /// Detected CSV schema.
    pub format: DetectedCsvFormat,
    /// Balanced annualized decimal yield panel.
    pub panel: YieldPanel,
    /// Full NY Fed empirical dataset when `format == DetectedCsvFormat::NyFedAcm`.
    pub nyfed_reference: Option<NyFedAcmDataset>,
}

/// Automatically detects CSV schema (`nyfed`, `ust`, or `wide`) from the header row and loads
/// a balanced [`YieldPanel`].
pub fn load_yield_panel_auto(
    path: &Path,
    default_wide_frequency: Frequency,
    default_wide_units: Option<YieldUnits>,
) -> Result<LoadedYieldDataset> {
    let probe = CsvReader::from_path(path)?.with_enforce_column_count(false);
    let headers: Vec<String> = probe
        .headers()
        .iter()
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();

    let has = |col: &str| headers.iter().any(|h| h == col);

    if has("freq") && has("date") && has("maturity_yr") && has("fitted_yield_pct") {
        let ds = load_nyfed_acm_monthly_csv(path)?;
        let panel = ds.fitted_yields.clone();
        return Ok(LoadedYieldDataset {
            format: DetectedCsvFormat::NyFedAcm,
            panel,
            nyfed_reference: Some(ds),
        });
    }

    if has("date") && has("tenor") && (has("yield_pct") || has("yield")) {
        let default_tenors = [
            "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y",
        ];
        let panel = match load_ust_cmt_csv(path, &default_tenors) {
            Ok(p) => p,
            Err(_) => {
                // Discover intersection of tenors present across dates
                let mut reader = CsvReader::from_path(path)?.with_enforce_column_count(false);
                let idx_tenor = reader.column_index("tenor")?;
                let mut seen = BTreeSet::new();
                while let Some(row) = reader.next_row()? {
                    if row.len() > idx_tenor {
                        let tok = row.get_str(idx_tenor)?.trim().to_ascii_uppercase();
                        if parse_tenor_years(&tok).is_ok() {
                            seen.insert(tok);
                        }
                    }
                }
                let discovered: Vec<&str> = seen.iter().map(String::as_str).collect();
                load_ust_cmt_csv(path, &discovered)?
            }
        };
        return Ok(LoadedYieldDataset {
            format: DetectedCsvFormat::UstCmt,
            panel,
            nyfed_reference: None,
        });
    }

    let units = match default_wide_units {
        Some(u) => u,
        None => {
            if headers.len() > 1 && headers.iter().skip(1).all(|h| h.ends_with("_pct")) {
                YieldUnits::PercentAnnualized
            } else {
                YieldUnits::DecimalAnnualized
            }
        }
    };
    let panel = load_wide_yield_csv(path, default_wide_frequency, units)?;
    Ok(LoadedYieldDataset {
        format: DetectedCsvFormat::WideYield,
        panel,
        nyfed_reference: None,
    })
}

// ============================================================================
// Zero-Dependency RFC-8259 JSON Value Tree & Serializer
// ============================================================================

/// Zero-dependency RFC-8259 JSON value representation supporting deterministic key order.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// JSON 64-bit signed integer.
    Int(i64),
    /// JSON floating-point number (serialized in full IEEE-754 scientific precision; `null` if non-finite).
    Float(f64),
    /// JSON UTF-8 string.
    Str(String),
    /// JSON array of values.
    Array(Vec<JsonValue>),
    /// JSON object preserving insertion field order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Converts a slice of `f64` values into a [`JsonValue::Array`].
    pub fn from_f64_slice(values: &[f64]) -> Self {
        Self::Array(values.iter().map(|&v| Self::Float(v)).collect())
    }

    /// Converts a [`Matrix`] into a nested [`JsonValue::Array`] of row arrays.
    pub fn from_matrix(mat: &Matrix) -> Self {
        let cols = mat.cols();
        let slice = mat.as_slice();
        let mut rows = Vec::with_capacity(mat.rows());
        for r in 0..mat.rows() {
            rows.push(Self::from_f64_slice(&slice[r * cols..(r + 1) * cols]));
        }
        Self::Array(rows)
    }

    /// Serializes this value into compact single-line RFC-8259 JSON.
    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into human-readable 2-space indented RFC-8259 JSON.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => out.push_str(&n.to_string()),
            Self::Float(v) => out.push_str(&format_json_f64(*v)),
            Self::Str(s) => out.push_str(&escape_json_str(s)),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&escape_json_str(k));
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        let pad = "  ".repeat(indent);
        let inner_pad = "  ".repeat(indent + 1);
        match self {
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) | Self::Str(_) => {
                self.write_compact(out);
            }
            Self::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&inner_pad);
                    item.write_pretty(out, indent + 1);
                }
                out.push('\n');
                out.push_str(&pad);
                out.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    out.push_str(&inner_pad);
                    out.push_str(&escape_json_str(k));
                    out.push_str(": ");
                    v.write_pretty(out, indent + 1);
                }
                out.push('\n');
                out.push_str(&pad);
                out.push('}');
            }
        }
    }
}

/// Serializes an [`AcmResult`] summary into a structured [`JsonValue`].
pub fn acm_result_to_json(res: &AcmResult) -> Result<JsonValue> {
    Ok(JsonValue::Object(vec![
        ("model".into(), JsonValue::Str("acm".into())),
        (
            "n_factors".into(),
            JsonValue::Int(res.config.n_factors as i64),
        ),
        (
            "n_obs".into(),
            JsonValue::Int(res.decomposition.dates.len() as i64),
        ),
        (
            "spectral_radius".into(),
            JsonValue::Float(res.var_estimate.spectral_radius),
        ),
        (
            "sigma_sq".into(),
            JsonValue::Float(res.excess_return_estimate.sigma_sq),
        ),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
        (
            "lambda_0".into(),
            JsonValue::from_f64_slice(&res.risk_prices.lambda_0),
        ),
        (
            "se_lambda_0".into(),
            JsonValue::from_f64_slice(&res.asymptotic_cov.se_lambda_0),
        ),
        (
            "lambda_1".into(),
            JsonValue::from_matrix(&res.risk_prices.lambda_1),
        ),
        (
            "se_lambda_1".into(),
            JsonValue::from_matrix(&res.asymptotic_cov.se_lambda_1),
        ),
        (
            "wald_joint".into(),
            JsonValue::Float(res.wald_tests.joint_stat),
        ),
        (
            "wald_joint_p".into(),
            JsonValue::Float(res.wald_tests.joint_p_value()?),
        ),
    ]))
}

/// Serializes a [`JszResult`] summary into a structured [`JsonValue`].
pub fn jsz_result_to_json(res: &JszResult) -> JsonValue {
    JsonValue::Object(vec![
        ("model".into(), JsonValue::Str("jsz".into())),
        (
            "n_factors".into(),
            JsonValue::Int(res.config.n_factors as i64),
        ),
        (
            "lambda_q".into(),
            JsonValue::from_f64_slice(&res.canonical.lambda_q),
        ),
        ("k_inf_q".into(), JsonValue::Float(res.canonical.k_inf_q)),
        ("r_inf_q".into(), JsonValue::Float(res.canonical.r_inf_q)),
        ("sigma_e".into(), JsonValue::Float(res.canonical.sigma_e)),
        (
            "total_log_lik".into(),
            JsonValue::Float(res.likelihood.total_log_lik),
        ),
        ("aic".into(), JsonValue::Float(res.likelihood.aic)),
        ("bic".into(), JsonValue::Float(res.likelihood.bic)),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
        ("iterations".into(), JsonValue::Int(res.iterations as i64)),
    ])
}

/// Serializes a [`VasicekResult`] summary into a structured [`JsonValue`].
pub fn vasicek_result_to_json(res: &VasicekResult) -> JsonValue {
    JsonValue::Object(vec![
        ("model".into(), JsonValue::Str("vasicek".into())),
        ("kappa_p".into(), JsonValue::Float(res.params.kappa_p)),
        ("theta_p".into(), JsonValue::Float(res.params.theta_p)),
        ("sigma".into(), JsonValue::Float(res.params.sigma)),
        ("lambda".into(), JsonValue::Float(res.params.lambda)),
        ("log_lik".into(), JsonValue::Float(res.kalman.log_lik)),
        ("aic".into(), JsonValue::Float(res.aic)),
        ("bic".into(), JsonValue::Float(res.bic)),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
    ])
}

/// Serializes a [`CirResult`] summary into a structured [`JsonValue`].
pub fn cir_result_to_json(res: &CirResult) -> JsonValue {
    JsonValue::Object(vec![
        ("model".into(), JsonValue::Str("cir".into())),
        ("kappa_p".into(), JsonValue::Float(res.params.kappa_p)),
        ("theta_p".into(), JsonValue::Float(res.params.theta_p)),
        ("sigma".into(), JsonValue::Float(res.params.sigma)),
        ("lambda".into(), JsonValue::Float(res.params.lambda)),
        ("feller_ratio".into(), JsonValue::Float(res.feller_ratio)),
        ("log_lik".into(), JsonValue::Float(res.kalman.log_lik)),
        ("aic".into(), JsonValue::Float(res.aic)),
        ("bic".into(), JsonValue::Float(res.bic)),
        ("yield_rmse".into(), JsonValue::Float(res.yield_rmse)),
    ])
}

/// Minimal zero-dependency JSON string escaper for structured CLI output.
pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Formats a floating-point number as full 17-digit IEEE-754 valid JSON (`null` for non-finite values).
pub fn format_json_f64(value: f64) -> String {
    if value.is_finite() {
        format!("{value:.16e}")
    } else {
        "null".to_string()
    }
}

/// Formats a slice of `f64` values as a compact JSON array.
pub fn format_json_f64_slice(values: &[f64]) -> String {
    let mut out = String::from("[");
    for (i, &v) in values.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format_json_f64(v));
    }
    out.push(']');
    out
}

/// Formats a [`Matrix`] as a JSON array of row arrays.
pub fn format_json_matrix(mat: &Matrix) -> String {
    let mut out = String::from("[");
    let cols = mat.cols();
    let slice = mat.as_slice();
    for r in 0..mat.rows() {
        if r > 0 {
            out.push(',');
        }
        out.push_str(&format_json_f64_slice(&slice[r * cols..(r + 1) * cols]));
    }
    out.push(']');
    out
}
