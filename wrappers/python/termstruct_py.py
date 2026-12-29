"""Zero-dependency Python wrapper for the compiled Rust `termstruct` CLI.

Provides automatic CSV/JSON marshaling and NumPy array return types for all
four affine term structure models implemented in `termstruct-rs`:

- Adrian, Crump & Moench (2013, *JFE*) — 3-step linear regression ATSM (`"acm"`)
- Joslin, Singleton & Zhu (2011, *RFS*) — canonical Gaussian ATSM MLE (`"jsz"`)
- Vasicek (1977, *JFE*) — 1-factor Gaussian Kalman filter MLE (`"vasicek"`)
- Cox, Ingersoll & Ross (1985, *Econometrica*) — 1-factor QML Kalman MLE (`"cir"`)

No PyO3, CFFI, or extra Rust crates are required: only the Python standard
library, NumPy, and the compiled `termstruct` binary (from `crates/termstruct-cli`).
`pandas.DataFrame` inputs are supported via duck-typing without requiring pandas.

Examples (runnable via ``python3 -m doctest -v wrappers/python/termstruct_py.py``):

>>> from pathlib import Path
>>> import numpy as np
>>> repo_root = Path(__file__).resolve().parents[2]
>>> csv_path = repo_root / "benchmarks" / "data" / "parity.csv"
>>> acm = estimate_acm(csv_path, factors=5)
>>> acm.model, acm.n_obs, acm.n_maturities, acm.n_factors
('acm', 786, 10, 5)
>>> isinstance(acm.lambda_0, np.ndarray) and acm.lambda_0.shape == (5,)
True
>>> isinstance(acm.phi, np.ndarray) and acm.phi.shape == (5, 5)
True
>>> round(acm.yield_rmse * 1e4, 2)
0.92
>>> round(acm.last_max_mat_tp * 100.0, 3)
0.558

In-memory NumPy arrays are marshaled automatically to a temporary CSV:

>>> raw = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=range(1, 11))
>>> vas = estimate_vasicek(raw, maturities=range(1, 11), compute_se=False)
>>> vas.model, vas.n_obs, vas.n_maturities
('vasicek', 786, 10)
>>> isinstance(vas.measurement_error_std, np.ndarray)
True
>>> round(vas.log_lik, 2)
31714.13
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "TermstructCLIError",
    "TermstructResult",
    "bench",
    "estimate",
    "estimate_acm",
    "estimate_all",
    "estimate_cir",
    "estimate_jsz",
    "estimate_vasicek",
    "find_binary",
    "info",
    "parity",
]

VALID_MODELS = ("acm", "jsz", "vasicek", "cir", "all")
VALID_FORMATS = ("auto", "nyfed", "ust", "wide")
VALID_UNITS = ("decimal", "percent")

DataInput = str | os.PathLike[str] | np.ndarray | Mapping[str, Sequence[Any]] | Any


class TermstructCLIError(RuntimeError):
    """Raised when the underlying `termstruct` Rust binary exits with an error."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        cmd: Sequence[str],
        stderr: str = "",
        stdout: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.cmd = list(cmd)
        self.stderr = stderr
        self.stdout = stdout


class TermstructResult(dict[str, Any]):
    """Dictionary-backed estimation result with attribute access and NumPy arrays.

    Every 1D/2D numeric array returned by `termstruct` is converted to a
    `numpy.ndarray`. Nested JSON objects are wrapped recursively as
    `TermstructResult` instances, supporting both `res["lambda_0"]` and
    `res.lambda_0`.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            ) from exc

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(self.keys()))

    def summary(self) -> str:
        """Return a concise publication-style summary string of key estimates."""
        model = self.get("model")
        if model == "acm":
            lines = [
                f"ACM ({self['n_factors']}-factor, N={self['n_obs']}, M={self['n_maturities']})",
                f"  Yield RMSE       : {self['yield_rmse'] * 1e4:.2f} bps",
                f"  Spectral rad(Phi): {self['spectral_radius']:.6f}",
                f"  Wald H0: Lam=0   : {self['wald_joint']:.2f} (p={self['wald_joint_p']:.4g})",
                (
                    f"  Last max-mat TP  : {self['last_max_mat_tp'] * 100.0:+.3f}% "
                    f"(yield={self['last_max_mat_yield'] * 100.0:.3f}%, "
                    f"RF={self['last_max_mat_rf'] * 100.0:.3f}%)"
                ),
            ]
            if "elapsed_ms" in self:
                lines.append(f"  Elapsed          : {self['elapsed_ms']:.2f} ms")
            return "\n".join(lines)
        if model == "jsz":
            lam_q = np.asarray(self["lambda_q"], dtype=np.float64)
            lam_str = ", ".join(f"{x:.6f}" for x in lam_q)
            timing = f", {self['elapsed_ms']:.2f} ms" if "elapsed_ms" in self else ""
            return (
                f"JSZ ({self['n_factors']}-factor, N={self['n_obs']}, M={self['n_maturities']})\n"
                f"  lambda^Q         : [{lam_str}]\n"
                f"  Total LogLik     : {self['total_log_lik']:.2f} "
                f"(L_P={self['log_lik_p']:.2f}, L_Q={self['log_lik_q']:.2f})\n"
                f"  AIC / BIC        : {self['aic']:.2f} / {self['bic']:.2f}\n"
                f"  Yield RMSE       : {self['yield_rmse'] * 1e4:.2f} bps\n"
                f"  Status           : {self['status']} ({self['iterations']} iters{timing})"
            )
        if model in ("vasicek", "cir"):
            extra = ""
            if model == "cir":
                extra = (
                    f"  Feller / Truncs  : {self['feller_ratio']:.4f} / "
                    f"{self['truncation_count']}\n"
                )
            timing = f", {self['elapsed_ms']:.2f} ms" if "elapsed_ms" in self else ""
            return (
                f"{model.upper()} (N={self['n_obs']}, M={self['n_maturities']})\n"
                f"  kappa_p / theta_p: {self['kappa_p']:.6f} / {self['theta_p'] * 100.0:.3f}%\n"
                f"  sigma / lambda   : {self['sigma'] * 100.0:.3f}% / {self['lambda']:.6f}\n"
                f"{extra}"
                f"  LogLik / RMSE    : {self['log_lik']:.2f} / {self['yield_rmse'] * 1e4:.2f} bps\n"
                f"  Status           : {self['status']} ({self['iterations']} iters{timing})"
            )
        if "acm" in self and "vasicek" in self and "cir" in self:
            lines = [f"termstruct ({self.get('command', 'all')}, elapsed={self.get('elapsed_ms', float('nan')):.2f} ms)"]
            for key in ("acm", "jsz", "vasicek", "cir"):
                if key in self and isinstance(self[key], TermstructResult):
                    sub = self[key]
                    metric = (
                        f"Wald={sub['wald_joint']:.2f}"
                        if key == "acm"
                        else f"LogLik={sub.get('total_log_lik', sub.get('log_lik', float('nan'))):.2f}"
                    )
                    lines.append(
                        f"  {key.upper():<8s} RMSE={sub['yield_rmse'] * 1e4:6.2f} bps | {metric}"
                    )
            return "\n".join(lines)
        return dict.__repr__(self)

    def __repr__(self) -> str:
        cmd = self.get("command", "")
        model = self.get("model", "")
        header = f"TermstructResult(command={cmd!r}, model={model!r}, keys={len(self)})"
        if "yield_rmse" in self:
            return f"{header[:-1]}, yield_rmse_bps={self['yield_rmse'] * 1e4:.2f})"
        return header


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def find_binary(binary: str | os.PathLike[str] | None = None) -> Path:
    """Locate the compiled Rust `termstruct` executable (`termstruct-cli` crate).

    Search order:
    1. Explicit ``binary`` path argument.
    2. ``TERMSTRUCT_BIN`` environment variable.
    3. ``$CARGO_TARGET_DIR/{release,debug}/{termstruct,termstruct-cli}``.
    4. Repository-local ``target/{release,debug}/{termstruct,termstruct-cli}``.
    5. ``~/.cargo/bin/{termstruct,termstruct-cli}``.
    6. System ``PATH`` lookup for ``termstruct`` and ``termstruct-cli``.
    """
    exe_suffix = ".exe" if os.name == "nt" else ""
    bin_names = (f"termstruct{exe_suffix}", f"termstruct-cli{exe_suffix}")

    if binary is not None:
        explicit = Path(binary).expanduser()
        if _is_executable(explicit):
            return explicit.resolve()
        found = shutil.which(str(binary))
        if found:
            return Path(found).resolve()
        raise FileNotFoundError(
            f"Specified termstruct binary is not executable: {binary}"
        )

    env_bin = os.environ.get("TERMSTRUCT_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if _is_executable(p):
            return p.resolve()
        raise FileNotFoundError(
            f"TERMSTRUCT_BIN points to a non-executable path: {env_bin}"
        )

    candidates: list[Path] = []
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        ct = Path(cargo_target).expanduser()
        for profile in ("release", "debug"):
            for name in bin_names:
                candidates.append(ct / profile / name)

    repo_root = Path(__file__).resolve().parents[2]
    for profile in ("release", "debug"):
        for name in bin_names:
            candidates.append(repo_root / "target" / profile / name)

    cargo_home = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo"))
    for name in bin_names:
        candidates.append(cargo_home / "bin" / name)

    for cand in candidates:
        if _is_executable(cand):
            return cand.resolve()

    for name in ("termstruct", "termstruct-cli"):
        found = shutil.which(name)
        if found:
            return Path(found).resolve()

    raise FileNotFoundError(
        "Could not find compiled `termstruct` binary. Build it from the repo root with:\n"
        "    cargo build --release\n"
        "or pass `binary='/path/to/termstruct'` / set `TERMSTRUCT_BIN`."
    )


def _format_maturity_header(mat: Any) -> str:
    """Format a maturity specifier as a wide-CSV header accepted by `termstruct-core`."""
    if isinstance(mat, str):
        tok = mat.strip()
        if not tok:
            raise ValueError("maturity header string cannot be empty")
        return tok
    val = float(mat)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"maturity must be finite and positive, got {mat!r}")
    return f"{val:.12g}"


def _default_monthly_dates(n_obs: int) -> list[str]:
    """Generate deterministic synthetic monthly ISO dates when none are provided."""
    dates: list[str] = []
    for t in range(n_obs):
        yr = 2000 + (t // 12)
        mo = (t % 12) + 1
        dates.append(f"{yr:04d}-{mo:02d}-28")
    return dates


def _write_wide_csv(
    dest: Path,
    dates: Sequence[str],
    headers: Sequence[str],
    yields: np.ndarray,
    *,
    units: str,
) -> None:
    """Serialize a 2D yield panel to RFC-4180 wide CSV in annualized decimal form."""
    if units not in VALID_UNITS:
        raise ValueError(f"units must be one of {VALID_UNITS}, got {units!r}")
    arr = np.asarray(yields, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"yields must be a 2D array (T, M), got shape {arr.shape}")
    t_obs, n_mat = arr.shape
    if t_obs < 2 or n_mat < 1:
        raise ValueError(
            f"yield panel requires T >= 2 and M >= 1, got shape {arr.shape}"
        )
    if len(dates) != t_obs:
        raise ValueError(
            f"dates length ({len(dates)}) must match yield row count ({t_obs})"
        )
    if len(headers) != n_mat:
        raise ValueError(
            f"maturities length ({len(headers)}) must match yield column count ({n_mat})"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("yield array contains NaN or infinite values")

    scale = 0.01 if units == "percent" else 1.0
    if scale != 1.0:
        arr = arr * scale

    with dest.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", *headers])
        for i in range(t_obs):
            row = [str(dates[i])]
            row.extend(f"{val:.17g}" for val in arr[i])
            writer.writerow(row)


def _is_dataframe_like(obj: Any) -> bool:
    return (
        hasattr(obj, "columns")
        and hasattr(obj, "to_numpy")
        and callable(obj.to_numpy)
        and not isinstance(obj, (np.ndarray, Mapping))
    )


@contextlib.contextmanager
def _prepare_input_csv(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None,
    dates: Sequence[Any] | None,
    units: str,
    fmt: str,
) -> Iterator[tuple[Path, str]]:
    """Yield ``(csv_path, cli_format)`` for path, NumPy, DataFrame, or dict inputs."""
    if fmt not in VALID_FORMATS:
        raise ValueError(f"fmt must be one of {VALID_FORMATS}, got {fmt!r}")

    if isinstance(data, (str, os.PathLike)):
        csv_path = Path(data).expanduser()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Input CSV file not found: {csv_path}")
        if units == "percent" and fmt == "wide":
            # Re-scale wide CSV on the fly if user explicitly marks file as percent
            with csv_path.open("r", newline="", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            if len(rows) < 3:
                raise ValueError(f"CSV file has too few rows: {csv_path}")
            hdr = rows[0]
            date_col = [r[0] for r in rows[1:]]
            mat_cols = hdr[1:]
            arr = np.asarray(
                [[float(x) for x in r[1:]] for r in rows[1:]], dtype=np.float64
            )
            with tempfile.TemporaryDirectory(prefix="termstruct_py_") as tmp_dir:
                tmp_csv = Path(tmp_dir) / "panel.csv"
                _write_wide_csv(tmp_csv, date_col, mat_cols, arr, units="percent")
                yield tmp_csv, "wide"
            return
        yield csv_path, fmt
        return

    with tempfile.TemporaryDirectory(prefix="termstruct_py_") as tmp_dir:
        tmp_csv = Path(tmp_dir) / "panel.csv"

        if _is_dataframe_like(data):
            cols = [str(c) for c in data.columns]
            date_col_idx = next(
                (i for i, c in enumerate(cols) if c.strip().lower() == "date"), None
            )
            if date_col_idx is not None:
                date_vals = [str(v) for v in data.iloc[:, date_col_idx].tolist()]
                yield_cols = [c for i, c in enumerate(cols) if i != date_col_idx]
                arr = np.asarray(data[yield_cols].to_numpy(), dtype=np.float64)
            else:
                yield_cols = cols
                arr = np.asarray(data.to_numpy(), dtype=np.float64)
                if dates is not None:
                    date_vals = [str(d) for d in dates]
                elif hasattr(data, "index") and type(data.index).__name__ != "RangeIndex":
                    date_vals = [str(idx) for idx in data.index.tolist()]
                else:
                    date_vals = _default_monthly_dates(arr.shape[0])
            headers = (
                [_format_maturity_header(m) for m in maturities]
                if maturities is not None
                else yield_cols
            )
            _write_wide_csv(tmp_csv, date_vals, headers, arr, units=units)
            yield tmp_csv, "wide"
            return

        if isinstance(data, Mapping):
            keys = list(data.keys())
            date_key = next((k for k in keys if str(k).strip().lower() == "date"), None)
            yield_keys = [k for k in keys if k != date_key]
            if not yield_keys:
                raise ValueError("Mapping input must contain at least one maturity column")
            cols_arr = [np.asarray(data[k], dtype=np.float64) for k in yield_keys]
            arr = np.column_stack(cols_arr)
            if dates is not None:
                date_vals = [str(d) for d in dates]
            elif date_key is not None:
                date_vals = [str(d) for d in data[date_key]]
            else:
                date_vals = _default_monthly_dates(arr.shape[0])
            headers = (
                [_format_maturity_header(m) for m in maturities]
                if maturities is not None
                else [str(k) for k in yield_keys]
            )
            _write_wide_csv(tmp_csv, date_vals, headers, arr, units=units)
            yield tmp_csv, "wide"
            return

        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Expected CSV path, DataFrame, dict, or 2D array (T, M); got shape {arr.shape}"
            )
        if maturities is None:
            raise ValueError(
                "`maturities` (e.g., [1, 2, ..., 10] or ['1Y', '2Y', ...]) is required "
                "when passing a raw NumPy array"
            )
        headers = [_format_maturity_header(m) for m in maturities]
        date_vals = (
            [str(d) for d in dates]
            if dates is not None
            else _default_monthly_dates(arr.shape[0])
        )
        _write_wide_csv(tmp_csv, date_vals, headers, arr, units=units)
        yield tmp_csv, "wide"


def _is_numeric_scalar(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _to_numpy_tree(obj: Any) -> Any:
    """Recursively convert parsed JSON objects into `TermstructResult` and NumPy arrays."""
    if isinstance(obj, dict):
        return TermstructResult({k: _to_numpy_tree(v) for k, v in obj.items()})
    if isinstance(obj, list):
        if not obj:
            return np.asarray([], dtype=np.float64)
        if all(_is_numeric_scalar(x) for x in obj):
            if all(isinstance(x, int) and not isinstance(x, bool) for x in obj):
                return np.asarray(obj, dtype=np.int64)
            return np.asarray(obj, dtype=np.float64)
        if all(isinstance(row, list) for row in obj):
            row_lens = {len(row) for row in obj}
            if len(row_lens) == 1 and all(
                _is_numeric_scalar(x) for row in obj for x in row
            ):
                return np.asarray(obj, dtype=np.float64)
        return [_to_numpy_tree(v) for v in obj]
    return obj


def _run_cli(args: Sequence[str], *, binary: str | os.PathLike[str] | None) -> TermstructResult:
    bin_path = find_binary(binary)
    cmd = [str(bin_path), *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        err_msg = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        raise TermstructCLIError(
            f"termstruct failed ({proc.returncode}): {err_msg}",
            returncode=proc.returncode,
            cmd=cmd,
            stderr=proc.stderr,
            stdout=proc.stdout,
        )
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise TermstructCLIError(
            f"Failed to parse JSON output from termstruct: {exc}",
            returncode=proc.returncode,
            cmd=cmd,
            stderr=proc.stderr,
            stdout=proc.stdout,
        ) from exc
    return _to_numpy_tree(parsed)


def info(*, binary: str | os.PathLike[str] | None = None) -> TermstructResult:
    """Query crate version, available worker threads, and default model configs."""
    return _run_cli(["info"], binary=binary)


def estimate(
    data: DataInput,
    model: str = "acm",
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    factors: int | None = None,
    max_maturity: int = 120,
    bootstrap: int | None = None,
    enforce_feller: bool = False,
    heteroskedastic: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Estimate an affine term structure model using the compiled Rust engine.

    Parameters
    ----------
    data:
        Path to a CSV file (wide, NY Fed ACM, or UST CMT), 2D NumPy array ``(T, M)``,
        pandas DataFrame, or column mapping ``{col: values}``.
    model:
        One of ``"acm"``, ``"jsz"``, ``"vasicek"``, ``"cir"``, or ``"all"``.
    maturities:
        Maturities in years (e.g. ``[1, 2, ..., 10]``) or tenor labels
        (e.g. ``["3M", "6M", "1Y", ..., "10Y"]``). Required for raw NumPy arrays.
    dates:
        Optional length-``T`` observation dates. Synthetic monthly ISO dates are
        generated when omitted for in-memory inputs.
    units:
        ``"decimal"`` (e.g. ``0.045`` for 4.5%) or ``"percent"`` (e.g. ``4.5``).
    fmt:
        CSV schema hint passed to ``--format`` for file inputs
        (``"auto"``, ``"nyfed"``, ``"ust"``, or ``"wide"``).
    factors:
        Number of pricing factors ``K`` (defaults to 5 for ACM, 3 for JSZ).
    max_maturity:
        Maximum output maturity in discrete periods (default 120 = 10Y monthly).
    bootstrap:
        Optional ACM residual bootstrap replications ``B``.
    enforce_feller:
        Enforce CIR Feller condition ``2 * kappa * theta >= sigma^2``.
    heteroskedastic:
        Estimate maturity-specific measurement error stds for Vasicek/CIR.
    compute_se:
        Compute numerical observed-Fisher and sandwich standard errors for
        JSZ/Vasicek/CIR (pass ``False`` for ``--no-se`` speedups).
    threads:
        Worker thread count (``0`` uses all available hardware threads).
    binary:
        Optional explicit path to the compiled ``termstruct`` executable.

    Returns
    -------
    TermstructResult
        Dictionary with attribute access and NumPy ``ndarray`` fields.
    """
    model_norm = model.strip().lower()
    if model_norm not in VALID_MODELS:
        raise ValueError(f"model must be one of {VALID_MODELS}, got {model!r}")

    with _prepare_input_csv(
        data, maturities=maturities, dates=dates, units=units, fmt=fmt
    ) as (csv_path, cli_fmt):
        args = [
            "estimate",
            "--input",
            str(csv_path),
            "--model",
            model_norm,
            "--format",
            cli_fmt,
            "--max-maturity",
            str(int(max_maturity)),
            "--threads",
            str(int(threads)),
        ]
        if factors is not None:
            args.extend(["--factors", str(int(factors))])
        if bootstrap is not None:
            args.extend(["--bootstrap", str(int(bootstrap))])
        if enforce_feller:
            args.append("--enforce-feller")
        if heteroskedastic:
            args.append("--heteroskedastic")
        if not compute_se:
            args.append("--no-se")
        return _run_cli(args, binary=binary)


def estimate_acm(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    factors: int | None = None,
    max_maturity: int = 120,
    bootstrap: int | None = None,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Estimate Adrian–Crump–Moench (2013) 3-step linear regression ATSM."""
    return estimate(
        data,
        model="acm",
        maturities=maturities,
        dates=dates,
        units=units,
        fmt=fmt,
        factors=factors,
        max_maturity=max_maturity,
        bootstrap=bootstrap,
        threads=threads,
        binary=binary,
    )


def estimate_jsz(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    factors: int | None = None,
    max_maturity: int = 120,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Estimate Joslin–Singleton–Zhu (2011) canonical Gaussian ATSM via MLE."""
    return estimate(
        data,
        model="jsz",
        maturities=maturities,
        dates=dates,
        units=units,
        fmt=fmt,
        factors=factors,
        max_maturity=max_maturity,
        compute_se=compute_se,
        threads=threads,
        binary=binary,
    )


def estimate_vasicek(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    heteroskedastic: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Estimate Vasicek (1977) 1-factor Gaussian short-rate model via Kalman MLE."""
    return estimate(
        data,
        model="vasicek",
        maturities=maturities,
        dates=dates,
        units=units,
        fmt=fmt,
        heteroskedastic=heteroskedastic,
        compute_se=compute_se,
        threads=threads,
        binary=binary,
    )


def estimate_cir(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    enforce_feller: bool = False,
    heteroskedastic: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Estimate Cox–Ingersoll–Ross (1985) short-rate model via Duan–Simonato QML."""
    return estimate(
        data,
        model="cir",
        maturities=maturities,
        dates=dates,
        units=units,
        fmt=fmt,
        enforce_feller=enforce_feller,
        heteroskedastic=heteroskedastic,
        compute_se=compute_se,
        threads=threads,
        binary=binary,
    )


def estimate_all(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    factors: int | None = None,
    max_maturity: int = 120,
    enforce_feller: bool = False,
    heteroskedastic: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Estimate ACM, JSZ, Vasicek, and CIR together in a single CLI call."""
    return estimate(
        data,
        model="all",
        maturities=maturities,
        dates=dates,
        units=units,
        fmt=fmt,
        factors=factors,
        max_maturity=max_maturity,
        enforce_feller=enforce_feller,
        heteroskedastic=heteroskedastic,
        compute_se=compute_se,
        threads=threads,
        binary=binary,
    )


def parity(
    data: DataInput,
    *,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    factors: int | None = None,
    max_maturity: int = 120,
    enforce_feller: bool = False,
    heteroskedastic: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Run full 4-model parity dump including affine loadings (`a_n`, `b_n`, `bond_a`)."""
    with _prepare_input_csv(
        data, maturities=maturities, dates=dates, units=units, fmt=fmt
    ) as (csv_path, cli_fmt):
        args = [
            "parity",
            "--input",
            str(csv_path),
            "--format",
            cli_fmt,
            "--max-maturity",
            str(int(max_maturity)),
            "--threads",
            str(int(threads)),
        ]
        if factors is not None:
            args.extend(["--factors", str(int(factors))])
        if enforce_feller:
            args.append("--enforce-feller")
        if heteroskedastic:
            args.append("--heteroskedastic")
        if not compute_se:
            args.append("--no-se")
        return _run_cli(args, binary=binary)


def bench(
    data: DataInput,
    model: str = "acm",
    *,
    runs: int = 3,
    maturities: Sequence[float | int | str] | None = None,
    dates: Sequence[Any] | None = None,
    units: str = "decimal",
    fmt: str = "auto",
    factors: int | None = None,
    max_maturity: int = 120,
    bootstrap: int | None = None,
    enforce_feller: bool = False,
    heteroskedastic: bool = False,
    compute_se: bool = True,
    threads: int = 0,
    binary: str | os.PathLike[str] | None = None,
) -> TermstructResult:
    """Run cold + warm end-to-end timing benchmark via `termstruct bench`."""
    model_norm = model.strip().lower()
    if model_norm not in VALID_MODELS:
        raise ValueError(f"model must be one of {VALID_MODELS}, got {model!r}")
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs}")

    with _prepare_input_csv(
        data, maturities=maturities, dates=dates, units=units, fmt=fmt
    ) as (csv_path, cli_fmt):
        args = [
            "bench",
            "--input",
            str(csv_path),
            "--model",
            model_norm,
            "--format",
            cli_fmt,
            "--runs",
            str(int(runs)),
            "--max-maturity",
            str(int(max_maturity)),
            "--threads",
            str(int(threads)),
        ]
        if factors is not None:
            args.extend(["--factors", str(int(factors))])
        if bootstrap is not None:
            args.extend(["--bootstrap", str(int(bootstrap))])
        if enforce_feller:
            args.append("--enforce-feller")
        if heteroskedastic:
            args.append("--heteroskedastic")
        if not compute_se:
            args.append("--no-se")
        return _run_cli(args, binary=binary)


def _demo() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    sample_csv = repo_root / "benchmarks" / "data" / "parity.csv"
    print(f"Binary: {find_binary()}")
    print(f"Info  : {dict(info())}\n")

    if not sample_csv.is_file():
        print(f"Sample CSV not found at {sample_csv}; skipping empirical demo.")
        return

    all_res = estimate_all(sample_csv, fmt="wide")
    print(all_res.summary())
    print()
    print(all_res.acm.summary())
    print()

    # Demonstrate in-memory NumPy marshaling (percent units -> automatic decimal scaling)
    yields_pct = np.loadtxt(sample_csv, delimiter=",", skiprows=1, usecols=range(1, 11)) * 100.0
    acm_np = estimate_acm(
        yields_pct,
        maturities=[f"{yr}Y" for yr in range(1, 11)],
        units="percent",
        factors=5,
    )
    diff = float(np.max(np.abs(acm_np.lambda_0 - all_res.acm.lambda_0)))
    print(f"NumPy round-trip max |lambda_0 diff| = {diff:.3e} (shape={acm_np.lambda_0.shape})")


if __name__ == "__main__":
    import doctest
    import sys

    if "--doctest" in sys.argv:
        failures, attempted = doctest.testmod(verbose=True)
        sys.exit(1 if failures else 0)
    _demo()
