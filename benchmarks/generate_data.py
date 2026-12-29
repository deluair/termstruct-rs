#!/usr/bin/env python3
"""Deterministic data generator for termstruct-rs parity and scale benchmarks.

Generates two wide-format monthly zero-coupon yield curve CSVs (decimal annualized
yields, 10 maturities 1Y..10Y = 12..120 months, matching `termstruct-cli` input):

1. `benchmarks/data/parity.csv`:
   Real NY Fed ACM monthly balanced panel (786 end-of-month dates, 1961-06-30 to
   2026-11-30, 1Y..10Y zero-coupon fitted yields converted from % to decimal at
   full IEEE-754 precision) sourced from `$REAL_DATA_DIR/acm_term_premia_real.csv`
   (FinObservatory mirror of Federal Reserve Bank of New York ACM term premia).
   Falls back to a fixed-seed (seed=42) 3-factor affine DGP if the real CSV is
   absent.

2. `benchmarks/data/scale.csv`:
   Deterministic (seed=42) realistic PhD empirical-scale panel (T=4,000 monthly
   observations x 10 maturities 1Y..10Y) simulated from an exact stationary
   5-factor Gaussian affine term structure DGP calibrated to U.S. Treasury yield
   dynamics with 0.005 bp (`5e-7`) Gaussian measurement noise.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MATURITIES_YEARS = list(range(1, 11))  # 1Y..10Y -> 12..120 months
MATURITIES_MONTHS = [12 * y for y in MATURITIES_YEARS]
HEADERS = [f"{y}Y" for y in MATURITIES_YEARS]
DT = 1.0 / 12.0
SCALE_T = 4000
FALLBACK_PARITY_T = 786


def exact_affine_loadings(
    mu: np.ndarray,
    phi: np.ndarray,
    sigma: np.ndarray,
    delta_0: float,
    delta_1: np.ndarray,
    lambda_0: np.ndarray,
    lambda_1: np.ndarray,
    sigma_sq: float,
    max_mat: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact discrete-time affine bond-price loadings A_n, B_n (n=1..max_mat)."""
    k = mu.shape[0]
    mu_q = mu - lambda_0
    phi_q_t = (phi - lambda_1).T

    a = np.empty(max_mat, dtype=np.float64)
    b = np.empty((max_mat, k), dtype=np.float64)

    a_prev = -delta_0
    b_prev = -delta_1.copy()
    a[0] = a_prev
    b[0] = b_prev

    for n in range(1, max_mat):
        a_cur = (
            a_prev
            + float(b_prev @ mu_q)
            + 0.5 * (float(b_prev @ sigma @ b_prev) + sigma_sq)
            - delta_0
        )
        b_cur = phi_q_t @ b_prev - delta_1
        a[n] = a_cur
        b[n] = b_cur
        a_prev = a_cur
        b_prev = b_cur

    return a, b


def simulate_affine_panel(
    n_obs: int,
    seed: int,
    noise_std: float = 5e-7,
    start_year: int = 1900,
) -> tuple[list[str], np.ndarray]:
    """Simulate a stationary strictly positive 5-factor Gaussian affine yield panel.

    Five well-separated factors (level, slope, curvature, and two higher-order
    hump modes) ensure PC1..PC5 eigenvalues are separated by >4x and stay well
    above the measurement-noise floor, matching the spectral structure of the
    real 1961-2026 NY Fed ACM monthly curve.
    """
    rng = np.random.default_rng(seed)
    k = 5

    # Stationary 5-factor VAR(1) calibrated to monthly U.S. Treasury curve dynamics
    mu = np.zeros(k, dtype=np.float64)
    phi = np.array(
        [
            [0.985, 0.005, -0.002, 0.001, 0.000],
            [-0.004, 0.950, 0.008, -0.003, 0.001],
            [0.002, -0.005, 0.900, 0.010, -0.004],
            [-0.001, 0.003, -0.006, 0.840, 0.012],
            [0.000, -0.001, 0.002, -0.005, 0.760],
        ],
        dtype=np.float64,
    )
    spec_rad = float(np.max(np.abs(np.linalg.eigvals(phi))))
    if spec_rad >= 1.0:
        raise ValueError(f"Non-stationary DGP Phi with spectral radius {spec_rad}")

    chol_sigma = np.array(
        [
            [0.00018, 0.0, 0.0, 0.0, 0.0],
            [-0.00003, 0.00015, 0.0, 0.0, 0.0],
            [0.00002, -0.00002, 0.00012, 0.0, 0.0],
            [-0.00001, 0.00001, -0.00002, 0.00010, 0.0],
            [0.000005, -0.000005, 0.000008, -0.00001, 0.00016],
        ],
        dtype=np.float64,
    )
    sigma = chol_sigma @ chol_sigma.T

    # Steady-state annualized short rate of 5.60% keeps yields strictly positive without clipping
    delta_0 = 0.056 / 12.0
    delta_1 = np.array([1.00, -0.65, 0.45, -0.35, 0.85], dtype=np.float64)
    lambda_0 = np.array([-0.000045, 0.000022, -0.000012, 0.000006, -0.000003], dtype=np.float64)
    lambda_1 = np.array(
        [
            [-0.006, 0.002, 0.000, 0.000, 0.000],
            [0.002, -0.018, 0.004, 0.000, 0.000],
            [0.000, -0.003, -0.025, 0.005, 0.000],
            [0.000, 0.000, -0.004, -0.030, 0.005],
            [0.000, 0.000, 0.000, -0.005, -0.035],
        ],
        dtype=np.float64,
    )

    a, b = exact_affine_loadings(
        mu=mu,
        phi=phi,
        sigma=sigma,
        delta_0=delta_0,
        delta_1=delta_1,
        lambda_0=lambda_0,
        lambda_1=lambda_1,
        sigma_sq=0.0,
        max_mat=max(MATURITIES_MONTHS),
    )

    idx = np.array([m - 1 for m in MATURITIES_MONTHS], dtype=np.int64)
    taus = np.array(MATURITIES_YEARS, dtype=np.float64)
    a_obs = -a[idx] / taus
    b_obs = -b[idx] / taus[:, None]

    # Burn-in 200 months to start from the stationary distribution
    x = np.zeros(k, dtype=np.float64)
    burn_z = rng.standard_normal((200, k))
    for t in range(200):
        x = mu + phi @ x + chol_sigma @ burn_z[t]

    xs = np.empty((n_obs, k), dtype=np.float64)
    z = rng.standard_normal((n_obs, k))
    for t in range(n_obs):
        xs[t] = x
        x = mu + phi @ x + chol_sigma @ z[t]

    noise = noise_std * rng.standard_normal((n_obs, len(MATURITIES_MONTHS)))
    yields = a_obs[None, :] + xs @ b_obs.T + noise

    if np.min(yields) <= 0.001:
        raise RuntimeError(
            f"Simulated yields dipped too close to zero: min={np.min(yields):.6f}"
        )

    dates = [
        f"{start_year + (t // 12):04d}-{(t % 12) + 1:02d}-28"
        for t in range(n_obs)
    ]
    return dates, yields


def write_wide_csv(path: Path, dates: list[str], yields: np.ndarray) -> None:
    """Write wide-format yield panel CSV at full IEEE-754 float64 precision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "date," + ",".join(HEADERS) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(header)
        for date_str, row in zip(dates, yields):
            vals = ",".join(f"{float(v):.17g}" for v in row)
            fh.write(f"{date_str},{vals}\n")


def load_real_acm_monthly(real_csv: Path) -> tuple[list[str], np.ndarray]:
    """Extract balanced monthly 1Y..10Y decimal fitted zero-coupon yields from NY Fed CSV."""
    df = pd.read_csv(real_csv)
    monthly = df[df["freq"].str.lower() == "monthly"].copy()
    monthly["maturity_yr"] = monthly["maturity_yr"].astype(int)
    pivot = monthly.pivot(
        index="date", columns="maturity_yr", values="fitted_yield_pct"
    )
    pivot = pivot.reindex(columns=MATURITIES_YEARS).sort_index().dropna()
    if pivot.shape[1] != len(MATURITIES_YEARS):
        raise ValueError(
            f"Expected {len(MATURITIES_YEARS)} maturities, got {pivot.shape[1]}"
        )
    dates = [str(d) for d in pivot.index.tolist()]
    yields = pivot.to_numpy(dtype=np.float64) * 0.01
    if not np.all(np.isfinite(yields)):
        raise ValueError("Non-finite value in real NY Fed ACM monthly panel")
    return dates, yields


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "benchmarks" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_dir_env = os.environ.get("REAL_DATA_DIR", "").strip()
    real_acm_path = (
        Path(real_dir_env) / "acm_term_premia_real.csv"
        if real_dir_env
        else repo_root / "real_data" / "acm_term_premia_real.csv"
    )

    parity_path = out_dir / "parity.csv"
    if real_acm_path.is_file():
        p_dates, p_yields = load_real_acm_monthly(real_acm_path)
        parity_source = f"real:{real_acm_path}"
    else:
        p_dates, p_yields = simulate_affine_panel(
            n_obs=FALLBACK_PARITY_T, seed=SEED, noise_std=2e-6, start_year=1961
        )
        parity_source = f"synthetic_seed_{SEED}"
    write_wide_csv(parity_path, p_dates, p_yields)

    scale_path = out_dir / "scale.csv"
    s_dates, s_yields = simulate_affine_panel(
        n_obs=SCALE_T, seed=SEED, noise_std=5e-7, start_year=1900
    )
    write_wide_csv(scale_path, s_dates, s_yields)

    summary = {
        "seed": SEED,
        "parity": {
            "path": str(parity_path),
            "source": parity_source,
            "n_obs": int(p_yields.shape[0]),
            "n_maturities": int(p_yields.shape[1]),
            "first_date": p_dates[0],
            "last_date": p_dates[-1],
            "yield_min": float(np.min(p_yields)),
            "yield_max": float(np.max(p_yields)),
            "bytes": int(parity_path.stat().st_size),
        },
        "scale": {
            "path": str(scale_path),
            "source": f"synthetic_5factor_affine_seed_{SEED}",
            "n_obs": int(s_yields.shape[0]),
            "n_maturities": int(s_yields.shape[1]),
            "first_date": s_dates[0],
            "last_date": s_dates[-1],
            "yield_min": float(np.min(s_yields)),
            "yield_max": float(np.max(s_yields)),
            "bytes": int(scale_path.stat().st_size),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
