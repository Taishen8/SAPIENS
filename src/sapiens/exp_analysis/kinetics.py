"""Frozen two-stage nonlinear exponential soft-L1 (`exp_softL1`) kinetic pipeline.

Calibrated to the empirical `261208` p-nitrophenol (pNP) standard curve:
    slope = 0.0081451 AU / uM  =>  epsilon_405 * l = 8,145.1 M^-1  (R^2 = 0.9966)
    final total peptide monomer concentration = 24.75 uM

Stage 1 extracts analytical initial velocity v0 = dy/dt|_{t=0} from each
blank-subtracted progress curve using robust `soft_l1` loss scaled by a
second-difference median absolute deviation (MAD) noise estimate:
    y_hat(t) = b + v0 * tau * (-expm1(-t / tau))

Stage 2 solves Michaelis-Menten parameters via variable projection over ln(KM)
with analytical non-negative Vmax(KM). Replicates pass QC iff all 4 traces
converge with v0 >= 0, KM stays strictly inside search bounds, and MM R^2 >= 0.85.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import linregress

from sapiens.paths import CATALYSIS_DIR

EXTINCTION_PATH_261208: float = 8_145.1   # Empirical 261208 pNP calibration (M^-1)
PEPTIDE_CONC_UM: float = 24.75            # Total peptide monomer concentration in assay well (uM)
MM_R2_THRESHOLD: float = 0.85             # Minimum Michaelis-Menten R^2 to accept replicate
KM_MIN_MM: float = 1e-6                   # Lower KM search bound (mM)
KM_MAX_MM: float = 1e4                    # Upper KM search bound (mM)


@dataclass(frozen=True)
class TraceFitResult:
    """Output of Stage 1 `exp_softL1` fit on one progress curve."""

    success: bool
    rate_uM_s: float
    intercept_uM: float
    tau_s: float
    r2: float
    n_points: int


@dataclass(frozen=True)
class MichaelisMentenResult:
    """Output of Stage 2 variable-projection Michaelis-Menten fit.

    `kcat_s_1` and `efficiency_M_1_s_1` are *apparent* values per total peptide monomer
    concentration (`24.75 uM`), since active-site stoichiometry is not separately titrated.
    """

    vmax_uM_s: float
    kcat_s_1: float
    km_mM: float
    efficiency_M_1_s_1: float
    mm_r2: float
    numerical_limit: bool


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot == 0.0:
        return float("nan")
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / ss_tot


def _estimate_noise_mad(y_uM: np.ndarray, floor_uM: float = 0.05) -> float:
    """Estimate i.i.d. noise sigma via MAD of second differences (Var = 6 * sigma^2)."""
    d2 = np.diff(y_uM, n=2)
    mad = float(np.median(np.abs(d2 - np.median(d2))))
    # 1.4826 converts MAD to Gaussian sigma; floor_uM avoids dividing by 0 on noiseless traces.
    return max(floor_uM, 1.4826 * mad / np.sqrt(6.0))


def fit_exp_soft_l1(
    time_s: Sequence[float],
    pnp_uM: Sequence[float],
    tau_inits_s: Iterable[float] = (100.0, 10_000.0),
    max_nfev: int = 500,
) -> TraceFitResult:
    """Fit a blank-subtracted progress curve y(t) with robust two-start `exp_softL1`.

    Two initial decay times (100 s and 10,000 s) span fast-depleting and nearly linear
    progress curves. Uses SciPy's default `f_scale=1.0`, so `soft_l1` transitions near 1 sigma.
    """
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(pnp_uM, dtype=float)
    if len(t) != len(y) or len(t) < 6:
        raise ValueError("Need at least 6 paired observations for exp_softL1.")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("Non-finite time or concentration input.")

    noise = _estimate_noise_mad(y)
    slope = float(linregress(t, y).slope) if float(np.ptp(t)) > 0.0 else 0.0
    v_init = max(slope, 1e-6) if np.isfinite(slope) else 1e-6
    b_init = float(np.min(y))

    def predict(p: np.ndarray) -> np.ndarray:
        v0, tau = np.exp(p[1]), np.exp(p[2])
        # Using -expm1(-t / tau) avoids catastrophic cancellation when t << tau.
        return p[0] + v0 * tau * (-np.expm1(-t / tau))

    # Bounds: ln(v0) in [-20, 5] (~2e-9 to ~148 uM/s); ln(tau) in [0, ln(1e6)] (1 s to 1e6 s).
    fits = [
        least_squares(
            lambda p: (predict(p) - y) / noise,
            x0=[b_init, float(np.log(v_init)), float(np.log(tau0))],
            bounds=([-np.inf, -20.0, 0.0], [np.inf, 5.0, float(np.log(1e6))]),
            loss="soft_l1",
            max_nfev=max_nfev,
        )
        for tau0 in tau_inits_s
    ]
    best = min(fits, key=lambda res: res.cost)
    pred = predict(best.x)
    return TraceFitResult(
        success=bool(best.success),
        rate_uM_s=float(np.exp(best.x[1])),
        intercept_uM=float(best.x[0]),
        tau_s=float(np.exp(best.x[2])),
        r2=_r_squared(y, pred),
        n_points=int(len(t)),
    )


def fit_michaelis_menten(
    substrate_mM: Sequence[float],
    rates_uM_s: Sequence[float],
    peptide_conc_uM: float = PEPTIDE_CONC_UM,
) -> MichaelisMentenResult:
    """Fit Michaelis-Menten parameters using variable projection over ln(KM)."""
    s = np.asarray(substrate_mM, dtype=float)
    v = np.asarray(rates_uM_s, dtype=float)
    if len(s) != len(v) or len(s) < 2:
        raise ValueError("Need at least 2 paired (substrate_mM, rate_uM_s) points.")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(v))):
        raise ValueError("Non-finite substrate or rate input.")
    if peptide_conc_uM <= 0.0:
        raise ValueError("peptide_conc_uM must be strictly positive.")
    if not np.any(s > 0.0):
        raise ValueError("At least one substrate concentration must be > 0.")

    def objective(log_km: float, return_all: bool = False):
        km = float(np.exp(log_km))
        h = s / (s + km)
        vmax = max(0.0, float((h @ v) / (h @ h)))
        pred = vmax * h
        return (vmax, km, pred) if return_all else float(np.sum((v - pred) ** 2))

    opt = minimize_scalar(
        objective, bounds=(float(np.log(KM_MIN_MM)), float(np.log(KM_MAX_MM))), method="bounded"
    )
    vmax, km, _pred = objective(float(opt.x), return_all=True)
    kcat = vmax / peptide_conc_uM  # (uM/s) / uM = s^-1
    eff = 1000.0 * kcat / km       # (s^-1 / mM) * 1000 = M^-1 s^-1
    return MichaelisMentenResult(
        vmax_uM_s=vmax,
        kcat_s_1=kcat,
        km_mM=km,
        efficiency_M_1_s_1=eff,
        mm_r2=_r_squared(v, _pred),
        numerical_limit=bool(km <= KM_MIN_MM * 1.01 or km >= KM_MAX_MM * 0.99),
    )


def fit_sample_pnpa_dataset(
    traces_csv: Path | None = None,
    extinction_path: float = EXTINCTION_PATH_261208,
) -> list[dict[str, Any]]:
    """Run the frozen two-stage `exp_softL1` pipeline on bundled raw pNPA sample traces."""
    path = traces_csv or (CATALYSIS_DIR / "sample_pnpa_traces.csv")
    df = pd.read_csv(path)
    blanks = df[df["is_blank"].astype(bool)]
    samples = df[~df["is_blank"].astype(bool)]

    outputs: list[dict[str, Any]] = []
    for (sample_name, seq), sgrp in samples.groupby(["sample", "sequence"], sort=True):
        concs, rates, trace_r2s = [], [], []
        all_ok = True
        for conc, cgrp in sgrp.groupby("substrate_mM", sort=True):
            cgrp = cgrp.sort_values("time_s")
            bgrp = blanks[blanks["substrate_mM"] == conc].sort_values("time_s")
            if bgrp.empty:
                raise ValueError(
                    f"No matching blank trace found for sample '{sample_name}' at {conc} mM substrate."
                )
            t = cgrp["time_s"].to_numpy(dtype=float)
            t = t - t[0]
            tb = bgrp["time_s"].to_numpy(dtype=float)
            tb = tb - tb[0]
            bg = np.interp(t, tb, bgrp["absorbance"].to_numpy(dtype=float))
            # Convert blank-subtracted A405 (AU) to uM pNP via Beer-Lambert: AU / M^-1 * 1e6 = uM.
            pnp_uM = (cgrp["absorbance"].to_numpy(dtype=float) - bg) * 1e6 / extinction_path
            fit = fit_exp_soft_l1(t, pnp_uM)
            concs.append(float(conc))
            rates.append(fit.rate_uM_s)
            trace_r2s.append(fit.r2)
            all_ok = all_ok and fit.success and fit.rate_uM_s >= 0.0

        mm = fit_michaelis_menten(concs, rates)
        accepted = bool(all_ok and not mm.numerical_limit and mm.mm_r2 >= MM_R2_THRESHOLD)
        outputs.append({
            "sample": str(sample_name),
            "sequence": str(seq),
            "n_concentrations": len(concs),
            "kcat_s_1": round(mm.kcat_s_1, 6),
            "km_mM": round(mm.km_mM, 4),
            "efficiency_M_1_s_1": round(mm.efficiency_M_1_s_1, 2),
            "mm_r2": round(mm.mm_r2, 4),
            "median_trace_r2": round(float(np.median(trace_r2s)), 4),
            "accepted": accepted,
        })
    return outputs
