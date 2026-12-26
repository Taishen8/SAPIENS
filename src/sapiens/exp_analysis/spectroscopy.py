"""Summarize curated CD, paired ±Zn2+ ATR-FTIR, and +Zn2+ 4.7 A XRD tables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import binomtest, spearmanr, wilcoxon

from sapiens.paths import CATALYSIS_DIR


def summarize_spectroscopy(catalysis_dir: Path | None = None) -> dict[str, Any]:
    """Compute core structure-activity statistics across CD, ATR-FTIR, and powder XRD."""
    cdir = catalysis_dir or CATALYSIS_DIR

    # 1. Library CD beta-sheet trough depth vs. apparent k_cat/K_M (n = 108 estimable 7-mers).
    # Negative ellipticity minimum (`bmin_mdeg`) is negated so deeper troughs give larger positive values.
    lib = pd.read_csv(cdir / "library_153_heptapeptides_curated.csv")
    est = lib[lib["status"] == "estimable"].copy()
    cd_rho, cd_p = spearmanr(-est["bmin_mdeg"], est["eff_M_1_s_1"])

    # 2. Paired +/-Zn2+ ATR-FTIR (amide I' peak wavenumber and FWHM) & +Zn2+ 4.7 A XRD
    # peak-to-background ratio across the 10 active hits (incl. 261218 resampled IIQ).
    spec = pd.read_csv(cdir / "spectroscopy_ftir_xrd_10.csv")
    n_blue = int((spec["ftir_peak_plus_zn_cm1"] > spec["ftir_peak_minus_zn_cm1"]).sum())
    # Two-sided sign test (matching two-sided Wilcoxon p = 0.0020) for Zn2+-induced peak shift,
    # and two-sided Wilcoxon signed-rank test for Amide I FWHM narrowing.
    ftir_sign_p = float(binomtest(n_blue, len(spec), p=0.5, alternative="two-sided").pvalue)
    n_narrow = int((spec["ftir_fwhm_plus_zn_cm1"] < spec["ftir_fwhm_minus_zn_cm1"]).sum())
    fwhm_wilc_p = float(
        wilcoxon(spec["ftir_fwhm_plus_zn_cm1"], spec["ftir_fwhm_minus_zn_cm1"]).pvalue
    )
    fwhm_med_minus = float(spec["ftir_fwhm_minus_zn_cm1"].median())
    fwhm_med_plus = float(spec["ftir_fwhm_plus_zn_cm1"].median())
    xrd_rho, xrd_p = spearmanr(spec["xrd_4p7_ratio_plus_zn"], spec["eff_M_1_s_1"])

    return {
        "cd_estimable_n": int(len(est)),
        "cd_depth_spearman_rho": float(cd_rho),
        "cd_depth_spearman_p": float(cd_p),
        "ftir_n": int(len(spec)),
        "ftir_blue_shifted": n_blue,
        "ftir_sign_test_sidedness": "two-sided",
        "ftir_sign_p": ftir_sign_p,
        "ftir_fwhm_narrowed": n_narrow,
        "ftir_fwhm_median_minus_zn_cm1": fwhm_med_minus,
        "ftir_fwhm_median_plus_zn_cm1": fwhm_med_plus,
        "ftir_fwhm_wilcoxon_p": fwhm_wilc_p,
        "xrd_n": int(len(spec)),
        "xrd_4p7_spearman_rho": float(xrd_rho),
        "xrd_4p7_spearman_p": float(xrd_p),
    }
